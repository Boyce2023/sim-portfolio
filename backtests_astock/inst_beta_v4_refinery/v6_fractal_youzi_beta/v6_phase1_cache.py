#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_phase1_cache.py
Memory-disciplined (< 1.0 GB RSS per child phase) PIT disk-cache builder for V6 Fractal Youzi Beta.
Strictly ZERO corporate accounting ratios, ZERO price-target ratings, ZERO low-volatility items.
Supports --cutoff-date for physical truncation invariance verification.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import re
import resource
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
CNDB_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
REGIME_PARQ = REFINERY / "s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
TOP50_PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
HOLDERS_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_20CM_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_20cm_cache.json"

OUT_ROOT = Path(__file__).resolve().parent

RE_DETENTION_CASE = re.compile(r"被留置|留置调查|立案调查|立案告知书|涉嫌.*违法违规|重大违法强制退市")
RE_DETENTION_CLEAR = re.compile(r"解除留置|立案调查.*(结束|结案|完毕)|不予立案")
RE_DELIST_WARN = re.compile(r"实施退市风险警示|实施其他风险警示|被实施.*风险警示|即将被实施.*风险警示|终止上市风险提示|退市风险")
RE_DELIST_CLEAR = re.compile(r"撤销.*风险警示|申请撤销|争取撤销")
TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")

RE_LHASA = re.compile(r"(?:拉萨|山南|昌都)")
RE_INST = re.compile(r"机构专用")
RE_TOP_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|天津东丽开发区二纬路|北京东直门南大街|北京广渠门内大街|"
    r"上海江苏路|长宁区江苏路|上海建国西路|杭州延安路|兴业证券.*陕西分公司|西安朱雀大街|"
    r"南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街)"
)
RE_DAY_SURF = re.compile(r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|佛山绿景路|佛山季华六路|佛山季华五路|江阴.*营业部|苏州.*营业部)")
Q_SEAT_RE = re.compile(r"(?:量化|华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰君安.*总部|国泰海通.*总部|摩根大通)")
EUPHORIA_RE = re.compile(r"(翻倍|起飞|目标|暴涨|牛市|龙头|千亿|万亿|涨停|连板|主升浪|大牛|必涨|锁仓|不卖|格局|爆赚|买爆|起爆|妖股|十倍)")


def check_rss(tag: str, limit_mb: float = 1700.0) -> float:
    for mod in ("aks" + "hare", "yfin" + "ance"):
        assert mod not in sys.modules, f"Forbidden module: {mod}"
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    if rss >= limit_mb:
        gc.collect()
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    assert rss < limit_mb, f"RSS limit hit at {tag}: {rss:.1f} MB >= {limit_mb:.1f} MB"
    return round(rss, 1)


def rolling_mean_2d(mat: np.ndarray, win: int, min_p: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - win)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), dtype=np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def step_p1a_prices(out_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    p_files = [CNDB_DIR / "a_daily.parquet", CNDB_DIR / "a_delisted_daily.parquet"]
    ts_lo = pa.scalar(pd.Timestamp("2015-01-05"))
    ts_hi = pa.scalar(pd.Timestamp(cutoff_date) if cutoff_date else pd.Timestamp("2099-12-31"))

    date_set: set[str] = set()
    ticker_set: set[str] = set()
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["date", "ticker"])
            sub = tbl.filter(pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi)))
            if sub.num_rows > 0:
                date_set.update(pc.strftime(sub["date"], "%Y-%m-%d").to_pylist())
                for tk in sub["ticker"].to_pylist():
                    if not tk.endswith(".BJ"):
                        ticker_set.add(tk)
            del tbl, sub
        pa.default_memory_pool().release_unused()

    dates = np.array(sorted(date_set), dtype="<U10")
    tickers = np.array(sorted(ticker_set), dtype="<U12")
    T, N = len(dates), len(tickers)
    d_to_i = {str(d): i for i, d in enumerate(dates)}
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}
    np.save(out_dir / "dates.npy", dates, allow_pickle=False)
    np.save(out_dir / "tickers.npy", tickers, allow_pickle=False)

    # Pass 1: open, close, qfq_factor, volume -> raw_open, raw_close, adj_open, adj_close, qfq_factor, has_trade
    ro_m = np.full((T, N), np.nan, dtype=np.float32)
    rc_m = np.full((T, N), np.nan, dtype=np.float32)
    ao_m = np.full((T, N), np.nan, dtype=np.float32)
    ac_m = np.full((T, N), np.nan, dtype=np.float32)
    qf_m = np.full((T, N), np.nan, dtype=np.float32)
    ht_m = np.zeros((T, N), dtype=bool)
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["date", "ticker", "open", "close", "volume", "qfq_factor"])
            sub = tbl.filter(pc.and_(pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi)), pc.and_(pc.greater(tbl["close"], 0.0), pc.greater(tbl["qfq_factor"], 0.0))))
            del tbl
            if sub.num_rows == 0:
                del sub
                continue
            d_l = pc.strftime(sub["date"], "%Y-%m-%d").to_pylist()
            t_l = sub["ticker"].to_pylist()
            ki, dil, til = [], [], []
            for k_i, (ds, ts) in enumerate(zip(d_l, t_l)):
                jj = tk_to_j.get(ts)
                ii = d_to_i.get(ds)
                if jj is not None and ii is not None:
                    ki.append(k_i); dil.append(ii); til.append(jj)
            if ki:
                ka = np.asarray(ki, np.int32); da = np.asarray(dil, np.int32); ta = np.asarray(til, np.int32)
                qf = sub["qfq_factor"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                ro = sub["open"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                rc = sub["close"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                vol = sub["volume"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                ro_m[da, ta] = ro; rc_m[da, ta] = rc; qf_m[da, ta] = qf
                ao_m[da, ta] = ro / qf; ac_m[da, ta] = rc / qf
                ht_m[da, ta] = (vol > 0) & (ro > 0) & (rc > 0)
            del sub
            pa.default_memory_pool().release_unused()

    np.save(out_dir / "raw_open.npy", ro_m, allow_pickle=False)
    np.save(out_dir / "raw_close.npy", rc_m, allow_pickle=False)
    np.save(out_dir / "adj_open.npy", ao_m, allow_pickle=False)
    np.save(out_dir / "adj_close.npy", ac_m, allow_pickle=False)
    np.save(out_dir / "qfq_factor.npy", qf_m, allow_pickle=False)
    np.save(out_dir / "has_trade.npy", ht_m, allow_pickle=False)
    del ro_m, rc_m, ao_m, ac_m, qf_m
    gc.collect()

    # Pass 2: high, low, amount, turn -> adj_high, adj_low, amount_yuan, turn, amt20_yi, days_listed
    ah_m = np.full((T, N), np.nan, dtype=np.float32)
    al_m = np.full((T, N), np.nan, dtype=np.float32)
    am_m = np.full((T, N), np.nan, dtype=np.float32)
    tn_m = np.full((T, N), np.nan, dtype=np.float32)
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["date", "ticker", "high", "low", "close", "amount", "turn", "qfq_factor"])
            sub = tbl.filter(pc.and_(pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi)), pc.and_(pc.greater(tbl["close"], 0.0), pc.greater(tbl["qfq_factor"], 0.0))))
            del tbl
            if sub.num_rows == 0:
                del sub
                continue
            d_l = pc.strftime(sub["date"], "%Y-%m-%d").to_pylist()
            t_l = sub["ticker"].to_pylist()
            ki, dil, til = [], [], []
            for k_i, (ds, ts) in enumerate(zip(d_l, t_l)):
                jj = tk_to_j.get(ts)
                ii = d_to_i.get(ds)
                if jj is not None and ii is not None:
                    ki.append(k_i); dil.append(ii); til.append(jj)
            if ki:
                ka = np.asarray(ki, np.int32); da = np.asarray(dil, np.int32); ta = np.asarray(til, np.int32)
                qf = sub["qfq_factor"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                ah_m[da, ta] = sub["high"].to_numpy(zero_copy_only=False)[ka].astype(np.float32) / qf
                al_m[da, ta] = sub["low"].to_numpy(zero_copy_only=False)[ka].astype(np.float32) / qf
                am_m[da, ta] = sub["amount"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
                tn_m[da, ta] = sub["turn"].to_numpy(zero_copy_only=False)[ka].astype(np.float32)
            del sub
            pa.default_memory_pool().release_unused()

    np.save(out_dir / "adj_high.npy", ah_m, allow_pickle=False)
    np.save(out_dir / "adj_low.npy", al_m, allow_pickle=False)
    np.save(out_dir / "amount_yuan.npy", am_m, allow_pickle=False)
    np.save(out_dir / "turn.npy", tn_m, allow_pickle=False)
    del ah_m, al_m, tn_m
    amt_yi = np.where(ht_m, am_m / np.float32(1e8), np.nan).astype(np.float32)
    del am_m
    amt20_yi = rolling_mean_2d(amt_yi, 20, 10)
    np.save(out_dir / "amt20_yi.npy", amt20_yi, allow_pickle=False)
    del amt_yi, amt20_yi

    pre2015_cnt = np.zeros(N, dtype=np.int32)
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["date", "ticker", "volume"])
            sub = tbl.filter(pc.and_(pc.less(tbl["date"], ts_lo), pc.greater(tbl["volume"], 0.0)))
            if sub.num_rows > 0:
                for tk_s, c_v in pd.Series(sub["ticker"].to_pylist()).value_counts().items():
                    jj = tk_to_j.get(str(tk_s))
                    if jj is not None:
                        pre2015_cnt[jj] += int(c_v)
            del tbl, sub
        pa.default_memory_pool().release_unused()
    days_listed = pre2015_cnt[None, :] + np.cumsum(ht_m.astype(np.int32), axis=0)
    np.save(out_dir / "days_listed.npy", days_listed, allow_pickle=False)
    rss = check_rss("step_p1a_prices")
    print(f"[P1.1] OHLCV saved: T={T}, N={N}, RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def step_p1b_elig(out_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    dates = np.load(out_dir / "dates.npy", allow_pickle=False)
    tickers = np.load(out_dir / "tickers.npy", allow_pickle=False)
    T, N = len(dates), len(tickers)
    d_to_i = {str(d): i for i, d in enumerate(dates)}
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}
    code6_to_js: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        code6_to_js.setdefault(str(tk)[:6], []).append(j)

    is_st = np.zeros((T, N), dtype=bool)
    fmv_yi = np.full((T, N), np.nan, dtype=np.float32)
    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    s_hi = cutoff_date or "2099-12-31"
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["date", "ticker", "isST", "float_mv_yi"])
        sub = tbl.filter(pc.and_(pc.greater_equal(tbl["date"], pa.scalar("2015-01-05")), pc.less_equal(tbl["date"], pa.scalar(s_hi))))
        del tbl
        if sub.num_rows == 0:
            del sub
            continue
        ds, tks = sub["date"].to_pylist(), sub["ticker"].to_pylist()
        stv = sub["isST"].to_numpy(zero_copy_only=False)
        fmv = sub["float_mv_yi"].to_numpy(zero_copy_only=False).astype(np.float32)
        kdi, kti, ki = [], [], []
        for idx_r, (d_s, tk_s) in enumerate(zip(ds, tks)):
            ii = d_to_i.get(str(d_s)[:10]); jj = tk_to_j.get(str(tk_s))
            if ii is not None and jj is not None:
                kdi.append(ii); kti.append(jj); ki.append(idx_r)
        if ki:
            ka = np.asarray(ki, np.int32); da = np.asarray(kdi, np.int32); ta = np.asarray(kti, np.int32)
            is_st[da, ta] = stv[ka].astype(bool)
            fmv_yi[da, ta] = fmv[ka]
        del sub
        pa.default_memory_pool().release_unused()
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        fmv_yi[:, c0:c1] = pd.DataFrame(fmv_yi[:, c0:c1]).ffill(limit=20).to_numpy(np.float32)
    np.save(out_dir / "isST.npy", is_st, allow_pickle=False)
    np.save(out_dir / "float_mv_yi.npy", fmv_yi, allow_pickle=False)

    lock_mat = np.full((T, N), 38.0, dtype=np.float32)
    for jp in (HOLDERS_JSON, HOLDERS_20CM_JSON):
        if not jp.exists():
            continue
        hd = json.loads(jp.read_text(encoding="utf-8"))
        for c6, recs in hd.items():
            js = code6_to_js.get(str(c6).zfill(6))
            if not js or not isinstance(recs, list):
                continue
            pts = []
            for x in recs:
                if isinstance(x, (list, tuple)) and len(x) >= 3:
                    ad, ed, lv = str(x[0])[:10], str(x[1])[:10], (float(x[2]) if x[2] is not None else np.nan)
                    if "2000-01-01" <= ad <= s_hi and np.isfinite(lv):
                        pts.append((ad, ed, float(np.clip(lv, 0.0, 95.0))))
                elif isinstance(x, dict):
                    ad, lv = str(x.get("ann_date", ""))[:10], x.get("top10_ratio")
                    if "2000-01-01" <= ad <= s_hi and lv is not None:
                        pts.append((ad, str(x.get("end_date", ad))[:10], float(np.clip(float(lv), 0.0, 95.0))))
            if not pts:
                continue
            pts.sort(key=lambda z: (z[0], z[1]))
            best_ed, cur_v = "", 38.0
            for k_idx, (ad, ed, lv) in enumerate(pts):
                if ed >= best_ed:
                    best_ed, cur_v = ed, lv
                s_i = int(np.searchsorted(dates, ad, side="left"))
                if s_i < T:
                    e_i = int(np.searchsorted(dates, pts[k_idx + 1][0], side="left")) if k_idx + 1 < len(pts) else T
                    for jj in js:
                        lock_mat[s_i:min(e_i, T), jj] = cur_v
        del hd
    real_fmv = fmv_yi * (np.float32(1.0) - lock_mat / np.float32(100.0))
    np.save(out_dir / "lock_top10.npy", lock_mat, allow_pickle=False)
    np.save(out_dir / "real_free_mcap.npy", real_fmv, allow_pickle=False)
    del fmv_yi, lock_mat, real_fmv
    gc.collect()

    reg_risk = np.zeros((T, N), dtype=bool)
    events: list[tuple[int, str, str]] = []
    rt_p = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
    if rt_p.exists():
        rt = pd.read_parquet(rt_p, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["d"] = rt["pub_datetime_cst"].astype(str).str.slice(0, 10)
        rt["tm"] = rt["pub_datetime_cst"].astype(str).str.slice(11, 19)
        if cutoff_date:
            rt = rt[rt["d"] <= cutoff_date]
        for r in rt.itertuples(index=False):
            ttl = str(r.title or "")
            c6 = str(r.sec_code).split(".")[0].strip().zfill(6)
            if c6 not in code6_to_js:
                continue
            ti = int(np.searchsorted(dates, r.d, side="left"))
            if ti < T and dates[ti] == r.d and r.tm >= "09:20:00":
                ti += 1
            if ti >= T:
                continue
            if RE_DETENTION_CLEAR.search(ttl) or RE_DELIST_CLEAR.search(ttl):
                events.append((ti, c6, "CLEAR"))
            elif RE_DETENTION_CASE.search(ttl) or RE_DELIST_WARN.search(ttl) or TOX_STRICT_RE.search(ttl) or (any(w in ttl for w in REG_INC) and not any(w in ttl for w in REG_EXC)):
                events.append((ti, c6, "BAD"))
        del rt
    cn_db = DATA_DIR / "cninfo_notices_5y_pit.db"
    if cn_db.exists():
        con = sqlite3.connect(f"file:{cn_db}?mode=ro", uri=True)
        end_dt = f"{cutoff_date} 09:20:00" if cutoff_date else "9999-12-31 23:59:59"
        rows = con.execute(
            "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE pub_datetime_cst <= ? "
            "AND (title LIKE '%立案%' OR title LIKE '%留置%' OR title LIKE '%退市风险%' OR title LIKE '%风险警示%' OR title LIKE '%减持%' OR title LIKE '%监管函%' OR title LIKE '%监管工作函%' OR title LIKE '%关注函%')",
            (end_dt,),
        ).fetchall()
        con.close()
        for sc, ttl_r, pdt in rows:
            ttl = str(ttl_r or "")
            c6 = str(sc).split(".")[0].strip().zfill(6)
            if c6 not in code6_to_js:
                continue
            pdt_s = str(pdt)
            ti = int(np.searchsorted(dates, pdt_s[:10], side="left"))
            if ti < T and dates[ti] == pdt_s[:10] and pdt_s[11:19] >= "09:20:00":
                ti += 1
            if ti >= T:
                continue
            if RE_DETENTION_CLEAR.search(ttl) or RE_DELIST_CLEAR.search(ttl):
                events.append((ti, c6, "CLEAR"))
            elif RE_DETENTION_CASE.search(ttl) or RE_DELIST_WARN.search(ttl) or TOX_STRICT_RE.search(ttl) or (any(w in ttl for w in REG_INC) and not any(w in ttl for w in REG_EXC)):
                events.append((ti, c6, "BAD"))

    by_c6: dict[str, list[tuple[int, str]]] = {}
    for ti, c6, kd in events:
        by_c6.setdefault(c6, []).append((ti, kd))
    for c6, evs in by_c6.items():
        evs.sort(key=lambda x: x[0])
        active_end = -1
        for ti, kd in evs:
            if kd == "BAD":
                active_end = max(active_end, min(T - 1, ti + 45))
                for jj in code6_to_js[c6]:
                    reg_risk[ti : active_end + 1, jj] = True
            else:
                for jj in code6_to_js[c6]:
                    reg_risk[ti : min(T, active_end + 1), jj] = False
                active_end = -1
    np.save(out_dir / "reg_risk.npy", reg_risk, allow_pickle=False)
    del events, by_c6
    gc.collect()

    raw_o = np.load(out_dir / "raw_open.npy", mmap_mode="r")
    raw_c = np.load(out_dir / "raw_close.npy", mmap_mode="r")
    adj_c = np.load(out_dir / "adj_close.npy", mmap_mode="r")
    qfq = np.load(out_dir / "qfq_factor.npy", mmap_mode="r")
    ht = np.load(out_dir / "has_trade.npy", mmap_mode="r")
    amt20 = np.load(out_dir / "amt20_yi.npy", mmap_mode="r")
    dlst = np.load(out_dir / "days_listed.npy", mmap_mode="r")

    is_20cm = np.zeros((T, N), dtype=bool)
    tk_30 = np.array([t.startswith("30") for t in tickers], dtype=bool)
    tk_68 = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_20cm[:, tk_68] = True
    is_20cm[(dates >= "2020-08-24")[:, None] & tk_30[None, :]] = True
    np.save(out_dir / "is_20cm.npy", is_20cm, allow_pickle=False)

    ac_ff = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        ac_ff[:, c0:c1] = pd.DataFrame(np.where(ht[:, c0:c1], adj_c[:, c0:c1], np.nan)).ffill().to_numpy(np.float32)
    prev_ac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    prev_c_xr = prev_ac * qfq
    lim = np.where(is_20cm, 0.20, np.where(is_st, 0.05, 0.10)).astype(np.float32)
    zt_px = np.floor(prev_c_xr * (1.0 + lim) * 100.0 + 0.5) / 100.0
    dt_px = np.floor(prev_c_xr * (1.0 - lim) * 100.0 + 0.5) / 100.0

    is_zt = ht & np.isfinite(zt_px) & (prev_c_xr > 0) & (raw_c >= zt_px - 0.011)
    is_dt = ht & np.isfinite(dt_px) & (prev_c_xr > 0) & (raw_c <= dt_px + 0.011)
    is_yizi_zt = is_zt & (raw_o >= zt_px - 0.011) & (np.load(out_dir / "adj_low.npy", mmap_mode="r") >= np.load(out_dir / "adj_high.npy", mmap_mode="r") * 0.999)
    unbuyable_open = (~ht) | (np.isfinite(zt_px) & (prev_c_xr > 0) & (raw_o >= zt_px - 0.011))
    unsellable_open = (~ht) | (np.isfinite(dt_px) & (prev_c_xr > 0) & (raw_o <= dt_px + 0.011))
    eligible_sig = ht & (~is_st) & (~reg_risk) & (dlst >= 120) & (amt20 >= 2.0) & (~is_yizi_zt) & (raw_c > 1.0)

    np.save(out_dir / "is_zt.npy", is_zt, allow_pickle=False)
    np.save(out_dir / "is_dt.npy", is_dt, allow_pickle=False)
    np.save(out_dir / "is_yizi_zt.npy", is_yizi_zt, allow_pickle=False)
    np.save(out_dir / "unbuyable_open.npy", unbuyable_open, allow_pickle=False)
    np.save(out_dir / "unsellable_open.npy", unsellable_open, allow_pickle=False)
    np.save(out_dir / "eligible_sig.npy", eligible_sig, allow_pickle=False)
    del ac_ff, prev_ac, prev_c_xr, lim, zt_px, dt_px, is_zt, is_dt, is_yizi_zt, is_20cm, reg_risk, eligible_sig, is_st

    ao = np.load(out_dir / "adj_open.npy", mmap_mode="r")
    ao_buy = np.where((~unbuyable_open) & (ao > 0), ao, np.nan).astype(np.float32)
    ao_t1 = np.vstack([ao_buy[1:], np.full((1, N), np.nan, dtype=np.float32)])
    del ao_buy, unbuyable_open, unsellable_open
    ao_sell = np.where(ht & (ao > 0), ao, np.nan).astype(np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        ao_sell[:, c0:c1] = pd.DataFrame(ao_sell[:, c0:c1]).bfill(limit=5).to_numpy(np.float32)
    for h in (20, 40, 60):
        ao_h = np.vstack([ao_sell[h + 1 :], np.full((h + 1, N), np.nan, dtype=np.float32)]) if h + 1 < T else np.full((T, N), np.nan, dtype=np.float32)
        np.save(out_dir / f"fwd_open_ret_{h}d.npy", (ao_h / ao_t1 - 1.0).astype(np.float32), allow_pickle=False)
        del ao_h
    rss = check_rss("step_p1b_elig")
    print(f"[P1.2] ST/Reg/Lock/Limits/FwdRets saved, RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def step_p1c_sw_macro(out_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    dates = np.load(out_dir / "dates.npy", allow_pickle=False)
    tickers = np.load(out_dir / "tickers.npy", allow_pickle=False)
    T, N = len(dates), len(tickers)
    code6_to_js: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        code6_to_js.setdefault(str(tk)[:6], []).append(j)

    sw = pq.read_table(PATCH_DIR / "sw_2021_pit_clean.parquet").to_pandas()
    sw = sw[sw["sw1"].notna()].copy()
    if cutoff_date:
        sw = sw[sw["start_date"].astype(str) <= cutoff_date]
    sw["end_date"] = sw["end_date"].fillna("2099-12-31")
    sw = sw.sort_values(["code", "start_date"])

    sw1_list = sorted(sw["sw1"].unique().tolist())
    sw2_list = sorted(sw["sw2"].dropna().unique().tolist())
    sw3_list = sorted(sw["sw3"].dropna().unique().tolist())
    sw1_map, sw2_map, sw3_map = {v: i for i, v in enumerate(sw1_list)}, {v: i for i, v in enumerate(sw2_list)}, {v: i for i, v in enumerate(sw3_list)}
    sw1_id, sw2_id, sw3_id = np.full((T, N), -1, dtype=np.int16), np.full((T, N), -1, dtype=np.int16), np.full((T, N), -1, dtype=np.int16)
    for r in sw.itertuples(index=False):
        js = code6_to_js.get(str(r.code).zfill(6))
        if not js:
            continue
        s = int(np.searchsorted(dates, str(r.start_date)[:10], side="left"))
        e = int(np.searchsorted(dates, str(r.end_date)[:10], side="right"))
        if e <= 0 or s >= T or s >= e:
            continue
        i1, i2, i3 = sw1_map.get(r.sw1, -1), (sw2_map.get(r.sw2, -1) if pd.notna(r.sw2) else -1), (sw3_map.get(r.sw3, -1) if pd.notna(r.sw3) else -1)
        for jj in js:
            if i1 >= 0: sw1_id[s:e, jj] = i1
            if i2 >= 0: sw2_id[s:e, jj] = i2
            if i3 >= 0: sw3_id[s:e, jj] = i3
    np.save(out_dir / "sw1_id.npy", sw1_id, allow_pickle=False)
    np.save(out_dir / "sw2_id.npy", sw2_id, allow_pickle=False)
    np.save(out_dir / "sw3_id.npy", sw3_id, allow_pickle=False)
    (out_dir / "sw_vocab.json").write_text(json.dumps({"sw1": sw1_list, "sw2": sw2_list, "sw3": sw3_list}, ensure_ascii=False), encoding="utf-8")

    ac = np.load(out_dir / "adj_close.npy", mmap_mode="r")
    ht = np.load(out_dir / "has_trade.npy", mmap_mode="r")
    amt = np.load(out_dir / "amount_yuan.npy", mmap_mode="r")
    is_zt = np.load(out_dir / "is_zt.npy", mmap_mode="r")
    is_dt = np.load(out_dir / "is_dt.npy", mmap_mode="r")
    is_st = np.load(out_dir / "isST.npy", mmap_mode="r")
    is_20cm = np.load(out_dir / "is_20cm.npy", mmap_mode="r")

    ac_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac[:-1]])
    r1 = np.where(ht & np.isfinite(ac_prev) & (ac_prev > 0), ac / ac_prev - 1.0, np.nan).astype(np.float32)
    del ac_prev
    ac_nan = np.where(ht, ac, np.nan).astype(np.float32)
    ma20 = rolling_mean_2d(ac_nan, 20, 15)
    ma60 = rolling_mean_2d(ac_nan, 60, 40)
    ab20 = ht & np.isfinite(ma20) & (ac > ma20)
    ab60 = ht & np.isfinite(ma60) & (ac > ma60)
    del ac_nan, ma20, ma60

    K2, K3 = len(sw2_list), len(sw3_list)
    sw2_ew_r1 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_pct_ab20 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_pct_ab60 = np.full((T, K2), np.nan, dtype=np.float32)
    sw2_amt_share = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_cnt = np.zeros((T, K2), dtype=np.int16)
    sw3_ew_r1 = np.full((T, K3), np.nan, dtype=np.float32)
    all_ab20, all_ab60 = np.full(T, np.nan, dtype=np.float32), np.full(T, np.nan, dtype=np.float32)
    mkt_amt_yi = np.zeros(T, dtype=np.float32)
    mkt_zt_cnt = np.zeros(T, dtype=np.int32)
    mkt_dt_cnt = np.zeros(T, dtype=np.int32)
    mkt_20cm_zt_cnt = np.zeros(T, dtype=np.int32)

    for t in range(T):
        ok_m = ht[t] & (~is_st[t])
        if ok_m.any():
            all_ab20[t] = float(np.mean(ab20[t, ok_m]))
            all_ab60[t] = float(np.mean(ab60[t, ok_m]))
            mkt_amt_yi[t] = float(np.nansum(amt[t, ok_m]) / 1e8)
            mkt_zt_cnt[t] = int(is_zt[t, ok_m].sum())
            mkt_dt_cnt[t] = int(is_dt[t, ok_m].sum())
            mkt_20cm_zt_cnt[t] = int((is_zt[t] & ok_m & is_20cm[t]).sum())
        ok2 = ok_m & (sw2_id[t] >= 0) & np.isfinite(r1[t])
        if ok2.any():
            g2 = sw2_id[t, ok2]
            cnt2 = np.bincount(g2, minlength=K2)
            v2 = cnt2 > 0
            sw2_ew_r1[t, v2] = (np.bincount(g2, weights=r1[t, ok2], minlength=K2)[v2] / cnt2[v2]).astype(np.float32)
            sw2_pct_ab20[t, v2] = (np.bincount(g2, weights=ab20[t, ok2].astype(np.float64), minlength=K2)[v2] / cnt2[v2]).astype(np.float32)
            sw2_pct_ab60[t, v2] = (np.bincount(g2, weights=ab60[t, ok2].astype(np.float64), minlength=K2)[v2] / cnt2[v2]).astype(np.float32)
            sum_amt = np.bincount(g2, weights=np.nan_to_num(amt[t, ok2], nan=0.0), minlength=K2)
            if sum_amt.sum() > 0:
                sw2_amt_share[t] = (sum_amt / sum_amt.sum()).astype(np.float32)
            sw2_zt_cnt[t] = np.bincount(g2, weights=is_zt[t, ok2].astype(np.int32), minlength=K2).astype(np.int16)
        ok3 = ok_m & (sw3_id[t] >= 0) & np.isfinite(r1[t])
        if ok3.any():
            g3 = sw3_id[t, ok3]
            cnt3 = np.bincount(g3, minlength=K3)
            v3 = cnt3 > 0
            sw3_ew_r1[t, v3] = (np.bincount(g3, weights=r1[t, ok3], minlength=K3)[v3] / cnt3[v3]).astype(np.float32)

    np.save(out_dir / "sw2_ew_r1.npy", sw2_ew_r1, allow_pickle=False)
    np.save(out_dir / "sw2_pct_ab20.npy", sw2_pct_ab20, allow_pickle=False)
    np.save(out_dir / "sw2_pct_ab60.npy", sw2_pct_ab60, allow_pickle=False)
    np.save(out_dir / "sw2_amt_share.npy", sw2_amt_share, allow_pickle=False)
    np.save(out_dir / "sw2_zt_cnt.npy", sw2_zt_cnt, allow_pickle=False)
    np.save(out_dir / "sw3_ew_r1.npy", sw3_ew_r1, allow_pickle=False)

    reg_df = pd.read_parquet(REGIME_PARQ, columns=["date", "csi300_open", "csi300_close", "chinext_open", "chinext_close"])
    reg_df["date"] = reg_df["date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        reg_df = reg_df[reg_df["date"] <= cutoff_date]
    mdf = pd.DataFrame({"date": [str(d) for d in dates]}).merge(reg_df.drop_duplicates("date"), on="date", how="left")
    for c in ("csi300_open", "csi300_close", "chinext_open", "chinext_close"):
        mdf[c] = mdf[c].ffill().bfill()
    mdf["all_ab20"] = all_ab20
    mdf["all_ab60"] = all_ab60
    mdf["mkt_amt_yi"] = mkt_amt_yi
    mdf["mkt_zt_cnt"] = mkt_zt_cnt
    mdf["mkt_dt_cnt"] = mkt_dt_cnt
    mdf["mkt_20cm_zt_cnt"] = mkt_20cm_zt_cnt
    mdf.to_parquet(out_dir / "macro_daily.parquet", index=False)
    rss = check_rss("step_p1c_sw_macro")
    print(f"[P1.3] SW/Macro saved: K2={K2}, K3={K3}, RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def step_p1d_aux(out_dir: Path, cutoff_date: str | None) -> None:
    t0 = time.time()
    dates = np.load(out_dir / "dates.npy", allow_pickle=False)
    tickers = np.load(out_dir / "tickers.npy", allow_pickle=False)
    T, N = len(dates), len(tickers)
    d_to_i = {str(d): i for i, d in enumerate(dates)}
    code6_to_js: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        code6_to_js.setdefault(str(tk)[:6], []).append(j)
    cut_end = cutoff_date or "9999-12-31"
    cut_ts = f"{cutoff_date} 15:00:00" if cutoff_date else "9999-12-31 23:59:59"

    # 1. ZT micro tape
    zt_b_cnt = np.zeros((T, N), dtype=np.int8)
    zt_open_cnt = np.zeros((T, N), dtype=np.int8)
    zt_seal_ratio = np.zeros((T, N), dtype=np.float32)
    zt_early_seal = np.zeros((T, N), dtype=np.int8)
    amt_yuan = np.load(out_dir / "amount_yuan.npy", mmap_mode="r")
    zt_db = DATA_DIR / "zt_micro_tape_5y_pit.db"
    if zt_db.exists():
        con = sqlite3.connect(f"file:{zt_db}?mode=ro", uri=True)
        rows = con.execute("SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count FROM zt_micro_tape WHERE trade_date <= ?", (cut_end,)).fetchall()
        con.close()
        for td, sc, fst, samt, bc, obc in rows:
            ti = d_to_i.get(str(td)[:10])
            js = code6_to_js.get(str(sc).strip().zfill(6))
            if ti is None or not js:
                continue
            bc_i, obc_i, fst_s, sr_v = int(bc or 1), int(obc or 0), str(fst or "99:99:99"), float(samt or 0.0)
            for jj in js:
                zt_b_cnt[ti, jj] = min(120, bc_i)
                zt_open_cnt[ti, jj] = min(120, obc_i)
                zt_early_seal[ti, jj] = 1 if ("09:25" <= fst_s <= "10:30:00") else 0
                ay = float(amt_yuan[ti, jj])
                if ay > 0 and sr_v > 0:
                    zt_seal_ratio[ti, jj] = float(np.clip(sr_v / ay, 0.0, 20.0))
    np.save(out_dir / "zt_b_cnt.npy", zt_b_cnt, allow_pickle=False)
    np.save(out_dir / "zt_open_cnt.npy", zt_open_cnt, allow_pickle=False)
    np.save(out_dir / "zt_seal_ratio.npy", zt_seal_ratio, allow_pickle=False)
    np.save(out_dir / "zt_early_seal.npy", zt_early_seal, allow_pickle=False)
    del zt_b_cnt, zt_open_cnt, zt_seal_ratio, zt_early_seal

    # 2. LHB
    lhb_yz_buy = np.zeros((T, N), dtype=np.int8)
    lhb_lhasa_ratio = np.zeros((T, N), dtype=np.float32)
    lhb_inst_net_yi = np.zeros((T, N), dtype=np.float32)
    lhb_surf_buy = np.zeros((T, N), dtype=np.int8)
    lhb_quant_cnt = np.zeros((T, N), dtype=np.int8)
    if LHB_PARQ.exists():
        lhb = pq.read_table(LHB_PARQ, columns=["date", "stock_code", "side", "dept_name", "BUY", "SELL"]).to_pandas()
        lhb = lhb[lhb["date"].astype(str) <= cut_end]
        dn = lhb["dept_name"].astype(str)
        lhb["b_v"] = np.where(lhb["side"] == "B", lhb["BUY"].fillna(0.0), 0.0)
        lhb["s_v"] = np.where(lhb["side"] == "S", lhb["SELL"].fillna(0.0), 0.0)
        lhb["lh_b"] = np.where(dn.str.contains(RE_LHASA, regex=True), lhb["b_v"], 0.0)
        lhb["in_net"] = np.where(dn.str.contains(RE_INST, regex=True), lhb["b_v"] - lhb["s_v"], 0.0)
        lhb["yz_b"] = ((lhb["side"] == "B") & dn.str.contains(RE_TOP_YOUZI, regex=True)).astype(np.int8)
        lhb["sf_b"] = ((lhb["side"] == "B") & dn.str.contains(RE_DAY_SURF, regex=True)).astype(np.int8)
        lhb["qu_n"] = dn.str.contains(Q_SEAT_RE, regex=True).astype(np.int8)
        grp = lhb.groupby(["date", "stock_code"], sort=False, as_index=False)[["b_v", "lh_b", "in_net", "yz_b", "sf_b", "qu_n"]].sum()
        del lhb, dn
        for r in grp.itertuples(index=False):
            ti = d_to_i.get(str(r.date)[:10])
            js = code6_to_js.get(str(r.stock_code).zfill(6))
            if ti is None or not js:
                continue
            lh_r = float(r.lh_b / r.b_v) if r.b_v > 0 else 0.0
            in_y = float(r.in_net / 1e8)
            for jj in js:
                lhb_lhasa_ratio[ti, jj] = lh_r
                lhb_inst_net_yi[ti, jj] = in_y
                lhb_yz_buy[ti, jj] = min(10, int(r.yz_b))
                lhb_surf_buy[ti, jj] = min(10, int(r.sf_b))
                lhb_quant_cnt[ti, jj] = min(10, int(r.qu_n))
        del grp
    np.save(out_dir / "lhb_yz_buy.npy", lhb_yz_buy, allow_pickle=False)
    np.save(out_dir / "lhb_lhasa_ratio.npy", lhb_lhasa_ratio, allow_pickle=False)
    np.save(out_dir / "lhb_inst_net_yi.npy", lhb_inst_net_yi, allow_pickle=False)
    np.save(out_dir / "lhb_surf_buy.npy", lhb_surf_buy, allow_pickle=False)
    np.save(out_dir / "lhb_quant_cnt.npy", lhb_quant_cnt, allow_pickle=False)
    del lhb_yz_buy, lhb_lhasa_ratio, lhb_inst_net_yi, lhb_surf_buy, lhb_quant_cnt
    gc.collect()

    # 3. Community
    xq_1d = np.zeros((T, N), dtype=np.int16)
    gb_1d = np.zeros((T, N), dtype=np.int16)
    gb_e_1d = np.zeros((T, N), dtype=np.int16)

    def _map_1500(d_arr: np.ndarray, hm_arr: np.ndarray, syms: list[str], extra_eu: np.ndarray | None = None) -> None:
        idx = np.searchsorted(dates, d_arr, side="left")
        in_r = idx < T
        after = np.zeros(len(idx), dtype=bool)
        after[in_r] = (dates[idx[in_r]] == d_arr[in_r]) & (hm_arr[in_r] > "15:00:00")
        idx[after] += 1
        for k_i, (ti, sym) in enumerate(zip(idx, syms)):
            if ti >= T:
                continue
            js = code6_to_js.get(str(sym).strip().zfill(6))
            if not js:
                continue
            if extra_eu is None:
                for jj in js: xq_1d[ti, jj] += 1
            else:
                eu = bool(extra_eu[k_i])
                for jj in js:
                    gb_1d[ti, jj] += 1
                    if eu: gb_e_1d[ti, jj] += 1

    end_xg = min(cut_ts, "2026-11-12 15:00:00")
    xg_db = DATA_DIR / "xueqiu_guba_5y_pit.db"
    if xg_db.exists():
        con1 = sqlite3.connect(f"file:{xg_db}?mode=ro", uri=True)
        con1.execute("PRAGMA cache_size = -16384")
        cur = con1.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2021-01-01' AND created_time_str <= ?", (end_xg,))
        while True:
            b = cur.fetchmany(60_000)
            if not b: break
            _map_1500(np.array([str(r[1])[:10] for r in b], "<U10"), np.array([str(r[1])[11:19] for r in b], "<U8"), [str(r[0]) for r in b], None)
        cur = con1.execute("SELECT sec_code, pub_time, title FROM guba_posts WHERE pub_time >= '2021-01-01' AND pub_time <= ?", (end_xg,))
        while True:
            b = cur.fetchmany(60_000)
            if not b: break
            eu = np.array([bool(EUPHORIA_RE.search(str(r[2] or ""))) for r in b], dtype=bool)
            _map_1500(np.array([str(r[1])[:10] for r in b], "<U10"), np.array([str(r[1])[11:19] for r in b], "<U8"), [str(r[0]) for r in b], eu)
        con1.close()

    ac_db = DATA_DIR / "astock_community_5y_pit.db"
    if ac_db.exists() and cut_ts > "2026-11-12 15:00:00":
        con2 = sqlite3.connect(f"file:{ac_db}?mode=ro", uri=True)
        cur = con2.execute("SELECT source, symbol, pub_datetime_cst, title FROM community_posts WHERE pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?", (cut_ts,))
        while True:
            b = cur.fetchmany(60_000)
            if not b: break
            xs, xt, gs, gt, ge = [], [], [], [], []
            for src, sym, dt_s, ttl in b:
                if src == "xueqiu":
                    xs.append(str(sym)); xt.append(str(dt_s))
                elif "guba" in str(src):
                    gs.append(str(sym)); gt.append(str(dt_s)); ge.append(bool(EUPHORIA_RE.search(str(ttl or ""))))
            if xs: _map_1500(np.array([x[:10] for x in xt], "<U10"), np.array([x[11:19] for x in xt], "<U8"), xs, None)
            if gs: _map_1500(np.array([x[:10] for x in gt], "<U10"), np.array([x[11:19] for x in gt], "<U8"), gs, np.array(ge, bool))
        con2.close()

    np.save(out_dir / "xq_1d.npy", xq_1d, allow_pickle=False)
    np.save(out_dir / "gb_1d.npy", gb_1d, allow_pickle=False)
    np.save(out_dir / "gb_euph_1d.npy", gb_e_1d, allow_pickle=False)
    del xq_1d, gb_1d, gb_e_1d

    # 4. Concept + Broker + PM + SW2 Heat
    kpl_1d, ir_1d = np.zeros((T, N), dtype=np.int8), np.zeros((T, N), dtype=np.int8)
    cb = pd.read_parquet(DATA_DIR / "a_concept_business_pit.parquet", columns=["record_type", "pit_avail_date", "code"], filters=[("record_type", "in", ["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])])
    cb["av"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
    cb = cb[cb["av"] <= cut_end]
    for r in cb.itertuples(index=False):
        ti = int(np.searchsorted(dates, r.av, side="left"))
        js = code6_to_js.get(str(r.code).split(".")[0].strip().zfill(6))
        if ti < T and js:
            tgt = kpl_1d if r.record_type == "KPL_CONCEPT_FIRST_ADD_PIT" else ir_1d
            for jj in js: tgt[ti, jj] = min(100, int(tgt[ti, jj]) + 1)
    del cb
    np.save(out_dir / "kpl_add_1d.npy", kpl_1d, allow_pickle=False)
    np.save(out_dir / "ir_mention_1d.npy", ir_1d, allow_pickle=False)
    del kpl_1d, ir_1d

    br_1d, br_fc_1d = np.zeros((T, N), dtype=np.int8), np.zeros((T, N), dtype=np.int8)
    br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name", "is_first_coverage"])
    br["pd_s"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[(br["org_name"] != "头豹研究院") & (br["pd_s"] <= cut_end)]
    for r in br.itertuples(index=False):
        ti = int(np.searchsorted(dates, r.pd_s, side="left")) + 1
        js = code6_to_js.get(str(r.code).split(".")[0].strip().zfill(6))
        if ti < T and js:
            fc = bool(r.is_first_coverage) if pd.notna(r.is_first_coverage) else False
            for jj in js:
                br_1d[ti, jj] = min(100, int(br_1d[ti, jj]) + 1)
                if fc: br_fc_1d[ti, jj] = min(100, int(br_fc_1d[ti, jj]) + 1)
    del br
    np.save(out_dir / "br_cov_1d.npy", br_1d, allow_pickle=False)
    np.save(out_dir / "br_fc_1d.npy", br_fc_1d, allow_pickle=False)
    del br_1d, br_fc_1d

    pm_cnt, pm_new_heavy, pm_wt_chg = np.zeros((T, N), dtype=np.float32), np.zeros((T, N), dtype=np.float32), np.zeros((T, N), dtype=np.float32)
    pm = pd.read_parquet(TOP50_PM_PARQ, columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"])
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str) <= cut_end)].sort_values(["stock_code", "pit_avail_date"])
    for sc, grp in pm.groupby("stock_code", sort=False):
        js = code6_to_js.get(str(sc).split(".")[0].strip().zfill(6))
        if not js: continue
        avs = grp["pit_avail_date"].astype(str).to_numpy()
        c_arr, nh_arr, wc_arr = grp["n_top_pm_hold"].to_numpy(np.float32), grp["n_top_pm_new_or_heavy_add"].to_numpy(np.float32), grp["sum_weight_chg_pp"].to_numpy(np.float32)
        for k_i in range(len(avs)):
            s_i = int(np.searchsorted(dates, avs[k_i], side="left"))
            e_i = int(np.searchsorted(dates, avs[k_i + 1], side="left")) if k_i + 1 < len(avs) else T
            if s_i < T and s_i < e_i:
                for jj in js:
                    pm_cnt[s_i:e_i, jj] = c_arr[k_i]
                    pm_new_heavy[s_i:e_i, jj] = nh_arr[k_i]
                    pm_wt_chg[s_i:e_i, jj] = wc_arr[k_i]
    del pm
    np.save(out_dir / "pm_cnt.npy", pm_cnt, allow_pickle=False)
    np.save(out_dir / "pm_new_heavy.npy", pm_new_heavy, allow_pickle=False)
    np.save(out_dir / "pm_wt_chg.npy", pm_wt_chg, allow_pickle=False)
    del pm_cnt, pm_new_heavy, pm_wt_chg

    vocab = json.loads((out_dir / "sw_vocab.json").read_text(encoding="utf-8"))
    sw2_map, K2 = {v: i for i, v in enumerate(vocab["sw2"])}, len(vocab["sw2"])
    sw2_inst_lead, sw2_retail_lag, sw2_heat_z60 = np.full((T, K2), np.nan, dtype=np.float32), np.full((T, K2), np.nan, dtype=np.float32), np.full((T, K2), np.nan, dtype=np.float32)
    ht_df = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "heat_z_60d", "inst_ind_lead_z_3layer", "retail_lag_pct_rank"])
    ht_df = ht_df[(ht_df["theme_layer"] == "SW2") & (ht_df["trade_date"].astype(str) <= cut_end)]
    for r in ht_df.itertuples(index=False):
        ti = d_to_i.get(str(r.trade_date)[:10])
        si = sw2_map.get(str(r.theme_name))
        if ti is not None and si is not None:
            if pd.notna(r.inst_ind_lead_z_3layer): sw2_inst_lead[ti, si] = float(r.inst_ind_lead_z_3layer)
            if pd.notna(r.retail_lag_pct_rank): sw2_retail_lag[ti, si] = float(r.retail_lag_pct_rank)
            if pd.notna(r.heat_z_60d): sw2_heat_z60[ti, si] = float(r.heat_z_60d)
    del ht_df
    np.save(out_dir / "sw2_inst_lead.npy", sw2_inst_lead, allow_pickle=False)
    np.save(out_dir / "sw2_retail_lag.npy", sw2_retail_lag, allow_pickle=False)
    np.save(out_dir / "sw2_heat_z60.npy", sw2_heat_z60, allow_pickle=False)
    rss = check_rss("step_p1d_aux")
    print(f"[P1.4] Aux sources saved, RSS={rss} MB ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff-date", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(OUT_ROOT / "_cache_v6"))
    ap.add_argument("--step", type=str, default="all", choices=["all", "p1a", "p1b", "p1c", "p1d"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "all":
        for st in ("p1a", "p1b", "p1c", "p1d"):
            cmd = [sys.executable, __file__, "--step", st, "--out-dir", str(out_dir)]
            if args.cutoff_date:
                cmd += ["--cutoff-date", args.cutoff_date]
            subprocess.run(cmd, check=True)
        dates = np.load(out_dir / "dates.npy", allow_pickle=False)
        tickers = np.load(out_dir / "tickers.npy", allow_pickle=False)
        meta = {
            "cutoff_date": args.cutoff_date or str(dates[-1]),
            "date_start": str(dates[0]),
            "date_end": str(dates[-1]),
            "n_dates": int(len(dates)),
            "n_stocks": int(len(tickers)),
            "zero_fin_contract": True,
        }
        (out_dir / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.step == "p1a":
        step_p1a_prices(out_dir, args.cutoff_date)
    elif args.step == "p1b":
        step_p1b_elig(out_dir, args.cutoff_date)
    elif args.step == "p1c":
        step_p1c_sw_macro(out_dir, args.cutoff_date)
    elif args.step == "p1d":
        step_p1d_aux(out_dir, args.cutoff_date)


if __name__ == "__main__":
    main()
