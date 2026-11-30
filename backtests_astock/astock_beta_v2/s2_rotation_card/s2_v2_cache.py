#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_v2_cache.py
Strictly causal extra cache builder and read-only environment loader for A-Share Beta V2 Strategy 2.
Reuses _cache_nofin_full / _cache_nofin_trunc_20241231 without touching upstream files.
Zero accounting/multiple/volatility/turnover-bias features, zero external market-feed APIs, SQLite mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
IR_HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
BROKER_PARQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
XG_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"

START_DATE = "2021-01-04"
RE_LHASA = re.compile(r"(?:拉萨|山南|昌都)")
EUPHORIA_RE = re.compile(r"(翻倍|起飞|目标|暴涨|牛市|龙头|千亿|万亿|涨停|连板|主升浪|大牛|必涨|锁仓|不卖|格局|爆赚|买爆|起爆|妖股|十倍)")


def roll_mean(mat: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, w // 2)
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def roll_sum(mat: np.ndarray, w: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        out[:, c0:c1] = np.where(c > 0, s, np.nan).astype(np.float32)
    return out


def cs_rank_pct(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        ok = mask[t] & np.isfinite(mat[t])
        k = int(ok.sum())
        if k < 10:
            continue
        vals = mat[t, ok].astype(np.float64)
        rk = (rankdata(vals, method="average") - 0.5) / float(k)
        out[t, ok] = rk.astype(np.float32)
    return out


def hyst(raw: np.ndarray, k: int = 3) -> np.ndarray:
    on = np.zeros(len(raw), dtype=bool)
    st = bool(raw[0])
    co = cf = 0
    for t in range(len(raw)):
        if raw[t]:
            co += 1
            cf = 0
            if not st and co >= k:
                st = True
        else:
            cf += 1
            co = 0
            if st and cf >= k:
                st = False
        on[t] = st
    return on


def build_v2_extra_cache(base_cdir: Path, out_dir: Path, cutoff_date: str | None = None, force: bool = False) -> Path:
    """Build strictly causal V2 extra cache (2021-01-04..eff_cut) from base_cdir and raw sources."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dates_all = np.load(base_cdir / "dates.npy").astype("<U10")
    eff_cut = str(dates_all[-1]) if cutoff_date is None else min(str(cutoff_date), str(dates_all[-1]))
    meta_p = out_dir / "_v2_extra_meta.json"
    req_files = [
        "dates.npy", "pos180.npy", "brk180_raw.npy", "dd120.npy",
        "rk_20cm_elastic.npy", "rk_wave_tier_w25.npy", "k_sw2_top3_streak.npy",
        "br_fc_30d.npy", "rk_lhb_lhasa_20d.npy", "rk_xq_surge.npy", "rk_gb_euph.npy", "macro.parquet",
    ]
    if not force and meta_p.exists() and all((out_dir / f).exists() for f in req_files):
        old = json.loads(meta_p.read_text(encoding="utf-8"))
        if str(old.get("cutoff_date")) == eff_cut and str(old.get("base_cdir")) == str(base_cdir):
            return out_dir

    i_end = int(np.searchsorted(dates_all, eff_cut, side="right"))
    dates_all = dates_all[:i_end]
    i0 = int(np.searchsorted(dates_all, START_DATE, side="left"))
    i_w = max(0, i0 - 260)
    pad = i0 - i_w
    dates = dates_all[i0:]
    T = len(dates)

    codes = np.load(base_cdir / "codes.npy")
    tickers = np.load(base_cdir / "tickers.npy")
    bt = np.load(base_cdir / "board_type.npy")
    N = len(tickers)
    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    K2 = len(sw_vocab["sw2"])
    sw2_n2i = {str(nm): idx for idx, nm in enumerate(sw_vocab["sw2"])}
    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    d_to_i = {str(d): i for i, d in enumerate(dates)}

    is_bj = (
        (bt == 2) | np.char.endswith(tickers, ".BJ") | np.char.startswith(codes, "8")
        | np.char.startswith(codes, "4") | np.char.startswith(codes, "920")
    )
    is_20cm = (bt == 1) | np.char.startswith(codes, "30") | np.char.startswith(codes, "68")
    np.save(out_dir / "dates.npy", dates)

    # 1. Price cycle & V6 cross-sectional elastic/wave ranks (column-chunked for minimal RSS)
    ht_mm = np.load(base_cdir / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(base_cdir / "adj_close.npy", mmap_mode="r")
    ah_mm = np.load(base_cdir / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(base_cdir / "adj_low.npy", mmap_mode="r")
    pos180 = np.full((T, N), np.nan, dtype=np.float32)
    brk180_raw = np.full((T, N), np.nan, dtype=np.float32)
    dd120 = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        ht_c = np.array(ht_mm[i_w:i_end, c0:c1])
        ac_c = np.array(ac_mm[i_w:i_end, c0:c1])
        ah_c = np.array(ah_mm[i_w:i_end, c0:c1])
        al_c = np.array(al_mm[i_w:i_end, c0:c1])
        ac_ff_c = pd.DataFrame(np.where(ht_c & (ac_c > 0), ac_c, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
        ah_u_c = np.where(ht_c & np.isfinite(ah_c) & (ah_c > 0), ah_c, ac_ff_c).astype(np.float32)
        al_u_c = np.where(ht_c & np.isfinite(al_c) & (al_c > 0), al_c, ac_ff_c).astype(np.float32)
        hi180 = pd.DataFrame(ah_u_c).rolling(180, min_periods=60).max().to_numpy(np.float32)[pad:]
        lo180 = pd.DataFrame(al_u_c).rolling(180, min_periods=60).min().to_numpy(np.float32)[pad:]
        hi120 = pd.DataFrame(ah_u_c).rolling(120, min_periods=40).max().to_numpy(np.float32)[pad:]
        ac_sub = ac_ff_c[pad:]
        ac[:, c0:c1] = ac_sub
        with np.errstate(divide="ignore", invalid="ignore"):
            pos180[:, c0:c1] = np.where(hi180 > lo180, (ac_sub - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)
            brk180_raw[:, c0:c1] = np.where(hi180 > 0, ac_sub / np.maximum(hi180, 1e-6), np.nan).astype(np.float32)
            dd120[:, c0:c1] = np.where(hi120 > 0, ac_sub / np.maximum(hi120, 1e-6) - 1.0, np.nan).astype(np.float32)
    del ht_mm, ac_mm, ah_mm, al_mm
    np.save(out_dir / "pos180.npy", pos180)
    np.save(out_dir / "brk180_raw.npy", brk180_raw)
    np.save(out_dir / "dd120.npy", dd120)
    del brk180_raw, pos180
    gc.collect()

    ma60 = np.load(base_cdir / "ma60.npy", mmap_mode="r")[i0:i_end]
    r20 = np.load(base_cdir / "r20.npy", mmap_mode="r")[i0:i_end]
    ht = np.load(base_cdir / "has_trade.npy", mmap_mode="r")[i0:i_end]
    tr = np.load(base_cdir / "tradable_T.npy", mmap_mode="r")[i0:i_end]
    st = np.load(base_cdir / "is_st.npy", mmap_mode="r")[i0:i_end]
    dl = np.load(base_cdir / "days_listed.npy", mmap_mode="r")[i0:i_end]
    cr = np.load(base_cdir / "close_raw.npy", mmap_mode="r")[i0:i_end]
    a20 = np.load(base_cdir / "amt20_yi.npy", mmap_mode="r")[i0:i_end]
    pool_a = ht & tr & (~st) & (~is_bj[None, :]) & (dl >= 60) & (cr >= 1.2) & (a20 >= 2.0)

    is20_el_raw = is_20cm[None, :].astype(np.float32) * (-dd120)
    np.save(out_dir / "rk_20cm_elastic.npy", cs_rank_pct(is20_el_raw, pool_a))
    hit_w = ((r20 >= 0.25) & (ac > ma60)).astype(np.float32)
    w_cnt = hit_w.copy()
    for kl in range(20, 121, 20):
        w_cnt[kl:] += hit_w[:-kl]
    wave_raw = w_cnt + np.clip(r20 / 0.25, -0.5, 0.95) * 0.4
    np.save(out_dir / "rk_wave_tier_w25.npy", cs_rank_pct(wave_raw, pool_a))
    del dd120, ac, ma60, r20, ht, tr, st, dl, cr, a20, is20_el_raw, hit_w, w_cnt, wave_raw
    gc.collect()

    # 2. SW2 top3 streak days (strictly <= eff_cut)
    ih = pd.read_parquet(IR_HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "top3_streak_days"])
    ih["d"] = ih["trade_date"].astype(str).str.slice(0, 10)
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= START_DATE) & (ih["d"] <= eff_cut)].copy()
    k_streak = np.zeros((T, K2), dtype=np.float32)
    for r in ih.itertuples(index=False):
        ti = d_to_i.get(str(r.d), -1)
        ki = sw2_n2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.top3_streak_days):
            k_streak[ti, ki] = float(r.top3_streak_days)
    np.save(out_dir / "k_sw2_top3_streak.npy", k_streak)
    del ih, k_streak
    gc.collect()

    # 3. Broker first coverage 30d & LHB Lhasa 20d (strictly <= eff_cut)
    br = pd.read_parquet(BROKER_PARQ, columns=["publish_date", "publish_datetime", "code", "org_name", "is_first_coverage"])
    br["d"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[(br["d"] >= "2020-10-01") & (br["d"] <= eff_cut) & (br["org_name"].astype(str) != "头豹研究院")].copy()
    pdt = br["publish_datetime"].fillna("").astype(str).str.slice(11, 19)
    is_post = (pdt == "00:00:00") | (pdt == "") | (pdt >= "15:00:00")
    ei_l = np.searchsorted(dates, br["d"].to_numpy("<U10"), side="left")
    ei_r = np.searchsorted(dates, br["d"].to_numpy("<U10"), side="right")
    on_cal = (ei_l < T) & (dates[np.minimum(ei_l, T - 1)] == br["d"].to_numpy("<U10"))
    ai = np.where(on_cal & (~is_post.to_numpy()), ei_l, ei_r)
    cj = br["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).to_numpy(np.int32)
    fc = br["is_first_coverage"].fillna(0).to_numpy(np.float32)
    ok_b = (ai >= 0) & (ai < T) & (cj >= 0) & (fc > 0)
    br_fc_1d = np.zeros((T, N), dtype=np.float32)
    np.add.at(br_fc_1d, (ai[ok_b], cj[ok_b]), 1.0)
    br_fc_30d = roll_sum(br_fc_1d, 30)
    np.save(out_dir / "br_fc_30d.npy", br_fc_30d)
    del br, br_fc_1d, br_fc_30d

    lhb = pd.read_parquet(LHB_PARQ, columns=["date", "stock_code", "side", "dept_name", "BUY"])
    lhb["d"] = lhb["date"].astype(str).str.slice(0, 10)
    lhb = lhb[(lhb["d"] >= "2020-11-01") & (lhb["d"] <= eff_cut)].copy()
    lhb["b_v"] = np.where(lhb["side"] == "B", lhb["BUY"].fillna(0.0), 0.0)
    lhb["lh_b"] = np.where(lhb["dept_name"].astype(str).str.contains(RE_LHASA, regex=True), lhb["b_v"], 0.0)
    grp = lhb.groupby(["d", "stock_code"], as_index=False)[["b_v", "lh_b"]].sum()
    lh_mat = np.full((T, N), np.nan, dtype=np.float32)
    for r in grp.itertuples(index=False):
        ti = d_to_i.get(str(r.d), -1)
        j = c6_to_j.get(str(r.stock_code).zfill(6), -1)
        if ti >= 0 and j >= 0 and r.b_v > 0:
            lh_mat[ti, j] = float(r.lh_b / r.b_v)
    lh_20 = np.nan_to_num(roll_mean(lh_mat, 20, 1), nan=0.0)
    np.save(out_dir / "rk_lhb_lhasa_20d.npy", cs_rank_pct(lh_20, pool_a))
    del lhb, grp, lh_mat, lh_20
    gc.collect()

    # 4. Community (Xueqiu surge & Guba euphoria) strictly <= eff_cut 15:00:00
    xq_w = np.zeros((T + pad, N), dtype=np.float32)
    gb_w = np.zeros((T + pad, N), dtype=np.float32)
    gbe_w = np.zeros((T + pad, N), dtype=np.float32)
    dates_w = dates_all[i_w:]
    Tw = len(dates_w)
    cut_ts = f"{eff_cut} 15:00:00"
    end_xg = min(cut_ts, "2026-11-12 15:00:00")

    def _map_rows(dt_strs: list[str], syms: list[str], euph: list[bool] | None) -> None:
        ds_arr = np.array([s[:10] for s in dt_strs], dtype="<U10")
        hm_arr = np.array([s[11:19] for s in dt_strs], dtype="<U8")
        idx = np.searchsorted(dates_w, ds_arr, side="left")
        in_r = idx < Tw
        after = np.zeros(len(idx), dtype=bool)
        after[in_r] = (dates_w[idx[in_r]] == ds_arr[in_r]) & (hm_arr[in_r] > "15:00:00")
        idx[after] += 1
        if euph is None:
            for ti, sym in zip(idx, syms):
                if ti < Tw:
                    c6 = sym[-6:] if len(sym) >= 6 else sym.zfill(6)
                    j = c6_to_j.get(c6, -1)
                    if j >= 0:
                        xq_w[ti, j] += 1.0
        else:
            for ti, sym, is_e in zip(idx, syms, euph):
                if ti < Tw:
                    c6 = sym[-6:] if len(sym) >= 6 else sym.zfill(6)
                    j = c6_to_j.get(c6, -1)
                    if j >= 0:
                        gb_w[ti, j] += 1.0
                        if is_e:
                            gbe_w[ti, j] += 1.0

    con1 = sqlite3.connect(f"file:{XG_DB}?mode=ro", uri=True)
    cur = con1.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2020-01-01' AND created_time_str <= ?", (end_xg,))
    while True:
        rows = cur.fetchmany(80_000)
        if not rows:
            break
        _map_rows([str(r[1]) for r in rows], [str(r[0]) for r in rows], None)
    cur = con1.execute("SELECT sec_code, pub_time, title FROM guba_posts WHERE pub_time >= '2020-01-01' AND pub_time <= ?", (end_xg,))
    while True:
        rows = cur.fetchmany(80_000)
        if not rows:
            break
        _map_rows([str(r[1]) for r in rows], [str(r[0]).strip() for r in rows], [bool(EUPHORIA_RE.search(str(r[2] or ""))) for r in rows])
    con1.close()

    if cut_ts > "2026-11-12 15:00:00" and COMM_DB.exists():
        con2 = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
        cur = con2.execute("SELECT source, symbol, pub_datetime_cst, title FROM community_posts WHERE pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?", (cut_ts,))
        while True:
            rows = cur.fetchmany(80_000)
            if not rows:
                break
            xdt, xsym, gdt, gsym, geu = [], [], [], [], []
            for src, sym, dt_s, ttl in rows:
                s_src = str(src or "")
                if s_src == "xueqiu":
                    xdt.append(str(dt_s)); xsym.append(str(sym))
                elif "guba" in s_src:
                    gdt.append(str(dt_s)); gsym.append(str(sym)); geu.append(bool(EUPHORIA_RE.search(str(ttl or ""))))
            if xsym:
                _map_rows(xdt, xsym, None)
            if gsym:
                _map_rows(gdt, gsym, geu)
        con2.close()

    xq6 = roll_sum(xq_w, 6)[pad:] / 6.0
    xq60 = roll_sum(xq_w, 60)[pad:] / 60.0
    g_xq_raw = np.log1p(np.maximum(xq6 / np.maximum(xq60, 0.05), 0.0)).astype(np.float32)
    g_gb_raw = (roll_sum(gbe_w, 20)[pad:] / np.maximum(roll_sum(gb_w, 20)[pad:], 5.0)).astype(np.float32)
    np.save(out_dir / "rk_xq_surge.npy", cs_rank_pct(g_xq_raw, pool_a))
    np.save(out_dir / "rk_gb_euph.npy", cs_rank_pct(g_gb_raw, pool_a))
    del xq_w, gb_w, gbe_w, xq6, xq60, g_xq_raw, g_gb_raw, pool_a
    gc.collect()

    # 5. Macro panel strictly <= eff_cut
    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_open", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close"])
    w1b["d"] = w1b["date"].astype(str).str.slice(0, 10)
    w1b = w1b[w1b["d"] <= eff_cut].sort_values("d").reset_index(drop=True)
    for col in ["dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close"]:
        pref = col.replace("dmp_", "").replace("_close", "")
        w1b[f"{pref}_ma60"] = w1b[col].rolling(60, min_periods=40).mean()
        w1b[f"{pref}_ma20"] = w1b[col].rolling(20, min_periods=15).mean()
        w1b[f"{pref}_ma10"] = w1b[col].rolling(10, min_periods=7).mean()
    w1b_21 = w1b.set_index("d").reindex(dates).reset_index()
    w1b_21.to_parquet(out_dir / "macro.parquet", index=False)

    meta_p.write_text(json.dumps({"cutoff_date": eff_cut, "T_21": T, "N": N, "base_cdir": str(base_cdir)}, indent=2), encoding="utf-8")
    return out_dir


def close_s2_env(env: dict) -> None:
    for m in env.pop("_mmaps", []):
        try:
            if isinstance(m, np.memmap) and getattr(m, "mode", "r") != "r":
                m.flush()
        except Exception:
            pass
    gc.collect()


def load_s2_env(base_cdir: Path, extra_cdir: Path) -> dict:
    """Load memory-efficient 2021-onwards env using zero-copy mmap views (~350MB RSS)."""
    mmaps: list = []

    def _mm(path: Path, sl: slice | None = None):
        m = np.load(path, mmap_mode="r")
        mmaps.append(m)
        return m[sl] if sl is not None else m

    dates_all = np.load(base_cdir / "dates.npy").astype("<U10")
    dates = np.load(extra_cdir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(dates[0]), side="left"))
    i_end = int(np.searchsorted(dates_all, str(dates[-1]), side="right"))
    T = len(dates)
    sl = slice(i0, i_end)

    codes = np.load(base_cdir / "codes.npy")
    tickers = np.load(base_cdir / "tickers.npy")
    bt = np.load(base_cdir / "board_type.npy")
    N = len(tickers)
    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names, sw2_names = sw_vocab["sw1"], sw_vocab["sw2"]
    K1, K2 = len(sw1_names), len(sw2_names)
    unk1, unk2 = sw_vocab["unk1"], sw_vocab["unk2"]

    is_bj = (bt == 2) | np.char.endswith(tickers, ".BJ") | np.char.startswith(codes, "8") | np.char.startswith(codes, "4") | np.char.startswith(codes, "920")
    is_20cm = (bt == 1) | np.char.startswith(codes, "30") | np.char.startswith(codes, "68")

    ht = _mm(base_cdir / "has_trade.npy", sl)
    tr = _mm(base_cdir / "tradable_T.npy", sl)
    st = _mm(base_cdir / "is_st.npy", sl)
    gov = _mm(base_cdir / "gov_block.npy", sl)
    dl = _mm(base_cdir / "days_listed.npy", sl)
    cr = _mm(base_cdir / "close_raw.npy", sl)
    a20 = _mm(base_cdir / "amt20_yi.npy", sl)
    buy_d = _mm(base_cdir / "buyable_day.npy", sl)
    sell_d = _mm(base_cdir / "sellable_day.npy", sl)
    ao = _mm(base_cdir / "adj_open.npy", sl)
    ac_raw = _mm(base_cdir / "adj_close.npy", sl)
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        hc = np.array(ht[:, c0:c1])
        acc = np.array(ac_raw[:, c0:c1])
        ac_ff[:, c0:c1] = pd.DataFrame(np.where(hc & (acc > 0), acc, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    pac = _mm(base_cdir / "prev_adj_close.npy", sl)
    amt_y = _mm(base_cdir / "amount_yuan.npy", sl)

    pool_a = np.asarray(ht) & np.asarray(tr) & (~np.asarray(st)) & (~is_bj[None, :]) & (np.asarray(dl) >= 60) & (np.asarray(cr) >= 1.2) & (np.asarray(a20) >= 2.0)
    elig = pool_a & (~np.asarray(gov))

    sw1 = _mm(base_cdir / "sw1.npy", sl)
    sw2 = _mm(base_cdir / "sw2.npy", sl)
    r1 = _mm(base_cdir / "r1.npy", sl)

    k1_sh = np.zeros((T, K1), dtype=np.float32)
    k2_sh = np.zeros((T, K2), dtype=np.float32)
    k2_r1 = np.zeros((T, K2), dtype=np.float64)
    k2_lcnt = np.zeros((T, K2), dtype=np.float32)
    for t in range(T):
        ok = ht[t] & tr[t] & (~st[t]) & (~is_bj)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        ga = np.nan_to_num(amt_y[t, idx].astype(np.float64), nan=0.0)
        tot = float(ga.sum())
        if tot <= 1.0:
            continue
        s1t = sw1[t, idx]
        m1 = (s1t >= 0) & (s1t < K1) & (s1t != unk1)
        if m1.any():
            k1_sh[t] = (np.bincount(s1t[m1], weights=ga[m1], minlength=K1) / tot).astype(np.float32)
        s2t = sw2[t, idx]
        m2 = (s2t >= 0) & (s2t < K2) & (s2t != unk2)
        if m2.any():
            g2v, c2 = s2t[m2], idx[m2]
            k2_sh[t] = (np.bincount(g2v, weights=ga[m2], minlength=K2) / tot).astype(np.float32)
            r1v = r1[t, c2]
            fin = np.isfinite(r1v)
            if fin.any():
                cnt_r = np.bincount(g2v[fin], minlength=K2)
                sum_r = np.bincount(g2v[fin], weights=r1v[fin], minlength=K2)
                v2 = cnt_r > 0
                k2_r1[t, v2] = sum_r[v2] / cnt_r[v2]
            is_l = a20[t, c2] >= 2.0
            if is_l.any():
                k2_lcnt[t] = np.bincount(g2v[is_l], minlength=K2).astype(np.float32)

    k1_sh5 = pd.DataFrame(k1_sh).rolling(5, min_periods=3).mean().to_numpy(np.float32)
    k2_sh5 = pd.DataFrame(k2_sh).rolling(5, min_periods=3).mean().to_numpy(np.float32)
    k2_sh_ma20 = pd.DataFrame(k2_sh).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    k2_sh_ma60_p = pd.DataFrame(k2_sh).shift(5).rolling(60, min_periods=10).mean().to_numpy(np.float32)
    k2_sh_ma120_p = pd.DataFrame(k2_sh).shift(5).rolling(120, min_periods=20).mean().to_numpy(np.float32)

    k2_idx = np.cumprod(1.0 + np.clip(k2_r1, -0.15, 0.15), axis=0)
    k2_hi40 = pd.DataFrame(k2_idx).rolling(40, min_periods=1).max().to_numpy()
    k2_lo40 = pd.DataFrame(k2_idx).rolling(40, min_periods=1).min().to_numpy()
    k2_dd40 = k2_idx / np.maximum(k2_hi40, 1e-6) - 1.0
    k2_amp40 = (k2_hi40 - k2_lo40) / np.maximum(k2_lo40, 1e-6)
    k2_r3 = np.zeros_like(k2_idx); k2_r3[3:] = k2_idx[3:] / k2_idx[:-3] - 1.0
    k2_r5 = np.zeros_like(k2_idx); k2_r5[5:] = k2_idx[5:] / k2_idx[:-5] - 1.0
    k2_r20 = np.zeros_like(k2_idx); k2_r20[20:] = k2_idx[20:] / k2_idx[:-20] - 1.0
    k2_r60 = np.zeros_like(k2_idx); k2_r60[60:] = k2_idx[60:] / k2_idx[:-60] - 1.0
    k2_r20_max_p = pd.DataFrame(k2_r20).shift(5).rolling(60, min_periods=10).max().to_numpy()
    k2_dd40_min15 = pd.DataFrame(k2_dd40).rolling(15, min_periods=1).min().to_numpy()

    k2_scenA = ((k2_sh_ma60_p <= k2_sh_ma120_p * 1.05) | (k2_r60 <= 0.03)) & (k2_r5 >= 0.015) & (k2_sh > k2_sh_ma20)
    k2_scenB = (k2_r20_max_p >= 0.10) & (k2_dd40_min15 <= -0.06) & (k2_r3 > 0.005)
    k2_rot_base = (k2_dd40_min15 <= -0.03) | (k2_amp40 <= 0.18)

    sw1_d20 = _mm(base_cdir / "f_sw1_desoe_20d.npy", sl)
    sw1_d5 = _mm(base_cdir / "f_sw1_desoe_5d.npy", sl)
    sw1_zt5 = _mm(base_cdir / "f_sw1_zt_pct_5d.npy", sl)
    sw1_el = (0.45 * np.nan_to_num(sw1_d20, nan=0.5) + 0.35 * np.nan_to_num(sw1_d5, nan=0.5) + 0.20 * np.clip(np.nan_to_num(sw1_zt5, nan=0.0) * 10.0, 0.0, 1.0)).astype(np.float32)

    sw2_d20 = _mm(base_cdir / "f_sw2_desoe_20d.npy", sl)
    sw2_d5 = _mm(base_cdir / "f_sw2_desoe_5d.npy", sl)
    sw2_zt5 = _mm(base_cdir / "f_sw2_zt_pct_5d.npy", sl)
    h_lead = _mm(base_cdir / "f_heat_inst_lead.npy", sl)
    sw2_el = (
        0.35 * np.nan_to_num(sw2_d20, nan=0.5)
        + 0.35 * np.nan_to_num(sw2_d5, nan=0.5)
        + 0.15 * np.clip(np.nan_to_num(sw2_zt5, nan=0.0) * 10.0, 0.0, 1.0)
        + 0.15 * np.nan_to_num(np.where(np.isfinite(h_lead), np.clip((h_lead + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
    ).astype(np.float32)

    mdf = pd.read_parquet(extra_cdir / "macro.parquet")
    c3c = mdf["dmp_csi300_close"].to_numpy(np.float64)
    c3o = mdf["dmp_csi300_open"].to_numpy(np.float64)
    c3_r = np.zeros(T, dtype=np.float64); c3_r[0] = c3c[0] / c3o[0] - 1.0; c3_r[1:] = c3c[1:] / c3c[:-1] - 1.0
    c3_hi40 = pd.Series(c3c).rolling(40, min_periods=1).max().to_numpy()
    c3_lo40 = pd.Series(c3c).rolling(40, min_periods=1).min().to_numpy()
    c3_dd40 = c3c / np.maximum(c3_hi40, 1e-6) - 1.0
    c3_amp40 = (c3_hi40 - c3_lo40) / np.maximum(c3_lo40, 1e-6)
    c3_r5 = np.zeros(T); c3_r5[5:] = c3c[5:] / c3c[:-5] - 1.0
    c1kc = mdf["dmp_csi1000_close"].to_numpy(np.float64)
    c1k_r5 = np.zeros(T); c1k_r5[5:] = c1kc[5:] / c1kc[:-5] - 1.0

    g1b = hyst((mdf["dmp_chinext_close"] > mdf["chinext_ma60"]) | (mdf["dmp_csi300_close"] > mdf["csi300_ma60"]), 3)
    g1c = hyst((mdf["dmp_chinext_close"] > mdf["chinext_ma60"]) | (mdf["dmp_csi300_close"] > mdf["csi300_ma60"]) | (mdf["dmp_csi1000_close"] > mdf["csi1000_ma60"]), 3)
    rebound_ok = (c3c > mdf["csi300_ma10"].to_numpy()) | (c1kc > mdf["csi1000_ma10"].to_numpy()) | (c3_r5 > 0.0) | (c1k_r5 > 0.0)
    mkt_rot = (c3_dd40 <= -0.02) | (c3_amp40 <= 0.16)

    k_streak = np.load(extra_cdir / "k_sw2_top3_streak.npy")
    sw2_streak = np.zeros((T, N), dtype=np.float32)
    sw2_sh_stk = np.zeros((T, N), dtype=np.float32)
    sw2_lcnt_stk = np.zeros((T, N), dtype=np.float32)
    sw1_sh_stk = np.zeros((T, N), dtype=np.float32)
    sw2_r1_stk = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        g1 = sw1[t]; ok1 = (g1 >= 0) & (g1 < K1) & (g1 != unk1)
        sw1_sh_stk[t, ok1] = k1_sh5[t, g1[ok1]]
        g2 = sw2[t]; ok2 = (g2 >= 0) & (g2 < K2) & (g2 != unk2)
        sw2_streak[t, ok2] = k_streak[t, g2[ok2]]
        sw2_sh_stk[t, ok2] = k2_sh5[t, g2[ok2]]
        sw2_lcnt_stk[t, ok2] = k2_lcnt[t, g2[ok2]]
        sw2_r1_stk[t, ok2] = k2_r1[t, g2[ok2]]

    return {
        "_mmaps": mmaps,
        "base_cdir": base_cdir, "extra_cdir": extra_cdir, "i0": i0, "i_end": i_end,
        "cutoff_date": str(dates[-1]), "dates": dates, "T": T, "N": N,
        "K1": K1, "K2": K2, "unk1": unk1, "unk2": unk2, "sw1_names": sw1_names, "sw2_names": sw2_names,
        "tickers": tickers, "codes": codes, "is_20cm": is_20cm, "is_bj": is_bj,
        "ht": ht, "buy_d": buy_d, "sell_d": sell_d, "gov": gov, "elig": elig, "pool_a": pool_a,
        "ao": ao, "ac": ac_ff, "pac": pac, "cr": cr, "a20": a20,
        "sw1": sw1, "sw2": sw2, "sw1_sh5": sw1_sh_stk, "sw2_sh5": sw2_sh_stk,
        "sw2_lcnt": sw2_lcnt_stk, "sw2_r1": sw2_r1_stk, "sw1_el": sw1_el, "sw2_el": sw2_el,
        "k2_scenA": k2_scenA, "k2_scenB": k2_scenB, "k2_rot_base": k2_rot_base,
        "k_streak": k_streak, "sw2_streak": sw2_streak,
        "g1b": g1b, "g1c": g1c, "rebound_ok": rebound_ok, "mkt_rot": mkt_rot,
        "c3_r": c3_r, "c3o": c3o, "c3c": c3c,
        "csi300_close": c3c, "csi300_ma60": mdf["csi300_ma60"].to_numpy(np.float64), "csi300_ma10": mdf["csi300_ma10"].to_numpy(np.float64),
        "chinext_close": mdf["dmp_chinext_close"].to_numpy(np.float64), "chinext_ma60": mdf["chinext_ma60"].to_numpy(np.float64),
        "csi1000_close": c1kc, "csi1000_ma60": mdf["csi1000_ma60"].to_numpy(np.float64), "csi1000_ma10": mdf["csi1000_ma10"].to_numpy(np.float64),
        "ma20": _mm(base_cdir / "ma20.npy", sl),
        "ma60": _mm(base_cdir / "ma60.npy", sl),
        "ma20_sl5": _mm(base_cdir / "ma20_slope5.npy", sl),
        "r1": r1,
        "r3": _mm(base_cdir / "r3.npy", sl),
        "r20": _mm(base_cdir / "r20.npy", sl),
        "dd60": _mm(base_cdir / "dd60.npy", sl),
        "amtr20": _mm(base_cdir / "amt_ratio20.npy", sl),
        "upsh1": _mm(base_cdir / "upsh_1d.npy", sl),
        "h_lead": h_lead,
        "ret_lag": _mm(base_cdir / "retail_lag_pct.npy", sl),
        "xq_5v60": _mm(base_cdir / "xq_surge_5v60.npy", sl),
        "pos180": _mm(extra_cdir / "pos180.npy"),
        "dd120": _mm(extra_cdir / "dd120.npy"),
        "sw2_d5": sw2_d5, "sw2_zt5": sw2_zt5,
    }
