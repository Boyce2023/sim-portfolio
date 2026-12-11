#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d"
CACHE_DIR = OUT_DIR / "_cache"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
BREADTH_PQ = DATA_DIR / "feature_store/mkt_breadth_daily_pit.parquet"
MAINLINE_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
THEME_PQ = DATA_DIR / "local_stock_theme_master.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
IDX_S44_JSON = ROOT / "sim-portfolio/scripts/s44_index_klines_cache.json"

FORBIDDEN_SUBSTRS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq", "fwd_")
TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def _to_days(vals: Any) -> np.ndarray:
    s = pd.to_datetime(pd.Series(vals).astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def build_exec_px(cutoff: str = "2026-12-10", use_cache: bool = True) -> dict[str, Any]:
    """Build or load causal execution price matrices (2021-01-04..cutoff) from a_daily + a_delisted_daily."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = cutoff.replace("-", "")
    meta_p = CACHE_DIR / f"w1c_px_meta_{tag}.npz"
    if use_cache and meta_p.exists():
        return load_exec_px(cutoff)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    t_lo, t_hi = pd.Timestamp("2020-12-01"), pd.Timestamp(cutoff)
    sh_sz = pc.ends_with(ds.field("ticker"), ".SH") | pc.ends_with(ds.field("ticker"), ".SZ")
    flt = (ds.field("date") >= t_lo) & (ds.field("date") <= t_hi) & sh_sz

    p_act = ds.dataset(A_DAILY_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
    p_act["dl"] = np.int8(0)
    parts = [p_act]
    if A_DELIST_PQ.exists():
        p_del = ds.dataset(A_DELIST_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
        if not p_del.empty:
            p_del["dl"] = np.int8(1)
            parts.append(p_del)
    raw = pd.concat(parts, ignore_index=True)
    del parts, p_act
    raw["c6"] = raw["ticker"].astype(str).str[:6]
    raw = raw[raw["c6"].str.startswith(("00", "30", "60", "688", "689"))].copy()
    raw["ds"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw["has_vol"] = (pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0) > 0).astype(np.int8)
    raw = raw.sort_values(["ticker", "ds", "has_vol", "dl"], ascending=[True, True, False, True], kind="mergesort")
    raw = raw.drop_duplicates(["ticker", "ds"], keep="first").reset_index(drop=True)

    cal_full = sorted(raw.loc[(raw["ds"] >= "2021-01-04") & (raw["has_vol"] == 1), "ds"].unique().tolist())
    cal_pre = sorted(raw.loc[raw["ds"] < "2021-01-04", "ds"].unique().tolist())
    cal_all = [d for d in cal_pre if d >= "2020-12-15"] + cal_full
    codes = sorted(raw["c6"].unique().tolist())
    tickers = [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in codes]
    d2i_all = {d: i for i, d in enumerate(cal_all)}
    c2j = {c: j for j, c in enumerate(codes)}
    T_all, N = len(cal_all), len(codes)
    off = len([d for d in cal_pre if d >= "2020-12-15"])

    raw = raw[raw["ds"] >= cal_all[0]].copy()
    ti = raw["ds"].map(d2i_all).fillna(-1).to_numpy(np.int32)
    jj = raw["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    ti, jj = ti[ok], jj[ok]

    op = pd.to_numeric(raw["open"], errors="coerce").to_numpy(np.float64)[ok]
    hi = pd.to_numeric(raw["high"], errors="coerce").to_numpy(np.float64)[ok]
    lo = pd.to_numeric(raw["low"], errors="coerce").to_numpy(np.float64)[ok]
    cl = pd.to_numeric(raw["close"], errors="coerce").to_numpy(np.float64)[ok]
    ac = pd.to_numeric(raw["adj_close"], errors="coerce").to_numpy(np.float64)[ok]
    vl = pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0).to_numpy(np.float64)[ok]
    am = pd.to_numeric(raw["amount"], errors="coerce").fillna(0.0).to_numpy(np.float64)[ok]
    qf = pd.to_numeric(raw["qfq_factor"], errors="coerce").to_numpy(np.float64)[ok]
    del raw

    ht_all = np.zeros((T_all, N), dtype=bool)
    ao_all = np.full((T_all, N), np.nan, dtype=np.float32)
    ah_all = np.full((T_all, N), np.nan, dtype=np.float32)
    al_all = np.full((T_all, N), np.nan, dtype=np.float32)
    ac_all = np.full((T_all, N), np.nan, dtype=np.float32)
    cl_raw_all = np.full((T_all, N), np.nan, dtype=np.float32)
    hi_raw_all = np.full((T_all, N), np.nan, dtype=np.float32)
    lo_raw_all = np.full((T_all, N), np.nan, dtype=np.float32)
    qf_all = np.ones((T_all, N), dtype=np.float32)
    amt_all = np.zeros((T_all, N), dtype=np.float32)

    ok_p = np.isfinite(cl) & (cl > 0) & np.isfinite(op) & (op > 0) & np.isfinite(vl) & (vl > 0)
    ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
    qr = np.where(ok_p & (cl > 0), ac_u / cl, np.nan)
    tp, jp = ti[ok_p], jj[ok_p]
    ht_all[tp, jp] = True
    ao_all[tp, jp] = (op[ok_p] * qr[ok_p]).astype(np.float32)
    ah_all[tp, jp] = (hi[ok_p] * qr[ok_p]).astype(np.float32)
    al_all[tp, jp] = (lo[ok_p] * qr[ok_p]).astype(np.float32)
    ac_all[tp, jp] = ac_u[ok_p].astype(np.float32)
    cl_raw_all[tp, jp] = cl[ok_p].astype(np.float32)
    hi_raw_all[tp, jp] = hi[ok_p].astype(np.float32)
    lo_raw_all[tp, jp] = lo[ok_p].astype(np.float32)
    qf_all[tp, jp] = np.where(np.isfinite(qf[ok_p]) & (qf[ok_p] > 0), qf[ok_p], 1.0 / np.maximum(qr[ok_p], 1e-6)).astype(np.float32)
    amt_all[tp, jp] = (np.nan_to_num(am[ok_p], 0.0) / 1e8).astype(np.float32)

    ac_ff_all = pd.DataFrame(ac_all).ffill().to_numpy(np.float32)
    pac_all = np.full((T_all, N), np.nan, dtype=np.float32)
    pac_all[1:] = ac_ff_all[:-1]

    sf_st = pd.read_parquet(STOCK_PQ, columns=["date", "code6", "is_st"], filters=[("date", "<=", cutoff)])
    sf_st["ds"] = sf_st["date"].astype(str).str[:10]
    sf_st["c6"] = sf_st["code6"].astype(str).str.zfill(6)
    ti_s = sf_st["ds"].map(d2i_all).fillna(-1).to_numpy(np.int32)
    jj_s = sf_st["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (jj_s >= 0)
    st_mat = np.full((T_all, N), np.nan, dtype=np.float32)
    st_mat[ti_s[ok_s], jj_s[ok_s]] = sf_st.loc[ok_s, "is_st"].fillna(False).to_numpy(np.float32)
    del sf_st
    is_st_all = pd.DataFrame(st_mat).ffill().fillna(0.0).to_numpy(np.float32) > 0.5
    del st_mat

    T = len(cal_full)
    cal = np.array(cal_full, dtype="<U10")
    ht, ao, ah, al, ac_ff, pac, amt_yi = ht_all[off:], ao_all[off:], ah_all[off:], al_all[off:], ac_ff_all[off:], pac_all[off:], amt_all[off:]
    is_st = is_st_all[off:]
    cl_raw, hi_raw, lo_raw, qf_m = cl_raw_all[off:], hi_raw_all[off:], lo_raw_all[off:], qf_all[off:]

    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)
    is20 = (board_id >= 2)[None, :]
    date_lt_260706 = (cal < "2026-07-06")[:, None]
    lim = np.where(is_st, np.where(is20, 0.20, np.where(date_lt_260706, 0.05, 0.10)), np.where(is20, 0.20, 0.10)).astype(np.float64)

    ref_pc = pac.astype(np.float64) * qf_m.astype(np.float64)
    zt_px = _round2(ref_pc * (1.0 + lim))
    dt_px = _round2(ref_pc * (1.0 - lim))
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(pac > 0, ao.astype(np.float64) / pac.astype(np.float64) - 1.0, np.nan)
    eq_hl = np.abs(hi_raw.astype(np.float64) - lo_raw.astype(np.float64)) <= np.maximum(hi_raw.astype(np.float64) * 1e-4, 1e-4)

    is_zt = ht & np.isfinite(zt_px) & (cl_raw >= zt_px - 0.005)
    is_dt = ht & np.isfinite(dt_px) & (cl_raw <= dt_px + 0.005)
    is_yizi = is_zt & eq_hl
    is_locked_dt = is_dt & (hi_raw <= dt_px + 0.005)
    ydt_open = eq_hl & (op_ret <= -lim + 0.0025)
    # Red Line #3: exclude unbuyable open yizi (open_ret >= 0.095 for 10cm / >= 0.195 for 20cm or is_yizi & is_zt), keep failed-seal!
    zto_open = np.where(is20, op_ret >= 0.195, op_ret >= 0.095) | (np.isfinite(zt_px) & (op_ret >= lim - 0.0025))
    buyable_open = ht & (~is_st) & (~is_yizi) & (~zto_open) & np.isfinite(ao) & (ao > 0)
    sellable_open = ht & (~ydt_open) & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (op_ret > -lim + 0.0025)

    idx_j = json.loads(IDX_S44_JSON.read_text(encoding="utf-8")).get("sh000300", {})
    c300_s = pd.Series({str(k)[:10]: float(v) for k, v in idx_j.items() if str(k)[:10] <= cutoff})
    c300_c = c300_s.reindex(cal_full).ffill().bfill().to_numpy(np.float64)

    if use_cache:
        np.savez_compressed(CACHE_DIR / f"w1c_px_ao_{tag}.npz", ao=ao)
        np.savez_compressed(CACHE_DIR / f"w1c_px_ac_{tag}.npz", ac_ff=ac_ff, pac=pac)
        np.savez_compressed(
            CACHE_DIR / f"w1c_px_meta_{tag}.npz",
            dates=cal, tickers=np.array(tickers, dtype="<U9"), codes=np.array(codes, dtype="<U6"),
            board_id=board_id, c300_c=c300_c, ht=ht, is_st=is_st,
            is_zt=is_zt, is_yizi=is_yizi, is_dt=is_dt, is_locked_dt=is_locked_dt,
            buyable_open=buyable_open, sellable_open=sellable_open, op_ret=op_ret.astype(np.float32),
        )
    del ht_all, ao_all, ah_all, al_all, ac_all, ac_ff_all, pac_all, amt_all, is_st_all, cl_raw_all, hi_raw_all, lo_raw_all, qf_all
    gc.collect()
    return {
        "dates": cal, "T": T, "N": N,
        "d2i": {str(d): i for i, d in enumerate(cal)},
        "c2m": c2j, "t2m": {t: i for i, t in enumerate(tickers)},
        "codes": np.array(codes, dtype="<U6"), "tickers": np.array(tickers, dtype="<U9"),
        "board_id": board_id, "ao": ao, "ac_ff": ac_ff, "pac": pac, "c300_c": c300_c,
        "ht": ht, "is_st": is_st, "is_zt": is_zt, "is_yizi": is_yizi, "is_dt": is_dt,
        "is_locked_dt": is_locked_dt, "buyable_open": buyable_open, "sellable_open": sellable_open,
        "op_ret": op_ret.astype(np.float32),
    }


def load_exec_px(cutoff: str = "2026-12-10") -> dict[str, Any]:
    tag = cutoff.replace("-", "")
    mt = np.load(CACHE_DIR / f"w1c_px_meta_{tag}.npz", allow_pickle=False)
    ac_f = np.load(CACHE_DIR / f"w1c_px_ac_{tag}.npz", allow_pickle=False)
    ao = np.load(CACHE_DIR / f"w1c_px_ao_{tag}.npz", allow_pickle=False)["ao"]
    dates = mt["dates"].astype("<U10")
    codes = mt["codes"].astype("<U6")
    tickers = mt["tickers"].astype("<U9")
    out = {
        "dates": dates, "T": len(dates), "N": len(codes),
        "d2i": {str(d): i for i, d in enumerate(dates)},
        "c2m": {str(c): i for i, c in enumerate(codes)},
        "t2m": {str(t): i for i, t in enumerate(tickers)},
        "codes": codes, "tickers": tickers, "board_id": mt["board_id"],
        "ao": ao, "ac_ff": ac_f["ac_ff"], "pac": ac_f["pac"], "c300_c": mt["c300_c"],
        "ht": mt["ht"], "is_st": mt["is_st"], "is_zt": mt["is_zt"], "is_yizi": mt["is_yizi"],
        "is_dt": mt["is_dt"], "is_locked_dt": mt["is_locked_dt"],
        "buyable_open": mt["buyable_open"], "sellable_open": mt["sellable_open"], "op_ret": mt["op_ret"],
    }
    mt.close(); ac_f.close()
    return out


def build_mother_pool(px: dict[str, Any], cutoff: str = "2026-12-10", use_cache: bool = True) -> pd.DataFrame:
    """Build strict-PIT unbiased non-BJ non-ST ld>=60 clean mother pool from stock_flow_chip_pit."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = cutoff.replace("-", "")
    cache_p = CACHE_DIR / f"w1c_mother_pool_{tag}.parquet"
    if use_cache and cache_p.exists():
        return pd.read_parquet(cache_p)

    sf_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "amt_yi", "amt_20d_mean",
        "ret", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dist_ma5", "dist_ma20", "dist_ma60",
        "dd_from_20d_high", "real_free_mcap_yi", "float_mv_yi", "turn_pct", "turn_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "lhb_inst_net_yi", "lhb_lasa_buy_pct", "reg_risk_10d", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt",
    ]
    assert not [c for c in sf_cols if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)]
    sf = pd.read_parquet(STOCK_PQ, columns=sf_cols, filters=[("date", ">=", "2021-01-04"), ("date", "<=", cutoff)])
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf[sf["mkt"].isin(["SH10", "SZ10", "20cm"]) & (~sf["is_st"].fillna(True)) & (sf["amt_yi"] > 0)].copy()
    sf = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Strict-PIT causal avm20 & prev_avm20 on active trading rows BEFORE hygiene/ld>=60 cut
    amt_v = sf["amt_yi"].fillna(0.0).to_numpy(np.float64)
    amt20_v = np.maximum(sf["amt_20d_mean"].fillna(0.05).to_numpy(np.float64), 0.05)
    sf["avm20"] = (amt_v / amt20_v).astype(np.float32)
    c6_arr = sf["code6"].to_numpy()
    same_prev = np.concatenate(([False], c6_arr[1:] == c6_arr[:-1]))
    avm_arr = sf["avm20"].to_numpy(np.float32)
    sf["prev_avm20"] = np.where(same_prev, np.roll(avm_arr, 1), np.nan).astype(np.float32)
    r1_arr = sf["ret"].fillna(0.0).to_numpy(np.float32)
    sf["prev_ret1"] = np.where(same_prev, np.roll(r1_arr, 1), np.nan).astype(np.float32)
    zt_arr = sf["is_zt"].fillna(False).to_numpy(np.int8)
    sf["prev_is_zt"] = np.where(same_prev, np.roll(zt_arr, 1), 0).astype(np.int8)

    # Strict-PIT cross-sectional ranks across clean non-BJ, non-ST, listed_days>=60 universe on signal day S
    sf = sf[sf["listed_days"] >= 60].copy()
    sf["rfm_yi"] = np.where(sf["real_free_mcap_yi"].notna() & (sf["real_free_mcap_yi"] >= 1.0), sf["real_free_mcap_yi"], sf["float_mv_yi"]).astype(np.float32)
    sf["amt_pct_rk"] = sf.groupby("date")["amt_yi"].rank(pct=True).astype(np.float32)
    sf["ret20_pct_rk"] = sf.groupby("date")["ret_20d"].rank(pct=True).astype(np.float32)
    sf["rfm_pct_rk"] = sf.groupby("date")["rfm_yi"].rank(pct=True).astype(np.float32)
    mkt_amt_s = sf.groupby("date")["amt_yi"].transform("sum").clip(lower=100.0)
    sf["abps"] = (sf["amt_yi"] / mkt_amt_s * 1e4).astype(np.float32)

    # Hygiene gate on S (reg_risk_10d == 0, zdjk_active == 0, tox_90d == 0)
    sf = sf[
        (sf["reg_risk_10d"].fillna(0) == 0)
        & (~sf["zdjk_active"].fillna(True))
        & (~sf["tox_90d"].fillna(True))
    ].copy()
    sf = sf.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)

    # Attach px indices & causal T+1 09:25 execution info
    d2i, c2j = px["d2i"], px["c2m"]
    dates_px = px["dates"]
    T = int(px["T"])
    sig_ti = sf["date"].map(d2i).fillna(-1).to_numpy(np.int32)
    jj = sf["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok_idx = (sig_ti >= 0) & (jj >= 0)
    sf = sf.loc[ok_idx].reset_index(drop=True)
    sig_ti, jj = sig_ti[ok_idx], jj[ok_idx]
    sf["sig_ti"] = sig_ti
    sf["j"] = jj
    sf["is_20cm"] = (sf["mkt"] == "20cm").astype(np.int8)

    ent_t = sig_ti + 1
    in_b = ent_t < T
    et_s = np.minimum(ent_t, T - 1)
    op_ret_e = np.where(in_b, px["op_ret"][et_s, jj], np.nan).astype(np.float32)
    buy_o = in_b & px["buyable_open"][et_s, jj]

    # Strict <= T+1 09:25 CNINFO toxic notices (?mode=ro&uri=True)
    req_c6 = set(sf["code6"].unique().tolist())
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    tx = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? "
        "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con, params=(cutoff,),
    )
    con.close()
    tx["c6"] = tx["sec_code"].astype(str).str[:6].str.zfill(6)
    tx = tx[tx["c6"].isin(req_c6) & tx["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tx["pub_dt"] = tx["pub_datetime_cst"].astype(str).str[:10]
    tx["pub_hm"] = tx["pub_datetime_cst"].astype(str).str[11:16]
    tx["eff"] = np.where(tx["pub_hm"] <= "09:25", tx["pub_dt"], pd.to_datetime(tx["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tx["eff_d"] = _to_days(tx["eff"])
    tx_by_c = {c: np.sort(g["eff_d"].to_numpy(np.int32)) for c, g in tx.groupby("c6", sort=False)}
    del tx

    next_fb = (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    t1_ord = _to_days(np.where(in_b, dates_px[et_s], next_fb))
    tox_t1 = np.zeros(len(sf), dtype=np.int8)
    c6_s = sf["code6"].to_numpy()
    for cs, r_idx in pd.Series(np.arange(len(sf), dtype=np.int32)).groupby(pd.Series(c6_s), sort=False):
        ev = tx_by_c.get(str(cs))
        if ev is not None:
            idx_a = r_idx.to_numpy(np.int32)
            tq = t1_ord[idx_a]
            tox_t1[idx_a] = (np.searchsorted(ev, tq, side="right") > np.searchsorted(ev, tq - 90, side="right")).astype(np.int8)

    sf["tox_90d_t1_0925"] = tox_t1
    sf["buyable_t1o"] = (buy_o & (tox_t1 == 0)).astype(np.int8)
    sf["t1_open_ret"] = op_ret_e
    sf["t1_open_gap_pct"] = np.where(np.isfinite(op_ret_e), np.round(op_ret_e * 100.0, 2), np.nan).astype(np.float32)

    # Attach market breadth known at S 15:00 (date == S -> adv_pct!)
    bd = pd.read_parquet(BREADTH_PQ, columns=["date", "adv_pct", "zt_cnt", "dt_cnt", "mkt_amt_ratio_20d"], filters=[("date", "<=", cutoff)])
    bd["date"] = bd["date"].astype(str).str[:10]
    sf = sf.merge(bd.drop_duplicates("date"), on="date", how="left")

    # Attach SW1/SW2 & SW2 Track4 (ZERO fwd_* columns!)
    tm = pd.read_parquet(THEME_PQ, columns=["code6", "sw1", "sw2"])
    tm["code6"] = tm["code6"].astype(str).str.zfill(6)
    sf = sf.merge(tm.drop_duplicates("code6"), on="code6", how="left")
    sf["sw1"] = sf["sw1"].fillna("未知")
    sf["sw2"] = sf["sw2"].fillna("未知")

    mr = pd.read_parquet(
        MAINLINE_PQ,
        columns=["trade_date", "theme_layer", "theme_name", "score_track4_reflex", "F_rel_strength_1d"],
        filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SW2")],
    )
    mr["date"] = mr["trade_date"].astype(str).str[:10]
    mr["sw2"] = mr["theme_name"].astype(str)
    mr = mr.sort_values(["date", "sw2"]).drop_duplicates(["date", "sw2"])
    mr["sw2_rk_t4"] = mr.groupby("date")["score_track4_reflex"].rank(ascending=False, method="min").astype(np.float32)
    sf = sf.merge(mr[["date", "sw2", "score_track4_reflex", "sw2_rk_t4"]], on=["date", "sw2"], how="left")
    sf = sf.rename(columns={"score_track4_reflex": "sw2_t4"})

    bad = [c for c in sf.columns if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)]
    assert not bad, f"FORBIDDEN COLS: {bad}"
    if use_cache:
        sf.to_parquet(cache_p, index=False, compression="zstd")
    return sf
