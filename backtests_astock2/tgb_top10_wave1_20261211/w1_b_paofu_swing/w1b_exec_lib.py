#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
CACHE_DIR = OUT_DIR / "_cache"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
IDX_S44_JSON = ROOT / "sim-portfolio/scripts/s44_index_klines_cache.json"

CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def build_exec_px(cutoff: str = "2026-12-10") -> dict[str, Any]:
    """Build causal execution price matrices (2021-01-04..cutoff) from a_daily + a_delisted_daily."""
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
    last_pre = cal_pre[-1] if cal_pre else "2020-12-31"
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

    # PIT is_st from stock_flow_chip_pit (forward-filled across halted days)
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
    ht = ht_all[off:]
    ao = ao_all[off:]
    ah = ah_all[off:]
    al = al_all[off:]
    ac_ff = ac_ff_all[off:]
    pac = pac_all[off:]
    amt_yi = amt_all[off:]
    is_st = is_st_all[off:]
    cl_raw = cl_raw_all[off:]
    hi_raw = hi_raw_all[off:]
    lo_raw = lo_raw_all[off:]
    qf_m = qf_all[off:]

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
    zto_open = np.isfinite(zt_px) & ((op_ret >= lim - 0.0025) | (is20 & (op_ret >= 0.195)))
    buyable_open = ht & (~is_st) & (~is_yizi) & (~zto_open) & np.isfinite(ao) & (ao > 0)
    sellable_open = ht & (~ydt_open) & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (op_ret > -lim + 0.0025)

    idx_j = json.loads(IDX_S44_JSON.read_text(encoding="utf-8")).get("sh000300", {})
    c300_s = pd.Series({str(k)[:10]: float(v) for k, v in idx_j.items() if str(k)[:10] <= cutoff})
    c300_c = c300_s.reindex(cal_full).ffill().bfill().to_numpy(np.float64)

    del ht_all, ao_all, ah_all, al_all, ac_all, ac_ff_all, pac_all, amt_all, is_st_all, cl_raw_all, hi_raw_all, lo_raw_all, qf_all
    gc.collect()
    return {
        "dates": cal, "T": T, "N": N,
        "d2i": {str(d): i for i, d in enumerate(cal)},
        "c2m": c2j, "t2m": {t: i for i, t in enumerate(tickers)},
        "codes": np.array(codes, dtype="<U6"), "tickers": np.array(tickers, dtype="<U9"),
        "board_id": board_id,
        "ht": ht, "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac,
        "amt_yi": amt_yi, "c300_c": c300_c, "is_st": is_st,
        "is_zt": is_zt, "is_yizi": is_yizi, "is_dt": is_dt, "is_locked_dt": is_locked_dt,
        "buyable_open": buyable_open, "sellable_open": sellable_open,
        "op_ret": op_ret.astype(np.float32),
    }


def trace_swing_trade(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int,
    exit_mode: str, cut_thr: float = -0.01, c_buy: float = 0.00125, c_sell: float = 0.00175,
) -> tuple[int, np.ndarray, float, str]:
    """Causal daily MTM return trace for D1/D2/D3/D5 or ASYM_D3/ASYM_D5 exits with limit-down deferral."""
    ht, ao, ac_ff, pac = px["ht"], px["ao"], px["ac_ff"], px["pac"]
    is_dt, sell_o = px["is_dt"], px["sellable_open"]
    px_in = float(ao[ent_t, m])
    base_hold = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[exit_mode]
    tgt_t = min(ent_t + base_hold, i1_cut)
    use_asym = exit_mode.startswith("ASYM_")

    last_ac, prev_eq = px_in, 1.0
    d_list: list[float] = []
    defer_open = False
    ex_t, ex_px, reason = i1_cut, px_in, "EOD"

    for d in range(ent_t, i1_cut + 1):
        # 1. Deferred exit from prior DT/halt OR T+1 weak open check
        if defer_open and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t, reason = d, "DEFER_OPEN"
            break
        if use_asym and (d == ent_t + 1) and ht[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0 and np.isfinite(pac[d, m]) and pac[d, m] > 0:
            n1_op = float(ao[d, m]) / float(pac[d, m]) - 1.0
            if n1_op < cut_thr:
                if sell_o[d, m]:
                    ex_px = float(ao[d, m])
                    end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                    d_list.append(end_eq / prev_eq - 1.0)
                    ex_t, reason = d, "ASYM_N1_CUT"
                    break
                defer_open = True

        # 2. Daily close mark-to-market
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq

        # 3. Close exit check
        if d == i1_cut:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t, reason = i1_cut, "END_CUT"
            break
        if defer_open:
            continue
        if d >= tgt_t:
            if ht[d, m] and (not is_dt[d, m]) and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0:
                ex_px = cur_ac
                end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
                ex_t, reason = d, ("TGT_CLOSE" if d == tgt_t else "DEFER_CLOSE")
                break
            defer_open = True

    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r, reason
