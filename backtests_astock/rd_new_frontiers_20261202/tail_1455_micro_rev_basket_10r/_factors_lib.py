#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""D1-D5 strictly PIT factor library (140 factors) for Tail 14:55 Micro-Reversal Basket."""
from __future__ import annotations

import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def _pct(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float32)
    out[k:] = (arr[k:] / np.maximum(arr[:-k], 1e-6) - 1.0).astype(np.float32)
    return out


def _shift(arr: np.ndarray, k: int, fill=np.nan) -> np.ndarray:
    out = np.full_like(arr, fill, dtype=np.float32)
    if k < len(arr):
        out[k:] = arr[:-k]
    return out


def _rmean(arr: np.ndarray, w: int, mp: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=mp).mean().to_numpy(dtype=np.float32)


def _rstd(arr: np.ndarray, w: int, mp: int = 3) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=mp).std().to_numpy(dtype=np.float32)


def _rsum(arr: np.ndarray, w: int, mp: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=mp).sum().to_numpy(dtype=np.float32)


def _rmax(arr: np.ndarray, w: int, mp: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=mp).max().to_numpy(dtype=np.float32)


def _rmin(arr: np.ndarray, w: int, mp: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=mp).min().to_numpy(dtype=np.float32)


def _cs_rank(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        idx = np.flatnonzero(mask[t] & np.isfinite(arr[t]))
        if len(idx) > 5:
            ranks = pd.Series(arr[t, idx]).rank(pct=True).to_numpy(dtype=np.float32)
            out[t, idx] = ranks
    return out


def compute_d1_to_d5(d: dict[str, Any], a: dict[str, Any], emit: Callable[[str, str, np.ndarray], None]) -> dict[str, np.ndarray]:
    ht = d["has_trade"]
    ac, ao, ah, al = d["adj_close_ff"], d["adj_open"], d["adj_high"], d["adj_low"]
    oraw, hraw, lraw, craw = d["open_raw"], d["high_raw"], d["low_raw"], d["close_raw"]
    amt = np.where(ht, d["amt"], np.nan).astype(np.float32)
    vol = np.where(ht, d["vol"], np.nan).astype(np.float32)
    turn = np.where(ht, d["turn_pct"], np.nan).astype(np.float32)
    r1 = np.where(ht, d["ret1"], np.nan).astype(np.float32)
    ogap = np.where(ht, d["open_gap"], np.nan).astype(np.float32)
    oc = np.where(ht & (oraw > 0), craw / oraw - 1.0, np.nan).astype(np.float32)
    rng = np.maximum(hraw - lraw, 1e-6)
    clv = np.where(ht, (craw - lraw) / rng, np.nan).astype(np.float32)
    lsh = np.where(ht, (np.minimum(oraw, craw) - lraw) / rng, np.nan).astype(np.float32)
    ush = np.where(ht, (hraw - np.maximum(oraw, craw)) / rng, np.nan).astype(np.float32)
    body = np.where(ht, (craw - oraw) / rng, np.nan).astype(np.float32)
    amp = np.where(ht & (d["prev_adj_c"] > 0), (ah - al) / d["prev_adj_c"], np.nan).astype(np.float32)

    r2, r3, r4, r5, r10, r20, r60 = _pct(ac, 2), _pct(ac, 3), _pct(ac, 4), _pct(ac, 5), _pct(ac, 10), _pct(ac, 20), _pct(ac, 60)
    r1_l1, r1_l2 = _shift(r1, 1), _shift(r1, 2)
    oc_l1, ogap_l1 = _shift(oc, 1), _shift(ogap, 1)
    r2_l1 = _shift(r2, 1)
    r3_ex1 = np.where(np.isfinite(r3) & np.isfinite(r1), (1.0 + r3) / np.maximum(1.0 + r1, 0.2) - 1.0, np.nan).astype(np.float32)
    r5_ex1 = np.where(np.isfinite(r5) & np.isfinite(r1), (1.0 + r5) / np.maximum(1.0 + r1, 0.2) - 1.0, np.nan).astype(np.float32)
    r10_ex3 = np.where(np.isfinite(r10) & np.isfinite(r3), (1.0 + r10) / np.maximum(1.0 + r3, 0.2) - 1.0, np.nan).astype(np.float32)
    oc_sum3, ogap_sum3 = _rsum(oc, 3, 2), _rsum(ogap, 3, 2)
    oc_sum5, ogap_sum5 = _rsum(oc, 5, 3), _rsum(ogap, 5, 3)

    # Down/Up streaks & high-open drop
    dn_str = np.zeros_like(r1, dtype=np.float32)
    up_str = np.zeros_like(r1, dtype=np.float32)
    cd, cu = np.zeros(d["N"], dtype=np.float32), np.zeros(d["N"], dtype=np.float32)
    for t in range(d["T"]):
        cd = np.where(ht[t] & np.isfinite(r1[t]) & (r1[t] < 0), cd + 1.0, 0.0)
        cu = np.where(ht[t] & np.isfinite(r1[t]) & (r1[t] > 0), cu + 1.0, 0.0)
        dn_str[t], up_str[t] = cd, cu
    prev_zt_5d = _rsum(d["is_zt"].astype(np.float32), 5, 1)
    prev_zt_10d = _rsum(d["is_zt"].astype(np.float32), 10, 1)
    prev_dt_10d = _rsum(d["is_dt"].astype(np.float32), 10, 1)

    # D1 (30 factors)
    d1_map = {
        "d1_ret1": r1, "d1_ret2": r2, "d1_ret3": r3, "d1_ret4": r4, "d1_ret5": r5, "d1_ret10": r10,
        "d1_ret1_lag1": r1_l1, "d1_ret1_lag2": r1_l2, "d1_ret2_lag1": r2_l1,
        "d1_ret3_ex1": r3_ex1, "d1_ret5_ex1": r5_ex1, "d1_ret10_ex3": r10_ex3,
        "d1_open_gap": ogap, "d1_open_gap_lag1": ogap_l1, "d1_oc_ret": oc, "d1_oc_ret_lag1": oc_l1,
        "d1_oc_minus_gap": oc - ogap, "d1_oc_sum3": oc_sum3, "d1_ogap_sum3": ogap_sum3,
        "d1_oc_sum5": oc_sum5, "d1_ogap_sum5": ogap_sum5, "d1_clv": clv, "d1_clv_ma3": _rmean(clv, 3, 2),
        "d1_lsh": lsh, "d1_lsh_ma3": _rmean(lsh, 3, 2), "d1_ush": ush, "d1_body": body,
        "d1_high_drop": np.where(ht & (ah > 0), ac / ah - 1.0, np.nan).astype(np.float32),
        "d1_low_rebound": np.where(ht & (al > 0), ac / al - 1.0, np.nan).astype(np.float32),
        "d1_dn_streak": dn_str,
    }
    for k, v in d1_map.items():
        emit(k, "D1_rev_intraday", v)

    # D2: Volatility & Volume/Liquidity (30 factors)
    amt_m5, amt_m20, amt_m60 = _rmean(amt, 5, 2), _rmean(amt, 20, 5), _rmean(amt, 60, 10)
    vol_m5, vol_m20 = _rmean(vol, 5, 2), _rmean(vol, 20, 5)
    turn_m5, turn_m20 = _rmean(turn, 5, 2), _rmean(turn, 20, 5)
    std5, std10, std20, std60 = _rstd(r1, 5, 3), _rstd(r1, 10, 5), _rstd(r1, 20, 10), _rstd(r1, 60, 20)
    amp_m5, amp_m20 = _rmean(amp, 5, 2), _rmean(amp, 20, 5)
    illiq = np.abs(r1) / np.maximum(amt / 1e8, 0.01)
    illiq5, illiq20 = _rmean(illiq, 5, 2), _rmean(illiq, 20, 5)
    dn_vol = np.where(r1 < 0, vol, 0.0)
    up_vol = np.where(r1 > 0, vol, 0.0)
    dn_vol_share5 = _rsum(dn_vol, 5, 2) / np.maximum(_rsum(vol, 5, 2), 1.0)
    up_vol_share5 = _rsum(up_vol, 5, 2) / np.maximum(_rsum(vol, 5, 2), 1.0)
    pv_corr10 = pd.DataFrame(r1).rolling(10, min_periods=5).corr(pd.DataFrame(turn)).to_numpy(dtype=np.float32)
    pv_corr20 = pd.DataFrame(r1).rolling(20, min_periods=10).corr(pd.DataFrame(turn)).to_numpy(dtype=np.float32)
    pos_r_cnt10 = _rsum((r1 > 0).astype(np.float32), 10, 5)
    d2_map = {
        "d2_log_amt_t": np.log1p(np.maximum(amt / 1e8, 0.0)).astype(np.float32),
        "d2_amt_ratio_5": amt / np.maximum(amt_m5, 1.0), "d2_amt_ratio_20": amt / np.maximum(amt_m20, 1.0),
        "d2_amt_ratio_60": amt / np.maximum(amt_m60, 1.0), "d2_amt_5v20": amt_m5 / np.maximum(amt_m20, 1.0),
        "d2_amt_5v60": amt_m5 / np.maximum(amt_m60, 1.0), "d2_vol_ratio_5": vol / np.maximum(vol_m5, 1.0),
        "d2_vol_ratio_20": vol / np.maximum(vol_m20, 1.0), "d2_vol_lag1_ratio": _shift(vol, 1) / np.maximum(vol_m20, 1.0),
        "d2_turn_pct_t": turn, "d2_turn_ma5": turn_m5, "d2_turn_ma20": turn_m20,
        "d2_turn_ratio_5": turn / np.maximum(turn_m5, 0.01), "d2_turn_ratio_20": turn / np.maximum(turn_m20, 0.01),
        "d2_turn_z20": (turn - turn_m20) / np.maximum(_rstd(turn, 20, 5), 0.05),
        "d2_amp_t": amp, "d2_amp_ma5": amp_m5, "d2_amp_ma20": amp_m20,
        "d2_amp_ratio_5v20": amp_m5 / np.maximum(amp_m20, 1e-4), "d2_amp_shock": amp / np.maximum(amp_m20, 1e-4),
        "d2_std_5": std5, "d2_std_10": std10, "d2_std_20": std20, "d2_std_60": std60,
        "d2_vol_regime_5v20": std5 / np.maximum(std20, 1e-4), "d2_illiq_t": illiq,
        "d2_illiq_5": illiq5, "d2_illiq_20": illiq20, "d2_dn_vol_share5": dn_vol_share5, "d2_pv_corr20": pv_corr20,
    }
    for k, v in d2_map.items():
        emit(k, "D2_vol_liq", v)

    # D3: Chip position & MA deviation (26 factors)
    ma5, ma10, ma20, ma60, ma120 = _rmean(ac, 5, 3), _rmean(ac, 10, 5), _rmean(ac, 20, 10), _rmean(ac, 60, 20), _rmean(ac, 120, 40)
    hi10, lo10 = _rmax(ah, 10, 3), _rmin(al, 10, 3)
    hi20, lo20 = _rmax(ah, 20, 5), _rmin(al, 20, 5)
    hi60, lo60 = _rmax(ah, 60, 10), _rmin(al, 60, 10)
    hi120, lo120 = _rmax(ah, 120, 20), _rmin(al, 120, 20)
    vwap_t = np.where(ht & (vol > 0), amt / vol / np.maximum(d["qfq"], 1e-6), ac).astype(np.float32)
    vwap20 = _rsum(amt, 20, 5) / np.maximum(_rsum(vol * d["qfq"], 20, 5), 1.0)
    d3_map = {
        "d3_dist_ma5": ac / np.maximum(ma5, 1e-6) - 1.0, "d3_dist_ma10": ac / np.maximum(ma10, 1e-6) - 1.0,
        "d3_dist_ma20": ac / np.maximum(ma20, 1e-6) - 1.0, "d3_dist_ma60": ac / np.maximum(ma60, 1e-6) - 1.0,
        "d3_dist_ma120": ac / np.maximum(ma120, 1e-6) - 1.0, "d3_ma5_v_ma20": ma5 / np.maximum(ma20, 1e-6) - 1.0,
        "d3_ma10_v_ma60": ma10 / np.maximum(ma60, 1e-6) - 1.0, "d3_ma20_v_ma120": ma20 / np.maximum(ma120, 1e-6) - 1.0,
        "d3_ma5_slope3": ma5 / np.maximum(_shift(ma5, 3), 1e-6) - 1.0, "d3_ma20_slope5": ma20 / np.maximum(_shift(ma20, 5), 1e-6) - 1.0,
        "d3_pos10": (ac - lo10) / np.maximum(hi10 - lo10, 1e-6), "d3_pos20": (ac - lo20) / np.maximum(hi20 - lo20, 1e-6),
        "d3_pos60": (ac - lo60) / np.maximum(hi60 - lo60, 1e-6), "d3_pos120": (ac - lo120) / np.maximum(hi120 - lo120, 1e-6),
        "d3_dd_hi10": ac / np.maximum(hi10, 1e-6) - 1.0, "d3_dd_hi20": ac / np.maximum(hi20, 1e-6) - 1.0,
        "d3_dd_hi60": ac / np.maximum(hi60, 1e-6) - 1.0, "d3_dd_hi120": ac / np.maximum(hi120, 1e-6) - 1.0,
        "d3_reb_lo20": ac / np.maximum(lo20, 1e-6) - 1.0, "d3_reb_lo60": ac / np.maximum(lo60, 1e-6) - 1.0,
        "d3_ret20": r20, "d3_ret60": r60, "d3_vwap_dev_t": np.where(ht & (vwap_t > 0), ac / vwap_t - 1.0, 0.0).astype(np.float32),
        "d3_vwap20_dev": np.where(vwap20 > 0, ac / vwap20 - 1.0, 0.0).astype(np.float32),
        "d3_prev_zt_5d": prev_zt_5d, "d3_prev_zt_10d": prev_zt_10d,
    }
    for k, v in d3_map.items():
        emit(k, "D3_chip_ma", v)

    # D4: MV / Valuation / Fundamentals / Margin (28 factors)
    fmv, tmv = d["float_mv"], d["total_mv"]
    pe, pb, ps = d["pe_ttm"], d["pb_mrq"], d["ps_ttm"]
    rzye, rzmre, rzjme, rqye, rzyezb = a["rzye_yi"], a["rzmre_yi"], a["rzjme_yi"], a["rqye_yi"], a["rzyezb"]
    rzjme_3d, rzjme_5d = _rsum(rzjme, 3, 1), _rsum(rzjme, 5, 1)
    d4_map = {
        "d4_log_float_mv": np.log1p(np.maximum(fmv, 0.0)).astype(np.float32),
        "d4_log_total_mv": np.log1p(np.maximum(tmv, 0.0)).astype(np.float32),
        "d4_float_ratio": fmv / np.maximum(tmv, 1.0),
        "d4_ep_ttm": np.where(np.isfinite(pe) & (np.abs(pe) > 0.1), 1.0 / pe, 0.0).astype(np.float32),
        "d4_bp_mrq": np.where(np.isfinite(pb) & (np.abs(pb) > 0.05), 1.0 / pb, 0.0).astype(np.float32),
        "d4_sp_ttm": np.where(np.isfinite(ps) & (np.abs(ps) > 0.05), 1.0 / ps, 0.0).astype(np.float32),
        "d4_pe_log": np.log1p(np.clip(pe, 0.0, 500.0)).astype(np.float32),
        "d4_pb_log": np.log1p(np.clip(pb, 0.0, 100.0)).astype(np.float32),
        "d4_is_profit": (pe > 0).astype(np.float32),
        "d4_roe_pit": np.clip(a["roe_pit"], -100.0, 100.0), "d4_ystz_pit": np.clip(a["ystz_pit"], -100.0, 500.0),
        "d4_sjltz_pit": np.clip(a["sjltz_pit"], -200.0, 500.0), "d4_xsmll_pit": np.clip(a["xsmll_pit"], -50.0, 100.0),
        "d4_mgjyxjje_pit": np.clip(a["mgjyxjje_pit"], -10.0, 20.0),
        "d4_pre_bull_30d": a["pre_bull_30d"], "d4_pre_bear_30d": a["pre_bear_30d"],
        "d4_has_margin": (np.isfinite(rzye) & (rzye > 0)).astype(np.float32),
        "d4_rzye_mv_ratio": np.where(fmv > 0, rzye / fmv, 0.0).astype(np.float32),
        "d4_rzyezb": np.where(np.isfinite(rzyezb), rzyezb, 0.0).astype(np.float32),
        "d4_rzjme_amt_1d": np.where(amt > 0, rzjme * 1e8 / amt, 0.0).astype(np.float32),
        "d4_rzjme_amt_3d": np.where(amt_m5 > 0, rzjme_3d * 1e8 / (amt_m5 * 3.0), 0.0).astype(np.float32),
        "d4_rzjme_amt_5d": np.where(amt_m5 > 0, rzjme_5d * 1e8 / (amt_m5 * 5.0), 0.0).astype(np.float32),
        "d4_rzmre_amt_share": np.where(amt > 0, rzmre * 1e8 / amt, 0.0).astype(np.float32),
        "d4_rzye_chg_5d": np.where(_shift(rzye, 5) > 0, rzye / _shift(rzye, 5) - 1.0, 0.0).astype(np.float32),
        "d4_rzye_chg_20d": np.where(_shift(rzye, 20) > 0, rzye / _shift(rzye, 20) - 1.0, 0.0).astype(np.float32),
        "d4_rq_rzye_ratio": np.where(rzye > 0, rqye / rzye, 0.0).astype(np.float32),
        "d4_days_listed_log": np.log1p(np.maximum(d["days_listed"], 0)).astype(np.float32),
        "d4_is_20cm": d["is_20_mat"].astype(np.float32),
    }
    for k, v in d4_map.items():
        emit(k, "D4_mv_val_margin", v)

    # D5: Sector & SW2 Relative Strength (26 factors)
    sw2 = np.clip(a["sw2"], 0, a["sw2_ew"].shape[1] - 1)
    def map_sw(mat: np.ndarray) -> np.ndarray:
        return np.take_along_axis(mat, sw2, axis=1)
    sw_ew, sw_r3, sw_r5, sw_r10 = map_sw(a["sw2_ew"]), map_sw(a["sw2_r3"]), map_sw(a["sw2_r5"]), map_sw(a["sw2_r10"])
    sw_up, sw_disp, sw_zt, sw_zt5 = map_sw(a["sw2_up"]), map_sw(a["sw2_disp"]), map_sw(a["sw2_zt"]), map_sw(a["sw2_zt5"])
    sw_n, sw_rk5 = map_sw(a["sw2_n"]).astype(np.float32), map_sw(a["sw2_rank_r5"]).astype(np.float32)
    csi_c = d["csi300_c"]
    csi_r1, csi_r3, csi_r5 = _pct(csi_c, 1)[:, None], _pct(csi_c, 3)[:, None], _pct(csi_c, 5)[:, None]
    d5_map = {
        "d5_sw2_ew_1d": sw_ew, "d5_sw2_r3": sw_r3, "d5_sw2_r5": sw_r5, "d5_sw2_r10": sw_r10,
        "d5_sw2_ex_csi_1d": sw_ew - csi_r1, "d5_sw2_ex_csi_3d": sw_r3 - csi_r3, "d5_sw2_ex_csi_5d": sw_r5 - csi_r5,
        "d5_rel_sw2_1d": r1 - sw_ew, "d5_rel_sw2_3d": r3 - sw_r3, "d5_rel_sw2_5d": r5 - sw_r5, "d5_rel_sw2_10d": r10 - sw_r10,
        "d5_rel_sw2_1d_lag1": _shift(r1 - sw_ew, 1), "d5_rel_sw2_2d": r2 - (sw_ew + _shift(sw_ew, 1)),
        "d5_rel_sw2_z": (r1 - sw_ew) / np.maximum(sw_disp, 0.005),
        "d5_sw2_up_ratio": sw_up, "d5_sw2_up_ma3": _rmean(sw_up, 3, 1), "d5_sw2_disp": sw_disp,
        "d5_sw2_zt_cnt": sw_zt, "d5_sw2_zt_5d": sw_zt5, "d5_sw2_zt_rate": sw_zt / np.maximum(sw_n, 1.0),
        "d5_sw2_rank_r5": sw_rk5, "d5_sw2_is_top10": (sw_rk5 <= 10).astype(np.float32),
        "d5_sw2_r5_minus_r10": sw_r5 - sw_r10, "d5_sw2_mom_accel": sw_ew - sw_r5 / 5.0,
        "d5_rel_csi_1d": r1 - csi_r1, "d5_rel_csi_5d": r5 - csi_r5,
    }
    for k, v in d5_map.items():
        emit(k, "D5_sector_sw2", v)

    return {
        "r1": r1, "r2": r2, "r3": r3, "r5": r5, "r10": r10, "r20": r20,
        "ogap": ogap, "oc": oc, "clv": clv, "lsh": lsh, "ush": ush, "amp": amp,
        "amt": amt, "turn": turn, "amt_m5": amt_m5, "amt_m20": amt_m20, "vol_m20": vol_m20,
        "std5": std5, "std20": std20, "ma20": ma20, "illiq5": illiq5, "dn_str": dn_str,
        "prev_zt_5d": prev_zt_5d, "prev_dt_10d": prev_dt_10d, "pos_r_cnt10": pos_r_cnt10,
        "sw_r3": sw_r3, "sw_r5": sw_r5, "sw_ew": sw_ew, "sw_zt5": sw_zt5,
        "rel_sw2_1d": r1 - sw_ew, "rel_sw2_3d": r3 - sw_r3, "rel_sw2_5d": r5 - sw_r5,
        "dist_ma20": d3_map["d3_dist_ma20"], "pos60": d3_map["d3_pos60"], "fmv": fmv,
        "rzjme_3d": rzjme_3d, "pv_corr10": pv_corr10, "up_vol_share5": up_vol_share5, "dn_vol_share5": dn_vol_share5,
    }
