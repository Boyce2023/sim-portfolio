#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_features.py — Strictly causal (<= cutoff) youzi crash, wave duration & divergence features."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204")
for _p in (str(THIS_DIR), str(FINAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_final_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, DATA_DIR, E0_EXIT, IS_HI, IS_LO, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, build_final_context, build_l45_queue, build_paired_inputs_l45,
    calc_fee_rates, eval_paired_diff_l43, rss_mb, score_l41_scheme, slice_d15_metrics,
)

ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
THEME_MASTER_PQ = DATA_DIR / "local_stock_theme_master.parquet"
STOCK_FLOW_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _load_turn_pct_mat(px: dict[str, Any], cutoff: str) -> np.ndarray:
    T, N = int(px["T"]), int(px["N"])
    turn = np.zeros((T, N), dtype=np.float32)
    sf = pd.read_parquet(
        STOCK_FLOW_PQ, columns=["date", "code6", "turn_pct"], filters=[("date", "<=", cutoff)]
    )
    d2i, c2m = px["d2i"], px["c2m"]
    ti = sf["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    jj = sf["code6"].astype(str).str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    vals = np.nan_to_num(sf["turn_pct"].to_numpy(np.float32), nan=0.0)
    turn[ti[ok], jj[ok]] = vals[ok]
    return turn


def _load_zt_lianban_mat(px: dict[str, Any], cutoff: str) -> np.ndarray:
    T, N = int(px["T"]), int(px["N"])
    zt_b = np.zeros((T, N), dtype=np.int16)
    if not ZT_DB.exists():
        return zt_b
    con = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    df_z = pd.read_sql_query(
        "SELECT trade_date, sec_code, board_count, continuous_plate_tag FROM zt_micro_tape WHERE trade_date <= ?",
        con, params=(cutoff,),
    )
    con.close()
    lb = df_z["continuous_plate_tag"].astype(str).str.contains("连板")
    df_z = df_z[lb].copy()
    d2i, c2m = px["d2i"], px["c2m"]
    ti = df_z["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    jj = df_z["sec_code"].astype(str).str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    bc = np.nan_to_num(df_z["board_count"].to_numpy(np.int16), nan=0)
    zt_b[ti[ok], jj[ok]] = np.maximum(zt_b[ti[ok], jj[ok]], bc[ok])
    return zt_b


def _build_fine_theme_mat(
    px: dict[str, Any], sw2_idx: np.ndarray, sw2_list: np.ndarray, sw2_unk: int,
) -> tuple[np.ndarray, int, list[str]]:
    T, N = int(px["T"]), int(px["N"])
    tm = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "primary_theme"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    c6_pt = dict(zip(tm["c6"], tm["primary_theme"].fillna("").astype(str)))

    pt_vals = sorted({v for v in c6_pt.values() if v and v != "未知"} | {f"SW2_{s}" for s in sw2_list})
    ft_to_k = {v: i for i, v in enumerate(pt_vals)}
    ft_mat = np.full((T, N), -1, dtype=np.int16)

    codes = [str(c).zfill(6) for c in px["codes"]]
    for j, c6 in enumerate(codes):
        pt = c6_pt.get(c6, "")
        if pt and pt != "未知":
            ft_mat[:, j] = ft_to_k[pt]
        else:
            sk = sw2_idx[:, j]
            ok = (sk >= 0) & (sk != sw2_unk)
            if ok.any():
                for t_i in np.flatnonzero(ok):
                    ft_mat[t_i, j] = ft_to_k[f"SW2_{sw2_list[sk[t_i]]}"]
    return ft_mat, len(pt_vals), pt_vals


def _build_group_counts(flag: np.ndarray, grp_mat: np.ndarray, K: int, unk_k: int) -> np.ndarray:
    T = flag.shape[0]
    cnt = np.zeros((T, K), dtype=np.int16)
    for t in range(T):
        js = np.flatnonzero(flag[t])
        if not len(js):
            continue
        ks = grp_mat[t, js]
        ok = (ks >= 0) & (ks != unk_k)
        if ok.any():
            cnt[t] = np.bincount(ks[ok], minlength=K).astype(np.int16)
    return cnt


def build_youzi_and_div_ctx(ctx: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal <= cutoff matrices for Group A (youzi crash / wave / divergence) & Group B."""
    b = ctx["b"]
    px, ctx43 = b["px"], b["ctx43"]
    T, N = int(px["T"]), int(px["N"])
    ht, is_st = px["ht"], px["is_st"]
    ac, ao, ah, pac = px["ac_ff"], px["ao"], px["ah"], px["pac"]
    amt_yi = px["amt_yi"]
    sw2_idx, sw2_list, sw2_unk, K2 = ctx43["stock_sw2"], ctx43["sw2_list"], int(ctx43["unk_k"]), int(ctx43["K2"])

    turn_pct = _load_turn_pct_mat(px, cutoff)
    zt_lb = _load_zt_lianban_mat(px, cutoff)
    ft_idx, KF, _ = _build_fine_theme_mat(px, sw2_idx, sw2_list, sw2_unk)

    valid_px = ht & (~is_st) & (pac > 0) & (ac > 0) & np.isfinite(ac) & np.isfinite(pac)
    is20 = (px["board_id"] >= 2)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where(valid_px, ac / pac - 1.0, np.nan).astype(np.float32)
        open_ret = np.where(valid_px & (ao > 0), ao / pac - 1.0, np.nan).astype(np.float32)
        high_ret = np.where(valid_px & (ah > 0), ah / pac - 1.0, np.nan).astype(np.float32)
        c_vs_h = np.where(valid_px & (ah > 0), ac / ah - 1.0, np.nan).astype(np.float32)
        c_lt_o = valid_px & (ao > 0) & (ac < ao)
        yang_brk = valid_px & (ao > 0) & (ac > ao) & (ret >= 0.0)

    is_zt_clean = px["is_zt"] & (~is_st) & ht
    is_dt_clean = (px["is_dt"] | np.where(is20, ret <= -0.19, ret <= -0.095)) & (~is_st) & ht
    is_touch_zt = valid_px & (high_ret >= np.where(is20, 0.190, 0.092))

    # Strictly causal limit-up streak combined with PIT zt_micro_tape lianban
    streak = np.zeros((T, N), dtype=np.int16)
    for t in range(T):
        if t == 0:
            streak[t] = np.maximum(is_zt_clean[t].astype(np.int16), np.where(~is_st[t], zt_lb[t], 0))
        else:
            prev = streak[t - 1]
            cur = np.where(ht[t], np.where(is_zt_clean[t], prev + 1, 0), prev)
            streak[t] = np.where(~is_st[t], np.maximum(cur, zt_lb[t]), 0)

    # Recent [t-5, t-1] leader masks and turnover-leader filters
    ldr2_max = np.zeros((T, N), dtype=np.int16)
    non_yizi_hi_turn = (~px["is_yizi"]) & (turn_pct >= 3.0) & ht & (~is_st)
    turn_ldr_prev = np.zeros((T, N), dtype=bool)
    for t in range(1, T):
        lo = max(0, t - 5)
        ldr2_max[t] = np.max(streak[lo:t], axis=0)
        turn_ldr_prev[t] = np.any(non_yizi_hi_turn[lo:t], axis=0)

    is_ldr2 = (ldr2_max >= 2) & valid_px
    is_ldr3 = (ldr2_max >= 3) & valid_px
    is_tldr2 = is_ldr2 & turn_ldr_prev
    is_tldr3 = is_ldr3 & turn_ldr_prev

    ret_prev = np.zeros_like(ret)
    ret_prev[1:] = ret[:-1]
    r3_stk = np.zeros((T, N), dtype=np.float32)
    r5_stk = np.zeros((T, N), dtype=np.float32)
    r3_stk[3:] = np.where(valid_px[3:] & (ac[:-3] > 0), ac[3:] / np.maximum(ac[:-3], 1e-6) - 1.0, 0.0)
    r5_stk[5:] = np.where(valid_px[5:] & (ac[:-5] > 0), ac[5:] / np.maximum(ac[:-5], 1e-6) - 1.0, 0.0)

    crash_hard = valid_px & (is_dt_clean | (ret <= -0.07) | ((high_ret >= 0.05) & (c_vs_h <= -0.08)))
    ech_crash = valid_px & (is_dt_clean | (ret <= -0.05) | ((high_ret >= 0.05) & (c_vs_h <= -0.08)))
    xc1_stk = is_tldr3 & (is_dt_clean | ((open_ret <= -0.05) & c_lt_o & (ret <= -0.07))) & (~yang_brk)
    xc3_stk = is_tldr2 & is_touch_zt & (c_vs_h <= -0.08) & (ret < 0.0)

    # Sector max streak in [t-5, t-1] among turnover leaders for XC2 highest leader
    sw2_max_ldr = np.zeros((T, K2), dtype=np.int16)
    for t in range(1, T):
        js = np.flatnonzero(is_tldr2[t])
        if len(js):
            ks = sw2_idx[t, js]
            ok = (ks >= 0) & (ks != sw2_unk)
            for jv, kv in zip(js[ok], ks[ok]):
                if ldr2_max[t, jv] > sw2_max_ldr[t, kv]:
                    sw2_max_ldr[t, kv] = ldr2_max[t, jv]
    sec_max_mat = np.where((sw2_idx >= 0) & (sw2_idx != sw2_unk), sw2_max_ldr[np.arange(T)[:, None], np.maximum(sw2_idx, 0)], 0)
    is_top_tldr = is_tldr2 & (ldr2_max >= np.maximum(2, sec_max_mat))
    xc2_raw_stk = is_top_tldr & (~is_zt_clean) & (~yang_brk) & (ret_prev < 0.0) & (ret < 0.0)
    xc2_3b_stk = is_tldr3 & (~is_zt_clean) & (~yang_brk) & (ret_prev < 0.0) & (ret < 0.0)

    # Group crash counts (for O(1) excluding held stock m)
    cnt_sw2_hard2 = _build_group_counts(is_ldr2 & crash_hard, sw2_idx, K2, sw2_unk)
    cnt_sw2_hard3 = _build_group_counts(is_ldr3 & crash_hard, sw2_idx, K2, sw2_unk)
    cnt_ft_hard2 = _build_group_counts(is_ldr2 & crash_hard, ft_idx, KF, -1)
    cnt_sw2_ech2 = _build_group_counts(is_ldr2 & ech_crash, sw2_idx, K2, sw2_unk)
    cnt_sw2_xc1 = _build_group_counts(xc1_stk, sw2_idx, K2, sw2_unk)
    cnt_ft_xc1 = _build_group_counts(xc1_stk, ft_idx, KF, -1)
    cnt_sw2_xc2 = _build_group_counts(xc2_raw_stk, sw2_idx, K2, sw2_unk)
    cnt_sw2_xc2_3b = _build_group_counts(xc2_3b_stk, sw2_idx, K2, sw2_unk)
    cnt_sw2_xc3 = _build_group_counts(xc3_stk, sw2_idx, K2, sw2_unk)

    # Sector daily breadth, turnover, returns, divergence & wave_age
    sw2_zt_cnt = _build_group_counts(is_zt_clean, sw2_idx, K2, sw2_unk)
    sw2_brk_cnt = _build_group_counts(is_touch_zt & (~is_zt_clean), sw2_idx, K2, sw2_unk)
    sw2_amt = np.zeros((T, K2), dtype=np.float32)
    sw2_mean_ret = np.zeros((T, K2), dtype=np.float32)
    sw2_med_ret = np.zeros((T, K2), dtype=np.float32)
    sw2_wash_frac = np.zeros((T, K2), dtype=np.float32)
    wash_mat = valid_px & (c_vs_h <= -0.04)

    for t in range(T):
        sk = sw2_idx[t]
        ok = valid_px[t] & (sk >= 0) & (sk != sw2_unk) & np.isfinite(ret[t])
        if not ok.any():
            continue
        kv = sk[ok]
        cnt_s = np.bincount(kv, minlength=K2)
        sw2_amt[t] = np.bincount(kv, weights=np.nan_to_num(amt_yi[t, ok]), minlength=K2)
        sw2_mean_ret[t] = np.where(cnt_s > 0, np.bincount(kv, weights=ret[t, ok], minlength=K2) / np.maximum(cnt_s, 1), 0.0)
        sw2_wash_frac[t] = np.where(cnt_s > 0, np.bincount(kv, weights=wash_mat[t, ok].astype(np.float64), minlength=K2) / np.maximum(cnt_s, 1), 0.0)
        # Fast group median
        s_df = pd.DataFrame({"k": kv, "r": ret[t, ok]})
        med_s = s_df.groupby("k")["r"].median()
        sw2_med_ret[t, med_s.index.to_numpy()] = med_s.to_numpy(np.float32)

    sw2_amt_ma20 = pd.DataFrame(sw2_amt).shift(1).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    sw2_amt_r20 = np.where(sw2_amt_ma20 > 0.1, sw2_amt / np.maximum(sw2_amt_ma20, 0.1), 1.0).astype(np.float32)
    sw2_r5 = pd.DataFrame(sw2_mean_ret).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    sw2_prev5_ret = pd.DataFrame(sw2_mean_ret).shift(1).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    sw2_rk5 = pd.DataFrame(sw2_r5).rank(axis=1, pct=True).fillna(0.5).to_numpy(np.float32)
    sw2_max_zt_prev2 = pd.DataFrame(sw2_zt_cnt.astype(np.float32)).shift(1).rolling(2, min_periods=1).max().fillna(0.0).to_numpy(np.int16)

    # Sector wave_age: consecutive days in strong wave ((t4>=50) | (rk5>=0.80) | (zt_cnt>=2))
    sw2_strong = (ctx43["t4"] >= 50.0) | (sw2_rk5 >= 0.80) | (sw2_zt_cnt >= 2)
    sw2_wave_age = np.zeros((T, K2), dtype=np.int16)
    for t in range(T):
        if t == 0:
            sw2_wave_age[t] = sw2_strong[t].astype(np.int16)
        else:
            sw2_wave_age[t] = np.where(sw2_strong[t], sw2_wave_age[t - 1] + 1, 0)

    # Market-wide causal daily metrics & ew_dd60
    mkt_amt = np.sum(np.where(ht, np.nan_to_num(amt_yi), 0.0), axis=1).astype(np.float64)
    mkt_amt_ma20 = pd.Series(mkt_amt).shift(1).rolling(20, min_periods=5).mean().fillna(mkt_amt[0]).to_numpy(np.float64)
    mkt_amt_r20 = (mkt_amt / np.maximum(mkt_amt_ma20, 1.0)).astype(np.float32)

    mkt_adv = np.zeros(T, dtype=np.float32)
    mkt_med_ret = np.zeros(T, dtype=np.float32)
    mkt_brk_rate = np.zeros(T, dtype=np.float32)
    mkt_nuke_frac = np.zeros(T, dtype=np.float32)
    prev_zt_nuke_rate = np.zeros(T, dtype=np.float32)
    ew_r = np.zeros(T, dtype=np.float64)

    for t in range(T):
        ok = valid_px[t] & np.isfinite(ret[t])
        if ok.any():
            rt = ret[t, ok]
            mkt_adv[t] = float(np.mean(rt > 0.0))
            mkt_med_ret[t] = float(np.median(rt))
            mkt_nuke_frac[t] = float(np.mean(c_vs_h[t, ok] <= -0.05))
            ew_r[t] = float(np.mean(np.clip(rt, -0.25, 0.25)))
        tz = int(is_touch_zt[t].sum())
        sz = int((is_touch_zt[t] & is_zt_clean[t]).sum())
        mkt_brk_rate[t] = float((tz - sz) / max(tz, 1)) if tz > 0 else 0.0
        if t > 0:
            pzt = is_zt_clean[t - 1] & valid_px[t]
            if pzt.any():
                nuked = (ret[t, pzt] <= -0.05) | (c_vs_h[t, pzt] <= -0.08) | is_dt_clean[t, pzt]
                prev_zt_nuke_rate[t] = float(np.mean(nuked))

    ew_c = np.cumprod(1.0 + ew_r)
    ew_dd60 = (ew_c / pd.Series(ew_c).rolling(60, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    mkt_prev5_adv = pd.Series(mkt_adv).shift(1).rolling(5, min_periods=1).mean().fillna(0.5).to_numpy(np.float32)
    mkt_prev5_ret = pd.Series(mkt_med_ret).shift(1).rolling(5, min_periods=1).sum().fillna(0.0).to_numpy(np.float32)

    return {
        "T": T, "N": N, "K2": K2, "KF": KF, "sw2_unk": sw2_unk,
        "sw2_idx": sw2_idx, "ft_idx": ft_idx, "valid_px": valid_px,
        "ret": ret, "c_vs_h": c_vs_h, "c_lt_o": c_lt_o, "r3_stk": r3_stk, "r5_stk": r5_stk,
        "is_zt_clean": is_zt_clean,
        "flag_hard2": is_ldr2 & crash_hard, "flag_hard3": is_ldr3 & crash_hard,
        "flag_ech2": is_ldr2 & ech_crash,
        "flag_xc1": xc1_stk, "flag_xc2": xc2_raw_stk, "flag_xc2_3b": xc2_3b_stk, "flag_xc3": xc3_stk,
        "cnt_sw2_hard2": cnt_sw2_hard2, "cnt_sw2_hard3": cnt_sw2_hard3, "cnt_ft_hard2": cnt_ft_hard2,
        "cnt_sw2_ech2": cnt_sw2_ech2, "cnt_sw2_xc1": cnt_sw2_xc1, "cnt_ft_xc1": cnt_ft_xc1,
        "cnt_sw2_xc2": cnt_sw2_xc2, "cnt_sw2_xc2_3b": cnt_sw2_xc2_3b, "cnt_sw2_xc3": cnt_sw2_xc3,
        "sw2_zt_cnt": sw2_zt_cnt, "sw2_max_zt_prev2": sw2_max_zt_prev2, "sw2_brk_cnt": sw2_brk_cnt,
        "sw2_amt_r20": sw2_amt_r20, "sw2_med_ret": sw2_med_ret, "sw2_prev5_ret": sw2_prev5_ret,
        "sw2_rk5": sw2_rk5, "sw2_wash_frac": sw2_wash_frac, "sw2_wave_age": sw2_wave_age,
        "prev_zt_nuke_rate": prev_zt_nuke_rate,
        "mkt_amt_r20": mkt_amt_r20, "mkt_adv": mkt_adv, "mkt_med_ret": mkt_med_ret,
        "mkt_brk_rate": mkt_brk_rate, "mkt_nuke_frac": mkt_nuke_frac,
        "mkt_prev5_adv": mkt_prev5_adv, "mkt_prev5_ret": mkt_prev5_ret, "ew_dd60": ew_dd60,
    }
