#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_probe_rot_clean.py — Test clean ROT solo (C1), C2 nesting, C4 Tidy, C5 Resonance,
and Entry/Exit optimization strictly on IS + VAL_EX924 (<= 2025-06-30, ZERO VAULT).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

W10 = Path(__file__).resolve().parent
W8 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")
sys.path.insert(0, str(W10))
sys.path.insert(0, str(W8))

from w10_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    compute_quantile_mono, load_parquet_sharded, load_px_hub, pwl, slice_d15_metrics,
)
from w10_sim_engine import build_w10_queue, eval_exit_paired_diff, run_w10_sim
from _w8_atomic_scorers import compute_pure_atomic_components


def build_causal_indices(px: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal c300, all-A EW, and 20cm EW indices from px_hub alone."""
    T = px["T"]
    ac = px["ac_ff"]; pac = px["pac"]; ht = px["ht"]; st = px["is_st"]; b20 = px["board_id"] >= 2
    ew_r1 = np.zeros(T, dtype=np.float64)
    c20_r1 = np.zeros(T, dtype=np.float64)
    for t in range(T):
        ok = ht[t] & (~st[t]) & (pac[t] > 0) & np.isfinite(pac[t]) & np.isfinite(ac[t])
        if ok.any():
            r = np.clip(ac[t, ok] / pac[t, ok] - 1.0, -0.22, 0.22)
            ew_r1[t] = float(np.mean(r))
            ok20 = ok & b20
            if ok20.any():
                r2 = np.clip(ac[t, ok20] / pac[t, ok20] - 1.0, -0.22, 0.22)
                c20_r1[t] = float(np.mean(r2))
    ew_idx = np.cumprod(1.0 + ew_r1)
    idx20 = np.cumprod(1.0 + c20_r1)
    return px["c300_c"].astype(np.float64), ew_idx, idx20


def hyst(cond: np.ndarray, n_on: int = 3, n_off: int = 3) -> np.ndarray:
    out = np.zeros(len(cond), dtype=bool)
    st, c1, c0 = False, 0, 0
    for i, x in enumerate(cond):
        if x:
            c1 += 1; c0 = 0
            if not st and c1 >= n_on:
                st = True
        else:
            c0 += 1; c1 = 0
            if st and c0 >= n_off:
                st = False
        out[i] = st
    return out


def gt_ma(arr: np.ndarray, w: int) -> np.ndarray:
    ma = pd.Series(arr).rolling(w, min_periods=max(5, w // 2)).mean().to_numpy()
    return arr > ma


def main() -> None:
    px = load_px_hub("2025-06-30")
    c300, ew_idx, idx20 = build_causal_indices(px)
    g_bull = hyst(gt_ma(c300, 60) | gt_ma(ew_idx, 60) | gt_ma(idx20, 60), 3, 3)
    r_reb = gt_ma(c300, 10) | gt_ma(ew_idx, 10) | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(ew_idx).pct_change(5).fillna(0).to_numpy() > 0)
    reg_rot_day = g_bull & r_reb

    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    ds = df["date"].astype(str).to_numpy()
    ti_arr = np.array([px["d2i"][d] for d in ds], dtype=np.int32)
    reg_rot = reg_rot_day[ti_arr]

    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    y5 = fwd["fwd_5d"].to_numpy(float)
    y8 = fwd["fwd_8d"].to_numpy(float)
    y10 = fwd["fwd_10d"].to_numpy(float)
    gap = fwd["gap_pct"].to_numpy(float)
    in_w8 = _a("in_w8") == 1

    print(f"Causal Tri-Idx Regime active days: IS={g_bull[px['dates'] <= IS_HI].sum()} (bull+reb={reg_rot_day[px['dates'] <= IS_HI].sum()}), VAL_EX924={reg_rot_day[(px['dates'] >= VAL_LO) & (px['dates'] <= VAL_HI) & (~((px['dates'] >= CUTOFF_924_LO) & (px['dates'] <= CUTOFF_924_HI)))].sum()}")

    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa = _a("lhb_lasa_buy_pct"); lasa5 = _a("lhb_lasa_5d_max"); fc = _a("fund_cnt"); abps = _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])

    sw_r20 = _a("sw2_pct_r20", 0.5); sw_r5 = _a("sw2_pct_r5", 0.5); sw_t4 = _a("sw2_pct_t4", 0.5)
    sw_dd = _a("sw2_dd120"); b180 = _a("brk_180d"); rt20 = _a("real_turn_20d", 99.0); d60 = _a("dist_ma60")
    d20 = _a("dist_ma20"); cr20 = _a("csrk_ret20", 0.5); irk20 = _a("intra_sw2_rk_r20", 0.5)
    fyl = _a("fund_yoy_log"); hpy = _a("hold_pct_float_yoy"); pmh = _a("pm_hold"); ret = _a("ret")

    # Coiled clean ROT pool (no 5-way hard AND!)
    rot_pool = (
        safe & reg_rot & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0)
        & (_a("ma20_gt_ma60") == 1) & (d20 >= -0.02) & (b180 >= 0.84) & (rt20 <= 8.5)
        & (ret >= -0.025) & (ret <= 0.085)
    )
    # Coiled-base + Sector strength + Near 180d high + Mild turnover + Same-caliber YoY/PM
    sc_rot = np.where(
        rot_pool,
        pwl(sw_r20, [0.35, 0.65, 0.88, 1.00], [0.0, 10.0, 18.0, 22.0])
        + pwl(sw_r5, [0.30, 0.65, 0.90], [0.0, 6.0, 11.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.25], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [2.0, 10.0, 18.0, 22.0])
        + pwl(rt20, [1.2, 3.5, 6.0, 8.5], [18.0, 16.0, 8.0, -4.0])
        + pwl(d60, [-0.02, 0.10, 0.20, 0.35], [18.0, 15.0, 4.0, -12.0])
        + pwl(fyl, [-0.4, 0.0, 0.4, 1.4], [-3.0, 3.0, 9.0, 14.0])
        + pwl(pmh, [0.0, 1.0, 3.0], [0.0, 5.0, 9.0])
        + pwl(fc, [0.0, 3.0, 15.0, 50.0], [0.0, 6.0, 10.0, 4.0])
        + inst_bonus * 0.5 + demine,
        -1e9,
    )

    mi = compute_quantile_mono(sc_rot[rot_pool & m_is], y10[rot_pool & m_is], 5)
    mv = compute_quantile_mono(sc_rot[rot_pool & m_val], y10[rot_pool & m_val], 5)
    print("\n=== Clean Coiled ROT (Causal Tri-Idx Regime) 5-Bin Monotonicity ===")
    print("  IS :", mi["bin_spearman"], [(b["mean_pct"], b["n"]) for b in mi["bins"]])
    print("  VAL:", mv["bin_spearman"], [(b["mean_pct"], b["n"]) for b in mv["bins"]])

    tie_ortho = cr20 * 0.5 + sw_r20 * 0.5
    h10 = np.full(len(df), 10, dtype=np.int16)
    h8 = np.full(len(df), 8, dtype=np.int16)
    br_r = np.full(len(df), "ROT", dtype=object)

    for q in (0.75, 0.85, 0.90, 0.94, 0.97):
        thr = float(np.quantile(sc_rot[rot_pool & m_is], q))
        mm_i = rot_pool & (sc_rot >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_is & np.isfinite(y10)
        mm_v = rot_pool & (sc_rot >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean()
        dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        qd = build_w10_queue(df, px, sc_rot, thr, h10, br_r, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        r_iv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr, {"zt_ext_max": 3}, True, -2.0, 3.5)
        mis = slice_d15_metrics(r_iv, IS_LO, IS_HI, False)
        mvl = slice_d15_metrics(r_iv, VAL_LO, VAL_HI, True)
        print(
            f"  q={q:.2f}(thr={thr:5.1f}): DEW_IS={di.mean()*100 if len(di) else 0:+5.2f}%({len(di)}d) DEW_VAL={dv.mean()*100 if len(dv) else 0:+5.2f}%({len(dv)}d) | "
            f"SLOT IS={mis['mult']:5.2f}x(n={mis['n']:2d},mdd={mis['mdd_pct']:5.1f}%) VAL={mvl['mult']:5.2f}x(n={mvl['n']:2d},mdd={mvl['mdd_pct']:5.1f}%) IV={mis['mult']*mvl['mult']:5.2f}x ties={r_iv['n_code6_ties']}"
        )

    # Also test nesting sc_rot into A1 (continuous IS..VAL run!)
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol_1c = np.where(in_w8, comp8["sc_pol"] - 22.0, -1e9)
    sc_us_1c = np.where(in_w8, comp8["sc_us"] - 10.0, -1e9)
    sc_sg_1c = np.where(in_w8, comp8["sc_sg"], -1e9)
    sc_pb_1c = np.where(in_w8, comp8["sc_pb"] - 12.0, -1e9)
    sc_ign_1c = np.where(in_w8, comp8["sc_ign"] + 38.0, -1e9)

    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}
    # C0 exact check
    u_a, u_b = 0.74217, 16.07911
    sc_1c_orig = np.maximum.reduce([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c])
    brs_c0 = ["POL", "US", "SG", "PB", "IGN"]
    hds_c0 = [15, 20, 10, 10, 5]
    stk0 = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c])
    idx0 = np.argmax(stk0, axis=0)
    br0 = np.array([brs_c0[i] for i in idx0], dtype=object)
    h0 = np.array([hds_c0[i] for i in idx0], dtype=np.int16)
    usc0 = np.where(sc_1c_orig > -1e8, u_a * sc_1c_orig + u_b, -1e9)
    qd0 = build_w10_queue(df, px, sc_1c_orig, 93.96, h0, br0, tie_arr=usc0, end_cutoff=VAL_HI, use_code6_tie=True)
    r0_iv = run_w10_sim(px, qd0, IS_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
    m0_i, m0_v = slice_d15_metrics(r0_iv, IS_LO, IS_HI, False), slice_d15_metrics(r0_iv, VAL_LO, VAL_HI, True)
    print(f"\n[C0 exact repro IV]: IS={m0_i['mult']:.4f}x(n={m0_i['n']}) VAL_EX924={m0_v['mult']:.4f}x(n={m0_v['n']}) IV={m0_i['mult']*m0_v['mult']:.4f}x")

    print("\n=== C2: Nesting Clean Coiled ROT into A1_Plus (continuous IV run) ===")
    for roff in (-12.0, -8.0, -4.0, 0.0, 4.0):
        stk = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot + roff])
        idx = np.argmax(stk, axis=0)
        sc_u = stk[idx, np.arange(len(df))]
        brs = ["POL", "US", "SG", "PB", "IGN", "ROT"]
        hds = [15, 20, 10, 10, 5, 10]
        br_u = np.array([brs[i] for i in idx], dtype=object)
        h_u = np.array([hds[i] for i in idx], dtype=np.int16)
        qd = build_w10_queue(df, px, sc_u, 93.96, h_u, br_u, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
        mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        tr = riv["trades"]
        rcnt = int((tr["strat"] == "ROT").sum()) if not tr.empty else 0
        r_mean = round(float(tr.loc[tr["strat"] == "ROT", "ret_pct"].mean()), 2) if rcnt else 0.0
        print(f"  rot_off={roff:+5.1f}: IS={mi_s['mult']:5.2f}x(n={mi_s['n']:2d}) VAL={mv_s['mult']:5.2f}x(n={mv_s['n']:2d}) IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%) rot_n={rcnt:2d}(avg={r_mean:+.2f}%)")


if __name__ == "__main__":
    main()
