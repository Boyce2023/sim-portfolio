#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1h_deep_calibrate_iv.py — Rigorous IS+VAL_EX924 calibration for C0..C6 (zero VAULT)."""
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
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst
from _w8_atomic_scorers import compute_pure_atomic_components


def dew_stats(y: np.ndarray, msk: np.ndarray, ds: np.ndarray, mkt_map: dict[str, float]) -> dict[str, float]:
    ok = msk & np.isfinite(y)
    if not ok.any():
        return {"n_sig": 0, "n_day": 0, "mean": 0.0, "ex1": 0.0, "wr": 0.0, "alpha": 0.0}
    s = pd.Series(y[ok]).groupby(ds[ok]).mean()
    mk = np.array([mkt_map.get(str(d), np.nan) for d in s.index], dtype=float)
    arr = s.to_numpy(float)
    ex1 = float(np.delete(arr, np.argmax(arr)).mean()) if len(arr) > 1 else float(arr.mean())
    return {
        "n_sig": int(ok.sum()), "n_day": int(len(arr)),
        "mean": round(float(arr.mean() * 100.0), 2), "ex1": round(ex1 * 100.0, 2),
        "wr": round(float((y[ok] > 0).mean() * 100.0), 1),
        "alpha": round(float(np.nanmean(arr - mk) * 100.0), 2) if np.isfinite(mk).any() else 0.0,
    }


def main() -> None:
    px = load_px_hub("2025-06-30")
    c300, ew_idx, idx20 = build_causal_indices(px)
    g_bull = hyst(gt_ma(c300, 60) | gt_ma(idx20, 60), 3, 3)
    r_reb = gt_ma(c300, 10) | gt_ma(idx20, 10) | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0)
    reg_dual_day = g_bull & r_reb

    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    mkt_df = pd.read_parquet(CACHE_DIR / "w10_mkt_ew_iv.parquet")
    mkt_10d = dict(zip(mkt_df["date"].astype(str), mkt_df["ew_10d"].astype(float)))
    mkt_5d = dict(zip(mkt_df["date"].astype(str), mkt_df["ew_5d"].astype(float)))

    ds = df["date"].astype(str).to_numpy()
    ti_arr = np.array([px["d2i"][d] for d in ds], dtype=np.int32)
    reg_d = reg_dual_day[ti_arr]
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    y5, y10, gap, in_w8 = fwd["fwd_5d"].to_numpy(float), fwd["fwd_10d"].to_numpy(float), fwd["gap_pct"].to_numpy(float), _a("in_w8") == 1
    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa, lasa5, fc, abps = _a("lhb_lasa_buy_pct"), _a("lhb_lasa_5d_max"), _a("fund_cnt"), _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])

    sw_r20, sw_dd, b180, rt20 = _a("sw2_pct_r20", 0.5), _a("sw2_dd120"), _a("brk_180d"), _a("real_turn_20d", 99.0)
    d60, d20, r60, fyl = _a("dist_ma60"), _a("dist_ma20"), _a("ret_60d"), _a("fund_yoy_log")
    c3_dd, ew_dd, ret = _a("csi300_dd120"), _a("ew_dd20"), _a("ret")
    tie_ortho = b180 - 0.05 * rt20

    # Compare C0 exact DEW & Slot
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol, sc_us, sc_sg, sc_pb, sc_ign = [np.where(in_w8, comp8[k] + off, -1e9) for k, off in [("sc_pol", -22.0), ("sc_us", -10.0), ("sc_sg", 0.0), ("sc_pb", -12.0), ("sc_ign", 38.0)]]
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    stk0 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign])
    idx0 = np.argmax(stk0, axis=0); sc0 = stk0[idx0, np.arange(len(df))]
    br0 = np.array([["POL", "US", "SG", "PB", "IGN"][i] for i in idx0], dtype=object)
    h0 = np.array([[15, 20, 10, 10, 5][i] for i in idx0], dtype=np.int16)
    g0 = (sc0 >= 93.96) & (gap >= -2.0) & (gap <= 4.5)
    print(f"[C0] DEW_IS={dew_stats(y10, g0 & m_is, ds, mkt_10d)} | DEW_VAL={dew_stats(y10, g0 & m_val, ds, mkt_10d)}")

    # Compare sc_rot_v10 (step1f) vs sc_rot_tidy (fewer terms, integer ramps)
    rot_elig = (
        safe & reg_d & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0) & (abps <= 40.0)
        & (d20 >= -0.01) & (d60 <= 0.22) & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot_v10 = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(d60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0])
        + inst_bonus * 0.7 + demine, -1e9,
    )
    # Minimal 6-leg Tidy ROT
    sc_rot_tidy = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.65, 1.00], [0.0, 10.0, 12.0])
        + pwl(b180, [0.84, 0.96, 1.00], [0.0, 18.0, 24.0])
        + pwl(rt20, [1.5, 5.5, 7.5], [22.0, 6.0, -4.0])
        + pwl(d60, [0.00, 0.14, 0.22], [18.0, 6.0, -4.0])
        + pwl(fyl, [-0.2, 0.2, 1.0], [0.0, 5.0, 9.0])
        + pwl(-c3_dd, [0.0, 0.12], [6.0, 16.0])
        + inst_bonus * 0.7 + demine, -1e9,
    )

    print("\n=== [ROT C1 & C2 rot_off sweep] ===")
    for rnm, scr in [("rot_v10", sc_rot_v10), ("rot_tidy", sc_rot_tidy)]:
        thr_q85 = float(np.quantile(scr[rot_elig & m_is], 0.85))
        g1 = rot_elig & (scr >= thr_q85) & (gap >= -2.0) & (gap <= 3.5)
        print(f"  [{rnm} C1 q85={thr_q85:.1f}] DEW_IS={dew_stats(y10, g1 & m_is, ds, mkt_10d)} | DEW_VAL={dew_stats(y10, g1 & m_val, ds, mkt_10d)}")
        for roff in (-5.0, -3.0, -2.0, -1.0, 0.0):
            stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, scr + roff])
            idx = np.argmax(stk, axis=0); sc_u = stk[idx, np.arange(len(df))]
            br = np.array([["POL", "US", "SG", "PB", "IGN", "ROT"][i] for i in idx], dtype=object)
            hd = np.array([[15, 20, 10, 10, 5, 10][i] for i in idx], dtype=np.int16)
            qd = build_w10_queue(df, px, sc_u, 93.96, hd, br, tie_arr=tie_ortho, end_cutoff=VAL_HI)
            riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
            mi, mv, ma = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
            tr = riv["trades"]; rcnt = int((tr["strat"] == "ROT").sum()) if not tr.empty else 0
            ravg = round(float(tr.loc[tr["strat"] == "ROT", "ret_pct"].mean()), 2) if rcnt else 0.0
            gu = (sc_u >= 93.96) & (gap >= -2.0) & (gap <= 4.5)
            d_i = dew_stats(y10, gu & m_is, ds, mkt_10d); d_v = dew_stats(y10, gu & m_val, ds, mkt_10d)
            print(f"    roff={roff:+4.1f}: DEW({d_i['mean']:+.2f}%/{d_v['mean']:+.2f}%) | IS={mi['mult']:5.2f}x VAL={mv['mult']:5.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']}) rot={rcnt}({ravg:+.2f}%)")

    # C4 Tidy full check: simplified demine + rounded offsets + rot_tidy
    dem_tidy = (
        pwl(lasa, [7.0, 24.0, 40.0], [0.0, -14.0, -26.0])
        + pwl(lasa5, [12.0, 35.0], [0.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 2.0], [0.0, -6.0])
    )
    sc_rot_t4 = np.where(rot_elig, sc_rot_tidy - demine + dem_tidy, -1e9)
    stk4 = np.vstack([sc_pol + 2.0, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_t4 - 2.0])
    idx4 = np.argmax(stk4, axis=0); sc4 = stk4[idx4, np.arange(len(df))]
    br4 = np.array([["POL", "US", "SG", "PB", "IGN", "ROT"][i] for i in idx4], dtype=object)
    hd4 = np.array([[15, 20, 10, 10, 5, 10][i] for i in idx4], dtype=np.int16)
    qd4 = build_w10_queue(df, px, sc4, 94.0, hd4, br4, tie_arr=tie_ortho, end_cutoff=VAL_HI)
    r4 = run_w10_sim(px, qd4, IS_LO, VAL_HI, 30.0, 94.0, ex_c0, True, -2.0, 4.5)
    m4i, m4v, m4a = slice_d15_metrics(r4, IS_LO, IS_HI, False), slice_d15_metrics(r4, VAL_LO, VAL_HI, True), slice_d15_metrics(r4, IS_LO, VAL_HI, True)
    print(f"\n[C4_Tidy thr=94.0] IS={m4i['mult']:5.2f}x VAL={m4v['mult']:5.2f}x IV={m4a['mult']:5.2f}x(ex3={m4a['ex3_mult']:5.2f}x,mdd={m4a['mdd_pct']:5.1f}%,n={m4a['n']})")

    # C5 Resonance check on best C2 (rot_v10 @ roff=-2.0 and roff=0.0): test gentle tiebreak / +2/+4 / +3/+6
    print("\n=== [C5 Resonance clean comparison on rot_v10 roff=-2.0 & 0.0] ===")
    for roff in (-2.0, 0.0):
        stk2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 + roff])
        idx2 = np.argmax(stk2, axis=0); sc2 = stk2[idx2, np.arange(len(df))]
        br2 = np.array([["POL", "US", "SG", "PB", "IGN", "ROT"][i] for i in idx2], dtype=object)
        hd2 = np.array([[15, 20, 10, 10, 5, 10][i] for i in idx2], dtype=np.int16)
        n_br86 = (stk2 >= 86.0).sum(axis=0)
        d_thm = ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int)
        d_tch = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(int)
        d_ins = ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
        rcnt = (n_br86 >= 2).astype(int) + d_thm + d_tch + d_ins
        near = sc2 >= 90.0
        for label, b_arr, t_u in [
            ("NoRes", np.zeros(len(df)), 93.96),
            ("Soft(+2/+4)_t95.0", np.where(near & (rcnt >= 3), 4.0, np.where(near & (rcnt == 2), 2.0, 0.0)), 95.0),
            ("Soft(+2/+4)_t95.5", np.where(near & (rcnt >= 3), 4.0, np.where(near & (rcnt == 2), 2.0, 0.0)), 95.5),
            ("Coarse(+3/+6)_t96.5", np.where(near & (rcnt >= 3), 6.0, np.where(near & (rcnt == 2), 3.0, 0.0)), 96.5),
            ("Coarse(+3/+6)_t95.5", np.where(near & (rcnt >= 3), 6.0, np.where(near & (rcnt == 2), 3.0, 0.0)), 95.5),
        ]:
            scu = np.where(sc2 > -1e8, sc2 + b_arr, -1e9)
            gu = (scu >= t_u) & (gap >= -2.0) & (gap <= 4.5)
            d_i, d_v = dew_stats(y10, gu & m_is, ds, mkt_10d), dew_stats(y10, gu & m_val, ds, mkt_10d)
            qd = build_w10_queue(df, px, scu, t_u, hd2, br2, tie_arr=tie_ortho, res_cnt_arr=rcnt, end_cutoff=VAL_HI)
            riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, t_u, ex_c0, True, -2.0, 4.5)
            mi, mv, ma = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
            print(f"  roff={roff:+.0f} {label:20s}: DEW=({d_i['mean']:+.2f}% ex1={d_i['ex1']:+.2f}% / {d_v['mean']:+.2f}% ex1={d_v['ex1']:+.2f}%) | IS={mi['mult']:5.2f}x VAL={mv['mult']:5.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']})")


if __name__ == "__main__":
    main()