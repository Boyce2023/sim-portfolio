#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Layer-1 L5.1 decision/filter boundaries: fine-grained decay curves + Hard vs Width vs Soft Slope."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_boundary_continuity_20261210"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def compute_true_avm_pair(df: pd.DataFrame, px: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    amt_m, ht_m = px["amt_yi"], px["ht"]
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    avm_c = np.full(len(df), np.nan, dtype=np.float64)
    avm_p = np.full(len(df), np.nan, dtype=np.float64)
    order = np.argsort(jj_arr, kind="mergesort")
    jj_s, ti_s = jj_arr[order], ti_arr[order]
    splits = np.flatnonzero(np.diff(jj_s)) + 1
    for s, e in zip(np.concatenate(([0], splits)), np.concatenate((splits, [len(jj_s)]))):
        jv = int(jj_s[s])
        tr_pos = np.flatnonzero(ht_m[:, jv])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, jv].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx, r_ti = order[s:e], ti_s[s:e]
        pk = np.searchsorted(tr_pos, r_ti)
        ok = (pk < len(tr_pos)) & (tr_pos[np.minimum(pk, len(tr_pos) - 1)] == r_ti)
        avm_c[r_idx[ok]] = avm_s[pk[ok]]
        okp = ok & (pk >= 1)
        avm_p[r_idx[okp]] = avm_s[pk[okp] - 1]
    return avm_c, avm_p


def slice_stats(ret_arr: np.ndarray, mae_arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    r = ret_arr[mask & np.isfinite(ret_arr)]
    m = mae_arr[mask & np.isfinite(ret_arr) & np.isfinite(mae_arr)]
    n = len(r)
    if n == 0:
        return {"n": 0, "mean": np.nan, "med": np.nan, "wr": np.nan, "pl": np.nan, "p10": np.nan, "mae": np.nan}
    w = r[r > 0]
    l = r[r <= 0]
    pl = float(w.mean() / abs(l.mean())) if (len(w) > 0 and len(l) > 0 and abs(l.mean()) > 1e-9) else (9.99 if len(w) > 0 else 0.0)
    return {
        "n": n, "mean": round(float(r.mean()), 2), "med": round(float(np.median(r)), 2),
        "wr": round(float((r > 0).mean() * 100.0), 1), "pl": round(pl, 2),
        "p10": round(float(np.percentile(r, 10)), 2),
        "mae": round(float(m.mean()), 2) if len(m) else np.nan,
    }


def eval_bins(
    bname: str, vals: np.ndarray, edges: list[tuple[str, float, float]],
    base_mask: np.ndarray, ret_arr: np.ndarray, mae_arr: np.ndarray, w_dv: np.ndarray, w_26: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for lbl, lo, hi in edges:
        m = base_mask & np.isfinite(vals) & (vals >= lo) & (vals < hi)
        sd = slice_stats(ret_arr, mae_arr, m & w_dv)
        s26 = slice_stats(ret_arr, mae_arr, m & w_26)
        rows.append({
            "Boundary": bname, "Bin": lbl,
            "DEV_n": sd["n"], "DEV_mean": sd["mean"], "DEV_med": sd["med"], "DEV_WR": sd["wr"],
            "DEV_PL": sd["pl"], "DEV_P10": sd["p10"], "DEV_MAE": sd["mae"],
            "O26_n": s26["n"], "O26_mean": s26["mean"], "O26_WR": s26["wr"],
        })
    return rows


def run_referee(
    df: pd.DataFrame, px: dict[str, Any], base: dict[str, Any],
    nm: str, sc: np.ndarray, p5_ref: Any = None,
    slo: float = -2.0, shi: float = 4.5, thr: float = 95.0,
) -> tuple[dict[str, Any], Any]:
    r = rext.evaluate_strategy_ext(
        df, sc, base["hd"], sweet_lo=slo, sweet_hi=shi, thr=thr,
        tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"],
        px=px, l48_p5_ref=p5_ref, end_date="2026-12-02", return_vectors=False,
    )
    ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
    row = {
        "Spec": nm, "nD": int(ew["n_signal_days"]),
        "EW_TR": ew["TRAIN_30"]["mult"], "EW_VL": ew["VAL_30"]["mult"], "EW_26": ew["OOS26_30"]["mult"],
        "EW_FU": ew["FULL_30"]["mult"], "EW120": ew["FULL_120"]["mult"],
        "2S_FU": s2["FULL"]["mult"], "2S_26": s2["OOS26"]["mult"],
        "2S_MDD": s2["FULL"]["mdd_pct"], "2S_Cal": s2["FULL"]["calmar"],
        "P5Med": p5f["Perturb5_Med"], "Act1S": p5f["Actual_Start0"],
        "Ex3": p5f["Actual_Start0_Ex3"], "MDD1S": p5f["Actual_Start0_MDD"],
        "WR1S": p5f["Actual_Start0_WR"], "Act26": p5o["Actual_Start0"], "WR26": p5o["Actual_Start0_WR"],
    }
    return row, r["perturb5_raw_mults"]


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    end_date = "2026-12-02"
    px = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, end_date, m2_daily=m2, m3_mat=m3)

    # Reconstruct L5.0 pre-gate scores cleanly by inspecting L5_CORE_CLEAN and L4.8 unclamped
    l50 = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")
    avm_c, avm_p = compute_true_avm_pair(df, px)
    br = l50["br"]
    sc_l50 = l50["sc"].copy()
    v1d_m = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((sc_l50 >= 95.0) & v1d_m, -1e9, sc_l50)

    d = df["date"].astype(str).to_numpy()
    ex924 = ~((d >= "2024-09-24") & (d <= "2024-10-08"))
    w_dv = (d >= "2021-01-01") & (d <= "2025-12-31") & ex924
    w_26 = (d >= "2026-01-01") & (d <= "2026-12-02")

    # Branch-matched forward net30 return (15d for POL, 20d for US, 10d for SG/PB)
    r10 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    r15 = df["fwd_l41exit_15d_net30"].to_numpy(np.float64) * 100.0
    r20 = df["fwd_l41exit_20d_net30"].to_numpy(np.float64) * 100.0
    ret_br = np.where(br == "POL", r15, np.where(br == "US", r20, r10))
    mae10 = df["fwd_mae_10d"].to_numpy(np.float64) * 100.0

    buy_ok = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    in_gap = np.isfinite(gap) & (gap >= -2.0) & (gap <= 4.5)
    abps = df["abps"].to_numpy(np.float64)
    amt_yi = df["amt_yi"].to_numpy(np.float64)
    hn = df["hn_clean"].to_numpy(np.float64)
    z30 = df["zsxq_cnt30"].to_numpy(np.float64)
    z_win = d >= "2025-05-15"

    # === PART A: Fine-grained probability decay curves ===
    decay_rows: list[dict[str, Any]] = []
    gap_bins = [("<-4%", -99, -4.0), ("-4..-3%", -4.0, -3.0), ("-3..-2%", -3.0, -2.0), ("-2..-1%", -2.0, -1.0),
                ("-1..0%", -1.0, 0.0), ("0..+1.5%", 0.0, 1.5), ("+1.5..+3%", 1.5, 3.0), ("+3..+4.5%", 3.0, 4.5),
                ("+4.5..+5.5%", 4.5, 5.5), ("+5.5..+7%", 5.5, 7.0), (">=+7%", 7.0, 99.0)]
    decay_rows += eval_bins("B01_02_GAP_ALL", gap, gap_bins, buy_ok & (sc_l51 >= 95.0), ret_br, mae10, w_dv, w_26)
    decay_rows += eval_bins("B01_02_GAP_POL", gap, gap_bins, buy_ok & (sc_l51 >= 95.0) & (br == "POL"), ret_br, mae10, w_dv, w_26)
    decay_rows += eval_bins("B01_02_GAP_NONPOL", gap, gap_bins, buy_ok & (sc_l51 >= 95.0) & (br != "POL"), ret_br, mae10, w_dv, w_26)

    sc_bins = [("85..88", 85, 88), ("88..91", 88, 91), ("91..93", 91, 93), ("93..95", 93, 95),
               ("95..98", 95, 98), ("98..105", 98, 105), ("105..115", 105, 115), (">=115", 115, 999)]
    decay_rows += eval_bins("B03_SCORE_ALL", sc_l51, sc_bins, buy_ok & in_gap & (sc_l51 > 0), ret_br, mae10, w_dv, w_26)
    decay_rows += eval_bins("B03_SCORE_NONPOL", sc_l51, sc_bins, buy_ok & in_gap & (sc_l51 > 0) & (br != "POL"), ret_br, mae10, w_dv, w_26)

    avm_bins = [("<1.2", 0, 1.2), ("1.2..1.5", 1.2, 1.5), ("1.5..1.8", 1.5, 1.8), ("1.8..2.0", 1.8, 2.0), ("2.0..2.5", 2.0, 2.5), (">=2.5", 2.5, 99)]
    decay_rows += eval_bins("B04_V1D_prev<1.5", avm_c, avm_bins, buy_ok & in_gap & (sc_l50 >= 95.0) & (br != "POL") & (avm_p < 1.5), ret_br, mae10, w_dv, w_26)
    decay_rows += eval_bins("B04_V2D_prev>=1.5", avm_c, avm_bins, buy_ok & in_gap & (sc_l50 >= 95.0) & (br != "POL") & (avm_p >= 1.5), ret_br, mae10, w_dv, w_26)

    # Pre-n>=2 POL count & pre-HN PB pool directly from bun & df
    pol_pre = bun["sc_l48_recon_unclamped"]
    pb_hn_bins = [("<=-5%", -999, -5), ("-5..0%", -5, 0), ("0..+5%", 0, 5), ("+5..+10%", 5, 10), ("+10..+15%", 10, 15), ("+15..+25%", 15, 25), (">=+25%", 25, 999)]
    # Reconstruct pre-HN PB passed rows using raw L48 unclamped (before PB hn>=10 veto):
    # In stage4_l50_modules, sc_l48_recon_unclamped already vetoed PB hn>=10; use sc_pb_raw + bonus proxy via df["br_l48"]=="PB" & sc_l48>-1e8
    pb_raw_mask = buy_ok & in_gap & (br == "PB") & (df["sc_l48"].to_numpy(np.float64) >= 95.0)
    decay_rows += eval_bins("B07_PB_HN_INBOUND", hn, pb_hn_bins, pb_raw_mask, ret_br, mae10, w_dv, w_26)

    # Also test PB hn_clean across ALL PB eligible rows (including >=10% vetoed ones!)
    abps_bins = [("<2.5", 0, 2.5), ("2.5..3.5", 2.5, 3.5), ("3.5..5.0", 3.5, 5.0), ("5..10", 5.0, 10.0), (">=10", 10.0, 999)]
    decay_rows += eval_bins("B06_POL_ABPS", abps, abps_bins, buy_ok & in_gap & (br == "POL") & (pol_pre >= 95.0), ret_br, mae10, w_dv, w_26)

    amt_bins = [("<30亿", 0, 30), ("30..80亿", 30, 80), ("80..150亿", 80, 150), ("150..180亿", 150, 180), ("180..250亿", 180, 250), (">=250亿", 250, 9999)]
    decay_rows += eval_bins("B08_POL_AMT", amt_yi, amt_bins, buy_ok & in_gap & (br == "POL") & (sc_l51 >= 95.0), ret_br, mae10, w_dv, w_26)

    z_bins = [("0..2", 0, 3), ("3..10", 3, 11), ("11..25", 11, 26), ("26..60", 26, 61), (">=61", 61, 99999)]
    decay_rows += eval_bins("B08_ZSXQ30_25+", z30, z_bins, buy_ok & in_gap & z_win & (sc_l51 >= 95.0), ret_br, mae10, w_dv, w_26)

    # Exact POL daily pass count pre-lone-wolf (using sc_l48 >= 95 on POL before L5.0 n>=2 kick!)
    sc48_raw = df["sc_l48"].to_numpy(np.float64)
    pol_d_cnt = pd.Series((br == "POL") & (sc48_raw >= 95.0)).groupby(df["date"]).transform("sum").to_numpy(np.float64)
    npol_bins = [("n=1(独苗)", 1, 2), ("n=2", 2, 3), ("n=3..5", 3, 6), ("n=6..15", 6, 16), ("n>=16", 16, 9999)]
    decay_rows += eval_bins("B05_POL_NCOUNT", pol_d_cnt, npol_bins, buy_ok & in_gap & (br == "POL") & (sc48_raw >= 95.0), ret_br, mae10, w_dv, w_26)

    dec_df = pd.DataFrame(decay_rows)
    dec_df.to_csv(OUT_DIR / "layer1_decay_curves.csv", index=False)
    print("=== PART A: LAYER-1 FINE-GRAINED DECAY CURVES ===")
    print(dec_df.to_string(index=False))


    # === PART B: 3-Way Referee Showdown (Hard Cliff vs Width vs Soft Slope) ===
    ref_rows: list[dict[str, Any]] = []
    r_base, p5_ref = run_referee(df, px, l50, "L5.1_HARD_BASE", sc_l51, p5_ref=None)
    ref_rows.append(r_base)

    # B01/B02: Open Gap Hard Width Grid vs Soft Slope Penalty
    for nm, slo, shi in [
        ("B01_GAP_W_-2_3.0", -2.0, 3.0),
        ("B01_GAP_W_-2_3.5", -2.0, 3.5),
        ("B01_GAP_W_-2_5.5", -2.0, 5.5),
        ("B01_GAP_W_-2_6.5", -2.0, 6.5),
        ("B02_GAP_W_-3_4.5", -3.0, 4.5),
        ("B02_GAP_W_-4_4.5", -4.0, 4.5),
        ("B02_GAP_W_-1_4.5", -1.0, 4.5),
    ]:
        row, _ = run_referee(df, px, l50, nm, sc_l51, p5_ref=p5_ref, slo=slo, shi=shi)
        ref_rows.append(row)

    # Soft Slope Open Gap: inside [-2.0, +4.5] = 0 pen; outside up to [-4.5, +7.0] deduct K pts per 1% breach!
    for k_hi, k_lo, tag in [
        (6.0, 0.0, "B01_SOFT_HI_k6"),
        (10.0, 0.0, "B01_SOFT_HI_k10"),
        (0.0, 6.0, "B02_SOFT_LO_k6"),
        (0.0, 10.0, "B02_SOFT_LO_k10"),
        (8.0, 8.0, "B012_SOFT_BOTH_k8"),
        (5.0, 5.0, "B012_SOFT_BOTH_k5"),
    ]:
        pen_hi = np.where(gap > 4.5, np.where(k_hi > 0, (gap - 4.5) * k_hi, 1e9), 0.0)
        pen_lo = np.where(gap < -2.0, np.where(k_lo > 0, (-2.0 - gap) * k_lo, 1e9), 0.0)
        sc_g = np.where(sc_l51 >= 95.0, sc_l51 - pen_hi - pen_lo, sc_l51)
        slo_e = -4.5 if k_lo > 0 else -2.0
        shi_e = 7.0 if k_hi > 0 else 4.5
        row, _ = run_referee(df, px, l50, tag, sc_g, p5_ref=p5_ref, slo=slo_e, shi=shi_e)
        ref_rows.append(row)

    # B03: Score Threshold Safe Width (92..100)
    for thr_v in (92.0, 93.0, 94.0, 96.0, 98.0, 100.0):
        row, _ = run_referee(df, px, l50, f"B03_THR_{thr_v:.0f}", sc_l51, p5_ref=p5_ref, thr=thr_v)
        ref_rows.append(row)

    # B04: VOL1D Hard Veto vs Soft Slope Penalty (allowing super-high-score non-POL to pass!)
    # Formula: when br != POL & prev_avm < 1.5 & avm >= 1.5, deduct linear penalty as avm rises above 1.5
    for tag, pen_arr in [
        ("B04_V1D_OFF_L50", np.zeros(len(df))),
        ("B04_V1D_SOFT_p8", np.where(v1d_m, 8.0, 0.0)),
        ("B04_V1D_SOFT_p12", np.where(v1d_m, 12.0, 0.0)),
        ("B04_V1D_SOFT_p18", np.where(v1d_m, 18.0, 0.0)),
        ("B04_V1D_RAMP_15_25", np.where((br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c > 1.5), np.clip((avm_c - 1.5) / 1.0, 0.0, 1.5) * 15.0, 0.0)),
        ("B04_V1D_RAMP_16_24", np.where((br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c > 1.6), np.clip((avm_c - 1.6) / 0.8, 0.0, 1.5) * 18.0, 0.0)),
    ]:
        sc_v = np.where(sc_l50 >= 95.0, sc_l50 - pen_arr, sc_l50)
        row, _ = run_referee(df, px, l50, tag, sc_v, p5_ref=p5_ref)
        ref_rows.append(row)

    # B05: POL Lone Wolf (n=1) Hard Veto vs Soft Penalty (-8 / -12 / -18 pts on lone wolf)
    # Reconstruct lone-wolf POL rows directly from sc48_raw >= 95 where L5.0 kicked them only for n=1
    m_lw = (br == "POL") & (sc48_raw >= 95.0) & (pol_d_cnt == 1) & (sc_l51 < 0)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    z_gap = df["zsxq_gap"].to_numpy(np.float64)
    strict_kick = (abps < 3.5) & (((b_cnt == 0.0) & (fc_full < 30.0)) | (z_win & ((z_gap > 14.0) | (z30 < 3.0))))
    m_lw_clean = m_lw & (~strict_kick)
    for tag, pen_lw in [("B05_LW_OFF_ALLOW", 0.0), ("B05_LW_SOFT_p8", 8.0), ("B05_LW_SOFT_p12", 12.0), ("B05_LW_SOFT_p18", 18.0)]:
        sc_w = np.where(m_lw_clean, sc48_raw - pen_lw, sc_l51)
        row, _ = run_referee(df, px, l50, tag, sc_w, p5_ref=p5_ref)
        ref_rows.append(row)

    # B06: POL microcap strict kick (abps<3.5 & low_inst) -> Soft Penalty (-6 / -12 / ramp) vs Hard Kick
    m_sk = (br == "POL") & (sc48_raw >= 95.0) & strict_kick & (pol_d_cnt >= 2)
    for tag, pen_sk in [("B06_MICRO_OFF", 0.0), ("B06_MICRO_SOFT_p8", 8.0), ("B06_MICRO_SOFT_p14", 14.0)]:
        sc_sk = np.where(m_sk, sc48_raw - pen_sk, sc_l51)
        row, _ = run_referee(df, px, l50, tag, sc_sk, p5_ref=p5_ref)
        ref_rows.append(row)

    # B08: POL >180B continuous ramp (120B..280B -> 0..-5 pts vs hard step >180B -> -3 pts)
    old_gt180 = np.where((br == "POL") & (sc_l51 >= 95.0) & (amt_yi > 180.0), -3.0, 0.0)
    ramp_gt180 = np.where((br == "POL") & (sc_l51 >= 95.0), -5.0 * np.clip((amt_yi - 120.0) / 160.0, 0.0, 1.0), 0.0)
    sc_amt_ramp = np.where(sc_l51 >= 95.0, sc_l51 - old_gt180 + ramp_gt180, sc_l51)
    row, _ = run_referee(df, px, l50, "B08_POL_AMT_RAMP", sc_amt_ramp, p5_ref=p5_ref)
    ref_rows.append(row)

    rdf = pd.DataFrame(ref_rows)
    rdf.to_csv(OUT_DIR / "layer1_referee_showdown.csv", index=False)
    print("\n=== PART B: LAYER-1 3-WAY REFEREE SHOWDOWN ===")
    print(rdf.to_string(index=False))
    print(f"\nLayer-1 done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
