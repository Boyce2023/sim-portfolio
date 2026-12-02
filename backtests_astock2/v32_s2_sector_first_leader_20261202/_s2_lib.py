#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_s2_lib.py
Shared strictly causal scoring architectures (Families A, B, C, D, E) + V3.2 context extension
& exact s5a_strict parity sync + 7-metric window evaluator + S3 overlap diagnostics.
Zero financial items, zero banned libs, 100% causal at signal day ts.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _core_sim as cs  # noqa: E402
import _metrics as mt  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402

WINDOWS_4 = (
    ("IS", "2021-01-04", "2024-12-31"),
    ("OOS", "2025-01-01", "2026-11-27"),
    ("5Y", "2022-01-01", "2026-11-27"),
    ("6Y", "2021-01-04", "2026-11-27"),
)


def compute_s2_families(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute purely causal S2 candidate scores across Families A, B, C, D, E.
    Strictly day-ts causal features only; zero forward or financial columns read.
    """
    out = df.copy()
    sc0 = out["sc_orig"].to_numpy(np.int64)
    tie0 = out["tie_orig"].to_numpy(np.float32)

    valid_sw2 = (out["sw2"].astype(str) != "未知").to_numpy(bool) & (out["sw2_lcnt"].to_numpy(np.int32) >= 5)
    sw2_el = np.nan_to_num(out["sw2_el"].to_numpy(np.float64), nan=0.5)
    rk_el = out["sw2_rk_el"].to_numpy(np.int32)
    rk_r1 = out["sw2_rk_r1"].to_numpy(np.int32)
    rk_r5 = out["sw2_rk_r5"].to_numpy(np.int32)
    rk_r20 = out["sw2_rk_r20"].to_numpy(np.int32)
    d5 = np.nan_to_num(out["sw2_d5"].to_numpy(np.float64), nan=0.5)
    d20 = np.nan_to_num(out["sw2_d20"].to_numpy(np.float64), nan=0.5)
    zt5 = np.nan_to_num(out["sw2_zt5"].to_numpy(np.float64), nan=0.0)
    zt1_c = out["sw2_zt1_cnt"].to_numpy(np.int32)
    inst_raw = out["sw2_inst_l3"].to_numpy(np.float64)
    inst_fin = np.isfinite(inst_raw)
    inst = np.where(inst_fin, inst_raw, 0.0)
    streak = np.nan_to_num(out["sw2_streak"].to_numpy(np.float64), nan=0.0)
    shr = np.nan_to_num(out["sw2_sh_ratio"].to_numpy(np.float64), nan=1.0)
    sw2_r5 = np.nan_to_num(out["sw2_r5"].to_numpy(np.float64), nan=0.0)
    sw2_r20 = np.nan_to_num(out["sw2_r20"].to_numpy(np.float64), nan=0.0)
    sw2_dd40_min10 = np.nan_to_num(out["sw2_dd40_min10"].to_numpy(np.float64), nan=0.0)
    pab20 = np.nan_to_num(out["sw2_pab20"].to_numpy(np.float64), nan=0.5)

    # Stock-level causal features
    r1 = np.nan_to_num(out["r1"].to_numpy(np.float64), nan=0.0)
    r5 = np.nan_to_num(out["r5"].to_numpy(np.float64), nan=0.0)
    r20 = np.nan_to_num(out["r20"].to_numpy(np.float64), nan=0.0)
    pos180 = np.nan_to_num(out["pos180"].to_numpy(np.float64), nan=0.5)
    brk180 = np.nan_to_num(out["brk180"].to_numpy(np.float64), nan=0.5)
    amt20v60 = np.nan_to_num(out["amt20v60"].to_numpy(np.float64), nan=1.0)
    amtr20 = np.nan_to_num(out["amtr20"].to_numpy(np.float64), nan=1.0)
    ac_gt_ma20 = out["ac_gt_ma20"].to_numpy(bool)
    intra_r1 = np.nan_to_num(out["intra_r1_rk"].to_numpy(np.float64), nan=0.5)
    intra_r5 = np.nan_to_num(out["intra_r5_rk"].to_numpy(np.float64), nan=0.5)
    intra_r20 = np.nan_to_num(out["intra_r20_rk"].to_numpy(np.float64), nan=0.5)
    intra_brk = np.nan_to_num(out["intra_brk180_rk"].to_numpy(np.float64), nan=0.5)
    fh_sq = np.nan_to_num(out["fh_sq"].to_numpy(np.float64), nan=0.0)
    fh_cnt = np.nan_to_num(out["fh_cnt"].to_numpy(np.float64), nan=0.0)

    # KPL PIT concept features
    kpl_5d_rk = out["kpl_best_5d_rk"].to_numpy(np.int32)
    kpl_1d_rk = out["kpl_best_1d_rk"].to_numpy(np.int32)
    kpl_rot_rk = out["kpl_best_rot_rk"].to_numpy(np.int32)
    kpl_1d_cnt = out["kpl_best_1d_cnt"].to_numpy(np.int32)
    kpl_5d_cnt = out["kpl_best_5d_cnt"].to_numpy(np.int32)
    kpl_20d_cnt = out["kpl_best_20d_cnt"].to_numpy(np.int32)
    kpl_5d_days = out["kpl_best_5d_days"].to_numpy(np.int32)
    kpl_accel = out["kpl_best_accel"].to_numpy(np.float64)
    kpl_in_5d = out["kpl_in_5d"].to_numpy(np.int32)
    kpl_intra_r5 = np.nan_to_num(out["kpl_intra_r5_rk"].to_numpy(np.float64), nan=0.5)
    kpl_intra_brk = np.nan_to_num(out["kpl_intra_brk_rk"].to_numpy(np.float64), nan=0.5)

    # Stock leader score without 1-day climax chase (shared Stage-2 intra-sector leader boost)
    ldr_brk = np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0))
    ldr_pos = np.where(ac_gt_ma20 & (pos180 <= 0.88), 4, np.where(pos180 > 0.94, -4, 0))
    ldr_fresh = np.where((intra_r5 >= 0.65) & (r20 <= 0.45), 4, np.where(r20 > 0.70, -4, 0))
    ldr_boost = ldr_brk + ldr_pos + ldr_fresh

    # =========================================================================
    # Family D: Minimal Cold-Sector Isolation Gate (keep sc_orig & tie_orig exact)
    # =========================================================================
    # D1: Drop extreme cold isolated stocks (rk_el > 30 or invalid sw2)
    out["sc_D1_cold30"] = np.where(valid_sw2 & (rk_el <= 30), sc0, -999)
    out["sc_D2_cold20"] = np.where(valid_sw2 & (rk_el <= 20), sc0, -999)
    out["sc_D3_cold_shr"] = np.where(valid_sw2 & (rk_el <= 30) & ((shr >= 1.0) | (zt1_c >= 1)), sc0, -999)
    out["sc_D4_cold35"] = np.where(valid_sw2 & (rk_el <= 35), sc0, -999)

    # =========================================================================
    # Family A: Bring sw2_el / sub-items directly into total score sc + cold penalty
    # =========================================================================
    a1_sec = np.where(~valid_sw2, -14, np.where(rk_el <= 8, 8, np.where(rk_el <= 18, 5, np.where(rk_el > 30, -10, 0))))
    a1_vol = np.where(shr >= 1.15, 4, np.where(shr < 0.95, -4, 0))
    out["sc_A1_sw2el"] = sc0 + a1_sec + a1_vol

    a2_rot = np.where(d5 >= 0.70, 6, np.where(d5 >= 0.50, 3, np.where(d5 < 0.30, -6, 0)))
    a2_zt = np.where(zt5 >= 0.020, 4, np.where((zt1_c == 0) & (zt5 < 0.008), -6, 0))
    a2_inst = np.where(inst >= 0.30, 4, np.where(inst_fin & (inst < -0.30), -4, 0))
    a2_cold = np.where((~valid_sw2) | (rk_el > 30), -10, 0)
    out["sc_A2_sub"] = sc0 + a2_rot + a2_zt + a2_inst + a1_vol + a2_cold

    # =========================================================================
    # Family B: Two-Stage Fresh Rotation Ignition Sector Top K -> Intra-Sector True Leader
    # Avoids chasing extended S3-like 20d sectors; highlights 1-5d rotation + volume + pullback
    # =========================================================================
    # Build sector-level ignition score on valid_sw2 per ts
    sec_df = out[valid_sw2].groupby(["ts", "sw2_id"], as_index=False).agg(
        d5=("sw2_d5", "first"),
        d20=("sw2_d20", "first"),
        zt5=("sw2_zt5", "first"),
        zt1_cnt=("sw2_zt1_cnt", "first"),
        inst=("sw2_inst_l3", "first"),
        shr=("sw2_sh_ratio", "first"),
        r5=("sw2_r5", "first"),
        r20=("sw2_r20", "first"),
        dd40=("sw2_dd40_min10", "first"),
        streak=("sw2_streak", "first"),
        rk_el=("sw2_rk_el", "first"),
        rk_r5=("sw2_rk_r5", "first"),
        rk_r20=("sw2_rk_r20", "first"),
        pab20=("sw2_pab20", "first"),
    )
    # B: Fresh rotation score (favors d5/r5 + volume surge + pullback from 40d high + limit-ups, penalizes S3 extended streak>=2 / r20>=18%)
    b_ign = (
        0.35 * sec_df["d5"].fillna(0.5)
        + 0.20 * np.clip((sec_df["shr"].fillna(1.0) - 0.80) / 0.60, 0.0, 1.0)
        + 0.20 * np.clip(sec_df["zt5"].fillna(0.0) * 15.0, 0.0, 1.0)
        + 0.15 * np.where(sec_df["dd40"].fillna(0.0) <= -0.04, 1.0, 0.3)
        + 0.10 * np.clip((sec_df["inst"].fillna(0.0) + 1.0) / 2.0, 0.0, 1.0)
        - 0.20 * np.where((sec_df["streak"].fillna(0.0) >= 2.0) | (sec_df["r20"].fillna(0.0) >= 0.18), 1.0, 0.0)
    )
    sec_df["B_sec_sc"] = b_ign
    sec_df = sec_df.sort_values(["ts", "B_sec_sc", "d5", "sw2_id"], ascending=[True, False, False, True])
    sec_df["B_sec_rk"] = sec_df.groupby("ts").cumcount() + 1

    # C: Broad mainline composite score (d20 + d5 + zt5 + inst + shr, similar to S1 mainline logic)
    c_main = (
        0.30 * sec_df["d20"].fillna(0.5)
        + 0.30 * sec_df["d5"].fillna(0.5)
        + 0.15 * np.clip(sec_df["zt5"].fillna(0.0) * 12.0, 0.0, 1.0)
        + 0.15 * np.clip((sec_df["inst"].fillna(0.0) + 1.0) / 2.0, 0.0, 1.0)
        + 0.10 * np.clip((sec_df["shr"].fillna(1.0) - 0.85) / 0.50, 0.0, 1.0)
    )
    sec_df["C_sec_sc"] = c_main
    sec_df = sec_df.sort_values(["ts", "C_sec_sc", "d20", "sw2_id"], ascending=[True, False, False, True])
    sec_df["C_sec_rk"] = sec_df.groupby("ts").cumcount() + 1

    m_sec = out[["ts", "sw2_id"]].merge(
        sec_df[["ts", "sw2_id", "B_sec_rk", "B_sec_sc", "C_sec_rk", "C_sec_sc"]],
        on=["ts", "sw2_id"], how="left",
    )
    b_rk = m_sec["B_sec_rk"].fillna(999).to_numpy(np.int32)
    b_sc = m_sec["B_sec_sc"].fillna(0.0).to_numpy(np.float64)
    c_rk = m_sec["C_sec_rk"].fillna(999).to_numpy(np.int32)
    c_sc = m_sec["C_sec_sc"].fillna(0.0).to_numpy(np.float64)
    out["B_sec_rk"] = b_rk
    out["C_sec_rk"] = c_rk

    # B variants: Top K fresh rotation sectors -> intra-sector true leader
    # Note: hard gate (-40 outside Top K) + intra-sector leader pts (+0..+12)
    for top_k in (6, 10, 14):
        b_gate = np.where(valid_sw2 & (b_rk <= top_k), np.where(b_rk <= 3, 6, 3), -40)
        # Anti-S3 extended filter variant vs unconstrained
        out[f"sc_B_top{top_k}"] = sc0 + b_gate + ldr_boost
    b_anti_s3 = np.where((rk_r20 <= 5) & (streak >= 2), -12, 0)
    out["sc_B_top10_antiS3"] = sc0 + np.where(valid_sw2 & (b_rk <= 10), 4, -40) + ldr_boost + b_anti_s3

    # C variants: Broad Mainline Top K SW2 -> intra-sector true leader
    for top_k in (6, 10, 14):
        c_gate = np.where(valid_sw2 & (c_rk <= top_k), np.where(c_rk <= 4, 6, 3), -40)
        out[f"sc_C_top{top_k}"] = sc0 + c_gate + ldr_boost
    # C pure gate (keep sc0 pure inside Top K sw2_el/C_sec_rk)
    out["sc_C_pure_top10"] = np.where(valid_sw2 & (c_rk <= 10), sc0, -999)
    out["sc_C_pure_top15"] = np.where(valid_sw2 & (c_rk <= 15), sc0, -999)

    # =========================================================================
    # Family E: Local KPL PIT Concept Dual-Track (KPL-only & SW2 + KPL Dual-Track)
    # =========================================================================
    # E1: Pure KPL PIT concept two-stage (Top K 5d KPL concept -> intra-concept leader)
    e1_ldr = np.where((kpl_intra_brk >= 0.70) & (kpl_intra_r5 >= 0.60), 6, np.where(kpl_intra_brk >= 0.50, 2, -2))
    e1_direct = np.where(kpl_in_5d >= 1, 3, 0)
    for top_k in (5, 8, 12):
        e1_gate = np.where((kpl_5d_rk <= top_k) & (kpl_1d_cnt >= 1), np.where(kpl_5d_rk <= 3, 6, 3), -40)
        out[f"sc_E1_kpl_top{top_k}"] = sc0 + e1_gate + e1_ldr + e1_direct
    out["sc_E1_pure_top8"] = np.where((kpl_5d_rk <= 8) & (kpl_1d_cnt >= 1), sc0, -999)

    # E2: Dual-Track (SW2 + KPL PIT) Resonance Two-Stage
    # Based on IS physical discovery: BOTH sw2_el<=15 & kpl_5d<=8 beats either-alone & both-cold!
    dual_both_15_8 = valid_sw2 & (c_rk <= 15) & (kpl_5d_rk <= 8)
    dual_either_strong = valid_sw2 & ((c_rk <= 6) | ((kpl_5d_rk <= 4) & (kpl_1d_cnt >= 2) & (rk_el <= 25)))
    dual_both_cold = (~valid_sw2) | ((rk_el > 25) & (kpl_5d_rk > 10))
    e2_gate = np.where(dual_both_15_8, 8, np.where(dual_either_strong, 3, np.where(dual_both_cold, -40, -10)))
    out["sc_E2_dual_res"] = sc0 + e2_gate + ldr_boost + e1_direct
    # Strict BOTH-track hard gate: must be Top 15 SW2 AND Top 8/10 KPL!
    out["sc_E2_both_strict"] = np.where(valid_sw2 & (c_rk <= 15) & (kpl_5d_rk <= 10), sc0 + ldr_brk + np.where(shr >= 1.05, 3, 0), -999)
    # Soft Dual-Track (sc0 + dual resonance bonus/cold penalty, keeping full universe reachable if high sc0)
    e2_soft = np.where(dual_both_15_8, 8, np.where(dual_both_cold, -12, np.where(valid_sw2 & ((c_rk <= 15) | (kpl_5d_rk <= 8)), 2, -4)))
    out["sc_E2_dual_soft"] = sc0 + e2_soft + np.where(shr >= 1.15, 3, 0)

    # E3: Dual-Track Fresh Rotation Ignition (KPL accel + SW2 fresh rotation, anti-S3)
    kpl_rot_hot = (kpl_rot_rk <= 8) & (kpl_1d_cnt >= 2) & (kpl_accel >= 0.90)
    e3_gate = np.where(valid_sw2 & (b_rk <= 14) & kpl_rot_hot, 8, np.where(valid_sw2 & ((b_rk <= 8) | kpl_rot_hot), 2, -40))
    out["sc_E3_dual_rot"] = sc0 + e3_gate + ldr_boost + b_anti_s3

    # Also build clean unified tiebreaker combining stock multi-wave + sector strength + KPL 5d rank
    tie_sec = (
        np.nan_to_num(out["rk_wave"].to_numpy(np.float32), nan=0.0)
        + 0.25 * sw2_el.astype(np.float32)
        + 0.15 * np.where(kpl_5d_rk <= 20, (21.0 - kpl_5d_rk) / 20.0, 0.0).astype(np.float32)
    ).astype(np.float32)
    out["tie_sec"] = tie_sec

    return out


def extend_ctx_with_s2_candidates(ctx: dict, nf_dir: Path, cand_df: pd.DataFrame, cutoff_str: str | None = None) -> dict:
    """
    Extend ctx['env'] with any tickers present in cand_df (so sim_v32 executes real K-line prices),
    and populate exact s5a_strict tags in ctx['v3_tags'] matching _v32_sim_engine.py 100%.
    """
    env = ctx["env"]
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, "2021-01-04", side="left"))
    i1 = (int(np.searchsorted(dates_all, cutoff_str, side="right")) - 1) if cutoff_str else (len(dates_all) - 1)
    sl = slice(i0, i1 + 1)
    dates = dates_all[sl]
    assert len(dates) == env.T and dates[0] == env.dates[0] and dates[-1] == env.dates[-1]

    tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    d2ts = {str(d): i for i, d in enumerate(env.dates)}

    extra = sorted({str(tk) for tk in cand_df["ticker"].unique() if str(tk) in t2j_all and str(tk) not in tk2m})
    if extra:
        cs._extend_env_tickers(env, nf_dir, sl, dates, tickers_all, codes_all, bt_all, t2j_all, tk2m, extra)

    v3_tags = ctx["v3_tags"]
    parity_mm = 0
    for r in cand_df[["ts", "ticker", "s5a_strict"]].itertuples(index=False):
        ts = int(r.ts)
        m = tk2m.get(str(r.ticker), -1)
        if m < 0:
            continue
        s5_hit = bool(r.s5a_strict)
        key = (ts, m)
        if key in v3_tags:
            if bool(v3_tags[key].get("s5a_strict", False)) != s5_hit:
                parity_mm += 1
        else:
            v3_tags[key] = {"s5a_strict": s5_hit}
    assert parity_mm == 0, f"s5a_strict parity mismatches={parity_mm}"
    ctx["_tk2m"] = tk2m
    ctx["_d2ts"] = d2ts
    return ctx


def build_s2_sigs_from_df(
    ctx: dict,
    df_sub: pd.DataFrame,
    score_col: str,
    tie_col: str,
    thr: int,
    top_k: int = 12,
) -> dict[int, list[dict]]:
    """Build ctx['sigs']['S2'] sorted deterministically by (score desc, tie desc, j asc)."""
    env = ctx["env"]
    d2ts = ctx["_d2ts"]
    tk2m = ctx["_tk2m"]
    sub = df_sub[df_sub[score_col] >= thr].copy()
    if sub.empty:
        return {}
    sub = sub.sort_values(
        by=["ts", score_col, tie_col, "j"],
        ascending=[True, False, False, True],
    )
    sigs: dict[int, list[dict]] = {}
    for ts_v, g in sub.groupby("ts", sort=False):
        ts = int(ts_v)
        if ts < 0 or ts >= env.T - 1:
            continue
        lst = []
        for rk, row in enumerate(g.head(top_k).itertuples(index=False), 1):
            m = tk2m.get(str(row.ticker))
            if m is None:
                continue
            sc_val = int(getattr(row, score_col))
            lst.append({
                "m": int(m),
                "score": sc_val,
                "rank": rk,
                "buyable_next": bool(row.buyable_next),
                "gap_pct": float(row.gap_pct) if np.isfinite(row.gap_pct) else 0.0,
                "name": str(row.name),
                "sw2": str(row.sw2),
            })
        if lst:
            sigs[ts] = lst
    return sigs


def eval_windows(env, res: dict, windows: tuple[tuple[str, str, str], ...] = WINDOWS_4) -> dict:
    """Standard 7+ metric window evaluator matching V3.2 / S1 audit standards."""
    out = {}
    dates = env.dates
    tr = res["trades"]
    for wname, lo, hi in windows:
        if lo > str(dates[-1]):
            continue
        hi_c = min(hi, str(dates[-1]))
        d = mt.compute_window_metrics(dates, env.c3c, res["daily_ret"], res["held_frac"], tr, lo, hi_c, is_dual=False)
        sub = tr[(tr["signal_date"] >= lo) & (tr["signal_date"] <= hi_c)] if not tr.empty else tr
        if not sub.empty:
            ra = sub["ret"].to_numpy(dtype=np.float64)
            wins = ra[ra > 0]
            losses = ra[ra <= 0]
            payoff = (
                float(np.mean(wins)) / abs(float(np.mean(losses)))
                if (len(wins) > 0 and len(losses) > 0 and abs(float(np.mean(losses))) > 1e-9)
                else (99.0 if len(losses) == 0 and len(wins) > 0 else 0.0)
            )
            pf = (
                float(np.sum(wins)) / abs(float(np.sum(losses)))
                if (len(losses) > 0 and abs(float(np.sum(losses))) > 1e-9)
                else (99.0 if len(wins) > 0 else 0.0)
            )
            sr = np.sort(ra)
            ex3_mult = float(d["mult"])
            ex1_mult = float(d["mult"])
            for k_ex, r_top in enumerate(sr[-min(3, len(sr)):]):
                if r_top > 0:
                    ex3_mult /= max(0.05, 1.0 + float(r_top))
                    if k_ex == min(3, len(sr)) - 1:
                        ex1_mult /= max(0.05, 1.0 + float(r_top))
            d["payoff_ratio"] = round(payoff, 2)
            d["profit_factor"] = round(pf, 2)
            d["ex_top1_mult"] = round(ex1_mult, 3)
            d["ex_top3_mult"] = round(ex3_mult, 3)
            for st in ("S1", "S2", "S3", "S4"):
                d[f"n_{st}"] = int((sub["orig_strat"] == st).sum())
        else:
            d["payoff_ratio"] = None
            d["profit_factor"] = None
            d["ex_top1_mult"] = 1.0
            d["ex_top3_mult"] = 1.0
            for st in ("S1", "S2", "S3", "S4"):
                d[f"n_{st}"] = 0
        out[wname] = d
    return out


def compute_s3_collision_stats(ctx: dict, s2_sigs: dict[int, list[dict]], s2_thr: int, lo: str, hi: str) -> dict:
    """Measure sector overlap & same-day collisions between S2 and S3 (after s5a_strict)."""
    env = ctx["env"]
    v3_tags = ctx["v3_tags"]
    s3_sigs = ctx["sigs"]["S3"]
    s3_thr = 118
    dates = env.dates

    n_s3_days = 0
    n_both_days = 0
    n_same_sw2 = 0
    n_same_ticker = 0
    for ts in range(env.T - 1):
        ds = str(dates[ts])
        if ds < lo or ds > hi:
            continue
        c3 = [c for c in s3_sigs.get(ts, []) if int(c["score"]) >= s3_thr and not v3_tags.get((ts, c["m"]), {}).get("s5a_strict", False) and c["buyable_next"]]
        if not c3:
            continue
        n_s3_days += 1
        c2 = [c for c in s2_sigs.get(ts, []) if int(c["score"]) >= s2_thr and not v3_tags.get((ts, c["m"]), {}).get("s5a_strict", False) and c["buyable_next"]]
        if not c2:
            continue
        n_both_days += 1
        if str(c2[0]["sw2"]) == str(c3[0]["sw2"]):
            n_same_sw2 += 1
        if int(c2[0]["m"]) == int(c3[0]["m"]):
            n_same_ticker += 1
    return {
        "n_s3_days": n_s3_days,
        "n_both_s2_s3_days": n_both_days,
        "n_same_sw2": n_same_sw2,
        "same_sw2_pct_of_both": round(n_same_sw2 / max(n_both_days, 1) * 100.0, 1),
        "n_same_ticker": n_same_ticker,
    }
