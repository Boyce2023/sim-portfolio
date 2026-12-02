#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_a_v32_slice_baseline.py
Stage 1 Baseline (No Factor Edits):
  1. IS (2021-2024) day-offset terrain anatomy (S1/S2/S3/S4 standalone + V3.2 merged)
  2. Seamless 100% single-slot integration into V23.0 (and V22.0 ref) under C_STRICT & ALL_EMPTY_T1,
     reporting standalone S1/S2/S3/S4 before merged S1>S3>S2>S4, across 30/60/90/120/150 bps.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_midday_extension_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _midday_helpers as mh  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def build_terrain_table(ctx: dict, trades_by_fam: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Strictly on IS (entry_date <= 2024-12-31), dissect d=0..20(30) forward 1d/2d/3d/5d edge."""
    env = ctx["env"]
    dates = env.dates
    tk2m = ctx["tk2m"]
    rows = []
    for fam, tr_df in trades_by_fam.items():
        is_tr = tr_df[tr_df["entry_date"] <= "2024-12-31"].copy()
        max_d = 30 if fam == "S1" else 20
        for d in range(max_d + 1):
            for H in (1, 2, 3, 5):
                rets, ld_next = [], 0
                for tr in is_tr.itertuples(index=False):
                    m = tk2m[str(tr.ticker)]
                    t0 = int(tr.ent_t) + d
                    t1 = t0 + H
                    if t1 >= env.T or str(dates[t1]) > "2024-12-31":
                        continue
                    if not (env.ht[t0, m] and env.buy_d[t0, m] and np.isfinite(env.ao[t0, m]) and env.ao[t0, m] > 0):
                        continue
                    pac_v = float(env.pac[t0, m]) if np.isfinite(env.pac[t0, m]) else float(env.ac_ff[t0 - 1, m])
                    if pac_v > 0:
                        gap = float(env.ao[t0, m]) / pac_v - 1.0
                        if gap > 0.05:
                            continue
                    # Next-day sellable check
                    if not (env.ht[t0 + 1, m] and env.sell_d[t0 + 1, m]):
                        ld_next += 1
                    # Find exit on t1 (roll forward if suspended/limit-down)
                    tx = t1
                    while tx < env.T and not (env.ht[tx, m] and env.sell_d[tx, m] and np.isfinite(env.ao[tx, m]) and env.ao[tx, m] > 0):
                        tx += 1
                    if tx < env.T and str(dates[tx]) <= "2024-12-31":
                        r_net = (float(env.ao[tx, m]) * 0.99825) / (float(env.ao[t0, m]) * 1.00125) - 1.0
                        rets.append(r_net)
                arr = np.array(rets, dtype=float)
                rows.append({
                    "fam": fam, "day_offset": d, "hold_H": H, "n": int(len(arr)),
                    "wr_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else np.nan,
                    "mean_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else np.nan,
                    "med_pct": round(float(np.median(arr) * 100.0), 2) if len(arr) else np.nan,
                    "big_meat_ge5_pct": round(float((arr >= 0.05).mean() * 100.0), 1) if len(arr) else np.nan,
                    "deep_wash_le_m3_pct": round(float((arr <= -0.03).mean() * 100.0), 1) if len(arr) else np.nan,
                    "next_day_unsellable": int(ld_next),
                })

        # Event anchor 1: Post-divergence first green bounce on IS
        for H in (1, 2, 3, 5):
            ev_rets = []
            for tr in is_tr.itertuples(index=False):
                m = tk2m[str(tr.ticker)]
                et = int(tr.ent_t)
                saw_red = False
                for d in range(1, max_d + 1):
                    ts = et + d - 1
                    t0 = et + d
                    if t0 + H >= env.T or str(dates[t0 + H]) > "2024-12-31":
                        break
                    r_ts = float(env.ac_ff[ts, m] / env.ac_ff[ts - 1, m] - 1.0) if (ts >= 1 and env.ac_ff[ts - 1, m] > 0) else 0.0
                    if r_ts < 0:
                        saw_red = True
                    elif saw_red and r_ts > 0.01:
                        if env.ht[t0, m] and env.buy_d[t0, m] and env.ao[t0, m] > 0:
                            tx = t0 + H
                            while tx < env.T and not (env.ht[tx, m] and env.sell_d[tx, m] and env.ao[tx, m] > 0):
                                tx += 1
                            if tx < env.T and str(dates[tx]) <= "2024-12-31":
                                ev_rets.append((float(env.ao[tx, m]) * 0.99825) / (float(env.ao[t0, m]) * 1.00125) - 1.0)
                        break
            arr = np.array(ev_rets, dtype=float)
            rows.append({
                "fam": fam, "day_offset": -1, "hold_H": H, "n": int(len(arr)),
                "wr_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else np.nan,
                "mean_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else np.nan,
                "med_pct": round(float(np.median(arr) * 100.0), 2) if len(arr) else np.nan,
                "big_meat_ge5_pct": round(float((arr >= 0.05).mean() * 100.0), 1) if len(arr) else np.nan,
                "deep_wash_le_m3_pct": round(float((arr <= -0.03).mean() * 100.0), 1) if len(arr) else np.nan,
                "next_day_unsellable": 0,
            })
    return pd.DataFrame(rows)


def build_picks_from_v32_slices(
    env_ad: dict,
    ctx: dict,
    trades_by_fam: dict[str, pd.DataFrame],
    slice_windows: dict[str, tuple[int, int]],
    fams_order: tuple[str, ...],
    gap_cap_pct: float = 4.0,
) -> dict[int, list[dict]]:
    """Build deterministic causal candidate dict picks_by_t over env_ad calendar for given V3.2 slice windows."""
    v3_env = ctx["env"]
    v3_d2t = {str(d): i for i, d in enumerate(v3_env.dates)}
    picks: dict[int, list[dict]] = {}
    for fam in fams_order:
        if fam not in slice_windows or fam not in trades_by_fam:
            continue
        d_lo, d_hi = slice_windows[fam]
        tr_df = trades_by_fam[fam]
        for tr in tr_df.itertuples(index=False):
            c6 = str(tr.code).zfill(6)
            j_ad = env_ad["c2j"].get(c6, -1)
            if j_ad < 0:
                continue
            ent_v3 = int(tr.ent_t)
            for d in range(d_lo, d_hi + 1):
                t_v3 = ent_v3 + d
                if t_v3 >= v3_env.T:
                    break
                ds = str(v3_env.dates[t_v3])
                t_ad = env_ad["d2i"].get(ds, -1)
                if t_ad < 0:
                    continue
                if not (env_ad["ht"][t_ad, j_ad] and env_ad["buy_d"][t_ad, j_ad] and env_ad["ao"][t_ad, j_ad] > 0):
                    continue
                op_g = float(env_ad["op_ret"][t_ad, j_ad]) * 100.0 if np.isfinite(env_ad["op_ret"][t_ad, j_ad]) else 0.0
                if op_g > gap_cap_pct or op_g < -5.0:
                    continue
                picks.setdefault(t_ad, []).append({
                    "j": j_ad, "code": c6, "name": str(tr.name), "strat": fam,
                    "slice_tag": f"{fam}_D{d_lo}_{d_hi}", "day_offset": d, "score": float(tr.score),
                })
    return picks


def main() -> None:
    t0 = time.time()
    print("[StepA] Loading V3.2 context & V23/V22 adapter environments...", flush=True)
    ctx = vs.load_v32_context(mh.r0.NF_FULL, mh.BD_FULL)
    trades_by_fam: dict[str, pd.DataFrame] = {}
    for name, spec in mh.STRAT_SETS:
        res_s, _ = vs.sim_v32(ctx, strat_spec=spec, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
        key = name.replace("_ALONE", "") if "_ALONE" in name else "V32_MERGE"
        trades_by_fam[key] = res_s["trades"]

    terrain_df = build_terrain_table(ctx, trades_by_fam)
    terrain_df.to_csv(OUT_DIR / "stage_a_terrain_is.csv", index=False)

    # Print concise IS terrain summary (H=2 and H=3) to inspect golden slices
    print("[StepA] IS Terrain (H=2, mean_pct top offsets per family):", flush=True)
    for fam in ("S1", "S2", "S3", "S4"):
        sub = terrain_df[(terrain_df["fam"] == fam) & (terrain_df["hold_H"] == 2) & (terrain_df["day_offset"] >= 0)]
        top_d = sub.sort_values("mean_pct", ascending=False).head(6)
        print(f"  {fam} top d (H=2): " + ", ".join(f"D{int(r.day_offset)}:{r.mean_pct:+.2f}%(wr{r.wr_pct}%,n={int(r.n)})" for r in top_d.itertuples()))
        ev_row = terrain_df[(terrain_df["fam"] == fam) & (terrain_df["hold_H"] == 2) & (terrain_df["day_offset"] == -1)].iloc[0]
        print(f"  {fam} div_bounce (H=2): {ev_row.mean_pct:+.2f}%(wr{ev_row.wr_pct}%,n={int(ev_row.n)})")

    # Define candidate IS-grounded golden slice windows (strictly locked from IS physics & terrain)
    slice_presets = {
        "FULL_ACTIVE": {"S1": (0, 29), "S2": (0, 9), "S3": (0, 9), "S4": (0, 19)},
        "GOLDEN_CORE_V1": {"S1": (0, 19), "S2": (6, 15), "S3": (0, 4), "S4": (1, 8)},
        "FAST_BURST_V2": {"S1": (0, 5), "S2": (8, 15), "S3": (0, 3), "S4": (0, 5)},
        "D0_FRESH_ONLY": {"S1": (0, 0), "S2": (0, 0), "S3": (0, 0), "S4": (0, 0)},
    }

    env_v23 = core.load_adapter_env("V23")
    env_v22 = core.load_adapter_env("V22")

    rows_res = []
    for short_ver, env_s in (("V23", env_v23), ("V22", env_v22)):
        for preset_nm, sl_map in slice_presets.items():
            # First independent S1, S2, S3, S4, then merged S1>S3>S2>S4
            fam_runs = [("S1", ("S1",)), ("S2", ("S2",)), ("S3", ("S3",)), ("S4", ("S4",)), ("MERGED_P", ("S1", "S3", "S2", "S4"))]
            for f_lbl, f_ord in fam_runs:
                if short_ver == "V22" and f_lbl != "MERGED_P":
                    continue
                pk = build_picks_from_v32_slices(env_s, ctx, trades_by_fam, sl_map, f_ord, gap_cap_pct=4.0)
                for emode in ("C_STRICT", "ALL_EMPTY_T1"):
                    if short_ver == "V22" and emode != "C_STRICT":
                        continue
                    for cap_d in (None, 3, 5):
                        if f_lbl != "MERGED_P" and cap_d is not None:
                            continue
                        for bps in (30, 120):
                            if (f_lbl != "MERGED_P" or emode != "C_STRICT") and bps != 30:
                                continue
                            sr = core.simulate_short_slot_overlay(env_s, pk, entry_mode=emode, rt_bps=bps, max_hold_days=cap_d)
                            ev = core.eval_adapter_metrics(env_s, sr, f"{short_ver}|{preset_nm}|{f_lbl}|{emode}|CAP{cap_d}|{bps}bps")
                            w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
                            rows_res.append({
                                "short_ver": short_ver, "preset": preset_nm, "fam": f_lbl,
                                "entry_mode": emode, "max_hold": cap_d or "NONE", "rt_bps": bps,
                                "n_ad_5y": w5["n_ad"], "ad_wr_pct": w5["ad_wr_pct"], "ad_mean_pct": w5["ad_mean_pct"],
                                "ad_mult": w5["ad_mult"], "ad_hold": w5["ad_avg_hold"],
                                "empty_filled_pct": ev["empty_filled_pct"], "n_missed_short": ev["n_missed_short"],
                                "n_ld_locks": ev["n_limitdown_locks"],
                                "ratio_5y": w5["ratio_vs_base"], "ratio_is": wis["ratio_vs_base"], "ratio_oos": woos["ratio_vs_base"],
                                "ratio_ex3_5y": w5["ratio_ex_top3"], "mdd_5y": w5["mdd_pct"], "delta_mdd_pp": w5["delta_mdd_pp"],
                            })

    res_df = pd.DataFrame(rows_res)
    res_df.to_csv(OUT_DIR / "stage_a_slice_results.csv", index=False)
    print(f"\n[StepA] V23 C_STRICT 30bps & 120bps key rows (elapsed {time.time()-t0:.1f}s, RSS={core.peak_rss_mb()} MB):")
    sub_p = res_df[(res_df["short_ver"] == "V23") & (res_df["entry_mode"] == "C_STRICT") & (res_df["max_hold"] == "NONE")]
    print(sub_p.to_string(index=False))


if __name__ == "__main__":
    main()
