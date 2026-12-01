#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 2 Question 3: V22.0 Empty/Trough Periods x V3.0 Complement Mechanism Audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from _q3_sim_lib import Q3Env, TRD_DAYS_YEAR
from _q3_sim_engine import simulate_borrow, eval_d15_windows, make_rebalanced_split
from _q3_report_md import write_markdown_report


def audit_pain_portrait(env: Q3Env) -> dict:
    """Part 1: Full 5Y V22.0 empty/trough portrait & V3.0 conditional overlap/returns."""
    df = env.df
    empty = (~df["v22_held"]).to_numpy(bool)
    mt_prev = df["mt_gate_prev"].fillna(False).to_numpy(bool)
    rot_prev = df["rot_gate_prev"].fillna(False).to_numpy(bool)
    dsp = df["days_since_pol_sig"].to_numpy(int)
    dd_prev = df["v22_dd_prev"].to_numpy(float)
    r20_prev = df["v22_ret20_prev"].to_numpy(float)
    st_prev = df["v22_empty_streak_prev"].to_numpy(int)

    regimes = [
        ("ALL_EMPTY", empty),
        ("EMPTY_MT_GATE_PREV", empty & mt_prev),
        ("EMPTY_ROT_GATE_PREV", empty & rot_prev),
        ("EMPTY_POL_T0_T1", empty & (dsp <= 1)),
        ("EMPTY_POL_T1_ONLY", empty & (dsp == 1)),
        ("EMPTY_POL_W1_T1_5", empty & (dsp >= 1) & (dsp <= 5)),
        ("EMPTY_POL_W2_T6_11", empty & (dsp >= 6) & (dsp <= 11)),
        ("EMPTY_POL_WIN_T1_10", empty & (dsp >= 1) & (dsp <= 10)),
        ("EMPTY_V22_DD10", empty & (dd_prev <= -0.10)),
        ("EMPTY_V22_RET20_NEG", empty & (r20_prev < 0.0)),
        ("EMPTY_STREAK_PREV_GE3", empty & (st_prev >= 3)),
        ("EMPTY_STREAK_INCL_GE3", empty & (st_prev >= 2)),
        ("EMPTY_STREAK_PREV_GE5", empty & (st_prev >= 5)),
        ("EMPTY_TROUGH_ANY", empty & ((dd_prev <= -0.10) | (r20_prev < 0.0))),
        ("EMPTY_MT_AND_STREAK3", empty & mt_prev & (st_prev >= 3)),
    ]

    v3_cols = [
        ("POLICY", "pol_held", "pol_ret"),
        ("ROTATION", "rot_held", "rot_ret"),
        ("MAINTREND", "mt_held", "mt_ret"),
        ("SLOT1", "s1_held", "s1_ret"),
    ]
    rows = []
    for rname, mask in regimes:
        n_d = int(mask.sum())
        csi_cum = (float(np.prod(1.0 + env.csi300_ret[mask])) - 1.0) * 100.0 if n_d else 0.0
        csi_ann = (float(np.prod(1.0 + env.csi300_ret[mask])) ** (TRD_DAYS_YEAR / n_d) - 1.0) * 100.0 if n_d else 0.0
        rec = {
            "regime": rname, "n_days": n_d,
            "pct_of_empty": round(n_d / int(empty.sum()) * 100.0, 2),
            "pct_of_all": round(n_d / env.T * 100.0, 2),
            "csi300_cum_pct": round(csi_cum, 2), "csi300_ann_pct": round(csi_ann, 2),
            "v3": {},
        }
        for vn, hcol, rcol in v3_cols:
            held_m = df[hcol].to_numpy(bool) & mask
            r_all = df[rcol].to_numpy(float)[mask]
            r_h = df[rcol].to_numpy(float)[held_m]
            # Fresh entries falling in mask
            en_dates = set(env.v3_dfs[vn]["entry_date"])
            mask_dates = set(df.loc[mask, "date"])
            n_fresh = len(en_dates & mask_dates)
            cum_all = (float(np.prod(1.0 + r_all)) - 1.0) * 100.0 if n_d else 0.0
            ann_all = (float(np.prod(1.0 + r_all)) ** (TRD_DAYS_YEAR / n_d) - 1.0) * 100.0 if n_d else 0.0
            ann_held = (float(np.prod(1.0 + r_h)) ** (TRD_DAYS_YEAR / len(r_h)) - 1.0) * 100.0 if len(r_h) else 0.0
            rec["v3"][vn] = {
                "held_days": int(held_m.sum()),
                "prob_held_pct": round(float(held_m.sum() / max(n_d, 1) * 100.0), 2),
                "n_fresh_entries": int(n_fresh),
                "cum_ret_pct": round(cum_all, 2),
                "ann_ret_pct": round(ann_all, 2),
                "mean_bp_day": round(float(r_all.mean() * 1e4), 2) if n_d else 0.0,
                "held_only_ann_pct": round(ann_held, 2),
                "held_only_bp_day": round(float(r_h.mean() * 1e4), 2) if len(r_h) else 0.0,
            }
        # Dual V3
        dual_held = (df["s1_held"].to_numpy(bool) | df["mt_held"].to_numpy(bool)) & mask
        r_d = df["v3_dual_ret"].to_numpy(float)[mask]
        rec["v3"]["DUAL_V3"] = {
            "held_days": int(dual_held.sum()),
            "prob_held_pct": round(float(dual_held.sum() / max(n_d, 1) * 100.0), 2),
            "n_fresh_entries": len((set(env.v3_dfs["SLOT1"]["entry_date"]) | set(env.v3_dfs["MAINTREND"]["entry_date"])) & set(df.loc[mask, "date"])),
            "cum_ret_pct": round((float(np.prod(1.0 + r_d)) - 1.0) * 100.0, 2) if n_d else 0.0,
            "ann_ret_pct": round((float(np.prod(1.0 + r_d)) ** (TRD_DAYS_YEAR / n_d) - 1.0) * 100.0, 2) if n_d else 0.0,
            "mean_bp_day": round(float(r_d.mean() * 1e4), 2) if n_d else 0.0,
        }
        rows.append(rec)

    # Extract top 8 longest V22 empty stretches
    stretches = []
    i = 0
    while i < env.T:
        if empty[i]:
            j = i
            while j < env.T and empty[j]:
                j += 1
            if j - i >= 5:
                sl = slice(i, j)
                stretches.append({
                    "start": env.cal[i], "end": env.cal[j - 1], "days": j - i,
                    "mt_gate_days": int(mt_prev[sl].sum()),
                    "csi300_pct": round((float(np.prod(1.0 + env.csi300_ret[sl])) - 1.0) * 100.0, 2),
                    "pol_pct": round((float(np.prod(1.0 + df["pol_ret"].to_numpy(float)[sl])) - 1.0) * 100.0, 2),
                    "rot_pct": round((float(np.prod(1.0 + df["rot_ret"].to_numpy(float)[sl])) - 1.0) * 100.0, 2),
                    "mt_pct": round((float(np.prod(1.0 + df["mt_ret"].to_numpy(float)[sl])) - 1.0) * 100.0, 2),
                    "dual_pct": round((float(np.prod(1.0 + df["v3_dual_ret"].to_numpy(float)[sl])) - 1.0) * 100.0, 2),
                })
            i = j
        else:
            i += 1
    stretches.sort(key=lambda x: (-x["days"], -abs(x["dual_pct"])))
    return {"regimes": rows, "top_empty_stretches": stretches[:12]}


def build_trigger_masks(env: Q3Env) -> dict[str, np.ndarray]:
    """Strictly T-1 known morning-09:25 trigger masks for Part 2."""
    df = env.df
    mt_prev = df["mt_gate_prev"].fillna(False).to_numpy(bool)
    dsp = df["days_since_pol_sig"].to_numpy(int)
    dd_prev = df["v22_dd_prev"].to_numpy(float)
    r20_prev = df["v22_ret20_prev"].to_numpy(float)
    st_prev = df["v22_empty_streak_prev"].to_numpy(int)
    return {
        "T1_Pol_T1": (dsp == 1),
        "T2_Pol_Win_T1_10": (dsp >= 1) & (dsp <= 10),
        "T3_MTGate_S0": mt_prev,
        "T3_MTGate_S1": mt_prev & (st_prev >= 1),
        "T3_MTGate_S2": mt_prev & (st_prev >= 2),
        "T3_MTGate_S3": mt_prev & (st_prev >= 3),
        "T3_MTGate_S5": mt_prev & (st_prev >= 5),
        "T4_DD10_Trough": (dd_prev <= -0.10),
        "T5_AnyEmpty": np.ones(env.T, dtype=bool),
        "T6_Ret20Neg": (r20_prev < 0.0),
        "T6b_MT2_or_Pol10": (mt_prev & (st_prev >= 2)) | ((dsp >= 1) & (dsp <= 10)),
    }


def run_mech_a(env: Q3Env, masks: dict, base_m: dict) -> list[dict]:
    """Part 2A: Short-First Preemption across 6 tiers x entry_mode x preempt_mode."""
    configs = [
        ("T1_Pol_T1", "POLICY"),
        ("T2_Pol_Win_T1_10", "POLICY"),
        ("T3_MTGate_S0", "ROTATION"),
        ("T3_MTGate_S0", "MAINTREND"),
        ("T3_MTGate_S0", "DUAL_50_50"),
        ("T3_MTGate_S1", "ROTATION"),
        ("T3_MTGate_S1", "MAINTREND"),
        ("T3_MTGate_S1", "DUAL_50_50"),
        ("T3_MTGate_S2", "ROTATION"),
        ("T3_MTGate_S2", "MAINTREND"),
        ("T3_MTGate_S2", "DUAL_50_50"),
        ("T3_MTGate_S3", "ROTATION"),
        ("T3_MTGate_S3", "MAINTREND"),
        ("T3_MTGate_S3", "DUAL_50_50"),
        ("T3_MTGate_S5", "ROTATION"),
        ("T3_MTGate_S5", "MAINTREND"),
        ("T3_MTGate_S5", "DUAL_50_50"),
        ("T4_DD10_Trough", "POLICY"),
        ("T4_DD10_Trough", "ROTATION"),
        ("T4_DD10_Trough", "MAINTREND"),
        ("T4_DD10_Trough", "DUAL_50_50"),
        ("T5_AnyEmpty", "POLICY"),
        ("T5_AnyEmpty", "ROTATION"),
        ("T5_AnyEmpty", "MAINTREND"),
        ("T5_AnyEmpty", "SLOT1"),
        ("T5_AnyEmpty", "DUAL_50_50"),
        ("T5_AnyEmpty", "COMB_PRIORITY"),
        ("T6_Ret20Neg", "MAINTREND"),
        ("T6_Ret20Neg", "DUAL_50_50"),
        ("T6b_MT2_or_Pol10", "DUAL_50_50"),
    ]
    rows = []
    for trig, v3m in configs:
        for em in ("STRICT_ENTRY", "MIDHOLD_JOIN"):
            for pm in ("SAME_OPEN", "NEXT_OPEN"):
                res = simulate_borrow(env, v3_mode=v3m, trigger_mask=masks[trig], entry_mode=em, preempt_mode=pm)
                met = eval_d15_windows(env, res["daily_ret"], base_m)
                rows.append({
                    "id": f"A_{trig}__{v3m}__{em}__{pm}",
                    "trigger": trig, "v3_mode": v3m, "entry_mode": em, "preempt_mode": pm,
                    "v22_taken": res["v22_taken"], "v22_missed": res["v22_missed"],
                    "v3_held_days": res["v3_held_days"], "n_v3_trades": res["n_v3_trades"],
                    "v3_wr_pct": res["v3_win_rate_pct"], "v3_mean_pct": res["v3_mean_ret_pct"],
                    "v3_comp_mult": res["v3_compound_mult"],
                    "missed_v22_mult": res["missed_v22_compound_mult"],
                    "missed_v22_ge20": res["missed_v22_ge20_cnt"],
                    "miss_reasons": res["miss_reason_counts"],
                    "windows": met,
                })
    return rows


def run_mech_b(env: Q3Env, masks: dict, base_m: dict) -> list[dict]:
    """Part 2B: Non-Preemptive / Hold-to-Exit (full + 5/10/20d cap) + opportunity cost."""
    configs = [
        ("T5_AnyEmpty", "POLICY"),
        ("T5_AnyEmpty", "ROTATION"),
        ("T5_AnyEmpty", "MAINTREND"),
        ("T5_AnyEmpty", "DUAL_50_50"),
        ("T2_Pol_Win_T1_10", "POLICY"),
        ("T3_MTGate_S3", "ROTATION"),
        ("T3_MTGate_S3", "MAINTREND"),
        ("T3_MTGate_S3", "DUAL_50_50"),
        ("T4_DD10_Trough", "MAINTREND"),
        ("T4_DD10_Trough", "DUAL_50_50"),
    ]
    rows = []
    for trig, v3m in configs:
        for em in ("STRICT_ENTRY", "MIDHOLD_JOIN"):
            for cap in (None, 5, 10, 20):
                if v3m == "POLICY" and cap == 20:
                    continue
                res = simulate_borrow(
                    env, v3_mode=v3m, trigger_mask=masks[trig], entry_mode=em,
                    preempt_mode="HOLD_TO_EXIT", max_hold_days=cap,
                )
                met = eval_d15_windows(env, res["daily_ret"], base_m)
                rows.append({
                    "id": f"B_{trig}__{v3m}__{em}__CAP{cap or 'FULL'}",
                    "trigger": trig, "v3_mode": v3m, "entry_mode": em,
                    "max_hold": cap or "FULL",
                    "v22_taken": res["v22_taken"], "v22_missed": res["v22_missed"],
                    "v3_held_days": res["v3_held_days"], "n_v3_trades": res["n_v3_trades"],
                    "v3_wr_pct": res["v3_win_rate_pct"], "v3_mean_pct": res["v3_mean_ret_pct"],
                    "v3_comp_mult": res["v3_compound_mult"],
                    "missed_v22_mult": res["missed_v22_compound_mult"],
                    "missed_v22_mean_pct": res["missed_v22_mean_pct"],
                    "missed_v22_ge20": res["missed_v22_ge20_cnt"],
                    "top_missed_v22": res["top_missed_v22"],
                    "windows": met,
                })
    return rows


def run_split_and_dynamic(env: Q3Env, base_m: dict) -> dict:
    """Part 3: Static splits (90/10..50/50) across Daily/Monthly/Quarterly/NoRebal + Dynamic Pools + Cap Overflow."""
    dr_v22 = env.df["v22_ret"].to_numpy(np.float64)
    v3_streams = {
        "DUAL_V3": env.df["v3_dual_ret"].to_numpy(np.float64),
        "MAINTREND_V3": env.df["mt_ret"].to_numpy(np.float64),
        "POLICY_V3": env.df["pol_ret"].to_numpy(np.float64),
        "ROTATION_V3": env.df["rot_ret"].to_numpy(np.float64),
    }
    static_rows = []
    for v3n, dr_v3 in v3_streams.items():
        # Pure 0/100 V3 reference
        static_rows.append({
            "id": f"SPLIT_0_100__{v3n}", "w_v22": 0.0, "w_v3": 1.0, "v3_name": v3n, "rebal": "Pure",
            "windows": eval_d15_windows(env, dr_v3, base_m),
        })
        for w_v22 in (0.9, 0.8, 0.7, 0.6, 0.5):
            for reb in ("Daily", "Monthly", "Quarterly", "NoRebal"):
                if v3n in ("POLICY_V3", "ROTATION_V3") and reb in ("Quarterly", "NoRebal"):
                    continue
                dr_mix = make_rebalanced_split(dr_v22, dr_v3, w_v22, env.cal, reb)
                static_rows.append({
                    "id": f"SPLIT_{int(round(w_v22*100))}_{int(round((1-w_v22)*100))}__{v3n}__{reb}",
                    "w_v22": w_v22, "w_v3": round(1.0 - w_v22, 2), "v3_name": v3n, "rebal": reb,
                    "windows": eval_d15_windows(env, dr_mix, base_m),
                })

    # Dynamic Capital Pools (30% to V3 during regime, else 100% V22)
    df = env.df
    mt_prev = df["mt_gate_prev"].fillna(False).to_numpy(bool)
    dd_prev = df["v22_dd_prev"].to_numpy(float)
    r20_prev = df["v22_ret20_prev"].to_numpy(float)
    dsp = df["days_since_pol_sig"].to_numpy(int)

    dyn_specs = [
        ("Dyn_MTGate_30__DUAL_V3", mt_prev, "DUAL_V3"),
        ("Dyn_MTGate_30__MAINTREND", mt_prev, "MAINTREND_V3"),
        ("Dyn_MTGate_30__ROTATION", mt_prev, "ROTATION_V3"),
        ("Dyn_DD10_30__DUAL_V3", dd_prev <= -0.10, "DUAL_V3"),
        ("Dyn_DD10_30__MAINTREND", dd_prev <= -0.10, "MAINTREND_V3"),
        ("Dyn_DD10_30__POLICY", dd_prev <= -0.10, "POLICY_V3"),
        ("Dyn_PolWin20_30__POLICY", (dsp >= 1) & (dsp <= 20), "POLICY_V3"),
        ("Dyn_MT_or_DD10_30__DUAL_V3", mt_prev | (dd_prev <= -0.10), "DUAL_V3"),
        ("Dyn_Ret20Neg_30__DUAL_V3", r20_prev < 0.0, "DUAL_V3"),
    ]
    dyn_rows = []
    for d_id, mask, v3n in dyn_specs:
        dr_v3 = v3_streams[v3n]
        w3 = np.where(mask, 0.30, 0.0)
        dr_blend = (1.0 - w3) * dr_v22 + w3 * dr_v3
        # Causal flat-boundary variant: V22 stays 70% only when entering a regime while flat, and V3 pocket only runs when active
        # Check realistic T+1 carveout: only shift 30% into V3 when V22 is not holding overnight AND V3 is active
        w3_causal = np.zeros(env.T, dtype=np.float64)
        cur_w3 = 0.0
        for t in range(env.T):
            if not env.v22_overnight_held[t]:
                cur_w3 = 0.30 if mask[t] else 0.0
            w3_causal[t] = cur_w3
        dr_causal = (1.0 - w3_causal) * dr_v22 + w3_causal * dr_v3
        dyn_rows.append({
            "id": d_id, "regime_days": int(mask.sum()), "v3_name": v3n,
            "mode": "RegimeBlend", "windows": eval_d15_windows(env, dr_blend, base_m),
        })
        dyn_rows.append({
            "id": f"{d_id}__CausalFlatCarve", "regime_days": int(mask.sum()), "v3_name": v3n,
            "mode": "CausalFlatCarve", "windows": eval_d15_windows(env, dr_causal, base_m),
        })

    # Capacity-Capped V22 + Overflow to Dual V3 (realistic AUM ceiling analysis)
    cap_rows = []
    for cap_mult in (5.0, 10.0, 20.0, 50.0, 100.0):
        # Start with 1.0 unit in V22; whenever V22 sleeve exceeds cap_mult (when flat), sweep excess into Dual V3 sleeve
        v22_sleeve = 1.0
        v3_sleeve = 0.0
        dr_cap = np.zeros(env.T, dtype=np.float64)
        prev_tot = 1.0
        first_hit_date = None
        for t in range(env.T):
            v22_sleeve *= (1.0 + dr_v22[t])
            v3_sleeve *= (1.0 + v3_streams["DUAL_V3"][t])
            if (not env.v22_overnight_held[t]) and v22_sleeve > cap_mult:
                if first_hit_date is None:
                    first_hit_date = env.cal[t]
                v3_sleeve += (v22_sleeve - cap_mult)
                v22_sleeve = cap_mult
            tot = v22_sleeve + v3_sleeve
            dr_cap[t] = tot / prev_tot - 1.0
            prev_tot = tot
        # Also compare against Cap V22 + Cash (no V3 overflow)
        v22_s2, cash_s2, prev2 = 1.0, 0.0, 1.0
        dr_cash = np.zeros(env.T, dtype=np.float64)
        for t in range(env.T):
            v22_s2 *= (1.0 + dr_v22[t])
            if (not env.v22_overnight_held[t]) and v22_s2 > cap_mult:
                cash_s2 += (v22_s2 - cap_mult)
                v22_s2 = cap_mult
            tot2 = v22_s2 + cash_s2
            dr_cash[t] = tot2 / prev2 - 1.0
            prev2 = tot2
        cap_rows.append({
            "cap_mult": cap_mult, "first_hit_date": first_hit_date,
            "with_v3_overflow": eval_d15_windows(env, dr_cap, base_m),
            "with_cash_only": eval_d15_windows(env, dr_cash, base_m),
        })

    return {"static": static_rows, "dynamic": dyn_rows, "capacity_overflow": cap_rows}


def main():
    t0 = time.time()
    env = Q3Env()
    rep_dir = BASE / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Pure V22.0 baseline
    res_v22 = simulate_borrow(env, v3_mode="NONE", enable_v22=True)
    assert res_v22["v22_taken"] == 277 and res_v22["v22_missed"] == 0
    base_m = eval_d15_windows(env, res_v22["daily_ret"])

    portrait = audit_pain_portrait(env)
    masks = build_trigger_masks(env)
    mech_a = run_mech_a(env, masks, base_m)
    mech_b = run_mech_b(env, masks, base_m)
    splits = run_split_and_dynamic(env, base_m)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "baseline_v22": {"v22_taken": 277, "v22_held_days": res_v22["v22_held_days"], "windows": base_m},
        "part1_portrait": portrait,
        "part2_mech_a": mech_a,
        "part2_mech_b": mech_b,
        "part3_splits_dynamic": splits,
    }
    json_path = rep_dir / "w2_q3_complement.json"
    md_path = rep_dir / "w2_q3_complement.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(payload, md_path)
    print(f"[Q3 DONE] elapsed={payload['elapsed_sec']}s | mech_a={len(mech_a)} | mech_b={len(mech_b)} | static={len(splits['static'])} | dyn={len(splits['dynamic'])}")


if __name__ == "__main__":
    main()
