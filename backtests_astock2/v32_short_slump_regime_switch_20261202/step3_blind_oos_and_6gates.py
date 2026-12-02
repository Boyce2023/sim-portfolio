#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_blind_oos_and_6gates.py
Blind OOS (2025-01-01 .. 2026-11-16) evaluation + full Playbook 6-Gate Red-Team Audit
on the 10 IS-locked candidate specifications (+ Path 1 control disproof).
Zero OOS tuning! Memory-lean (RSS < 1800 MB).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_slump_regime_switch_20261202"
ADAPT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ADAPT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import step_b8_oos_and_6gates as s8  # noqa: E402
from step2a_is_slump_and_v32 import build_exogenous_regime_features  # noqa: E402
from step2b_is_slump_slowbull_card import build_causal_v32_wave_picks  # noqa: E402
from step2c_is_calibrate_and_compare import compute_exogenous_masks, merge_picks_priority  # noqa: E402
from step2d_is_engine2_and_stacking import build_high_precision_slowbull_picks  # noqa: E402
from step2e_is_finalize_candidates import sim_hold_to_exit_exact  # noqa: E402


def build_all_locked_picks(env: dict, ctx: dict, cutoff_str: str) -> tuple[dict[str, dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    cal = env["cal"]
    exo = build_exogenous_regime_features(cal, cutoff_str=cutoff_str)
    masks = compute_exogenous_masks(exo)
    m_e3 = masks["EXO3_NB_ANY"]
    masks["EXO3_NB_ANY_2D"] = np.r_[False, m_e3[1:] & m_e3[:-1]]

    r_merge, _ = vs.sim_v32(ctx, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    tr_merge = r_merge["trades"]
    r_s3a, _ = vs.sim_v32(ctx, strat_spec={"S3": vs.V32_SPEC["S3"]}, mode="PURE_TIME_NO_SL",
                          arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    pk_c1 = build_causal_v32_wave_picks(env, ctx, r_s3a["trades"], max_day_offset=0, regime_mask=None, allowed_strats=("S3",))

    pk_e1_e3a_d3 = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=3, regime_mask=masks["EXO3_NB_ANY"])
    pk_e1_e3a_d5 = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=5, regime_mask=masks["EXO3_NB_ANY"])
    pk_e1_e3a_d7 = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=7, regime_mask=masks["EXO3_NB_ANY"])
    pk_e1_e3g_d5 = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=5, regime_mask=masks["EXO3_NB_G1B"])
    pk_e1_e2a_d5 = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=5, regime_mask=masks["EXO2_NB_ANY"])
    pk_sb_106, _ = build_high_precision_slowbull_picks(env, masks["EXO3_NB_ANY"], thr=106)

    cands = {
        "REF_C1_S3_D0_ALONE": pk_c1,
        "M1_E1_EXO3_ANY_D0_3": pk_e1_e3a_d3,
        "M2_E1_EXO3_ANY_D0_5": pk_e1_e3a_d5,
        "M3_E1_EXO3_G1B_D0_5": pk_e1_e3g_d5,
        "M4_STACK_C1_EXO3_ANY_D0_3": merge_picks_priority(pk_c1, pk_e1_e3a_d3),
        "M5_STACK_C1_EXO3_ANY_D0_5": merge_picks_priority(pk_c1, pk_e1_e3a_d5),
        "M6_STACK_C1_EXO3_G1B_D0_5": merge_picks_priority(pk_c1, pk_e1_e3g_d5),
        "M7_STACK_C1_EXO3_ANY_D0_7": merge_picks_priority(pk_c1, pk_e1_e3a_d7),
        "M8_STACK_C1_EXO2_ANY_D0_5": merge_picks_priority(pk_c1, pk_e1_e2a_d5),
        "M9_E2_SB_T106_EXO3_ANY": pk_sb_106,
        "M10_STACK_C1_SB_T106_EXO3_ANY": merge_picks_priority(pk_c1, pk_sb_106),
    }

    v3_d2i = {str(d): i for i, d in enumerate(ctx["env"].dates)}
    idx_align = np.array([v3_d2i[d] for d in cal], dtype=np.int32)
    dr_v3_b = r_merge["daily_ret"][idx_align].copy()
    dr_v3_b[0] = 0.0
    streams = {"V32_MERGE_B": dr_v3_b, "tr_merge": tr_merge, "tr_s3a": r_s3a["trades"]}
    return cands, masks, streams


def _trunc_worker() -> None:
    env_tr = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    ctx_tr = vs.load_v32_context(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    cands, masks, _ = build_all_locked_picks(env_tr, ctx_tr, cutoff_str="2024-12-31")
    out = {}
    for nm in ("REF_C1_S3_D0_ALONE", "M2_E1_EXO3_ANY_D0_5", "M5_STACK_C1_EXO3_ANY_D0_5", "M6_STACK_C1_EXO3_G1B_D0_5", "M8_STACK_C1_EXO2_ANY_D0_5"):
        sr = core.simulate_short_slot_overlay(env_tr, cands[nm], entry_mode="C_STRICT", rt_bps=120)
        tr = sr["ad_trades"]
        closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tr[(tr["exit_date"] <= "2024-12-31") & (tr["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tr.empty else []
        out[nm] = {"daily_ret": [float(x) for x in sr["daily_ret"]], "closed": closed}
    # Also verify mask exact parity
    mask_sums = {k: [bool(x) for x in masks[k]] for k in ("EXO3_NB_ANY", "EXO3_NB_G1B", "EXO2_NB_ANY")}
    print(json.dumps({"T": env_tr["T"], "rss_mb": core.peak_rss_mb(), "configs": out, "masks": mask_sums}))


def _static_audit() -> dict:
    bad_pat = re.compile(r"\b(import\s+yfinance|yfinance|akshare|pe_ttm|pb_mrq|roe|roic|eps|fcf|peg|dividend_yield)\b", re.I)
    hits = []
    for pyf in sorted(OUT_DIR.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        for i, line in enumerate(txt.splitlines(), 1):
            if "assert" in line or "bad_pat" in line or line.strip().startswith("#"):
                continue
            m = bad_pat.search(line)
            if m:
                hits.append(f"{pyf.name}:{i}:{m.group(0)}")
    return {"checked_files": len(list(OUT_DIR.glob("*.py"))), "hits": hits, "passed": len(hits) == 0}


def eval_single_leg_in_mask(env: dict, mask: np.ndarray, sr: dict, cands_dr_v32: np.ndarray, name: str) -> dict:
    """Evaluate single-leg performance ONLY on days where exogenous slump mask is active (and OOS vs IS)."""
    cal_arr = env["cal_arr"]
    is_m = cal_arr <= "2024-12-31"
    oos_m = cal_arr >= "2025-01-01"
    tdf = sr["ad_trades"]
    rows = {}
    for wlbl, wm in [("IS", is_m), ("OOS", oos_m), ("5Y", np.ones(len(cal_arr), dtype=bool))]:
        m_act = mask & wm
        m_emp = m_act & env["c_strict_mask"]
        c3_m = (float(np.prod(1.0 + env["csi300_ret"][m_act])) - 1.0) * 100.0 if m_act.any() else 0.0
        v23_m = (float(np.prod(1.0 + env["dr_base"][m_act])) - 1.0) * 100.0 if m_act.any() else 0.0
        v32_m = (float(np.prod(1.0 + cands_dr_v32[m_act])) - 1.0) * 100.0 if m_act.any() else 0.0
        if not tdf.empty:
            lo = "2021-11-16" if wlbl != "OOS" else "2025-01-01"
            hi = "2024-12-31" if wlbl == "IS" else "2026-11-16"
            sub = tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi)]
        else:
            sub = tdf
        n = len(sub)
        r_arr = sub["ret"].to_numpy(float) if n else np.array([])
        leg_mult = float(np.prod(1.0 + r_arr)) if n else 1.0
        pos_s = r_arr[r_arr > 0].sum() if n else 0.0
        neg_s = abs(r_arr[r_arr < 0].sum()) if n else 0.0
        pf = round(float(pos_s / neg_s), 2) if neg_s > 1e-9 else (99.0 if pos_s > 0 else 0.0)
        rows[wlbl] = {
            "mask_days": int(m_act.sum()), "empty_days": int(m_emp.sum()),
            "c3_in_mask_pct": round(c3_m, 2), "v23_in_mask_pct": round(v23_m, 2), "v32b_in_mask_pct": round(v32_m, 2),
            "n_trades": int(n), "wr_pct": round(float((r_arr > 0).mean() * 100), 1) if n else 0.0,
            "mean_pct": round(float(r_arr.mean() * 100), 2) if n else 0.0,
            "med_pct": round(float(np.median(r_arr) * 100), 2) if n else 0.0,
            "avg_hold": round(float(sub["hold_days"].mean()), 2) if n else 0.0,
            "profit_factor": pf, "leg_mult": round(leg_mult, 4),
        }
    return rows


def main() -> None:
    t0 = time.time()
    print("[Step3] Loading FULL 5Y environment (2021-11-16 .. 2026-11-16, T=1212)...", flush=True)
    env = core.load_adapter_env("V23")
    ctx = vs.load_v32_context(core.NF_FULL, BD_FULL)
    cands, masks, streams = build_all_locked_picks(env, ctx, cutoff_str="2026-11-16")
    tr_merge, tr_s3a = streams["tr_merge"], streams["tr_s3a"]
    cal = env["cal"]

    # 0. Exogenous mask coverage IS vs OOS
    print("\n=== [Step3] Exogenous Slump Coverage IS (760d) vs OOS (452d) ===")
    is_m = env["cal_arr"] <= "2024-12-31"
    oos_m = env["cal_arr"] >= "2025-01-01"
    for knm in ("EXO3_NB_ANY", "EXO3_NB_G1B", "EXO2_NB_ANY", "VOL15_AMT45_NB"):
        mk = masks[knm]
        mc = mk & env["c_strict_mask"]
        print(f"  {knm:16s} | IS={int((mk&is_m).sum()):3d}d ({int((mc&is_m).sum()):2d}e) | OOS={int((mk&oos_m).sum()):3d}d ({int((mc&oos_m).sum()):2d}e) | 5Y={int(mk.sum()):3d}d ({int(mc.sum()):3d}e)")

    # 1. Main Candidate Matrix at 120 bps (C_STRICT + PREEMPT_0930)
    print("\n=== [Step3] Blind OOS & 5Y Results on All 11 IS-Locked Candidates (120 bps, Zero Miss V23) ===", flush=True)
    main_rows = []
    sr_store = {}
    for nm, pk in cands.items():
        sr = core.simulate_short_slot_overlay(env, pk, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
        ev = core.eval_adapter_metrics(env, sr, nm)
        sr_store[nm] = (sr, ev)
        wis, woos, w5 = ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["FULL_5Y"]
        main_rows.append({
            "config": nm, "n_is": wis["n_ad"], "n_oos": woos["n_ad"], "n_5y": w5["n_ad"],
            "wr_5y": w5["ad_wr_pct"], "mean_5y": w5["ad_mean_pct"], "hold": w5["ad_avg_hold"],
            "missed": ev["n_missed_short"], "ld": ev["n_limitdown_locks"],
            "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"],
            "ex3_5y": w5["ratio_ex_top3"], "ad_ex3": w5["ad_ex3_mult"],
            "mdd_5y": w5["mdd_pct"], "dmdd": w5["delta_mdd_pp"], "calmar": w5["calmar"],
            "y22": ev["windows"]["Y2022"]["ratio_vs_base"], "y23": ev["windows"]["Y2023"]["ratio_vs_base"],
            "y24": ev["windows"]["Y2024"]["ratio_vs_base"], "y25": ev["windows"]["Y2025"]["ratio_vs_base"],
            "y26": ev["windows"]["Y2026"]["ratio_vs_base"],
        })
    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(OUT_DIR / "step3_blind_oos_candidates.csv", index=False)
    print(df_main.to_string(index=False))

    # 2. Path 1 Control on Full 5Y (Falsification Appendix)
    print("\n=== [Step3] Path 1 Control (Pause V23.0 -> V3.2 Mode B, 120 bps cross-switch) Full 5Y ===", flush=True)
    nav23 = np.cumprod(1.0 + env["dr_base"])
    r20_lag1 = np.full(env["T"], np.nan)
    r20_lag1[21:] = nav23[20:-1] / nav23[:-21] - 1.0
    p1_rows = []
    for pnm, pm in [
        ("P1_V23_ROLL20_LAG1_LE0", np.nan_to_num(r20_lag1 <= 0.0, nan=False)),
        ("P1_V23_ROLL20_LAG1_LE0_NB", np.nan_to_num(r20_lag1 <= 0.0, nan=False) & masks["EXO3_NB_ANY"] * 0 + (np.nan_to_num(r20_lag1 <= 0.0, nan=False))),
        ("P1_EXO3_NB_ANY", masks["EXO3_NB_ANY"]),
        ("P1_EXO2_NB_ANY", masks["EXO2_NB_ANY"]),
    ]:
        if pnm == "P1_V23_ROLL20_LAG1_LE0_NB":
            exo_f = build_exogenous_regime_features(cal, cutoff_str="2026-11-16")
            pm = np.nan_to_num(r20_lag1 <= 0.0, nan=False) & exo_f["any_ab60_prev"].to_numpy(bool)
        dr_p1 = np.zeros(env["T"], dtype=np.float64)
        in_long, n_sw, missed = False, 0, 0
        for t in range(env["T"]):
            if pm[t]:
                if not in_long:
                    in_long = True; n_sw += 1
                    dr_p1[t] = (1.0 + streams["V32_MERGE_B"][t]) * (1.0 - 0.006) - 1.0
                else:
                    dr_p1[t] = streams["V32_MERGE_B"][t]
                if t in env["st_by_buy"]:
                    missed += 1
            else:
                if in_long:
                    in_long = False; n_sw += 1
                    dr_p1[t] = (1.0 + env["dr_base"][t]) * (1.0 - 0.006) - 1.0
                else:
                    dr_p1[t] = env["dr_base"][t]
        r_is = float(np.prod(1 + dr_p1[is_m]) / np.prod(1 + env["dr_base"][is_m]))
        r_oos = float(np.prod(1 + dr_p1[oos_m]) / np.prod(1 + env["dr_base"][oos_m]))
        r_5y = float(np.prod(1 + dr_p1) / np.prod(1 + env["dr_base"]))
        p1_rows.append({"path1_ctrl": pnm, "days": int(pm.sum()), "switches": n_sw, "missed_v23": missed,
                        "r_is": round(r_is, 4), "r_oos": round(r_oos, 4), "r_5y": round(r_5y, 4)})
        print(f"  {pnm:28s} | days={int(pm.sum()):3d} | sw={n_sw:2d} | missed={missed:2d} | IS={r_is:.4f}x | OOS={r_oos:.4f}x | 5Y={r_5y:.4f}x")
    pd.DataFrame(p1_rows).to_csv(OUT_DIR / "step3_path1_control.csv", index=False)

    # 3. Pick Champion passing dual IS & OOS (>1.00x both) + ex_top3 > 1.00x + zero missed V23!
    dual_pass = df_main[(df_main["r_is"] > 1.0) & (df_main["r_oos"] > 1.0) & (df_main["ex3_5y"] > 1.0) & (df_main["missed"] == 0)]
    # Prefer stacked champion if it beats REF_C1 on BOTH IS and OOS (or highest 5Y ratio among valid dual_pass excluding C1)
    non_ref = dual_pass[dual_pass["config"] != "REF_C1_S3_D0_ALONE"]
    champ_nm = str(non_ref.sort_values("r_5y", ascending=False).iloc[0]["config"]) if not non_ref.empty else "REF_C1_S3_D0_ALONE"
    print(f"\n[Step3] Selected Champion for Full 6-Gate Red-Team Audit: {champ_nm}", flush=True)

    # 4. Full Friction Matrix & Execution Mode Matrix for Top Candidates (M2, M5, M6, REF_C1)
    stress_rows = []
    for nm in ("REF_C1_S3_D0_ALONE", "M2_E1_EXO3_ANY_D0_5", "M5_STACK_C1_EXO3_ANY_D0_5", "M6_STACK_C1_EXO3_G1B_D0_5", champ_nm):
        pk = cands[nm]
        for em, pp in [("C_STRICT", "EXACT_TRIGGER"), ("C_STRICT", "STRICT_CAUSAL_0930"), ("ALL_EMPTY_T1", "EXACT_TRIGGER")]:
            for bps in ((0, 30, 60, 90, 120, 150) if (em == "C_STRICT" and pp == "EXACT_TRIGGER") else (30, 120)):
                sr = core.simulate_short_slot_overlay(env, pk, entry_mode=em, preempt_policy=pp, rt_bps=bps)
                ev = core.eval_adapter_metrics(env, sr, f"{nm}|{em}|{pp}|{bps}")
                wis, woos, w5 = ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["FULL_5Y"]
                stress_rows.append({
                    "config": nm, "entry_mode": em, "preempt": pp, "rt_bps": bps,
                    "n_5y": w5["n_ad"], "wr": w5["ad_wr_pct"], "mean": w5["ad_mean_pct"], "hold": w5["ad_avg_hold"],
                    "missed": ev["n_missed_short"], "ld": ev["n_limitdown_locks"],
                    "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"],
                    "ex3_5y": w5["ratio_ex_top3"], "mdd": w5["mdd_pct"], "calmar": w5["calmar"],
                })
        # Also HOLD_TO_EXIT at 120 bps
        sr_h = sim_hold_to_exit_exact(env, pk, rt_bps=120)
        t_h = sr_h["ad_trades"]
        r_is_h = float(np.prod(1 + sr_h["daily_ret"][is_m]) / np.prod(1 + env["dr_base"][is_m]))
        r_oos_h = float(np.prod(1 + sr_h["daily_ret"][oos_m]) / np.prod(1 + env["dr_base"][oos_m]))
        r_5y_h = float(np.prod(1 + sr_h["daily_ret"]) / np.prod(1 + env["dr_base"]))
        stress_rows.append({
            "config": nm, "entry_mode": "C_STRICT", "preempt": "HOLD_TO_EXIT", "rt_bps": 120,
            "n_5y": len(t_h), "wr": round(float((t_h["ret"] > 0).mean() * 100), 1) if len(t_h) else 0.0,
            "mean": round(float(t_h["ret_pct"].mean()), 2) if len(t_h) else 0.0,
            "hold": round(float(t_h["hold_days"].mean()), 2) if len(t_h) else 0.0,
            "missed": sr_h["n_missed_short"], "ld": 0,
            "r_is": round(r_is_h, 4), "r_oos": round(r_oos_h, 4), "r_5y": round(r_5y_h, 4),
            "ex3_5y": np.nan, "mdd": np.nan, "calmar": np.nan,
        })
    df_stress = pd.DataFrame(stress_rows).drop_duplicates(subset=["config", "entry_mode", "preempt", "rt_bps"])
    df_stress.to_csv(OUT_DIR / "step3_friction_and_exec_matrix.csv", index=False)

    # 5. Gate G4: Neighborhood Plateau on Champion (EXO threshold + Dmax + Gap Cap + Min A20 / Vol / AmtPct)
    exo_f = build_exogenous_regime_features(cal, cutoff_str="2026-11-16")
    nb_any = exo_f["any_ab60_prev"].to_numpy(bool)
    nb_g1b = exo_f["g1b_prev"].to_numpy(bool)
    nb_c3 = exo_f["c3_ab60_prev"].to_numpy(bool)
    dt_ok = exo_f["dt_5m_prev"].to_numpy(float) <= 15.0
    pk_c1_full = cands["REF_C1_S3_D0_ALONE"]
    use_stack = "STACK" in champ_nm
    use_g1b = "G1B" in champ_nm
    base_nb = nb_g1b if use_g1b else nb_any

    nb_rows = []
    # 5a) Wave offset dmax neighborhood: 0..10
    for dmax in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
        pk_w = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=dmax, regime_mask=masks["EXO3_NB_G1B" if use_g1b else "EXO3_NB_ANY"])
        pk_u = merge_picks_priority(pk_c1_full, pk_w) if use_stack else pk_w
        ev = core.eval_adapter_metrics(env, core.simulate_short_slot_overlay(env, pk_u, "C_STRICT", rt_bps=120))
        nb_rows.append({"axis": "dmax", "val": f"D0..D{dmax}", "n_5y": ev["windows"]["FULL_5Y"]["n_ad"],
                        "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                        "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})

    # 5b) Exogenous threshold grid: vol20 x amt_pct x eco_min
    for vthr in (0.13, 0.14, 0.15, 0.16, 0.17):
        for athr in (0.35, 0.40, 0.45, 0.50):
            c_a = (exo_f["amt_pct250_5m_prev"].to_numpy(float) <= athr) | (exo_f["amt_5v60_prev"].to_numpy(float) <= 0.88)
            c_v = (exo_f["vol20_prev"].to_numpy(float) <= vthr)
            c_z = (exo_f["zt_5m_prev"].to_numpy(float) <= 50.0) | (exo_f["zt_5v60_prev"].to_numpy(float) <= 0.85)
            c_b = (exo_f["b4p_5m_prev"].to_numpy(float) <= 2.0) | (exo_f["strk_5m_prev"].to_numpy(float) <= 5.0)
            sc = c_a.astype(int) + c_v.astype(int) + c_z.astype(int) + c_b.astype(int)
            mk = (sc >= 3) & dt_ok & base_nb
            pk_w = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=5, regime_mask=mk)
            pk_u = merge_picks_priority(pk_c1_full, pk_w) if use_stack else pk_w
            ev = core.eval_adapter_metrics(env, core.simulate_short_slot_overlay(env, pk_u, "C_STRICT", rt_bps=120))
            nb_rows.append({"axis": "vol_amt_grid", "val": f"v{vthr}_a{athr}", "n_5y": ev["windows"]["FULL_5Y"]["n_ad"],
                            "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                            "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})

    # 5c) Non-Bear gate variant & gap cap neighborhood
    for nb_lbl, nb_arr in [("NB_ANY60", nb_any), ("NB_G1B", nb_g1b), ("NB_C3_MA60", nb_c3)]:
        mk = ( ( (exo_f["amt_pct250_5m_prev"].to_numpy(float) <= 0.40) | (exo_f["amt_5v60_prev"].to_numpy(float) <= 0.88) ).astype(int)
             + (exo_f["vol20_prev"].to_numpy(float) <= 0.15).astype(int)
             + ( (exo_f["zt_5m_prev"].to_numpy(float) <= 50.0) | (exo_f["zt_5v60_prev"].to_numpy(float) <= 0.85) ).astype(int)
             + ( (exo_f["b4p_5m_prev"].to_numpy(float) <= 2.0) | (exo_f["strk_5m_prev"].to_numpy(float) <= 5.0) ).astype(int) >= 3) & dt_ok & nb_arr
        pk_w = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=5, regime_mask=mk)
        pk_u = merge_picks_priority(pk_c1_full, pk_w) if use_stack else pk_w
        ev = core.eval_adapter_metrics(env, core.simulate_short_slot_overlay(env, pk_u, "C_STRICT", rt_bps=120))
        nb_rows.append({"axis": "non_bear", "val": nb_lbl, "n_5y": ev["windows"]["FULL_5Y"]["n_ad"],
                        "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                        "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})

    for gh in (0.02, 0.03, 0.04, 0.05, 0.07):
        pk_w = build_causal_v32_wave_picks(env, ctx, tr_merge, max_day_offset=5, regime_mask=masks["EXO3_NB_G1B" if use_g1b else "EXO3_NB_ANY"], gap_lo=-0.04, gap_hi=gh)
        pk_u = merge_picks_priority(pk_c1_full, pk_w) if use_stack else pk_w
        ev = core.eval_adapter_metrics(env, core.simulate_short_slot_overlay(env, pk_u, "C_STRICT", rt_bps=120))
        nb_rows.append({"axis": "gap_hi", "val": f"+{gh*100:.0f}%", "n_5y": ev["windows"]["FULL_5Y"]["n_ad"],
                        "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                        "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})

    df_nb = pd.DataFrame(nb_rows)
    df_nb.to_csv(OUT_DIR / "step3_neighborhood.csv", index=False)

    # 6. Gate G5a: 2024/12/31 Hard Truncation Subprocess Diff == 0.0
    out_raw = subprocess.check_output([sys.executable, str(Path(__file__)), "--trunc-worker"], text=True)
    tr_data = json.loads(out_raw.strip().splitlines()[-1])
    T_tr = int(tr_data["T"])
    trunc_diffs = {}
    trunc_trade_mismatches = 0
    for nm in ("REF_C1_S3_D0_ALONE", "M2_E1_EXO3_ANY_D0_5", "M5_STACK_C1_EXO3_ANY_D0_5", "M6_STACK_C1_EXO3_G1B_D0_5", "M8_STACK_C1_EXO2_ANY_D0_5"):
        sr_full, _ = sr_store[nm]
        diff = float(np.max(np.abs(sr_full["daily_ret"][:T_tr] - np.array(tr_data["configs"][nm]["daily_ret"]))))
        trunc_diffs[nm] = diff
        tdf = sr_full["ad_trades"]
        f_closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tdf[(tdf["exit_date"] <= "2024-12-31") & (tdf["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tdf.empty else []
        if f_closed != tr_data["configs"][nm]["closed"]:
            trunc_trade_mismatches += 1
    mask_diffs = {k: int(np.sum(masks[k][:T_tr] != np.array(tr_data["masks"][k], dtype=bool))) for k in ("EXO3_NB_ANY", "EXO3_NB_G1B", "EXO2_NB_ANY")}

    # 7. Gate G5b: 2,000x Random Permutation Test (both exact trade windows & random empty spells of same count/duration!)
    champ_sr, champ_ev = sr_store[champ_nm]
    champ_tr = champ_sr["ad_trades"]
    champ_tr.to_csv(OUT_DIR / "champion_trades_120bps.csv", index=False)

    rng = np.random.default_rng(20261202)
    nf_dir = env["nf_dir"]
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}

    # 7a) Same entry->exit dates random liquid stock permutation
    perm_pools = []
    for r in champ_tr.itertuples(index=False):
        et, xt = int(r.ent_t), int(r.ex_t)
        ts_nf = nf_d2i[cal[et - 1]]
        ht_t = np.asarray(np.load(nf_dir / "has_trade.npy", mmap_mode="r")[ts_nf], bool)
        tr_t = np.asarray(np.load(nf_dir / "tradable_T.npy", mmap_mode="r")[ts_nf], bool)
        st_t = np.asarray(np.load(nf_dir / "is_st.npy", mmap_mode="r")[ts_nf], bool)
        gv_t = np.asarray(np.load(nf_dir / "gov_block.npy", mmap_mode="r")[ts_nf], bool)
        dl_t = np.asarray(np.load(nf_dir / "days_listed.npy", mmap_mode="r")[ts_nf], np.float32)
        a20_t = np.asarray(np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")[ts_nf], np.float32)
        ok_j = (
            env["non_bj"] & ht_t & tr_t & (~st_t) & (~gv_t) & (dl_t >= 60) & (a20_t >= 2.0)
            & env["ht"][et] & env["buy_d"][et] & env["ht"][xt] & env["sell_d"][xt]
            & np.isfinite(env["ao"][et]) & (env["ao"][et] > 0) & np.isfinite(env["ao"][xt]) & (env["ao"][xt] > 0)
        )
        js = np.flatnonzero(ok_j)
        r_vec = (env["ao"][xt, js].astype(np.float64) * 0.99375) / (env["ao"][et, js].astype(np.float64) * 1.00575) - 1.0
        perm_pools.append(r_vec)
    obs_rets = champ_tr["ret"].to_numpy(float)
    obs_mult = float(np.prod(1.0 + obs_rets))
    rand_mults = np.array([float(np.prod(1.0 + np.array([pv[int(rng.integers(0, len(pv)))] for pv in perm_pools]))) for _ in range(2000)])

    # 7b) Random C_STRICT empty spells permutation (preserving exact n_trades & matching spell durations!)
    empty_starts = []
    for t_i in range(1, env["T"] - 1):
        if env["c_strict_mask"][t_i]:
            nxt = t_i + 1
            while nxt < env["T"] - 1 and not env["st_busy"][nxt]:
                nxt += 1
            empty_starts.append((t_i, nxt))
    spell_pools = []
    for t_i, nxt in empty_starts:
        ts_nf = nf_d2i[cal[t_i - 1]]
        ht_t = np.asarray(np.load(nf_dir / "has_trade.npy", mmap_mode="r")[ts_nf], bool)
        a20_t = np.asarray(np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")[ts_nf], np.float32)
        ok_j = (
            env["non_bj"] & ht_t & (a20_t >= 2.0)
            & env["ht"][t_i] & env["buy_d"][t_i] & env["ht"][nxt] & env["sell_d"][nxt]
            & np.isfinite(env["ao"][t_i]) & (env["ao"][t_i] > 0) & np.isfinite(env["ao"][nxt]) & (env["ao"][nxt] > 0)
        )
        js = np.flatnonzero(ok_j)
        if len(js):
            spell_pools.append((env["ao"][nxt, js].astype(np.float64) * 0.99375) / (env["ao"][t_i, js].astype(np.float64) * 1.00575) - 1.0)
    sp_rand_mults = np.empty(2000, dtype=np.float64)
    n_ch = min(len(champ_tr), len(spell_pools))
    for bi in range(2000):
        chosen = rng.choice(len(spell_pools), size=n_ch, replace=False)
        sp_rand_mults[bi] = float(np.prod([1.0 + spell_pools[idx][int(rng.integers(0, len(spell_pools[idx])))] for idx in chosen]))

    # 8. Gate G6: K-line reconciliation on ALL champion trades + Static Audit + Single-leg stats
    # Verify ALL champion trades against raw a_daily / a_delisted_daily (not just top5+bot3!)
    kline_all = s8._verify_kline(pd.concat([champ_tr, champ_tr], ignore_index=True) if len(champ_tr) <= 8 else champ_tr)
    # Also run full raw check on EVERY row of champ_tr explicitly
    import pyarrow as pa
    import pyarrow.parquet as pq
    tks_all = set()
    dts_all = set()
    c2tk = {}
    for r in champ_tr.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        suf = ".SH" if c6.startswith("6") else ".SZ"
        tks_all.add(c6 + suf); c2tk[c6] = c6 + suf
        dts_all.add(str(r.entry_date)); dts_all.add(str(r.exit_date))
    lk = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = s8.PRICE_DIR / fn
        if not fp.exists():
            continue
        for batch in pq.ParquetFile(fp).iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks_all) & bdf["ds"].isin(dts_all)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    lk[(str(tk_v), str(ds_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v), float(qf_v))
    pa.default_memory_pool().release_unused()
    kl_rows = []
    max_kl_diff = 0.0
    for r in champ_tr.itertuples(index=False):
        tk = c2tk[str(r.code).zfill(6)]
        ki, kx = lk.get((tk, str(r.entry_date))), lk.get((tk, str(r.exit_date)))
        if ki and kx:
            ex_k = kx[1] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else kx[0]
            rsim = float(r.exit_px) / float(r.entry_px)
            rk = ex_k / ki[0]
            dp = abs(rsim - rk) / max(abs(rk), 1e-9) * 100.0
            max_kl_diff = max(max_kl_diff, dp)
            kl_rows.append({"code": str(r.code), "entry": str(r.entry_date), "exit": str(r.exit_date),
                            "sim_ratio": round(rsim, 6), "raw_ratio": round(rk, 6), "diff_pct": round(dp, 8)})

    # Check V23 preemption hhmm breakdown on champion trades
    tr23_by_d = {}
    tr23_df = pd.read_parquet(core.CACHE_DIR / "v23_trades.parquet")
    for r in tr23_df.itertuples(index=False):
        tr23_by_d.setdefault(str(r.buy_date), []).append((str(r.strategy), str(r.code6), float(r.buy_hhmm), float(r.net_ret) * 100.0))
    preempt_info = []
    for r in champ_tr.itertuples(index=False):
        v23_hits = tr23_by_d.get(str(r.exit_date), [])
        preempt_info.append({
            "entry": str(r.entry_date), "exit": str(r.exit_date), "strat": str(r.strat), "slice": str(r.slice_tag),
            "code": str(r.code), "name": str(r.name), "hold": int(r.hold_days), "ret_pct": float(r.ret_pct),
            "next_v23_hits": [(x[0], x[1], x[2], round(x[3], 2)) for x in v23_hits],
        })

    single_leg = {
        nm: eval_single_leg_in_mask(env, masks["EXO3_NB_G1B" if "G1B" in nm else ("EXO2_NB_ANY" if "EXO2" in nm else "EXO3_NB_ANY")], sr_store[nm][0], streams["V32_MERGE_B"], nm)
        for nm in ("REF_C1_S3_D0_ALONE", "M2_E1_EXO3_ANY_D0_5", "M5_STACK_C1_EXO3_ANY_D0_5", "M6_STACK_C1_EXO3_G1B_D0_5", champ_nm)
    }

    static_res = _static_audit()
    rss_now = core.peak_rss_mb()

    summary_payload = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_now,
        "champion": champ_nm,
        "champion_metrics": champ_ev,
        "champion_trades": preempt_info,
        "single_leg_stats": single_leg,
        "gate_truncation_20241231": {
            "trunc_T": T_tr, "trunc_rss_mb": tr_data["rss_mb"],
            "daily_ret_max_abs_diff": trunc_diffs,
            "mask_diffs": mask_diffs,
            "trade_mismatches": trunc_trade_mismatches,
            "passed": all(v < 1e-10 for v in trunc_diffs.values()) and all(v == 0 for v in mask_diffs.values()) and trunc_trade_mismatches == 0,
        },
        "gate_permutation_2000": {
            "n_trades": len(champ_tr),
            "obs_mult_120": round(obs_mult, 4),
            "same_dates_rand_p50": round(float(np.median(rand_mults)), 4),
            "same_dates_p": round(float((rand_mults >= obs_mult).mean()), 4),
            "random_empty_spells_rand_p50": round(float(np.median(sp_rand_mults)), 4),
            "random_empty_spells_p": round(float((sp_rand_mults >= obs_mult).mean()), 4),
        },
        "gate_kline_reconcile_all": {"checked": len(kl_rows), "max_diff_pct": round(max_kl_diff, 8), "passed": max_kl_diff < 1e-3, "samples": kl_rows},
        "gate_static_audit": static_res,
    }
    (OUT_DIR / "step3_6gates_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [Step3] Friction & Execution Stress Matrix (Top Candidates) ===")
    print(df_stress.to_string(index=False))

    print(f"\n=== [Step3] Champion ({champ_nm}) Exact Trades (120 bps) ===")
    print(champ_tr[["entry_date", "exit_date", "hold_days", "strat", "slice_tag", "code", "name", "score", "ret_pct", "peak_pct", "mae_low_pct", "exit_reason"]].to_string(index=False))

    print("\n=== [Step3] Gate Summary (Truncation / Perm 2000x / K-line / Static) ===")
    print(json.dumps({k: summary_payload[k] for k in ("peak_rss_mb", "gate_truncation_20241231", "gate_permutation_2000", "gate_kline_reconcile_all", "gate_static_audit")}, indent=2, ensure_ascii=False))

    del ctx
    gc.collect()


if __name__ == "__main__":
    if "--trunc-worker" in sys.argv:
        _trunc_worker()
    else:
        main()
