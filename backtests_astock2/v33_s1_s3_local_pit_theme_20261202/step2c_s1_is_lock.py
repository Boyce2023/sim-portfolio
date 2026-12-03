#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2c_s1_is_lock.py
Strictly IS-only (2021-01-04 .. 2024-12-31) calibration & lock of S1 (Policy V3)
Dual-Track (SW2 + KPL PIT Theme, kpl_only) using NF_TRUNC + BD_TRUNC ONLY.
Checks bounded cross-industry rescue (preserving SW2 Top-2), T1B KPL mainline pulse,
and 115..135 threshold plateau (120..125 cliff inspection).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import resource
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S1_LIB_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (
    str(DIR), str(S1_LIB_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_theme_panel as ptp  # noqa: E402
import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def score_s1_tracks_for_day_v2(g: pd.DataFrame, panel_d: dict, use_ir: bool = False, inst_mode: str = "aw") -> pd.DataFrame:
    """Dual-track SW2 + KPL PIT theme scoring using updated 8-tuple stk_entries (with in20 & kpl_20d_stk)."""
    tstats = panel_d["theme_stats"]
    stk_ent = panel_d["stk_entries"]
    k1_stk = panel_d["kpl_1d_stk"]
    k5_stk = panel_d["kpl_5d_stk"]
    k20_stk = panel_d["kpl_20d_stk"]

    c3_r20 = float(g["c3_r20"].iloc[0]) if np.isfinite(g["c3_r20"].iloc[0]) else 0.0
    c3_r5 = float(g["c3_r5"].iloc[0]) if np.isfinite(g["c3_r5"].iloc[0]) else 0.0
    c3_dd120 = float(g["c3_dd120"].iloc[0]) if np.isfinite(g["c3_dd120"].iloc[0]) else 0.0
    sec_mac_dep = (c3_r20 <= -0.025) or (c3_r5 <= -0.020) or (c3_dd120 <= -0.080)

    def _sec_pts(dd120: float, r5: float, inst: float, max_pol: float, n_cands: int) -> int:
        if np.isfinite(dd120) and dd120 <= -0.22:
            clr = 14
        elif np.isfinite(dd120) and dd120 <= -0.15:
            clr = 7
        elif (not sec_mac_dep) and np.isfinite(dd120) and dd120 > -0.15:
            clr = -10
        else:
            clr = 0
        slp = 10 if (np.isfinite(r5) and r5 <= -0.05) else (8 if sec_mac_dep else -4)
        ins = 8 if (np.isfinite(inst) and inst >= 0.30) else (2 if (np.isfinite(inst) and inst >= 0.0) else -6)
        pol = 6 if (max_pol >= 2.0 and n_cands >= 2) else (2 if max_pol >= 2.0 else 0)
        return int(clr + slp + ins + pol)

    tracks: list[tuple[tuple, str, str, int, float, float]] = []
    valid_sw2 = g[(g["sw2"].astype(str) != "未知") & (g["sw2_n_liq"] >= 3)]
    sw2_scores: dict[str, tuple[int, float, float]] = {}
    for sw2_nm, sg in valid_sw2.groupby("sw2"):
        dd = float(sg["sw2_dd120"].iloc[0])
        r5v = float(sg["sw2_r5"].iloc[0])
        insv = float(sg["sw2_inst_l3"].iloc[0]) if pd.notna(sg["sw2_inst_l3"].iloc[0]) else np.nan
        mpol = float(sg["pol_sc"].max())
        nc = int(len(sg))
        sc = _sec_pts(dd, r5v, insv, mpol, nc)
        tie = (-dd if np.isfinite(dd) else 0.0, 1 if np.isfinite(insv) else 0, insv if np.isfinite(insv) else 0.0)
        tracks.append(((sc, tie[0], tie[1], tie[2]), f"SW2:{sw2_nm}", "SW2", sc, r5v, dd))
        sw2_scores[str(sw2_nm)] = (sc, r5v, dd)

    thm_cands: dict[str, list[tuple[int, float, float, float]]] = {}
    for row in g.itertuples(index=False):
        j = int(row.j)
        for pn, rk1, rk5, rk20, rk60, in1, in20, c1 in stk_ent.get(j, ()):
            st = tstats.get(pn)
            if st is None:
                continue
            if (not use_ir) and st["src"] == "PIT_IR":
                continue
            thm_cands.setdefault(pn, []).append((j, float(row.pol_sc), rk20, rk5))

    thm_scores: dict[str, tuple[int, float, float, float]] = {}
    for pn, clist in thm_cands.items():
        st = tstats[pn]
        dd = float(st["dd120"]) if np.isfinite(st["dd120"]) else np.nan
        r5v = float(st["r5"]) if np.isfinite(st["r5"]) else np.nan
        insv = float(st["inst_aw"] if inst_mode == "aw" else st["inst_ew"])
        mpol = max(x[1] for x in clist)
        nc = len(clist)
        sc = _sec_pts(dd, r5v, insv, mpol, nc)
        tie = (-dd if np.isfinite(dd) else 0.0, 1 if np.isfinite(insv) else 0, insv if np.isfinite(insv) else 0.0)
        tracks.append(((sc, tie[0], tie[1], tie[2]), f"THM:{pn}", "THM", sc, r5v, dd))
        thm_scores[pn] = (sc, r5v, dd, insv)

    tracks.sort(key=lambda x: x[0], reverse=True)
    sw2_only_rk = {t[1][4:]: rk for rk, t in enumerate([x for x in tracks if x[2] == "SW2"], 1)}
    thm_only_rk = {t[1][4:]: rk for rk, t in enumerate([x for x in tracks if x[2] == "THM"], 1)}
    dual_rk = {t[1]: rk for rk, t in enumerate(tracks, 1)}

    rows_out = []
    for row in g.itertuples(index=False):
        j = int(row.j)
        sw2_nm = str(row.sw2)
        sw_sc, sw_r5, sw_dd = sw2_scores.get(sw2_nm, (-20, np.nan, np.nan))
        sw_rk = sw2_only_rk.get(sw2_nm, 99)
        sw_du_rk = dual_rk.get(f"SW2:{sw2_nm}", 99)

        best_tid = f"SW2:{sw2_nm}"
        best_kind = "SW2"
        best_sc = sw_sc
        best_rk_dual = sw_du_rk
        best_rk_thm = 99
        best_thm_sc = -20
        best_thm_name = ""
        best_thm_r5 = np.nan
        best_thm_dd120 = np.nan
        best_thm_inst = np.nan
        best_thm_rk20 = float(row.intra_r20_rk) if np.isfinite(row.intra_r20_rk) else 0.5
        best_thm_k1 = 0
        best_thm_k5 = 0
        best_thm_in1 = 0
        best_thm_in20 = 0

        cand_thms = []
        any_thm_in20 = 0
        for pn, rk1, rk5, rk20, rk60, in1, in20, c1 in stk_ent.get(j, ()):
            if in20 > 0:
                any_thm_in20 = 1
            if pn not in thm_scores:
                continue
            tsc, tr5, tdd, tins = thm_scores[pn]
            trk = thm_only_rk.get(pn, 99)
            drk = dual_rk.get(f"THM:{pn}", 99)
            st = tstats[pn]
            cand_thms.append((tsc, -drk, in20, rk20, pn, trk, drk, tr5, tdd, tins, st["kpl_1d"], st["kpl_5d"], in1))

        # Also track best theme specifically among themes where stock pulsed in last 20d (in20 == 1)
        act_thms = [c for c in cand_thms if c[2] == 1]
        best_act_rk = 99
        best_act_sc = -20
        best_act_rk20 = 0.5
        best_act_r5 = np.nan
        if act_thms:
            act_thms.sort(reverse=True)
            a0 = act_thms[0]
            best_act_sc, _, _, best_act_rk20, _, best_act_rk, _, best_act_r5, _, _, _, _, _ = a0

        if cand_thms:
            cand_thms.sort(reverse=True)
            top_t = cand_thms[0]
            best_thm_sc, _, best_thm_in20, t_rk20, best_thm_name, best_rk_thm, t_drk, best_thm_r5, best_thm_dd120, best_thm_inst, best_thm_k1, best_thm_k5, best_thm_in1 = top_t
            if best_thm_sc > sw_sc or (best_thm_sc == sw_sc and t_drk < sw_du_rk):
                best_tid = f"THM:{best_thm_name}"
                best_kind = "THM"
                best_sc = best_thm_sc
                best_rk_dual = t_drk
                best_thm_rk20 = t_rk20

        rows_out.append({
            "sw2_C_sc": sw_sc,
            "sw2_C_rk": sw_rk,
            "thm_best_name": best_thm_name,
            "thm_best_sc": best_thm_sc,
            "thm_best_rk": best_rk_thm,
            "thm_best_r5": best_thm_r5,
            "thm_best_inst": best_thm_inst,
            "thm_best_intra_r20": best_thm_rk20 if best_kind == "THM" else (float(row.intra_r20_rk) if np.isfinite(row.intra_r20_rk) else 0.5),
            "thm_best_kpl1": best_thm_k1,
            "thm_best_kpl5": best_thm_k5,
            "thm_best_in1": best_thm_in1,
            "thm_best_in20": best_thm_in20,
            "any_thm_in20": any_thm_in20,
            "act_thm_sc": best_act_sc,
            "act_thm_rk": best_act_rk,
            "act_thm_rk20": best_act_rk20,
            "act_thm_r5": best_act_r5,
            "dual_track_id": best_tid,
            "dual_track_kind": best_kind,
            "dual_sec_sc": best_sc,
            "dual_sec_rk": best_rk_dual,
            "stk_kpl_1d": int(k1_stk.get(j, 0)),
            "stk_kpl_5d": int(k5_stk.get(j, 0)),
            "stk_kpl_20d": int(k20_stk.get(j, 0)),
            "n_themes": len(cand_thms),
        })
    return pd.DataFrame(rows_out, index=g.index)


def compute_s1_candidates_with_themes(df_s1: pd.DataFrame, panels: dict, use_ir: bool = False) -> pd.DataFrame:
    parts = []
    for ds, g in df_s1.groupby("date", sort=False):
        parts.append(score_s1_tracks_for_day_v2(g, panels[str(ds)], use_ir=use_ir, inst_mode="aw"))
    enr = pd.concat(parts).sort_index()
    out = pd.concat([df_s1, enr], axis=1)

    base_sc = out["sc_C_sector_leader"].to_numpy(np.int64)
    sw2_gate = (out["C_sec_rank"].to_numpy() <= 2) & (out["C_sec_score"].to_numpy() >= 14)
    thm_rk = out["thm_best_rk"].to_numpy()
    thm_sc = out["thm_best_sc"].to_numpy()
    act_rk = out["act_thm_rk"].to_numpy()
    act_sc = out["act_thm_sc"].to_numpy()
    act_rk20 = out["act_thm_rk20"].to_numpy(np.float64)

    r1 = out["r1"].fillna(0.0).to_numpy(np.float64)
    r5_ex_sw2 = out["r5_ex_sw2"].fillna(0.0).to_numpy(np.float64)
    intra_sw2 = out["intra_r20_rk"].fillna(0.5).to_numpy(np.float64)
    intra_thm = out["thm_best_intra_r20"].fillna(0.5).to_numpy(np.float64)
    amtr20 = out["amtr20"].fillna(1.0).to_numpy(np.float64)
    dsh120 = out["dsh120"].fillna(60.0).to_numpy(np.float64)

    c_intra_orig = out["C_intra_lead_pts"].to_numpy(np.int64)
    c_gate_orig = np.where(sw2_gate, 10, -40)
    sc_base_nogate = base_sc - c_gate_orig - c_intra_orig

    # Intra leadership: preserve SW2 exact points when sw2_gate holds; allow theme intra rank only when rescued
    best_intra = np.where(sw2_gate, intra_sw2, np.maximum(intra_sw2, np.maximum(intra_thm, act_rk20)))
    r5_ex_thm = out["r5"].fillna(0.0).to_numpy(np.float64) - np.where(np.isfinite(out["act_thm_r5"]), out["act_thm_r5"], out["thm_best_r5"].fillna(0.0))
    best_r5ex = np.where(sw2_gate, r5_ex_sw2, np.maximum(r5_ex_sw2, r5_ex_thm))
    c_intra_dual = (
        np.where(best_intra >= 0.65, 6, np.where(best_r5ex > 0.0, 3, 0))
        + np.where((r1 >= 0.065) & (amtr20 >= 1.20), 8, np.where(r1 < 0.055, -6, 2))
        + np.where((dsh120 >= 75) & (r1 < 0.065), -8, 0)
    )

    k1_stk = out["stk_kpl_1d"].to_numpy(np.int64)
    k5_stk = out["stk_kpl_5d"].to_numpy(np.int64)
    k20_stk = out["stk_kpl_20d"].to_numpy(np.int64)
    thm_k1 = out["thm_best_kpl1"].to_numpy(np.int64)
    thm_k5 = out["thm_best_kpl5"].to_numpy(np.int64)

    # Active-theme rescue conditions (prevents stale 250d tags like 2023-08-28 创业黑马 from displacing SW2)
    resc_act_in20 = (~sw2_gate) & (act_rk <= 2) & (act_sc >= 14) & (act_rk20 >= 0.70)
    resc_act_kpl1 = (~sw2_gate) & (thm_rk <= 2) & (thm_sc >= 14) & (intra_thm >= 0.70) & ((k1_stk > 0) | (out["thm_best_in20"].to_numpy() > 0))
    resc_kpl1_strict = (~sw2_gate) & (thm_rk <= 2) & (thm_sc >= 14) & (intra_thm >= 0.75) & (k1_stk > 0)

    # Variant 1: Bounded rescue (+4 vs SW2 +10) with active in20 theme & intra >= 0.70
    g_bnd_in20 = np.where(sw2_gate, 10, np.where(resc_act_in20, 4, -40))
    out["sc_T1A_bnd_in20"] = sc_base_nogate + g_bnd_in20 + np.where(sw2_gate, c_intra_orig, c_intra_dual)

    # Variant 2: Full (+10) rescue ONLY for active in20/kpl1 top-2 theme with intra >= 0.70
    g_u2_in20 = np.where(sw2_gate, 10, np.where(resc_act_in20, 10, -40))
    out["sc_T1A_full_in20"] = sc_base_nogate + g_u2_in20 + np.where(sw2_gate, c_intra_orig, c_intra_dual)

    # Variant 3: Bounded (+4) rescue when kpl_1d > 0 or thm_best_in20 > 0
    g_bnd_k120 = np.where(sw2_gate, 10, np.where(resc_act_kpl1, 4, -40))
    out["sc_T1A_bnd_k120"] = sc_base_nogate + g_bnd_k120 + np.where(sw2_gate, c_intra_orig, c_intra_dual)

    # Variant 4: Strict kpl_1d > 0 bounded (+6) rescue
    g_bnd_k1str = np.where(sw2_gate, 10, np.where(resc_kpl1_strict, 6, -40))
    out["sc_T1A_bnd_k1str"] = sc_base_nogate + g_bnd_k1str + np.where(sw2_gate, c_intra_orig, c_intra_dual)

    # Module T1B: KPL mainline pulse bonus/penalty (+4 active mainline, -4 zero KPL pulse/theme)
    pulse_pts = np.where((k1_stk > 0) | (thm_k1 >= 2), 4, np.where((thm_k5 == 0) & (k5_stk == 0), -4, 0))
    out["sc_T1B_sw2_pulse"] = base_sc + pulse_pts
    out["sc_T1AB_bnd_in20_pulse"] = out["sc_T1A_bnd_in20"] + pulse_pts
    out["sc_T1AB_bnd_k1str_pulse"] = out["sc_T1A_bnd_k1str"] + pulse_pts
    # Also check mild +4 KPL active-stock pulse ONLY (zero penalty, addresses 120..124 cliff cleanly)
    pulse_pos = np.where((k1_stk > 0) | (k20_stk >= 2) | (thm_k1 >= 3), 4, 0)
    out["sc_T1AB_bnd_in20_pos4"] = out["sc_T1A_bnd_in20"] + pulse_pos
    out["sc_T1B_sw2_pos4"] = base_sc + pulse_pos
    return out


def main() -> None:
    t0 = time.time()
    df_full = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_is = df_full[df_full["date"] <= "2024-12-31"].copy().reset_index(drop=True)
    del df_full
    df_is = lib.compute_candidate_scores(df_is)
    is_dates = set(df_is["date"].astype(str).unique())

    panels_kpl = ptp.compute_pit_theme_day_panels(lib.NF_TRUNC, "2024-12-31", is_dates, include_ir=False)
    df_is = compute_s1_candidates_with_themes(df_is, panels_kpl, use_ir=False)
    del panels_kpl
    gc.collect()

    # Print IS Anatomy on near-pass pool (>= 115..124 vs >= 125)
    is_buy = df_is[(~df_is["s5a_strict"]) & df_is["buyable_next"] & df_is["fwd_40d_net"].notna()].copy()
    print("=== IS Near-Boundary Cliff Inspection (115..124 vs >=125 on BASE_C) ===")
    for lo, hi, lbl in [(115, 125, "BASE [115, 125)"), (120, 125, "BASE [120, 125)"), (125, 999, "BASE >= 125")]:
        sub = is_buy[(is_buy["sc_C_sector_leader"] >= lo) & (is_buy["sc_C_sector_leader"] < hi)]
        print(f"  {lbl:18s}: n={len(sub):3d} wr40={(sub['fwd_40d_net']>0).mean()*100:5.1f}% m40={sub['fwd_40d_net'].mean():+6.2f}% | k1>0 n={(sub['stk_kpl_1d']>0).sum()} wr={((sub[sub['stk_kpl_1d']>0]['fwd_40d_net']>0).mean()*100 if (sub['stk_kpl_1d']>0).any() else 0):5.1f}% | thm_k5>=3 n={(sub['thm_best_kpl5']>=3).sum()} m40={(sub[sub['thm_best_kpl5']>=3]['fwd_40d_net'].mean() if (sub['thm_best_kpl5']>=3).any() else 0):+6.2f}%")

    # Load IS context
    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, df_is, cutoff_str="2024-12-31")
    env = ctx_t["env"]

    cands = [
        ("BASE_C125", "sc_C_sector_leader", [115, 120, 125, 130, 135]),
        ("T1A_bnd_in20", "sc_T1A_bnd_in20", [115, 120, 125, 130, 135]),
        ("T1A_full_in20", "sc_T1A_full_in20", [115, 120, 125, 130, 135]),
        ("T1A_bnd_k120", "sc_T1A_bnd_k120", [120, 125, 130]),
        ("T1A_bnd_k1str", "sc_T1A_bnd_k1str", [120, 125, 130]),
        ("T1B_sw2_pulse", "sc_T1B_sw2_pulse", [115, 120, 125, 130, 135]),
        ("T1AB_bnd_in20_pl", "sc_T1AB_bnd_in20_pulse", [115, 120, 125, 130, 135]),
        ("T1AB_k1str_pl", "sc_T1AB_bnd_k1str_pulse", [120, 125, 130]),
        ("T1AB_bnd_in20_p4", "sc_T1AB_bnd_in20_pos4", [120, 125, 130]),
        ("T1B_sw2_pos4", "sc_T1B_sw2_pos4", [120, 125, 130]),
    ]

    print(f"\n=== IS (2021-2024) S1 Lock Grid (30 bps, Mode_B & V3.3) | RSS={rss_mb()} MB ===")
    for nm, col, thrs in cands:
        for thr in thrs:
            ovr = dict(ctx_t["sigs"])
            ovr["S1"] = lib.build_s1_sigs_from_df(ctx_t, df_is, col, thr, top_k=5)
            sp_s1 = {"S1": ("S1", thr, 40)}
            sp_v = dict(vs.V32_SPEC); sp_v["S1"] = ("S1", thr, 40)
            rs1_b, _ = vs.sim_v32(ctx_t, strat_spec=sp_s1, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr)
            rs1_a, _ = vs.sim_v32(ctx_t, strat_spec=sp_s1, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr)
            rv_b, _ = vs.sim_v32(ctx_t, strat_spec=sp_v, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            es1 = lib.eval_windows(env, rs1_b, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            es1_a = lib.eval_windows(env, rs1_a, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            ev = lib.eval_windows(env, rv_b, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            print(f"  {nm:16s} thr={thr:3d} | S1_B: n={es1['n_trades']:2d} wr={es1['win_rate_pct']:5.1f}% mult={es1['mult']:6.3f}x ex3={es1['ex_top3_mult']:5.3f}x mdd={es1['mdd_pct']:6.2f}% cal={es1['calmar']:.2f} | S1_A={es1_a['mult']:7.2f}x | V33_B: mult={ev['mult']:6.3f}x (S1={ev['n_S1']}) mdd={ev['mdd_pct']:6.2f}% cal={ev['calmar']:.2f}")

    # Trade details of BASE_C125 vs best candidates
    for nm, col, thr in [
        ("BASE_C125", "sc_C_sector_leader", 125),
        ("T1A_bnd_in20_125", "sc_T1A_bnd_in20", 125),
        ("T1B_sw2_pulse_125", "sc_T1B_sw2_pulse", 125),
        ("T1AB_bnd_in20_pl_125", "sc_T1AB_bnd_in20_pulse", 125),
    ]:
        ovr = dict(ctx_t["sigs"]); ovr["S1"] = lib.build_s1_sigs_from_df(ctx_t, df_is, col, thr, 5)
        rs1_b, _ = vs.sim_v32(ctx_t, strat_spec={"S1": ("S1", thr, 40)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr)
        print(f"\n--- IS Trades: {nm} ---")
        for tr in rs1_b["trades"].itertuples(index=False):
            rrow = df_is[(df_is["date"] == tr.signal_date) & (df_is["ticker"] == tr.ticker)].iloc[0]
            print(f"  {tr.signal_date}->{tr.exit_date} {tr.ticker} {tr.name:6s} {tr.sw2:8s} sc={tr.score} base={rrow['sc_C_sector_leader']} thm={rrow['thm_best_name']} k1={rrow['stk_kpl_1d']} in20={rrow['thm_best_in20']} ret={tr.ret_pct:+6.2f}%")

    print(f"\nDone in {round(time.time()-t0, 1)}s | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
