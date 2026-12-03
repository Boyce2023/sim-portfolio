#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_s1_theme_anatomy.py
Step 2a: Enrich S1 policy candidates with strictly causal PIT theme features
(comparing KPL_250 rolling vs KPL_CUM vs KPL+IR) and run IS (2021-2024) anatomy ONLY.
Zero OOS / Zero 2026-11-27 tuning.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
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


def score_s1_tracks_for_day(g: pd.DataFrame, panel_d: dict, use_ir: bool = True, inst_mode: str = "aw") -> pd.DataFrame:
    """
    Compute Stage 1 track scores across BOTH valid SW2 sectors AND valid PIT themes on a policy day,
    then assign each stock its strongest valid track (Dual-Track) + KPL pulse features.
    """
    tstats = panel_d["theme_stats"]
    stk_ent = panel_d["stk_entries"]
    k1_stk = panel_d["kpl_1d_stk"]
    k5_stk = panel_d["kpl_5d_stk"]

    c3_r20 = float(g["c3_r20"].iloc[0]) if np.isfinite(g["c3_r20"].iloc[0]) else 0.0
    c3_r5 = float(g["c3_r5"].iloc[0]) if np.isfinite(g["c3_r5"].iloc[0]) else 0.0
    c3_dd120 = float(g["c3_dd120"].iloc[0]) if np.isfinite(g["c3_dd120"].iloc[0]) else 0.0
    sec_mac_dep = (c3_r20 <= -0.025) or (c3_r5 <= -0.020) or (c3_dd120 <= -0.080)

    def _sec_pts(dd120, r5, inst, max_pol, n_cands):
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

    # 1. Score SW2 tracks identically to C_sec_lead_125
    tracks: list[tuple[tuple, str, str, int, float, float]] = []
    # (sort_key, track_id, track_kind, sec_score, r5, dd120)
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

    # 2. Aggregate candidate counts & pol_sc per PIT theme on this day
    thm_cands: dict[str, list[tuple[int, float, float, float]]] = {}
    for row in g.itertuples(index=False):
        j = int(row.j)
        for pn, rk1, rk5, rk20, rk60, in1, c1 in stk_ent.get(j, ()):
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
    # Rank SW2-only and Unified Dual-Track separately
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

        # Pick strongest PIT theme containing stock j (by thm_sc, tie by -thm_rk, rk20)
        cand_thms = []
        for pn, rk1, rk5, rk20, rk60, in1, c1 in stk_ent.get(j, ()):
            if pn not in thm_scores:
                continue
            tsc, tr5, tdd, tins = thm_scores[pn]
            trk = thm_only_rk.get(pn, 99)
            drk = dual_rk.get(f"THM:{pn}", 99)
            st = tstats[pn]
            cand_thms.append((tsc, -drk, rk20, pn, trk, drk, tr5, tdd, tins, st["kpl_1d"], st["kpl_5d"]))
        if cand_thms:
            cand_thms.sort(reverse=True)
            top_t = cand_thms[0]
            best_thm_sc, _, t_rk20, best_thm_name, best_rk_thm, t_drk, best_thm_r5, best_thm_dd120, best_thm_inst, best_thm_k1, best_thm_k5 = top_t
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
            "thm_best_dd120": best_thm_dd120,
            "thm_best_r5": best_thm_r5,
            "thm_best_inst": best_thm_inst,
            "thm_best_intra_r20": best_thm_rk20 if best_kind == "THM" else (float(row.intra_r20_rk) if np.isfinite(row.intra_r20_rk) else 0.5),
            "thm_best_kpl1": best_thm_k1,
            "thm_best_kpl5": best_thm_k5,
            "dual_track_id": best_tid,
            "dual_track_kind": best_kind,
            "dual_sec_sc": best_sc,
            "dual_sec_rk": best_rk_dual,
            "stk_kpl_1d": int(k1_stk.get(j, 0)),
            "stk_kpl_5d": int(k5_stk.get(j, 0)),
            "n_themes": len(cand_thms),
        })
    return pd.DataFrame(rows_out, index=g.index)


def main() -> None:
    t0 = time.time()
    df_s1 = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_s1 = lib.compute_candidate_scores(df_s1)
    all_dates = set(df_s1["date"].astype(str).unique())

    # Compare 2 theme inclusion variants: KPL_ONLY vs KPL+IR
    for tag, inc_ir in [("kpl_ir", True), ("kpl_only", False)]:
        panels = ptp.compute_pit_theme_day_panels(lib.NF_FULL, "2026-11-27", all_dates, include_ir=inc_ir)
        parts = []
        for ds, g in df_s1.groupby("date", sort=False):
            parts.append(score_s1_tracks_for_day(g, panels[str(ds)], use_ir=inc_ir, inst_mode="aw"))
        enr = pd.concat(parts).sort_index()
        df_e = pd.concat([df_s1, enr], axis=1)

        # IS (2021-2024) ONLY Anatomy!
        is_df = df_e[(df_e["split"] == "IS") & (~df_e["s5a_strict"]) & df_e["buyable_next"]].copy()
        print(f"\n================ S1 IS ANATOMY ({tag}) | n_buy={len(is_df)} ================")
        # Check where Dual-Track upgrades stock into Top-2/Top-3 sector/theme vs SW2-only
        sw_top2 = (df_e["C_sec_rank"] <= 2) & (df_e["C_sec_score"] >= 14)
        # Variant 1: Dual track gate (dual_sec_rk <= 2 & dual_sec_sc >= 14) OR (sw2 top2 | thm top2)
        for nm, mask in [
            ("Orig SW2 C_sec_rk<=2 & sc>=14", (is_df["C_sec_rank"] <= 2) & (is_df["C_sec_score"] >= 14)),
            ("Dual Unified rk<=2 & sc>=14", (is_df["dual_sec_rk"] <= 2) & (is_df["dual_sec_sc"] >= 14)),
            ("SW2_top2 OR THM_top1(sc>=14)", ((is_df["C_sec_rank"] <= 2) & (is_df["C_sec_score"] >= 14)) | ((is_df["thm_best_rk"] <= 1) & (is_df["thm_best_sc"] >= 14))),
            ("SW2_top2 OR THM_top2(sc>=14)", ((is_df["C_sec_rank"] <= 2) & (is_df["C_sec_score"] >= 14)) | ((is_df["thm_best_rk"] <= 2) & (is_df["thm_best_sc"] >= 14))),
            ("stk_kpl_1d > 0", is_df["stk_kpl_1d"] > 0),
            ("stk_kpl_5d > 0", is_df["stk_kpl_5d"] > 0),
            ("stk_kpl_1d == 0", is_df["stk_kpl_1d"] == 0),
        ]:
            sub = is_df[mask & is_df["fwd_40d_net"].notna()]
            print(f"  {nm:30s}: n={len(sub):4d} wr20={(sub['fwd_20d_net']>0).mean()*100:5.1f}% wr40={(sub['fwd_40d_net']>0).mean()*100:5.1f}% m20={sub['fwd_20d_net'].mean():+6.2f}% m40={sub['fwd_40d_net'].mean():+6.2f}% med40={sub['fwd_40d_net'].median():+6.2f}%")

        # Check high-score IS slice (sc >= 120 without sec gate -> score_ex_gate >= 115)
        is_df["base_ex_gate"] = is_df["sc_C_sector_leader"] - np.where((is_df["C_sec_rank"] <= 2) & (is_df["C_sec_score"] >= 14), 10, -40)
        hi = is_df[is_df["base_ex_gate"] >= 110].copy()
        print(f"  --- Near-pass IS pool (base_ex_gate >= 110, n={len(hi)}) ---")
        for nm, mask in [
            ("SW2 top2", (hi["C_sec_rank"] <= 2) & (hi["C_sec_score"] >= 14)),
            ("Dual Unified rk<=2", (hi["dual_sec_rk"] <= 2) & (hi["dual_sec_sc"] >= 14)),
            ("THM rescued (not SW2 top2, THM rk<=2 & sc>=14)", (~((hi["C_sec_rank"] <= 2) & (hi["C_sec_score"] >= 14))) & (hi["thm_best_rk"] <= 2) & (hi["thm_best_sc"] >= 14)),
            ("Neither SW2 top2 nor THM top2", (~((hi["C_sec_rank"] <= 2) & (hi["C_sec_score"] >= 14))) & (~((hi["thm_best_rk"] <= 2) & (hi["thm_best_sc"] >= 14)))),
            ("In KPL today (stk_kpl_1d > 0)", hi["stk_kpl_1d"] > 0),
            ("In KPL 5d (stk_kpl_5d > 0)", hi["stk_kpl_5d"] > 0),
            ("Not in KPL 5d", hi["stk_kpl_5d"] == 0),
        ]:
            sub = hi[mask & hi["fwd_40d_net"].notna()]
            if len(sub):
                print(f"    {nm:48s}: n={len(sub):3d} wr40={(sub['fwd_40d_net']>0).mean()*100:5.1f}% m20={sub['fwd_20d_net'].mean():+6.2f}% m40={sub['fwd_40d_net'].mean():+6.2f}% med40={sub['fwd_40d_net'].median():+6.2f}%")

    print(f"\nDone in {round(time.time()-t0, 1)}s")


if __name__ == "__main__":
    main()
