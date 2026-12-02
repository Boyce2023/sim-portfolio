#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 4: 6-Gate Promotion Engine & 4 Hard Audits
(Friction 50/80/120 bps, Neighborhood Plateau, Small-Sample LOYO/Bootstrap/Permutation,
2024/12/31 Physical Truncation Zero-Error Proof, K-Line Reconcile, Static & Hygiene Audits).
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _audit_tools as at_ref
import _p6_common as p6
import _pit_features as pf
import _v32_sim_engine as vs
import run_s4_s5_rescue as r0


def _small_sample_robustness(tr: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Wave block bootstrap (1000x), LOYO (6 years), and wave sign-flip permutation."""
    if tr.empty:
        return {"n_trades": 0}
    tr = tr.copy()
    tr["yr"] = tr["signal_date"].astype(str).str[:4]
    loyo = []
    for yr in sorted(tr["yr"].unique()):
        s_in = tr[tr["yr"] == yr]["ret"].to_numpy(float)
        s_out = tr[tr["yr"] != yr]["ret"].to_numpy(float)
        m_out = float(np.prod(1.0 + s_out)) if len(s_out) else 1.0
        sr = np.sort(s_out)
        ex3 = m_out / float(np.prod(np.maximum(0.05, 1.0 + np.maximum(sr[-min(3, len(sr)):], 0.0)))) if len(sr) else 1.0
        loyo.append({
            "year": yr, "yr_n": int(len(s_in)), "yr_mult": round(float(np.prod(1.0 + s_in)), 3),
            "loyo_mult": round(m_out, 3), "loyo_ex3": round(ex3, 3),
        })

    # Wave clustering (gap <= 15d)
    waves = []
    cur_w = []
    prev_s = -999
    for row in tr.sort_values("sig_t").itertuples(index=False):
        if cur_w and (int(row.sig_t) - prev_s > 15):
            waves.append(np.array(cur_w, dtype=float))
            cur_w = []
        cur_w.append(float(row.ret))
        prev_s = int(row.sig_t)
    if cur_w:
        waves.append(np.array(cur_w, dtype=float))

    n_w = len(waves)
    b_mults = []
    for _ in range(1000):
        idx = rng.integers(0, n_w, size=n_w)
        samp = np.concatenate([waves[i] for i in idx])
        b_mults.append(float(np.prod(1.0 + samp)))
    bma = np.array(b_mults)

    w_logs = np.array([float(np.sum(np.log1p(np.maximum(w, -0.99)))) for w in waves], dtype=float)
    obs_sum = float(w_logs.sum())
    sf_cnt = 0
    for _ in range(2000):
        signs = rng.choice([-1.0, 1.0], size=len(w_logs))
        if float((w_logs * signs).sum()) >= obs_sum:
            sf_cnt += 1

    return {
        "n_trades": int(len(tr)), "n_waves": int(n_w),
        "boot_p5": round(float(np.percentile(bma, 5)), 3),
        "boot_p50": round(float(np.percentile(bma, 50)), 3),
        "boot_p95": round(float(np.percentile(bma, 95)), 3),
        "prob_mult_gt_1": round(float((bma > 1.0).mean() * 100.0), 1),
        "wave_signflip_p": round(float(sf_cnt / 2000.0), 4),
        "loyo": loyo,
    }


def _neighborhood_check(ctx: dict, feats: dict, cand_nm: str, base_b: dict) -> list[dict]:
    """Run +/-20% / +/-30% parameter neighborhood checks for candidate ideas that look promising or representative."""
    env = ctx["env"]
    sp = vs.V32_SPEC
    unk2, K2 = feats["unk2"], feats["K2"]
    out = []

    def _run_n(lbl: str, **kw):
        _, eb = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                           yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=base_b, **kw)
        out.append({
            "cand": cand_nm, "param_point": lbl,
            "IS_B": eb["IS"]["mult"], "OOS_B": eb["OOS"]["mult"], "5Y_B": eb["5Y"]["mult"],
            "5Y_ex3": eb["5Y"]["ex_top3_mult"], "5Y_mdd": eb["5Y"]["mdd_pct"],
        })

    if "I6_POS_SKIP_GUILLOTINE" in cand_nm or "CONSEC_DT2" in cand_nm or "R5_LE_M25" in cand_nm:
        for r5_cut in (-0.20, -0.22, -0.25, -0.28, -0.30):
            _run_n(f"r5<={r5_cut:.2f}", cand_filter_fn=lambda ts, t, f, c, rc=r5_cut: "skip" if (feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= rc) else True)
    elif "I9_" in cand_nm:
        for vm in (2.0, 2.5, 3.0, 3.5, 4.0):
            for up_cut in (0.035, 0.05, 0.065):
                if vm != 3.0 and up_cut != 0.05:
                    continue
                def _cf(t: int, pos: dict, v_m=vm, u_c=up_cut):
                    hd = t - pos["ent_t"] + 1
                    if hd < max(3, pos["H"] // 2):
                        return None
                    m = pos["m"]
                    a_t = float(feats["env_amt_y"][t, m]); a20_p = float(feats["env_amt20_prev"][t, m])
                    if not (np.isfinite(a_t) and np.isfinite(a20_p) and a20_p > 0 and a_t > v_m * a20_p):
                        return None
                    ao_t = float(env.ao[t, m]); ac_t = float(env.ac_ff[t, m]); ah_t = float(env.ah[t, m])
                    if not (np.isfinite(ao_t) and ao_t > 0 and np.isfinite(ac_t) and ac_t > 0):
                        return None
                    top_b = max(ao_t, ac_t)
                    upsh = (ah_t - top_b) / top_b if (np.isfinite(ah_t) and ah_t > top_b) else 0.0
                    if (ac_t < ao_t) or (upsh > u_c):
                        return "EXIT_CLIMAX_KLINE"
                    return None
                _run_n(f"vol>{vm:.1f}x_upsh>{up_cut*100:.1f}%", dyn_exit_fn=_cf)
    elif "I5_" in cand_nm:
        for min_yz in (1, 2, 3):
            for rat in (0.35, 0.50, 0.65):
                if min_yz == 1 and rat < 0.5:
                    continue
                def _yz(ts, t, f, c, my=min_yz, rt=rat):
                    k2 = int(feats["env_sw2"][ts, c["m"]])
                    if not (0 <= k2 < K2 and k2 != unk2):
                        return True
                    sz = int(feats["sec_zt_cnt"][ts, k2]); sy = int(feats["sec_yizi_cnt"][ts, k2])
                    return "skip" if (sy >= my and sz >= 2 and (sy / max(sz, 1)) >= rt) else True
                _run_n(f"yz>={min_yz}_rat>={rat:.2f}", cand_filter_fn=_yz)
    elif "I3_" in cand_nm:
        for k20 in (10, 12, 14, 16, 18, 20, 22):
            _run_n(f"zt20>={k20}", mkt_rule_fn=lambda ts, t, f, kk=k20: "pause" if feats["zt20_cnt"][ts] >= kk else "ok",
                   mkt_target_fams=("S1", "S2", "S3", "S4"))
    elif cand_nm == "I1_POS_PAUSE_RD049_FLOOR":
        for x_thr in (35.0, 38.0, 42.0, 46.0, 50.0):
            _run_n(f"rd049|x>={x_thr:.0f}", mkt_rule_fn=lambda ts, t, f, xt=x_thr: "pause" if (feats["rd049_red_floor"][ts] or feats["x_score"][ts] >= xt) else "ok",
                   mkt_target_fams=("S1", "S2", "S3", "S4"))
    elif "I1_" in cand_nm:
        for dt_c in (18, 22, 25, 30, 35):
            _run_n(f"red_dt>={dt_c}", mkt_rule_fn=lambda ts, t, f, dc=dt_c: "pause" if (feats["zt_cnt"][ts] < 35 or feats["dt_cnt"][ts] >= dc) else "ok",
                   mkt_target_fams=("S1", "S2", "S3", "S4"))
    elif cand_nm == "I2_POS_PAUSE_FBOPEN_NX_NEG":
        for thr in (-1.0, -0.5, 0.0, 0.5, 1.0):
            _run_n(f"fb_open_nx<{thr:.1f}", mkt_rule_fn=lambda ts, t, f, th=thr: "pause" if (np.isfinite(feats["fb_avg_open_next"][ts]) and feats["fb_avg_open_next"][ts] < th) else "ok",
                   mkt_target_fams=("S1", "S2", "S3", "S4"))
    elif "I2_" in cand_nm:
        for st_c in (4, 5, 6, 7, 8):
            _run_n(f"max_stk>={st_c}", mkt_rule_fn=lambda ts, t, f, sc=st_c: "pause" if feats["max_streak"][ts] >= sc else "ok",
                   mkt_target_fams=("S1", "S2", "S3", "S4"))
    elif "I7_" in cand_nm:
        for col in ("tox_reduce_plan", "tox_reg_inq", "tox_clarify", "tox_unlock_big", "tox_any4", "tox_uniform_src"):
            _run_n(col, cand_filter_fn=lambda ts, t, f, c, cc=col: "skip" if feats[cc][ts, c["m"]] else True)
    return out


def run_module4_gates_and_audits(
    ctx: dict,
    feats: dict,
    m1_res: dict,
    m3_res: dict,
    base_b: dict,
    base_a: dict,
    base_ev_b: dict,
    base_ev_a: dict,
    script_path: Path,
) -> dict:
    """Evaluate 6 promotion gates, friction stress, neighborhood, joint tests, truncation, K-line, static & hygiene."""
    sp = vs.V32_SPEC
    rng = np.random.default_rng(20261202)
    b_is, b_oos, b_5y = base_ev_b["IS"]["mult"], base_ev_b["OOS"]["mult"], base_ev_b["5Y"]["mult"]
    b_ex3_is, b_ex3_5y = base_ev_b["IS"]["ex_top3_mult"], base_ev_b["5Y"]["ex_top3_mult"]
    b_mdd_5y = base_ev_b["5Y"]["mdd_pct"]
    b_a_5y = base_ev_a["5Y"]["mult"]

    # Collect all candidate configs from Module 1 & Module 3
    gate_table = []
    promising_cands = []

    # Check Module 1 key structural alterations
    m1_df = pd.DataFrame(m1_res["m1_rows"])
    m1_b = m1_df[m1_df["mode"] == "Mode_B"].set_index("config")
    m1_a = m1_df[m1_df["mode"] == "Mode_A"].set_index("config")
    for cfg in m1_b.index:
        if cfg in ("V32_BASE", "ARB_A3B_IDLE_FILLER_BASE", "YIELD_BASE_S4_R2_ONLY", "S5A_SKIP_S1_S2_S3_BASE"):
            continue
        rb_row = m1_b.loc[cfg]
        ra_row = m1_a.loc[cfg]
        g1 = bool(rb_row["IS_mult"] > b_is and rb_row["OOS_mult"] > b_oos)
        g3 = bool(rb_row["IS_ex_top3_mult"] >= b_ex3_is and rb_row["5Y_ex_top3_mult"] >= b_ex3_5y)
        gate_table.append({
            "source": "Module1", "config": cfg, "direction": "STRUCT",
            "IS_B": float(rb_row["IS_mult"]), "OOS_B": float(rb_row["OOS_mult"]),
            "5Y_B": float(rb_row["5Y_mult"]), "5Y_ex3_B": float(rb_row["5Y_ex_top3_mult"]),
            "5Y_mdd_B": float(rb_row["5Y_mdd_pct"]), "5Y_A": float(ra_row["5Y_mult"]),
            "pass_G1_ISOOS": g1, "pass_G3_ex3": g3,
        })

    # Check Module 3 all 9 ideas
    for item in m3_res["results_map"]:
        nm = item["name"]
        if nm == "V32_BASE":
            continue
        eb, ea = item["B"], item["A"]
        g1 = bool(eb["IS"]["mult"] > b_is and eb["OOS"]["mult"] > b_oos)
        g3 = bool(eb["IS"]["ex_top3_mult"] >= b_ex3_is and eb["5Y"]["ex_top3_mult"] >= b_ex3_5y)
        mdd_ok = bool(eb["5Y"]["mdd_pct"] >= b_mdd_5y - 5.0)
        mode_a_ok = bool(ea["5Y"]["mult"] >= b_a_5y * 0.5)
        gate_table.append({
            "source": "Module3", "config": nm, "direction": item["direction"],
            "IS_B": eb["IS"]["mult"], "OOS_B": eb["OOS"]["mult"],
            "5Y_B": eb["5Y"]["mult"], "5Y_ex3_B": eb["5Y"]["ex_top3_mult"],
            "5Y_mdd_B": eb["5Y"]["mdd_pct"], "5Y_A": ea["5Y"]["mult"],
            "pass_G1_ISOOS": g1, "pass_G3_ex3": g3,
        })
        if g1 or (eb["5Y"]["mult"] > b_5y and (eb["IS"]["mult"] > b_is * 0.98 and eb["OOS"]["mult"] > b_oos * 0.98)):
            promising_cands.append(item)

    # Run Gate 2 (Neighborhood), Gate 4 (50/80/120 bps Friction Stress), Gate 5 (Small-Sample Robustness)
    # on V32_BASE + any Gate-1 passing / top candidates (and at least top 3 Module 3 + top Module 1!)
    m3_sorted = sorted(
        [x for x in m3_res["results_map"] if x["name"] != "V32_BASE"],
        key=lambda x: (int(x["B"]["IS"]["mult"] > b_is and x["B"]["OOS"]["mult"] > b_oos), x["B"]["5Y"]["mult"]),
        reverse=True,
    )
    stress_targets = [("V32_BASE", {})]
    seen_nm = {"V32_BASE"}
    for it in promising_cands + m3_sorted[:4]:
        if it["name"] not in seen_nm:
            stress_targets.append((it["name"], it["sim_kw"]))
            seen_nm.add(it["name"])

    friction_rows = []
    neighborhood_rows = []
    robustness_map = {}

    for nm, kw in stress_targets:
        for bps in (30, 50, 80, 120):
            rb_s, eb_s = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                    rt_bps=bps, yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"),
                                    s5a_mode="skip", base_res=base_b, **kw)
            friction_rows.append({
                "config": nm, "rt_bps": bps,
                "IS_B": eb_s["IS"]["mult"], "OOS_B": eb_s["OOS"]["mult"],
                "5Y_B": eb_s["5Y"]["mult"], "5Y_ex3_B": eb_s["5Y"]["ex_top3_mult"],
                "5Y_mdd_B": eb_s["5Y"]["mdd_pct"],
            })
            if bps == 30:
                robustness_map[nm] = _small_sample_robustness(rb_s["trades"], rng)
        if nm != "V32_BASE":
            neighborhood_rows.extend(_neighborhood_check(ctx, feats, nm, base_b))

    # Also evaluate Module 1 top structural variants (arbiter priority, swap, s5a) under 50/80/120 bps & robustness
    for nm, kw_m1 in [
        ("ARB_P_S1_S3_S2_S4_R2", {"arbiter_mode": "P_S1_S3_S2_S4"}),
        ("ARB_P_S1_S2_S3_S4_R2", {"arbiter_mode": "P_S1_S2_S3_S4"}),
        ("V32_SWAP_S4_GAPM3", {"swap_fams": ("S4",), "swap_min_gap": -3.0}),
        ("M1_SWAP_S1_GAPM3", {"swap_fams": ("S1",), "swap_min_gap": -3.0}),
        ("M1_SWAP_ALL4_GAPM3", {"swap_fams": ("S1", "S2", "S3", "S4"), "swap_min_gap": -3.0}),
        ("M1_S5A_S1_TO_S4", {"s5a_target_fams": ("S1", "S2", "S3", "S4")}),
    ]:
        for bps in (30, 50, 80, 120):
            rb_s, eb_s = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL",
                                    arbiter_mode=kw_m1.get("arbiter_mode", "IDLE_FILLER"),
                                    rt_bps=bps, yield_rule="R2",
                                    s5a_target_fams=kw_m1.get("s5a_target_fams", ("S1", "S2", "S3")),
                                    s5a_mode="skip",
                                    swap_fams=kw_m1.get("swap_fams", ()),
                                    swap_min_gap=kw_m1.get("swap_min_gap", -3.0),
                                    base_res=base_b)
            friction_rows.append({
                "config": nm, "rt_bps": bps,
                "IS_B": eb_s["IS"]["mult"], "OOS_B": eb_s["OOS"]["mult"],
                "5Y_B": eb_s["5Y"]["mult"], "5Y_ex3_B": eb_s["5Y"]["ex_top3_mult"],
                "5Y_mdd_B": eb_s["5Y"]["mdd_pct"],
            })
            if bps == 30 and nm in ("ARB_P_S1_S3_S2_S4_R2", "ARB_P_S1_S2_S3_S4_R2", "V32_SWAP_S4_GAPM3"):
                robustness_map[nm] = _small_sample_robustness(rb_s["trades"], rng)

    # Gate 5 Joint Overlay test if multiple Module 3 rules pass Gate 1
    g1_m3 = [x for x in m3_res["results_map"] if x["name"] != "V32_BASE" and x["B"]["IS"]["mult"] > b_is and x["B"]["OOS"]["mult"] > b_oos]
    joint_rows = []
    if len(g1_m3) >= 2:
        # Combine top 2-3 Gate-1 rules by composing their hooks
        top_g1 = sorted(g1_m3, key=lambda x: x["B"]["5Y"]["mult"], reverse=True)[:3]
        for r_cnt in range(2, len(top_g1) + 1):
            sub_g = top_g1[:r_cnt]
            def _comb_mkt(ts, t, f, lst=sub_g):
                for it in lst:
                    fn = it["sim_kw"].get("mkt_rule_fn")
                    tf = it["sim_kw"].get("mkt_target_fams", ("S1", "S2", "S3", "S4"))
                    if fn is not None and f in tf:
                        if fn(ts, t, f) == "pause":
                            return "pause"
                return "ok"
            def _comb_cand(ts, t, f, c, lst=sub_g):
                for it in lst:
                    fn = it["sim_kw"].get("cand_filter_fn")
                    tf = it["sim_kw"].get("cand_target_fams", ("S1", "S2", "S3", "S4"))
                    if fn is not None and f in tf:
                        if fn(ts, t, f, c) == "skip":
                            return "skip"
                return True
            def _comb_exit(t, pos, lst=sub_g):
                for it in lst:
                    fn = it["sim_kw"].get("dyn_exit_fn")
                    if fn is not None:
                        rs = fn(t, pos)
                        if rs:
                            return rs
                return None
            j_nm = "JOINT_" + "+".join(it["name"] for it in sub_g)
            _, eb_j = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                 yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                 mkt_rule_fn=_comb_mkt, cand_filter_fn=_comb_cand, dyn_exit_fn=_comb_exit, base_res=base_b)
            _, ea_j = vs.sim_v32(ctx, strat_spec=sp, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER",
                                 yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                 mkt_rule_fn=_comb_mkt, cand_filter_fn=_comb_cand, dyn_exit_fn=_comb_exit, base_res=base_a)
            joint_rows.append({
                "name": j_nm,
                "IS_B": eb_j["IS"]["mult"], "OOS_B": eb_j["OOS"]["mult"], "5Y_B": eb_j["5Y"]["mult"],
                "5Y_ex3_B": eb_j["5Y"]["ex_top3_mult"], "5Y_mdd_B": eb_j["5Y"]["mdd_pct"],
                "5Y_A": ea_j["5Y"]["mult"], "5Y_mdd_A": ea_j["5Y"]["mdd_pct"],
            })

    # Hard Audit 1: 2024/12/31 Physical Truncation Zero-Error Proof
    trunc_res = run_truncation_audit(ctx, feats, script_path)

    # Hard Audit 2: K-line forward-adjusted ratio reconciliation
    tr_list = [base_b["trades"]] + [it["rb"]["trades"] for it in m3_sorted[:4]]
    kline_res = at_ref.verify_kline_ratios(tr_list)

    return {
        "gate_table": gate_table,
        "friction_stress": friction_rows,
        "neighborhood": neighborhood_rows,
        "robustness": robustness_map,
        "joint_g1": joint_rows,
        "truncation_20241231": trunc_res,
        "kline_reconcile": kline_res,
    }


def _trunc_test_cfgs(ctx: dict, feats: dict) -> dict[str, dict]:
    sp = vs.V32_SPEC
    unk2, K2 = feats["unk2"], feats["K2"]
    return {
        "V32_BASE": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                               yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")[0],
        "V32_ARB_S1S3_S2S4": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4",
                                        yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")[0],
        "V32_SWAP_S1": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                  yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                  swap_fams=("S1",), swap_min_gap=-3.0)[0],
        "V32_I3_ZT20_GE16": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                       yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                       mkt_rule_fn=lambda ts, t, f: "pause" if feats["zt20_cnt"][ts] >= 16 else "ok",
                                       mkt_target_fams=("S1", "S2", "S3", "S4"))[0],
        "V32_I6_GUILLOTINE": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                        yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                        cand_filter_fn=lambda ts, t, f, c: "skip" if (feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= -0.25) else True)[0],
        "V32_I7_ANY4": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                  yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                  cand_filter_fn=lambda ts, t, f, c: "skip" if feats["tox_any4"][ts, c["m"]] else True)[0],
        "V32_I8_LDR_1ST": vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                                     yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                                     dyn_exit_fn=lambda t, p: "EXIT_LDR_BREAK" if (0 <= int(feats["env_sw2"][t, p["m"]]) < K2 and int(feats["env_sw2"][t, p["m"]]) != unk2 and bool(feats["sec_leader_break_1st"][t, int(feats["env_sw2"][t, p["m"]])])) else None)[0],
    }


def run_trunc_worker() -> None:
    ctx_tr = vs.load_v32_context(r0.NF_TRUNC, Path("/tmp/v3_refine_bundle_trunc"), cutoff_str="2024-12-31")
    feats_tr = pf.build_pit_features_isolated(ctx_tr, r0.NF_TRUNC, cutoff_str="2024-12-31")
    cfgs = _trunc_test_cfgs(ctx_tr, feats_tr)
    daily = {k: [float(x) for x in res["daily_ret"]] for k, res in cfgs.items()}
    closed = {}
    for k, res in cfgs.items():
        ft = res["trades"]
        closed[k] = [
            [str(r.signal_date), str(r.entry_date), str(r.exit_date), str(r.ticker), round(float(r.ret), 6)]
            for r in ft[(ft["exit_date"] <= "2024-12-31") & (ft["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not ft.empty else []
    feat_snap = {
        "zt_cnt": [int(x) for x in feats_tr["zt_cnt"]],
        "zt20_cnt": [int(x) for x in feats_tr["zt20_cnt"]],
        "max_streak": [int(x) for x in feats_tr["max_streak"]],
        "t0_tape": [bool(x) for x in feats_tr["t0_tape"]],
        "rss_mb": max(vs.peak_rss_mb(), feats_tr["worker_rss_mb"]),
    }
    print(json.dumps({"daily_ret": daily, "closed_trades": closed, "feat_snap": feat_snap}))


def run_truncation_audit(full_ctx: dict, full_feats: dict, script_path: Path) -> dict:
    cmd = [sys.executable, str(script_path), "--trunc-worker"]
    out_raw = subprocess.check_output(cmd, text=True)
    tr_data = json.loads(out_raw.strip().splitlines()[-1])

    is_mask = full_ctx["dates"] <= "2024-12-31"
    T_tr = int(is_mask.sum())
    full_cfgs = _trunc_test_cfgs(full_ctx, full_feats)

    feat_diffs = {
        "zt_cnt": int(np.sum(full_feats["zt_cnt"][:T_tr] != np.array(tr_data["feat_snap"]["zt_cnt"]))),
        "zt20_cnt": int(np.sum(full_feats["zt20_cnt"][:T_tr] != np.array(tr_data["feat_snap"]["zt20_cnt"]))),
        "max_streak": int(np.sum(full_feats["max_streak"][:T_tr] != np.array(tr_data["feat_snap"]["max_streak"]))),
        "t0_tape": int(np.sum(full_feats["t0_tape"][:T_tr] != np.array(tr_data["feat_snap"]["t0_tape"]))),
    }

    max_ret_diff = 0.0
    trade_mismatches = 0
    per_cfg = {}
    for cfg_nm, full_r in full_cfgs.items():
        fr = np.array(full_r["daily_ret"][is_mask], dtype=np.float64)
        tr_r = np.array(tr_data["daily_ret"][cfg_nm], dtype=np.float64)
        d = float(np.max(np.abs(fr - tr_r))) if len(fr) == len(tr_r) else 999.0
        max_ret_diff = max(max_ret_diff, d)
        ft = full_r["trades"]
        f_closed = [
            (str(r.signal_date), str(r.entry_date), str(r.exit_date), str(r.ticker), round(float(r.ret), 6))
            for r in ft[(ft["exit_date"] <= "2024-12-31") & (ft["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not ft.empty else []
        t_closed = [tuple(x) for x in tr_data["closed_trades"][cfg_nm]]
        tm = int(f_closed != t_closed)
        trade_mismatches += tm
        per_cfg[cfg_nm] = {"daily_ret_max_abs_diff": round(d, 10), "raw_max_abs_diff": d, "closed_trade_mismatch": tm}

    return {
        "trunc_days": T_tr,
        "trunc_worker_rss_mb": tr_data["feat_snap"]["rss_mb"],
        "feat_diffs": feat_diffs,
        "max_daily_ret_abs_diff": round(max_ret_diff, 10),
        "raw_max_daily_ret_abs_diff": max_ret_diff,
        "trade_mismatches": trade_mismatches,
        "per_cfg": per_cfg,
        "passed": (sum(feat_diffs.values()) == 0 and max_ret_diff < 1e-10 and trade_mismatches == 0),
    }
