#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_all.py — Orchestrate Part 1 (PF1..PF7) & Part 2 (T+2 Branch Entry), truncation proof & guardrails."""
from __future__ import annotations

import ast
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from pol_t2_common import (  # noqa: E402
    B1_SPEC, FROZEN_FINAL_SPECS, IS_LO, VLT_HI, apply_final_scheme,
    apply_pol_fix_scheme, build_final_context, build_l45_queue,
    build_policy_ctx, rss_mb, run_pol_t2_sim, sample_mc_world,
    score_l41_scheme,
)
from part1_pol_fixes import build_pf_specs, make_veto_fn, run_part1_suite  # noqa: E402
from part2_t2_branch_entry import build_t2_sim_specs, make_t2_rule_fn, run_part2_suite  # noqa: E402


def build_crn_worlds(ctx: dict[str, Any], n_mc: int = 50) -> list[dict[str, Any]]:
    b = ctx["b"]
    rng = np.random.default_rng(202612043)
    all_dates = np.unique(b["feat"]["ds"])
    pf_keys = ("t4_th", "sw_th", "pen_val", "pm_bon1", "pm_bon3", "fc_th", "bench_th", "up_th", "ew_th")
    worlds = []
    for _ in range(n_mc):
        world = sample_mc_world(rng, all_dates)
        pf_mults = {k: float(rng.uniform(0.9, 1.1)) for k in pf_keys}
        t2_jit = {
            "dip_th": float(rng.uniform(-0.005, 0.005)),
            "str_th": float(rng.uniform(-0.005, 0.005)),
            "drop_th": float(-0.04 * rng.uniform(0.9, 1.1)),
        }
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
        thm = float(B1_SPEC["thr"]) + world["dt"]
        kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        worlds.append({
            "world": world, "scm_bd": scm_bd, "brm_b": brm_b, "rcm_b": rcm_b,
            "trm_b": trm_b, "hdm_b": hdm_b, "thm": thm, "pf_mults": pf_mults, "t2_jit": t2_jit,
        })
    return worlds


def verify_truncation_20241231(ctx_full: dict[str, Any], pctx_full: dict[str, Any]) -> dict[str, Any]:
    """Verify exact 2024-12-31 physical truncation parity (max_ret_diff == 0.0) across Part 1 & Part 2."""
    t_cut = "2024-12-31"
    ctx_tr = build_final_context(t_cut, "trunc")
    pctx_tr = build_policy_ctx(ctx_tr, t_cut)
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]

    pf_specs = build_pf_specs()
    pf_check_ids = [
        "E0_BASE", "PF1_VetoToCash_Top1", "PF2_HeavyPen_25", "PF3_HeavyPen_35",
        "PF4_POL_ActivePM_Rerank", "PF5_POL_ActivePM_Plus_Veto", "PF6_POL_TierDemote",
        "PF7a_AllPOL_CounterGate", "PF7b_PM0_CounterGate", "PF7d_PM0_CounterGate_VetoCash",
    ]
    checks: dict[str, Any] = {}
    for pf_id in pf_check_ids:
        pf_cfg = pf_specs[pf_id]
        sf, tf, kf, bf, hf = apply_pol_fix_scheme(ctx_full, pctx_full, sp_champ, pf_cfg)
        qf = build_l45_queue(ctx_full["b"], sf, tf, kf, sp_champ, ctx_full["rmaps"], VLT_HI, hd_arr=hf, br_arr=bf)
        vff = make_veto_fn(ctx_full, pctx_full, pf_cfg)

        st, tt, kt, bt, ht = apply_pol_fix_scheme(ctx_tr, pctx_tr, sp_champ, pf_cfg)
        qt = build_l45_queue(ctx_tr["b"], st, tt, kt, sp_champ, ctx_tr["rmaps"], t_cut, hd_arr=ht, br_arr=bt)
        vft = make_veto_fn(ctx_tr, pctx_tr, pf_cfg)

        rf = run_pol_t2_sim(ctx_full, qf, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, vff, None)["trades"]
        rt = run_pol_t2_sim(ctx_tr, qt, IS_LO, t_cut, 30.0, 95.0, True, -2.0, 4.5, vft, None)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt
        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        checks[f"P1_{pf_id}"] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}

    # Check Part 2 T+2 simulation rules
    t2_specs = build_t2_sim_specs()
    sc_f, tr_f, tk_f, br_f, hd_f = apply_final_scheme(ctx_full, sp_champ)
    qd_f = build_l45_queue(ctx_full["b"], sc_f, tr_f, tk_f, sp_champ, ctx_full["rmaps"], VLT_HI, hd_arr=hd_f, br_arr=br_f)
    sc_t, tr_t, tk_t, br_t, hd_t = apply_final_scheme(ctx_tr, sp_champ)
    qd_t = build_l45_queue(ctx_tr["b"], sc_t, tr_t, tk_t, sp_champ, ctx_tr["rmaps"], t_cut, hd_arr=hd_t, br_arr=br_t)

    for rid in ("T2_ALL_Uncond", "T2_ALL_BuyDips", "T2_SGUSPB_WaitDips", "T2_BranchAdaptive_DipVsStr", "T2_ROT_Strong"):
        rfn = make_t2_rule_fn(t2_specs[rid])
        rf = run_pol_t2_sim(ctx_full, qd_f, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, None, rfn)["trades"]
        rt = run_pol_t2_sim(ctx_tr, qd_t, IS_LO, t_cut, 30.0, 95.0, True, -2.0, 4.5, None, rfn)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt
        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        checks[f"P2_{rid}"] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}

    del ctx_tr, pctx_tr
    gc.collect()
    return checks


def check_ast_guardrails() -> dict[str, Any]:
    py_files = sorted(OUT_DIR.glob("*.py"))
    yf_hits, fwd_hits, qoq_hits, sqlite_ro_ok = 0, 0, 0, True
    bad_yf = "yf" + "inance"
    pat_fwd = re.compile(r"\bfw" + r"d_[a-zA-Z0-9_]+\b")
    pat_qoq = re.compile(r"\bfund_cnt_" + r"qoq\b")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Import):
                yf_hits += sum(1 for a in sub.names if bad_yf in a.name)
            elif isinstance(sub, ast.ImportFrom):
                if sub.module and bad_yf in sub.module:
                    yf_hits += 1
        if fp.name != "run_all.py":
            fwd_hits += len(pat_fwd.findall(src))
            qoq_hits += len(pat_qoq.findall(src))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_ro_ok = False
    return {
        "files_scanned": len(py_files), "yfinance_imports": yf_hits,
        "fwd_hits": fwd_hits, "qoq_hits": qoq_hits, "sqlite_ro_ok": sqlite_ro_ok,
    }


def main() -> None:
    t0 = time.time()
    ctx = build_final_context(VLT_HI, "full")
    pctx = build_policy_ctx(ctx, VLT_HI)
    worlds = build_crn_worlds(ctx, n_mc=50)

    res1 = run_part1_suite(ctx, pctx, worlds)
    res2 = run_part2_suite(ctx, worlds)

    trunc = verify_truncation_20241231(ctx, pctx)
    all_trunc_ok = all(v["exact_match"] for v in trunc.values())
    max_trunc_diff = max(v["max_ret_diff"] for v in trunc.values())
    print(f"\n=== [2024-12-31 Truncation Proof] all_exact={all_trunc_ok} max_ret_diff={max_trunc_diff} ===")
    assert all_trunc_ok and max_trunc_diff == 0.0, f"Truncation failed: {trunc}"

    ast_chk = check_ast_guardrails()
    assert ast_chk["yfinance_imports"] == 0 and ast_chk["fwd_hits"] == 0 and ast_chk["qoq_hits"] == 0 and ast_chk["sqlite_ro_ok"]

    summary = {
        "meta": {"cutoff_harness": VLT_HI, "runtime_sec": round(time.time() - t0, 1), "rss_mb": rss_mb()},
        "ast_guardrails": ast_chk,
        "truncation_20241231": {"all_exact": all_trunc_ok, "max_ret_diff": max_trunc_diff, "details": trunc},
        "part1_pol_fixes": res1["pol_fix_variants"],
        "part1_exec_diffs": res1["exec_diffs"],
        "part2_signal_buckets": res2["signal_buckets"],
        "part2_bucket_meta": res2["bucket_meta"],
        "part2_sim_rules": res2["sim_rules"],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
