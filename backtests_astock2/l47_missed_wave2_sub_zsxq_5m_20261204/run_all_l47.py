#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_all_l47.py — Orchestrate S1 (LOO Ablation), S2 (ZSXQ PIT), S3 (5m Audit) & Truncation Proofs."""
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
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from l47_common import (  # noqa: E402
    B1_SPEC, FROZEN_FINAL_SPECS, IS_LO, VLT_HI,
    apply_l47_scheme, build_crn_worlds_l47, build_fast_queue_static,
    build_final_context, build_l41_subterms, build_pf_specs, build_policy_ctx,
    build_queue_fast, rss_mb, run_l47_sim, score_l41_ablate,
)
from step1_s1_ablation import L41_ABL_KEYS, _tie_arr, build_s1_loo_specs, run_s1_suite  # noqa: E402
from step2_s2_zsxq import ZSXQ_LO, apply_zsxq_overlay, attach_zsxq_to_l461, build_s2_zsxq_specs, run_s2_suite  # noqa: E402
from step3_s3_intraday_5m import run_s3_suite  # noqa: E402


def verify_truncation_20241231(
    ctx_full: dict[str, Any], pctx_full: dict[str, Any], sub_full: dict[str, Any], qs_full: dict[str, Any],
    zf_full: dict[str, Any], s1_check_specs: dict[str, dict[str, Any]], s2_check_ids: list[str],
) -> dict[str, Any]:
    """Verify exact 2024-12-31 physical truncation parity (max_ret_diff == 0.0) across S1 & S2."""
    t_cut = "2024-12-31"
    ctx_tr = build_final_context(t_cut, "trunc")
    pctx_tr = build_policy_ctx(ctx_tr, t_cut)
    sub_tr = build_l41_subterms(ctx_tr)
    qs_tr = build_fast_queue_static(ctx_tr, t_cut)
    zf_tr = attach_zsxq_to_l461(ctx_tr, t_cut)

    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_base = build_pf_specs()["PF7b_PM0_CounterGate"]
    checks: dict[str, Any] = {}

    def _run_pair(tag: str, abl: dict[str, Any], tie_mode: str, min_gap: float, max_gap: float, cooldown: int, exit_cfg: dict[str, Any] | None, zcfg: dict[str, Any] | None) -> None:
        # Full
        if any(k in abl for k in L41_ABL_KEYS):
            sc0_f, hd0_f, br0_f, rc0_f, tr0_f = score_l41_ablate(sub_full, B1_SPEC, None, abl)
        else:
            b = ctx_full["b"]
            sc0_f, hd0_f, br0_f, rc0_f, tr0_f = b["sc0"], b["hd0"], b["br0"], b["rc0"], b["tr0"]
        scf, tf, tkf, brf, hdf = apply_l47_scheme(ctx_full, pctx_full, sp_champ, pf_base, sc0_f, br0_f, rc0_f, tr0_f, hd0_f, abl)
        if zcfg is not None:
            scf = apply_zsxq_overlay(scf, brf, zf_full, zcfg)
        qf = build_queue_fast(qs_full, scf, tf, brf, hdf, rc0_f, 95.0, _tie_arr(sub_full, tie_mode), top_k=tkf)
        rf = run_l47_sim(ctx_full, qf, IS_LO, VLT_HI, 30.0, 95.0, True, min_gap, max_gap, None, exit_cfg, cooldown, False)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf

        # Trunc
        if any(k in abl for k in L41_ABL_KEYS):
            sc0_t, hd0_t, br0_t, rc0_t, tr0_t = score_l41_ablate(sub_tr, B1_SPEC, None, abl)
        else:
            bt = ctx_tr["b"]
            sc0_t, hd0_t, br0_t, rc0_t, tr0_t = bt["sc0"], bt["hd0"], bt["br0"], bt["rc0"], bt["tr0"]
        sct, tt, tkt, brt, hdt = apply_l47_scheme(ctx_tr, pctx_tr, sp_champ, pf_base, sc0_t, br0_t, rc0_t, tr0_t, hd0_t, abl)
        if zcfg is not None:
            sct = apply_zsxq_overlay(sct, brt, zf_tr, zcfg)
        qt = build_queue_fast(qs_tr, sct, tt, brt, hdt, rc0_t, 95.0, _tie_arr(sub_tr, tie_mode), top_k=tkt)
        rt = run_l47_sim(ctx_tr, qt, IS_LO, t_cut, 30.0, 95.0, True, min_gap, max_gap, None, exit_cfg, cooldown, False)["trades"]
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt

        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        checks[tag] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}

    for sid, vsp in s1_check_specs.items():
        _run_pair(f"S1_{sid}", vsp["abl"], vsp["tie_mode"], vsp["min_gap"], vsp["max_gap"], vsp["cooldown"], vsp["exit_cfg"], None)

    s2_specs = build_s2_zsxq_specs()
    for zid in s2_check_ids:
        _run_pair(f"S2_{zid}", {}, "default", -2.0, 4.5, 1, None, s2_specs[zid])

    del ctx_tr, pctx_tr, sub_tr, qs_tr, zf_tr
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
        for sub_n in ast.walk(tree):
            if isinstance(sub_n, ast.Import):
                yf_hits += sum(1 for a in sub_n.names if bad_yf in a.name)
            elif isinstance(sub_n, ast.ImportFrom):
                if sub_n.module and bad_yf in sub_n.module:
                    yf_hits += 1
        if fp.name != "run_all_l47.py":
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
    sub = build_l41_subterms(ctx)
    qs = build_fast_queue_static(ctx, VLT_HI)
    worlds = build_crn_worlds_l47(ctx, n_mc=50)

    res_s1 = run_s1_suite(ctx, pctx, sub, qs, worlds)
    res_s2 = run_s2_suite(ctx, pctx, qs, worlds)
    res_s3 = run_s3_suite(ctx, pctx, qs)

    # Save unified S1 + S2 CSV
    combined_df = pd.concat([pd.DataFrame(res_s1["rows"]), pd.DataFrame(res_s2["rows"])], ignore_index=True, sort=False)
    combined_df.to_csv(OUT_DIR / "ablation_and_zsxq.csv", index=False)

    # Truncation proof on L461_BASE + top S1 winners + Slim combos + S2 ZSXQ variants
    s1_loo = build_s1_loo_specs()
    s1_rows_df = pd.DataFrame(res_s1["rows"])
    top_s1_ids = s1_rows_df.sort_values(["mc50_beat_l461_pct", "full_30_mult"], ascending=False)["variant_id"].head(6).tolist()
    s1_check_specs = {"L461_BASE": s1_loo["L461_BASE"]}
    for tid in top_s1_ids:
        if tid in s1_loo:
            s1_check_specs[tid] = s1_loo[tid]
    for k, v in res_s1["slim_specs"].items():
        s1_check_specs[k] = v

    s2_check_ids = [
        "Z0_BASE_L461", "Z1a_Risk5d_VetoAll", "Z1b_Risk5d_VetoNonPOL",
        "Z1c_Risk5d_Pen10_Unclamp", "Z2a_SolidSM_ContNP_6", "Z2e_SolidSM_Q3_V2State",
        "Z3a_ZSXQ90_CrowdPen5_100", "Z3b_ZSXQ90_CrowdVeto_120", "Z3c_ZSXQ90_HighBon4_60",
        "Z4a_RiskVetoNP_SolidSM", "Z4c_RiskVetoNP_SolidSM_Z90Pen", "Z4d_RiskVetoNP_Plus_Z90Veto120",
    ]
    trunc = verify_truncation_20241231(ctx, pctx, sub, qs, res_s2["zf"], s1_check_specs, s2_check_ids)
    all_trunc_ok = all(v["exact_match"] for v in trunc.values())
    max_trunc_diff = max(v["max_ret_diff"] for v in trunc.values())
    print(f"\n=== [2024-12-31 Truncation Proof] checked={len(trunc)} all_exact={all_trunc_ok} max_ret_diff={max_trunc_diff} ===")
    assert all_trunc_ok and max_trunc_diff == 0.0, f"Truncation failed: {trunc}"

    ast_chk = check_ast_guardrails()
    assert ast_chk["yfinance_imports"] == 0 and ast_chk["fwd_hits"] == 0 and ast_chk["qoq_hits"] == 0 and ast_chk["sqlite_ro_ok"]

    summary = {
        "meta": {"cutoff_harness": VLT_HI, "runtime_sec": round(time.time() - t0, 1), "rss_mb": rss_mb()},
        "ast_guardrails": ast_chk,
        "truncation_20241231": {"checked": len(trunc), "all_exact": all_trunc_ok, "max_ret_diff": max_trunc_diff, "details": trunc},
        "s1_ablation_and_slim": res_s1["rows"],
        "s1_slim_specs": {k: {"label": v["label"], "abl": v["abl"], "min_gap": v["min_gap"], "max_gap": v["max_gap"], "cooldown": v["cooldown"]} for k, v in res_s1["slim_specs"].items()},
        "s2_zsxq_q8": res_s2["q8_info"],
        "s2_zsxq_variants": res_s2["rows"],
        "s2_exec_diffs": res_s2["exec_diffs"],
        "s3_5m_coverage": res_s3["coverage"],
        "s3_5m_audit": res_s3["audit_rows"],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
