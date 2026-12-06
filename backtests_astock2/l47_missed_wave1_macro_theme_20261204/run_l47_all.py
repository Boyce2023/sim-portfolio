#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_l47_all.py — Nominal, Paired CRN MC50, 2024-12-31 Truncation & AST Audit for M1..M7 on L4.6.1."""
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
POL_T2_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204")
for _p in (str(OUT_DIR), str(POL_T2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pol_t2_common import (  # noqa: E402
    B1_SPEC, FROZEN_FINAL_SPECS, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    apply_pol_fix_scheme, build_final_context, build_l45_queue, build_policy_ctx,
    eval_paired_top1_with_veto, perturb_final_spec, rss_mb, sample_mc_world,
    score_l41_scheme, slice_d15_metrics,
)
from part1_pol_fixes import build_pf_specs  # noqa: E402
from l47_features import build_l47_features  # noqa: E402
from l47_variants import apply_l47_scheme, build_l47_specs, perturb_l47_cfg, run_l47_sim  # noqa: E402

PF7B_CFG = build_pf_specs()["PF7b_PM0_CounterGate"]
SP_CHAMP = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]


def _needs_new_queue(vcfg: dict[str, Any]) -> bool:
    return any(
        str(vcfg.get(k, "none")) != "none"
        for k in ("m1_mode", "m2_mode", "m3b_mode", "m6a_col", "m6b_act")
    ) or str(vcfg.get("m4_act", "none")) == "pen_hi" or float(vcfg.get("m5_bon", 0.0)) > 0.0 or float(vcfg.get("w_yz", 0.0)) > 0.0


def build_crn_worlds(ctx: dict[str, Any], n_mc: int = 50) -> list[dict[str, Any]]:
    b = ctx["b"]
    rng = np.random.default_rng(202612047)
    all_dates = np.unique(b["feat"]["ds"])
    pf_keys = ("t4_th", "sw_th", "pen_val", "pm_bon1", "pm_bon3", "fc_th", "bench_th", "up_th", "ew_th")
    l47_keys = (
        "rot_thr", "fmv_max", "rt_min", "ma_th", "r20_th", "cons_ma_th",
        "dd_th", "r5_th", "m4_pen", "m5_bon", "m6a_th", "m6b_th", "m6b_pen", "w_yz",
    )
    worlds: list[dict[str, Any]] = []
    for _ in range(n_mc):
        world = sample_mc_world(rng, all_dates)
        pf_mults = {k: float(rng.uniform(0.9, 1.1)) for k in pf_keys}
        l47_mults = {k: float(rng.uniform(0.9, 1.1)) for k in l47_keys}
        rt_bps_mc = float(rng.uniform(25.0, 45.0))
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
        thm = float(B1_SPEC["thr"]) + world["dt"]
        kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        worlds.append({
            "world": world, "scm_bd": scm_bd, "brm_b": brm_b, "rcm_b": rcm_b,
            "trm_b": trm_b, "hdm_b": hdm_b, "thm": thm, "rt_bps": rt_bps_mc,
            "pf_mults": pf_mults, "l47_mults": l47_mults,
        })
    return worlds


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
        if fp.name != "run_l47_all.py":
            fwd_hits += len(pat_fwd.findall(src))
            qoq_hits += len(pat_qoq.findall(src))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_ro_ok = False
    return {
        "files_scanned": len(py_files), "yfinance_imports": yf_hits,
        "fwd_hits": fwd_hits, "qoq_hits": qoq_hits, "sqlite_ro_ok": sqlite_ro_ok,
    }


def verify_truncation_20241231(
    ctx_full: dict[str, Any], pctx_full: dict[str, Any], f47_full: dict[str, Any], specs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    t_cut = "2024-12-31"
    ctx_tr = build_final_context(t_cut, "trunc")
    pctx_tr = build_policy_ctx(ctx_tr, t_cut)
    f47_tr = build_l47_features(ctx_tr, pctx_tr, t_cut, build_m2=False)

    base_f = apply_pol_fix_scheme(ctx_full, pctx_full, SP_CHAMP, PF7B_CFG)
    base_t = apply_pol_fix_scheme(ctx_tr, pctx_tr, SP_CHAMP, PF7B_CFG)
    qd_bf = build_l45_queue(ctx_full["b"], base_f[0], base_f[1], base_f[2], SP_CHAMP, ctx_full["rmaps"], VLT_HI, hd_arr=base_f[4], br_arr=base_f[3])
    qd_bt = build_l45_queue(ctx_tr["b"], base_t[0], base_t[1], base_t[2], SP_CHAMP, ctx_tr["rmaps"], t_cut, hd_arr=base_t[4], br_arr=base_t[3])

    checks: dict[str, Any] = {}
    for vid, vcfg in specs.items():
        if _needs_new_queue(vcfg):
            sf, tf, kf, bf, hf = apply_l47_scheme(ctx_full, pctx_full, f47_full, SP_CHAMP, PF7B_CFG, vcfg, base_out=base_f)
            qf = build_l45_queue(ctx_full["b"], sf, tf, kf, SP_CHAMP, ctx_full["rmaps"], VLT_HI, hd_arr=hf, br_arr=bf)
            st, tt, kt, bt, ht = apply_l47_scheme(ctx_tr, pctx_tr, f47_tr, SP_CHAMP, PF7B_CFG, vcfg, base_out=base_t)
            qt = build_l45_queue(ctx_tr["b"], st, tt, kt, SP_CHAMP, ctx_tr["rmaps"], t_cut, hd_arr=ht, br_arr=bt)
        else:
            qf, qt = qd_bf, qd_bt

        rf = run_l47_sim(ctx_full, pctx_full, f47_full, qf, vcfg, IS_LO, VLT_HI, 30.0, 95.0)["trades"]
        rt = run_l47_sim(ctx_tr, pctx_tr, f47_tr, qt, vcfg, IS_LO, t_cut, 30.0, 95.0)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt
        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        checks[vid] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}

    del ctx_tr, pctx_tr, f47_tr
    gc.collect()
    return checks


def main() -> None:
    t0 = time.time()
    ctx = build_final_context(VLT_HI, "full")
    pctx = build_policy_ctx(ctx, VLT_HI)
    f47 = build_l47_features(ctx, pctx, VLT_HI, build_m2=True)
    specs = build_l47_specs()

    base_out = apply_pol_fix_scheme(ctx, pctx, SP_CHAMP, PF7B_CFG)
    qd_base = build_l45_queue(ctx["b"], base_out[0], base_out[1], base_out[2], SP_CHAMP, ctx["rmaps"], VLT_HI, hd_arr=base_out[4], br_arr=base_out[3])

    r_b0 = run_l47_sim(ctx, pctx, f47, qd_base, specs["BASE_L461"], IS_LO, VLT_HI, 30.0, 95.0)
    m_b0 = {str(r.entry_date): r for r in r_b0["trades"].itertuples(index=False)}

    rows: list[dict[str, Any]] = []
    diffs_all: dict[str, list[dict[str, Any]]] = {}
    q_cache_nom: dict[str, dict[int, list[dict[str, Any]]]] = {}

    print(f"\n=== [L4.7 Wave 1: {len(specs)} Variants on L4.6.1 (PF7b)] ===")
    for vid, vcfg in specs.items():
        if _needs_new_queue(vcfg):
            sc, tier, tk, br, hd = apply_l47_scheme(ctx, pctx, f47, SP_CHAMP, PF7B_CFG, vcfg, base_out=base_out)
            qd = build_l45_queue(ctx["b"], sc, tier, tk, SP_CHAMP, ctx["rmaps"], VLT_HI, hd_arr=hd, br_arr=br)
        else:
            qd = qd_base
        q_cache_nom[vid] = qd

        r30 = run_l47_sim(ctx, pctx, f47, qd, vcfg, IS_LO, VLT_HI, 30.0, 95.0)
        r120 = run_l47_sim(ctx, pctx, f47, qd, vcfg, IS_LO, VLT_HI, 120.0, 95.0)
        mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
        m120_v = slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        tr = r30["trades"]
        if vid != "BASE_L461":
            mx = {str(r.entry_date): r for r in tr.itertuples(index=False)}
            d_list = []
            for ed in sorted(set(m_b0) | set(mx)):
                r0, rx = m_b0.get(ed), mx.get(ed)
                if r0 and rx and str(r0.code).zfill(6) == str(rx.code).zfill(6) and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6 and str(r0.exit_date) == str(rx.exit_date):
                    continue
                d_list.append({
                    "entry_date": ed,
                    "base": f"{str(r0.code).zfill(6)} {r0.name}({r0.strat}) {float(r0.ret_pct):+.2f}%[{r0.exit_date}]" if r0 else "NONE",
                    "new": f"{str(rx.code).zfill(6)} {rx.name}({rx.strat}) {float(rx.ret_pct):+.2f}%[{rx.exit_date}]" if rx else "CASH",
                })
            diffs_all[vid] = d_list

        rows.append({
            "variant_id": vid, "grp": vcfg["grp"], "label": vcfg["label"],
            "full_30_mult": mf["mult"], "full_120_mult": m120_f["mult"],
            "full_ex3": mf["ex3_mult"], "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_120_mult": m120_v["mult"], "vlt_ex3": mvl["ex3_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "full_n": mf["n"], "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "vlt_n": mvl["n"], "vlt_wr_pct": mvl["wr_pct"],
            "n_exec_diffs": len(diffs_all.get(vid, [])),
        })
        print(
            f"  {vid:26s} | FULL={mf['mult']:6.2f}x 120b={m120_f['mult']:6.2f}x Ex3={mf['ex3_mult']:6.2f}x"
            f" MDD={mf['mdd_pct']:5.1f}% Cal={mf['calmar']:4.2f} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x"
            f" VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+5.1f}%) | n={mf['n']:2d} wr={mf['wr_pct']:4.1f}% pr={mf['pnl_ratio']:4.2f} diff={len(diffs_all.get(vid, [])):2d}"
        )

    # Assert exact L4.6.1 baseline parity
    b_row = rows[0]
    assert abs(b_row["full_30_mult"] - 719.2913) < 0.05 and abs(b_row["vlt_30_mult"] - 6.0587) < 0.01, f"Baseline mismatch: {b_row}"

    # Paired CRN MC50
    worlds = build_crn_worlds(ctx, n_mc=50)
    mc_store: dict[str, dict[str, list[float]]] = {vid: {"full": [], "vlt": [], "mdd": []} for vid in specs}
    pf_keys = ("t4_th", "sw_th", "pen_val", "pm_bon1", "pm_bon3", "fc_th", "bench_th", "up_th", "ew_th")
    t_mc = time.time()
    print(f"\n=== [Paired CRN MC50 (10% day drop + +-10% params/thresholds + random cost 25..45bps)] ===")
    for it, w_item in enumerate(worlds):
        world, scm_bd, brm_b, rcm_b, trm_b, hdm_b, thm, rt_mc, pf_mults, l47_mults = (
            w_item["world"], w_item["scm_bd"], w_item["brm_b"], w_item["rcm_b"],
            w_item["trm_b"], w_item["hdm_b"], w_item["thm"], w_item["rt_bps"],
            w_item["pf_mults"], w_item["l47_mults"],
        )
        sp_m, _ = perturb_final_spec(SP_CHAMP, world)
        pf_m = dict(PF7B_CFG)
        for k in pf_keys:
            if k in pf_m:
                pf_m[k] = float(pf_m[k]) * pf_mults[k]

        base_m = apply_pol_fix_scheme(ctx, pctx, sp_m, pf_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
        qd_bm = build_l45_queue(ctx["b"], base_m[0], base_m[1], base_m[2], sp_m, ctx["rmaps"], VLT_HI, thr=thm, hd_arr=base_m[4], br_arr=base_m[3], rc_arr=rcm_b)
        g_hi = 4.5 * world["g_sc"]

        # Cache M3b strict queue in this MC world so M3c reuses it
        qd_m3b_cache: dict[int, list[dict[str, Any]]] | None = None
        for vid, vcfg in specs.items():
            vm = perturb_l47_cfg(vcfg, l47_mults)
            if vid.startswith("M3c_") and qd_m3b_cache is not None:
                qm = qd_m3b_cache
            elif _needs_new_queue(vm):
                scm, tier_m, tk_m, brm_m, hdm_m = apply_l47_scheme(
                    ctx, pctx, f47, sp_m, pf_m, vm, scm_bd, brm_b, rcm_b, trm_b, hdm_b,
                    base_out=(None if str(vm.get("m2_mode", "none")) != "none" else base_m), thr_cur=thm,
                )
                qm = build_l45_queue(ctx["b"], scm, tier_m, tk_m, sp_m, ctx["rmaps"], VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
                if vid == "M3b_Cons_StrictBan":
                    qd_m3b_cache = qm
            else:
                qm = qd_bm
            rm = run_l47_sim(ctx, pctx, f47, qm, vm, IS_LO, VLT_HI, rt_mc, thm, True, -2.0, g_hi)
            mf_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv_m = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[vid]["full"].append(mf_m["mult"])
            mc_store[vid]["vlt"].append(mv_m["mult"])
            mc_store[vid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  MC50 progress: {it+1}/50 ({time.time()-t_mc:.1f}s)")

    b_af, b_av = np.array(mc_store["BASE_L461"]["full"]), np.array(mc_store["BASE_L461"]["vlt"])
    for row in rows:
        vid = row["variant_id"]
        af, av, am = np.array(mc_store[vid]["full"]), np.array(mc_store[vid]["vlt"]), np.array(mc_store[vid]["mdd"])
        row["mc50_full_med"] = round(float(np.median(af)), 2)
        row["mc50_vlt_med"] = round(float(np.median(av)), 2)
        row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
        row["mc50_beat_l461_pct"] = round(float((af > b_af).mean() * 100.0), 1)
        row["mc50_vlt_beat_l461_pct"] = round(float((av > b_av).mean() * 100.0), 1)

    trunc = verify_truncation_20241231(ctx, pctx, f47, specs)
    for row in rows:
        tinfo = trunc[row["variant_id"]]
        row["trunc_exact"] = tinfo["exact_match"]
        row["trunc_max_diff"] = tinfo["max_ret_diff"]

    all_trunc_ok = all(v["exact_match"] for v in trunc.values())
    max_trunc_diff = max(v["max_ret_diff"] for v in trunc.values())
    print(f"\n=== [2024-12-31 Truncation Proof] all_exact={all_trunc_ok} max_ret_diff={max_trunc_diff} ===")
    assert all_trunc_ok and max_trunc_diff == 0.0, f"Truncation failed: { {k:v for k,v in trunc.items() if not v['exact_match']} }"

    ast_chk = check_ast_guardrails()
    print(f"=== [AST Guardrails] {ast_chk} ===")
    assert ast_chk["yfinance_imports"] == 0 and ast_chk["fwd_hits"] == 0 and ast_chk["qoq_hits"] == 0 and ast_chk["sqlite_ro_ok"]

    pd.DataFrame(rows).to_csv(OUT_DIR / "variants.csv", index=False)
    summary = {
        "meta": {"baseline": "L4.6.1 (T10_Lean4_Spread_PF7b)", "cutoff": VLT_HI, "runtime_sec": round(time.time() - t0, 1), "rss_mb": rss_mb()},
        "m2_meta": {k: str(v) for k, v in f47["m2_meta"].items()},
        "ast_guardrails": ast_chk,
        "truncation_20241231": {"all_exact": all_trunc_ok, "max_ret_diff": max_trunc_diff, "details": trunc},
        "variants": rows,
        "exec_diffs": diffs_all,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
