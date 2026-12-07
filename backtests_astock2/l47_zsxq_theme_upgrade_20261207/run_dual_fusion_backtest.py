#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_dual_fusion_backtest.py — Paired L4.7 backtest for Dual-Source (Orig + ZSXQ) Weighted Fusion F1..F6."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(THIS_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import run_zsxq_theme_backtest as rzt  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402
import dual_fusion_bt_lib as flib  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _check_trunc(rf: dict[str, Any], rt: dict[str, Any]) -> bool:
    t_f24, t_t24 = rf["trades_2024"], rt["trades"]
    return (len(t_f24) == len(t_t24)) and all(
        a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
        for a, b in zip(t_f24.itertuples(index=False), t_t24.itertuples(index=False))
    )


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    print("[1/4] Building V1_SPLIT_3PURE baseline + trunc contexts...")
    raw_full_ctx = c2.build_final_context(full_cut, "full")
    raw_full_pctx = p2c.build_policy_ctx(raw_full_ctx, full_cut)
    raw_full_zf = s2.attach_zsxq_to_l461(raw_full_ctx, full_cut)
    w8_full_aux = ulib.load_w8_aux_for_pool(raw_full_ctx["b"]["df"], full_cut, "full")
    base_v1_ctx, base_v1_pctx, base_v1_zf = ulib.rebuild_ctx_for_us_variant(
        raw_full_ctx, raw_full_pctx, raw_full_zf, w8_full_aux, full_cut, ulib.V1_CHAINS, ulib.map_v1,
    )
    del raw_full_ctx, raw_full_pctx, raw_full_zf

    caches = rzt.build_static_caches(base_v1_ctx, full_cut)
    caches["fam"] = dlib.build_family_t2_mats(caches["tctx"], caches["sub_raw"], full_cut)
    caches["clean_existing"] = dlib.build_has_clean_existing_matrix(
        base_v1_ctx["b"]["px"]["dates"], base_v1_ctx["b"]["px"]["codes"], caches["tctx"]["sub_mask"], full_cut,
    )

    raw_tr_ctx = c2.build_final_context(trunc_cut, "trunc")
    raw_tr_pctx = p2c.build_policy_ctx(raw_tr_ctx, trunc_cut)
    raw_tr_zf = s2.attach_zsxq_to_l461(raw_tr_ctx, trunc_cut)
    w8_tr_aux = ulib.load_w8_aux_for_pool(raw_tr_ctx["b"]["df"], trunc_cut, "trunc")
    base_tr_ctx, base_tr_pctx, base_tr_zf = ulib.rebuild_ctx_for_us_variant(
        raw_tr_ctx, raw_tr_pctx, raw_tr_zf, w8_tr_aux, trunc_cut, ulib.V1_CHAINS, ulib.map_v1,
    )
    del raw_tr_ctx, raw_tr_pctx, raw_tr_zf
    caches_tr = rzt.build_static_caches(base_tr_ctx, trunc_cut)
    caches_tr["fam"] = dlib.build_family_t2_mats(caches_tr["tctx"], caches_tr["sub_raw"], trunc_cut)
    caches_tr["clean_existing"] = dlib.build_has_clean_existing_matrix(
        base_tr_ctx["b"]["px"]["dates"], base_tr_ctx["b"]["px"]["codes"], caches_tr["tctx"]["sub_mask"], trunc_cut,
    )

    print("[2/4] Precomputing shared ZSXQ plans/feature bundles...")
    px_f = base_v1_ctx["b"]["px"]
    cal_f, codes_f = px_f["dates"], px_f["codes"]
    plan_top1_50 = flib.compute_zsxq_plan_with_lead(cal_f, codes_f, full_cut, "top1_ge50", 0.50, 0.0, None)
    plan_top3 = flib.compute_zsxq_plan_with_lead(cal_f, codes_f, full_cut, "top3_cap", 0.10, 0.0, None)
    plan_b6_50 = flib.compute_zsxq_plan_with_lead(cal_f, codes_f, full_cut, "top1_cross", 0.50, 0.0, caches["clean_existing"])
    plan_b6_60 = flib.compute_zsxq_plan_with_lead(cal_f, codes_f, full_cut, "top1_cross", 0.60, 0.0, caches["clean_existing"])
    plan_b6_65_l20 = flib.compute_zsxq_plan_with_lead(cal_f, codes_f, full_cut, "top1_cross", 0.65, 0.20, caches["clean_existing"])

    bundles = {
        "top1_50": flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches, plan_top1_50),
        "top3": flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches, plan_top3),
        "b6_50": flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches, plan_b6_50),
        "b6_60": flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches, plan_b6_60),
        "b6_65_l20": flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches, plan_b6_65_l20),
    }

    specs = [
        ("BASE_L47_10US", None),
        ("B6_REF_CROSS_50", {"bun": "b6_50", "w_zsxq_mode": 1.0, "brk_mode": "dom", "use_us_remap": False}),
        ("F1A_BLEND_50_50_BRK_ORIG", {"bun": "top1_50", "w_zsxq_mode": 0.50, "brk_mode": "orig", "use_us_remap": False}),
        ("F1B_BLEND_50_50_BRK_DOM", {"bun": "top1_50", "w_zsxq_mode": 0.50, "brk_mode": "dom", "use_us_remap": False}),
        ("F2A_BLEND_30_70_BRK_ORIG", {"bun": "top1_50", "w_zsxq_mode": 0.70, "brk_mode": "orig", "use_us_remap": False}),
        ("F2B_BLEND_30_70_BRK_DOM", {"bun": "top1_50", "w_zsxq_mode": 0.70, "brk_mode": "dom", "use_us_remap": False}),
        ("F3A_BLEND_70_30_BRK_ORIG", {"bun": "top1_50", "w_zsxq_mode": 0.30, "brk_mode": "orig", "use_us_remap": False}),
        ("F3B_BLEND_70_30_BRK_DOM", {"bun": "top1_50", "w_zsxq_mode": 0.30, "brk_mode": "dom", "use_us_remap": False}),
        ("F4A_TIERED_BRK_ORIG", {"bun": "top1_50", "w_zsxq_mode": "tiered", "brk_mode": "orig", "use_us_remap": False}),
        ("F4B_TIERED_BRK_DOM", {"bun": "top1_50", "w_zsxq_mode": "tiered", "brk_mode": "dom", "use_us_remap": False}),
        ("F5A_B6_PURITY60", {"bun": "b6_60", "w_zsxq_mode": 1.0, "brk_mode": "dom", "use_us_remap": False}),
        ("F5B_B6_PURITY65_LEAD20", {"bun": "b6_65_l20", "w_zsxq_mode": 1.0, "brk_mode": "dom", "use_us_remap": False}),
        ("F6_BLEND_TOP3_ORIG", {"bun": "top3", "w_zsxq_mode": 0.60, "brk_mode": "dom", "use_us_remap": False}),
    ]

    results: dict[str, Any] = {}
    all_diffs_win: list[dict[str, Any]] = []
    base_tr_5y = base_tr_win = None

    print("[3/4] Running BASE + B6_REF + F1..F6...")
    for vid, cfg in specs:
        if cfg is None:
            cf, pf, zf = base_v1_ctx, base_v1_pctx, base_v1_zf
            rt = rzt.eval_variant(base_tr_ctx, base_tr_pctx, base_tr_zf, sw1_map, trunc_cut, True)
        else:
            cf, pf, zf = flib.build_dual_fusion_ctx(
                base_v1_ctx, base_v1_pctx, base_v1_zf, w8_full_aux, caches, bundles[cfg["bun"]],
                cfg["w_zsxq_mode"], cfg["brk_mode"], cfg["use_us_remap"],
            )
            rt = None

        rf = rzt.eval_variant(cf, pf, zf, sw1_map, full_cut, False)
        if vid == "BASE_L47_10US":
            base_tr_5y, base_tr_win = rf["trades"], rf["trades_win"]
            assert rf["metrics"]["5Y_30bps"] == 868.52
            assert rf["metrics"]["OOS_30bps"] == 7.14

        d5 = rzt.diff_trades(vid, base_tr_5y, rf["trades"]) if cfg is not None else []
        dw = rzt.diff_trades(vid, base_tr_win, rf["trades_win"]) if cfg is not None else []
        pre_diffs = [x for x in d5 if x["entry_date"] < rzt.ZSXQ_LO]
        assert len(pre_diffs) == 0, f"PIT VIOLATION on {vid}!"
        trunc_ok = _check_trunc(rf, rt) if rt is not None else True

        all_diffs_win.extend(dw)
        rf["metrics"]["pre_zsxq_diffs"] = 0
        rf["metrics"]["n_diff_5y"] = len(d5)
        rf["metrics"]["n_diff_win"] = len(dw)
        rf["metrics"]["trunc_ok"] = bool(trunc_ok)
        results[vid] = {"metrics": rf["metrics"], "cfg": cfg, "diffs_win": dw, "rf": rf}
        m = rf["metrics"]
        print(
            f"  {vid:26s} | 5Y={m['5Y_30bps']}x (120={m['5Y_120bps']}x) OOS={m['OOS_30bps']}x"
            f" | WIN={m['WIN_30bps']}x (MDD={m['WIN_MDD_pct']}%, WR={m['WIN_WR_pct']}%, n={m['WIN_n']})"
            f" | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% | diffs={len(dw)}"
        )

    # Check top fusion winner + US remap + 2024-12-31 trunc proof
    f_cands = [k for k in results if k.startswith("F")]
    best_f = max(f_cands, key=lambda k: (results[k]["metrics"]["WIN_30bps"], results[k]["metrics"]["5Y_30bps"], results[k]["metrics"]["Calmar"]))
    bcfg = dict(results[best_f]["cfg"])
    bcfg["use_us_remap"] = True
    cf_u, pf_u, zf_u = flib.build_dual_fusion_ctx(
        base_v1_ctx, base_v1_pctx, base_v1_zf, w8_full_aux, caches, bundles[bcfg["bun"]],
        bcfg["w_zsxq_mode"], bcfg["brk_mode"], True,
    )
    rf_u = rzt.eval_variant(cf_u, pf_u, zf_u, sw1_map, full_cut, False)

    # Exact trunc proof for BOTH best_f and F_BEST_PLUS_US
    px_t = base_tr_ctx["b"]["px"]
    cal_t, codes_t = px_t["dates"], px_t["codes"]
    if bcfg["bun"] == "top1_50":
        p_tr = flib.compute_zsxq_plan_with_lead(cal_t, codes_t, trunc_cut, "top1_ge50", 0.50, 0.0, None)
    elif bcfg["bun"] == "top3":
        p_tr = flib.compute_zsxq_plan_with_lead(cal_t, codes_t, trunc_cut, "top3_cap", 0.10, 0.0, None)
    elif bcfg["bun"] == "b6_60":
        p_tr = flib.compute_zsxq_plan_with_lead(cal_t, codes_t, trunc_cut, "top1_cross", 0.60, 0.0, caches_tr["clean_existing"])
    else:
        p_tr = flib.compute_zsxq_plan_with_lead(cal_t, codes_t, trunc_cut, "top1_cross", 0.65, 0.20, caches_tr["clean_existing"])
    bun_tr = flib.precompute_zsxq_feature_bundle(base_tr_ctx, caches_tr, p_tr)

    for vid_chk, u_flag, rf_chk in [(best_f, False, results[best_f]["rf"]), ("F_BEST_PLUS_US", True, rf_u)]:
        ct, pt, zt = flib.build_dual_fusion_ctx(
            base_tr_ctx, base_tr_pctx, base_tr_zf, w8_tr_aux, caches_tr, bun_tr,
            bcfg["w_zsxq_mode"], bcfg["brk_mode"], u_flag,
        )
        rt_chk = rzt.eval_variant(ct, pt, zt, sw1_map, trunc_cut, True)
        tok = _check_trunc(rf_chk, rt_chk)
        if vid_chk == best_f:
            results[best_f]["metrics"]["trunc_ok"] = bool(tok)
        else:
            d5_u = rzt.diff_trades(vid_chk, base_tr_5y, rf_chk["trades"])
            dw_u = rzt.diff_trades(vid_chk, base_tr_win, rf_chk["trades_win"])
            assert all(x["entry_date"] >= rzt.ZSXQ_LO for x in d5_u)
            all_diffs_win.extend(dw_u)
            rf_chk["metrics"]["pre_zsxq_diffs"] = 0
            rf_chk["metrics"]["n_diff_5y"] = len(d5_u)
            rf_chk["metrics"]["n_diff_win"] = len(dw_u)
            rf_chk["metrics"]["trunc_ok"] = bool(tok)
            rf_chk["metrics"]["source_variant"] = best_f
            results[vid_chk] = {"metrics": rf_chk["metrics"], "cfg": bcfg, "diffs_win": dw_u, "rf": rf_chk}

    print(f"  Best fusion={best_f} trunc_ok={results[best_f]['metrics']['trunc_ok']} | F_BEST_PLUS_US 5Y={results['F_BEST_PLUS_US']['metrics']['5Y_30bps']}x trunc_ok={results['F_BEST_PLUS_US']['metrics']['trunc_ok']}")
    print("[4/4] Writing dual_source_fusion_results.csv, trade_diff_dual_fusion.csv, summary_dual_fusion.json...")
    out_rows = [{"id": k, **v["metrics"]} for k, v in results.items()]
    pd.DataFrame(out_rows).to_csv(THIS_DIR / "dual_source_fusion_results.csv", index=False)
    pd.DataFrame(all_diffs_win).to_csv(THIS_DIR / "trade_diff_dual_fusion.csv", index=False)
    json_res = {k: {"metrics": v["metrics"], "cfg": v["cfg"], "diffs_win": v["diffs_win"]} for k, v in results.items()}
    (THIS_DIR / "summary_dual_fusion.json").write_text(json.dumps(json_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
