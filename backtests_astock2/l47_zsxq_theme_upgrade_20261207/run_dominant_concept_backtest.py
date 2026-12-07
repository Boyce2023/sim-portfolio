#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_dominant_concept_backtest.py — Paired L4.7 backtest for B1..B7 dominant-concept hypotheses."""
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

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    print("[1/4] Building V1_SPLIT_3PURE baseline contexts...")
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
    base_tr_v1_ctx, base_tr_v1_pctx, base_tr_v1_zf = ulib.rebuild_ctx_for_us_variant(
        raw_tr_ctx, raw_tr_pctx, raw_tr_zf, w8_tr_aux, trunc_cut, ulib.V1_CHAINS, ulib.map_v1,
    )
    del raw_tr_ctx, raw_tr_pctx, raw_tr_zf

    specs = [
        ("BASE_L47_10US", None),
        ("B1_TOP1_REPLACE_RAW", {"use_family": False, "mode": "top1_ge50", "weighted": False, "min_share": 0.50, "use_us_remap": False, "lead_weighted": False}),
        ("B2_TOP1_REPLACE_FAM", {"use_family": True, "mode": "top1_ge50", "weighted": False, "min_share": 0.50, "use_us_remap": False, "lead_weighted": False}),
        ("B3_TOP1_REPLACE_ANYSHARE_FAM", {"use_family": True, "mode": "top1_any", "weighted": False, "min_share": 0.0, "use_us_remap": False, "lead_weighted": False}),
        ("B4_TOP3_WEIGHTED_FAM", {"use_family": True, "mode": "top3_cap", "weighted": True, "min_share": 0.10, "use_us_remap": False, "lead_weighted": False}),
        ("B5_TOP3_UNWEIGHTED_FAM", {"use_family": True, "mode": "top3_cap", "weighted": False, "min_share": 0.10, "use_us_remap": False, "lead_weighted": False}),
        ("B6_TOP1_ONLY_CROSS_MISMATCH", {"use_family": True, "mode": "top1_cross", "weighted": False, "min_share": 0.50, "use_us_remap": False, "lead_weighted": False}),
        ("B8_LEAD_WEIGHTED_TOP1_FAM", {"use_family": True, "mode": "top1_ge50", "weighted": False, "min_share": 0.50, "use_us_remap": False, "lead_weighted": True}),
        ("B8B_LEAD_WT_TOP1_ANY_FAM", {"use_family": True, "mode": "top1_any", "weighted": False, "min_share": 0.0, "use_us_remap": False, "lead_weighted": True}),
    ]

    results: dict[str, Any] = {}
    all_diffs_5y: list[dict[str, Any]] = []
    all_diffs_win: list[dict[str, Any]] = []
    base_tr_5y = base_tr_win = None

    print("[2/4] Running BASE + B1..B6 + B8...")
    for vid, cfg in specs:
        if cfg is None:
            cf, pf, zf = base_v1_ctx, base_v1_pctx, base_v1_zf
            rt = rzt.eval_variant(base_tr_v1_ctx, base_tr_v1_pctx, base_tr_v1_zf, sw1_map, trunc_cut, True)
        else:
            cf, pf, zf = dlib.rebuild_ctx_dominant_variant(
                base_v1_ctx, base_v1_pctx, base_v1_zf, w8_full_aux, caches, full_cut, **cfg,
            )
            rt = None

        rf = rzt.eval_variant(cf, pf, zf, sw1_map, full_cut, False)
        if vid == "BASE_L47_10US":
            base_tr_5y = rf["trades"]
            base_tr_win = rf["trades_win"]
            assert rf["metrics"]["5Y_30bps"] == 868.52
            assert rf["metrics"]["OOS_30bps"] == 7.14

        d5 = rzt.diff_trades(vid, base_tr_5y, rf["trades"]) if cfg is not None else []
        dw = rzt.diff_trades(vid, base_tr_win, rf["trades_win"]) if cfg is not None else []
        pre_diffs = [x for x in d5 if x["entry_date"] < rzt.ZSXQ_LO]
        assert len(pre_diffs) == 0, f"PIT VIOLATION on {vid}!"

        if rt is not None:
            t_f24, t_t24 = rf["trades_2024"], rt["trades"]
            trunc_ok = (len(t_f24) == len(t_t24)) and all(
                a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
                for a, b in zip(t_f24.itertuples(index=False), t_t24.itertuples(index=False))
            )
        else:
            trunc_ok = True

        all_diffs_5y.extend(d5)
        all_diffs_win.extend(dw)
        rf["metrics"]["pre_zsxq_diffs"] = len(pre_diffs)
        rf["metrics"]["n_diff_5y"] = len(d5)
        rf["metrics"]["n_diff_win"] = len(dw)
        rf["metrics"]["trunc_ok"] = bool(trunc_ok)
        results[vid] = {"metrics": rf["metrics"], "cfg": cfg, "diffs_5y": d5, "diffs_win": dw}
        m = rf["metrics"]
        print(
            f"  {vid:28s} | 5Y={m['5Y_30bps']}x (120={m['5Y_120bps']}x) OOS={m['OOS_30bps']}x"
            f" | WIN={m['WIN_30bps']}x (MDD={m['WIN_MDD_pct']}%, WR={m['WIN_WR_pct']}%, n={m['WIN_n']})"
            f" | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% | diffs={len(dw)}"
        )

    # Pick best of B1..B6+B8 by (WIN_30bps, 5Y_30bps, -abs(MDD_pct)) and run B7_TOP1_FAM_PLUS_US + trunc proof
    b_cands = [k for k in results if k in ("B1_TOP1_REPLACE_RAW", "B2_TOP1_REPLACE_FAM", "B3_TOP1_REPLACE_ANYSHARE_FAM", "B4_TOP3_WEIGHTED_FAM", "B5_TOP3_UNWEIGHTED_FAM", "B6_TOP1_ONLY_CROSS_MISMATCH")]
    best_id = max(b_cands, key=lambda k: (results[k]["metrics"]["WIN_30bps"], results[k]["metrics"]["5Y_30bps"], -abs(results[k]["metrics"]["MDD_pct"])))
    best_cfg = dict(results[best_id]["cfg"])
    best_cfg["use_us_remap"] = True
    print(f"[3/4] Running B7_TOP1_FAM_PLUS_US (base={best_id} + Top-1 US remap) + 2024-12-31 trunc...")
    cf7, pf7, zf7 = dlib.rebuild_ctx_dominant_variant(
        base_v1_ctx, base_v1_pctx, base_v1_zf, w8_full_aux, caches, full_cut, **best_cfg,
    )
    rf7 = rzt.eval_variant(cf7, pf7, zf7, sw1_map, full_cut, False)
    ct7, pt7, zt7 = dlib.rebuild_ctx_dominant_variant(
        base_tr_v1_ctx, base_tr_v1_pctx, base_tr_v1_zf, w8_tr_aux, caches, trunc_cut, **best_cfg,
    )
    rt7 = rzt.eval_variant(ct7, pt7, zt7, sw1_map, trunc_cut, True)
    t_f24, t_t24 = rf7["trades_2024"], rt7["trades"]
    trunc7_ok = (len(t_f24) == len(t_t24)) and all(
        a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
        for a, b in zip(t_f24.itertuples(index=False), t_t24.itertuples(index=False))
    )
    d5_7 = rzt.diff_trades("B7_TOP1_FAM_PLUS_US", base_tr_5y, rf7["trades"])
    dw_7 = rzt.diff_trades("B7_TOP1_FAM_PLUS_US", base_tr_win, rf7["trades_win"])
    pre_7 = [x for x in d5_7 if x["entry_date"] < rzt.ZSXQ_LO]
    assert len(pre_7) == 0, "PIT VIOLATION on B7!"
    all_diffs_5y.extend(d5_7)
    all_diffs_win.extend(dw_7)
    rf7["metrics"]["pre_zsxq_diffs"] = 0
    rf7["metrics"]["n_diff_5y"] = len(d5_7)
    rf7["metrics"]["n_diff_win"] = len(dw_7)
    rf7["metrics"]["trunc_ok"] = bool(trunc7_ok)
    rf7["metrics"]["b7_source_variant"] = best_id
    results["B7_TOP1_FAM_PLUS_US"] = {"metrics": rf7["metrics"], "cfg": best_cfg, "diffs_5y": d5_7, "diffs_win": dw_7}
    m7 = rf7["metrics"]
    print(
        f"  {'B7_TOP1_FAM_PLUS_US':28s} | 5Y={m7['5Y_30bps']}x (120={m7['5Y_120bps']}x) OOS={m7['OOS_30bps']}x"
        f" | WIN={m7['WIN_30bps']}x (MDD={m7['WIN_MDD_pct']}%, WR={m7['WIN_WR_pct']}%, n={m7['WIN_n']})"
        f" | MDD={m7['MDD_pct']}% Cal={m7['Calmar']} WR={m7['WR_pct']}% | diffs={len(dw_7)} trunc={trunc7_ok}"
    )

    print("[4/4] Writing buwen_dominant_concept_results.csv, trade_diff_dominant_concept.csv, summary_dominant_concept.json...")
    pd.DataFrame([{"id": k, **v["metrics"]} for k, v in results.items()]).to_csv(THIS_DIR / "buwen_dominant_concept_results.csv", index=False)
    pd.DataFrame(all_diffs_win).to_csv(THIS_DIR / "trade_diff_dominant_concept.csv", index=False)
    (THIS_DIR / "summary_dominant_concept.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
