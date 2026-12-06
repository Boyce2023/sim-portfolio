#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_ablation_and_trunc.py — 2024-12-31 physical truncation parity, +-25% sensitivity & LOO ablation."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W3 = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W3))

from l46_w3_common import (  # noqa: E402
    E0_EXIT, IS_HI, IS_LO, L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    build_wave1_features, eval_paired_diff_l43, rss_mb, run_l43_sim, slice_d15_metrics,
)
from l46_w3_features import build_wave3_features  # noqa: E402
from l46_w3_schemes import apply_w3_scheme  # noqa: E402


def verify_w3_trunc_parity(specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL 14 Wave 3 schemes."""
    b_tr = build_l45_bundle("2024-12-31", "trunc")
    w1_tr = build_wave1_features(b_tr, "2024-12-31")
    w3_tr = build_wave3_features(b_tr, "2024-12-31")
    rmaps_tr = build_row_maps(b_tr, b_tr["sc0"] >= 90.0)
    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc, tier, tk = apply_w3_scheme(b_tr, w1_tr, w3_tr, sp)
        qd = build_l45_queue(b_tr, sc, tier, tk, sp, rmaps_tr, "2024-12-31")
        rt = run_l43_sim(
            b_tr["px"], qd, b_tr["ma5"], b_tr["ctx43"], b_tr["max_sc"],
            IS_LO, "2024-12-31", 30.0, 95.0, sp["exit"], True, -2.0, 4.5,
        )
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades[eid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_t) == len(tr_f)
        max_d, same_tk, same_dt = 0.0, False, False
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        out[eid] = {"n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)), "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6), "max_ret_diff": round(max_d, 8)}
    return out


def _eval_row(
    group: str, tag: str, b: dict[str, Any], w1: dict[str, Any], w3: dict[str, Any], rmaps: dict[str, Any],
    sp: dict[str, Any], sc_base: np.ndarray, qd_base: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sc, tier, tk = apply_w3_scheme(b, w1, w3, sp)
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI)
    r = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
    assert r["n_code6_ties"] == 0, f"{tag} code6 ties"
    mf = slice_d15_metrics(r, IS_LO, VLT_HI, True)
    mi = slice_d15_metrics(r, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r, VAL_LO, VAL_HI, True)
    mvl = slice_d15_metrics(r, VLT_LO, VLT_HI, True)
    pi = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
    pdt = eval_paired_diff_l43(
        px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
        pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, E0_EXIT, sp["exit"], include_vault=True,
    )
    return {
        "group": group, "tag": tag, "full": mf["mult"], "ex3": mf["ex3_mult"],
        "mdd": mf["mdd_pct"], "calmar": mf["calmar"], "is": mi["mult"], "val": mv["mult"],
        "vlt": mvl["mult"], "vlt_ex3": mvl["ex3_mult"],
        "t1_is_pp": pdt["is"]["d_mean_pp"], "t1_val_pp": pdt["val_ex924"]["d_mean_pp"],
        "t1_vlt_pp": pdt["vault"]["d_mean_pp"], "t1_vlt_wr": pdt["vault"]["chg_wr_pct"],
    }


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L46_CACHE / "w3_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    full_trades = {eid: pd.read_csv(L46_CACHE / f"trades_{eid}.csv", dtype={"code": str}) for eid in specs}

    print("=== [1. 2024-12-31 Physical Truncation Parity Across All 14 Wave 3 Schemes] ===")
    tp = verify_w3_trunc_parity(specs, full_trades)
    all_ex = all(v["exact_match"] for v in tp.values())
    max_df = max(v["max_ret_diff"] for v in tp.values())
    print(f"  all_exact={all_ex} | max_ret_diff={max_df}")
    for eid, tv in tp.items():
        print(f"    {eid:18s}: n_tr={tv['n_trunc']:2d} n_full={tv['n_full']:2d} match={tv['exact_match']} diff={tv['max_ret_diff']}")
    assert all_ex and max_df == 0.0, f"Trunc parity failed: {tp}"
    gc.collect()

    b = build_l45_bundle(VLT_HI, "full")
    w1 = build_wave1_features(b, VLT_HI)
    w3 = build_wave3_features(b, VLT_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base = apply_w3_scheme(b, w1, w3, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI)

    rows_ab: list[dict[str, Any]] = []
    print("\n=== [2. Parameter Smoothness (+-25% Neighborhood)] ===")
    sens_defs = [
        ("SENS_S3_w_yz_2.25", "SM_S3_Youzi", {"w_yz": 2.25}),
        ("SENS_S3_w_yz_3.00_NOM", "SM_S3_Youzi", {"w_yz": 3.00}),
        ("SENS_S3_w_yz_3.75", "SM_S3_Youzi", {"w_yz": 3.75}),
        ("SENS_S2_w_bear_2.25", "SM_S2_Bear", {"w_bear": 2.25}),
        ("SENS_S2_w_bear_3.00_NOM", "SM_S2_Bear", {"w_bear": 3.00}),
        ("SENS_S2_w_bear_3.75", "SM_S2_Bear", {"w_bear": 3.75}),
        ("SENS_D3_w_d3_1.50", "SM_D3_US", {"w_d3": 1.50}),
        ("SENS_D3_w_d3_2.00_NOM", "SM_D3_US", {"w_d3": 2.00}),
        ("SENS_D3_w_d3_2.50", "SM_D3_US", {"w_d3": 2.50}),
        ("SENS_Knife_wk_6.0", "SM_Knife_C3", {"w_knife": 6.0}),
        ("SENS_Knife_wk_8.0_NOM", "SM_Knife_C3", {"w_knife": 8.0}),
        ("SENS_Knife_wk_10.0", "SM_Knife_C3", {"w_knife": 10.0}),
    ]
    for nm, bid, ov in sens_defs:
        sp = {"label": nm, "cfg": {**specs[bid]["cfg"], **ov}, "exit": E0_EXIT}
        r = _eval_row("SENS_25PCT", nm, b, w1, w3, rmaps, sp, sc_base, qd_base)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | T1_VLT={r['t1_vlt_pp']:+5.2f}pp")

    print("\n=== [3. Leave-One-Out Ablation on SM_Knife_C3 & SM_Core_C3] ===")
    loo_defs = [
        ("LOO_Knife_INTACT", specs["SM_Knife_C3"]),
        ("LOO_Knife_drop_S1", {"label": "drop S1", "cfg": {**specs["SM_Knife_C3"]["cfg"], "w_bull": 0.0}, "exit": E0_EXIT}),
        ("LOO_Knife_drop_S2", {"label": "drop S2", "cfg": {**specs["SM_Knife_C3"]["cfg"], "w_bear": 0.0}, "exit": E0_EXIT}),
        ("LOO_Knife_drop_S3", {"label": "drop S3", "cfg": {**specs["SM_Knife_C3"]["cfg"], "w_yz": 0.0}, "exit": E0_EXIT}),
        ("LOO_Knife_drop_D3", {"label": "drop D3", "cfg": {**specs["SM_Knife_C3"]["cfg"], "w_d3": 0.0}, "exit": E0_EXIT}),
        ("LOO_Knife_drop_Dead", {"label": "drop Dead", "cfg": {**specs["SM_Knife_C3"]["cfg"], "w_dead": 0.0}, "exit": E0_EXIT}),
        ("LOO_Knife_drop_Knife", {"label": "drop Knife (=Core_C3)", "cfg": {**specs["SM_Knife_C3"]["cfg"], "w_knife": 0.0}, "exit": E0_EXIT}),
        ("LOO_W1_C3", specs["W1_C3"]),
        ("LOO_BASE_L45", specs["BASE_L45"]),
    ]
    for nm, sp in loo_defs:
        r = _eval_row("LOO_ABLATION", nm, b, w1, w3, rmaps, sp, sc_base, qd_base)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | T1_IS={r['t1_is_pp']:+5.2f} T1_VAL={r['t1_val_pp']:+5.2f} T1_VLT={r['t1_vlt_pp']:+5.2f}")

    pd.DataFrame(rows_ab).to_csv(L46_W3 / "ablation.csv", index=False)
    (L46_CACHE / "w3_ablation_results.json").write_text(json.dumps({
        "trunc_parity": tp, "rows": rows_ab, "runtime_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2B DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
