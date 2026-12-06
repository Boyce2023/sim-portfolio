#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_ablation_and_trunc_w4b.py — 2024-12-31 physical truncation parity, +-25% smoothness & LOO ablation."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W4B = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W4B))

from l46_w4b_common import (  # noqa: E402
    E0_EXIT, IS_HI, IS_LO, L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    build_wave1_features, build_wave2_features, build_wave3_features,
    eval_paired_diff_l43, rss_mb, run_l43_sim, slice_d15_metrics,
)
from l46_w4b_features import build_wave4b_features  # noqa: E402
from l46_w4b_schemes import apply_w4b_scheme  # noqa: E402


def verify_w4b_trunc_parity(specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL 19 frozen Wave 4B schemes."""
    b_tr = build_l45_bundle("2024-12-31", "trunc")
    w1_tr = build_wave1_features(b_tr, "2024-12-31")
    w2_tr = build_wave2_features(b_tr, "2024-12-31", include_w1=False)
    w2_tr["w1"] = w1_tr
    w3_tr = build_wave3_features(b_tr, "2024-12-31")
    w4b_tr = build_wave4b_features(b_tr, w2_tr, w3_tr, "2024-12-31")
    rmaps_tr = build_row_maps(b_tr, b_tr["sc0"] >= 90.0)

    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_w4b_scheme(b_tr, w2_tr, w4b_tr, sp)
        qd = build_l45_queue(b_tr, sc, tier, tk, sp, rmaps_tr, "2024-12-31", hd_arr=hd, br_arr=br)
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
    group: str, tag: str, b: dict[str, Any], w2: dict[str, Any], w4b: dict[str, Any], rmaps: dict[str, Any],
    sp: dict[str, Any], sc_ref: np.ndarray, qd_ref: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sc, tier, tk, br, hd = apply_w4b_scheme(b, w2, w4b, sp)
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
    r = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
    assert r["n_code6_ties"] == 0, f"{tag} code6 ties"
    mf, mi = slice_d15_metrics(r, IS_LO, VLT_HI, True), slice_d15_metrics(r, IS_LO, IS_HI, False)
    mv, mvl = slice_d15_metrics(r, VAL_LO, VAL_HI, True), slice_d15_metrics(r, VLT_LO, VLT_HI, True)
    pi = build_paired_inputs_l45(b, sc_ref, qd_ref, sc, qd, 95.0, -2.0, 4.5)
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
    frozen = json.loads((L46_CACHE / "w4b_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    full_trades = {eid: pd.read_csv(L46_CACHE / f"trades_{eid}.csv", dtype={"code": str}) for eid in specs}

    print("=== [1. 2024-12-31 Physical Truncation Parity Across All 19 Wave 4B Schemes] ===")
    tp = verify_w4b_trunc_parity(specs, full_trades)
    all_ex = all(v["exact_match"] for v in tp.values())
    max_df = max(v["max_ret_diff"] for v in tp.values())
    print(f"  all_exact={all_ex} | max_ret_diff={max_df}")
    for eid, tv in tp.items():
        print(f"    {eid:21s}: n_tr={tv['n_trunc']:2d} n_full={tv['n_full']:2d} match={tv['exact_match']} diff={tv['max_ret_diff']}")
    assert all_ex and max_df == 0.0, f"Trunc parity failed: {tp}"
    gc.collect()

    b = build_l45_bundle(VLT_HI, "full")
    w1 = build_wave1_features(b, VLT_HI)
    w2 = build_wave2_features(b, VLT_HI, include_w1=False)
    w2["w1"] = w1
    w3 = build_wave3_features(b, VLT_HI)
    w4b = build_wave4b_features(b, w2, w3, VLT_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)

    sp_w12 = specs["W12_Base"]
    sc_w12, tr_w12, tk_w12, br_w12, hd_w12 = apply_w4b_scheme(b, w2, w4b, sp_w12)
    qd_w12 = build_l45_queue(b, sc_w12, tr_w12, tk_w12, sp_w12, rmaps, VLT_HI, hd_arr=hd_w12, br_arr=br_w12)

    rows_ab: list[dict[str, Any]] = []
    print("\n=== [2. Parameter Smoothness (+-25% Neighborhood)] ===")
    sens_defs = [
        ("SENS_CrTh_262.5", "W4B_Combo_W12", {"w4b_cr_th": 262.5}),
        ("SENS_CrTh_350_NOM", "W4B_Combo_W12", {"w4b_cr_th": 350.0}),
        ("SENS_CrTh_437.5", "W4B_Combo_W12", {"w4b_cr_th": 437.5}),
        ("SENS_CrW_2.625", "W4B_Combo_W12", {"w4b_w_cr": 2.625}),
        ("SENS_CrW_3.50_NOM", "W4B_Combo_W12", {"w4b_w_cr": 3.50}),
        ("SENS_CrW_4.375", "W4B_Combo_W12", {"w4b_w_cr": 4.375}),
        ("SENS_ActW_2.25", "W4B_Combo_W12", {"w4b_w_act": 2.25}),
        ("SENS_ActW_3.00_NOM", "W4B_Combo_W12", {"w4b_w_act": 3.00}),
        ("SENS_ActW_3.75", "W4B_Combo_W12", {"w4b_w_act": 3.75}),
        ("SENS_OvhW_4.50", "W4B_Combo_W12", {"w4b_w_ovh": 4.50}),
        ("SENS_OvhW_6.00_NOM", "W4B_Combo_W12", {"w4b_w_ovh": 6.00}),
        ("SENS_OvhW_7.50", "W4B_Combo_W12", {"w4b_w_ovh": 7.50}),
        ("SENS_RelW_2.25", "W4B_Combo_W12", {"w4b_w_rel": 2.25}),
        ("SENS_RelW_3.00_NOM", "W4B_Combo_W12", {"w4b_w_rel": 3.00}),
        ("SENS_RelW_3.75", "W4B_Combo_W12", {"w4b_w_rel": 3.75}),
    ]
    for nm, bid, ov in sens_defs:
        sp = {"label": nm, "use_w1c3": specs[bid]["use_w1c3"], "cfg": {**specs[bid]["cfg"], **ov}, "exit": E0_EXIT}
        r = _eval_row("SENS_25PCT", nm, b, w2, w4b, rmaps, sp, sc_w12, qd_w12)
        rows_ab.append(r)
        print(f"  {nm:22s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | vsW12_VLT={r['t1_vlt_pp']:+5.2f}pp")

    print("\n=== [3. Leave-One-Out Ablation on W4B_Combo_W12 & W4B_FullSynth_W123] ===")
    loo_defs = [
        ("LOO_Combo_INTACT", specs["W4B_Combo_W12"]),
        ("LOO_Combo_drop_Crowd", {"label": "drop Crowd", "use_w1c3": True, "cfg": {**specs["W4B_Combo_W12"]["cfg"], "w4b_w_cr": 0.0}, "exit": E0_EXIT}),
        ("LOO_Combo_drop_ActPM", {"label": "drop ActPM", "use_w1c3": True, "cfg": {**specs["W4B_Combo_W12"]["cfg"], "w4b_w_act": 0.0}, "exit": E0_EXIT}),
        ("LOO_Combo_drop_Ovh", {"label": "drop Ovh", "use_w1c3": True, "cfg": {**specs["W4B_Combo_W12"]["cfg"], "w4b_ovh_mode": "none", "w4b_w_ovh": 0.0}, "exit": E0_EXIT}),
        ("LOO_Combo_drop_Relay", {"label": "drop Relay", "use_w1c3": True, "cfg": {**specs["W4B_Combo_W12"]["cfg"], "w4b_w_rel": 0.0}, "exit": E0_EXIT}),
        ("LOO_FullSynth_INTACT", specs["W4B_FullSynth_W123"]),
        ("LOO_FullSynth_drop_W3", {"label": "drop W3Safe", "use_w1c3": True, "cfg": {**specs["W4B_FullSynth_W123"]["cfg"], "w3_safe": False}, "exit": E0_EXIT}),
        ("LOO_FullSynth_drop_4B", specs["W12_Base"]),
        ("LOO_BASE_L45", specs["BASE_L45"]),
    ]
    for nm, sp in loo_defs:
        r = _eval_row("LOO_ABLATION", nm, b, w2, w4b, rmaps, sp, sc_w12, qd_w12)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | vsW12_IS={r['t1_is_pp']:+5.2f} VAL={r['t1_val_pp']:+5.2f} VLT={r['t1_vlt_pp']:+5.2f}")

    pd.DataFrame(rows_ab).to_csv(L46_W4B / "ablation.csv", index=False)
    (L46_CACHE / "w4b_ablation_results.json").write_text(json.dumps({
        "trunc_parity": tp, "rows": rows_ab, "runtime_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2B DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
