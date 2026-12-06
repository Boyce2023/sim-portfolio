#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_ablation_and_trunc_w5.py — 2024-12-31 physical truncation parity, +-25% smoothness & LOO ablation."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W5 = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W5))

from l46_w5_common import (  # noqa: E402
    E0_EXIT, IS_HI, IS_LO, L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    build_wave1_features, build_wave2_features, build_wave3_features, build_wave4b_features,
    eval_paired_diff_l43, rss_mb, run_l43_sim, slice_d15_metrics,
)
from l46_w5_features import build_wave5_features  # noqa: E402
from l46_w5_schemes import apply_w5_scheme  # noqa: E402


def verify_w5_trunc_parity(specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL 19 frozen Wave 5 schemes."""
    b_tr = build_l45_bundle("2024-12-31", "trunc")
    w1_tr = build_wave1_features(b_tr, "2024-12-31")
    w2_tr = build_wave2_features(b_tr, "2024-12-31", include_w1=False)
    w2_tr["w1"] = w1_tr
    w3_tr = build_wave3_features(b_tr, "2024-12-31")
    w4b_tr = build_wave4b_features(b_tr, w2_tr, w3_tr, "2024-12-31")
    w5_tr = build_wave5_features(b_tr, w2_tr, w3_tr, w4b_tr, "2024-12-31")
    rmaps_tr = build_row_maps(b_tr, (b_tr["sc0"] >= 75.0) | (w5_tr["sc_nt"] >= 75.0))

    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_w5_scheme(b_tr, w2_tr, w5_tr, sp)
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
    group: str, tag: str, b: dict[str, Any], w2: dict[str, Any], w5: dict[str, Any], rmaps: dict[str, Any],
    sp: dict[str, Any], sc_ref: np.ndarray, qd_ref: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sc, tier, tk, br, hd = apply_w5_scheme(b, w2, w5, sp)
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
    frozen = json.loads((L46_CACHE / "w5_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    full_trades = {eid: pd.read_csv(L46_CACHE / f"trades_{eid}.csv", dtype={"code": str}) for eid in specs}

    print("=== [1. 2024-12-31 Physical Truncation Parity Across All 19 Wave 5 Schemes] ===")
    tp = verify_w5_trunc_parity(specs, full_trades)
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
    w5 = build_wave5_features(b, w2, w3, w4b, VLT_HI)
    rmaps = build_row_maps(b, (b["sc0"] >= 75.0) | (w5["sc_nt"] >= 75.0))

    sp_ref = specs["W4B1_ActPM_W12"]
    sc_ref, tr_ref, tk_ref, br_ref, hd_ref = apply_w5_scheme(b, w2, w5, sp_ref)
    qd_ref = build_l45_queue(b, sc_ref, tr_ref, tk_ref, sp_ref, rmaps, VLT_HI, hd_arr=hd_ref, br_arr=br_ref)

    rows_ab: list[dict[str, Any]] = []
    print("\n=== [2. Parameter Smoothness (+-25% Neighborhood on W5_5ABC_W4B1)] ===")
    base_cfg = specs["W5_5ABC_W4B1"]["cfg"]
    sens_defs = [
        ("SENS_5A_Act_0.488", {"w5a_act_th": 0.488}),
        ("SENS_5A_Act_0.650_NOM", {"w5a_act_th": 0.650}),
        ("SENS_5A_Act_0.812", {"w5a_act_th": 0.812}),
        ("SENS_5A_PenR_2.25", {"w5a_pen_r": 2.25}),
        ("SENS_5A_PenR_3.00_NOM", {"w5a_pen_r": 3.00}),
        ("SENS_5A_PenR_3.75", {"w5a_pen_r": 3.75}),
        ("SENS_5B_DD20_-0.09", {"w5b_dd20_th": -0.09}),
        ("SENS_5B_DD20_-0.12_NOM", {"w5b_dd20_th": -0.12}),
        ("SENS_5B_DD20_-0.15", {"w5b_dd20_th": -0.15}),
        ("SENS_5B_Abps_9.0", {"w5b_abps_th": 9.0}),
        ("SENS_5B_Abps_12.0_NOM", {"w5b_abps_th": 12.0}),
        ("SENS_5B_Abps_15.0", {"w5b_abps_th": 15.0}),
        ("SENS_5C_Sw_0.09", {"w5c_sw_th": 0.09}),
        ("SENS_5C_Sw_0.12_NOM", {"w5c_sw_th": 0.12}),
        ("SENS_5C_Sw_0.15", {"w5c_sw_th": 0.15}),
    ]
    for nm, ov in sens_defs:
        sp = {"label": nm, "use_w1c3": True, "cfg": {**base_cfg, **ov}, "exit": E0_EXIT}
        r = _eval_row("SENS_25PCT", nm, b, w2, w5, rmaps, sp, sc_ref, qd_ref)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | vs4B1_VLT={r['t1_vlt_pp']:+5.2f}pp")

    print("\n=== [3. Leave-One-Out Ablation on W5_5ABC_W4B1 & W5_5ABC_W12] ===")
    loo_defs = [
        ("LOO_W5_5ABC_W4B1_INTACT", specs["W5_5ABC_W4B1"]),
        ("LOO_drop_5A", {"label": "drop 5A", "use_w1c3": True, "cfg": {**base_cfg, "w5a_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_drop_5B", {"label": "drop 5B", "use_w1c3": True, "cfg": {**base_cfg, "w5b_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_drop_5C", {"label": "drop 5C", "use_w1c3": True, "cfg": {**base_cfg, "w5c_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_W4B1_ActPM_W12", specs["W4B1_ActPM_W12"]),
        ("LOO_W5_5ABC_W12_INTACT", specs["W5_5ABC_W12"]),
        ("LOO_W12_Base", specs["W12_Base"]),
        ("LOO_BASE_L45", specs["BASE_L45"]),
    ]
    for nm, sp in loo_defs:
        r = _eval_row("LOO_ABLATION", nm, b, w2, w5, rmaps, sp, sc_ref, qd_ref)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | vs4B1_IS={r['t1_is_pp']:+5.2f} VAL={r['t1_val_pp']:+5.2f} VLT={r['t1_vlt_pp']:+5.2f}")

    pd.DataFrame(rows_ab).to_csv(L46_W5 / "ablation.csv", index=False)
    (L46_CACHE / "w5_ablation_results.json").write_text(json.dumps({
        "trunc_parity": tp, "rows": rows_ab, "runtime_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2B DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
