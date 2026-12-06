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

L46_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_DIR))

from l46_w1_common import (  # noqa: E402
    B1_SPEC, E0_EXIT, IS_HI, IS_LO, L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    eval_paired_diff_l43, rss_mb, run_l43_sim, score_l41_scheme, slice_d15_metrics,
)
from l46_w1_features import build_wave1_features  # noqa: E402
from l46_w1_schemes import apply_w1_scheme, perturb_w1_spec  # noqa: E402


def verify_w1_trunc_parity(specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL 18 Wave 1 schemes."""
    b_tr = build_l45_bundle("2024-12-31", "trunc")
    w1_tr = build_wave1_features(b_tr, "2024-12-31")
    rmaps_tr = build_row_maps(b_tr, b_tr["sc0"] >= 90.0)
    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc, tier, tk = apply_w1_scheme(b_tr, w1_tr, sp)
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
    group: str, tag: str, b: dict[str, Any], w1: dict[str, Any], rmaps: dict[str, Any],
    sp: dict[str, Any], sc_base: np.ndarray, qd_base: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sc, tier, tk = apply_w1_scheme(b, w1, sp)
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
    frozen = json.loads((L46_CACHE / "w1_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    full_trades = {eid: pd.read_csv(L46_CACHE / f"trades_{eid}.csv", dtype={"code": str}) for eid in specs}

    print("=== [1. 2024-12-31 Physical Truncation Parity Across All 18 Wave 1 Schemes] ===")
    tp = verify_w1_trunc_parity(specs, full_trades)
    all_ex = all(v["exact_match"] for v in tp.values())
    max_df = max(v["max_ret_diff"] for v in tp.values())
    print(f"  all_exact={all_ex} | max_ret_diff={max_df}")
    for eid, tv in tp.items():
        print(f"    {eid:18s}: n_tr={tv['n_trunc']:2d} n_full={tv['n_full']:2d} match={tv['exact_match']} diff={tv['max_ret_diff']}")
    assert all_ex and max_df == 0.0, f"Trunc parity failed: {tp}"
    gc.collect()

    b = build_l45_bundle(VLT_HI, "full")
    w1 = build_wave1_features(b, VLT_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base = apply_w1_scheme(b, w1, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI)

    rows_ab: list[dict[str, Any]] = []
    print("\n=== [2. Parameter Smoothness (+-25% Neighborhood)] ===")
    sens_defs = [
        ("SENS_B2_TradW_4.5", "C3_B2_B3ex_B5s", {"b2_w_trad": 4.5}),
        ("SENS_B2_TradW_6.0_NOM", "C3_B2_B3ex_B5s", {"b2_w_trad": 6.0}),
        ("SENS_B2_TradW_7.5", "C3_B2_B3ex_B5s", {"b2_w_trad": 7.5}),
        ("SENS_B5_RtTh_1.35", "C3_B2_B3ex_B5s", {"b5_rt_th": 1.35}),
        ("SENS_B5_RtTh_1.80_NOM", "C3_B2_B3ex_B5s", {"b5_rt_th": 1.80}),
        ("SENS_B5_RtTh_2.25", "C3_B2_B3ex_B5s", {"b5_rt_th": 2.25}),
        ("SENS_B5_RtTh_2.50", "C2_B2_B3ex_B5", {"b5_rt_th": 2.50}),
        ("SENS_B5_RtTh_3.00", "C2_B2_B3ex_B5", {"b5_rt_th": 3.00}),
        ("SENS_B5_DeadW_3.0", "C3_B2_B3ex_B5s", {"b5_w_dead": 3.0}),
        ("SENS_B5_DeadW_4.0_NOM", "C3_B2_B3ex_B5s", {"b5_w_dead": 4.0}),
        ("SENS_B5_DeadW_5.0", "C3_B2_B3ex_B5s", {"b5_w_dead": 5.0}),
        ("SENS_B4_BullW_2.25", "B4_Regime", {"b4_w_bull": 2.25, "b4_w_bear": 3.0}),
        ("SENS_B4_BullW_3.00_NOM", "B4_Regime", {"b4_w_bull": 3.00, "b4_w_bear": 4.0}),
        ("SENS_B4_BullW_3.75", "B4_Regime", {"b4_w_bull": 3.75, "b4_w_bear": 5.0}),
    ]
    for nm, bid, ov in sens_defs:
        sp = {"label": nm, "cfg": {**specs[bid]["cfg"], **ov}, "exit": E0_EXIT}
        r = _eval_row("SENS_25PCT", nm, b, w1, rmaps, sp, sc_base, qd_base)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | T1_VLT={r['t1_vlt_pp']:+5.2f}pp")

    print("\n=== [3. Leave-One-Out Ablation on C3_B2_B3ex_B5s, C2_B2_B3ex_B5 & C5_WithB4] ===")
    loo_defs = [
        ("LOO_C3_INTACT", specs["C3_B2_B3ex_B5s"]),
        ("LOO_C3_drop_B2", {"label": "drop B2", "cfg": {**specs["C3_B2_B3ex_B5s"]["cfg"], "b2_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_C3_drop_B3", {"label": "drop B3", "cfg": {**specs["C3_B2_B3ex_B5s"]["cfg"], "b3_m1_exempt": False}, "exit": E0_EXIT}),
        ("LOO_C3_drop_B5s", {"label": "drop B5s", "cfg": {**specs["C3_B2_B3ex_B5s"]["cfg"], "b5_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_C2_INTACT", specs["C2_B2_B3ex_B5"]),
        ("LOO_C2_drop_B2", {"label": "drop B2", "cfg": {**specs["C2_B2_B3ex_B5"]["cfg"], "b2_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_C2_drop_B3", {"label": "drop B3", "cfg": {**specs["C2_B2_B3ex_B5"]["cfg"], "b3_m1_exempt": False}, "exit": E0_EXIT}),
        ("LOO_C2_drop_B5", {"label": "drop B5", "cfg": {**specs["C2_B2_B3ex_B5"]["cfg"], "b5_mode": "none"}, "exit": E0_EXIT}),
        ("LOO_C5_INTACT", specs["C5_WithB4"]),
        ("LOO_C5_drop_B4(=C2)", specs["C2_B2_B3ex_B5"]),
        ("LOO_BASE_L45", specs["BASE_L45"]),
    ]
    for nm, sp in loo_defs:
        r = _eval_row("LOO_ABLATION", nm, b, w1, rmaps, sp, sc_base, qd_base)
        rows_ab.append(r)
        print(f"  {nm:24s} | FULL={r['full']:6.2f}x IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | Cal={r['calmar']:4.2f} | T1_IS={r['t1_is_pp']:+5.2f} T1_VAL={r['t1_val_pp']:+5.2f} T1_VLT={r['t1_vlt_pp']:+5.2f}")

    pd.DataFrame(rows_ab).to_csv(L46_DIR / "ablation.csv", index=False)
    (L46_CACHE / "w1_ablation_results.json").write_text(json.dumps({
        "trunc_parity": tp, "rows": rows_ab, "runtime_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2B DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
