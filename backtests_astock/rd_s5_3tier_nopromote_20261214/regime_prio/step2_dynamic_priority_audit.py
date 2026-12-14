#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_dynamic_priority_audit.py — Regime-dynamic priority tests, IS-Lock->OOS & plateaus."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _rp_step2_defs as s2d  # noqa: E402


def _flatten_step2(bnd: str, grp: str, res: dict[str, Any]) -> dict[str, Any]:
    w = res["w8"]
    i25 = res["is21_25"]
    row: dict[str, Any] = {
        "bundle": bnd, "group": grp, "tag": res["tag"],
        "IS_n": i25["n"], "IS_wr": i25["wr%"], "IS_ex1dew": i25["exTop1_dew%"], "IS_med": i25["median%"],
        "IS_80x": i25["nav_80x"], "IS_120x": i25["nav_120x"], "IS_ex300_80x": i25["geo_ex300_80x"], "IS_mdd": i25["mdd_80%"],
        "swap_M2": res["swap_n"]["M2"], "swap_M3": res["swap_n"]["M3"],
        "casc_M2": res["casc_n"]["M2"], "casc_M3": res["casc_n"]["M3"],
    }
    for wk, spk in [
        ("P1a", "P1a_21_24Q3"), ("Y3", "Y3_24_26"), ("P2", "P2_2025"),
        ("P3", "P3_2026_OOS"), ("P4", "P4_26H2"), ("M2", "M2_Hist9S"), ("M3", "M3_Live2Y"),
    ]:
        wm = w[spk]
        row[f"{wk}_n"] = wm["n"]
        row[f"{wk}_wr"] = wm["wr%"]
        row[f"{wk}_dew"] = wm["dew_avg%"]
        row[f"{wk}_ex1dew"] = wm["exTop1_dew%"]
        row[f"{wk}_med"] = wm["median%"]
        row[f"{wk}_mdd80"] = wm["mdd_80%"]
        row[f"{wk}_80x"] = wm["nav_80x"]
        row[f"{wk}_120x"] = wm["nav_120x"]
        row[f"{wk}_ex300_80x"] = wm["geo_ex300_80x"]
        row[f"{wk}_ex300_120x"] = wm["geo_ex300_120x"]
        row[f"{wk}_stC80x"] = res["stCasc_80x"][spk]
        row[f"{wk}_st1all80x"] = wm["stripTop1_80x"]
        if wk in res["stTop1_marg_80x"]:
            row[f"{wk}_st1marg"] = res["stTop1_marg_80x"][wk]
    return row


def main() -> None:
    t0 = time.time()
    st, cache = rpe.load_fast_state()
    base = st["ctx"]["base"]
    mkt_amt_t, prev_all = base["raw_pit"]["mkt_amt_t"], base["prev_all"]
    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}

    pm_def, sp_def = rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT
    cands = s2d.build_priority_candidates()
    rows: list[dict[str, Any]] = []
    is_lock_summary: dict[str, Any] = {}
    trade_diffs_interesting: dict[str, Any] = {}

    for bname in ("00_BASE", "BND2_TIERED_HYBRID", "BND4_Lean3_Ortho"):
        v2, v3 = cache["pools"][bname]["v2"], cache["pools"][bname]["v3"]
        rk_def = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, [], True)
        ref_r2 = rpc.fe.run_daybyday_forward_mirror(
            base["assets"], v2, rk_def, base["cal_h"], prev_all, base["raw_pit"]["hs300_map"], "080",
            ice_3d_map=base["raw_pit"]["ice_3d_max"],
        )
        ref_r3 = rpc.fe.run_daybyday_forward_mirror(
            base["assets"], v3, rk_def, base["cal_l"], prev_all, base["raw_pit"]["hs300_map"], "080",
            zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
            mkt_amt_map=mkt_amt_t, ice_3d_map=base["raw_pit"]["ice_3d_max"],
        )

        # For BND4 only run baselines & standout candidates to save time; for 00_BASE & BND2 run full suite
        run_list = cands if bname != "BND4_Lean3_Ortho" else [c for c in cands if c[0] in (
            "P0_S45_Default", "P20_L4_L1_L2_All", "P20_L1_L4_L2_All", "SW_L4_gt_S12_All", "SW_L4_gt_S12_lt13T", "SW_S12_gt_S23_Flat_ge17T",
        )]
        for tg, grp, rules, dph in run_list:
            rk = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, rules, dph)
            res = rpe.eval_rank_variant(st, v2, v3, ref_r2, ref_r3, tg, rk, rk)
            rows.append(_flatten_step2(bname, grp, res))
            if bname in ("00_BASE", "BND2_TIERED_HYBRID") and tg in (
                "P20_L4_L1_L2_All", "P20_L1_L4_L2_All", "P20_L1gtL4_ge20T",
                "SW_L4_gt_S12_All", "SW_L4_gt_S12_lt13T", "SW_S12_gt_S23_Flat_ge17T",
            ):
                diffs_ep = []
                for ep, lk in [("M2", res["lk2"]), ("M3", res["lk3"])]:
                    for k in lk["dr_list"]:
                        diffs_ep.append({"ep": ep, "kind": "DROP", "dt": k[0], "sid": k[1], "c6": k[2], "nm": lk["b_keys"][k][0], "ret%": round(lk["b_keys"][k][1] * 100, 2), "amtT": round(amt_t1_by_dt.get(k[0], 0.0), 3)})
                    for kd, lst in [("SWAP", lk["swaps"]), ("CASCADE", lk["cascs"]), ("UNLOCK", lk["unlocks"])]:
                        for k in lst:
                            diffs_ep.append({"ep": ep, "kind": kd, "dt": k[0], "sid": k[1], "c6": k[2], "nm": lk["v_keys"][k][0], "ret%": round(lk["v_keys"][k][1] * 100, 2), "amtT": round(amt_t1_by_dt.get(k[0], 0.0), 3)})
                trade_diffs_interesting[f"{bname}__{tg}"] = diffs_ep

        # Strict IS-Lock (<=2025-12-31) per-bucket atomic search -> OOS Lock test
        if bname in ("00_BASE", "BND2_TIERED_HYBRID"):
            bkt_winners: dict[str, Any] = {}
            lock_rules = []
            for bnm, blo, bhi in rpc.BUCKETS[1:]:
                best_op, best_score, op_records = None, -1e9, []
                base_is = None
                for op_nm, p_ov, s_ov, ph in s2d.atomic_bucket_ops():
                    rk = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, [(blo, bhi, p_ov, s_ov, ph)], True)
                    res = rpe.eval_rank_variant(st, v2, v3, ref_r2, ref_r3, f"IS_{bnm}_{op_nm}", rk, rk)
                    is_m = res["is21_25"]
                    is_sc = float(is_m["nav_80x"])
                    sw_tot = res["swap_n"]["M2"] + res["swap_n"]["M3"]
                    # Filter IS swaps only (<=2025-12-31)
                    is_sw = sum(1 for k in res["lk2"]["swaps"]) + sum(1 for k in res["lk3"]["swaps"] if k[0] <= "2025-12-31")
                    rec = {"op": op_nm, "is_sw": is_sw, "IS_80x": is_sc, "IS_ex1": is_m["exTop1_dew%"], "IS_wr": is_m["wr%"], "P3_80x": res["w8"]["P3_2026_OOS"]["nav_80x"], "P4_80x": res["w8"]["P4_26H2"]["nav_80x"]}
                    op_records.append(rec)
                    if op_nm == "DEF":
                        base_is = rec
                # Pick winner strictly on IS (require is_sw >= 2, IS_80x > base*1.02 AND IS_ex1 >= base_ex1)
                cands_ok = [r for r in op_records if r["is_sw"] >= 2 and r["IS_80x"] > base_is["IS_80x"] * 1.02 and r["IS_ex1"] >= base_is["IS_ex1"] - 0.05]
                if cands_ok:
                    best = max(cands_ok, key=lambda r: r["IS_80x"])
                    bkt_winners[bnm] = {"winner": best, "all_ops": op_records}
                    op_obj = [x for x in s2d.atomic_bucket_ops() if x[0] == best["op"]][0]
                    lock_rules.append((blo, bhi, op_obj[1], op_obj[2], op_obj[3]))
                else:
                    bkt_winners[bnm] = {"winner": "KEEP_DEF", "all_ops": op_records}
            is_lock_summary[bname] = bkt_winners
            # Run combined IS-Locked composite on full 8 windows (evaluating OOS untouched!)
            rk_lock = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, lock_rules, True)
            res_lock = rpe.eval_rank_variant(st, v2, v3, ref_r2, ref_r3, "IS_LOCK_COMPOSITE", rk_lock, rk_lock)
            rows.append(_flatten_step2(bname, "IS_LOCK_OOS", res_lock))

            # Plateau checks (+-0.1T) on key dynamic candidates: L4_gt_S12_lt_1.2/1.3/1.4T and P20_L4L1L2_ge_1.2/1.3/1.4T
            for thr in (1.2, 1.3, 1.4):
                rk_p = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, [(-1e9, thr, s2d._pm({"s_20cm_l4_v11": 4.8}), None, True)], True)
                rows.append(_flatten_step2(bname, "PLATEAU", rpe.eval_rank_variant(st, v2, v3, ref_r2, ref_r3, f"PLAT_L4gtS12_lt{thr:.1f}T", rk_p, rk_p)))
            for thr in (1.6, 1.7, 1.8):
                rk_p = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, [(thr, 1e9, None, s2d._sp(1, 3, 2), True)], True)
                rows.append(_flatten_step2(bname, "PLATEAU", rpe.eval_rank_variant(st, v2, v3, ref_r2, ref_r3, f"PLAT_L4L1L2_ge{thr:.1f}T", rk_p, rk_p)))

        print(f"[STEP2 {bname} DONE in {time.time()-t0:.1f}s]", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(rpc.OUT_DIR / "step2_dynamic_priority_results.csv", index=False)
    (rpc.OUT_DIR / "step2_islock_and_diffs.json").write_text(
        json.dumps({"is_lock": is_lock_summary, "diffs": trade_diffs_interesting}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[STEP2 ALL DONE in {time.time()-t0:.1f}s] rows={len(df_out)}", flush=True)


if __name__ == "__main__":
    main()
