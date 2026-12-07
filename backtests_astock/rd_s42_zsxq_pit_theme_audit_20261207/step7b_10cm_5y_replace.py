#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step7b_10cm_5y_replace.py — Full 5Y + TF 1-for-1 KPL -> ZSXQ Taxonomy Replacement for 4 10cm Ladders."""
from __future__ import annotations

import json
import pickle
import sys
import time
from typing import Any

import pandas as pd

from _s7b_common import (
    CUTOFF, EPOCHS, KPL_NEW, KPL_OLD, OUT_DIR, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL,
    load_daily_ashare, sim_single_slot_s42,
)
from _s7b_kpl_trackers import build_tracker_1to2_3to4, build_tracker_2to3, build_tracker_4to5
import _s7b_eval_1to2 as e12
import _s7b_eval_2to3 as e23
import _s7b_eval_3to4 as e34
import _s7b_eval_4to5 as e45

S42_LAD_DIR = OUT_DIR.parent / "rd_s42_mainline_table2_ladder_audit_20261204"
for _p in (S42_LAD_DIR,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402

S42_EXPECTED = {
    "1to2": (97, 411.8513),
    "2to3": (97, 434.5648),
    "3to4": (73, 888.6693),
    "4to5": (33, 25.6005),
}


def _diff_trade_dfs(df_o: pd.DataFrame, df_n: pd.DataFrame) -> dict[str, Any]:
    """Compute exact dropped/added/ret_changed records between Old and New trade DataFrames."""
    mo = {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in df_o.to_dict("records")} if not df_o.empty else {}
    mn = {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in df_n.to_dict("records")} if not df_n.empty else {}
    assert not [k for k in (set(mo) ^ set(mn)) if k[0] < CUTOFF], f"Pre-cutoff diff detected: {set(mo)^set(mn)}"

    def _pack(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "dt": str(r["dt"]), "exit_dt": str(r["exit_dt"]), "c6": str(r["c6"]).zfill(6), "name": str(r["name"]),
            "plate": str(r.get("plate", "")),
            "score": round(float(r.get("_sc_use", r.get("score", 0.0))), 2),
            "ret_30bps_pct": round(float(r["net_ret_030"]) * 100.0, 2),
            "ret_80bps_pct": round(float(r["net_ret_080"]) * 100.0, 2),
        }

    dropped = [_pack(mo[k]) for k in sorted(set(mo) - set(mn))]
    added = [_pack(mn[k]) for k in sorted(set(mn) - set(mo))]
    ret_changed = [
        {
            "dt": k[0], "c6": k[1], "name": str(mo[k]["name"]),
            "old_plate": str(mo[k].get("plate", "")), "new_plate": str(mn[k].get("plate", "")),
            "old_sc": round(float(mo[k].get("_sc_use", mo[k].get("score", 0.0))), 2),
            "new_sc": round(float(mn[k].get("_sc_use", mn[k].get("score", 0.0))), 2),
            "old_ret_30_pct": round(float(mo[k]["net_ret_030"]) * 100.0, 2),
            "new_ret_30_pct": round(float(mn[k]["net_ret_030"]) * 100.0, 2),
        }
        for k in sorted(set(mo) & set(mn))
        if abs(float(mo[k]["net_ret_030"]) - float(mn[k]["net_ret_030"])) > 1e-5
    ]
    return {"old_cnt": len(mo), "new_cnt": len(mn), "dropped": dropped, "added": added, "ret_changed": ret_changed}


def _clean_ev(ev: dict[str, Any]) -> dict[str, Any]:
    return {ep: ev[ep] for ep, _, _ in EPOCHS}


def main() -> None:
    t0 = time.time()
    print("[S7B] Loading shared S4.2 bundles, daily panels, and TF records...", flush=True)
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)

    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
    all_dts = sorted(df_d18["dt_str"].unique().tolist())
    s3_by_dt = {dt: set(grp["c6"]) for dt, grp in df_d18[df_d18["streak"] == 3].groupby("dt_str")}

    # 1. 1to2
    inv12 = e12.prepare_1to2_invariant("2026-11-11", "2026-11-16")
    df_u12 = e12.u12.load_full_prices_pit("2026-12-03")[0]
    tr12_o = build_tracker_1to2_3to4(KPL_OLD, df_u12, "2026-12-03", include_empty_holidays=True)
    tr12_n = build_tracker_1to2_3to4(KPL_NEW, df_u12, "2026-12-03", include_empty_holidays=True)
    h12_o, raw12_o = e12.eval_1to2_hist(inv12, tr12_o, s42["pools"]["1to2"]["cal_5y_v22"], s42["pools"]["1to2"]["df_5y"])
    h12_n, raw12_n = e12.eval_1to2_hist(inv12, tr12_n, s42["pools"]["1to2"]["cal_5y_v22"], s42["pools"]["1to2"]["df_5y"])
    t12_o = e12.eval_1to2_tf(tr12_o, s42, p_trib, tf_030, tf_080)
    t12_n = e12.eval_1to2_tf(tr12_n, s42, p_trib, tf_030, tf_080)
    p12_o, p12_n = pd.concat([h12_o, t12_o], ignore_index=True), pd.concat([h12_n, t12_n], ignore_index=True)
    res_12 = {
        "pass_old": p12_o, "pass_new": p12_n,
        "ev_old": sim_single_slot_s42(p12_o, "1to2", s42["cal"], s42["c300"], s42["c1k"]),
        "ev_new": sim_single_slot_s42(p12_n, "1to2", s42["cal"], s42["c300"], s42["c1k"]),
        "extra": {"hist_pre_filter_rows": int(len(inv12["fb"])), "tf_cands": "16_days_all_retagged"},
    }

    # 2. 2to3
    tr23_o, tr23_n = build_tracker_2to3(KPL_OLD, df_d18, "2026-12-03"), build_tracker_2to3(KPL_NEW, df_d18, "2026-12-03")
    res_23 = e23.run_2to3_replacement(s42, p_trib, ra_full, tf_030, tf_080, df_d18, tr23_o, tr23_n)
    res_23["extra"] = {"pref_total": res_23["pref_total"], "near_miss_extra": res_23["near_miss_extra"]}

    # 3. 3to4
    tr34_o = build_tracker_1to2_3to4(KPL_OLD, df_d18, "2026-12-03", include_empty_holidays=True)
    tr34_n = build_tracker_1to2_3to4(KPL_NEW, df_d18, "2026-12-03", include_empty_holidays=True)
    res_34 = e34.run_3to4_replacement(s42, p_trib, ra_full, tf_030, tf_080, df_d18, tr34_o, tr34_n)
    res_34["extra"] = {"exit_diags": res_34["exit_diags"], "hyg_false_cross": res_34["hyg_false_cross"], "tf_meta": res_34["tf_meta"]}

    # 4. 4to5
    tr45_o, tr45_n = build_tracker_4to5(KPL_OLD, s3_by_dt, "2026-12-03"), build_tracker_4to5(KPL_NEW, s3_by_dt, "2026-12-03")
    res_45 = e45.run_4to5_replacement(s42, p_trib, ra_full, tf_030, tf_080, tr45_o, tr45_n, all_dts, s3_by_dt)
    res_45["extra"] = {"hist_p3b_flips": res_45["hist_p3b_flips"], "holding_elo_flips": res_45["holding_elo_flips"]}

    out_json: dict[str, Any] = {"cutoff": CUTOFF, "elapsed_sec": 0.0, "strategies": {}}
    csv_rows = []
    for st, r in [("1to2", res_12), ("2to3", res_23), ("3to4", res_34), ("4to5", res_45)]:
        exp_n, exp_nav = S42_EXPECTED[st]
        eo5, en5 = r["ev_old"]["full_5y"], r["ev_new"]["full_5y"]
        assert eo5["n"] == exp_n and abs(eo5["nav_30bps"] - exp_nav) < 1e-3, f"Parity fail {st}: {eo5} vs {exp_n}/{exp_nav}"
        assert r["ev_old"]["pre_cutoff"] == r["ev_new"]["pre_cutoff"], f"Pre-cutoff drift {st}"

        pool_diff = _diff_trade_dfs(r["pass_old"], r["pass_new"])
        slot_diff = _diff_trade_dfs(r["ev_old"]["_picked"], r["ev_new"]["_picked"])
        out_json["strategies"][st] = {
            "old": _clean_ev(r["ev_old"]), "new": _clean_ev(r["ev_new"]),
            "pool_diff": pool_diff, "slot_diff": slot_diff, "diagnostics": r["extra"],
        }
        for tax, ev_m in [("Old_Taxonomy", r["ev_old"]), ("New_Taxonomy", r["ev_new"])]:
            for ep, _, _ in EPOCHS:
                csv_rows.append({"strategy": st, "taxonomy": tax, "epoch": ep, **ev_m[ep]})
        print(f"[{st}] OLD 5Y n={eo5['n']} WR={eo5['wr_pct']}% {eo5['nav_30bps']:.2f}x | NEW 5Y n={en5['n']} WR={en5['wr_pct']}% {en5['nav_30bps']:.2f}x | pool -{len(pool_diff['dropped'])}/+{len(pool_diff['added'])}", flush=True)

    out_json["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "step7b_10cm_5y_replace_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "step7b_10cm_5y_replace_summary.csv", index=False)
    print(f"[S7B DONE in {out_json['elapsed_sec']}s] Saved JSON & CSV.", flush=True)


if __name__ == "__main__":
    main()
