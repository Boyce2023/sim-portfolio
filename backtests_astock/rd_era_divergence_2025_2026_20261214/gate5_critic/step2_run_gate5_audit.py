#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_gate5_audit.py — Full S4.5+F061 Gate 5 Forward-Mirror Audit for E01..E10, ANC, REF1..3 & PKG1..3."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import numpy as np
import pandas as pd

import _era_gate5_lib as eg5  # noqa: E402
import _era_g5_hooks as egh  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def eval_one_case(
    st: dict[str, Any], hub: Any, mkt_amt_yi: dict[str, float],
    tag: str, grp: str, track: str, specs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    base, rp = st["ctx"]["base"], st["ctx"]["base"]["raw_pit"]
    hooks = egh.build_combined_hooks(specs, hub, mkt_amt_yi, track)
    v2, v3 = assemble_with_hooks(st["ctx"], hooks)
    r2 = fe.run_daybyday_forward_mirror(
        base["assets"], v2, st["rk2"], base["cal_h"], base["prev_all"], rp["hs300_map"], "080",
        ice_3d_map=rp["ice_3d_max"],
    )
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, st["rk3"], base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    w7 = eg5.eval_all_7_windows(st, r2, r3)
    lk2 = jwe._strip_luck_joint(
        base["assets"], st["b2"], st["rb2"]["tdf"], v2, r2["tdf"], st["rk2"], base["cal_h"],
        base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False,
    )
    lk3 = jwe._strip_luck_joint(
        base["assets"], st["b3"], st["rb3"]["tdf"], v3, r3["tdf"], st["rk3"], base["cal_l"],
        base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True,
    )
    st_lk = egh._strip_casc_and_top1(st, v2, v3, r2, r3, lk2, lk3)

    row: dict[str, Any] = {
        "tag": tag, "group": grp, "track": track,
        "members": "+".join(sp["rank_id"] for sp in specs) if specs else "BASE",
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_swap": lk2["swap_n"], "m2_casc": lk2["casc_n"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
    }
    for wk, short in [
        ("P1a_21_24Q3", "p1a"), ("P1b_24Q4_924", "p1b"), ("P2_2025", "p25"),
        ("P3_2026_OOS", "p26"), ("P4_26H2", "p26h2"), ("M2_Hist9S", "m2"), ("M3_Live2Y", "m3"),
    ]:
        d = w7[wk]
        row[f"{short}_n"] = d["n"]
        row[f"{short}_80x"] = d["nav_80x"]
        row[f"{short}_120x"] = d["nav_120x"]
        row[f"{short}_ex300"] = d["geo_ex300_80x"]
        row[f"{short}_mdd"] = d["mdd_80%"]
        row[f"{short}_wr"] = d["wr%"]
        row[f"{short}_dew"] = d["dew_avg%"]
    row.update(st_lk)

    diffs: list[dict[str, Any]] = []
    for ep, lk in [("M2", lk2), ("M3", lk3)]:
        for k in lk["dr_list"]:
            diffs.append({"tag": tag, "track": track, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100.0, 2)})
        for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
            for k in lst:
                diffs.append({"tag": tag, "track": track, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100.0, 2)})
    return row, diffs, {"w7": w7}


def main() -> None:
    t0 = time.time()
    st = eg5.init_era_gate5()
    specs_map = egh.load_injector_specs()
    hub, mkt_amt_yi = egh.build_g5_hub(st)

    # Verify mkt_amt_yi vs base raw_pit mkt_amt_t alignment
    rp_amt = st["ctx"]["base"]["raw_pit"]["mkt_amt_t"]
    diffs_amt = [abs(mkt_amt_yi[d] / 10000.0 - rp_amt[d]) for d in rp_amt if d in mkt_amt_yi]
    print(f"[INIT in {time.time()-t0:.1f}s] mkt_amt max_diff_T={max(diffs_amt) if diffs_amt else -1:.4f}", flush=True)

    pkgs = {
        "PKG1_Core4_PureSwitch": ["E01", "E05", "E02", "E04"],
        "PKG2_Core5_SW_F013": ["E01", "E05", "E03", "E04", "E06"],
        "PKG3_MultiDim_Full8": ["E01", "E07", "E05", "E02", "E08", "E10", "E04", "E06"],
    }
    cases: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        ("00_BASE_S45_F061", "BASE", "ALL_TIME", []),
    ]
    # Individual candidates: E01..E10 + ANC + REF1..3
    for rid in ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10", "ANC", "REF1", "REF2", "REF3"):
        trks = ("ALL_TIME", "AMT_11T", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_15T", "ERA_2025P") if rid in ("E01", "E02", "E03", "E04", "E05", "E06", "ANC") else ("ALL_TIME", "AMT_13T", "AMT_14T", "ERA_2025P")
        grp = "INDIV_TOP" if rid.startswith("E") else "INDIV_REF"
        for trk in trks:
            cases.append((f"{rid}_{trk}", grp, trk, [specs_map[rid]]))
    # 3 Bundled packages across ALL_TIME + 1.1T..1.5T plateau + ERA_2025P
    for pname, mems in pkgs.items():
        sp_list = [specs_map[m] for m in mems]
        for trk in ("ALL_TIME", "AMT_11T", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_15T", "ERA_2025P"):
            cases.append((f"{pname}_{trk}", "PACKAGE", trk, sp_list))

    rows, all_diffs = [], []
    for idx, (tag, grp, trk, sp_list) in enumerate(cases, 1):
        row, dfs, _ = eval_one_case(st, hub, mkt_amt_yi, tag, grp, trk, sp_list)
        rows.append(row)
        all_diffs.extend(dfs)
        if trk in ("ALL_TIME", "AMT_13T", "AMT_14T") or grp == "BASE":
            print(
                f"[{idx:3d}/{len(cases)}] {tag:34s} | P1a={row['p1a_80x']:7.1f} P1b={row['p1b_80x']:5.2f} "
                f"25={row['p25_80x']:6.1f}(sC:{row['P2_25_stCasc']:6.1f}|s1:{row['P2_25_stTop1']:6.1f}) "
                f"26={row['p26_80x']:6.1f}(sC:{row['P3_26_stCasc']:6.1f}|s1:{row['P3_26_stTop1']:6.1f}) "
                f"26H2={row['p26h2_80x']:5.2f} | M2={row['m2_80x']:7.1f} M3={row['m3_80x']:9.1f}(sC:{row['M3_stCasc']:9.1f}) "
                f"d/a/c=({row['m3_drop']}/{row['m3_add']}/{row['m3_casc']})",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(CUR / "gate5_all_results.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(CUR / "gate5_trade_diffs.csv", index=False)
    (CUR / "gate5_audit_raw.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GATE 5 FULL AUDIT DONE in {time.time()-t0:.1f}s] cases={len(rows)} diffs={len(all_diffs)}", flush=True)


if __name__ == "__main__":
    main()
