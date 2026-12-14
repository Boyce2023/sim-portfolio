#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_synthesize_10cm.py — Classify all 10cm factors/gates and export JSON, CSV & Markdown."""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

import _decay_common as dc  # noqa: E402


def classify_item(st: str, fname: str, kind: str, da: dict | None, db: dict) -> tuple[str, bool, str]:
    """Return (4-tier label, dimA_reversal_warn, rationale)."""
    p5, p1, p2, p3, p4, p4a = (
        db["P0_5Y"], db["P1_Old"], db["P2_2025"], db["P3_1Y"], db["P4_Recent"], db["P4_Aug"]
    )
    a_p = da["periods"] if da else None
    a1 = a_p["P1_Old"]["dew_spread_pp"] if a_p else None
    a2 = a_p["P2_2025"]["dew_spread_pp"] if a_p else None
    a3 = a_p["P3_1Y"]["dew_spread_pp"] if a_p else None
    a4 = a_p["P4_Recent"]["dew_spread_pp"] if a_p else None
    a4a = a_p["P4_Aug"]["dew_spread_pp"] if a_p else None
    a3_n = min(a_p["P3_1Y"]["n_good"], a_p["P3_1Y"]["n_bad"]) if a_p else 0

    dim_a_rev = bool(
        a1 is not None and a3 is not None and a4 is not None
        and a1 > 0.0 and a3 < -1.0 and a4 < -1.0 and (a4a is None or a4a < 0.0) and a3_n >= 5
    )
    a5 = a_p["P0_5Y"]["dew_spread_pp"] if a_p else None
    da_tag = f" (Dim A 5Y={a5:+.2f}pp, P3={a3:+.2f}pp)" if (a5 is not None and a3 is not None) else ""

    # 1. Dead factor: zero LOO impact across 5Y and recent windows
    if p5["diff_n"] == 0 and p3["diff_n"] == 0 and p4["diff_n"] == 0:
        note = "Dim B 5Y/近1年/7月后均为0增删" + ("；Dim A近期反转转负" if dim_a_rev else da_tag)
        return "[长期零贡献死因子]", dim_a_rev, note

    # 2. Strict Dim B structural decay: P3 & P4 both positive drag after drop, N>=10, stripTop1>0, eqN>0
    eq3 = p3.get("eqN_d_nav80_pct", p3["d_nav80_pct"])
    eq4 = p4.get("eqN_d_nav80_pct", p4["d_nav80_pct"])
    if (
        p3["d_nav80_pct"] > 0 and p4["d_nav80_pct"] > 0
        and p3["diff_n"] >= 10 and p4["diff_st1_d_nav80_pct"] > 0
        and p3["diff_st1_d_nav80_pct"] > 0 and eq3 > 0 and eq4 > 0
    ):
        return "[近期真拖累/结构衰减]", dim_a_rev, "Dim B近1年与7月后同向拖累且N>=10、去Top1与等笔数校准均成立"

    # 3. Core backbone: strong 5Y contribution + solid recent Dim B (diff>=3) or consistent Dim A support
    p3_help = (p3["d_nav80_pct"] <= -5.0) or (eq3 <= -5.0)
    p4_not_drag = (p4["d_nav80_pct"] <= 0.0) or (p4["diff_st1_d_nav80_pct"] <= 0.0) or (eq4 <= 0.0)
    a_recent_ok = (a3 is not None and a3 > 0.0 and (a4 is None or a4 > 0.0))
    if p5["diff_n"] >= 3 and p5["d_nav80_pct"] <= -5.0 and p3["diff_n"] >= 3 and p3_help and (p4_not_drag or a_recent_ok):
        return "[核心铁脊梁]", dim_a_rev, "5年与近1年Dim B(变动>=3笔)持续正贡献" + da_tag
    if p5["diff_n"] >= 3 and p5["d_nav80_pct"] <= -10.0 and (a5 is not None and a5 > 0.0) and a_recent_ok:
        return "[核心铁脊梁]", dim_a_rev, "5年大幅扛净值且无偏母池近1年与7月后持续正有效" + da_tag
    if p5["diff_n"] >= 10 and p5["d_nav80_pct"] <= -25.0 and p3["diff_n"] >= 5 and p3_help and a_recent_ok:
        return "[核心铁脊梁]", dim_a_rev, "5年强承重且近1年持续正贡献" + da_tag

    # 4. Small sample or noise / conflicting direction
    if p3["diff_n"] < 5 or p4["diff_n"] < 5:
        reason = f"近期变动样本过小(P3_1Y diff={p3['diff_n']}, P4 diff={p4['diff_n']})"
    elif (p3["d_nav80_pct"] > 0) != (p4["d_nav80_pct"] > 0):
        reason = "近1年与7月后Dim B方向不一致"
    else:
        reason = "去最大1笔或等笔数校准后未稳固成立"
    if dim_a_rev:
        reason += "；母池Dim A呈反转信号待跟踪"
    return "[样本过小/噪声波动]", dim_a_rev, reason + da_tag


def _clean_baseline(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if not k.startswith("_")}


def _da_key_for_b(st: str, fname: str) -> str | None:
    mp = {
        "GATE_no_sv20": "GATE_sv20_25p", "GATE_no_bmask": "GATE_bmask",
        "GATE_no_w1_a18": "GATE_w1_a18", "GATE_no_base_pool": "GATE_in_base_pool",
        "GATE_no_sweet": "GATE_sweet_bonus", "GATE_no_us": "GATE_us_drop",
        "GATE_no_early": "GATE_early_launch", "GATE_no_d1to": "GATE_d1_to_le35",
    }
    return mp.get(fname, fname)


def main() -> None:
    p1 = pickle.load(open(dc.CACHE_DIR / "part1_results.pkl", "rb"))
    p2 = pickle.load(open(dc.CACHE_DIR / "part2_1to2_results.pkl", "rb"))
    all_res = {"s_1to2": p2["s_1to2"], "s_2to3": p1["s_2to3"], "s_3to4": p1["s_3to4"], "s_4to5": p1["s_4to5"], "s_high": p1["s_high"]}

    base_rows, factor_rows = [], []
    json_out: dict[str, Any] = {
        "meta": {"data_cutoff": "2026-12-03", "shigh_cand_cutoff": "2026-10-29", "fee": "80bps_roundtrip",
                 "windows": {w[0]: [w[1], w[2]] for w in dc.WINDOWS}},
        "strategies": {},
    }

    for st, obj in all_res.items():
        bc = _clean_baseline(obj["baseline"])
        for ep, m in bc.items():
            base_rows.append({"strategy": st, "window": ep, **m})
        da, db = obj["dim_a"], obj["dim_b"]
        items_out: dict[str, Any] = {}
        for bk, binfo in db.items():
            fname, kind = binfo["factor"], binfo["kind"]
            dk = _da_key_for_b(st, fname)
            d_a_entry = da.get(dk) if dk else None
            lbl, rev_warn, reason = classify_item(st, fname, kind, d_a_entry, binfo["periods"])
            items_out[bk] = {"kind": kind, "factor": fname, "tier": lbl, "dimA_reversal_warn": rev_warn,
                             "reason": reason, "dim_a": d_a_entry, "dim_b": binfo["periods"]}
            ap = d_a_entry["periods"] if d_a_entry else {}
            bp = binfo["periods"]
            factor_rows.append({
                "strategy": st, "item": bk, "factor": fname, "kind": kind, "tier": lbl,
                "dimA_reversal_warn": rev_warn, "reason": reason,
                "dimA_split": d_a_entry["split_rule"] if d_a_entry else "",
                **{f"A_{ep}_sp": ap.get(ep, {}).get("dew_spread_pp") for ep, _, _ in dc.WINDOWS},
                **{f"A_{ep}_ng": ap.get(ep, {}).get("n_good") for ep, _, _ in dc.WINDOWS},
                **{f"A_{ep}_nb": ap.get(ep, {}).get("n_bad") for ep, _, _ in dc.WINDOWS},
                "A_P3_t": ap.get("P3_1Y", {}).get("t_stat"), "A_P4_t": ap.get("P4_Recent", {}).get("t_stat"),
                **{f"B_{ep}_dnav": bp[ep]["d_nav80_pct"] for ep, _, _ in dc.WINDOWS},
                **{f"B_{ep}_diffn": bp[ep]["diff_n"] for ep, _, _ in dc.WINDOWS},
                **{f"B_{ep}_st1": bp[ep]["diff_st1_d_nav80_pct"] for ep, _, _ in dc.WINDOWS},
                "B_P3_drop_avg": bp["P3_1Y"]["drop_avg80"], "B_P3_add_avg": bp["P3_1Y"]["add_avg80"],
                "B_P4_drop_avg": bp["P4_Recent"]["drop_avg80"], "B_P4_add_avg": bp["P4_Recent"]["add_avg80"],
                "B_5Y_eqN_dnav": bp["P0_5Y"].get("eqN_d_nav80_pct"),
                "B_P3_eqN_dnav": bp["P3_1Y"].get("eqN_d_nav80_pct"),
                "B_P4_eqN_dnav": bp["P4_Recent"].get("eqN_d_nav80_pct"),
            })
        json_out["strategies"][st] = {"mother_n": obj["mother_n"], "baseline": bc, "items": items_out}

    pd.DataFrame(base_rows).to_csv(dc.OUT_DIR / "decay_10cm_baselines.csv", index=False)
    fdf = pd.DataFrame(factor_rows)
    fdf.to_csv(dc.OUT_DIR / "decay_10cm_factors.csv", index=False)
    (dc.OUT_DIR / "decay_10cm_results.json").write_text(json.dumps(json_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== TIER COUNTS BY STRATEGY ===")
    print(fdf.groupby(["strategy", "tier"]).size().unstack(fill_value=0))
    print("\n=== DIM A REVERSAL WARNINGS ===")
    revs = fdf[fdf["dimA_reversal_warn"]]
    print(revs[["strategy", "factor", "tier", "A_P1_Old_sp", "A_P2_2025_sp", "A_P3_1Y_sp", "A_P4_Recent_sp", "A_P4_Aug_sp", "B_P3_1Y_dnav", "B_P3_1Y_diffn", "B_P4_Recent_dnav", "B_P4_Recent_diffn"]].to_string(index=False))


if __name__ == "__main__":
    main()
