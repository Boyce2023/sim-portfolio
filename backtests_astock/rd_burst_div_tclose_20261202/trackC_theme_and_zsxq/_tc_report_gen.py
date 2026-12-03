#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Format helper to print concise summary tables from summary.json for verification & report writing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def fmt_pct(v: Any) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):+.2f}%"


def fmt_mult(v: Any) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):.2f}x"


def dump_tables(summary_path: Path) -> str:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    lines: list[str] = []
    lines.append(f"META: {s['meta']}")
    lines.append(f"5M_CAL: {s['cal_5m_1455']}")

    def add_blk(title: str, blk: dict[str, Any], period_keys=("IS_21_23", "OOS_FULL", "OOS_ex924", "RECENT_25_26", "ALL_5Y")):
        lines.append(f"\n=== {title} ===")
        for name, d in blk.items():
            parts = []
            for pk in period_keys:
                p = d.get(pk, {})
                if not p or p.get("n", 0) == 0:
                    parts.append(f"{pk}:n=0")
                else:
                    parts.append(
                        f"{pk}[n={p['n']}({p['ew_days']}d),wr={p['win_rate']*100:.1f}%,plr={p['plr']:.2f},"
                        f"gr={p['gross_mean_pct']:+.2f}%,net={p['net_mean_pct']:+.2f}%,"
                        f"ew={p['ew_mult']:.2f}x(ex={p['ew_excess_pp']:+.1f}pp,mdd={p['ew_mdd_pct']:.1f}%),"
                        f"s1={p['s1_mult']:.2f}x(ex3={p['s1_ex3_mult']:.2f}x,mdd={p['s1_mdd_pct']:.1f}%),"
                        f"t3={p['top3_mult']:.2f}x(ex3={p['top3_ex3_mult']:.2f}x,mdd={p['top3_mdd_pct']:.1f}%)]"
                    )
            lines.append(f"  {name}: " + " | ".join(parts))

    add_blk("PROP1 S1 (30bps H1_CLOSE)", s["prop1_s1"])
    add_blk("PROP1 S2 (30bps H1_CLOSE)", s["prop1_s2_h1c"])
    for em, blk in s["prop1_s2_exits"].items():
        add_blk(f"PROP1 S2 EXIT {em}", blk)
    add_blk("PROP2 S2 COMMUNITY", s["prop2_s2"])
    add_blk("PROP2 FULL MARKET CONTROL", {k: v for k, v in s["prop2_mkt_control"].items() if k != "yearly_audit"})
    if "yearly_audit" in s["prop2_mkt_control"]:
        lines.append("\n=== PROP2 YEARLY AUDIT ===")
        for yr, yrow in s["prop2_mkt_control"]["yearly_audit"].items():
            lines.append(f"  {yr}: " + " | ".join(f"{kk}(n={vv['n']},gr={vv['gross_mean_pct']}%)" for kk, vv in yrow.items()))

    lines.append("\n=== PROP3 FRICTION STRESS ===")
    for name, costs_d in s["prop3_stress"].items():
        lines.append(f"  [{name}]")
        for bps_k, pmap in costs_d.items():
            row_s = []
            for pk in ("IS_21_23", "OOS_FULL", "OOS_ex924", "RECENT_25_26"):
                p = pmap.get(pk, {})
                if p.get("n", 0) == 0:
                    row_s.append(f"{pk}:n=0")
                else:
                    row_s.append(
                        f"{pk}(n={p['n']},net={p['net_mean_pct']:+.2f}%,wr={p['win_rate']*100:.1f}%,"
                        f"ew={p['ew_mult']:.2f}x/ex={p['ew_excess_pp']:+.1f}pp,"
                        f"s1={p['s1_mult']:.2f}x/ex3={p['s1_ex3_mult']:.2f}x/mdd={p['s1_mdd_pct']:.1f}%,"
                        f"t3={p['top3_mult']:.2f}x/ex3={p['top3_ex3_mult']:.2f}x/mdd={p['top3_mdd_pct']:.1f}%)"
                    )
            lines.append(f"    {bps_k}: " + " | ".join(row_s))

    sl = s["slice_20261201_to_1202"]
    lines.append("\n=== 2026-12-01 -> 2026-12-02 SLICE ===")
    for k, v in sl.items():
        if not k.startswith("examples_"):
            lines.append(f"  {k}: {v}")
        else:
            lines.append(f"  {k} (top {len(v)}):")
            for r in v:
                lines.append(
                    f"    {r['code']} {r['name']} rk={r['kpl_rk']}({r['kpl_plate']}) "
                    f"r1201={r['ret_1201']*100:+.2f}% amt={r['amt_1201_yi']}亿 zt={r['burst_zt']} "
                    f"comm={r['comm_pit_cnt']}(xq={r['xq_t1_pit']},jyg={r['jyg_t1_pit']},tgb={r['tgb_t1_pit']}) "
                    f"zsxq={r['zsxq_tot_cnt']}(0835={r['zsxq_0835_1201']}) -> "
                    f"1202_open={r['open_gap_1202']*100:+.2f}%, high={r['high_ret_1202']*100:+.2f}%, close={r['ret_1202']*100:+.2f}%"
                )
    return "\n".join(lines)


if __name__ == "__main__":
    print(dump_tables(Path(__file__).resolve().parent / "summary.json"))
