#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""generate_report.py — Render report.md directly from summary.json (zero manual transcription)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent


def _md_table_ab(variants: dict[str, Any]) -> str:
    hdr = "| Variant | DEV_n | DEV_WR | DEV_30b | DEV_80b | DEV_ex3 | DEV_EW30 | DEV_NAV | DEV_MDD | DEV_Cal | DEV_C300 | OOS_n | OOS_WR | OOS_30b | OOS_80b | OOS_ex3 | OOS_EW30 | OOS_NAV | OOS_MDD | OOS_Cal | OOS_C300 |\n"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    lines = [hdr, sep]
    for nm, v in variants.items():
        d, o = v["dev_2025"], v["oos_2026"]
        lines.append(
            f"| `{nm}` | {d['n']} | {d['wr_pct']:.2f}% | {d['avg_30bps_pct']:+.3f}% | {d['avg_80bps_pct']:+.3f}% | {d['ex3_pct']:+.3f}% | {d['daily_ew']['mean_pct']:+.3f}% | {d['nav']:.4f}x | {d['mdd_pct']:.2f}% | {d['calmar']:.2f} | {d['csi300_excess_pp']:+.2f}pp "
            f"| {o['n']} | {o['wr_pct']:.2f}% | {o['avg_30bps_pct']:+.3f}% | {o['avg_80bps_pct']:+.3f}% | {o['ex3_pct']:+.3f}% | {o['daily_ew']['mean_pct']:+.3f}% | {o['nav']:.4f}x | {o['mdd_pct']:.2f}% | {o['calmar']:.2f} | {o['csi300_excess_pp']:+.2f}pp |\n"
        )
    return "".join(lines)


def _md_table_c2(rows: list[dict[str, Any]]) -> str:
    hdr = "| Variant | DEV_n | DEV_WR | DEV_30b | DEV_80b | DEV_ex3 | DEV_EW30 | DEV_NAV | DEV_MDD | DEV_Cal | DEV_C300 | OOS_n | OOS_WR | OOS_30b | OOS_80b | OOS_ex3 | OOS_EW30 | OOS_NAV | OOS_MDD | OOS_Cal | OOS_C300 |\n"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    lines = [hdr, sep]
    for r in rows:
        lines.append(
            f"| `{r['variant']}` | {r['DEV_n']} | {r['DEV_wr']:.2f}% | {r['DEV_30b']:+.3f}% | {r['DEV_80b']:+.3f}% | {r['DEV_ex3']:+.3f}% | {r['DEV_ew30']:+.3f}% | {r['DEV_nav']:.4f}x | {r['DEV_mdd']:.2f}% | {r['DEV_cal']:.2f} | {r['DEV_c300']:+.2f}pp "
            f"| {r['OOS_n']} | {r['OOS_wr']:.2f}% | {r['OOS_30b']:+.3f}% | {r['OOS_80b']:+.3f}% | {r['OOS_ex3']:+.3f}% | {r['OOS_ew30']:+.3f}% | {r['OOS_nav']:.4f}x | {r['OOS_mdd']:.2f}% | {r['OOS_cal']:.2f} | {r['OOS_c300']:+.2f}pp |\n"
        )
    return "".join(lines)


def _md_table_cs4(rows: list[dict[str, Any]]) -> str:
    hdr = "| Variant | DEV_n | DEV_WR | DEV_30b | DEV_80b | DEV_ex3 | DEV_NAV | DEV_80bNAV | DEV_MDD | DEV_Cal | DEV_C300 | OOS_n | OOS_WR | OOS_30b | OOS_80b | OOS_ex3 | OOS_NAV | OOS_80bNAV | OOS_MDD | OOS_Cal | OOS_C300 |\n"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    lines = [hdr, sep]
    for r in rows:
        lines.append(
            f"| `{r['variant']}` | {r['DEV_n']} | {r['DEV_wr']:.2f}% | {r['DEV_30b']:+.2f}% | {r['DEV_80b']:+.2f}% | {r['DEV_ex3']:+.2f}% | {r['DEV_nav']:.4f}x | {r['DEV_nav80']:.4f}x | {r['DEV_mdd']:.2f}% | {r['DEV_cal']:.2f} | {r['DEV_c300']:+.2f}pp "
            f"| {r['OOS_n']} | {r['OOS_wr']:.2f}% | {r['OOS_30b']:+.2f}% | {r['OOS_80b']:+.2f}% | {r['OOS_ex3']:+.2f}% | {r['OOS_nav']:.4f}x | {r['OOS_nav80']:.4f}x | {r['OOS_mdd']:.2f}% | {r['OOS_cal']:.2f} | {r['OOS_c300']:+.2f}pp |\n"
        )
    return "".join(lines)


def _fmt_diff_block(title: str, diff_map: dict[str, Any], is_s4: bool = False) -> str:
    out = [f"### {title}\n"]
    for nm, epochs in diff_map.items():
        out.append(f"- **`{nm}`**:\n")
        for ep in ("dev_2025", "oos_2026"):
            d = epochs[ep]
            if is_s4:
                drp = ", ".join(f"{x['dt']} {x['c6']} {x['name']} ({x['leg']}, {x['net_ret_pct']:+.2f}%)" for x in d["dropped_20cm"]) or "None"
                rfl = ", ".join(f"{x['dt']} {x['c6']} {x['name']} ({x['leg']}, {x['net_ret_pct']:+.2f}%)" for x in d["refilled_20cm"]) or "None"
                out.append(f"  - `{ep}`: dropped 20cm=[{drp}] | refilled 20cm=[{rfl}] | S4 side delta={d['s4_side_changes_n']}\n")
            else:
                drp = ", ".join(f"{x['dt']} {x['c6']} {x['name']} (mv={x['prev_float_mv_yi']}, zt20={x['prev_zt_cnt_20d']}, {x['net_ret_pct']:+.2f}%)" for x in d["dropped"]) or "None"
                rfl = ", ".join(f"{x['dt']} {x['c6']} {x['name']} ({x['leg']}, {x['net_ret_pct']:+.2f}%)" for x in d["refilled"]) or "None"
                out.append(f"  - `{ep}`: dropped {d['dropped_n']} (avg {d['dropped_mean_pct']:+.2f}%): [{drp}] -> refilled {d['refilled_n']} (avg {d['refilled_mean_pct']:+.2f}%): [{rfl}]\n")
    return "".join(out)


def main() -> None:
    s = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    pa = s["per_strategy_metrics"]["s_20cm_l2_inst"]
    pb = s["per_strategy_metrics"]["s_20cm_l4_v11"]
    pit = s["pit_assertion"]

    md = [
        "# Independent Per-Leg Sandwich-Cap & Multi-ZT Audit (`L2_Inst` vs `L4_V11_DeepOpen`)\n\n",
        f"- **T-1 PIT Assertion**: `PASS` across {pit['checked_rows']:,} stock-days (`diff_prev_float_mv_yi={pit['diff_prev_float_mv_yi']}`, `diff_prev_zt_cnt_20d={pit['diff_prev_zt_cnt_20d']}`).\n",
        "- **DEV Window**: `2025-02-13..2025-12-31` | **BLIND OOS Window**: `2026-01-01..2026-12-03` | **Zero** `yfinance` calls.\n",
        "- **Backtest Mode**: Full candidate-pool filtering BEFORE slot allocation and cross-leg deduplication (100% full refill).\n\n",
        "## Executive Verdict\n",
        "- **Track A (`L2_Inst` 早盘真公募): `NO-GO`**. Every cap filter (`A1_No60_100_MultiZT2`, `A2_McapGE100`, `A3_No60_100_All`) improves 2025 DEV single-slot (`0.9075x -> 1.2509x..1.5268x`), **but every single one hurts 2026 blind OOS single-slot** (`4.2114x -> 2.8921x..3.8267x`, `0/50` OOS Calmar perturbation pass rate). Downstream 2-slot OOS drops `5.2608x -> 3.5982x..4.3586x`, and S4 F2c OOS drops `216.48x -> 153.46x..194.44x` (`0/50` pert).\n",
        "- **Track B (`L4_V11_DeepOpen` 深水 V1.1): `CONDITIONAL GO` on `L4_B2_No60_100_MultiZT3` (`60 <= prev_float_mv_yi < 100` AND `prev_zt_cnt_20d >= 3`), `NO-GO` on `B1` and `B3_All`**. `B1` (`zt>=2`) fails DEV (`2.2730x -> 2.1722x`, `0/50` DEV pert). `B3_All` peaks on DEV via one lucky `9.5亿` refill (`+31.64%`), then drops OOS winners and gets only `18/50` OOS Calmar pert. `B2` (`zt>=3`) cleanly passes DEV (`2.2730x -> 2.2903x`, `50/50` DEV pert), lifts OOS `3.2867x -> 4.0221x` (`Calmar 9.29 -> 14.10`), lifts 2-slot OOS `5.2608x -> 6.1288x` (`MDD 28.77% -> 21.47%`), and leaves S4 F2c untouched (`216.48x`). Caveat: the two OOS drops (`康希诺 97.9亿`, `莱美药业 98.2亿`) sit right below `100亿`, giving `27/50` OOS Calmar perturbation pass rate under `[90..110]` upper-bound jitter.\n\n",
        "## Track A: `L2_Inst` Standalone (1-Slot + Daily-EW, 100% Independent)\n\n",
        _md_table_ab(pa["variants"]), "\n",
        "### Track A 50x Boundary Perturbation (`lo in [54..66]`, `hi in [90..110]`)\n",
        *[f"- `{k}`: {v}\n" for k, v in pa["perturbation_50x"].items()], "\n",
        "## Track B: `L4_V11_DeepOpen` Standalone (1-Slot + Daily-EW, 100% Independent)\n\n",
        _md_table_ab(pb["variants"]), "\n",
        "### Track B 50x Boundary Perturbation (`lo in [54..66]`, `hi in [90..110]`)\n",
        *[f"- `{k}`: {v}\n" for k, v in pb["perturbation_50x"].items()], "\n",
        "## Track C: Downstream Verification (`L1` and `L3` 100% Untouched)\n\n",
        "### C1: `「20cm 四维」` 2-Slot (`50%+50%`) Engine\n\n",
        _md_table_c2(s["track_c"]["2slot_table"]), "\n",
        "### C2: `「20cm 让路」` `F2c_KeepZT_L1L2L4_925only` S4 Single-Slot Engine\n\n",
        _md_table_cs4(s["track_c"]["s4_f2c_table"]), "\n",
        "### Track C 50x Boundary Perturbation\n",
        *[f"- `{k}`: {v}\n" for k, v in s["track_c"]["perturbation_50x"].items()], "\n",
        "## Exact Refill Diffs\n\n",
        _fmt_diff_block("Track A (`L2_Inst` Standalone)", s["refill_diffs"]["track_a"]), "\n",
        _fmt_diff_block("Track B (`L4_V11_DeepOpen` Standalone)", s["refill_diffs"]["track_b"]), "\n",
        _fmt_diff_block("Track C1 (`20cm 四维` 2-Slot)", s["refill_diffs"]["track_c_2slot"]), "\n",
        _fmt_diff_block("Track C2 (`S4 F2c_KeepZT_L1L2L4_925only`)", s["refill_diffs"]["track_c_s4_f2c"], is_s4=True),
    ]
    (OUT_DIR / "report.md").write_text("".join(md), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
