#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_summary_outputs.py — Assemble w1_a_subnew_metrics.json & SUMMARY_W1_A_SUBNEW.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _subnew_data as sd  # noqa: E402
import _subnew_eval as se  # noqa: E402


def _extract_a1_row(obj: dict[str, Any], fee_k: str, mode: str) -> dict[str, Any]:
    d = obj[fee_k][mode]
    a = d["ALL_2304+"]
    return {
        "n_raw": obj["n_raw"],
        "n_sig": a["ew"].get("n"),
        "wr%": a["ew"].get("wr%"),
        "sig_avg%": a["ew"].get("avg%"),
        "day_avg%": a["ew"].get("day_avg%"),
        "plr": a["ew"].get("plr"),
        "bl7%": a["ew"].get("bl7%"),
        "ew_nav": a["ew"].get("nav"),
        "c300": a["ew"].get("c300"),
        "ew_ex_pp": a["ew"].get("arith_ex_pp"),
        "slot_n": a["slot"].get("n"),
        "slot_nav": a["slot"].get("nav"),
        "slot_mdd%": a["slot"].get("mdd%"),
        "st1_slot_nav": a.get("stripTop1_slot_nav"),
        "st3_day_avg%": a.get("stripTop3_code_day_avg%"),
        "d23_day%": d["2023_04_12"]["ew"].get("day_avg%"),
        "d24_25_day%": d["2024_2025"]["ew"].get("day_avg%"),
        "d24_day%": d["2024_ONLY"]["ew"].get("day_avg%"),
        "d25_day%": d["2025_ONLY"]["ew"].get("day_avg%"),
        "d26_day%": d["2026_OOS"]["ew"].get("day_avg%"),
    }


def _extract_a2_row(obj: dict[str, Any], fee_k: str, mode: str) -> dict[str, Any]:
    d = obj[fee_k][mode]
    a = d["ALL_21_26"]
    return {
        "n_raw": obj["n_raw"],
        "wr%": a["ew"].get("wr%"),
        "sig_avg%": a["ew"].get("avg%"),
        "day_avg%": a["ew"].get("day_avg%"),
        "plr": a["ew"].get("plr"),
        "bl7%": a["ew"].get("bl7%"),
        "ew_nav": a["ew"].get("nav"),
        "c300": a["ew"].get("c300"),
        "ew_ex_pp": a["ew"].get("arith_ex_pp"),
        "slot_n": a["slot"].get("n"),
        "slot_nav": a["slot"].get("nav"),
        "slot_mdd%": a["slot"].get("mdd%"),
        "st1_slot_nav": a.get("stripTop1_slot_nav"),
        "st5d_ew_nav": a.get("strip5d_ew_nav"),
        "is_21_23_day%": d["2021_2023_IS"]["ew"].get("day_avg%"),
        "val_24_25_day%": d["2024_2025_VAL"]["ew"].get("day_avg%"),
        "y21_24_day%": d["2021_2024"]["ew"].get("day_avg%"),
        "y25_day%": d["2025_ONLY"]["ew"].get("day_avg%"),
        "oos_26_day%": d["2026_OOS"]["ew"].get("day_avg%"),
    }


def main() -> None:
    d1 = json.loads((CUR / "a1_results.json").read_text(encoding="utf-8"))
    d2 = json.loads((CUR / "a2_results.json").read_text(encoding="utf-8"))
    sc2 = pd.read_csv(CUR / "a2_grid_scan.csv")

    # Quick auxiliary pre-2023.04 20cm IPO sanity & ra1en turnover check
    sub, arrays = sd.load_subnew_universe(max_listed_days=75)
    pre20 = sub[(sub["date"] < "2023-04-10") & (sub["mkt"] == "20cm") & (sub["listed_days"] <= 5) & sub["is_buyable"]]
    pre_stats = {}
    for tag, df_s in [("pre2304_20cm_d1", pre20[pre20["listed_days"] == 1]), ("pre2304_20cm_d2_5", pre20[pre20["listed_days"].between(2, 5)])]:
        exs = [se.sim_trade_exits(arrays[r.code6], r.date, 0.0080, ("T0C", "N1O", "N1C")) for r in df_s.itertuples(index=False)]
        r_t0 = [e["T0C"]["net_ret"] for e in exs]
        r_no = [e["N1O"]["net_ret"] for e in exs]
        r_nc = [e["N1C"]["net_ret"] for e in exs]
        pre_stats[tag] = {
            "n": len(exs),
            "T0C_avg%": round(float(np.mean(r_t0) * 100.0), 2),
            "N1O_avg%": round(float(np.mean(r_no) * 100.0), 2),
            "N1C_avg%": round(float(np.mean(r_nc) * 100.0), 2),
            "N1C_wr%": round(float((np.array(r_nc) > 0).mean() * 100.0), 1),
        }

    # Check 3-epoch positive counts across all configs
    a1a_3pos = sum(
        1 for obj in d1["a1a"].values() for m in ("N1O", "N1C", "N2C", "N1_cut_N2C", "N1_cut_N3C")
        if all((obj["f80"][m][ep]["ew"].get("day_avg%") or -99) > 0 for ep in ("2023_04_12", "2024_2025", "2026_OOS"))
    )
    a1b_3pos = sum(
        1 for obj in d1["a1b"].values() for m in ("N1O", "N1C", "N2C", "N1_cut_N2C", "N1_cut_N3C")
        if all((obj["f80"][m][ep]["ew"].get("day_avg%") or -99) > 0 for ep in ("2023_04_12", "2024_2025", "2026_OOS"))
    )
    a2_3pos = {
        p: int(((sc2[f"{p}_2021_2023_IS_day%"] > 0) & (sc2[f"{p}_2024_2025_VAL_day%"] > 0) & (sc2[f"{p}_2026_OOS_day%"] > 0)).sum())
        for p in ("n1c", "cut2", "ma5")
    }

    a1a_keys = ["A1a_ALL", "A1a_20cm", "A1a_10cm", "A1a_ofmv_lt10", "A1a_ofmv_10_20", "A1a_ofmv_20_40", "A1a_ofmv_ge40", "A1a_px_lt20", "A1a_prevIPO_neg"]
    a1b_keys = ["A1b_ALL", "A1b_d2", "A1b_d3", "A1b_d4", "A1b_d5", "A1b_20cm", "A1b_10cm", "A1b_amt_ge8", "A1b_amtrk_p90",
                "A1b_ddpk_le15", "A1b_ddpk_le20", "A1b_shrink_d1_le60", "A1b_open_m5_0", "A1b_open_gt_p3",
                "A1b_c_a5_dd15_sh60", "A1b_c_a8_dd15_sh60_om8_m1"]
    a2_keys = ["BASE_d6_60_ALL", "BASE_d6_30", "BASE_d31_60", "BASE_20cm", "BASE_10cm",
               "F_amt5", "F_amt8", "F_rk90", "F_dd20", "F_dd30", "F_r20_70", "F_r5_75", "F_open_m5_0",
               "G_a5_dd20_r70_ALL", "G_a5_dd20_r70_20cm", "G_a5_dd20_r70_10cm",
               "G_a8_dd20_r80_ALL", "G_a8_dd20_r80_20cm", "G_a8_dd20_r80_10cm",
               "G_a8_dd25_r70_ALL", "G_a10_dd20_r70_ALL", "G_rk90_dd20_r70_ALL",
               "D6_30_a8_dd20_r80", "D31_60_a8_dd20_r80",
               "OP_a8_dd20_r80_om3p2", "OP_a8_dd20_r80_om5_0", "OP_a8_dd20_r80_o0p3",
               "FG_style_a8_dd20_r80", "FG_style_a10_dd20_r70"]

    metrics = {
        "track_id": "W1_A_SUBNEW_SPLIT",
        "overall_verdict": "FAIL",
        "subtrack_verdicts": {"A1a_d1_ipo": "FAIL", "A1b_d2_5_nolimit": "FAIL", "A2_d6_60_pullback": "FAIL"},
        "gate5_s45_triggered": False,
        "gate5_skip_reason": "Zero configs in A1a, A1b, or A2 achieved positive 80bps edge across IS + VAL + 2026 OOS.",
        "pit_audit_a1a": d1["pit_audit_a1a"],
        "a1b_dd_peak_vs_20d_max_diff": d1["a1b_dd_peak_vs_20d_max_diff"],
        "three_epoch_positive_counts": {"a1a": a1a_3pos, "a1b": a1b_3pos, "a2_404grid": a2_3pos},
        "a2_grid_max_nav_80bps_n10plus": {
            k: round(float(sc2.loc[sc2["n"] >= 10, f"{k}_ALL_21_26_nav"].max()), 4) for k in ("n1c", "cut2", "ma5")
        },
        "pre2304_20cm_sanity": pre_stats,
        "a1a_summary_n1c_80bps": {k: _extract_a1_row(d1["a1a"][k], "f80", "N1C") for k in a1a_keys},
        "a1a_all_exits_80bps": {m: _extract_a1_row(d1["a1a"]["A1a_ALL"], "f80", m) for m in ("T0C", "N1O", "N1C", "N2C", "N1_cut_N2C", "N1_cut_N3C")},
        "a1b_summary_n1c_80bps": {k: _extract_a1_row(d1["a1b"][k], "f80", "N1C") for k in a1b_keys},
        "a1b_all_exits_80bps": {m: _extract_a1_row(d1["a1b"]["A1b_ALL"], "f80", m) for m in ("T0C", "N1O", "N1C", "N2C", "N1_cut_N2C", "N1_cut_N3C")},
        "a1_friction_stress_n1c": {
            "A1a_ALL_120": _extract_a1_row(d1["a1a"]["A1a_ALL"], "f120", "N1C"),
            "A1a_ALL_150": _extract_a1_row(d1["a1a"]["A1a_ALL"], "f150", "N1C"),
            "A1a_ofmv_lt10_120": _extract_a1_row(d1["a1a"]["A1a_ofmv_lt10"], "f120", "N1C"),
            "A1a_ofmv_lt10_150": _extract_a1_row(d1["a1a"]["A1a_ofmv_lt10"], "f150", "N1C"),
            "A1b_ALL_120": _extract_a1_row(d1["a1b"]["A1b_ALL"], "f120", "N1C"),
            "A1b_ALL_150": _extract_a1_row(d1["a1b"]["A1b_ALL"], "f150", "N1C"),
            "A1b_20cm_120": _extract_a1_row(d1["a1b"]["A1b_20cm"], "f120", "N1C"),
            "A1b_20cm_150": _extract_a1_row(d1["a1b"]["A1b_20cm"], "f150", "N1C"),
        },
        "a2_summary_n1c_80bps": {k: _extract_a2_row(d2[k], "f80", "N1C") for k in a2_keys if k in d2},
        "a2_paired_delta_80bps": {k: d2[k]["paired_delta_80"] for k in a2_keys if k in d2},
        "a2_base_exits_80bps": {m: _extract_a2_row(d2["BASE_d6_60_ALL"], "f80", m) for m in ("N1O", "N1C", "N2C", "N3C", "N1_cut_N2C", "N1_cut_N3C", "N1_cut_MA5")},
        "a2_best_fg_exits_80bps": {m: _extract_a2_row(d2["FG_style_a10_dd20_r70"], "f80", m) for m in ("N1O", "N1C", "N2C", "N3C", "N1_cut_N2C", "N1_cut_N3C", "N1_cut_MA5")},
        "a2_friction_stress_120bps_n1c": {k: _extract_a2_row(d2[k], "f120", "N1C") for k in ("BASE_d6_60_ALL", "G_a5_dd20_r70_ALL", "G_a8_dd20_r80_ALL", "FG_style_a10_dd20_r70")},
    }
    (CUR / "w1_a_subnew_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved w1_a_subnew_metrics.json cleanly.")


if __name__ == "__main__":
    main()
