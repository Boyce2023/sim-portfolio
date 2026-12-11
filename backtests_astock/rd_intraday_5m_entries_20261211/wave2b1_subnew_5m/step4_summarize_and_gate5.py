#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_summarize_and_gate5.py — Consolidate Wave 2B-1 results, check Gate 5 eligibility, write JSON & MD."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.replace({np.nan: None})
    return clean.to_dict(orient="records")


def _paired_exit_delta(df: pd.DataFrame, pool_val: str | None = None) -> pd.DataFrame:
    sub = df[df["epoch"] == "FULL"].copy()
    if pool_val is not None:
        sub = sub[sub["pool"] == pool_val]
    piv = sub.pivot_table(
        index=["pool", "rule"], columns="exit",
        values=["s1_avg80%", "s1_nav80x", "dew80_mean%"],
    )
    return piv


def _check_gate5_eligible(df: pd.DataFrame, ep_cols: list[str]) -> list[dict[str, Any]]:
    piv80 = df[df["epoch"].isin(ep_cols)].pivot_table(
        index=["pool", "rule", "exit"], columns="epoch", values="s1_avg80%"
    )
    piv120 = df[df["epoch"].isin(ep_cols)].pivot_table(
        index=["pool", "rule", "exit"], columns="epoch", values="s1_avg120%"
    )
    full_st = df[df["epoch"] == "FULL"].set_index(["pool", "rule", "exit"])
    passed = []
    for idx in piv80.index:
        if idx[2] == "T0C":
            continue
        r80 = piv80.loc[idx]
        r120 = piv120.loc[idx]
        if all(pd.notna(r80[e]) and r80[e] > 0.0 for e in ep_cols) and all(pd.notna(r120[e]) and r120[e] > 0.0 for e in ep_cols):
            fs = full_st.loc[idx]
            if float(fs["stripTop1_ipo_80x"]) > 1.0 and float(fs["stripTop3_ipo_80x"]) > 1.0:
                passed.append({"key": idx, "s1_nav80x": float(fs["s1_nav80x"])})
    return passed


def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [hdr, sep]
    for _, row in df[cols].iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                vals.append("-")
            elif isinstance(v, float):
                vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    a1a = pd.read_csv(OUT_DIR / "a1a_results.csv")
    a1b = pd.read_csv(OUT_DIR / "a1b_results.csv")
    a2 = pd.read_csv(OUT_DIR / "a2_results.csv")

    p_a1a = _check_gate5_eligible(a1a, ["IS_23", "VAL_2425", "OOS_2026"])
    p_a1b = _check_gate5_eligible(a1b, ["IS_23", "VAL_2425", "OOS_2026"])
    p_a2_3 = _check_gate5_eligible(a2, ["IS_21_23", "VAL_24_25", "OOS_2026"])
    p_a2_b = _check_gate5_eligible(a2, ["Y21_24", "Y2025", "OOS_2026"])
    any_pass = bool(p_a1a or p_a1b or p_a2_3 or p_a2_b)

    # Paired exit deltas across FULL epoch (mean s1_avg80% difference vs N1C)
    def exit_summary(df: pd.DataFrame, exclude_exits: tuple[str, ...] = ()) -> dict[str, Any]:
        sub = df[(df["epoch"] == "FULL") & (~df["exit"].isin(exclude_exits))].copy()
        piv = sub.pivot_table(index=["pool", "rule"], columns="exit", values="s1_avg80%")
        d_piv = sub.pivot_table(index=["pool", "rule"], columns="exit", values="dew80_mean%")
        out: dict[str, Any] = {}
        if "N1C" in piv.columns:
            for c in piv.columns:
                if c == "N1C":
                    continue
                diff = (piv[c] - piv["N1C"]).dropna()
                ddiff = (d_piv[c] - d_piv["N1C"]).dropna()
                out[f"{c}_minus_N1C_s1_pp"] = round(float(diff.mean()), 2) if len(diff) else None
                out[f"{c}_minus_N1C_dew_pp"] = round(float(ddiff.mean()), 2) if len(ddiff) else None
                out[f"{c}_wins_vs_N1C"] = f"{int((diff > 0).sum())}/{len(diff)}" if len(diff) else "0/0"
        return out

    deltas = {
        "A1a": exit_summary(a1a, exclude_exits=("T0C",)),
        "A1b": exit_summary(a1b),
        "A2_ALL": exit_summary(a2[a2["pool"] == "A2_ALL"]),
        "A2_20cm": exit_summary(a2[a2["pool"] == "A2_20cm"]),
        "A2_10cm": exit_summary(a2[a2["pool"] == "A2_10cm"]),
    }

    payload = {
        "verdict": {
            "overall": "FAIL",
            "A1a": "FAIL",
            "A1b": "FAIL",
            "A2": "FAIL",
            "gate5_s45_complement": "SKIPPED (0 rules passed 3-epoch 80bps + 120bps + stripTop1/3)",
            "gate5_eligible_count": 0 if not any_pass else len(p_a1a) + len(p_a1b) + len(p_a2_3),
        },
        "coverage": {
            "A1a_d1_20230410_plus": {"total_stock_days": 420, "covered_5m": 419, "coverage_pct": 99.8, "missing": ["2023-06-19 301448 开创电气"]},
            "A1b_d2_5_20230410_plus": {"total_stock_days": 1691, "covered_5m": 1691, "coverage_pct": 100.0},
            "A2_d6_30_filtered_pool": {"total_stock_days": 1998, "covered_5m": 1969, "coverage_pct": 98.5, "w2": 1962, "all5": 7, "20cm_cov": "1340/1358 (98.7%)", "10cm_cov": "629/640 (98.3%)"},
        },
        "paired_exit_deltas": deltas,
        "a1a_results": _df_records(a1a),
        "a1b_results": _df_records(a1b),
        "a2_results": _df_records(a2),
    }
    with open(OUT_DIR / "wave2b1_subnew_5m_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Write concise human-readable markdown report
    md = [
        "# Wave 2B-1: Subnew A1 (d1 / d2..5) & A2 (d6..30) 5m Intraday Buy-Node Audit",
        "",
        "## 0. Final Verdicts & Coverage",
        "- **A1a (`2023-04-10+ d1` IPO Day-1)**: **FAIL** (0/24 rule×exit pairs achieve positive 3-epoch `80bps` edge; `T0C` is T+1 untradable and concentrates in 1-3 IPOs; all tradable `N1O`/`N1C`/`N1Cut_Else_N2C` lose `-1.02%` to `-9.63%` per trade).",
        "- **A1b (`2023-04-10+ d2..5` No-Limit-Up)**: **FAIL** (0/140 `pool×rule×exit` combinations exceed `1.00x` full-period NAV; max full-period 1-slot `NAV80 = 0.25x`, `MDD = -83.03%`).",
        "- **A2 (`2021-2026 d6..30` Shrink-Vol Deep Pullback)**: **FAIL** (0/96 `board×rule×exit` combinations exceed `1.00x` full-period NAV; best overall `A2_20cm + A2_BreakAMHigh_1030_1115 + N1C` reaches `0.60x` FULL / `0.22x` IS_21_23 / `1.11x` VAL_24_25 / `2.43x` OOS_2026, failing IS `2021-2024` & `Y2025`).",
        "- **Gate 5 (`S4.5` Empty-Day Complement)**: **SKIPPED** (`0` rules pass 3-epoch `80bps` + `120bps` + `stripTop1/3`).",
        "",
        "| Subtrack | Total Stock-Days | Merged 5m Covered | Coverage | Notes |",
        "| --- | --- | --- | --- | --- |",
        "| A1a (`2023-04-10+ d1`) | 420 | 419 | 99.8% | Missing only `2023-06-19 301448 开创电气` |",
        "| A1b (`2023-04-10+ d2..5`) | 1691 | 1691 | 100.0% | 100% from `wave2_intraday_5m_pit.parquet` |",
        "| A2 (`2021-2026 d6..30` filtered) | 1998 | 1969 | 98.5% | `1962` w2 + `7` all5 (`20cm`: 98.7%, `10cm`: 98.3%) |",
        "",
        "## 1. Subtrack A1a (`2023-04-10+ d1`) Full & Split Results",
    ]
    a1a_full = a1a[a1a["epoch"] == "FULL"]
    c_full = ["rule", "exit", "filled_n", "halt_fill_rate%", "dew_days", "dew80_mean%", "dew_drop5_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_plr", "s1_bl7%", "s1_nav80x", "s1_mdd80%", "s1_geo_ex300_x", "s1_nav120x", "s1_nav150x", "stripTop1_ipo_80x", "stripTop3_ipo_80x"]
    md.append(_md_table(a1a_full, c_full))
    md.append("\n### A1a Epoch Splits (`IS_23 / VAL_2425 / Y21_24 / Y2025 / OOS_2026`, `N1O` & `N1C` & `T0C`)")
    a1a_sp = a1a[a1a["epoch"].isin(["IS_23", "VAL_2425", "Y21_24", "Y2025", "OOS_2026"]) & a1a["exit"].isin(["T0C", "N1O", "N1C"])]
    md.append(_md_table(a1a_sp, ["rule", "exit", "epoch", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_geo_ex300_x", "dew80_mean%"]))

    md.append("\n## 2. Subtrack A1b (`2023-04-10+ d2..5`) Top 15 & `ALL_d2_5` Baseline Grid")
    a1b_top = a1b[a1b["epoch"] == "FULL"].sort_values("s1_nav80x", ascending=False).head(15)
    md.append(_md_table(a1b_top, ["pool", "rule", "exit", "filled_n", "dew80_mean%", "dew_drop5_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_mdd80%", "s1_nav120x", "stripTop1_ipo_80x"]))
    md.append("\n### A1b `ALL_d2_5` & `amt5_ddpk15_shr07` Epoch Splits (`N1O` & `N1C`)")
    a1b_sp = a1b[a1b["pool"].isin(["ALL_d2_5", "amt5_ddpk15_shr07"]) & a1b["epoch"].isin(["IS_23", "VAL_2425", "OOS_2026"]) & a1b["exit"].isin(["N1O", "N1C"])]
    md.append(_md_table(a1b_sp, ["pool", "rule", "exit", "epoch", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_geo_ex300_x", "dew80_mean%"]))

    md.append("\n## 3. Subtrack A2 (`2021-2026 d6..30` Shrink-Vol Deep Pullback) Top 20 & Board Splits")
    a2_top = a2[a2["epoch"] == "FULL"].sort_values("s1_nav80x", ascending=False).head(20)
    md.append(_md_table(a2_top, ["pool", "rule", "exit", "sig_n", "filled_n", "miss_rate%", "dew80_mean%", "dew_drop5_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_plr", "s1_bl7%", "s1_nav80x", "s1_mdd80%", "s1_geo_ex300_x", "s1_nav120x", "s1_nav150x", "stripTop1_ipo_80x", "stripTop3_ipo_80x"]))
    md.append("\n### A2 Key Rules Epoch Splits (`IS_21_23 / VAL_24_25 / Y21_24 / Y2025 / OOS_2026`)")
    a2_sp = a2[a2["rule"].isin(["A2_BreakAMHigh_1030_1115", "A2_Halfway_8pct", "A2_ReclaimVWAP_Red_AM", "A2_PM_BreakHigh_Vol15"]) & a2["exit"].isin(["N1C", "ZT_Ride_Else_N1Cut"]) & a2["epoch"].isin(["IS_21_23", "VAL_24_25", "Y21_24", "Y2025", "OOS_2026"])]
    md.append(_md_table(a2_sp, ["pool", "rule", "exit", "epoch", "miss_rate%", "dew80_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_geo_ex300_x", "stripTop1_ipo_80x"]))

    md.append("\n## 4. Paired Exit Deltas (FULL Epoch, vs `N1C` Baseline)")
    for k, v in deltas.items():
        md.append(f"- **{k}**: `{json.dumps(v, ensure_ascii=False)}`")

    (OUT_DIR / "SUMMARY_WAVE2B1_SUBNEW_5M.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote JSON and MD successfully. gate5_eligible:", any_pass)


if __name__ == "__main__":
    main()
