#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Generate full evaluation CSV/JSON tables for w1_excel_recognition."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from eval_core import eval_portfolio_d15, summarize_horizon, summarize_max15_tiers  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
IDX_JSON = ROOT / "sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json"
OUT_DIR = THIS_DIR

STRATS = [
    "track_ew", "youzi", "youzi_pit", "youzi_contam",
    "youzi_2019", "youzi_2019_pit", "youzi_2019_contam",
    "jigou", "jingqi", "jingqi_pit", "jingqi_contam",
    "yz_jg_ew", "yz_jg_ew_pit", "yz_jg_ew_pit_strict",
    "three_ew", "three_ew_pit", "three_ew_pit_strict",
]


def _cohort_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "top1_zsxq": (df["rank"] == 1) & df["has_zsxq"],
        "all_top3_zsxq": df["has_zsxq"],
        "d2_or_2to1_zsxq": df["is_d2_or_2to1"] & df["has_zsxq"],
        "c1_buy_zsxq": (df["rank"] == 1) & df["has_zsxq"] & df["c1_buy"],
        "c1_wait_zsxq": (df["rank"] == 1) & df["has_zsxq"] & (~df["c1_buy"]),
        "top1_all2y": (df["rank"] == 1),
        "c1_buy_all2y": (df["rank"] == 1) & df["c1_buy"],
    }


def main() -> None:
    df15 = pl.read_parquet(OUT_DIR / "trades_panel.parquet").to_pandas()
    df24 = pl.read_parquet(OUT_DIR / "trades_panel_24m_d5.parquet").to_pandas()
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    cal_all = sorted(d for d in idx_raw if "2025-01-02" <= d <= "2026-12-18")
    hs_nav_map = {str(k): float(v) for k, v in idx_raw.items()}

    masks = _cohort_masks(df15)
    summary_rows: list[dict[str, Any]] = []
    port_rows: list[dict[str, Any]] = []

    for cname, mask in masks.items():
        sub_c = df15[mask]
        for yr_lbl, yr_sub in [("ALL", sub_c), ("2025", sub_c[sub_c["yr"] == "2025"]), ("2026", sub_c[sub_c["yr"] == "2026"])]:
            dts = sorted(yr_sub["buy_date"].unique())
            cal_w = [d for d in cal_all if dts[0] <= d <= dts[-1]] if dts else []
            for st in STRATS:
                s_df = yr_sub[yr_sub["strategy"] == st]
                if s_df.empty:
                    continue
                for cost_bps, slip in [(0, 0.0), (120, 1.20)]:
                    m15 = summarize_max15_tiers(s_df, slip)
                    row = {"cohort": cname, "year": yr_lbl, "strategy": st, "cost_bps": cost_bps, **{f"m15_{k}": v for k, v in m15.items()}}
                    for hz, bcol, hcol in [
                        ("r_d3", "base_r_d3", "hs_d3"), ("r_d5", "base_r_d5", "hs_d5"),
                        ("r_d10", "base_r_d10", "hs_d10"), ("r_d15", "base_r_d15", "hs_d15"),
                        ("r_live", "base_r_live", "hs_live"),
                    ]:
                        hs = summarize_horizon(s_df, hz, bcol, hcol, slip)
                        for k, v in hs.items():
                            row[f"{hz}_{k}"] = v
                    row["live_day_mean"] = round(float(s_df["live_day"].mean()), 1)
                    summary_rows.append(row)

                    for exit_lbl, rcol, ecol in [("live", "r_live", "live_exit_date"), ("d15", "r_d15", "d15_exit_date"), ("d5", "r_d5", "d5_exit_date")]:
                        pr = eval_portfolio_d15(s_df, cal_w, hs_nav_map, rcol, ecol, slip)
                        port_rows.append({
                            "cohort": cname, "year": yr_lbl, "strategy": st, "cost_bps": cost_bps, "exit": exit_lbl,
                            "hs300_bh%": pr["hs300_bh%"], "dew_days": pr["dew_days"], "dew_avg%": pr["dew_avg%"], "dew_nav%": pr["dew_nav%"],
                            **{f"s1_{k}": v for k, v in pr["s1"].items()},
                            **{f"s2_{k}": v for k, v in pr["s2"].items()},
                        })

    # 24-month monthly consistency (D5 on all 24m + max15/live on 23 full-15d months)
    m_rows: list[dict[str, Any]] = []
    for cname, src_df, yms_mask, hzs in [
        ("top1_all2y_24m", df24, df24["rank"] == 1, [("r_d5", "base_r_d5")]),
        ("c1_buy_all2y_24m", df24, (df24["rank"] == 1) & df24["c1_buy"], [("r_d5", "base_r_d5")]),
        ("top1_zsxq_22m", df15, (df15["rank"] == 1) & df15["has_zsxq"], [("r_max15", "base_r_max15"), ("r_d5", "base_r_d5"), ("r_d10", "base_r_d10"), ("r_live", "base_r_live")]),
        ("c1_buy_zsxq_22m", df15, (df15["rank"] == 1) & df15["has_zsxq"] & df15["c1_buy"], [("r_max15", "base_r_max15"), ("r_d5", "base_r_d5"), ("r_live", "base_r_live")]),
    ]:
        sub_m = src_df[yms_mask]
        for st in STRATS:
            if st == "track_ew":
                continue
            s_df = sub_m[sub_m["strategy"] == st]
            if s_df.empty:
                continue
            for rcol, bcol in hzs:
                grp_m = s_df.groupby("ym", as_index=False)[[rcol, bcol]].mean()
                win_m = int((grp_m[rcol] > grp_m[bcol]).sum())
                tot_m = int(len(grp_m))
                m_rows.append({
                    "cohort": cname, "strategy": st, "horizon": rcol,
                    "win_months": win_m, "total_months": tot_m, "win_month_pct": round(win_m / tot_m * 100.0, 1) if tot_m else 0.0,
                    "avg_monthly_ex_pp": round(float((grp_m[rcol] - grp_m[bcol]).mean()), 2),
                })

    # 7-group sector breakdown on top1_zsxq and all_top3_zsxq
    g_rows: list[dict[str, Any]] = []
    for cname in ("top1_zsxq", "all_top3_zsxq", "c1_buy_zsxq"):
        sub_g = df15[masks[cname]]
        for grp_nm, g_df in sub_g.groupby("group"):
            for st in ("track_ew", "youzi", "youzi_pit", "youzi_2019", "youzi_2019_pit", "jigou", "jingqi", "jingqi_pit"):
                s_df = g_df[g_df["strategy"] == st]
                if s_df.empty:
                    continue
                g_rows.append({
                    "cohort": cname, "group": grp_nm, "strategy": st, "n": int(len(s_df)),
                    "m15_mean": round(float(s_df["r_max15"].mean()), 2),
                    "m15_ex_pp": round(float((s_df["r_max15"] - s_df["base_r_max15"]).mean()), 2),
                    "d5_mean": round(float(s_df["r_d5"].mean()), 2),
                    "d5_ex_pp": round(float((s_df["r_d5"] - s_df["base_r_d5"]).mean()), 2),
                    "d10_ex_pp": round(float((s_df["r_d10"] - s_df["base_r_d10"]).mean()), 2),
                    "live_mean": round(float(s_df["r_live"].mean()), 2),
                    "live_ex_pp": round(float((s_df["r_live"] - s_df["base_r_live"]).mean()), 2),
                    "live_wr%": round(float((s_df["r_live"] > 0).mean() * 100.0), 1),
                })

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "eval_summary_table.csv", index=False)
    pd.DataFrame(port_rows).to_csv(OUT_DIR / "eval_portfolio_d15.csv", index=False)
    pd.DataFrame(m_rows).to_csv(OUT_DIR / "eval_monthly_consistency.csv", index=False)
    pd.DataFrame(g_rows).to_csv(OUT_DIR / "eval_group_7_breakdown.csv", index=False)
    print(f"Saved CSVs: summary={len(summary_rows)}, port={len(port_rows)}, monthly={len(m_rows)}, groups={len(g_rows)}")


if __name__ == "__main__":
    main()
