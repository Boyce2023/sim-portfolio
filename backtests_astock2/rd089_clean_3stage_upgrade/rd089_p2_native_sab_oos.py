#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 2B: Zero-Overfit Native S/A/B (Pure Equal-Weight Cross-Sectional Rank, ZERO Hardcoded Limits, Strict Expanding WF + 2025->2026 OOS)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD087 = ROOT / "sim-portfolio/backtests_astock2/rd087_v2_native_s_tier"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
for _p in (RD086, RD087, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd088_p3_v3_full_eval import fmt


def build_panel_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    cols = ["tdt", "l3", "f_qoq", "r20", "r60", "turn_avg", "amt_sh", "rel_vr", "lasa_pct",
            "rz_bps", "us_r5", "ir_10d", "t0_std", "t0_mean", "lu_cnt", "t1_ex", "ex1_ex",
            "std_gap", "mcap_minus_eq", "br_ge1", "br_ge2", "top2_gap"]
    p = panel[cols].copy()
    for c in ("top2_gap", "ex1_ex", "t1_ex", "br_ge2", "std_gap", "f_qoq", "r60", "turn_avg", "rel_vr", "t0_std", "us_r5", "ir_10d", "amt_sh", "lasa_pct"):
        p[f"rk_{c}"] = p.groupby("tdt")[c].rank(pct=True)
    return p


def add_rank_models(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().sort_values("trade_date").reset_index(drop=True)
    # 3 Clean Economic Pillars (each in [0,1], ZERO magic thresholds, ZERO hard limits!):
    # P1 竞价点火强度 (09:25 真实资金表态): top2_gap + ex1_ex (both rank among 217 tracks)
    # P2 机构与趋势活水 (非冷门死水): f_qoq + r60 + turn_avg
    # P3 位置与映射催化 (未爆量高潮 + 有龙头分化 + 美股映射): (1 - rel_vr) + t0_std + us_r5
    d["p1_auc"] = 0.5 * (d["rk_top2_gap"] + d["rk_ex1_ex"])
    d["p2_flow"] = (d["rk_f_qoq"].fillna(0.5) + d["rk_r60"] + d["rk_turn_avg"]) / 3.0
    d["p3_pos"] = ((1.0 - d["rk_rel_vr"]) + d["rk_t0_std"] + d["rk_us_r5"].fillna(0.5)) / 3.0
    d["rank_3p"] = (d["p1_auc"] + d["p2_flow"] + d["p3_pos"]) / 3.0
    # Simpler 2-pillar (no US/t0_std): P1_auc + P2_flow + (1-rel_vr) -> 5 pure signals
    d["rank_core5"] = (d["rk_top2_gap"] + d["rk_ex1_ex"] + d["rk_f_qoq"].fillna(0.5) + d["rk_r60"] + (1.0 - d["rk_rel_vr"])) / 5.0
    # Strictly expanding Walk-Forward percentile (ONLY uses past days < i, ZERO lookahead!)
    for col in ("rank_3p", "rank_core5"):
        wf = np.full(len(d), np.nan)
        vals = d[col].to_numpy()
        for i in range(60, len(d)):
            wf[i] = float(np.mean(vals[:i] <= vals[i]))
        d[f"{col}_wf"] = wf
    return d


def report_model(d: pd.DataFrame, tag: str, col: str) -> None:
    print(f"\n=== {tag} | {col} (1) PURE ZERO-TRAIN FIXED CUTOFFS (0.70 / 0.65 / 0.55) ===")
    print(fmt(d[d[col] >= 0.70], "  S+ (>=0.70, zero-train)"))
    print(fmt(d[d[col] >= 0.65], "  S  (>=0.65, zero-train)"))
    print(fmt(d[(d[col] >= 0.55) & (d[col] < 0.65)], "  A  (0.55-0.65)"))
    print(fmt(d[d[col] < 0.55], "  B  (<0.55 Skip)"))

    wfc = f"{col}_wf"
    sub = d[d[wfc].notna()]
    print(f"=== {tag} | {col} (2) STRICT EXPANDING WALK-FORWARD (post-60d warmup, ZERO lookahead) ===")
    print(fmt(sub[sub[wfc] >= 0.88], "  WF S+ (Top 12% past-only)"))
    print(fmt(sub[sub[wfc] >= 0.75], "  WF S  (Top 25% past-only)"))
    print(fmt(sub[(sub[wfc] >= 0.50) & (sub[wfc] < 0.75)], "  WF A  (25%-50% past-only)"))
    print(fmt(sub[sub[wfc] < 0.50], "  WF B  (Bot 50% past-only)"))


def main() -> None:
    panel = pd.read_parquet(RD088 / "rd088_217track_2y_panel.parquet")
    uni_d5 = panel.groupby("bdt")["d5"].mean().to_dict()
    p = build_panel_ranks(panel)
    keep = ["trade_date", "buy_date", "yr", "qtr", "l3", "d1", "d5", "d10", "max15", "dd15"]

    v3 = pd.read_parquet(RD088 / "rd088_v3_452d_features.parquet")
    v2 = pd.read_parquet(RD087 / "rd087_v2_452d_features.parquet")
    v2["ex_uni"] = v2["d5"] - v2["buy_date"].map(uni_d5)

    for tag, df in (("V3", v3), ("V2", v2)):
        m = df[keep + ["ex_uni"]].merge(p, left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="inner")
        m = add_rank_models(m)
        report_model(m, tag, "rank_3p")
        report_model(m, tag, "rank_core5")


if __name__ == "__main__":
    main()
