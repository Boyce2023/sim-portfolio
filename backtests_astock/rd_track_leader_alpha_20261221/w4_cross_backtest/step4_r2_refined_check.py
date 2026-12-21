#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r2_refined_check.py — Evaluate R2Refined x C03_ELO_RET_VR5 vs 06b_CleanBase_x_C03Top1."""
from __future__ import annotations

import bisect
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
BASE_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
OUT_DIR = BASE_DIR / "w4_cross_backtest"
sys.path.insert(0, str(OUT_DIR))

from step3_cross_backtest import add_strategy_flags, eval_daily_baskets, simulate_slot_rotation, summarize_baskets  # noqa: E402


def _dint(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).values.astype("datetime64[D]").astype(np.int64)


def _window_hit_col(ev_df: pd.DataFrame, sub_types: set[str], panel_df: pd.DataFrame, win_days: int) -> np.ndarray:
    sub = ev_df[ev_df["sub_type"].isin(sub_types)].copy()
    sub["dint"] = _dint(sub["trade_date"])
    by_code: dict[str, list[int]] = {}
    for c6, g in sub.groupby("code6"):
        by_code[str(c6).zfill(6)] = sorted(g["dint"].tolist())
    sig_d = _dint(panel_df["trade_date"])
    out = np.zeros(len(panel_df), dtype=bool)
    for idx, (c6, sd) in enumerate(zip(panel_df["code6"], sig_d)):
        lst = by_code.get(c6)
        if lst:
            if bisect.bisect_right(lst, int(sd)) - bisect.bisect_left(lst, int(sd) - win_days) > 0:
                out[idx] = True
    return out


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(OUT_DIR / "panel_track_stocks_2y.parquet")
    df = add_strategy_flags(df)
    cal = sorted(df["trade_date"].unique().tolist())

    ea = pd.read_parquet(BASE_DIR / "research_event_archetypes_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"])
    ra = pd.read_parquet(BASE_DIR / "research_r1_addons_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"])
    ea = ea[ea["trade_date"].astype(str) >= "2024-06-01"]
    ra = ra[ra["trade_date"].astype(str) >= "2024-06-01"]

    # Negative filters (R2Refined)
    df["r2_mild_neg90"] = _window_hit_col(ra, {"E_NEG_PREANN_MILD"}, df, 90)
    df["r2_e8b_surge60"] = _window_hit_col(ea, {"E8b_COV_SURGE"}, df, 60)
    df["r2_tech_ma"] = (df["group"].isin(["科技", "高端制造"])) & (df["e4_60"] > 0)
    df["r2_deduct_bad"] = (df["deduct_np_yoy"] < -20.0).fillna(False)
    df["r2_midcap"] = (~df["is_microcap_pit"].fillna(False)) & (~df["is_megacap_pit"].fillna(False))
    df["r2_refined_mask"] = df["r2_midcap"] & (~df["r2_mild_neg90"]) & (~df["r2_deduct_bad"]) & (~df["r2_e8b_surge60"]) & (~df["r2_tech_ma"])

    # Positive bonus pool (E1c_STMT_DECL_INFLECT / E6b_INCENTIVE / E4b_CONTRACT_IR_QA / zero_broker_180d / E9_OVERHANG_CLEAR)
    df["r2_e1c"] = _window_hit_col(ea, {"E1c_STMT_DECL_INFLECT"}, df, 60)
    df["r2_e6b"] = _window_hit_col(ea, {"E6b_INCENTIVE"}, df, 60)
    df["r2_e4b"] = _window_hit_col(ea, {"E4b_CONTRACT_IR_QA"}, df, 60)
    df["r2_e9"] = _window_hit_col(ra, {"E9a_REDUCE_DONE", "E9b_ESOP_CLEAR"}, df, 60)
    df["r2_pos_any"] = df["r2_e1c"] | df["r2_e6b"] | df["r2_e4b"] | df["zero_broker_180d"] | df["r2_e9"]
    df["r2_c03_bonus_score"] = (
        df["c03_score"]
        + 0.10 * df["r2_e1c"].astype(float)
        + 0.10 * df["r2_e6b"].astype(float)
        + 0.10 * df["r2_e4b"].astype(float)
        + 0.08 * df["zero_broker_180d"].astype(float)
        + 0.08 * df["r2_e9"].astype(float)
    )

    strats = [
        ("01_Track_EW_Base", pd.Series(True, index=df.index), True, None, "c03_score"),
        ("06a_W2_C03_Top1", pd.Series(True, index=df.index), False, 1, "c03_score"),
        ("06b_CleanBase_x_C03Top1", df["res_clean_base"], False, 1, "c03_score"),
        ("06c_R2Refined_x_C03Top1", df["r2_refined_mask"], False, 1, "c03_score"),
        ("06d_R2Refined_BonusSort_C03Top1", df["r2_refined_mask"], False, 1, "r2_c03_bonus_score"),
        ("06e_R2Refined_PosAnyFilter_C03Top1", df["r2_refined_mask"] & df["r2_pos_any"], False, 1, "c03_score"),
    ]
    universes = {
        "zsxq_full15_top1": (df["has_zsxq"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1),
        "zsxq_c1_top1": (df["has_zsxq"]) & (df["c1_buy"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1),
        "y2025_zsxq_top1": (df["has_zsxq"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1) & (df["trade_date"].str.startswith("2025")),
        "y2026_zsxq_top1": (df["has_zsxq"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1) & (df["trade_date"].str.startswith("2026")),
    }
    rows, srows = [], []
    for un, um in universes.items():
        u_df = df[um]
        td = int(u_df["trade_date"].nunique())
        for sn, sm, fb, tk, rc in strats:
            bdf = eval_daily_baskets(u_df, sm.loc[u_df.index], fallback_all=fb, top_k=tk, rank_col=rc)
            st = summarize_baskets(bdf, td, cost_bps=120.0)
            st["universe"], st["strategy"] = un, sn
            rows.append(st)
            if un in ("zsxq_full15_top1", "zsxq_c1_top1"):
                s1 = simulate_slot_rotation(bdf, cal, n_slots=1, cost_bps=120.0, use_col="live_ret")
                s2 = simulate_slot_rotation(bdf, cal, n_slots=2, cost_bps=120.0, use_col="live_ret")
                srows.append({"universe": un, "strategy": sn, **{f"s1_{k}": v for k, v in s1.items()}, **{f"s2_{k}": v for k, v in s2.items()}})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "w4_r2_refined_comparison.csv", index=False)
    slot_df = pd.DataFrame(srows)
    slot_df.to_csv(OUT_DIR / "w4_r2_refined_slots.csv", index=False)

    cols = ["universe", "strategy", "n_days", "max15_0bps", "max15_ex_trk_pp", "d5_net", "d10_net", "d10_ex_trk", "live_net", "live_ex_trk", "wr_live", "m_beat_d10"]
    print(res_df[cols].to_string(index=False))
    print("=== Slots ===")
    print(slot_df[["universe", "strategy", "s1_ret_pct", "s1_ex_csi_pp", "s1_mdd_pct", "s2_ret_pct", "s2_ex_csi_pp", "s2_mdd_pct"]].to_string(index=False))
    print(f"[Step4 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
