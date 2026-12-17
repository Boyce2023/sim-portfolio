#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_20cm_nonlinear_analysis.py — Collinearity, nonlinear 5-bucket scans, interactions, & duli20cm audit."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
RD_DIR = CUR.parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
FEAT_PQ = RD_DIR / "s61_overhead_features_all.parquet"
W4D_PKL = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
S6_PKL = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"

if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
from _w3_stats_helper import calc_bucket_metrics, run_bucket_scan

FEAT_COLS = [
    "strategy_id", "is_transient", "in_active_window", "sig_date", "buy_date", "exit_date",
    "code6", "name", "gross_ret", "net_ret_080", "net_ret_120", "mkt_t1_T", "ws_date",
    "orig_score", "orig_tier", "dd10_hl", "dd20_hl", "dd30_hl", "dd60_hl", "dd250_hl",
    "dd20_cc", "dd60_cc", "pos20_hl", "pos60_hl", "pos250_hl",
    "runup_20d_hl", "runup_30d_hl", "runup_60d_hl", "prior_max_runup_20d",
    "zt_cnt_20d", "zt_cnt_60d", "days_since_peak_20d", "days_since_peak_60d",
    "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "overhead_amt_ratio_close_20d", "overhead_amt_ratio_close_60d",
    "overhead_turn_20d", "overhead_turn_60d", "overhead_real_turn_20d", "overhead_real_turn_60d",
    "overhead_vwap_gap_20d", "overhead_vwap_gap_60d", "post_peak_overhead_ratio_20d", "post_peak_overhead_ratio_60d",
]

THREE_LEGS = ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")


def load_merged_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(FEAT_PQ, columns=FEAT_COLS)
    w4d = pickle.load(open(W4D_PKL, "rb"))
    s6 = pickle.load(open(S6_PKL, "rb"))
    v3_dec = s6["v3_ext"][s6["v3_ext"]["buy_date"] > "2026-12-03"].copy()
    main_all = pd.concat([w4d["v2_plus_a"], w4d["v3_plus_a"], v3_dec], ignore_index=True)
    main_all = main_all[(~main_all["is_untrig"].astype(bool)) & main_all["sid"].isin(THREE_LEGS)].copy()
    main_all["buy_date"] = main_all["buy_date"].astype(str).str[:10]
    main_all["code6"] = main_all["code6"].astype(str).str.zfill(6)
    keep_c = ["sid", "buy_date", "code6", "score", "b1_250", "b1_pen", "zt60", "w250", "prev_turn_pct", "prev_amt_ratio_20d", "open_ret", "c2_yield_pen"]
    keep_c = [c for c in keep_c if c in main_all.columns]
    m_meta = main_all[keep_c].drop_duplicates(["sid", "buy_date", "code6"])

    sub_main = df[df["strategy_id"].isin(THREE_LEGS)].copy()
    sub_main = sub_main.merge(m_meta, left_on=["strategy_id", "buy_date", "code6"], right_on=["sid", "buy_date", "code6"], how="left")
    sub_main["score_eff"] = sub_main["orig_score"].fillna(sub_main["score"])
    sub_duli = df[df["strategy_id"].isin(["s_duli_20cm", "s_duli_20cm_nosw"])].copy()
    return sub_main, sub_duli


def run_collinearity(sub_main: pd.DataFrame) -> pd.DataFrame:
    rows = []
    prod_cols = ["score_eff", "b1_250", "zt60", "w250", "prev_turn_pct", "prev_amt_ratio_20d", "open_ret", "mkt_t1_T"]
    new_cols = ["dd20_hl", "dd30_hl", "dd60_hl", "dd250_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "overhead_turn_60d", "days_since_peak_20d", "runup_20d_hl"]
    for sid, g in sub_main.groupby("strategy_id"):
        for pc in prod_cols:
            if pc not in g.columns or g[pc].notna().sum() < 10 or g[pc].nunique() <= 1:
                continue
            for nc in new_cols:
                valid = g[[pc, nc]].dropna()
                if len(valid) < 10:
                    continue
                sp = float(valid[pc].corr(valid[nc], method="spearman"))
                pe = float(valid[pc].corr(valid[nc], method="pearson"))
                rows.append({"strategy_id": sid, "prod_factor": pc, "new_feature": nc, "n": len(valid), "spearman_r": round(sp, 4), "pearson_r": round(pe, 4)})
    return pd.DataFrame(rows)


def build_feature_specs() -> list[tuple[str, str, list[float], list[str], bool]]:
    e_20cm = [-10.0, -0.45, -0.32, -0.22, -0.12, 0.01]
    l_20cm = ["<-45%", "-45..-32%", "-32..-22%", "-22..-12%", "-12..0%"]
    e_mb = [-10.0, -0.35, -0.25, -0.18, -0.10, 0.01]
    l_mb = ["<-35%", "-35..-25%", "-25..-18%", "-18..-10%", "-10..0%"]
    e_oh = [-0.01, 0.10, 0.30, 0.50, 0.75, 1.01]
    l_oh = ["0..10%", "10..30%", "30..50%", "50..75%", "75..100%"]
    specs = []
    for col in ("dd20_hl", "dd30_hl", "dd60_hl"):
        specs.append(("20cm_5bin", col, e_20cm, l_20cm, True))
        specs.append(("mainboard_5bin", col, e_mb, l_mb, True))
    specs.append(("dd250_4bin", "dd250_hl", [-10.0, -0.45, -0.30, -0.15, 0.01], ["<-45%", "-45..-30%", "-30..-15%", "-15..0%"], True))
    for col in ("overhead_amt_ratio_20d", "overhead_amt_ratio_60d"):
        specs.append(("overhead_5bin", col, e_oh, l_oh, True))
    for col in ("overhead_turn_20d", "overhead_turn_60d"):
        specs.append(("ohturn_4bin", col, [-0.01, 0.5, 1.5, 3.0, 1e6], ["<0.5x", "0.5..1.5x", "1.5..3.0x", ">=3.0x"], False))
    specs.append(("days_5bin", "days_since_peak_20d", [-1, 1, 5, 10, 15, 25], ["0..1d", "2..5d", "6..10d", "11..15d", "16..20d"], True))
    specs.append(("days60_5bin", "days_since_peak_60d", [-1, 3, 10, 20, 40, 65], ["0..3d", "4..10d", "11..20d", "21..40d", "41..60d"], True))
    return specs


def run_interactions(sub_main: pd.DataFrame) -> pd.DataFrame:
    rows = []
    windows = [("IS_2021_2024", "2021-01-01", "2024-12-31"), ("OOS_2025_2026", "2025-01-01", "2026-12-31"), ("ALL_5Y", "2021-01-01", "2026-12-31")]
    for sid in THREE_LEGS:
        gs = sub_main[sub_main["strategy_id"] == sid]
        for wn, lo, hi in windows:
            gw = gs[(gs["buy_date"] >= lo) & (gs["buy_date"] <= hi)]
            conds = [
                ("dd20_lt_-25", gw["dd20_hl"] <= -0.25),
                ("dd20_gt_-25", gw["dd20_hl"] > -0.25),
                ("dd60_mid_-22_-35", (gw["dd60_hl"] <= -0.22) & (gw["dd60_hl"] > -0.35)),
                ("dd60_le_-25", gw["dd60_hl"] <= -0.25),
                ("dd60_le_-32", gw["dd60_hl"] <= -0.32),
                ("oh60_ge_50", gw["overhead_amt_ratio_60d"] >= 0.50),
                ("oh60_lt_50", gw["overhead_amt_ratio_60d"] < 0.50),
            ]
            envs = [
                ("ALL_MKT", pd.Series(True, index=gw.index)),
                ("MKT_LT_1.3T", gw["mkt_t1_T"].fillna(1.5) < 1.3),
                ("MKT_GE_1.3T", gw["mkt_t1_T"].fillna(1.5) >= 1.3),
                ("RUNUP20_GE_30", gw["prior_max_runup_20d"] >= 0.30),
                ("RUNUP20_LT_30", gw["prior_max_runup_20d"] < 0.30),
            ]
            for cn, cm in conds:
                for en, em in envs:
                    m_sub = cm & em
                    m = calc_bucket_metrics(gw[m_sub], gw[~m_sub])
                    rows.append({"strategy_id": sid, "window": wn, "dd_cond": cn, "env_cond": en, **m})
    return pd.DataFrame(rows)


def run_duli20cm_audit(sub_duli: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for sid in ("s_duli_20cm", "s_duli_20cm_nosw"):
        gs = sub_duli[sub_duli["strategy_id"] == sid]
        for wn, mask_w in [
            ("Active_2026_07+", gs["in_active_window"].astype(bool)),
            ("Ref_2026_FullYear", pd.Series(True, index=gs.index)),
        ]:
            gw = gs[mask_w]
            rules = [
                ("BASE_ALL", pd.Series(True, index=gw.index)),
                ("PriorRunup20_<30%", gw["prior_max_runup_20d"] < 0.30),
                ("PriorRunup20_>=30%", gw["prior_max_runup_20d"] >= 0.30),
                ("dd20_>-12%", gw["dd20_hl"] > -0.12),
                ("dd20_-12..-22%", (gw["dd20_hl"] <= -0.12) & (gw["dd20_hl"] > -0.22)),
                ("dd20_<=-22%", gw["dd20_hl"] <= -0.22),
                ("dd60_>-15%", gw["dd60_hl"] > -0.15),
                ("dd60_-15..-30%", (gw["dd60_hl"] <= -0.15) & (gw["dd60_hl"] > -0.30)),
                ("dd60_<=-30%", gw["dd60_hl"] <= -0.30),
                ("oh60_<50%", gw["overhead_amt_ratio_60d"] < 0.50),
                ("oh60_>=50%", gw["overhead_amt_ratio_60d"] >= 0.50),
                ("Runup<30%_AND_dd20>-15%", (gw["prior_max_runup_20d"] < 0.30) & (gw["dd20_hl"] > -0.15)),
                ("Runup<30%_AND_dd20<=-15%", (gw["prior_max_runup_20d"] < 0.30) & (gw["dd20_hl"] <= -0.15)),
                ("Runup<30%_AND_oh60>=50%", (gw["prior_max_runup_20d"] < 0.30) & (gw["overhead_amt_ratio_60d"] >= 0.50)),
                ("Runup<30%_AND_oh60<50%", (gw["prior_max_runup_20d"] < 0.30) & (gw["overhead_amt_ratio_60d"] < 0.50)),
                ("Runup>=30%_AND_dd20>-15%", (gw["prior_max_runup_20d"] >= 0.30) & (gw["dd20_hl"] > -0.15)),
                ("Runup>=30%_AND_dd20<=-15%", (gw["prior_max_runup_20d"] >= 0.30) & (gw["dd20_hl"] <= -0.15)),
            ]
            for rn, rm in rules:
                m = calc_bucket_metrics(gw[rm], gw[~rm])
                rows.append({"strategy_id": sid, "window": wn, "rule": rn, **m})
    detail = sub_duli.sort_values(["strategy_id", "buy_date", "code6"]).copy()
    return pd.DataFrame(rows), detail


def main() -> None:
    sub_main, sub_duli = load_merged_data()
    col_df = run_collinearity(sub_main)
    col_df.to_csv(CUR / "collinearity_audit.csv", index=False)

    specs = build_feature_specs()
    b_rows = []
    windows = [
        ("IS_2021_2024", "2021-01-01", "2024-12-31"),
        ("OOS_2025_2026", "2025-01-01", "2026-12-31"),
        ("OOS_2026", "2026-01-01", "2026-12-31"),
        ("OOS_2026H2", "2026-07-01", "2026-12-31"),
        ("ALL_5Y", "2021-01-01", "2026-12-31"),
    ]
    for sid in THREE_LEGS:
        gs = sub_main[sub_main["strategy_id"] == sid]
        for wn, lo, hi in windows:
            gw = gs[(gs["buy_date"] >= lo) & (gs["buy_date"] <= hi)]
            b_rows.extend(run_bucket_scan(gw, sid, wn, specs))
    bdf = pd.DataFrame(b_rows)
    bdf.to_csv(CUR / "three_legs_nonlinear_buckets.csv", index=False)

    idf = run_interactions(sub_main)
    idf.to_csv(CUR / "l2_l4_l1_interactions.csv", index=False)

    d_sum, d_det = run_duli20cm_audit(sub_duli)
    d_sum.to_csv(CUR / "duli_20cm_transient_summary.csv", index=False)
    d_det.to_csv(CUR / "duli_20cm_transient_trades.csv", index=False)
    print(f"Done! Saved 5 CSVs in {CUR}")


if __name__ == "__main__":
    main()
