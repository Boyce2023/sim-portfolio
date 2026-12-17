#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_prezt_bucket_and_collinearity.py — Collinearity, multi-window IS/OOS bucket scans & abn-controlled chip tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

CUR = Path(__file__).resolve().parent
FEAT_PQ = CUR / "w1_prezt_features.parquet"

PRIMARY_STRATS = [
    "s_3to4", "s_4to5", "s_high",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
]
SECONDARY_STRATS = ["s_2to3", "s_1to2"]
TRANSIENT_STRATS = ["s_5ban", "s_duli_20cm", "s_duli_20cm_nosw", "s_duli_4b", "s_duli_kayidong"]

PREZT_FEATS = [
    "ret_pre5", "ret_pre10", "ret_pre20", "ret_pre30",
    "runup_pre10_hl", "runup_pre20_hl", "runup_pre10_cc", "runup_pre20_cc",
    "yang_ratio_10d", "yang_ratio_20d", "up_days_ratio_10d", "up_days_ratio_20d", "consec_up_ws",
    "bias10_pre", "bias20_pre", "bias60_pre",
    "sum_turn_pre10", "sum_turn_pre20", "avg_turn_pre10", "turn_ratio_10_20",
    "zt_cnt_pre5", "zt_cnt_pre10", "zt_cnt_pre20", "max_consec_zt_pre20",
    "post_zt_cum_ret_10d", "post_zt_cum_ret_20d",
]

PROD_AND_FJOINT_COLS = [
    "orig_score", "open_ret", "prev_turn_pct", "prev_amt_ratio_20d",
    "zt60", "w250", "b1_250", "b1_60", "c1k_dist_ma20", "inst", "sr", "yz20", "p_zt_cnt",
    "mkt_t1_T", "min_abn_space_sig",
    "dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d",
]


def calc_stats(sub: pd.DataFrame, rest: pd.DataFrame | None = None) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {
            "N": 0, "small_N": True, "WR_120": np.nan, "WR_080": np.nan,
            "avg_080": np.nan, "avg_120": np.nan, "med_120": np.nan,
            "L8_pct": np.nan, "payoff": np.nan, "p_welch": np.nan, "p_mw": np.nan,
        }
    r120 = sub["net_ret_120"].to_numpy(float)
    r080 = sub["net_ret_080"].to_numpy(float)
    wins = r120[r120 > 0]
    losses = r120[r120 <= 0]
    payoff = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-12) else (99.9 if len(losses) == 0 else 0.0)
    pw = pm = np.nan
    if rest is not None and len(rest) >= 2 and n >= 2:
        ro = rest["net_ret_120"].to_numpy(float)
        _, pw = stats.ttest_ind(r120, ro, equal_var=False)
        try:
            _, pm = stats.mannwhitneyu(r120, ro, alternative="two-sided")
        except Exception:
            pm = np.nan
    return {
        "N": int(n),
        "small_N": bool(n < 15),
        "WR_120": round(float(np.mean(r120 > 0) * 100.0), 2),
        "WR_080": round(float(np.mean(r080 > 0) * 100.0), 2),
        "avg_080": round(float(np.mean(r080) * 100.0), 3),
        "avg_120": round(float(np.mean(r120) * 100.0), 3),
        "med_120": round(float(np.median(r120) * 100.0), 3),
        "L8_pct": round(float(np.mean(r120 <= -0.08) * 100.0), 2),
        "payoff": round(payoff, 3),
        "p_welch": round(float(pw), 4) if np.isfinite(pw) else np.nan,
        "p_mw": round(float(pm), 4) if np.isfinite(pm) else np.nan,
    }


def run_collinearity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid in PRIMARY_STRATS + SECONDARY_STRATS:
        g = df[df["strategy_id"] == sid]
        for pc in PROD_AND_FJOINT_COLS:
            if pc not in g.columns or g[pc].notna().sum() < 10 or g[pc].nunique() <= 1:
                continue
            for nf in PREZT_FEATS:
                v = g[[pc, nf]].dropna()
                if len(v) < 10 or v[nf].nunique() <= 1:
                    continue
                sp = float(v[pc].corr(v[nf], method="spearman"))
                pe = float(v[pc].corr(v[nf], method="pearson"))
                rows.append({
                    "strategy_id": sid, "ref_factor": pc, "prezt_feat": nf,
                    "N": int(len(v)), "spearman_r": round(sp, 4), "pearson_r": round(pe, 4),
                    "abs_max_r": round(max(abs(sp), abs(pe)), 4),
                })
    res = pd.DataFrame(rows).sort_values(["strategy_id", "abs_max_r"], ascending=[True, False])
    return res


def assign_categorical_bins(df: pd.DataFrame) -> dict[str, pd.Series]:
    bins: dict[str, pd.Series] = {}

    def _cut(col: str, edges: list[float], labels: list[str]) -> pd.Series:
        return pd.cut(df[col].astype(float), bins=edges, labels=labels, include_lowest=True).astype(object).fillna("NA")

    bins["ret_pre5_bin"] = _cut("ret_pre5", [-10.0, -0.05, 0.0, 0.05, 0.12, 10.0], ["<-5%", "-5..0%", "0..5%", "5..12%", ">=12%"])
    bins["ret_pre10_bin"] = _cut("ret_pre10", [-10.0, -0.08, 0.0, 0.08, 0.15, 10.0], ["<-8%", "-8..0%", "0..8%", "8..15%", ">=15%"])
    bins["ret_pre20_bin"] = _cut("ret_pre20", [-10.0, -0.10, 0.0, 0.10, 0.20, 10.0], ["<-10%", "-10..0%", "0..10%", "10..20%", ">=20%"])
    bins["ret_pre30_bin"] = _cut("ret_pre30", [-10.0, -0.10, 0.0, 0.15, 0.30, 10.0], ["<-10%", "-10..0%", "0..15%", "15..30%", ">=30%"])
    bins["runup_pre10_bin"] = _cut("runup_pre10_hl", [-0.01, 0.12, 0.20, 0.30, 0.45, 10.0], ["<12%", "12..20%", "20..30%", "30..45%", ">=45%"])
    bins["runup_pre20_bin"] = _cut("runup_pre20_hl", [-0.01, 0.15, 0.25, 0.35, 0.50, 10.0], ["<15%", "15..25%", "25..35%", "35..50%", ">=50%"])
    bins["yang10_bin"] = _cut("yang_ratio_10d", [-0.01, 0.40, 0.55, 0.70, 1.01], ["<=40%", "40..55%", "55..70%", ">70%"])
    bins["yang20_bin"] = _cut("yang_ratio_20d", [-0.01, 0.40, 0.55, 0.70, 1.01], ["<=40%", "40..55%", "55..70%", ">70%"])
    bins["updays10_bin"] = _cut("up_days_ratio_10d", [-0.01, 0.40, 0.55, 0.70, 1.01], ["<=40%", "40..55%", "55..70%", ">70%"])
    bins["updays20_bin"] = _cut("up_days_ratio_20d", [-0.01, 0.40, 0.55, 0.65, 1.01], ["<=40%", "40..55%", "55..65%", ">65%"])
    bins["bias20_bin"] = _cut("bias20_pre", [-10.0, -0.05, 0.0, 0.05, 0.12, 10.0], ["<-5%", "-5..0%", "0..5%", "5..12%", ">=12%"])
    bins["sum_turn10_bin"] = _cut("sum_turn_pre10", [-0.01, 30.0, 60.0, 100.0, 150.0, 1e6], ["<30%", "30..60%", "60..100%", "100..150%", ">=150%"])
    bins["sum_turn20_bin"] = _cut("sum_turn_pre20", [-0.01, 50.0, 100.0, 160.0, 240.0, 1e6], ["<50%", "50..100%", "100..160%", "160..240%", ">=240%"])
    bins["zt_cnt_pre10_grp"] = np.where(df["zt_cnt_pre10"] == 0, "0_ZT", np.where(df["zt_cnt_pre10"] == 1, "1_ZT", "2+_ZT"))
    bins["zt_cnt_pre20_grp"] = np.where(df["zt_cnt_pre20"] == 0, "0_ZT", np.where(df["zt_cnt_pre20"] == 1, "1_ZT", "2+_ZT"))
    bins["consec_zt_pre20_grp"] = np.where(df["max_consec_zt_pre20"] == 0, "0_ZT", np.where(df["max_consec_zt_pre20"] == 1, "1_SingleZT", "2+_ConsecZT"))

    s10 = np.where(
        df["zt_cnt_pre10"] == 0, "0_NoZT10",
        np.where(df["post_zt_cum_ret_10d"] <= 0.0, "1_Washout_le0%",
                 np.where(df["post_zt_cum_ret_10d"] <= 0.05, "2_Sideways_0_5%", "3_StepUp_gt5%")),
    )
    bins["stepup_10d_grp"] = pd.Series(s10, index=df.index)

    s20 = np.where(
        df["zt_cnt_pre20"] == 0, "0_NoZT20",
        np.where(df["post_zt_cum_ret_20d"] <= 0.0, "1_Washout_le0%",
                 np.where(df["post_zt_cum_ret_20d"] <= 0.05, "2_Sideways_0_5%", "3_StepUp_gt5%")),
    )
    bins["stepup_20d_grp"] = pd.Series(s20, index=df.index)

    nz_climb = np.where(
        df["zt_cnt_pre20"] >= 1, "HasPriorZT20",
        np.where(df["ret_pre20"] < 0.05, "NoZT_FlatOrDown(<5%)",
                 np.where(df["ret_pre20"] < 0.15, "NoZT_MildClimb(5..15%)",
                          np.where(df["ret_pre20"] < 0.25, "NoZT_SlowClimb(15..25%)", "NoZT_SteepClimb(>=25%)"))),
    )
    bins["no_zt_climb_grp"] = pd.Series(nz_climb, index=df.index)

    pb_slow = np.where(
        (df["ret_pre20"] >= 0.20) & (df["dd20_hl"] > -0.10), "ShallowPB_SlowRise(ret>=20%,dd>-10%)",
        np.where((df["ret_pre20"] >= 0.15) & (df["dd20_hl"] > -0.10), "MildPB_SlowRise(15..20%,dd>-10%)", "Other"),
    )
    bins["shallow_pb_slow_grp"] = pd.Series(pb_slow, index=df.index)

    ht_slow = np.where(
        (df["sum_turn_pre20"] >= 120.0) & (df["ret_pre20"] >= 0.15), "HighTurn_SlowRise(t20>=120,r20>=15%)",
        np.where((df["sum_turn_pre20"] >= 120.0) & (df["ret_pre20"] < 0.15), "HighTurn_NonRise", "LowTurn"),
    )
    bins["high_turn_slow_grp"] = pd.Series(ht_slow, index=df.index)
    return {k: pd.Series(v, index=df.index) for k, v in bins.items()}


def scan_buckets(df: pd.DataFrame, bins: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    # Permanent strategies + pooled groups
    groups: list[tuple[str, pd.Series, list[tuple[str, pd.Series]]]] = []
    win_defs = [
        ("ALL_5Y", pd.Series(True, index=df.index)),
        ("IS_21_24", df["buy_date"] <= "2024-12-31"),
        ("OOS_25_26", df["buy_date"] >= "2025-01-01"),
        ("Y2026", df["buy_date"] >= "2026-01-01"),
        ("Y2026H2", df["buy_date"] >= "2026-07-01"),
    ]
    for sid in PRIMARY_STRATS + SECONDARY_STRATS:
        groups.append((sid, df["strategy_id"] == sid, win_defs))
    groups.append(("POOL_10CM_MIDHIGH", df["strategy_id"].isin(["s_3to4", "s_4to5", "s_high"]), win_defs))
    groups.append(("POOL_20CM_3LEGS", df["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]), win_defs))
    for sid in TRANSIENT_STRATS:
        groups.append((sid, (df["strategy_id"] == sid) & df["in_active_window"].astype(bool), [("Active_Window", pd.Series(True, index=df.index))]))

    for gname, gmask, wlist in groups:
        for wn, wmask in wlist:
            sub_w = df[gmask & wmask]
            if sub_w.empty:
                continue
            m_all = calc_stats(sub_w)
            rows.append({"group": gname, "window": wn, "feature": "BASE", "bucket": "ALL", **m_all})
            for fname, bser in bins.items():
                bs = bser.loc[sub_w.index]
                for bval in bs.unique():
                    if bval == "NA":
                        continue
                    m_b = bs == bval
                    st = calc_stats(sub_w[m_b], sub_w[~m_b])
                    rows.append({"group": gname, "window": wn, "feature": fname, "bucket": str(bval), **st})

    # Controlled for abnormal move space > 25%
    abn_rows = []
    abn_ok = df["min_abn_space_sig"].fillna(-999.0) > 25.0
    abn_feats = ["ret_pre10_bin", "ret_pre20_bin", "stepup_10d_grp", "stepup_20d_grp", "no_zt_climb_grp", "bias20_bin", "zt_cnt_pre10_grp", "zt_cnt_pre20_grp", "sum_turn20_bin", "shallow_pb_slow_grp"]
    for gname, gmask, wlist in groups[:10]:  # permanent strategies + 2 pooled
        for wn, wmask in wlist[:3]:  # ALL_5Y, IS_21_24, OOS_25_26
            sub_w = df[gmask & wmask & abn_ok]
            if sub_w.empty:
                continue
            abn_rows.append({"group": gname, "window": wn, "feature": "BASE_ABNgt25", "bucket": "ALL", **calc_stats(sub_w)})
            for fname in abn_feats:
                bs = bins[fname].loc[sub_w.index]
                for bval in bs.unique():
                    if bval == "NA":
                        continue
                    m_b = bs == bval
                    abn_rows.append({"group": gname, "window": wn, "feature": fname, "bucket": str(bval), **calc_stats(sub_w[m_b], sub_w[~m_b])})

    return pd.DataFrame(rows), pd.DataFrame(abn_rows)


def main() -> None:
    df = pd.read_parquet(FEAT_PQ)
    assert df.columns.is_unique, "Duplicate columns found"
    df["buy_date"] = df["buy_date"].astype(str).str[:10]

    coll = run_collinearity(df)
    coll.to_csv(CUR / "w1_collinearity_audit.csv", index=False)

    bins = assign_categorical_bins(df)
    buck_df, abn_df = scan_buckets(df, bins)
    buck_df.to_csv(CUR / "w1_strategy_buckets_is_oos.csv", index=False)
    abn_df.to_csv(CUR / "w1_abn_controlled_chip_effect.csv", index=False)

    print(f"Collinearity rows: {len(coll)}, Bucket rows: {len(buck_df)}, Abn-ctrl rows: {len(abn_df)}")
    # Print top collinearity hits (|r| >= 0.40) for primary + secondary
    hi_coll = coll[coll["abs_max_r"] >= 0.40]
    print(f"High collinearity pairs (|r|>=0.40): {len(hi_coll)}")
    if not hi_coll.empty:
        print(hi_coll.groupby(["strategy_id", "ref_factor"]).head(2).head(30).to_string(index=False))


if __name__ == "__main__":
    main()
