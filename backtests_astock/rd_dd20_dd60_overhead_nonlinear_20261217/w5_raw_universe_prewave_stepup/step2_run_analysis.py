#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_analysis.py — Run W5 D15 comparisons (Raw Universe vs S6.1 Active) for Problems A, B, C."""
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

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
from _w5_features import W5_DIR, calc_d15_metrics  # noqa: E402

RAW_PQ = W5_DIR / "raw_universe_5groups.parquet"
S61_EN_PQ = W5_DIR / "s61_enriched_with_stepup.parquet"

PERIODS = [
    ("ALL_5Y", "2021-01-01", "2026-12-31"),
    ("IS_2021_2024", "2021-01-01", "2024-12-31"),
    ("OOS_2025_2026", "2025-01-01", "2026-12-31"),
    ("OOS_2026H2", "2026-07-01", "2026-12-31"),
]

RAW_GROUPS = ["raw_1to2", "raw_2to3", "raw_3to4", "raw_4to5", "raw_20cm_1b"]
S61_GROUPS = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]


def slice_period(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    return df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)]


def run_t1_baseline(raw: pd.DataFrame, s61: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for pname, lo, hi in PERIODS:
        rw = slice_period(raw, lo, hi)
        for sid in RAW_GROUPS:
            g = rw[rw["strategy_id"] == sid]
            for hname, c080, c120, cex in [("T1C", "t1c_080", "t1c_120", "ex300_t1c_120"), ("DB_T2C", "db_080", "db_120", "ex300_db_120")]:
                m = calc_d15_metrics(g, c080, c120, cex)
                m["zhaban_pct"] = round(float(g["t1_zhaban"].mean() * 100.0), 2) if len(g) else np.nan
                rows.append({"universe": "RAW", "strategy_id": sid, "horizon": hname, "period": pname, **m})
        sw = slice_period(s61, lo, hi)
        for sid in S61_GROUPS:
            g = sw[sw["strategy_id"] == sid]
            m = calc_d15_metrics(g, "net_ret_080", "net_ret_120", "ex300_120")
            rows.append({"universe": "S61", "strategy_id": sid, "horizon": "S61_EXEC", "period": pname, **m})
    out = pd.DataFrame(rows)
    out.to_csv(W5_DIR / "w5_t1_raw_vs_s61_baseline.csv", index=False)
    return out


def run_t2_probA_surge(raw: pd.DataFrame, s61: pd.DataFrame) -> pd.DataFrame:
    bins = [-10.0, 0.0, 0.10, 0.20, 0.35, 0.50, 100.0]
    labels = ["<=0%", "0~10%", "10~20%", "20~35%", "35~50%", ">=50%"]
    rows: list[dict[str, Any]] = []
    configs = [
        ("RAW", raw, RAW_GROUPS, [("DB_T2C", "db_080", "db_120", "ex300_db_120"), ("T1C", "t1c_080", "t1c_120", "ex300_t1c_120")], ["prior_net_ret_20d", "prior_max_runup_20d_hl"]),
        ("S61", s61, S61_GROUPS + ["s_20cm_3legs"], [("S61_EXEC", "net_ret_080", "net_ret_120", "ex300_120")], ["prior_net_ret_20d", "runup_20d_hl"]),
    ]
    for univ, df_all, sids, horizons, fcols in configs:
        for sid in sids:
            df_s = df_all[df_all["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])] if sid == "s_20cm_3legs" else df_all[df_all["strategy_id"] == sid]
            for pname, lo, hi in PERIODS:
                d = slice_period(df_s, lo, hi)
                for fcol in fcols:
                    b = pd.cut(d[fcol], bins=bins, labels=labels, right=True)
                    for hname, c080, c120, cex in horizons:
                        for lb in labels:
                            m_mask = (b == lb).to_numpy(bool)
                            met = calc_d15_metrics(d.loc[m_mask], c080, c120, cex, rest=d.loc[~m_mask])
                            rows.append({"universe": univ, "strategy_id": sid, "horizon": hname, "period": pname, "feature": fcol, "bin": lb, **met})
    out = pd.DataFrame(rows)
    out.to_csv(W5_DIR / "w5_t2_probA_surge20_nonlinear.csv", index=False)
    return out


def run_t3_probA_split(raw: pd.DataFrame, s61: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    configs = [
        ("RAW", raw, RAW_GROUPS, [("DB_T2C", "db_080", "db_120", "ex300_db_120"), ("T1C", "t1c_080", "t1c_120", "ex300_t1c_120")], "prior_max_runup_20d_hl"),
        ("S61", s61, S61_GROUPS + ["s_20cm_3legs"], [("S61_EXEC", "net_ret_080", "net_ret_120", "ex300_120")], "runup_20d_hl"),
    ]
    for univ, df_all, sids, horizons, rcol in configs:
        for sid in sids:
            df_s = df_all[df_all["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])] if sid == "s_20cm_3legs" else df_all[df_all["strategy_id"] == sid]
            for pname, lo, hi in PERIODS:
                d = slice_period(df_s, lo, hi)
                surge_defs = [
                    ("net20_ge20", d["prior_net_ret_20d"] >= 0.20),
                    ("net20_ge35", d["prior_net_ret_20d"] >= 0.35),
                    ("runup20_ge20", d[rcol] >= 0.20),
                    ("runup20_ge35", d[rcol] >= 0.35),
                    ("runup20_lt20", d[rcol] < 0.20),
                ]
                dd_defs = [
                    ("ALL_DD", pd.Series(True, index=d.index)),
                    ("steady_dd20_gt_m10", d["dd20_hl"] > -0.10),
                    ("mild_dd20_m20_m10", (d["dd20_hl"] <= -0.10) & (d["dd20_hl"] > -0.20)),
                    ("crash_dd20_le_m20", d["dd20_hl"] <= -0.20),
                    ("deep_crash_dd20_le_m25", d["dd20_hl"] <= -0.25),
                ]
                for sg_lbl, sg_m in surge_defs:
                    for dd_lbl, dd_m in dd_defs:
                        m_mask = (sg_m & dd_m).to_numpy(bool)
                        for hname, c080, c120, cex in horizons:
                            met = calc_d15_metrics(d.loc[m_mask], c080, c120, cex, rest=d.loc[~m_mask])
                            rows.append({"universe": univ, "strategy_id": sid, "horizon": hname, "period": pname, "surge_group": sg_lbl, "dd20_group": dd_lbl, **met})
    out = pd.DataFrame(rows)
    out.to_csv(W5_DIR / "w5_t3_probA_surge_x_dd20_split.csv", index=False)
    return out


def run_t4_probB_stepup(raw: pd.DataFrame, s61: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    configs = [
        ("RAW", raw, RAW_GROUPS, [("DB_T2C", "db_080", "db_120", "ex300_db_120"), ("T1C", "t1c_080", "t1c_120", "ex300_t1c_120")]),
        ("S61", s61, S61_GROUPS + ["s_20cm_3legs"], [("S61_EXEC", "net_ret_080", "net_ret_120", "ex300_120")]),
    ]
    for univ, df_all, sids, horizons in configs:
        for sid in sids:
            df_s = df_all[df_all["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])] if sid == "s_20cm_3legs" else df_all[df_all["strategy_id"] == sid]
            for pname, lo, hi in PERIODS:
                d = slice_period(df_s, lo, hi)
                hz = d["prior_10d_has_zt"].fillna(False)
                pz = d["post_zt_cum_ret"]
                groups = [
                    ("no_prior_zt_10d", ~hz),
                    ("has_prior_zt_10d_ALL", hz),
                    ("stepup_gt_0pct", hz & (pz > 0.0)),
                    ("stepup_gt_5pct", hz & (pz > 0.05)),
                    ("stepup_gt_10pct", hz & (pz > 0.10)),
                    ("pullback_le_0pct", hz & (pz <= 0.0)),
                    ("deep_drop_lt_m10pct", hz & (pz < -0.10)),
                    ("bin_lt_m10", hz & (pz < -0.10)),
                    ("bin_m10_to_0", hz & (pz >= -0.10) & (pz <= 0.0)),
                    ("bin_0_to_p5", hz & (pz > 0.0) & (pz <= 0.05)),
                    ("bin_p5_to_p10", hz & (pz > 0.05) & (pz <= 0.10)),
                    ("bin_ge_p10", hz & (pz > 0.10)),
                ]
                for glbl, gm in groups:
                    m_mask = gm.to_numpy(bool)
                    for hname, c080, c120, cex in horizons:
                        met = calc_d15_metrics(d.loc[m_mask], c080, c120, cex, rest=d.loc[~m_mask])
                        rows.append({"universe": univ, "strategy_id": sid, "horizon": hname, "period": pname, "stepup_group": glbl, **met})
    out = pd.DataFrame(rows)
    out.to_csv(W5_DIR / "w5_t4_probB_stepup_10d.csv", index=False)
    return out


def run_t5_probB_abn(raw: pd.DataFrame, s61: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    configs = [
        ("RAW", raw, RAW_GROUPS, [("DB_T2C", "db_080", "db_120", "ex300_db_120"), ("T1C", "t1c_080", "t1c_120", "ex300_t1c_120")]),
        ("S61", s61, S61_GROUPS + ["s_20cm_3legs"], [("S61_EXEC", "net_ret_080", "net_ret_120", "ex300_120")]),
    ]
    for univ, df_all, sids, horizons in configs:
        for sid in sids:
            df_s = df_all[df_all["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])] if sid == "s_20cm_3legs" else df_all[df_all["strategy_id"] == sid]
            for pname, lo, hi in PERIODS:
                d = slice_period(df_s, lo, hi)
                hz = d["prior_10d_has_zt"].fillna(False)
                pz = d["post_zt_cum_ret"]
                sp = d["min_abn_space_sig"]
                sp_defs = [
                    ("ALL_SPACE", pd.Series(True, index=d.index)),
                    ("space_gt_25pct", sp > 25.0),
                    ("space_gt_20pct", sp > 20.0),
                    ("space_12_25pct", (sp > 12.0) & (sp <= 25.0)),
                    ("space_le_12pct", sp <= 12.0),
                    ("sp10_gt_20pct", d["sp10_sig"] > 20.0),
                    ("sp10_le_20pct", d["sp10_sig"] <= 20.0),
                ]
                st_defs = [
                    ("no_zt_10d", ~hz),
                    ("stepup_gt_0", hz & (pz > 0.0)),
                    ("stepup_gt_5", hz & (pz > 0.05)),
                    ("pullback_le_0", hz & (pz <= 0.0)),
                ]
                for spl, spm in sp_defs:
                    for stl, stm in st_defs:
                        m_mask = (spm & stm).to_numpy(bool)
                        rest_m = (spm & (~stm)).to_numpy(bool)
                        for hname, c080, c120, cex in horizons:
                            met = calc_d15_metrics(d.loc[m_mask], c080, c120, cex, rest=d.loc[rest_m])
                            rows.append({"universe": univ, "strategy_id": sid, "horizon": hname, "period": pname, "space_group": spl, "stepup_group": stl, **met})
    out = pd.DataFrame(rows)
    out.to_csv(W5_DIR / "w5_t5_probB_abn_space_controlled.csv", index=False)
    return out


def run_t6_probC_dd(raw: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("mb_5bin", "dd20_hl", [-10.0, -0.35, -0.25, -0.18, -0.10, 0.01], ["<-35%", "-35..-25%", "-25..-18%", "-18..-10%", "-10..0%"]),
        ("mb_5bin", "dd60_hl", [-10.0, -0.35, -0.25, -0.18, -0.10, 0.01], ["<-35%", "-35..-25%", "-25..-18%", "-18..-10%", "-10..0%"]),
        ("20cm_5bin", "dd20_hl", [-10.0, -0.45, -0.32, -0.22, -0.12, 0.01], ["<-45%", "-45..-32%", "-32..-22%", "-22..-12%", "-12..0%"]),
        ("20cm_5bin", "dd60_hl", [-10.0, -0.45, -0.32, -0.22, -0.12, 0.01], ["<-45%", "-45..-32%", "-32..-22%", "-22..-12%", "-12..0%"]),
        ("oh_5bin", "overhead_amt_ratio_20d", [-0.01, 0.25, 0.50, 0.70, 0.85, 1.01], ["<25%", "25-50%", "50-70%", "70-85%", ">=85%"]),
        ("oh_5bin", "overhead_amt_ratio_60d", [-0.01, 0.25, 0.50, 0.70, 0.85, 1.01], ["<25%", "25-50%", "50-70%", "70-85%", ">=85%"]),
    ]
    rows: list[dict[str, Any]] = []
    for sid in RAW_GROUPS:
        df_s = raw[raw["strategy_id"] == sid]
        for pname, lo, hi in PERIODS:
            d = slice_period(df_s, lo, hi)
            for sch, fcol, bins, labels in specs:
                if (sch == "20cm_5bin" and sid != "raw_20cm_1b") or (sch == "mb_5bin" and sid == "raw_20cm_1b"):
                    continue
                b = pd.cut(d[fcol], bins=bins, labels=labels, right=True)
                for hname, c080, c120, cex in [("DB_T2C", "db_080", "db_120", "ex300_db_120"), ("T1C", "t1c_080", "t1c_120", "ex300_t1c_120")]:
                    for lb in labels:
                        m_mask = (b == lb).to_numpy(bool)
                        met = calc_d15_metrics(d.loc[m_mask], c080, c120, cex, rest=d.loc[~m_mask])
                        rows.append({"strategy_id": sid, "horizon": hname, "period": pname, "scheme": sch, "feature": fcol, "bin": lb, **met})
    out = pd.DataFrame(rows)
    out.to_csv(W5_DIR / "w5_t6_probC_raw_dd20_dd60_overhead.csv", index=False)
    return out


if __name__ == "__main__":
    raw = pd.read_parquet(RAW_PQ)
    s61 = pd.read_parquet(S61_EN_PQ)
    print(f"Loaded RAW={len(raw)} rows, S61={len(s61)} rows")
    t1 = run_t1_baseline(raw, s61)
    t2 = run_t2_probA_surge(raw, s61)
    t3 = run_t3_probA_split(raw, s61)
    t4 = run_t4_probB_stepup(raw, s61)
    t5 = run_t5_probB_abn(raw, s61)
    t6 = run_t6_probC_dd(raw)
    print("All 6 CSV tables generated:", len(t1), len(t2), len(t3), len(t4), len(t5), len(t6))
