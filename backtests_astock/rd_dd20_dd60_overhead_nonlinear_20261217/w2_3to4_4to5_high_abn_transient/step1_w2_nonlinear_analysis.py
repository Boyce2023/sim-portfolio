#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_w2_nonlinear_analysis.py — W2 nonlinear dd20/dd30/dd60 & overhead analysis for 3to4/4to5/high/abn12/fangong + 4 transients."""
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
import pyarrow.parquet as pq
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_DIR = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
FEAT_PQ = RD_DIR / "s61_overhead_features_all.parquet"
ABN_PQ = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4c_switches_and_regimes/_cache/abn_combo_v3_nosw.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
OUT_DIR = RD_DIR / "w2_3to4_4to5_high_abn_transient"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEAT_COLS = [
    "strategy_id", "is_transient", "in_active_window", "sig_date", "buy_date", "exit_date",
    "code6", "name", "mkt", "gross_ret", "net_ret_080", "net_ret_120", "mkt_t1_T", "legs_codes",
    "ws_date", "curr_wave_len", "sig_streak_actual",
    "prior_max_runup_20d", "prior_max_runup_hl_20d", "prior_zt_cnt_20d", "prior_max_streak_20d",
    "prior_peak_dd_20d", "std20_ex_wave_runup", "std20_ex_wave_zt_cnt",
    "sp10_sig", "sp30_sig", "min_abn_space_sig", "orig_score", "orig_tier",
    "ws_close_qfq", "ws_float_mv_yi", "ws_real_free_mcap_yi",
    "dd10_hl", "dd20_hl", "dd20_cc", "pos20_hl", "pos20_cc",
    "dd30_hl", "dd30_cc", "pos30_hl", "pos30_cc",
    "dd60_hl", "dd60_cc", "pos60_hl", "pos60_cc",
    "dd250_hl", "dd250_cc", "pos250_hl", "pos250_cc", "pos750_ws",
    "runup_20d_hl", "runup_30d_hl", "runup_60d_hl",
    "zt_cnt_20d", "zt_cnt_30d", "zt_cnt_60d",
    "days_since_peak_20d", "days_since_peak_30d", "days_since_peak_60d",
    "overhead_amt_ratio_20d", "overhead_amt_ratio_30d", "overhead_amt_ratio_60d",
    "overhead_amt_ratio_close_20d", "overhead_amt_ratio_close_60d",
    "overhead_turn_20d", "overhead_turn_60d",
    "overhead_real_turn_20d", "overhead_real_turn_60d",
    "overhead_vwap_gap_20d", "overhead_vwap_gap_60d",
    "post_peak_overhead_ratio_20d", "post_peak_overhead_ratio_60d",
    "dd20_hl_worstleg", "dd60_hl_worstleg", "overhead_amt_ratio_20d_maxleg", "overhead_amt_ratio_60d_maxleg",
    "runup_20d_hl_maxleg",
]

DD_BINS = [-10.0, -0.35, -0.25, -0.18, -0.10, 0.01]
DD_LABELS = ["B5_lt_m35", "B4_m35_m25", "B3_m25_m18", "B2_m18_m10", "B1_0_m10"]
DD_ORDER = ["ALL", "B1_0_m10", "B2_m18_m10", "B3_m25_m18", "B4_m35_m25", "B5_lt_m35"]

OH_BINS = [-0.01, 0.25, 0.50, 0.75, 0.95, 1.01]
OH_LABELS = ["OH1_0_25", "OH2_25_50", "OH3_50_75", "OH4_75_95", "OH5_95_100"]

RT_BINS = [-0.01, 0.5, 1.5, 3.0, 9999.0]
RT_LABELS = ["RT1_lt0.5x", "RT2_0.5_1.5x", "RT3_1.5_3.0x", "RT4_ge3.0x"]

DSP20_BINS = [-1, 2, 7, 13, 25]
DSP20_LABELS = ["D1_0_2d", "D2_3_7d", "D3_8_13d", "D4_14_19d"]

DSP60_BINS = [-1, 5, 15, 30, 45, 65]
DSP60_LABELS = ["D1_0_5d", "D2_6_15d", "D3_16_30d", "D4_31_45d", "D5_46_59d"]


def calc_metrics(sub: pd.DataFrame, rest: pd.DataFrame | None = None, base: pd.DataFrame | None = None) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {
            "N": 0, "small_N": True, "WR_120": np.nan, "WR_080": np.nan,
            "avg_080": np.nan, "avg_120": np.nan, "med_120": np.nan,
            "payoff_ratio": np.nan, "profit_factor": np.nan, "L8_rate": np.nan,
            "p_welch_rest": np.nan, "p_mw_rest": np.nan, "p_welch_b1": np.nan, "p_mw_b1": np.nan,
        }
    r120 = sub["net_ret_120"].to_numpy(float)
    r080 = sub["net_ret_080"].to_numpy(float)
    wins = r120[r120 > 0]
    losses = r120[r120 <= 0]
    payoff = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-12) else (np.inf if len(losses) == 0 else 0.0)
    pf = float(np.sum(wins) / abs(np.sum(losses))) if (len(losses) > 0 and abs(np.sum(losses)) > 1e-12) else (np.inf if len(wins) > 0 else 0.0)

    def _pvals(other: pd.DataFrame | None) -> tuple[float, float]:
        if other is None or len(other) < 2 or n < 2:
            return np.nan, np.nan
        ro = other["net_ret_120"].to_numpy(float)
        _, pw = stats.ttest_ind(r120, ro, equal_var=False)
        try:
            _, pm = stats.mannwhitneyu(r120, ro, alternative="two-sided")
        except Exception:
            pm = np.nan
        return float(pw), float(pm)

    pw_r, pm_r = _pvals(rest)
    pw_b, pm_b = _pvals(base)
    return {
        "N": int(n),
        "small_N": bool(n < 15),
        "WR_120": round(float(np.mean(r120 > 0) * 100.0), 2),
        "WR_080": round(float(np.mean(r080 > 0) * 100.0), 2),
        "avg_080": round(float(np.mean(r080) * 100.0), 3),
        "avg_120": round(float(np.mean(r120) * 100.0), 3),
        "med_120": round(float(np.median(r120) * 100.0), 3),
        "payoff_ratio": round(payoff, 3) if np.isfinite(payoff) else 99.9,
        "profit_factor": round(pf, 3) if np.isfinite(pf) else 99.9,
        "L8_rate": round(float(np.mean(r120 <= -0.08) * 100.0), 2),
        "p_welch_rest": round(pw_r, 4) if np.isfinite(pw_r) else np.nan,
        "p_mw_rest": round(pm_r, 4) if np.isfinite(pm_r) else np.nan,
        "p_welch_b1": round(pw_b, 4) if np.isfinite(pw_b) else np.nan,
        "p_mw_b1": round(pm_b, 4) if np.isfinite(pm_b) else np.nan,
    }


def enrich_abn_sig_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach leg (S4_Pure/C3_A14) and strictly causal sig_date dd20/dd60/overhead for s_abn12 & s_high."""
    abn_raw = pd.read_parquet(ABN_PQ, columns=["code6", "sig_date", "buy_date", "leg", "exit_reason"])
    abn_raw["code6"] = abn_raw["code6"].astype(str).str.zfill(6)
    abn_raw["sig_date"] = abn_raw["sig_date"].astype(str).str[:10]
    abn_raw["buy_date"] = abn_raw["buy_date"].astype(str).str[:10]
    leg_map = {(r.code6, r.buy_date): str(r.leg) for r in abn_raw.itertuples(index=False)}

    target_sids = {"s_abn12", "s_abn12_ge13T", "s_high"}
    sub = df[df["strategy_id"].isin(target_sids)]
    codes = sorted(sub["code6"].astype(str).str.zfill(6).unique().tolist())
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "adj_close", "qfq_factor", "amt_yi", "real_free_mcap_yi"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")
    by_c = {}
    for c6, g in sfc.groupby("code6", sort=False):
        qf = g["qfq_factor"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        ac = np.where(g["adj_close"].to_numpy(float) > 0, g["adj_close"].to_numpy(float), cl / np.where(qf > 0, qf, 1.0))
        ao = g["open"].to_numpy(float) / np.where(qf > 0, qf, 1.0)
        ah = g["high"].to_numpy(float) / np.where(qf > 0, qf, 1.0)
        al = g["low"].to_numpy(float) / np.where(qf > 0, qf, 1.0)
        dts = g["date"].tolist()
        by_c[c6] = {
            "dts": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "ac": ac, "ap": (ao + ah + al + ac) * 0.25, "ah": ah, "amt": g["amt_yi"].fillna(0.0).to_numpy(float),
        }

    legs, dd20_s, dd30_s, dd60_s, oh20_s, oh60_s, dsp20_s = [], [], [], [], [], [], []
    for r in df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        bd = str(r.buy_date)[:10]
        sd = str(r.sig_date)[:10]
        legs.append(leg_map.get((c6, bd), "") if r.strategy_id in ("s_abn12", "s_abn12_ge13T") else "")
        if r.strategy_id not in target_sids or c6 not in by_c or sd not in by_c[c6]["d2i"]:
            dd20_s.append(np.nan); dd30_s.append(np.nan); dd60_s.append(np.nan)
            oh20_s.append(np.nan); oh60_s.append(np.nan); dsp20_s.append(np.nan)
            continue
        st = by_c[c6]
        idx = st["d2i"][sd]
        sc_c = float(st["ac"][idx])
        vals = {}
        for w in (20, 30, 60):
            lo = max(0, idx - w + 1)
            ah_w = st["ah"][lo : idx + 1]
            ap_w = st["ap"][lo : idx + 1]
            amt_w = st["amt"][lo : idx + 1]
            hi_w = float(np.max(ah_w))
            vals[f"dd{w}"] = float(sc_c / hi_w - 1.0) if hi_w > 0 else np.nan
            tot = float(np.sum(amt_w))
            vals[f"oh{w}"] = float(np.sum(amt_w[ap_w > sc_c]) / tot) if tot > 1e-9 else 0.0
            if w == 20:
                pk_rel = int(np.where(ah_w >= hi_w - 1e-12)[0][-1])
                vals["dsp20"] = int((len(ah_w) - 1) - pk_rel)
        dd20_s.append(vals["dd20"]); dd30_s.append(vals["dd30"]); dd60_s.append(vals["dd60"])
        oh20_s.append(vals["oh20"]); oh60_s.append(vals["oh60"]); dsp20_s.append(vals["dsp20"])

    out = df.copy()
    out["abn_leg"] = legs
    out["dd20_hl_sig"] = dd20_s
    out["dd30_hl_sig"] = dd30_s
    out["dd60_hl_sig"] = dd60_s
    out["overhead_amt_ratio_20d_sig"] = oh20_s
    out["overhead_amt_ratio_60d_sig"] = oh60_s
    out["days_since_peak_20d_sig"] = dsp20_s
    return out


def build_bucket_table(
    df: pd.DataFrame, sids: list[str], features: list[tuple[str, list[float], list[str], list[str]]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sid in sids:
        sdf = df[df["strategy_id"] == sid].copy()
        if sdf.empty:
            continue
        periods = [
            ("ALL", sdf),
            ("IS_21_24", sdf[sdf["buy_date"] < "2025-01-01"]),
            ("OOS_25_26", sdf[sdf["buy_date"] >= "2025-01-01"]),
            ("Y2026", sdf[sdf["buy_date"] >= "2026-01-01"]),
        ]
        for pname, pdf in periods:
            if pdf.empty:
                continue
            for feat, bins, labels, order in features:
                valid = pdf[pdf[feat].notna()].copy()
                if valid.empty:
                    continue
                valid["_blk"] = pd.cut(valid[feat], bins=bins, labels=labels, right=False).astype(str)
                base_lbl = order[1]
                base_df = valid[valid["_blk"] == base_lbl]
                for blk in order:
                    if blk == "ALL":
                        sub, rest, b_comp = valid, None, None
                    else:
                        sub = valid[valid["_blk"] == blk]
                        rest = valid[valid["_blk"] != blk]
                        b_comp = base_df if blk != base_lbl else None
                    m = calc_metrics(sub, rest=rest, base=b_comp)
                    rows.append({
                        "strategy_id": sid, "period": pname, "feature": feat,
                        "bucket": blk, **m,
                    })
    return pd.DataFrame(rows)


def build_interactions(df: pd.DataFrame) -> pd.DataFrame:
    sids = ["s_3to4", "s_4to5", "s_high", "s_abn12", "s_abn12_ge13T", "s_fangong_legs"]
    rows: list[dict[str, Any]] = []
    for sid in sids:
        sdf = df[df["strategy_id"] == sid].copy()
        periods = [
            ("ALL", sdf),
            ("IS_21_24", sdf[sdf["buy_date"] < "2025-01-01"]),
            ("OOS_25_26", sdf[sdf["buy_date"] >= "2025-01-01"]),
        ]
        for pname, pdf in periods:
            if pdf.empty:
                continue
            # 1) runup_20d_hl >= 30% vs < 30%  x  dd20_hl <= -18% vs > -18%
            r30 = np.where(pdf["runup_20d_hl"] >= 0.30, "Runup20_ge30", "Runup20_lt30")
            d18 = np.where(pdf["dd20_hl"] <= -0.18, "DD20_le_m18", "DD20_gt_m18")
            # 2) runup_20d_hl >= 30% vs < 30%  x  dd20_hl <= -25% vs > -25%
            d25 = np.where(pdf["dd20_hl"] <= -0.25, "DD20_le_m25", "DD20_gt_m25")
            # 3) runup_60d_hl >= 50% vs < 50%  x  dd60_hl <= -25% vs > -25%
            r60 = np.where(pdf["runup_60d_hl"] >= 0.50, "Runup60_ge50", "Runup60_lt50")
            d60_25 = np.where(pdf["dd60_hl"] <= -0.25, "DD60_le_m25", "DD60_gt_m25")
            # 4) zt_cnt_20d (0 vs 1 vs >=2) x dd20_hl <= -18% vs > -18%
            zt_g = np.where(pdf["zt_cnt_20d"] == 0, "ZT20_0", np.where(pdf["zt_cnt_20d"] == 1, "ZT20_1", "ZT20_ge2"))
            # 5) overhead_amt_ratio_20d >= 0.65 vs < 0.65 x runup_20d_hl >= 30%
            oh65 = np.where(pdf["overhead_amt_ratio_20d"] >= 0.65, "OH20_ge65", "OH20_lt65")

            combos = [
                ("runup20_30_x_dd20_18", r30, d18),
                ("runup20_30_x_dd20_25", r30, d25),
                ("runup60_50_x_dd60_25", r60, d60_25),
                ("zt20_x_dd20_18", zt_g, d18),
                ("runup20_30_x_oh20_65", r30, oh65),
            ]
            for cname, g1, g2 in combos:
                tmp = pdf.copy()
                tmp["_g1"], tmp["_g2"] = g1, g2
                for (k1, k2), sub in tmp.groupby(["_g1", "_g2"], sort=True):
                    rest = tmp[~((tmp["_g1"] == k1) & (tmp["_g2"] == k2))]
                    m = calc_metrics(sub, rest=rest)
                    rows.append({
                        "strategy_id": sid, "period": pname, "interaction": cname,
                        "dim1": k1, "dim2": k2, **m,
                    })
    return pd.DataFrame(rows)


def analyze_transients(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly active-window only for the 4 transient strategies; zero 5Y/M2 tests."""
    specs = [
        ("s_5ban", "2026-07+ [1.3T,2.2T)", True),
        ("s_duli_20cm", "2026-07+ >=1.7T+L6b", True),
        ("s_duli_20cm_nosw", "2026-07+ NoSwitch_Ref", True),
        ("s_duli_4b", "2026-10+ [1.30T,1.85T]", True),
        ("s_duli_kayidong", "2026-10+ [1.3T,2.2T)", True),
    ]
    stat_rows: list[dict[str, Any]] = []
    trade_dfs: list[pd.DataFrame] = []
    for sid, win_lbl, act_only in specs:
        sub = df[(df["strategy_id"] == sid) & (df["in_active_window"] == act_only)].copy()
        sub["active_window_label"] = win_lbl
        trade_dfs.append(sub)
        m_all = calc_metrics(sub)
        stat_rows.append({"strategy_id": sid, "active_window": win_lbl, "feature": "ALL", "bucket": "ALL", **m_all})
        for feat in ("dd20_hl", "dd60_hl"):
            sub["_blk"] = pd.cut(sub[feat], bins=DD_BINS, labels=DD_LABELS, right=False).astype(str)
            for blk in DD_LABELS:
                ss = sub[sub["_blk"] == blk]
                if ss.empty:
                    continue
                m = calc_metrics(ss, rest=sub[sub["_blk"] != blk])
                stat_rows.append({"strategy_id": sid, "active_window": win_lbl, "feature": feat, "bucket": blk, **m})
        # Also binary split at dd20_hl <= -0.18 / -0.25 and dd60_hl <= -0.25
        for feat, thr in (("dd20_hl", -0.18), ("dd20_hl", -0.25), ("dd60_hl", -0.25), ("overhead_amt_ratio_20d", 0.65)):
            for side, cond in ((f"<={thr}", sub[feat] <= thr), (f">{thr}", sub[feat] > thr)):
                ss = sub[cond]
                if ss.empty:
                    continue
                m = calc_metrics(ss, rest=sub[~cond])
                stat_rows.append({"strategy_id": sid, "active_window": win_lbl, "feature": f"split_{feat}", "bucket": side, **m})

    t_out = pd.concat(trade_dfs, ignore_index=True)[[
        "strategy_id", "active_window_label", "sig_date", "buy_date", "exit_date", "code6", "name",
        "ws_date", "gross_ret", "net_ret_080", "net_ret_120", "dd20_hl", "dd30_hl", "dd60_hl",
        "runup_20d_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "days_since_peak_20d", "orig_score",
    ]]
    return pd.DataFrame(stat_rows), t_out


def main() -> None:
    df = pd.read_parquet(FEAT_PQ, columns=FEAT_COLS)
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df = enrich_abn_sig_features(df)

    perm_sids = ["s_3to4", "s_4to5", "s_high", "s_abn12", "s_abn12_ge13T", "s_fangong", "s_fangong_legs"]
    dd_feats = [
        ("dd20_hl", DD_BINS, DD_LABELS, DD_ORDER),
        ("dd30_hl", DD_BINS, DD_LABELS, DD_ORDER),
        ("dd60_hl", DD_BINS, DD_LABELS, DD_ORDER),
    ]
    dd_tbl = build_bucket_table(df, perm_sids, dd_feats)

    # Add sig_date dd for s_abn12, s_abn12_ge13T, s_high
    sig_dd_feats = [
        ("dd20_hl_sig", DD_BINS, DD_LABELS, DD_ORDER),
        ("dd30_hl_sig", DD_BINS, DD_LABELS, DD_ORDER),
        ("dd60_hl_sig", DD_BINS, DD_LABELS, DD_ORDER),
    ]
    sig_dd_tbl = build_bucket_table(df, ["s_abn12", "s_abn12_ge13T", "s_high"], sig_dd_feats)
    dd_all = pd.concat([dd_tbl, sig_dd_tbl], ignore_index=True)
    dd_all.to_csv(OUT_DIR / "w2_dd_5bucket_is_oos.csv", index=False)

    oh_feats = [
        ("overhead_amt_ratio_20d", OH_BINS, OH_LABELS, ["ALL"] + OH_LABELS),
        ("overhead_amt_ratio_60d", OH_BINS, OH_LABELS, ["ALL"] + OH_LABELS),
        ("overhead_real_turn_20d", RT_BINS, RT_LABELS, ["ALL"] + RT_LABELS),
        ("overhead_real_turn_60d", RT_BINS, RT_LABELS, ["ALL"] + RT_LABELS),
        ("days_since_peak_20d", DSP20_BINS, DSP20_LABELS, ["ALL"] + DSP20_LABELS),
        ("days_since_peak_60d", DSP60_BINS, DSP60_LABELS, ["ALL"] + DSP60_LABELS),
        ("post_peak_overhead_ratio_20d", OH_BINS, OH_LABELS, ["ALL"] + OH_LABELS),
        ("post_peak_overhead_ratio_60d", OH_BINS, OH_LABELS, ["ALL"] + OH_LABELS),
    ]
    oh_tbl = build_bucket_table(df, perm_sids, oh_feats)
    oh_sig_tbl = build_bucket_table(df, ["s_abn12", "s_abn12_ge13T"], [
        ("overhead_amt_ratio_20d_sig", OH_BINS, OH_LABELS, ["ALL"] + OH_LABELS),
        ("overhead_amt_ratio_60d_sig", OH_BINS, OH_LABELS, ["ALL"] + OH_LABELS),
    ])
    pd.concat([oh_tbl, oh_sig_tbl], ignore_index=True).to_csv(OUT_DIR / "w2_overhead_freshness_is_oos.csv", index=False)

    inter_tbl = build_interactions(df)
    inter_tbl.to_csv(OUT_DIR / "w2_interaction_surge_x_dd.csv", index=False)

    tr_stats, tr_trades = analyze_transients(df)
    tr_stats.to_csv(OUT_DIR / "w2_transient_4strats_dd_stats.csv", index=False)
    tr_trades.to_csv(OUT_DIR / "w2_transient_4strats_trades.csv", index=False)

    # Also save s_abn12 leg-split (S4_Pure vs C3_A14) summary
    abn_sub = df[df["strategy_id"].isin(["s_abn12", "s_abn12_ge13T"])].copy()
    abn_leg_rows = []
    for sid in ("s_abn12", "s_abn12_ge13T"):
        for leg in ("S4_Pure", "C3_A14"):
            g = abn_sub[(abn_sub["strategy_id"] == sid) & (abn_sub["abn_leg"] == leg)]
            for pname, pg in (("ALL", g), ("IS_21_24", g[g["buy_date"] < "2025-01-01"]), ("OOS_25_26", g[g["buy_date"] >= "2025-01-01"])):
                if pg.empty:
                    continue
                for feat in ("dd20_hl", "dd60_hl", "dd20_hl_sig", "dd60_hl_sig"):
                    pg_c = pg[pg[feat].notna()].copy()
                    pg_c["_blk"] = pd.cut(pg_c[feat], bins=DD_BINS, labels=DD_LABELS, right=False).astype(str)
                    for blk in ["ALL"] + DD_LABELS:
                        ss = pg_c if blk == "ALL" else pg_c[pg_c["_blk"] == blk]
                        if ss.empty:
                            continue
                        m = calc_metrics(ss, rest=(None if blk == "ALL" else pg_c[pg_c["_blk"] != blk]))
                        abn_leg_rows.append({"strategy_id": sid, "leg": leg, "period": pname, "feature": feat, "bucket": blk, **m})
    pd.DataFrame(abn_leg_rows).to_csv(OUT_DIR / "w2_abn12_leg_split_dd.csv", index=False)

    print("W2 step1 completed. Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
