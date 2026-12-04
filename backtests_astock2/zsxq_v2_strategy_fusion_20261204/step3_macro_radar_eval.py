#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Task 3: Market-Wide Macro, Sentiment, Crowding & Negative-Divergence Radar Evaluation."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import fusion_common as fc  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_macro_daily_table(cutoff: str = "2026-12-03") -> pd.DataFrame:
    """Build strictly causal (T EOD -> T+1 open) daily macro & market-structure table."""
    mkt, _ = fc.build_zsxq_post_derived(cutoff)
    th = fc.load_theme_panel(cutoff)

    sw2 = th[th["theme_layer"] == "SW2"]
    sub = th[th["theme_layer"] == "SUB_THEME"]
    top3_sw2 = sw2.groupby("trade_date")["eod_sov_pct"].apply(lambda s: float(s.nlargest(3).sum())).rename("top3_sov_sw2")
    top3_sub = sub.groupby("trade_date")["eod_sov_pct"].apply(lambda s: float(s.nlargest(3).sum())).rename("top3_sov_sub")

    hot_eod = th[(th["eod_all_z60"] >= 1.0) & (th["eod_indep_cnt"] >= 5)]
    eod_nd = hot_eod.groupby("trade_date").apply(
        lambda g: float((g["theme_r1"] < 0).mean()) if len(g) >= 2 else np.nan, include_groups=False
    ).rename("eod_neg_div_rate")

    hot_pre = th[(th["preopen_z60"] >= 1.0) & (th["preopen_indep_cnt"] >= 3)]
    pre_nd = hot_pre.groupby("trade_date").apply(
        lambda g: float((g["theme_r1"] < 0).mean()) if len(g) >= 2 else np.nan, include_groups=False
    ).rename("pre_neg_div_rate")

    q3_cnt = th[th["zsxq_quadrant"] == "Z_Q3_FakeNoise"].groupby("trade_date").size().rename("q3_theme_cnt")
    q1_cnt = th[th["zsxq_quadrant"] == "Z_Q1_Resonance"].groupby("trade_date").size().rename("q1_theme_cnt")

    df = mkt.merge(top3_sw2, on="trade_date", how="left").merge(top3_sub, on="trade_date", how="left")
    df = df.merge(eod_nd, on="trade_date", how="left").merge(pre_nd, on="trade_date", how="left")
    df = df.merge(q3_cnt, on="trade_date", how="left").merge(q1_cnt, on="trade_date", how="left")
    df = df.sort_values("trade_date").reset_index(drop=True)

    df["q3_theme_cnt"] = df["q3_theme_cnt"].fillna(0.0)
    df["q1_theme_cnt"] = df["q1_theme_cnt"].fillna(0.0)
    df["risk_alert_share_5d"] = df["mkt_risk_alert_share"].rolling(5, min_periods=1).mean()
    df["stock_risk_share_5d"] = df["mkt_stock_risk_share"].rolling(5, min_periods=1).mean()
    df["policy_macro_z60_5d"] = df["mkt_policy_macro_z60"].rolling(5, min_periods=1).mean()
    df["top3_sov_sub_5d"] = df["top3_sov_sub"].rolling(5, min_periods=1).mean()
    df["top3_sov_sw2_5d"] = df["top3_sov_sw2"].rolling(5, min_periods=1).mean()
    df["eod_neg_div_3d"] = df["eod_neg_div_rate"].rolling(3, min_periods=1).mean()
    df["pre_neg_div_3d"] = df["pre_neg_div_rate"].rolling(3, min_periods=1).mean()
    return df


def evaluate_macro_radar(df_mac: pd.DataFrame, cutoff: str = "2026-12-03") -> pd.DataFrame:
    """Evaluate IS-frozen Q75 vs Q25 spreads & Spearman correlations across 4 major A-share indices."""
    bench = fc.load_bench_indices(cutoff)
    indicators = [
        ("risk_alert_share_5d", "全市场风险警示占比(5d)"),
        ("mkt_risk_alert_share", "全市场风险警示占比(1d)"),
        ("policy_macro_z60_5d", "政策宏观爆发密度(5d Z60)"),
        ("mkt_policy_macro_z60", "政策宏观爆发密度(1d Z60)"),
        ("top3_sov_sub_5d", "买方注意力集中度-子题材Top3(5d)"),
        ("top3_sov_sw2_5d", "买方注意力集中度-申万Top3(5d)"),
        ("eod_neg_div_rate", "利好不涨负面背离率(EOD 1d)"),
        ("eod_neg_div_3d", "利好不涨负面背离率(EOD 3d)"),
        ("pre_neg_div_rate", "盘前利好收跌背离率(Pre 1d)"),
    ]
    idx_names = {
        "sh000300": "沪深300",
        "sh000905": "中证500",
        "sh000852": "中证1000",
        "sz399006": "创业板指",
    }

    rows = []
    for idx_c, idx_nm in idx_names.items():
        b = bench[idx_c].copy()
        op1 = b["open"].shift(-1).to_numpy(np.float64)
        cl = b["close"].to_numpy(np.float64)
        b["r5"] = b["close"].shift(-5) / b["open"].shift(-1) - 1.0
        b["r10"] = b["close"].shift(-10) / b["open"].shift(-1) - 1.0
        b["r20"] = b["close"].shift(-20) / b["open"].shift(-1) - 1.0
        dd10 = np.full(len(b), np.nan)
        dd20 = np.full(len(b), np.nan)
        for i in range(len(b) - 21):
            if np.isfinite(op1[i]) and op1[i] > 0:
                dd10[i] = float(np.min(cl[i + 1 : i + 11]) / op1[i] - 1.0)
                dd20[i] = float(np.min(cl[i + 1 : i + 21]) / op1[i] - 1.0)
        b["dd10"] = dd10
        b["dd20"] = dd20

        m = df_mac.merge(b[["trade_date", "r5", "r10", "r20", "dd10", "dd20"]], on="trade_date", how="inner")
        # Add strictly PIT trailing 60-day rolling percentile ranks for each indicator
        for ind_col, _ in indicators:
            m[f"{ind_col}_rk60"] = m[ind_col].rolling(60, min_periods=20).rank(pct=True)

        m_is = m[(m["trade_date"] >= "2025-03-03") & (m["trade_date"] <= fc.IS_HI)].copy()
        m_oos = m[(m["trade_date"] >= fc.OOS_LO) & (m["trade_date"] <= cutoff)].copy()

        for ind_col, ind_desc in indicators:
            is_vals = m_is[ind_col].dropna()
            if len(is_vals) < 30:
                continue
            q25 = float(is_vals.quantile(0.25))
            q75 = float(is_vals.quantile(0.75))
            rk_col = f"{ind_col}_rk60"
            for q_mode in ("IS_STATIC_Q", "PIT_ROLL60_Q"):
                for sp_nm, sp_df in [("IS", m_is), ("OOS", m_oos)]:
                    if q_mode == "IS_STATIC_Q":
                        hi = sp_df[sp_df[ind_col] >= q75]
                        lo = sp_df[sp_df[ind_col] <= q25]
                    else:
                        hi = sp_df[sp_df[rk_col] >= 0.75]
                        lo = sp_df[sp_df[rk_col] <= 0.25]
                    for h_col in ("r5", "r10", "r20"):
                        hi_v = hi[h_col].dropna()
                        lo_v = lo[h_col].dropna()
                        all_sub = sp_df[[ind_col, h_col]].dropna()
                        sp_corr = float(all_sub[ind_col].corr(all_sub[h_col], method="spearman")) if len(all_sub) >= 10 else np.nan
                        dd_col = "dd10" if h_col in ("r5", "r10") else "dd20"
                        dd_thr = -0.03 if h_col in ("r5", "r10") else -0.05
                        hi_dd = hi[dd_col].dropna()
                        lo_dd = lo[dd_col].dropna()
                        rows.append({
                            "quantile_mode": q_mode,
                            "index_code": idx_c, "index_name": idx_nm,
                            "indicator": ind_col, "indicator_desc": ind_desc,
                            "split": sp_nm, "horizon": h_col,
                            "is_q25": round(q25, 4) if q_mode == "IS_STATIC_Q" else 0.25,
                            "is_q75": round(q75, 4) if q_mode == "IS_STATIC_Q" else 0.75,
                            "n_high": int(len(hi_v)), "n_low": int(len(lo_v)),
                            "high_ret_pct": round(float(hi_v.mean() * 100.0), 3) if len(hi_v) else np.nan,
                            "low_ret_pct": round(float(lo_v.mean() * 100.0), 3) if len(lo_v) else np.nan,
                            "spread_hi_minus_lo_pp": round(float((hi_v.mean() - lo_v.mean()) * 100.0), 3) if (len(hi_v) and len(lo_v)) else np.nan,
                            "spearman_rho": round(sp_corr, 3) if np.isfinite(sp_corr) else np.nan,
                            "high_dd_mean_pct": round(float(hi_dd.mean() * 100.0), 2) if len(hi_dd) else np.nan,
                            "low_dd_mean_pct": round(float(lo_dd.mean() * 100.0), 2) if len(lo_dd) else np.nan,
                            "high_dd_warn_prob_pct": round(float((hi_dd <= dd_thr).mean() * 100.0), 1) if len(hi_dd) else np.nan,
                            "low_dd_warn_prob_pct": round(float((lo_dd <= dd_thr).mean() * 100.0), 1) if len(lo_dd) else np.nan,
                        })
    return pd.DataFrame(rows)


def run_step3(cutoff: str = "2026-12-03", save_outputs: bool = True) -> dict[str, Any]:
    t0 = time.time()
    df_mac = build_macro_daily_table(cutoff)
    tag = cutoff.replace("-", "")
    df_mac.to_parquet(fc.CACHE_DIR / f"macro_daily_{tag}.parquet", index=False, compression="zstd")
    if not save_outputs:
        return {"rows": len(df_mac), "elapsed": round(time.time() - t0, 2)}
    df_eval = evaluate_macro_radar(df_mac, cutoff)
    df_eval.to_csv(WORK_DIR / "macro_radar_eval.csv", index=False)
    return {"eval_df": df_eval, "elapsed": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-03")
    args = ap.parse_args()
    res = run_step3(args.cutoff, save_outputs=True)
    df = res["eval_df"]
    print(f"=== TASK 3 MACRO RADAR EVAL ({len(df)} rows, {res['elapsed']}s) ===")
    sub = df[(df["horizon"] == "r20") & (df["indicator"].isin(["risk_alert_share_5d", "policy_macro_z60_5d", "top3_sov_sub_5d", "eod_neg_div_3d"]))]
    cols = ["quantile_mode", "index_name", "indicator", "split", "n_high", "n_low", "high_ret_pct", "low_ret_pct", "spread_hi_minus_lo_pp", "spearman_rho", "high_dd_warn_prob_pct", "low_dd_warn_prob_pct"]
    print(sub[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
