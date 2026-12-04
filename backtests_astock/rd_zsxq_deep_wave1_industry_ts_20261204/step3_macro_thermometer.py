#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_macro_thermometer.py — Test macro ZSXQ thermometers on breadth, promo, CSI300/1000, and V25.0 drawdown avoidance (complementing RD049)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204")
sys.path.insert(0, str(OUT_DIR))
from _lib import CACHE_DIR, SIM, load_index_series

V25_TRADES_PKL = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/stage2_trades_030.pkl"
V25_MERGED_JSON = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/step4_merged_results.json"


def build_forward_targets(panel: pd.DataFrame, cal_dates: list[str]) -> pd.DataFrame:
    """Compute day-T, T..T+2 (3d), T..T+4 (5d) market targets starting on day T (to test T 09:25 predictors)."""
    hyg = (~panel["is_st"]) & (panel["listed_days"] > 5)
    p = panel[hyg & (panel["dt"] >= "2025-02-01")].copy()
    p["is_up"] = (p["ret"] > 0).astype(np.float64)
    mkt = p.groupby("dt", as_index=False).agg(
        mkt_ew_1d=("ret", "mean"),
        breadth_up_1d=("is_up", "mean"),
        zt_cnt=("is_zt", "sum"),
        dt_cnt=("is_dt_exact", "sum"),
    )
    p12 = p[(~p["is_20cm"]) & (p["prev_streak"] == 1) & (~p["is_yizi_open"])]
    p23 = p[(~p["is_20cm"]) & (p["prev_streak"] == 2) & (~p["is_yizi_open"])]
    mkt = mkt.merge(p12.groupby("dt")["is_zt"].mean().rename("promo_1to2_1d"), on="dt", how="left")
    mkt = mkt.merge(p23.groupby("dt")["is_zt"].mean().rename("promo_2to3_1d"), on="dt", how="left")

    d_all = pd.DataFrame({"dt": cal_dates}).merge(mkt, on="dt", how="left")
    _, c300 = load_index_series("sh000300", cal_dates)
    _, c1k = load_index_series("sh000852", cal_dates)
    d_all["csi300_1d"] = c300
    d_all["csi1000_1d"] = c1k

    for base in ("csi300", "csi1000", "mkt_ew"):
        r = d_all[f"{base}_1d"].fillna(0.0).to_numpy(np.float64)
        # Forward k-day cumulative return starting at day T: prod_{j=0..k-1} (1 + r[T+j]) - 1
        for k in (3, 5):
            arr = np.full(len(r), np.nan)
            for i in range(len(r) - k + 1):
                arr[i] = float(np.prod(1.0 + r[i:i + k]) - 1.0)
            d_all[f"{base}_{k}d"] = arr
    # Next-3d mean promo / breadth
    for base in ("breadth_up_1d", "promo_1to2_1d", "promo_2to3_1d"):
        s = d_all[base].to_numpy(np.float64)
        arr3 = np.full(len(s), np.nan)
        for i in range(len(s) - 2):
            arr3[i] = float(np.nanmean(s[i:i + 3]))
        d_all[f"{base[:-3]}_3d_avg"] = arr3
    return d_all


def load_v25_trades() -> pd.DataFrame:
    """Reconstruct exact M0_V25_Orig (2025-02-13..2026-12-03) single-slot trades."""
    st2 = pickle.load(open(V25_TRADES_PKL, "rb"))
    df = st2["00_V232_Base"].copy()
    df = df[df["buy_date"] >= "2025-02-13"].copy()
    m4 = json.loads(V25_MERGED_JSON.read_text(encoding="utf-8"))
    tf = pd.DataFrame(m4["M0_V25_Orig"]["tf_trades_030"])
    if not tf.empty:
        tf["hold_days"] = 1
        cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strategy", "score", "net_ret"]
        df = pd.concat([df[cols], tf[cols]], ignore_index=True)
    df.sort_values("buy_date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def corr_stats(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    n = int(valid.sum())
    if n < 15:
        return {"n": n, "pearson": None, "spearman": None, "top_q_mean": None, "bot_q_mean": None, "spread": None}
    xv, yv = x[valid], y[valid]
    q70, q30 = xv.quantile(0.70), xv.quantile(0.30)
    top_m = float(yv[xv >= q70].mean()) if (xv >= q70).any() else np.nan
    bot_m = float(yv[xv <= q30].mean()) if (xv <= q30).any() else np.nan
    return {
        "n": n,
        "pearson": round(float(xv.corr(yv, method="pearson")), 4),
        "spearman": round(float(xv.corr(yv, method="spearman")), 4),
        "top30_mean": round(top_m * 100.0, 3) if np.isfinite(top_m) else None,
        "bot30_mean": round(bot_m * 100.0, 3) if np.isfinite(bot_m) else None,
        "spread_pp": round((top_m - bot_m) * 100.0, 3) if (np.isfinite(top_m) and np.isfinite(bot_m)) else None,
    }


def eval_v25_complement(v25: pd.DataFrame, macro: pd.DataFrame, cal_dates: list[str]) -> dict[str, Any]:
    """Test whether ZSXQ macro thermometers predict V25.0 trade losses / drawdowns, especially on RD049 L1/L2 green days."""
    vt = v25.merge(macro, left_on="buy_date", right_on="dt", how="left")
    vt["is_loss"] = (vt["net_ret"] < 0).astype(float)
    vt["is_big_loss"] = (vt["net_ret"] <= -0.05).astype(float)
    vt["is_green_rd049"] = vt["rd049_light5"].isin(["L1_纯绿畅通", "L2_绿灯内杀"])

    predictors = [
        "mkt_accept_wr_3d", "mkt_accept_ret_3d", "mkt_accept_wr_5d", "mkt_accept_ret_5d",
        "mkt_accept_intra_wr_3d", "mkt_accept_t1_wr_3d", "mkt_accept_t1_ret_3d",
        "mkt_solid_flaky_ratio_1d", "mkt_solid_flaky_ratio_5d",
        "mkt_burst_z60", "mkt_tk_burst_z60", "mkt_hype_z60", "mkt_risk_z60", "mkt_risk_share_3d",
    ]

    scan: dict[str, Any] = {}
    for scope_name, smask in [
        ("ALL_V25", pd.Series(True, index=vt.index)),
        ("RD049_GREEN_ONLY", vt["is_green_rd049"]),
    ]:
        scan[scope_name] = {}
        for pred in predictors:
            ep_out = {}
            for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]:
                sub = vt[smask & (vt["buy_date"] >= lo) & (vt["buy_date"] <= hi)]
                if len(sub) < 10:
                    ep_out[ep] = {"n": int(len(sub))}
                    continue
                med = sub[pred].median()
                hi_g = sub[sub[pred] >= med]
                lo_g = sub[sub[pred] < med]
                ep_out[ep] = {
                    "n": int(len(sub)),
                    "corr_ret": round(float(sub[pred].corr(sub["net_ret"])), 4),
                    "hi_mean_pct": round(float(hi_g["net_ret"].mean() * 100.0), 2),
                    "lo_mean_pct": round(float(lo_g["net_ret"].mean() * 100.0), 2),
                    "hi_wr_pct": round(float((hi_g["net_ret"] > 0).mean() * 100.0), 1),
                    "lo_wr_pct": round(float((lo_g["net_ret"] > 0).mean() * 100.0), 1),
                    "hi_bigloss_pct": round(float(hi_g["is_big_loss"].mean() * 100.0), 1),
                    "lo_bigloss_pct": round(float(lo_g["is_big_loss"].mean() * 100.0), 1),
                }
            scan[scope_name][pred] = ep_out

    # Test concrete portfolio drawdown-avoidance vetoes (thresholds fixed on DEV_2025 logic!)
    # Idea 1: Low news acceptance (mkt_accept_wr_3d < 0.42 or mkt_accept_ret_3d < -0.005)
    # Idea 2: Risk/Debunk spike (mkt_risk_z60 >= 1.5)
    # Idea 3: High hype crowding + low acceptance (mkt_burst_z60 >= 1.5 & mkt_accept_ret_3d < 0)
    # Idea 4: Solid-to-flaky collapse (mkt_solid_flaky_ratio_5d < 0.50)
    vetoes = {
        "Baseline_M0": pd.Series(False, index=vt.index),
        "Veto_LowAcceptWR3d_42": vt["mkt_accept_wr_3d"] < 0.42,
        "Veto_NegAcceptRet3d": vt["mkt_accept_ret_3d"] < -0.005,
        "Veto_RiskSpike_Z15": vt["mkt_risk_z60"] >= 1.5,
        "Veto_HypeUnaccepted": (vt["mkt_burst_z60"] >= 1.0) & (vt["mkt_accept_ret_3d"] < 0.0),
        "Veto_LowSolidFlaky5d": vt["mkt_solid_flaky_ratio_5d"] < 0.55,
        "Veto_RD049YellowOrRed_Only": ~vt["is_green_rd049"],
        "Veto_RD049_Plus_NegAccept3d": (~vt["is_green_rd049"]) | (vt["mkt_accept_ret_3d"] < -0.005),
    }

    port_res: dict[str, Any] = {}
    for vname, vmask in vetoes.items():
        kept = vt[~vmask].copy()
        ep_p = {}
        for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03"), ("FULL", "2025-02-13", "2026-12-03")]:
            sub = kept[(kept["buy_date"] >= lo) & (kept["buy_date"] <= hi)]
            all_ep = vt[(vt["buy_date"] >= lo) & (vt["buy_date"] <= hi)]
            rets_30 = sub["net_ret"].to_numpy(float)
            rets_80 = ((1.0 + rets_30) * (1.0 - 0.0080) / (1.0 - 0.0030) - 1.0)
            nav30 = float(np.prod(1.0 + rets_30)) if len(rets_30) else 1.0
            nav80 = float(np.prod(1.0 + rets_80)) if len(rets_80) else 1.0
            eq = np.cumprod(1.0 + rets_30) if len(rets_30) else np.array([1.0])
            pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
            mdd = float(np.max((pk - eq) / np.maximum(pk, 1e-12)) * 100.0) if len(rets_30) else 0.0
            sr = np.sort(rets_30)
            ex3 = sr[:-3] if len(sr) > 5 else sr
            ep_p[ep] = {
                "n": int(len(sub)),
                "skipped": int(len(all_ep) - len(sub)),
                "wr_pct": round(float((rets_30 > 0).mean() * 100.0), 1) if len(rets_30) else None,
                "mean_030_pct": round(float(rets_30.mean() * 100.0), 2) if len(rets_30) else None,
                "mean_080_pct": round(float(rets_80.mean() * 100.0), 2) if len(rets_80) else None,
                "ex3_030_pct": round(float(ex3.mean() * 100.0), 2) if len(ex3) else None,
                "nav_030": round(nav30, 3),
                "nav_080": round(nav80, 3),
                "mdd_trade_pct": round(mdd, 2),
                "bigloss_cnt": int((rets_30 <= -0.05).sum()),
            }
        port_res[vname] = ep_p
    return {"scan": scan, "portfolio_vetoes": port_res}


def main() -> None:
    panel = pd.read_parquet(CACHE_DIR / "market_panel_pit.parquet")
    macro = pd.read_parquet(CACHE_DIR / "zsxq_macro_ts_pit.parquet")
    cal_dates = sorted(panel[panel["dt"] >= "2025-02-01"]["dt"].unique().tolist())

    fwd = build_forward_targets(panel, cal_dates)
    df = macro.merge(fwd, on="dt", how="left")

    predictors = [
        "mkt_accept_wr_3d", "mkt_accept_ret_3d", "mkt_accept_wr_5d", "mkt_accept_ret_5d",
        "mkt_accept_intra_wr_3d", "mkt_accept_intra_ret_3d",
        "mkt_accept_t1_wr_3d", "mkt_accept_t1_ret_3d", "mkt_accept_t1_wr_5d", "mkt_accept_t1_ret_5d",
        "mkt_solid_share_1d", "mkt_flaky_share_1d", "mkt_solid_flaky_ratio_1d", "mkt_solid_flaky_ratio_5d",
        "mkt_burst_z60", "mkt_tk_burst_z60", "mkt_hype_z60", "mkt_risk_share_1d", "mkt_risk_share_3d", "mkt_risk_z60",
    ]
    targets = [
        "csi300_1d", "csi300_3d", "csi300_5d",
        "csi1000_1d", "csi1000_3d", "csi1000_5d",
        "mkt_ew_1d", "mkt_ew_3d", "mkt_ew_5d",
        "breadth_up_1d", "breadth_up_3d_avg",
        "promo_1to2_1d", "promo_1to2_3d_avg", "promo_2to3_1d", "promo_2to3_3d_avg",
    ]

    market_matrix: dict[str, Any] = {}
    consistent_hits: list[dict[str, Any]] = []
    for pred in predictors:
        market_matrix[pred] = {}
        for tgt in targets:
            ep_res = {}
            for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]:
                sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)]
                ep_res[ep] = corr_stats(sub[pred], sub[tgt])
            market_matrix[pred][tgt] = ep_res
            c1 = ep_res["DEV_2025"]["spearman"]
            c2 = ep_res["OOS_2026"]["spearman"]
            if c1 is not None and c2 is not None and (c1 * c2 > 0) and (abs(c1) >= 0.08 and abs(c2) >= 0.08):
                consistent_hits.append({
                    "predictor": pred, "target": tgt,
                    "dev_spear": c1, "oos_spear": c2,
                    "dev_spread_pp": ep_res["DEV_2025"]["spread_pp"],
                    "oos_spread_pp": ep_res["OOS_2026"]["spread_pp"],
                })

    v25 = load_v25_trades()
    v25_res = eval_v25_complement(v25, macro, cal_dates)

    out = {
        "consistent_hits": sorted(consistent_hits, key=lambda r: -(abs(r["dev_spear"]) + abs(r["oos_spear"]))),
        "market_matrix": market_matrix,
        "v25_complement": v25_res,
    }
    out_path = CACHE_DIR / "step3_macro_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[step3] Consistent hits (|rho|>=0.08 & same sign in BOTH 2025 & 2026): {len(consistent_hits)}")
    for h in out["consistent_hits"][:15]:
        print(f"  {h['predictor']:26s} -> {h['target']:18s} | DEV rho={h['dev_spear']:+.3f} (sp={h['dev_spread_pp']:+.2f}pp) | OOS rho={h['oos_spear']:+.3f} (sp={h['oos_spread_pp']:+.2f}pp)")
    print("[step3] V25.0 Portfolio Vetoes (DEV vs OOS):")
    for vn, vp in v25_res["portfolio_vetoes"].items():
        d, o = vp["DEV_2025"], vp["OOS_2026"]
        print(f"  {vn:28s} | DEV(n={d['n']},skip={d['skipped']},wr={d['wr_pct']}%,m={d['mean_030_pct']}%,mdd={d['mdd_trade_pct']}%,nav={d['nav_030']}) | OOS(n={o['n']},skip={o['skipped']},wr={o['wr_pct']}%,m={o['mean_030_pct']}%,mdd={o['mdd_trade_pct']}%,nav={o['nav_030']})")


if __name__ == "__main__":
    main()
