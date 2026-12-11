#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_gate0_pit_and_rd049.py — Gate 0 PIT lag/truncation audit & Gate 4 RD049 collinearity."""
from __future__ import annotations

import json
import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import BREADTH_PQ, OUT_DIR, RD049_PQ, SFC_PQ, SIM, jaccard_and_corr, load_hs300

if str(SIM / "backtests_astock2/rd049_traffic_light_granular_20261126") not in sys.path:
    sys.path.insert(0, str(SIM / "backtests_astock2/rd049_traffic_light_granular_20261126"))
if str(SIM / "scripts") not in sys.path:
    sys.path.insert(0, str(SIM / "scripts"))
if str(SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit") not in sys.path:
    sys.path.insert(0, str(SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"))

import _fm_pit_audit as pa  # noqa: E402
import _rd049_common as r49  # noqa: E402
import fast_rd049_regime_today as fr49  # noqa: E402


def verify_breadth_pit() -> tuple[pd.DataFrame, dict[str, Any]]:
    mb = pd.read_parquet(BREADTH_PQ).sort_values("date").reset_index(drop=True)
    mb["date"] = mb["date"].astype(str).str[:10]
    lag_checks = {}
    for col, t1_col in [
        ("adv_pct", "t1_adv_pct"), ("zt_cnt", "t1_zt_cnt"),
        ("dt_cnt", "t1_dt_cnt"), ("mkt_amt_ratio_20d", "t1_mkt_amt_ratio_20d"),
    ]:
        s_prev = mb[col].shift(1)
        m = mb[t1_col].notna() & s_prev.notna()
        diff = float(np.max(np.abs(mb.loc[m, t1_col].to_numpy(float) - s_prev.loc[m].to_numpy(float))))
        lag_checks[t1_col] = {"max_abs_diff": diff, "valid_rows": int(m.sum()), "null_rows": int(mb[t1_col].isna().sum())}
        assert diff == 0.0, f"PIT lag mismatch in {t1_col}: {diff}"

    # Direct SFC recompute & 2024-12-31 truncation check
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "mkt", "is_st", "listed_days", "ret", "amt_yi", "is_zt", "streak", "high", "pre_close"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    shsz = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    g_day = shsz.groupby("date").agg(
        n=("code6", "count"), adv=("ret", lambda x: int((x > 0).sum())), amt_yi=("amt_yi", "sum"),
    ).sort_index()
    g_day["adv_pct_calc"] = np.round(g_day["adv"] / g_day["n"] * 100.0, 3)
    g_day["t1_adv_pct_calc"] = g_day["adv_pct_calc"].shift(1)
    cut_day = g_day.loc[g_day.index <= "2024-12-31"].copy()
    cut_day["t1_adv_pct_cut"] = cut_day["adv_pct_calc"].shift(1)
    m_mb = mb.set_index("date").loc[g_day.index]
    sfc_diff = float(np.nanmax(np.abs(m_mb["t1_adv_pct"].to_numpy(float) - g_day["t1_adv_pct_calc"].to_numpy(float))))
    trunc_diff = float(np.nanmax(np.abs(cut_day["t1_adv_pct_calc"].to_numpy(float) - cut_day["t1_adv_pct_cut"].to_numpy(float))))

    # Compute T-1 1to2 promo_ma5 & promo_freeze (exact fast_1to2_today definition on non-ST 10cm)
    sfc_s = sfc[sfc["mkt"].isin(["SH10", "SZ10"]) & (~sfc["is_st"].astype(bool)) & (sfc["listed_days"] > 20)].sort_values(["code6", "date"])
    same_c = sfc_s["code6"] == sfc_s["code6"].shift(1)
    prev_stk1 = same_c & (sfc_s["streak"].shift(1).fillna(0) == 1)
    p_day = sfc_s[prev_stk1].groupby("date")["is_zt"].agg(["count", "sum"]).reindex(g_day.index, fill_value=0)
    promo_1d = np.where(p_day["count"] > 0, p_day["sum"] / p_day["count"], 0.20)
    promo_ma5 = pd.Series(promo_1d, index=g_day.index).rolling(5, min_periods=1).mean()

    mb["t2_adv_pct"] = mb["adv_pct"].shift(2)
    mb["t1_adv_3d_ma"] = mb["adv_pct"].rolling(3).mean().shift(1)
    mb["t1_promo_ma5"] = mb["date"].map(promo_ma5.shift(1).to_dict())
    mb["t1_promo_freeze"] = mb["t1_promo_ma5"] < 0.13
    mb["t1_mkt_amt_t"] = (mb["mkt_amt_yi"].shift(1) / 10000.0)
    info = {
        "rows": int(len(mb)), "date_min": mb["date"].min(), "date_max": mb["date"].max(),
        "lag_checks": lag_checks, "sfc_recompute_max_diff": round(sfc_diff, 6), "trunc_20241231_drift": round(trunc_diff, 8),
        "nulls": {c: int(mb[c].isna().sum()) for c in mb.columns},
    }
    return mb, info


def attach_regime_and_audit(mb: pd.DataFrame, g0_info: dict[str, Any]) -> None:
    rp = pa.recompute_causal_sfc_tables()
    cal_all = rp["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    mb["sig_date"] = mb["date"].map(prev_all)
    mb["t1_ice_3d_max"] = mb["sig_date"].map(rp["ice_3d_max"])

    c3_px, _, _ = load_hs300()
    c3_dts = sorted(c3_px.keys())
    c3_r5 = {c3_dts[i]: (c3_px[c3_dts[i]] / c3_px[c3_dts[i - 5]] - 1.0) * 100.0 for i in range(5, len(c3_dts))}
    mb["t1_csi5"] = mb["sig_date"].map(c3_r5)

    rd = r49.build_2d_states(pd.read_parquet(RD049_PQ))
    rd["date"] = rd["trade_date"].astype(str).str[:10]
    rd_sub = rd[["date", "X_score", "Y_score", "R_union", "light_5"]].copy()
    missing_dts = sorted(d for d in mb["date"] if d > rd_sub["date"].max())
    extra_rows = []
    for d in missing_dts:
        sd = prev_all.get(d)
        if sd:
            res = fr49.compute_rd049_regime(sig_date=sd, buy_date=d, premarket=True, allow_net=False)
            extra_rows.append({"date": d, "X_score": res["X_score"], "Y_score": res["Y_score"], "R_union": res["R_union"], "light_5": res["light_5"]})
    if extra_rows:
        rd_sub = pd.concat([rd_sub, pd.DataFrame(extra_rows)], ignore_index=True)

    panel = mb.merge(rd_sub, on="date", how="left")
    panel.to_parquet(OUT_DIR / "gate0_daily_panel.parquet", index=False)

    # Distribution across periods
    pds = [("21_23_IS", "2021-01-04", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10"), ("21_24", "2021-01-04", "2024-12-31"), ("25_26", "2025-01-01", "2026-12-10"), ("ALL", "2021-01-04", "2026-12-10")]
    dist_rows = []
    for plbl, lo, hi in pds:
        s = panel.loc[(panel["date"] >= lo) & (panel["date"] <= hi) & panel["t1_adv_pct"].notna(), "t1_adv_pct"]
        dist_rows.append({
            "period": plbl, "days": int(len(s)),
            "mean": round(float(s.mean()), 2), "min": round(float(s.min()), 2),
            "p10": round(float(s.quantile(0.10)), 2), "p25": round(float(s.quantile(0.25)), 2),
            "p50": round(float(s.quantile(0.50)), 2), "p75": round(float(s.quantile(0.75)), 2),
            "lt25_n": int((s < 25).sum()), "lt30_n": int((s < 30).sum()), "lt35_n": int((s < 35).sum()),
            "lt37_n": int((s < 37).sum()), "lt40_n": int((s < 40).sum()), "lt45_n": int((s < 45).sum()),
            "lt37_pct": round(float((s < 37).mean() * 100), 1), "lt40_pct": round(float((s < 40).mean() * 100), 1),
        })

    # Collinearity & Jaccard overlap against RD049, ice3, mkt_amt_t, csi5, zt_cnt, promo_freeze
    v = panel[panel["t1_adv_pct"].notna() & panel["light_5"].notna()].copy()
    adv = v["t1_adv_pct"].to_numpy(float)
    targets = [
        ("RD049_L2", (v["light_5"] == "L2_绿灯内杀").to_numpy(), v["Y_score"].to_numpy(float)),
        ("RD049_L3", (v["light_5"] == "L3_浅黄预警").to_numpy(), v["X_score"].to_numpy(float)),
        ("RD049_L4", (v["light_5"] == "L4_深黄主跌").to_numpy(), v["X_score"].to_numpy(float)),
        ("RD049_L5", (v["light_5"] == "L5_红灯地板").to_numpy(), v["X_score"].to_numpy(float)),
        ("RD049_L3_L4", v["light_5"].isin(["L3_浅黄预警", "L4_深黄主跌"]).to_numpy(), v["X_score"].to_numpy(float)),
        ("RD049_L2_L3_L4", v["light_5"].isin(["L2_绿灯内杀", "L3_浅黄预警", "L4_深黄主跌"]).to_numpy(), v["R_union"].to_numpy(float)),
        ("RD049_L4_L5", v["light_5"].isin(["L4_深黄主跌", "L5_红灯地板"]).to_numpy(), v["X_score"].to_numpy(float)),
        ("veto_l4_ice3", (v["t1_ice_3d_max"].fillna(0) >= 3).to_numpy(), v["t1_ice_3d_max"].to_numpy(float)),
        ("mkt_amt_lt1T", (v["t1_mkt_amt_t"] < 1.0).to_numpy(), v["t1_mkt_amt_t"].to_numpy(float)),
        ("mkt_amt_ge2.2T", (v["t1_mkt_amt_t"] >= 2.2).to_numpy(), v["t1_mkt_amt_t"].to_numpy(float)),
        ("s_high_csi5_lt_m2.5", (v["t1_csi5"] < -2.5).to_numpy(), v["t1_csi5"].to_numpy(float)),
        ("t1_zt_lt35", (v["t1_zt_cnt"] < 35).to_numpy(), v["t1_zt_cnt"].to_numpy(float)),
        ("s12_promo_freeze", v["t1_promo_freeze"].fillna(False).to_numpy(), v["t1_promo_ma5"].to_numpy(float)),
    ]
    col_rows = []
    for thr in (25, 30, 35, 37, 40, 45):
        m_b = adv < thr
        for tname, tb, tnum in targets:
            res_jc = jaccard_and_corr(m_b, tb, adv, tnum)
            col_rows.append({"breadth_cut": f"t1_adv<{thr}", "target": tname, **res_jc})

    # Market-wide next-day physics by t1_adv_pct bucket
    bins = [(0, 20, "<20%"), (20, 30, "20-30%"), (30, 35, "30-35%"), (35, 40, "35-40%"), (40, 50, "40-50%"), (50, 70, "50-70%"), (70, 101, ">=70%")]
    mkt_phys = []
    for lo_b, hi_b, blbl in bins:
        sub_b = v[(v["t1_adv_pct"] >= lo_b) & (v["t1_adv_pct"] < hi_b)]
        mkt_phys.append({
            "bucket": blbl, "days": int(len(sub_b)),
            "t1_adv_mean": round(float(sub_b["t1_adv_pct"].mean()), 1),
            "next_adv_mean": round(float(sub_b["adv_pct"].mean()), 1),
            "next_med_ret%": round(float(sub_b["med_ret"].mean() * 100), 3),
            "next_zt_mean": round(float(sub_b["zt_cnt"].mean()), 1),
            "next_dt_mean": round(float(sub_b["dt_cnt"].mean()), 1),
        })

    pd.DataFrame(dist_rows).to_csv(OUT_DIR / "gate0_breadth_dist.csv", index=False)
    pd.DataFrame(col_rows).to_csv(OUT_DIR / "gate0_collinearity_rd049.csv", index=False)
    pd.DataFrame(mkt_phys).to_csv(OUT_DIR / "gate0_market_rebound_physics.csv", index=False)
    (OUT_DIR / "gate0_summary.json").write_text(json.dumps({"pit_info": g0_info, "dist": dist_rows, "mkt_physics": mkt_phys}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Gate 0 DONE] rows=", len(panel), "lag_max_diff=", g0_info["lag_checks"]["t1_adv_pct"]["max_abs_diff"], "sfc_diff=", g0_info["sfc_recompute_max_diff"], "trunc_drift=", g0_info["trunc_20241231_drift"])


if __name__ == "__main__":
    mb_df, info_d = verify_breadth_pit()
    attach_regime_and_audit(mb_df, info_d)
