#!/usr/bin/env python3
"""Daily US Pure Price-Volume Dual-Radar Refresher (R1 MainWave + V2 Grand/PureStock).
Imports pick's exact frozen feature factory and integer scorecards with ZERO rule changes.
Prices populated deterministically from all_daily.parquet; market cap verified via throttled yf .info.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
ALL_DAILY = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
V2_SCRIPTS = ROOT / "output/us_dragon_v2_grand_opt_20261201/scripts"
R1_OUT_DIR = ROOT / "output/us_dragon_momentum_30y_20261201/wave3_redteam"
V2_OUT_DIR = ROOT / "output/us_dragon_v2_grand_opt_20261201/wave4_redteam"
SPY_PATH = ROOT / "sim-portfolio/data/us_price_db/benchmarks/SPY.parquet"
F4_LATEST = ROOT / "output/us_strategy_meta_audit_30y_20261123/live_4active_verified_latest.csv"
B46_LATEST = ROOT / "output/us_deep_sector_growth_30y_20261126/wave3_redteam/live_new_strategies_latest.csv"

sys.path.insert(0, str(V2_SCRIPTS))
import build_r2_600plus_pv_factors as v2_build  # noqa: E402
import r2_w3_lib as v2_score  # noqa: E402
from pv_utils import PERM_BLACKLIST  # noqa: E402


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _fetch_yf_mcap_one(t: str) -> tuple[str, float | None]:
    time.sleep(0.12)
    try:
        mc = (yf.Ticker(t).info or {}).get("marketCap")
        return t, round(float(mc) / 1e9, 2) if mc and np.isfinite(mc) else None
    except Exception:
        return t, None


def _local_price_lookup(tickers: list[str], as_of_ts: pd.Timestamp) -> dict[str, dict]:
    px = pd.read_parquet(ALL_DAILY, columns=["date", "ticker", "close"])
    px["date"] = pd.to_datetime(px["date"])
    sub = px[(px["ticker"].isin(tickers)) & (px["date"] <= as_of_ts) & (px["date"] >= as_of_ts - pd.Timedelta(days=15)) & px["close"].notna()].sort_values(["ticker", "date"])
    out = {}
    for tk, g in sub.groupby("ticker", sort=False):
        c0 = float(g["close"].iloc[-1])
        dt0 = str(g["date"].iloc[-1].date())
        ret1 = round((c0 / float(g["close"].iloc[-2]) - 1.0) * 100.0, 2) if len(g) >= 2 else None
        out[tk] = {"yf_px": round(c0, 2), "yf_px_dt": dt0, "yf_1d_pct": ret1}
    return out


def run_refresh(target_date: str | None = None, lookback_days: int = 5) -> dict:
    t0 = time.time()
    spy = pd.read_parquet(SPY_PATH)
    spy.index = pd.to_datetime(spy.index).tz_localize(None).normalize()
    spy = spy[~spy.index.duplicated(keep="last")].sort_index()
    if target_date:
        spy = spy[spy.index <= pd.Timestamp(target_date)]
    last_dates = list(spy.index[-lookback_days:])
    as_of_ts = last_dates[-1]
    as_of = str(as_of_ts.date())
    ymd = as_of.replace("-", "")

    res = v2_build.build_pipeline(cutoff_date=as_of, write_outputs=False, extra_eval_dates=set(last_dates))
    wk = res["weekly_audit_df"].copy()
    wk["date"] = pd.to_datetime(wk["date"])
    sub = wk[wk["date"].isin(last_dates) & (~wk["ticker"].isin(PERM_BLACKLIST))].sort_values(["date", "ticker"]).reset_index(drop=True)

    comps = v2_score.compute_v2_rule_components(sub)
    for mname, rdict in comps.items():
        sub[f"score_{mname}"] = v2_score.sum_rules(rdict)

    latest_df = sub[sub["date"] == as_of_ts].copy()
    s_g = latest_df.sort_values(["score_V2_MainWave_Grand", "raw_r126", "ticker"], ascending=[False, False, True]).reset_index(drop=True)
    s_p = latest_df.sort_values(["score_V2_PureStock_Memory", "raw_r126", "ticker"], ascending=[False, False, True]).reset_index(drop=True)
    rk_g = {t: i + 1 for i, t in enumerate(s_g["ticker"])}
    rk_p = {t: i + 1 for i, t in enumerate(s_p["ticker"])}

    top_latest = set(s_g.head(20)["ticker"]) | set(s_p.head(20)["ticker"])
    r1_hits_mask = (sub["score_R1_US_S3_B"] >= 108) & (~sub["ticker"].isin(PERM_BLACKLIST))
    v2_pass_mask = (sub["score_V2_MainWave_Grand"] >= 90) | (sub["score_V2_PureStock_Memory"] >= 90) | (sub["score_R1_US_S3_B"] >= 124)
    verify_tkrs = sorted((top_latest | set(sub.loc[r1_hits_mask | v2_pass_mask, "ticker"])) - PERM_BLACKLIST)

    px_map = _local_price_lookup(verify_tkrs, as_of_ts)
    with ThreadPoolExecutor(max_workers=2) as ex:
        mc_map = dict(ex.map(_fetch_yf_mcap_one, verify_tkrs))

    f4_map = dict(zip(pd.read_csv(F4_LATEST)["ticker"], pd.read_csv(F4_LATEST)["strategies"])) if F4_LATEST.exists() else {}
    b46_map = dict(zip(pd.read_csv(B46_LATEST)["ticker"], pd.read_csv(B46_LATEST)["new_strategies_hit"])) if B46_LATEST.exists() else {}

    r1_rows = []
    for r in sub[r1_hits_mask].itertuples(index=False):
        pxi, mc_yf = px_map.get(r.ticker, {}), mc_map.get(r.ticker)
        mc_chk = mc_yf if mc_yf is not None else round(float(r.mcap_2026_equiv_b), 2)
        if mc_chk < 25.0 or r.ticker in PERM_BLACKLIST:
            continue
        sc_r1 = int(r.score_R1_US_S3_B)
        strat = "US_S3_B_MainWave_HighConvSniper" if sc_r1 >= 124 else "US_S3_A_MainWave_SoftSec"
        g_val = int(r.raw_mkt_gate_g1b) if np.isfinite(r.raw_mkt_gate_g1b) else 0
        s200 = int(r.raw_spy_gt_ma200) if np.isfinite(r.raw_spy_gt_ma200) else 0
        gst = "GATE_ON" if g_val == 1 else ("PENDING_SPY_MA200_DAY1" if s200 == 1 else "GATE_OFF_BEAR_GUARD")
        ftags = ([f"4Active:{f4_map[r.ticker]}"] if r.ticker in f4_map else []) + ([f"B4_6:{b46_map[r.ticker]}"] if r.ticker in b46_map else [])
        r1_rows.append({
            "date": str(r.date.date()), "ticker": r.ticker, "strategy": strat,
            "gate_status": gst, "mkt_gate_g1b": g_val, "spy_gt_ma200": s200, "signal_score": sc_r1,
            "sub16": r.sub16, "industry": r.industry, "panel_close": round(float(r.adj_close), 2),
            "yf_px": pxi.get("yf_px"), "yf_px_dt": pxi.get("yf_px_dt"), "yf_1d_pct": pxi.get("yf_1d_pct"),
            "yf_mcap_b": mc_yf, "panel_mcap_b": round(float(r.mcap_2026_equiv_b), 2),
            "r20_pct": round(float(r.raw_r20) * 100.0, 1) if np.isfinite(r.raw_r20) else None,
            "r63_pct": round(float(r.raw_r63) * 100.0, 1) if np.isfinite(r.raw_r63) else None,
            "dd252_pct": round(float(r.raw_dd252) * 100.0, 1) if np.isfinite(r.raw_dd252) else None,
            "fund_overlap_type": "DOUBLE_CONFIRMED" if ftags else "BRAND_NEW_PV_ONLY",
            "fund_overlap_detail": " | ".join(ftags) if ftags else "BRAND_NEW_PV_ONLY",
        })
    r1_df = pd.DataFrame(r1_rows)
    if not r1_df.empty:
        r1_df = r1_df.sort_values(["date", "signal_score", "panel_mcap_b"], ascending=[False, False, False]).reset_index(drop=True)
    p_r1 = R1_OUT_DIR / f"live_us_dragon_pv_{ymd}.csv"
    _atomic_csv(r1_df, p_r1); _atomic_csv(r1_df, R1_OUT_DIR / "live_us_dragon_pv_latest.csv")

    prev_ts = last_dates[-2] if len(last_dates) >= 2 else as_of_ts
    v2_mask = ((sub["date"] == as_of_ts) & sub["ticker"].isin(top_latest)) | ((sub["date"] == prev_ts) & v2_pass_mask)
    v2_rows = []
    for r in sub[v2_mask].itertuples(index=False):
        pxi, mc_yf = px_map.get(r.ticker, {}), mc_map.get(r.ticker)
        mc_chk = mc_yf if mc_yf is not None else round(float(r.mcap_2026_equiv_b), 2)
        if mc_chk < 25.0 or r.ticker in PERM_BLACKLIST:
            continue
        gs, ps, fs, r1s = int(r.score_V2_MainWave_Grand), int(r.score_V2_PureStock_Memory), int(r.score_V2_Fused_Champion), int(r.score_R1_US_S3_B)
        is_lat = r.date == as_of_ts
        v2_rows.append({
            "date": str(r.date.date()), "ticker": r.ticker, "panel_close": round(float(r.adj_close), 2),
            "yf_px": pxi.get("yf_px"), "yf_px_dt": pxi.get("yf_px_dt"), "yf_1d_pct": pxi.get("yf_1d_pct"),
            "yf_mcap_b": mc_yf, "panel_mcap_b": round(float(r.mcap_2026_equiv_b), 2),
            "score_grand": gs, "pass_grand_t90": gs >= 90, "rank_grand_latest": rk_g.get(r.ticker) if is_lat else None,
            "score_pure": ps, "pass_pure_t90": ps >= 90, "rank_pure_latest": rk_p.get(r.ticker) if is_lat else None,
            "score_fused": fs, "pass_fused_t88": fs >= 88, "score_r1_s3b": r1s, "pass_r1_score124": r1s >= 124,
            "sub16": r.sub16, "sector": r.sector, "industry": r.industry,
            "r20_pct": round(float(r.raw_r20) * 100.0, 1) if np.isfinite(r.raw_r20) else None,
            "r63_pct": round(float(r.raw_r63) * 100.0, 1) if np.isfinite(r.raw_r63) else None,
            "r126_pct": round(float(r.raw_r126) * 100.0, 1) if np.isfinite(r.raw_r126) else None,
            "dd252_pct": round(float(r.raw_dd252) * 100.0, 1) if np.isfinite(r.raw_dd252) else None,
            "in_fund_4active": r.ticker in f4_map, "in_fund_b4_6": r.ticker in b46_map,
            "any_pass_t90": (gs >= 90) or (ps >= 90) or (r1s >= 124), "max_v2_score": max(gs, ps),
        })
    v2_df = pd.DataFrame(v2_rows)
    if not v2_df.empty:
        v2_df = v2_df.sort_values(["date", "any_pass_t90", "max_v2_score", "panel_mcap_b"], ascending=[False, False, False, False]).reset_index(drop=True)
    p_v2 = V2_OUT_DIR / f"live_us_dragon_v2_{ymd}.csv"
    _atomic_csv(v2_df, p_v2); _atomic_csv(v2_df, V2_OUT_DIR / "live_us_dragon_v2_latest.csv")

    yf_ok = sum(1 for v in mc_map.values() if v is not None)
    return {
        "as_of_date": as_of, "elapsed_s": round(time.time() - t0, 1),
        "yf_mcap_verified": f"{yf_ok}/{len(verify_tkrs)}",
        "r1": {"path": str(p_r1), "latest_path": str(R1_OUT_DIR / "live_us_dragon_pv_latest.csv"), "n_rows": int(len(r1_df)), "n_as_of": int((r1_df["date"] == as_of).sum()) if not r1_df.empty else 0, "n_s3b_as_of": int(((r1_df["date"] == as_of) & (r1_df["signal_score"] >= 124)).sum()) if not r1_df.empty else 0},
        "v2": {"path": str(p_v2), "latest_path": str(V2_OUT_DIR / "live_us_dragon_v2_latest.csv"), "n_rows": int(len(v2_df)), "n_grand_t90_as_of": int(((v2_df["date"] == as_of) & v2_df["pass_grand_t90"]).sum()) if not v2_df.empty else 0, "n_pure_t90_as_of": int(((v2_df["date"] == as_of) & v2_df["pass_pure_t90"]).sum()) if not v2_df.empty else 0},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--lookback", type=int, default=5)
    a = ap.parse_args()
    print(json.dumps(run_refresh(a.date, a.lookback), ensure_ascii=False, indent=2))
