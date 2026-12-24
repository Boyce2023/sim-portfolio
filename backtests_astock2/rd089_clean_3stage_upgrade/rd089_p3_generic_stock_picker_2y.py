#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 3: Strict-PIT 2Y Universal Top-3 Stock Picker Discovery & Blind 2025->2026 OOS Verification (Zero Overfit, Zero Hard Limits)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
for _p in (RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p3_final_e2e_eval import load_id_map


def build_stock_panel(cache_jsonl: Path, tag: str) -> pd.DataFrame:
    l3_map = load_id_map(POOLS_LIVE)
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    picks_by_dt = {}
    for ln in cache_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        if r.get("trade_date") in buy_map and r.get("parsed"):
            picks_by_dt[r["trade_date"]] = r["parsed"]["bullish_tracks"][:3]

    need_codes = sorted({c for tids in picks_by_dt.values() for tid in tids if tid in l3_map for c in l3_map[tid]["codes"]})
    sfc_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "close", "pre_close", "ret", "open_ret",
        "intraday_ret", "amt_yi", "amt_20d_mean", "turn_pct", "float_mv_yi", "ret_5d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dist_ma20", "is_zt", "is_yizi", "streak", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
        "lhb_lasa_buy_pct", "rzjme_yi", "fund_cnt_qoq", "fund_hold_pct_float",
    ]
    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(sfc_cols)
        .filter((pl.col("date") >= "2024-10-01") & (pl.col("code6").is_in(need_codes)))
        .collect(engine="streaming").to_pandas()
    )
    sfc = sfc.sort_values(["code6", "date"]).reset_index(drop=True)
    # Rolling strict-PIT elasticity & activity features per stock (uses ONLY <= T0!)
    g = sfc.groupby("code6", sort=False)
    sfc["is_big5"] = (sfc["ret"] >= 0.05).astype(float)
    sfc["act_60"] = g["is_big5"].transform(lambda s: s.rolling(60, min_periods=20).sum())
    sfc["lu_20"] = g["is_zt"].transform(lambda s: s.astype(float).rolling(20, min_periods=10).sum())
    sfc["vr_5"] = sfc["amt_yi"] / g["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean()).clip(lower=0.05)
    sfc["vr_20"] = sfc["amt_yi"] / sfc["amt_20d_mean"].clip(lower=0.05)
    # Market-relative up/down elasticity (recent 40d vs long 120d)
    mkt_ret = sfc.groupby("date")["ret"].transform("mean")
    sfc["ex_r"] = sfc["ret"] - mkt_ret
    sfc["up_ex"] = np.where(mkt_ret > 0, sfc["ex_r"], np.nan)
    sfc["dn_ex"] = np.where(mkt_ret <= 0, sfc["ex_r"], np.nan)
    sfc["asym_40"] = g["ex_r"].transform(lambda s: s.rolling(40, min_periods=15).mean())
    sfc["asym_120"] = g["ex_r"].transform(lambda s: s.rolling(120, min_periods=40).mean())
    sfc["asym_acc"] = sfc["asym_40"] - sfc["asym_120"]
    sfc["is_20cm"] = (sfc["mkt"] == "20cm").astype(float)
    sfc["rz_bps"] = sfc["rzjme_yi"].fillna(0) / sfc["float_mv_yi"].clip(lower=1.0) * 1e4
    sfc["inst_bps"] = sfc["lhb_inst_net_1d_yi"].fillna(0) / sfc["float_mv_yi"].clip(lower=1.0) * 1e4
    sfc_idx = sfc.set_index(["date", "code6"])

    bars_df, all_dts = load_daily_bars(need_codes, date_min="2025-01-01")
    dt_i = {d: i for i, d in enumerate(all_dts)}
    by_code = {c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in grp.itertuples(index=False)} for c, grp in bars_df.groupby("code")}
    csi = load_csi300()

    rows, prev_l3 = [], set()
    for dt in sorted(picks_by_dt):
        bdt = buy_map[dt]
        bi = dt_i.get(bdt)
        if bi is None or bi + 10 >= len(all_dts): continue
        dt5, dt10, dt15 = all_dts[bi + 4], all_dts[bi + 9], all_dts[min(bi + 14, len(all_dts) - 1)]
        cb, c5, c10 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0))
        cd5 = (c5[1] / cb[0] - 1) * 100 if cb[0] > 0 and c5[1] > 0 else 0.0
        cd10 = (c10[1] / cb[0] - 1) * 100 if cb[0] > 0 and c10[1] > 0 else 0.0
        tids = picks_by_dt[dt]
        for rnk, tid in enumerate(tids, 1):
            if tid not in l3_map: continue
            info = l3_map[tid]
            is_streak = int(info["l3"] in prev_l3)
            for c in info["codes"]:
                if (dt, c) not in sfc_idx.index: continue
                sr = sfc_idx.loc[(dt, c)]
                if isinstance(sr, pd.DataFrame): sr = sr.iloc[0]
                if sr["is_st"] or sr["mkt"] == "30cm" or sr["listed_days"] <= 20: continue
                cm = by_code.get(c, {})
                pb, bb = cm.get(dt), cm.get(bdt)
                if not pb or not bb or pb[1] <= 0 or bb[0] <= 0 or bb[2] <= 0: continue
                gap = (bb[0] / pb[1] - 1) * 100
                if gap >= limit_up_thresh(c): continue  # strictly buyable at 09:30 open!
                b5, b10 = cm.get(dt5), cm.get(dt10)
                if not b5 or not b10 or b5[1] <= 0 or b10[1] <= 0: continue
                ks = [(cm[all_dts[bi + k]][1] / bb[0] - 1) * 100 for k in range(min(15, len(all_dts) - bi)) if all_dts[bi + k] in cm and cm[all_dts[bi + k]][1] > 0]
                rows.append({
                    "tdt": dt, "bdt": bdt, "yr": bdt[:4], "trk_rank": rnk, "l1": info["l1"], "l3": info["l3"],
                    "is_streak": is_streak, "code": c, "gap": gap, "t0_ret": float(sr["ret"]) * 100,
                    "t0_oc": float(sr["intraday_ret"]) * 100, "t0_zt": int(sr["is_zt"]), "vr_5": float(sr["vr_5"]),
                    "vr_20": float(sr["vr_20"]), "turn": float(sr["turn_pct"]), "fmv": float(sr["float_mv_yi"]),
                    "amt20": float(sr["amt_20d_mean"]), "r5": float(sr["ret_5d"]) * 100, "r20": float(sr["ret_20d"]) * 100,
                    "r60": float(sr["ret_60d"]) * 100, "act_60": float(sr["act_60"]), "lu_20": float(sr["lu_20"]),
                    "asym_40": float(sr["asym_40"]), "asym_120": float(sr["asym_120"]), "asym_acc": float(sr["asym_acc"]),
                    "is_20cm": float(sr["is_20cm"]), "f_qoq": float(sr["fund_cnt_qoq"] or 0),
                    "f_hold": float(sr["fund_hold_pct_float"] or 0), "rz_bps": float(sr["rz_bps"]),
                    "inst_bps": float(sr["inst_bps"]), "lasa": float(sr["lhb_lasa_buy_pct"] or 0),
                    "d1": (bb[1] / bb[0] - 1) * 100, "d5": (b5[1] / bb[0] - 1) * 100 - cd5 - COST_RT,
                    "d10": (b10[1] / bb[0] - 1) * 100 - cd10 - COST_RT, "max15": max(ks) if ks else 0.0,
                })
        prev_l3 = {l3_map[x]["l3"] for x in tids[:2] if x in l3_map}
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"rd089_stock_panel_{tag}.parquet", index=False)
    print(f"[{tag}] Built stock panel: {len(df)} rows across {df['tdt'].nunique()} days")
    return df


if __name__ == "__main__":
    build_stock_panel(RD088 / "rd088_v3_ai_cache.jsonl", "v3")
