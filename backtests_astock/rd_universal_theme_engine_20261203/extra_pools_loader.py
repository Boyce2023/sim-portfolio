#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
extra_pools_loader.py — Load Buwen Priority #2 (fangong full candidate pools)
and #3 (high_dragon full candidate pools with PIT D2 open->D3 close simulation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from theme_config import SIM

JS_PQ = SIM / "backtests_astock/v22_jiushi_short_20261201/data/jiushi_candidates_and_prototypes.parquet"
W2_PQ = SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet"
HD_PQ = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/cand_high_dragon.parquet"
HD_V5_PKL = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/v5_enriched_119.pkl"
A_DAILY = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELIST = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"


def load_fangong_pools() -> dict[str, pd.DataFrame]:
    """Load w2 p_gate==0 (2859) and T0_TAPE 20cm full candidate pool (~4300)."""
    w2 = pd.read_parquet(W2_PQ)
    w2 = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"])].copy()
    w2["code6"] = w2["code6"].astype(str).str.zfill(6)
    w2["buy_date"] = w2["buy_date"].astype(str).str[:10]
    w2["exit_date"] = w2["exit_date_h5"].astype(str).str[:10]
    w2["t0_date"] = w2["t0_date"].astype(str).str[:10]
    w2 = w2.drop_duplicates(["t0_date", "code6"]).copy()
    w2 = w2[w2["gap_t1"].between(-0.08, 0.08)].copy()
    w2["score"] = w2["M4_PureTape_Integer"].astype(float)
    w2["net_ret"] = (1.0 + w2["ret_h5"].astype(float)) * 0.997 - 1.0  # align 30bps RT
    w2["strategy"] = "fangong_w2"
    w2["pool"] = "fangong_w2"
    w2["open_pct"] = w2["gap_t1"].astype(float) * 100.0

    js = pd.read_parquet(JS_PQ)
    jt = js[(js["record_kind"] == "CANDIDATE") & (js["t0_def"] == "T0_TAPE") & (js["board"] == "20cm")].copy()
    jt["code6"] = jt["ticker"].astype(str).str[:6]
    jt["t0_date"] = jt["t0_date"].astype(str).str[:10]
    jt["buy_date"] = jt["t1_date"].astype(str).str[:10]
    jt["exit_date"] = jt["H5_CLOSE_exit_date"].astype(str).str[:10]
    jt = jt[(jt["fmv_yi"] <= 100.0) & (jt["amt20_yi"] >= 1.0) & (jt["gap_t1"].between(-0.08, 0.08)) & jt["H5_CLOSE"].notna()].copy()
    # Map code6 -> stock name from w2 + industry.csv for Flash News matching
    ind_df = pd.read_csv(SIM / "backtest/2026-10-15-review2022/industry.csv")
    nm_map = dict(zip(ind_df["code"].astype(str).str[-6:], ind_df["code_name"].fillna("")))
    nm_map.update(dict(zip(w2["code6"], w2["name"].astype(str))))
    jt["name"] = jt["code6"].map(nm_map).fillna(jt["code6"])
    jt["score"] = jt["r1_t0"].astype(float) * 100.0
    jt["net_ret"] = (1.0 + jt["H5_CLOSE"].astype(float)) * 0.997 - 1.0
    jt["strategy"] = "fangong_t0_20cm"
    jt["pool"] = "fangong_t0_20cm"
    jt["open_pct"] = jt["gap_t1"].astype(float) * 100.0

    return {"fangong_w2": w2.reset_index(drop=True), "fangong_t0_20cm": jt.reset_index(drop=True)}


def load_high_dragon_pools(fee: float = 0.0030) -> dict[str, pd.DataFrame]:
    """Load v5_enriched_119 and full cand_high_dragon simulated strictly on D2 open -> D3 close."""
    v5 = pd.read_pickle(HD_V5_PKL)
    v5["code6"] = v5["code"].astype(str).str.zfill(6)
    v5["buy_date"] = v5["buy_date"].astype(str).str[:10]
    v5["exit_date"] = v5["buy_date"]
    v5["net_ret"] = v5["ret_e2"].astype(float)
    v5["score"] = v5.get("st0", 0).astype(float)
    v5["strategy"] = "high_v5_119"
    v5["pool"] = "high_v5_119"
    v5["open_pct"] = v5.get("op2", 0.0).astype(float) * 100.0

    hd = pd.read_parquet(HD_PQ)
    brk = hd[~hd["is_zt_today"]].copy()
    brk["code6"] = brk["code"].astype(str).str.zfill(6)
    brk["d1_date"] = brk["buy_date"].astype(str).str[:10]
    codes = set(brk["code6"])

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close"]
    p1 = pd.read_parquet(A_DAILY, columns=cols, filters=[("date", ">=", pd.Timestamp("2021-12-01"))])
    p2 = pd.read_parquet(A_DELIST, columns=cols, filters=[("date", ">=", pd.Timestamp("2021-12-01"))])
    px = pd.concat([p1, p2], ignore_index=True)
    px["code6"] = px["ticker"].astype(str).str[:6]
    px = px[px["code6"].isin(codes)].copy()
    px["dt"] = px["date"].dt.strftime("%Y-%m-%d")
    px = px.sort_values(["code6", "dt"]).drop_duplicates(["code6", "dt"]).reset_index(drop=True)
    px["adjf"] = px["adj_close"] / px["open"].where(px["open"] > 0, np.nan)
    px["adj_o"] = px["open"] * (px["adj_close"] / px["close"])

    bars = {}
    for c6, g in px.groupby("code6", sort=False):
        dts = g["dt"].values
        bars[c6] = (dts, {d: i for i, d in enumerate(dts)}, g["open"].values, g["high"].values, g["low"].values, g["close"].values, g["adj_o"].values, g["adj_close"].values)

    rows = []
    for r in brk.itertuples(index=False):
        b = bars.get(r.code6)
        if b is None:
            continue
        dts, d2p, op, hi, lo, cl, ao, ac = b
        i1 = d2p.get(r.d1_date)
        if i1 is None or i1 + 2 >= len(dts):
            continue
        i2 = i1 + 1
        d2_dt = str(dts[i2])
        if d2_dt > "2026-11-30" or d2_dt < "2021-01-01":
            continue
        pre_c2 = float(cl[i1]) * (float(ac[i1]) / float(cl[i1])) / (float(ac[i2]) / float(cl[i2])) if cl[i1] > 0 and cl[i2] > 0 else float(cl[i1])
        # D2 tradability: exclude one-word ZT or limit-down open
        zt_px2 = round(pre_c2 * 1.10, 2)
        dt_px2 = round(pre_c2 * 0.90, 2)
        if op[i2] <= 0 or (abs(hi[i2] - lo[i2]) <= 1e-4 and op[i2] >= zt_px2 - 0.01) or op[i2] <= dt_px2 + 0.011:
            continue
        # Exit on D3 close (delay if yizi limit-down)
        i3 = i2 + 1
        while i3 < len(dts) - 1 and (abs(hi[i3] - lo[i3]) <= 1e-4 and ac[i3] <= ac[i3 - 1] * 0.905):
            i3 += 1
        if ao[i2] <= 0 or ac[i3] <= 0:
            continue
        net_r = (float(ac[i3]) / float(ao[i2])) * (1.0 - fee) - 1.0
        rows.append({
            "buy_date": d2_dt, "exit_date": str(dts[i3]), "d1_date": r.d1_date,
            "code6": r.code6, "name": str(r.name), "strategy": "high_cand_all", "pool": "high_cand_all",
            "score": float(r.s_prior), "prev_streak": int(r.prev_streak),
            "d1_yang": int(float(r.pct) > float(r.open_pct)),
            "open_pct": float(op[i2] / max(pre_c2, 1e-6) - 1.0) * 100.0,
            "net_ret": float(net_r),
        })

    return {"high_v5_119": v5.reset_index(drop=True), "high_cand_all": pd.DataFrame(rows)}
