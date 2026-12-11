#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_atomic_pit_loader.py — Strict T-1 PIT loader for Table 1, Table 2 (no fwd_*) & Breadth."""
from __future__ import annotations

import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _atomic_common import BREADTH_PQ, SFC_PQ, SIM, SW_PIT_PQ, T2_PQ

T1_NEED_COLS = [
    "date", "code6", "mkt", "is_st", "listed_days", "amt_yi", "amt_20d_mean",
    "turn_pct", "turn_20d_mean", "ret", "ret_5d", "ret_20d", "dd_from_20d_high",
    "dist_ma5", "dist_ma20", "dist_ma60", "zt_cnt_20d", "zt_cnt_60d",
    "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct",
    "real_free_mcap_yi", "lock_top10_pct", "margin_elig", "rz_amt_share",
    "tox_90d", "reg_risk_10d", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt",
]
T2_NEED_COLS = [
    "trade_date", "theme_layer", "theme_id", "score_track4_reflex",
    "score_t4_no_beacon", "score_track2_money", "amt_surge_20d", "F_rotation_velocity",
]


def load_strict_pit_tables(need_pairs: set[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load T-1 features for requested (sig_date, code6) pairs strictly without T0 lookahead."""
    assert "fund_cnt_qoq" not in T1_NEED_COLS
    assert all(not c.startswith("fwd_") for c in T2_NEED_COLS)
    need_c6 = sorted({c6 for _, c6 in need_pairs if "|" not in c6})
    t1 = pq.read_table(SFC_PQ, columns=T1_NEED_COLS, filters=[("mkt", "!=", "30cm")]).to_pandas()
    t1["date"] = t1["date"].astype(str).str[:10]
    t1["code6"] = t1["code6"].astype(str).str.zfill(6)
    t1["t1_amt_rk_pct"] = t1.groupby("date")["amt_yi"].rank(pct=True).astype(np.float32) * 100.0
    t1["t1_ret20_rk_pct"] = t1.groupby("date")["ret_20d"].rank(pct=True).astype(np.float32) * 100.0

    # Restrict to needed codes before rolling 5d LHB transforms (per-stock causal!)
    t1 = t1[t1["code6"].isin(need_c6)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = t1.groupby("code6", sort=False)
    t1["t1_lhb_5d_inst_yi"] = g["lhb_inst_net_yi"].transform(lambda s: s.fillna(0.0).rolling(5, min_periods=1).sum())
    t1["t1_lhb_5d_cnt"] = g["lhb_listed"].transform(lambda s: s.astype(float).rolling(5, min_periods=1).sum())
    t1["t1_amt_ratio20"] = np.where(t1["amt_20d_mean"] > 0, t1["amt_yi"] / t1["amt_20d_mean"], np.nan)
    t1["t1_turn_ratio20"] = np.where(t1["turn_20d_mean"] > 0, t1["turn_pct"] / t1["turn_20d_mean"], np.nan)

    pair_df = pd.DataFrame(sorted({(sd, c6) for sd, c6 in need_pairs if "|" not in c6}), columns=["date", "code6"])
    t1_sub = pair_df.merge(t1, on=["date", "code6"], how="left")
    rename_map = {c: f"t1_{c}" for c in T1_NEED_COLS if c not in ("date", "code6", "mkt", "is_st")}
    t1_sub = t1_sub.rename(columns={**rename_map, "date": "sig_date"})

    # Load Breadth Table (already has T-1 shifted cols on buy_date, plus compute 3d MA strictly ending on sig_date)
    mb = pd.read_parquet(BREADTH_PQ).sort_values("date").reset_index(drop=True)
    mb["date"] = mb["date"].astype(str).str[:10]
    mb["t1_adv_3d_ma"] = mb["adv_pct"].rolling(3, min_periods=1).mean().shift(1)
    mb_lu = mb[["date", "t1_adv_pct", "t1_adv_3d_ma", "t1_mkt_amt_ratio_20d"]].rename(columns={"date": "buy_date"})

    # Load PIT SW2 intervals and Table 2 SW2 ranks
    sys.path.insert(0, str(SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"))
    from _cb_common import load_sw2_pit_intervals, lookup_sw2_pit  # noqa: E402
    sw_iv = load_sw2_pit_intervals()
    t2 = pq.read_table(T2_PQ, columns=T2_NEED_COLS, filters=[("theme_layer", "==", "SW2")]).to_pandas()
    t2["trade_date"] = t2["trade_date"].astype(str).str[:10]
    t2["t1_t2_rk_s4"] = t2.groupby("trade_date")["score_track4_reflex"].rank(ascending=False, method="min")
    t2_map = {
        (r.trade_date, str(r.theme_id)): (
            float(r.score_track4_reflex), float(r.t1_t2_rk_s4), float(r.score_track2_money),
            float(r.score_t4_no_beacon), float(r.amt_surge_20d), float(r.F_rotation_velocity),
        )
        for r in t2.itertuples(index=False)
    }
    return t1_sub, mb_lu, {"sw_iv": sw_iv, "lookup_sw2": lookup_sw2_pit, "t2_map": t2_map}


def attach_pit_features(df: pd.DataFrame, prev_all: dict[str, str], t1_sub: pd.DataFrame,
                        mb_lu: pd.DataFrame, t2_ctx: dict[str, Any]) -> pd.DataFrame:
    """Attach strict T-1 features onto any candidate dataframe (sig_date < buy_date asserted)."""
    out = df.copy()
    bd = out["buy_date"].astype(str).str[:10]
    sd = bd.map(prev_all).fillna("")
    if "sig_date" in out.columns:
        sd_raw = out["sig_date"].astype(str).str[:10]
        use_sd = np.where(sd.str.len() == 10, sd, sd_raw)
    else:
        use_sd = sd.to_numpy()
    out["buy_date"] = bd
    out["sig_date"] = use_sd
    bad = (out["sig_date"] != "") & (out["sig_date"] >= out["buy_date"])
    assert not bad.any(), f"PIT LOOKAHEAD VIOLATION: {out.loc[bad, ['buy_date', 'sig_date']].head()}"
    out["code6"] = out["code6"].astype(str).str.zfill(6)

    # Drop colliding columns before merge
    drop_c = [c for c in t1_sub.columns if c not in ("sig_date", "code6") and c in out.columns]
    if drop_c:
        out = out.drop(columns=drop_c)
    out = out.merge(t1_sub, on=["sig_date", "code6"], how="left")

    drop_mb = [c for c in mb_lu.columns if c != "buy_date" and c in out.columns]
    if drop_mb:
        out = out.drop(columns=drop_mb)
    out = out.merge(mb_lu, on="buy_date", how="left")

    sw_iv, lfn, t2_map = t2_ctx["sw_iv"], t2_ctx["lookup_sw2"], t2_ctx["t2_map"]
    s4s, rks, s2s, s4nb, asgs, rots = [], [], [], [], [], []
    for s_d, c6 in zip(out["sig_date"], out["code6"]):
        sw = lfn(c6, s_d, sw_iv) if ("|" not in c6 and s_d) else ""
        rec = t2_map.get((s_d, sw)) if sw else None
        if rec is None:
            s4s.append(np.nan); rks.append(np.nan); s2s.append(np.nan)
            s4nb.append(np.nan); asgs.append(np.nan); rots.append(np.nan)
        else:
            s4s.append(rec[0]); rks.append(rec[1]); s2s.append(rec[2])
            s4nb.append(rec[3]); asgs.append(rec[4]); rots.append(rec[5])
    out["t1_t2_s4"], out["t1_t2_rk_s4"], out["t1_t2_s2"] = s4s, rks, s2s
    out["t1_t2_s4_nb"], out["t1_t2_asg"], out["t1_t2_rot"] = s4nb, asgs, rots
    out["t1_lhb_inst_net_yi"] = pd.to_numeric(out["t1_lhb_inst_net_yi"], errors="coerce").fillna(0.0)
    out["t1_lhb_youzi_net_yi"] = pd.to_numeric(out["t1_lhb_youzi_net_yi"], errors="coerce").fillna(0.0)
    out["t1_lhb_lasa_buy_pct"] = pd.to_numeric(out["t1_lhb_lasa_buy_pct"], errors="coerce").fillna(0.0)
    out["t1_fund_cnt_strict_pit"] = pd.to_numeric(out["t1_fund_cnt_strict_pit"], errors="coerce").fillna(0.0)
    out["t1_top50_pm_curr_yr_cnt"] = pd.to_numeric(out["t1_top50_pm_curr_yr_cnt"], errors="coerce").fillna(0.0)
    out["t1_margin_elig"] = out["t1_margin_elig"].astype("float64").fillna(0.0)
    out["t1_tox_90d"] = out["t1_tox_90d"].astype("float64").fillna(0.0)
    out["t1_reg_risk_10d"] = pd.to_numeric(out["t1_reg_risk_10d"], errors="coerce").fillna(0.0)
    return out
