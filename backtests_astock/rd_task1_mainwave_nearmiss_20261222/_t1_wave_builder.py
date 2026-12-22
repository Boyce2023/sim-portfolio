#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_wave_builder.py — Strict-PIT Main-Wave daily state & stock Elo builder for Task 1."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
C1_PQ = SIM / "backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RD082_PQ = SIM / "backtests_astock2/rd082_c1_auction_skew_audit/rd082_microstructure_2y.parquet"
MWR_PQ = SIM / "data/mainline_master/mainline_wave_regime_pit.parquet"
ELO_PQ = SIM / "data/mainline_master/stock_wave_elo_pit_5y.parquet"
ADAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"


def build_code_maps(l3_info: dict[str, dict[str, Any]]) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, bool], set[str]]:
    c2l3: dict[str, set[str]] = {}
    c2l1: dict[str, set[str]] = {}
    c_tech: dict[str, bool] = {}
    ta_l3: set[str] = set()
    for l3_id, info in l3_info.items():
        l1 = info["l1"]
        is_ta = bool(info.get("is_table_a", False))
        if is_ta:
            ta_l3.add(l3_id)
        for c in info["codes"]:
            c6 = str(c).zfill(6)
            c2l3.setdefault(c6, set()).add(l3_id)
            c2l1.setdefault(c6, set()).add(l1)
            c_tech[c6] = c_tech.get(c6, False) or is_ta
    return c2l3, c2l1, c_tech, ta_l3


def load_track_ew_momentum(l3_info: dict[str, dict[str, Any]], min_dt: str = "2024-10-01") -> tuple[dict, dict, pd.DataFrame]:
    """Compute strict-PIT equal-weight daily indices for 221 L3 & 32 L1 using adj_close = close / qfq_factor."""
    ad = pd.read_parquet(ADAILY_PQ, columns=["date", "ticker", "close", "qfq_factor"])
    ad["dt"] = ad["date"].astype(str).str[:10]
    ad = ad[ad["dt"] >= min_dt].copy()
    ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
    # Verified empirically: adj_close == close / qfq_factor (median err = 0.000000)
    ad["adj_c"] = ad["close"].to_numpy(float) / ad["qfq_factor"].to_numpy(float)
    ad = ad[np.isfinite(ad["adj_c"]) & (ad["adj_c"] > 0)].sort_values(["code6", "dt"])
    ad["prev_c"] = ad.groupby("code6")["adj_c"].shift(1)
    ad["ret"] = ad["adj_c"] / ad["prev_c"] - 1.0
    # Guard against IPO day-1 / long-suspension spikes
    ad = ad[np.isfinite(ad["ret"]) & (ad["ret"].abs() <= 0.35)].copy()

    # Market equal-weight daily return
    mkt_ret = ad.groupby("dt")["ret"].mean().sort_index()
    cal = list(mkt_ret.index)
    mkt_idx = (1.0 + mkt_ret).cumprod()
    mkt_5d = mkt_idx / mkt_idx.shift(5) - 1.0
    mkt_10d = mkt_idx / mkt_idx.shift(10) - 1.0

    # Build membership tables
    l3_rows, l1_pairs = [], set()
    for l3_id, info in l3_info.items():
        l1 = info["l1"]
        for c in info["codes"]:
            c6 = str(c).zfill(6)
            l3_rows.append((c6, l3_id))
            l1_pairs.add((c6, l1))
    df_l3_map = pd.DataFrame(l3_rows, columns=["code6", "tid"])
    df_l1_map = pd.DataFrame(list(l1_pairs), columns=["code6", "tid"])

    def _compute_panel(df_map: pd.DataFrame) -> dict[str, dict[str, dict[str, Any]]]:
        m = ad[["dt", "code6", "ret"]].merge(df_map, on="code6", how="inner")
        ew = m.groupby(["dt", "tid"])["ret"].mean().unstack("tid").reindex(cal).fillna(0.0)
        idx = (1.0 + ew).cumprod()
        ma5 = idx.rolling(5, min_periods=5).mean()
        ma10 = idx.rolling(10, min_periods=10).mean()
        r5 = idx / idx.shift(5) - 1.0
        r10 = idx / idx.shift(10) - 1.0
        ex5 = r5.sub(mkt_5d, axis=0)
        ex10 = r10.sub(mkt_10d, axis=0)
        rk5 = ex5.rank(axis=1, pct=True)
        abv5 = idx > ma5
        abv10 = idx > ma10
        m5_gt_m10 = ma5 > ma10
        # Active wave: close above MA10 without breaking MA10 for 2 consecutive days
        brk_2d = (~abv10) & (~abv10.shift(1).fillna(False))
        below_any = ~abv10
        active_wave = abv10 | (below_any & (~brk_2d) & abv10.shift(1).fillna(False))

        out: dict[str, dict[str, dict[str, Any]]] = {}
        tids = list(idx.columns)
        for d in cal:
            dd: dict[str, dict[str, Any]] = {}
            r5_row = r5.loc[d]
            ex5_row = ex5.loc[d]
            ex10_row = ex10.loc[d]
            rk5_row = rk5.loc[d]
            a5_row = abv5.loc[d]
            a10_row = abv10.loc[d]
            m510_row = m5_gt_m10.loc[d]
            aw_row = active_wave.loc[d]
            for tid in tids:
                dd[tid] = {
                    "r5": float(r5_row[tid]) if pd.notna(r5_row[tid]) else np.nan,
                    "ex5": float(ex5_row[tid]) if pd.notna(ex5_row[tid]) else np.nan,
                    "ex10": float(ex10_row[tid]) if pd.notna(ex10_row[tid]) else np.nan,
                    "rk5": float(rk5_row[tid]) if pd.notna(rk5_row[tid]) else np.nan,
                    "abv5": bool(a5_row[tid]) if pd.notna(a5_row[tid]) else False,
                    "abv10": bool(a10_row[tid]) if pd.notna(a10_row[tid]) else False,
                    "m5_gt_m10": bool(m510_row[tid]) if pd.notna(m510_row[tid]) else False,
                    "active_ma10": bool(aw_row[tid]) if pd.notna(aw_row[tid]) else False,
                }
            out[d] = dd
        return out

    l3_mom = _compute_panel(df_l3_map)
    l1_mom = _compute_panel(df_l1_map)
    # Build minimal spot table for later Q8 verification
    ad_spot = ad[ad["dt"] >= "2024-12-15"][["dt", "code6", "close", "qfq_factor"]].copy()
    return l3_mom, l1_mom, ad_spot


def load_c1_and_rd082() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Load c1_2y_signals_ssot + rd082_microstructure_2y (strict PIT cols only — NO d1/d5/d10/max15!)."""
    c1_cols = [
        "trade_date", "buy_date", "l3_id_1", "l3_name_1", "l1_name_1",
        "l3_name_2", "l3_name_3", "w_sharp", "bw_hit", "pre_alert",
        "t0_vr", "rel_vr", "rel_vr_climax", "c1_buy", "base_buy",
    ]
    c1 = pd.read_parquet(C1_PQ, columns=c1_cols)
    c1["trade_date"] = c1["trade_date"].astype(str).str[:10]
    c1["buy_date"] = c1["buy_date"].astype(str).str[:10]
    c1 = c1.sort_values("trade_date").reset_index(drop=True)

    rd_cols = ["trade_date", "buy_date", "c1_buy", "std_gap", "top1_pos_share", "hhi_pos", "snr", "skew3", "top1_lead", "mcap_minus_eq"]
    rd = pd.read_parquet(RD082_PQ, columns=rd_cols)
    rd["trade_date"] = rd["trade_date"].astype(str).str[:10]
    rd["buy_date"] = rd["buy_date"].astype(str).str[:10]
    rd["rd082_strong"] = rd["c1_buy"].fillna(False).astype(bool) & (
        (rd["std_gap"].fillna(-999) >= 2.0) | (rd["top1_pos_share"].fillna(-999) >= 0.45)
    )
    rd["rd082_both"] = rd["c1_buy"].fillna(False).astype(bool) & (
        (rd["std_gap"].fillna(-999) >= 2.0) & (rd["top1_pos_share"].fillna(-999) >= 0.45)
    )
    merged = c1.merge(rd.drop(columns=["buy_date", "c1_buy"]), on="trade_date", how="left")
    merged["rd082_strong"] = merged["rd082_strong"].fillna(False).astype(bool)
    merged["rd082_both"] = merged["rd082_both"].fillna(False).astype(bool)

    # Precompute exact consecutive #1 streaks for L3 and L1 as of trade_date (strict <= trade_date)
    strk_l3, strk_l1 = [], []
    pl3 = pl1 = ""
    cl3 = cl1 = 0
    for r in merged.itertuples(index=False):
        if r.l3_id_1 == pl3:
            cl3 += 1
        else:
            pl3, cl3 = r.l3_id_1, 1
        if r.l1_name_1 == pl1:
            cl1 += 1
        else:
            pl1, cl1 = r.l1_name_1, 1
        strk_l3.append(cl3)
        strk_l1.append(cl1)
    merged["strk_l3_top1"] = strk_l3
    merged["strk_l1_top1"] = strk_l1

    by_td = {r["trade_date"]: r for r in merged.to_dict("records")}
    by_bd = {r["buy_date"]: r for r in merged.to_dict("records")}
    td_cal = list(merged["trade_date"])
    return merged, by_td, by_bd, {r["trade_date"]: r for r in rd.to_dict("records")}, td_cal


def load_mwr_pit() -> tuple[list[str], dict[str, dict[str, str]]]:
    """Load monthly mainline_wave_regime_pit L1 tags indexed by as_of_date."""
    mwr = pd.read_parquet(MWR_PQ, columns=["as_of_date", "level", "l1_name", "regime_tag"])
    mwr = mwr[mwr["level"] == "L1"].copy()
    mwr["as_of_date"] = mwr["as_of_date"].astype(str).str[:10]
    by_dt: dict[str, dict[str, str]] = {}
    for d, g in mwr.groupby("as_of_date"):
        by_dt[d] = dict(zip(g["l1_name"], g["regime_tag"]))
    return sorted(by_dt.keys()), by_dt


def load_stock_elo_lookup(df_keys: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    """For each (sig_date, code6) needed, find latest strictly PIT row (as_of_date <= sig_date) in stock_wave_elo_pit_5y."""
    elo = pd.read_parquet(
        ELO_PQ,
        columns=["as_of_date", "code6", "l1_name", "stock_ml_rank", "core_tier", "total_score", "rank_in_l2", "wave_elo_score", "wave_elo_rank_in_l2", "fatigue_stage", "lead_cnt"],
    )
    elo["as_of_date"] = elo["as_of_date"].astype(str).str[:10]
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo = elo[elo["as_of_date"] >= "2024-01-01"].copy()
    # Keep best row per (as_of_date, code6) — prioritize stock_ml_rank == 1, then highest total_score
    elo = elo.sort_values(["code6", "as_of_date", "stock_ml_rank", "total_score"], ascending=[True, True, True, False])
    elo_dedup = elo.drop_duplicates(subset=["code6", "as_of_date"], keep="first")
    by_code: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}
    for c6, g in elo_dedup.groupby("code6"):
        by_code[c6] = (list(g["as_of_date"]), g.to_dict("records"))

    import bisect
    out: dict[tuple[str, str], dict[str, Any]] = {}
    pairs = df_keys[["sig_date", "code6"]].drop_duplicates().itertuples(index=False)
    for sd, c6 in pairs:
        s = str(sd)[:10]
        c = str(c6).zfill(6)
        item = by_code.get(c)
        if not item:
            continue
        dts, recs = item
        idx = bisect.bisect_right(dts, s) - 1
        if idx >= 0:
            out[(s, c)] = recs[idx]
    return out
