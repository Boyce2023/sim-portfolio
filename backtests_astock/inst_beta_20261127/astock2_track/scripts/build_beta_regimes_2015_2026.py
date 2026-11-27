#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2A: 2015-2026 Strict PIT Beta Regime Matrix (2D Orthogonal: Driver x Pace)
Includes:
  - RD027/RD029/V3 Waterpool & Four Gates strictly PIT
  - CSRC L2 PIT industry dispersion & Top-3 sector excess (zero survivorship bias)
  - 20cm (ChiNext 300/301 + STAR 688/689) & 30cm (BSE bj_daily.parquet) features
  - RD050 86-ETF flow/volume spikes + US commodities & macro (strictly T-1 US -> T CN)
  - All dynamic market-cap quantiles (P50/P70/P80/P90/P95) + 6 absolute cap tiers
  - Hard 2024-12-31 truncation zero-diff verification (max_abs_diff == 0.0)
"""
import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 violation"
assert "akshare" not in sys.modules, "Forbidden akshare import"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
OUT_DIR = os.path.join(ROOT, "sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
os.makedirs(OUT_DIR, exist_ok=True)

PILLAR_DIR = os.path.join(ROOT, "output/china_policy_macro_rd027_20261125/data_pillars")
POLY_DIR = os.path.join(ROOT, "output/csrc_policy_100factors_20261114/policy_polymarket_v1")
NT_DIR = os.path.join(ROOT, "output/csrc_policy_100factors_20261114/national_team")
PRICE_DIR = os.path.join(ROOT, "sim-portfolio/data/cn_hk_price_db")
US_DIR = os.path.join(ROOT, "sim-portfolio/data/us_price_db")
RD050_ETF_PATH = os.path.join(ROOT, "sim-portfolio/backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet")
MARKET_PANEL_PATH = os.path.join(POLY_DIR, "daily_market_panel_v2_latest.parquet")
CSRC_IND_PATH = os.path.join(ROOT, "sim-portfolio/data/csrc_industry_pit_clean.csv")

sys.path.insert(0, os.path.join(ROOT, "sim-portfolio/backtests_astock2/china_policy_macro_rd027"))
from pit_utils import build_pit_mapper, causal_rolling_pct, pit_asof_join

PANEL_SECTORS = {
    "brokerage": "券商",
    "bank_idx": "银行",
    "new_energy": "新能源",
    "baijiu": "白酒",
    "pharma": "医药",
    "soe_reform": "国企改革",
    "central_soe": "央企",
    "defense": "军工",
    "media_ai": "传媒AI",
    "tmt_info": "TMT信息",
    "cons_opt": "可选消费",
    "real_estate": "地产",
    "semi_etf": "半导体",
    "csi_div": "红利",
}


def _rss_gb() -> float:
    # ru_maxrss is bytes on macOS
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)


def _map_event_obs_idx(event_dates: pd.Series, release_slots: pd.Series | None, cal_dates: list[str], cal_arr: np.ndarray, d2i: dict[str, int]) -> np.ndarray:
    """Strictly causal mapping of event_date + release_slot onto trading calendar index."""
    n = len(cal_dates)
    out = np.full(len(event_dates), n + 999, dtype=int)
    slots = release_slots.fillna("AMC").astype(str).str.upper().tolist() if release_slots is not None else ["AMC"] * len(event_dates)
    for k, (raw_d, sl) in enumerate(zip(event_dates, slots)):
        dt = str(raw_d)[:10]
        if dt in d2i:
            idx = d2i[dt]
            # BMO / INTRADAY visible at day T close; AMC visible at T+1 close
            out[k] = idx if sl in ("BMO", "INTRADAY") else (idx + 1)
        else:
            pos = int(np.searchsorted(cal_arr, dt, side="right"))
            if pos < n:
                out[k] = pos
    return out


def _calc_waterpool_score_series(p: pd.DataFrame, ev: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Reproduce strictly causal 0-100 RD027 Tool1 Waterpool Score on truncated calendar."""
    p_dates = p["date"].tolist()
    p_d2i = {d: i for i, d in enumerate(p_dates)}
    t_arr = np.array(p_dates)
    n = len(p_dates)

    ev = ev.copy()
    ev["p_obs"] = _map_event_obs_idx(ev["event_date"], ev.get("release_slot"), p_dates, t_arr, p_d2i)
    ev = ev[ev["p_obs"] < n].copy()

    m_g1 = (ev["ipo_supply_tightening"] >= 1) | (ev["share_reduction_crackdown"] >= 1) | ev["hard_levers_joined"].fillna("").str.contains("IPO_PAUSE", regex=True)
    m_g2 = (
        (ev["action_verb_stage"] == "HARD_ACTION_NOW")
        & (
            ev["authority_level"].isin(["PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM", "FISCAL_SASAC", "STATE_COUNCIL_EXEC", "FSDC_VICE_PREMIER", "JOINT_MINISTRY_SCIO"])
            | ev["hard_levers_joined"].fillna("").str.contains("PBOC_SFISF|HUIJIN_BUY|FISCAL_CAPITAL_INJECT", regex=True)
        )
        & (ev["market_rescue_signal"] >= 1)
    )
    m_g3 = ev["authority_level"].isin([
        "POLITBURO", "CENTRAL_ECON_CONF", "CENTRAL_FIN_CONF",
        "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "FSDC_VICE_PREMIER"
    ]) & ((ev["market_rescue_signal"] >= 1) | (ev["liquidity_long_term_capital"] >= 1))
    m_tight = (ev["market_rescue_signal"] <= -1) | (ev["speculation_fraud_crackdown"] >= 1)

    idx_g1 = ev.loc[m_g1, "p_obs"].to_numpy(int)
    idx_g2 = ev.loc[m_g2, "p_obs"].to_numpy(int)
    idx_g3 = ev.loc[m_g3, "p_obs"].to_numpy(int)
    idx_tight = ev.loc[m_tight, "p_obs"].to_numpy(int)

    tm_s = tm.sort_values("tradable_date").copy()
    tm_s["tm_obs"] = [int(np.searchsorted(t_arr, str(d)[:10], side="left")) for d in tm_s["tradable_date"]]
    tm_s = tm_s[tm_s["tm_obs"] < n].copy()

    rows = []
    for i in range(n):
        r = p.iloc[i]
        eqs = r["eq_supply_pct_mcap"]
        mcrash = pd.notna(r["margin_chg_20d_pct"]) and r["margin_chg_20d_pct"] < -0.08
        if mcrash:
            g1 = 0
        else:
            g1 = 4 if (pd.notna(eqs) and eqs <= 0.20) else (2 if (pd.notna(eqs) and eqs <= 0.35) else 0)
            if np.any((idx_g1 >= i - 59) & (idx_g1 <= i)) or (pd.notna(r["ipo_raised_yi"]) and r["ipo_raised_yi"] <= 40.0):
                g1 += 3

        g2 = 5 if np.any((idx_g2 >= i - 39) & (idx_g2 <= i)) else 0
        rc = r["rate_chg_120d"]
        if pd.notna(rc) and rc < -0.05:
            g2 += 3
        elif pd.notna(rc) and rc > 0.05:
            g2 -= 2
        if pd.notna(r["v3_max_10d"]) and r["v3_max_10d"] >= 60:
            g2 += 2
        elif pd.notna(r["etf_flow_20d"]) and r["etf_flow_20d"] > 100.0:
            g2 += 2
        g2 = int(np.clip(g2, 0, 10))

        g3 = 5 if np.any((idx_g3 >= i - 59) & (idx_g3 <= i)) else 1
        if np.any((idx_g3 >= i - 19) & (idx_g3 <= i)):
            g3 += 3
        elif int(np.sum((idx_tight >= i - 19) & (idx_tight <= i))) >= 2:
            g3 = max(0, g3 - 1)
        g3 = int(np.clip(g3, 0, 8))
        s_a = int(np.clip(g1 + g2 + g3, 0, 25))

        pct_wp = r["wp_net_pct_5y"]
        nw = r["net_waterpool_trading_pct_mcap"]
        if pd.notna(pct_wp):
            b1 = 8 if pct_wp >= 0.70 else (6 if pct_wp >= 0.45 else (3 if pct_wp >= 0.25 else 0))
        else:
            b1 = 7 if (pd.notna(nw) and nw >= -0.08) else (4 if (pd.notna(nw) and nw >= -0.25) else 1)
        nid = r["net_waterpool_incl_div_pct_mcap"]
        b2 = 6 if (pd.notna(nid) and nid >= 0.10) else (4 if (pd.notna(nid) and nid >= -0.10) else 0)
        b3 = 6 if (pd.notna(eqs) and eqs <= 0.15) else (4 if (pd.notna(eqs) and eqs <= 0.25) else (2 if (pd.notna(eqs) and eqs <= 0.40) else 0))
        s_b = int(b1 + b2 + b3)

        e300 = r["erp_csi300_pct"]
        ea = r["erp_all_a_median_pct"]
        c1 = 8 if (pd.notna(e300) and e300 >= 5.5) else (6 if (pd.notna(e300) and e300 >= 4.0) else (4 if (pd.notna(e300) and e300 >= 2.5) else (2 if (pd.notna(e300) and e300 >= 1.0) else 0)))
        c2 = 8 if (pd.notna(ea) and ea >= 0.0) else (6 if (pd.notna(ea) and ea >= -0.6) else (4 if (pd.notna(ea) and ea >= -1.2) else (2 if (pd.notna(ea) and ea >= -1.6) else 0)))
        ma2 = r["pct_above_ma200"]
        ab60 = int(r["bench_above_ma60"])
        if pd.isna(ma2):
            c3 = 4
        elif (pd.notna(ea) and ea < -1.5) and ma2 >= 0.85:
            c3 = 0
        elif ma2 < 0.20:
            c3 = 9 if (g2 >= 5 and g3 >= 5) else (5 if ab60 == 1 else 1)
        elif ab60 == 1 and 0.35 <= ma2 <= 0.90:
            c3 = 9
        elif ab60 == 1:
            c3 = 6
        else:
            c3 = 3
        s_c = int(c1 + c2 + c3)

        tm_past = tm_s[tm_s["tm_obs"] <= i]
        if tm_past.empty:
            s_d = 5
        else:
            lt = tm_past.iloc[-1]
            ms = int(lt["macro_stance_score"])
            d1 = 9 if ms >= 5 else (7 if ms >= 3 else (5 if ms >= 1 else (3 if ms >= -1 else 0)))
            age = i - int(lt["tm_obs"])
            dms = int(lt["delta_macro_stance"])
            deq = int(lt["delta_equity"])
            if age <= 90 and (dms >= 2 or int(lt["surprise_direction"]) > 0):
                d2 = 6
            elif age <= 90 and (dms >= 1 or deq >= 1):
                d2 = 4
            elif dms <= -2 or int(lt["tone_deleveraging"]) <= -2:
                d2 = 0
            elif ms >= 4:
                d2 = 4
            else:
                d2 = 2
            s_d = int(d1 + d2)

        m12 = r["cn_m1_m2_diff"]
        m12_m = r["cn_m1_m2_diff_mom"]
        e1 = 4 if (pd.notna(m12_m) and m12_m > 0) else (2 if (pd.notna(m12) and m12 <= -5.5) else 1)
        pmi = r["cn_pmi_mfg"]
        e2 = 4 if (pd.notna(rc) and rc < -0.05) else (0 if (pd.notna(rc) and rc > 0.05) else (3 if (pd.notna(pmi) and pmi >= 50.5) else 2))
        sp = r["cn_us_10y_spread_bp"]
        e3 = 4 if (pd.notna(sp) and sp >= 80) else (3 if (pd.notna(sp) and sp >= 0) else (1 if (pd.notna(sp) and sp >= -150) else 0))
        fx = r["usdcny_chg_60d"]
        e4 = 3 if (pd.notna(fx) and fx <= -0.02) else (2 if (pd.notna(fx) and fx <= 0.04) else 0)
        s_e = int(e1 + e2 + e3 + e4)

        rows.append(int(np.clip(s_a + s_b + s_c + s_d + s_e, 0, 100)))
    return pd.Series(rows, index=p.index, name="waterpool_score_pit")


def _load_us_features(cal_dates: list[str], cutoff_date: str | None) -> pd.DataFrame:
    """Load US commodities & macro indices, strictly T-1 US close aligned to A-share T day."""
    base = pd.DataFrame({"dt": pd.to_datetime(cal_dates)})
    cut_ts = pd.Timestamp(cutoff_date) if cutoff_date else None

    def _read_us(rel_path: str, val_col: str = "close") -> pd.DataFrame:
        df = pd.read_parquet(os.path.join(US_DIR, rel_path))
        idx = pd.to_datetime(df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        s = pd.DataFrame({"us_dt": idx.normalize(), "val": pd.to_numeric(df[val_col], errors="coerce")})
        s = s.dropna(subset=["val"]).drop_duplicates(subset=["us_dt"]).sort_values("us_dt").reset_index(drop=True)
        if cut_ts is not None:
            s = s[s["us_dt"] < cut_ts].copy().reset_index(drop=True)
        return s

    specs = [
        ("commodities/HG_F.parquet", "close", "us_copper", "ret"),
        ("commodities/GC_F.parquet", "close", "us_gold", "ret"),
        ("commodities/CL_F.parquet", "close", "us_wti", "ret"),
        ("commodities/NG_F.parquet", "close", "us_ng", "ret"),
        ("benchmarks/TNX.parquet", "close", "us_tnx", "level_chg"),
        ("benchmarks/DX-Y_NYB.parquet", "close", "us_dxy", "ret_level"),
        ("benchmarks/VIX.parquet", "close", "us_vix", "level"),
        ("macro/BAA10Y.parquet", "value", "us_baa10y", "level_chg"),
        ("macro/BAMLH0A0HYM2.parquet", "value", "us_hy_oas", "level"),
    ]
    out = pd.DataFrame({"date": cal_dates})
    cu_vals, au_vals = None, None
    for path, col, name, mode in specs:
        s = _read_us(path, col)
        if "ret" in mode:
            s[f"{name}_ret5d_t1"] = s["val"] / s["val"].shift(5) - 1.0
            s[f"{name}_ret20d_t1"] = s["val"] / s["val"].shift(20) - 1.0
        if "level" in mode:
            s[f"{name}_level_t1"] = s["val"]
        if "chg" in mode:
            s[f"{name}_chg20d_t1"] = s["val"] - s["val"].shift(20)
        if name == "us_copper":
            cu_vals = s[["us_dt", "val"]].rename(columns={"val": "cu"})
        elif name == "us_gold":
            au_vals = s[["us_dt", "val"]].rename(columns={"val": "au"})

        feat_cols = [c for c in s.columns if c.endswith("_t1")]
        # allow_exact_matches=False -> strictly us_dt < A-share dt (US overnight close before CN open!)
        j = pd.merge_asof(
            base, s[["us_dt"] + feat_cols],
            left_on="dt", right_on="us_dt",
            direction="backward", allow_exact_matches=False,
            tolerance=pd.Timedelta(days=15),
        )
        for c in feat_cols:
            out[c] = j[c].to_numpy(float)

    # Copper / Gold ratio 20d return
    if cu_vals is not None and au_vals is not None:
        cg = cu_vals.merge(au_vals, on="us_dt", how="inner").sort_values("us_dt")
        cg["ratio"] = cg["cu"] / cg["au"].replace(0, np.nan)
        cg["us_cu_au_ratio_ret20_t1"] = cg["ratio"] / cg["ratio"].shift(20) - 1.0
        j = pd.merge_asof(
            base, cg[["us_dt", "us_cu_au_ratio_ret20_t1"]],
            left_on="dt", right_on="us_dt",
            direction="backward", allow_exact_matches=False,
            tolerance=pd.Timedelta(days=15),
        )
        out["us_cu_au_ratio_ret20_t1"] = j["us_cu_au_ratio_ret20_t1"].to_numpy(float)

    return out


def _load_rd050_etf_features(cal_dates: list[str], cutoff_date: str | None, csi300_ret_20d: pd.Series) -> pd.DataFrame:
    """Compute strictly causal 86-ETF features from RD050 etf_pit_daily.parquet (2020-01-02+)."""
    etf = pd.read_parquet(RD050_ETF_PATH, columns=["dt", "code", "grp", "close_qfq", "volume", "list_dt", "pit_eligible"])
    etf["date"] = pd.to_datetime(etf["dt"]).dt.strftime("%Y-%m-%d")
    etf["list_dt_s"] = etf["list_dt"].astype(str).str[:10]
    if cutoff_date is not None:
        etf = etf[etf["date"] <= cutoff_date].copy()
    etf = etf[(etf["pit_eligible"] == True) & (etf["list_dt_s"] <= etf["date"])].copy()
    etf = etf.sort_values(["code", "date"]).reset_index(drop=True)

    g = etf.groupby("code", sort=False)
    etf["ret20"] = etf["close_qfq"] / g["close_qfq"].shift(20) - 1.0
    etf["vol_med20"] = g["volume"].transform(lambda s: s.rolling(20, min_periods=10).median().shift(1))
    etf["vol_spike"] = etf["volume"] / etf["vol_med20"].replace(0, np.nan)
    etf["is_spike"] = (etf["vol_spike"] >= 1.8).astype(float)

    daily_cnt = etf.groupby("date")["code"].count()
    daily_spk = etf.groupby("date")["is_spike"].mean()
    daily_disp = etf.groupby("date")["ret20"].std()

    grp_ret20 = etf.groupby(["date", "grp"])["ret20"].mean().reset_index()
    top3_grp = (
        grp_ret20.sort_values(["date", "ret20"], ascending=[True, False])
        .groupby("date")
        .head(3)
        .groupby("date")["ret20"]
        .mean()
    )

    res = pd.DataFrame({"date": cal_dates})
    res["rd050_etf_cnt"] = res["date"].map(daily_cnt).to_numpy(float)
    res["rd050_etf_vol_spike_ratio"] = res["date"].map(daily_spk).to_numpy(float)
    res["rd050_etf_ret_disp_20d"] = res["date"].map(daily_disp).to_numpy(float)
    res["rd050_etf_top3_grp_excess_20d"] = res["date"].map(top3_grp).to_numpy(float) - csi300_ret_20d.to_numpy(float)
    # Explicitly NaN prior to 2020-01-02
    pre_mask = res["date"] < "2020-01-02"
    for c in ["rd050_etf_cnt", "rd050_etf_vol_spike_ratio", "rd050_etf_ret_disp_20d", "rd050_etf_top3_grp_excess_20d"]:
        res.loc[pre_mask, c] = np.nan
    return res


def _build_stock_and_sector_panel(cal_dates: list[str], cutoff_date: str | None, csi300_ret_20d: pd.Series):
    """
    Compute memory-safe (<1.2GB RSS), survivorship-bias-free stock cross-section, PIT CSRC L2 industry
    dispersion/excess, 20cm/30cm board indices, and investable daily-rebalanced EW returns via 4 date chunks.
    """
    cut_str = cutoff_date if cutoff_date else "2099-12-31"
    cols = ["date", "ticker", "close", "adj_close", "amount", "oshare"]

    # Load PIT CSRC L2 Industry table once (tiny, ~6k rows)
    ind = pd.read_csv(CSRC_IND_PATH)
    ind["ticker"] = ind["code"].astype(str).str[3:] + "." + ind["code"].astype(str).str[:2].str.upper()
    ind["start_date"] = ind["start_date"].astype(str).str[:10]
    if cutoff_date is not None:
        ind = ind[ind["start_date"] <= cutoff_date].copy()
    ind = ind.sort_values(["ticker", "start_date"]).reset_index(drop=True)
    ind_cnt = ind.groupby("ticker")["industry"].nunique()
    static_map = ind[ind["ticker"].isin(set(ind_cnt[ind_cnt == 1].index))].drop_duplicates("ticker").set_index("ticker")["industry"].to_dict()
    dyn_tickers = set(ind_cnt[ind_cnt > 1].index)
    dyn_ind = ind[ind["ticker"].isin(dyn_tickers)].copy()
    dyn_ind["start_ts"] = pd.to_datetime(dyn_ind["start_date"])

    # Stream a_daily.parquet 1 row-group at a time (~70MB max) + a_delisted_daily (16MB),
    # compute per-ticker causal features, and bin into 4 compact date shards to keep RSS < 1.3 GB.
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    cut_ts = pd.Timestamp(cut_str) if cutoff_date else pd.Timestamp("2099-12-31")
    min_ts = pd.Timestamp("2013-06-01")

    shard_bounds = [("2014-01-01", "2016-12-31"), ("2017-01-01", "2019-12-31"), ("2020-01-01", "2022-12-31"), ("2023-01-01", "2099-12-31")]
    shard_lists = [[] for _ in shard_bounds]
    seen_ad_tickers = set()

    def _process_stk_batch(stk_df: pd.DataFrame):
        if stk_df.empty:
            return
        for nc in ["close", "adj_close", "amount", "oshare"]:
            stk_df[nc] = stk_df[nc].astype(np.float32)
        stk_df["date_str"] = pd.to_datetime(stk_df["date"]).dt.strftime("%Y-%m-%d")
        stk_df = stk_df.sort_values(["ticker", "date_str"]).drop_duplicates(subset=["ticker", "date_str"], keep="first").drop(columns=["date"]).reset_index(drop=True)
        stk_df["px"] = stk_df["adj_close"].where(stk_df["adj_close"] > 0, stk_df["close"]).astype(np.float32)
        g = stk_df.groupby("ticker", sort=False)
        stk_df["ret_1d"] = (stk_df["px"] / g["px"].shift(1) - 1.0).astype(np.float32)
        ma60_s = g["px"].rolling(60, min_periods=40).mean().droplevel(0).to_numpy(np.float32)
        stk_df["above_ma60"] = (stk_df["px"].to_numpy(np.float32) > ma60_s).astype(np.float32)
        del ma60_s
        stk_df["mcap_yi"] = ((stk_df["close"] * stk_df["oshare"]) / 1e8).astype(np.float32)
        stk_df["prev_mcap_yi"] = g["mcap_yi"].shift(1).astype(np.float32)
        stk_df["bar_num"] = g.cumcount().astype(np.int32)
        stk_df["amt_yi"] = (stk_df["amount"] / 1e8).astype(np.float32)
        valid = (
            (stk_df["date_str"] >= "2014-01-01") & (stk_df["date_str"] <= cut_str)
            & (stk_df["bar_num"] >= 20) & (stk_df["amount"] > 0) & stk_df["ret_1d"].notna() & np.isfinite(stk_df["ret_1d"])
        )
        sub = stk_df.loc[valid, ["date_str", "ticker", "ret_1d", "above_ma60", "prev_mcap_yi", "amt_yi"]].copy()
        if sub.empty:
            return
        for si, (s_lo, s_hi) in enumerate(shard_bounds):
            if s_lo > cut_str:
                continue
            m = (sub["date_str"] >= s_lo) & (sub["date_str"] <= min(s_hi, cut_str))
            if m.any():
                shard_lists[si].append(sub.loc[m].copy())

    pf_ad = pq.ParquetFile(os.path.join(PRICE_DIR, "a_daily.parquet"))
    carry_df = None
    for rg_idx in range(pf_ad.num_row_groups):
        tbl = pf_ad.read_row_group(rg_idx, columns=cols)
        df_rg = tbl.to_pandas(self_destruct=True)
        del tbl
        df_rg = df_rg[(df_rg["date"] >= min_ts) & (df_rg["date"] <= cut_ts)].copy()
        if carry_df is not None and not carry_df.empty:
            df_rg = pd.concat([carry_df, df_rg], ignore_index=True)
            carry_df = None
        if df_rg.empty:
            continue
        if rg_idx < pf_ad.num_row_groups - 1:
            last_tkr = df_rg["ticker"].iloc[-1]
            m_last = df_rg["ticker"] == last_tkr
            carry_df = df_rg.loc[m_last].copy()
            proc_rg = df_rg.loc[~m_last].copy()
        else:
            proc_rg = df_rg
        del df_rg
        if not proc_rg.empty:
            seen_ad_tickers.update(proc_rg["ticker"].unique().tolist())
            _process_stk_batch(proc_rg)
        del proc_rg
        gc.collect()
        pa.default_memory_pool().release_unused()

    if carry_df is not None and not carry_df.empty:
        seen_ad_tickers.update(carry_df["ticker"].unique().tolist())
        _process_stk_batch(carry_df)
        del carry_df

    dl_tbl = ds.dataset(os.path.join(PRICE_DIR, "a_delisted_daily.parquet")).to_table(
        columns=cols, filter=(ds.field("date") >= min_ts) & (ds.field("date") <= cut_ts)
    )
    dl_df = dl_tbl.to_pandas(self_destruct=True)
    del dl_tbl
    if not dl_df.empty:
        dl_df = dl_df[~dl_df["ticker"].isin(seen_ad_tickers)].copy()
        _process_stk_batch(dl_df)
    del dl_df
    gc.collect()
    pa.default_memory_pool().release_unused()

    lc_parts, ind_parts, tot_amt_parts = [], [], []
    bucket_names = [
        "q_lt_p50", "q_p50_p70", "q_p70_p80", "q_p80_p90", "q_p90_p95", "q_ge_p95",
        "q_ge_p50", "q_ge_p70", "q_ge_p80", "q_ge_p90",
        "cap_lt50", "cap_50_100", "cap_100_200", "cap_200_500", "cap_500_1000", "cap_ge1000", "cap_ge200",
        "board20_all", "board20_inst100", "board20_inst200",
    ]
    bucket_parts = {b: [] for b in bucket_names}

    for si in range(len(shard_lists)):
        if not shard_lists[si]:
            continue
        v = pd.concat(shard_lists[si], ignore_index=True)
        shard_lists[si] = None
        gc.collect()

        # PIT industry mapping on v only
        v["l2_ind"] = v["ticker"].map(static_map)
        if dyn_tickers:
            dmask = v["ticker"].isin(dyn_tickers)
            if dmask.any():
                dsub = v.loc[dmask, ["ticker", "date_str"]].copy()
                dsub["_orig_idx"] = dsub.index
                dsub["eff_ts"] = pd.to_datetime(np.where(dsub["date_str"] < "2021-01-01", "2021-01-01", dsub["date_str"]))
                mrg = pd.merge_asof(
                    dsub.sort_values("eff_ts"),
                    dyn_ind[["ticker", "start_ts", "industry"]].sort_values("start_ts"),
                    left_on="eff_ts", right_on="start_ts", by="ticker", direction="backward",
                )
                v.loc[mrg["_orig_idx"], "l2_ind"] = mrg["industry"].values

        # Large-cap 200亿+ stats
        lc_sub = v[v["prev_mcap_yi"] >= 200.0]
        if not lc_sub.empty:
            lc_parts.append(lc_sub.groupby("date_str").agg(
                largecap_200y_cnt=("ticker", "count"),
                largecap_200y_up_ratio=("ret_1d", lambda x: float((x > 0).mean())),
                largecap_200y_above_ma60=("above_ma60", "mean"),
            ))

        # CSRC L2 PIT Industry daily cap-weighted return
        v_ind = v.dropna(subset=["l2_ind", "prev_mcap_yi"]).copy()
        v_ind["w_ret"] = v_ind["ret_1d"] * v_ind["prev_mcap_yi"]
        id_p = v_ind.groupby(["date_str", "l2_ind"]).agg(
            n=("ticker", "count"), w_sum=("prev_mcap_yi", "sum"), wr_sum=("w_ret", "sum")
        ).reset_index()
        ind_parts.append(id_p[(id_p["n"] >= 8) & (id_p["w_sum"] > 0)].copy())

        # Investable Bucket stats (T-1 cap assignment)
        v_cap = v.dropna(subset=["prev_mcap_yi"]).copy()
        v_cap["cap_pct"] = v_cap.groupby("date_str")["prev_mcap_yi"].rank(pct=True, method="average")
        v_cap["is_20cm"] = v_cap["ticker"].str[:3].isin(["300", "301", "688", "689"])
        tot_amt_parts.append(v_cap.groupby("date_str")["amt_yi"].sum())

        def _agg_c(df_b: pd.DataFrame, bname: str):
            if not df_b.empty:
                bucket_parts[bname].append(df_b.groupby("date_str").agg(
                    ret=("ret_1d", "mean"), tot_amt=("amt_yi", "sum"),
                    med_amt=("amt_yi", "median"), cnt=("ticker", "count"),
                ))

        _agg_c(v_cap[v_cap["cap_pct"] < 0.50], "q_lt_p50")
        _agg_c(v_cap[(v_cap["cap_pct"] >= 0.50) & (v_cap["cap_pct"] < 0.70)], "q_p50_p70")
        _agg_c(v_cap[(v_cap["cap_pct"] >= 0.70) & (v_cap["cap_pct"] < 0.80)], "q_p70_p80")
        _agg_c(v_cap[(v_cap["cap_pct"] >= 0.80) & (v_cap["cap_pct"] < 0.90)], "q_p80_p90")
        _agg_c(v_cap[(v_cap["cap_pct"] >= 0.90) & (v_cap["cap_pct"] < 0.95)], "q_p90_p95")
        _agg_c(v_cap[v_cap["cap_pct"] >= 0.95], "q_ge_p95")
        _agg_c(v_cap[v_cap["cap_pct"] >= 0.50], "q_ge_p50")
        _agg_c(v_cap[v_cap["cap_pct"] >= 0.70], "q_ge_p70")
        _agg_c(v_cap[v_cap["cap_pct"] >= 0.80], "q_ge_p80")
        _agg_c(v_cap[v_cap["cap_pct"] >= 0.90], "q_ge_p90")

        _agg_c(v_cap[v_cap["prev_mcap_yi"] < 50.0], "cap_lt50")
        _agg_c(v_cap[(v_cap["prev_mcap_yi"] >= 50.0) & (v_cap["prev_mcap_yi"] < 100.0)], "cap_50_100")
        _agg_c(v_cap[(v_cap["prev_mcap_yi"] >= 100.0) & (v_cap["prev_mcap_yi"] < 200.0)], "cap_100_200")
        _agg_c(v_cap[(v_cap["prev_mcap_yi"] >= 200.0) & (v_cap["prev_mcap_yi"] < 500.0)], "cap_200_500")
        _agg_c(v_cap[(v_cap["prev_mcap_yi"] >= 500.0) & (v_cap["prev_mcap_yi"] < 1000.0)], "cap_500_1000")
        _agg_c(v_cap[v_cap["prev_mcap_yi"] >= 1000.0], "cap_ge1000")
        _agg_c(v_cap[v_cap["prev_mcap_yi"] >= 200.0], "cap_ge200")
        _agg_c(v_cap[v_cap["is_20cm"]], "board20_all")
        _agg_c(v_cap[v_cap["is_20cm"] & (v_cap["prev_mcap_yi"] >= 100.0)], "board20_inst100")
        _agg_c(v_cap[v_cap["is_20cm"] & (v_cap["prev_mcap_yi"] >= 200.0)], "board20_inst200")

        del v, v_ind, v_cap
        gc.collect()
        pa.default_memory_pool().release_unused()

    lc = pd.concat(lc_parts).sort_index()
    tot_mkt_amt = pd.concat(tot_amt_parts).sort_index()
    buckets = {b: pd.concat(parts).sort_index() for b, parts in bucket_parts.items()}

    ind_daily = pd.concat(ind_parts, ignore_index=True)
    ind_daily["ind_ret_1d"] = ind_daily["wr_sum"] / ind_daily["w_sum"]
    ind_piv = ind_daily.pivot(index="date_str", columns="l2_ind", values="ind_ret_1d").reindex(cal_dates)
    ind_r20 = (1.0 + ind_piv).rolling(20, min_periods=15).apply(np.prod, raw=True) - 1.0
    sec_disp_20d = ind_r20.std(axis=1)

    top3_excess_vals, top3_l2_names = [], []
    c300_map = dict(zip(cal_dates, csi300_ret_20d.to_numpy(float)))
    for dt_s in cal_dates:
        row = ind_r20.loc[dt_s].dropna().sort_values(ascending=False)
        if len(row) >= 3 and np.isfinite(c300_map.get(dt_s, np.nan)):
            top3 = row.iloc[:3]
            top3_excess_vals.append(float(top3.mean() - c300_map[dt_s]))
            top3_l2_names.append(";".join([f"{idx[:3]}({val*100:.1f}%)" for idx, val in top3.items()]))
        else:
            top3_excess_vals.append(np.nan)
            top3_l2_names.append("")

    # 30cm BSE bj_daily.parquet (strictly >= 2021-11-15)
    bj = pd.read_parquet(os.path.join(PRICE_DIR, "bj_daily.parquet"), columns=["date", "ticker", "close", "adj_close", "amount"])
    bj["date_str"] = pd.to_datetime(bj["date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        bj = bj[bj["date_str"] <= cutoff_date].copy()
    bj = bj.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    bj["px"] = bj["adj_close"].where(bj["adj_close"] > 0, bj["close"])
    gb = bj.groupby("ticker", sort=False)
    bj["ret_1d"] = bj["px"] / gb["px"].shift(1) - 1.0
    bj["bar_num"] = gb.cumcount()
    bj["amt_yi"] = bj["amount"] / 1e8
    bj_v = bj[(bj["date_str"] >= "2021-11-15") & (bj["bar_num"] >= 15) & (bj["amount"] > 0) & bj["ret_1d"].notna()].copy()
    buckets["board30_bj"] = bj_v.groupby("date_str").agg(
        ret=("ret_1d", "mean"), tot_amt=("amt_yi", "sum"), med_amt=("amt_yi", "median"), cnt=("ticker", "count")
    )
    del bj, bj_v
    gc.collect()

    # Assemble daily stock/sector/bucket summary DataFrame aligned to cal_dates
    res = pd.DataFrame({"date": cal_dates})
    res["largecap_200y_cnt"] = res["date"].map(lc["largecap_200y_cnt"]).to_numpy(float)
    res["largecap_200y_up_ratio"] = res["date"].map(lc["largecap_200y_up_ratio"]).to_numpy(float)
    res["largecap_200y_above_ma60"] = res["date"].map(lc["largecap_200y_above_ma60"]).to_numpy(float)
    res["sector_dispersion_20d"] = res["date"].map(sec_disp_20d).to_numpy(float)
    res["top3_sector_excess_20d"] = top3_excess_vals
    res["top3_l2_sectors"] = top3_l2_names

    b20_amt = res["date"].map(buckets["board20_all"]["tot_amt"]).to_numpy(float)
    all_amt = res["date"].map(tot_mkt_amt).to_numpy(float)
    res["board20_amt_share"] = b20_amt / np.where(all_amt > 0, all_amt, np.nan)
    b20i_ret1 = res["date"].map(buckets["board20_inst100"]["ret"]).fillna(0.0)
    res["board20_inst_ret_20d"] = (1.0 + b20i_ret1).rolling(20, min_periods=15).apply(np.prod, raw=True) - 1.0

    # BJ 30cm features (strictly NaN before 2021-11-15 and after bj_daily max date)
    bj_df = buckets["board30_bj"].reindex(cal_dates)
    bj_r1 = bj_df["ret"].to_numpy(float)
    bj_amt = bj_df["tot_amt"].to_numpy(float)
    bj_med = bj_df["med_amt"].to_numpy(float)
    bj_r5 = (1.0 + pd.Series(bj_r1)).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1.0
    bj_amt_s = pd.Series(bj_amt)
    bj_amt_med20 = bj_amt_s.rolling(20, min_periods=10).median().shift(1)
    bj_amt_ratio20 = bj_amt_s / bj_amt_med20.replace(0, np.nan)

    pre_bj = res["date"] < "2021-11-15"
    res["bj30_ew_ret_1d"] = np.where(pre_bj, np.nan, bj_r1)
    res["bj30_ew_ret_5d"] = np.where(pre_bj, np.nan, bj_r5.to_numpy(float))
    res["bj30_amt_yi"] = np.where(pre_bj, np.nan, bj_amt)
    res["bj30_amt_ratio20"] = np.where(pre_bj, np.nan, bj_amt_ratio20.to_numpy(float))
    res["bj30_med_amt_yi"] = np.where(pre_bj, np.nan, bj_med)

    bucket_panel = pd.DataFrame({"date": cal_dates})
    for bname, g_b in buckets.items():
        al = g_b.reindex(cal_dates)
        bucket_panel[f"{bname}_ret1d"] = al["ret"].to_numpy(float)
        bucket_panel[f"{bname}_tot_amt_yi"] = al["tot_amt"].to_numpy(float)
        bucket_panel[f"{bname}_med_amt_yi"] = al["med_amt"].to_numpy(float)
        bucket_panel[f"{bname}_cnt"] = al["cnt"].to_numpy(float)

    return res, bucket_panel


def build_pit_regime_matrix(cutoff_date: str | None = None):
    """Build complete strictly PIT Beta Regime Matrix & Bucket Panel up to cutoff_date."""
    mp = pd.read_parquet(MARKET_PANEL_PATH)
    mp = mp.sort_values("date").reset_index(drop=True)
    if cutoff_date is not None:
        mp = mp[mp["date"] <= cutoff_date].copy().reset_index(drop=True)
    mp = mp[mp["date"] >= "2014-01-01"].copy().reset_index(drop=True)

    cal_dates = mp["date"].tolist()
    cal_arr = np.array(cal_dates)
    d2i = {d: i for i, d in enumerate(cal_dates)}
    n = len(cal_dates)

    # Load Pillars + Master Events strictly truncated <= cutoff_date
    bd = pd.read_parquet(os.path.join(PILLAR_DIR, "pillar1_market_breadth_daily.parquet"))
    bd["date_str"] = pd.to_datetime(bd["date"]).dt.strftime("%Y-%m-%d")
    wp = pd.read_parquet(os.path.join(PILLAR_DIR, "pillar1_waterpool_monthly.parquet"))
    tm = pd.read_parquet(os.path.join(PILLAR_DIR, "pillar2_top_meetings_diff.parquet"))
    tl = pd.read_parquet(os.path.join(PILLAR_DIR, "pillar3_sector_traffic_lights.parquet"))
    mp4 = pd.read_parquet(os.path.join(PILLAR_DIR, "pillar4_macro_pain_daily_pit.parquet"))
    mp4["date_str"] = pd.to_datetime(mp4["date"]).dt.strftime("%Y-%m-%d")
    ev = pd.read_parquet(os.path.join(POLY_DIR, "master_events_v2_latest.parquet"))
    with open(os.path.join(NT_DIR, "nt_official_events.json")) as f:
        nt_ev = pd.DataFrame(json.load(f))

    if cutoff_date is not None:
        bd = bd[bd["date_str"] <= cutoff_date].copy()
        mp4 = mp4[mp4["date_str"] <= cutoff_date].copy()
        tm = tm[tm["event_date"].astype(str).str[:10] <= cutoff_date].copy()
        tl = tl[tl["event_date"].astype(str).str[:10] <= cutoff_date].copy()
        ev = ev[ev["event_date"].astype(str).str[:10] <= cutoff_date].copy()
        nt_ev = nt_ev[nt_ev["event_date"].astype(str).str[:10] <= cutoff_date].copy()

    # Drop forward columns from ev so zero leakage is physically possible
    keep_ev = [c for c in ev.columns if not c.startswith(("ret_", "fwd")) and c not in (
        "n_subseq_policies", "min_policy_lead_days", "has_policy_within_15d", "has_policy_within_30d", "has_policy_within_60d", "has_policy_within_90d"
    )]
    ev = ev[keep_ev].copy()

    # Recompute causal broad index metrics on mp strictly after truncation
    mp["bench_cc_ret"] = mp["csi300_cc_ret"].fillna(mp["large10_cc_ret"]).fillna(mp["sh_comp_cc_ret"])
    mp["bench_level"] = (1.0 + mp["bench_cc_ret"].fillna(0.0)).cumprod()
    mp["bench_ma20"] = mp["bench_level"].rolling(20, min_periods=20).mean()
    mp["bench_ma60"] = mp["bench_level"].rolling(60, min_periods=20).mean()
    mp["bench_ma120"] = mp["bench_level"].rolling(120, min_periods=40).mean()
    mp["bench_above_ma60"] = (mp["bench_level"] > mp["bench_ma60"]).fillna(False).astype(int)
    mp["bench_ret_1d"] = mp["bench_cc_ret"]
    mp["bench_ret_3d"] = mp["bench_level"] / mp["bench_level"].shift(3) - 1.0
    mp["bench_ret_5d"] = mp["bench_level"] / mp["bench_level"].shift(5) - 1.0
    mp["bench_ret_20d"] = mp["bench_level"] / mp["bench_level"].shift(20) - 1.0
    mp["bench_ret_60d"] = mp["bench_level"] / mp["bench_level"].shift(60) - 1.0
    mp["bench_dd_20d"] = mp["bench_level"] / mp["bench_level"].rolling(20, min_periods=5).max() - 1.0
    mp["bench_dd_60d"] = mp["bench_level"] / mp["bench_level"].rolling(60, min_periods=10).max() - 1.0
    mp["bench_dd_250d"] = mp["bench_level"] / mp["bench_level"].rolling(250, min_periods=30).max() - 1.0
    mp["bench_vol_20d"] = mp["bench_cc_ret"].rolling(20, min_periods=10).std() * np.sqrt(242.0)

    mp["csi300_ret_1d"] = mp["csi300_cc_ret"]
    mp["csi300_ret_3d"] = mp["csi300_close"] / mp["csi300_close"].shift(3) - 1.0
    mp["csi300_ret_20d"] = mp["csi300_close"] / mp["csi300_close"].shift(20) - 1.0
    mp["chinext_ret_1d"] = mp["chinext_cc_ret"]
    mp["chinext_ret_3d"] = mp["chinext_close"] / mp["chinext_close"].shift(3) - 1.0
    mp["chinext_ret_20d"] = mp["chinext_close"] / mp["chinext_close"].shift(20) - 1.0
    mp["chinext_ma20"] = mp["chinext_close"].rolling(20, min_periods=15).mean()
    mp["chinext_ma60"] = mp["chinext_close"].rolling(60, min_periods=20).mean()
    mp["chinext_ma120"] = mp["chinext_close"].rolling(120, min_periods=40).mean()
    mp["star50_ret_20d"] = mp["star50_close"] / mp["star50_close"].shift(20) - 1.0
    mp["star50_ma20"] = mp["star50_close"].rolling(20, min_periods=15).mean()
    mp["star50_ma60"] = mp["star50_close"].rolling(60, min_periods=20).mean()
    mp["csi1000_ret_20d"] = mp["csi1000_close"] / mp["csi1000_close"].shift(20) - 1.0
    mp["sse50_ret_20d"] = mp["sse50_close"] / mp["sse50_close"].shift(20) - 1.0
    mp["csi_div_ret_20d"] = mp["csi_div_close"] / mp["csi_div_close"].shift(20) - 1.0

    # Growth (50% ChiNext + 50% STAR50 where STAR50 valid, else 100% ChiNext) vs Value (50% SSE50 + 50% CSI_DIV)
    growth_20d = np.where(
        mp["star50_ret_20d"].notna(),
        0.5 * mp["chinext_ret_20d"] + 0.5 * mp["star50_ret_20d"],
        mp["chinext_ret_20d"],
    )
    value_20d = 0.5 * mp["sse50_ret_20d"] + 0.5 * mp["csi_div_ret_20d"]
    mp["growth_vs_value_20d"] = growth_20d - value_20d
    mp["chinext_star_excess_20d"] = growth_20d - mp["csi300_ret_20d"]

    mp["mkt_amt_ratio20"] = mp["total_amount_yi"] / mp["total_amount_yi"].rolling(20, min_periods=10).median().shift(1)
    mp["mkt_amt_pct250"] = causal_rolling_pct(mp["total_amount_yi"], window=250, min_periods=30)

    # Panel 14 thematic sector 20d returns & top-3 sector excess
    psec_r20 = pd.DataFrame(index=mp.index)
    for col, cname in PANEL_SECTORS.items():
        if f"{col}_close" in mp.columns:
            psec_r20[cname] = mp[f"{col}_close"] / mp[f"{col}_close"].shift(20) - 1.0
    mp["panel_sector_dispersion_20d"] = psec_r20.std(axis=1)
    panel_top3_ex, panel_top3_names = [], []
    for i in range(n):
        row = psec_r20.iloc[i].dropna().sort_values(ascending=False)
        c300_20 = mp.at[i, "csi300_ret_20d"]
        if len(row) >= 3 and pd.notna(c300_20):
            top3 = row.iloc[:3]
            panel_top3_ex.append(float(top3.mean() - c300_20))
            panel_top3_names.append(";".join([f"{k}({v*100:.1f}%)" for k, v in top3.items()]))
        else:
            panel_top3_ex.append(np.nan)
            panel_top3_names.append("")
    mp["panel_top3_sector_excess_20d"] = panel_top3_ex
    mp["top3_panel_sectors"] = panel_top3_names

    # Waterpool strict PIT monthly join (>= 17th of M+1)
    _, strictly_after, _, _ = build_pit_mapper(pd.to_datetime(cal_dates))
    wp = wp.sort_values("month").copy().reset_index(drop=True)
    wp["eq_supply_pct_mcap"] = (
        wp["ipo_raised_yi"].fillna(0.0)
        + wp["refinance_yi"].fillna(0.0)
        + wp["insider_net_reduce_yi"].fillna(0.0).clip(lower=0.0)
    ) / wp["eom_float_mcap_yi"].replace(0, np.nan) * 100.0
    wp["avail_strict"] = [
        strictly_after(pd.Timestamp(year=(pd.Period(m, "M") + 1).year, month=(pd.Period(m, "M") + 1).month, day=16))
        for m in wp["month"]
    ]
    wp = wp.dropna(subset=["avail_strict"]).copy()
    if cutoff_date is not None:
        wp = wp[wp["avail_strict"] <= pd.Timestamp(cutoff_date)].copy()
    wp = wp.sort_values("month").reset_index(drop=True)
    wp["wp_net_pct_5y"] = causal_rolling_pct(wp["net_waterpool_trading_pct_mcap"], window=60, min_periods=12)

    wp_cols = ["ipo_raised_yi", "eq_supply_pct_mcap", "net_waterpool_trading_pct_mcap", "wp_net_pct_5y", "net_waterpool_incl_div_pct_mcap"]
    wp_j = pit_asof_join(pd.DataFrame({"date": pd.to_datetime(cal_dates)}), wp, "avail_strict", wp_cols, max_staleness_days=95)
    for c in wp_cols:
        mp[c] = wp_j[c].to_numpy(float)

    # Merge Pillar 1 breadth & Pillar 4 macro pain (ffill strictly for trailing days after pillar max date)
    bd_cols = ["pct_above_ma20", "pct_above_ma60", "pct_above_ma200", "pct_new_low_250d", "pct_new_high_250d",
               "erp_csi300_pct", "erp_all_a_median_pct", "margin_balance_yi", "etf_nt_weighted_flow_yi"]
    mp4_cols = ["cn_m1_m2_diff", "cn_m1_m2_diff_mom", "cn_pmi_mfg", "cn_policy_rate_1y", "cn_bond_10y", "cn_us_10y_spread_bp", "usdcny", "usdcny_chg_60d"]
    mp = mp.merge(bd[["date_str"] + bd_cols].rename(columns={"date_str": "date"}), on="date", how="left", suffixes=("", "_bd"))
    mp = mp.merge(mp4[["date_str"] + mp4_cols].rename(columns={"date_str": "date"}), on="date", how="left", suffixes=("", "_mp4"))

    bd_max = bd["date_str"].max()
    mp4_max = mp4["date_str"].max()
    for c in bd_cols:
        mp.loc[mp["date"] > bd_max, c] = mp[c].ffill().loc[mp["date"] > bd_max]
    for c in mp4_cols:
        mp.loc[mp["date"] > mp4_max, c] = mp[c].ffill().loc[mp["date"] > mp4_max]

    mp["etf_flow_20d"] = mp["etf_nt_weighted_flow_yi"].rolling(20, min_periods=1).sum()
    mp["v3_max_raw"] = np.maximum(mp["v3_score_live"].fillna(0.0), mp["v3_score_eod"].fillna(0.0))
    mp["nt_v3_max10d_pit"] = mp["v3_max_raw"].rolling(10, min_periods=1).max()
    mp["v3_max_10d"] = mp["nt_v3_max10d_pit"]
    mp["rate_chg_120d"] = mp["cn_policy_rate_1y"] - mp["cn_policy_rate_1y"].shift(120)
    mp["margin_chg_20d_pct"] = mp["margin_balance_yi"] / mp["margin_balance_yi"].shift(20) - 1.0
    mp["rate_cut_flag"] = (mp["cn_policy_rate_1y"] < mp["cn_policy_rate_1y"].shift(1)).fillna(False)

    # Exact 0-100 Waterpool Score PIT
    mp["waterpool_score_pit"] = _calc_waterpool_score_series(mp, ev, tm)

    # Policy catalyst intensity & Four Gates PIT
    ev_obs = _map_event_obs_idx(ev["event_date"], ev.get("release_slot"), cal_dates, cal_arr, d2i)
    ev["obs_idx"] = ev_obs
    ev_v = ev[ev["obs_idx"] < n].copy()

    tm_obs = _map_event_obs_idx(tm["event_date"], tm.get("release_slot"), cal_dates, cal_arr, d2i)
    tm["obs_idx"] = tm_obs
    tm_v = tm[tm["obs_idx"] < n].copy()

    nt_obs = _map_event_obs_idx(nt_ev["event_date"], None, cal_dates, cal_arr, d2i)
    nt_entry_idx = np.array([int(oi) for oi, cat in zip(nt_obs, nt_ev["cat"]) if cat == "NT_OFFICIAL_ENTRY" and oi < n], dtype=int)

    daily_cat = np.zeros(n, dtype=float)
    daily_rescue = np.zeros(n, dtype=float)
    for _, r in ev_v.iterrows():
        oi = int(r["obs_idx"])
        mrs = float(r.get("market_rescue_signal", 0) or 0)
        liq = float(r.get("liquidity_long_term_capital", 0) or 0)
        tech = float(r.get("tech_innovation_support", 0) or 0)
        hard = 1.5 if str(r.get("action_verb_stage", "")) == "HARD_ACTION_NOW" and mrs >= 1 else 0.0
        daily_cat[oi] += max(0.0, mrs) + max(0.0, liq) + 0.5 * max(0.0, tech) + hard - max(0.0, -mrs)
        if mrs >= 1:
            daily_rescue[oi] += mrs + (1.0 if hard > 0 else 0.0)
    for _, r in tm_v.iterrows():
        oi = int(r["obs_idx"])
        dms = float(r.get("delta_macro_stance", 0) or 0)
        if dms >= 1:
            daily_cat[oi] += dms
            daily_rescue[oi] += 1.0

    mp["policy_catalyst_20d_pit"] = pd.Series(daily_cat).rolling(20, min_periods=1).sum().to_numpy(float)
    mp["policy_rescue_20d_pit"] = pd.Series(daily_rescue).rolling(20, min_periods=1).sum().to_numpy(float)

    def _win(indices: np.ndarray, k: int) -> np.ndarray:
        arr = np.zeros(n, dtype=bool)
        for oi in indices:
            if 0 <= oi < n:
                arr[oi: min(n, oi + k)] = True
        return arr

    m_g1 = (ev_v["ipo_supply_tightening"] >= 1) | (ev_v["share_reduction_crackdown"] >= 1) | ev_v["hard_levers_joined"].fillna("").str.contains("IPO_PAUSE", regex=True)
    m_g2 = (ev_v["action_verb_stage"] == "HARD_ACTION_NOW") & (
        ev_v["authority_level"].isin(["PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM", "FISCAL_SASAC", "STATE_COUNCIL_EXEC", "FSDC_VICE_PREMIER", "JOINT_MINISTRY_SCIO"])
        | ev_v["hard_levers_joined"].fillna("").str.contains("PBOC_SFISF|HUIJIN_BUY|FISCAL_CAPITAL_INJECT", regex=True)
    ) & (ev_v["market_rescue_signal"] >= 1)
    m_g3 = ev_v["authority_level"].isin(["POLITBURO", "CENTRAL_ECON_CONF", "CENTRAL_FIN_CONF", "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "FSDC_VICE_PREMIER"]) & (
        (ev_v["market_rescue_signal"] >= 1) | (ev_v["liquidity_long_term_capital"] >= 1)
    )
    m_s1_hard = (ev_v["action_verb_stage"] == "HARD_ACTION_NOW") & (ev_v["market_rescue_signal"] >= 1) & ev_v["authority_level"].isin([
        "PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM", "FISCAL_SASAC", "STATE_COUNCIL_EXEC", "FSDC_VICE_PREMIER", "JOINT_MINISTRY_SCIO", "CSRC_OFFICIAL", "CSRC_CHAIR"
    ])
    tm_up_idx = tm_v.loc[(tm_v["delta_macro_stance"] >= 1) | (tm_v["delta_equity"] >= 1) | (tm_v["surprise_direction"] > 0), "obs_idx"].to_numpy(int)

    mcrash = (mp["margin_chg_20d_pct"] < -0.08).fillna(False).to_numpy(bool)
    wp_low_supply = ((mp["eq_supply_pct_mcap"] <= 0.25) | (mp["ipo_raised_yi"] <= 40.0)).fillna(False).to_numpy(bool)
    g1_gate = (~mcrash) & (_win(ev_v.loc[m_g1, "obs_idx"].to_numpy(int), 60) | wp_low_supply)
    g2_gate = (
        _win(np.concatenate([ev_v.loc[m_g2, "obs_idx"].to_numpy(int), nt_entry_idx]), 22)
        | _win(np.where(mp["rate_cut_flag"].to_numpy(bool))[0], 22)
        | _win(np.where(mp["v3_score_live"].fillna(0).to_numpy(float) >= 75)[0], 22)
    )
    g3_gate = _win(np.concatenate([ev_v.loc[m_g3, "obs_idx"].to_numpy(int), tm_up_idx]), 22)
    g4_gate = (
        (mp["pct_above_ma200"] < 0.20).fillna(False).to_numpy(bool)
        | (mp["bench_dd_60d"] <= -0.15).fillna(False).to_numpy(bool)
        | (mp["bench_dd_250d"] <= -0.25).fillna(False).to_numpy(bool)
        | (mp["mkt_amt_pct250"] <= 0.25).fillna(False).to_numpy(bool)
    )
    mp["g1_gate"] = g1_gate.astype(int)
    mp["g2_gate"] = g2_gate.astype(int)
    mp["g3_gate"] = g3_gate.astype(int)
    mp["g4_gate"] = g4_gate.astype(int)
    mp["four_gate_count"] = mp["g1_gate"] + mp["g2_gate"] + mp["g3_gate"] + mp["g4_gate"]

    s1_pre2016 = (cal_arr < "2016-02-01") & ((mp["bench_level"] < mp["bench_ma20"]) | (mp["bench_dd_60d"] <= -0.06)).to_numpy(bool) & (mp["mkt_amt_ratio20"].fillna(0).to_numpy(float) >= 1.5) & _win(np.concatenate([ev_v.loc[m_s1_hard, "obs_idx"].to_numpy(int), nt_entry_idx]), 5)
    mp["rd029_rescue_trigger_pit"] = (
        s1_pre2016
        | (mp["nt_v3_max10d_pit"].to_numpy(float) >= 60.0)
        | ((mp["four_gate_count"].to_numpy(int) >= 3) & g2_gate)
    ).astype(int)

    # Stock-level, CSRC L2, 20cm/30cm & bucket features
    stk_df, bucket_panel = _build_stock_and_sector_panel(cal_dates, cutoff_date, mp["csi300_ret_20d"])
    for c in stk_df.columns:
        if c != "date":
            mp[c] = stk_df[c].values

    # RD050 86 ETFs & US Commodities/Macro (T-1)
    rd050_df = _load_rd050_etf_features(cal_dates, cutoff_date, mp["csi300_ret_20d"])
    for c in rd050_df.columns:
        if c != "date":
            mp[c] = rd050_df[c].values

    us_df = _load_us_features(cal_dates, cutoff_date)
    for c in us_df.columns:
        if c != "date":
            mp[c] = us_df[c].values

    # =========================================================================
    # 2D ORTHOGONAL REGIME CLASSIFICATION (STRICTLY CAUSAL AT DAY T CLOSE)
    # =========================================================================
    c300_r1 = mp["csi300_ret_1d"].fillna(0).to_numpy(float)
    c300_r3 = mp["csi300_ret_3d"].fillna(0).to_numpy(float)
    c300_r5 = mp["bench_ret_5d"].fillna(0).to_numpy(float)
    chx_r1 = mp["chinext_ret_1d"].fillna(0).to_numpy(float)
    chx_r3 = mp["chinext_ret_3d"].fillna(0).to_numpy(float)
    chx_r5 = (mp["chinext_close"] / mp["chinext_close"].shift(5) - 1.0).fillna(0).to_numpy(float)
    ew_r1 = mp["ew_cc_ret"].fillna(0).to_numpy(float)
    ew_r5 = ((1.0 + mp["ew_cc_ret"].fillna(0)).rolling(5, min_periods=1).apply(np.prod, raw=True) - 1.0).fillna(0).to_numpy(float)
    up_r = mp["up_ratio"].fillna(0).to_numpy(float)
    up_3d_max = mp["up_ratio"].rolling(3, min_periods=1).max().fillna(0).to_numpy(float)
    v3_l = mp["v3_score_live"].fillna(0).to_numpy(float)
    l2_ex = mp["top3_sector_excess_20d"].fillna(0.0).to_numpy(float)
    pnl_ex = mp["panel_top3_sector_excess_20d"].fillna(0.0).to_numpy(float)
    l2_disp = mp["sector_dispersion_20d"].fillna(0.0).to_numpy(float)
    chx_ex = mp["chinext_star_excess_20d"].fillna(0.0).to_numpy(float)
    lc_ab60 = mp["largecap_200y_above_ma60"].fillna(0.0).to_numpy(float)
    pct_ab60 = mp["pct_above_ma60"].fillna(0.0).to_numpy(float)
    c300_20 = mp["csi300_ret_20d"].fillna(0.0).to_numpy(float)
    chx_20 = mp["chinext_ret_20d"].fillna(0.0).to_numpy(float)
    st50_20 = mp["star50_ret_20d"].fillna(-999.0).to_numpy(float)
    amt_pct = mp["mkt_amt_pct250"].fillna(0.0).to_numpy(float)
    amt_r20 = mp["mkt_amt_ratio20"].fillna(0.0).to_numpy(float)
    bench_above_ma20 = (mp["bench_level"] > mp["bench_ma20"]).fillna(False).to_numpy(bool)
    chx_above_ma20 = (mp["chinext_close"] > mp["chinext_ma20"]).fillna(False).to_numpy(bool)
    chx_above_ma60 = (mp["chinext_close"] > mp["chinext_ma60"]).fillna(False).to_numpy(bool)

    # Dimension 2a (computed first so surge_start can interact cleanly with policy ignition):
    # SURGE_WEEK1: causal ignition trigger + 5-day window (T_start .. T_start+4) with 12-day cooldown
    prev_dd60_5d = mp["bench_dd_60d"].rolling(5, min_periods=1).min().shift(1).fillna(0).to_numpy(float)
    prev_ret20 = mp["bench_ret_20d"].shift(1).fillna(0).to_numpy(float)
    prev_pct60 = mp["pct_above_ma60"].shift(1).fillna(0.5).to_numpy(float)
    prev_amt_pct = mp["mkt_amt_pct250"].shift(1).fillna(0.5).to_numpy(float)
    prev_max_r20_20 = mp["bench_ret_20d"].rolling(20, min_periods=1).max().shift(1).fillna(0).to_numpy(float)

    raw_thrust = (
        ((c300_r1 >= 0.022) | (chx_r1 >= 0.025) | (c300_r3 >= 0.036) | (chx_r3 >= 0.048) | ((ew_r1 >= 0.024) & (up_r >= 0.80)))
        & ((c300_r1 >= 0.010) | (chx_r1 >= 0.015) | (ew_r1 >= 0.020))
        & ((up_r >= 0.70) | ((up_3d_max >= 0.75) & (ew_r1 >= 0.015)))
        & ((amt_r20 >= 1.15) | ((amt_r20 >= 0.95) & ((v3_l >= 70.0) | (mp["rd029_rescue_trigger_pit"].to_numpy(int) == 1))))
    )
    not_already_mania = (prev_max_r20_20 < 0.14)
    coming_from_bottom_or_base = (
        (prev_dd60_5d <= -0.045)
        | (prev_pct60 <= 0.45)
        | ((np.abs(prev_ret20) <= 0.065) & (prev_amt_pct <= 0.68))
    )
    raw_surge_cand = raw_thrust & not_already_mania & coming_from_bottom_or_base
    # High-conviction V-bottom rescue override (e.g. 2024-02-06 after Jan-end crash)
    v_bottom_override = (c300_r1 >= 0.028) & (up_r >= 0.70) & (v3_l >= 70.0) & (prev_dd60_5d <= -0.08)

    surge_start = np.zeros(n, dtype=int)
    days_since_surge = np.full(n, np.nan)
    last_surge_idx = -999
    for i in range(n):
        if (raw_surge_cand[i] and (i - last_surge_idx >= 12)) or (v_bottom_override[i] and (i - last_surge_idx >= 5)):
            surge_start[i] = 1
            last_surge_idx = i
        if 0 <= i - last_surge_idx <= 30:
            days_since_surge[i] = float(i - last_surge_idx + 1)
    is_surge_week1 = (days_since_surge >= 1.0) & (days_since_surge <= 5.0)

    # Dimension 1: driver_regime (POLICY_LIQUIDITY, INDUSTRY_CYCLE, DUAL_ENGINE, NON_BETA)
    # 1a. Policy / Liquidity Thrust (active policy/bottom ignition + price/volume confirmation, immune to bear bleed)
    rescue_20d = _win(np.where(mp["rd029_rescue_trigger_pit"].to_numpy(int) == 1)[0], 20)
    recent_deep_dd = (mp["bench_dd_250d"].rolling(60, min_periods=1).min() <= -0.10).fillna(False).to_numpy(bool)
    not_crashing = ~((c300_20 <= -0.08) & (c300_r1 <= 0.008) & (c300_r3 <= 0.015) & (ew_r1 <= 0.018))
    pol_rescue_active = (
        (rescue_20d | ((mp["policy_rescue_20d_pit"].to_numpy(float) >= 4.0) & recent_deep_dd))
        & (((c300_r1 > 0.008) & (up_r >= 0.65)) | (c300_r3 > 0.015) | (ew_r5 > 0.015) | bench_above_ma20 | is_surge_week1)
        & not_crashing
    )
    pol_wp_tailwind = (
        (mp["waterpool_score_pit"].to_numpy(float) >= 62.0)
        & (recent_deep_dd | (mp["erp_csi300_pct"].fillna(0).to_numpy(float) >= 4.8) | (mp["policy_rescue_20d_pit"].to_numpy(float) >= 4.0))
        & (bench_above_ma20 | chx_above_ma20 | (lc_ab60 >= 0.48))
        & ((amt_pct >= 0.30) | (amt_r20 >= 1.10))
        & (c300_20 > -0.02)
    )
    pol_cat_expansion = (
        (mp["waterpool_score_pit"].to_numpy(float) >= 50.0)
        & (mp["policy_catalyst_20d_pit"].to_numpy(float) >= 5.0)
        & (c300_20 >= 0.04)
        & (amt_r20 >= 1.20)
    )
    pol_thrust = pol_rescue_active | pol_wp_tailwind | pol_cat_expansion

    # 1b. Industry Cycle Thrust (structural mainline divergence + institutional trend participation)
    strong_leadership = (
        (l2_ex >= 0.085)
        | ((pnl_ex >= 0.065) & (chx_ex >= 0.025))
        | ((l2_ex >= 0.065) & (np.maximum(chx_20, st50_20) >= 0.08))
    )
    trend_support = (
        ((lc_ab60 >= 0.42) | (pct_ab60 >= 0.42) | (chx_20 >= 0.06) | (st50_20 >= 0.08))
        & ((amt_pct >= 0.35) | (amt_r20 >= 1.05))
        & (np.maximum(c300_20, chx_20) > -0.04)
        & (c300_20 > -0.07)
    )
    ind_cycle = strong_leadership & (l2_disp >= 0.042) & trend_support

    driver_regime = np.where(
        pol_thrust & ind_cycle, "DUAL_ENGINE",
        np.where(pol_thrust, "POLICY_LIQUIDITY",
                 np.where(ind_cycle, "INDUSTRY_CYCLE", "NON_BETA"))
    )
    bear_drain = (
        (mp["bench_above_ma60"].to_numpy(int) == 0)
        & ((c300_20 <= -0.03) | (pct_ab60 < 0.30) | (mp["waterpool_score_pit"].to_numpy(float) < 42.0))
    )
    driver_sub_regime = np.where(
        driver_regime != "NON_BETA", driver_regime,
        np.where(bear_drain, "BEAR_DRAIN", "RANGE_CHOP")
    )

    # 2b. MANIA_BULL
    is_mania_raw = (
        (amt_pct >= 0.85)
        & ((c300_20 >= 0.10) | (chx_20 >= 0.14) | (st50_20 >= 0.16))
        & (bench_above_ma20 | chx_above_ma20)
        & ((mp["bench_vol_20d"].fillna(0).to_numpy(float) >= 0.20) | (amt_r20 >= 1.45) | (mp["margin_chg_20d_pct"].fillna(0).to_numpy(float) >= 0.07) | (mp["pct_above_ma200"].fillna(0).to_numpy(float) >= 0.80))
    )

    # 2c. WAVE2_REIGNITE (mid-bull structure + digestion pullback below ma20/amt cool + fresh reclaim above ma20)
    mid_bull_struct = (
        (mp["bench_above_ma60"].to_numpy(int) == 1) | chx_above_ma60 | (lc_ab60 >= 0.48)
    ) & ((mp["bench_level"] > mp["bench_ma120"]).fillna(False).to_numpy(bool) | (mp["chinext_close"] > mp["chinext_ma120"]).fillna(False).to_numpy(bool))
    had_prior_rally = (
        (mp["bench_ret_20d"].rolling(45, min_periods=10).max().shift(10).fillna(0) >= 0.08).to_numpy(bool)
        | (mp["chinext_ret_20d"].rolling(45, min_periods=10).max().shift(10).fillna(0) >= 0.12).to_numpy(bool)
    )
    had_pullback = (
        (mp["bench_dd_20d"].rolling(20, min_periods=5).min().shift(1).fillna(0) <= -0.04).to_numpy(bool)
        & (
            (pd.Series(~bench_above_ma20).rolling(15, min_periods=1).max().shift(1).fillna(0) >= 1).to_numpy(bool)
            | (mp["mkt_amt_ratio20"].rolling(15, min_periods=5).min().shift(1).fillna(1) <= 0.85).to_numpy(bool)
        )
    )
    prev3_c300_below = pd.Series(~bench_above_ma20).rolling(3, min_periods=1).max().shift(1).fillna(0).to_numpy(bool)
    prev3_chx_below = pd.Series(~chx_above_ma20).rolling(3, min_periods=1).max().shift(1).fillna(0).to_numpy(bool)
    reclaim_ma20 = (bench_above_ma20 & prev3_c300_below) | (chx_above_ma20 & prev3_chx_below)
    reignite_raw = (
        mid_bull_struct & had_prior_rally & had_pullback & reclaim_ma20
        & ((c300_r3 >= 0.022) | (chx_r3 >= 0.035))
        & ((up_r >= 0.65) | (mp["largecap_200y_up_ratio"].fillna(0).to_numpy(float) >= 0.65))
        & (amt_r20 >= 1.15)
    )
    # Enforce 15-day cooldown and 5-day active window
    w2_active = np.zeros(n, dtype=bool)
    last_w2 = -999
    for i in range(n):
        if reignite_raw[i] and (i - last_w2 >= 15):
            last_w2 = i
        if 0 <= i - last_w2 <= 4 and (bench_above_ma20[i] or chx_above_ma20[i]):
            w2_active[i] = True
    is_wave2 = w2_active

    # 2d. SLOW_TREND_BULL
    chx_ma20_gt_60 = (mp["chinext_ma20"] > mp["chinext_ma60"]).fillna(False).to_numpy(bool)
    bench_ma20_gt_60 = (mp["bench_ma20"] > mp["bench_ma60"]).fillna(False).to_numpy(bool)
    is_slow_trend = (
        ((mp["bench_above_ma60"].to_numpy(int) == 1) & bench_ma20_gt_60)
        | (chx_above_ma60 & chx_ma20_gt_60)
    ) & ((lc_ab60 >= 0.44) | (pct_ab60 >= 0.44)) & (mp["bench_dd_20d"].fillna(0).to_numpy(float) > -0.07) & (c300_20 > -0.03)

    pace_regime = np.where(
        is_surge_week1, "SURGE_WEEK1",
        np.where(is_mania_raw, "MANIA_BULL",
                 np.where(is_wave2, "WAVE2_REIGNITE",
                          np.where(is_slow_trend, "SLOW_TREND_BULL", "DEFENSIVE_FLAT")))
    )

    # Continuous Beta Intensity 0-100 (causal)
    s_wp = np.clip((mp["waterpool_score_pit"].fillna(40).to_numpy(float) - 30.0) / 50.0, 0, 1) * 25.0
    s_sec = np.clip(l2_ex / 0.16, 0, 1) * 25.0
    s_amt = np.clip(amt_pct, 0, 1) * 25.0
    s_brd = np.clip((np.maximum(lc_ab60, pct_ab60) - 0.15) / 0.65, 0, 1) * 25.0
    beta_intensity = np.round(np.clip(s_wp + s_sec + s_amt + s_brd, 0.0, 100.0), 2)

    is_beta_on = ((driver_regime != "NON_BETA") | np.isin(pace_regime, ["SURGE_WEEK1", "MANIA_BULL", "WAVE2_REIGNITE"])).astype(int)

    # Assemble clean output DataFrame sliced >= 2015-01-05
    mp["driver_regime"] = driver_regime
    mp["driver_sub_regime"] = driver_sub_regime
    mp["pace_regime"] = pace_regime
    mp["regime_pair"] = mp["driver_regime"] + "__" + mp["pace_regime"]
    mp["days_since_surge_start"] = days_since_surge
    mp["surge_start_flag"] = surge_start
    mp["is_beta_on"] = is_beta_on
    mp["beta_intensity_0_100"] = beta_intensity

    # Explicit _t1 shifted columns for next-day open/trading execution (zero lookahead!)
    for col in ["driver_regime", "driver_sub_regime", "pace_regime", "regime_pair", "is_beta_on", "beta_intensity_0_100", "days_since_surge_start"]:
        mp[f"{col}_t1"] = mp[col].shift(1)

    keep_cols = [
        "date",
        "driver_regime", "driver_sub_regime", "pace_regime", "regime_pair",
        "is_beta_on", "beta_intensity_0_100", "days_since_surge_start", "surge_start_flag",
        "driver_regime_t1", "driver_sub_regime_t1", "pace_regime_t1", "regime_pair_t1",
        "is_beta_on_t1", "beta_intensity_0_100_t1", "days_since_surge_start_t1",
        "waterpool_score_pit", "policy_catalyst_20d_pit", "policy_rescue_20d_pit", "nt_v3_max10d_pit",
        "g1_gate", "g2_gate", "g3_gate", "g4_gate", "four_gate_count", "rd029_rescue_trigger_pit",
        "mkt_amt_ratio20", "mkt_amt_pct250",
        "sector_dispersion_20d", "top3_sector_excess_20d", "panel_sector_dispersion_20d", "panel_top3_sector_excess_20d",
        "top3_l2_sectors", "top3_panel_sectors",
        "largecap_200y_cnt", "largecap_200y_up_ratio", "largecap_200y_above_ma60",
        "growth_vs_value_20d", "chinext_star_excess_20d", "board20_amt_share", "board20_inst_ret_20d",
        "bj30_ew_ret_1d", "bj30_ew_ret_5d", "bj30_amt_yi", "bj30_amt_ratio20", "bj30_med_amt_yi",
        "rd050_etf_cnt", "rd050_etf_vol_spike_ratio", "rd050_etf_top3_grp_excess_20d", "rd050_etf_ret_disp_20d",
        "etf22_wflow_5d", "etf_amt_spike_20d",
        "us_copper_ret5d_t1", "us_copper_ret20d_t1", "us_gold_ret5d_t1", "us_gold_ret20d_t1",
        "us_wti_ret5d_t1", "us_wti_ret20d_t1", "us_ng_ret5d_t1", "us_ng_ret20d_t1",
        "us_cu_au_ratio_ret20_t1", "us_tnx_level_t1", "us_tnx_chg20d_t1",
        "us_dxy_level_t1", "us_dxy_ret20d_t1", "us_vix_level_t1",
        "us_baa10y_level_t1", "us_baa10y_chg20d_t1", "us_hy_oas_level_t1",
        "csi300_close", "chinext_close", "star50_close", "csi1000_close",
        "total_amount_yi", "ew_cc_ret", "up_ratio", "zt_cnt", "dt_cnt",
        "pct_above_ma60", "pct_above_ma200", "erp_csi300_pct",
    ]
    out_df = mp[mp["date"] >= "2015-01-05"][keep_cols].copy().reset_index(drop=True)
    bkt_df = bucket_panel[bucket_panel["date"] >= "2015-01-05"].copy().reset_index(drop=True)
    bkt_df["csi300_ret1d"] = mp.loc[mp["date"] >= "2015-01-05", "csi300_cc_ret"].values
    bkt_df["chinext_ret1d"] = mp.loc[mp["date"] >= "2015-01-05", "chinext_cc_ret"].values
    bkt_df["star50_ret1d"] = mp.loc[mp["date"] >= "2015-01-05", "star50_cc_ret"].values
    bkt_df["csi1000_ret1d"] = mp.loc[mp["date"] >= "2015-01-05", "csi1000_cc_ret"].values
    bkt_df["ew_ret1d"] = mp.loc[mp["date"] >= "2015-01-05", "ew_cc_ret"].values
    return out_df, bkt_df


def _forward_stats_for_slices(reg: pd.DataFrame, bkt: pd.DataFrame) -> dict:
    """
    Compute 5d/20d/60d forward return (strictly T+1..T+H compounded) & win rate for every
    driver_regime x pace_regime cell across wide indices, 5 dynamic cap quantiles,
    6 absolute cap tiers, 20cm (all/inst100/inst200), and 30cm (BJ) plus capacity ceilings.
    """
    n = len(reg)
    target_series = [
        "csi300", "chinext", "star50", "csi1000", "ew",
        "q_lt_p50", "q_p50_p70", "q_p70_p80", "q_p80_p90", "q_p90_p95", "q_ge_p95",
        "q_ge_p50", "q_ge_p70", "q_ge_p80", "q_ge_p90",
        "cap_lt50", "cap_50_100", "cap_100_200", "cap_200_500", "cap_500_1000", "cap_ge1000", "cap_ge200",
        "board20_all", "board20_inst100", "board20_inst200", "board30_bj",
    ]
    fwd = {}
    for ts in target_series:
        r1 = bkt[f"{ts}_ret1d"].to_numpy(float)
        for h in (5, 20, 60):
            arr = np.full(n, np.nan)
            for i in range(n - h):
                seg = r1[i + 1: i + 1 + h]
                if np.all(np.isfinite(seg)):
                    arr[i] = float(np.prod(1.0 + seg) - 1.0)
            fwd[(ts, h)] = arr

    def _cell_summary(mask: np.ndarray) -> dict:
        cnt = int(mask.sum())
        out = {"days": cnt, "share_pct": round(cnt / n * 100.0, 2)}
        if cnt == 0:
            return out
        # Return & win rate for each slice
        slices = {}
        for ts in target_series:
            s_obj = {}
            for h in (5, 20, 60):
                vals = fwd[(ts, h)][mask]
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    s_obj[f"fwd{h}_mean_pct"] = round(float(np.mean(vals)) * 100.0, 2)
                    s_obj[f"fwd{h}_win_pct"] = round(float((vals > 0).mean()) * 100.0, 1)
            # Capacity metrics if bucket has turnover cols
            amt_col = f"{ts}_tot_amt_yi"
            med_col = f"{ts}_med_amt_yi"
            if amt_col in bkt.columns:
                av = bkt.loc[mask, amt_col].dropna()
                mv = bkt.loc[mask, med_col].dropna()
                cv = bkt.loc[mask, f"{ts}_cnt"].dropna()
                if len(av) > 0:
                    s_obj["avg_daily_amt_yi"] = round(float(av.mean()), 1)
                    s_obj["med_stock_amt_yi"] = round(float(mv.mean()), 2) if len(mv) > 0 else None
                    s_obj["avg_n_stocks"] = round(float(cv.mean()), 0) if len(cv) > 0 else None
            slices[ts] = s_obj
        out["slices"] = slices
        return out

    matrix = {}
    for drv, pace in reg[["driver_regime", "pace_regime"]].drop_duplicates().itertuples(index=False):
        m = (reg["driver_regime"] == drv).to_numpy() & (reg["pace_regime"] == pace).to_numpy()
        matrix[f"{drv}__{pace}"] = _cell_summary(m)

    by_driver = {}
    for drv in ["POLICY_LIQUIDITY", "INDUSTRY_CYCLE", "DUAL_ENGINE", "NON_BETA"]:
        by_driver[drv] = _cell_summary((reg["driver_regime"] == drv).to_numpy())

    by_pace = {}
    for pace in ["SURGE_WEEK1", "MANIA_BULL", "WAVE2_REIGNITE", "SLOW_TREND_BULL", "DEFENSIVE_FLAT"]:
        by_pace[pace] = _cell_summary((reg["pace_regime"] == pace).to_numpy())

    return {"by_cell": matrix, "by_driver": by_driver, "by_pace": by_pace}


def _segment_beta_episodes(reg: pd.DataFrame, bkt: pd.DataFrame) -> list[dict]:
    """Extract contiguous Beta episodes (merge <=2d non-crash gaps, min active days >= 5)."""
    on = reg["is_beta_on"].to_numpy(int).copy()
    c300_r1 = bkt["csi300_ret1d"].fillna(0).to_numpy(float)
    ew_r1 = bkt["ew_ret1d"].fillna(0).to_numpy(float)
    n = len(on)
    # Bridge brief 1..2 day pauses only if no market crash (> -2.5% csi300 & > -3% ew)
    i = 0
    while i < n:
        if on[i] == 0:
            j = i
            while j < n and on[j] == 0:
                j += 1
            if i > 0 and j < n and (j - i) <= 2:
                if np.min(c300_r1[i:j]) > -0.025 and np.min(ew_r1[i:j]) > -0.030:
                    on[i:j] = 1
            i = j
        else:
            i += 1

    episodes = []
    i = 0
    ep_id = 0
    while i < n:
        if on[i] == 1:
            j = i
            while j < n and on[j] == 1:
                j += 1
            dur = j - i
            if dur >= 5:
                ep_id += 1
                sub = reg.iloc[i:j]
                bsub = bkt.iloc[i:j]
                # Mode driver & pace breakdown
                drv_counts = sub.loc[sub["driver_regime"] != "NON_BETA", "driver_regime"].value_counts()
                dom_driver = drv_counts.index[0] if len(drv_counts) else "PACE_DRIVEN"
                pace_seq = [p for p in sub["pace_regime"].tolist() if p != "DEFENSIVE_FLAT"]
                uniq_paces = list(dict.fromkeys(pace_seq))

                def _cum(col: str) -> float | None:
                    vals = bsub[col].dropna()
                    if len(vals) == 0:
                        return None
                    return round(float((np.prod(1.0 + vals.to_numpy(float)) - 1.0) * 100.0), 2)

                # Leading panel themes & L2 sectors across episode
                l2_counts = {}
                for s in sub["top3_l2_sectors"]:
                    for tok in str(s).split(";"):
                        if tok:
                            k = tok.split("(")[0]
                            l2_counts[k] = l2_counts.get(k, 0) + 1
                pnl_counts = {}
                for s in sub["top3_panel_sectors"]:
                    for tok in str(s).split(";"):
                        if tok:
                            k = tok.split("(")[0]
                            pnl_counts[k] = pnl_counts.get(k, 0) + 1

                # Week-1 burst vs rest for 20cm & 30cm & CSI300
                w1 = bsub.iloc[:min(5, len(bsub))]
                episodes.append({
                    "episode_id": f"EP_{ep_id:02d}",
                    "start_date": sub["date"].iloc[0],
                    "end_date": sub["date"].iloc[-1],
                    "trading_days": int(dur),
                    "dominant_driver": dom_driver,
                    "driver_mix_days": sub["driver_regime"].value_counts().to_dict(),
                    "pace_trajectory": uniq_paces,
                    "has_surge_week1": bool((sub["pace_regime"] == "SURGE_WEEK1").any()),
                    "avg_waterpool_score": round(float(sub["waterpool_score_pit"].mean()), 1),
                    "max_v3_score": round(float(sub["nt_v3_max10d_pit"].max()), 1),
                    "avg_daily_mkt_amt_yi": round(float(sub["total_amount_yi"].mean()), 0),
                    "peak_daily_mkt_amt_yi": round(float(sub["total_amount_yi"].max()), 0),
                    "returns_pct": {
                        "csi300": _cum("csi300_ret1d"),
                        "chinext": _cum("chinext_ret1d"),
                        "star50": _cum("star50_ret1d"),
                        "csi1000": _cum("csi1000_ret1d"),
                        "all_a_ew": _cum("ew_ret1d"),
                        "cap_200_500": _cum("cap_200_500_ret1d"),
                        "cap_500_1000": _cum("cap_500_1000_ret1d"),
                        "board20_inst100": _cum("board20_inst100_ret1d"),
                        "board30_bj": _cum("board30_bj_ret1d"),
                    },
                    "week1_burst_pct": {
                        "csi300": round(float((np.prod(1.0 + w1["csi300_ret1d"].fillna(0).to_numpy(float)) - 1.0) * 100.0), 2),
                        "board20_inst100": round(float((np.prod(1.0 + w1["board20_inst100_ret1d"].fillna(0).to_numpy(float)) - 1.0) * 100.0), 2),
                        "board30_bj": round(float((np.prod(1.0 + w1["board30_bj_ret1d"].dropna().to_numpy(float)) - 1.0) * 100.0), 2) if w1["board30_bj_ret1d"].notna().any() else None,
                    },
                    "capacity_daily_amt_yi": {
                        "cap_200_500_total": round(float(bsub["cap_200_500_tot_amt_yi"].mean()), 1),
                        "cap_200_500_med_stock": round(float(bsub["cap_200_500_med_amt_yi"].mean()), 2),
                        "board20_inst100_total": round(float(bsub["board20_inst100_tot_amt_yi"].mean()), 1),
                        "board20_inst100_med_stock": round(float(bsub["board20_inst100_med_amt_yi"].mean()), 2),
                        "board30_bj_total": round(float(bsub["board30_bj_tot_amt_yi"].mean()), 1) if bsub["board30_bj_tot_amt_yi"].notna().any() else None,
                        "board30_bj_med_stock": round(float(bsub["board30_bj_med_amt_yi"].mean()), 2) if bsub["board30_bj_med_amt_yi"].notna().any() else None,
                    },
                    "leading_panel_themes": [k for k, _ in sorted(pnl_counts.items(), key=lambda kv: -kv[1])[:4]],
                    "leading_l2_sectors": [k for k, _ in sorted(l2_counts.items(), key=lambda kv: -kv[1])[:4]],
                })
            i = j
        else:
            i += 1
    return episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trunc-only", action="store_true")
    args = parser.parse_args()

    trunc_tmp = os.path.join(OUT_DIR, "_tmp_trunc_20241231.parquet")
    if args.trunc_only:
        reg_trunc, _ = build_pit_regime_matrix(cutoff_date="2024-12-31")
        reg_trunc.to_parquet(trunc_tmp, index=False)
        print(f"[TruncSubproc] rows={len(reg_trunc)} | RSS={_rss_gb():.2f} GB")
        return

    t0 = time.time()
    print("[Part1] Building full 2015-01-05 ~ 2026-11-26 PIT regime matrix...")
    reg_full, bkt_full = build_pit_regime_matrix(cutoff_date=None)
    full_rss = _rss_gb()
    print(f"[Part1] Full build done in {time.time()-t0:.1f}s | rows={len(reg_full)} | RSS={full_rss:.2f} GB")

    print("[Part1] Running hard 2024-12-31 truncation check in isolated subprocess...")
    sub_res = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--trunc-only"],
        capture_output=True, text=True, check=True,
    )
    print(" ", sub_res.stdout.strip())
    reg_trunc = pd.read_parquet(trunc_tmp)
    os.remove(trunc_tmp)

    full_pre = reg_full[reg_full["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(full_pre) == len(reg_trunc), f"Row count mismatch: {len(full_pre)} vs {len(reg_trunc)}"
    assert (full_pre["date"] == reg_trunc["date"]).all(), "Date alignment mismatch"

    max_abs_diff = 0.0
    col_diffs = {}
    str_mismatches = {}
    for col in reg_full.columns:
        if col == "date":
            continue
        if pd.api.types.is_numeric_dtype(full_pre[col]):
            a = full_pre[col].to_numpy(float)
            b = reg_trunc[col].to_numpy(float)
            nan_diff = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            diff = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if nan_diff > 0 or diff > 0.0:
                col_diffs[col] = {"nan_mismatch": nan_diff, "max_abs_diff": diff}
            max_abs_diff = max(max_abs_diff, diff)
        else:
            sa = full_pre[col].fillna("__NA__").astype(str)
            sb = reg_trunc[col].fillna("__NA__").astype(str)
            mm = int((sa != sb).sum())
            if mm > 0:
                str_mismatches[col] = mm

    trunc_passed = (max_abs_diff == 0.0) and (len(col_diffs) == 0) and (len(str_mismatches) == 0)
    print(f"[Part1] Truncation 2024-12-31: passed={trunc_passed}, max_abs_diff={max_abs_diff}, num_diffs={col_diffs}, str_mismatches={str_mismatches}")

    # Save parquet
    pq_out = os.path.join(OUT_DIR, "beta_regimes_2015_2026_pit.parquet")
    reg_full.to_parquet(pq_out, index=False)

    # Compute matrix stats & historical Beta episodes
    stats = _forward_stats_for_slices(reg_full, bkt_full)
    episodes = _segment_beta_episodes(reg_full, bkt_full)

    # Also save compact CSV summary of driver x pace matrix for quick human review
    csv_rows = []
    for k, v in stats["by_cell"].items():
        drv, pace = k.split("__")
        sl = v.get("slices", {})
        csv_rows.append({
            "driver_regime": drv,
            "pace_regime": pace,
            "days": v["days"],
            "share_pct": v["share_pct"],
            "csi300_20d_pct": sl.get("csi300", {}).get("fwd20_mean_pct"),
            "csi300_20d_win": sl.get("csi300", {}).get("fwd20_win_pct"),
            "chinext_20d_pct": sl.get("chinext", {}).get("fwd20_mean_pct"),
            "csi1000_20d_pct": sl.get("csi1000", {}).get("fwd20_mean_pct"),
            "cap_200_500_20d_pct": sl.get("cap_200_500", {}).get("fwd20_mean_pct"),
            "cap_500_1000_20d_pct": sl.get("cap_500_1000", {}).get("fwd20_mean_pct"),
            "board20_inst100_20d_pct": sl.get("board20_inst100", {}).get("fwd20_mean_pct"),
            "board30_bj_20d_pct": sl.get("board30_bj", {}).get("fwd20_mean_pct"),
            "board20_inst100_amt_yi": sl.get("board20_inst100", {}).get("avg_daily_amt_yi"),
            "board30_bj_amt_yi": sl.get("board30_bj", {}).get("avg_daily_amt_yi"),
        })
    pd.DataFrame(csv_rows).sort_values(["driver_regime", "days"], ascending=[True, False]).to_csv(
        os.path.join(OUT_DIR, "regime_matrix_summary.csv"), index=False
    )

    ep_json = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "date_range": {"start": reg_full["date"].iloc[0], "end": reg_full["date"].iloc[-1], "n_trading_days": int(len(reg_full))},
        "bj_daily_note": "bj_daily.parquet local coverage is 2021-11-15 to 2026-09-08; pre-2021-11-15 and post-2026-09-08 are safely NaN.",
        "us_alignment_rule": "Strictly us_date < cn_date (T-1 US close aligned to A-share T day via merge_asof allow_exact_matches=False).",
        "t1_usage_spec": "Daily rows reflect day T close state; downstream next-day open/T+1 strategies MUST consume *_t1 columns.",
        "truncation_check_2024_12_31": {
            "cutoff_date": "2024-12-31",
            "n_rows_compared": int(len(reg_trunc)),
            "passed_zero_diff": bool(trunc_passed),
            "max_abs_diff": max_abs_diff,
            "numeric_diff_cols": col_diffs,
            "string_mismatch_cols": str_mismatches,
        },
        "peak_rss_gb": round(max(full_rss, _rss_gb()), 3),
        "n_episodes": len(episodes),
        "episodes": episodes,
        "regime_matrix_stats": stats,
    }
    ep_out = os.path.join(OUT_DIR, "beta_episodes_2015_2026.json")
    with open(ep_out, "w") as f:
        json.dump(ep_json, f, ensure_ascii=False, indent=2)

    print(f"[Part1] Saved {pq_out} & {ep_out} | episodes={len(episodes)} | RSS={_rss_gb():.2f} GB | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
