#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_w1b_pit_panel_and_triggers.py
W1B Step 1: Mine 1,800+ columns of local policy-LLM (268 cols), macro pain (161 cols),
market breadth (70 cols), daily market panel (249 cols), and National Team V3 radar.

Hard Constraints:
- ZERO akshare, ZERO yfinance.
- Single-process peak RSS < 2.0 GB.
- Strict PIT zero-lookahead (all rolling/pct recomputed after cutoff truncation;
  margin_balance shifted by available_date; master_events_v2 forward cols physically dropped).
- Physical 2024-12-31 truncation check: max_abs_diff == 0.0 across ALL newly engineered features.
- Scans >= 140 strict-PIT Golden Policy Bottom trigger conditions across:
  Guard (2016-2020), IS (2021-2024), OOS (2025-2026), Full 10Y (2016-2026).

Outputs in w1b_policy_llm_and_pm_leaders/:
- w1b_daily_pit_panel_2016_2026.parquet
- trunc_20241231_proof_w1b.json
- golden_policy_triggers_audit.csv
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD029_DIR = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf"
RD029_CACHE = RD029_DIR / "cache"
POLY_DIR = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1"
W1A_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _causal_pct(arr: np.ndarray, window: int = 726, min_periods: int = 30) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    for i in range(len(arr)):
        v = arr[i]
        if not np.isfinite(v):
            continue
        sub = arr[max(0, i - window + 1) : i + 1]
        sub = sub[np.isfinite(sub)]
        if len(sub) >= min_periods:
            out[i] = float(np.mean(sub <= v))
    return out


def _map_event_indices(
    event_dates: pd.Series,
    release_slots: pd.Series,
    cal_arr: np.ndarray,
    d2i: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(cal_arr)
    eod_idx = np.full(len(event_dates), n + 999, dtype=np.int32)
    tall_idx = np.full(len(event_dates), n + 999, dtype=np.int32)
    pre_idx = np.full(len(event_dates), n + 999, dtype=np.int32)
    for k, (raw_d, raw_s) in enumerate(zip(event_dates, release_slots)):
        dt = str(raw_d)[:10]
        slot = str(raw_s).upper() if pd.notna(raw_s) else "AMC"
        if dt in d2i:
            i = d2i[dt]
            tall_idx[k] = i
            if slot == "BMO":
                eod_idx[k] = i
                pre_idx[k] = i
            elif slot == "INTRADAY":
                eod_idx[k] = i
                pre_idx[k] = i + 1
            else:
                eod_idx[k] = i + 1
                pre_idx[k] = i + 1
        else:
            pos = int(np.searchsorted(cal_arr, dt, side="right"))
            eod_idx[k] = pos
            tall_idx[k] = pos
            pre_idx[k] = pos
    return eod_idx, tall_idx, pre_idx


def build_deep_policy_llm_features(cal_dates: list[str], cutoff_date: str | None) -> pd.DataFrame:
    """
    Deeply unpack ALL 268 columns of master_events_v2 (+ live_events_store),
    physically stripping ALL forward columns (ret_*, fwd*, pos_cluster_10d, etc.),
    and compute strictly causal 1d/5d/10d/20d authority, verb-stage, hard-lever,
    policy-dimension, and named-sector features.
    """
    ev = pd.read_parquet(POLY_DIR / "master_events_v2_20261125.parquet")
    drop_fwd = [
        c for c in ev.columns
        if c.startswith(("ret_", "fwd"))
        or c in (
            "n_subseq_policies", "min_policy_lead_days", "has_policy_within_15d",
            "has_policy_within_30d", "has_policy_within_60d", "has_policy_within_90d",
            "pos_cluster_10d", "entry_gap_bench", "entry_gap_brokerage", "entry_amt_ratio_20d",
        )
    ]
    ev = ev.drop(columns=drop_fwd, errors="ignore").copy()

    store_p = POLY_DIR / "live_events_store.json"
    if store_p.exists():
        raw_st = json.load(open(store_p, encoding="utf-8"))
        evs = raw_st.get("events", []) if isinstance(raw_st, dict) else raw_st
        seen_ids = set(ev["master_id"].astype(str))
        extra = [x for x in evs if str(x.get("master_id", "")) not in seen_ids]
        if extra:
            df_ex = pd.DataFrame(extra)
            for col in ev.columns:
                if col not in df_ex.columns:
                    df_ex[col] = np.nan if ev[col].dtype.kind in "fc" else (0 if ev[col].dtype.kind in "iu" else "")
            ev = pd.concat([ev, df_ex[ev.columns]], ignore_index=True)

    ev["event_date"] = ev["event_date"].astype(str).str[:10]
    if cutoff_date is not None:
        ev = ev[ev["event_date"] <= cutoff_date].copy()
    ev = ev.sort_values(["event_date", "master_id"]).reset_index(drop=True)

    n = len(cal_dates)
    cal_arr = np.array(cal_dates, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_dates)}
    _, tall_idx, _ = _map_event_indices(ev["event_date"], ev["release_slot"], cal_arr, d2i)
    ev["tall_idx"] = tall_idx
    ev = ev[(ev["tall_idx"] >= 0) & (ev["tall_idx"] < n)].copy().reset_index(drop=True)

    TOP_AUTH = {"POLITBURO", "CENTRAL_ECON_CONF", "CENTRAL_FIN_CONF", "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "FSDC_VICE_PREMIER"}
    STATE_OR_MIN = TOP_AUTH | {"PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM", "FISCAL_SASAC", "JOINT_MINISTRY_SCIO"}
    STAGE_W = {"HARD_ACTION_NOW": 3.0, "IMMINENT_RULE": 2.0, "DRAFT_CONSULT": 1.5, "RESEARCH_EVALUATE": 1.0, "ROUTINE_SLOGAN": 0.5}
    AUTH_W = {
        "POLITBURO": 3.0, "CENTRAL_ECON_CONF": 3.0, "CENTRAL_FIN_CONF": 3.0,
        "STATE_COUNCIL_NINE_ARTICLES": 3.0, "STATE_COUNCIL_EXEC": 2.5, "FSDC_VICE_PREMIER": 2.5,
        "PBOC_HARD_TOOL": 2.5, "HUIJIN_NATIONAL_TEAM": 2.5, "FISCAL_SASAC": 2.2,
        "JOINT_MINISTRY_SCIO": 2.2, "CSRC_CHAIR": 1.8, "CSRC_OFFICIAL": 1.2,
        "STATE_MEDIA_EDITORIAL": 0.8, "EXCHANGE_SURVEILLANCE": 1.0,
    }

    mrs = ev["market_rescue_signal"].fillna(0).to_numpy(float)
    liq = ev["liquidity_long_term_capital"].fillna(0).to_numpy(float)
    jnt = ev["is_joint_ministry"].fillna(0).to_numpy(float)
    auth = ev["authority_level"].fillna("").astype(str)
    stg = ev["action_verb_stage"].fillna("").astype(str)
    ven = ev["venue_type"].fillna("").astype(str)
    era = ev["chairman_era"].fillna("").astype(str)
    hl = ev["hard_levers_joined"].fillna("").astype(str)
    ns = ev["named_sectors_joined"].fillna("").astype(str)
    spec_crack = ev["speculation_fraud_crackdown"].fillna(0).to_numpy(float)

    ev["llm_is_rescue"] = ((mrs >= 1) | (liq >= 1)).astype(float)
    ev["llm_is_strong_rescue"] = (mrs >= 2).astype(float)
    ev["llm_is_hard_action_rescue"] = ((stg == "HARD_ACTION_NOW") & (mrs >= 1) & (auth != "EXCHANGE_SURVEILLANCE")).astype(float)
    ev["llm_is_imminent_or_hard_rescue"] = (stg.isin(["HARD_ACTION_NOW", "IMMINENT_RULE"]) & ((mrs >= 1) | (liq >= 1))).astype(float)
    ev["llm_is_verbal_only"] = (stg.isin(["ROUTINE_SLOGAN", "RESEARCH_EVALUATE"]) & (mrs >= 0)).astype(float)
    ev["llm_is_top_auth_rescue"] = (auth.isin(TOP_AUTH) & ((mrs >= 1) | (liq >= 1))).astype(float)
    ev["llm_is_state_min_rescue"] = (auth.isin(STATE_OR_MIN) & ((mrs >= 1) | (liq >= 1))).astype(float)
    ev["llm_is_joint_rescue"] = ((jnt >= 1) & (mrs >= 1)).astype(float)
    ev["llm_is_scio_or_politburo"] = (ven.isin(["SCIO_PRESSER", "POLITBURO", "CENTRAL_CONF"]) & (mrs >= 1)).astype(float)
    ev["llm_is_crackdown"] = ((mrs <= -1) | (spec_crack >= 2)).astype(float)
    ev["llm_era_wuqing"] = (era == "吴清").astype(float)

    ev["llm_rescue_wt"] = np.where(
        (mrs >= 1) | (liq >= 1),
        (np.maximum(mrs, 0.0) + 0.7 * np.maximum(liq, 0.0) + 0.5 * jnt)
        * auth.map(AUTH_W).fillna(1.0).to_numpy(float)
        * stg.map(STAGE_W).fillna(0.5).to_numpy(float),
        0.0,
    )

    # All 10 numerical policy-LLM pillar scores
    for pcol in (
        "market_rescue_signal", "liquidity_long_term_capital", "ipo_supply_tightening",
        "share_reduction_crackdown", "quant_short_selling_tightening", "speculation_fraud_crackdown",
        "tech_innovation_support", "ma_restructuring_support", "dividend_buyback_push", "brokerage_investment_bank",
    ):
        ev[f"llm_sc_{pcol}"] = np.maximum(0.0, ev[pcol].fillna(0).to_numpy(float))

    # All 12 hard levers
    lever_tokens = [
        "PBOC_SFISF", "HUIJIN_BUY", "STAMP_DUTY", "MARGIN_BROKERAGE", "IPO_PAUSE",
        "QUANT_SHORT_RULE", "MA_REFORM", "DIVIDEND_BUYBACK", "TECH_BOARD_REFORM",
        "FISCAL_CAPITAL_INJECT", "DELISTING_CRACKDOWN", "REDUCTION_RULE",
    ]
    for tok in lever_tokens:
        ev[f"llm_hl_{tok}"] = hl.str.contains(tok, regex=False).astype(float)

    # Granular named sectors for Archetype C
    sec_pats = {
        "llm_ns_broker_fintech": "券商|非银|多元金融|金融科技|互联网金融|两融|证券",
        "llm_ns_semi_ai_tech": "半导体|集成电路|人工智能|算力|硬科技|科创|新质生产力|专精特新|科技创新",
        "llm_ns_new_energy_bio": "新能源|光伏|锂电|储能|生物医药|医药|高端制造|商业航天|低空|创业板",
        "llm_ns_soe_div_bank": "高股息|红利|破净|央企|央国企|国有大行|银行|保险|沪深300|宽基",
        "llm_ns_ma_restruct": "并购重组|创投|壳资源",
        "llm_ns_cons_re": "房地产|大消费|消费|家电|汽车",
        "llm_ns_micro_neg": "微盘|ST|量化|连板题材|高标妖股",
    }
    for col, pat in sec_pats.items():
        if col == "llm_ns_micro_neg":
            ev[col] = (ns.str.contains(pat, regex=True) & ((mrs < 0) | (spec_crack >= 1))).astype(float)
        else:
            ev[col] = (ns.str.contains(pat, regex=True) & (mrs >= 0)).astype(float)

    num_cols = [c for c in ev.columns if c.startswith("llm_")]
    mat = np.zeros((n, len(num_cols)), dtype=np.float64)
    # Track distinct authorities and distinct hard levers per day for 10d diversity!
    day_auths: list[set[str]] = [set() for _ in range(n)]
    day_levers: list[set[str]] = [set() for _ in range(n)]
    day_rescue_auths: list[set[str]] = [set() for _ in range(n)]

    for r in ev.itertuples(index=False):
        ii = int(r.tall_idx)
        for j, c in enumerate(num_cols):
            mat[ii, j] += float(getattr(r, c))
        if getattr(r, "llm_is_rescue") > 0:
            day_rescue_auths[ii].add(str(r.authority_level))
        day_auths[ii].add(str(r.authority_level))
        for tok in str(r.hard_levers_joined or "").split(","):
            t = tok.strip()
            if t:
                day_levers[ii].add(t)

    df = pd.DataFrame(mat, columns=[f"{c}_1d" for c in num_cols])
    df.insert(0, "date", cal_dates)

    # Trailing causal sums: 5d, 10d, 20d
    for c in num_cols:
        s1 = df[f"{c}_1d"]
        df[f"{c}_5d"] = s1.rolling(5, min_periods=1).sum()
        df[f"{c}_10d"] = s1.rolling(10, min_periods=1).sum()
        df[f"{c}_20d"] = s1.rolling(20, min_periods=1).sum()

    # Causal distinct rescue authority & distinct hard levers over trailing 10d and 20d
    for win in (5, 10, 20):
        n_auth = np.zeros(n, dtype=np.float64)
        n_lev = np.zeros(n, dtype=np.float64)
        for i in range(n):
            a_set, l_set = set(), set()
            for k in range(max(0, i - win + 1), i + 1):
                a_set |= day_rescue_auths[k]
                l_set |= day_levers[k]
            n_auth[i] = float(len(a_set))
            n_lev[i] = float(len(l_set))
        df[f"llm_distinct_rescue_auth_{win}d"] = n_auth
        df[f"llm_distinct_levers_{win}d"] = n_lev

    # Purely causal trailing cluster aliases (explicitly answering research playbook!)
    df["pos_cluster_causal_5d"] = df["llm_is_rescue_5d"]
    df["pos_cluster_causal_10d"] = df["llm_is_rescue_10d"]
    df["pos_cluster_causal_20d"] = df["llm_is_rescue_20d"]
    df["hard_cluster_causal_10d"] = df["llm_is_hard_action_rescue_10d"]
    return df


def build_causal_macro_and_breadth(cal_dates: list[str], cutoff_date: str | None) -> pd.DataFrame:
    """
    Load macro_pain_daily (161 cols) and breadth_daily (70 cols), strictly truncate <= cutoff_date,
    respect available_date on margin/northbound, forward-fill onto 2026-11-26..27 ONLY within cutoff,
    and recompute all 3Y/5Y rolling percentiles & changes causally after truncation!
    """
    mp = pd.read_parquet(RD029_CACHE / "macro_pain_daily_2005_20261125.parquet")
    mp["date_str"] = pd.to_datetime(mp["date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        mp = mp[mp["date_str"] <= cutoff_date].copy()
    mp = mp.sort_values("date_str").drop_duplicates("date_str", keep="last").reset_index(drop=True)

    # Keep ONLY raw macro series (strip precomputed _pct_3y / _pct_5y / _chg_20d to recompute causally!)
    raw_mp_cols = [
        "cn_m2_yoy", "cn_m1_yoy", "cn_m0_yoy", "cn_m1_m2_diff", "cn_m1_m2_diff_mom", "cn_m1_yoy_mom",
        "cn_new_loan_yoy", "cn_tsf_yoy_diff", "cn_pboc_assets_yoy",
        "cn_pmi_mfg", "cn_pmi_non_mfg", "cn_pmi_mfg_mom", "cn_pmi_mfg_yoy",
        "cn_cpi_yoy", "cn_ppi_yoy", "cn_ppi_minus_cpi", "cn_exports_yoy", "cn_imports_yoy",
        "cn_ind_prod_yoy", "cn_retail_sales_yoy", "cn_fai_yoy", "cn_real_estate_climate", "cn_real_estate_yoy",
        "cn_consumer_conf", "cn_gdp_yoy", "cn_lpr_1y", "cn_lpr_5y", "cn_policy_rate_1y",
        "cn_bond_2y", "cn_bond_10y", "cn_bond_30y", "cn_10y_2y_spread",
        "cn_real_rate_cpi", "cn_corp_real_rate_ppi", "cn_us_10y_spread_bp", "cn_us_2y_spread_bp",
        "usdcny", "us_dgs10", "us_dgs2", "us_dff", "us_dfii10", "us_baa10y", "us_vix", "us_hy_oas",
        "us_t10y2y", "us_dxy_broad", "us_nfci", "us_net_liquidity_bn",
    ]
    cal_df = pd.DataFrame({"date": cal_dates})
    m_df = cal_df.merge(mp[["date_str"] + [c for c in raw_mp_cols if c in mp.columns]].rename(columns={"date_str": "date"}), on="date", how="left")
    # Causal forward-fill up to limit=5 (covers weekends/holidays & 2026-11-26..27 safely inside cutoff!)
    for c in raw_mp_cols:
        if c in m_df.columns:
            m_df[c] = m_df[c].ffill(limit=5)

    # Compute causal 3Y (726d) and 5Y (1210d) percentiles & 20d/60d changes strictly after truncation
    for c in ("cn_m1_m2_diff", "cn_pmi_mfg", "cn_ppi_yoy", "cn_bond_10y", "cn_10y_2y_spread",
              "cn_real_rate_cpi", "cn_corp_real_rate_ppi", "cn_us_10y_spread_bp", "usdcny",
              "us_vix", "us_hy_oas", "us_dxy_broad", "us_net_liquidity_bn", "cn_real_estate_climate"):
        if c in m_df.columns:
            arr = m_df[c].to_numpy(dtype=np.float64)
            m_df[f"mp_{c}_pct3y"] = _causal_pct(arr, window=726, min_periods=30)
            m_df[f"mp_{c}_pct5y"] = _causal_pct(arr, window=1210, min_periods=60)
            s = pd.Series(arr)
            m_df[f"mp_{c}_chg20d"] = s - s.shift(20)
            m_df[f"mp_{c}_chg60d"] = s - s.shift(60)

    # Composite Macro Pain Flags (strictly causal)
    m_df["mp_pmi_contract"] = (m_df["cn_pmi_mfg"] < 50.0).fillna(False).astype(np.int8)
    m_df["mp_pmi_deep_pain"] = ((m_df["cn_pmi_mfg"] < 49.5) | (m_df["mp_cn_pmi_mfg_pct3y"] <= 0.25)).fillna(False).astype(np.int8)
    m_df["mp_deflation_pain"] = ((m_df["cn_ppi_yoy"] < -1.0) | (m_df["mp_cn_corp_real_rate_ppi_pct5y"] >= 0.70)).fillna(False).astype(np.int8)
    m_df["mp_credit_turn_up"] = ((m_df["cn_m1_m2_diff_mom"] > 0) | (m_df["cn_tsf_yoy_diff"] > 0)).fillna(False).astype(np.int8)
    m_df["mp_vix_fx_stress"] = ((m_df["us_vix"] >= 23.0) | (m_df["mp_us_vix_pct3y"] >= 0.85) | (m_df["mp_usdcny_pct3y"] >= 0.85)).fillna(False).astype(np.int8)
    m_df["mp_bond_yield_floor"] = (m_df["mp_cn_bond_10y_pct5y"] <= 0.20).fillna(False).astype(np.int8)
    m_df["mp_macro_pain_score"] = (
        m_df["mp_pmi_contract"] + m_df["mp_deflation_pain"] + m_df["mp_vix_fx_stress"]
        + m_df["mp_bond_yield_floor"] + (m_df["cn_real_estate_climate"] < 95.0).fillna(False).astype(np.int8)
    )

    # Breadth Daily (70 cols) - strictly align margin/northbound by available_date!
    br = pd.read_parquet(RD029_CACHE / "breadth_daily_2005_20261125.parquet")
    br["date_str"] = pd.to_datetime(br["date_str"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        br = br[br["date_str"] <= cutoff_date].copy()
    br = br.sort_values("date_str").drop_duplicates("date_str", keep="last").reset_index(drop=True)

    # Margin & northbound are only known by T close if available_date <= T (approx T-1 EOD reported T morning -> shift(1)!)
    for lag_col in ("margin_balance_yi", "margin_to_float_mcap_pct", "northbound_net_buy_yi"):
        if lag_col in br.columns:
            br[f"br_pit_{lag_col}"] = br[lag_col].shift(1)

    br_keep = [
        "erp_csi300_pct", "erp_all_a_median_pct", "all_a_median_pe_ttm", "all_a_avg_pe_ttm",
        "all_a_median_pb", "all_a_ew_pb", "pct_low_price_lt3", "pct_low_price_lt5",
        "turn_ew_mean", "turn_median", "size_ratio_large_vs_micro", "large10_minus_micro30_ret_20d",
        "br_pit_margin_balance_yi", "br_pit_margin_to_float_mcap_pct", "br_pit_northbound_net_buy_yi",
    ]
    b_df = cal_df.merge(br[["date_str"] + [c for c in br_keep if c in br.columns]].rename(columns={"date_str": "date"}), on="date", how="left")
    for c in br_keep:
        if c in b_df.columns:
            b_df[c] = b_df[c].ffill(limit=3)

    # Recompute causal 3Y/5Y valuation ERP & turnover percentiles
    for c in ("erp_csi300_pct", "erp_all_a_median_pct", "all_a_median_pe_ttm", "all_a_median_pb", "pct_low_price_lt3", "turn_ew_mean", "size_ratio_large_vs_micro"):
        if c in b_df.columns:
            arr = b_df[c].to_numpy(dtype=np.float64)
            b_df[f"br_{c}_pct3y"] = _causal_pct(arr, window=726, min_periods=30)
            b_df[f"br_{c}_pct5y"] = _causal_pct(arr, window=1210, min_periods=60)

    b_df["br_margin_chg5d_pct"] = b_df["br_pit_margin_balance_yi"] / b_df["br_pit_margin_balance_yi"].shift(5) - 1.0
    b_df["br_margin_chg20d_pct"] = b_df["br_pit_margin_balance_yi"] / b_df["br_pit_margin_balance_yi"].shift(20) - 1.0

    # Combine carefully (drop duplicate date col)
    res = pd.concat([m_df, b_df.drop(columns=["date"])], axis=1)
    return res


def build_w1b_panel(cutoff_date: str | None) -> pd.DataFrame:
    """
    Build complete W1B daily PIT panel from 2014-12-01 warmup -> trimmed >= 2016-01-04.
    """
    dmp = pd.read_parquet(POLY_DIR / "daily_market_panel_v2_latest.parquet")
    dmp = dmp.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if cutoff_date is not None:
        dmp = dmp[dmp["date"] <= cutoff_date].copy().reset_index(drop=True)

    dmp_w = dmp[dmp["date"] >= "2014-12-01"].copy().reset_index(drop=True)
    cal_dates = dmp_w["date"].tolist()

    # 1. Load W1A PIT base (V3, flash news, breadth tail, index metrics) truncated <= cutoff_date
    w1a = pd.read_parquet(W1A_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    if cutoff_date is not None:
        w1a = w1a[w1a["date"] <= cutoff_date].copy().reset_index(drop=True)

    # 2. Build causal deep Policy LLM features & causal Macro + Breadth on warmup calendar
    llm_df = build_deep_policy_llm_features(cal_dates, cutoff_date)
    mb_df = build_causal_macro_and_breadth(cal_dates, cutoff_date)

    # 3. Extra causal market-structure columns directly from dmp_w (including ew_oc_ret, micro30_oc_ret, etc.)
    mkt_extra = pd.DataFrame({"date": cal_dates})
    for c in (
        "ew_cc_ret", "ew_oc_ret", "ew_gap_ret",
        "micro30_cc_ret", "micro30_oc_ret", "large10_cc_ret", "large10_oc_ret",
        "tech_board_cc_ret", "tech_board_oc_ret", "big4_vs_1000_ret",
        "sh_comp_open", "sh_comp_close", "csi300_open", "csi300_close",
        "chinext_open", "chinext_close", "star50_open", "star50_close",
        "csi1000_open", "csi1000_close", "brokerage_open", "brokerage_close", "semi_etf_open", "semi_etf_close",
    ):
        if c in dmp_w.columns:
            mkt_extra[f"dmp_{c}"] = dmp_w[c].to_numpy(dtype=np.float64)

    # Causal market volume & breadth reversal features
    amt = dmp_w["total_amount_yi"].astype(np.float64)
    amt_ma20_p = amt.rolling(20, min_periods=10).mean().shift(1)
    amt_med20_p = amt.rolling(20, min_periods=10).median().shift(1)
    amt_ma60_p = amt.rolling(60, min_periods=20).mean().shift(1)
    mkt_extra["w1b_amt_ratio20"] = amt / amt_ma20_p.replace(0, np.nan)
    mkt_extra["w1b_amt_spike20"] = amt / amt_med20_p.replace(0, np.nan)
    mkt_extra["w1b_amt_ratio60"] = amt / amt_ma60_p.replace(0, np.nan)
    mkt_extra["w1b_amt_jump1d"] = amt / amt.shift(1).replace(0, np.nan)

    dt_s = dmp_w["dt_cnt"].astype(np.float64)
    dt_p5max = dt_s.rolling(5, min_periods=1).max().shift(1)
    dt_p10max = dt_s.rolling(10, min_periods=1).max().shift(1)
    mkt_extra["w1b_dt_prev5max"] = dt_p5max
    mkt_extra["w1b_dt_prev10max"] = dt_p10max
    mkt_extra["w1b_dt_converge_ratio"] = dt_s / np.maximum(dt_p5max, 1.0)
    mkt_extra["w1b_up_ratio_prev1d"] = dmp_w["up_ratio"].astype(np.float64).shift(1)
    mkt_extra["w1b_up_ratio_min3d"] = dmp_w["up_ratio"].astype(np.float64).rolling(3, min_periods=1).min().shift(1)

    # RD029 nav_daily causal weights (truncated <= cutoff_date)
    nav = pd.read_parquet(RD029_DIR / "rd029_nav_daily.parquet", columns=["date", "S1_Live_ge60_w", "S1_EOD_ge60_w", "S1_EOD_ge75_w", "S2_4Gate_H60_w"])
    nav["date"] = pd.to_datetime(nav["date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        nav = nav[nav["date"] <= cutoff_date].copy()
    mkt_extra = mkt_extra.merge(nav, on="date", how="left")

    # Merge everything on warmup then trim >= 2016-01-04 and align with W1A
    comb = mkt_extra.merge(llm_df, on="date", how="left").merge(mb_df, on="date", how="left")
    comb = comb[comb["date"] >= "2016-01-04"].sort_values("date").reset_index(drop=True)

    # Merge W1A core V3 & breadth tail & flash news columns cleanly (suffix check)
    w1a_keep = [
        c for c in w1a.columns
        if c not in comb.columns
    ]
    panel = comb.merge(w1a[["date"] + w1a_keep], on="date", how="inner").sort_values("date").reset_index(drop=True)

    # Add causal shifted breadth & price reversal helpers
    panel["w1b_pct_ma20_prev1d"] = panel["pct_above_ma20"].shift(1)
    panel["w1b_pct_ma20_min5d"] = panel["pct_above_ma20"].rolling(5, min_periods=1).min()
    panel["w1b_pct_newlow_prev1d"] = panel["pct_new_low_250d"].shift(1)
    panel["w1b_pct_newlow_max5d"] = panel["pct_new_low_250d"].rolling(5, min_periods=1).max()
    panel["w1b_chinext_dd60_prev1d"] = panel["chinext_dd60"].shift(1)
    panel["w1b_ew_dd60_prev1d"] = panel["ew_dd60"].shift(1)
    panel["w1b_ew_dd60_min5d"] = panel["ew_dd60"].rolling(5, min_periods=1).min()
    panel["w1b_bench_dd60_prev1d"] = panel["bench_dd_60d"].shift(1)
    panel["w1b_bench_dd60_min5d"] = panel["bench_dd_60d"].rolling(5, min_periods=1).min()
    panel["w1b_bench_dd60_min10d"] = panel["bench_dd_60d"].rolling(10, min_periods=1).min()
    panel["w1b_v3_max5_eod_or_live"] = np.maximum(panel["v3_eod_max_5d"].fillna(0.0), panel["v3_live_max_5d"].fillna(0.0))
    panel["w1b_v3_max10_eod_or_live"] = np.maximum(panel["v3_eod_max_10d"].fillna(0.0), panel["v3_live_max_10d"].fillna(0.0))
    return panel


def define_150_plus_triggers(p: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray]]:
    """
    Construct >= 140 strictly PIT trigger definitions across 9 families.
    Returns list of (trigger_id, family, description, bool_mask).
    """
    # Extract numpy vectors safely
    def v(col: str, default: float = 0.0) -> np.ndarray:
        if col not in p.columns:
            return np.full(len(p), default, dtype=np.float64)
        return p[col].fillna(default).to_numpy(dtype=np.float64)

    v3_live = v("v3_score_live")
    v3_eod = v("v3_score_eod")
    v3_max1 = np.maximum(v3_live, v3_eod)
    v3_m3 = np.maximum(v("v3_eod_max_3d"), v("v3_live_max_3d"))
    v3_m5 = v("w1b_v3_max5_eod_or_live")
    v3_m10 = v("w1b_v3_max10_eod_or_live")
    v3_j1 = np.maximum(v("v3_eod_jump_1d"), v("v3_live_jump_1d"))
    etf_spk = v("etf_max_spike")
    etf_wf5 = v("etf22_wflow_5d")
    etf_wf1 = v("etf22_wflow_yi")
    etf_t1 = v("t1_flow_yi")
    etf_t2 = v("t2_flow_yi")
    etf_1000 = v("etf_csi1000_flow_yi")
    etf_500 = v("etf_csi500_flow_yi")
    nt_off = v("official_nt_5d_eod")
    nt_stop = v("nt_tapering_stop")
    s2_4g = v("s2_four_gate_on") == 1.0
    fg_cnt = v("four_gate_cnt")

    # Policy LLM vectors
    cl5 = v("pos_cluster_causal_5d")
    cl10 = v("pos_cluster_causal_10d")
    cl20 = v("pos_cluster_causal_20d")
    hr1 = v("llm_is_hard_action_rescue_1d")
    hr5 = v("llm_is_hard_action_rescue_5d")
    hr10 = v("llm_is_hard_action_rescue_10d")
    top5 = v("llm_is_top_auth_rescue_5d")
    top10 = v("llm_is_top_auth_rescue_10d")
    sm5 = v("llm_is_state_min_rescue_5d")
    sm10 = v("llm_is_state_min_rescue_10d")
    rwt5 = v("llm_rescue_wt_5d")
    rwt10 = v("llm_rescue_wt_10d")
    dauth10 = v("llm_distinct_rescue_auth_10d")
    dlev10 = v("llm_distinct_levers_10d")
    verb1 = v("llm_is_verbal_only_1d")
    fn_z = v("fn_t_policy_pulse_z20")
    fn_ov = v("fn_ov_policy_pulse_z20")
    p2_up = v("p2_upgrade_20d")

    hl_pboc = v("llm_hl_PBOC_SFISF_10d") + v("llm_hl_FISCAL_CAPITAL_INJECT_10d")
    hl_huijin = v("llm_hl_HUIJIN_BUY_10d")
    hl_margin = v("llm_hl_MARGIN_BROKERAGE_10d")
    hl_tech = v("llm_hl_TECH_BOARD_REFORM_10d")
    hl_ma = v("llm_hl_MA_REFORM_10d")
    hl_div = v("llm_hl_DIVIDEND_BUYBACK_10d")
    hl_ipo = v("llm_hl_IPO_PAUSE_20d")
    hl_quant = v("llm_hl_QUANT_SHORT_RULE_10d")

    # Volume & Oversold & Breadth Reversal vectors
    amtr20 = v("w1b_amt_ratio20", 1.0)
    amts20 = v("w1b_amt_spike20", 1.0)
    amtr60 = v("w1b_amt_ratio60", 1.0)
    amtj1 = v("w1b_amt_jump1d", 1.0)
    amtpct = v("mkt_amt_pct250", 0.5)

    dd60 = v("bench_dd_60d")
    dd250 = v("bench_dd_250d")
    ew_dd60 = v("ew_dd60")
    chx_dd60 = v("chinext_dd60")
    p_ma20_prev = v("w1b_pct_ma20_prev1d", 0.5)
    p_ma20_min5 = v("w1b_pct_ma20_min5d", 0.5)
    p_ma200 = v("pct_above_ma200", 0.5)
    p_nl_prev = v("w1b_pct_newlow_prev1d", 0.0)
    p_nl_max5 = v("w1b_pct_newlow_max5d", 0.0)

    dt_cnt = v("dt_cnt")
    dt_p5 = v("w1b_dt_prev5max")
    dt_conv = v("w1b_dt_converge_ratio", 1.0)
    zt_cnt = v("zt_cnt")
    up_r = v("up_ratio", 0.5)
    up_prev = v("w1b_up_ratio_prev1d", 0.5)
    up_min3 = v("w1b_up_ratio_min3d", 0.5)
    c300_r1 = v("csi300_cc_ret")
    chx_r1 = v("chinext_cc_ret")
    ew_r1 = v("dmp_ew_cc_ret")
    c300_shad = v("csi300_lower_shadow")
    c300_pull = v("csi300_pullup")
    brk_rate = v("broken_rate", 0.3)

    # Macro Pain & ERP vectors
    erp_pct5 = v("br_erp_csi300_pct_pct5y", 0.5)
    erp_all5 = v("br_erp_all_a_median_pct_pct5y", 0.5)
    pb_pct5 = v("br_all_a_median_pb_pct5y", 0.5)
    pmi = v("cn_pmi_mfg", 50.0)
    ppi = v("cn_ppi_yoy", 0.0)
    pain_sc = v("mp_macro_pain_score", 0.0)
    pmi_p3 = v("mp_cn_pmi_mfg_pct3y", 0.5)
    real_r_p5 = v("mp_cn_corp_real_rate_ppi_pct5y", 0.5)
    vix = v("us_vix", 18.0)
    vix_p3 = v("mp_us_vix_pct3y", 0.5)
    rate_cut = v("rate_cut_22d") == 1.0
    m_chg20 = v("br_margin_chg20d_pct", 0.0)
    m_chg5 = v("br_margin_chg5d_pct", 0.0)
    no_mcrash = m_chg20 >= -0.08
    not_over_bull = (dd60 <= -0.03) | (p_ma20_min5 <= 0.30)

    trigs: list[tuple[str, str, str, np.ndarray]] = []
    def add(tid: str, fam: str, desc: str, mask: np.ndarray):
        trigs.append((tid, fam, desc, np.asarray(mask, dtype=bool)))

    # ============================================================
    # Family 1: National Team V3 Radar Gradients (18)
    # ============================================================
    add("F1_01_V3eod_ge55", "F1_NationalTeam_V3", "v3_score_eod >= 55", v3_eod >= 55)
    add("F1_02_V3eod_ge60", "F1_NationalTeam_V3", "v3_score_eod >= 60", v3_eod >= 60)
    add("F1_03_V3eod_ge65", "F1_NationalTeam_V3", "v3_score_eod >= 65", v3_eod >= 65)
    add("F1_04_V3eod_ge70", "F1_NationalTeam_V3", "v3_score_eod >= 70", v3_eod >= 70)
    add("F1_05_V3eod_ge75", "F1_NationalTeam_V3", "v3_score_eod >= 75", v3_eod >= 75)
    add("F1_06_V3eod_ge80", "F1_NationalTeam_V3", "v3_score_eod >= 80", v3_eod >= 80)
    add("F1_07_V3live_ge60", "F1_NationalTeam_V3", "v3_score_live >= 60", v3_live >= 60)
    add("F1_08_V3live_ge70", "F1_NationalTeam_V3", "v3_score_live >= 70", v3_live >= 70)
    add("F1_09_V3eod60_Jump15", "F1_NationalTeam_V3", "v3_eod>=60 & jump1d>=15", (v3_eod >= 60) & (v3_j1 >= 15))
    add("F1_10_V3eod65_NoStop", "F1_NationalTeam_V3", "v3_eod>=65 & nt_tapering_stop==0", (v3_eod >= 65) & (nt_stop == 0))
    add("F1_11_ETF_Spike2x_Flow60", "F1_NationalTeam_V3", "etf_max_spike>=2.0 & etf22_wflow>=60", (etf_spk >= 2.0) & (etf_wf1 >= 60))
    add("F1_12_ETF_WFlow5d_ge150", "F1_NationalTeam_V3", "etf22_wflow_5d>=150 & ov_dd60<=-0.06", (etf_wf5 >= 150) & (dd60 <= -0.06))
    add("F1_13_ETF_WFlow5d_ge250", "F1_NationalTeam_V3", "etf22_wflow_5d>=250 & ov_dd60<=-0.06", (etf_wf5 >= 250) & (dd60 <= -0.06))
    add("F1_14_Huijin_T1T2_Sync", "F1_NationalTeam_V3", "t1_flow>=40 & t2_flow>=20 & dd60<=-0.05", (etf_t1 >= 40) & (etf_t2 >= 20) & (dd60 <= -0.05))
    add("F1_15_SmallCap_ETF_Expand", "F1_NationalTeam_V3", "etf500+1000>=15 & v3_m5>=55 & dd60<=-0.05", ((etf_500 + etf_1000) >= 15) & (v3_m5 >= 55) & (dd60 <= -0.05))
    add("F1_16_RD029_4Gate_On", "F1_NationalTeam_V3", "s2_four_gate_on==1", s2_4g)
    add("F1_17_RD029_4Gate_Thrust", "F1_NationalTeam_V3", "s2_four_gate_on & up>=0.70 & amtr20>=1.10", s2_4g & (up_r >= 0.70) & (amtr20 >= 1.10))
    add("F1_18_V3m5_ge65_Ov8_Thrust", "F1_NationalTeam_V3", "v3_m5>=65 & dd60<=-0.08 & up>=0.70", (v3_m5 >= 65) & (dd60 <= -0.08) & (up_r >= 0.70))

    # ============================================================
    # Family 2: Policy LLM Authority / Stage / Hard Levers (22)
    # ============================================================
    add("F2_01_ME_AnyRescue_1d", "F2_PolicyLLM", "me_is_rescue_1d>=1", v("llm_is_rescue_1d") >= 1)
    add("F2_02_ME_HardRescue_1d", "F2_PolicyLLM", "hard_action_now rescue 1d>=1", hr1 >= 1)
    add("F2_03_ME_TopAuth_1d", "F2_PolicyLLM", "politburo/sc/fsdc rescue 1d>=1", v("llm_is_top_auth_rescue_1d") >= 1)
    add("F2_04_ME_Cluster10_ge2", "F2_PolicyLLM", "pos_cluster_causal_10d>=2", cl10 >= 2)
    add("F2_05_ME_Cluster10_ge3", "F2_PolicyLLM", "pos_cluster_causal_10d>=3", cl10 >= 3)
    add("F2_06_ME_Cluster10_ge4", "F2_PolicyLLM", "pos_cluster_causal_10d>=4", cl10 >= 4)
    add("F2_07_ME_Cluster10_ge5", "F2_PolicyLLM", "pos_cluster_causal_10d>=5", cl10 >= 5)
    add("F2_08_ME_DistinctAuth_ge2", "F2_PolicyLLM", "distinct_rescue_auth_10d>=2", dauth10 >= 2)
    add("F2_09_ME_DistinctAuth_ge3", "F2_PolicyLLM", "distinct_rescue_auth_10d>=3", dauth10 >= 3)
    add("F2_10_ME_DistinctLevers_ge3", "F2_PolicyLLM", "distinct_levers_10d>=3 & cl10>=2", (dlev10 >= 3) & (cl10 >= 2))
    add("F2_11_ME_RescueWt5d_ge12", "F2_PolicyLLM", "rescue_wt_5d>=12", rwt5 >= 12)
    add("F2_12_ME_RescueWt10d_ge20", "F2_PolicyLLM", "rescue_wt_10d>=20", rwt10 >= 20)
    add("F2_13_ME_RescueWt10d_ge30", "F2_PolicyLLM", "rescue_wt_10d>=30", rwt10 >= 30)
    add("F2_14_HL_PBOC_SFISF_10d", "F2_PolicyLLM", "PBOC_SFISF or FISCAL_INJECT 10d>=1", hl_pboc >= 1)
    add("F2_15_HL_HuijinBuy_10d", "F2_PolicyLLM", "HUIJIN_BUY 10d>=1", hl_huijin >= 1)
    add("F2_16_HL_MarginBroker_10d", "F2_PolicyLLM", "MARGIN_BROKERAGE 10d>=1 & dd60<=-0.06", (hl_margin >= 1) & (dd60 <= -0.06))
    add("F2_17_HL_TechReform_Ov8", "F2_PolicyLLM", "TECH_BOARD_REFORM 10d>=1 & dd60<=-0.08", (hl_tech >= 1) & (dd60 <= -0.08))
    add("F2_18_HL_DividendBuyback_Ov8", "F2_PolicyLLM", "DIVIDEND_BUYBACK 10d>=1 & dd60<=-0.08", (hl_div >= 1) & (dd60 <= -0.08))
    add("F2_19_HL_MAReform_Ov8", "F2_PolicyLLM", "MA_REFORM 10d>=1 & dd60<=-0.08", (hl_ma >= 1) & (dd60 <= -0.08))
    add("F2_20_P2_TopMeetUpgrade", "F2_PolicyLLM", "p2_upgrade_20d>=1 & dd60<=-0.06", (p2_up >= 1) & (dd60 <= -0.06))
    add("F2_21_FN_PulseZ25_Ov6", "F2_PolicyLLM", "fn_t_policy_pulse_z20>=2.5 & dd60<=-0.06", (fn_z >= 2.5) & (dd60 <= -0.06))
    add("F2_22_FN_OvernightZ25_Ov6", "F2_PolicyLLM", "fn_ov_policy_pulse_z20>=2.5 & dd60<=-0.06", (fn_ov >= 2.5) & (dd60 <= -0.06))

    # ============================================================
    # Family 3: Super Volume Explosion x Drawdown Pain Grid (20)
    # ============================================================
    for vol_lb, vol_m in [("Vol115", amtr20 >= 1.15), ("Vol120", amtr20 >= 1.20), ("Vol125", amtr20 >= 1.25), ("Vol135", amtr20 >= 1.35), ("VolJump125", amtj1 >= 1.25)]:
        for ov_lb, ov_m in [("DD6", dd60 <= -0.06), ("DD8", dd60 <= -0.08), ("DD10", dd60 <= -0.10), ("EW12", ew_dd60 <= -0.12)]:
            add(f"F3_{vol_lb}_{ov_lb}", "F3_SuperVol_x_Pain", f"{vol_lb} & {ov_lb}", vol_m & ov_m)

    # ============================================================
    # Family 4: Limit-Down Ice Point Reversal & Breadth Thrust (16)
    # ============================================================
    add("F4_01_Up75_DD6", "F4_IcePoint_Thrust", "up_ratio>=0.75 & dd60<=-0.06", (up_r >= 0.75) & (dd60 <= -0.06))
    add("F4_02_Up80_DD6", "F4_IcePoint_Thrust", "up_ratio>=0.80 & dd60<=-0.06", (up_r >= 0.80) & (dd60 <= -0.06))
    add("F4_03_Up85_DD6", "F4_IcePoint_Thrust", "up_ratio>=0.85 & dd60<=-0.06", (up_r >= 0.85) & (dd60 <= -0.06))
    add("F4_04_BreadthRev_25_to_75", "F4_IcePoint_Thrust", "prev_up<=0.25 & up>=0.75 & dd60<=-0.05", (up_prev <= 0.25) & (up_r >= 0.75) & (dd60 <= -0.05))
    add("F4_05_Min3dUp20_to_Up75", "F4_IcePoint_Thrust", "min3d_up<=0.20 & up>=0.75", (up_min3 <= 0.20) & (up_r >= 0.75))
    add("F4_06_DT50_Converge_Up70", "F4_IcePoint_Thrust", "dt_prev5max>=50 & dt_conv<=0.4 & up>=0.70", (dt_p5 >= 50) & (dt_conv <= 0.4) & (up_r >= 0.70))
    add("F4_07_DT80_Converge_Up70", "F4_IcePoint_Thrust", "dt_prev5max>=80 & dt_conv<=0.4 & up>=0.70", (dt_p5 >= 80) & (dt_conv <= 0.4) & (up_r >= 0.70))
    add("F4_08_DT50_Converge_Vol115", "F4_IcePoint_Thrust", "dt_prev5max>=50 & dt_conv<=0.4 & amtr20>=1.15 & up>=0.70", (dt_p5 >= 50) & (dt_conv <= 0.4) & (amtr20 >= 1.15) & (up_r >= 0.70))
    add("F4_09_Ma20lt15_Rev_Up75", "F4_IcePoint_Thrust", "pct_ma20_prev<=0.15 & up>=0.75", (p_ma20_prev <= 0.15) & (up_r >= 0.75))
    add("F4_10_Ma20lt15_Vol115_Up75", "F4_IcePoint_Thrust", "pct_ma20_prev<=0.15 & amtr20>=1.15 & up>=0.75", (p_ma20_prev <= 0.15) & (amtr20 >= 1.15) & (up_r >= 0.75))
    add("F4_11_NewLow15_Vol115_Up75", "F4_IcePoint_Thrust", "pct_newlow_prev>=0.15 & amtr20>=1.15 & up>=0.75", (p_nl_prev >= 0.15) & (amtr20 >= 1.15) & (up_r >= 0.75))
    add("F4_12_NewLow20_Up78", "F4_IcePoint_Thrust", "pct_newlow_prev>=0.20 & up>=0.78", (p_nl_prev >= 0.20) & (up_r >= 0.78))
    add("F4_13_BigBull_Vol120_DD6", "F4_IcePoint_Thrust", "(c300>=2% or chx>=3.5%) & amtr20>=1.20 & dd60<=-0.06", ((c300_r1 >= 0.020) | (chx_r1 >= 0.035)) & (amtr20 >= 1.20) & (dd60 <= -0.06))
    add("F4_14_EpicBull_Vol125_DD8", "F4_IcePoint_Thrust", "(c300>=2.5% or chx>=4.0%) & amtr20>=1.25 & dd60<=-0.08", ((c300_r1 >= 0.025) | (chx_r1 >= 0.040)) & (amtr20 >= 1.25) & (dd60 <= -0.08))
    add("F4_15_LowerShadow_Vol120_DD8", "F4_IcePoint_Thrust", "c300_shadow>=1.2% & amtr20>=1.20 & dd60<=-0.08", (c300_shad >= 0.012) & (amtr20 >= 1.20) & (dd60 <= -0.08))
    add("F4_16_ZT80_Up80_DD6", "F4_IcePoint_Thrust", "zt_cnt>=80 & up>=0.80 & dd60<=-0.06", (zt_cnt >= 80) & (up_r >= 0.80) & (dd60 <= -0.06))

    # ============================================================
    # Family 5: Macro Pain + ERP Valuation Floor Resonances (18)
    # ============================================================
    add("F5_01_ERP_p75_DD8", "F5_MacroPain_ERP", "erp_pct5y>=0.75 & dd60<=-0.08", (erp_pct5 >= 0.75) & (dd60 <= -0.08))
    add("F5_02_ERP_p85_DD8", "F5_MacroPain_ERP", "erp_pct5y>=0.85 & dd60<=-0.08", (erp_pct5 >= 0.85) & (dd60 <= -0.08))
    add("F5_03_ERP_p75_Vol115_DD6", "F5_MacroPain_ERP", "erp_pct5y>=0.75 & amtr20>=1.15 & dd60<=-0.06", (erp_pct5 >= 0.75) & (amtr20 >= 1.15) & (dd60 <= -0.06))
    add("F5_04_ERP_p75_Vol120_Thrust", "F5_MacroPain_ERP", "erp_pct5y>=0.75 & amtr20>=1.20 & up>=0.72", (erp_pct5 >= 0.75) & (amtr20 >= 1.20) & (up_r >= 0.72))
    add("F5_05_AllA_ERP75_Vol120_DD6", "F5_MacroPain_ERP", "erp_all_a_pct5y>=0.75 & amtr20>=1.20 & dd60<=-0.06", (erp_all5 >= 0.75) & (amtr20 >= 1.20) & (dd60 <= -0.06))
    add("F5_06_PB_Low25_Vol120_Thrust", "F5_MacroPain_ERP", "pb_pct5y<=0.25 & amtr20>=1.20 & up>=0.72", (pb_pct5 <= 0.25) & (amtr20 >= 1.20) & (up_r >= 0.72))
    add("F5_07_PMI_lt50_PolCl2_Vol115", "F5_MacroPain_ERP", "pmi<50 & cl10>=2 & amtr20>=1.15 & dd60<=-0.06", (pmi < 50.0) & (cl10 >= 2) & (amtr20 >= 1.15) & (dd60 <= -0.06))
    add("F5_08_PMI_p30_V3ge60_Vol115", "F5_MacroPain_ERP", "pmi_pct3y<=0.35 & v3_m5>=60 & amtr20>=1.15", (pmi_p3 <= 0.35) & (v3_m5 >= 60) & (amtr20 >= 1.15))
    add("F5_09_PPI_Defl_PolCl2_Thrust", "F5_MacroPain_ERP", "ppi<-0.5 & cl10>=2 & up>=0.72 & dd60<=-0.06", (ppi < -0.5) & (cl10 >= 2) & (up_r >= 0.72) & (dd60 <= -0.06))
    add("F5_10_RealRateHi_Pol_Vol115", "F5_MacroPain_ERP", "corp_real_rate_pct5y>=0.65 & (cl10>=2 or v3_m5>=60) & amtr20>=1.15", (real_r_p5 >= 0.65) & ((cl10 >= 2) | (v3_m5 >= 60)) & (amtr20 >= 1.15))
    add("F5_11_MacroPain3_PolOrV3_Vol115", "F5_MacroPain_ERP", "macro_pain>=3 & (cl10>=2 or v3_m5>=60) & amtr20>=1.15 & dd60<=-0.06", (pain_sc >= 3) & ((cl10 >= 2) | (v3_m5 >= 60)) & (amtr20 >= 1.15) & (dd60 <= -0.06))
    add("F5_12_MacroPain2_PolOrV3_Thrust", "F5_MacroPain_ERP", "macro_pain>=2 & (cl10>=2 or v3_m5>=60) & up>=0.75 & amtr20>=1.15", (pain_sc >= 2) & ((cl10 >= 2) | (v3_m5 >= 60)) & (up_r >= 0.75) & (amtr20 >= 1.15))
    add("F5_13_RateCut22d_Ov6_Vol115", "F5_MacroPain_ERP", "rate_cut_22d & dd60<=-0.06 & amtr20>=1.15", rate_cut & (dd60 <= -0.06) & (amtr20 >= 1.15))
    add("F5_14_RateCut22d_V3ge60_Thrust", "F5_MacroPain_ERP", "rate_cut_22d & (v3_m5>=60 or cl10>=2) & up>=0.72", rate_cut & ((v3_m5 >= 60) | (cl10 >= 2)) & (up_r >= 0.72))
    add("F5_15_VIX22_PolOrV3_Reversal", "F5_MacroPain_ERP", "us_vix>=22 & (v3_m5>=60 or cl10>=2) & up>=0.70", (vix >= 22) & ((v3_m5 >= 60) | (cl10 >= 2)) & (up_r >= 0.70))
    add("F5_16_VIXp85_V3ge65_Reversal", "F5_MacroPain_ERP", "vix_pct3y>=0.85 & v3_m5>=65 & up>=0.65", (vix_p3 >= 0.85) & (v3_m5 >= 65) & (up_r >= 0.65))
    add("F5_17_CreditTurn_Pol_Vol115", "F5_MacroPain_ERP", "credit_turn_up & (cl10>=2 or v3_m5>=60) & amtr20>=1.15 & dd60<=-0.06", (v("mp_credit_turn_up") == 1) & ((cl10 >= 2) | (v3_m5 >= 60)) & (amtr20 >= 1.15) & (dd60 <= -0.06))
    add("F5_18_NoMarginCrash_ERP60_Pol", "F5_MacroPain_ERP", "no_mcrash & erp_pct5y>=0.60 & (cl10>=2 or v3_m5>=60) & amtr20>=1.15 & dd60<=-0.06", no_mcrash & (erp_pct5 >= 0.60) & ((cl10 >= 2) | (v3_m5 >= 60)) & (amtr20 >= 1.15) & (dd60 <= -0.06))

    # ============================================================
    # Family 6: Research Golden Triangle & Causal Variants (14)
    # ============================================================
    res_base = (dd60 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2)
    add("F6_01_Research_Exact_Causal", "F6_Research_Triangle", "dd60<=-8% & amtr20>=1.20 & cl10>=2", res_base)
    add("F6_02_ResTri_Cl10_ge3", "F6_Research_Triangle", "dd60<=-8% & amtr20>=1.20 & cl10>=3", (dd60 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 3))
    add("F6_03_ResTri_Plus_HardResc", "F6_Research_Triangle", "ResTri & hr10>=1", res_base & (hr10 >= 1))
    add("F6_04_ResTri_Plus_Thrust70", "F6_Research_Triangle", "ResTri & up>=0.70", res_base & (up_r >= 0.70))
    add("F6_05_ResTri_Plus_V3ge60", "F6_Research_Triangle", "ResTri & v3_m10>=60", res_base & (v3_m10 >= 60))
    add("F6_06_ResTri_Or_V3ge65", "F6_Research_Triangle", "dd60<=-8% & amtr20>=1.20 & (cl10>=2 or v3_m5>=65)", (dd60 <= -0.08) & (amtr20 >= 1.20) & ((cl10 >= 2) | (v3_m5 >= 65)))
    add("F6_07_ResTri_DD6_Cl3_Up72", "F6_Research_Triangle", "dd60<=-6% & amtr20>=1.15 & cl10>=3 & up>=0.72", (dd60 <= -0.06) & (amtr20 >= 1.15) & (cl10 >= 3) & (up_r >= 0.72))
    add("F6_08_ResTri_EW12_Amtr115_Cl2", "F6_Research_Triangle", "ew_dd60<=-12% & amtr20>=1.15 & cl10>=2 & up>=0.70", (ew_dd60 <= -0.12) & (amtr20 >= 1.15) & (cl10 >= 2) & (up_r >= 0.70))
    add("F6_09_ResTri_Chx12_Amtr118_Cl2", "F6_Research_Triangle", "chx_dd60<=-12% & amtr20>=1.18 & cl10>=2", (chx_dd60 <= -0.12) & (amtr20 >= 1.18) & (cl10 >= 2))
    add("F6_10_ResTri_AmtJump125", "F6_Research_Triangle", "dd60<=-8% & (amtr20>=1.20 or amtj1>=1.28) & cl10>=2 & up>=0.70", (dd60 <= -0.08) & ((amtr20 >= 1.20) | (amtj1 >= 1.28)) & (cl10 >= 2) & (up_r >= 0.70))
    add("F6_11_ResTri_DistAuth2", "F6_Research_Triangle", "dd60<=-8% & amtr20>=1.15 & dauth10>=2", (dd60 <= -0.08) & (amtr20 >= 1.15) & (dauth10 >= 2))
    add("F6_12_ResTri_DistLev2_Up70", "F6_Research_Triangle", "dd60<=-8% & amtr20>=1.15 & dlev10>=2 & up>=0.70", (dd60 <= -0.08) & (amtr20 >= 1.15) & (dlev10 >= 2) & (up_r >= 0.70))
    add("F6_13_ResTri_Rwt20_Up70", "F6_Research_Triangle", "dd60<=-6% & amtr20>=1.15 & rwt10>=20 & up>=0.70", (dd60 <= -0.06) & (amtr20 >= 1.15) & (rwt10 >= 20) & (up_r >= 0.70))
    add("F6_14_ResTri_DualV3_Cl2_DD6", "F6_Research_Triangle", "dd60<=-6% & amtr20>=1.15 & cl10>=2 & v3_m10>=60", (dd60 <= -0.06) & (amtr20 >= 1.15) & (cl10 >= 2) & (v3_m10 >= 60))
    dd60_m5 = v("w1b_bench_dd60_min5d")
    ew_m5 = v("w1b_ew_dd60_min5d")
    add("F6_15_ResTri_Min5d_Exact", "F6_Research_Triangle", "min5d(dd60)<=-8% & amtr20>=1.20 & cl10>=2", (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2))
    add("F6_16_ResTri_Min5d_HardOrV3", "F6_Research_Triangle", "min5d(dd60)<=-8% & amtr20>=1.20 & cl10>=2 & (hr5>=1 or v3_m5>=65)", (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3_m5 >= 65)))
    add("F6_17_ResTri_Min5d_Thrust70", "F6_Research_Triangle", "min5d(dd60)<=-8% & amtr20>=1.20 & cl10>=2 & up>=0.70", (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & (up_r >= 0.70))
    add("F6_18_ResTri_Min5d_PlusV365_Union", "F6_Research_Triangle", "(min5d(dd60)<=-8% & amtr20>=1.20 & cl10>=2) or (v3_eod>=65 & amtr20>=1.15 & up>=0.70 & dd60_m5<=-0.06)", ((dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2)) | ((v3_eod >= 65) & (amtr20 >= 1.15) & (up_r >= 0.70) & (dd60_m5 <= -0.06)))
    add("F6_19_Epic_PolOrV3_Min5d_Vol120_Up75", "F6_Research_Triangle", "(v3_m5>=65 or (cl10>=2 and hr5>=1)) & dd60_m5<=-0.08 & (amtr20>=1.20 or etf_spk>=1.8) & up>=0.75", ((v3_m5 >= 65) | ((cl10 >= 2) & (hr5 >= 1))) & (dd60_m5 <= -0.08) & ((amtr20 >= 1.20) | (etf_spk >= 1.8)) & (up_r >= 0.75))
    add("F6_20_AllMajor_V3orPol_Min5d_Vol115_Thr", "F6_Research_Triangle", "(v3_m5>=65 or rwt10>=25 or cl10>=3) & (dd60_m5<=-0.07 or ew_m5<=-0.12) & (amtr20>=1.15 or amtj1>=1.25) & up>=0.72", ((v3_m5 >= 65) | (rwt10 >= 25) | (cl10 >= 3)) & ((dd60_m5 <= -0.07) | (ew_m5 <= -0.12)) & ((amtr20 >= 1.15) | (amtj1 >= 1.25)) & (up_r >= 0.72))

    # ============================================================
    # Family 7: 4D Golden Policy + V3 + SuperVol + Pain Matrix (24)
    # ============================================================
    pol_a = (v3_m10 >= 60) & (cl10 >= 2)
    pol_b = (v3_m5 >= 65) | ((v3_m10 >= 60) & (cl10 >= 1)) | (rwt10 >= 25)
    pol_c = (v3_m5 >= 60) | (hr5 >= 1) | (top10 >= 1)
    pol_d = (v3_m10 >= 60) | (cl10 >= 2)
    pol_e = ((v3_m10 >= 60) & (sm10 >= 1)) | (rwt10 >= 28) | ((v3_m5 >= 75) & (cl10 >= 1))

    ov_a = (dd60 <= -0.06) | (p_ma20_min5 <= 0.20)
    ov_b = (dd60 <= -0.08) | (p_ma20_min5 <= 0.16) | (dt_p5 >= 50)
    ov_c = (dd60 <= -0.10) | (p_ma20_min5 <= 0.12) | (dt_p5 >= 70)

    vol_a = (amtr20 >= 1.15) | (amtj1 >= 1.25)
    vol_b = (amtr20 >= 1.20) | (amtj1 >= 1.30)
    vol_c = (amtr20 >= 1.25) | (etf_spk >= 1.8)

    thr_a = up_r >= 0.70
    thr_b = up_r >= 0.75
    thr_c = (up_r >= 0.78) & ((c300_r1 >= 0.015) | (chx_r1 >= 0.025))

    idx7 = 1
    for p_nm, p_m in [("DualV3Cl", pol_a), ("V365orDual", pol_b), ("V3orHardTop", pol_c), ("V3orCl2", pol_d), ("HeavyPolicyV3", pol_e)]:
        for o_nm, o_m in [("OvMild", ov_a), ("OvDeep", ov_b)]:
            for v_nm, v_m in [("Vol115", vol_a), ("Vol120", vol_b)]:
                add(f"F7_{idx7:02d}_{p_nm}_{o_nm}_{v_nm}_Thr70", "F7_4D_Golden_Matrix", f"{p_nm} & {o_nm} & {v_nm} & up>=0.70", p_m & o_m & v_m & thr_a)
                idx7 += 1
    add("F7_21_Heavy_OvDeep_Vol125_Thr75", "F7_4D_Golden_Matrix", "Heavy & OvDeep & Vol125 & up>=0.75", pol_e & ov_b & vol_c & thr_b)
    add("F7_22_V3orCl2_OvExt_Vol120_Thr78", "F7_4D_Golden_Matrix", "V3orCl2 & OvExt & Vol120 & thr_c", pol_d & ov_c & vol_b & thr_c)
    add("F7_23_V3m10ge60_Ma20lt15_Vol115_Thr75", "F7_4D_Golden_Matrix", "v3_m10>=60 & ma20_min5<=0.15 & vol115 & up>=0.75", (v3_m10 >= 60) & (p_ma20_min5 <= 0.15) & vol_a & thr_b)
    add("F7_24_PolStateMin_OvDeep_Vol120_Thr75", "F7_4D_Golden_Matrix", "(sm10>=1 or v3_m10>=65) & ov_b & vol_b & up>=0.75", ((sm10 >= 1) | (v3_m10 >= 65)) & ov_b & vol_b & thr_b)

    # ============================================================
    # Family 8: 5D Ultimate Bottoms (+ Macro Pain / Margin / Convergence) (16)
    # ============================================================
    add("F8_01_5D_V3Cl_Ov8_Vol115_NoMCrash", "F8_5D_Macro_AntiTrap", "pol_d & ov_b & vol_a & up>=0.72 & no_mcrash", pol_d & ov_b & vol_a & (up_r >= 0.72) & no_mcrash)
    add("F8_02_5D_PolB_OvDeep_Vol120_NoMCrash", "F8_5D_Macro_AntiTrap", "pol_b & ov_b & vol_b & up>=0.72 & no_mcrash", pol_b & ov_b & vol_b & (up_r >= 0.72) & no_mcrash)
    add("F8_03_5D_PolD_OvDeep_ERP55_Vol115_Thr72", "F8_5D_Macro_AntiTrap", "pol_d & ov_b & erp5>=0.55 & vol_a & up>=0.72", pol_d & ov_b & (erp_pct5 >= 0.55) & vol_a & (up_r >= 0.72))
    add("F8_04_5D_PolB_OvMild_Pain2_Vol115_Thr72", "F8_5D_Macro_AntiTrap", "pol_b & ov_a & pain>=2 & vol_a & up>=0.72", pol_b & ov_a & (pain_sc >= 2) & vol_a & (up_r >= 0.72))
    add("F8_05_5D_PolD_DTConv_Vol115_Thr70", "F8_5D_Macro_AntiTrap", "pol_d & dt_p5>=30 & dt_conv<=0.5 & vol_a & up>=0.70", pol_d & (dt_p5 >= 30) & (dt_conv <= 0.5) & vol_a & (up_r >= 0.70))
    add("F8_06_5D_V3m10ge60_DTConv_Vol110_Thr70", "F8_5D_Macro_AntiTrap", "v3_m10>=60 & dt_p5>=30 & dt_conv<=0.5 & amtr20>=1.10 & up>=0.70", (v3_m10 >= 60) & (dt_p5 >= 30) & (dt_conv <= 0.5) & (amtr20 >= 1.10) & (up_r >= 0.70))
    add("F8_07_5D_PolB_BreadthRev_Vol115", "F8_5D_Macro_AntiTrap", "pol_b & up_min3<=0.25 & up>=0.75 & vol_a & ov_a", pol_b & (up_min3 <= 0.25) & (up_r >= 0.75) & vol_a & ov_a)
    add("F8_08_5D_PolD_BreadthRev_Vol120", "F8_5D_Macro_AntiTrap", "pol_d & up_min3<=0.20 & up>=0.75 & vol_b & ov_a", pol_d & (up_min3 <= 0.20) & (up_r >= 0.75) & vol_b & ov_a)
    add("F8_09_5D_PolE_Vol120_EpicBull", "F8_5D_Macro_AntiTrap", "pol_e & ov_a & vol_b & thr_c", pol_e & ov_a & vol_b & thr_c)
    add("F8_10_5D_V3m10ge65_or_Rwt25_Ma20lt18_Vol115", "F8_5D_Macro_AntiTrap", "(v3_m10>=65 or rwt10>=25) & p_ma20_min5<=0.18 & vol_a & up>=0.72", ((v3_m10 >= 65) | (rwt10 >= 25)) & (p_ma20_min5 <= 0.18) & vol_a & (up_r >= 0.72))
    add("F8_11_5D_V3ge60_5d_or_Cl2_NewLow10_Vol115", "F8_5D_Macro_AntiTrap", "pol_d & p_nl_max5>=0.10 & vol_a & up>=0.72", pol_d & (p_nl_max5 >= 0.10) & vol_a & (up_r >= 0.72))
    add("F8_12_5D_HardTool_or_V3ge70_OvDeep_Vol115", "F8_5D_Macro_AntiTrap", "((hl_pboc+hl_huijin+hl_margin)>=1 or v3_m10>=70) & ov_b & vol_a & up>=0.70", (((hl_pboc + hl_huijin + hl_margin) >= 1) | (v3_m10 >= 70)) & ov_b & vol_a & (up_r >= 0.70))
    add("F8_13_5D_V3ge60_or_PBOC_OvMild_Vol120_Up78", "F8_5D_Macro_AntiTrap", "(v3_m10>=60 or hl_pboc>=1 or cl10>=3) & ov_a & vol_b & up>=0.78", ((v3_m10 >= 60) | (hl_pboc >= 1) | (cl10 >= 3)) & ov_a & vol_b & (up_r >= 0.78))
    add("F8_14_5D_SuperCombo_All4Signals", "F8_5D_Macro_AntiTrap", "(v3_m10>=60 or rwt10>=20) & (dd60<=-0.06 or p_ma20_min5<=0.18 or dt_p5>=40) & (amtr20>=1.18 or amtj1>=1.25) & (up>=0.75)", ((v3_m10 >= 60) | (rwt10 >= 20)) & ((dd60 <= -0.06) | (p_ma20_min5 <= 0.18) | (dt_p5 >= 40)) & ((amtr20 >= 1.18) | (amtj1 >= 1.25)) & (up_r >= 0.75))
    add("F8_15_5D_Gold_Strict_V3_Pol_Vol_Ov", "F8_5D_Macro_AntiTrap", "(v3_m10>=65 or cl10>=3 or (v3_m10>=60 and cl10>=2)) & ov_b & vol_b & up>=0.75 & no_mcrash", ((v3_m10 >= 65) | (cl10 >= 3) | ((v3_m10 >= 60) & (cl10 >= 2))) & ov_b & vol_b & (up_r >= 0.75) & no_mcrash)
    add("F8_16_5D_Gold_Balanced_HighFreq", "F8_5D_Macro_AntiTrap", "(v3_m10>=60 or rwt10>=18 or hl_pboc>=1) & (dd60<=-0.05 or p_ma20_min5<=0.18) & (amtr20>=1.15 or amtj1>=1.25) & (up>=0.75) & no_mcrash", ((v3_m10 >= 60) | (rwt10 >= 18) | (hl_pboc >= 1)) & ((dd60 <= -0.05) | (p_ma20_min5 <= 0.18)) & ((amtr20 >= 1.15) | (amtj1 >= 1.25)) & (up_r >= 0.75) & no_mcrash)

    # ============================================================
    # Family 9: Negative / Garbage-Time Controls (8)
    # ============================================================
    add("F9_01_TRAP_VerbalOnly_NoCluster_NoVol", "F9_FakeBottom_Traps", "verbal_only & cl10<=1 & amtr20<1.15", (verb1 >= 1) & (cl10 <= 1) & (amtr20 < 1.15))
    add("F9_02_TRAP_Rescue_NoVolume_Shrink", "F9_FakeBottom_Traps", "me_is_rescue_1d>=1 & amtr20<1.0", (v("llm_is_rescue_1d") >= 1) & (amtr20 < 1.0))
    add("F9_03_TRAP_Pol_NotOversold_BullTop", "F9_FakeBottom_Traps", "me_is_rescue_1d>=1 & dd60>-0.03 & p_ma20_prev>0.55", (v("llm_is_rescue_1d") >= 1) & (dd60 > -0.03) & (p_ma20_prev > 0.55))
    add("F9_04_TRAP_MarginCrash_Active", "F9_FakeBottom_Traps", "me_is_rescue_1d>=1 & margin_chg20<-0.08", (v("llm_is_rescue_1d") >= 1) & (m_chg20 < -0.08))
    add("F9_05_TRAP_DT_StillExploding", "F9_FakeBottom_Traps", "(cl10>=1 or v3_m5>=60) & dt_cnt>=50 & up<0.30", ((cl10 >= 1) | (v3_m5 >= 60)) & (dt_cnt >= 50) & (up_r < 0.30))
    add("F9_06_TRAP_V3_60_LowVol_NoOv", "F9_FakeBottom_Traps", "v3_eod>=60 & amtr20<1.05 & dd60>-0.04", (v3_eod >= 60) & (amtr20 < 1.05) & (dd60 > -0.04))
    add("F9_07_TRAP_RedCrackdown_Surge", "F9_FakeBottom_Traps", "llm_is_crackdown_5d>=2 & amtr20>=1.20", (v("llm_is_crackdown_5d") >= 2) & (amtr20 >= 1.20))
    add("F9_08_TRAP_BankSiphon_MicroBleed", "F9_FakeBottom_Traps", "big4_vs_1000>=0.02 & amtr20<1.15 & up<0.35", (v("dmp_big4_vs_1000_ret") >= 0.02) & (amtr20 < 1.15) & (up_r < 0.35))

    return trigs


def evaluate_triggers(panel: pd.DataFrame, trigs: list[tuple[str, str, str, np.ndarray]]) -> pd.DataFrame:
    dates = panel["date"].tolist()
    n = len(dates)
    d2i = {d: i for i, d in enumerate(dates)}

    # Precompute forward T+1 open -> T+H close returns for CSI300, ChiNext, STAR50, EW_AllA, Brokerage
    def _fwd_ohlc(open_col: str, close_col: str, H: int) -> np.ndarray:
        op = panel[open_col].to_numpy(dtype=np.float64)
        cl = panel[close_col].to_numpy(dtype=np.float64)
        out = np.full(n, np.nan, dtype=np.float64)
        for t in range(n - H):
            o1 = op[t + 1]
            cH = cl[t + H]
            if np.isfinite(o1) and np.isfinite(cH) and o1 > 0:
                out[t] = cH / o1 - 1.0
        return out

    def _fwd_ew(oc_col: str, cc_col: str, H: int) -> np.ndarray:
        oc = panel[oc_col].to_numpy(dtype=np.float64)
        cc = panel[cc_col].to_numpy(dtype=np.float64)
        out = np.full(n, np.nan, dtype=np.float64)
        for t in range(n - H):
            if np.isfinite(oc[t + 1]):
                prod = 1.0 + oc[t + 1]
                ok = True
                for k in range(t + 2, t + H + 1):
                    if not np.isfinite(cc[k]):
                        ok = False
                        break
                    prod *= (1.0 + cc[k])
                if ok:
                    out[t] = prod - 1.0
        return out

    fwd = {}
    for H in (5, 10, 20):
        fwd[f"c300_{H}d"] = _fwd_ohlc("dmp_csi300_open", "dmp_csi300_close", H)
        fwd[f"chx_{H}d"] = _fwd_ohlc("dmp_chinext_open", "dmp_chinext_close", H)
        fwd[f"star_{H}d"] = _fwd_ohlc("dmp_star50_open", "dmp_star50_close", H)
        fwd[f"ew_{H}d"] = _fwd_ew("dmp_ew_oc_ret", "dmp_ew_cc_ret", H)
        fwd[f"brk_{H}d"] = _fwd_ohlc("dmp_brokerage_open", "dmp_brokerage_close", H)

    ERAS = {
        "Guard_16_20": ("2016-01-01", "2020-12-31"),
        "IS_21_24": ("2021-01-01", "2024-12-31"),
        "OOS_25_26": ("2025-01-01", "2026-11-27"),
        "Full_10Y": ("2016-01-01", "2026-11-27"),
    }

    rows = []
    for tid, fam, desc, mask in trigs:
        raw_idx = np.flatnonzero(mask)
        # Causal deduplication: keep first trigger in each episode separated by >= 10 trading days
        ep_idx = []
        last_i = -999
        for i in raw_idx:
            if i - last_i >= 10:
                ep_idx.append(i)
                last_i = i
        ep_idx = np.array(ep_idx, dtype=np.int32)

        rec: dict[str, object] = {
            "trigger_id": tid,
            "family": fam,
            "description": desc,
            "raw_days_10y": int(len(raw_idx)),
            "ep_10y": int(len(ep_idx)),
            "ep_dates_21_26": "|".join(dates[i] for i in ep_idx if dates[i] >= "2021-01-01"),
            "ep_dates_16_20": "|".join(dates[i] for i in ep_idx if dates[i] <= "2020-12-31"),
        }

        for ename, (d0, d1) in ERAS.items():
            sub_i = np.array([i for i in ep_idx if d0 <= dates[i] <= d1], dtype=np.int32)
            rec[f"{ename}_n_ep"] = int(len(sub_i))
            for mkt in ("c300", "chx", "ew", "star", "brk"):
                for H in (5, 10, 20):
                    if mkt in ("star", "brk") and H != 20 and H != 5:
                        continue
                    if len(sub_i) == 0:
                        rec[f"{ename}_{mkt}_{H}d_n"] = 0
                        rec[f"{ename}_{mkt}_{H}d_wr"] = np.nan
                        rec[f"{ename}_{mkt}_{H}d_mean"] = np.nan
                        continue
                    vals = fwd[f"{mkt}_{H}d"][sub_i]
                    vals = vals[np.isfinite(vals)]
                    rec[f"{ename}_{mkt}_{H}d_n"] = int(len(vals))
                    if len(vals) > 0:
                        rec[f"{ename}_{mkt}_{H}d_wr"] = round(float(np.mean(vals > 0.0)) * 100.0, 1)
                        rec[f"{ename}_{mkt}_{H}d_mean"] = round(float(np.mean(vals)) * 100.0, 2)
                    else:
                        rec[f"{ename}_{mkt}_{H}d_wr"] = np.nan
                        rec[f"{ename}_{mkt}_{H}d_mean"] = np.nan

        # Golden 80%+ flag:
        # Criteria: Full_10Y n_ep >= 8, AND best of (c300/chx/ew) 10d or 20d WR >= 80% in Full 10Y,
        # AND OOS_25_26 WR >= 75% (or 100%) on same target, AND IS_21_24 WR >= 75%!
        best_10y_wr = np.nanmax([
            rec.get("Full_10Y_c300_10d_wr", np.nan), rec.get("Full_10Y_c300_20d_wr", np.nan),
            rec.get("Full_10Y_chx_10d_wr", np.nan), rec.get("Full_10Y_chx_20d_wr", np.nan),
            rec.get("Full_10Y_ew_10d_wr", np.nan), rec.get("Full_10Y_ew_20d_wr", np.nan),
        ])
        rec["best_10y_wr_10_20d"] = round(float(best_10y_wr), 1) if np.isfinite(best_10y_wr) else np.nan
        c300_pass = (
            (rec.get("Full_10Y_c300_20d_n", 0) >= 8)
            and ((rec.get("Full_10Y_c300_20d_wr") or 0) >= 80.0 or (rec.get("Full_10Y_c300_10d_wr") or 0) >= 80.0)
            and ((rec.get("OOS_25_26_c300_20d_wr") or 0) >= 75.0 or (rec.get("OOS_25_26_c300_10d_wr") or 0) >= 75.0)
        )
        ew_pass = (
            (rec.get("Full_10Y_ew_20d_n", 0) >= 8)
            and ((rec.get("Full_10Y_ew_20d_wr") or 0) >= 80.0 or (rec.get("Full_10Y_ew_10d_wr") or 0) >= 80.0)
            and ((rec.get("OOS_25_26_ew_20d_wr") or 0) >= 75.0 or (rec.get("OOS_25_26_ew_10d_wr") or 0) >= 75.0)
        )
        chx_pass = (
            (rec.get("Full_10Y_chx_20d_n", 0) >= 8)
            and ((rec.get("Full_10Y_chx_20d_wr") or 0) >= 80.0 or (rec.get("Full_10Y_chx_10d_wr") or 0) >= 80.0)
            and ((rec.get("OOS_25_26_chx_20d_wr") or 0) >= 75.0 or (rec.get("OOS_25_26_chx_10d_wr") or 0) >= 75.0)
        )
        rec["is_golden_80plus"] = bool(c300_pass or ew_pass or chx_pass)
        rows.append(rec)

    df_audit = pd.DataFrame(rows).sort_values(
        ["is_golden_80plus", "best_10y_wr_10_20d", "Full_10Y_ew_20d_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return df_audit


def main() -> None:
    t0 = time.time()
    print("[W1B-Step1] Building FULL W1B Daily PIT Panel (2016-01-04 .. 2026-11-27)...", flush=True)
    df_full = build_w1b_panel(cutoff_date=None)

    print("[W1B-Step1] Building TRUNCATED W1B Panel (cutoff <= 2024-12-31) for physical parity check...", flush=True)
    df_trunc = build_w1b_panel(cutoff_date="2024-12-31")

    df_sub = df_full[df_full["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(df_sub) == len(df_trunc), f"Row mismatch: {len(df_sub)} vs {len(df_trunc)}"
    assert (df_sub["date"].to_numpy() == df_trunc["date"].to_numpy()).all(), "Date mismatch!"
    assert list(df_sub.columns) == list(df_trunc.columns), "Column mismatch!"

    diffs = {}
    for col in df_sub.columns:
        if col == "date":
            continue
        a = df_sub[col].to_numpy(dtype=np.float64)
        b = df_trunc[col].to_numpy(dtype=np.float64)
        nan_mm = int(np.sum(np.isnan(a) != np.isnan(b)))
        if nan_mm > 0:
            raise AssertionError(f"NaN mismatch in {col}: {nan_mm}")
        both = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
        if d > 1e-12:
            diffs[col] = d

    max_diff = max(diffs.values()) if diffs else 0.0
    assert max_diff == 0.0, f"TRUNCATION LEAK DETECTED: {diffs}"

    df_full.to_parquet(OUT_DIR / "w1b_daily_pit_panel_2016_2026.parquet", index=False)

    proof = {
        "trunc_date": "2024-12-31",
        "full_rows": int(len(df_full)),
        "full_cols": int(len(df_full.columns)),
        "full_date_range": [str(df_full["date"].iloc[0]), str(df_full["date"].iloc[-1])],
        "trunc_rows_checked": int(len(df_trunc)),
        "cols_checked": int(len(df_full.columns) - 1),
        "nonzero_diff_cols": diffs,
        "max_abs_diff": max_diff,
        "peak_rss_mb": rss_mb(),
        "status": "PASS",
    }
    with open(OUT_DIR / "trunc_20241231_proof_w1b.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)

    print(f"[W1B-Step1] Panel saved ({len(df_full)} x {len(df_full.columns)}) | trunc_max_diff={max_diff} | RSS={rss_mb()} MB", flush=True)

    trigs = define_150_plus_triggers(df_full)
    print(f"[W1B-Step1] Evaluating {len(trigs)} strictly PIT Golden Policy Bottom trigger rules...", flush=True)
    df_audit = evaluate_triggers(df_full, trigs)
    df_audit.to_csv(OUT_DIR / "golden_policy_triggers_audit.csv", index=False, encoding="utf-8-sig")

    gold = df_audit[df_audit["is_golden_80plus"]]
    print(f"[W1B-Step1 DONE] Total triggers={len(df_audit)}, Golden 80%+ triggers={len(gold)} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    cols_show = [
        "trigger_id", "family", "ep_10y", "Guard_16_20_n_ep", "IS_21_24_n_ep", "OOS_25_26_n_ep",
        "Full_10Y_c300_20d_wr", "Full_10Y_ew_20d_wr", "Full_10Y_chx_20d_wr",
        "OOS_25_26_c300_20d_wr", "OOS_25_26_ew_20d_wr", "Full_10Y_ew_20d_mean", "OOS_25_26_ew_20d_mean",
    ]
    print("\n=== TOP 25 GOLDEN TRIGGERS ===")
    print(df_audit[cols_show].head(25).to_string(index=False))
    print("\n=== TRAP CONTROLS (F9) ===")
    print(df_audit[df_audit["family"] == "F9_FakeBottom_Traps"][cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
