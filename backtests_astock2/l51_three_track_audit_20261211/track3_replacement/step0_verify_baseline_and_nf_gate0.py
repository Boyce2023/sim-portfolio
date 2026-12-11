#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_verify_baseline_and_nf_gate0.py — Exact L5.1 parity, L4.8 reconstruction, NF01..NF13 Gate 0 & collinearity."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
L47_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_three_track_audit_20261211/track3_replacement"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq", "fwd_")


def compute_avm_pair(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Causal avm20 & prev_avm20 matching eval_all42 & step0 parity check."""
    n = len(df)
    key_d = df["date"].astype(str).to_numpy()
    key_c = df["code6"].astype(str).to_numpy()
    ord_i = np.lexsort((key_d, key_c))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(n)
    cs = key_c[ord_i]
    avm = df["amt_vs_ma20"].fillna(0.0).to_numpy(np.float64)
    ok_p = np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1]))
    prev_avm = np.where(ok_p, np.roll(avm[ord_i], 1), np.nan)[inv_i]
    return avm, prev_avm


def build_nf13_pit_features(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Strictly PIT (<= cutoff) builder for today's 13 candidate factors NF01..NF13 on df."""
    dates_s = df["date"].astype(str).str[:10]
    c6_s = df["code6"].astype(str).str.zfill(6)
    key_df = pd.DataFrame({"date": dates_s, "code6": c6_s})

    # 1. Cross-sectional ranks & early-seal gene from stock_flow_chip_pit (<= cutoff, non-ST non-BJ)
    sf = pd.read_parquet(
        FS_DIR / "stock_flow_chip_pit.parquet",
        columns=[
            "date", "code6", "mkt", "is_st", "amt_yi", "is_zt", "first_seal_hhmm",
            "lhb_listed", "lhb_inst_net_yi", "lhb_lasa_buy_pct", "margin_elig",
            "fund_cnt_strict_pit", "top50_pm_cnt",
        ],
        filters=[("date", "<=", cutoff)],
    )
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf[(sf["mkt"].isin(["SH10", "SZ10", "20cm"])) & (~sf["is_st"].fillna(True))].copy()
    sf = sf[~sf["code6"].str.startswith(("83", "87", "43", "92"))].copy()
    sf["fc_strict_pct_rk"] = sf.groupby("date")["fund_cnt_strict_pit"].rank(pct=True).astype(np.float32)
    sf["amt_pct_rk"] = sf.groupby("date")["amt_yi"].rank(pct=True).astype(np.float32)

    # Trailing 20 trading-day early seal count per stock (is_zt==1 & first_seal_hhmm <= 1030)
    sf = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    es_flag = (
        (sf["is_zt"].fillna(0).to_numpy(np.int8) == 1)
        & (pd.to_numeric(sf["first_seal_hhmm"], errors="coerce").fillna(9999).to_numpy(np.float64) <= 1030.0)
    ).astype(np.float32)
    sf["_es_day"] = es_flag
    sf["early_seal_20d_cnt"] = (
        sf.groupby("code6", sort=False)["_es_day"]
        .rolling(20, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .to_numpy(np.float32)
    )
    sf_u = sf.drop_duplicates(["date", "code6"])[
        [
            "date", "code6", "fc_strict_pct_rk", "amt_pct_rk", "fund_cnt_strict_pit",
            "top50_pm_cnt", "margin_elig", "lhb_listed", "lhb_inst_net_yi",
            "lhb_lasa_buy_pct", "early_seal_20d_cnt",
        ]
    ]
    m_sf = key_df.merge(sf_u, on=["date", "code6"], how="left", sort=False)
    del sf, sf_u
    gc.collect()

    # 2. Table 2 SW2 Track4 daily cross-sectional pct rank (ZERO fwd_*)
    t2_cols = ["trade_date", "theme_layer", "theme_name", "score_track4_reflex"]
    assert not any("fwd_" in c for c in t2_cols)
    mr = pd.read_parquet(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=t2_cols,
        filters=[("trade_date", "<=", cutoff)],
    )
    mr = mr[mr["theme_layer"] == "SW2"].copy()
    mr["date"] = mr["trade_date"].astype(str).str[:10]
    mr["sw2"] = mr["theme_name"].astype(str)
    mr = mr.drop_duplicates(["date", "sw2"])
    mr["sw2_t4_pct_rk"] = mr.groupby("date")["score_track4_reflex"].rank(pct=True).astype(np.float32)
    m_t2 = pd.DataFrame({"date": dates_s, "sw2": df["sw2"].astype(str)}).merge(
        mr[["date", "sw2", "sw2_t4_pct_rk"]], on=["date", "sw2"], how="left", sort=False
    )
    del mr

    # 3. Market breadth on EXACT same signal date S (ZERO double-lag!)
    mb = pd.read_parquet(FS_DIR / "mkt_breadth_daily_pit.parquet", columns=["date", "adv_pct"])
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    mb = mb[mb["date"] <= cutoff].drop_duplicates("date")
    adv_pct = dates_s.map(mb.set_index("date")["adv_pct"]).to_numpy(np.float64)

    # Assemble NF01..NF13 cleanly
    avm, prev_avm = compute_avm_pair(df)
    dm20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    rt = df["real_turn"].fillna(0.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].fillna(0.0).to_numpy(np.float64)
    inst1d = df["lhb_inst_1d"].fillna(0.0).to_numpy(np.float64)
    inst10d = df["lhb_inst_10d"].fillna(0.0).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].fillna(0.0).to_numpy(np.float64)
    es20 = m_sf["early_seal_20d_cnt"].fillna(0.0).to_numpy(np.float64)
    fc_rk = m_sf["fc_strict_pct_rk"].fillna(0.5).to_numpy(np.float64)
    amt_rk = m_sf["amt_pct_rk"].fillna(0.5).to_numpy(np.float64)
    pm50 = m_sf["top50_pm_cnt"].fillna(0.0).to_numpy(np.float64)
    mrg = m_sf["margin_elig"].fillna(0).to_numpy(np.float64)
    t4_rk = m_t2["sw2_t4_pct_rk"].fillna(0.5).to_numpy(np.float64)

    # Also compute dual_t4 daily pct rank
    t2_dual_rk = df.groupby("date")["t2_dual_t4"].rank(pct=True).to_numpy(np.float64)

    out = pd.DataFrame({
        "NF01_FC_STRICT_PCT_RK": fc_rk,
        "NF02_TOP50_PM_CNT": pm50,
        "NF03_MARGIN_ELIG": mrg,
        "NF04_AMT_PCT_RK": amt_rk,
        "NF05_T2_TRACK4_PCT_RK": t4_rk,
        "NF05b_DUAL_T4_PCT_RK": t2_dual_rk,
        "NF06_NEAR_MA20_BAND": ((dm20 >= -0.03) & (dm20 <= 0.08)).astype(np.float64),
        "NF06c_MA20_PROX": np.clip(1.0 - np.abs(dm20 - 0.025) / 0.15, 0.0, 1.0),
        "NF07_MOD_TURNOVER": ((rt >= 8.0) & (rt <= 22.0)).astype(np.float64),
        "NF07b_RTURN_15_35": ((rt >= 15.0) & (rt <= 35.0)).astype(np.float64),
        "NF08_LOW_LASA": (1.0 - np.clip(lasa / 35.0, 0.0, 1.0)),
        "NF09_INST_LHB_NET": np.clip(inst1d / 0.10, -1.0, 1.0) + 0.5 * np.clip(inst10d / 0.20, -1.0, 1.0),
        "NF10_CONT_VOL_CONFIRM": ((prev_avm >= 1.2) & (avm >= 1.5)).astype(np.float64),
        "NF11_OPEN_GAP_DISCIPLINE": np.where(gap <= 2.0, 1.0, np.where(gap <= 3.0, 0.5, 0.0)),
        "NF12_EARLY_SEAL_GENE_20D": np.clip(es20, 0.0, 5.0),
        "NF13_LOW_BREADTH_INVERSE": np.clip((40.0 - adv_pct) / 20.0, 0.0, 1.0),
        "_adv_pct": adv_pct,
        "_avm": avm,
        "_prev_avm": prev_avm,
        "_es20_raw": es20,
        "_fc_strict_raw": m_sf["fund_cnt_strict_pit"].fillna(0.0).to_numpy(np.float64),
        "_lhb_listed": m_sf["lhb_listed"].fillna(0).to_numpy(np.float64),
    })
    return out


def attach_f5a_l48_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Attach exact L4.7 sc0 and L4.8 attention inputs from cand_attention_f5a.parquet."""
    f5a_cols = [
        "date", "code6", "sc0", "branch", "tier", "hold_days",
        "zsxq_win", "gap_any", "cnt30_any", "lhb_cnt60", "lhb_inst_cnt60",
        "zt_cnt_60d", "brok_gap", "brok_cnt90", "brok_n_orgs_90d", "fc_full", "pm_nh",
    ]
    f5a = pd.read_parquet(L47_DIR / "cand_attention_f5a.parquet", columns=f5a_cols)
    f5a["date_s"] = f5a["date"].astype(str).str[:10]
    f5a["c6_s"] = f5a["code6"].astype(str).str.zfill(6)
    f5a = f5a.drop(columns=["date", "code6"]).rename(columns={
        "branch": "br0_f5a", "tier": "tr0_f5a", "hold_days": "hd0_f5a",
        "fc_full": "fc_full_f5a", "pm_nh": "pm_nh_f5a",
    })
    k = pd.DataFrame({"date_s": df["date"].astype(str).str[:10], "c6_s": df["code6"].astype(str).str.zfill(6)})
    return k.merge(f5a, on=["date_s", "c6_s"], how="left", sort=False).drop(columns=["date_s", "c6_s"])


def build_and_cache_step0(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load master panel, build/verify NF01..NF13 + L4.7/L4.8 inputs, verify 2025-12-31 truncation zero-drift."""
    cache_pq = CACHE_DIR / "track3_panel_nf13.parquet"
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    fin_forbid = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")
    assert not any(c.startswith(fin_forbid) for c in df.columns)
    if cache_pq.exists() and not force:
        feat = pd.read_parquet(cache_pq)
        if len(feat) == len(df):
            return df, feat
    nf_full = build_nf13_pit_features(df, "2026-12-02")
    assert not any(c.startswith(FORBIDDEN_COLS) for c in nf_full.columns)
    # Strict PIT truncation check: building NF13 strictly with <= 2025-12-31 data must match full on <= 2025-12-31
    m_dev = df["date"].astype(str).to_numpy() <= "2025-12-31"
    nf_dev = build_nf13_pit_features(df.loc[m_dev].reset_index(drop=True), "2025-12-31")
    for col in [c for c in nf_full.columns if c.startswith("NF")]:
        a = nf_full.loc[m_dev, col].to_numpy(np.float64)
        b = nf_dev[col].to_numpy(np.float64)
        drift = float(np.nanmax(np.abs(np.nan_to_num(a, -999.0) - np.nan_to_num(b, -999.0))))
        assert drift < 1e-6, f"PIT drift on {col}: {drift}"
    f5a_m = attach_f5a_l48_inputs(df)
    feat = pd.concat([nf_full.reset_index(drop=True), f5a_m.reset_index(drop=True)], axis=1)
    feat.to_parquet(cache_pq, index=False)
    return df, feat
