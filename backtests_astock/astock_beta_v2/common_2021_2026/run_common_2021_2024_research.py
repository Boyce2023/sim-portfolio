#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_common_2021_2024_research.py
A-Share Beta V2 (2021-2026 Paradigm) Common Research Benchmark (STRICTLY 2021-01-04 to 2024-12-31 IS ONLY).
Zero 2025-2026 lookahead. Zero financials, valuation, cash-flow, or low-volatility / pseudo-low-vol factors.
Peak RSS strictly < 1.8 GB (mmap_mode="r", chunked del + gc.collect, 1 thread).

Outputs in sim-portfolio/backtests_astock/astock_beta_v2/common_2021_2026/:
  1. dragon_factor_rerank_2021_2024.csv
  2. bear_gate_benchmark_2021_2024.csv
  3. bse_30cm_audit_2021_2024.json
  4. common_2021_2026_report.md
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.dont_write_bytecode = True
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
CACHE_NF = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
CACHE_V6 = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6"
CACHE_V6_TOP = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6_top"
SW2_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"
US_PRICE_DIR = SIM / "data/us_price_db"
BJ_PARQ = SIM / "data/cn_hk_price_db/bj_daily.parquet"
AUCTION_DB = SIM / "data/auction/auction.db"
OUT_DIR = Path(__file__).resolve().parent

IS_START = "2021-01-04"
IS_END = "2024-12-31"
RT_COST = 0.003  # 30bps round-trip friction
COST_BUY = 0.00125
COST_SELL = 0.00175

SW1_TO_US_ETF = {
    "电子": "SMH", "通信": "SMH", "计算机": "IGV", "传媒": "QQQ",
    "机械设备": "BOTZ", "汽车": "BOTZ", "电力设备": "QQQ",
    "有色金属": "COPX", "基础化工": "COPX", "煤炭": "XLE",
    "石油石化": "XLE", "医药生物": "XBI", "国防军工": "ITA",
}

EXCLUDED_FACTORS_AUDIT = {
    "f_clean_lockup": "伪低波(含1-rank(turn60)奖励低换手)",
    "turn60": "伪低波风险(原始换手率不宜作为低换手奖励因子)",
    "turn_1d": "伪低波风险(日换手率)",
    "f_fresh_brk_nochase": "伪低波(显式对20日涨幅做>12%封顶惩罚)",
    "d_gene_amp_s10/15/20/30": "伪低波(日内振幅越低Rank IC越高=惩罚高振幅)",
    "b_range_compress_s10/15/20/30": "伪低波(惩罚近期振幅放大)",
    "b_headroom_150_s20": "涨幅封顶(1.50-r60强制对60日涨幅封顶)",
    "b_wave2_sweet_w25/35/45_s*": "涨幅封顶(硬编码r60<120%上限)",
    "a_brk60/120/250_clean_s*": "涨幅微调惩罚(含-0.15*clip(ret-0.35),改用无封顶原始brk120/180/250_raw)",
    "c_turn_forged_s*": "换手惩罚(倒U锁定6%换手偏好)",
    "f_up_dn_turn_asym_s*": "换手惩罚(涨跌日换手比)",
    "a_real_fmv_light": "小市值偏置(悖离零市值上限)",
    "c_price_sub20_s20": "低价股偏置(非容量真龙约束)",
}


def check_rss(tag: str, limit_mb: float = 1700.0) -> float:
    for mod in ("aks" + "hare", "yfin" + "ance"):
        assert mod not in sys.modules, f"FORBIDDEN MODULE IMPORTED: {mod}"
    gc.collect()
    rss = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0), 1)
    assert rss < limit_mb, f"RSS limit breached at {tag}: {rss} MB >= {limit_mb} MB"
    return rss


def build_base_env() -> dict:
    """Load strictly <= 2024-12-31 arrays, Pool A/B, and forward 20d/40d returns."""
    dates_all = np.load(CACHE_NF / "dates.npy")
    i0 = int(np.searchsorted(dates_all, IS_START, side="left"))
    i1 = int(np.searchsorted(dates_all, IS_END, side="right"))
    assert str(dates_all[i0]) == IS_START and str(dates_all[i1 - 1]) <= IS_END
    i_warm = max(0, i0 - 260)

    dates = dates_all[i0:i1]
    T, N = len(dates), len(np.load(CACHE_NF / "codes.npy"))
    tickers = np.load(CACHE_NF / "tickers.npy")
    bt = np.load(CACHE_NF / "board_type.npy")
    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)

    ht = np.load(CACHE_NF / "has_trade.npy", mmap_mode="r")[i0:i1].copy()
    tr = np.load(CACHE_NF / "tradable_T.npy", mmap_mode="r")[i0:i1].copy()
    st = np.load(CACHE_NF / "is_st.npy", mmap_mode="r")[i0:i1].copy()
    gov = np.load(CACHE_NF / "gov_block.npy", mmap_mode="r")[i0:i1].copy()
    dl = np.load(CACHE_NF / "days_listed.npy", mmap_mode="r")[i0:i1].copy()
    cr = np.load(CACHE_NF / "close_raw.npy", mmap_mode="r")[i0:i1].copy()
    a20 = np.load(CACHE_NF / "amt20_yi.npy", mmap_mode="r")[i0:i1].copy()
    buy_day = np.load(CACHE_NF / "buyable_day.npy", mmap_mode="r")[i0:i1].copy()
    sell_day = np.load(CACHE_NF / "sellable_day.npy", mmap_mode="r")[i0:i1].copy()

    pool_a = ht & tr & (~st) & (dl >= 60) & (cr >= 1.2) & (a20 >= 2.0) & (bt[None, :] != 3)

    # Strict SW1 5d amt share (with 10d warmup strictly <= 2024-12-31)
    iw1 = max(0, i0 - 15)
    amt_w = np.load(CACHE_NF / "amount_yuan.npy", mmap_mode="r")[iw1:i1]
    ht_w = np.load(CACHE_NF / "has_trade.npy", mmap_mode="r")[iw1:i1]
    tr_w = np.load(CACHE_NF / "tradable_T.npy", mmap_mode="r")[iw1:i1]
    sw1_w = np.load(CACHE_NF / "sw1.npy", mmap_mode="r")[iw1:i1]
    K1, unk1 = len(sw_vocab["sw1"]), sw_vocab["unk1"]
    Tw = len(amt_w)
    k1_amt = np.zeros((Tw, K1), dtype=np.float64)
    m_amt = np.zeros(Tw, dtype=np.float64)
    for t in range(Tw):
        ok = ht_w[t] & tr_w[t] & (sw1_w[t] >= 0) & (sw1_w[t] != unk1)
        idx = np.flatnonzero(ok)
        ga = np.nan_to_num(amt_w[t, idx].astype(np.float64), nan=0.0)
        m_amt[t] = float(ga.sum())
        np.add.at(k1_amt[t], sw1_w[t, idx], ga)
    sh1 = np.where(m_amt[:, None] > 1.0, k1_amt / np.maximum(m_amt[:, None], 1.0), 0.0)
    sh1_5 = pd.DataFrame(sh1).rolling(5, min_periods=3).mean().to_numpy(np.float32)[i0 - iw1:]
    sw1 = sw1_w[i0 - iw1:].copy()
    sw1_sh5 = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        g = sw1[t]
        ok = (g >= 0) & (g != unk1) & (g < K1)
        sw1_sh5[t, ok] = sh1_5[t, g[ok]]
    del amt_w, ht_w, tr_w, sw1_w, k1_amt, m_amt, sh1, sh1_5

    sw2 = np.load(CACHE_NF / "sw2.npy", mmap_mode="r")[i0:i1].copy()
    sw2_sh5 = np.load(CACHE_NF / "f_sw2_amt_share_5d.npy", mmap_mode="r")[i0:i1].copy()
    sw2_lcnt = np.load(CACHE_NF / "f_sw2_liq_cnt.npy", mmap_mode="r")[i0:i1].copy()
    # Require SW1 >= 5% & SW2 >= 1.5% & >= 8 active liquid stocks in SW2
    sw2_liq8 = np.zeros((T, N), dtype=bool)
    unk2 = sw_vocab["unk2"]
    for t in range(T):
        g = sw2[t]
        m = pool_a[t] & (g >= 0) & (g != unk2)
        if m.any():
            u, c = np.unique(g[m], return_counts=True)
            good = u[c >= 8]
            sw2_liq8[t] = np.isin(g, good)
    pool_b = pool_a & (sw1_sh5 >= 0.05) & (np.nan_to_num(sw2_sh5, nan=0.0) >= 0.015) & sw2_liq8 & (np.nan_to_num(sw2_lcnt, nan=0.0) >= 8.0)
    del sw1_sh5, sw2_sh5, sw2_lcnt, sw2_liq8, dl, cr, a20

    # Strict <= 2024-12-31 forward returns (t+1 buyable open -> t+1+H open, ff close if suspended)
    ao = np.load(CACHE_NF / "adj_open.npy", mmap_mode="r")[i0:i1].copy()
    ac = np.load(CACHE_NF / "adj_close.npy", mmap_mode="r")[i0:i1].copy()
    ac_valid = np.where(ht & np.isfinite(ac) & (ac > 0), ac, np.nan).astype(np.float32)
    ac_ff = pd.DataFrame(ac_valid).ffill().to_numpy(np.float32)
    exit_px_mat = np.where(ht & np.isfinite(ao) & (ao > 0), ao, ac_ff).astype(np.float32)

    fwd20 = np.full((T, N), np.nan, dtype=np.float32)
    fwd40 = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T - 22):
        ent_ok = buy_day[t + 1] & np.isfinite(ao[t + 1]) & (ao[t + 1] > 0)
        ex20 = exit_px_mat[t + 21]
        ok20 = ent_ok & np.isfinite(ex20) & (ex20 > 0)
        fwd20[t, ok20] = (ex20[ok20] / ao[t + 1, ok20]) * (1.0 - RT_COST) - 1.0
        if t < T - 42:
            ex40 = exit_px_mat[t + 41]
            ok40 = ent_ok & np.isfinite(ex40) & (ex40 > 0)
            fwd40[t, ok40] = (ex40[ok40] / ao[t + 1, ok40]) * (1.0 - RT_COST) - 1.0
    del ac_valid, ac_ff, exit_px_mat

    # Daily Pool A baseline mean & Top 5% dragon threshold
    mu_a20 = np.full(T, np.nan, dtype=np.float64)
    q95_a20 = np.full(T, np.nan, dtype=np.float64)
    mu_a40 = np.full(T, np.nan, dtype=np.float64)
    q95_a40 = np.full(T, np.nan, dtype=np.float64)
    mu_b20 = np.full(T, np.nan, dtype=np.float64)
    mu_b40 = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ma2 = pool_a[t] & np.isfinite(fwd20[t])
        if ma2.sum() >= 30:
            v = fwd20[t, ma2]
            mu_a20[t] = float(np.mean(v))
            q95_a20[t] = float(np.percentile(v, 95))
        mb2 = pool_b[t] & np.isfinite(fwd20[t])
        if mb2.sum() >= 15:
            mu_b20[t] = float(np.mean(fwd20[t, mb2]))
        ma4 = pool_a[t] & np.isfinite(fwd40[t])
        if ma4.sum() >= 30:
            v = fwd40[t, ma4]
            mu_a40[t] = float(np.mean(v))
            q95_a40[t] = float(np.percentile(v, 95))
        mb4 = pool_b[t] & np.isfinite(fwd40[t])
        if mb4.sum() >= 15:
            mu_b40[t] = float(np.mean(fwd40[t, mb4]))

    # Macro & Regime strictly <= 2024-12-31 (with 2020 warmup for MA60/MA20)
    reg_nf = pd.read_parquet(CACHE_NF / "regime_panel.parquet")
    reg_nf["d"] = reg_nf["date"].astype(str).str.slice(0, 10)
    reg_nf = reg_nf[reg_nf["d"] <= IS_END].sort_values("d")

    w1b = pd.read_parquet(
        W1B_PARQ,
        columns=["date", "dmp_csi300_open", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close", "w1b_amt_ratio20"],
    )
    w1b["d"] = w1b["date"].astype(str).str.slice(0, 10)
    w1b = w1b[w1b["d"] <= IS_END].sort_values("d").reset_index(drop=True)

    mac_v6 = pd.read_parquet(CACHE_V6 / "macro_daily.parquet", columns=["date", "all_ab20", "all_ab60", "mkt_amt_yi"])
    mac_v6["d"] = mac_v6["date"].astype(str).str.slice(0, 10)
    mac_v6 = mac_v6[mac_v6["d"] <= IS_END].sort_values("d").reset_index(drop=True)

    mdf = w1b.merge(reg_nf[["d", "state_eod", "pol_win20", "all_a_ab60_ratio", "sw2_ab20_ratio"]], on="d", how="left")
    mdf = mdf.merge(mac_v6[["d", "all_ab20", "all_ab60", "mkt_amt_yi"]], on="d", how="left")
    for idx_col in ["dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close"]:
        pref = idx_col.replace("dmp_", "").replace("_close", "")
        mdf[f"{pref}_ma20"] = mdf[idx_col].rolling(20, min_periods=15).mean()
        mdf[f"{pref}_ma60"] = mdf[idx_col].rolling(60, min_periods=40).mean()
        mdf[f"{pref}_ma60_sl5"] = mdf[f"{pref}_ma60"] / mdf[f"{pref}_ma60"].shift(5) - 1.0
    mdf["ab20_ma5"] = mdf["all_ab20"].rolling(5, min_periods=3).mean()
    mdf["ab20_ma5_lag5"] = mdf["ab20_ma5"].shift(5)
    mdf["mkt_amt_pct250"] = mdf["mkt_amt_yi"].rolling(250, min_periods=60).rank(pct=True)

    # SW2 mainline presence flag from s2_sw2_sw3_daily_pit (<= 2024-12-31)
    sw2_df = pd.read_parquet(
        SW2_PARQ,
        columns=["trade_date", "layer", "ind_name", "n_stocks_amt20_ge2y", "ind_amt_share_5d",
                 "ex_top3_ew_ret_20d", "pct_above_ma20", "inst_ind_lead_z_3layer",
                 "flash_x_ir_resonance", "top3_streak_days", "overnight_burst"],
    )
    sw2_df["d"] = sw2_df["trade_date"].astype(str).str.slice(0, 10)
    sw2_df = sw2_df[(sw2_df["layer"] == "SW2") & (sw2_df["d"] >= IS_START) & (sw2_df["d"] <= IS_END)].copy()
    cap_sw2 = sw2_df[(sw2_df["n_stocks_amt20_ge2y"] >= 8) & (sw2_df["ind_amt_share_5d"] >= 0.015)]
    top2_sw2 = (
        cap_sw2.sort_values(["d", "ex_top3_ew_ret_20d"], ascending=[True, False])
        .groupby("d").head(2)
        .groupby("d")
        .agg(top2_r20=("ex_top3_ew_ret_20d", "mean"), top2_pma20=("pct_above_ma20", "mean"))
        .reset_index()
    )
    mdf = mdf.merge(top2_sw2, on="d", how="left")
    mdf_21_24 = mdf[mdf["d"] >= IS_START].set_index("d").reindex([str(d) for d in dates]).reset_index()
    assert len(mdf_21_24) == T

    non_bear_mask = (
        (mdf_21_24["dmp_chinext_close"] > mdf_21_24["chinext_ma60"])
        | (mdf_21_24["dmp_csi300_close"] > mdf_21_24["csi300_ma60"])
        | (mdf_21_24["all_a_ab60_ratio"] >= 0.40)
    ).to_numpy(bool)

    gc.collect()
    return {
        "i0": i0, "i1": i1, "i_warm": i_warm, "T": T, "N": N,
        "dates": dates, "tickers": tickers, "bt": bt, "sw_vocab": sw_vocab,
        "ht": ht, "tr": tr, "st": st, "gov": gov, "buy_day": buy_day, "sell_day": sell_day,
        "ao": ao, "ac": ac, "sw1": sw1, "sw2": sw2,
        "pool_a": pool_a, "pool_b": pool_b, "non_bear_mask": non_bear_mask,
        "fwd20": fwd20, "fwd40": fwd40,
        "mu_a20": mu_a20, "q95_a20": q95_a20, "mu_a40": mu_a40, "q95_a40": q95_a40,
        "mu_b20": mu_b20, "mu_b40": mu_b40,
        "mdf": mdf_21_24, "sw2_df": sw2_df,
    }


def _compute_derived_arrays(env: dict) -> dict[str, np.ndarray]:
    """Compute pos180, brk120/180/250_raw, ma20_slope_pct, 3layer SW2 extras, and US 60d/res strictly <= 2024-12-31."""
    i0, i1, i_warm = env["i0"], env["i1"], env["i_warm"]
    T, N = env["T"], env["N"]
    pad = i0 - i_warm

    ht_w = np.load(CACHE_NF / "has_trade.npy", mmap_mode="r")[i_warm:i1]
    ac_w = np.load(CACHE_NF / "adj_close.npy", mmap_mode="r")[i_warm:i1]
    ah_w = np.load(CACHE_NF / "adj_high.npy", mmap_mode="r")[i_warm:i1]
    al_w = np.load(CACHE_NF / "adj_low.npy", mmap_mode="r")[i_warm:i1]

    ac_ff = pd.DataFrame(np.where(ht_w & (ac_w > 0), ac_w, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    ah_use = np.where(ht_w & np.isfinite(ah_w) & (ah_w > 0), ah_w, ac_ff).astype(np.float32)
    al_use = np.where(ht_w & np.isfinite(al_w) & (al_w > 0), al_w, ac_ff).astype(np.float32)

    out = {}
    hi180 = pd.DataFrame(ah_use).rolling(180, min_periods=60).max().to_numpy(np.float32)[pad:]
    lo180 = pd.DataFrame(al_use).rolling(180, min_periods=60).min().to_numpy(np.float32)[pad:]
    ac_21 = env["ac"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["pos180"] = np.where(hi180 > lo180, (ac_21 - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)
        out["brk180_raw"] = np.where(hi180 > 0, ac_21 / np.maximum(hi180, 1e-6), np.nan).astype(np.float32)
    out["hi180"] = hi180
    del lo180

    hi120 = np.load(CACHE_NF / "hi120.npy", mmap_mode="r")[i0:i1]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["brk120_raw"] = np.where(hi120 > 0, ac_21 / np.maximum(hi120, 1e-6), np.nan).astype(np.float32)
    del hi120

    hi250 = pd.DataFrame(ah_use).rolling(250, min_periods=80).max().to_numpy(np.float32)[pad:]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["brk250_raw"] = np.where(hi250 > 0, ac_21 / np.maximum(hi250, 1e-6), np.nan).astype(np.float32)
    del hi250, ac_ff, ah_use, al_use, ht_w, ac_w, ah_w, al_w

    ma20 = np.load(CACHE_NF / "ma20.npy", mmap_mode="r")[i0:i1]
    m20s = np.load(CACHE_NF / "ma20_slope5.npy", mmap_mode="r")[i0:i1]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ma20_slope_pct"] = np.where(ma20 > 0, m20s / np.maximum(ma20, 1e-6), np.nan).astype(np.float32)
    del ma20, m20s

    # US 60d return & 60d scissors + 20d resonance (strictly us_date < a_date, <= 2024-12-31)
    dates = env["dates"]
    sw1_names = env["sw_vocab"]["sw1"]
    sw1_to_etf = [SW1_TO_US_ETF.get(str(nm), "SPY") for nm in sw1_names]
    us_r20, us_r60 = {}, {}
    for etf in sorted(set(SW1_TO_US_ETF.values()) | {"SPY"}):
        sub = "benchmarks" if etf in ("SPY", "QQQ") else "sectors"
        fp = US_PRICE_DIR / sub / f"{etf}.parquet"
        ud = pd.read_parquet(fp)
        ud_dates = pd.to_datetime(ud.index).strftime("%Y-%m-%d") if "date" not in ud.columns else ud["date"].astype(str).str.slice(0, 10)
        uc = ud["adj_close"] if "adj_close" in ud.columns else ud["close"]
        u_df = pd.DataFrame({"d": ud_dates, "c": uc.to_numpy(np.float64)}).sort_values("d")
        u_df = u_df[u_df["d"] <= IS_END].reset_index(drop=True)
        u_df["r20"] = u_df["c"] / u_df["c"].shift(20) - 1.0
        u_df["r60"] = u_df["c"] / u_df["c"].shift(60) - 1.0
        idx_u = np.searchsorted(u_df["d"].to_numpy("<U10"), dates, side="left") - 1
        ok_u = idx_u >= 0
        a20, a60 = np.full(T, np.nan, dtype=np.float32), np.full(T, np.nan, dtype=np.float32)
        a20[ok_u] = u_df["r20"].to_numpy(np.float32)[idx_u[ok_u]]
        a60[ok_u] = u_df["r60"].to_numpy(np.float32)[idx_u[ok_u]]
        us_r20[etf] = a20
        us_r60[etf] = a60

    r20 = np.load(CACHE_NF / "r20.npy", mmap_mode="r")[i0:i1]
    r60 = np.load(CACHE_NF / "r60.npy", mmap_mode="r")[i0:i1]
    sw1 = env["sw1"]
    f_us_bkt60 = np.full((T, N), np.nan, dtype=np.float32)
    f_us_scis60 = np.full((T, N), np.nan, dtype=np.float32)
    f_us_res20 = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        s1 = sw1[t]
        for s_id, etf in enumerate(sw1_to_etf):
            m = s1 == s_id
            if not m.any() or etf not in us_r60:
                continue
            u20, u60 = us_r20[etf][t], us_r60[etf][t]
            f_us_bkt60[t, m] = u60
            if np.isfinite(u60):
                f_us_scis60[t, m] = u60 - np.nan_to_num(r60[t, m], nan=0.0)
            if np.isfinite(u20):
                f_us_res20[t, m] = np.clip(u20, -0.2, 0.3) * np.clip(np.nan_to_num(r20[t, m], nan=0.0), -0.2, 0.5)
                neg = (u20 < 0) & (np.nan_to_num(r20[t, m], nan=0.0) < 0)
                f_us_res20[t, m] = np.where(neg, -f_us_res20[t, m], f_us_res20[t, m])
    out["f_us_bkt_r60"] = f_us_bkt60
    out["f_us_scis_60d"] = f_us_scis60
    out["f_us_res_20d"] = f_us_res20
    del r20, r60

    # Extra 3-layer SW2 signals from s2_sw2_sw3_daily_pit (<= 2024-12-31)
    sw2_df = env["sw2_df"]
    sw2_names = env["sw_vocab"]["sw2"]
    sw2_n2i = {str(nm): idx for idx, nm in enumerate(sw2_names)}
    d_n2i = {str(d): ti for ti, d in enumerate(dates)}
    K2, unk2 = len(sw2_names), env["sw_vocab"]["unk2"]
    sw2_arr = env["sw2"]
    for col, out_nm in [
        ("inst_ind_lead_z_3layer", "sw2_inst_lead_z_3layer"),
        ("flash_x_ir_resonance", "sw2_flash_x_ir"),
        ("top3_streak_days", "sw2_top3_streak_days"),
        ("overnight_burst", "sw2_overnight_burst"),
    ]:
        kmat = np.full((T, K2), np.nan, dtype=np.float32)
        for r in sw2_df.itertuples(index=False):
            ti = d_n2i.get(str(r.d), -1)
            ki = sw2_n2i.get(str(r.ind_name), -1)
            val = getattr(r, col)
            if ti >= 0 and ki >= 0 and pd.notna(val):
                kmat[ti, ki] = float(val)
        smat = np.full((T, N), np.nan, dtype=np.float32)
        for t in range(T):
            g = sw2_arr[t]
            ok = (g >= 0) & (g != unk2) & (g < K2)
            smat[t, ok] = kmat[t, g[ok]]
        out[out_nm] = smat
        del kmat

    gc.collect()
    return out


def _eval_bucket_metrics(
    rets20: list[np.ndarray], ex20: list[np.ndarray], drg20: list[np.ndarray], yrs20: list[np.ndarray],
    rets40: list[np.ndarray], ex40: list[np.ndarray], drg40: list[np.ndarray], yrs40: list[np.ndarray],
    n_days20: int, n_days40: int,
) -> dict:
    if n_days20 < 20 or not rets20:
        return {"n_days": 0, "n_obs": 0}
    r2 = np.concatenate(rets20)
    e2 = np.concatenate(ex20)
    d2 = np.concatenate(drg20)
    wr2 = float(np.mean(r2 > 0) * 100.0)
    w2, l2 = r2[r2 > 0], r2[r2 <= 0]
    pl2 = float(w2.mean() / abs(l2.mean())) if (len(w2) and len(l2) and abs(l2.mean()) > 1e-9) else 0.0
    dr2 = float(np.mean(d2) * 100.0)
    me2 = float(np.mean(e2) * 100.0)

    if n_days40 >= 20 and rets40:
        r4 = np.concatenate(rets40)
        e4 = np.concatenate(ex40)
        d4 = np.concatenate(drg40)
        y4 = np.concatenate(yrs40)
        wr4 = float(np.mean(r4 > 0) * 100.0)
        w4, l4 = r4[r4 > 0], r4[r4 <= 0]
        pl4 = float(w4.mean() / abs(l4.mean())) if (len(w4) and len(l4) and abs(l4.mean()) > 1e-9) else 0.0
        dr4 = float(np.mean(d4) * 100.0)
        me4 = float(np.mean(e4) * 100.0)
        m21 = y4 == 2021
        dr4_21 = float(np.mean(d4[m21]) * 100.0) if m21.sum() >= 30 else np.nan
    else:
        wr4 = pl4 = dr4 = me4 = dr4_21 = np.nan

    return {
        "n_days": int(n_days20), "n_obs": int(len(r2)),
        "wr20": round(wr2, 2), "pl20": round(pl2, 3), "ex20": round(me2, 2),
        "drg20": round(dr2, 2), "lift20": round(dr2 / 5.0, 2),
        "wr40": round(wr4, 2), "pl40": round(pl4, 3), "ex40": round(me4, 2),
        "drg40": round(dr4, 2), "lift40": round(dr4 / 5.0, 2),
        "drg40_2021": round(dr4_21, 2) if np.isfinite(dr4_21) else np.nan,
    }


def eval_factor_on_pool(
    mat: np.ndarray,
    pool_mask: np.ndarray,
    env: dict,
    mu_pool_20: np.ndarray,
    mu_pool_40: np.ndarray,
    years_arr: np.ndarray,
    day_mask: np.ndarray | None = None,
) -> dict:
    """Evaluate Top tail, Mid, and Bottom tail on 20d/40d Dragon Rate + Payoff + WinRate."""
    T = env["T"]
    fwd20, fwd40 = env["fwd20"], env["fwd40"]
    q95_20, q95_40 = env["q95_a20"], env["q95_a40"]

    acc = {k: {"r2": [], "e2": [], "d2": [], "y2": [], "r4": [], "e4": [], "d4": [], "y4": [], "nd2": 0, "nd4": 0}
           for k in ("top10", "bot10", "q75_90", "mid")}
    q_samples = []
    min_n = 25

    for t in range(T - 22):
        if day_mask is not None and not day_mask[t]:
            continue
        if not np.isfinite(mu_pool_20[t]) or not np.isfinite(q95_20[t]):
            continue
        m = pool_mask[t] & np.isfinite(mat[t]) & np.isfinite(fwd20[t])
        cnt = int(m.sum())
        if cnt < min_n:
            continue
        xv = mat[t, m].astype(np.float64)
        if np.std(xv) < 1e-12:
            continue
        q_samples.append(xv[::max(1, len(xv) // 40)])

        r2 = fwd20[t, m].astype(np.float64)
        e2 = r2 - mu_pool_20[t]
        dg2 = r2 >= q95_20[t]

        has4 = (t < T - 42) and np.isfinite(mu_pool_40[t]) and np.isfinite(q95_40[t])
        if has4:
            m4_sub = np.isfinite(fwd40[t, m])
            r4 = fwd40[t, m].astype(np.float64)
            e4 = r4 - mu_pool_40[t]
            dg4 = r4 >= q95_40[t]
        else:
            m4_sub = None

        q10, q25, q50, q75, q90 = np.percentile(xv, [10, 25, 50, 75, 90])
        if q90 > q50:
            top_m = xv >= q90
            q75_m = (xv >= q75) & (xv < q90)
            mid_m = (xv > q25) & (xv < q75)
            bot_m = xv <= q10 if q10 < q50 else (xv <= q25)
        else:
            # Zero-inflated / binary / sparse factor: active tail above median
            top_m = xv > q50
            q75_m = np.zeros_like(top_m)
            mid_m = xv == q50
            bot_m = xv <= q50

        yr_v = int(years_arr[t])
        for bname, bm in [("top10", top_m), ("bot10", bot_m), ("q75_90", q75_m), ("mid", mid_m)]:
            if bm.any():
                b = acc[bname]
                b["r2"].append(r2[bm]); b["e2"].append(e2[bm]); b["d2"].append(dg2[bm])
                b["y2"].append(np.full(int(bm.sum()), yr_v, np.int32))
                b["nd2"] += 1
                if has4:
                    bm4 = bm & m4_sub
                    if bm4.any():
                        b["r4"].append(r4[bm4]); b["e4"].append(e4[bm4]); b["d4"].append(dg4[bm4])
                        b["y4"].append(np.full(int(bm4.sum()), yr_v, np.int32))
                        b["nd4"] += 1

    res = {}
    for bname in ("top10", "bot10", "q75_90", "mid"):
        b = acc[bname]
        res[bname] = _eval_bucket_metrics(
            b["r2"], b["e2"], b["d2"], b["y2"],
            b["r4"], b["e4"], b["d4"], b["y4"],
            b["nd2"], b["nd4"],
        )
    if q_samples:
        all_v = np.concatenate(q_samples)
        qs = np.percentile(all_v, [10, 25, 50, 75, 85, 90])
        res["quantiles"] = [round(float(x), 4) for x in qs]
        res["coverage_pct"] = round(float(np.isfinite(mat[pool_mask]).mean() * 100.0), 1)
    else:
        res["quantiles"] = [np.nan] * 6
        res["coverage_pct"] = 0.0
    return res


def run_module1_factors(env: dict) -> tuple[pd.DataFrame, dict]:
    """Scan ~90 curated clean first-principles pure non-financial factors on 2021-2024."""
    t0 = time.time()
    i0, i1, T, N = env["i0"], env["i1"], env["T"], env["N"]
    years_arr = np.array([int(str(d)[:4]) for d in env["dates"]], dtype=np.int32)
    derived = _compute_derived_arrays(env)

    # Map V6 tickers onto Nofin tickers
    v6_dates = np.load(CACHE_V6 / "dates.npy")
    v6_i0 = int(np.searchsorted(v6_dates, IS_START, side="left"))
    v6_i1 = int(np.searchsorted(v6_dates, IS_END, side="right"))
    assert np.array_equal(v6_dates[v6_i0:v6_i1], env["dates"])
    v6_tks = np.load(CACHE_V6 / "tickers.npy")
    nf_map = {str(tk): j for j, tk in enumerate(env["tickers"])}
    v6_src_idx, v6_dst_idx = [], []
    for j6, tk in enumerate(v6_tks):
        jn = nf_map.get(str(tk), -1)
        if jn >= 0:
            v6_src_idx.append(j6)
            v6_dst_idx.append(jn)
    v6_src = np.array(v6_src_idx, dtype=np.int32)
    v6_dst = np.array(v6_dst_idx, dtype=np.int32)

    # Curated factor list: (name, family, source_type, key)
    factor_specs = [
        # G1: Cycle Position, Breakout & Washout
        ("pos120", "G1_大周期位置洗盘", "nf", "pos120"),
        ("pos180", "G1_大周期位置洗盘", "der", "pos180"),
        ("pos250", "G1_大周期位置洗盘", "nf", "pos250"),
        ("brk120_raw", "G1_大周期位置洗盘", "der", "brk120_raw"),
        ("brk180_raw", "G1_大周期位置洗盘", "der", "brk180_raw"),
        ("brk250_raw", "G1_大周期位置洗盘", "der", "brk250_raw"),
        ("dd60", "G1_大周期位置洗盘", "nf", "dd60"),
        ("f_pos120_sweet_bell", "G1_大周期位置洗盘", "nf", "f_pos120_sweet_bell"),
        ("f_washout_ignition", "G1_大周期位置洗盘", "nf", "f_washout_ignition"),
        ("ma20_slope_pct", "G1_大周期位置洗盘", "der", "ma20_slope_pct"),
        ("r3", "G1_大周期位置洗盘", "nf", "r3"),
        ("r5", "G1_大周期位置洗盘", "nf", "r5"),
        ("r20", "G1_大周期位置洗盘", "nf", "r20"),
        ("r60", "G1_大周期位置洗盘", "nf", "r60"),
        ("a_pos120_sweet_s20", "G1_大周期位置洗盘", "v6", "a_pos120_sweet_s20"),
        ("a_pos250_sweet_s20", "G1_大周期位置洗盘", "v6", "a_pos250_sweet_s20"),
        ("a_wave1_tight_s20", "G1_大周期位置洗盘", "v6", "a_wave1_tight_s20"),
        ("a_wave1_eff_s20", "G1_大周期位置洗盘", "v6", "a_wave1_eff_s20"),
        ("a_wave1_shake_s20", "G1_大周期位置洗盘", "v6", "a_wave1_shake_s20"),
        ("a_pre_nshape_s20", "G1_大周期位置洗盘", "v6", "a_pre_nshape_s20"),
        ("b_wave_tier_w25_s20", "G1_大周期位置洗盘", "v6", "b_wave_tier_w25_s20"),
        ("b_wave_tier_w35_s20", "G1_大周期位置洗盘", "v6", "b_wave_tier_w35_s20"),
        ("b_diverg2con_s20", "G1_大周期位置洗盘", "v6", "b_diverg2con_s20"),
        ("b_weak2strong_s20", "G1_大周期位置洗盘", "v6", "b_weak2strong_s20"),
        ("c_dragon_first_dip_s20", "G1_大周期位置洗盘", "v6", "c_dragon_first_dip_s20"),
        ("c_first_yin_shrink_s20", "G1_大周期位置洗盘", "v6", "c_first_yin_shrink_s20"),
        ("c_true_yang_engulf_s20", "G1_大周期位置洗盘", "v6", "c_true_yang_engulf_s20"),
        ("c_dip_ma20_support_s20", "G1_大周期位置洗盘", "v6", "c_dip_ma20_support_s20"),
        ("c_demon_gene_1y", "G1_大周期位置洗盘", "v6", "c_demon_gene_1y"),
        ("c_old_dragon_2nd_s20", "G1_大周期位置洗盘", "v6", "c_old_dragon_2nd_s20"),
        # G2: 4-Layer Sector Capacity & Elasticity
        ("f_sw1_desoe_20d", "G2_四级容量板块弹性", "nf", "f_sw1_desoe_20d"),
        ("f_sw1_desoe_5d", "G2_四级容量板块弹性", "nf", "f_sw1_desoe_5d"),
        ("f_sw1_zt_pct_5d", "G2_四级容量板块弹性", "nf", "f_sw1_zt_pct_5d"),
        ("f_sw1_amt_share_z60", "G2_四级容量板块弹性", "nf", "f_sw1_amt_share_z60"),
        ("f_sw2_desoe_20d", "G2_四级容量板块弹性", "nf", "f_sw2_desoe_20d"),
        ("f_sw2_desoe_5d", "G2_四级容量板块弹性", "nf", "f_sw2_desoe_5d"),
        ("f_sw2_amt_share_5d", "G2_四级容量板块弹性", "nf", "f_sw2_amt_share_5d"),
        ("f_sw2_amt_share_z60", "G2_四级容量板块弹性", "nf", "f_sw2_amt_share_z60"),
        ("f_sw2_pct_ma20", "G2_四级容量板块弹性", "nf", "f_sw2_pct_ma20"),
        ("f_sw2_zt_pct_5d", "G2_四级容量板块弹性", "nf", "f_sw2_zt_pct_5d"),
        ("f_sw2_dd60", "G2_四级容量板块弹性", "nf", "f_sw2_dd60"),
        ("f_sw2_liq_cnt", "G2_四级容量板块弹性", "nf", "f_sw2_liq_cnt"),
        ("f_sw3_desoe_20d", "G2_四级容量板块弹性", "nf", "f_sw3_desoe_20d"),
        ("f_intra_sw2_r3", "G2_四级容量板块弹性", "nf", "f_intra_sw2_r3"),
        ("f_intra_sw2_r20", "G2_四级容量板块弹性", "nf", "f_intra_sw2_r20"),
        ("f_intra_sw2_r60", "G2_四级容量板块弹性", "nf", "f_intra_sw2_r60"),
        ("b_sw2_excess_s20", "G2_四级容量板块弹性", "v6", "b_sw2_excess_s20"),
        ("b_sw3_excess_s20", "G2_四级容量板块弹性", "v6", "b_sw3_excess_s20"),
        ("b_sw2_warm_s20", "G2_四级容量板块弹性", "v6", "b_sw2_warm_s20"),
        ("b_zt_density_s20", "G2_四级容量板块弹性", "v6", "b_zt_density_s20"),
        # G3: 3-Layer Institutional Heat
        ("f_heat_inst_lead", "G3_三层机构先手热度", "nf", "f_heat_inst_lead"),
        ("f_heat_mainline_z120", "G3_三层机构先手热度", "nf", "f_heat_mainline_z120"),
        ("retail_lag_pct", "G3_三层机构先手热度", "nf", "retail_lag_pct"),
        ("sw2_inst_lead_z_3layer", "G3_三层机构先手热度", "der", "sw2_inst_lead_z_3layer"),
        ("sw2_flash_x_ir", "G3_三层机构先手热度", "der", "sw2_flash_x_ir"),
        ("sw2_top3_streak_days", "G3_三层机构先手热度", "der", "sw2_top3_streak_days"),
        ("sw2_overnight_burst", "G3_三层机构先手热度", "der", "sw2_overnight_burst"),
        # G4: Broker Pure Coverage & Industry Reports (Zero EPS)
        ("f_br_cov_accel", "G4_券商纯覆盖与研报", "nf", "f_br_cov_accel"),
        ("a_br_first_cov_s30", "G4_券商纯覆盖与研报", "v6", "a_br_first_cov_s30"),
        ("f_ind_rep_z", "G4_券商纯覆盖与研报", "nf", "f_ind_rep_z"),
        ("ind_rep_p95", "G4_券商纯覆盖与研报", "nf", "ind_rep_p95"),
        # G5: KPL Concept Pulse
        ("f_kpl_concept_pulse", "G5_KPL概念首纳", "nf", "f_kpl_concept_pulse"),
        ("a_kpl_new_s20", "G5_KPL概念首纳", "v6", "a_kpl_new_s20"),
        ("a_kpl_new_s30", "G5_KPL概念首纳", "v6", "a_kpl_new_s30"),
        # G6: US Peer Mapping 20d/60d Scissors & Resonance
        ("f_us_bkt_r20", "G6_美股映射剪刀差共振", "nf", "f_us_bkt_r20"),
        ("f_us_scis_20d", "G6_美股映射剪刀差共振", "nf", "f_us_scis_20d"),
        ("f_us_bkt_r60", "G6_美股映射剪刀差共振", "der", "f_us_bkt_r60"),
        ("f_us_scis_60d", "G6_美股映射剪刀差共振", "der", "f_us_scis_60d"),
        ("f_us_res_20d", "G6_美股映射剪刀差共振", "der", "f_us_res_20d"),
        # G7: V6 Oversold Pry, Climax & MacroBar
        ("e_rubber_snap_s20", "G7_V6超跌撬板与量价承接", "v6", "e_rubber_snap_s20"),
        ("e_rubber_snap_s30", "G7_V6超跌撬板与量价承接", "v6", "e_rubber_snap_s30"),
        ("e_neg_bias_s20", "G7_V6超跌撬板与量价承接", "v6", "e_neg_bias_s20"),
        ("e_panic_mkt_reb_s20", "G7_V6超跌撬板与量价承接", "v6", "e_panic_mkt_reb_s20"),
        ("e_dn_density_s20", "G7_V6超跌撬板与量价承接", "v6", "e_dn_density_s20"),
        ("e_hammer_absorb_s20", "G7_V6超跌撬板与量价承接", "v6", "e_hammer_absorb_s20"),
        ("e_oversold_inst_s20", "G7_V6超跌撬板与量价承接", "v6", "e_oversold_inst_s20"),
        ("d_first_rebound_s20", "G7_V6超跌撬板与量价承接", "v6", "d_first_rebound_s20"),
        ("d_washout_bell_s20", "G7_V6超跌撬板与量价承接", "v6", "d_washout_bell_s20"),
        ("d_gene_bigyang_s15", "G7_V6超跌撬板与量价承接", "v6", "d_gene_bigyang_s15"),
        ("d_is_20cm_elastic", "G7_V6超跌撬板与量价承接", "v6", "d_is_20cm_elastic"),
        ("g_xq_surge_s20", "G7_V6高潮熔断与散户拥挤", "v6", "g_xq_surge_s20"),
        ("g_gb_euph_s20", "G7_V6高潮熔断与散户拥挤", "v6", "g_gb_euph_s20"),
        ("g_lhb_lhasa_crowd_s20", "G7_V6高潮熔断与散户拥挤", "v6", "g_lhb_lhasa_crowd_s20"),
        ("g_rotten_macro_bar_s20", "G7_V6高潮熔断与散户拥挤", "v6", "g_rotten_macro_bar_s20"),
        ("g_sw2_retail_overheat_s20", "G7_V6高潮熔断与散户拥挤", "v6", "g_sw2_retail_overheat_s20"),
        ("g_mkt_climax_interact_s20", "G7_V6高潮熔断与散户拥挤", "v6", "g_mkt_climax_interact_s20"),
        ("f_macro_clv_s20", "G7_V6超跌撬板与量价承接", "v6", "f_macro_clv_s20"),
        ("f_macro_body_s20", "G7_V6超跌撬板与量价承接", "v6", "f_macro_body_s20"),
        ("f_vwap_support_rate_s20", "G7_V6超跌撬板与量价承接", "v6", "f_vwap_support_rate_s20"),
        ("f_close_above_vwap_s20", "G7_V6超跌撬板与量价承接", "v6", "f_close_above_vwap_s20"),
        ("f_up_dn_amt_lock_s20", "G7_V6超跌撬板与量价承接", "v6", "f_up_dn_amt_lock_s20"),
        ("f_late_amt_share_s20", "G7_V6超跌撬板与量价承接", "v6", "f_late_amt_share_s20"),
        ("amt5v20", "G7_V6超跌撬板与量价承接", "nf", "amt5v20"),
        ("amt20v60", "G7_V6超跌撬板与量价承接", "nf", "amt20v60"),
        ("amt_ratio20", "G7_V6超跌撬板与量价承接", "nf", "amt_ratio20"),
        ("upsh_5d", "G7_V6高潮熔断与散户拥挤", "nf", "upsh_5d"),
        ("c_lhb_yz_vs_lh_s15", "G7_V6超跌撬板与量价承接", "v6", "c_lhb_yz_vs_lh_s15"),
        # G8: Top50 PM Crowding, Fund Holdings, Margin & Xueqiu
        ("pm_hold", "G8_公募拥挤度与筹码洗净", "nf", "pm_hold"),
        ("pm_prev4q_max", "G8_公募拥挤度与筹码洗净", "nf", "pm_prev4q_max"),
        ("f_pm_sweet_1_6", "G8_公募拥挤度与筹码洗净", "nf", "f_pm_sweet_1_6"),
        ("f_pm_newface_anti_old", "G8_公募拥挤度与筹码洗净", "nf", "f_pm_newface_anti_old"),
        ("f_light_chip_anti_crowd", "G8_公募拥挤度与筹码洗净", "nf", "f_light_chip_anti_crowd"),
        ("fh_cnt", "G8_公募拥挤度与筹码洗净", "nf", "fh_cnt"),
        ("f_fh_sweet_qoq", "G8_公募拥挤度与筹码洗净", "nf", "f_fh_sweet_qoq"),
        ("f_margin_sweet", "G8_公募拥挤度与筹码洗净", "nf", "f_margin_sweet"),
        ("xq_surge_5v60", "G8_公募拥挤度与筹码洗净", "nf", "xq_surge_5v60"),
        ("a_lock_top10_pct", "G8_公募拥挤度与筹码洗净", "v6", "a_lock_top10_pct"),
        ("a_fmv_compact_bell", "G8_公募拥挤度与筹码洗净", "nf", "f_fmv_compact_bell"),
        ("a_amt_sweet_2_15", "G8_公募拥挤度与筹码洗净", "v6", "a_amt_sweet_2_15"),
    ]

    # Sample coordinates in Pool B (every 3rd day) for orthogonal correlation matrix
    sample_ts = list(range(0, T - 22, 3))
    pts_t, pts_j = [], []
    for t in sample_ts:
        js = np.flatnonzero(env["pool_b"][t])
        if len(js) > 0:
            step = max(1, len(js) // 120)
            sel = js[::step]
            pts_t.append(np.full(len(sel), t, dtype=np.int32))
            pts_j.append(sel.astype(np.int32))
    ts_flat = np.concatenate(pts_t)
    js_flat = np.concatenate(pts_j)

    rows = []
    orth_vecs: dict[str, np.ndarray] = {}

    for nm, fam, src, key in factor_specs:
        if src == "nf":
            mat = np.load(CACHE_NF / f"{key}.npy", mmap_mode="r")[i0:i1].astype(np.float32)
        elif src == "der":
            mat = derived[key]
        else:
            p_v6 = CACHE_V6_TOP / f"{key}.npy"
            if not p_v6.exists():
                continue
            raw_v6 = np.load(p_v6, mmap_mode="r")[v6_i0:v6_i1]
            mat = np.full((T, N), np.nan, dtype=np.float32)
            mat[:, v6_dst] = raw_v6[:, v6_src].astype(np.float32)
            del raw_v6

        ev_a = eval_factor_on_pool(mat, env["pool_a"], env, env["mu_a20"], env["mu_a40"], years_arr)
        ev_b = eval_factor_on_pool(mat, env["pool_b"], env, env["mu_b20"], env["mu_b40"], years_arr)
        ev_bnb = eval_factor_on_pool(mat, env["pool_b"], env, env["mu_b20"], env["mu_b40"], years_arr, env["non_bear_mask"])

        orth_vecs[nm] = mat[ts_flat, js_flat].astype(np.float32)
        del mat

        tb, bb = ev_b["top10"], ev_b["bot10"]
        ta, ba = ev_a["top10"], ev_a["bot10"]
        tb_nb, bb_nb = ev_bnb["top10"], ev_bnb["bot10"]
        if tb["n_days"] < 20 or not np.isfinite(tb.get("drg40", np.nan)):
            continue

        # Determine if high tail (Top10% / active=1) is positive dragon signal (+1) or negative mine/crowding trap (-1)
        t_score = (tb["lift40"] * tb["pl40"] * (tb["wr40"] / 50.0)) + 0.5 * (tb["lift20"] * tb["pl20"] * (tb["wr20"] / 50.0))
        b_score = (bb["lift40"] * bb["pl40"] * (bb["wr40"] / 50.0)) + 0.5 * (bb["lift20"] * bb["pl20"] * (bb["wr20"] / 50.0)) if bb["n_days"] >= 20 and np.isfinite(bb.get("lift40", np.nan)) else 1.0
        nb_ex40 = tb_nb.get("ex40", 0.0) if np.isfinite(tb_nb.get("ex40", np.nan)) else tb["ex40"]

        # Economically honest Mine/Trap check: must actually underperform Pool B on Full 4Y (ex40 < -0.15) AND hurt in Non-Bear or low lift
        is_mine = (tb["ex40"] < -0.15) and (
            (nb_ex40 < -0.35)
            or (tb["ex40"] < -0.80 and nb_ex40 <= 0.0)
            or (tb["ex40"] < -0.50 and tb["lift40"] < 1.15)
            or ((b_score - t_score) > 0.35)
        )
        role_dir = -1 if is_mine else 1

        # Dragon Power (balancing Dragon Hit Rate + Payoff + WinRate + Positive Excess) vs Mine Severity
        if role_dir == 1:
            primary_score = round(float(
                t_score + 0.35 * tb["ex40"] + 0.25 * nb_ex40 + 0.15 * ta["ex40"]
            ), 4)
        else:
            mine_gap = (bb.get("ex40", 0.0) if np.isfinite(bb.get("ex40", np.nan)) else 0.0) - tb["ex40"]
            primary_score = round(float(-tb["ex40"] + 0.4 * mine_gap + 1.5 * max(0.0, 1.3 - tb["lift40"])), 4)

        qs = ev_b["quantiles"]
        if qs[5] > qs[2]:
            if role_dir == 1:
                tier_rec = f"+2分: >= {qs[5]} (Top10%); +1分: [{qs[3]}, {qs[5]}) (Q75~Q90); 0分: < {qs[3]}"
            else:
                tier_rec = f"-2分(排雷): >= {qs[5]} (Top10%); -1分(拥挤): [{qs[3]}, {qs[5]}) (Q75~Q90); 0分: < {qs[3]}"
        else:
            if role_dir == 1:
                tier_rec = f"+2分: > {qs[2]} (活跃触发); 0分: <= {qs[2]}"
            else:
                tier_rec = f"-2分(排雷): > {qs[2]} (触发警示); 0分: <= {qs[2]}"

        rows.append({
            "factor": nm, "family": fam, "source": src, "role_dir": role_dir,
            "role_label": "正向真龙加分项" if role_dir == 1 else "反向排雷扣分项",
            "rerank_score": primary_score,
            "cov_pct_B": ev_b["coverage_pct"],
            # Pool B (4-Layer Capacity Mainline Pool)
            "B_top10_ndays": tb["n_days"], "B_top10_nobs": tb["n_obs"],
            "B_top10_wr20_pct": tb["wr20"], "B_top10_pl20": tb["pl20"], "B_top10_ex20_pct": tb["ex20"], "B_top10_drg20_pct": tb["drg20"], "B_top10_lift20": tb["lift20"],
            "B_top10_wr40_pct": tb["wr40"], "B_top10_pl40": tb["pl40"], "B_top10_ex40_pct": tb["ex40"], "B_top10_drg40_pct": tb["drg40"], "B_top10_lift40": tb["lift40"],
            "B_top10_drg40_2021_pct": tb["drg40_2021"],
            "B_q75_90_drg40_pct": ev_b["q75_90"].get("drg40", np.nan), "B_q75_90_ex40_pct": ev_b["q75_90"].get("ex40", np.nan),
            "B_bot10_wr40_pct": bb.get("wr40", np.nan), "B_bot10_pl40": bb.get("pl40", np.nan), "B_bot10_ex40_pct": bb.get("ex40", np.nan), "B_bot10_drg40_pct": bb.get("drg40", np.nan),
            # Pool B Non-Bear
            "B_nonbear_top10_wr40_pct": tb_nb.get("wr40", np.nan), "B_nonbear_top10_pl40": tb_nb.get("pl40", np.nan),
            "B_nonbear_top10_ex40_pct": tb_nb.get("ex40", np.nan), "B_nonbear_top10_drg40_pct": tb_nb.get("drg40", np.nan),
            # Pool A (Full Liquid Market)
            "A_top10_wr20_pct": ta.get("wr20", np.nan), "A_top10_pl20": ta.get("pl20", np.nan), "A_top10_ex20_pct": ta.get("ex20", np.nan), "A_top10_drg20_pct": ta.get("drg20", np.nan),
            "A_top10_wr40_pct": ta.get("wr40", np.nan), "A_top10_pl40": ta.get("pl40", np.nan), "A_top10_ex40_pct": ta.get("ex40", np.nan), "A_top10_drg40_pct": ta.get("drg40", np.nan),
            "A_top10_drg40_2021_pct": ta.get("drg40_2021", np.nan),
            "A_bot10_ex40_pct": ba.get("ex40", np.nan), "A_bot10_drg40_pct": ba.get("drg40", np.nan),
            # Quantiles & Discrete Tier Recommendation
            "B_q25": qs[1], "B_q50": qs[2], "B_q75": qs[3], "B_q85": qs[4], "B_q90": qs[5],
            "discrete_tiers_rec": tier_rec,
        })

    df = pd.DataFrame(rows)
    # Greedy orthogonal tagging separately for positive top 30 and negative top 15
    df["orth_rank_in_role"] = 0
    df["max_corr_prev_orth"] = np.nan
    df["selected_menu"] = ""

    for role_val, limit_k, tag_nm in [(1, 30, "TOP30_POS_ORTH"), (-1, 15, "TOP15_NEG_ORTH")]:
        sub = df[df["role_dir"] == role_val].sort_values("rerank_score", ascending=False)
        kept_vecs = []
        rk_i = 0
        for idx, r in sub.iterrows():
            v = orth_vecs[r["factor"]]
            max_c = 0.0
            ok = True
            for kv in kept_vecs:
                m = np.isfinite(v) & np.isfinite(kv)
                if m.sum() >= 500 and np.std(v[m]) > 1e-10 and np.std(kv[m]) > 1e-10:
                    c = abs(float(np.corrcoef(v[m], kv[m])[0, 1]))
                    max_c = max(max_c, c)
                    if c >= 0.55:
                        ok = False
                        break
            df.loc[idx, "max_corr_prev_orth"] = round(max_c, 3)
            if ok and rk_i < limit_k:
                rk_i += 1
                kept_vecs.append(v)
                df.loc[idx, "orth_rank_in_role"] = rk_i
                df.loc[idx, "selected_menu"] = tag_nm

    df = df.sort_values(["role_dir", "rerank_score"], ascending=[False, False]).reset_index(drop=True)

    # Pool baselines for report context
    base_stats = {}
    for p_nm, pm, m2, m4 in [
        ("Pool_A", env["pool_a"], env["mu_a20"], env["mu_a40"]),
        ("Pool_B", env["pool_b"], env["mu_b20"], env["mu_b40"]),
    ]:
        r2_all = env["fwd20"][pm & np.isfinite(env["fwd20"])]
        r4_all = env["fwd40"][pm & np.isfinite(env["fwd40"])]
        dg4 = (env["fwd40"] >= env["q95_a40"][:, None])[pm & np.isfinite(env["fwd40"])]
        dg2 = (env["fwd20"] >= env["q95_a20"][:, None])[pm & np.isfinite(env["fwd20"])]
        base_stats[p_nm] = {
            "avg_stocks_per_day": round(float(pm.sum(axis=1).mean()), 1),
            "wr20_pct": round(float((r2_all > 0).mean() * 100.0), 2),
            "pl20": round(float(r2_all[r2_all > 0].mean() / abs(r2_all[r2_all <= 0].mean())), 3),
            "mean_ret20_pct": round(float(r2_all.mean() * 100.0), 2),
            "drg20_pct": round(float(dg2.mean() * 100.0), 2),
            "wr40_pct": round(float((r4_all > 0).mean() * 100.0), 2),
            "pl40": round(float(r4_all[r4_all > 0].mean() / abs(r4_all[r4_all <= 0].mean())), 3),
            "mean_ret40_pct": round(float(r4_all.mean() * 100.0), 2),
            "drg40_pct": round(float(dg4.mean() * 100.0), 2),
        }

    del derived, orth_vecs
    rss = check_rss("module1_end")
    print(f"[Module 1] evaluated={len(df)} factors, RSS={rss} MB ({time.time()-t0:.1f}s)")
    return df, {"baselines": base_stats, "derived_ready": True}


def _streak_stats(on_arr: np.ndarray) -> dict:
    on_s, off_s = [], []
    cur_v, cur_len = bool(on_arr[0]), 1
    flicker = 0
    switches = 0
    for b in on_arr[1:]:
        b = bool(b)
        if b == cur_v:
            cur_len += 1
        else:
            switches += 1
            if cur_len <= 2:
                flicker += 1
            (on_s if cur_v else off_s).append(cur_len)
            cur_v, cur_len = b, 1
    (on_s if cur_v else off_s).append(cur_len)
    tot_eps = len(on_s) + len(off_s)
    return {
        "n_switches": int(switches),
        "avg_on_streak": round(float(np.mean(on_s)) if on_s else 0.0, 1),
        "avg_off_streak": round(float(np.mean(off_s)) if off_s else 0.0, 1),
        "flicker_le2d_pct": round(float(flicker / max(tot_eps, 1) * 100.0), 1),
    }


def run_module2_bear_gates(env: dict) -> pd.DataFrame:
    """Benchmark 10 clean causal bear-market switches on 2021-2024 (969 days)."""
    t0 = time.time()
    i0, i1, T = env["i0"], env["i1"], env["T"]
    dates = env["dates"]
    mdf = env["mdf"]

    c3_c = mdf["dmp_csi300_close"].to_numpy(np.float64)
    c3_ma20 = mdf["csi300_ma20"].to_numpy(np.float64)
    c3_ma60 = mdf["csi300_ma60"].to_numpy(np.float64)
    c3_sl = mdf["csi300_ma60_sl5"].to_numpy(np.float64)

    cyb_c = mdf["dmp_chinext_close"].to_numpy(np.float64)
    cyb_ma20 = mdf["chinext_ma20"].to_numpy(np.float64)
    cyb_ma60 = mdf["chinext_ma60"].to_numpy(np.float64)
    cyb_sl = mdf["chinext_ma60_sl5"].to_numpy(np.float64)

    c1k_c = mdf["dmp_csi1000_close"].to_numpy(np.float64)
    c1k_ma20 = mdf["csi1000_ma20"].to_numpy(np.float64)
    c1k_ma60 = mdf["csi1000_ma60"].to_numpy(np.float64)
    c1k_sl = mdf["csi1000_ma60_sl5"].to_numpy(np.float64)

    ab60 = mdf["all_a_ab60_ratio"].fillna(0.0).to_numpy(np.float64)
    ab20 = mdf["all_ab20"].fillna(0.0).to_numpy(np.float64)
    ab20_m5 = mdf["ab20_ma5"].fillna(0.0).to_numpy(np.float64)
    ab20_m5_l5 = mdf["ab20_ma5_lag5"].fillna(0.0).to_numpy(np.float64)
    pol_w = mdf["pol_win20"].fillna(0).to_numpy(bool)
    amt_r20 = mdf["w1b_amt_ratio20"].fillna(1.0).to_numpy(np.float64)
    amt_p250 = mdf["mkt_amt_pct250"].fillna(0.5).to_numpy(np.float64)
    st_eod = mdf["state_eod"].to_numpy(object)
    top2_r20 = mdf["top2_r20"].fillna(-1.0).to_numpy(np.float64)
    top2_pma20 = mdf["top2_pma20"].fillna(0.0).to_numpy(np.float64)

    def _hyst_confirm(raw_cond: np.ndarray, k_on: int = 3, k_off: int = 3) -> np.ndarray:
        on = np.zeros(T, dtype=bool)
        st = bool(raw_cond[0])
        c_on = c_off = 0
        for t in range(T):
            if raw_cond[t]:
                c_on += 1
                c_off = 0
                if not st and c_on >= k_on:
                    st = True
            else:
                c_off += 1
                c_on = 0
                if st and c_off >= k_off:
                    st = False
            on[t] = st
        return on

    raw_cyb_300 = (cyb_c > cyb_ma60) | (c3_c > c3_ma60)
    raw_tri_ma60 = (cyb_c > cyb_ma60) | (c3_c > c3_ma60) | (c1k_c > c1k_ma60)
    raw_cyb_1k = (cyb_c > cyb_ma60) | (c1k_c > c1k_ma60)

    gates = {
        "G0_ALWAYS_ON": ("全天候无开关基准", np.ones(T, dtype=bool)),
        "G1_CYB_OR_300_MA60": ("创业板>MA60 或 沪深300>MA60", raw_cyb_300),
        "G1B_CYB_300_MA60_H3": ("创业板>MA60 或 沪深300>MA60(3日确认防锯齿)", _hyst_confirm(raw_cyb_300, 3, 3)),
        "G1C_TRI_IDX_MA60_H3": ("三指数(300/创业板/1000)任一>MA60(3日确认)", _hyst_confirm(raw_tri_ma60, 3, 3)),
        "G1D_CYB_1000_MA60_H3": ("创业板>MA60 或 中证1000>MA60(3日确认)", _hyst_confirm(raw_cyb_1k, 3, 3)),
        "G2_ALL_AB60_GE35": ("全A站上MA60占比>=35%", ab60 >= 0.35),
        "G3_ALL_AB60_GE40_H3": ("全A站上MA60占比>=40%(3日确认防锯齿)", _hyst_confirm(ab60 >= 0.40, 3, 3)),
        "G4_ALL_AB60_GE45": ("全A站上MA60占比>=45%", ab60 >= 0.45),
        "G5_AB20_AND_SLOPE": ("全A站上MA20>=40%且斜率向上或中证1000>MA20", (ab20 >= 0.40) & ((ab20_m5 >= ab20_m5_l5) | (c1k_c > c1k_ma20))),
        "G6_SW2_MAINLINE_8PCT": ("申万二级容量前2主线20d>=8%且MA20占比>=60%", (top2_r20 >= 0.08) & (top2_pma20 >= 0.60)),
        "G7_TREND_OR_POL20": ("(创业板>MA60 或 300>MA60 或 全A>=40%) 或 20日政策脉冲", raw_cyb_300 | (ab60 >= 0.40) | pol_w),
        "G8_V51_S12_S4POL": ("现行V51状态机(S12 或 S4叠加pol_win20)", np.isin(st_eod, ["STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION"]) | ((st_eod == "STATE_4_BEAR_FREEZE_CASH") & pol_w)),
    }

    # Build Zero-Tuned Baseline Capacity Mainline Dragon score & trend mask
    ac = env["ac"]
    ao = env["ao"]
    ht = env["ht"]
    buy_day = env["buy_day"]
    sell_day = env["sell_day"]
    gov = env["gov"]
    ma20 = np.load(CACHE_NF / "ma20.npy", mmap_mode="r")[i0:i1].copy()
    ma60 = np.load(CACHE_NF / "ma60.npy", mmap_mode="r")[i0:i1].copy()
    ma20_sl5 = np.load(CACHE_NF / "ma20_slope5.npy", mmap_mode="r")[i0:i1].copy()
    r20 = np.load(CACHE_NF / "r20.npy", mmap_mode="r")[i0:i1].copy()

    # 180d hi & pos180 (strict <= 2024-12-31)
    i_w = env["i_warm"]
    pad = i0 - i_w
    ht_w = np.load(CACHE_NF / "has_trade.npy", mmap_mode="r")[i_w:i1]
    ac_w = np.load(CACHE_NF / "adj_close.npy", mmap_mode="r")[i_w:i1]
    ah_w = np.load(CACHE_NF / "adj_high.npy", mmap_mode="r")[i_w:i1]
    al_w = np.load(CACHE_NF / "adj_low.npy", mmap_mode="r")[i_w:i1]
    ac_ff = pd.DataFrame(np.where(ht_w & (ac_w > 0), ac_w, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    hi180 = pd.DataFrame(np.where(ht_w & (ah_w > 0), ah_w, ac_ff)).rolling(180, min_periods=60).max().to_numpy(np.float32)[pad:]
    lo180 = pd.DataFrame(np.where(ht_w & (al_w > 0), al_w, ac_ff)).rolling(180, min_periods=60).min().to_numpy(np.float32)[pad:]
    pos180 = np.where(hi180 > lo180, (ac - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)
    del ht_w, ac_w, ah_w, al_w, ac_ff, lo180

    # Zero-tuned equal-weight Inst-Lead + SW2 Elasticity + Broker Coverage score (no chasing r20 blowoff)
    sw2_d20 = np.load(CACHE_NF / "f_sw2_desoe_20d.npy", mmap_mode="r")[i0:i1]
    h_lead = np.load(CACHE_NF / "f_heat_inst_lead.npy", mmap_mode="r")[i0:i1]
    br_acc = np.load(CACHE_NF / "f_br_cov_accel.npy", mmap_mode="r")[i0:i1]

    def _rk01(arr):
        out = np.full(arr.shape, 0.5, dtype=np.float32)
        for t in range(T):
            ok = env["pool_b"][t] & np.isfinite(arr[t])
            c = int(ok.sum())
            if c >= 5:
                v = arr[t, ok].astype(np.float64)
                o = np.argsort(v, kind="mergesort")
                rk = np.empty(c, dtype=np.float64)
                rk[o] = np.arange(c, dtype=np.float64) / max(c - 1, 1)
                out[t, ok] = rk.astype(np.float32)
        return out

    base_score = ((_rk01(sw2_d20) + _rk01(h_lead) + _rk01(br_acc)) / 3.0).astype(np.float32)
    del sw2_d20, h_lead, br_acc
    # Zero-tuned right-side 180d structure in Pool B
    base_cand = (
        env["pool_b"] & (~gov)
        & np.isfinite(ma20) & np.isfinite(ma60)
        & (ac > ma20) & (ma20 > ma60)
        & (np.nan_to_num(ma20_sl5, nan=0.0) > 0)
        & (np.nan_to_num(pos180, nan=0.0) >= 0.55)
        & (ac >= 0.85 * np.maximum(hi180, 1e-6))
        & (np.nan_to_num(r20, nan=0.0) <= 0.25)
    )
    del pos180, hi180, r20

    # CSI300 benchmark daily returns
    c3_o = mdf["dmp_csi300_open"].to_numpy(np.float64)
    c3_r = np.empty(T, dtype=np.float64)
    c3_r[0] = c3_c[0] / max(c3_o[0], 1e-9) - 1.0
    c3_r[1:] = c3_c[1:] / np.maximum(c3_c[:-1], 1e-9) - 1.0
    csi_21_24_ret = (np.prod(1.0 + c3_r) - 1.0) * 100.0

    # Precompute daily top-5 picks per signal day t (0..T-2) for fast 20-subbook MTM simulation
    daily_picks = []
    for ts in range(T - 1):
        cand = np.flatnonzero(base_cand[ts] & buy_day[ts + 1] & np.isfinite(ao[ts + 1]) & (ao[ts + 1] > 0))
        if len(cand) > 0:
            ord_i = np.argsort(-base_score[ts, cand], kind="mergesort")[:5]
            daily_picks.append(cand[ord_i])
        else:
            daily_picks.append(np.array([], dtype=np.int32))

    def _sim_gate(gate_on: np.ndarray, force_bear_exit: bool) -> dict:
        """20-subbook overlapping daily MTM Top-5 simulation (zero path-luck, 30bps RT cost)."""
        K_BOOKS = 20
        cash_b = np.full(K_BOOKS, 1.0 / K_BOOKS, dtype=np.float64)
        holdings = [[] for _ in range(K_BOOKS)]  # list of {j, sh, cb, ent_t, sig_t, last_ac}
        nav = np.ones(T, dtype=np.float64)
        pret = np.zeros(T, dtype=np.float64)
        trades = []
        for t in range(T):
            prev_eq = nav[t - 1] if t > 0 else 1.0
            b_due = t % K_BOOKS
            for b in range(K_BOOKS):
                if not holdings[b]:
                    continue
                is_due = (b == b_due)
                bear_liq = force_bear_exit and (t > 0) and (not gate_on[t - 1])
                still = []
                for pos in holdings[b]:
                    j = pos["j"]
                    need_sell = is_due or bear_liq or bool(gov[t, j])
                    if need_sell and ht[t, j] and sell_day[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                        proc = pos["sh"] * float(ao[t, j]) * (1.0 - COST_SELL)
                        tr_ret = proc / pos["cb"] - 1.0
                        is_drg = (pos["sig_t"] < T - 22) and np.isfinite(env["q95_a20"][pos["sig_t"]]) and (tr_ret >= env["q95_a20"][pos["sig_t"]])
                        trades.append({"ret": float(tr_ret), "drg": bool(is_drg)})
                        cash_b[b] += proc
                    else:
                        if ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0:
                            pos["last_ac"] = float(ac[t, j])
                        still.append(pos)
                holdings[b] = still

            if t > 0 and not holdings[b_due] and gate_on[t - 1]:
                picks = daily_picks[t - 1]
                if len(picks) > 0 and cash_b[b_due] > 1e-9:
                    alloc_each = cash_b[b_due] / len(picks)
                    cash_b[b_due] = 0.0
                    for j_p in picks:
                        px = float(ao[t, j_p])
                        holdings[b_due].append({
                            "j": int(j_p), "sh": (alloc_each / (1.0 + COST_BUY)) / px,
                            "cb": alloc_each, "ent_t": t, "sig_t": t - 1, "last_ac": float(ac[t, j_p]) if (ht[t, j_p] and np.isfinite(ac[t, j_p]) and ac[t, j_p] > 0) else px,
                        })

            tot_eq = float(cash_b.sum())
            for b in range(K_BOOKS):
                for pos in holdings[b]:
                    tot_eq += pos["sh"] * pos["last_ac"]
            pret[t] = tot_eq / max(prev_eq, 1e-12) - 1.0
            nav[t] = tot_eq

        ret_tot = (nav[-1] - 1.0) * 100.0
        mdd = float(np.min(np.r_[1.0, nav] / np.maximum.accumulate(np.r_[1.0, nav]) - 1.0)) * 100.0
        m21 = np.array([str(d).startswith("2021") for d in dates])
        ret_21 = (np.prod(1.0 + pret[m21]) - 1.0) * 100.0
        n_tr = len(trades)
        ra = np.array([x["ret"] for x in trades], dtype=np.float64) if n_tr else np.array([])
        wr = float((ra > 0).mean() * 100.0) if n_tr else 0.0
        w, ls = ra[ra > 0], ra[ra <= 0]
        pl = float(w.mean() / abs(ls.mean())) if (len(w) and len(ls) and abs(ls.mean()) > 1e-9) else 0.0
        drg = float(np.mean([x["drg"] for x in trades]) * 100.0) if n_tr else 0.0
        return {
            "n_tr": n_tr, "ret": round(ret_tot, 1), "ex_csi300": round(ret_tot - csi_21_24_ret, 1),
            "ret_2021": round(ret_21, 1), "mdd": round(mdd, 1), "wr": round(wr, 1), "pl": round(pl, 2), "drg": round(drg, 1),
        }

    # Bear windows & Bull windows masks
    m_21 = (dates >= "2021-01-04") & (dates <= "2021-12-31")
    m_24sep = (dates >= "2024-09-24") & (dates <= "2024-12-31")
    b1 = (dates >= "2022-01-04") & (dates <= "2022-04-29")
    b2 = (dates >= "2022-07-05") & (dates <= "2022-10-31")
    b3 = (dates >= "2023-07-03") & (dates <= "2024-02-05")
    b4 = (dates >= "2024-05-20") & (dates <= "2024-09-23")
    b_all = b1 | b2 | b3 | b4

    out_rows = []
    for gid, (desc, gon) in gates.items():
        st_info = _streak_stats(gon)
        sim_ent = _sim_gate(gon, force_bear_exit=False)
        sim_fex = _sim_gate(gon, force_bear_exit=True)
        out_rows.append({
            "gate_id": gid, "definition": desc,
            "on_days_total": int(gon.sum()), "on_pct_total": round(float(gon.mean() * 100.0), 1),
            "bull_2021_on_pct": round(float(gon[m_21].mean() * 100.0), 1),
            "bull_24sep_on_pct": round(float(gon[m_24sep].mean() * 100.0), 1),
            "bear_pool_off_pct": round(float((~gon[b_all]).mean() * 100.0), 1),
            "bear1_2201_2204_off_pct": round(float((~gon[b1]).mean() * 100.0), 1),
            "bear2_2207_2210_off_pct": round(float((~gon[b2]).mean() * 100.0), 1),
            "bear3_2307_2402_off_pct": round(float((~gon[b3]).mean() * 100.0), 1),
            "bear4_2405_2409_off_pct": round(float((~gon[b4]).mean() * 100.0), 1),
            **st_info,
            "sim_entry_n": sim_ent["n_tr"], "sim_entry_ret_pct": sim_ent["ret"], "sim_entry_ex300_pct": sim_ent["ex_csi300"],
            "sim_entry_ret21_pct": sim_ent["ret_2021"], "sim_entry_mdd_pct": sim_ent["mdd"],
            "sim_entry_wr_pct": sim_ent["wr"], "sim_entry_pl": sim_ent["pl"], "sim_entry_drg_pct": sim_ent["drg"],
            "sim_force_n": sim_fex["n_tr"], "sim_force_ret_pct": sim_fex["ret"], "sim_force_ex300_pct": sim_fex["ex_csi300"],
            "sim_force_ret21_pct": sim_fex["ret_2021"], "sim_force_mdd_pct": sim_fex["mdd"],
            "sim_force_wr_pct": sim_fex["wr"], "sim_force_pl": sim_fex["pl"], "sim_force_drg_pct": sim_fex["drg"],
        })

    del ma20, ma60, ma20_sl5, base_score, base_cand
    rss = check_rss("module2_end")
    print(f"[Module 2] gates={len(out_rows)}, RSS={rss} MB ({time.time()-t0:.1f}s)")
    return pd.DataFrame(out_rows)


def run_module3_bse_audit(env: dict) -> dict:
    """Audit BSE 30cm real liquidity, return/payoff/dragon rate, and auction.db blindspot (2021-2024)."""
    t0 = time.time()
    bj = pd.read_parquet(BJ_PARQ)
    bj["d"] = bj["date"].astype(str).str.slice(0, 10)
    bj = bj[(bj["d"] >= "2020-10-01") & (bj["d"] <= IS_END)].sort_values(["ticker", "d"]).reset_index(drop=True)

    # Exact qfq adjustment: close / qfq_factor
    bj["adj_open"] = bj["open"] / bj["qfq_factor"]
    bj["adj_high"] = bj["high"] / bj["qfq_factor"]
    bj["adj_low"] = bj["low"] / bj["qfq_factor"]
    bj["adj_close"] = bj["close"] / bj["qfq_factor"]
    bj["amt_yi"] = bj["amount"] / 1e8

    g = bj.groupby("ticker", sort=False)
    bj["amt20_yi"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    bj["prev_adj_close"] = g["adj_close"].shift(1)
    bj["op_ret"] = bj["adj_open"] / bj["prev_adj_close"] - 1.0
    bj["r1"] = bj["adj_close"] / bj["prev_adj_close"] - 1.0
    bj["days_obs"] = g.cumcount() + 1

    # 30cm limit-up yizi check (note BSE 30% limit applies post 2021-11-15; treat >=29.5% yizi as unbuyable)
    is_yizi_zt = (np.abs(bj["adj_high"] - bj["adj_low"]) <= np.maximum(bj["adj_high"] * 1e-4, 1e-4)) & (bj["op_ret"] >= 0.295)
    bj["buyable"] = (bj["volume"] > 0) & (~is_yizi_zt) & (bj["op_ret"].fillna(0.0) < 0.295)
    bj["next_buyable"] = g["buyable"].shift(-1)
    bj["next_ao"] = g["adj_open"].shift(-1)
    bj["next_op_gap"] = g["op_ret"].shift(-1)
    bj["exit_ao_20"] = g["adj_open"].shift(-21)
    bj["exit_ao_40"] = g["adj_open"].shift(-41)
    bj["exit_d_20"] = g["d"].shift(-21)
    bj["exit_d_40"] = g["d"].shift(-41)
    bj["fwd20"] = np.where((bj["next_ao"] > 0) & (bj["exit_ao_20"] > 0) & (bj["exit_d_20"] <= IS_END), (bj["exit_ao_20"] / bj["next_ao"]) * (1.0 - RT_COST) - 1.0, np.nan)
    bj["fwd40"] = np.where((bj["next_ao"] > 0) & (bj["exit_ao_40"] > 0) & (bj["exit_d_40"] <= IS_END), (bj["exit_ao_40"] / bj["next_ao"]) * (1.0 - RT_COST) - 1.0, np.nan)

    # Strictly 2021-01-04 to 2024-12-31
    b21 = bj[bj["d"] >= IS_START].copy()
    b21["yr"] = b21["d"].str.slice(0, 4)
    b21["ym"] = b21["d"].str.slice(0, 7)

    # Map Pool A Top5% dragon threshold by date
    q95_20_map = dict(zip([str(d) for d in env["dates"]], env["q95_a20"]))
    q95_40_map = dict(zip([str(d) for d in env["dates"]], env["q95_a40"]))
    b21["poolA_q95_20"] = b21["d"].map(q95_20_map)
    b21["poolA_q95_40"] = b21["d"].map(q95_40_map)

    all_cal_dates = [str(d) for d in env["dates"]]

    def _liq_stats(sub_df: pd.DataFrame, cal_sub: list[str], thr: float) -> dict:
        m = (sub_df["amt20_yi"] >= thr) & (sub_df["volume"] > 0) & (sub_df["days_obs"] >= 60) & (sub_df["buyable"])
        cnt_s = sub_df[m].groupby("d")["ticker"].nunique().reindex(cal_sub, fill_value=0)
        return {
            "days": int(len(cal_sub)),
            "avg_cnt": round(float(cnt_s.mean()), 2),
            "med_cnt": round(float(cnt_s.median()), 1),
            "p90_cnt": round(float(np.percentile(cnt_s, 90)), 1),
            "max_cnt": int(cnt_s.max()),
            "zero_days_pct": round(float((cnt_s == 0).mean() * 100.0), 1),
            "ge5_days_pct": round(float((cnt_s >= 5).mean() * 100.0), 1),
        }

    yearly_liq = {}
    for yr in ("2021", "2022", "2023", "2024"):
        cal_y = [d for d in all_cal_dates if d.startswith(yr)]
        sub_y = b21[b21["yr"] == yr]
        yearly_liq[yr] = {
            "amt20_ge_2yi": _liq_stats(sub_y, cal_y, 2.0),
            "amt20_ge_1yi": _liq_stats(sub_y, cal_y, 1.0),
            "amt20_ge_05yi": _liq_stats(sub_y, cal_y, 0.5),
        }

    # Special regime split: 2021 post-BSE (2021-11-15+), 2023-11 vs 2023 other, 2024-10..12 vs 2024-01..09
    windows_liq = {}
    for w_nm, d_lo, d_hi in [
        ("2021_post_bse_launch_1115_1231", "2021-11-15", "2021-12-31"),
        ("2023_11_surge_month", "2023-11-01", "2023-11-30"),
        ("2023_other_11months", "2023-01-01", "2023-12-31"),
        ("2024_01_09_pre_924", "2024-01-01", "2024-09-23"),
        ("2024_0924_1231_post_924", "2024-09-24", "2024-12-31"),
    ]:
        if w_nm == "2023_other_11months":
            cal_w = [d for d in all_cal_dates if d.startswith("2023") and not d.startswith("2023-11")]
            sub_w = b21[(b21["yr"] == "2023") & (b21["ym"] != "2023-11")]
        else:
            cal_w = [d for d in all_cal_dates if d_lo <= d <= d_hi]
            sub_w = b21[(b21["d"] >= d_lo) & (b21["d"] <= d_hi)]
        windows_liq[w_nm] = {
            "amt20_ge_2yi": _liq_stats(sub_w, cal_w, 2.0),
            "amt20_ge_1yi": _liq_stats(sub_w, cal_w, 1.0),
        }

    # Return / WinRate / Payoff / Dragon Rate / Next-day Gap risk
    def _perf_stats(sub_df: pd.DataFrame) -> dict:
        if sub_df.empty:
            return {"n_obs": 0}
        v2 = sub_df[np.isfinite(sub_df["fwd20"]) & np.isfinite(sub_df["poolA_q95_20"]) & (sub_df["next_buyable"] == True)]
        v4 = sub_df[np.isfinite(sub_df["fwd40"]) & np.isfinite(sub_df["poolA_q95_40"]) & (sub_df["next_buyable"] == True)]
        def _calc(df_h, col, qcol):
            if df_h.empty:
                return {"n_obs": 0}
            r = df_h[col].to_numpy(np.float64)
            w, ls = r[r > 0], r[r <= 0]
            drg = (r >= df_h[qcol].to_numpy(np.float64))
            return {
                "n_obs": int(len(r)),
                "n_days": int(df_h["d"].nunique()),
                "wr_pct": round(float((r > 0).mean() * 100.0), 2),
                "pl": round(float(w.mean() / abs(ls.mean())), 3) if (len(w) and len(ls) and abs(ls.mean()) > 1e-9) else 0.0,
                "mean_ret_pct": round(float(r.mean() * 100.0), 2),
                "med_ret_pct": round(float(np.median(r) * 100.0), 2),
                "drg_pct": round(float(drg.mean() * 100.0), 2),
                "lift": round(float(drg.mean() * 100.0 / 5.0), 2),
            }
        gaps = sub_df["next_op_gap"].dropna().to_numpy(np.float64) * 100.0
        unbuy_next = float((sub_df["next_buyable"] == False).mean() * 100.0)
        return {
            "fwd20": _calc(v2, "fwd20", "poolA_q95_20"),
            "fwd40": _calc(v4, "fwd40", "poolA_q95_40"),
            "next_day_unbuyable_pct": round(unbuy_next, 2),
            "next_day_gap_p10_p90_pct": [round(float(np.percentile(gaps, 10)), 2), round(float(np.percentile(gaps, 90)), 2)] if len(gaps) else [],
            "next_day_gap_abs_gt5pct_rate": round(float((np.abs(gaps) > 5.0).mean() * 100.0), 2) if len(gaps) else 0.0,
        }

    # Check post-BSE launch (>= 2021-11-15) for performance
    bse_post = b21[(b21["d"] >= "2021-11-15") & (b21["volume"] > 0) & (b21["days_obs"] >= 60) & (b21["buyable"])]
    perf_ge2yi = _perf_stats(bse_post[bse_post["amt20_yi"] >= 2.0])
    perf_ge1yi = _perf_stats(bse_post[bse_post["amt20_yi"] >= 1.0])

    # Auction.db coverage check for BSE codes
    con = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
    auc_bj_counts = {}
    for tbl in ("snap", "done", "snapf"):
        c_val = con.execute(f"SELECT COUNT(*) FROM {tbl} WHERE code LIKE '92%' OR code LIKE '8%' OR code LIKE '4%'").fetchone()[0]
        auc_bj_counts[tbl] = int(c_val)
    con.close()

    res = {
        "audit_window": f"{IS_START} to {IS_END}",
        "bse_official_launch": "2021-11-15",
        "yearly_liquidity": yearly_liq,
        "window_liquidity": windows_liq,
        "performance_post_launch_amt20_ge_2yi": perf_ge2yi,
        "performance_post_launch_amt20_ge_1yi": perf_ge1yi,
        "auction_db_bj_row_counts": auc_bj_counts,
        "rss_mb": check_rss("module3_end"),
    }
    print(f"[Module 3] BJ audit done, RSS={res['rss_mb']} MB ({time.time()-t0:.1f}s)")
    return res


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = build_base_env()
    m1_df, m1_meta = run_module1_factors(env)
    m1_df.to_csv(OUT_DIR / "dragon_factor_rerank_2021_2024.csv", index=False)

    m2_df = run_module2_bear_gates(env)
    m2_df.to_csv(OUT_DIR / "bear_gate_benchmark_2021_2024.csv", index=False)

    m3_res = run_module3_bse_audit(env)
    m3_res["pool_baselines"] = m1_meta["baselines"]
    m3_res["excluded_factors_audit"] = EXCLUDED_FACTORS_AUDIT
    m3_res["truncation_proof"] = {
        "is_start": IS_START,
        "is_end": IS_END,
        "max_date_accessed": str(env["dates"][-1]),
        "n_trading_days": int(env["T"]),
        "zero_2025_2026_lookahead": bool(str(env["dates"][-1]) <= IS_END),
    }
    (OUT_DIR / "bse_30cm_audit_2021_2024.json").write_text(
        json.dumps(m3_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"ALL DONE in {time.time()-t0:.1f}s, peak RSS={check_rss('final')} MB")


if __name__ == "__main__":
    main()
