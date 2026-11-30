#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
instbeta_v4_portfolio_router.py
InstBeta V4 Stage 4/5 Three-Strategy Multi-Slot Portfolio Backtest & Conflict-Day Priority Router.

Implements:
  - Unified Adapter for S1 (S1_V41_W1_KS), S2 (S2_DR40 / future sealed), S3 (optional / graceful 2-way degradation)
  - Wave 10A rules: configurable 1/2/3/5 equal-weight slots, SW2<=1, Super-Sector<=2, anti-churning lock
    (>=+25% unrealized gain OR <+30pt score advantage), 3-tier cooling valve with MANDATORY S1 EXEMPTION
  - Wave 11B rules: 5-state PIT regime router, 4-step capital sourcing waterfall, same-ticker S1->S3 upgrade
  - Priority tournament across all 6 static permutations (3-way) or S1>S2 / S2>S1 / SCORE_RANK / DYNAMIC_5STATE (2-way)
  - Strict physical truncation support (`as_of_cutoff_date`) & seamless export to `v4_universal_double_audit.py`

ZERO V22.0 touch, ZERO akshare/yfinance, SQLite ?mode=ro, qfq division close/qfq_factor, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import bisect
import gc
import itertools
import json
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ISOLATION_GUARD = "INSTBETA_V4_ONLY_NO_V22"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LIVE_DIR = Path(__file__).resolve().parent
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
SHARED_DIR = REFINERY / "shared_audit_engine"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
PB_PARQ = REFINERY / "s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = REFINERY / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
S2_REG_PARQ = REFINERY / "s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
MW_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"

if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
import pit_kill_switch_v4 as ks4  # noqa: E402

FORBIDDEN_V22_PATTERNS = (
    "real_broker_trades_cn.json",
    "portfolio_state.json",
    "strategy_astock.md",
    "sim-portfolio/scripts/",
)

SW1_TO_SUPER = {
    "电子": "TMT", "通信": "TMT", "计算机": "TMT", "传媒": "TMT",
    "机械设备": "INDUSTRY_MFG", "电力设备": "INDUSTRY_MFG", "汽车": "INDUSTRY_MFG", "国防军工": "INDUSTRY_MFG",
    "基础化工": "CYCLICAL_MAT", "有色金属": "CYCLICAL_MAT", "钢铁": "CYCLICAL_MAT",
    "煤炭": "CYCLICAL_MAT", "石油石化": "CYCLICAL_MAT", "建筑材料": "CYCLICAL_MAT",
    "医药生物": "CONS_PHARMA", "食品饮料": "CONS_PHARMA", "家用电器": "CONS_PHARMA",
    "美容护理": "CONS_PHARMA", "商贸零售": "CONS_PHARMA", "社会服务": "CONS_PHARMA",
    "纺织服饰": "CONS_PHARMA", "轻工制造": "CONS_PHARMA", "农林牧渔": "CONS_PHARMA",
    "银行": "FIN_UTIL_INFRA", "非银金融": "FIN_UTIL_INFRA", "公用事业": "FIN_UTIL_INFRA",
    "交通运输": "FIN_UTIL_INFRA", "建筑装饰": "FIN_UTIL_INFRA", "房地产": "FIN_UTIL_INFRA",
    "环保": "FIN_UTIL_INFRA", "综合": "FIN_UTIL_INFRA",
}

FIVE_STATE_PRIORITY = {
    "S1_POLICY_BURST": ["S1", "S3", "S2"],
    "S2_FAST_ROTATION": ["S2", "S3", "S1"],
    "S3_UNIPOLAR_MAINTREND": ["S3", "S2", "S1"],
    "S4_TECH_DEFENSIVE_PHARMA": ["S3", "S2", "S1"],
    "S5_BEAR_COOLOFF": ["S1", "S3", "S2"],
}


def assert_isolated_path(path: str | Path, write: bool = False) -> Path:
    p = Path(path).resolve()
    s = str(p)
    for pat in FORBIDDEN_V22_PATTERNS:
        assert pat not in s, f"ISOLATION VIOLATION: {s}"
    if write:
        assert str(p).startswith(str(LIVE_DIR.resolve())) or str(p).startswith("/tmp/") or str(p).startswith("/private/tmp/"), (
            f"ISOLATION VIOLATION: write outside instbeta_v4_live or /tmp forbidden: {s}"
        )
    return p


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


def _norm_ticker(t: str) -> str:
    s = str(t).strip().upper()
    if "." in s:
        return s
    c = s.zfill(6)
    if c.startswith(("6", "900")):
        return f"{c}.SH"
    if c.startswith(("0", "3", "200")):
        return f"{c}.SZ"
    if c.startswith(("4", "8", "92")):
        return f"{c}.BJ"
    return f"{c}.SZ"


def _board_limit(ticker: str, dt_s: str, is_st: int) -> float:
    if ticker.endswith(".BJ"):
        return 0.30
    if ticker.startswith(("688", "689")):
        return 0.20
    if ticker.startswith(("300", "301")) and dt_s >= "2020-08-24":
        return 0.20
    if is_st == 1:
        return 0.05
    return 0.10


def load_causal_sw_lookup(as_of_cutoff_date: str | None = None):
    """Build strictly causal SW1/SW2/Super-Sector lookup from sw_2021_pit_clean.parquet."""
    eff_cut = as_of_cutoff_date or "2099-12-31"
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["s"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw["e"] = sw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    sw = sw[sw["s"] <= eff_cut]
    sw_map: dict[str, list[tuple[str, str, str, str, str]]] = {}
    for c6, s, e, ic, s1, s2 in zip(sw["c6"], sw["s"], sw["e"], sw["industry_code"], sw["sw1"], sw["sw2"]):
        ic_s = str(ic or "")
        s1_v = str(s1) if (pd.notna(s1) and s1) else ks4.SW2014_P4.get(ic_s[:4], ks4.SW_P2.get(ic_s[:2], "未知"))
        s2_v = str(s2) if (pd.notna(s2) and s2) else s1_v
        sup_v = SW1_TO_SUPER.get(s1_v, "OTHER")
        sw_map.setdefault(str(c6), []).append((str(s), str(e), s1_v, s2_v, sup_v))
    del sw
    gc.collect()

    def lookup(code6: str, sig_date: str) -> tuple[str, str, str]:
        c6 = str(code6).zfill(6)
        ds = str(sig_date)[:10]
        for s, e, s1_v, s2_v, sup_v in sw_map.get(c6, []):
            if s <= ds <= e:
                return s1_v, s2_v, sup_v
        return "未知", "未知", "OTHER"

    return lookup


def build_daily_regime_and_valve(as_of_cutoff_date: str | None = None) -> pd.DataFrame:
    """
    Strictly causal EOD T -> T+1 5-State PIT regime & Wave 10A 3-Tier Cooling Valve.
    Uses ONLY columns computed at EOD T (no shift(-1) lookahead!), guaranteeing 0.0 truncation diff.
    """
    eff_cut = as_of_cutoff_date or "2099-12-31"
    pb = pd.read_parquet(PB_PARQ, columns=[
        "date", "csi300_open", "csi300_close", "csi300_cc_ret", "csi300_ma60",
        "pct_above_ma60", "mkt_amt_pct250", "mkt_amt_ratio20", "mkt_amt_jump_1d",
        "up_ratio", "ew_lvl", "ew_dd60", "v3_score_eod",
    ])
    pb = pb[(pb["date"] >= "2016-01-01") & (pb["date"] <= eff_cut)].sort_values("date").reset_index(drop=True)

    w1b = pd.read_parquet(W1B_PARQ, columns=[
        "date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d",
        "pos_cluster_causal_10d", "w1b_bench_dd60_min5d", "w1b_v3_max5_eod_or_live",
    ])
    w1b = w1b[(w1b["date"] >= "2016-01-01") & (w1b["date"] <= eff_cut)].sort_values("date").reset_index(drop=True)

    s2 = pd.read_parquet(S2_REG_PARQ, columns=[
        "date", "tmt_ret5", "tmt_ret10", "tmt_ret20", "tmt_ret60",
        "tmt_amt_share_pct250", "tmt_below_ma10", "tmt_below_ma20", "tmt_vol_stall",
        "csi300_ab60_eod", "csi300_r60_eod", "all_a_ab60_ratio", "all_a_ab20_ratio",
        "sw2_amt_hhi_5d", "sw2_top3_amt_share_5d", "sw2_ret20_top3_jaccard_20d", "sw2_ab20_ratio",
    ])
    s2 = s2[(s2["date"] >= "2016-01-01") & (s2["date"] <= eff_cut)].sort_values("date").reset_index(drop=True)

    mw = pd.read_parquet(MW_PARQ, columns=[
        "date", "entry_date", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m",
    ])
    mw = mw[mw["entry_date"].notna()].copy()
    mw["ed_s"] = mw["entry_date"].astype(str).str.slice(0, 10)
    mw["d_s"] = mw["date"].astype(str).str.slice(0, 10)
    mw = mw[(mw["ed_s"] <= eff_cut) & (mw["d_s"] <= eff_cut)].sort_values("ed_s").drop_duplicates("ed_s")
    mw["_dt"] = pd.to_datetime(mw["ed_s"])

    df = pb.merge(w1b, on="date", how="inner").merge(s2, on="date", how="inner")
    df["_dt"] = pd.to_datetime(df["date"])
    df = pd.merge_asof(
        df.sort_values("_dt"),
        mw[["_dt", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m"]].sort_values("_dt"),
        on="_dt", direction="backward",
    ).drop(columns=["_dt"])

    df["ew_ma20"] = df["ew_lvl"].rolling(20, min_periods=10).mean()
    df["ew_ma60"] = df["ew_lvl"].rolling(60, min_periods=20).mean()
    df["ma60_3d_ma"] = df["pct_above_ma60"].rolling(3, min_periods=1).mean()
    df["amt_3d_ma"] = df["mkt_amt_pct250"].rolling(3, min_periods=1).mean()
    df["csi_ret5d"] = df["csi300_close"] / df["csi300_close"].shift(5) - 1.0

    n = len(df)
    pct60 = df["pct_above_ma60"].fillna(0.5).to_numpy()
    ma60_3 = df["ma60_3d_ma"].fillna(0.5).to_numpy()
    amt250 = df["mkt_amt_pct250"].fillna(0.5).to_numpy()
    amt3 = df["amt_3d_ma"].fillna(0.5).to_numpy()
    ew = df["ew_lvl"].fillna(1.0).to_numpy()
    ew20 = df["ew_ma20"].fillna(1.0).to_numpy()
    ew60 = df["ew_ma60"].fillna(1.0).to_numpy()
    c3 = df["csi300_close"].fillna(1.0).to_numpy()
    c3m60 = df["csi300_ma60"].fillna(1.0).to_numpy()
    c3r1 = df["csi300_cc_ret"].fillna(0.0).to_numpy()
    c3r5 = df["csi_ret5d"].fillna(0.0).to_numpy()
    g2 = df["gate_g2_drain_welded"].fillna(0.0).to_numpy()
    wp3m = df["wp_net_waterpool_trading_mcap_3m"].fillna(0.0).to_numpy()
    v3e = df["v3_score_eod"].fillna(0.0).to_numpy()
    v3m5 = df["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy()
    hr1 = df["llm_is_hard_action_rescue_1d"].fillna(0.0).to_numpy()
    sr5 = df["llm_is_strong_rescue_5d"].fillna(0.0).to_numpy()
    cl10 = df["pos_cluster_causal_10d"].fillna(0.0).to_numpy()
    dd60_m5 = df["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy()
    amtr20 = df["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    ew_dd60 = df["ew_dd60"].fillna(0.0).to_numpy()
    amtj1 = df["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    upr = df["up_ratio"].fillna(0.5).to_numpy()

    mkt_oversold = (dd60_m5 <= -0.06) | (pct60 <= 0.28) | (ew_dd60 <= -0.06)
    vol_or_thrust = (amtr20 >= 1.15) | (amtj1 >= 1.25) | (c3r1 >= 0.02) | (upr >= 0.75)
    fast_ovr_trig = ((((hr1 >= 1) | (sr5 >= 1)) & ((v3e >= 65) | (c3r1 >= 0.02)) & vol_or_thrust) | ((v3e >= 70) & (c3r1 >= 0.015)))
    f6_16_trig = (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr1 >= 1) | (v3m5 >= 65))
    s1_raw_trig = mkt_oversold & (fast_ovr_trig | f6_16_trig)

    valve_w = np.ones(n, dtype=np.float64)
    in_s1_burst = np.zeros(n, dtype=bool)
    cur_tier, hold_cnt, ovr_rem, burst_rem = 2, 10, 0, 0
    for i in range(n):
        t0_c = (pct60[i] < 0.25) and (amt3[i] < 0.25) and ((ew[i] < ew60[i]) or (c3[i] < c3m60[i])) and ((g2[i] == 1) or (wp3m[i] < -0.35))
        t1_c = (ma60_3[i] < 0.35) and (ew[i] < ew60[i]) and ((amt3[i] < 0.25) or (g2[i] == 1)) and (not t0_c)
        rec_c = (pct60[i] >= 0.35) or ((amt250[i] >= 0.45) and (ew[i] > ew20[i]))
        if s1_raw_trig[i]:
            ovr_rem, burst_rem = 10, 10
        if t0_c:
            cur_tier, hold_cnt = 0, 1
        elif t1_c and (cur_tier != 0 or hold_cnt >= 3):
            cur_tier, hold_cnt = 1, 1
        elif cur_tier in (0, 1):
            if rec_c and hold_cnt >= 3:
                cur_tier, hold_cnt = 2, 1
            else:
                hold_cnt += 1
        else:
            hold_cnt += 1
        base_w = 1.0 if cur_tier == 2 else (0.5 if cur_tier == 1 else 0.0)
        if ovr_rem > 0:
            up_full = ((amt250[i] >= 0.50) and ((pct60[i] >= 0.25) or (c3r5[i] > 0.015))) or (pct60[i] >= 0.35)
            valve_w[i] = 1.0 if up_full else max(base_w, 0.5)
            ovr_rem -= 1
        else:
            valve_w[i] = base_w
        if burst_rem > 0:
            in_s1_burst[i] = True
            burst_rem -= 1

    # Pure EOD 5-state classification matching cross_strategy_relay_rules.json
    c3_ab60 = df["csi300_ab60_eod"].fillna(0.0).to_numpy()
    c3_r60 = df["csi300_r60_eod"].fillna(0.0).to_numpy()
    aa_ab60 = df["all_a_ab60_ratio"].fillna(0.5).to_numpy()
    tmt_r60 = df["tmt_ret60"].fillna(0.0).to_numpy()
    tmt_sh = df["tmt_amt_share_pct250"].fillna(0.0).to_numpy()
    tmt_bm10 = df["tmt_below_ma10"].fillna(0.0).to_numpy()
    tmt_bm20 = df["tmt_below_ma20"].fillna(0.0).to_numpy()
    tmt_r5 = df["tmt_ret5"].fillna(0.0).to_numpy()
    tmt_r10 = df["tmt_ret10"].fillna(0.0).to_numpy()
    tmt_r20 = df["tmt_ret20"].fillna(0.0).to_numpy()
    tmt_vs = df["tmt_vol_stall"].fillna(0.0).to_numpy()
    hhi5 = df["sw2_amt_hhi_5d"].fillna(0.0).to_numpy()
    top3_s = df["sw2_top3_amt_share_5d"].fillna(0.0).to_numpy()
    jacc20 = df["sw2_ret20_top3_jaccard_20d"].fillna(0.0).to_numpy()
    sw2_ab20 = df["sw2_ab20_ratio"].fillna(0.0).to_numpy()

    s5_bear = (~in_s1_burst) & ((valve_w == 0.0) | ((c3_ab60 == 0) & (c3_r60 < -0.03)) | ((c3_ab60 == 0) & (aa_ab60 < 0.30) & (amt250 < 0.45)))
    s4_def = (~in_s1_burst) & (~s5_bear) & (tmt_r60 > 0.03) & (tmt_sh >= 0.65) & (tmt_bm10 == 1) & (tmt_bm20 == 1) & ((tmt_r5 < -0.02) | (tmt_r10 < -0.03) | (tmt_vs == 1)) & (tmt_r20 >= -0.08)
    s3_unip = (~in_s1_burst) & (~s5_bear) & (~s4_def) & ((c3_ab60 == 1) | (aa_ab60 >= 0.40)) & ((hhi5 >= 0.0235) | (top3_s >= 0.160)) & (jacc20 >= 0.30) & (sw2_ab20 >= 0.20)
    state5 = np.where(in_s1_burst, "S1_POLICY_BURST", np.where(s5_bear, "S5_BEAR_COOLOFF", np.where(s4_def, "S4_TECH_DEFENSIVE_PHARMA", np.where(s3_unip, "S3_UNIPOLAR_MAINTREND", "S2_FAST_ROTATION"))))

    df["valve_weight_eod"] = valve_w
    df["s1_raw_trig_eod"] = s1_raw_trig
    df["s1_burst_window_eod"] = in_s1_burst
    df["state_5_eod"] = state5
    df["tmt_oversold_rebound_eod"] = (tmt_r20 < -0.08).astype(int)
    del pb, w1b, s2, mw
    gc.collect()
    return df[["date", "csi300_open", "csi300_close", "csi300_cc_ret", "valve_weight_eod", "s1_raw_trig_eod", "s1_burst_window_eod", "state_5_eod", "tmt_oversold_rebound_eod"]]


def load_kline_context(tickers_set: set[str], as_of_cutoff_date: str | None = None) -> dict[str, Any]:
    """Stream raw K-line parquets strictly for target tickers <= as_of_cutoff_date (< 200 MB RSS)."""
    eff_cut = as_of_cutoff_date or "2099-12-31"
    tks_norm = sorted({_norm_ticker(t) for t in tickers_set})
    tks_pa = pa.array(tks_norm)
    frames = []
    max_adj_diff, delist_bad, delisted_tks = 0.0, 0, set()

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        cols = ["date", "ticker", "open", "close", "adj_close", "volume", "amount", "qfq_factor"]
        for batch in pf.iter_batches(batch_size=120_000, columns=cols):
            sub = batch.filter(pc.is_in(batch["ticker"], value_set=tks_pa))
            del batch
            if sub.num_rows == 0:
                del sub
                continue
            df = sub.to_pandas()
            del sub
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[(df["d"] >= "2015-01-01") & (df["d"] <= eff_cut)]
            if not df.empty:
                if fn == "a_delisted_daily.parquet":
                    delisted_tks.update(df["ticker"].astype(str).unique())
                    delist_bad += int((np.abs(df["qfq_factor"].fillna(1.0) - 1.0) > 1e-6).sum())
                chk = (df["volume"] > 0) & (df["qfq_factor"] > 0) & (df["close"] > 0) & np.isfinite(df["adj_close"])
                if np.any(chk):
                    max_adj_diff = max(max_adj_diff, float(np.max(np.abs(df.loc[chk, "adj_close"] - df.loc[chk, "close"] / df.loc[chk, "qfq_factor"]))))
                frames.append(df[["d", "ticker", "open", "close", "volume", "amount", "qfq_factor"]].copy())
            del df
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    assert max_adj_diff < 1e-4, f"qfq division mismatch: {max_adj_diff}"
    assert delist_bad == 0, f"a_delisted_daily qfq_factor != 1.0 count={delist_bad}"

    kdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    del frames
    gc.collect()

    w2b_dates = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")]) if (W2B_RAW / "dates.npy").exists() else None
    w2b_tks = {str(t): j for j, t in enumerate(np.load(W2B_RAW / "tickers.npy"))} if (W2B_RAW / "tickers.npy").exists() else {}
    w2b_qf = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r") if (W2B_RAW / "qfq_factor.npy").exists() else None

    codes_set = {t[:6] for t in tks_norm}
    isst_map: dict[tuple[str, str], int] = {}
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=150_000, columns=["date", "code", "isST"]):
        bdf = batch.to_pandas()
        del batch
        bdf["c6"] = bdf["code"].astype(str).str.zfill(6)
        bdf = bdf[bdf["c6"].isin(codes_set)]
        if bdf.empty:
            del bdf
            continue
        bdf["d"] = bdf["date"].astype(str).str[:10]
        bdf = bdf[bdf["d"] <= eff_cut]
        for c6, d_s, st_v in zip(bdf["c6"], bdf["d"], bdf["isST"]):
            isst_map[(c6, d_s)] = int(st_v or 0)
        del bdf
    del pf_val
    pa.default_memory_pool().release_unused()
    gc.collect()

    by_ticker: dict[str, dict[str, Any]] = {}
    if not kdf.empty:
        kdf = kdf.sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first").reset_index(drop=True)
        for tk, grp in kdf.groupby("ticker", sort=False):
            g = grp.sort_values("d").reset_index(drop=True)
            d_arr = g["d"].to_numpy("<U10")
            qf = g["qfq_factor"].to_numpy(np.float64)
            if str(tk) in delisted_tks and np.all(np.abs(qf - 1.0) < 1e-6) and w2b_qf is not None and str(tk) in w2b_tks:
                j_w = w2b_tks[str(tk)]
                idx_w = np.searchsorted(w2b_dates, d_arr)
                ok_w = (idx_w < len(w2b_dates)) & (w2b_dates[np.minimum(idx_w, len(w2b_dates) - 1)] == d_arr)
                if np.any(ok_w):
                    qf_w = np.array(w2b_qf[idx_w[ok_w], j_w], dtype=np.float64)
                    if np.any(np.abs(qf_w - 1.0) > 1e-4):
                        qf[ok_w] = qf_w
            op, cl, vol = g["open"].to_numpy(np.float64), g["close"].to_numpy(np.float64), g["volume"].to_numpy(np.float64)
            ac = np.where((qf > 0) & (cl > 0), cl / qf, np.nan)
            ao = np.where((qf > 0) & (op > 0), op / qf, np.nan)
            prev_ac = pd.Series(ac).where(vol > 0).ffill().shift(1).to_numpy(np.float64)
            ma10 = pd.Series(ac).rolling(10, min_periods=5).mean().to_numpy(np.float64)
            ma20 = pd.Series(ac).rolling(20, min_periods=10).mean().to_numpy(np.float64)
            sell_ok = np.ones(len(d_arr), dtype=bool)
            for idx_k in range(len(d_arr)):
                if vol[idx_k] <= 0 or op[idx_k] <= 0:
                    sell_ok[idx_k] = False
                elif np.isfinite(prev_ac[idx_k]) and prev_ac[idx_k] > 0 and qf[idx_k] > 0:
                    lim = _board_limit(str(tk), str(d_arr[idx_k]), isst_map.get((str(tk)[:6], str(d_arr[idx_k])), 0))
                    dt_px = round(prev_ac[idx_k] * qf[idx_k] * (1.0 - lim), 2)
                    if op[idx_k] <= dt_px + 0.01:
                        sell_ok[idx_k] = False
            by_ticker[str(tk)] = {
                "d": d_arr, "d_to_i": {str(x): i for i, x in enumerate(d_arr)},
                "adj_open": ao, "adj_close": ac, "ma10": ma10, "ma20": ma20, "sell_ok": sell_ok,
            }
    del kdf
    gc.collect()
    return {"by_ticker": by_ticker, "isst_map": isst_map, "hygiene": {"max_adj_diff": max_adj_diff, "delist_qfq_bad": delist_bad}}


def _compute_causal_score_pct(df: pd.DataFrame, raw_col: str) -> np.ndarray:
    """Strictly causal expanding percentile rank [0, 100] ordered by signal_date ascending."""
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.float64)
    work = df[["signal_date", raw_col]].copy()
    work["_orig_idx"] = np.arange(n)
    work["_val"] = pd.to_numeric(work[raw_col], errors="coerce")
    work = work.sort_values(["signal_date", "_orig_idx"]).reset_index(drop=True)

    out_sorted = np.full(n, 50.0, dtype=np.float64)
    seen_sorted: list[float] = []
    i = 0
    vals = work["_val"].to_numpy()
    sds = work["signal_date"].to_numpy()
    while i < n:
        j = i
        cur_d = sds[i]
        while j < n and sds[j] == cur_d:
            if np.isfinite(vals[j]):
                bisect.insort(seen_sorted, float(vals[j]))
            j += 1
        m = len(seen_sorted)
        for k in range(i, j):
            v = vals[k]
            if np.isfinite(v) and m > 0:
                lo = bisect.bisect_left(seen_sorted, float(v))
                hi = bisect.bisect_right(seen_sorted, float(v))
                out_sorted[k] = round(((lo + hi) * 0.5 / m) * 100.0, 2)
        i = j

    out = np.empty(n, dtype=np.float64)
    out[work["_orig_idx"].to_numpy()] = out_sorted
    return out


def load_strategy_table(path_or_df: str | Path | pd.DataFrame, config_id: str | None = None) -> pd.DataFrame:
    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:
        p = assert_isolated_path(path_or_df, write=False)
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    if "config_id" in df.columns:
        cids = df["config_id"].dropna().unique().tolist()
        if config_id:
            df = df[df["config_id"] == config_id].copy()
        elif len(cids) > 1:
            prefer = "S2_DR40_SHDA_x_BSTB" if "S2_DR40_SHDA_x_BSTB" in cids else cids[0]
            df = df[df["config_id"] == prefer].copy()
    return df.reset_index(drop=True)


def normalize_strategy_signals(
    strategy_inputs: dict[str, Any],
    sw_lookup,
    config_filters: dict[str, str] | None = None,
    as_of_cutoff_date: str | None = None,
    mask_post_cutoff_exits: bool = False,
) -> pd.DataFrame:
    """
    Unified Standard Input Adapter for S1, S2, and optional S3 (graceful 2-way degradation if S3 missing).
    Merges multi-leg rows on (strategy_id, signal_date, entry_date, ticker) while preserving partial exits.
    """
    eff_cut = as_of_cutoff_date or "2099-12-31"
    cfg_f = config_filters or {}
    merged_rows: list[dict[str, Any]] = []

    for sid_raw, src in strategy_inputs.items():
        if src is None:
            continue
        sid = str(sid_raw).upper().strip()
        assert sid in ("S1", "S2", "S3"), f"Unsupported strategy_id: {sid}"
        df = load_strategy_table(src, config_id=cfg_f.get(sid))
        if df.empty:
            continue

        if "ticker" not in df.columns and "code" in df.columns:
            df["ticker"] = df["code"].map(_norm_ticker)
        elif "ticker" not in df.columns and "c6" in df.columns:
            df["ticker"] = df["c6"].map(_norm_ticker)
        df["ticker"] = df["ticker"].map(_norm_ticker)
        df["code"] = df["ticker"].str.slice(0, 6).str.zfill(6)
        df["entry_date"] = df["entry_date"].astype(str).str.slice(0, 10)
        if "signal_date" not in df.columns:
            df["signal_date"] = df["entry_date"]
        df["signal_date"] = df["signal_date"].astype(str).str.slice(0, 10)
        if "exit_date" not in df.columns:
            df["exit_date"] = "9999-12-31"
        df["exit_date"] = df["exit_date"].fillna("9999-12-31").astype(str).str.slice(0, 10)

        if as_of_cutoff_date:
            df = df[(df["signal_date"] <= eff_cut) & (df["entry_date"] <= eff_cut)].copy()
            if df.empty:
                continue
            if mask_post_cutoff_exits:
                post_m = df["exit_date"] > eff_cut
                if post_m.any():
                    df.loc[post_m, "exit_date"] = "9999-12-31"
                    if "ret" in df.columns:
                        df.loc[post_m, "ret"] = np.nan

        if "score_pct" in df.columns and pd.to_numeric(df["score_pct"], errors="coerce").notna().all():
            df["_score_pct"] = np.clip(pd.to_numeric(df["score_pct"], errors="coerce").to_numpy(np.float64), 0.0, 100.0)
        else:
            raw_sc_col = next((c for c in ("score", "s1_v41_burst_score", "s3_score", "rank_score") if c in df.columns), None)
            if raw_sc_col:
                df["_score_pct"] = _compute_causal_score_pct(df, raw_sc_col)
            else:
                leg_s = df["leg"].astype(str) if "leg" in df.columns else pd.Series([""] * len(df))
                af_s = pd.to_numeric(df.get("alloc_frac", 0.5), errors="coerce").fillna(0.5)
                df["_score_pct"] = np.where((leg_s.str.contains("Burst", case=False)) | (af_s >= 0.7), 90.0, 80.0)

        if "alloc_frac" not in df.columns:
            df["alloc_frac"] = 0.5
        if "ret_30bps" not in df.columns:
            df["ret_30bps"] = pd.to_numeric(df.get("ret", np.nan), errors="coerce")
        if "reason" not in df.columns:
            df["reason"] = "STRATEGY_EXIT"
        if "name" not in df.columns:
            df["name"] = df["ticker"]

        for (sd, ed, tk), grp in df.groupby(["signal_date", "entry_date", "ticker"], sort=True):
            g = grp.sort_values("exit_date").reset_index(drop=True)
            c6 = str(g["code"].iloc[0])
            sw1, sw2, sup = sw_lookup(c6, str(sd))
            if sw2 == "未知" and "sw2" in g.columns and pd.notna(g["sw2"].iloc[0]):
                sw2 = str(g["sw2"].iloc[0])
            if sw1 == "未知" and "sw1" in g.columns and pd.notna(g["sw1"].iloc[0]):
                sw1 = str(g["sw1"].iloc[0])
                sup = SW1_TO_SUPER.get(sw1, sup)

            tot_af = float(pd.to_numeric(g["alloc_frac"], errors="coerce").fillna(0.5).sum())
            uniq_exits = sorted(g["exit_date"].astype(str).unique().tolist())
            if "partial_exit_date" in g.columns and pd.notna(g["partial_exit_date"].iloc[0]) and str(g["partial_exit_date"].iloc[0]).strip():
                p_xd = str(g["partial_exit_date"].iloc[0])[:10]
                p_rat = float(g.get("partial_exit_ratio", pd.Series([0.5])).iloc[0] or 0.5)
                final_xd = uniq_exits[-1]
            elif len(uniq_exits) >= 2:
                p_xd = uniq_exits[0]
                first_af = float(pd.to_numeric(g.loc[g["exit_date"] == p_xd, "alloc_frac"], errors="coerce").fillna(0.0).sum())
                p_rat = round(min(0.95, max(0.05, first_af / max(tot_af, 1e-9))), 6)
                final_xd = uniq_exits[-1]
            else:
                p_xd = ""
                p_rat = 0.0
                final_xd = uniq_exits[0]

            # Blended input ret_30bps for diagnostic reference
            r_vals = pd.to_numeric(g["ret_30bps"], errors="coerce").to_numpy(np.float64)
            w_vals = pd.to_numeric(g["alloc_frac"], errors="coerce").fillna(0.5).to_numpy(np.float64)
            ok_r = np.isfinite(r_vals)
            ref_ret = float(np.sum(r_vals[ok_r] * w_vals[ok_r]) / max(np.sum(w_vals[ok_r]), 1e-9)) if ok_r.any() else np.nan

            merged_rows.append({
                "strategy_id": sid,
                "signal_date": str(sd),
                "entry_date": str(ed),
                "exit_date": final_xd,
                "partial_exit_date": p_xd,
                "partial_exit_ratio": p_rat,
                "code": c6,
                "ticker": str(tk),
                "name": str(g["name"].iloc[0]),
                "score_pct": float(g["_score_pct"].max()),
                "sw1": sw1,
                "sw2": sw2,
                "super_sector": sup,
                "input_alloc_frac": round(tot_af, 4),
                "ret_30bps": round(ref_ret, 6) if np.isfinite(ref_ret) else np.nan,
                "reason": str(g["reason"].iloc[-1]),
            })

    out = pd.DataFrame(merged_rows)
    if not out.empty:
        out = out.sort_values(["entry_date", "signal_date", "strategy_id", "ticker"]).reset_index(drop=True)
    return out


def _compute_net_ret(entry_ao: float, exit_ao: float, buy_cost: float, sell_cost: float) -> float:
    return (exit_ao * (1.0 - sell_cost)) / (entry_ao * (1.0 + buy_cost)) - 1.0


def _build_mtm_series_exact(
    cal_dates: np.ndarray,
    c300_o: np.ndarray,
    c300_c: np.ndarray,
    tr_df: pd.DataFrame,
    open_positions: list[dict[str, Any]],
    by_ticker: dict[str, dict[str, Any]],
    buy_cost: float,
    sell_cost: float,
) -> pd.DataFrame:
    """
    Build daily MTM series strictly matching v4_universal_double_audit.build_daily_mtm_series
    for closed trades, while marking still-open positions at adj_close without premature exit fee
    so <= cutoff truncation yields exact 0.0 diff against full run!
    """
    T = len(cal_dates)
    d_to_i = {str(d): i for i, d in enumerate(cal_dates)}
    last_cal = str(cal_dates[-1])
    daily_alloc = np.zeros(T, dtype=np.float64)
    daily_pnl = np.zeros(T, dtype=np.float64)

    all_legs = []
    if not tr_df.empty:
        for r in tr_df.itertuples(index=False):
            all_legs.append((str(r.ticker), str(r.entry_date), str(r.exit_date), float(r.alloc_frac), str(r.reason), True))
    for p in open_positions:
        all_legs.append((str(p["ticker"]), str(p["entry_date"]), last_cal, float(p["alloc_frac"]), "OPEN_ACTIVE", False))

    for tk, ed, xd, af, rsn, is_closed in all_legs:
        gd = by_ticker.get(tk)
        if gd is None:
            continue
        k_e = gd["d_to_i"].get(ed)
        if k_e is None or ed not in d_to_i:
            continue
        is_eod_open = rsn in ("EOD_OPEN", "DELIST_END")
        xd_eff = min(xd, last_cal)
        entry_px = float(gd["adj_open"][k_e]) * (1.0 + buy_cost)
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue
        prev_val = entry_px
        g_dates, g_ao, g_ac = gd["d"], gd["adj_open"], gd["adj_close"]
        k = k_e
        while k < len(g_dates):
            ds = str(g_dates[k])
            if ds > xd_eff:
                break
            i_d = d_to_i.get(ds)
            if i_d is not None:
                if is_closed and ds == xd_eff and not is_eod_open and xd <= last_cal:
                    px_now = float(g_ao[k]) * (1.0 - sell_cost)
                    daily_pnl[i_d] += af * (px_now / max(prev_val, 1e-12) - 1.0)
                    daily_alloc[i_d] += af
                    break
                else:
                    px_c = float(g_ac[k])
                    if is_closed and ds == xd_eff and is_eod_open:
                        px_c *= (1.0 - sell_cost)
                    daily_pnl[i_d] += af * (px_c / max(prev_val, 1e-12) - 1.0)
                    daily_alloc[i_d] += af
                    prev_val = px_c
            k += 1

    scale = np.where(daily_alloc > 1.001, 1.0 / np.maximum(daily_alloc, 1.0), 1.0)
    port_ret = daily_pnl * scale
    c300_ret = np.zeros(T, dtype=np.float64)
    c300_ret[0] = c300_c[0] / max(c300_o[0], 1e-9) - 1.0
    c300_ret[1:] = c300_c[1:] / np.maximum(c300_c[:-1], 1e-9) - 1.0
    return pd.DataFrame({
        "date": cal_dates,
        "port_ret": port_ret,
        "nav": np.cumprod(1.0 + port_ret),
        "alloc": np.minimum(daily_alloc, 1.0),
        "csi300_ret": c300_ret,
        "csi300_nav": np.cumprod(1.0 + c300_ret),
    })


def _priority_rank_map(priority_mode: str, state_5: str) -> dict[str, int]:
    pm = str(priority_mode).upper()
    if pm == "DYNAMIC_5STATE":
        order = FIVE_STATE_PRIORITY.get(state_5, ["S2", "S3", "S1"])
        return {s: i for i, s in enumerate(order)}
    if ">" in pm:
        parts = [x.strip() for x in pm.split(">") if x.strip()]
        return {s: i for i, s in enumerate(parts)}
    return {"S1": 0, "S2": 1, "S3": 2}


def compute_portfolio_metrics(mtm_df: pd.DataFrame, trades_df: pd.DataFrame, base_bps: int = 30) -> dict[str, Any]:
    if mtm_df.empty:
        return {}
    pr = mtm_df["port_ret"].to_numpy(np.float64)
    cr = mtm_df["csi300_ret"].to_numpy(np.float64)
    nav = mtm_df["nav"].to_numpy(np.float64)
    c_nav = mtm_df["csi300_nav"].to_numpy(np.float64)
    tot_ret = float(nav[-1] - 1.0) * 100.0
    csi_ret = float(c_nav[-1] - 1.0) * 100.0
    yrs = max(len(pr) / 243.0, 0.25)
    cagr = (float(nav[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav[-1] > 0 else -100.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], nav)))
    mdd = float(np.min(np.concatenate(([1.0], nav)) / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else 0.0
    sd = float(np.std(pr))
    sharpe = round((float(np.mean(pr)) / sd) * np.sqrt(243.0), 2) if sd > 1e-9 else 0.0

    r_col = f"ret_{base_bps}bps" if f"ret_{base_bps}bps" in trades_df.columns else "ret"
    r_arr = trades_df[r_col].to_numpy(np.float64) if not trades_df.empty else np.array([])
    wr = round(float(np.mean(r_arr > 0) * 100.0), 1) if len(r_arr) else None
    wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
    pl = round(float(np.mean(wins)) / abs(float(np.mean(losses))), 2) if (len(wins) and len(losses) and abs(float(np.mean(losses))) > 1e-9) else None

    by_strat = {}
    if not trades_df.empty and "strategy_id" in trades_df.columns:
        for sid, grp in trades_df.groupby("strategy_id"):
            ra = grp[r_col].to_numpy(np.float64)
            by_strat[str(sid)] = {
                "n_legs": int(len(grp)),
                "wr_pct": round(float(np.mean(ra > 0) * 100.0), 1),
                "mean_ret_pct": round(float(np.mean(ra) * 100.0), 2),
                "sum_alloc_ret_pct": round(float(np.sum(ra * grp["alloc_frac"].to_numpy(np.float64)) * 100.0), 2),
            }
    return {
        "n_trade_legs": int(len(trades_df)),
        "ret_pct": round(tot_ret, 2),
        "csi300_ret_pct": round(csi_ret, 2),
        "excess_vs_csi300_pp": round(tot_ret - csi_ret, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": calmar,
        "sharpe": sharpe,
        "wr_pct": wr,
        "pl_ratio": pl,
        "avg_exposure_pct": round(float(mtm_df["alloc"].mean() * 100.0), 1),
        "by_strategy": by_strat,
    }


def simulate_portfolio(
    signals_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    kline_ctx: dict[str, Any],
    priority_mode: str = "DYNAMIC_5STATE",
    max_slots: int = 5,
    max_same_sw2: int = 1,
    max_same_super_sector: int = 2,
    anti_churn_gain_lock: float = 0.25,
    anti_churn_score_adv: float = 30.0,
    enable_cooling_valve: bool = True,
    exempt_s1_cooling_valve: bool = True,
    enable_s1_to_s3_upgrade: bool = True,
    base_bps: int = 30,
    config_id: str | None = None,
) -> dict[str, Any]:
    """
    Run multi-slot portfolio routing simulation over normalized S1/S2/S3 signals.
    Strictly causal: EOD t-1 state/valve governs t open execution.
    """
    assert max_slots >= 1, "max_slots must be >= 1"
    bc, sc = _cost_pair(base_bps)
    bc30, sc30 = _cost_pair(30)
    bc50, sc50 = _cost_pair(50)
    bc80, sc80 = _cost_pair(80)

    by_ticker = kline_ctx["by_ticker"]
    cal_dates = regime_df["date"].to_numpy("<U10")
    c300_o = regime_df["csi300_open"].to_numpy(np.float64)
    c300_c = regime_df["csi300_close"].to_numpy(np.float64)
    states = regime_df["state_5_eod"].to_numpy(object)
    valves = regime_df["valve_weight_eod"].to_numpy(np.float64)
    T = len(cal_dates)
    d_to_i = {str(d): i for i, d in enumerate(cal_dates)}
    last_cal = str(cal_dates[-1])

    sigs_by_entry: dict[str, list[dict[str, Any]]] = {}
    if not signals_df.empty:
        for row in signals_df.to_dict("records"):
            ed = str(row["entry_date"])
            if ed in d_to_i:
                sigs_by_entry.setdefault(ed, []).append(row)

    slot_w = 1.0 / float(max_slots)
    active: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    stats = {
        "s1_cooling_valve_bypassed_entries": 0,
        "s1_cooling_valve_bypassed_holds": 0,
        "non_s1_blocked_by_cooling_valve": 0,
        "non_s1_forced_exit_cooling_valve": 0,
        "blocked_by_sw2_cap": 0,
        "blocked_by_super_sector_cap": 0,
        "blocked_by_anti_churn_lock": 0,
        "waterfall_step3_s2_evictions": 0,
        "waterfall_step4_s3_evictions": 0,
        "partial_exits_executed": 0,
        "s1_to_s3_upgrades": 0,
        "skipped_full_locked": 0,
        "dt_deferred_exits": 0,
    }

    def _close_leg(pos: dict[str, Any], exit_d: str, exit_ao: float, close_af: float, rsn: str) -> dict[str, Any]:
        entry_ao = float(pos["entry_ao"])
        r_base = _compute_net_ret(entry_ao, exit_ao, bc, sc)
        r_30 = _compute_net_ret(entry_ao, exit_ao, bc30, sc30)
        r_50 = _compute_net_ret(entry_ao, exit_ao, bc50, sc50)
        r_80 = _compute_net_ret(entry_ao, exit_ao, bc80, sc80)
        e_tid = d_to_i[pos["entry_date"]]
        x_tid = d_to_i[exit_d]
        return {
            "config_id": config_id or f"INSTBETA_V4_{priority_mode}_S{max_slots}",
            "strategy_id": pos["strategy_id"],
            "origin_strategy": pos["origin_strategy"],
            "upgraded_from_s1": pos["upgraded_from_s1"],
            "signal_date": pos["signal_date"],
            "entry_date": pos["entry_date"],
            "exit_date": exit_d,
            "code": pos["code"],
            "ticker": pos["ticker"],
            "name": pos["name"],
            "sw1": pos["sw1"],
            "sw2": pos["sw2"],
            "super_sector": pos["super_sector"],
            "score_pct": round(float(pos["score_pct"]), 2),
            "hold_days": int(max(1, x_tid - e_tid)),
            "alloc_frac": round(float(close_af), 6),
            "ret": round(float(r_base), 8),
            "ret_30bps": round(float(r_30), 8),
            "ret_50bps": round(float(r_50), 8),
            "ret_80bps": round(float(r_80), 8),
            "reason": rsn,
            "dt_defer_days": int(pos["dt_defer_days"]),
        }

    for t in range(T):
        d_t = str(cal_dates[t])
        state_prev = str(states[t - 1]) if t > 0 else "S2_FAST_ROTATION"
        valve_prev = float(valves[t - 1]) if t > 0 else 1.0
        d_prev = str(cal_dates[t - 1]) if t > 0 else d_t

        # Update unrealized gain at EOD t-1 for held positions
        for pos in active:
            gd = by_ticker.get(pos["ticker"])
            k_p = gd["d_to_i"].get(d_prev) if gd else None
            if k_p is not None and np.isfinite(gd["adj_close"][k_p]) and pos["entry_ao"] > 0:
                pos["cur_gain_prev"] = float(gd["adj_close"][k_p]) / pos["entry_ao"] - 1.0
                ma20_v = float(gd["ma20"][k_p])
                pos["below_ma20_prev"] = bool(np.isfinite(ma20_v) and gd["adj_close"][k_p] < ma20_v * 0.97)
            else:
                pos["cur_gain_prev"] = 0.0
                pos["below_ma20_prev"] = False

        # Step 1 & 2: Scheduled exits, partial exits, and cooling valve Tier-0 forced exits at d_t open
        surviving: list[dict[str, Any]] = []
        for pos in active:
            tk = pos["ticker"]
            gd = by_ticker.get(tk)
            k_t = gd["d_to_i"].get(d_t) if gd else None
            can_sell = bool(gd is not None and k_t is not None and gd["sell_ok"][k_t] and np.isfinite(gd["adj_open"][k_t]) and gd["adj_open"][k_t] > 0)

            strategy_id = pos["strategy_id"]
            bypass_global_cooling_valve = False
            if strategy_id == "S1" and exempt_s1_cooling_valve:
                bypass_global_cooling_valve = True

            forced_rsn = None
            if d_t >= pos["exit_date"]:
                forced_rsn = pos["reason"]
            elif enable_cooling_valve and valve_prev == 0.0:
                if bypass_global_cooling_valve:
                    stats["s1_cooling_valve_bypassed_holds"] += 1
                elif strategy_id != "S3" or pos["cur_gain_prev"] < anti_churn_gain_lock or pos["below_ma20_prev"]:
                    forced_rsn = "COOLING_VALVE_TIER0_EXIT"

            if forced_rsn is not None:
                if can_sell:
                    if forced_rsn == "COOLING_VALVE_TIER0_EXIT":
                        stats["non_s1_forced_exit_cooling_valve"] += 1
                    closed_trades.append(_close_leg(pos, d_t, float(gd["adj_open"][k_t]), pos["alloc_frac"], forced_rsn))
                    continue
                else:
                    pos["dt_defer_days"] += 1
                    stats["dt_deferred_exits"] += 1
                    surviving.append(pos)
                    continue

            # Partial exit check (only before final exit_date)
            p_xd = pos.get("partial_exit_date", "")
            p_rat = float(pos.get("partial_exit_ratio", 0.0) or 0.0)
            if p_xd and (not pos["partial_done"]) and 0.0 < p_rat < 1.0 and d_t >= p_xd:
                if can_sell:
                    ex_af = round(pos["alloc_frac"] * p_rat, 6)
                    pos["alloc_frac"] = round(pos["alloc_frac"] - ex_af, 6)
                    pos["partial_done"] = True
                    stats["partial_exits_executed"] += 1
                    closed_trades.append(_close_leg(pos, d_t, float(gd["adj_open"][k_t]), ex_af, f"PARTIAL_{int(round(p_rat*100))}PCT|{pos['reason']}"))
                else:
                    pos["dt_defer_days"] += 1
                    stats["dt_deferred_exits"] += 1
            surviving.append(pos)
        active = surviving

        # Step 3: Case C Same-Ticker S1 -> S3 Upgrade Handoff (zero 30 bps churn)
        today_cands = list(sigs_by_entry.get(d_t, []))
        if enable_s1_to_s3_upgrade and today_cands:
            rem_cands = []
            for cand in today_cands:
                upgraded = False
                if cand["strategy_id"] == "S3":
                    for pos in active:
                        if pos["ticker"] == cand["ticker"] and pos["strategy_id"] == "S1" and pos["cur_gain_prev"] >= 0.05:
                            pos["strategy_id"] = "S3"
                            pos["upgraded_from_s1"] = True
                            pos["exit_date"] = max(pos["exit_date"], cand["exit_date"])
                            if cand.get("partial_exit_date"):
                                pos["partial_exit_date"] = cand["partial_exit_date"]
                                pos["partial_exit_ratio"] = cand["partial_exit_ratio"]
                                pos["partial_done"] = False
                            pos["score_pct"] = max(pos["score_pct"], cand["score_pct"])
                            pos["reason"] = f"S1_TO_S3_UPGRADE|{cand['reason']}"
                            stats["s1_to_s3_upgrades"] += 1
                            upgraded = True
                            break
                if not upgraded:
                    rem_cands.append(cand)
            today_cands = rem_cands

        # Step 4: Sort candidates by priority_mode
        if today_cands:
            if str(priority_mode).upper() == "SCORE_RANK":
                today_cands.sort(key=lambda c: (-float(c["score_pct"]), c["strategy_id"], c["ticker"]))
            else:
                pmap = _priority_rank_map(priority_mode, state_prev)
                today_cands.sort(key=lambda c: (pmap.get(c["strategy_id"], 99), -float(c["score_pct"]), c["ticker"]))

        # Step 5: Open new slots or execute 4-step waterfall + anti-churning lock
        for cand in today_cands:
            tk = cand["ticker"]
            if any(p["ticker"] == tk for p in active):
                continue
            gd = by_ticker.get(tk)
            k_t = gd["d_to_i"].get(d_t) if gd else None
            if gd is None or k_t is None or not np.isfinite(gd["adj_open"][k_t]) or gd["adj_open"][k_t] <= 0:
                continue
            entry_ao = float(gd["adj_open"][k_t])

            strategy_id = cand["strategy_id"]
            bypass_global_cooling_valve = False
            if strategy_id == "S1" and exempt_s1_cooling_valve:
                bypass_global_cooling_valve = True

            if enable_cooling_valve:
                if bypass_global_cooling_valve:
                    if valve_prev < 1.0:
                        stats["s1_cooling_valve_bypassed_entries"] += 1
                else:
                    if valve_prev == 0.0:
                        stats["non_s1_blocked_by_cooling_valve"] += 1
                        continue

            non_s1_w = sum(p["alloc_frac"] for p in active if p["strategy_id"] != "S1")
            non_s1_cap = valve_prev if (enable_cooling_valve and not bypass_global_cooling_valve) else 1.0
            if (not bypass_global_cooling_valve) and enable_cooling_valve and non_s1_w >= non_s1_cap - 1e-6:
                stats["non_s1_blocked_by_cooling_valve"] += 1
                continue

            entry_w = slot_w
            if (not bypass_global_cooling_valve) and enable_cooling_valve and valve_prev < 1.0:
                entry_w = min(slot_w, round(non_s1_cap - non_s1_w, 6))
                if entry_w < 0.5 * slot_w - 1e-6:
                    stats["non_s1_blocked_by_cooling_valve"] += 1
                    continue

            sw2_c = cand["sw2"]
            sup_c = cand["super_sector"]

            def _caps_ok(exclude_idx: int | None = None) -> tuple[bool, str]:
                rem_p = [p for idx_p, p in enumerate(active) if idx_p != exclude_idx]
                if sw2_c != "未知" and sum(1 for p in rem_p if p["sw2"] == sw2_c) >= max_same_sw2:
                    return False, "SW2"
                if sup_c != "OTHER" and sum(1 for p in rem_p if p["super_sector"] == sup_c) >= max_same_super_sector:
                    return False, "SUP"
                return True, ""

            if len(active) < max_slots:
                ok_cap, why_cap = _caps_ok()
                if not ok_cap:
                    if why_cap == "SW2":
                        stats["blocked_by_sw2_cap"] += 1
                    else:
                        stats["blocked_by_super_sector_cap"] += 1
                    continue
                total_w = sum(p["alloc_frac"] for p in active)
                entry_w = min(entry_w, round(1.0 - total_w, 6))
                if entry_w <= 1e-6:
                    continue
                active.append({
                    **cand, "origin_strategy": strategy_id, "upgraded_from_s1": False,
                    "entry_ao": entry_ao, "alloc_frac": entry_w, "partial_done": False,
                    "dt_defer_days": 0, "cur_gain_prev": 0.0,
                })
            else:
                # Full slots -> 4-step Capital Sourcing Waterfall + Anti-Churning Gate
                best_evict = None
                churn_blocked = False
                for step_strat, gain_cap in (("S2", 0.10), ("S3", 0.05)):
                    cands_ev = []
                    for idx_p, p in enumerate(active):
                        if p["strategy_id"] != step_strat:
                            continue
                        if p["cur_gain_prev"] >= anti_churn_gain_lock or (float(cand["score_pct"]) - float(p["score_pct"])) < anti_churn_score_adv:
                            churn_blocked = True
                            continue
                        if p["cur_gain_prev"] >= gain_cap:
                            continue
                        ok_c, _ = _caps_ok(exclude_idx=idx_p)
                        if not ok_c:
                            continue
                        gd_h = by_ticker.get(p["ticker"])
                        kh_t = gd_h["d_to_i"].get(d_t) if gd_h else None
                        if gd_h is not None and kh_t is not None and gd_h["sell_ok"][kh_t] and np.isfinite(gd_h["adj_open"][kh_t]):
                            cands_ev.append((p["cur_gain_prev"], -(t - d_to_i[p["entry_date"]]), idx_p, float(gd_h["adj_open"][kh_t])))
                    if cands_ev:
                        cands_ev.sort()
                        best_evict = (step_strat, cands_ev[0][2], cands_ev[0][3])
                        break

                if best_evict is not None:
                    step_s, ev_idx, ev_ao = best_evict
                    ev_pos = active.pop(ev_idx)
                    if step_s == "S2":
                        stats["waterfall_step3_s2_evictions"] += 1
                    else:
                        stats["waterfall_step4_s3_evictions"] += 1
                    closed_trades.append(_close_leg(ev_pos, d_t, ev_ao, ev_pos["alloc_frac"], f"WATERFALL_SWAP_FOR_{strategy_id}"))
                    total_w = sum(p["alloc_frac"] for p in active)
                    eff_w = min(entry_w, round(1.0 - total_w, 6))
                    active.append({
                        **cand, "origin_strategy": strategy_id, "upgraded_from_s1": False,
                        "entry_ao": entry_ao, "alloc_frac": eff_w, "partial_done": False,
                        "dt_defer_days": 0, "cur_gain_prev": 0.0,
                    })
                else:
                    if churn_blocked:
                        stats["blocked_by_anti_churn_lock"] += 1
                    stats["skipped_full_locked"] += 1

    tr_df = pd.DataFrame(closed_trades)
    mtm_df = _build_mtm_series_exact(cal_dates, c300_o, c300_c, tr_df, active, by_ticker, bc, sc)
    metrics = compute_portfolio_metrics(mtm_df, tr_df, base_bps=base_bps)
    open_snapshot = [
        {"ticker": p["ticker"], "strategy_id": p["strategy_id"], "entry_date": p["entry_date"], "alloc_frac": p["alloc_frac"], "sw2": p["sw2"]}
        for p in sorted(active, key=lambda x: (x["entry_date"], x["ticker"]))
    ]
    return {
        "priority_mode": priority_mode,
        "max_slots": max_slots,
        "exempt_s1_cooling_valve": exempt_s1_cooling_valve,
        "metrics": metrics,
        "conflict_stats": stats,
        "trades_df": tr_df,
        "daily_nav_df": mtm_df,
        "open_positions_eod": open_snapshot,
    }


def run_priority_tournament(
    signals_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    kline_ctx: dict[str, Any],
    max_slots: int = 5,
    base_bps: int = 30,
) -> dict[str, Any]:
    """
    Run all 6 static permutations (3-way) or S1>S2 / S2>S1 / SCORE_RANK (2-way) vs DYNAMIC_5STATE,
    plus an explicit ablation checking S1 Cooling-Valve Exemption.
    """
    strats_present = sorted(signals_df["strategy_id"].unique().tolist()) if not signals_df.empty else ["S1", "S2"]
    if len(strats_present) >= 3:
        perms = [">".join(p) for p in itertools.permutations(["S1", "S2", "S3"])]
        modes = perms + ["SCORE_RANK", "DYNAMIC_5STATE"]
    else:
        modes = ["S1>S2", "S2>S1", "SCORE_RANK", "DYNAMIC_5STATE"]

    runs: dict[str, Any] = {}
    table: list[dict[str, Any]] = []
    for md in modes:
        res = simulate_portfolio(signals_df, regime_df, kline_ctx, priority_mode=md, max_slots=max_slots, base_bps=base_bps)
        runs[md] = res
        table.append({"priority_mode": md, **res["metrics"], "conflict_stats": res["conflict_stats"]})

    # S1 Cooling Valve exemption ablation
    no_exempt = simulate_portfolio(
        signals_df, regime_df, kline_ctx, priority_mode="DYNAMIC_5STATE",
        max_slots=max_slots, exempt_s1_cooling_valve=False, base_bps=base_bps,
    )
    dyn_ret = runs["DYNAMIC_5STATE"]["metrics"].get("ret_pct", 0.0)
    no_ex_ret = no_exempt["metrics"].get("ret_pct", 0.0)
    return {
        "strategies_present": strats_present,
        "max_slots": max_slots,
        "comparison_table": table,
        "runs": runs,
        "s1_valve_exemption_ablation": {
            "with_s1_exemption": runs["DYNAMIC_5STATE"]["metrics"],
            "without_s1_exemption": no_exempt["metrics"],
            "delta_ret_pp": round(dyn_ret - no_ex_ret, 2),
        },
    }


def run_20241231_truncation_proof(
    strategy_inputs: dict[str, str | Path | None],
    config_filters: dict[str, str] | None,
    full_run: dict[str, Any],
    priority_mode: str = "DYNAMIC_5STATE",
    max_slots: int = 5,
    base_bps: int = 30,
) -> dict[str, Any]:
    """
    Launch an independent child subprocess physically truncated to <= 2024-12-31
    (with post-2024-12-31 exits/returns wiped) and prove max_abs_diff == 0.0 & trade_mismatches == 0.
    """
    import subprocess
    cutoff = "2024-12-31"
    tmp_dir = Path("/tmp/instbeta_v4_router_trunc2024")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_spec = {k: (str(v) if v is not None else None) for k, v in strategy_inputs.items()}
    spec_path = tmp_dir / "trunc_spec.json"
    spec_path.write_text(json.dumps({
        "strategy_inputs": in_spec,
        "config_filters": config_filters or {},
        "priority_mode": priority_mode,
        "max_slots": max_slots,
        "base_bps": base_bps,
        "cutoff": cutoff,
    }), encoding="utf-8")

    child_code = f"""
import json, sys, resource
from pathlib import Path
sys.path.insert(0, {str(LIVE_DIR)!r})
import instbeta_v4_portfolio_router as R

spec = json.loads(Path({str(spec_path)!r}).read_text())
cut = spec['cutoff']
sw_lk = R.load_causal_sw_lookup(as_of_cutoff_date=cut)
reg = R.build_daily_regime_and_valve(as_of_cutoff_date=cut)
sigs = R.normalize_strategy_signals(
    spec['strategy_inputs'], sw_lk, config_filters=spec['config_filters'],
    as_of_cutoff_date=cut, mask_post_cutoff_exits=True,
)
tks = set(sigs['ticker'].unique()) if not sigs.empty else set()
kctx = R.load_kline_context(tks, as_of_cutoff_date=cut)
res = R.simulate_portfolio(
    sigs, reg, kctx, priority_mode=spec['priority_mode'],
    max_slots=spec['max_slots'], base_bps=spec['base_bps'],
)
res['trades_df'].to_parquet(Path({str(tmp_dir / 'tr_trunc.parquet')!r}), index=False)
res['daily_nav_df'].to_parquet(Path({str(tmp_dir / 'nav_trunc.parquet')!r}), index=False)
Path({str(tmp_dir / 'open_trunc.json')!r}).write_text(json.dumps({{
    'open_positions_eod': res['open_positions_eod'],
    'n_days': int(len(res['daily_nav_df'])),
    'end_date': str(res['daily_nav_df']['date'].iloc[-1]),
    'child_peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1),
}}, ensure_ascii=False))
"""
    try:
        subprocess.run(["/opt/homebrew/opt/python@3.13/bin/python3.13", "-c", child_code], check=True)
        nav_tr = pd.read_parquet(tmp_dir / "nav_trunc.parquet")
        tr_tr = pd.read_parquet(tmp_dir / "tr_trunc.parquet")
        meta_tr = json.loads((tmp_dir / "open_trunc.json").read_text())

        nav_full = full_run["daily_nav_df"]
        nav_f_sub = nav_full[nav_full["date"] <= cutoff].reset_index(drop=True)
        assert len(nav_f_sub) == len(nav_tr), f"Length mismatch: {len(nav_f_sub)} vs {len(nav_tr)}"
        max_nav_diff = float(np.max(np.abs(nav_f_sub["nav"].to_numpy(np.float64) - nav_tr["nav"].to_numpy(np.float64))))
        max_ret_diff = float(np.max(np.abs(nav_f_sub["port_ret"].to_numpy(np.float64) - nav_tr["port_ret"].to_numpy(np.float64))))

        tr_full = full_run["trades_df"]
        f_closed = tr_full[tr_full["exit_date"] <= cutoff].sort_values(["entry_date", "exit_date", "ticker", "strategy_id"]).reset_index(drop=True)
        t_closed = tr_tr[tr_tr["exit_date"] <= cutoff].sort_values(["entry_date", "exit_date", "ticker", "strategy_id"]).reset_index(drop=True)
        trade_mm = 0
        max_tr_ret_diff = 0.0
        if len(f_closed) != len(t_closed):
            trade_mm += abs(len(f_closed) - len(t_closed))
        else:
            for col in ("strategy_id", "signal_date", "entry_date", "exit_date", "ticker", "reason", "alloc_frac"):
                if not f_closed[col].equals(t_closed[col]):
                    trade_mm += int((f_closed[col] != t_closed[col]).sum())
            if not f_closed.empty:
                max_tr_ret_diff = float(np.max(np.abs(f_closed["ret"].to_numpy(np.float64) - t_closed["ret"].to_numpy(np.float64))))
                if max_tr_ret_diff > 0.0:
                    trade_mm += 1

        # Also check still-open slots as of 2024-12-31 in full run vs truncated run
        f_open_24 = tr_full[(tr_full["entry_date"] <= cutoff) & (tr_full["exit_date"] > cutoff)]
        f_open_set = sorted(
            (str(r.ticker), str(r.strategy_id), str(r.entry_date))
            for r in f_open_24.drop_duplicates(["ticker", "strategy_id", "entry_date"]).itertuples(index=False)
        )
        t_open_set = sorted(
            (str(x["ticker"]), str(x["strategy_id"]), str(x["entry_date"]))
            for x in meta_tr["open_positions_eod"]
        )
        slot_mm = 0 if f_open_set == t_open_set else max(1, abs(len(f_open_set) - len(t_open_set)))

        ok = (max_nav_diff == 0.0) and (max_ret_diff == 0.0) and (max_tr_ret_diff == 0.0) and (trade_mm == 0) and (slot_mm == 0)
        return {
            "cutoff_date": cutoff,
            "n_trunc_days": int(meta_tr["n_days"]),
            "trunc_end_date": meta_tr["end_date"],
            "closed_trades_le_cutoff_full": int(len(f_closed)),
            "closed_trades_le_cutoff_trunc": int(len(t_closed)),
            "open_slots_at_cutoff": len(t_open_set),
            "max_abs_diff": max_nav_diff,
            "max_abs_nav_diff": max_nav_diff,
            "max_abs_daily_ret_diff": max_ret_diff,
            "max_closed_trade_ret_diff": max_tr_ret_diff,
            "trade_mismatches": int(trade_mm),
            "slot_mismatches": int(slot_mm),
            "child_peak_rss_mb": meta_tr["child_peak_rss_mb"],
            "status": "PASS" if ok else "FAIL",
        }
    finally:
        for fn in ("trunc_spec.json", "tr_trunc.parquet", "nav_trunc.parquet", "open_trunc.json"):
            (tmp_dir / fn).unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except Exception:
            pass


def run_synthetic_3way_unit_test(kline_ctx: dict[str, Any], regime_df: pd.DataFrame, sw_lookup) -> dict[str, Any]:
    """Verify 3-strategy (S1 + S2 + synthetic S3) 6-permutation tournament & S1->S3 upgrade handoff."""
    # Construct synthetic S3 signals including an exact S1->S3 same-ticker upgrade on 688037.SH (2023-01-17 S1 -> 2023-01-30 S3)
    s1_p = REFINERY / "s1_policy_bottom/s1_v41_double_audit_final/s1_v41_final_trades_10y.csv"
    s2_p = REFINERY / "s2_subbeta_rotation/a2_w2_frontier/s2_a2_w2_champion_trades.csv"
    s3_syn = pd.DataFrame([
        {"signal_date": "2023-01-20", "entry_date": "2023-01-30", "exit_date": "2023-04-20", "ticker": "688037.SH", "score": 95.0, "alloc_frac": 0.5, "reason": "S3_SYN_UPGRADE"},
        {"signal_date": "2021-05-25", "entry_date": "2021-05-26", "exit_date": "2021-07-20", "ticker": "601012.SH", "score": 88.0, "alloc_frac": 0.5, "reason": "S3_SYN_CONFLICT"},
        {"signal_date": "2024-09-20", "entry_date": "2024-09-23", "exit_date": "2024-11-20", "ticker": "300750.SZ", "score": 92.0, "alloc_frac": 0.5, "reason": "S3_SYN_LEADER"},
    ])
    # Ensure 300750.SZ K-line loaded if needed
    need_tks = {"688037.SH", "601012.SH", "300750.SZ"} - set(kline_ctx["by_ticker"].keys())
    if need_tks:
        extra = load_kline_context(need_tks)
        kline_ctx["by_ticker"].update(extra["by_ticker"])
    sigs_3w = normalize_strategy_signals(
        {"S1": s1_p, "S2": s2_p, "S3": s3_syn}, sw_lookup,
        config_filters={"S2": "S2_DR40_SHDA_x_BSTB"},
    )
    tourn_3w = run_priority_tournament(sigs_3w, regime_df, kline_ctx, max_slots=5)
    dyn3 = tourn_3w["runs"]["DYNAMIC_5STATE"]
    upgraded_rows = dyn3["trades_df"][dyn3["trades_df"]["upgraded_from_s1"] == True]
    return {
        "n_modes_tested": len(tourn_3w["comparison_table"]),
        "modes": [r["priority_mode"] for r in tourn_3w["comparison_table"]],
        "s1_to_s3_upgrades_cnt": int(dyn3["conflict_stats"]["s1_to_s3_upgrades"]),
        "upgraded_example": upgraded_rows[["ticker", "origin_strategy", "strategy_id", "entry_date", "exit_date", "ret", "reason"]].to_dict("records"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V4 Three-Strategy Multi-Slot Portfolio Router")
    ap.add_argument("--s1", default=str(REFINERY / "s1_policy_bottom/s1_v41_double_audit_final/s1_v41_final_trades_10y.csv"))
    ap.add_argument("--s2", default=str(REFINERY / "s2_subbeta_rotation/a2_w2_frontier/s2_a2_w2_champion_trades.csv"))
    ap.add_argument("--s2-config", default="S2_DR40_SHDA_x_BSTB")
    ap.add_argument("--s3", default="")
    ap.add_argument("--max-slots", type=int, default=5)
    ap.add_argument("--priority", default="DYNAMIC_5STATE")
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--out-trades", default="")
    ap.add_argument("--out-nav", default="")
    ap.add_argument("--tournament", action="store_true")
    args = ap.parse_args()

    cut = args.cutoff or None
    sw_lk = load_causal_sw_lookup(cut)
    reg = build_daily_regime_and_valve(cut)
    inputs = {"S1": args.s1 or None, "S2": args.s2 or None, "S3": args.s3 or None}
    sigs = normalize_strategy_signals(inputs, sw_lk, config_filters={"S2": args.s2_config}, as_of_cutoff_date=cut)
    tks = set(sigs["ticker"].unique()) if not sigs.empty else set()
    kctx = load_kline_context(tks, cut)

    if args.tournament:
        res_t = run_priority_tournament(sigs, reg, kctx, max_slots=args.max_slots)
        print(json.dumps(res_t["comparison_table"], ensure_ascii=False, indent=2))
        run_out = res_t["runs"][args.priority]
    else:
        run_out = simulate_portfolio(sigs, reg, kctx, priority_mode=args.priority, max_slots=args.max_slots)
        print(json.dumps({"metrics": run_out["metrics"], "conflict_stats": run_out["conflict_stats"]}, ensure_ascii=False, indent=2))

    if args.out_trades:
        p_t = assert_isolated_path(args.out_trades, write=True)
        run_out["trades_df"].to_csv(p_t, index=False, encoding="utf-8-sig")
    if args.out_nav:
        p_n = assert_isolated_path(args.out_nav, write=True)
        run_out["daily_nav_df"].to_parquet(p_n, index=False)


if __name__ == "__main__":
    main()
