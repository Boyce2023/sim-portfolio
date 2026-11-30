#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 11 Task 11B: Cross-Strategy Relay, 5-State Objective PIT Regime, and Conflict-Day Priority Engine.
HARD CONSTRAINTS:
- NEVER import akshare or yfinance
- Any SQLite read MUST use mode=ro (uri=True)
- Peak RSS < 2.0 GB (streaming parquet batches + float32/bool compact matrices)
- STRICT PIT ZERO-LOOKAHEAD:
  * 2016-2024 Train ONLY (t + H <= 2024-12-31 for forward stats)
  * 2025-2026 Blind Check ONLY (non-tuned verification)
  * adj_open / adj_close = raw / qfq_factor from a_daily + a_delisted_daily
  * isST == 0, 30 bps round-trip friction (15 bps per side), zero D8 sell-side ratings/targets
  * Three statements true single-quarter _q on NOTICE_DATE <= T
  * Preannounce filtered on PREDICT_FINANCE == '归属于上市公司股东的净利润'
  * Xueqiu strictly created_time_str <= T 15:00:00
  * SW causal start_date <= T <= end_date
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import resource
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
S2_REG_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
MW_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
S1_TRADES_CSV = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_trades_10y.csv"
S2_TRADES_CSV = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w2_frontier/s2_a2_w2_champion_trades.csv"
XQ_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"

OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave11_s3_exit_and_relay"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "log_task11b_relay_5state.log"

COST_BUY = 0.0015
COST_SELL = 0.0015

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

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
    "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
    "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}

_log_fh = None

def get_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)

def log(msg: str) -> None:
    global _log_fh
    if _log_fh is None:
        _log_fh = open(LOG_PATH, "w", encoding="utf-8")
    line = f"[{time.strftime('%H:%M:%S')} | RSS={get_rss_mb():.1f}MB] {msg}"
    print(line, flush=True)
    _log_fh.write(line + "\n")
    _log_fh.flush()


def build_daily_regime_panel() -> pd.DataFrame:
    """
    Build strictly causal 5-state PIT regime table (evaluated EOD T -> executable T+1 open).
    Note: in S2_4STATE_REGIME, row `date = D` contains `*_t1` columns computed at EOD (D-1) for open D.
    In PB & W1B, row `date = D` contains EOD D values.
    We align everything on `sig_date = D` (EOD D known before D+1 open) -> `exec_date = D+1`!
    """
    log("Building 5-state PIT daily regime table (2016-01-04 .. 2026-11-27)...")
    pb = pd.read_parquet(PB_PARQ, columns=[
        "date", "csi300_open", "csi300_close", "csi300_cc_ret", "csi300_ma60",
        "pct_above_ma60", "mkt_amt_pct250", "mkt_amt_ratio20", "mkt_amt_jump_1d",
        "up_ratio", "ew_lvl", "ew_cc_ret", "ew_dd60", "v3_score_eod", "v3_score_live"
    ]).sort_values("date").reset_index(drop=True)

    w1b = pd.read_parquet(W1B_PARQ, columns=[
        "date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d",
        "pos_cluster_causal_10d", "w1b_bench_dd60_min5d", "w1b_v3_max5_eod_or_live"
    ]).sort_values("date").reset_index(drop=True)

    s2 = pd.read_parquet(S2_REG_PARQ, columns=[
        "date", "s2_state_t1", "s3_def_target_t1", "tmt_oversold_rebound_gate_t1",
        "tmt_ret5_t1", "tmt_ret10_t1", "tmt_ret20_t1", "tmt_ret60_t1",
        "tmt_amt_share_pct250_t1", "tmt_below_ma10_t1", "tmt_below_ma20_t1", "tmt_vol_stall_t1",
        "csi300_ab60_t1", "csi300_r60_t1", "all_a_ab60_ratio_t1", "all_a_ab20_ratio_t1",
        "sw2_amt_hhi_5d_t1", "sw2_top3_amt_share_5d_t1", "sw2_ret20_top3_jaccard_20d_t1",
        "sw2_ab20_ratio_t1", "w03_text_regime_t1", "pharma_antipolicy_veto_t1",
        "macro_stimulus_cons_flag_t1", "div_vs_pharma_10d_t1"
    ]).sort_values("date").reset_index(drop=True)

    # Shift S2 *_t1 columns backward by 1 row so row `T` carries EOD `T` values (same as PB/W1B)!
    s2_eod_cols = [c for c in s2.columns if c != "date"]
    s2_eod = s2.copy()
    for c in s2_eod_cols:
        s2_eod[c[:-3] if c.endswith("_t1") else c] = s2[c].shift(-1)
    s2_keep = ["date"] + [c[:-3] if c.endswith("_t1") else c for c in s2_eod_cols]
    s2_eod = s2_eod[s2_keep]

    # Backward merge_asof weekly waterpool strictly on entry_date <= T
    mw = pd.read_parquet(MW_PARQ, columns=[
        "entry_date", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m"
    ]).dropna(subset=["entry_date"]).sort_values("entry_date").reset_index(drop=True)
    mw["entry_date_dt"] = pd.to_datetime(mw["entry_date"])

    df = pb.merge(w1b, on="date", how="inner").merge(s2_eod, on="date", how="inner")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = pd.merge_asof(
        df.sort_values("date_dt"),
        mw[["entry_date_dt", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m"]].sort_values("entry_date_dt"),
        left_on="date_dt", right_on="entry_date_dt", direction="backward"
    )

    # Wave 10 derived features at EOD T
    df["ew_ma20"] = df["ew_lvl"].rolling(20, min_periods=10).mean()
    df["ew_ma60"] = df["ew_lvl"].rolling(60, min_periods=20).mean()
    df["ma60_3d_ma"] = df["pct_above_ma60"].rolling(3, min_periods=1).mean()
    df["amt_3d_ma"] = df["mkt_amt_pct250"].rolling(3, min_periods=1).mean()
    df["csi_ret5d"] = df["csi300_close"] / df["csi300_close"].shift(5) - 1.0

    # Wave 10 3-tier cooling valve + Fast Re-Entry Override (strictly causal EOD T)
    n = len(df)
    p_low, p_mid, amt_cut, wp3m_cut = 0.25, 0.35, 0.25, -0.35
    ovr_ttl, min_hold = 10, 3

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

    # S1 raw trigger at EOD T: requires OVERSOLD market + Acute Policy/NT Rescue + Volume/Index Thrust
    ew_dd60 = df["ew_dd60"].fillna(0.0).to_numpy()
    amtj1 = df["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    upr = df["up_ratio"].fillna(0.5).to_numpy()
    mkt_oversold = (dd60_m5 <= -0.06) | (pct60 <= 0.28) | (ew_dd60 <= -0.06)
    vol_or_thrust = (amtr20 >= 1.15) | (amtj1 >= 1.25) | (c3r1 >= 0.02) | (upr >= 0.75)
    fast_ovr_trig = (
        (((hr1 >= 1) | (sr5 >= 1)) & ((v3e >= 65) | (c3r1 >= 0.02)) & vol_or_thrust)
        | ((v3e >= 70) & (c3r1 >= 0.015))
    )
    f6_16_trig = (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr1 >= 1) | (v3m5 >= 65))
    s1_raw_trig = mkt_oversold & (fast_ovr_trig | f6_16_trig)

    valve_w = np.ones(n, dtype=np.float64)
    in_s1_burst = np.zeros(n, dtype=bool)
    cur_tier = 2  # 2->100%, 1->50%, 0->0%
    hold_cnt = 10
    ovr_rem = 0
    burst_rem = 0

    for i in range(n):
        t0_cond = (pct60[i] < p_low) and (amt3[i] < amt_cut) and ((ew[i] < ew60[i]) or (c3[i] < c3m60[i])) and ((g2[i] == 1) or (wp3m[i] < wp3m_cut))
        t1_cond = (ma60_3[i] < p_mid) and (ew[i] < ew60[i]) and ((amt3[i] < amt_cut) or (g2[i] == 1)) and (not t0_cond)
        rec_cond = (pct60[i] >= p_mid) or ((amt250[i] >= 0.45) and (ew[i] > ew20[i]))

        if s1_raw_trig[i]:
            ovr_rem = ovr_ttl
            burst_rem = 10  # 10-trading-day S1 policy burst window (matches empirical D0-10 alpha)

        if t0_cond:
            cur_tier = 0
            hold_cnt = 1
        elif t1_cond and (cur_tier != 0 or hold_cnt >= min_hold):
            cur_tier = 1
            hold_cnt = 1
        elif cur_tier in (0, 1):
            if rec_cond and hold_cnt >= min_hold:
                cur_tier = 2
                hold_cnt = 1
            else:
                hold_cnt += 1
        else:
            hold_cnt += 1

        base_w = 1.0 if cur_tier == 2 else (0.5 if cur_tier == 1 else 0.0)
        if ovr_rem > 0:
            up_full = ((amt250[i] >= 0.50) and ((pct60[i] >= p_low) or (c3r5[i] > 0.015))) or (pct60[i] >= p_mid)
            eff_w = 1.0 if up_full else max(base_w, 0.5)
            ovr_rem -= 1
        else:
            eff_w = base_w

        valve_w[i] = eff_w

        # S1 Burst window: lasts 10 trading days post-trigger (D0-10 peak alpha)
        if burst_rem > 0:
            in_s1_burst[i] = True
            burst_rem -= 1

    df["valve_weight_eod"] = valve_w
    df["s1_raw_trig_eod"] = s1_raw_trig
    df["s1_burst_window_eod"] = in_s1_burst

    # Mutually exclusive 5-State Objective Classifier at EOD T (for T+1 execution)
    s2_raw = df["s2_state"].fillna("STATE_2_FAST_ROTATION").to_numpy()
    s5_bear = (~in_s1_burst) & ((valve_w == 0.0) | (s2_raw == "STATE_4_BEAR_FREEZE_CASH"))
    s4_def = (~in_s1_burst) & (~s5_bear) & (s2_raw == "STATE_3_TECH_EARLY_BREAK_DEFENSE")
    s3_unip = (~in_s1_burst) & (~s5_bear) & (~s4_def) & (s2_raw == "STATE_1_UNIPOLAR_MAINLINE")
    # Remaining active non-bear days -> S2_FAST_ROTATION
    state5 = np.where(
        in_s1_burst, "S1_POLICY_BURST",
        np.where(
            s5_bear, "S5_BEAR_COOLOFF",
            np.where(
                s4_def, "S4_TECH_DEFENSIVE_PHARMA",
                np.where(s3_unip, "S3_UNIPOLAR_MAINTREND", "S2_FAST_ROTATION")
            )
        )
    )
    df["state_5_eod"] = state5
    df["tmt_oversold_rebound_eod"] = (df["tmt_ret20"].fillna(0.0) < -0.08).astype(int)
    # Forward CSI300 / EW returns (T+1 open -> T+1+H open approximated or close->close)
    for H in (5, 10, 20):
        df[f"csi_fwd_{H}d"] = df["csi300_open"].shift(-(H + 1)) / df["csi300_open"].shift(-1) - 1.0
        df[f"ew_fwd_{H}d"] = df["ew_lvl"].shift(-H) / df["ew_lvl"] - 1.0

    return df


def build_mmap_cache(cache_dir: Path):
    """Build compact PIT cache in sequential memory-isolated steps (<1.3 GB Peak RSS)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_lo = pd.Timestamp("2015-06-01")
    t_hi = pd.Timestamp("2026-11-27")
    date_set, ticker_set = set(), set()

    for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fname)
        for batch in pf.iter_batches(batch_size=100_000, columns=["date", "ticker"]):
            bdf = batch.to_pandas()
            bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
            if not bdf.empty:
                date_set.update(bdf["date"].dt.strftime("%Y-%m-%d").unique().tolist())
                ticker_set.update(bdf["ticker"].unique().tolist())
        del pf
        pa.default_memory_pool().release_unused()

    valid_prefixes_10 = ("000", "001", "002", "003", "600", "601", "603", "605")
    valid_prefixes_20 = ("300", "301", "302", "688", "689")
    valid_prefixes = valid_prefixes_10 + valid_prefixes_20

    dates = np.array(sorted(date_set), dtype="<U10")
    tickers = np.array(sorted([tk for tk in ticker_set if tk[:3] in valid_prefixes]), dtype="<U12")
    codes = np.array([tk[:6] for tk in tickers], dtype="<U6")
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    log(f"[BUILD] Market Grid: T={T} ({dates[0]}..{dates[-1]}), N={N}")

    is_kcb = np.array([tk[:3] in ("688", "689") for tk in tickers], dtype=bool)
    is_cyb = np.array([tk[:3] in ("300", "301", "302") for tk in tickers], dtype=bool)
    i20_cyb = int(np.searchsorted(dates, "2020-08-24"))
    ist_cut = int(np.searchsorted(dates, "2026-07-06"))

    log("[BUILD] Step 1: Streaming valuation & isST...")
    is_st = np.zeros((T, N), dtype=bool)
    fmv = np.full((T, N), np.nan, dtype=np.float16)
    pe = np.full((T, N), np.nan, dtype=np.float16)
    pf_v = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_v.iter_batches(batch_size=50_000, columns=["date", "code", "isST", "float_mv_yi", "peTTM_pit"]):
        bdf = batch.to_pandas()
        d_str = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
        m_d = (d_str >= "2015-06-01") & (d_str <= "2026-11-27")
        if not m_d.any():
            continue
        tids = d_str[m_d].map(d2i)
        sids = bdf.loc[m_d, "code"].astype(str).str.zfill(6).map(c2j)
        m = tids.notna() & sids.notna()
        if not m.any():
            continue
        idx_valid = tids[m].index
        ti = tids[m].to_numpy(np.int32)
        si = sids[m].to_numpy(np.int32)
        is_st[ti, si] = (bdf.loc[idx_valid, "isST"].fillna(0).to_numpy() == 1)
        fmv[ti, si] = np.clip(bdf.loc[idx_valid, "float_mv_yi"].to_numpy(np.float32), -60000.0, 60000.0).astype(np.float16)
        pe[ti, si] = np.clip(bdf.loc[idx_valid, "peTTM_pit"].to_numpy(np.float32), -5000.0, 5000.0).astype(np.float16)
    del pf_v
    np.save(cache_dir / "is_st.npy", is_st)
    np.save(cache_dir / "fmv.npy", fmv)
    np.save(cache_dir / "pe.npy", pe)
    del fmv, pe
    pa.default_memory_pool().release_unused()
    gc.collect()

    log("[BUILD] Step 2: Streaming OHLC + rolling technicals in 2 ticker halves...")
    mid = N // 2
    out_names = [
        ("adj_open", np.float32), ("ac_ff", np.float32), ("has_trade", bool),
        ("buy_ok", bool), ("sell_ok", bool), ("dl", np.int16),
        ("amt20", np.float16), ("amt_spk", np.float16),
        ("ab10", bool), ("ab20", bool), ("brk_ma20", bool), ("ma20_gt_ma60", bool), ("near_hi60", bool),
        ("dd60", np.float16), ("dd120", np.float16), ("r1", np.float16), ("r5", np.float16),
        ("r20", np.float16), ("mr40_250", np.float16), ("zt20", np.float16),
    ]
    mmaps = {nm: np.lib.format.open_memmap(cache_dir / f"{nm}.npy", mode="w+", dtype=dt, shape=(T, N)) for nm, dt in out_names}

    for c0, c1 in [(0, mid), (mid, N)]:
        W = c1 - c0
        ao_h = np.full((T, W), np.nan, dtype=np.float32)
        ac_h = np.full((T, W), np.nan, dtype=np.float32)
        ro_h = np.full((T, W), np.nan, dtype=np.float32)
        rc_h = np.full((T, W), np.nan, dtype=np.float32)
        qf_h = np.ones((T, W), dtype=np.float32)
        amt_h = np.zeros((T, W), dtype=np.float32)
        ht_h = np.zeros((T, W), dtype=bool)
        sub_tk = {str(tickers[j]): j - c0 for j in range(c0, c1)}

        for fname in ("a_delisted_daily.parquet", "a_daily.parquet"):
            pf = pq.ParquetFile(PRICE_DIR / fname)
            for batch in pf.iter_batches(batch_size=60_000, columns=["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]):
                bdf = batch.to_pandas()
                bdf = bdf[(bdf["date"] >= t_lo) & (bdf["date"] <= t_hi)]
                if bdf.empty:
                    continue
                sids = bdf["ticker"].map(sub_tk)
                m_s = sids.notna()
                if not m_s.any():
                    continue
                tids = bdf.loc[m_s, "date"].dt.strftime("%Y-%m-%d").map(d2i)
                m = tids.notna()
                if not m.any():
                    continue
                idx_v = tids[m].index
                ti = tids[m].to_numpy(np.int32)
                si = sids.loc[idx_v].to_numpy(np.int32)
                op = bdf.loc[idx_v, "open"].to_numpy(np.float32)
                cl = bdf.loc[idx_v, "close"].to_numpy(np.float32)
                vol = bdf.loc[idx_v, "volume"].to_numpy(np.float32)
                amt = bdf.loc[idx_v, "amount"].to_numpy(np.float32)
                qf = bdf.loc[idx_v, "qfq_factor"].to_numpy(np.float32)
                qf = np.where((qf > 0) & np.isfinite(qf), qf, 1.0)
                tr = (vol > 0) & (cl > 0) & (op > 0) & np.isfinite(cl) & np.isfinite(op)
                ht_h[ti, si] = tr
                ro_h[ti, si] = np.where(tr, op, np.nan)
                rc_h[ti, si] = np.where(tr, cl, np.nan)
                qf_h[ti, si] = qf
                ao_h[ti, si] = np.where(tr, op / qf, np.nan)
                ac_h[ti, si] = np.where(tr, cl / qf, np.nan)
                amt_h[ti, si] = np.where(tr & (amt > 0), amt / 1e8, 0.0)
            del pf
            pa.default_memory_pool().release_unused()

        for t in range(1, T):
            m = np.isnan(ac_h[t])
            if m.any():
                ac_h[t, m] = ac_h[t - 1, m]

        prev_ac = np.full((T, W), np.nan, dtype=np.float32)
        prev_ac[1:] = ac_h[:-1]
        lim = np.full((T, W), 0.10, dtype=np.float32)
        lim[:, is_kcb[c0:c1]] = 0.20
        if i20_cyb < T:
            lim[i20_cyb:, is_cyb[c0:c1]] = 0.20
        st_h = is_st[:, c0:c1]
        lim[:ist_cut] = np.where(st_h[:ist_cut], 0.05, lim[:ist_cut])
        if ist_cut < T:
            lim[ist_cut:] = np.where(st_h[ist_cut:], 0.05, lim[ist_cut:])
        zt_px = np.round(prev_ac * qf_h * (1.0 + lim), 2)
        dt_px = np.round(prev_ac * qf_h * (1.0 - lim), 2)

        mmaps["adj_open"][:, c0:c1] = ao_h
        mmaps["ac_ff"][:, c0:c1] = ac_h
        mmaps["has_trade"][:, c0:c1] = ht_h
        mmaps["buy_ok"][:, c0:c1] = ht_h & ((~np.isfinite(zt_px)) | (ro_h < zt_px - 0.01))
        mmaps["sell_ok"][:, c0:c1] = ht_h & ((~np.isfinite(dt_px)) | (ro_h > dt_px + 0.01))
        izt_h = ht_h & np.isfinite(zt_px) & (rc_h >= zt_px - 0.01)
        mmaps["dl"][:, c0:c1] = np.cumsum(ht_h.astype(np.int16), axis=0)
        del ao_h, ro_h, rc_h, qf_h, prev_ac, lim, zt_px, dt_px
        gc.collect()

        for cc0 in range(0, W, 500):
            cc1 = min(W, cc0 + 500)
            g0, g1 = c0 + cc0, c0 + cc1
            ac_c = ac_h[:, cc0:cc1]
            ht_c = ht_h[:, cc0:cc1]
            amt_c = amt_h[:, cc0:cc1]
            amt_nan_c = np.where(ht_c & (amt_c > 0), amt_c, np.nan)
            a20_c = pd.DataFrame(amt_nan_c).rolling(20, min_periods=10).mean().to_numpy(np.float32)
            mmaps["amt20"][:, g0:g1] = np.clip(a20_c, 0.0, 5000.0).astype(np.float16)
            mmaps["amt_spk"][:, g0:g1] = np.where(a20_c > 0, amt_c / np.maximum(a20_c, 0.05), 1.0).astype(np.float16)

            m10_c = pd.DataFrame(ac_c).rolling(10, min_periods=8).mean().to_numpy(np.float32)
            m20_c = pd.DataFrame(ac_c).rolling(20, min_periods=15).mean().to_numpy(np.float32)
            m60_c = pd.DataFrame(ac_c).rolling(60, min_periods=40).mean().to_numpy(np.float32)
            h60_c = pd.DataFrame(ac_c).rolling(60, min_periods=20).max().to_numpy(np.float32)
            h120_c = pd.DataFrame(ac_c).rolling(120, min_periods=40).max().to_numpy(np.float32)

            mmaps["ab10"][:, g0:g1] = np.isfinite(m10_c) & (ac_c > m10_c)
            mmaps["ab20"][:, g0:g1] = np.isfinite(m20_c) & (ac_c > m20_c)
            mmaps["brk_ma20"][:, g0:g1] = np.isfinite(m20_c) & (ac_c < m20_c * 0.97)
            mmaps["ma20_gt_ma60"][:, g0:g1] = np.isfinite(m20_c) & np.isfinite(m60_c) & (m20_c > m60_c)
            mmaps["near_hi60"][:, g0:g1] = np.isfinite(h60_c) & (ac_c >= 0.94 * h60_c)
            mmaps["dd60"][:, g0:g1] = (ac_c / np.maximum(h60_c, 1e-4) - 1.0).astype(np.float16)
            mmaps["dd120"][:, g0:g1] = (ac_c / np.maximum(h120_c, 1e-4) - 1.0).astype(np.float16)

            r1_c = np.zeros((T, cc1 - cc0), dtype=np.float16)
            r5_c = np.zeros((T, cc1 - cc0), dtype=np.float16)
            r20_c = np.zeros((T, cc1 - cc0), dtype=np.float16)
            r1_c[1:] = np.where(ac_c[:-1] > 0, ac_c[1:] / ac_c[:-1] - 1.0, 0.0).astype(np.float16)
            r5_c[5:] = np.where(ac_c[:-5] > 0, ac_c[5:] / ac_c[:-5] - 1.0, 0.0).astype(np.float16)
            r20_c[20:] = np.where(ac_c[:-20] > 0, ac_c[20:] / ac_c[:-20] - 1.0, 0.0).astype(np.float16)
            mmaps["r1"][:, g0:g1] = r1_c
            mmaps["r5"][:, g0:g1] = r5_c
            mmaps["r20"][:, g0:g1] = r20_c

            r40_c = np.zeros((T, cc1 - cc0), dtype=np.float32)
            r40_c[40:] = np.where(ac_c[:-40] > 0, ac_c[40:] / ac_c[:-40] - 1.0, 0.0)
            mmaps["mr40_250"][:, g0:g1] = pd.DataFrame(r40_c).rolling(250, min_periods=40).max().to_numpy(np.float16)
            mmaps["zt20"][:, g0:g1] = pd.DataFrame(izt_h[:, cc0:cc1].astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(np.float16)
        del ac_h, ht_h, amt_h, izt_h
        gc.collect()

    del mmaps, is_st
    gc.collect()

    log("[BUILD] Step 3: Loading causal SW1/SW2/Super-Sector map...")
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1_l, s2_l, ic_l = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1_l[i]) or not s1_l[i]:
            a, b = SW2014_P4.get(ic_l[i][:4], (SW_P2.get(ic_l[i][:2], "未知"), SW_P2.get(ic_l[i][:2], "未知")))
            s1_l[i], s2_l[i] = a, b
    sw["sw1"], sw["sw2"] = s1_l, s2_l
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)

    sw1_vocab = sorted(set(sw["sw1"].dropna().unique()) | {"未知"})
    sw2_vocab = sorted(set(sw["sw2"].dropna().unique()) | {"未知"})
    sup_vocab = sorted(set(SW1_TO_SUPER.values()) | {"OTHER"})
    m1 = {k: i for i, k in enumerate(sw1_vocab)}
    m2 = {k: i for i, k in enumerate(sw2_vocab)}
    ms = {k: i for i, k in enumerate(sup_vocab)}

    sw1_arr = np.full((T, N), m1["未知"], dtype=np.int16)
    sw2_arr = np.full((T, N), m2["未知"], dtype=np.int16)
    sup_arr = np.full((T, N), ms["OTHER"], dtype=np.int8)
    for c6, grp in sw.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        for r in grp.itertuples(index=False):
            pos = int(np.searchsorted(dates, str(r.start_date)[:10], side="left"))
            if pos < T:
                s1n = r.sw1 if r.sw1 in m1 else "未知"
                s2n = r.sw2 if r.sw2 in m2 else "未知"
                spn = SW1_TO_SUPER.get(s1n, "OTHER")
                sw1_arr[pos:, j] = m1[s1n]
                sw2_arr[pos:, j] = m2[s2n]
                sup_arr[pos:, j] = ms[spn]
    np.save(cache_dir / "sw1.npy", sw1_arr)
    np.save(cache_dir / "sw2.npy", sw2_arr)
    np.save(cache_dir / "sup.npy", sup_arr)
    del sw, sw1_arr, sw2_arr, sup_arr
    pa.default_memory_pool().release_unused()
    gc.collect()

    log("[BUILD] Step 4: Loading Wave 8 single-quarter PIT fundamentals + Xueqiu blow-off...")
    rev_q_yoy = np.full((T, N), np.nan, dtype=np.float16)
    gm_q_chg = np.full((T, N), np.nan, dtype=np.float16)
    inv_minus_rev = np.full((T, N), np.nan, dtype=np.float16)
    ocf_to_ni = np.full((T, N), np.nan, dtype=np.float16)
    opex_chg = np.full((T, N), np.nan, dtype=np.float16)
    cl_qoq = np.full((T, N), np.nan, dtype=np.float16)
    w8_crack_cnt = np.zeros((T, N), dtype=np.int8)

    cols_3s = [
        "code", "report_date", "NOTICE_DATE", "ORG_TYPE",
        "OPERATE_INCOME", "TOTAL_OPERATE_INCOME", "OPERATE_COST",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "INVENTORY",
        "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "contract_liab_eff",
        "PARENT_NETPROFIT", "NETCASH_OPERATE"
    ]
    ts_df = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=cols_3s)
    ts_df["c6"] = ts_df["code"].astype(str).str.zfill(6)
    ts_df = ts_df[ts_df["c6"].isin(c2j)].copy()
    ts_df["nd"] = pd.to_datetime(ts_df["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    ts_df["rd"] = pd.to_datetime(ts_df["report_date"])
    ts_df["yr"] = ts_df["rd"].dt.year
    ts_df["qtr"] = ts_df["rd"].dt.quarter
    ts_df = ts_df.sort_values(["c6", "nd", "rd"]).reset_index(drop=True)
    ts_df["rev_ytd"] = ts_df["OPERATE_INCOME"].fillna(ts_df["TOTAL_OPERATE_INCOME"])
    ts_df["opex_ytd"] = ts_df["SALE_EXPENSE"].fillna(0.0) + ts_df["MANAGE_EXPENSE"].fillna(0.0)
    ts_df["cl_eff"] = ts_df["contract_liab_eff"].fillna(ts_df["CONTRACT_LIAB"]).fillna(ts_df["ADVANCE_RECEIVABLES"])

    for c6, grp in ts_df.groupby("c6", sort=False):
        j = c2j[c6]
        grp = grp.sort_values(["nd", "rd"]).reset_index(drop=True)
        known: dict[tuple[int, int], dict] = {}
        for _, r in grp.iterrows():
            yr, qt = int(r.yr), int(r.qtr)
            known[(yr, qt)] = {
                "rev_ytd": float(r.rev_ytd) if pd.notna(r.rev_ytd) else np.nan,
                "cost_ytd": float(r.OPERATE_COST) if pd.notna(r.OPERATE_COST) else np.nan,
                "opex_ytd": float(r.opex_ytd) if pd.notna(r.opex_ytd) else np.nan,
                "np_ytd": float(r.PARENT_NETPROFIT) if pd.notna(r.PARENT_NETPROFIT) else np.nan,
                "ocf_ytd": float(r.NETCASH_OPERATE) if pd.notna(r.NETCASH_OPERATE) else np.nan,
                "inv": float(r.INVENTORY) if pd.notna(r.INVENTORY) else np.nan,
                "cl": float(r.cl_eff) if pd.notna(r.cl_eff) else np.nan,
            }
            pos = int(np.searchsorted(dates, str(r.nd), side="left"))
            if pos >= T:
                continue

            def _sq(y_i: int, q_i: int, key: str) -> float:
                cur = known.get((y_i, q_i))
                if cur is None or not np.isfinite(cur[key]):
                    return np.nan
                if q_i == 1:
                    return cur[key]
                prv = known.get((y_i, q_i - 1))
                if prv is None or not np.isfinite(prv[key]):
                    return np.nan
                return cur[key] - prv[key]

            q_rev_c = _sq(yr, qt, "rev_ytd")
            q_cost_c = _sq(yr, qt, "cost_ytd")
            q_opex_c = _sq(yr, qt, "opex_ytd")
            q_rev_yoy_b = _sq(yr - 1, qt, "rev_ytd")
            p_yr, p_qt = (yr, qt - 1) if qt > 1 else (yr - 1, 4)
            q_rev_pq = _sq(p_yr, p_qt, "rev_ytd")
            q_cost_pq = _sq(p_yr, p_qt, "cost_ytd")
            q_opex_pq = _sq(p_yr, p_qt, "opex_ytd")

            r_yoy = np.nan
            if np.isfinite(q_rev_c) and np.isfinite(q_rev_yoy_b) and q_rev_yoy_b > 1e5:
                r_yoy = q_rev_c / q_rev_yoy_b - 1.0
                rev_q_yoy[pos:, j] = np.float16(np.clip(r_yoy, -0.8, 5.0))

            gm_c = (q_rev_c - q_cost_c) / q_rev_c if (np.isfinite(q_rev_c) and q_rev_c > 0 and np.isfinite(q_cost_c)) else np.nan
            gm_pq = (q_rev_pq - q_cost_pq) / q_rev_pq if (np.isfinite(q_rev_pq) and q_rev_pq > 0 and np.isfinite(q_cost_pq)) else np.nan
            g_chg = gm_c - gm_pq if (np.isfinite(gm_c) and np.isfinite(gm_pq)) else np.nan
            if np.isfinite(g_chg):
                gm_q_chg[pos:, j] = np.float16(np.clip(g_chg, -0.5, 0.5))

            opex_c = q_opex_c / q_rev_c if (np.isfinite(q_rev_c) and q_rev_c > 0 and np.isfinite(q_opex_c)) else np.nan
            opex_p = q_opex_pq / q_rev_pq if (np.isfinite(q_rev_pq) and q_rev_pq > 0 and np.isfinite(q_opex_pq)) else np.nan
            if np.isfinite(opex_c) and np.isfinite(opex_p):
                opex_chg[pos:, j] = np.float16(np.clip(opex_c - opex_p, -0.5, 0.5))

            cl_c = known[(yr, qt)]["cl"]
            cl_p = known.get((p_yr, p_qt), {}).get("cl", np.nan)
            if np.isfinite(cl_c) and np.isfinite(cl_p) and cl_p > 1e4:
                cl_qoq[pos:, j] = np.float16(np.clip(cl_c / cl_p - 1.0, -0.9, 5.0))

            inv_c = known[(yr, qt)]["inv"]
            inv_y = known.get((yr - 1, qt), {}).get("inv", np.nan)
            inv_r_gap = np.nan
            if np.isfinite(inv_c) and np.isfinite(inv_y) and inv_y > 1e4 and np.isfinite(r_yoy):
                inv_r_gap = (inv_c / inv_y - 1.0) - r_yoy
                inv_minus_rev[pos:, j] = np.float16(np.clip(inv_r_gap, -3.0, 3.0))

            ocf_sum, np_sum, q_ok = 0.0, 0.0, True
            cy, cq = yr, qt
            for _ in range(4):
                qo = _sq(cy, cq, "ocf_ytd")
                qn = _sq(cy, cq, "np_ytd")
                if not (np.isfinite(qo) and np.isfinite(qn)):
                    q_ok = False
                    break
                ocf_sum += qo
                np_sum += qn
                cq -= 1
                if cq == 0:
                    cq = 4
                    cy -= 1
            ocf_ni = np.nan
            if q_ok and np_sum > 1e5:
                ocf_ni = ocf_sum / np_sum
                ocf_to_ni[pos:, j] = np.float16(np.clip(ocf_ni, -5.0, 10.0))

            crk = 0
            if np.isfinite(g_chg) and g_chg < -0.02:
                crk += 1
            if np.isfinite(inv_r_gap) and inv_r_gap > 0.20:
                crk += 1
            if str(r.ORG_TYPE) == "通用" and np.isfinite(ocf_ni) and ocf_ni < 0.40:
                crk += 1
            if np.isfinite(g_chg) and g_chg < -0.06:
                crk = max(crk, 2)
            w8_crack_cnt[pos:, j] = np.int8(crk)

    np.save(cache_dir / "rev_q_yoy.npy", rev_q_yoy)
    np.save(cache_dir / "gm_q_chg.npy", gm_q_chg)
    np.save(cache_dir / "inv_minus_rev.npy", inv_minus_rev)
    np.save(cache_dir / "ocf_to_ni.npy", ocf_to_ni)
    np.save(cache_dir / "opex_chg.npy", opex_chg)
    np.save(cache_dir / "cl_qoq.npy", cl_qoq)
    np.save(cache_dir / "w8_crack_cnt.npy", w8_crack_cnt)
    del ts_df, rev_q_yoy, gm_q_chg, inv_minus_rev, ocf_to_ni, opex_chg, cl_qoq, w8_crack_cnt
    pa.default_memory_pool().release_unused()
    gc.collect()

    xq_cnt_5d = np.zeros((T, N), dtype=np.int16)
    if XQ_DB.exists():
        con = sqlite3.connect(f"file:{XQ_DB}?mode=ro", uri=True)
        try:
            cur = con.cursor()
            cur.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2016-01-01' AND created_time_str <= '2026-11-28'")
            xq_daily = np.zeros((T, N), dtype=np.int16)
            while True:
                rows = cur.fetchmany(150_000)
                if not rows:
                    break
                for sym, cts in rows:
                    if not sym or not cts:
                        continue
                    s_str = str(sym)
                    c6 = s_str[-6:] if len(s_str) >= 6 and s_str[-6:].isdigit() else (s_str[:6] if len(s_str) >= 6 and s_str[:6].isdigit() else None)
                    j = c2j.get(c6) if c6 else None
                    if j is None:
                        continue
                    c_str = str(cts)
                    dt_s = c_str[:10]
                    tm_s = c_str[11:19]
                    pos = int(np.searchsorted(dates, dt_s, side="left"))
                    if pos < T and dates[pos] == dt_s and tm_s > "15:00:00":
                        pos += 1
                    if pos < T:
                        xq_daily[pos, j] += 1
            for c0 in range(0, N, 500):
                c1 = min(N, c0 + 500)
                xq_cnt_5d[:, c0:c1] = pd.DataFrame(xq_daily[:, c0:c1]).rolling(5, min_periods=1).sum().to_numpy(np.int16)
            del xq_daily
        finally:
            con.close()
    np.save(cache_dir / "xq_cnt_5d.npy", xq_cnt_5d)
    del xq_cnt_5d
    gc.collect()

    meta = {
        "dates": dates.tolist(), "tickers": tickers.tolist(), "codes": codes.tolist(),
        "is_kcb": is_kcb.tolist(), "is_cyb": is_cyb.tolist(), "i20_cyb": i20_cyb,
        "m1": m1, "m2": m2, "ms": ms,
        "sw1_vocab": sw1_vocab, "sw2_vocab": sw2_vocab, "sup_vocab": sup_vocab,
    }
    with open(cache_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    log(f"[BUILD] Completed cache in {cache_dir} | Peak RSS={get_rss_mb():.1f}MB")
    assert get_rss_mb() < 2048.0, f"BUILD RSS exceeded 2.0GB: {get_rss_mb()}"


def load_mmap_market(cache_dir: Path) -> dict:
    """Load read-only memory-mapped arrays (<400MB RSS)."""
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    dates = np.array(meta["dates"], dtype="<U10")
    tickers = np.array(meta["tickers"], dtype="<U12")
    codes = np.array(meta["codes"], dtype="<U6")
    d2i = {str(d): i for i, d in enumerate(dates)}
    tk2j = {str(tk): j for j, tk in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    arr_names = [
        "adj_open", "ac_ff", "has_trade", "buy_ok", "sell_ok", "is_st", "dl",
        "fmv", "pe", "amt20", "amt_spk", "ab10", "ab20", "brk_ma20", "ma20_gt_ma60",
        "near_hi60", "dd60", "dd120", "r1", "r5", "r20", "mr40_250", "zt20",
        "sw1", "sw2", "sup", "rev_q_yoy", "gm_q_chg", "inv_minus_rev",
        "ocf_to_ni", "opex_chg", "cl_qoq", "w8_crack_cnt", "xq_cnt_5d",
    ]
    mkt = {
        "dates": dates, "d2i": d2i, "tickers": tickers, "codes": codes, "tk2j": tk2j, "c2j": c2j,
        "T": len(dates), "N": len(tickers),
        "is_kcb": np.array(meta["is_kcb"], dtype=bool),
        "is_cyb": np.array(meta["is_cyb"], dtype=bool),
        "i20_cyb": int(meta["i20_cyb"]),
        "m1": meta["m1"], "m2": meta["m2"], "ms": meta["ms"],
        "sw1_vocab": meta["sw1_vocab"], "sw2_vocab": meta["sw2_vocab"], "sup_vocab": meta["sup_vocab"],
    }
    for nm in arr_names:
        mkt[nm] = np.load(cache_dir / f"{nm}.npy", mmap_mode="r")
    return mkt


def select_cohort(mkt: dict, t: int, cohort: str, max_n: int = 10) -> np.ndarray:
    """
    Strictly causal EOD T candidate selectors (executed at T+1 open):
    - S1_OVERSOLD: Policy-bottom oversold prev-leader cohort (amt20>=2, fmv>=30, mr40>=0.35, dd120<=-0.20, r1>=0.02)
    - S2_ROTATION: Subsector diffusion/rotation (amt20>=2, fmv>=50, ac>ma20, 0<pe<60, r5<=0.05, r20<=0.12, leading SW2)
    - S3_MAINTREND: Wave 8 Quality-Trend leader (amt20>=2, fmv>=60, ac>ma20>ma60, r20>=0.08, close>=0.95*hi60, zt20<=2, rev_q_yoy>=0.15, gm_q_chg>=0, inv-rev<=0.05, ocf/ni>=0.60, zero crack)
    - PHARMA_DEF: SW1=='医药生物', amt20>=2, fmv>=50, pe>0, r5<=0.04
    - TECH_TMT: SW1 in TMT, amt20>=2, fmv>=50, pe>0, r5<=0.05
    """
    T = mkt["T"]
    if t + 1 >= T:
        return np.array([], dtype=int)
    base = (
        mkt["has_trade"][t] & mkt["buy_ok"][t + 1]
        & (~mkt["is_st"][t]) & (mkt["dl"][t] >= 60)
        & np.isfinite(mkt["amt20"][t]) & (mkt["amt20"][t] >= 2.0)
        & np.isfinite(mkt["fmv"][t]) & (mkt["fmv"][t] >= 30.0)
    )
    idx = np.flatnonzero(base)
    if len(idx) == 0:
        return np.array([], dtype=int)

    if cohort == "S1_OVERSOLD":
        # Post 2020-08-24 prefer 20cm oversold prev-leaders; pre-2020 include all boards
        if t >= mkt["i20_cyb"]:
            b_ok = mkt["is_kcb"][idx] | mkt["is_cyb"][idx]
        else:
            b_ok = np.ones(len(idx), dtype=bool)
        m = (
            b_ok
            & (mkt["mr40_250"][t, idx] >= 0.30)
            & ((mkt["dd120"][t, idx] <= -0.18) | (mkt["dd60"][t, idx] <= -0.15))
            & (mkt["r1"][t, idx] >= 0.02)
            & (mkt["amt_spk"][t, idx] >= 1.10) & (mkt["amt_spk"][t, idx] < 2.8)
            & (mkt["w8_crack_cnt"][t, idx] == 0)
        )
        c = idx[m]
        if len(c) == 0:
            return c
        sc = 0.4 * np.minimum(mkt["mr40_250"][t, c], 1.5) + 0.4 * (-mkt["dd60"][t, c]) + 0.3 * mkt["r1"][t, c]
        return c[np.argsort(-sc)[:max_n]]

    elif cohort == "S2_ROTATION":
        # Top SW2 by 5d return with r20 < 0.15 (non-exhausted) + Wave 8 quality baseline
        sw2_ids = mkt["sw2"][t, idx]
        r5_v = mkt["r5"][t, idx].astype(np.float64)
        r20_v = mkt["r20"][t, idx].astype(np.float64)
        n_sw2 = len(mkt["sw2_vocab"])
        cnts = np.bincount(sw2_ids, minlength=n_sw2)
        s_r5 = np.bincount(sw2_ids, weights=r5_v, minlength=n_sw2)
        s_r20 = np.bincount(sw2_ids, weights=r20_v, minlength=n_sw2)
        ok_s = np.flatnonzero(cnts >= 3)
        if len(ok_s) == 0:
            return np.array([], dtype=int)
        mr5 = s_r5[ok_s] / cnts[ok_s]
        mr20 = s_r20[ok_s] / cnts[ok_s]
        valid_s = ok_s[(mr5 > 0.0) & (mr20 < 0.12)]
        if len(valid_s) == 0:
            valid_s = ok_s
        top_sw2 = valid_s[np.argsort(-(s_r5[valid_s] / cnts[valid_s]))[:8]]
        rev_ok = (~np.isfinite(mkt["rev_q_yoy"][t, idx])) | (mkt["rev_q_yoy"][t, idx] >= 0.05)
        ocf_ok = (~np.isfinite(mkt["ocf_to_ni"][t, idx])) | (mkt["ocf_to_ni"][t, idx] >= 0.40)
        m = (
            np.isin(mkt["sw2"][t, idx], top_sw2)
            & (mkt["fmv"][t, idx] >= 50.0)
            & mkt["ab20"][t, idx]
            & (mkt["pe"][t, idx] > 0) & (mkt["pe"][t, idx] < 50.0)
            & (mkt["r5"][t, idx] <= 0.04) & (mkt["r20"][t, idx] <= 0.10)
            & rev_ok & ocf_ok
            & (mkt["w8_crack_cnt"][t, idx] == 0)
            & (mkt["xq_cnt_5d"][t, idx] < 2)
        )
        c = idx[m]
        if len(c) == 0:
            return c
        sc = (
            np.where(np.isfinite(mkt["rev_q_yoy"][t, c]), np.clip(mkt["rev_q_yoy"][t, c], 0, 1.0), 0.1)
            + 2.0 * np.where(np.isfinite(mkt["gm_q_chg"][t, c]), np.clip(mkt["gm_q_chg"][t, c], -0.05, 0.10), 0.0)
            - 0.01 * np.clip(mkt["pe"][t, c], 0, 50.0)
        )
        return c[np.argsort(-sc)[:max_n]]

    elif cohort == "S3_MAINTREND":
        m = (
            (mkt["fmv"][t, idx] >= 60.0)
            & mkt["ab20"][t, idx]
            & mkt["ma20_gt_ma60"][t, idx]
            & (mkt["r20"][t, idx] >= 0.06)
            & mkt["near_hi60"][t, idx]
            & (mkt["zt20"][t, idx] <= 2.0)
            & (mkt["pe"][t, idx] > 0) & (mkt["pe"][t, idx] <= 80.0)
            & np.isfinite(mkt["rev_q_yoy"][t, idx]) & (mkt["rev_q_yoy"][t, idx] >= 0.15)
            & np.isfinite(mkt["gm_q_chg"][t, idx]) & (mkt["gm_q_chg"][t, idx] >= 0.0)
            & np.isfinite(mkt["inv_minus_rev"][t, idx]) & (mkt["inv_minus_rev"][t, idx] <= 0.05)
            & np.isfinite(mkt["ocf_to_ni"][t, idx]) & (mkt["ocf_to_ni"][t, idx] >= 0.60)
            & (mkt["w8_crack_cnt"][t, idx] == 0)
            & (mkt["xq_cnt_5d"][t, idx] < 2)
        )
        c = idx[m]
        if len(c) == 0:
            return c
        # Score by Wave 8 fundamental momentum + lower valuation
        sc = (
            np.clip(mkt["rev_q_yoy"][t, c], 0, 1.5)
            + 5.0 * np.clip(mkt["gm_q_chg"][t, c], 0, 0.10)
            - np.clip(mkt["inv_minus_rev"][t, c], -0.5, 0.2)
            + 0.3 * (mkt["opex_chg"][t, c] <= -0.01).astype(np.float32)
            + 0.3 * (mkt["cl_qoq"][t, c] >= 0.20).astype(np.float32)
        )
        return c[np.argsort(-sc)[:max_n]]

    elif cohort == "PHARMA_DEF":
        ph_id = mkt["m1"].get("医药生物", -1)
        m = (
            (mkt["sw1"][t, idx] == ph_id)
            & (mkt["fmv"][t, idx] >= 50.0)
            & (mkt["pe"][t, idx] > 0)
            & (mkt["r5"][t, idx] <= 0.04)
            & (mkt["w8_crack_cnt"][t, idx] == 0)
        )
        c = idx[m]
        if len(c) == 0:
            c = idx[(mkt["sw1"][t, idx] == ph_id) & (mkt["fmv"][t, idx] >= 50.0)]
        return c[np.argsort(-mkt["fmv"][t, c])[:max_n]]

    elif cohort == "TECH_TMT":
        tmt_id = mkt["ms"].get("TMT", -1)
        m = (
            (mkt["sup"][t, idx] == tmt_id)
            & (mkt["fmv"][t, idx] >= 50.0)
            & (mkt["pe"][t, idx] > 0)
            & (mkt["r5"][t, idx] <= 0.05)
            & (mkt["w8_crack_cnt"][t, idx] == 0)
        )
        c = idx[m]
        if len(c) == 0:
            c = idx[(mkt["sup"][t, idx] == tmt_id) & (mkt["fmv"][t, idx] >= 50.0)]
        return c[np.argsort(-mkt["fmv"][t, c])[:max_n]]

    return np.array([], dtype=int)


def exec_window_ret(mkt: dict, picks: np.ndarray, t_enter: int, t_exit: int, max_t_bound: int) -> list[float]:
    """Execute open->open return with 30 bps RT friction & DtDefer."""
    T = mkt["T"]
    if t_enter >= max_t_bound or t_exit >= max_t_bound or t_enter >= T or len(picks) == 0:
        return []
    rets = []
    for j in picks:
        tx = t_exit
        while tx < min(max_t_bound, T - 1) and not mkt["sell_ok"][tx, j]:
            tx += 1
        ao_e = float(mkt["adj_open"][t_enter, j])
        ao_x = float(mkt["adj_open"][tx, j])
        if np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ao_x) and ao_x > 0:
            rets.append((ao_x * (1.0 - COST_SELL)) / (ao_e * (1.0 + COST_BUY)) - 1.0)
    return rets


def compute_equity_metrics(daily_ret: np.ndarray, dates_sub: np.ndarray, bench_ret: np.ndarray | None = None) -> dict:
    if len(daily_ret) == 0:
        return {}
    nav = np.cumprod(1.0 + daily_ret)
    tot_ret = float(nav[-1] - 1.0)
    n_days = len(daily_ret)
    cagr = float((nav[-1]) ** (242.0 / max(n_days, 1)) - 1.0) if nav[-1] > 0 else -1.0
    ann_vol = float(np.std(daily_ret, ddof=1) * np.sqrt(242.0)) if n_days > 2 else 0.0
    sharpe = float((np.mean(daily_ret) * 242.0) / ann_vol) if ann_vol > 1e-8 else 0.0
    peak = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    dd = nav / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0
    res = {
        "n_days": int(n_days),
        "total_ret_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
    }
    if bench_ret is not None and len(bench_ret) == n_days:
        b_nav = np.cumprod(1.0 + bench_ret)
        res["bench_ret_pct"] = round(float(b_nav[-1] - 1.0) * 100.0, 2)
        res["excess_ret_pct"] = round((tot_ret - float(b_nav[-1] - 1.0)) * 100.0, 2)
    return res


def run_study_1_post_bottom_relay(mkt: dict, reg: pd.DataFrame) -> dict:
    """
    Post-Bottom Temporal Relay Anatomy across major 2016-2024 bottoms:
    2016-02, 2018-10, 2019-01, 2020-03, 2022-04, 2024-02, 2024-09 (plus 2025-04 blind check).
    Measures exact Day 0-10, Day 11-20, Day 21-45, Day 46-90, Day 91-120 excess return vs CSI300 & hit rate.
    """
    log("Running Study 1: Post-Bottom Temporal Relay Anatomy...")
    # Objective PIT policy/market bottom anchor T0 dates (signal EOD T0 -> T0+1 open start)
    bottoms_train = [
        ("2016-02", "2016-02-01", "2016-02 Crash Trough"),
        ("2018-10", "2018-10-19", "2018-10 Liu He + Regulators Joint Rescue"),
        ("2019-01", "2019-01-04", "2019-01 RRR Cut Reversal Launch"),
        ("2020-03", "2020-03-23", "2020-03 COVID Trough Bottom"),
        ("2022-04", "2022-04-26", "2022-04 Shanghai Lockdown Policy Trough"),
        ("2024-02", "2024-02-05", "2024-02 Huijin ETF Rescue + CSRC Quant Curbs"),
        ("2024-09", "2024-09-24", "2024-09-24 SCIO Bazooka Launch"),
    ]
    bottoms_blind = [
        ("2025-04", "2025-04-08", "2025-04 Tariff Crash Huijin Rescue (Blind)"),
    ]

    d2i = mkt["d2i"]
    reg_d2i = {d: i for i, d in enumerate(reg["date"].to_numpy())}
    t_max_2024 = d2i["2024-12-31"]
    t_max_full = mkt["T"] - 1

    windows = [("D0_10", 0, 10), ("D11_20", 10, 20), ("D21_45", 20, 45), ("D46_90", 45, 90), ("D91_120", 90, 120)]
    cohorts = ["S1_OVERSOLD", "S2_ROTATION", "S3_MAINTREND", "PHARMA_DEF", "TECH_TMT"]

    def _eval_group(ep_list, max_bound):
        agg = {c: {w[0]: [] for w in windows} for c in cohorts}
        agg_ex = {c: {w[0]: [] for w in windows} for c in cohorts}
        agg_csi = {w[0]: [] for w in windows}
        ep_details = []
        for lbl, t0_str, desc in ep_list:
            t0 = d2i.get(t0_str)
            if t0 is None:
                continue
            row_ep = {"episode": lbl, "t0_date": t0_str, "desc": desc, "windows": {}}
            for wn, s_off, e_off in windows:
                ts_sig = t0 + s_off
                te = ts_sig + 1
                tx = t0 + e_off + 1
                if tx > max_bound or te >= max_bound:
                    continue
                # CSI300 benchmark return over exact [te, tx] open->open
                r_ts = reg_d2i.get(mkt["dates"][te])
                r_tx = reg_d2i.get(mkt["dates"][min(tx, mkt["T"] - 1)])
                csi_r = 0.0
                if r_ts is not None and r_tx is not None:
                    c_e = float(reg.loc[r_ts, "csi300_open"])
                    c_x = float(reg.loc[r_tx, "csi300_open"])
                    if np.isfinite(c_e) and c_e > 0 and np.isfinite(c_x) and c_x > 0:
                        csi_r = c_x / c_e - 1.0
                agg_csi[wn].append(csi_r)
                w_res = {"csi300_ret_pct": round(csi_r * 100.0, 2)}
                for coh in cohorts:
                    picks = select_cohort(mkt, ts_sig, coh, max_n=8)
                    rets = exec_window_ret(mkt, picks, te, tx, max_bound)
                    if rets:
                        ex = [r - csi_r for r in rets]
                        agg[coh][wn].extend(rets)
                        agg_ex[coh][wn].extend(ex)
                        w_res[coh] = {
                            "n": len(rets),
                            "mean_pct": round(float(np.mean(rets)) * 100.0, 2),
                            "excess_csi300_pct": round(float(np.mean(ex)) * 100.0, 2),
                            "wr_pct": round(float(np.mean(np.array(rets) > 0)) * 100.0, 1),
                        }
                    else:
                        w_res[coh] = {"n": 0, "mean_pct": None, "excess_csi300_pct": None, "wr_pct": None}
                row_ep["windows"][wn] = w_res
            ep_details.append(row_ep)

        summary = {"csi300_bench": {}}
        for wn, _, _ in windows:
            arr_c = np.array(agg_csi[wn], dtype=np.float64)
            summary["csi300_bench"][wn] = {
                "n_eps": len(arr_c),
                "mean_pct": round(float(arr_c.mean() * 100.0), 2) if len(arr_c) else None,
            }
        for coh in cohorts:
            summary[coh] = {}
            for wn, _, _ in windows:
                arr = np.array(agg[coh][wn], dtype=np.float64)
                arr_ex = np.array(agg_ex[coh][wn], dtype=np.float64)
                if len(arr) > 0:
                    summary[coh][wn] = {
                        "n": int(len(arr)),
                        "raw_mean_pct": round(float(arr.mean() * 100.0), 2),
                        "excess_csi300_pct": round(float(arr_ex.mean() * 100.0), 2),
                        "win_rate_pct": round(float((arr > 0).mean() * 100.0), 1),
                        "excess_win_rate_pct": round(float((arr_ex > 0).mean() * 100.0), 1),
                    }
                else:
                    summary[coh][wn] = {"n": 0}
        return {"summary": summary, "episodes": ep_details}

    train_res = _eval_group(bottoms_train, t_max_2024)
    blind_res = _eval_group(bottoms_blind, t_max_full)

    # Also summarize sealed S1 and S2 trades post-bottom
    s1_tr = pd.read_csv(S1_TRADES_CSV)
    s1_train = s1_tr[s1_tr["exit_date"] <= "2024-12-31"]
    s2_tr = pd.read_csv(S2_TRADES_CSV)
    s2_train = s2_tr[s2_tr["exit_date"] <= "2024-12-31"]
    sealed_ref = {
        "S1_V4_sealed_train_2016_2024": {
            "n_trades": int(len(s1_train)),
            "mean_ret_pct": round(float(s1_train["ret"].mean() * 100.0), 2),
            "win_rate_pct": round(float((s1_train["ret"] > 0).mean() * 100.0), 1),
            "mean_hold_days": round(float(s1_train["hold_days"].mean()), 1),
        },
        "S2_DR40_sealed_train_2016_2024": {
            "n_trades": int(len(s2_train)),
            "mean_ret_pct": round(float(s2_train["ret"].mean() * 100.0), 2),
            "win_rate_pct": round(float((s2_train["ret"] > 0).mean() * 100.0), 1),
            "mean_hold_days": round(float(s2_train["hold_days"].mean()), 1),
        },
    }
    return {"train_2016_2024": train_res, "blind_2025_2026": blind_res, "sealed_strategy_reference": sealed_ref}


def run_study_2_5state_distribution_and_proxies(mkt: dict, reg: pd.DataFrame) -> dict:
    """
    Compute exact day % distribution, market returns, and empirical S1/S2/S3/Pharma/Tech proxy performance
    across all 5 mutually exclusive PIT states for Train (2016-2024) and Blind OOS (2025-2026).
    """
    log("Running Study 2: 5-State PIT Distribution & Proxy Performance...")
    states_order = [
        "S1_POLICY_BURST",
        "S2_FAST_ROTATION",
        "S3_UNIPOLAR_MAINTREND",
        "S4_TECH_DEFENSIVE_PHARMA",
        "S5_BEAR_COOLOFF",
    ]
    d2i = mkt["d2i"]
    cohorts = ["S1_OVERSOLD", "S2_ROTATION", "S3_MAINTREND", "PHARMA_DEF", "TECH_TMT"]

    def _eval_split(d0: str, d1: str, max_date_bound: str) -> dict:
        sub = reg[(reg["date"] >= d0) & (reg["date"] <= d1)].reset_index(drop=True)
        tot_d = len(sub)
        t_bound = d2i[max_date_bound]
        out = {"total_days": int(tot_d), "states": {}}
        for st in states_order:
            st_rows = sub[sub["state_5_eod"] == st]
            n_st = len(st_rows)
            st_info = {
                "days": int(n_st),
                "pct_days": round(n_st / max(tot_d, 1) * 100.0, 2),
                "csi300_next_day_ann_pct": round(float(sub.loc[sub["state_5_eod"] == st, "csi300_cc_ret"].shift(-1).mean() * 242.0 * 100.0), 2) if n_st > 0 else None,
                "csi300_fwd_10d_pct": round(float(st_rows["csi_fwd_10d"].mean() * 100.0), 2) if n_st > 0 else None,
                "csi300_fwd_20d_pct": round(float(st_rows["csi_fwd_20d"].mean() * 100.0), 2) if n_st > 0 else None,
                "ew_fwd_10d_pct": round(float(st_rows["ew_fwd_10d"].mean() * 100.0), 2) if n_st > 0 else None,
                "ew_fwd_20d_pct": round(float(st_rows["ew_fwd_20d"].mean() * 100.0), 2) if n_st > 0 else None,
                "cohorts": {},
            }
            # Non-overlapping 5-day sampling grid for clean proxy performance (t+1 open -> t+1+H open)
            dates_st = st_rows["date"].to_numpy()
            for coh in cohorts:
                r_by_h = {5: [], 10: [], 20: []}
                for idx_k in range(0, len(dates_st), 5):
                    dt_s = str(dates_st[idx_k])
                    t_sig = d2i.get(dt_s)
                    if t_sig is None or t_sig + 22 > t_bound:
                        continue
                    picks = select_cohort(mkt, t_sig, coh, max_n=5)
                    if len(picks) == 0:
                        continue
                    for H in (5, 10, 20):
                        if t_sig + 1 + H <= t_bound:
                            r_by_h[H].extend(exec_window_ret(mkt, picks, t_sig + 1, t_sig + 1 + H, t_bound))
                c_res = {}
                for H in (5, 10, 20):
                    arr = np.array(r_by_h[H], dtype=np.float64)
                    if len(arr) > 0:
                        c_res[f"H{H}"] = {
                            "n": int(len(arr)),
                            "mean_pct": round(float(arr.mean() * 100.0), 2),
                            "wr_pct": round(float((arr > 0).mean() * 100.0), 1),
                        }
                    else:
                        c_res[f"H{H}"] = {"n": 0, "mean_pct": None, "wr_pct": None}
                st_info["cohorts"][coh] = c_res
            out["states"][st] = st_info

        # Also evaluate tmt20d < -8% Reversal Gate inside non-bear vs all days
        ov_rows = sub[sub["tmt_oversold_rebound_eod"] == 1]
        dates_ov = ov_rows["date"].to_numpy()
        ov_coh = {}
        for coh in ("TECH_TMT", "PHARMA_DEF"):
            r10, r20 = [], []
            for idx_k in range(0, len(dates_ov), 5):
                t_sig = d2i.get(str(dates_ov[idx_k]))
                if t_sig is None or t_sig + 21 > t_bound:
                    continue
                picks = select_cohort(mkt, t_sig, coh, max_n=5)
                r10.extend(exec_window_ret(mkt, picks, t_sig + 1, t_sig + 11, t_bound))
                r20.extend(exec_window_ret(mkt, picks, t_sig + 1, t_sig + 21, t_bound))
            ov_coh[coh] = {
                "H10": {"n": len(r10), "mean_pct": round(float(np.mean(r10) * 100.0), 2) if r10 else None, "wr_pct": round(float(np.mean(np.array(r10) > 0) * 100.0), 1) if r10 else None},
                "H20": {"n": len(r20), "mean_pct": round(float(np.mean(r20) * 100.0), 2) if r20 else None, "wr_pct": round(float(np.mean(np.array(r20) > 0) * 100.0), 1) if r20 else None},
            }
        out["tmt_oversold_reversal_gate"] = {"days": int(len(ov_rows)), "cohorts": ov_coh}
        return out

    return {
        "train_2016_2024": _eval_split("2016-01-04", "2024-12-31", "2024-12-31"),
        "blind_2025_2026": _eval_split("2025-01-02", "2026-11-27", mkt["dates"][-1]),
    }


def simulate_combined_5slot_portfolio(
    mkt: dict,
    reg: pd.DataFrame,
    d0: str,
    d1: str,
    mode: str = "PROD_5STATE_PROTECT_S3",
) -> dict:
    """
    Simulate 5-slot combined portfolio (S1 + S2 + S3 + Pharma Defense + Cooling-Valve Cash)
    with strict Wave 10 caps (max 1 SW2, max 2 Super-Sector, 30 bps RT friction, T+1 adj_open).
    Modes for empirical ablation of the 4 conflict scenarios & 5-state routing:
      - PROD_5STATE_PROTECT_S3: Full 5-state routing + Case A S3>=15% protection waterfall + Case B state priority + Case C S1->S3 upgrade handoff + Case D selective Tech->Pharma defense
      - ABL_NAIVE_LIQ_S3_FOR_S1: Same except Case A broken (liquidates healthy S3>=15% first when S1 fires!)
      - ABL_STATIC_EQ_PRIORITY: Same except Case B uses naive fixed priority (S2 > S3 > S1) regardless of state
      - ABL_NO_S1_TO_S3_HANDOFF: Same except Case C disabled (S1 forced exit at day 15 even when eligible for S3 upgrade)
      - ABL_BLANKET_TECH_SELL_S4: Same except Case D liquidates ALL Tech (even un-cracked low-crowding S3) in S4
      - ABL_NO_DEFENSE_S4_CASH: Same except S4 holds Cash instead of Pharma Defense
    """
    d2i = mkt["d2i"]
    sub = reg[(reg["date"] >= d0) & (reg["date"] <= d1)].reset_index(drop=True)
    dates_ev = sub["date"].to_numpy()
    states = sub["state_5_eod"].to_numpy()
    valves = sub["valve_weight_eod"].to_numpy()
    tmt_ov = sub["tmt_oversold_rebound_eod"].to_numpy()
    tmt_sh = sub["tmt_amt_share_pct250"].fillna(0.5).to_numpy()

    # Target slot budgets by 5-state (out of 5 total combined slots; scaled by cooling valve)
    state_budgets = {
        "S1_POLICY_BURST":          {"S1": 3, "S2": 1, "S3": 1, "PHARMA": 0, "max_slots": 5},
        "S2_FAST_ROTATION":         {"S1": 0, "S2": 3, "S3": 2, "PHARMA": 0, "max_slots": 5},
        "S3_UNIPOLAR_MAINTREND":    {"S1": 0, "S2": 1, "S3": 4, "PHARMA": 0, "max_slots": 5},
        "S4_TECH_DEFENSIVE_PHARMA": {"S1": 0, "S2": 1, "S3": 2, "PHARMA": 2, "max_slots": 5},
        "S5_BEAR_COOLOFF":          {"S1": 0, "S2": 0, "S3": 0, "PHARMA": 0, "max_slots": 0},
    }

    # Priority order by state (Case B)
    if mode == "ABL_STATIC_EQ_PRIORITY":
        prio_map = {k: ["S2", "S3", "S1", "PHARMA"] for k in state_budgets}
    else:
        prio_map = {
            "S1_POLICY_BURST": ["S1", "S3", "S2"],
            "S2_FAST_ROTATION": ["S2", "S3", "S1"],
            "S3_UNIPOLAR_MAINTREND": ["S3", "S2", "S1"],
            "S4_TECH_DEFENSIVE_PHARMA": ["PHARMA", "S3", "S2"],
            "S5_BEAR_COOLOFF": [],
        }

    # Pre-cache candidate lists for every day in slice
    max_t_bound = d2i[str(dates_ev[-1])]
    n_days = len(dates_ev)
    positions: list[dict] = []  # active slots (max 5)
    daily_rets = np.zeros(n_days, dtype=np.float64)
    bench_rets = np.zeros(n_days, dtype=np.float64)
    trades = []
    conflict_counts = {
        "case_a_s3_protected": 0, "case_a_s2_evicted": 0, "case_a_s3_killed_naive": 0,
        "case_b_same_day_multi_sig": 0,
        "case_c_s1_to_s3_upgrades": 0,
        "case_d_tech_rotated_to_pharma": 0, "case_d_tech_s3_preserved": 0, "case_d_tmt_oversold_rebound": 0,
    }

    tmt_sup_id = mkt["ms"].get("TMT", -1)

    for k in range(n_days - 1):
        # Signal evaluated at EOD of dates_ev[k] (t_sig), executed at T+1 open dates_ev[k+1] (t_exec)
        t_sig = d2i[str(dates_ev[k])]
        t_exec = d2i[str(dates_ev[k + 1])]
        st = str(states[k])
        vw = float(valves[k])
        ov_flag = int(tmt_ov[k])

        # Benchmark daily return on [t_exec -> t_exec+1] open->open
        if k + 2 < n_days:
            c_e = float(sub.loc[k + 1, "csi300_open"])
            c_n = float(sub.loc[k + 2, "csi300_open"])
            if np.isfinite(c_e) and c_e > 0 and np.isfinite(c_n) and c_n > 0:
                bench_rets[k + 1] = c_n / c_e - 1.0

        # Step 1: Execute any pending exits at t_exec open
        next_positions = []
        for pos in positions:
            if pos["pending_exit"] is not None:
                j = pos["j"]
                if mkt["sell_ok"][t_exec, j]:
                    ao_x = float(mkt["adj_open"][t_exec, j])
                    ao_e = pos["entry_px"]
                    if np.isfinite(ao_x) and ao_x > 0:
                        ret_n = (ao_x * (1.0 - COST_SELL)) / (ao_e * (1.0 + COST_BUY)) - 1.0
                        trades.append({
                            "strategy": pos["strat"], "upgraded": pos["upgraded"],
                            "entry_date": pos["entry_date"], "exit_date": str(dates_ev[k + 1]),
                            "ticker": str(mkt["tickers"][j]), "hold_days": t_exec - pos["t_enter"],
                            "ret": ret_n, "reason": pos["pending_exit"],
                        })
                        # Subtract sell friction on day of exit via weighted return adjustment
                        continue
            next_positions.append(pos)
        positions = next_positions

        # Step 2: Check exits / handoffs / conflict rebalances at EOD t_sig -> schedule for t_exec + 1 (or execute at t_exec!)
        # Actually: decisions made at EOD t_sig execute at t_exec = t_sig + 1 open!
        # Let's evaluate exits for t_exec open right here at EOD t_sig:
        surviving = []
        for pos in positions:
            j = pos["j"]
            ac_now = float(mkt["ac_ff"][t_sig, j])
            cur_gain = ac_now / pos["entry_px"] - 1.0 if (np.isfinite(ac_now) and pos["entry_px"] > 0) else 0.0
            pos["cur_gain"] = cur_gain
            pos["peak_px"] = max(pos["peak_px"], ac_now) if np.isfinite(ac_now) else pos["peak_px"]
            hold_d = t_sig - pos["t_enter"]
            is_ab20 = bool(mkt["ab20"][t_sig, j])
            is_ab10 = bool(mkt["ab10"][t_sig, j])
            is_brk20 = bool(mkt["brk_ma20"][t_sig, j])
            w8_crack = int(mkt["w8_crack_cnt"][t_sig, j]) >= 2
            xq_blow = int(mkt["xq_cnt_5d"][t_sig, j]) >= 2

            exit_reason = None
            # Global bear freeze (Valve 0% or S5_BEAR_COOLOFF): liquidate S2/S1/weak S3; protect only >=+25% healthy S3 if valve==0.5
            if st == "S5_BEAR_COOLOFF" and vw == 0.0:
                if pos["strat"] != "S3" or cur_gain < 0.25 or is_brk20 or w8_crack:
                    exit_reason = "S5_COOLOFF_FREEZE"
            elif w8_crack:
                exit_reason = "WAVE8_FUND_CRACK"
            elif xq_blow and cur_gain >= 0.25:
                exit_reason = "WAVE6_XUEQIU_BLOWOFF"
            elif pos["strat"] == "S1":
                # Case C: Strategy Upgrade Handoff (T+5..T+10) ONLY with Wave 8 Authenticity!
                if mode != "ABL_NO_S1_TO_S3_HANDOFF" and 5 <= hold_d <= 10 and cur_gain >= 0.05:
                    r_yoy_v = float(mkt["rev_q_yoy"][t_sig, j])
                    g_chg_v = float(mkt["gm_q_chg"][t_sig, j])
                    inv_g_v = float(mkt["inv_minus_rev"][t_sig, j])
                    ocf_v = float(mkt["ocf_to_ni"][t_sig, j])
                    w8_auth = (
                        is_ab20 and (not w8_crack) and (not xq_blow)
                        and np.isfinite(r_yoy_v) and (r_yoy_v >= 0.15)
                        and ((not np.isfinite(g_chg_v)) or g_chg_v >= 0.0)
                        and ((not np.isfinite(inv_g_v)) or inv_g_v <= 0.10)
                        and ((not np.isfinite(ocf_v)) or ocf_v >= 0.50)
                    )
                    if w8_auth and (float(mkt["r20"][t_sig, j]) >= 0.08):
                        pos["strat"] = "S3"
                        pos["upgraded"] = True
                        conflict_counts["case_c_s1_to_s3_upgrades"] += 1
                if pos["strat"] == "S1":  # still S1
                    if hold_d >= 3 and cur_gain <= -0.08:
                        exit_reason = "S1_T3_FAIL_CUT"
                    elif is_brk20 and hold_d >= 5:
                        exit_reason = "S1_MA20_BREAK"
                    elif hold_d >= 12:
                        exit_reason = "S1_MAX12D_EXIT"
            elif pos["strat"] == "S2":
                if hold_d >= 10 and cur_gain < 0.0:
                    exit_reason = "S2_10D_NO_EXCESS"
                elif hold_d >= 15:
                    exit_reason = "S2_MAX15D_EXIT"
            elif pos["strat"] == "PHARMA":
                if ov_flag == 1:
                    exit_reason = "S4_TMT_OVERSOLD_REV"
                    conflict_counts["case_d_tmt_oversold_rebound"] += 1
                elif st != "S4_TECH_DEFENSIVE_PHARMA" and hold_d >= 5:
                    exit_reason = "S4_REGIME_END"
                elif hold_d >= 10:
                    exit_reason = "PHARMA_MAX10D"
            elif pos["strat"] == "S3":
                if is_brk20:
                    exit_reason = "S3_MA20_BREAK"
                elif hold_d >= 90:
                    exit_reason = "S3_MAX90D"

            # Case D: S4_TECH_DEFENSIVE_PHARMA rotation on held Tech positions
            if exit_reason is None and st == "S4_TECH_DEFENSIVE_PHARMA" and mkt["sup"][t_sig, j] == tmt_sup_id:
                if mode == "ABL_BLANKET_TECH_SELL_S4":
                    exit_reason = "CASE_D_BLANKET_TECH_EXIT"
                    conflict_counts["case_d_tech_rotated_to_pharma"] += 1
                elif mode != "ABL_NO_DEFENSE_S4_CASH":
                    # Selective: rotate ONLY weak/crowded Tech (S2, or S3 with gain < +15% or below MA10)
                    is_weak_tech = (pos["strat"] == "S2") or (cur_gain < 0.15) or (not is_ab10)
                    if is_weak_tech:
                        exit_reason = "CASE_D_SELECTIVE_TECH_TO_PHARMA"
                        conflict_counts["case_d_tech_rotated_to_pharma"] += 1
                    else:
                        conflict_counts["case_d_tech_s3_preserved"] += 1

            if exit_reason is not None and mkt["sell_ok"][t_exec, j]:
                ao_x = float(mkt["adj_open"][t_exec, j])
                ao_e = pos["entry_px"]
                if np.isfinite(ao_x) and ao_x > 0:
                    ret_n = (ao_x * (1.0 - COST_SELL)) / (ao_e * (1.0 + COST_BUY)) - 1.0
                    trades.append({
                        "strategy": pos["strat"], "upgraded": pos["upgraded"],
                        "entry_date": pos["entry_date"], "exit_date": str(dates_ev[k + 1]),
                        "ticker": str(mkt["tickers"][j]), "hold_days": t_exec - pos["t_enter"],
                        "ret": ret_n, "reason": exit_reason,
                    })
                    continue
            surviving.append(pos)
        positions = surviving

        # Step 3: Target slots & new entries at t_exec open
        budget = state_budgets[st]
        if vw == 0.0:
            max_total = 0
        elif vw == 0.5:
            max_total = min(3, budget["max_slots"])
        else:
            max_total = budget["max_slots"]

        # Case B: Scan candidates across active strategies
        v3_eod_now = float(sub.loc[k, "v3_score_eod"]) if pd.notna(sub.loc[k, "v3_score_eod"]) else 0.0
        c_s1 = select_cohort(mkt, t_sig, "S1_OVERSOLD", max_n=6) if (st == "S1_POLICY_BURST" or v3_eod_now >= 60.0) else np.array([], dtype=int)
        c_s2 = select_cohort(mkt, t_sig, "S2_ROTATION", max_n=8) if st in ("S1_POLICY_BURST", "S2_FAST_ROTATION", "S3_UNIPOLAR_MAINTREND", "S4_TECH_DEFENSIVE_PHARMA") else np.array([], dtype=int)
        c_s3 = select_cohort(mkt, t_sig, "S3_MAINTREND", max_n=8) if st in ("S1_POLICY_BURST", "S2_FAST_ROTATION", "S3_UNIPOLAR_MAINTREND", "S4_TECH_DEFENSIVE_PHARMA") else np.array([], dtype=int)
        c_ph = select_cohort(mkt, t_sig, "PHARMA_DEF", max_n=6) if (st == "S4_TECH_DEFENSIVE_PHARMA" and mode != "ABL_NO_DEFENSE_S4_CASH") else np.array([], dtype=int)
        if ov_flag == 1 and st in ("S2_FAST_ROTATION", "S3_UNIPOLAR_MAINTREND"):
            # Oversold TMT rebound adds TECH_TMT to S2/S3 preference
            c_tmt = select_cohort(mkt, t_sig, "TECH_TMT", max_n=4)
            if len(c_tmt) > 0:
                c_s2 = np.unique(np.concatenate([c_tmt, c_s2]))

        if (len(c_s1) > 0) + (len(c_s2) > 0) + (len(c_s3) > 0) >= 2:
            conflict_counts["case_b_same_day_multi_sig"] += 1

        # Case A: If S1 fires while holding full 5 slots (including healthy S3 >= +15%), test waterfall vs naive kill
        if st == "S1_POLICY_BURST" and len(c_s1) > 0 and len(positions) >= max_total and max_total > 0:
            has_healthy_s3 = any((p["strat"] == "S3" and p["cur_gain"] >= 0.15) for p in positions)
            if has_healthy_s3:
                if mode == "ABL_NAIVE_LIQ_S3_FOR_S1":
                    # Bad baseline: liquidate healthy S3 first to make room for S1!
                    s3_idx = [idx_p for idx_p, p in enumerate(positions) if p["strat"] == "S3"]
                    if s3_idx:
                        ev_p = positions.pop(s3_idx[0])
                        j_ev = ev_p["j"]
                        ao_x = float(mkt["adj_open"][t_exec, j_ev])
                        if np.isfinite(ao_x) and ao_x > 0:
                            ret_n = (ao_x * (1.0 - COST_SELL)) / (ev_p["entry_px"] * (1.0 + COST_BUY)) - 1.0
                            trades.append({
                                "strategy": ev_p["strat"], "upgraded": ev_p["upgraded"],
                                "entry_date": ev_p["entry_date"], "exit_date": str(dates_ev[k + 1]),
                                "ticker": str(mkt["tickers"][j_ev]), "hold_days": t_exec - ev_p["t_enter"],
                                "ret": ret_n, "reason": "NAIVE_LIQ_HEALTHY_S3_FOR_S1",
                            })
                        conflict_counts["case_a_s3_killed_naive"] += 1
                else:
                    # Protected waterfall: (1) idle cash handled automatically, (2) evict weakest stagnant S2 (<+10%) ONLY, never touch S3>=15%!
                    conflict_counts["case_a_s3_protected"] += 1
                    s2_weak = [(idx_p, p["cur_gain"]) for idx_p, p in enumerate(positions) if p["strat"] == "S2" and p["cur_gain"] < 0.10]
                    if s2_weak:
                        s2_weak.sort(key=lambda x: x[1])
                        ev_p = positions.pop(s2_weak[0][0])
                        j_ev = ev_p["j"]
                        ao_x = float(mkt["adj_open"][t_exec, j_ev])
                        if np.isfinite(ao_x) and ao_x > 0:
                            ret_n = (ao_x * (1.0 - COST_SELL)) / (ev_p["entry_px"] * (1.0 + COST_BUY)) - 1.0
                            trades.append({
                                "strategy": ev_p["strat"], "upgraded": ev_p["upgraded"],
                                "entry_date": ev_p["entry_date"], "exit_date": str(dates_ev[k + 1]),
                                "ticker": str(mkt["tickers"][j_ev]), "hold_days": t_exec - ev_p["t_enter"],
                                "ret": ret_n, "reason": "CASE_A_EVICT_WEAK_S2_FOR_S1",
                            })
                        conflict_counts["case_a_s2_evicted"] += 1

        # Fill available slots honoring Wave 10 SW2 (max 1) and Super-Sector (max 2) caps
        cand_by_strat = {"S1": c_s1, "S2": c_s2, "S3": c_s3, "PHARMA": c_ph}
        held_j = {p["j"] for p in positions}
        sw2_cnt = {}
        sup_cnt = {}
        strat_cnt = {"S1": 0, "S2": 0, "S3": 0, "PHARMA": 0}
        for p in positions:
            s2id = int(mkt["sw2"][t_sig, p["j"]])
            spid = int(mkt["sup"][t_sig, p["j"]])
            sw2_cnt[s2id] = sw2_cnt.get(s2id, 0) + 1
            sup_cnt[spid] = sup_cnt.get(spid, 0) + 1
            strat_cnt[p["strat"]] = strat_cnt.get(p["strat"], 0) + 1

        for s_name in prio_map[st]:
            if len(positions) >= max_total:
                break
            cap_s = budget.get(s_name, 0)
            if strat_cnt.get(s_name, 0) >= cap_s:
                continue
            for j in cand_by_strat.get(s_name, []):
                if len(positions) >= max_total or strat_cnt.get(s_name, 0) >= cap_s:
                    break
                j = int(j)
                if j in held_j:
                    continue
                s2id = int(mkt["sw2"][t_sig, j])
                spid = int(mkt["sup"][t_sig, j])
                if sw2_cnt.get(s2id, 0) >= 1:
                    continue
                if sup_cnt.get(spid, 0) >= 2:
                    continue
                ao_e = float(mkt["adj_open"][t_exec, j])
                if not (np.isfinite(ao_e) and ao_e > 0):
                    continue
                positions.append({
                    "j": j, "strat": s_name, "upgraded": False,
                    "t_enter": t_exec, "entry_date": str(dates_ev[k + 1]),
                    "entry_px": ao_e, "peak_px": ao_e, "cur_gain": 0.0,
                    "pending_exit": None,
                })
                held_j.add(j)
                sw2_cnt[s2id] = sw2_cnt.get(s2id, 0) + 1
                sup_cnt[spid] = sup_cnt.get(spid, 0) + 1
                strat_cnt[s_name] = strat_cnt.get(s_name, 0) + 1

        # Compute portfolio open->open daily return on [t_exec -> t_exec + 1]
        if k + 2 < n_days and len(positions) > 0:
            slot_w = 0.20 if vw >= 0.5 else 0.0
            # Note: in Valve 50% mode, max_total=3 at 10% weight or 2.5 slots -> scale so total gross <= vw
            w_per_slot = min(0.20, vw / max(len(positions), 1)) if vw < 1.0 else 0.20
            day_r = 0.0
            for p in positions:
                j = p["j"]
                px0 = float(mkt["adj_open"][t_exec, j])
                px1 = float(mkt["adj_open"][t_exec + 1, j])
                if np.isfinite(px0) and px0 > 0 and np.isfinite(px1) and px1 > 0:
                    r_j = px1 / px0 - 1.0
                    if p["t_enter"] == t_exec:
                        r_j -= COST_BUY
                    day_r += w_per_slot * r_j
            daily_rets[k + 1] = day_r

    # Close remaining positions at end of slice
    t_last = d2i[str(dates_ev[-1])]
    for p in positions:
        j = p["j"]
        ao_x = float(mkt["adj_open"][t_last, j])
        if np.isfinite(ao_x) and ao_x > 0:
            ret_n = (ao_x * (1.0 - COST_SELL)) / (p["entry_px"] * (1.0 + COST_BUY)) - 1.0
            trades.append({
                "strategy": p["strat"], "upgraded": p["upgraded"],
                "entry_date": p["entry_date"], "exit_date": str(dates_ev[-1]),
                "ticker": str(mkt["tickers"][j]), "hold_days": t_last - p["t_enter"],
                "ret": ret_n, "reason": "END_OF_SLICE",
            })

    metrics = compute_equity_metrics(daily_rets[1:], dates_ev[1:], bench_rets[1:])
    tdf = pd.DataFrame(trades)
    trade_stats = {
        "n_trades": int(len(tdf)),
        "win_rate_pct": round(float((tdf["ret"] > 0).mean() * 100.0), 1) if len(tdf) else 0.0,
        "mean_trade_ret_pct": round(float(tdf["ret"].mean() * 100.0), 2) if len(tdf) else 0.0,
        "by_strategy": {},
    }
    if not tdf.empty:
        for st_n, grp in tdf.groupby("strategy"):
            trade_stats["by_strategy"][str(st_n)] = {
                "n": int(len(grp)),
                "win_rate_pct": round(float((grp["ret"] > 0).mean() * 100.0), 1),
                "mean_ret_pct": round(float(grp["ret"].mean() * 100.0), 2),
                "mean_hold_days": round(float(grp["hold_days"].mean()), 1),
            }
        up_g = tdf[tdf["upgraded"] == True]
        trade_stats["upgraded_s1_to_s3"] = {
            "n": int(len(up_g)),
            "win_rate_pct": round(float((up_g["ret"] > 0).mean() * 100.0), 1) if len(up_g) else 0.0,
            "mean_ret_pct": round(float(up_g["ret"].mean() * 100.0), 2) if len(up_g) else 0.0,
            "mean_hold_days": round(float(up_g["hold_days"].mean()), 1) if len(up_g) else 0.0,
        }
    return {
        "mode": mode,
        "portfolio_metrics": metrics,
        "trade_stats": trade_stats,
        "conflict_events": conflict_counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["build", "eval"], required=True)
    args = parser.parse_args()

    cache_dir = OUT_DIR / "_tmp_mmap_11b"
    t_start = time.time()
    if args.phase == "build":
        log("=== Task 11B Phase BUILD (Strict PIT, <2GB RSS) ===")
        build_mmap_cache(cache_dir)
        return

    log("=== Task 11B Phase EVAL (mmap_mode='r', Strict PIT, <2GB RSS) ===")
    reg = build_daily_regime_panel()
    mkt = load_mmap_market(cache_dir)

    study1 = run_study_1_post_bottom_relay(mkt, reg)
    study2 = run_study_2_5state_distribution_and_proxies(mkt, reg)

    log("Running Study 3: Combined 5-Slot Portfolio & Conflict-Day Priority Engine Ablations...")
    modes = [
        "PROD_5STATE_PROTECT_S3",
        "ABL_NAIVE_LIQ_S3_FOR_S1",
        "ABL_STATIC_EQ_PRIORITY",
        "ABL_NO_S1_TO_S3_HANDOFF",
        "ABL_BLANKET_TECH_SELL_S4",
        "ABL_NO_DEFENSE_S4_CASH",
    ]
    study3_train = {}
    study3_blind = {}
    for m_name in modes:
        log(f"  Simulating {m_name} (2016-2024 Train)...")
        study3_train[m_name] = simulate_combined_5slot_portfolio(mkt, reg, "2016-01-04", "2024-12-31", mode=m_name)
    for m_name in ("PROD_5STATE_PROTECT_S3", "ABL_NAIVE_LIQ_S3_FOR_S1", "ABL_NO_S1_TO_S3_HANDOFF", "ABL_BLANKET_TECH_SELL_S4"):
        log(f"  Simulating {m_name} (2025-2026 Blind Check)...")
        study3_blind[m_name] = simulate_combined_5slot_portfolio(mkt, reg, "2025-01-02", "2026-11-27", mode=m_name)

    latest = reg.iloc[-1]
    latest_reading = {
        "signal_eod_date": str(latest["date"]),
        "state_5_eod": str(latest["state_5_eod"]),
        "valve_weight_eod": float(latest["valve_weight_eod"]),
        "s1_raw_trig_eod": bool(latest["s1_raw_trig_eod"]),
        "s1_burst_window_eod": bool(latest["s1_burst_window_eod"]),
        "tmt_oversold_rebound_eod": int(latest["tmt_oversold_rebound_eod"]),
        "pct_above_ma60": round(float(latest["pct_above_ma60"]), 4),
        "mkt_amt_pct250": round(float(latest["mkt_amt_pct250"]), 4),
        "v3_score_eod": float(latest["v3_score_eod"]),
        "csi300_cc_ret_pct": round(float(latest["csi300_cc_ret"] * 100.0), 2),
    }

    stats_out = {
        "metadata": {
            "deliverable": "Wave11_Task11B_Cross_Strategy_Relay_Stats",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "train_window": "2016-01-04 to 2024-12-31 (strict PIT, t+H <= 2024-12-31)",
            "blind_oos_window": "2025-01-02 to 2026-11-27 (non-tuned check)",
            "eval_peak_rss_mb": get_rss_mb(),
            "elapsed_sec": round(time.time() - t_start, 1),
            "pit_compliance": {
                "zero_akshare_yfinance": True,
                "sqlite_mode_ro": True,
                "zero_d8_sellside_ratings": True,
                "friction_rt_bps": 30,
                "isolation_from_v22_youzi": True,
            },
        },
        "study1_post_bottom_relay_anatomy": study1,
        "study2_5state_distribution_and_proxies": study2,
        "study3_conflict_priority_simulations": {
            "train_2016_2024": study3_train,
            "blind_2025_2026": study3_blind,
        },
        "latest_signal_reading": latest_reading,
    }

    out_stats_path = OUT_DIR / "cross_strategy_relay_stats.json"
    with open(out_stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, ensure_ascii=False, indent=2)
    log(f"[EVAL] Saved {out_stats_path} | Peak RSS={get_rss_mb():.1f}MB | Elapsed={time.time() - t_start:.1f}s")
    assert get_rss_mb() < 2048.0, f"EVAL RSS exceeded 2.0GB: {get_rss_mb()}"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
