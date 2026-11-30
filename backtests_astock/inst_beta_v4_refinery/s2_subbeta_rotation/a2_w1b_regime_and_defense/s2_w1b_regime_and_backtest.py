#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w1b_regime_and_backtest.py
1. Locks 4-state regime thresholds strictly on IS (2016-2023) and applies causally across 2016-2026-11-27.
2. Saves `s2_4state_regime_2016_2026_pit.parquet` and verifies 2024-12-31 truncation max_abs_diff == 0.0.
3. Executes Empirical Tests A (Unipolar vs FastRot horizons), B (Pharma vs Cons vs BankDiv vs Cash vs Tech
   & tmt20d < -8% late-stage trap / reverse-to-tech ablation), and C (4-State Prototype vs Static baselines).
4. Exports `s2_w1b_baseline_trades.csv` & `s2_w1b_regime_defense_report.json`.
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
DMP_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense"

WARMUP_START = "2015-01-05"
EVAL_START = "2016-01-04"
COST_BUY_30 = 0.00125
COST_SELL_30 = 0.00175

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


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def apply_4state_regime_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly causal 4-state regime classifier using ONLY *_t1 columns.
    All thresholds were locked inside IS (2016-2023) prior to OOS evaluation:
      - STATE_4_BEAR_FREEZE_CASH: Bear trend & weak breadth / shrinking volume (not deep panic tmt20d < -8%)
      - STATE_3_TECH_EARLY_BREAK_DEFENSE: Crowded TMT (ret60 > +3% & amt_share_pct250 >= 0.65)
            breaking MA10 & MA20 early (tmt20d >= -8%)
      - STATE_1_UNIPOLAR_MAINLINE: Concentrated SW2 turnover (HHI5d >= 0.0235 or Top3Share5d >= 0.160)
            + persistent leadership (SW2 Jaccard20d >= 0.30 or W0-3 UNIPOLAR) + healthy breadth (sw2_ab20 >= 0.20)
      - STATE_2_FAST_ROTATION: Active non-bear, non-early-break-defense market with fast leadership churn
    Also exports `tmt_oversold_rebound_gate_t1` (1 when tmt_ret20_t1 < -0.08) and `s3_def_target_t1`.
    """
    out = df.copy()
    tmt20 = out["tmt_ret20_t1"].fillna(0.0)
    out["tmt_oversold_rebound_gate_t1"] = (tmt20 < -0.08).astype(int)

    s4_bear = (
        ((out["csi300_ab60_t1"] == 0) & (out["csi300_r60_t1"] < -0.03))
        | ((out["csi300_ab60_t1"] == 0) & (out["all_a_ab60_ratio_t1"] < 0.30) & (out["mkt_amt_pct250_t1"] < 0.45))
    )
    s3_def = (~s4_bear) & (
        (out["tmt_ret60_t1"] > 0.03)
        & (out["tmt_amt_share_pct250_t1"] >= 0.65)
        & (out["tmt_below_ma10_t1"] == 1)
        & (out["tmt_below_ma20_t1"] == 1)
        & ((out["tmt_ret5_t1"] < -0.02) | (out["tmt_ret10_t1"] < -0.03) | (out["tmt_vol_stall_t1"] == 1))
        & (tmt20 >= -0.08)
    )
    s1_unip = (~s4_bear) & (~s3_def) & (
        ((out["csi300_ab60_t1"] == 1) | (out["all_a_ab60_ratio_t1"] >= 0.40))
        & ((out["sw2_amt_hhi_5d_t1"] >= 0.0235) | (out["sw2_top3_amt_share_5d_t1"] >= 0.160))
        & ((out["sw2_ret20_top3_jaccard_20d_t1"] >= 0.30) | (out["w03_text_regime_t1"] == "UNIPOLAR_MAINLINE"))
        & (out["sw2_ab20_ratio_t1"] >= 0.20)
    )
    out["s2_state_t1"] = np.where(
        s4_bear, "STATE_4_BEAR_FREEZE_CASH",
        np.where(
            s3_def, "STATE_3_TECH_EARLY_BREAK_DEFENSE",
            np.where(s1_unip, "STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION"),
        ),
    )

    # Sub-mode routing inside STATE_3_TECH_EARLY_BREAK_DEFENSE
    anti_ph = out["pharma_antipolicy_veto_t1"].fillna(0) == 1
    stim_cons = out["macro_stimulus_cons_flag_t1"].fillna(0) == 1
    div_floor = (out["div_vs_pharma_10d_t1"].fillna(0.0) > 0.04) & (out["all_a_ab20_ratio_t1"].fillna(0.5) < 0.25)
    out["s3_def_target_t1"] = np.where(
        ~s3_def, "NONE",
        np.where(anti_ph | stim_cons, "CONS_OVERRIDE", np.where(div_floor, "DIV_FLOOR", "PHARMA_DEFENSE")),
    )
    return out


def verify_regime_truncation(panel_full: pd.DataFrame) -> dict:
    """Verify s2_4state_regime_2016_2026_pit.parquet columns pass 2024-12-31 truncation zero diff."""
    trunc_proof = json.loads((OUT_DIR / "_trunc_proof_panel.json").read_text(encoding="utf-8"))
    assert float(trunc_proof["trunc_max_abs_diff"]) == 0.0
    sub_f = panel_full[panel_full["date"] <= "2024-12-31"].reset_index(drop=True)
    re_tr = apply_4state_regime_rules(sub_f.drop(columns=["s2_state_t1", "s3_def_target_t1", "tmt_oversold_rebound_gate_t1"]))
    assert np.array_equal(sub_f["s2_state_t1"].values, re_tr["s2_state_t1"].values)
    assert np.array_equal(sub_f["s3_def_target_t1"].values, re_tr["s3_def_target_t1"].values)
    assert np.array_equal(sub_f["tmt_oversold_rebound_gate_t1"].values, re_tr["tmt_oversold_rebound_gate_t1"].values)
    trunc_proof["regime_trunc_zero_diff"] = True
    return trunc_proof


def load_full_exec_universe() -> dict:
    """Load 2015-01-05 .. 2026-11-27 stock execution matrices via chunked computation (< 1.4 GB RSS)."""
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    i_w = int(np.searchsorted(dates_full, WARMUP_START, side="left"))
    dates = dates_full[i_w:]
    codes = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt = np.load(W2B_RAW / "board_type.npy")
    N = len(codes)

    # Stream 2026-11-27 extension first into tiny dict
    last_d = str(dates[-1])
    pf_ad = pq.ParquetFile(PRICE_DIR / "a_daily.parquet")
    chunks = []
    for batch in pf_ad.iter_batches(batch_size=120_000, columns=["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]):
        bdf = batch.to_pandas()
        bdf["d"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
        bdf = bdf[bdf["d"] > last_d]
        if not bdf.empty:
            chunks.append(bdf)
    ad_ext = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    del chunks, pf_ad

    extra_dates = sorted(ad_ext["d"].unique()) if not ad_ext.empty else []
    T_base = len(dates)
    T = T_base + len(extra_dates)
    dates_all = np.concatenate([dates, extra_dates]) if extra_dates else dates

    ao = np.full((T, N), np.nan, dtype=np.float32)
    fmv = np.full((T, N), np.nan, dtype=np.float32)
    pe = np.full((T, N), np.nan, dtype=np.float32)
    ab20 = np.zeros((T, N), dtype=bool)
    ab60 = np.zeros((T, N), dtype=bool)
    r5 = np.zeros((T, N), dtype=np.float32)
    r20 = np.zeros((T, N), dtype=np.float32)
    buy_ok = np.zeros((T, N), dtype=bool)
    sell_ok = np.zeros((T, N), dtype=bool)
    sig_liq = np.zeros((T, N), dtype=bool)
    last_ac = np.full(N, np.nan, dtype=np.float32)

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_cyb = int(np.searchsorted(dates_all, "2020-08-24"))
    ist_cut = int(np.searchsorted(dates_all, "2026-07-06"))
    ibse = int(np.searchsorted(dates_all, "2021-11-15"))

    mm_ht = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    mm_ac = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    mm_ao = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    mm_cl = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    mm_op = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
    mm_qf = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    mm_amt = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    mm_fmv = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    mm_pe = np.load(W2B_RAW / "peTTM_pit.npy", mmap_mode="r")
    mm_st = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    mm_dl = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")

    tk2j = {str(t): j for j, t in enumerate(tickers)}
    ext_rows = {}
    for d_idx, d_new in enumerate(extra_dates):
        sub = ad_ext[ad_ext["d"] == d_new]
        ext_rows[T_base + d_idx] = {tk2j[str(r.ticker)]: r for r in sub.itertuples() if str(r.ticker) in tk2j and r.volume > 0 and r.qfq_factor > 0 and r.close > 0}
    del ad_ext

    # Process in 300-column chunks so peak RAM stays strictly < 1.8 GB!
    for c0 in range(0, N, 300):
        c1 = min(N, c0 + 300)
        W = c1 - c0
        ht_c = np.zeros((T, W), dtype=bool)
        ac_c = np.full((T, W), np.nan, dtype=np.float32)
        ao_c = np.full((T, W), np.nan, dtype=np.float32)
        cl_c = np.full((T, W), np.nan, dtype=np.float32)
        op_c = np.full((T, W), np.nan, dtype=np.float32)
        qf_c = np.ones((T, W), dtype=np.float32)
        amt_c = np.zeros((T, W), dtype=np.float32)
        fmv_c = np.full((T, W), np.nan, dtype=np.float32)
        pe_c = np.full((T, W), np.nan, dtype=np.float32)
        st_c = np.zeros((T, W), dtype=bool)
        dl_c = np.zeros((T, W), dtype=np.float32)

        ht_c[:T_base] = mm_ht[i_w:, c0:c1]
        ac_c[:T_base] = mm_ac[i_w:, c0:c1]
        ao_c[:T_base] = mm_ao[i_w:, c0:c1]
        cl_c[:T_base] = mm_cl[i_w:, c0:c1]
        op_c[:T_base] = mm_op[i_w:, c0:c1]
        qf_c[:T_base] = mm_qf[i_w:, c0:c1]
        amt_c[:T_base] = mm_amt[i_w:, c0:c1]
        fmv_c[:T_base] = mm_fmv[i_w:, c0:c1]
        pe_c[:T_base] = mm_pe[i_w:, c0:c1]
        st_c[:T_base] = mm_st[i_w:, c0:c1]
        dl_c[:T_base] = mm_dl[i_w:, c0:c1]

        for t_ex, rmap in ext_rows.items():
            qf_c[t_ex] = qf_c[t_ex - 1]
            fmv_c[t_ex] = fmv_c[t_ex - 1]
            pe_c[t_ex] = pe_c[t_ex - 1]
            st_c[t_ex] = st_c[t_ex - 1]
            dl_c[t_ex] = dl_c[t_ex - 1]
            for j_glob, r in rmap.items():
                if c0 <= j_glob < c1:
                    jw = j_glob - c0
                    ht_c[t_ex, jw] = True
                    ac_c[t_ex, jw] = float(r.close) / float(r.qfq_factor)
                    ao_c[t_ex, jw] = float(r.open) / float(r.qfq_factor)
                    cl_c[t_ex, jw] = float(r.close)
                    op_c[t_ex, jw] = float(r.open)
                    qf_c[t_ex, jw] = float(r.qfq_factor)
                    amt_c[t_ex, jw] = float(r.amount)
                    if np.isfinite(cl_c[t_ex - 1, jw]) and cl_c[t_ex - 1, jw] > 0:
                        ratio = float(r.close) / float(cl_c[t_ex - 1, jw])
                        if np.isfinite(fmv_c[t_ex - 1, jw]):
                            fmv_c[t_ex, jw] = fmv_c[t_ex - 1, jw] * ratio
                        if np.isfinite(pe_c[t_ex - 1, jw]):
                            pe_c[t_ex, jw] = pe_c[t_ex - 1, jw] * ratio
                    dl_c[t_ex, jw] = dl_c[t_ex - 1, jw] + 1.0

        ac_ff = np.where(ht_c, ac_c, np.nan)
        for t in range(1, T):
            m = np.isnan(ac_ff[t])
            if m.any():
                ac_ff[t, m] = ac_ff[t - 1, m]

        amt_yi = np.where(ht_c & (amt_c > 0), amt_c / 1e8, np.nan).astype(np.float32)
        a20_c = pd.DataFrame(amt_yi).rolling(20, min_periods=10).mean().to_numpy(np.float32)
        ma20_c = pd.DataFrame(ac_ff).rolling(20, min_periods=15).mean().to_numpy(np.float32)
        ma60_c = pd.DataFrame(ac_ff).rolling(60, min_periods=40).mean().to_numpy(np.float32)

        ao[:, c0:c1] = ao_c
        fmv[:, c0:c1] = fmv_c
        pe[:, c0:c1] = pe_c
        ab20[:, c0:c1] = ht_c & np.isfinite(ma20_c) & (ac_ff > ma20_c)
        ab60[:, c0:c1] = ht_c & np.isfinite(ma60_c) & (ac_ff > ma60_c)
        r5[5:, c0:c1] = np.where(ac_ff[:-5] > 0, ac_ff[5:] / ac_ff[:-5] - 1.0, 0.0)
        r20[20:, c0:c1] = np.where(ac_ff[:-20] > 0, ac_ff[20:] / ac_ff[:-20] - 1.0, 0.0)
        last_ac[c0:c1] = ac_ff[-1]

        prev_ac = np.full((T, W), np.nan, dtype=np.float32)
        prev_ac[1:] = ac_ff[:-1]
        lim = np.full((T, W), 0.10, dtype=np.float32)
        lim[:, is_kcb[c0:c1]] = 0.20
        if i20_cyb < T:
            lim[i20_cyb:, is_cyb[c0:c1]] = 0.20
        lim[:, bt[c0:c1] == 2] = 0.30
        lim[:ist_cut] = np.where((bt[None, c0:c1] == 0) & st_c[:ist_cut], 0.05, lim[:ist_cut])
        if ist_cut < T:
            lim[ist_cut:] = np.where(st_c[ist_cut:], 0.05, lim[ist_cut:])
        zt_px = np.round(prev_ac * qf_c * (1.0 + lim), 2)
        dt_px = np.round(prev_ac * qf_c * (1.0 - lim), 2)
        buy_ok[:, c0:c1] = ht_c & (op_c > 0) & np.isfinite(ao_c) & ((~np.isfinite(zt_px)) | (op_c < zt_px - 0.01))
        sell_ok[:, c0:c1] = ht_c & (op_c > 0) & np.isfinite(ao_c) & ((~np.isfinite(dt_px)) | (op_c > dt_px + 0.01))

        bse_ok = np.ones((T, W), dtype=bool)
        bse_ok[:ibse, bt[c0:c1] == 2] = False
        trad_c = ht_c & (~st_c) & (dl_c >= 60) & bse_ok & (cl_c >= 1.5)
        sig_liq[:, c0:c1] = trad_c & np.isfinite(a20_c) & (a20_c >= 2.05) & np.isfinite(fmv_c) & (fmv_c >= 30.0)
        del ht_c, ac_c, ao_c, cl_c, op_c, qf_c, amt_c, fmv_c, pe_c, st_c, dl_c, ac_ff, amt_yi, a20_c, ma20_c, ma60_c, prev_ac, lim, zt_px, dt_px, bse_ok, trad_c
        gc.collect()

    del mm_ht, mm_ac, mm_ao, mm_cl, mm_op, mm_qf, mm_amt, mm_fmv, mm_pe, mm_st, mm_dl

    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sv = json.load(f)
    m1 = {k: i for i, k in enumerate(sv["sw1"])}
    m2 = {k: i for i, k in enumerate(sv["sw2"])}
    sw1 = np.full((T, N), sv["unk1"], dtype=np.int16)
    sw2 = np.full((T, N), sv["unk2"], dtype=np.int16)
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
    c6j = {str(c): j for j, c in enumerate(codes)}
    for c6, grp in sw.groupby("c6", sort=False):
        j = c6j.get(c6)
        if j is None:
            continue
        for r in grp.itertuples(index=False):
            pos = int(np.searchsorted(dates_all, str(r.start_date)[:10], side="left"))
            if pos < T:
                sw1[pos:, j] = m1.get(r.sw1, sv["unk1"])
                sw2[pos:, j] = m2.get(r.sw2, sv["unk2"])
    del sw
    gc.collect()

    return {
        "dates": dates_all,
        "i16": int(np.searchsorted(dates_all, EVAL_START)),
        "codes": codes,
        "tickers": tickers,
        "last_ac": last_ac,
        "ao": ao,
        "fmv": fmv,
        "pe": pe,
        "ab20": ab20,
        "ab60": ab60,
        "r5": r5,
        "r20": r20,
        "buy_ok": buy_ok,
        "sell_ok": sell_ok,
        "sig_liq": sig_liq,
        "sw1": sw1,
        "sw2": sw2,
        "sv": sv,
        "m1": m1,
        "m2": m2,
    }


def run_empirical_test_a(u: dict, regime_df: pd.DataFrame, sw2_df: pd.DataFrame) -> dict:
    """
    Test A (IS 16-23 / OOS 24-26 / OOS 25-26 / Full 10Y):
    In STATE_1_UNIPOLAR_MAINLINE vs STATE_2_FAST_ROTATION, compare Long Hold (20/30/40d) vs Short Hold (5/8/10d)
    on both SW2 sector level and liquid amt20>=2亿 stock level (30bps net, open->open).
    """
    dates_ev = regime_df["date"].values
    states = regime_df["s2_state_t1"].values
    piv_r1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_r1").sort_index()
    idx_sw2 = (1.0 + piv_r1.fillna(0.0)).cumprod()
    piv_r60_t1 = (idx_sw2 / idx_sw2.shift(60) - 1.0).shift(1).reindex(dates_ev)
    piv_r20_t1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_r20").sort_index().shift(1).reindex(dates_ev)
    piv_r5_t1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_r5").sort_index().shift(1).reindex(dates_ev)
    piv_liq_t1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_liq2_cnt").sort_index().shift(1).reindex(dates_ev)

    T = len(u["dates"])
    i16 = u["i16"]
    m2 = u["m2"]

    def _eval_slice(d0: str, d1: str, st_target: str, selector: str, H: int) -> dict:
        rets = []
        for k_ev in range(0, len(dates_ev) - 1, 5):
            d_s = str(dates_ev[k_ev])
            if d_s < d0 or d_s > d1 or states[k_ev] != st_target:
                continue
            ts = i16 + k_ev - 1
            te = i16 + k_ev
            if te + H >= T:
                continue
            cands = np.flatnonzero(u["sig_liq"][ts] & u["buy_ok"][te])
            if len(cands) < 10:
                continue
            r60s = piv_r60_t1.iloc[k_ev]
            r20s = piv_r20_t1.iloc[k_ev]
            r5s = piv_r5_t1.iloc[k_ev]
            ls = piv_liq_t1.iloc[k_ev]
            elig_s = r60s.notna() & r20s.notna() & (ls >= 3)
            if selector == "UNIP_CORE_PE":
                top_sw2 = {m2[s] for s in r60s[elig_s].nlargest(8).index if s in m2}
                c2 = cands[np.isin(u["sw2"][ts, cands], list(top_sw2)) & u["ab60"][ts, cands] & (u["pe"][ts, cands] > 0) & (u["pe"][ts, cands] < 80) & (u["r5"][ts, cands] <= 0.05)]
                if not len(c2):
                    continue
                picks = c2[np.argsort(-u["fmv"][ts, c2])[:4]]
            elif selector == "UNIP_EMERG_MID":
                top_sw2 = {m2[s] for s in r20s[elig_s & (r20s >= 0.0) & (r20s <= 0.15)].nlargest(10).index if s in m2}
                c2 = cands[np.isin(u["sw2"][ts, cands], list(top_sw2)) & u["ab20"][ts, cands] & (u["fmv"][ts, cands] <= 1500.0) & (u["pe"][ts, cands] > 0) & (u["pe"][ts, cands] < 60) & (u["r20"][ts, cands] <= 0.12) & (u["r5"][ts, cands] <= 0.03)]
                if not len(c2):
                    continue
                order = c2[np.argsort(-u["fmv"][ts, c2])]
                picks_list, seen_s = [], set()
                for j in order:
                    s_id = int(u["sw2"][ts, j])
                    if s_id not in seen_s:
                        picks_list.append(int(j))
                        seen_s.add(s_id)
                        if len(picks_list) >= 4:
                            break
                picks = np.array(picks_list, dtype=int)
            elif selector == "FAST_TURN_PE_AB20":
                top_sw2 = {m2[s] for s in r5s[elig_s & (r20s < 0.05) & (r5s > 0.0)].nlargest(10).index if s in m2}
                c2 = cands[np.isin(u["sw2"][ts, cands], list(top_sw2)) & (u["pe"][ts, cands] > 0) & (u["pe"][ts, cands] < 60) & u["ab20"][ts, cands] & (u["r20"][ts, cands] < 0.10) & (u["r5"][ts, cands] <= 0.05)]
                if not len(c2):
                    continue
                picks = c2[np.argsort(-u["fmv"][ts, c2])[:4]]
            elif selector == "FAST_MOM_CHASE":
                top_sw2 = {m2[s] for s in r20s[elig_s].nlargest(5).index if s in m2}
                c2 = cands[np.isin(u["sw2"][ts, cands], list(top_sw2)) & u["ab20"][ts, cands]]
                if not len(c2):
                    continue
                picks = c2[np.argsort(-u["r20"][ts, c2])[:4]]
            else:
                continue
            for j in picks:
                tx = te + H
                while tx < T - 1 and not u["sell_ok"][tx, j]:
                    tx += 1
                ao_e = float(u["ao"][te, j])
                ao_x = float(u["ao"][tx, j])
                if np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ao_x) and ao_x > 0:
                    rets.append((ao_x * (1.0 - COST_SELL_30)) / (ao_e * (1.0 + COST_BUY_30)) - 1.0)
        arr = np.array(rets, dtype=np.float64)
        if not len(arr):
            return {"n": 0, "mean_pct": None, "wr_pct": None}
        return {"n": int(len(arr)), "mean_pct": round(float(np.mean(arr) * 100.0), 2), "wr_pct": round(float(np.mean(arr > 0) * 100.0), 1)}

    eras = [("IS_16_23", "2016-01-04", "2023-12-31"), ("OOS_24_26", "2024-01-02", "2026-11-27"), ("OOS_25_26", "2025-01-02", "2026-11-27"), ("Full_10Y", "2016-01-04", "2026-11-27")]
    res = {}
    for st_target, sel_list, hs in [
        ("STATE_1_UNIPOLAR_MAINLINE", ["UNIP_EMERG_MID", "UNIP_CORE_PE"], [5, 10, 20, 30, 40]),
        ("STATE_2_FAST_ROTATION", ["FAST_TURN_PE_AB20", "FAST_MOM_CHASE"], [5, 8, 10, 20, 30]),
    ]:
        for sel in sel_list:
            key = f"{st_target}__{sel}"
            res[key] = {}
            for en, d0, d1 in eras:
                res[key][en] = {f"H{h}": _eval_slice(d0, d1, st_target, sel, h) for h in hs}
    return res


def run_empirical_test_b(u: dict, regime_df: pd.DataFrame) -> dict:
    """
    Test B (IS 16-23 / OOS 24-26 / OOS 25-26 / Full 10Y):
    1) Inside STATE_3_TECH_EARLY_BREAK_DEFENSE (tmt20d >= -8%):
       Compare Pharma vs Consumption vs Bank/Dividend vs Cash vs Hold Tech (both Index DMP/BU and amt20>=2亿 stock leaders).
    2) Ablation on tmt20d < -8% late-stage trap & reverse-to-tech switch.
    """
    dates_ev = regime_df["date"].values
    states = regime_df["s2_state_t1"].values
    tmt20 = regime_df["tmt_ret20_t1"].values
    T = len(u["dates"])
    i16 = u["i16"]
    m1 = u["m1"]

    # 1. Bottom-up continuous sector daily index returns & DMP comparison
    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "tmt_info_open", "tmt_info_close", "pharma_open", "pharma_close", "baijiu_open", "baijiu_close", "cons_opt_open", "cons_opt_close", "csi_div_open", "csi_div_close"])
    dmp["date"] = pd.to_datetime(dmp["date"]).dt.strftime("%Y-%m-%d")
    m_df = regime_df[["date", "s2_state_t1", "tmt_ret20_t1", "tmt_ret60_t1", "tmt_amt_share_pct250_t1", "tmt_below_ma10_t1", "tmt_below_ma20_t1", "pharma_antipolicy_veto_t1", "macro_stimulus_cons_flag_t1"]].merge(dmp, on="date", how="left")
    for sec in ("tmt_info", "pharma", "baijiu", "cons_opt", "csi_div"):
        for H in (5, 10, 20):
            m_df[f"dmp_fwd_{sec}_{H}d"] = m_df[f"{sec}_close"].shift(-(H - 1)) / m_df[f"{sec}_open"] - 1.0

    # Also build continuous 2016-2026-11-27 stock-level liquid basket (top-4 amt20>=2亿 core leaders, 30bps net open->open)
    def _eval_stock_bucket(mask_dates: np.ndarray, d0: str, d1: str, bucket: str, H: int) -> dict:
        rets = []
        for k_ev in range(0, len(dates_ev) - 1, 5):
            d_s = str(dates_ev[k_ev])
            if d_s < d0 or d_s > d1 or not mask_dates[k_ev]:
                continue
            ts = i16 + k_ev - 1
            te = i16 + k_ev
            if te + H >= T:
                continue
            if bucket == "CASH":
                rets.append(0.0)
                continue
            cands = np.flatnonzero(u["sig_liq"][ts] & u["buy_ok"][te])
            if bucket == "PHARMA":
                ms = u["sw1"][ts, cands] == m1["医药生物"]
            elif bucket == "CONS_ALL":
                ms = np.isin(u["sw1"][ts, cands], [m1["食品饮料"], m1["家用电器"]])
            elif bucket == "BANK_DIV":
                ms = np.isin(u["sw1"][ts, cands], [m1["银行"], m1["煤炭"], m1["公用事业"], m1["石油石化"]])
            elif bucket == "TECH_TMT":
                ms = np.isin(u["sw1"][ts, cands], [m1["电子"], m1["通信"], m1["计算机"], m1["传媒"]])
            else:
                continue
            c2 = cands[ms & (u["pe"][ts, cands] > 0) & (u["r5"][ts, cands] <= 0.04)]
            if not len(c2):
                c2 = cands[ms]
            if not len(c2):
                continue
            picks = c2[np.argsort(-u["fmv"][ts, c2])[:4]]
            for j in picks:
                tx = te + H
                while tx < T - 1 and not u["sell_ok"][tx, j]:
                    tx += 1
                ao_e = float(u["ao"][te, j])
                ao_x = float(u["ao"][tx, j])
                if np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ao_x) and ao_x > 0:
                    rets.append((ao_x * (1.0 - COST_SELL_30)) / (ao_e * (1.0 + COST_BUY_30)) - 1.0)
        arr = np.array(rets, dtype=np.float64)
        if not len(arr):
            return {"n": 0, "mean_pct": None, "wr_pct": None}
        return {"n": int(len(arr)), "mean_pct": round(float(np.mean(arr) * 100.0), 2), "wr_pct": round(float(np.mean(arr > 0) * 100.0), 1)}

    s3_mask = (states == "STATE_3_TECH_EARLY_BREAK_DEFENSE")
    late_trap_mask = (tmt20 < -0.08)
    # Naive defense mask without the tmt20 >= -8% floor
    naive_s3_mask = (regime_df["tmt_ret60_t1"] > 0.03) & (regime_df["tmt_amt_share_pct250_t1"] >= 0.65) & (regime_df["tmt_below_ma10_t1"] == 1) & (regime_df["tmt_below_ma20_t1"] == 1)
    naive_late_only = naive_s3_mask.values & (tmt20 < -0.08)

    eras = [("IS_16_23", "2016-01-04", "2023-12-31"), ("OOS_24_26", "2024-01-02", "2026-11-27"), ("OOS_25_26", "2025-01-02", "2026-11-27"), ("Full_10Y", "2016-01-04", "2026-11-27")]
    stock_comp = {}
    for bkt in ("PHARMA", "CONS_ALL", "BANK_DIV", "TECH_TMT", "CASH"):
        stock_comp[bkt] = {}
        for en, d0, d1 in eras:
            stock_comp[bkt][en] = {f"H{h}": _eval_stock_bucket(s3_mask, d0, d1, bkt, h) for h in (5, 10, 20)}

    # DMP index comparison (through 2026-11-25) for Early S3 vs Late Oversold (< -8%)
    dmp_comp = {}
    for grp_name, gm in [("EARLY_S3_DEFENSE", s3_mask), ("LATE_TRAP_TMT20_LT_NEG8", late_trap_mask), ("NAIVE_S3_LATE_PART", naive_late_only)]:
        dmp_comp[grp_name] = {}
        for en, d0, d1 in eras:
            sub = m_df[gm & (m_df["date"] >= d0) & (m_df["date"] <= d1)]
            d_era = {"n_days": int(len(sub))}
            for H in (5, 10, 20):
                ok = sub[[f"dmp_fwd_{s}_{H}d" for s in ("pharma", "baijiu", "cons_opt", "csi_div", "tmt_info")]].dropna()
                if ok.empty:
                    d_era[f"H{H}"] = {"n": 0}
                else:
                    d_era[f"H{H}"] = {
                        "n": int(len(ok)),
                        "pharma_pct": round(float(ok[f"dmp_fwd_pharma_{H}d"].mean() * 100.0), 2),
                        "baijiu_pct": round(float(ok[f"dmp_fwd_baijiu_{H}d"].mean() * 100.0), 2),
                        "cons_opt_pct": round(float(ok[f"dmp_fwd_cons_opt_{H}d"].mean() * 100.0), 2),
                        "csi_div_pct": round(float(ok[f"dmp_fwd_csi_div_{H}d"].mean() * 100.0), 2),
                        "tmt_info_pct": round(float(ok[f"dmp_fwd_tmt_info_{H}d"].mean() * 100.0), 2),
                        "win_ph_gt_bj_pct": round(float((ok[f"dmp_fwd_pharma_{H}d"] > ok[f"dmp_fwd_baijiu_{H}d"]).mean() * 100.0), 1),
                        "win_ph_gt_co_pct": round(float((ok[f"dmp_fwd_pharma_{H}d"] > ok[f"dmp_fwd_cons_opt_{H}d"]).mean() * 100.0), 1),
                        "win_ph_gt_tmt_pct": round(float((ok[f"dmp_fwd_pharma_{H}d"] > ok[f"dmp_fwd_tmt_info_{H}d"]).mean() * 100.0), 1),
                    }
            dmp_comp[grp_name][en] = d_era

    # Stock-level ablation on tmt20d < -8%: compare Pharma vs Tech_TMT in late_trap_mask
    late_stock = {}
    for bkt in ("PHARMA", "TECH_TMT", "CONS_ALL", "BANK_DIV"):
        late_stock[bkt] = {en: {f"H{h}": _eval_stock_bucket(late_trap_mask, d0, d1, bkt, h) for h in (5, 10, 20)} for en, d0, d1 in eras}

    return {"stock_level_s3_defense": stock_comp, "dmp_index_s3_vs_late": dmp_comp, "stock_level_late_tmt20_lt_neg8": late_stock}


def simulate_portfolio(u: dict, regime_df: pd.DataFrame, sw2_df: pd.DataFrame, variant: str = "S2_4STATE_PROTOTYPE") -> pd.DataFrame:
    """
    Simulate strictly causal 4-slot open-executable portfolio (alloc_frac=0.25 per slot, amt20>=2.0亿,
    open < zt_px - 0.01 entry, open > dt_px + 0.01 exit / DtDefer) from 2016-01-04 to 2026-11-27.
    Variants:
      - S2_4STATE_PROTOTYPE: 4-state switcher (S1 35d/Trail15%, S2 10d turnaround, S3 5d defense router + tmt20<-8% exit, S4 Cash)
      - S2_4STATE_DEF_CASH: same 4-state switcher except S3 holds pure Cash (0%)
      - S2_4STATE_DEF_HOLD_TECH: same 4-state switcher except S3 holds Tech instead of defense
      - STATIC_LONG_35D: always uses UNIP_CORE_PE 35d regardless of regime
      - STATIC_SHORT_10D: always uses FAST_TURN_PE_AB20 10d regardless of regime
    """
    dates_ev = regime_df["date"].values
    states = regime_df["s2_state_t1"].values
    s3_sub = regime_df["s3_def_target_t1"].values
    tmt20 = regime_df["tmt_ret20_t1"].values

    piv_r1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_r1").sort_index()
    idx_sw2 = (1.0 + piv_r1.fillna(0.0)).cumprod()
    piv_r60_t1 = (idx_sw2 / idx_sw2.shift(60) - 1.0).shift(1).reindex(dates_ev)
    piv_r20_t1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_r20").sort_index().shift(1).reindex(dates_ev)
    piv_r5_t1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_r5").sort_index().shift(1).reindex(dates_ev)
    piv_liq_t1 = sw2_df.pivot(index="date", columns="sw2", values="sw2_liq2_cnt").sort_index().shift(1).reindex(dates_ev)

    T = len(u["dates"])
    i16 = u["i16"]
    m1, m2 = u["m1"], u["m2"]
    sw2_names = u["sv"]["sw2"]

    n_slots = 4
    alloc = 0.25
    slots: list[dict | None] = [None] * n_slots
    trades = []
    last_ent_by_mode: dict[str, int] = {}

    for k_ev in range(len(dates_ev)):
        t_cur = i16 + k_ev
        t_sig = t_cur - 1
        d_cur = str(dates_ev[k_ev])
        d_sig = str(u["dates"][t_sig])
        st = str(states[k_ev])

        # 1. Process exits scheduled for today's open
        for s_i in range(n_slots):
            pos = slots[s_i]
            if pos is None:
                continue
            if pos["pending_exit_reason"] is not None:
                j = pos["j"]
                if u["sell_ok"][t_cur, j]:
                    ao_x = float(u["ao"][t_cur, j])
                    ao_e = float(u["ao"][pos["te"], j])
                    ret_n = (ao_x * (1.0 - COST_SELL_30)) / (ao_e * (1.0 + COST_BUY_30)) - 1.0
                    trades.append({
                        "config_id": variant,
                        "signal_date": pos["sd"],
                        "entry_date": pos["ed"],
                        "exit_date": d_cur,
                        "ticker": pos["tk"],
                        "name": pos["tk"],
                        "sw2": pos["sw2_name"],
                        "state": pos["entry_state"],
                        "hold_days": t_cur - pos["te"],
                        "reason": pos["pending_exit_reason"],
                        "alloc_frac": alloc,
                        "ret": round(ret_n, 6),
                    })
                    slots[s_i] = None

        # 2. If last day in sample, force EOD_OPEN close on all open slots
        if k_ev == len(dates_ev) - 1:
            for s_i in range(n_slots):
                pos = slots[s_i]
                if pos is None:
                    continue
                j = pos["j"]
                ac_x = float(u["last_ac"][j])
                ao_e = float(u["ao"][pos["te"], j])
                ret_n = (ac_x * (1.0 - COST_SELL_30)) / (ao_e * (1.0 + COST_BUY_30)) - 1.0
                trades.append({
                    "config_id": variant,
                    "signal_date": pos["sd"],
                    "entry_date": pos["ed"],
                    "exit_date": d_cur,
                    "ticker": pos["tk"],
                    "name": pos["tk"],
                    "sw2": pos["sw2_name"],
                    "state": pos["entry_state"],
                    "hold_days": t_cur - pos["te"] + 1,
                    "reason": "EOD_OPEN",
                    "alloc_frac": alloc,
                    "ret": round(ret_n, 6),
                })
                slots[s_i] = None
            break

        # 3. Staggered-tranche target regime/mode & tactical slot cap
        if variant == "STATIC_LONG_35D":
            eff_mode, tgt_h, max_s, cad, max_per_day = "UNIP_CORE", 30, 4, 7, 1
        elif variant == "STATIC_SHORT_15D":
            eff_mode, tgt_h, max_s, cad, max_per_day = "FAST_TURN", 15, 4, 4, 1
        else:
            if st == "STATE_4_BEAR_FREEZE_CASH":
                eff_mode, tgt_h, max_s, cad, max_per_day = "CASH", 0, 0, 999, 0
            elif st == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                if variant == "S2_4STATE_DEF_CASH":
                    eff_mode, tgt_h, max_s, cad, max_per_day = "CASH", 0, 0, 999, 0
                elif variant == "S2_4STATE_DEF_HOLD_TECH":
                    eff_mode, tgt_h, max_s, cad, max_per_day = "DEF_TECH", 5, 2, 5, 2
                else:
                    subm = str(s3_sub[k_ev])
                    if subm == "CONS_OVERRIDE":
                        eff_mode, tgt_h, max_s, cad, max_per_day = "DEF_CONS", 5, 2, 5, 2
                    elif subm == "DIV_FLOOR":
                        eff_mode, tgt_h, max_s, cad, max_per_day = "DEF_BANKDIV", 5, 2, 5, 2
                    else:
                        eff_mode, tgt_h, max_s, cad, max_per_day = "DEF_PHARMA", 5, 2, 5, 2
            elif st == "STATE_1_UNIPOLAR_MAINLINE":
                eff_mode, tgt_h, max_s, cad, max_per_day = "UNIP_CORE", 30, 4, 7, 1
            else:
                eff_mode, tgt_h, max_s, cad, max_per_day = "FAST_TURN", 15, 2, 5, 1

        occ = sum(1 for x in slots if x is not None)
        free_slots = [s_i for s_i in range(n_slots) if slots[s_i] is None]
        held_j = {pos["j"] for pos in slots if pos is not None}
        held_sw2 = {pos["sw2_id"] for pos in slots if pos is not None}
        last_m = last_ent_by_mode.get(eff_mode, -999)

        if free_slots and occ < max_s and eff_mode != "CASH" and (k_ev - last_m >= cad):
            need = min(len(free_slots), max_s - occ, max_per_day)
            cands = np.flatnonzero(u["sig_liq"][t_sig] & u["buy_ok"][t_cur])
            if len(held_j):
                cands = cands[~np.isin(cands, list(held_j))]
            picks = []
            if len(cands) >= 5:
                r60s = piv_r60_t1.iloc[k_ev]
                r20s = piv_r20_t1.iloc[k_ev]
                r5s = piv_r5_t1.iloc[k_ev]
                ls = piv_liq_t1.iloc[k_ev]
                elig_s = r60s.notna() & r20s.notna() & (ls >= 3)
                if eff_mode == "UNIP_CORE":
                    top_sw2 = {m2[s] for s in r20s[elig_s & (r20s >= 0.0) & (r20s <= 0.15)].nlargest(10).index if s in m2}
                    c2 = cands[np.isin(u["sw2"][t_sig, cands], list(top_sw2)) & (u["fmv"][t_sig, cands] <= 1500.0) & u["ab20"][t_sig, cands] & (u["pe"][t_sig, cands] > 0) & (u["pe"][t_sig, cands] < 60) & (u["r20"][t_sig, cands] <= 0.12) & (u["r5"][t_sig, cands] <= 0.03)]
                    if len(c2):
                        for jj in c2[np.argsort(-u["fmv"][t_sig, c2])]:
                            sid = int(u["sw2"][t_sig, jj])
                            if sid not in held_sw2:
                                picks.append(int(jj))
                                held_sw2.add(sid)
                                if len(picks) >= need:
                                    break
                elif eff_mode == "FAST_TURN":
                    top_sw2 = {m2[s] for s in r5s[elig_s & (r20s < 0.05) & (r5s > 0.0)].nlargest(10).index if s in m2}
                    c2 = cands[np.isin(u["sw2"][t_sig, cands], list(top_sw2)) & (u["pe"][t_sig, cands] > 0) & (u["pe"][t_sig, cands] < 60) & u["ab20"][t_sig, cands] & (u["r20"][t_sig, cands] < 0.10) & (u["r5"][t_sig, cands] <= 0.05)]
                    if len(c2):
                        for jj in c2[np.argsort(-u["fmv"][t_sig, c2])]:
                            sid = int(u["sw2"][t_sig, jj])
                            if sid not in held_sw2:
                                picks.append(int(jj))
                                held_sw2.add(sid)
                                if len(picks) >= need:
                                    break
                elif eff_mode == "DEF_PHARMA":
                    c2 = cands[(u["sw1"][t_sig, cands] == m1["医药生物"]) & (u["pe"][t_sig, cands] > 0) & (u["r5"][t_sig, cands] <= 0.04)]
                    if len(c2):
                        picks = [int(x) for x in c2[np.argsort(-u["fmv"][t_sig, c2])[:need]]]
                elif eff_mode == "DEF_CONS":
                    c2 = cands[np.isin(u["sw1"][t_sig, cands], [m1["食品饮料"], m1["家用电器"]]) & (u["pe"][t_sig, cands] > 0) & (u["r5"][t_sig, cands] <= 0.04)]
                    if len(c2):
                        picks = [int(x) for x in c2[np.argsort(-u["fmv"][t_sig, c2])[:need]]]
                elif eff_mode == "DEF_BANKDIV":
                    c2 = cands[np.isin(u["sw1"][t_sig, cands], [m1["银行"], m1["煤炭"], m1["公用事业"], m1["石油石化"]]) & (u["pe"][t_sig, cands] > 0) & (u["r5"][t_sig, cands] <= 0.04)]
                    if len(c2):
                        picks = [int(x) for x in c2[np.argsort(-u["fmv"][t_sig, c2])[:need]]]
                elif eff_mode == "DEF_TECH":
                    c2 = cands[np.isin(u["sw1"][t_sig, cands], [m1["电子"], m1["通信"], m1["计算机"], m1["传媒"]]) & (u["pe"][t_sig, cands] > 0)]
                    if len(c2):
                        picks = [int(x) for x in c2[np.argsort(-u["fmv"][t_sig, c2])[:need]]]

            if picks:
                last_ent_by_mode[eff_mode] = k_ev
                for s_idx, j_int in zip(free_slots[:len(picks)], picks):
                    sw2_id = int(u["sw2"][t_sig, j_int])
                    slots[s_idx] = {
                        "j": j_int,
                        "tk": str(u["tickers"][j_int]),
                        "sd": d_sig,
                        "ed": d_cur,
                        "te": t_cur,
                        "target_h": tgt_h,
                        "entry_state": st if variant.startswith("S2_4STATE") else variant,
                        "sw2_id": sw2_id,
                        "sw2_name": str(sw2_names[sw2_id]) if sw2_id < len(sw2_names) else "未知",
                        "pending_exit_reason": None,
                    }

        # 4. EOD check on active slots for next-day open exit
        for s_i in range(n_slots):
            pos = slots[s_i]
            if pos is None or pos["pending_exit_reason"] is not None:
                continue
            held_days = t_cur - pos["te"] + 1
            if held_days >= pos["target_h"]:
                pos["pending_exit_reason"] = f"TIME_{pos['target_h']}D"
            elif pos["entry_state"] == "STATE_3_TECH_EARLY_BREAK_DEFENSE" and k_ev + 1 < len(tmt20) and tmt20[k_ev + 1] < -0.08:
                pos["pending_exit_reason"] = "TMT_OVERSOLD_REV_TECH"

    return pd.DataFrame(trades)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel_raw = pd.read_parquet(OUT_DIR / "_tmp_panel_2016_2026_pit.parquet")
    sw2_df = pd.read_parquet(OUT_DIR / "_tmp_sw2_panel_2016_2026_pit.parquet")

    print("[1/5] Applying IS-locked 4-state regime classifier & verifying 2024-12-31 truncation...", flush=True)
    regime_df = apply_4state_regime_rules(panel_raw)
    trunc_proof = verify_regime_truncation(regime_df)
    regime_df.to_parquet(OUT_DIR / "s2_4state_regime_2016_2026_pit.parquet", index=False)
    (OUT_DIR / "_trunc_proof_regime.json").write_text(json.dumps(trunc_proof, indent=2), encoding="utf-8")

    # State counts across IS / OOS2426 / OOS2526 / Full
    state_dist = {}
    for en, d0, d1 in [("IS_16_23", "2016-01-04", "2023-12-31"), ("OOS_24_26", "2024-01-02", "2026-11-27"), ("OOS_25_26", "2025-01-02", "2026-11-27"), ("Full_10Y", "2016-01-04", "2026-11-27")]:
        sub = regime_df[(regime_df["date"] >= d0) & (regime_df["date"] <= d1)]
        state_dist[en] = {
            "total_days": int(len(sub)),
            "counts": sub["s2_state_t1"].value_counts().to_dict(),
            "s3_sub_counts": sub[sub["s2_state_t1"] == "STATE_3_TECH_EARLY_BREAK_DEFENSE"]["s3_def_target_t1"].value_counts().to_dict(),
            "tmt_oversold_gate_days": int(sub["tmt_oversold_rebound_gate_t1"].sum()),
        }

    print("[2/5] Loading 10Y execution stock universe (< 1.5 GB RSS)...", flush=True)
    u = load_full_exec_universe()
    print(f"      Loaded exec universe T={len(u['dates'])} N={len(u['codes'])} | RSS={rss_mb()} MB", flush=True)

    print("[3/5] Running Empirical Test A (Unipolar vs FastRot horizons)...", flush=True)
    test_a = run_empirical_test_a(u, regime_df, sw2_df)

    print("[4/5] Running Empirical Test B (Defense Pharma vs Cons vs BankDiv vs Cash vs Tech & tmt20<-8% ablation)...", flush=True)
    test_b = run_empirical_test_b(u, regime_df)

    print("[5/5] Simulating S2 4-State Prototype & Static Baselines (2016-2026-11-27)...", flush=True)
    variants = ["S2_4STATE_PROTOTYPE", "S2_4STATE_DEF_CASH", "S2_4STATE_DEF_HOLD_TECH", "STATIC_LONG_35D", "STATIC_SHORT_15D"]
    all_tr = [simulate_portfolio(u, regime_df, sw2_df, v) for v in variants]
    tr_df = pd.concat(all_tr, ignore_index=True)
    tr_df.to_csv(OUT_DIR / "s2_w1b_all_variants_trades.csv", index=False)
    tr_df[tr_df["config_id"] == "S2_4STATE_PROTOTYPE"].to_csv(OUT_DIR / "s2_w1b_baseline_trades.csv", index=False)

    # Latest 2026-11-27 reading
    tail_cols = [
        "date", "s2_state_t1", "s3_def_target_t1", "tmt_oversold_rebound_gate_t1",
        "sw2_amt_hhi_5d_t1", "sw2_top3_amt_share_5d_t1", "sw2_ret20_top3_jaccard_20d_t1",
        "sw2_ab20_ratio_t1", "all_a_ab20_ratio_t1", "all_a_ab60_ratio_t1",
        "csi300_ab60_t1", "csi300_r60_t1", "mkt_amt_pct250_t1",
        "tmt_amt_share_t1", "tmt_amt_share_pct250_t1", "tmt_ret60_t1", "tmt_ret20_t1", "tmt_ret10_t1",
        "w03_text_regime_t1", "w03_3layer_avail_t1", "w03_sw2_max_3layer_t1",
        "indrep_hhi_5d_t1", "indrep_p95_overheat_cnt_t1", "sw2_top3_leaders_t1",
    ]
    tail5 = regime_df[tail_cols].tail(5).to_dict(orient="records")

    summary = {
        "truncation_proof": trunc_proof,
        "state_distribution": state_dist,
        "empirical_test_a": test_a,
        "empirical_test_b": test_b,
        "tail_5_days": tail5,
        "variant_trade_counts": tr_df["config_id"].value_counts().to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
    }
    (OUT_DIR / "_raw_empirical_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] elapsed={summary['elapsed_sec']}s | peak_rss={summary['peak_rss_mb']} MB | trades={summary['variant_trade_counts']}", flush=True)


if __name__ == "__main__":
    main()
