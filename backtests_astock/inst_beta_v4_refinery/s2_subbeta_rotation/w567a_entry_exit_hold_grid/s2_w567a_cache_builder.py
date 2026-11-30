#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w567a_cache_builder.py
Builds strictly causal, ultra-low-RSS (<1.6 GB via open_memmap) execution, microstructure,
W1A SW2 regime/sector, W1B 4-state regime, and W2A Top-60 steel composite caches
in `s2_subbeta_rotation/w567a_entry_exit_hold_grid/_cache/`, plus 2024-12-31 truncation parity proof.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
P4_CACHE = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/p4_v21_final/_cache"
S2_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation"
W2A_TOP60_DIR = S2_ROOT / "_cache/w2a_top60_factors"
W1A_PARQ = S2_ROOT / "w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
W1B_PARQ = S2_ROOT / "a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
OUT_DIR = S2_ROOT / "w567a_entry_exit_hold_grid"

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

# Orthogonal W2A Top-60 Steel factor bundles (locked strictly from W2A leaderboard, NO OOS tuning)
UNIP_FACTORS = [
    ("d4_pm_w_chg_1q", 1.5),
    ("d4_pm_cnt_chg_1q", 1.0),
    ("d5_pre_implied_ep", 1.4),
    ("d4_sa_hp_flt", 1.1),
    ("d5_peg_g3_vs_sw2", 1.0),
    ("d2_cap_log_fmv", 1.0),
    ("d5_fcf_yield_mv", 1.0),
    ("d5_fwd_combo_vs_ps_scissor", 0.9),
    ("d4_sa_bell_x_pe35", 0.8),
    ("d8_us_minus_sw2_60d", 0.8),
    ("d6_rzye_log", 0.7),
    ("d1_sw2_br_ma20_chg10", 0.7),
]

UNIP_MIDCAP_FACTORS = [
    ("d4_pm_w_chg_1q", 1.4),
    ("d4_pm_cnt_chg_1q", 1.0),
    ("d5_pre_implied_ep", 1.3),
    ("d2_cap_bell_350y", 1.2),
    ("d4_sa_bell_x_midcap", 1.1),
    ("d4_sa_hp_flt", 1.0),
    ("d5_fcf_yield_mv", 0.9),
    ("d5_fwd_order_x_margin_inf", 0.9),
    ("d5_peg_g3_vs_sw2", 0.9),
    ("d1_sw3_br_ma10_chg5", 0.7),
]

# Strictly IS (2016-2023) S1/S2 Q10-Q1 verified W2A Top-60 Steel bundles
UNIP_V2_FACTORS = [
    ("d5_fwd_order_x_margin_inf", 1.5),
    ("d4_sa_hp_flt", 1.3),
    ("d4_pm_w_chg_1q", 1.2),
    ("d5_pre_implied_ep", 1.2),
    ("d2_cap_bell_350y", 1.1),
    ("d4_sa_add_x_cl_yoy", 1.0),
    ("d5_pre_freshness_decay", 1.0),
    ("d5_fcf_yield_mv", 0.9),
    ("d5_peg_g3_vs_sw2", 0.9),
    ("d1_sw2_br_ma20_accel", 0.8),
]

FAST_V2_FACTORS = [
    ("d2_cap_log_fmv", 1.5),
    ("d5_rev_vs_ps_scissor", 1.3),
    ("d5_gp_yield_ttm", 1.2),
    ("d4_sa_hp_flt", 1.1),
    ("d5_ep_pit", 1.0),
    ("d5_cl_vs_ps_scissor", 1.0),
    ("d5_fwd_order_x_ocf", 0.9),
    ("d4_sa_bell_x_pe35", 0.9),
    ("d7_ir_qa_cnt_30d", 1.0),
]

FAST_FACTORS = [
    ("d4_sa_add_x_rev_acc", 1.2),
    ("d3_nf_non_crowd_x_dbl_inflect", 1.1),
    ("d8_us_tech_scis_combo", 1.1),
    ("d4_sa_bell_x_midcap", 1.0),
    ("d4_pm_w_chg_1q", 1.0),
    ("d5_dbl_inflect_score", 0.9),
    ("d5_fwd_order_x_margin_inf", 0.9),
    ("d5_pre_freshness_decay", 0.8),
    ("d7_ir_qa_cnt_30d", 1.4),         # 2021_plus_only (NaN pre-2021 -> auto-ignored pre-2021)
    ("d7_ir_net_auth_x_small_mid", 1.1),
    ("d7_br_first_cov_30d", 0.9),
    ("d7_kpl_low_pos_x_top1_ge30", 0.9),
]

DEF_FACTORS = [
    ("d5_pre_implied_ep", 1.3),
    ("d4_pm_w_chg_1q", 1.2),
    ("d5_fcf_yield_mv", 1.2),
    ("d5_gp_yield_ttm", 1.0),
    ("d5_bp_mrq", 0.9),
    ("d2_cap_log_fmv", 1.0),
]

REB_FACTORS = [
    ("d8_def_tmt_oversold_rebound_x_tmt", 1.5),
    ("d8_def_rotate_back_tech_core", 1.5),
    ("d4_sa_add_x_rev_acc", 1.0),
    ("d5_pre_implied_ep", 1.0),
    ("d5_dbl_inflect_score", 0.8),
    ("d7_ir_qa_cnt_30d", 1.0),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _open_out(path: Path, shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)


def _build_sw12_pit(dates_ev: np.ndarray, codes: np.ndarray, cutoff_date: str) -> tuple[np.ndarray, np.ndarray, dict]:
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sv = json.load(f)
    m1 = {k: i for i, k in enumerate(sv["sw1"])}
    m2 = {k: i for i, k in enumerate(sv["sw2"])}
    unk1, unk2 = sv["unk1"], sv["unk2"]

    T_ev, N = len(dates_ev), len(codes)
    sw1 = np.full((T_ev, N), unk1, dtype=np.int16)
    sw2 = np.full((T_ev, N), unk2, dtype=np.int16)

    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"].astype(str).str.slice(0, 10) <= cutoff_date].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1_l, s2_l, ic_l = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1_l[i]) or not s1_l[i]:
            a, b = SW2014_P4.get(ic_l[i][:4], (SW_P2.get(ic_l[i][:2], "未知"), SW_P2.get(ic_l[i][:2], "未知")))
            s1_l[i], s2_l[i] = a, b
    sw["sw1"], sw["sw2"] = s1_l, s2_l
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)

    c2j = {str(c): j for j, c in enumerate(codes)}
    for c6, grp in sw.groupby("c6", sort=False):
        j = c2j.get(c6)
        if j is None:
            continue
        for r in grp.itertuples(index=False):
            pos = int(np.searchsorted(dates_ev, str(r.start_date)[:10], side="left"))
            if pos < T_ev:
                sw1[pos:, j] = m1.get(r.sw1, unk1)
                sw2[pos:, j] = m2.get(r.sw2, unk2)
    return sw1, sw2, sv


def _compute_w2a_bundle_score(
    dates_ev: np.ndarray,
    codes: np.ndarray,
    trad_sig: np.ndarray,
    bundle: list[tuple[str, float]],
    w2a_meta: dict,
    out_path: Path,
) -> None:
    T_ev, N = trad_sig.shape
    w2a_dates = w2a_meta["dates_ev"]
    w2a_codes = w2a_meta["codes"]
    assert w2a_dates[:T_ev] == dates_ev.tolist(), "W2A date mismatch!"
    w2a_c2j = {str(c): j for j, c in enumerate(w2a_codes)}
    col_map = np.array([w2a_c2j[str(c)] for c in codes], dtype=np.int32)
    same_cols = np.array_equal(col_map, np.arange(len(w2a_codes), dtype=np.int32))

    num = np.zeros((T_ev, N), dtype=np.float32)
    den = np.zeros((T_ev, N), dtype=np.float32)

    for fn, wt in bundle:
        mm = np.load(W2A_TOP60_DIR / f"{fn}.npy", mmap_mode="r")
        rk_mat = np.full((T_ev, N), np.nan, dtype=np.float32)
        for t in range(T_ev):
            row = np.asarray(mm[t] if same_cols else mm[t, col_map], dtype=np.float32)
            ok = trad_sig[t] & np.isfinite(row)
            n_ok = int(np.sum(ok))
            if n_ok >= 15:
                vals = row[ok].astype(np.float64)
                # Causal daily cross-sectional rank in [0, 1]
                rk_mat[t, ok] = (rankdata(vals, method="average") / float(n_ok)).astype(np.float32)
        fin = np.isfinite(rk_mat)
        num[fin] += wt * rk_mat[fin]
        den[fin] += wt
        del mm, rk_mat, fin

    out = _open_out(out_path, (T_ev, N), np.float32)
    out[:] = np.where(den > 0.0, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    out.flush()
    del out, num, den
    gc.collect()


def build_cache(cache_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt = np.load(W2B_RAW / "board_type.npy")

    i15 = int(np.searchsorted(dates_full, "2015-01-05"))
    i16 = int(np.searchsorted(dates_full, "2016-01-04"))
    t_end = int(np.searchsorted(dates_full, cutoff_date, side="right")) if cutoff_date else len(dates_full)
    dates_all = dates_full[:t_end]
    dates_ev = dates_all[i16:]
    eff_cutoff = cutoff_date or str(dates_ev[-1])
    T_all, T_ev, N = len(dates_all), len(dates_ev), len(codes)

    sw1_ev_arr, sw2_ev_arr, sw_vocab = _build_sw12_pit(dates_ev, codes, eff_cutoff)
    n_sw2 = len(sw_vocab["sw2"])

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    cl_raw_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    op_raw_mm = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    pe_mm = np.load(W2B_RAW / "peTTM_pit.npy", mmap_mode="r")
    u_file = P4_CACHE / ("pit_unprofitable_star_20241231.npy" if cutoff_date == "2024-12-31" else "pit_unprofitable_star.npy")
    pit_u_mm = np.load(u_file, mmap_mode="r")

    f32_names = [
        "adj_open", "adj_c_ff", "ret_1d", "r5", "r20", "ma5", "ma10", "ma20", "ma30",
        "amt20_yi", "amt_5v60", "float_mv_yi", "peTTM_pit",
    ]
    mats = {k: _open_out(cache_dir / f"{k}.npy", (T_ev, N), np.float32) for k in f32_names}
    buy_open_t = _open_out(cache_dir / "buy_open_t.npy", (T_ev, N), bool)
    sell_open = _open_out(cache_dir / "sellable_open.npy", (T_ev, N), bool)
    trad_sig = _open_out(cache_dir / "trad_sig.npy", (T_ev, N), bool)
    ab20_mat = _open_out(cache_dir / "ab20.npy", (T_ev, N), bool)
    ab60_mat = _open_out(cache_dir / "ab60.npy", (T_ev, N), bool)
    sw1_out = _open_out(cache_dir / "sw_l1.npy", (T_ev, N), np.int16)
    sw2_out = _open_out(cache_dir / "sw_l2.npy", (T_ev, N), np.int16)
    sw1_out[:] = sw1_ev_arr
    sw2_out[:] = sw2_ev_arr
    sw1_out.flush(); sw2_out.flush()
    del sw1_out, sw2_out

    last_idx = np.full(N, -1, dtype=np.int32)
    sw2_sum = np.zeros((T_ev, n_sw2), dtype=np.float64)
    sw2_cnt = np.zeros((T_ev, n_sw2), dtype=np.int32)
    sw2_ab20_sum = np.zeros((T_ev, n_sw2), dtype=np.float64)

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_all = int(np.searchsorted(dates_all, "2020-08-24"))
    ist_cut = int(np.searchsorted(dates_all, "2026-07-06"))
    ibse = int(np.searchsorted(dates_all, "2021-11-15"))

    chunk = 200
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        W = c1 - c0
        ht_c = np.array(ht_mm[:t_end, c0:c1], dtype=bool)
        ac_c = np.array(ac_mm[:t_end, c0:c1], dtype=np.float32)
        ao_c = np.array(ao_mm[:t_end, c0:c1], dtype=np.float32)
        clr_c = np.array(cl_raw_mm[:t_end, c0:c1], dtype=np.float32)
        opr_c = np.array(op_raw_mm[:t_end, c0:c1], dtype=np.float32)
        qf_c = np.array(qf_mm[:t_end, c0:c1], dtype=np.float32)
        amt_c = np.array(amt_mm[:t_end, c0:c1], dtype=np.float32)
        r1_c = np.array(r1_mm[:t_end, c0:c1], dtype=np.float32)
        st_c = np.array(st_mm[:t_end, c0:c1], dtype=bool)
        dl_ev = np.array(dl_mm[i16:t_end, c0:c1], dtype=np.float32)
        fmv_ev = np.array(fmv_mm[i16:t_end, c0:c1], dtype=np.float32)
        pe_ev = np.array(pe_mm[i16:t_end, c0:c1], dtype=np.float32)
        pitu_ev = np.array(pit_u_mm[i16 - i15 : t_end - i15, c0:c1], dtype=np.int8)
        bt_c = bt[c0:c1]

        for j_loc in range(W):
            nz = np.flatnonzero(ht_c[i16:, j_loc])
            if len(nz) > 0:
                last_idx[c0 + j_loc] = int(nz[-1])

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        df_ac = pd.DataFrame(ac_ff)
        ma5 = df_ac.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
        ma10 = df_ac.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float32)
        ma20 = df_ac.rolling(20, min_periods=15).mean().to_numpy(dtype=np.float32)
        ma30 = df_ac.rolling(30, min_periods=20).mean().to_numpy(dtype=np.float32)
        ma60 = df_ac.rolling(60, min_periods=40).mean().to_numpy(dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r5_all = np.where(ac_ff[:-5] > 0, ac_ff[5:] / np.maximum(ac_ff[:-5], 1e-6) - 1.0, np.nan).astype(np.float32)
            r20_all = np.where(ac_ff[:-20] > 0, ac_ff[20:] / np.maximum(ac_ff[:-20], 1e-6) - 1.0, np.nan).astype(np.float32)
        r5_mat = np.vstack([np.full((5, W), np.nan, dtype=np.float32), r5_all])
        r20_mat = np.vstack([np.full((20, W), np.nan, dtype=np.float32), r20_all])

        amt_yi_c = np.where(ht_c & (amt_c > 0), amt_c / 1e8, np.nan).astype(np.float64)
        df_amt = pd.DataFrame(amt_yi_c)
        amt5_c = df_amt.rolling(5, min_periods=3).mean().to_numpy(dtype=np.float32)
        amt20_c = df_amt.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt60_c = df_amt.rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)
        cnt20_c = df_amt.rolling(20, min_periods=1).count().to_numpy(dtype=np.int16)
        amt20_act_c = amt20_c.copy()
        for jw in range(W):
            idx_v = np.flatnonzero(np.isfinite(amt_yi_c[:, jw]))
            if len(idx_v) >= 10:
                amt20_act_c[idx_v, jw] = pd.Series(amt_yi_c[idx_v, jw]).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt_5v60_c = (amt5_c / np.maximum(amt60_c, 0.05)).astype(np.float32)

        # Strict limit-up / limit-down open executability matching s2_final_redteam_gatekeeper.py
        prev_ac = np.vstack([np.full((1, W), np.nan, dtype=np.float32), ac_ff[:-1]])
        lim_px = np.full((T_all, W), 0.10, dtype=np.float32)
        lim_px[:, is_kcb[c0:c1]] = 0.20
        if i20_all < T_all:
            lim_px[i20_all:, is_cyb[c0:c1]] = 0.20
        lim_px[:, bt_c == 2] = 0.30
        end_ist = min(ist_cut, T_all)
        if end_ist > 0:
            lim_px[:end_ist] = np.where((bt_c[None, :] == 0) & st_c[:end_ist], 0.05, lim_px[:end_ist])
        if ist_cut < T_all:
            lim_px[ist_cut:] = np.where(st_c[ist_cut:], 0.05, lim_px[ist_cut:])

        prev_ref = prev_ac * qf_c
        zt_px = np.round(prev_ref * (1.0 + lim_px), 2)
        dt_px = np.round(prev_ref * (1.0 - lim_px), 2)
        buy_c = ht_c & (opr_c > 0) & np.isfinite(ao_c) & ((~np.isfinite(zt_px)) | (opr_c < zt_px - 0.01))
        sell_c = ht_c & (opr_c > 0) & np.isfinite(ao_c) & ((~np.isfinite(dt_px)) | (opr_c > dt_px + 0.01))

        bse_ok = np.ones((T_ev, W), dtype=bool)
        if ibse > i16:
            bse_ok[: min(ibse - i16, T_ev), bt_c == 2] = False
        tr_sig_c = (
            ht_c[i16:]
            & (~st_c[i16:])
            & (dl_ev >= 60)
            & bse_ok
            & (clr_c[i16:] >= 1.5)
            & (pitu_ev == 0)
            & np.isfinite(amt20_c[i16:]) & (amt20_c[i16:] >= 2.05)
            & np.isfinite(amt20_act_c[i16:]) & (amt20_act_c[i16:] >= 2.05)
            & (cnt20_c[i16:] >= 15)
            & np.isfinite(fmv_ev) & (fmv_ev >= 30.0)
        )
        ab20_c = ht_c[i16:] & np.isfinite(ma20[i16:]) & (ac_ff[i16:] >= ma20[i16:])
        ab60_c = ht_c[i16:] & np.isfinite(ma60[i16:]) & (ac_ff[i16:] >= ma60[i16:])

        mats["adj_open"][:, c0:c1] = ao_c[i16:]
        mats["adj_c_ff"][:, c0:c1] = ac_ff[i16:]
        mats["ret_1d"][:, c0:c1] = r1_c[i16:]
        mats["r5"][:, c0:c1] = r5_mat[i16:]
        mats["r20"][:, c0:c1] = r20_mat[i16:]
        mats["ma5"][:, c0:c1] = ma5[i16:]
        mats["ma10"][:, c0:c1] = ma10[i16:]
        mats["ma20"][:, c0:c1] = ma20[i16:]
        mats["ma30"][:, c0:c1] = ma30[i16:]
        mats["amt20_yi"][:, c0:c1] = amt20_c[i16:]
        mats["amt_5v60"][:, c0:c1] = amt_5v60_c[i16:]
        mats["float_mv_yi"][:, c0:c1] = fmv_ev
        mats["peTTM_pit"][:, c0:c1] = pe_ev
        buy_open_t[:, c0:c1] = buy_c[i16:]
        sell_open[:, c0:c1] = sell_c[i16:]
        trad_sig[:, c0:c1] = tr_sig_c
        ab20_mat[:, c0:c1] = ab20_c
        ab60_mat[:, c0:c1] = ab60_c

        # Accumulate bottom-up SW2 daily index & breadth strictly on non-ST/listed>=60/non-BJ
        valid_sw = ht_c[i16:] & (~st_c[i16:]) & (bt_c[None, :] != 2) & (dl_ev >= 60) & np.isfinite(r1_c[i16:])
        sw2_sub = sw2_ev_arr[:, c0:c1]
        for ti in range(T_ev):
            cols_v = np.flatnonzero(valid_sw[ti] & (sw2_sub[ti] >= 0) & (sw2_sub[ti] < n_sw2))
            if len(cols_v):
                g_ids = sw2_sub[ti, cols_v]
                np.add.at(sw2_sum[ti], g_ids, r1_c[i16 + ti, cols_v].astype(np.float64))
                np.add.at(sw2_cnt[ti], g_ids, 1)
                np.add.at(sw2_ab20_sum[ti], g_ids, ab20_c[ti, cols_v].astype(np.float64))

        del ht_c, ac_c, ao_c, clr_c, opr_c, qf_c, amt_c, r1_c, st_c, dl_ev, fmv_ev, pe_ev, pitu_ev
        del ac_ff, df_ac, ma5, ma10, ma20, ma30, ma60, r5_all, r20_all, r5_mat, r20_mat
        del amt_yi_c, df_amt, amt5_c, amt20_c, amt60_c, cnt20_c, amt20_act_c, amt_5v60_c, prev_ac, lim_px, prev_ref, zt_px, dt_px
        del buy_c, sell_c, bse_ok, tr_sig_c, ab20_c, ab60_c, valid_sw, sw2_sub
        gc.collect()

    for m in mats.values():
        m.flush()
    mats.clear()
    buy_open_t.flush(); sell_open.flush(); ab20_mat.flush(); ab60_mat.flush()
    del buy_open_t, sell_open, ab20_mat, ab60_mat
    del ht_mm, ac_mm, ao_mm, cl_raw_mm, op_raw_mm, qf_mm, amt_mm, r1_mm, st_mm, dl_mm, fmv_mm, pe_mm, pit_u_mm
    pa.default_memory_pool().release_unused()
    gc.collect()

    sw2_ret = np.where(sw2_cnt > 0, sw2_sum / np.maximum(sw2_cnt, 1), 0.0).astype(np.float32)
    sw2_idx = np.ones((T_ev, n_sw2), dtype=np.float32) * 100.0
    for ti in range(1, T_ev):
        sw2_idx[ti] = sw2_idx[ti - 1] * (1.0 + sw2_ret[ti])
    sw2_ma10 = pd.DataFrame(sw2_idx).rolling(10, min_periods=5).mean().to_numpy(dtype=np.float32)
    sw2_ma20 = pd.DataFrame(sw2_idx).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    sw2_ab20 = np.where(sw2_cnt > 0, sw2_ab20_sum / np.maximum(sw2_cnt, 1), np.nan).astype(np.float32)
    np.save(cache_dir / "last_trade_idx.npy", last_idx)
    np.save(cache_dir / "sw2_idx.npy", sw2_idx)
    np.save(cache_dir / "sw2_ma10.npy", sw2_ma10)
    np.save(cache_dir / "sw2_ma20.npy", sw2_ma20)
    np.save(cache_dir / "sw2_ab20.npy", sw2_ab20)
    del sw2_ret, sw2_idx, sw2_ma10, sw2_ma20, sw2_ab20, sw1_ev_arr, sw2_ev_arr
    gc.collect()

    # Build W2A Top-60 Steel Composite Scores strictly per-day over trad_sig
    trad_sig.flush()
    del trad_sig
    trad_sig_arr = np.load(cache_dir / "trad_sig.npy", mmap_mode="r")
    w2a_meta = json.loads((W2A_TOP60_DIR / "_meta.json").read_text(encoding="utf-8"))
    for s_name, bundle in [
        ("w2a_unip_score", UNIP_FACTORS),
        ("w2a_unip_mid_score", UNIP_MIDCAP_FACTORS),
        ("w2a_unip_v2_score", UNIP_V2_FACTORS),
        ("w2a_fast_score", FAST_FACTORS),
        ("w2a_fast_v2_score", FAST_V2_FACTORS),
        ("w2a_def_score", DEF_FACTORS),
        ("w2a_reb_score", REB_FACTORS),
    ]:
        _compute_w2a_bundle_score(dates_ev, codes, trad_sig_arr, bundle, w2a_meta, cache_dir / f"{s_name}.npy")
    del trad_sig_arr
    gc.collect()

    # Build compact aligned W1A SW2 sector cubes (T_ev, n_sw2) and W1B regime dataframe
    w1a_cols = [
        "trade_date", "ind_name", "n_stocks_amt20_ge2y", "ind_total_mv_yi",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d", "top5_amt_ret_20d",
        "pct_above_ma20", "pct_above_ma20_chg5d", "ind_amt_share_surge_5v60", "ind_amt_surge_20v60",
        "desoe_strength_5d", "desoe_strength_20d",
        "flash_share_120d", "overnight_share", "broker_first_cov_share",
        "inst_lead_minus_retail_lag_3layer", "early_inst_golden_flag", "retail_lag_pct_rank",
        "ind_rep_crowding_p95_flag", "ind_rep_crowding_escape_alarm",
    ]
    w1a = pd.read_parquet(
        W1A_PARQ,
        columns=w1a_cols,
        filters=[("layer", "==", "SW2"), ("trade_date", "<=", eff_cutoff)],
    )
    d2i = {str(d): i for i, d in enumerate(dates_ev)}
    s2k = {s: k for k, s in enumerate(sw_vocab["sw2"])}
    ti_w = w1a["trade_date"].map(d2i).fillna(-1).to_numpy(np.int32)
    ki_w = w1a["ind_name"].map(s2k).fillna(-1).to_numpy(np.int32)
    ok_w = (ti_w >= 0) & (ki_w >= 0)
    ti_ok, ki_ok = ti_w[ok_w], ki_w[ok_w]
    w1a_feat_names = [c for c in w1a_cols if c not in ("trade_date", "ind_name")]
    w1a_cube = np.full((len(w1a_feat_names), T_ev, n_sw2), np.nan, dtype=np.float32)
    for fi, col in enumerate(w1a_feat_names):
        w1a_cube[fi, ti_ok, ki_ok] = pd.to_numeric(w1a[col], errors="coerce").to_numpy(np.float32)[ok_w]
    np.save(cache_dir / "w1a_sw2_cube.npy", w1a_cube)
    del w1a, w1a_cube
    gc.collect()

    w1b = pd.read_parquet(W1B_PARQ)
    w1b = w1b[w1b["date"] <= eff_cutoff].sort_values("date").reset_index(drop=True)
    w1b = w1b[w1b["date"].isin(set(dates_ev.tolist()))].sort_values("date").reset_index(drop=True)
    assert np.array_equal(w1b["date"].to_numpy(str), dates_ev), "W1B date mismatch!"
    w1b.to_parquet(cache_dir / "w1b_regime_aligned.parquet", index=False)

    meta = {
        "cutoff_date": eff_cutoff,
        "T_ev": int(T_ev),
        "N": int(N),
        "dates_ev": dates_ev.tolist(),
        "codes": codes.tolist(),
        "tickers": tickers.tolist(),
        "bt": bt.tolist(),
        "sw1_names": sw_vocab["sw1"],
        "sw2_names": sw_vocab["sw2"],
        "w1a_feat_names": w1a_feat_names,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (cache_dir / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"[S2-W567A Cache] cutoff={cutoff_date} | shape=({T_ev},{N}) | {meta['elapsed_sec']}s | RSS={meta['peak_rss_mb']} MB", flush=True)
    return meta


def verify_cache_truncation() -> dict:
    full_dir = OUT_DIR / "_cache"
    trun_dir = OUT_DIR / "_cache_trunc24"
    if trun_dir.exists():
        shutil.rmtree(trun_dir)
    env = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[_k] = "1"
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(full_dir)], check=True, env=env)
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(trun_dir), "--cutoff", "2024-12-31"], check=True, env=env)

    mf = json.loads((full_dir / "_meta.json").read_text(encoding="utf-8"))
    mt = json.loads((trun_dir / "_meta.json").read_text(encoding="utf-8"))
    T_tr = int(mt["T_ev"])
    assert mf["dates_ev"][:T_tr] == mt["dates_ev"], "Date mismatch!"
    assert mf["codes"] == mt["codes"], "Code mismatch!"

    check_files = [
        "adj_open.npy", "adj_c_ff.npy", "ret_1d.npy", "r5.npy", "r20.npy",
        "ma5.npy", "ma10.npy", "ma20.npy", "ma30.npy",
        "amt20_yi.npy", "amt_5v60.npy", "float_mv_yi.npy", "peTTM_pit.npy",
        "buy_open_t.npy", "sellable_open.npy", "trad_sig.npy", "ab20.npy", "ab60.npy",
        "sw_l1.npy", "sw_l2.npy", "sw2_idx.npy", "sw2_ma10.npy", "sw2_ma20.npy", "sw2_ab20.npy",
        "w2a_unip_score.npy", "w2a_unip_mid_score.npy", "w2a_unip_v2_score.npy",
        "w2a_fast_score.npy", "w2a_fast_v2_score.npy", "w2a_def_score.npy", "w2a_reb_score.npy",
    ]
    max_diff = 0.0
    nan_mismatches = 0
    bad = {}
    for fn in check_files:
        af = np.load(full_dir / fn, mmap_mode="r")
        at = np.load(trun_dir / fn, mmap_mode="r")
        d_file = 0.0
        nm_file = 0
        for r0 in range(0, T_tr, 600):
            r1 = min(T_tr, r0 + 600)
            a = np.asarray(af[r0:r1], dtype=np.float64)
            b = np.asarray(at[r0:r1], dtype=np.float64)
            nm_file += int(np.sum(np.isnan(a) != np.isnan(b)))
            fin = np.isfinite(a) & np.isfinite(b)
            if np.any(fin):
                d_file = max(d_file, float(np.max(np.abs(a[fin] - b[fin]))))
            del a, b
        nan_mismatches += nm_file
        max_diff = max(max_diff, d_file)
        if nm_file > 0 or d_file > 0.0:
            bad[fn] = {"nan_mismatch": nm_file, "max_abs_diff": d_file}
        del af, at

    # Also check w1a_sw2_cube.npy (shape (F, T_ev, n_sw2))
    c_f = np.load(full_dir / "w1a_sw2_cube.npy")[:, :T_tr, :]
    c_t = np.load(trun_dir / "w1a_sw2_cube.npy")
    nm_c = int(np.sum(np.isnan(c_f) != np.isnan(c_t)))
    fin_c = np.isfinite(c_f) & np.isfinite(c_t)
    d_c = float(np.max(np.abs(c_f[fin_c] - c_t[fin_c]))) if np.any(fin_c) else 0.0
    nan_mismatches += nm_c
    max_diff = max(max_diff, d_c)
    if nm_c > 0 or d_c > 0.0:
        bad["w1a_sw2_cube.npy"] = {"nan_mismatch": nm_c, "max_abs_diff": d_c}

    shutil.rmtree(trun_dir, ignore_errors=True)
    assert max_diff == 0.0 and nan_mismatches == 0, f"CACHE TRUNCATION LEAK: {bad}"
    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_checked": T_tr,
        "arrays_checked": len(check_files) + 1,
        "nan_mismatches": nan_mismatches,
        "max_abs_diff": max_diff,
        "bad_arrays": bad,
        "full_peak_rss_mb": mf["peak_rss_mb"],
        "trunc_peak_rss_mb": mt["peak_rss_mb"],
        "status": "PASS",
    }
    (OUT_DIR / "cache_trunc_20241231_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"[S2-W567A Cache Truncation PASS] {proof['arrays_checked']} arrays x {T_tr} days | max_abs_diff={max_diff} | RSS={mf['peak_rss_mb']} MB", flush=True)
    return proof


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "_cache"))
    ap.add_argument("--cutoff", type=str, default=None)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.build_only:
        build_cache(Path(args.out), cutoff_date=args.cutoff)
    else:
        verify_cache_truncation()
