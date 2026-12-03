#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_feat_cross_strat.py — Extract ~150+ Cross-Strategy, V3.3, RD034/035/049/050/051,
and Anti-Drift Local Alt-Data PIT Factors onto the Modern Candidate Pool.
Zero yfinance (D12). Zero inst_beta_20261127. SQLite strictly mode=ro.
"""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"

# Hot data paths (100% verified present, zero inst_beta_20261127)
CLEAN_LHB_PARQ = DATA / "clean_lhb_5y.parquet"
THS_YOUZI_PARQ = DATA / "ths_pit_youzi_5y.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
HOLDERS_ALL_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"
FUND_HOLD_PARQ = DATA / "a_fund_holdings_pit_2015_2026.parquet"
PM50_Q_PARQ = DATA / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
PB_PARQ = DATA / "v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = DATA / "v3_deps/w1b_daily_pit_panel_2016_2026.parquet"
RD035_MKT_PARQ = SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/market_daily_all_new_factors_pit.parquet"
ETF_PIT_PARQ = SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet"
FLASH_HEAT_PARQ = DATA / "pit_flash_ir_industry_heat_2021_2026.parquet"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
IR_QA_DB = DATA / "cninfo_ir_qa_5y_pit.db"
XQ_GB_DB = DATA / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA / "astock_community_5y_pit.db"
NEWS_DB = DATA / "astock_news_5y_pit.db"
FLASH_DB = DATA / "flash_news_5y_pit.db"

SW2_TO_ETF = {
    "半导体": "512480", "消费电子": "159732", "元件": "515260", "光学光电子": "515260",
    "其他电子Ⅱ": "515260", "电子化学品Ⅱ": "516710", "通信设备": "515880", "通信服务": "515050",
    "计算机设备": "512720", "IT服务Ⅱ": "512720", "软件开发": "515230", "广告营销": "512980",
    "影视院线": "516620", "出版": "512980", "游戏Ⅱ": "159869", "数字媒体": "512980",
    "通用设备": "159667", "专用设备": "516320", "自动化设备": "562500", "工程机械": "560280",
    "轨交设备Ⅱ": "516320", "航空装备Ⅱ": "159638", "航天装备Ⅱ": "159638", "航海装备Ⅱ": "512660",
    "地面兵装Ⅱ": "512660", "军工电子Ⅱ": "512660", "汽车零部件": "516110", "乘用车": "515030",
    "商用车": "516110", "电池": "159755", "光伏设备": "515790", "风电设备": "516160",
    "电网设备": "159326", "其他电源设备Ⅱ": "159566", "电机Ⅱ": "562500", "电力": "159611",
    "燃气Ⅱ": "561360", "工业金属": "560860", "贵金属": "517520", "小金属": "516150",
    "能源金属": "512400", "金属新材料": "516710", "非金属材料Ⅱ": "516710", "煤炭开采": "515220",
    "焦炭Ⅱ": "515220", "普钢": "515210", "特钢Ⅱ": "515210", "油气开采Ⅱ": "561360",
    "油服工程": "561360", "炼化及贸易": "561360", "化学原料": "516020", "化学制品": "516020",
    "化学纤维": "516020", "塑料": "516020", "橡胶": "516020", "农化制品": "516020",
    "装修建材": "159745", "水泥": "159745", "玻璃玻纤": "159745", "房地产开发": "512200",
    "基础建设": "516950", "专业工程": "516950", "环境治理": "512580", "环保设备Ⅱ": "512580",
    "物流": "516910", "航运港口": "561320", "航空机场": "561320", "白酒Ⅱ": "512690",
    "饮料乳品": "515170", "休闲食品": "515170", "食品加工": "515170", "一般零售": "159928",
    "白色家电": "159996", "黑色家电": "159996", "小家电": "159996", "家居用品": "515730",
    "造纸": "159928", "纺织制造": "159928", "服装家纺": "159928", "证券Ⅱ": "512000",
    "保险Ⅱ": "512070", "国有大型银行Ⅱ": "512800", "股份制银行Ⅱ": "512800",
    "化学制药": "512010", "生物制品": "159992", "医疗器械": "159883", "中药Ⅱ": "560080",
    "医疗服务": "512170", "养殖业": "159865", "种植业": "159825", "饲料": "159865",
}

RE_DAY_SURF = re.compile(r"(?:拉萨|章盟主|作手新一|炒股养家|宁波桑田路|古北路|上塘路|上海溧阳路|成都|佛山|呼家楼|交易猿|方新侠|消闲派)")
RE_CN_ORDER = re.compile(r"(?:中标|重大合同|签约|签署.*合同|获得.*订单|中选)")
RE_CN_BUYBACK = re.compile(r"(?:回购.*股份|实施回购|首次回购|增持.*股份|增持计划|完成增持)")
RE_CN_MA = re.compile(r"(?:重大资产重组|发行股份购买|收购.*股权|资产注入|筹划.*收购)")
RE_CN_INC = re.compile(r"(?:股权激励|限制性股票激励|员工持股计划)")
RE_CN_TECH = re.compile(r"(?:取得.*专利|新产品|研发.*突破|获批|临床试验|注册证|通过.*认证)")
RE_CN_REDUCE = re.compile(r"(?:减持.*(?:计划|预披露)|(?:计划|预披露).*减持)")
RE_CN_LAW = re.compile(r"(?:立案调查|收到立案|退市风险|违法违规|监管工作函|监管函|关注函|通报批评)")
RE_IR_DENIAL = re.compile(r"(?:暂未涉及|尚未|暂无|不存在|未直接供货|没有相关|不涉及|未开展|未签署|并未|未生产|未研发|尚处于早期)")
RE_IR_POS = re.compile(r"(?:已供货|批量供货|量产|中标|签署|合作|订单|送样|验证通过|已应用|已实现|有相关|AI|算力|机器人|芯片|固态电池|低空)")
RE_FL_POS = re.compile(r"(?:突破|涨价|紧缺|爆单|大单|中标|回购|增持|获批|利好|政策支持|超预期)")
RE_FL_NEG = re.compile(r"(?:减持|立案|调查|暴雷|亏|下滑|问询|警示|风险|违规|降价)")


def _cnt_range(arr: np.ndarray | None, lo: str, hi_incl: str) -> int:
    if arr is None or len(arr) == 0:
        return 0
    return max(0, bisect.bisect_right(arr, hi_incl) - bisect.bisect_left(arr, lo))


def _cs_pct_by_day(vals: np.ndarray, dates_arr: np.ndarray) -> np.ndarray:
    """Compute cross-sectional percentile rank [0,1] per day (zero cross-day drift!)."""
    s = pd.Series(vals, dtype=float)
    out = s.groupby(dates_arr).rank(pct=True, method="average")
    return out.fillna(0.5).to_numpy(dtype=np.float32)


def add_v33_and_matrix_factors(df: pd.DataFrame, hub: dict[str, Any], end_cutoff: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Compute V3.3 golden factors, RD049 2D state, RD051 self-pattern memory, and 8-strategy matrix features."""
    d, sw2p = hub["d"], hub["sw2_panel"]
    T, N = d["T"], d["N"]
    dates, codes, ac, ah, al, ht = d["dates"], d["codes"], d["adj_close_ff"], d["adj_high"], d["adj_low"], d["has_trade"]
    amt, vol, ret1, is_zt, zt_str = d["amt"], d["vol"], d["ret1"], d["is_zt"], d["zt_streak"]
    sw2, unk2 = d["sw2"], int(d["unk2"])
    ti_a = df["ti_hub"].to_numpy(dtype=np.int32)
    j_a = df["j_hub"].to_numpy(dtype=np.int32)
    n_rows = len(df)

    # Precompute V3.3 stock rolling matrices
    ah_v = np.where(ht & np.isfinite(ah) & (ah > 0), ah, np.nan)
    al_v = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan)
    hi120 = pd.DataFrame(ah_v).rolling(120, min_periods=20).max().to_numpy(dtype=np.float32)
    hi180 = pd.DataFrame(ah_v).rolling(180, min_periods=30).max().to_numpy(dtype=np.float32)
    lo180 = pd.DataFrame(al_v).rolling(180, min_periods=30).min().to_numpy(dtype=np.float32)
    hi750 = pd.DataFrame(ah_v).rolling(750, min_periods=60).max().to_numpy(dtype=np.float32)
    lo750 = pd.DataFrame(al_v).rolling(750, min_periods=60).min().to_numpy(dtype=np.float32)
    amt20_m = pd.DataFrame(np.where(ht, amt, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    amt60_m = pd.DataFrame(np.where(ht, amt, np.nan)).rolling(60, min_periods=15).mean().to_numpy(dtype=np.float32)
    r20_m = ac / np.vstack([np.full((20, N), np.nan, dtype=np.float32), ac[:-20]]) - 1.0
    r60_m = ac / np.vstack([np.full((60, N), np.nan, dtype=np.float32), ac[:-60]]) - 1.0
    r5_m = ac / np.vstack([np.full((5, N), np.nan, dtype=np.float32), ac[:-5]]) - 1.0

    # 20d VWAP support
    amt_s20 = pd.DataFrame(np.where(ht, amt, 0.0)).rolling(20, min_periods=5).sum().to_numpy(dtype=np.float64)
    vol_s20 = pd.DataFrame(np.where(ht, vol, 0.0)).rolling(20, min_periods=5).sum().to_numpy(dtype=np.float64)
    qfq_m = np.where(d["qfq"] > 0, d["qfq"], 1.0)
    vwap20_adj = np.where(vol_s20 > 0, (amt_s20 / np.maximum(vol_s20, 1.0)) / qfq_m, d["ma20"])
    vwap_s20_mat = np.where(vwap20_adj > 0, ac / np.maximum(vwap20_adj, 1e-6) - 1.0, 0.0).astype(np.float32)

    ma20, ma60 = d["ma20"], d["ma60"]
    ma20_sl5 = ma20 / np.vstack([np.full((5, N), np.nan, dtype=np.float32), ma20[:-5]]) - 1.0

    # 1to2 20cm siphon count & 3to4 10d >=4-board break repack rate
    mkt20_zt = np.sum(is_zt & d["is_20_mat"] & (~d["is_st"]), axis=1).astype(np.float32)
    prev_hb4 = np.vstack([np.zeros((1, N), dtype=bool), zt_str[:-1] >= 4]) & (~d["is_20_mat"]) & (~d["is_st"])
    hb4_break = prev_hb4 & (~is_zt) & ht
    hb4_repack_next = np.zeros(T, dtype=np.float32)
    hb4_brk_cnt_d = np.sum(hb4_break, axis=1)
    hb4_rep_cnt_d = np.zeros(T, dtype=np.float32)
    for t_i in range(1, T):
        if hb4_brk_cnt_d[t_i - 1] > 0:
            hb4_rep_cnt_d[t_i] = float(np.sum(hb4_break[t_i - 1] & (ret1[t_i] >= 0.05)))
    brk10 = pd.Series(hb4_brk_cnt_d).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    rep10 = pd.Series(hb4_rep_cnt_d).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    hb4_repack_10d = np.where(brk10 > 0, rep10 / np.maximum(brk10, 1.0), 0.30).astype(np.float32)

    # Row-wise V3.3 + SW2 + RD051 Self-Pattern Memory
    dsh120 = np.full(n_rows, 40.0, dtype=np.float32)
    pos180 = np.full(n_rows, 0.5, dtype=np.float32)
    brk180 = np.full(n_rows, 0.85, dtype=np.float32)
    pos750 = np.full(n_rows, 0.5, dtype=np.float32)
    intra_sw2_r20 = np.full(n_rows, 0.5, dtype=np.float32)
    intra_sw2_r60 = np.full(n_rows, 0.5, dtype=np.float32)
    r5_ex_sw2 = np.zeros(n_rows, dtype=np.float32)
    sw2_dd120_v = np.zeros(n_rows, dtype=np.float32)
    sw2_r5_v = np.zeros(n_rows, dtype=np.float32)
    sw2_r20_v = np.zeros(n_rows, dtype=np.float32)
    sw2_rk20_v = np.full(n_rows, 60.0, dtype=np.float32)
    sw2_kinst3_v = np.zeros(n_rows, dtype=np.float32)

    # Precompute per-stock ZT indices & wave-pullback self-pattern events strictly <= T
    stock_zt_tis: dict[int, np.ndarray] = {}
    stock_pull_tis: dict[int, np.ndarray] = {}
    cand_js = sorted(set(j_a.tolist()))
    for j in cand_js:
        z_idx = np.flatnonzero(is_zt[:, j] & ht[:, j] & (d["days_listed"][:, j] > 20) & (np.arange(T) < T - 2))
        stock_zt_tis[j] = z_idx
        # Self wave-pullback event: prior 10d had >= 2 ZT or streak >= 2, followed by pullback day t with vol < 0.5 * 10d peak vol
        z10 = pd.Series(is_zt[:, j].astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy()
        vpk10 = pd.Series(vol[:, j]).rolling(11, min_periods=1).max().to_numpy()
        p_m = ht[:, j] & (~is_zt[:, j]) & (np.hstack([[0.0], z10[:-1]]) >= 2.0) & (vol[:, j] < 0.55 * np.maximum(vpk10, 1.0)) & (d["days_listed"][:, j] > 30) & (np.arange(T) < T - 6)
        stock_pull_tis[j] = np.flatnonzero(p_m)

    rd51_zt_n = np.zeros(n_rows, dtype=np.float32)
    rd51_zt_n1_ret = np.zeros(n_rows, dtype=np.float32)
    rd51_zt_n1_wr = np.full(n_rows, 0.5, dtype=np.float32)
    rd51_zt_lb_rate = np.full(n_rows, 0.25, dtype=np.float32)
    rd51_zt_dm_rate = np.full(n_rows, 0.20, dtype=np.float32)
    rd51_zt_eb_ret = np.zeros(n_rows, dtype=np.float32)
    rd51_pull_n = np.zeros(n_rows, dtype=np.float32)
    rd51_pull_5d_ret = np.zeros(n_rows, dtype=np.float32)
    rd51_pull_5d_wr = np.full(n_rows, 0.40, dtype=np.float32)
    rd51_pull_eb_wr = np.full(n_rows, 0.40, dtype=np.float32)
    rd51_pull_tp12_rate = np.full(n_rows, 0.20, dtype=np.float32)

    # Precompute SW2 member r20/r60 per (t, s) cache for speed
    sw2_member_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    unique_pairs = set(zip(ti_a.tolist(), sw2[ti_a, j_a].tolist()))
    for t, s in unique_pairs:
        if 0 <= s < len(d["sw2_names"]) and s != unk2:
            ms = np.flatnonzero(ht[t] & (~d["is_st"][t]) & (sw2[t] == s) & np.isfinite(r20_m[t]))
            if len(ms) >= 3:
                sw2_member_cache[(t, s)] = (ms, r20_m[t, ms], r60_m[t, ms])

    for i in range(n_rows):
        t, j = int(ti_a[i]), int(j_a[i])
        # dsh120: days since 120d high
        lo120_i = max(0, t - 119)
        sl_h = ah_v[lo120_i : t + 1, j]
        if np.isfinite(sl_h).any():
            dsh120[i] = float(t - (lo120_i + int(np.nanargmax(sl_h))))
        h18, l18 = float(hi180[t, j]), float(lo180[t, j])
        if np.isfinite(h18) and np.isfinite(l18) and h18 > l18:
            pos180[i] = float((ac[t, j] - l18) / (h18 - l18))
            brk180[i] = float(ac[t, j] / h18)
        h75, l75 = float(hi750[t, j]), float(lo750[t, j])
        if np.isfinite(h75) and np.isfinite(l75) and h75 > l75:
            pos750[i] = float((ac[t, j] - l75) / (h75 - l75))

        s_id = int(sw2[t, j])
        if 0 <= s_id < len(d["sw2_names"]) and s_id != unk2:
            sw2_dd120_v[i] = float(sw2p["sw2_dd120"][t, s_id])
            sw2_r5_v[i] = float(sw2p["sw2_r5"][t, s_id])
            sw2_r20_v[i] = float(sw2p["sw2_r20"][t, s_id])
            sw2_rk20_v[i] = float(sw2p["sw2_rank_r20"][t, s_id])
            sw2_kinst3_v[i] = float(sw2p["sw2_r3"][t, s_id] * sw2p["sw2_amt_spike3"][t, s_id])
            r5_ex_sw2[i] = float(r5_m[t, j] - sw2_r5_v[i]) if np.isfinite(r5_m[t, j]) else 0.0
            mc = sw2_member_cache.get((t, s_id))
            if mc is not None:
                ms, r20s, r60s = mc
                if np.isfinite(r20_m[t, j]):
                    intra_sw2_r20[i] = float(np.mean(r20s <= r20_m[t, j]))
                if np.isfinite(r60_m[t, j]):
                    intra_sw2_r60[i] = float(np.mean(r60s <= r60_m[t, j]))

        # RD051 strictly <= t - 2 (ZT) and <= t - 10 (pullback) so future 5d outcome is settled!
        z_arr = stock_zt_tis[j]
        z_hist = z_arr[z_arr <= t - 2]
        nz = len(z_hist)
        rd51_zt_n[i] = float(nz)
        if nz > 0:
            n1_r = ac[z_hist + 1, j] / np.maximum(ac[z_hist, j], 1e-6) - 1.0
            n1_r = n1_r[np.isfinite(n1_r)]
            if len(n1_r) > 0:
                m_r = float(np.mean(n1_r))
                rd51_zt_n1_ret[i] = m_r
                rd51_zt_n1_wr[i] = float(np.mean(n1_r > 0.0))
                rd51_zt_lb_rate[i] = float(np.mean(is_zt[z_hist + 1, j]))
                rd51_zt_dm_rate[i] = float(np.mean(n1_r < -0.05))
                rd51_zt_eb_ret[i] = float((len(n1_r) * m_r) / (len(n1_r) + 5.0))

        p_arr = stock_pull_tis[j]
        p_hist = p_arr[p_arr <= t - 10]
        np_h = len(p_hist)
        rd51_pull_n[i] = float(np_h)
        if np_h > 0:
            r5_p = ac[p_hist + 5, j] / np.maximum(ac[p_hist, j], 1e-6) - 1.0
            # Max high over p_hist+1..p_hist+5
            mx5 = np.array([np.nanmax(ah[u + 1 : u + 6, j]) / max(float(ac[u, j]), 1e-6) - 1.0 for u in p_hist])
            ok_p = np.isfinite(r5_p)
            if ok_p.any():
                r5_v = r5_p[ok_p]
                wr_raw = float(np.mean(r5_v > 0.0))
                rd51_pull_5d_ret[i] = float(np.mean(r5_v))
                rd51_pull_5d_wr[i] = wr_raw
                rd51_pull_eb_wr[i] = float((len(r5_v) * wr_raw + 3.0 * 0.40) / (len(r5_v) + 3.0))
                rd51_pull_tp12_rate[i] = float(np.mean(mx5[ok_p] >= 0.12))

    cols: dict[str, np.ndarray] = {}
    dims: dict[str, str] = {}
    def put(nm: str, val: Any, dim: str) -> None:
        cols[nm] = np.nan_to_num(np.asarray(val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        dims[nm] = dim

    D_V33 = "D10_v33_cycle_washout"
    put("v33_sw2_dd120", sw2_dd120_v, D_V33)
    put("v33_sw2_r5_s1", sw2_r5_v, D_V33)
    put("v33_sw2_r20", sw2_r20_v, D_V33)
    put("v33_k_inst3_t1", sw2_kinst3_v, D_V33)
    put("v33_k2_t5_rk20", sw2_rk20_v, D_V33)
    put("v33_intra_sw2_r20", intra_sw2_r20, D_V33)
    put("v33_intra_sw2_r60", intra_sw2_r60, D_V33)
    put("v33_r5_ex_sw2", r5_ex_sw2, D_V33)
    put("v33_dsh120", dsh120, D_V33)
    put("v33_pos180", pos180, D_V33)
    put("v33_brk180", brk180, D_V33)
    put("v33_pos750", pos750, D_V33)
    d_wash_bell = np.exp(-((dsh120 - 42.0) / 18.0) ** 2) * (1.0 - np.clip((pos180 - 0.72) / 0.28, 0.0, 1.0))
    put("v33_d_wash_bell", d_wash_bell, D_V33)
    put("v33_ma20_gt_ma60", (ma20[ti_a, j_a] > ma60[ti_a, j_a]).astype(np.float32), D_V33)
    put("v33_ma20_sl5", ma20_sl5[ti_a, j_a], D_V33)
    put("v33_vwap_s20", vwap_s20_mat[ti_a, j_a], D_V33)
    put("v33_amt20v60", amt20_m[ti_a, j_a] / np.maximum(amt60_m[ti_a, j_a], 1.0), D_V33)
    amtr20 = amt[ti_a, j_a] / np.maximum(amt20_m[ti_a, j_a], 1.0)
    clx_m = (pos180 >= 0.70) & (amtr20 >= 2.2) & (df["ush_t"].to_numpy(float) >= 0.35) & (df["ret1_t"].to_numpy(float) < 0.0)
    put("v33_clx_mine", clx_m.astype(np.float32), D_V33)

    D_RD51 = "D11_rd51_self_memory"
    put("rd51_hist_zt_n", rd51_zt_n, D_RD51)
    put("rd51_hist_zt_n1_ret", rd51_zt_n1_ret, D_RD51)
    put("rd51_hist_zt_n1_wr", rd51_zt_n1_wr, D_RD51)
    put("rd51_hist_zt_lb_rate", rd51_zt_lb_rate, D_RD51)
    put("rd51_hist_zt_dm_rate", rd51_zt_dm_rate, D_RD51)
    put("rd51_hist_zt_eb_ret", rd51_zt_eb_ret, D_RD51)
    put("rd51_self_pull_n", rd51_pull_n, D_RD51)
    put("rd51_self_pull_5d_ret", rd51_pull_5d_ret, D_RD51)
    put("rd51_self_pull_5d_wr", rd51_pull_5d_wr, D_RD51)
    put("rd51_self_pull_eb_wr", rd51_pull_eb_wr, D_RD51)
    put("rd51_self_pull_tp12_rate", rd51_pull_tp12_rate, D_RD51)
    put("rd51_is_new_face", (rd51_pull_n == 0).astype(np.float32), D_RD51)

    D_STR = "D12_cross_strat_8"
    put("rd49_x_score", d["rd49_x_score"][ti_a], D_STR)
    put("rd49_y_score", d["rd49_y_score"][ti_a], D_STR)
    put("rd49_r_union", d["rd49_r_union"][ti_a], D_STR)
    put("rd49_is_red_floor", d["rd49_is_red_floor"][ti_a], D_STR)
    put("cs_1to2_fb20_siphon", mkt20_zt[ti_a], D_STR)
    put("cs_3to4_hb_repack_10d", hb4_repack_10d[ti_a], D_STR)
    put("cs_3to4_amt_spike_35x", (df["d6_amt_vs_ma5"].to_numpy(float) >= 3.5).astype(np.float32), D_STR)
    put("cs_pry_strong_yang", ((ac[ti_a, j_a] > d["adj_open"][ti_a, j_a]) & (df["clv_t"].to_numpy(float) >= 0.70)).astype(np.float32), D_STR)
    wd = pd.to_datetime(df["date"]).dt.weekday.to_numpy(dtype=np.int32)
    put("cs_weekday_mon", (wd == 0).astype(np.float32), D_STR)
    put("cs_weekday_fri", (wd == 4).astype(np.float32), D_STR)
    put("cs_weekday_num", wd.astype(np.float32), D_STR)

    return cols, dims


def add_holders_funds_policy_etf_kpl(df: pd.DataFrame, hub: dict[str, Any], end_cutoff: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Extract Top10 merged lockup, Fund QoQ, Top50 PM new-face, Policy/W1B, RD035, RD050 ETF, KPL clean pulse & LHB 8-strat features."""
    d = hub["d"]
    codes_arr = df["code"].to_numpy(dtype=str)
    dates_arr = df["date"].to_numpy(dtype=str)
    t1_dates_arr = df["t1_date"].to_numpy(dtype=str)
    sw2_arr = df["sw2"].to_numpy(dtype=str)
    cand_codes = set(codes_arr)
    n_rows = len(df)

    cols: dict[str, np.ndarray] = {}
    dims: dict[str, str] = {}
    def put(nm: str, val: Any, dim: str) -> None:
        cols[nm] = np.nan_to_num(np.asarray(val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        dims[nm] = dim

    # 1. Merged PIT Top10 Lockup (both pit_top10_all_codes + pit_top10_freeholders_cache)
    holders: dict[str, list[tuple[str, str, float, float]]] = {}
    if HOLDERS_ALL_JSON.exists():
        raw_a = json.loads(HOLDERS_ALL_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_a.items():
            c6z = str(c6).zfill(6)
            if c6z in cand_codes and lst:
                sr = sorted([(str(x[0])[:10], str(x[1])[:10], float(x[2]), float(x[3]) if len(x) > 3 else 0.0)
                             for x in lst if len(x) >= 3 and "2000-01-01" <= str(x[0])[:10] <= end_cutoff])
                if sr:
                    holders[c6z] = sr
    if HOLDERS_FREE_JSON.exists():
        raw_f = json.loads(HOLDERS_FREE_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_f.items():
            c6z = str(c6).zfill(6)
            if c6z in cand_codes and lst:
                by_ed: dict[str, list[Any]] = {}
                for it in lst:
                    nd = str(it.get("NOTICE_DATE") or "")[:10]
                    ed = str(it.get("END_DATE") or "")[:10]
                    rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                    if "2000-01-01" <= nd <= end_cutoff and ed and rt > 0:
                        rec = by_ed.setdefault(ed, [nd, 0.0, 0.0])
                        rec[0] = min(rec[0], nd)
                        rec[1] += rt
                        if rt >= 5.0:
                            rec[2] += rt
                sr_f = sorted([(v[0], ed, min(95.0, v[1]), min(95.0, v[2])) for ed, v in by_ed.items()])
                if c6z not in holders or (sr_f and sr_f[-1][0] > holders[c6z][-1][0]):
                    holders[c6z] = sr_f

    lock10_m = np.full(n_rows, np.nan, dtype=np.float32)
    lock_ge5 = np.full(n_rows, np.nan, dtype=np.float32)
    lock_qoq = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        lst = holders.get(str(codes_arr[i]))
        if not lst:
            continue
        dt_i = str(dates_arr[i])
        best_idx = -1
        for k, (nd, _ed, _l10, _lg5) in enumerate(lst):
            if nd < dt_i:
                best_idx = k
            else:
                break
        if best_idx >= 0:
            lock10_m[i] = lst[best_idx][2]
            lock_ge5[i] = lst[best_idx][3]
            if best_idx > 0:
                lock_qoq[i] = lst[best_idx][2] - lst[best_idx - 1][2]

    fmv = df["float_mv_yi"].to_numpy(float)
    amt_v = df["amt_t_yi"].to_numpy(float)
    l10_clean = np.where(np.isfinite(lock10_m), np.clip(lock10_m, 0.0, 95.0), np.nan)
    rfmv = np.where(np.isfinite(l10_clean), fmv * (1.0 - l10_clean / 100.0), fmv)
    rturn = np.where(rfmv > 0.1, amt_v / rfmv * 100.0, df["turn_pct_t"].to_numpy(float))

    D_CHIP = "D13_chips_pm_funds"
    put("cs_lock10_merged", np.where(np.isfinite(l10_clean), l10_clean, 45.0), D_CHIP)
    put("cs_lock_ge5_pct", np.where(np.isfinite(lock_ge5), lock_ge5, 20.0), D_CHIP)
    put("cs_lock10_qoq_chg", lock_qoq, D_CHIP)
    put("cs_real_free_mcap", rfmv, D_CHIP)
    put("cs_real_turn", rturn, D_CHIP)
    t23_gold = np.where((np.nan_to_num(l10_clean, 0.0) >= 50.0) & (rturn >= 15.0) & (rturn <= 65.0), 1.0, np.where(rturn < 8.0, -1.0, 0.0))
    put("cs_2to3_real_turn_gold", t23_gold, D_CHIP)
    put("cs_4to5_f49_chip", ((np.nan_to_num(l10_clean, 0.0) >= 45.0) & (rfmv >= 45.0)).astype(np.float32), D_CHIP)

    # 2. Fund Holdings QoQ & Top50 PM New-Face Anti-Old (strictly pool_type == 'prev_year_top50_pit')
    fh = pd.read_parquet(FUND_HOLD_PARQ, columns=["code", "pit_avail_date", "fund_cnt", "fund_cnt_qoq", "hold_pct_float_qoq"])
    fh = fh[fh["code"].isin(cand_codes) & (fh["pit_avail_date"] <= end_cutoff)].sort_values(["code", "pit_avail_date"])
    fh_map = {str(c6): (g["pit_avail_date"].to_numpy(dtype=str), g["fund_cnt"].to_numpy(dtype=np.float32),
                        g["fund_cnt_qoq"].fillna(0.0).to_numpy(dtype=np.float32), g["hold_pct_float_qoq"].fillna(0.0).to_numpy(dtype=np.float32))
              for c6, g in fh.groupby("code", sort=False)}
    del fh

    pm = pd.read_parquet(PM50_Q_PARQ, columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add", "sum_nav_weight"])
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"] <= end_cutoff)].copy()
    pm["c6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
    pm = pm[pm["c6"].isin(cand_codes)].sort_values(["c6", "pit_avail_date"])
    pm_map = {str(c6): (g["pit_avail_date"].to_numpy(dtype=str), g["n_top_pm_hold"].to_numpy(dtype=np.float32),
                        g["n_top_pm_new_entry"].to_numpy(dtype=np.float32), g["n_top_pm_heavy_add"].to_numpy(dtype=np.float32))
              for c6, g in pm.groupby("c6", sort=False)}
    del pm

    fh_cnt = np.zeros(n_rows, dtype=np.float32); fh_qoq = np.zeros(n_rows, dtype=np.float32); fh_pct_qoq = np.zeros(n_rows, dtype=np.float32)
    pm_hold = np.zeros(n_rows, dtype=np.float32); pm_new = np.zeros(n_rows, dtype=np.float32); pm_heavy = np.zeros(n_rows, dtype=np.float32); pm_prev4_max = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        c6, dt_i = str(codes_arr[i]), str(dates_arr[i])
        ft = fh_map.get(c6)
        if ft is not None:
            idx = bisect.bisect_right(ft[0], dt_i) - 1
            if idx >= 0:
                fh_cnt[i], fh_qoq[i], fh_pct_qoq[i] = ft[1][idx], ft[2][idx], ft[3][idx]
        pt = pm_map.get(c6)
        if pt is not None:
            idx = bisect.bisect_right(pt[0], dt_i) - 1
            if idx >= 0:
                pm_hold[i], pm_new[i], pm_heavy[i] = pt[1][idx], pt[2][idx], pt[3][idx]
                lo_4 = max(0, idx - 4)
                if idx > 0:
                    pm_prev4_max[i] = float(np.max(pt[1][lo_4:idx]))
    put("cs_fh_sweet_qoq", _cs_pct_by_day(fh_qoq, dates_arr), D_CHIP)
    put("cs_fh_pct_qoq", fh_pct_qoq, D_CHIP)
    put("cs_fund_crowd_pen", (fh_cnt >= 120).astype(np.float32), D_CHIP)
    put("cs_pm50_new_entry", pm_new, D_CHIP)
    put("cs_pm50_heavy_add", pm_heavy, D_CHIP)
    put("cs_pm50_prev4q_max", pm_prev4_max, D_CHIP)
    put("cs_pm50_newface_anti_old", np.where((pm_new > 0) & (pm_prev4_max <= 1), 1.0, np.where(pm_prev4_max >= 3, -1.0, 0.0)), D_CHIP)

    # 3. Clean KPL 20d/5d Pulse (filtering 5 <= plate_size <= 250!)
    kpl_dt_list = []
    kpl_code_plates: dict[str, dict[str, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            if dt_s < "2020-07-01" or dt_s > end_cutoff:
                continue
            pl_valid = []
            for pl in o.get("plates", []):
                stks = pl.get("stocks", [])
                c_set = {str(s[0]).strip().zfill(6) for s in stks if s and s[0]}
                if 5 <= len(c_set) <= 250:
                    pl_valid.append((len(c_set), c_set))
            pl_valid.sort(key=lambda x: -x[0])
            for rk, (sz, c_set) in enumerate(pl_valid, 1):
                for c6 in c_set & cand_codes:
                    kpl_code_plates[dt_s][c6].append((rk, sz))
            kpl_dt_list.append(dt_s)
    kpl_in20 = np.zeros(n_rows, dtype=np.float32)
    kpl_in5 = np.zeros(n_rows, dtype=np.float32)
    kpl_rk_best = np.full(n_rows, 20.0, dtype=np.float32)
    kpl_warm_3to7 = np.zeros(n_rows, dtype=np.float32)
    all_dts = d["dates"]
    d2i = d["d2i"]
    for i in range(n_rows):
        t_i = d2i[str(dates_arr[i])]
        c6 = str(codes_arr[i])
        c20 = c5 = 0
        best_rk = 20
        best_sz = 0
        for u in range(max(0, t_i - 19), t_i + 1):
            lst = kpl_code_plates.get(str(all_dts[u]), {}).get(c6)
            if lst:
                c20 += 1
                if u >= t_i - 4:
                    c5 += 1
                if u == t_i:
                    best_rk = min(x[0] for x in lst)
                    best_sz = max(x[1] for x in lst)
        kpl_in20[i] = float(c20); kpl_in5[i] = float(c5); kpl_rk_best[i] = float(best_rk)
        kpl_warm_3to7[i] = float((3 <= best_rk <= 7) or (2 <= best_sz <= 6))
    D_STR = "D12_cross_strat_8"
    put("cs_kpl_in20d_clean", kpl_in20, D_STR)
    put("cs_kpl_in5d_clean", kpl_in5, D_STR)
    put("cs_kpl_rk_clean", kpl_rk_best, D_STR)
    put("cs_kpl_warm_3to7", kpl_warm_3to7, D_STR)

    # 4. LHB 8-strat features (Day-Surfer Youzi, Org sell > 2000w, Quant sell)
    lhb = pd.read_parquet(CLEAN_LHB_PARQ, columns=["date", "stock_code", "is_three", "TRADE_ID", "OPERATEDEPT_NAME", "NET", "side"])
    lhb["c6"] = lhb["stock_code"].astype(str).str.zfill(6)
    lhb["dt"] = lhb["date"].astype(str).str[:10]
    lhb = lhb[lhb["c6"].isin(cand_codes) & (lhb["dt"] >= "2020-07-01") & (lhb["dt"] <= end_cutoff)].copy()
    lhb = lhb.sort_values(["dt", "c6", "is_three"])
    lhb["is_surf"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains(RE_DAY_SURF, na=False) & (lhb["side"] == "B")
    lhb["is_org_sell2k"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False) & (lhb["NET"].fillna(0.0) < -2000e4)
    lhb["is_q_sell"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("量化|华鑫.*上海|国泰.*总部", na=False) & (lhb["NET"].fillna(0.0) < 0)
    lhb_agg = lhb.groupby(["c6", "dt"], as_index=False).agg(surf=("is_surf", "max"), org_s2k=("is_org_sell2k", "max"), q_sell=("is_q_sell", "max"))
    lhb_by_c = {str(c6): (g["dt"].to_numpy(dtype=str), g["surf"].to_numpy(dtype=np.float32), g["org_s2k"].to_numpy(dtype=np.float32), g["q_sell"].to_numpy(dtype=np.float32))
                for c6, g in lhb_agg.groupby("c6", sort=False)}
    del lhb, lhb_agg
    s_surf = np.zeros(n_rows, dtype=np.float32); s_orgs = np.zeros(n_rows, dtype=np.float32); s_qs = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        lt = lhb_by_c.get(str(codes_arr[i]))
        if lt is None:
            continue
        dt_i = str(dates_arr[i])
        pk_i = str(df["pk_date"].iloc[i])
        lo = bisect.bisect_left(lt[0], pk_i)
        hi = bisect.bisect_left(lt[0], dt_i)  # strictly < dt_i for EOD!
        if hi > lo:
            s_surf[i] = float(np.max(lt[1][lo:hi]))
            s_orgs[i] = float(np.max(lt[2][lo:hi]))
            s_qs[i] = float(np.max(lt[3][lo:hi]))
    put("cs_3to4_day_surf_yz", s_surf, D_STR)
    put("cs_3to4_org_sell_2kw", s_orgs, D_STR)
    put("cs_4to5_quant_sell", s_qs, D_STR)

    # 5. V3.3 Policy Bottom + W1B + RD035 Market + RD050 ETF
    D_POL = "D14_policy_etf_regime"
    pb = pd.read_parquet(PB_PARQ, columns=["date", "v3_score_eod", "etf22_amt_spike", "etf22_wflow_5d", "nt_consec_buy_days_calc"])
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb[pb["date"] <= end_cutoff].sort_values("date").drop_duplicates("date")
    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "S1_EOD_ge60_w", "llm_is_rescue_5d", "llm_is_crackdown_1d", "w1b_dt_converge_ratio"])
    w1b["date"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["date"] <= end_cutoff].sort_values("date").drop_duplicates("date")
    rdm = pd.read_parquet(RD035_MKT_PARQ, columns=["trade_date", "L1_lb_promo_t1", "L1_duanban_damian_t1", "L1_zt_pct60_t1", "L1_smb_20d_t1", "L1_breadth_20d_t1", "mkt_margin_to_float_pct_t1"]).rename(columns={"trade_date": "date"})
    rdm["date"] = rdm["date"].astype(str).str[:10]
    rdm = rdm[rdm["date"] <= end_cutoff].sort_values("date").drop_duplicates("date")

    cal_df = pd.DataFrame({"date": dates_arr}).drop_duplicates().sort_values("date")
    cal_df = cal_df.merge(pb, on="date", how="left").merge(w1b, on="date", how="left").merge(rdm, on="date", how="left").ffill().fillna(0.0)
    m_lut = cal_df.set_index("date").to_dict(orient="index")
    for k_col, out_nm in [
        ("v3_score_eod", "v33_score_eod"), ("etf22_amt_spike", "v33_etf22_amt_spike"), ("etf22_wflow_5d", "v33_etf22_wflow_5d"),
        ("S1_EOD_ge60_w", "v33_s1_eod_ge60"), ("llm_is_rescue_5d", "v33_llm_rescue_5d"), ("llm_is_crackdown_1d", "v33_llm_crackdown_1d"),
        ("w1b_dt_converge_ratio", "v33_dt_converge_ratio"), ("L1_lb_promo_t1", "rd35_l1_lb_promo"),
        ("L1_duanban_damian_t1", "rd35_l1_duanban_damian"), ("L1_zt_pct60_t1", "rd35_l1_zt_pct60"),
        ("L1_smb_20d_t1", "rd35_l1_smb_20d"), ("L1_breadth_20d_t1", "rd35_l1_breadth_20d"),
    ]:
        put(out_nm, [m_lut[dt][k_col] for dt in dates_arr], D_POL)

    # RD050 ETF daily return & T+1 open gap
    etf = pd.read_parquet(ETF_PIT_PARQ, columns=["dt", "code", "close_qfq", "prev_close_qfq", "etf_ret_5d", "etf_open_pct", "etf_open_ex_1000"])
    etf = etf[etf["dt"] <= end_cutoff].copy()
    etf["ret1"] = etf["close_qfq"] / np.maximum(etf["prev_close_qfq"], 1e-6) - 1.0
    etf_map = {(str(r.dt), str(r.code)): (float(r.ret1), float(r.etf_ret_5d), float(r.etf_open_pct), float(r.etf_open_ex_1000)) for r in etf.itertuples(index=False)}
    del etf
    e_r1 = np.zeros(n_rows, dtype=np.float32); e_r5 = np.zeros(n_rows, dtype=np.float32); e_gap_t1 = np.zeros(n_rows, dtype=np.float32); e_ex_t1 = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        ec = SW2_TO_ETF.get(str(sw2_arr[i]), "512100")
        v0 = etf_map.get((str(dates_arr[i]), ec))
        if v0 is not None:
            e_r1[i], e_r5[i] = v0[0], v0[1]
        v1 = etf_map.get((str(t1_dates_arr[i]), ec))
        if v1 is not None:
            e_gap_t1[i], e_ex_t1[i] = v1[2], v1[3]
    put("rd50_prim_etf_ret1", e_r1, D_POL)
    put("rd50_prim_etf_ret5", e_r5, D_POL)
    put("rd50_stk_vs_etf_5d", df["d2_ret5_t"].to_numpy(float) - e_r5, D_POL)
    # T+1 09:25 open-only features (explicitly prefixed t1o_ so EOD never leaks!)
    put("t1o_rd50_etf_gap", e_gap_t1, D_POL)
    put("t1o_rd50_etf_ex1000", e_ex_t1, D_POL)

    return cols, dims


def add_antidrift_alt_factors(df: pd.DataFrame, hub: dict[str, Any], end_cutoff: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """
    Build ~45 anti-drift alternative & text factors:
      - Xueqiu + Guba stitched & cross-sectional rank normalized (zero scraper drift!)
      - CNINFO positive hard catalysts & strict PIT
      - IR Q&A denial-stripped positive confirmations
      - Industry flash/IR heat CS-normalized
      - Flash/News media CS-normalized
    """
    d = hub["d"]
    codes_arr = df["code"].to_numpy(dtype=str)
    dates_arr = df["date"].to_numpy(dtype=str)
    sw2_arr = df["sw2"].to_numpy(dtype=str)
    cand_codes = set(codes_arr)
    n_rows = len(df)
    all_dts, d2i = d["dates"], d["d2i"]

    cols: dict[str, np.ndarray] = {}
    dims: dict[str, str] = {}
    def put(nm: str, val: Any, dim: str) -> None:
        cols[nm] = np.nan_to_num(np.asarray(val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        dims[nm] = dim

    D_ALT = "D15_alt_text_antidrift"

    # 1. Xueqiu + Guba + Community stitched (strictly <= 15:00 & <= end_cutoff)
    xq_cnt: dict[tuple[str, str], int] = defaultdict(int)
    gb_cnt: dict[tuple[str, str], int] = defaultdict(int)
    gb_read: dict[tuple[str, str], int] = defaultdict(int)
    gb_cmt: dict[tuple[str, str], int] = defaultdict(int)
    tgb_jygs_cnt: dict[tuple[str, str], int] = defaultdict(int)

    con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    for sym, dt_s in con_xg.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2020-07-01' AND created_time_str <= ?", (end_cutoff + " 15:00:00",)):
        c6 = str(sym or "")[-6:].zfill(6)
        if c6 in cand_codes and str(dt_s)[11:19] <= "15:00:00":
            xq_cnt[(c6, str(dt_s)[:10])] += 1
    for sc, pt, d1d, rc, cc in con_xg.execute("SELECT sec_code, pub_time, d1_date, read_cnt, comment_cnt FROM guba_posts WHERE d1_date >= '2020-07-01' AND d1_date <= ?", (end_cutoff,)):
        c6 = str(sc or "").zfill(6)
        if c6 in cand_codes:
            ds_p = str(pt)[:10] if pt else str(d1d)[:10]
            if ds_p <= end_cutoff and (not pt or str(pt)[11:19] <= "15:00:00"):
                gb_cnt[(c6, ds_p)] += 1
                gb_read[(c6, ds_p)] += int(rc or 0)
                gb_cmt[(c6, ds_p)] += int(cc or 0)
    con_xg.close()

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    for src, sym, dt_s in con_cm.execute("SELECT source, symbol, pub_datetime_cst FROM community_posts WHERE pub_datetime_cst >= '2020-07-01' AND pub_datetime_cst <= ?", (end_cutoff + " 15:00:00",)):
        c6 = str(sym or "")[-6:].zfill(6)
        if c6 not in cand_codes or str(dt_s)[11:19] > "15:00:00":
            continue
        ds_p = str(dt_s)[:10]
        if src == "xueqiu" and ds_p >= "2026-11-14":
            xq_cnt[(c6, ds_p)] += 1
        elif src in ("eastmoney_guba", "guba") and (("2024-03-05" <= ds_p <= "2026-10-29") or (ds_p >= "2026-11-11")):
            gb_cnt[(c6, ds_p)] += 1
        elif src in ("taoguba", "jiuyangongshe"):
            tgb_jygs_cnt[(c6, ds_p)] += 1
    con_cm.close()

    xq1 = np.zeros(n_rows, dtype=np.float32); xq3 = np.zeros(n_rows, dtype=np.float32); xq5 = np.zeros(n_rows, dtype=np.float32); xq60 = np.zeros(n_rows, dtype=np.float32)
    gb3 = np.zeros(n_rows, dtype=np.float32); gb5 = np.zeros(n_rows, dtype=np.float32); gb60 = np.zeros(n_rows, dtype=np.float32)
    gbr3 = np.zeros(n_rows, dtype=np.float32); gbc3 = np.zeros(n_rows, dtype=np.float32); tj5 = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        c6, dt_i = str(codes_arr[i]), str(dates_arr[i])
        t_i = d2i[dt_i]
        xq1[i] = float(xq_cnt.get((c6, dt_i), 0))
        sx3 = sx5 = sx60 = sg3 = sg5 = sg60 = sgr3 = sgc3 = stj5 = 0
        for u in range(max(0, t_i - 59), t_i + 1):
            du = str(all_dts[u])
            xv, gv = xq_cnt.get((c6, du), 0), gb_cnt.get((c6, du), 0)
            sx60 += xv; sg60 += gv
            if u >= t_i - 4:
                sx5 += xv; sg5 += gv; stj5 += tgb_jygs_cnt.get((c6, du), 0)
            if u >= t_i - 2:
                sx3 += xv; sg3 += gv; sgr3 += gb_read.get((c6, du), 0); sgc3 += gb_cmt.get((c6, du), 0)
        xq3[i] = sx3; xq5[i] = sx5; xq60[i] = sx60
        gb3[i] = sg3; gb5[i] = sg5; gb60[i] = sg60; gbr3[i] = sgr3; gbc3[i] = sgc3; tj5[i] = stj5

    xq_cs_t = _cs_pct_by_day(xq1, dates_arr)
    xq_cs_3 = _cs_pct_by_day(xq3, dates_arr)
    gb_cs_3 = _cs_pct_by_day(gb3, dates_arr)
    amt_cs = _cs_pct_by_day(df["amt_t_yi"].to_numpy(float), dates_arr)
    put("alt_xq_cs_pct_t", xq_cs_t, D_ALT)
    put("alt_xq_cs_pct_3d", xq_cs_3, D_ALT)
    put("alt_xq_surge_5v60", (xq5 + 0.5) / (xq60 / 12.0 + 0.5), D_ALT)
    put("alt_xq_rel_amt_div", xq_cs_3 - amt_cs, D_ALT)
    put("alt_xq_dark_lowpos", ((xq_cs_3 < 0.45) & (df["pos20_t"].to_numpy(float) <= 0.45)).astype(np.float32), D_ALT)
    put("alt_xq_crowd_trap", ((xq_cs_3 >= 0.80) & (df["turn_pct_t"].to_numpy(float) >= 12.0)).astype(np.float32), D_ALT)
    put("alt_gb_cs_pct_3d", gb_cs_3, D_ALT)
    put("alt_gb_surge_5v60", (gb5 + 1.0) / (gb60 / 12.0 + 1.0), D_ALT)
    put("alt_gb_read_cs_pct", _cs_pct_by_day(gbr3, dates_arr), D_ALT)
    put("alt_gb_cmt_ratio", gbc3 / np.maximum(gbr3, 100.0), D_ALT)
    put("alt_xq_vs_gb_cs_diff", xq_cs_3 - gb_cs_3, D_ALT)
    put("alt_tgb_jygs_5d", tj5, D_ALT)

    # 2. CNINFO Positive Hard Catalysts + Strict PIT (<= date 14:55:00 & <= end_cutoff)
    cn_ord, cn_buy, cn_ma, cn_inc, cn_tech, cn_red, cn_law, cn_all = [defaultdict(list) for _ in range(8)]
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for sc, pub, tit in con_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2020-06-01' AND pub_datetime_cst <= ?", (end_cutoff + " 15:00:00",)):
        c6 = str(sc or "").zfill(6)
        if c6 not in cand_codes or not pub:
            continue
        p_s, t_s = str(pub)[:19], str(tit or "")
        cn_all[c6].append(p_s)
        if RE_CN_ORDER.search(t_s): cn_ord[c6].append(p_s)
        if RE_CN_BUYBACK.search(t_s): cn_buy[c6].append(p_s)
        if RE_CN_MA.search(t_s): cn_ma[c6].append(p_s)
        if RE_CN_INC.search(t_s): cn_inc[c6].append(p_s)
        if RE_CN_TECH.search(t_s): cn_tech[c6].append(p_s)
        if RE_CN_REDUCE.search(t_s): cn_red[c6].append(p_s)
        if RE_CN_LAW.search(t_s): cn_law[c6].append(p_s)
    con_cn.close()
    def _sdict(mp): return {k: np.array(sorted(set(v)), dtype=str) for k, v in mp.items()}
    cn_ord, cn_buy, cn_ma, cn_inc, cn_tech, cn_red, cn_law, cn_all = map(_sdict, (cn_ord, cn_buy, cn_ma, cn_inc, cn_tech, cn_red, cn_law, cn_all))

    # 3. IR Q&A Denial-Stripped Positive Confirmations
    ir_pos, ir_den = defaultdict(list), defaultdict(list)
    con_ir = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    for sc, pub, ft in con_ir.execute("SELECT sec_code, pub_datetime_cst, full_text FROM ir_qa WHERE pub_datetime_cst >= '2020-06-01' AND pub_datetime_cst <= ?", (end_cutoff + " 15:00:00",)):
        c6 = str(sc or "").zfill(6)
        if c6 not in cand_codes or not pub:
            continue
        p_s, txt = str(pub)[:19], str(ft or "")
        has_den = bool(RE_IR_DENIAL.search(txt))
        if has_den:
            ir_den[c6].append(p_s)
        elif RE_IR_POS.search(txt):
            ir_pos[c6].append(p_s)
    con_ir.close()
    ir_pos, ir_den = _sdict(ir_pos), _sdict(ir_den)

    dt_s = pd.to_datetime(df["date"])
    s5 = (dt_s - pd.Timedelta(days=5)).dt.strftime("%Y-%m-%d").to_numpy()
    s7 = (dt_s - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d").to_numpy()
    s30 = (dt_s - pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d").to_numpy()
    s90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()

    v_ord = np.zeros(n_rows, dtype=np.float32); v_buy = np.zeros(n_rows, dtype=np.float32); v_ma = np.zeros(n_rows, dtype=np.float32)
    v_inc = np.zeros(n_rows, dtype=np.float32); v_tech = np.zeros(n_rows, dtype=np.float32)
    v_red = np.zeros(n_rows, dtype=np.float32); v_law = np.zeros(n_rows, dtype=np.float32); v_nsurge = np.zeros(n_rows, dtype=np.float32)
    v_irp30 = np.zeros(n_rows, dtype=np.float32); v_ird30 = np.zeros(n_rows, dtype=np.float32); v_irp7 = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        c6, cut = str(codes_arr[i]), str(dates_arr[i]) + " 14:55:00"
        v_ord[i] = _cnt_range(cn_ord.get(c6), s30[i], cut)
        v_buy[i] = _cnt_range(cn_buy.get(c6), s90[i], cut)
        v_ma[i] = _cnt_range(cn_ma.get(c6), s90[i], cut)
        v_inc[i] = _cnt_range(cn_inc.get(c6), s90[i], cut)
        v_tech[i] = _cnt_range(cn_tech.get(c6), s90[i], cut)
        v_red[i] = _cnt_range(cn_red.get(c6), s90[i], cut)
        v_law[i] = _cnt_range(cn_law.get(c6), s90[i], cut)
        c5n, c30n = _cnt_range(cn_all.get(c6), s5[i], cut), _cnt_range(cn_all.get(c6), s30[i], cut)
        v_nsurge[i] = (c5n + 0.5) / (c30n / 6.0 + 0.5)
        v_irp30[i] = _cnt_range(ir_pos.get(c6), s30[i], cut)
        v_ird30[i] = _cnt_range(ir_den.get(c6), s30[i], cut)
        v_irp7[i] = _cnt_range(ir_pos.get(c6), s7[i], cut)

    v_pos_all = v_ord + (v_buy > 0).astype(float) + (v_ma > 0).astype(float) + (v_inc > 0).astype(float) + (v_tech > 0).astype(float)
    put("alt_cn_pos_order_30d", v_ord, D_ALT)
    put("alt_cn_pos_buyback_90d", v_buy, D_ALT)
    put("alt_cn_pos_ma_90d", v_ma, D_ALT)
    put("alt_cn_pos_incentive_90d", v_inc, D_ALT)
    put("alt_cn_pos_tech_90d", v_tech, D_ALT)
    put("alt_cn_pos_all_cat", v_pos_all, D_ALT)
    put("alt_cn_neg_reduce_90d", v_red, D_ALT)
    put("alt_cn_neg_law_90d", v_law, D_ALT)
    put("alt_cn_net_catalyst", v_pos_all - 2.0 * (v_red + v_law), D_ALT)
    put("alt_cn_notice_surge_5v30", v_nsurge, D_ALT)
    put("alt_ir_pos_30d", v_irp30, D_ALT)
    put("alt_ir_denial_30d", v_ird30, D_ALT)
    put("alt_ir_pos_ratio_30d", (v_irp30 + 0.5) / (v_irp30 + v_ird30 + 1.0), D_ALT)
    put("alt_ir_pos_7d", v_irp7, D_ALT)
    put("alt_ir_pos_surge_7v30", (v_irp7 + 0.2) / (v_irp30 / 4.3 + 0.2), D_ALT)

    # 4. Flash / News / Industry Heat Cross-Sectional Normalized
    fh_df = pd.read_parquet(FLASH_HEAT_PARQ, columns=[
        "trade_date", "theme_layer", "theme_name", "flash_share_5d_t1", "ir_share_5d",
        "inst_ind_lead_z_t1", "retail_lag_z_t1", "inst_lead_minus_retail_lag_t1", "broker_report_share_z_60d_t1",
        "mainline_20d_z120_t1", "heat_z_20d"
    ])
    fh_df = fh_df[(fh_df["theme_layer"] == "SW2") & (fh_df["trade_date"] <= end_cutoff)].copy()
    for c_fh in ("flash_share_5d_t1", "ir_share_5d", "inst_ind_lead_z_t1", "retail_lag_z_t1", "broker_report_share_z_60d_t1", "mainline_20d_z120_t1"):
        fh_df[f"{c_fh}_cs"] = fh_df.groupby("trade_date")[c_fh].rank(pct=True)
    fh_map = {(str(r.trade_date)[:10], str(r.theme_name)): (
        float(r.flash_share_5d_t1_cs or 0.5), float(r.ir_share_5d_cs or 0.5), float(r.inst_ind_lead_z_t1_cs or 0.5),
        float(r.retail_lag_z_t1_cs or 0.5), float(r.inst_lead_minus_retail_lag_t1 or 0.0), float(r.broker_report_share_z_60d_t1_cs or 0.5),
        float(r.mainline_20d_z120_t1_cs or 0.5), float(r.heat_z_20d or 0.0)
    ) for r in fh_df.itertuples(index=False)}
    del fh_df
    fh_arr = np.full((n_rows, 8), [0.5, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    for i in range(n_rows):
        v = fh_map.get((str(dates_arr[i]), str(sw2_arr[i])))
        if v is not None:
            fh_arr[i] = v
    for idx_f, nm in enumerate([
        "alt_fh_flash_cs_pct", "alt_fh_ir_cs_pct", "alt_fh_inst_lead_cs_pct", "alt_fh_retail_lag_cs_pct",
        "alt_fh_lead_minus_ret_cs", "alt_fh_broker_cs_pct", "alt_fh_mainline_cs_pct", "alt_fh_heat_20d_z"
    ]):
        put(nm, fh_arr[:, idx_f], D_ALT)

    # 5. News & Flash News CS-normalized
    put("alt_news_5d_cs_pct", _cs_pct_by_day(df["d7_news_mention_5d"].to_numpy(float), dates_arr), D_ALT)
    put("alt_flash_5d_cs_pct", _cs_pct_by_day(df["d7_flash_mention_5d"].to_numpy(float), dates_arr), D_ALT)
    put("alt_media_quiet_ratio", df["wave_gain"].to_numpy(float) / (1.0 + np.log1p(df["d7_flash_mention_5d"].to_numpy(float) + df["d7_news_mention_5d"].to_numpy(float))), D_ALT)

    return cols, dims
