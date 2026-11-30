#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_frontier_env.py
Memory-frugal (<1.35 GB RSS), strictly causal PIT environment for Strategy 2 (V4-S2-A2-W2Frontier).
Fuses:
  - 10Y stock execution matrices (2016-01-04 .. 2026-11-27, or truncated <= cutoff_date)
  - 8 orthogonal float16 sub-pillars streamed from W2A Top 60 steel factors
  - W1A 246-col SW2 & SW3 daily PIT DNA (de-SOE strength, 3-layer heat, ind_rep 95th blow-off)
  - W1B 4-state regime classifier & CSI300 benchmark
  - W6 Sniper blow-off exit & washout shield cache (mmap_mode='r')
  - Top-50 PM quarterly consensus (STRICTLY prev_year_top50_pit, pit_avail_date <= T)
ZERO yfinance, ZERO akshare, all SQLite ?mode=ro, OMP_NUM_THREADS=1.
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
from scipy.stats import rankdata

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
P4_CACHE = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/p4_v21_final/_cache"
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
S2_ROOT = REFINERY / "s2_subbeta_rotation"
W1A_PARQ = S2_ROOT / "w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
W1B_REG_PARQ = S2_ROOT / "a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
W2A_CACHE = S2_ROOT / "_cache/w2a_top60_factors"
W6_CACHE = REFINERY / "s1_policy_bottom/a2_crossdomain_master/_w6_cache"
FRONTIER_DIR = S2_ROOT / "a2_w2_frontier"

WARMUP_START = "2015-01-05"
EVAL_START = "2016-01-04"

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

W1A_COLS = [
    "desoe_strength_20d",
    "ex_top3_ew_ret_5d",
    "ex_top3_ew_ret_20d",
    "ex_top3_ew_ret_60d",
    "pct_above_ma20",
    "pct_above_ma20_chg5d",
    "pct_above_ma60",
    "n_stocks_amt20_ge2y",
    "ind_amt_share",
    "ind_amt_share_surge_5v60",
    "flash_share_120d",
    "overnight_share",
    "broker_first_cov_share",
    "inst_ind_lead_z_3layer",
    "inst_lead_minus_retail_lag_3layer",
    "early_inst_golden_flag",
    "retail_lag_pct_rank",
    "ind_rep_crowding_p95_flag",
    "ind_rep_crowding_escape_alarm",
]

# 8 Orthogonal W2A Steel Sub-Pillars (aligned to IS 2016-2023 findings, streamed one mmap at a time)
PILLAR_SPECS: dict[str, list[tuple[str, float]]] = {
    "pm_fund": [
        ("d4_sa_hp_flt", 0.25),
        ("d4_pm_w_chg_1q", 0.25),
        ("d4_pm_cnt_chg_1q", 0.15),
        ("d4_sa_bell_x_pe35", 0.15),
        ("d4_sa_bell_x_sweet_r60", 0.10),
        ("d4_sa_add_x_gm_qoq", 0.10),
    ],
    "fwd_order": [
        ("d5_fwd_order_x_margin_inf", 0.25),
        ("d5_fwd_order_x_ocf", 0.15),
        ("d5_pre_implied_ep", 0.25),
        ("d5_pre_freshness_decay", 0.15),
        ("d5_dbl_inflect_score", 0.20),
    ],
    "val_scis": [
        ("d5_cl_vs_ps_scissor", 0.25),
        ("d5_fwd_combo_vs_ps_scissor", 0.20),
        ("d5_gp_yield_ttm", 0.20),
        ("d5_rd_to_rev_ttm", 0.20),
        ("d5_capex_expand_combo", 0.15),
    ],
    "cap_ldr": [
        ("d2_cap_log_fmv", 0.40),
        ("d2_cap_bell_350y", 0.30),
        ("d6_rzye_to_amt20", 0.30),
    ],
    "nf_anti": [
        ("d3_nf_non_crowd_x_dbl_inflect", 0.45),
        ("d3_nf_anti_trap_x_rev_acc", 0.30),
        ("d4_sa_add_x_rev_acc", 0.25),
    ],
    "def_tech": [
        ("d8_def_rotate_back_tech_core", 0.45),
        ("d8_def_tmt_oversold_rebound_x_tmt", 0.40),
        ("d8_us_minus_sw2_60d", 0.15),
    ],
    "sw_br": [
        ("d1_sw2_br20_chg5_rk", 0.40),
        ("d1_sw2_br_ma10_chg5", 0.30),
        ("d1_sw3_br_ma10_chg5", 0.30),
    ],
    "d7_cat": [
        ("d7_ir_qa_cnt_30d", 0.30),
        ("d7_ir_net_auth_x_small_mid", 0.25),
        ("d7_br_first_cov_30d", 0.20),
        ("d7_ir_concept_br_30d", 0.15),
        ("d7_kpl_low_pos_x_top1_ge30", 0.10),
    ],
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


class S2FrontierEnv:
    """Memory-frugal strictly causal S2 Frontier simulation environment."""

    def __init__(
        self,
        cutoff_date: str | None = None,
        load_w1a: bool = True,
        load_pm: bool = True,
        load_pillars: bool = True,
        pillar_cache_dir: Path | None = None,
    ):
        t0 = time.time()
        self.cutoff_date = cutoff_date
        dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
        i_w = int(np.searchsorted(dates_full, WARMUP_START, side="left"))
        if cutoff_date is not None:
            t_end = int(np.searchsorted(dates_full, cutoff_date, side="right"))
            append_27 = False
        else:
            t_end = len(dates_full)
            append_27 = True

        dates_w = dates_full[i_w:t_end]
        codes = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
        tickers = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
        bt = np.load(W2B_RAW / "board_type.npy")
        N = len(codes)

        ext_rows = {}
        extra_dates: list[str] = []
        if append_27:
            last_d = str(dates_w[-1])
            ext_p = FRONTIER_DIR / f"_ext_after_{last_d}.parquet"
            if not ext_p.exists():
                import subprocess
                FRONTIER_DIR.mkdir(parents=True, exist_ok=True)
                cmd_py = (
                    "import pyarrow.parquet as pq, pandas as pd; "
                    f"tbl=pq.read_table('{PRICE_DIR / 'a_daily.parquet'}', columns=['date','ticker','open','close','volume','amount','qfq_factor'], filters=[('date','>',pd.Timestamp('{last_d}'))]); "
                    f"pq.write_table(tbl, '{ext_p}')"
                )
                subprocess.run([sys.executable, "-c", cmd_py], check=True)
            ad_ext = pd.read_parquet(ext_p)
            if not ad_ext.empty:
                ad_ext["d"] = pd.to_datetime(ad_ext["date"]).dt.strftime("%Y-%m-%d")
                ad_ext = ad_ext[ad_ext["d"] > last_d]
            if not ad_ext.empty:
                extra_dates = sorted(ad_ext["d"].unique())
                tk2j = {str(t): j for j, t in enumerate(tickers)}
                T_base_w = len(dates_w)
                for d_idx, d_new in enumerate(extra_dates):
                    sub = ad_ext[ad_ext["d"] == d_new]
                    ext_rows[T_base_w + d_idx] = {
                        tk2j[str(r.ticker)]: r
                        for r in sub.itertuples()
                        if str(r.ticker) in tk2j and r.volume > 0 and r.qfq_factor > 0 and r.close > 0
                    }
            del ad_ext

        dates_all = np.concatenate([dates_w, extra_dates]) if extra_dates else dates_w
        T_w_base = len(dates_w)
        T_w = len(dates_all)
        i16_w = int(np.searchsorted(dates_all, EVAL_START, side="left"))
        dates_ev = dates_all[i16_w:]
        T_ev = len(dates_ev)
        eff_cut = cutoff_date or str(dates_ev[-1])

        u_file = P4_CACHE / ("pit_unprofitable_star_20241231.npy" if cutoff_date == "2024-12-31" else "pit_unprofitable_star.npy")
        u_mm = np.load(u_file, mmap_mode="r")
        i15_full = int(np.searchsorted(dates_full, "2015-01-05", side="left"))
        i16_full = int(np.searchsorted(dates_full, EVAL_START, side="left"))
        pit_u_ev = np.zeros((T_ev, N), dtype=bool)
        u_rows = min(T_ev, u_mm.shape[0] - (i16_full - i15_full))
        pit_u_ev[:u_rows] = u_mm[(i16_full - i15_full) : (i16_full - i15_full) + u_rows]
        if u_rows < T_ev:
            pit_u_ev[u_rows:] = pit_u_ev[u_rows - 1]
        del u_mm

        ao = np.full((T_ev, N), np.nan, dtype=np.float32)
        ac_ff = np.full((T_ev, N), np.nan, dtype=np.float32)
        fmv = np.full((T_ev, N), np.nan, dtype=np.float32)
        pe = np.full((T_ev, N), np.nan, dtype=np.float32)
        r5 = np.full((T_ev, N), np.nan, dtype=np.float32)
        r20 = np.full((T_ev, N), np.nan, dtype=np.float32)
        ab10 = np.zeros((T_ev, N), dtype=bool)
        ab20 = np.zeros((T_ev, N), dtype=bool)
        buy_ok = np.zeros((T_ev, N), dtype=bool)
        sell_ok = np.zeros((T_ev, N), dtype=bool)
        sig_liq = np.zeros((T_ev, N), dtype=bool)
        last_idx = np.full(N, -1, dtype=np.int32)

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

        chunk = 250
        for c0 in range(0, N, chunk):
            c1 = min(N, c0 + chunk)
            W = c1 - c0
            ht_c = np.zeros((T_w, W), dtype=bool)
            ac_c = np.full((T_w, W), np.nan, dtype=np.float32)
            ao_c = np.full((T_w, W), np.nan, dtype=np.float32)
            cl_c = np.full((T_w, W), np.nan, dtype=np.float32)
            op_c = np.full((T_w, W), np.nan, dtype=np.float32)
            qf_c = np.ones((T_w, W), dtype=np.float32)
            amt_c = np.zeros((T_w, W), dtype=np.float32)
            fmv_c = np.full((T_w, W), np.nan, dtype=np.float32)
            pe_c = np.full((T_w, W), np.nan, dtype=np.float32)
            st_c = np.zeros((T_w, W), dtype=bool)
            dl_c = np.zeros((T_w, W), dtype=np.float32)

            ht_c[:T_w_base] = mm_ht[i_w:t_end, c0:c1]
            ac_c[:T_w_base] = mm_ac[i_w:t_end, c0:c1]
            ao_c[:T_w_base] = mm_ao[i_w:t_end, c0:c1]
            cl_c[:T_w_base] = mm_cl[i_w:t_end, c0:c1]
            op_c[:T_w_base] = mm_op[i_w:t_end, c0:c1]
            qf_c[:T_w_base] = mm_qf[i_w:t_end, c0:c1]
            amt_c[:T_w_base] = mm_amt[i_w:t_end, c0:c1]
            fmv_c[:T_w_base] = mm_fmv[i_w:t_end, c0:c1]
            pe_c[:T_w_base] = mm_pe[i_w:t_end, c0:c1]
            st_c[:T_w_base] = mm_st[i_w:t_end, c0:c1]
            dl_c[:T_w_base] = mm_dl[i_w:t_end, c0:c1]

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
                            rat = float(r.close) / float(cl_c[t_ex - 1, jw])
                            if np.isfinite(fmv_c[t_ex - 1, jw]):
                                fmv_c[t_ex, jw] = fmv_c[t_ex - 1, jw] * rat
                            if np.isfinite(pe_c[t_ex - 1, jw]):
                                pe_c[t_ex, jw] = pe_c[t_ex - 1, jw] * rat
                        dl_c[t_ex, jw] = dl_c[t_ex - 1, jw] + 1.0

            ac_ff_c = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(np.float32)
            amt_yi = np.where(ht_c & (amt_c > 0), amt_c / 1e8, np.nan).astype(np.float32)
            a20_c = pd.DataFrame(amt_yi).rolling(20, min_periods=10).mean().to_numpy(np.float32)

            df_ac = pd.DataFrame(ac_ff_c)
            m10 = df_ac.rolling(10, min_periods=8).mean().to_numpy(np.float32)
            m20 = df_ac.rolling(20, min_periods=15).mean().to_numpy(np.float32)

            prev_ac = np.vstack([np.full((1, W), np.nan, dtype=np.float32), ac_ff_c[:-1]])
            lim = np.full((T_w, W), 0.10, dtype=np.float32)
            lim[:, is_kcb[c0:c1]] = 0.20
            if i20_cyb < T_w:
                lim[i20_cyb:, is_cyb[c0:c1]] = 0.20
            lim[:, bt[c0:c1] == 2] = 0.30
            lim[:ist_cut] = np.where((bt[None, c0:c1] == 0) & st_c[:ist_cut], 0.05, lim[:ist_cut])
            if ist_cut < T_w:
                lim[ist_cut:] = np.where(st_c[ist_cut:], 0.05, lim[ist_cut:])
            zt_px = np.round(prev_ac * qf_c * (1.0 + lim), 2)
            dt_px = np.round(prev_ac * qf_c * (1.0 - lim), 2)

            b_ok = ht_c & (op_c > 0) & np.isfinite(ao_c) & ((~np.isfinite(zt_px)) | (op_c < zt_px - 0.01))
            s_ok = ht_c & (op_c > 0) & np.isfinite(ao_c) & ((~np.isfinite(dt_px)) | (op_c > dt_px + 0.01))

            bse_ok = np.ones((T_w, W), dtype=bool)
            bse_ok[:ibse, bt[c0:c1] == 2] = False
            trad_c = ht_c & (~st_c) & (dl_c >= 60) & bse_ok & (cl_c >= 1.5)

            ao[:, c0:c1] = ao_c[i16_w:]
            ac_ff[:, c0:c1] = ac_ff_c[i16_w:]
            fmv[:, c0:c1] = fmv_c[i16_w:]
            pe[:, c0:c1] = pe_c[i16_w:]
            with np.errstate(divide="ignore", invalid="ignore"):
                for k, out_r in ((5, r5), (20, r20)):
                    pk = ac_ff_c[i16_w - k : T_w - k]
                    out_r[:, c0:c1] = np.where((pk > 0) & np.isfinite(ac_ff_c[i16_w:]), ac_ff_c[i16_w:] / pk - 1.0, np.nan).astype(np.float32)

            ht_ev = ht_c[i16_w:]
            ab10[:, c0:c1] = ht_ev & np.isfinite(m10[i16_w:]) & (ac_ff_c[i16_w:] > m10[i16_w:])
            ab20[:, c0:c1] = ht_ev & np.isfinite(m20[i16_w:]) & (ac_ff_c[i16_w:] > m20[i16_w:])
            buy_ok[:, c0:c1] = b_ok[i16_w:]
            sell_ok[:, c0:c1] = s_ok[i16_w:]
            sig_liq[:, c0:c1] = (
                trad_c[i16_w:]
                & (~pit_u_ev[:, c0:c1])
                & np.isfinite(a20_c[i16_w:]) & (a20_c[i16_w:] >= 2.05)
                & np.isfinite(fmv_c[i16_w:]) & (fmv_c[i16_w:] >= 25.0)
            )
            for jw in range(W):
                nz = np.flatnonzero(ht_ev[:, jw])
                if len(nz):
                    last_idx[c0 + jw] = int(nz[-1])

            del ht_c, ac_c, ao_c, cl_c, op_c, qf_c, amt_c, fmv_c, pe_c, st_c, dl_c
            del ac_ff_c, amt_yi, a20_c, df_ac, m10, m20, prev_ac, lim, zt_px, dt_px, b_ok, s_ok, bse_ok, trad_c, ht_ev
            gc.collect()

        del mm_ht, mm_ac, mm_ao, mm_cl, mm_op, mm_qf, mm_amt, mm_fmv, mm_pe, mm_st, mm_dl, pit_u_ev
        gc.collect()

        # PIT SW1 / SW2 / SW3 assignment
        with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
            sv = json.load(f)
        m1 = {k: i for i, k in enumerate(sv["sw1"])}
        m2 = {k: i for i, k in enumerate(sv["sw2"])}
        m3 = {k: i for i, k in enumerate(sv["sw3"])}
        sw1 = np.full((T_ev, N), sv["unk1"], dtype=np.int16)
        sw2 = np.full((T_ev, N), sv["unk2"], dtype=np.int16)
        sw3 = np.full((T_ev, N), sv["unk3"], dtype=np.int16)

        sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
        sw = sw[sw["start_date"].astype(str).str.slice(0, 10) <= eff_cut].copy()
        sw["c6"] = sw["code"].astype(str).str.zfill(6)
        sw["ic"] = sw["industry_code"].astype(str).str.strip()
        s1_l, s2_l, s3_l, ic_l = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["sw3"].tolist(), sw["ic"].tolist()
        for i in range(len(sw)):
            if pd.isna(s1_l[i]) or not s1_l[i]:
                a, b = SW2014_P4.get(ic_l[i][:4], (SW_P2.get(ic_l[i][:2], "未知"), SW_P2.get(ic_l[i][:2], "未知")))
                s1_l[i], s2_l[i], s3_l[i] = a, b, b
        sw["sw1"], sw["sw2"], sw["sw3"] = s1_l, s2_l, s3_l
        sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)
        c6_j = {str(c): j for j, c in enumerate(codes)}
        for c6, grp in sw.groupby("c6", sort=False):
            j = c6_j.get(c6)
            if j is None:
                continue
            for r in grp.itertuples(index=False):
                pos = int(np.searchsorted(dates_ev, str(r.start_date)[:10], side="left"))
                if pos < T_ev:
                    sw1[pos:, j] = m1.get(r.sw1, sv["unk1"])
                    sw2[pos:, j] = m2.get(r.sw2, sv["unk2"])
                    sw3[pos:, j] = m3.get(r.sw3, sv["unk3"])
        del sw
        gc.collect()

        reg_df = pd.read_parquet(W1B_REG_PARQ)
        reg_df = reg_df[reg_df["date"] <= eff_cut].sort_values("date").reset_index(drop=True)
        assert list(reg_df["date"]) == list(dates_ev), f"Regime date mismatch: {len(reg_df)} vs {T_ev}"

        # Streaming load W1A SW2 & SW3 DNA to keep RSS minimal
        self.w1a_sw2: dict[str, np.ndarray] = {}
        self.w1a_sw3: dict[str, np.ndarray] = {}
        if load_w1a:
            d_ev_map = {str(d): i for i, d in enumerate(dates_ev)}
            req_cols = ["trade_date", "layer", "ind_name"] + W1A_COLS
            for tgt_dict, k_len in [(self.w1a_sw2, len(sv["sw2"])), (self.w1a_sw3, len(sv["sw3"]))]:
                for c in W1A_COLS:
                    tgt_dict[c] = np.full((T_ev, k_len), np.nan, dtype=np.float32)
            pf_w1a = pq.ParquetFile(W1A_PARQ)
            for batch in pf_w1a.iter_batches(batch_size=120_000, columns=req_cols):
                bdf = batch.to_pandas()
                bdf = bdf[bdf["trade_date"].astype(str) <= eff_cut]
                if bdf.empty:
                    del bdf
                    continue
                for layer_nm, tgt_dict, name_map in [
                    ("SW2", self.w1a_sw2, m2),
                    ("SW3", self.w1a_sw3, m3),
                ]:
                    sub = bdf[bdf["layer"] == layer_nm]
                    if sub.empty:
                        continue
                    ti = sub["trade_date"].astype(str).map(d_ev_map).fillna(-1).to_numpy(np.int32)
                    ki = sub["ind_name"].astype(str).map(name_map).fillna(-1).to_numpy(np.int32)
                    ok = (ti >= 0) & (ki >= 0)
                    if ok.any():
                        ti_ok, ki_ok = ti[ok], ki[ok]
                        for c in W1A_COLS:
                            tgt_dict[c][ti_ok, ki_ok] = pd.to_numeric(sub[c], errors="coerce").to_numpy(np.float32)[ok]
                del bdf
            del pf_w1a
            pa.default_memory_pool().release_unused()
            gc.collect()

        # Top-50 PM quarterly consensus (STRICTLY prev_year_top50_pit, pit_avail_date <= eff_cut)
        self.pm_new_entry = np.zeros((T_ev, N), dtype=np.int16)
        self.pm_heavy_add = np.zeros((T_ev, N), dtype=np.int16)
        if load_pm:
            pm = pd.read_parquet(
                PM_PARQ,
                columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_new_entry", "n_top_pm_heavy_add"],
            )
            pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
            pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
            pm = pm[pm["avail"] <= eff_cut].copy()
            pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
            pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter"]).reset_index(drop=True)
            av_list = sorted(pm["avail"].unique())
            av_eis = [int(np.searchsorted(dates_ev, av, side="left")) for av in av_list]
            pm_by_av = {av: g for av, g in pm.groupby("avail", sort=False)}
            for idx_a, (av, s_i) in enumerate(zip(av_list, av_eis)):
                if s_i >= T_ev:
                    continue
                e_i = min(av_eis[idx_a + 1] if (idx_a + 1 < len(av_eis)) else T_ev, T_ev)
                if e_i <= s_i:
                    continue
                g = pm_by_av[av]
                js = g["j"].to_numpy(np.int32)
                self.pm_new_entry[s_i:e_i, js] = g["n_top_pm_new_entry"].fillna(0).to_numpy(np.int16)[None, :]
                self.pm_heavy_add[s_i:e_i, js] = g["n_top_pm_heavy_add"].fillna(0).to_numpy(np.int16)[None, :]
            del pm, pm_by_av
            pa.default_memory_pool().release_unused()
            gc.collect()

        # Load 8 orthogonal float16 sub-pillars via mmap_mode='r' (built & 2024-12-31 trunc-verified)
        self.pillars: dict[str, np.ndarray] = {}
        if load_pillars:
            p_dir = pillar_cache_dir or (FRONTIER_DIR / "_cache_pillars")
            if (p_dir / "_meta.json").exists():
                for p_name in PILLAR_SPECS:
                    fp = p_dir / f"{p_name}.npy"
                    if fp.exists():
                        self.pillars[p_name] = np.load(fp, mmap_mode="r")
            else:
                t_max_w2a = min(T_ev, 2647)
                for p_name, items in PILLAR_SPECS.items():
                    acc = np.zeros((T_ev, N), dtype=np.float32)
                    w_sum = 0.0
                    for fn, wt in items:
                        fp = W2A_CACHE / f"{fn}.npy"
                        if not fp.exists():
                            continue
                        mm = np.load(fp, mmap_mode="r")
                        for t in range(t_max_w2a):
                            m = sig_liq[t]
                            if not m.any():
                                continue
                            row = np.asarray(mm[t, m], dtype=np.float32)
                            fin = np.isfinite(row)
                            k_fin = int(fin.sum())
                            if k_fin < 20:
                                continue
                            xv = row[fin].astype(np.float64)
                            if xv.std() <= 1e-9:
                                continue
                            rk = rankdata(xv, method="average") / float(k_fin) - 0.5
                            cols_fin = np.flatnonzero(m)[fin]
                            acc[t, cols_fin] += np.float32(wt * rk)
                        w_sum += wt
                        del mm
                        gc.collect()
                    if w_sum > 0:
                        acc /= np.float32(w_sum)
                    self.pillars[p_name] = acc.astype(np.float16)
                    del acc
                    gc.collect()

        # Memory-map W6 Sniper cache (2647, 5828) - only accessed per active held stock!
        self.w6_files = [
            "turn", "amt_ratio_20d", "upper_shadow_pct",
            "ret_10d", "ret_30d", "ret_60d",
            "pm_n_hold", "pm_weight_chg_pp",
            "gm_q_qoq", "contract_liab_qoq_pit",
            "open_board_count", "late_seal_1400",
            "xq_cnt_5d", "gb_cnt_5d", "gb_euph_ratio_5d", "gb_surge_1v60",
        ]
        self.w6: dict[str, np.ndarray] = {
            fn: np.load(W6_CACHE / f"{fn}.npy", mmap_mode="r")
            for fn in self.w6_files if (W6_CACHE / f"{fn}.npy").exists()
        }

        self.dates = dates_ev
        self.T = T_ev
        self.N = N
        self.codes = codes
        self.tickers = tickers
        self.bt = bt
        self.is_kcb = is_kcb
        self.is_cyb = is_cyb
        self.i20_ev = int(np.searchsorted(dates_ev, "2020-08-24"))
        self.i21_ev = int(np.searchsorted(dates_ev, "2021-01-04"))

        self.ao = ao
        self.ac_ff = ac_ff
        self.fmv = fmv
        self.pe = pe
        self.r5 = r5
        self.r20 = r20
        self.ab10 = ab10
        self.ab20 = ab20
        self.buy_ok = buy_ok
        self.sell_ok = sell_ok
        self.sig_liq = sig_liq
        self.last_idx = last_idx

        self.sw1 = sw1
        self.sw2 = sw2
        self.sw3 = sw3
        self.sv = sv
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3

        self.reg_df = reg_df
        self.states = reg_df["s2_state_t1"].to_numpy(dtype=object)
        self.s3_sub = reg_df["s3_def_target_t1"].to_numpy(dtype=object)
        self.tmt_ov_gate = reg_df["tmt_oversold_rebound_gate_t1"].to_numpy(dtype=np.int8)
        self.tmt_ret20_t1 = reg_df["tmt_ret20_t1"].fillna(0.0).to_numpy(np.float64)
        self.csi300_ab60_t1 = reg_df["csi300_ab60_t1"].fillna(0.0).to_numpy(np.float64)
        self.csi300_r20_t1 = reg_df["csi300_r20_t1"].fillna(0.0).to_numpy(np.float64)
        self.csi300_r60_t1 = reg_df["csi300_r60_t1"].fillna(0.0).to_numpy(np.float64)
        self.all_a_ab20_t1 = reg_df["all_a_ab20_ratio_t1"].fillna(0.5).to_numpy(np.float64)
        self.all_a_ab60_t1 = reg_df["all_a_ab60_ratio_t1"].fillna(0.5).to_numpy(np.float64)
        self.csi300_open = reg_df["csi300_open"].to_numpy(np.float64)
        self.csi300_close = reg_df["csi300_close"].to_numpy(np.float64)

        print(f"[S2FrontierEnv] cutoff={cutoff_date or 'FULL'} T={T_ev} N={N} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
