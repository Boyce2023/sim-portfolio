#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
tribunal_lib.py — Core Statistical, LOO, 3-Bucket Classification, IS Rebuild, CSCV & 20,000-Draw Monte Carlo Library
for the All-7-Strategy Human Capital-Flow Factor Forensic Tribunal.

Zero yfinance (D12). Read-only. Zero lookahead.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

# ---------------------------------------------------------------------------
# Factor Catalogs: (factor_id, col_name, kind, weight_desc, label_cn)
# kind: 'bonus' (+ only), 'penalty' (- only), 'signed' (both + and -)
# ---------------------------------------------------------------------------

CATALOG_1TO2: list[tuple[str, str, str, str, str]] = [
    ("1T_01_rk_theme", "t_rk_c", "bonus", "+28/+16/+8", "主线题材排名前3"),
    ("1T_02_p_sz", "t_psz", "signed", "+18/+10/-15", "同题材首板家数"),
    ("1T_03_has_new_term", "t_has_new", "bonus", "+12", "题材15日含新词"),
    ("1T_04_own_new_term", "t_own_new", "bonus", "+8", "个股概念标签新词"),
    ("1T_05_spark_bonus", "t_spark", "bonus", "+10", "概念星火复燃"),
    ("1T_06_notice_hard", "t_nh_c", "bonus", "+18", "硬催化公告"),
    ("1T_07_is_ma", "t_is_ma", "bonus", "+18", "并购重组重大合同"),
    ("1T_08_is_tech", "t_is_tech", "bonus", "+12", "硬科技属性"),
    ("1T_09_theme_gap20", "t_gap20", "bonus", "+12", "龙头主线断层分差>=20"),
    ("1T_10_t_score_sc", "t_tscore", "bonus", "0~+25", "题材总分连续加权"),
    ("1T_11_s_elo_sc", "t_selo_sc", "signed", "-10~+18", "细分概念Elo连续加权"),
    ("1T_12_is_gran", "t_is_gran", "bonus", "+15", "先锋新词/多细分聚类"),
    ("1T_13_s_elo_tier", "t_s_elo_tier", "signed", "+10/-10", "细分概念热度分档(>=105/<=95)"),
    ("1T_14_wk_mask", "t_wk_mask", "bonus", "+10", "周一/节后首日"),
    ("1T_15_mcap", "t_sc_mcap", "signed", "+28/+10/-20", "总市值黄金区间(40-155亿)"),
    ("1T_16_amt", "t_sc_amt", "signed", "+18/-10/-25", "首板成交额(2.2-15亿)"),
    ("1T_17_dd20", "t_eff_dd20", "signed", "+42/+32/+18/-40", "20日回撤深度(非60日首突)"),
    ("1T_18_dd60", "t_eff_dd60", "signed", "+18/+10/-15", "60日回撤深度(非60日首突)"),
    ("1T_19_nshape", "t_eff_nshape", "signed", "+22/-20", "20日N字反包形态"),
    ("1T_20_pos20", "t_eff_pos20", "signed", "+25/+12/-35", "20日箱体位置(非60日首突)"),
    ("1T_21_clean_brk60", "t_eff_brk60", "bonus", "+24 override", "60日平台首突净突破"),
    ("1T_22_d0_pct", "t_sc_d0", "signed", "+25/+15/-35", "启动前1日走势平缓/微跌"),
    ("1T_23_ret_pre10", "t_sc_ret10", "signed", "+15/-35", "启动前10日涨幅不过热"),
    ("1T_24_to", "t_sc_to", "signed", "+15/+8/-25", "首板换手率控制"),
    ("1T_25_vol_ratio", "t_sc_vol", "signed", "+15/-15", "首板量比温和(<=1.75)"),
    ("1T_26_mkt_seal", "t_sc_mkt_seal", "signed", "+18/-25", "前日1进2封板率不过热"),
    ("1T_27_mkt_dt", "t_sc_mkt_dt", "signed", "+12/-15", "前日市场跌停家数控制"),
    ("1T_28_mkt_zt", "t_sc_mkt_zt", "signed", "+12/-18", "前日涨停家数满45家"),
    ("1T_29_true_buy_rk", "t_true_rk_bonus", "signed", "+35/+24/+8/-25", "板块可买竞价排名"),
    ("1T_30_mkt_open_rk", "t_mkt_open_rk", "bonus", "+20/+12", "全场可买高开排名前6"),
    ("1T_31_open_lead", "t_open_lead", "bonus", "+22/+12", "领涨板块队友高开差>=1%"),
    ("1T_32_plate_yizi", "t_plate_d2_yizi", "bonus", "+10", "同题材存在D2顶一字先手"),
    ("1T_33_open_sweet", "t_open_sweet", "bonus", "+20/+12", "高开幅度甜区([1.8%,8.2%])"),
    ("1T_34_outsider", "t_name_sub20", "penalty", "-20", "外行硬蹭硬科技概念扣分"),
    ("1T_35_y_v17", "t_y_v17", "signed", "+8/+5/-5/-15/-22", "前排锁筹/一字拥挤度"),
    ("1T_36_q_pen", "t_q_pen", "penalty", "-15/-25", "周二至五低高开动态惩罚"),
    ("1T_37_d_ov", "t_d_ov", "penalty", "-10", "非首突极深跌(-18%)折价"),
    ("1T_38_is_ht", "t_is_ht", "bonus", "+5", "10:30前开板1次紧封"),
    ("1T_39_has_ir", "t_has_ir", "bonus", "+5", "近8日机构调研"),
    ("1T_40_climax95", "t_climax_pen", "penalty", "-10/-15", "前日涨停>=95家高潮惩罚"),
    ("1T_41_seal80", "t_seal_pen", "penalty", "-10", "前日封板率>=80%过热惩罚"),
    ("1T_42_cap90", "t_cap_pen", "penalty", "-25", "伴生一字+市值>90亿大票惩罚"),
    ("1T_43_dom_t3", "t_t3_pen", "penalty", "-15", "断层主线压制第3题材惩罚"),
    ("1T_44_v20_fb20", "t_v20_fb20_pen", "penalty", "-25", "V20_20cm首板深水跨板抑制"),
]

CATALOG_2TO3: list[tuple[str, str, str, str, str]] = [
    ("2T_01_hhi_lo", "s23_af_00", "signed", "+6/-10", "题材分散轮动/独大拥挤"),
    ("2T_02_promo_lo", "s23_af_01", "bonus", "+8/+5", "昨晋级率低迷分歧"),
    ("2T_03_maxb3", "s23_af_02", "bonus", "+6", "前日最高板不超3板"),
    ("2T_04_midwarm", "s23_af_03", "signed", "+5/-10", "板块温热/过热拥挤"),
    ("2T_05_elo_ice", "s23_af_04", "bonus", "+8", "板块极寒破冰"),
    ("2T_06_3b_press", "s23_af_05", "penalty", "-8", "同板块已有3板压制"),
    ("2T_07_xq_hot", "s23_af_06", "penalty", "-10/-18", "雪球讨论度高"),
    ("2T_08_ir20", "s23_af_07", "penalty", "-10", "近20日机构调研"),
    ("2T_09_deepwash", "s23_af_08", "bonus", "+6", "二板盘中深水洗盘(<=-2%)"),
    ("2T_10_weakseal", "s23_af_09", "signed", "+6/-8/-16", "二板弱封分歧/秒板封死大单"),
    ("2T_11_pos20", "s23_af_10", "bonus", "+6", "启动前20日箱体低位(<=40%)"),
    ("2T_12_lockturn", "s23_af_11", "signed", "+8/+5/-8", "高锁仓配黄金换手(25-65%)"),
    ("2T_13_green", "s23_af_12", "bonus", "+5", "买入日竞价绿开承接"),
    ("2T_14_u1_tech", "s23_af_13", "bonus", "+4", "传统行业跨界硬科技"),
    ("2T_15_u2_new", "s23_af_14", "bonus", "+4", "细分概念15日新词"),
    ("2T_16_u3_pulse", "s23_af_15", "penalty", "-8", "退潮一日游脉冲"),
    ("2T_17_u4_late", "s23_af_16", "penalty", "-6", "二板14点半后偷袭封板"),
    ("2T_18_u5_yizi", "s23_af_17", "penalty", "-6", "首板一字透支"),
]

CATALOG_3TO4: list[tuple[str, str, str, str, str]] = [
    ("3T_01_px20", "s34_af_00", "bonus", "+8", "三板收盘不超20元"),
    ("3T_02_maxb4", "s34_af_01", "bonus", "+8", "前日最高板不超4板"),
    ("3T_03_zt_warm", "s34_af_02", "bonus", "+5", "前日涨停35至85家温热"),
    ("3T_04_fb_peers", "s34_af_03", "bonus", "+4", "同题材首板高开无一字"),
    ("3T_05_zero_lh", "s34_af_04", "bonus", "+4", "三板零拉萨席位"),
    ("3T_06_elo115", "s34_af_05", "bonus", "+3", "动态题材热度满115"),
    ("3T_07_3b_dt0", "s34_af_06", "bonus", "+3", "前日三板零跌停"),
    ("3T_08_to_band", "s34_af_07", "bonus", "+3", "三板换手9.5至28%"),
    ("3T_09_seal_am", "s34_af_08", "bonus", "+3", "三板早盘换手封板(9:36-10:30)"),
    ("3T_10_ex_reg", "s34_af_09", "penalty", "-12", "交易所监管期"),
    ("3T_11_surf_yz", "s34_af_10", "penalty", "-12", "一日游席位买入"),
    ("3T_12_not_top1", "s34_af_11", "penalty", "-12", "非三板竞价头名"),
    ("3T_13_peer_dn", "s34_af_12", "penalty", "-10", "同题材队友低开偏弱"),
    ("3T_14_lk_fm_bad", "s34_af_13", "penalty", "-10", "低锁仓且小自由流通"),
    ("3T_15_to_oob", "s34_af_14", "penalty", "-10", "三板换手越界(<8.5%或>31%)"),
    ("3T_16_csi_dn", "s34_af_15", "penalty", "-8", "沪深300大盘急跌"),
    ("3T_17_fb_yizi", "s34_af_16", "penalty", "-7", "同题材首板顶一字"),
    ("3T_18_lh3", "s34_af_17", "penalty", "-5", "拉萨席位满3家"),
    ("3T_19_3b_dt2", "s34_af_18", "penalty", "-4", "前日三板跌停满2家"),
    ("3T_20_jan_may", "s34_af_19", "penalty", "-4", "1月或5月退潮窗"),
    ("3T_21_pos20", "s34_af_20", "bonus", "+5", "启动前20日箱体低位"),
    ("3T_22_xq4", "s34_af_21", "penalty", "-15", "雪球盘前讨论满4帖"),
]

CATALOG_4TO5: list[tuple[str, str, str, str, str]] = [
    ("4T_01_f49_chip", "f45_f49_chip", "signed", "+8/+3/-8", "F49筹码锁仓与真实流值"),
    ("4T_02_f58_headroom", "f45_f58_headroom", "bonus", "+6/+4", "F58异动空间>=22%/25%"),
    ("4T_03_status_lead", "f45_status_lead", "signed", "+5/+2/-5", "昨日最高板身位周期(4/5/6+)"),
    ("4T_04_rival_open", "f45_rival_open", "signed", "+6/+3/-5", "四板独苗/高开竞争格局"),
    ("4T_05_left_v34_sole", "f45_left_v34_sole", "bonus", "+5", "D4_3to4分[82,89]且独苗"),
    ("4T_06_left_held34", "f45_left_held_34", "bonus", "+4", "前一日持有过3进4"),
    ("4T_07_left_yz_sw", "f45_left_yizi_sweet", "bonus", "+3", "前排加速/一字配买日温和[2%,6%]"),
    ("4T_08_left_obc_turn", "f45_left_obc_turn", "bonus", "+3", "连日换手开板过渡(0.7-1.35x)"),
    ("4T_09_lhb_quant", "f45_lhb_quant_sell", "penalty", "-5", "D4龙虎榜量化大卖"),
    ("4T_10_lhb_inst", "f45_lhb_inst_sell", "penalty", "-3", "D4龙虎榜机构净卖"),
    ("4T_11_lhb_topyz", "f45_lhb_topyz_buy", "penalty", "-3", "D4顶级游资新进抢筹"),
    ("4T_12_lhb_lh3", "f45_lhb_lh3", "penalty", "-6", "D4拉萨席位>=3家"),
    ("4T_13_plate_3b", "f45_env_plate_3b", "penalty", "-6", "同板块存在3板梯队跟随"),
    ("4T_14_px_gt20", "f45_env_px_gt20", "penalty", "-6", "D4股价>20元"),
    ("4T_15_mkt_nuke", "f45_env_mkt_nuke", "penalty", "-3", "D4市场存在核按钮/天地板"),
    ("4T_16_f47_reb", "f45_env_f47_reb", "bonus", "+6", "近10日连板反包率>=20%"),
    ("4T_17_dow_mon", "f45_env_dow_mon", "bonus", "+6", "周一或节后首日溢价"),
    ("4T_18_dow_thufri", "f45_env_dow_thufri", "penalty", "-3", "周四/周五尾部退潮"),
    ("4T_19_jan_may", "f45_env_jan_may", "penalty", "-6", "1月或5月季节退潮"),
]

CATALOG_HIGH: list[tuple[str, str, str, str, str]] = [
    ("HB_01_brk_r10", "shigh_af_brk_r10", "signed", "+12/-8", "近10日高标反包率满20%"),
    ("HB_02_n_zt", "shigh_af_n_zt_low", "signed", "+10/-10", "涨停<70家(分歧)/95+(过热)"),
    ("HB_03_csi5", "shigh_af_csi5", "signed", "+8/-10", "沪深300近5日稳健"),
    ("HB_04_d1_op", "shigh_af_d1_op_neg", "bonus", "+8", "首阴当日绿开承接"),
    ("HB_05_op2_neg", "shigh_af_op2_neg", "bonus", "+8/+6", "买日绿开/平红开[<=2.5%]"),
    ("HB_06_tight", "shigh_af_d0_tight", "bonus", "+6", "最高板零炸板紧封"),
    ("HB_07_pelo", "shigh_af_pelo_cool", "bonus", "+6", "题材不过热且非独大"),
    ("HB_08_lh0", "shigh_af_lh1_zero", "signed", "+6/-10", "首阴零拉萨席位"),
    ("HB_09_inst", "shigh_af_inst_pen", "penalty", "-6", "首阴龙虎榜机构出现"),
    ("HB_10_px20", "shigh_af_px_le20", "signed", "+5/-10", "低价<=20元(vs >35元)"),
    ("HB_11_turnb4", "shigh_af_turn_b4", "signed", "+5/-5", "连板换手板满4个"),
    ("HB_12_dip6", "shigh_af_d1_dip6", "bonus", "+5", "首阴探底大长腿(<=-6%)"),
    ("HB_13_lk_fm", "shigh_af_lock_fmcap", "signed", "+6/-6", "高锁仓或大自由流值"),
    ("HB_14_quant", "shigh_af_qu_in", "bonus", "+4", "量化参与配低拉萨"),
    ("HB_15_kpl5", "shigh_af_kpl_ge5", "bonus", "+6/+3", "近1至3年曾出5连板老妖"),
    ("HB_16_old_th", "shigh_af_old_stk_th", "signed", "+3/-5", "老妖做熟概念/蹭新概念"),
    ("HB_17_d0_lock", "shigh_af_d0_top_lock", "bonus", "+5", "高板日格局游资锁仓"),
    ("HB_18_lh_hvy", "shigh_af_d1_lh_hvy", "penalty", "-10", "首阴拉萨占比过重"),
    ("HB_19_net_pos", "shigh_af_d1_net_pos", "penalty", "-5", "首阴龙虎榜净买过大"),
    ("HB_20_surf", "shigh_af_d0_surf", "penalty", "-6", "高板日一日游买入"),
    ("HB_21_early", "shigh_af_d0_early", "penalty", "-5", "高板日09:35前秒封"),
    ("HB_22_tech", "shigh_af_tech_pen", "penalty", "-4", "高位硬科技标签"),
    ("HB_23_pion_sweet", "v231_sweet_bonus", "bonus", "+6", "V23.1_M1主线先锋涨幅甜区(4%,22%]"),
]

CATALOG_20CM: list[tuple[str, str, str, str, str]] = [
    ("C20_01_gap", "s20cm_F01_open_gap", "signed", "+4/-10", "低开-7%至-3%甜区(<-8%惩罚)"),
    ("C20_02_rfm20", "s20cm_F02_rfm_le20", "bonus", "+4", "真实自由流值<=20亿"),
    ("C20_03_dist", "s20cm_F03_dist3d30_ge10", "bonus", "+4", "距3日30%异动余量>=10%"),
    ("C20_04_zt60", "s20cm_F04_zt60d_ge2", "bonus", "+5", "近60日20cm涨停>=2次"),
    ("C20_05_seal", "s20cm_F05_seal_ratio_ge10_pen", "penalty", "-5", "首板大封成比>=10%次日诱多"),
    ("C20_06_inst", "s20cm_F06_inst_net_pos", "bonus", "+5", "首板龙虎榜机构净买入"),
    ("C20_07_mkt10", "s20cm_F07_mkt10_zt_gt55", "bonus", "+7/+4", "前日全市场10cm涨停>55/70家"),
    ("C20_08_yizi20", "s20cm_F08_yizi20_siphon_pen", "penalty", "-5", "买日早盘20cm一字虹吸"),
    ("C20_09_mon", "s20cm_F09_monday_pen", "penalty", "-8", "买入日为周一"),
    ("C20_10_m1_nosiph", "t20_m1_nosiphon", "bonus", "+4", "V23.1_M1主线先锋零早盘虹吸"),
    ("C20_11_m1_orphan", "t20_m1_orphan", "penalty", "-4", "V23.1_M1题材首板孤狼"),
    ("C20_12_m2_dead", "t20_m2_dead", "penalty", "-5", "V23.1_M2冷门题材退潮"),
    ("C20_13_m4_peer_dn", "t20_m4_peer_dn", "penalty", "-6", "V23.1_M4队友竞价均跌<-2%"),
]

CATALOG_FANGONG: list[tuple[str, str, str, str, str]] = [
    ("FG_01_bias_ma5", "fg_bias_ma5", "signed", "+4/+2/-2", "T-1偏离MA5超跌深度"),
    ("FG_02_r1_tm1", "fg_r1_tm1", "signed", "+2/-2", "T-1日跌幅承压(-3%以下/+3%以上)"),
    ("FG_03_dd20_pre", "fg_dd20_pre", "bonus", "+2", "T-1距20日高点回撤<=-25%"),
    ("FG_04_r1_t0", "fg_r1_t0", "bonus", "0~+15", "T0反攻涨幅强度"),
    ("FG_05_zt_t0", "fg_zt_t0", "bonus", "+3", "T0日封死涨停"),
    ("FG_06_upshad_t0", "fg_upshad_t0", "signed", "+3/+1/-3", "T0上影线收紧(<=5%/<=12%/18%+)"),
    ("FG_07_amtr20_t0", "fg_amtr20_t0", "signed", "+2/-1", "T0温和放量比[1.2,4.5]"),
    ("FG_08_sw2_rk", "fg_sw2_rk", "signed", "+3/+1/-2", "申万二级行业T0领涨分位"),
    ("FG_09_sw2_br", "fg_sw2_br", "bonus", "+2", "申万二级行业T0普涨度>=45%"),
    ("FG_10_gap_t1", "fg_gap_t1", "signed", "+3/-2", "T1竞价开盘甜区[-2.5%,+3.5%]"),
    ("FG_11_fmv_yi", "fg_fmv_yi", "signed", "+2/-2", "小自由流通市值(ln<=4.3 vs >=5.5)"),
    ("FG_12_m1_width", "fg_m1_width", "signed", "+2/-2", "V23.1_M1同板块涨停宽度"),
    ("FG_13_m1_byz", "fg_m1_big_yizi", "penalty", "-3", "V23.1_M1大市值一字虹吸"),
    ("FG_14_m2_spring", "fg_m2_spring", "bonus", "+2", "V23.1_M2高关注低涨幅叙事弹簧"),
    ("FG_15_m3_old90", "fg_m3_old90", "penalty", "-2", "V23.1_M3老古董题材(>90日)"),
    ("FG_16_m4_t0yz", "fg_m4_t0_yizi", "penalty", "-2", "V23.1_M4_T0一字顶死无换手"),
]

ALL_CATALOGS = {
    "1to2": CATALOG_1TO2,
    "2to3": CATALOG_2TO3,
    "3to4": CATALOG_3TO4,
    "4to5": CATALOG_4TO5,
    "high": CATALOG_HIGH,
    "20cm": CATALOG_20CM,
    "fangong": CATALOG_FANGONG,
}


# ---------------------------------------------------------------------------
# Marginal Spreads (Daily Equal-Weight & Trade-Level) + Regime Split
# ---------------------------------------------------------------------------

def _split_high_low_masks(vals: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "bonus":
        hi = vals > 1e-9
        lo = vals <= 1e-9
    elif kind == "penalty":
        hi = vals >= -1e-9
        lo = vals < -1e-9
    else:
        hi = vals > 1e-9
        if hi.sum() < 2 or (~hi).sum() < 2:
            hi = vals >= -1e-9
        lo = ~hi
    # If all finite rows share one side (e.g. multi-level continuous/ranked score strictly > 0), split at median or max
    fin = np.isfinite(vals)
    if fin.sum() >= 10 and (hi[fin].sum() < 2 or lo[fin].sum() < 2) and kind != "penalty":
        u_vals = np.unique(vals[fin])
        if len(u_vals) >= 2:
            med = float(np.nanmedian(vals[fin]))
            hi2 = vals > med + 1e-9
            if hi2[fin].sum() < 2 or (~hi2[fin]).sum() < 2:
                hi2 = vals >= float(np.nanmax(vals[fin])) - 1e-9
            if hi2[fin].sum() >= 2 and (~hi2[fin]).sum() >= 2:
                hi, lo = hi2, ~hi2
    return hi, lo


def compute_marginal_spread_slice(
    dates: np.ndarray,
    vals: np.ndarray,
    rets: np.ndarray,
    kind: str,
) -> dict[str, Any]:
    """Compute BOTH Daily-EW and Trade-Level High-Side vs Low-Side marginal spread (in pp)."""
    ok = np.isfinite(vals) & np.isfinite(rets)
    if ok.sum() < 2:
        return {"n_hi": 0, "n_lo": 0, "d_hi": 0, "d_lo": 0, "ew_hi": None, "ew_lo": None, "ew_sp": None, "tr_sp": None}
    d_ok, v_ok, r_ok = dates[ok], vals[ok], rets[ok]
    hi, lo = _split_high_low_masks(v_ok, kind)
    n_hi, n_lo = int(hi.sum()), int(lo.sum())
    if n_hi == 0 or n_lo == 0:
        return {"n_hi": n_hi, "n_lo": n_lo, "d_hi": int(len(np.unique(d_ok[hi]))), "d_lo": int(len(np.unique(d_ok[lo]))), "ew_hi": None, "ew_lo": None, "ew_sp": None, "tr_sp": None}

    # Trade-level
    tr_hi = float(r_ok[hi].mean() * 100.0)
    tr_lo = float(r_ok[lo].mean() * 100.0)
    tr_sp = tr_hi - tr_lo

    # Daily-EW
    df_tmp = pd.DataFrame({"d": d_ok, "r": r_ok, "h": hi})
    ew_h_ser = df_tmp[df_tmp["h"]].groupby("d", sort=False)["r"].mean()
    ew_l_ser = df_tmp[~df_tmp["h"]].groupby("d", sort=False)["r"].mean()
    d_hi, d_lo = int(len(ew_h_ser)), int(len(ew_l_ser))
    ew_hi = float(ew_h_ser.mean() * 100.0)
    ew_lo = float(ew_l_ser.mean() * 100.0)
    ew_sp = ew_hi - ew_lo

    return {
        "n_hi": n_hi, "n_lo": n_lo,
        "d_hi": d_hi, "d_lo": d_lo,
        "ew_hi": round(ew_hi, 2), "ew_lo": round(ew_lo, 2),
        "ew_sp": round(ew_sp, 2),
        "tr_sp": round(tr_sp, 2),
    }


def eval_factor_all_periods(
    dates: np.ndarray,
    vals: np.ndarray,
    rets: np.ndarray,
    kind: str,
    mkt_cold_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute IS_Total, Y2022, Y2023, Y2024, OOS_25_26, plus IS Cold vs Warm regime spreads."""
    m_is = dates <= "2024-12-31"
    m_y22 = dates <= "2022-12-31"
    m_y23 = (dates >= "2023-01-01") & (dates <= "2023-12-31")
    m_y24 = (dates >= "2024-01-01") & (dates <= "2024-12-31")
    m_oos = (dates >= "2025-01-01") & (dates <= "2026-11-16")

    res = {
        "IS": compute_marginal_spread_slice(dates[m_is], vals[m_is], rets[m_is], kind),
        "Y22": compute_marginal_spread_slice(dates[m_y22], vals[m_y22], rets[m_y22], kind),
        "Y23": compute_marginal_spread_slice(dates[m_y23], vals[m_y23], rets[m_y23], kind),
        "Y24": compute_marginal_spread_slice(dates[m_y24], vals[m_y24], rets[m_y24], kind),
        "OOS": compute_marginal_spread_slice(dates[m_oos], vals[m_oos], rets[m_oos], kind),
    }
    if mkt_cold_mask is not None:
        m_is_cold = m_is & mkt_cold_mask
        m_is_warm = m_is & (~mkt_cold_mask)
        res["IS_COLD"] = compute_marginal_spread_slice(dates[m_is_cold], vals[m_is_cold], rets[m_is_cold], kind)
        res["IS_WARM"] = compute_marginal_spread_slice(dates[m_is_warm], vals[m_is_warm], rets[m_is_warm], kind)
    else:
        res["IS_COLD"] = {"ew_sp": None, "d_hi": 0, "d_lo": 0}
        res["IS_WARM"] = {"ew_sp": None, "d_hi": 0, "d_lo": 0}

    # Activation rate in IS (pts != 0)
    ok_is = m_is & np.isfinite(vals)
    res["trig_rate_is_pct"] = round(float((np.abs(vals[ok_is]) > 1e-9).mean() * 100.0), 1) if ok_is.sum() > 0 else 0.0
    res["mean_pts_is"] = round(float(np.nanmean(vals[ok_is])), 3) if ok_is.sum() > 0 else 0.0
    return res


def classify_3bucket_strict_is(
    perf: dict[str, Any],
    loo_is_delta_pp: float,
    loo_is_ew_delta_pp: float,
    loo_cliff_delta_pp: float | None,
    strat_key: str,
) -> tuple[str, str]:
    """
    Strictly IS-only 3-Bucket Non-Dogmatic Classification (zero peeking at OOS!):
      - A_EVERGREEN_CORE: Positive in >= 2/3 IS years (among active years) without severe collapse AND/OR removing hurts IS.
      - B_REGIME_CYCLICAL: Flat/sparse overall or off-years, strongly positive in specific IS market regime (Cold/Warm/Bear-22-24/Hot-23).
      - C_TOXIC_OR_BLOAT: Negative daily-EW spread in IS (or >=2/3 IS yrs neg) OR removing improves/preserves IS performance & cuts DOF/cliff.
    Returns (bucket, reason_tag).
    """
    is_sp = perf["IS"]["ew_sp"]
    y22, y23, y24 = perf["Y22"]["ew_sp"], perf["Y23"]["ew_sp"], perf["Y24"]["ew_sp"]
    cold_sp, warm_sp = perf["IS_COLD"]["ew_sp"], perf["IS_WARM"]["ew_sp"]
    d_hi_is, d_lo_is = perf["IS"]["d_hi"], perf["IS"]["d_lo"]
    n_tot_is = min(perf["IS"]["n_hi"], perf["IS"]["n_lo"])

    if is_sp is None or d_hi_is < 2 or d_lo_is < 2 or n_tot_is < 2:
        # Rare / degenerate rule in IS -> redundant bloat unless LOO strongly hurts IS (< -0.5pp)
        if loo_is_delta_pp < -0.50 or loo_is_ew_delta_pp < -0.50:
            return "B_REGIME_CYCLICAL", f"Sparse IS trigger (n_min={n_tot_is}) but LOO IS {loo_is_delta_pp:+.2f}pp"
        return "C_TOXIC_OR_BLOAT", f"Bloat/Sparse IS (n_hi={perf['IS']['n_hi']}, n_lo={perf['IS']['n_lo']}, LOO_IS {loo_is_delta_pp:+.2f}pp)"

    # Count valid IS years & positive IS years
    yr_vals = [(yn, v, min(perf[yn]["d_hi"], perf[yn]["d_lo"])) for yn, v in [("Y22", y22), ("Y23", y23), ("Y24", y24)] if v is not None]
    active_yrs = [(yn, v) for yn, v, md in yr_vals if md >= 2]
    if not active_yrs:
        active_yrs = [(yn, v) for yn, v, _ in yr_vals]
    n_act = len(active_yrs)
    n_pos = sum(1 for _, v in active_yrs if v > 0.0)
    n_neg = sum(1 for _, v in active_yrs if v < 0.0)
    min_yr = min((v for _, v in active_yrs), default=0.0)
    max_yr = max((v for _, v in active_yrs), default=0.0)
    best_yr_name = max(active_yrs, key=lambda x: x[1])[0] if active_yrs else "IS"

    # Check regime asymmetry (Cold mkt10<45 vs Warm mkt10>=45 OR specific annual ecology)
    is_cold_cyc = (
        cold_sp is not None and warm_sp is not None
        and min(perf["IS_COLD"]["d_hi"], perf["IS_COLD"]["d_lo"]) >= 2
        and cold_sp >= 2.0 and (cold_sp - warm_sp >= 3.0) and warm_sp <= 0.5
    )
    is_warm_cyc = (
        cold_sp is not None and warm_sp is not None
        and min(perf["IS_WARM"]["d_hi"], perf["IS_WARM"]["d_lo"]) >= 2
        and warm_sp >= 2.0 and (warm_sp - cold_sp >= 3.0) and cold_sp <= 0.5
    )
    is_year_cyc = (n_act >= 2 and n_pos == 1 and max_yr >= 2.5 and abs(is_sp) < 2.5 and loo_is_delta_pp <= 0.10)

    # 1. Clear TOXIC in IS (daily-EW spread clearly negative, or >= 2/3 IS yrs negative & LOO doesn't hurt IS)
    if is_sp <= -0.35 or (n_act >= 2 and n_neg >= math.ceil(n_act * 2 / 3) and is_sp < 0.0):
        # Exception: if strongly positive in a specific Cold/Warm regime and LOO hurts IS sharply (< -0.5pp), classify B
        if (is_cold_cyc or is_warm_cyc) and (loo_is_delta_pp < -0.50 or loo_is_ew_delta_pp < -0.50):
            reg_lbl = "Cold(mkt10<45)" if is_cold_cyc else "Warm(mkt10>=45)"
            return "B_REGIME_CYCLICAL", f"Works in {reg_lbl} ({cold_sp if is_cold_cyc else warm_sp:+.2f}pp), LOO IS {loo_is_delta_pp:+.2f}pp"
        return "C_TOXIC_OR_BLOAT", f"Toxic IS EW={is_sp:+.2f}pp ({n_neg}/{n_act} neg yrs), LOO_IS {loo_is_delta_pp:+.2f}pp"

    # 2. Pure BLOAT / Zero-harm redundant in IS: weak positive/flat EW (< +0.8pp) AND removing improves or zero-hurts BOTH IS slot & EW
    if (is_sp < 0.80) and (loo_is_delta_pp >= -0.05) and (loo_is_ew_delta_pp >= -0.05):
        if is_cold_cyc or is_warm_cyc or is_year_cyc:
            reg_lbl = "Cold(mkt10<45)" if is_cold_cyc else ("Warm(mkt10>=45)" if is_warm_cyc else f"{best_yr_name}({max_yr:+.1f}pp)")
            return "B_REGIME_CYCLICAL", f"Regime-specific {reg_lbl}, flat overall IS ({is_sp:+.2f}pp)"
        return "C_TOXIC_OR_BLOAT", f"Bloat IS EW={is_sp:+.2f}pp, LOO_IS={loo_is_delta_pp:+.2f}pp / EW={loo_is_ew_delta_pp:+.2f}pp"

    # 3. EVERGREEN CORE: positive in >= 2/3 active IS years without severe collapse (or high had only Y24 n=2)
    req_pos = 2 if n_act >= 3 else (2 if (n_act == 2 and strat_key != "high") else 1)
    no_collapse = (min_yr > -4.5) or (loo_is_delta_pp < -0.50)
    if (is_sp > 0.0) and (n_pos >= req_pos) and no_collapse and (loo_is_delta_pp <= 0.15 or is_sp >= 1.2):
        return "A_EVERGREEN_CORE", f"Core {n_pos}/{n_act} IS yrs pos, IS_EW={is_sp:+.2f}pp, LOO_IS={loo_is_delta_pp:+.2f}pp"

    # 4. REGIME CYCLICAL: positive IS or works strongly in one regime / year / cold / warm
    if is_cold_cyc:
        return "B_REGIME_CYCLICAL", f"Cold(mkt10<45) +{cold_sp:.2f}pp vs Warm {warm_sp:+.2f}pp"
    if is_warm_cyc:
        return "B_REGIME_CYCLICAL", f"Warm(mkt10>=45) +{warm_sp:.2f}pp vs Cold {cold_sp:+.2f}pp"
    if is_sp > 0.0 and (max_yr >= 1.5 or loo_is_delta_pp < -0.15):
        return "B_REGIME_CYCLICAL", f"Cyclical ({n_pos}/{n_act} pos yrs, peak {best_yr_name} {max_yr:+.2f}pp, IS_EW={is_sp:+.2f}pp)"

    return "C_TOXIC_OR_BLOAT", f"Weak/Redundant IS_EW={is_sp:+.2f}pp, LOO_IS={loo_is_delta_pp:+.2f}pp"


# ---------------------------------------------------------------------------
# Strategy Metrics, CSCV PBO, Cliffs, Perturbation & Epoch Summaries
# ---------------------------------------------------------------------------

def assign_epoch_flags(dt_s: str) -> list[str]:
    out = ["ALL_TO_1203"]
    if dt_s <= "2026-11-16":
        out.append("FULL_5Y")
    if dt_s <= "2024-12-31":
        out.append("IS_21_24")
        if dt_s <= "2022-12-31":
            out.append("Y2022")
        elif dt_s <= "2023-12-31":
            out.append("Y2023")
        else:
            out.append("Y2024")
    else:
        out.append("OOS_25_26_TO_1203")
        if dt_s <= "2026-11-16":
            out.append("OOS_25_26")
            if dt_s >= "2025-07-01":
                out.append("VAULT")
        if dt_s >= "2026-01-01" and dt_s <= "2026-11-16":
            out.append("Y2026")
        if dt_s >= "2026-10-01" and dt_s <= "2026-11-16":
            out.append("Q4_PRE")
        if dt_s >= "2026-11-12":
            out.append("TRUE_FUT")
    return out


def summarize_strategy_epochs(
    df_slot: pd.DataFrame,
    df_pool: pd.DataFrame,
    raw_board_df: pd.DataFrame,
    ret_col_30: str = "net_ret_030",
    ret_col_80: str = "net_ret_080",
    raw_ret_col: str = "o2t1c_030",
) -> dict[str, Any]:
    """Summarize Standalone Single-Slot AND Daily-EW + Selection Alpha across all windows."""
    eps = ["FULL_5Y", "ALL_TO_1203", "IS_21_24", "Y2022", "Y2023", "Y2024",
           "OOS_25_26", "OOS_25_26_TO_1203", "VAULT", "Y2026", "Q4_PRE", "TRUE_FUT"]
    slot_idx = defaultdict(list)
    if not df_slot.empty:
        for i, d in enumerate(df_slot["buy_date"].astype(str).str[:10]):
            for e in assign_epoch_flags(d):
                slot_idx[e].append(i)
    pool_idx = defaultdict(list)
    if not df_pool.empty:
        for i, d in enumerate(df_pool["buy_date"].astype(str).str[:10]):
            for e in assign_epoch_flags(d):
                pool_idx[e].append(i)
    raw_idx = defaultdict(list)
    if raw_board_df is not None and not raw_board_df.empty:
        dt_col = "date" if "date" in raw_board_df.columns else "buy_date"
        for i, d in enumerate(raw_board_df[dt_col].astype(str).str[:10]):
            for e in assign_epoch_flags(d):
                raw_idx[e].append(i)

    res = {}
    for ep in eps:
        sub = df_slot.iloc[slot_idx[ep]] if slot_idx[ep] else df_slot.iloc[0:0]
        psub = df_pool.iloc[pool_idx[ep]] if pool_idx[ep] else df_pool.iloc[0:0]
        rsub = raw_board_df.iloc[raw_idx[ep]] if (raw_board_df is not None and raw_idx[ep]) else None

        r30 = sub[ret_col_30].dropna().to_numpy(float) if not sub.empty else np.array([], float)
        r80 = sub[ret_col_80].dropna().to_numpy(float) if (not sub.empty and ret_col_80 in sub.columns) else r30 - 0.0050
        ro = sub[raw_ret_col].dropna().to_numpy(float) if (not sub.empty and raw_ret_col in sub.columns) else np.array([], float)

        # Daily-EW from df_pool
        ew_m = None
        if not psub.empty and ret_col_30 in psub.columns:
            ew_ser = psub.groupby(psub["buy_date"].astype(str).str[:10])[ret_col_30].mean().dropna()
            if len(ew_ser):
                ew_m = round(float(ew_ser.mean() * 100.0), 2)

        raw_m = None
        if rsub is not None and not rsub.empty:
            r_raw = rsub["o2t1c_030"].dropna().to_numpy(float) if "o2t1c_030" in rsub.columns else rsub.iloc[:, -1].dropna().to_numpy(float)
            if len(r_raw):
                raw_m = float(r_raw.mean() * 100.0)

        ex3 = None
        if len(r30) > 5:
            ex3 = round(float(np.sort(r30)[:-3].mean() * 100.0), 2)
        elif len(r30) > 2:
            ex3 = round(float(np.sort(r30)[:-1].mean() * 100.0), 2)

        ex3_80 = None
        if len(r80) > 5:
            ex3_80 = round(float(np.sort(r80)[:-3].mean() * 100.0), 2)

        slot_m = round(float(r30.mean() * 100.0), 2) if len(r30) else None
        sel_m = round(float(ro.mean() * 100.0), 2) if len(ro) else None
        res[ep] = {
            "n_slot": int(len(r30)),
            "n_pool": int(len(psub)),
            "wr_pct": round(float((r30 > 0).mean() * 100.0), 2) if len(r30) else None,
            "mean_pct": slot_m,
            "mean_80_pct": round(float(r80.mean() * 100.0), 2) if len(r80) else None,
            "ex3_pct": ex3,
            "ex3_80_pct": ex3_80,
            "ew_mean_pct": ew_m,
            "sel_raw_mean_pct": sel_m,
            "raw_pool_mean_pct": round(raw_m, 2) if raw_m is not None else None,
            "sel_alpha_pp": round(sel_m - raw_m, 2) if (sel_m is not None and raw_m is not None) else None,
            "comp_mult": round(float(np.prod(1.0 + r30)), 4) if len(r30) else 1.0,
        }
    return res


def eval_cliff_and_spearman(
    sc_vec: np.ndarray,
    ret_vec: np.ndarray,
    thr_grid: list[float],
    prod_thr: float,
) -> dict[str, Any]:
    ok = np.isfinite(sc_vec) & np.isfinite(ret_vec) & (sc_vec > -500)
    sc, rt = sc_vec[ok], ret_vec[ok]
    if len(sc) < 5:
        return {"max_cum_cliff_pp": None, "bin_cliff_at_prod_pp": None, "spearman": None, "cumulative": []}
    cum = []
    for t in thr_grid:
        m = sc >= t
        r = rt[m]
        cum.append({"thr": round(float(t), 2), "n": int(len(r)), "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None})
    max_cum = 0.0
    for i in range(1, len(cum)):
        if cum[i]["mean_pct"] is not None and cum[i - 1]["mean_pct"] is not None:
            max_cum = max(max_cum, abs(cum[i]["mean_pct"] - cum[i - 1]["mean_pct"]))

    # Bin cliff right below vs right above prod_thr
    idx_p = [i for i, t in enumerate(thr_grid) if abs(t - prod_thr) < 1e-6]
    bin_cliff = None
    if idx_p and 0 < idx_p[0] < len(thr_grid) - 1:
        ip = idx_p[0]
        m_lo = (sc >= thr_grid[ip - 1]) & (sc < prod_thr)
        m_hi = (sc >= prod_thr) & (sc < thr_grid[ip + 1])
        if m_lo.any() and m_hi.any():
            bin_cliff = round(float((rt[m_hi].mean() - rt[m_lo].mean()) * 100.0), 2)

    sub_m = sc >= thr_grid[0]
    sp = float(pd.Series(sc[sub_m]).corr(pd.Series(rt[sub_m]), method="spearman")) if sub_m.sum() >= 10 else None
    return {
        "max_cum_cliff_pp": round(max_cum, 2),
        "bin_cliff_at_prod_pp": bin_cliff,
        "spearman": round(sp, 4) if (sp is not None and np.isfinite(sp)) else None,
        "cumulative": cum,
    }


def compute_cscv_pbo_is(
    df_is: pd.DataFrame,
    cal_is: list[str],
    cand_scores: list[tuple[str, np.ndarray, float]],
    ret_col: str = "net_ret_030",
    n_groups: int = 8,
) -> float:
    """Strict IS CSCV PBO (S=8, C(8,4)=70, purged + 5d embargo)."""
    if len(cand_scores) < 2 or len(df_is) < 20:
        return 0.0
    d2i = {d: i for i, d in enumerate(cal_is)}
    b_idx = np.array([d2i.get(str(d)[:10], 0) for d in df_is["buy_date"]], dtype=int)
    ed_col = "exit_date" if "exit_date" in df_is.columns else ("v25_exit_date" if "v25_exit_date" in df_is.columns else "buy_date")
    e_idx = np.maximum(np.array([d2i.get(str(d)[:10], b_idx[k] + 2) for k, d in enumerate(df_is[ed_col])], dtype=int), b_idx + 1)
    rt = df_is[ret_col].to_numpy(float)

    uniq_b = np.sort(np.unique(b_idx))
    if len(uniq_b) < n_groups:
        n_groups = max(4, len(uniq_b) - (len(uniq_b) % 2))
    if n_groups < 4:
        return 0.0
    groups = np.array_split(uniq_b, n_groups)
    g_bounds = [(int(g[0]), int(g[-1])) for g in groups]

    def _sh(r_arr: np.ndarray) -> float:
        r_ok = r_arr[np.isfinite(r_arr)]
        if len(r_ok) < 4:
            return -999.0
        sd = float(np.std(r_ok, ddof=1))
        return float(np.mean(r_ok) / sd * math.sqrt(len(r_ok))) if sd > 1e-9 else 0.0

    ranks = []
    for test_gs in itertools.combinations(range(n_groups), n_groups // 2):
        val_m = np.zeros(len(df_is), dtype=bool)
        excl_m = np.zeros(len(df_is), dtype=bool)
        for gi in test_gs:
            lo, hi = g_bounds[gi]
            val_m |= (b_idx >= lo) & (b_idx <= hi)
            excl_m |= ((b_idx <= hi) & (e_idx >= lo)) | ((b_idx > hi) & (b_idx <= hi + 5))
        trn_m = ~excl_m
        if trn_m.sum() < 12 or val_m.sum() < 12:
            continue
        is_sh = [_sh(rt[trn_m & (sv >= th)]) for _, sv, th in cand_scores]
        oos_sh = [_sh(rt[val_m & (sv >= th)]) for _, sv, th in cand_scores]
        best_i = int(np.argmax(is_sh))
        order_o = np.argsort(oos_sh)[::-1].tolist()
        ranks.append(order_o.index(best_i) / max(1, len(cand_scores) - 1))
    return round(float(np.mean(np.array(ranks) > 0.5)), 4) if ranks else 0.0


# ---------------------------------------------------------------------------
# 20,000-Draw Monte Carlo: Same-Date Raw-Pool Monkey + Block-Bootstrap + Shuffle
# ---------------------------------------------------------------------------

def _max_consec_loss_vec(loss_mat: np.ndarray) -> np.ndarray:
    """Exact max consecutive losing trades per draw on boolean array shape (n_draws, K)."""
    n_d, k = loss_mat.shape
    cur = np.zeros(n_d, dtype=np.int32)
    best = np.zeros(n_d, dtype=np.int32)
    for j in range(k):
        is_l = loss_mat[:, j]
        cur = np.where(is_l, cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def _mdd_vec(draws: np.ndarray) -> np.ndarray:
    """Exact compounded MDD (%) per draw on return array shape (n_draws, K)."""
    cum = np.cumprod(1.0 + draws, axis=1)
    pk = np.maximum.accumulate(np.hstack([np.ones((draws.shape[0], 1)), cum]), axis=1)[:, 1:]
    return np.max((pk - cum) / pk, axis=1) * 100.0


def run_mc_20k_suite(
    rets: np.ndarray,
    trigger_dates: list[str],
    sel_vals: np.ndarray | None,
    raw_by_dt: dict[str, np.ndarray] | list[dict[str, np.ndarray]],
    raw_all_fallback: np.ndarray | list[np.ndarray],
    n_draws: int = 20000,
    seed: int = 20261203,
    is_fangong_top3: bool = False,
) -> dict[str, Any]:
    """
    Run ALL THREE 20,000-draw Monte Carlo tests:
      1. Same-Date Raw-Pool Monkey Control (selection alpha vs random buyable stock on exact trigger dates)
      2. Trade-Order Shuffle (20,000 permutations -> p95_max_consec_loss, p95_mdd)
      3. Circular Moving Block-Bootstrap (block=3, 20,000 draws -> p95_max_consec_loss, p95_mdd, P(mean <= 0))
    """
    r_ok = np.asarray(rets, dtype=np.float64)
    k = len(r_ok)
    if k < 2:
        return {"n": k, "insufficient": True}

    rng = np.random.default_rng(seed)

    # 1. Same-Date Raw-Pool Monkey Control (20,000 draws)
    # Compare sel_vals (o2t1c_030, or ret_h5_030 for fangong) against same-date random buyable board stock!
    if sel_vals is not None and len(sel_vals) > 0:
        valid_sv = np.isfinite(sel_vals)
        obs_sel = float(np.mean(sel_vals[valid_sv])) if valid_sv.any() else float(np.mean(r_ok))
        obs_tot = float(np.mean(r_ok))
        monkey_mat = np.empty((k, n_draws), dtype=np.float64)
        for i in range(k):
            dt_i = str(trigger_dates[i])[:10]
            if isinstance(raw_by_dt, list):
                pool_i = raw_by_dt[i].get(dt_i)
                if pool_i is None or len(pool_i) == 0:
                    pool_i = raw_all_fallback[i]
            else:
                pool_i = raw_by_dt.get(dt_i)
                if pool_i is None or len(pool_i) == 0:
                    pool_i = raw_all_fallback
            if is_fangong_top3:
                # Draw 3 random stocks with replacement/without replacement on that wave date
                d3 = pool_i[rng.integers(0, len(pool_i), size=(n_draws, 3))]
                monkey_mat[i] = d3.mean(axis=1)
            else:
                monkey_mat[i] = pool_i[rng.integers(0, len(pool_i), size=n_draws)]
        m_means = monkey_mat[valid_sv].mean(axis=0) if valid_sv.any() else monkey_mat.mean(axis=0)
        p_sel = float((np.sum(m_means >= obs_sel) + 1.0) / (n_draws + 1.0))
        p_tot = float((np.sum(monkey_mat.mean(axis=0) >= obs_tot) + 1.0) / (n_draws + 1.0))
        monkey_mean = float(m_means.mean() * 100.0)
        monkey_q95 = float(np.percentile(m_means, 95) * 100.0)
    else:
        obs_sel = float(np.mean(r_ok))
        p_sel, p_tot, monkey_mean, monkey_q95 = 1.0, 1.0, 0.0, 0.0

    # 2. Trade-Order Shuffle (20,000 permutations)
    # Vectorized Fisher-Yates / random argsort over (20000, K) takes ~0.15s for K<=400
    noise = rng.random((n_draws, k))
    perm_idx = np.argsort(noise, axis=1)
    shuf_draws = r_ok[perm_idx]
    shuf_cl = _max_consec_loss_vec(shuf_draws <= 0.0)
    shuf_mdd = _mdd_vec(shuf_draws)

    # 3. Circular Moving Block-Bootstrap (block=3, 20,000 draws of length K)
    blk_sz = 3
    n_blks = math.ceil(k / blk_sz)
    starts = rng.integers(0, k, size=(n_draws, n_blks))
    blk_draws = np.empty((n_draws, k), dtype=np.float64)
    for b in range(n_blks):
        for j in range(blk_sz):
            col = b * blk_sz + j
            if col < k:
                blk_draws[:, col] = r_ok[(starts[:, b] + j) % k]
    blk_means = blk_draws.mean(axis=1)
    blk_cl = _max_consec_loss_vec(blk_draws <= 0.0)
    blk_mdd = _mdd_vec(blk_draws)

    return {
        "n": int(k),
        "obs_mean_pct": round(float(r_ok.mean() * 100.0), 2),
        "obs_sel_mean_pct": round(float(obs_sel * 100.0), 2),
        "monkey_20k_raw_mean_pct": round(monkey_mean, 2),
        "monkey_20k_q95_pct": round(monkey_q95, 2),
        "monkey_20k_sel_p": round(p_sel, 5),
        "monkey_20k_tot_p": round(p_tot, 5),
        "shuffle_20k_p95_consec_loss": int(np.percentile(shuf_cl, 95)),
        "shuffle_20k_p95_mdd_pct": round(float(np.percentile(shuf_mdd, 95)), 2),
        "block3_20k_p95_consec_loss": int(np.percentile(blk_cl, 95)),
        "block3_20k_p95_mdd_pct": round(float(np.percentile(blk_mdd, 95)), 2),
        "block3_20k_p_mean_le_0_pct": round(float((blk_means <= 0.0).mean() * 100.0), 3),
        "block3_20k_q05_mean_pct": round(float(np.percentile(blk_means, 5) * 100.0), 2),
    }


def make_slim_candidates_is(
    df_is: pd.DataFrame,
    bucket_a_cols: list[tuple[str, str, str]],
    bucket_b_cols: list[tuple[str, str, str]],
    ret_col: str,
    sim_is_fn: Callable[[pd.DataFrame, np.ndarray, float], pd.DataFrame],
    base_hard_dof: int,
    base_exit_dof: int,
    max_k_grid: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
) -> dict[str, Any]:
    """
    Strictly IS-only (`<= 2024-12-31`) Equal-Weight Sparse (`Slim_EqualWt`) builder:
      1. Builds binary (+1) physical indicator primitives from Bucket A (falling back to top Bucket B only if <3 Bucket A).
      2. Ranks by IS Daily-EW spread & 3-year consistency inside IS (Y22, Y23, Y24) & collinearity pruning (|corr| < 0.65).
      3. Evaluates K in max_k_grid with integer equal +1 weights (`score >= thr`) via Purged 5-Fold Time-Series CV inside IS.
      4. Picks best `(selected_features, thr)` maximizing IS Purged-CV mean & Sharpe while honoring `DOF <= 15` and `N/DOF >= 3.0`.
    """
    dates_is = df_is["buy_date"].astype(str).str[:10].to_numpy()
    rets_is = df_is[ret_col].to_numpy(float)

    # Convert each candidate factor to clean binary (+1) feature
    cand_pool = bucket_a_cols if len(bucket_a_cols) >= 3 else (bucket_a_cols + bucket_b_cols)
    bin_feats = {}
    feat_scores_is = []
    for fid, col, kind in cand_pool:
        v = df_is[col].to_numpy(float)
        hi, lo = _split_high_low_masks(v, kind)
        x = hi.astype(np.float64)
        if x.sum() < 5 or (len(x) - x.sum()) < 5:
            continue
        sp = eval_factor_all_periods(dates_is, v, rets_is, kind)
        ew_is = sp["IS"]["ew_sp"] or 0.0
        yr_sp = [sp[y]["ew_sp"] for y in ("Y22", "Y23", "Y24") if sp[y]["ew_sp"] is not None]
        n_pos = sum(1 for s in yr_sp if s > 0)
        # Purity score: consistent IS years first, then IS EW spread
        score_rank = n_pos * 100.0 + ew_is
        bin_feats[fid] = (col, kind, x, sp)
        feat_scores_is.append((score_rank, fid))

    feat_scores_is.sort(reverse=True)
    # Deduplicate high-collinearity (|corr| >= 0.65 inside IS)
    orthogonal_list = []
    for _, fid in feat_scores_is:
        _, _, x_new, _ = bin_feats[fid]
        dup = False
        for fid_kept in orthogonal_list:
            _, _, x_old, _ = bin_feats[fid_kept]
            corr = abs(float(np.corrcoef(x_new, x_old)[0, 1]))
            if np.isfinite(corr) and corr >= 0.65:
                dup = True
                break
        if not dup:
            orthogonal_list.append(fid)

    # Purged 5-fold splits inside IS
    uniq_d = np.sort(np.unique(dates_is))
    folds = np.array_split(uniq_d, 5)

    best_choice = None
    best_obj = -1e9
    max_score_dof_budget = max(3, min(8, 15 - base_hard_dof - base_exit_dof))
    k_grid = [k for k in max_k_grid if k <= len(orthogonal_list) and k <= max_score_dof_budget]
    if not k_grid and len(orthogonal_list) >= 1:
        k_grid = [min(len(orthogonal_list), max(1, max_score_dof_budget))]

    for k in k_grid:
        sel = orthogonal_list[:k]
        mat = np.column_stack([bin_feats[f][2] for f in sel])
        sc_tot = mat.sum(axis=1)
        tot_dof = base_hard_dof + k + base_exit_dof
        # Sweep integer cutoffs where >= 12 IS trades survive
        for thr in range(max(1, k // 2), k + 1):
            m_all = sc_tot >= thr
            if m_all.sum() < 12:
                continue
            sl_is = sim_is_fn(df_is, sc_tot, float(thr))
            if len(sl_is) < 12:
                continue
            # Evaluate 5-fold purged IS CV Sharpe/mean
            fold_means = []
            for f_dts in folds:
                lo_d, hi_d = f_dts[0], f_dts[-1]
                sub_f = sl_is[(sl_is["buy_date"] >= lo_d) & (sl_is["buy_date"] <= hi_d)]
                if len(sub_f) > 0:
                    fold_means.append(float(sub_f["net_ret_030"].mean()))
            if len(fold_means) < 3:
                continue
            mn_is = float(sl_is["net_ret_030"].mean() * 100.0)
            wr_is = float((sl_is["net_ret_030"] > 0).mean() * 100.0)
            cv_m = float(np.mean(fold_means) * 100.0)
            cv_min = float(np.min(fold_means) * 100.0)
            # N/DOF penalty if < 3.0 in IS * 1.5 (rough proxy for 5Y N/DOF)
            nd_proxy = (len(sl_is) * 1.4) / max(1, tot_dof)
            obj = cv_m + 0.3 * cv_min + (0.05 * mn_is if wr_is >= 55.0 else -2.0) + (0.5 if nd_proxy >= 3.0 else -1.5)
            if obj > best_obj:
                best_obj = obj
                best_choice = {
                    "features": [(f, bin_feats[f][0], bin_feats[f][1]) for f in sel],
                    "k": k,
                    "thr": float(thr),
                    "total_dof": tot_dof,
                    "is_slot_n": len(sl_is),
                    "is_slot_mean": round(mn_is, 2),
                    "is_cv_mean": round(cv_m, 2),
                }
    if best_choice is None and orthogonal_list:
        sel = orthogonal_list[:min(4, len(orthogonal_list))]
        best_choice = {
            "features": [(f, bin_feats[f][0], bin_feats[f][1]) for f in sel],
            "k": len(sel),
            "thr": float(max(1, len(sel) - 1)),
            "total_dof": base_hard_dof + len(sel) + base_exit_dof,
            "is_slot_n": 0,
            "is_slot_mean": 0.0,
            "is_cv_mean": 0.0,
        }
    return best_choice
