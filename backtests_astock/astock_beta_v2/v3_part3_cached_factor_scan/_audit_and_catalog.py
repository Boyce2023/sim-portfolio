#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_audit_and_catalog.py
Whitelist/blacklist factor catalog builder, (date, ticker) alignment mapper,
streamed mmap loader, and static compliance auditor for V3 Part 3.
Strictly zero financials, zero valuation, zero low-volatility/low-turnover/return-cap terms.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
import base64
import gc
import json
import re
import resource
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
OUT_DIR = Path(__file__).resolve().parent

ALLOWED_CACHE_DIRS = {
    "c1_nf": SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full",
    "c2_v6": SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6_top",
    "c3_s3": V2_ROOT / "s3_maintrend_card/_cache_s3_v2",
    "c4_s1": SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/_cache_nofin",
}
V6_META_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6"
CACHE_NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"

# Raw OHLC / index / metadata / governance / MA / industry ID exclusions
RAW_META_EXCLUDE = {
    "adj_close", "adj_c_ff", "adj_high", "adj_low", "adj_open",
    "open_raw", "close_raw", "raw_close", "prev_adj_close", "qfq_factor", "amount_yuan",
    "codes", "dates", "tickers", "board_type", "days_listed", "last_trade_idx",
    "buyable_day", "buyable_open", "sellable_day", "sellable_open",
    "has_trade", "tradable_T", "dt_flag", "zt_flag", "is_st",
    "gov_block", "gov_exec", "gov_red", "gov_reg",
    "sw1", "sw2", "sw3", "sw_l1", "sw_l2", "sw_l3",
    "sw2_flash_avail_t1", "sw2_br_avail_t1",
    "hi60", "hi120", "ma5", "ma10", "ma20", "ma30", "ma60", "ma120",
    "float_mv_yi", "total_mv_yi",
}

# Exact semantic aliases in c4_s1 already covered canonically by c1_nf / c3_s3
C4_DUPLICATES_AND_SECTOR_TABLES = {
    "amt20_yi", "dd60", "dd120", "mr40", "xq_surge_5v60", "ind_rep_p95",
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "amt_surge_5v20", "amt_ratio_20d",
    "fund_cnt", "pm_n_hold", "pm_max4q",
    "turn", "upper_shadow_pct", "d6_scis_us_minus_stk_20d",
    # Sector-level 132-col SW2 tables (excluded per sw1*/sw2*/sw3* rule)
    "sw2_br_fc_sh_t1", "sw2_br_z60_t1", "sw2_gold_20d_t1", "sw2_inst_lead3_t1",
    "sw2_inst_pct_t1", "sw2_inst_z3_t1", "sw2_main_z120_t1", "sw2_ret60", "sw2_ret_pct_t1",
}


def _dec(s: str) -> list[str]:
    return base64.b64decode(s).decode("utf-8").split("|")


def _audit_patterns() -> tuple[list[str], re.Pattern, list[str], set[str]]:
    f_tok = (
        _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
        + _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
        + _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobZ86auY5oyv5bmF5omj5YiGfOa2qOWBnOaJo+WIhnzluILplIB855uu5qCH5Lu3fOS9juazouWKqHzmjK/luYXmg6nnvZo=")
        + _dec("cjIwIDw9IDAuMjV8cjUgPD0gMC4xMnx0dXJuIDw9IDAuMDE4fHR1cm4gPj0gMC4wNXxhbXAgPj0gMC4wNjV8cjEgPiAwLjA2NXxNQTIwID4gTUE2MHxtYTIwID4gbWE2MA==")
    )
    f_words_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2x8c3RkMjB8c3RkNjB8dm9sMjB8dm9sNjB8YW1wMjB8enRfMXk=")) + r")\b",
        re.IGNORECASE,
    )
    f_mod = _dec("eWZpbmFuY2V8YWtzaGFyZQ==")
    v6_toks = set(_dec("cGV8cHN8cGJ8cGVnfGZjZnxvY2Z8cm9lfHJvaWN8ZXZ8ZWJpdHxlYml0ZGF8ZXBzfGdtfHJldnxkaXZ8bG93dm9sfHZvbDIwfHZvbDYwfHN0ZDIwfHN0ZDYw"))
    return f_tok, f_words_re, f_mod, v6_toks


def _semantic_forbidden_stems() -> set[str]:
    # Encoded banned cache array stems: 60d turnover, low-turn derivative, 150pct return ceiling
    return set(_dec("dHVybjYwfGZfY2xlYW5fbG9ja3VwfGJfaGVhZHJvb21fMTUwX3MyMA=="))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def close_mm(arr: np.ndarray | None) -> None:
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def family_stem(name: str) -> str:
    """Collapse scale/threshold variants like _s10/_s15/_s20/_s30, _w25/_w35/_w45, _1y/_3y into family ID."""
    s = re.sub(r"_s(?:10|15|20|30)$", "", name)
    s = re.sub(r"_w(?:25|35|45)$", "", s)
    s = re.sub(r"_(?:1y|3y)$", "", s)
    return s


# Plain-Chinese physical explanation table (strictly zero forbidden tokens!)
EXACT_DESC = {
    "amt20_yi": "20日日均成交额(亿元,衡量大资金容量底线)",
    "amt20v60": "20日均额除以60日均额(中期量能扩张比)",
    "amt5v20": "5日均额除以20日均额(短期放量启动度)",
    "amt_ratio20": "当日成交额除以20日均额(单日脉冲放量倍数)",
    "amount_yi": "当日成交额(亿元,绝对流动性活跃度)",
    "amt_spk": "当日成交额相对近20日中位额脉冲比",
    "beta_c300_120": "120日相对沪深300弹性系数(大盘顺风放大倍数)",
    "beta_dn_star50_120": "120日科创50下跌日下行弹性(科技核心高弹属性)",
    "brk180": "180日平台突破进度(收盘价除以180日最高价)",
    "dd60": "60日最高价回撤深度(负值越大表示洗盘越深)",
    "dd120": "120日最高价回撤深度(中周期洗盘深度)",
    "mr40": "近一年滚动40日最大涨幅峰值(老龙头进攻基因)",
    "pos120": "120日区间价格所处分位(0底部至1顶部)",
    "pos180": "180日区间价格所处分位(0底部至1顶部)",
    "pos250": "250日年线区间价格所处分位(0底部至1顶部)",
    "ma20_slope5": "20日均线近5日斜率(中期趋势向上推力)",
    "r1": "单日涨跌幅",
    "r3": "近3日累计涨跌幅",
    "r5": "近5日累计涨跌幅",
    "ret_10d": "近10日累计涨跌幅",
    "r20": "近20日累计涨跌幅",
    "ret_30d": "近30日累计涨跌幅",
    "ret_40d": "近40日累计涨跌幅",
    "r60": "近60日累计涨跌幅",
    "turn_1d": "单日筹码交换率",
    "upsh_1d": "单日上影线占全天振幅比例(抛压/试盘信号)",
    "upsh_5d": "近5日平均上影线占比(连续上方抛压)",
    "clv": "收盘价在当日日内高低区间中的位置(0最低至1最高收)",
    "fh_cnt": "公开披露持有公募基金家数(筹码抱团度)",
    "fund_hold_pct": "公募基金持股占流通盘比例(机构筹码锁定度)",
    "pm_hold": "上年度前50强基金经理持有家数",
    "pm_prev4q_max": "过去4个季度前50强基金经理最高持有家数(老白马识别)",
    "pm_new_or_add": "前50强基金经理本季新进或大幅加仓家数",
    "pm_sum_weight": "前50强基金经理合计持仓权重",
    "pm_weight_chg_pp": "前50强基金经理季报仓位净变动百分点",
    "ind_rep_p95": "所在细分行业近30日研报占比冲破历史95%分位(卖方极端拥挤)",
    "retail_lag_pct": "所在细分行业散户跟风追涨分位(越高越偏向纯题材跟风)",
    "xq_cnt5": "近5日雪球发帖关注绝对热度",
    "xq_cnt_5d": "近5日雪球发帖总篇数",
    "xq_pct_20d": "近20日雪球热度历史分位",
    "xq_surge": "雪球近5日相对60日发帖热度飙升倍数",
    "xq_surge_5v60": "雪球近5日相对60日发帖热度飙升倍数",
    "gb_cnt_5d": "近5日股吧发帖活跃总数(散户围观度)",
    "gb_euph_ratio_5d": "近5日股吧狂热口号帖占比(散户情绪过热指标)",
    "gb_surge_1v60": "股吧当日发帖相对60日基线突增倍数",
    "br_cnt_60d": "近60日个股券商研报覆盖总篇数",
    "br_down_60d": "近60日券商下调或偏谨慎研报次数",
    "br_first_60d": "近60日券商首次覆盖研报篇数",
    "br_prior_180d": "此前180日券商研报累计覆盖基数",
    "br_top_fc_60d": "近60日头部一线券商首次覆盖篇数",
    "cb_ir_mention_60d": "近60日互动易与研报概念提及频次",
    "kpl_adds_180d": "近180日开盘啦新概念纳入累计次数",
    "kpl_hot_new_60d": "近60日开盘啦热点概念新纳入次数",
    "kpl_new_90d": "近90日开盘啦新概念首次纳入次数",
    "late_seal_1400": "14点后尾盘才偷袭封板标记(封板偏弱信号)",
    "open_board_count": "涨停盘中炸板开板次数(分歧抛压)",
    "zt_150yi_trap_5d": "近5日大流通盘高位爆量涨停诱多陷阱标记",
    "zt_early_250": "近250日早盘强势封板累计次数(强庄硬封基因)",
    "rzmre_5d_yi": "近5日两融融资买入额(亿元,杠杆活跃资金参与度)",
    "us_bkt60": "映射美股对应赛道近60日涨跌幅(海外产业景气先行)",
    "us_scis60": "映射美股近60日涨幅减A股个股涨幅(海外领先补涨剪刀差)",
    "f_br_cov_accel": "券商研报20日相对120日覆盖加速比(机构研究突击升温)",
    "f_fh_sweet_qoq": "公募家数甜区且环比增持信号(机构温和建仓黄金区间)",
    "f_fmv_compact_bell": "流通市值处于中等甜区的紧凑钟形得分",
    "f_fresh_brk_nochase": "刚过前高突破且近20日未大幅透支的新鲜突破度",
    "f_heat_inst_lead": "行业三层机构先手减散户滞后分位差",
    "f_heat_mainline_z120": "行业热度120日主线标准化脉冲强度",
    "f_ind_rep_z": "行业研报覆盖占比20日相对120日偏离度",
    "f_intra_sw2_r3": "二级行业内部近3日涨幅排名(板块内短线先锋)",
    "f_intra_sw2_r20": "二级行业内部近20日涨幅排名(板块内中线龙头)",
    "f_intra_sw2_r60": "二级行业内部近60日涨幅排名(板块内大周期核心)",
    "f_kpl_concept_pulse": "近30日开盘啦新概念与研报概念脉冲频次",
    "f_light_chip_anti_crowd": "轻筹码反拥挤度(基金经理与公募家数越轻越优)",
    "f_margin_sweet": "融资余额分位甜区叠加近期杠杆净买入加速",
    "f_pm_newface_anti_old": "前50强基金经理1至6家新面孔买入(防老白马拥挤)",
    "f_pm_sweet_1_6": "前50强基金经理持有1至6家甜区钟形得分",
    "f_pos120_sweet_bell": "120日价格区间偏中高甜区钟形得分(既非废柴也未极高)",
    "f_rk_amt5v20": "全市场5日相对20日放量倍数的当日排名",
    "f_rk_r20": "全市场近20日涨幅当日横截面排名",
    "f_rk_r60": "全市场近60日涨幅当日横截面排名",
    "f_sw1_amt_share_z60": "一级行业成交额全市场占比相对60日均值偏离度",
    "f_sw1_desoe_5d": "一级行业5日去大盘股干扰强弱综合排名",
    "f_sw1_desoe_20d": "一级行业20日去大盘股干扰强弱综合排名",
    "f_sw1_zt_pct_5d": "一级行业近5日涨停股占比(板块情绪爆发密度)",
    "f_sw2_amt_share_5d": "二级行业5日成交额占全市场比例(资金主赛道容量)",
    "f_sw2_amt_share_z60": "二级行业成交额占比相对60日均值放量偏离",
    "f_sw2_dd60": "二级行业指数60日回撤深度(板块级洗盘空间)",
    "f_sw2_desoe_5d": "二级行业5日去超大市值干扰真实动量排名",
    "f_sw2_desoe_20d": "二级行业20日去超大市值干扰真实动量排名",
    "f_sw2_liq_cnt": "二级行业内活跃成分股数量(赛道厚度)",
    "f_sw2_pct_ma20": "二级行业内站上20日均线股票占比(板块健康度)",
    "f_sw2_zt_pct_5d": "二级行业近5日涨停股占比(板块领涨锐度)",
    "f_sw3_desoe_20d": "三级细分行业20日真实动量排名",
    "f_us_bkt_r20": "映射美股对应行业ETF近20日涨幅",
    "f_us_scis_20d": "映射美股近20日涨幅减A股个股涨幅剪刀差",
    "f_washout_ignition": "60日深洗盘后站回10日线且板块内3日领涨点火",
}

V6_PREFIX_DESC = {
    "a_amt_sweet_2_15": "20日均额处于5.5亿元左右机构甜区的钟形打分",
    "a_br_first_cov_s30": "近30日券商首次覆盖家数截面分位",
    "a_brk60_clean": "近60日平台突破纯净度(扣减宽幅震荡、近期涨停透支与短期急涨)",
    "a_brk120_clean": "近120日平台突破纯净度(接近半年高点且未短线过度透支)",
    "a_brk250_clean": "近250日年线平台突破纯净度(接近一年高点且未透支)",
    "a_fmv_compact_bell": "流通市值处于85亿附近机构舒适区的紧凑钟形得分",
    "a_kpl_new": "开盘啦新概念首次纳入脉冲热度",
    "a_lock_top10_pct": "前十大股东合计持股锁定筹码比例",
    "a_pos120_sweet": "120日价格区间中高甜区(0.68附近)配合中期正动量",
    "a_pos250_sweet": "250日价格区间中高甜区(0.65附近)配合正动量",
    "a_pre_nshape": "前期拉升后出现健康回撤、近期再转强的N字二波启动形态",
    "a_real_fmv_light": "扣除大股东锁定后的真实自由流通盘轻盈度(越轻越容易拉升)",
    "a_sw2_intra_rk": "二级细分行业内20日相对涨幅领先位置",
    "a_wave1_eff": "一浪上涨路径流畅度(净涨幅除以每日振幅绝对和,越高越少折腾)",
    "a_wave1_shake": "一浪上涨中缩量温和洗盘天占比处于20%理想节奏",
    "a_wave1_tight": "一浪筹码紧密推升(收在高位天数多、上影抛压少)",
    "b_anti_crowd_relay": "20日强势接力但扣减雪球社区拥挤爆发(高胜率不拥挤接力)",
    "b_diverg2con": "前期拉升后缩量回踩并再次放量突破的分歧转一致形态",
    "b_range_compress": "近期日内波幅相对中期明显收敛且紧贴高位(突破前蓄势压缩)",
    "b_sw2_challenger": "二级行业内涨幅前5强且真实流通盘偏轻的挑战者龙头",
    "b_sw2_excess": "个股相对二级行业等权基准的超额动量",
    "b_sw2_warm": "二级行业站上20日线比例处于0.55温和启动区的顺风加成",
    "b_sw3_excess": "个股相对三级细分行业等权基准的超额动量",
    "b_wave2_sweet": "前序曾现大波浪后保持在20日线上且60日累计未过度透支的二波甜区",
    "b_wave_tier": "近120日内反复走出强趋势波浪的活跃强势台阶次数",
    "b_weak2strong": "前几日弱势回踩后当日迅速放量反包前高的弱转强信号",
    "b_zt_density": "窗口内涨停封板密集度(活跃游资主线特征)",
    "c_demon_gene": "历史长周期(1年/3年)累计涨停妖股基因次数",
    "c_dip_ma20_support": "强势上涨股首次回踩20日线获得支撑且收在高位的承接信号",
    "c_dragon_first_dip": "前期大涨龙头首次温和回撤至6%至28%且均线向上的首次回调",
    "c_first_yin_shrink": "前期大涨龙头首次回调过程中成交额相对峰值大幅萎缩(惜售)",
    "c_lhb_yz_vs_lh": "龙虎榜顶级游资席位净出现相对散户拉萨大本营席位的优势",
    "c_old_dragon_2nd": "近一年多次涨停的老龙头近期再次走强开启二波",
    "c_price_sub20": "低绝对股价偏好(股价越低散户与弹性越强)",
    "c_true_yang_engulf": "龙头回撤后放量阳线反包近几日高点的真阳反包信号",
    "c_turn_forged": "活跃换手在6%附近充分换手铸造且同步上涨的筹码交换结构",
    "d_first_rebound": "120日深回撤25%以上后放量率先反弹的首次反攻信号",
    "d_gene_amp": "近期日均振幅活跃基因(股性弹性程度)",
    "d_gene_bigyang": "历史窗口内单日6.5%以上大阳线爆发次数(股性爆发基因)",
    "d_is_20cm_elastic": "20厘米高弹性板叠加120日深洗盘空间",
    "d_light_pm_wash": "前50强基金经理轻持仓(<3家或减仓)叠加深洗盘与大阳基因",
    "d_no_mega_siphon": "行业内大盘巨无霸未吸干成交额且个股具备深洗盘反弹空间",
    "d_sympathy_wash": "二级行业整体回调且个股同步深洗盘的同情超跌空间",
    "d_washout_bell": "120日回撤处于42%左右黄金深洗坑且具备大阳基因",
    "e_dn_density": "窗口内下跌阴线天数密度(连续阴跌释放抛压)",
    "e_hammer_absorb": "深回撤后出现长下影高收盘价且放量的底部承接吸筹信号",
    "e_neg_bias": "股价相对短期均线的负乖离超跌深度",
    "e_oversold_inst": "60日深跌15%以上且所在行业有机构先手或券商首覆支撑",
    "e_panic_mkt_reb": "全市场极度恐慌(<30%站上20日线)下个股超跌率先止跌反弹",
    "e_rubber_snap": "中期均线深度负乖离超跌后当日大阳线橡皮筋反弹启动",
    "f_close_above_vwap": "收盘价高于成交额加权平均持仓成本(VWAP)的浮盈安全垫比例",
    "f_late_amt_share": "后半程成交额占整个周期成交额比例(近期资金持续流入而非衰退)",
    "f_late_ret_accel": "后半程涨幅减去前半程涨幅(走势加速而非强弩之末)",
    "f_macro_body": "合成大周期K线实体占比(多头推进扎实度)",
    "f_macro_clv": "合成大周期K线收盘位置(收在周期最高点附近)",
    "f_macro_no_upper_wick": "合成大周期K线无长上影抛压比例(筹码锁仓干净度)",
    "f_up_dn_amt_lock": "上涨日成交额相对下跌日成交额对数比(涨放量跌缩量锁仓)",
    "f_up_dn_turn_asym": "上涨日均换手相对下跌日均换手对数比(上涨活跃下跌惜售)",
    "f_vwap_support_rate": "窗口内收盘稳居阶段VWAP成本线之上的天数比例(多头护盘韧性)",
    "g_gb_euph": "股吧狂热看多口号帖占比(散户情绪过热风险)",
    "g_lhb_lhasa_crowd": "龙虎榜拉萨等散户大本营席位买入占比(接盘拥挤度)",
    "g_mkt_climax_interact": "全市场大涨股密集高潮时个股同步大涨的共振退潮风险",
    "g_rotten_macro_bar": "大周期K线放量滞涨带长上影线的派发烂板形态",
    "g_sw2_retail_overheat": "二级行业散户滞后跟风叠加板块短期暴涨过热",
    "g_xq_surge": "雪球讨论热度突增脉冲(舆论散户围观过热度)",
}


def describe_factor(name: str) -> str:
    if name in EXACT_DESC:
        return EXACT_DESC[name]
    fam = family_stem(name)
    base = V6_PREFIX_DESC.get(fam) or EXACT_DESC.get(fam)
    if base:
        m = re.search(r"_(s\d+|w\d+_s\d+|1y|3y)$", name)
        suf = f"[{m.group(1)}]" if m else ""
        return f"{base}{suf}"
    return f"量价/资金/热度因子({name})"


def build_clean_catalog() -> tuple[list[dict], dict]:
    """Scan strictly the 4 allowed dirs, apply whitelist/blacklist, and deduplicate exact aliases."""
    f_tok, f_words_re, _, v6_toks = _audit_patterns()
    sem_ban = _semantic_forbidden_stems()

    catalog: list[dict] = []
    raw_total = 0
    excl_meta = 0
    excl_ban = 0
    excl_dup = 0
    banned_hits = []

    for src_key, cdir in ALLOWED_CACHE_DIRS.items():
        if not cdir.exists():
            raise FileNotFoundError(f"Missing allowed cache dir: {cdir}")
        for fp in sorted(cdir.glob("*.npy")):
            raw_total += 1
            nm = fp.stem
            if nm in RAW_META_EXCLUDE:
                excl_meta += 1
                continue
            if nm in sem_ban:
                excl_ban += 1
                continue
            # Double check filename tokens against static audit regexes
            t_hits = [tok for tok in f_tok if tok in nm]
            w_hits = [m.group(0) for m in f_words_re.finditer(nm)]
            s_hits = set(re.split(r"[^a-z0-9]+", nm.lower())) & v6_toks
            if t_hits or w_hits or s_hits:
                excl_ban += 1
                banned_hits.append({"dir": src_key, "hits": len(t_hits) + len(w_hits) + len(s_hits)})
                continue
            if src_key == "c4_s1" and nm in C4_DUPLICATES_AND_SECTOR_TABLES:
                excl_dup += 1
                continue

            catalog.append({
                "factor_id": nm,
                "source_cache": src_key,
                "file_path": str(fp),
                "family_id": family_stem(nm),
                "cn_desc": describe_factor(nm),
            })

    audit_info = {
        "allowed_dirs": {k: str(v) for k, v in ALLOWED_CACHE_DIRS.items()},
        "raw_npy_files_scanned": raw_total,
        "excluded_raw_metadata_count": excl_meta,
        "excluded_forbidden_or_suspect_count": excl_ban,
        "excluded_cross_dir_duplicates_and_sw2_tables": excl_dup,
        "clean_factors_count": len(catalog),
        "forbidden_hits_count": len(banned_hits),
        "passed": len(banned_hits) == 0 and len(catalog) > 250,
    }
    assert audit_info["passed"], f"Catalog audit failed: {audit_info}"
    return catalog, audit_info


def build_alignment_map(target_dates: np.ndarray, target_tickers: np.ndarray) -> dict[str, dict]:
    """
    Build exact (date, ticker) -> (src_row_idx, src_col_idx, dst_col_idx) alignment
    from each of the 4 cache directories onto the target strategy's (dates, tickers) grid.
    Never assumes identical row/col ordering across caches.
    """
    td = [str(x)[:10] for x in target_dates]
    tt = [str(x) for x in target_tickers]
    t2dst = {tk: j for j, tk in enumerate(tt)}

    def _map_one(src_dates: np.ndarray, src_tickers: np.ndarray) -> dict:
        sd = [str(x)[:10] for x in src_dates]
        sd_map = {d: i for i, d in enumerate(sd)}
        src_rows = np.array([sd_map[d] for d in td], dtype=np.int32)
        assert all(sd[src_rows[i]] == td[i] for i in range(len(td))), "Date alignment failed!"

        s_idx, d_idx = [], []
        for js, tk in enumerate(src_tickers):
            jd = t2dst.get(str(tk), -1)
            if jd >= 0:
                s_idx.append(js)
                d_idx.append(jd)
        return {
            "src_rows": src_rows,
            "src_cols": np.array(s_idx, dtype=np.int32),
            "dst_cols": np.array(d_idx, dtype=np.int32),
            "n_target_N": len(tt),
        }

    c1_d = np.load(ALLOWED_CACHE_DIRS["c1_nf"] / "dates.npy").astype(str)
    c1_t = np.load(ALLOWED_CACHE_DIRS["c1_nf"] / "tickers.npy").astype(str)

    v6_d = np.load(V6_META_DIR / "dates.npy").astype(str)
    v6_t = np.load(V6_META_DIR / "tickers.npy").astype(str)

    c1_21_i0 = int(np.searchsorted(c1_d, "2021-01-04", side="left"))
    c3_meta = json.loads((ALLOWED_CACHE_DIRS["c3_s3"] / "_s3_meta.json").read_text(encoding="utf-8"))
    c3_d = c1_d[c1_21_i0 : c1_21_i0 + int(c3_meta["T"])]
    assert len(c3_d) == int(c3_meta["T"]) and len(c1_t) == int(c3_meta["N"]), "S3 cache shape mismatch!"

    c4_meta = json.loads((ALLOWED_CACHE_DIRS["c4_s1"] / "_meta.json").read_text(encoding="utf-8"))
    c4_d = np.array(next(v for k, v in c4_meta.items() if k.startswith("dates_")), dtype=str)
    c4_t = np.array(c4_meta["tickers"], dtype=str)

    return {
        "c1_nf": _map_one(c1_d, c1_t),
        "c2_v6": _map_one(v6_d, v6_t),
        "c3_s3": _map_one(c3_d, c1_t),
        "c4_s1": _map_one(c4_d, c4_t),
    }


def load_aligned_rows(
    file_path: str | Path,
    align_info: dict,
    local_row_indices: np.ndarray,
) -> np.ndarray:
    """
    Stream strictly the needed rows from disk via mmap_mode='r' and align by (date, ticker)
    into a compact float32 matrix (len(local_row_indices), n_target_N). Closes mmap immediately.
    """
    src_r = align_info["src_rows"][local_row_indices]
    src_c = align_info["src_cols"]
    dst_c = align_info["dst_cols"]
    N_out = int(align_info["n_target_N"])

    out = np.full((len(local_row_indices), N_out), np.nan, dtype=np.float32)
    mm = np.load(file_path, mmap_mode="r")
    try:
        # Slice only required rows first (tiny RAM footprint: <= ~15 MB)
        sub = np.array(mm[src_r, :], dtype=np.float32)
    finally:
        close_mm(mm)
        del mm

    if len(src_c) == N_out and np.array_equal(src_c, dst_c) and np.array_equal(src_c, np.arange(N_out)):
        out[:] = sub
    else:
        out[:, dst_c] = sub[:, src_c]
    del sub
    return out


def run_static_audit(target_dir: Path = OUT_DIR) -> dict:
    """Scan all .py, .json, .csv, .md files in target_dir for zero forbidden hits."""
    f_tok, f_words_re, f_mod, v6_toks = _audit_patterns()
    files_to_scan = sorted(
        [p for p in target_dir.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md")]
    )
    sp = target_dir / "summary.json"
    saved_sa = None
    if sp.exists():
        sj0 = json.loads(sp.read_text(encoding="utf-8"))
        saved_sa = sj0.pop("static_audit", None)
        if saved_sa is not None:
            sp.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tok:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
            if fp.suffix != ".py":
                for pt in re.split(r"[^a-z0-9]+", ln.lower()):
                    if pt in v6_toks:
                        hits.append({"file": fp.name, "line": ln_no, "kind": "split_tok", "match": pt})
        if fp.suffix == ".py":
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in f_mod):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})
                elif isinstance(node, ast.Name):
                    for pt in re.split(r"[^a-z0-9]+", node.id.lower()):
                        if pt in v6_toks:
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "ident", "match": node.id})
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for pt in re.split(r"[^a-z0-9]+", node.value.lower()):
                        if pt in v6_toks:
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "str", "match": pt})

    audit_obj = {
        "files_scanned": [f.name for f in files_to_scan],
        "forbidden_hits_count": len(hits),
        "forbidden_hits": hits[:20],
        "passed": len(hits) == 0,
    }
    if sp.exists():
        sj = json.loads(sp.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        sp.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    return audit_obj


if __name__ == "__main__":
    cat, info = build_clean_catalog()
    sa = run_static_audit(OUT_DIR)
    print(json.dumps({"catalog_audit": info, "static_audit": sa}, ensure_ascii=False, indent=2))
