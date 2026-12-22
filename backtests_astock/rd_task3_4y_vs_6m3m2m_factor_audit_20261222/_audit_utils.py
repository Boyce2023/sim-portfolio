#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_utils.py — Shared constants, sign-verified oriented metrics & plain-Chinese labels."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = Path(__file__).resolve().parent
RAW = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache"
S62 = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"

SD_L4 = 6.324420882616706
SD_L2 = 5.979453827899261
SD_L1 = 6.102494720850167

# Complete plain-Chinese factor labels verified from live strategy scripts
CN_LABELS: dict[tuple[str, str], str] = {
    # s_1to2 (34 active + 2 S4.4 removed)
    ("s_1to2", "f_sp_rk_c"): "题材热度排名靠前加分(1/2/3名+28/16/8)",
    ("s_1to2", "f_sp_p_sz"): "同题材涨停家数梯队加分(>=4家+18/<2家-15)",
    ("s_1to2", "f_sp_new_spark"): "题材新词/首板自身新词/新火苗加分",
    ("s_1to2", "f_sp_nh_ma"): "硬公告/并购重组催化加分(+18)",
    ("s_1to2", "f_sp_tech_gap"): "硬科技标签或节后/停歇间距>=20日加分",
    ("s_1to2", "f_sp_tscore"): "题材综合强度分溢价(超100分部分)",
    ("s_1to2", "f_sp_selo_base"): "个股历史连板Elo基础分(偏离100分)",
    ("s_1to2", "f_sp_gran"): "细分先锋词或子集群颗粒度加分(+15)",
    ("s_1to2", "f_sp_selo_ext"): "个股Elo极值加成(>=105加10/<=95扣10)",
    ("s_1to2", "f_sp_monday"): "周一开盘效应加分(+10)",
    ("s_1to2", "f_sp_outsider"): "硬科技纯外行无并购扣分(-20)",
    ("s_1to2", "f_sq_mcap"): "流通市值偏好(60至155亿+28/<35亿-20)",
    ("s_1to2", "f_sq_amt"): "首板成交额黄金带(2.2至15亿+18/<1.8亿-25)",
    ("s_1to2", "f_sq_pos_blk"): "首板前20/60日超跌与N型低位复合块(clean_brk60替代)",
    ("s_1to2", "f_sq_d0_pct"): "首板前一日涨幅越弱越高(<= -1%+25/>+3%-35)",
    ("s_1to2", "f_sq_r10"): "首板前10日涨幅克制(<=5%+15/>18%-35)",
    ("s_1to2", "f_sq_to"): "首板换手率偏好(<=9%+15/>18%-25)",
    ("s_1to2", "f_sq_vr"): "首板量比克制(<=1.75+15/>2.3-15)",
    ("s_1to2", "f_sq_mkt_sr"): "全市场首板封板率逆向(偏低<64%+18/过热>=72%-25)",
    ("s_1to2", "f_sq_mkt_dtc"): "全市场跌停家数少(<=6家+12/>=15家-15)",
    ("s_1to2", "f_sq_mkt_ztc"): "全市场涨停家数活跃(>=45家+12/<35家-18)",
    ("s_1to2", "f_auc_rk_bon"): "竞价涨幅在同题材排名前列加分",
    ("s_1to2", "f_auc_mkt_rk"): "竞价涨幅在全市场首板排名前列加分",
    ("s_1to2", "f_auc_lead"): "竞价相对题材队友领先身位加分",
    ("s_1to2", "f_auc_plate_yz"): "同题材09:25有一字板助攻加分(+10)",
    ("s_1to2", "f_auc_opct_band"): "竞价高开处于甜区涨幅带加分",
    ("s_1to2", "f_q_pen"): "量价筹码质量惩罚项",
    ("s_1to2", "f_d_ov"): "隔夜/前日过热溢价扣分",
    ("s_1to2", "f_bon_tp_ht"): "首板10:30前1次开板硬换手紧封加5",
    ("s_1to2", "f_yizi_gran"): "一字板密度与颗粒度惩罚项",
    ("s_1to2", "f_v18_cap"): "V18高价/市值偏大扣分",
    ("s_1to2", "f_v18_t3"): "V18近3日情绪连板异常扣分",
    ("s_1to2", "f_v18_climax"): "V18板块/个股高潮透支扣分",
    ("s_1to2", "f_v20_fb20"): "V20首板20日位置偏高扣分",
    # s_2to3 (19 active)
    ("s_2to3", "f_P1_1"): "主线离散度(非过热拥挤主线加减分)",
    ("s_2to3", "f_P1_2"): "同题材二板晋级分歧加分",
    ("s_2to3", "f_P1_3"): "市场连板高度压制缓解加分",
    ("s_2to3", "f_P2_1"): "板块近几日温热承接加减分",
    ("s_2to3", "f_P2_2"): "情绪极寒后破冰加分",
    ("s_2to3", "f_P2_4"): "同板块更高连板老大哥压制扣分",
    ("s_2to3", "f_P3_1"): "雪球盘前高热拥挤扣分(暗牌避雷)",
    ("s_2to3", "f_P3_2"): "近期机构调研过热扣分",
    ("s_2to3", "f_P4_1"): "深水洗盘反包换手加分",
    ("s_2to3", "f_P4_2"): "弱封/早秒板区分加减分",
    ("s_2to3", "f_P4_3"): "启动前20日处于低位(<=0.40)加分(+6)",
    ("s_2to3", "f_P4_4"): "十大股东锁仓与真实换手匹配加减分",
    ("s_2to3", "f_P5_1"): "次日绿开承接加分",
    ("s_2to3", "f_U1"): "跨界硬科技概念加分(+4)",
    ("s_2to3", "f_U2"): "细分新词催化加分(+4)",
    ("s_2to3", "f_U3"): "退潮脉冲板块扣分(-8)",
    ("s_2to3", "f_U4"): "尾盘烂板扣分",
    ("s_2to3", "f_U5"): "首板一字未换手扣分(-6)",
    ("s_2to3", "f_ML_cold45"): "冷门低热度机器学习修正分",
    # s_3to4 (17 active)
    ("s_3to4", "f_T01_px20"): "20元以内低中价加8",
    ("s_3to4", "f_T02_maxb4"): "昨日最高板不超4板破局加8",
    ("s_3to4", "f_T03_zt35_85"): "涨停家数处于温热区(35至85)加5",
    ("s_3to4", "f_T04_fb_ho"): "同题材首板换手高开助攻加4",
    ("s_3to4", "f_T05_no_lh"): "龙虎榜零拉萨席位加4",
    ("s_3to4", "f_T06_elo115"): "题材历史高热度(Elo>=115)加3",
    ("s_3to4", "f_T07_no_3bdt"): "前日三板零跌停加3",
    ("s_3to4", "f_T08_to_gold"): "换手率黄金带加3",
    ("s_3to4", "f_T11_ex_reg"): "交易所重点监控期扣12",
    ("s_3to4", "f_T12_surf_yz"): "三板一日游游资买入扣12",
    ("s_3to4", "f_T13_not_top1"): "非同日可买三板竞价头名扣12",
    ("s_3to4", "f_T16_lock_bad"): "锁仓与自由流通盘双低扣10",
    ("s_3to4", "f_T19_fb_yz"): "同题材首板顶一字兑现扣7",
    ("s_3to4", "f_T22_3bdt2"): "前日三板多股跌停扣4",
    ("s_3to4", "f_T23_jan_may"): "1月年报预告或5月退潮窗扣4",
    ("s_3to4", "f_U02_xq4"): "雪球盘前2日讨论>=4帖过热扣15",
    ("s_3to4", "f_U01_pos20_s45"): "启动前20日箱体低位(<=0.50)加5",
    # s_4to5 (17 active)
    ("s_4to5", "f45_f49_chip"): "十大股东锁仓与真实流通盘结构(+8/+3/-8)",
    ("s_4to5", "f45_f58_headroom"): "10日100%异动空间充足(>=25%+6/>=22%+4)",
    ("s_4to5", "f45_status_lead"): "市场最高板身位(4板独领+5/5板+2/>=6板压制-5)",
    ("s_4to5", "f45_rival_open"): "同身位4板竞争者少且竞价第一(+6/+3/-5)",
    ("s_4to5", "f45_left_v34_sole"): "前日三进四82至89分独苗遗珠加5",
    ("s_4to5", "f45_left_held_34"): "前日持有三进四晋级延续加4",
    ("s_4to5", "f45_left_yizi_sweet"): "前日一字或高开买不到次日2%至6%甜区加3",
    ("s_4to5", "f45_lhb_inst_sell"): "龙虎榜机构净卖出超千万扣3",
    ("s_4to5", "f45_lhb_topyz_buy"): "龙虎榜顶级游资新进买入扣3",
    ("s_4to5", "f45_env_plate_3b"): "同板块存在3板跟风抢筹扣6",
    ("s_4to5", "f45_env_px_gt20"): "股价高于20元高价扣6",
    ("s_4to5", "f45_env_mkt_nuke"): "前日2板及以上有跌停核按钮扣3",
    ("s_4to5", "f45_env_f47_reb"): "近10日断板反包涨停率>=20%加6",
    ("s_4to5", "f45_env_dow_mon"): "周一或节后首日加6",
    ("s_4to5", "f45_env_dow_thufri"): "周四周五扣3",
    ("s_4to5", "f45_env_jan_may"): "1月或5月退潮窗扣6",
    ("s_4to5", "f45_lhb_quant_sell_s45"): "龙虎榜量化席位卖出扣2.5",
    # s_high (19 active + sweet_bonus)
    ("s_high", "f_brk_r10"): "断板前10日涨幅与突破结构加减分",
    ("s_high", "f_n_zt"): "昨日全市场涨停家数情绪档位(-10至+10)",
    ("s_high", "f_csi5"): "沪深300近5日涨跌幅环境(-10至+8)",
    ("s_high", "f_d1_op"): "D1断板日开盘强弱加分",
    ("s_high", "f_op2"): "二次高开承接加分",
    ("s_high", "f_d0_tight"): "D0零炸板高封板紧度加6",
    ("s_high", "f_pelo_dom"): "板块非过热(Elo<135)且非抱团独大加6",
    ("s_high", "f_lh1"): "D1龙虎榜拉萨席位数(0家+6/2家-10)",
    ("s_high", "f_in1"): "D1龙虎榜机构出逃席位扣6",
    ("s_high", "f_price"): "绝对股价偏好(<=20元+5/>35元-10)",
    ("s_high", "f_turn_boards"): "换手成龙连板数(>=4板+5/<=2板-5)",
    ("s_high", "f_deep_dip"): "D1跌停深水撬起加5",
    ("s_high", "f_lock_fmcap"): "十大股东锁仓或真流通>=45亿(+6/-6)",
    ("s_high", "f_kpl_hist"): "历史妖股记忆(1年/3年>=5板+6/+3)",
    ("s_high", "f_lh_heavy"): "D1拉萨买入占比>=20%重度散户化扣10",
    ("s_high", "f_net_pos"): "D1龙虎榜净买入为正扣5(防散户接盘)",
    ("s_high", "f_day_surf"): "D0一日游游资买入扣6",
    ("s_high", "f_early_seal"): "D0早盘封板偏早扣5(缩量不充分)",
    ("s_high", "f_tech"): "纯科技情绪标签扣4",
    ("s_high", "sweet_bonus"): "先锋甜区>=88分再加6分",
    # s_20cm_l1_lowopen
    ("s_20cm_l1_lowopen", "a_op"): "A支线竞价低开幅度(-4%甜区+11.5/高开>5%-8)",
    ("s_20cm_l1_lowopen", "a_sr"): "A支线首板封成比克制(封单越虚越高分)",
    ("s_20cm_l1_lowopen", "a_zt60"): "A支线近60日涨停股性活跃(>=2次+4/+6)",
    ("s_20cm_l1_lowopen", "a_yz20"): "A支线20cm一字板虹吸扣分(>=2家-10)",
    ("s_20cm_l1_lowopen", "k_mon_pts"): "题材5日资金确认流入加减分(-5至+6)",
    ("s_20cm_l1_lowopen", "d_p1"): "题材近5日活跃度与知识星球情绪修正",
    ("s_20cm_l1_lowopen", "d_p2_siph"): "10cm竞价一字板虹吸扣分",
    ("s_20cm_l1_lowopen", "b_demine"): "B支线(已死零权重)20cm一字扫雷扣分",
    ("s_20cm_l1_lowopen", "b_d10st"): "B支线(已死零权重)同题材10cm最高连板",
    ("s_20cm_l1_lowopen", "b_d10op"): "B支线(已死零权重)同题材10cm龙一竞价强弱",
    ("s_20cm_l1_lowopen", "b_pcnt"): "B支线(已死零权重)同题材09:25强势股家数拥挤度",
    ("s_20cm_l1_lowopen", "b_pr1"): "B支线(已死零权重)前一日涨幅甜区",
    ("s_20cm_l1_lowopen", "b_op"): "B支线(已死零权重)竞价涨幅甜区",
    ("s_20cm_l1_lowopen", "b_amt"): "B支线(已死零权重)20日成交占比",
    # s_20cm_l2_inst
    ("s_20cm_l2_inst", "sc_b_kpl_mon"): "题材5日资金流入确认加减分",
    ("s_20cm_l2_inst", "sc_b_kpl_spb"): "题材情绪螺旋退潮破位扣2",
    ("s_20cm_l2_inst", "sc_b_air"): "题材冷清无讨论却高开>1%扣2",
    ("s_20cm_l2_inst", "sc_c_micro"): "20cm微盘小市值扣分(前30%分位内)",
    ("s_20cm_l2_inst", "sc_c_op"): "竞价幅度甜区(-2%至+4%加分/超高开扣分)",
    ("s_20cm_l2_inst", "sc_d_old"): "历史股性(60日涨停+250日波段)加分",
    ("s_20cm_l2_inst", "sc_d_core"): "板块涨停家数×成交额排名核心度加分",
    ("s_20cm_l2_inst", "sc_d_inst"): "龙虎榜机构净买入金额加分",
    ("s_20cm_l2_inst", "sc_d_zsxq"): "知识星球讨论度×市值分位加分(口径问题恒0)",
    ("s_20cm_l2_inst", "d_p1"): "题材5日活跃度与情绪资金修正",
    ("s_20cm_l2_inst", "d_p2"): "同题材10cm连板家数与封成比助攻",
    ("s_20cm_l2_inst", "d_p3a"): "知识星球大V与讨论量复合加成",
    ("s_20cm_l2_inst", "d_quad1"): "市场第一象限共振加6",
    ("s_20cm_l2_inst", "d_nolead"): "无板块龙头支撑扣6",
    # s_20cm_l4_v11
    ("s_20cm_l4_v11", "f_op"): "竞价低开甜区(-7%至-3%+4/<-8%-10)",
    ("s_20cm_l4_v11", "f_rfm"): "真实自由流通盘<=20亿加4",
    ("s_20cm_l4_v11", "f_dist3"): "3日异动偏离余量>=10%加4",
    ("s_20cm_l4_v11", "f_zt60"): "近60日涨停>=2次股性活跃加5",
    ("s_20cm_l4_v11", "f_sr_s45"): "封成比过高扣分(>=10%扣2.5至5)",
    ("s_20cm_l4_v11", "f_inst"): "龙虎榜机构净买>0加5",
    ("s_20cm_l4_v11", "f_m10"): "昨日10cm涨停家数活跃加分(>55+4/>70+7)",
    ("s_20cm_l4_v11", "f_yz20_s45"): "20cm竞价一字板>=1/2家扣3/5",
    ("s_20cm_l4_v11", "f_mon"): "周一规避扣8",
    ("s_20cm_l4_v11", "p1_d"): "题材近5日活跃度与情绪资金修正",
    ("s_20cm_l4_v11", "b1_250"): "近250日脉冲A杀套牢次数(越大扣分越多,负向)",
    ("s_20cm_l4_v11", "b1_pen"): "近250日脉冲A杀套牢惩罚分(公式里为减项,负向)",
    ("s_20cm_l4_v11", "b2_trad"): "传统行业硬否决(有效池内恒0)",
    ("s_20cm_l4_v11", "delta_e02_s5"): "主业匹配度过低仅对Rank-1罚分",
}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.where(np.isfinite(pvals), pvals, 1.0).astype(float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, p[idx] * n / (rank_rev + 1))
        q[idx] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


def eval_oriented_window(contrib: np.ndarray, ret: np.ndarray) -> dict[str, Any]:
    """Evaluate strictly signed score contribution (+ = higher score contribution => higher return)."""
    ok = np.isfinite(contrib) & np.isfinite(ret)
    v, r = contrib[ok], ret[ok]
    n = len(v)
    if n < 3:
        return {"N": n, "act_N": 0, "min_side_N": 0, "act_pct": 0.0, "spread": np.nan, "ic": np.nan, "p": np.nan}
    nz = np.abs(v) > 1e-9
    uniq = np.unique(np.round(v, 5))
    if len(uniq) <= 1:
        return {"N": n, "act_N": int(nz.sum()), "min_side_N": 0, "act_pct": round(nz.mean() * 100.0, 1), "spread": np.nan, "ic": np.nan, "p": np.nan}

    ic_res = stats.spearmanr(v, r)
    ic, p_ic = float(ic_res.statistic), float(ic_res.pvalue)
    if len(uniq) == 2:
        hi_m = v > 0.5 * (uniq[0] + uniq[1])
        lo_m = ~hi_m
        act_n = int(nz.sum()) if (np.any(np.abs(uniq) < 1e-6)) else int(min(hi_m.sum(), lo_m.sum()))
    else:
        med = float(np.median(v))
        hi_m = v > med
        lo_m = v <= med
        if hi_m.sum() < 2:
            hi_m = v >= med
            lo_m = v < med
        act_n = int(nz.sum())
    hi_n, lo_n = int(hi_m.sum()), int(lo_m.sum())
    min_side = min(hi_n, lo_n)
    sp = float((r[hi_m].mean() - r[lo_m].mean()) * 100.0) if (hi_n >= 1 and lo_n >= 1) else np.nan
    if hi_n >= 2 and lo_n >= 2 and (np.std(r[hi_m]) > 1e-12 or np.std(r[lo_m]) > 1e-12):
        p_t = float(stats.ttest_ind(r[hi_m], r[lo_m], equal_var=False).pvalue)
    else:
        p_t = np.nan
    pv = p_t if np.isfinite(p_t) else p_ic
    return {
        "N": n, "act_N": act_n, "min_side_N": min_side, "act_pct": round(act_n / n * 100.0, 1),
        "spread": round(sp, 2) if np.isfinite(sp) else np.nan,
        "ic": round(ic, 3) if np.isfinite(ic) else np.nan,
        "p": round(pv, 4) if np.isfinite(pv) else np.nan,
    }


def ret80_to_120(r80: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + np.asarray(r80, dtype=float)) * (1.0 - 0.0120) / (1.0 - 0.0080) - 1.0
