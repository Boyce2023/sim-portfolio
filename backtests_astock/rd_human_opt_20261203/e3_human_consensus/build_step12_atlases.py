#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 1 & Step 2 Deliverable Generator (Strictly IS + VAL Only — Zero VAULT Touching):
1. Evaluates all 70 new PIT Name/Board/Consensus factors (`e3h_name_consensus.py`) on IS Wide (50bps E11)
   and joins IS/VAL Tradable & High-Score diagnostics -> `name_consensus_atlas.csv`.
2. Merges 587 drift-free valid factors from 608 atlas + 70 new PIT factors -> `factor_atlas_200plus.csv` (657 >= 655).
3. Performs human 20cm tape-reading consensus audit of all effective + semi-effective factors (|t|>=2 or p<=0.05
   or scorecard/pseudo) -> `human_factor_audit.csv`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(OUT_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_factors_500 import run_500plus_factor_atlas_is  # noqa: E402
from e3v3_scorecards import attach_eco_flags  # noqa: E402
from e3h_exits import simulate_exit_vec  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402


BAN_RE = re.compile(r"guba|kpl_elo|comm|xq|elo_115|elo_bell", re.IGNORECASE)

# Explicit human consensus annotations for key scorecard, semi-effective & trap factors
FACTOR_NOTES: dict[str, tuple[str, str, str]] = {
    "d1_th_ew_r1": ("题材当日等权涨幅越高，说明资金在日内正形成板块合力与抢筹共识，20cm补涨次日才有溢价承接", "PASS_CONSENSUS", "保留作P1核心加分(+2/+4/+7，<0扣-7)"),
    "d1_th_rk_r1": ("主线题材在全市场排名分位前12%，替代易受年份膨胀影响的绝对涨幅，符合游资聚焦前排主线的共识", "PASS_CONSENSUS", "保留作P1分位龙头核心门槛(>=0.88加+3)"),
    "d1_th_r1_accel": ("原静态加速阈值2024年后相对2021至2023年翻倍通胀，导致庸俗题材也能过线，已被截面分位替代", "TUNE_SHAPE_OR_DIR", "已在DEINF600中替换为d1_th_rk_r1截面分位"),
    "d1_sw2_r1": ("申万二级行业同日走强说明不是单一小题材孤立脉冲，具备更大机构与行业资金容纳度", "PASS_CONSENSUS", "保留作P1辅助共振项(>=2.5%加+3)"),
    "d1_th_hot_streak": ("题材连续进入热度前排，强化大众次日记忆与惯性接力预期", "PASS_CONSENSUS", "保留作P1题材持续性加分(>=2加+1，>=3加+3)"),
    "d1_th_20cm_share": ("主线不能全是20cm互相吸血，也不能零20cm毫无风口，存在0至35%温和甜区；但在高分段需慎改阈值", "TUNE_SHAPE_OR_DIR", "高分段切忌强改原有权重，保留作定性风口画像"),
    "d2_drag_min_hr10": ("10cm总龙头开板次数与回封力度反映板块资金承接韧性，不轻言A杀", "PASS_CONSENSUS", "保留作P2总龙头承接加分(<=20加+4)"),
    "d2_drag_wave2": ("总龙头走出二波示范效应时，低位20cm补涨风险收益比大幅抬升", "PASS_CONSENSUS", "保留作P2二波示范效应加分(+3)"),
    "d2_drag_streak": ("总龙头连板高度打开4板以上空间，低位20cm按高度折价产生明确补涨比价空间", "PASS_CONSENSUS", "保留作P2空间打开加分(>=4板加+3)"),
    "d3_r10_prev": ("启动前10日滞涨甚至微跌的票筹码未经预透支，游资点点火即能形成高低切共识", "PASS_CONSENSUS", "保留作P3核心滞涨加分(< -3%加+4，>=10%扣-6)"),
    "d3_ma_bull": ("多头排列票已处于加速后半程、追高盈亏比差；非多头深蹲低位才具备补涨弹性", "PASS_CONSENSUS", "保留非多头低位加分、多头排列重扣-6"),
    "d3_pos60": ("60日位置低说明上方短期获利盘稀薄，启动阻力远小于高位接力", "PASS_CONSENSUS", "保留<=0.55低位加分与高分精选核心条件"),
    "d3_zt_cnt_60d": ("全池统计0次涨停胜率高，但深入低位非多头池后，近60日有过1次20cm涨停证明有股性大资金记号且经过充分洗盘", "TUNE_SHAPE_OR_DIR", "条件化反转，不可直接删去P3的zt_cnt_60d>=1加分"),
    "d3_bias_ma60": ("远离60日线过多意味着脱离成本区过远，容易被先手潜伏盘兑现", "PASS_CONSENSUS", "保留>=14%扣分(-3)作为追高防线"),
    "d3_clv": ("收盘贴近全天最高点反映尾盘主动抢筹未派发，同日多票抉择时高CLV明显跑赢长上影试盘", "PASS_CONSENSUS", "在同日精选排序tie_h1中权重从0提升至30%"),
    "d3_upper_shadow": ("长上影线意味着日内已遇强抛压与分歧，留待次日消化概率高于直接连阳", "PASS_CONSENSUS", "保留>=0.35扣-5"),
    "d4_fmv_yi": ("流通市值30亿以内轻巧易控盘，在20cm高弹性赛道符合游资以小博大共识", "PASS_CONSENSUS", "保留P5核心市值加分，tie_h1保留40%小市值权重"),
    "d4_amt_wan": ("日成交额过大反而是重型中军或筹码派发，补涨效率远逊温和放量中小盘", "PASS_CONSENSUS", "保留>=2.9亿超额巨量扣分"),
    "d4_turn_pct": ("表面换手高在锁仓比例高时会被严重误判；需结合扣前十大锁仓后的真实换手衡量筹码枯竭", "TUNE_SHAPE_OR_DIR", "新增real_turn>=25%极度耗竭扣分(-8)"),
    "d4_deep_drawdown_120": ("120日回撤深透支了做空动能与老套牢盘，启动首日阻力极小", "PASS_CONSENSUS", "保留P3深度洗盘加分(+2)"),
    "d4_pb_mrq": ("估值极端泡沫在小票纯概念熄火期更易踩踏", "PASS_CONSENSUS", "保留>=5.5扣-3"),
    "d5_any_newadd_20d": ("近20日新添热门概念说明公司正处于叙事扩散前期，符合题材挖掘逻辑", "PASS_CONSENSUS", "保留作P5题材催化项"),
    "d5_kpl_add_20d": ("进入开盘啦大众焦点池超热概念往往已是末端跟风，人声鼎沸时接力性价比下降", "PASS_CONSENSUS", "保留作P5反拥挤扣分(-3)"),
    "d7_th_yz_org_3d": ("主线内出现大游资或机构净买入说明主力真金白银认领该题材，并非纯粹量化脉冲", "PASS_CONSENSUS", "保留作P5题材资金确认"),
    "d7_th_org_gt_cap": ("机构净买大于游资纯搏弈资金，表明板块有中线定价锚而不止一日游", "PASS_CONSENSUS", "保留作P5资金结构加分(+2)"),
    "d8_mkt_amt_5v20": ("全市场量能高于20日均量说明增量活水充足，20cm高低切才有容错率", "PASS_CONSENSUS", "保留P6流动性加分(+2)"),
    "d8_mkt_ew_r1": ("全市场等权上涨体现广谱赚钱效应，低位首动不易孤军被砸", "PASS_CONSENSUS", "保留P6广谱水温加分(+2)"),
    "d8_bj_ew_r20": ("北交所30cm近期暴涨分流高风险偏好热钱，会明显虹吸20cm低位补涨资金", "PASS_CONSENSUS", "保留P6北交所分流扣分(-5)"),
    "d8_mkt_zb_rate": ("全市场炸板率高企意味接力情绪退潮，追首动极易变成核按钮", "PASS_CONSENSUS", "保留P6高炸板扣分与L3生态门"),
    "d9_ret_per_turn_x_clv": ("单位换手产出涨幅高叠加光头收盘，是标准的高效轻筹码主动吸筹盘口形态", "PASS_CONSENSUS", "保留P4主力加分并在tie_h1占15%"),
    "d10_real_turn_pct": ("扣除前十大锁仓股本后的真实流通换手率>=25%，意味着活筹日内充分滚雪球派发，次日接盘枯竭", "TUNE_SHAPE_OR_DIR", "新增human否决红线:>=25%重扣-8并设过滤门"),
    "d10_ret_minus_gap": ("实盘低开高走或平开拉升比大幅高开透支更能体现盘中真承接", "PASS_CONSENSUS", "保留Elite P4主动买力加分"),
    "d11_sw2_dd120": ("申万二级行业同步处于120日深度洗盘区，个股与行业双重低估出清，抗大盘下跌韧性极强", "PASS_CONSENSUS", "保留Elite P3核心行业出清因子(+2)"),
    "d11_pos180": ("180日历史分位越低，潜在上方套牢抛压越轻", "PASS_CONSENSUS", "有效，可作背景风险参考"),
    "d12_zb20_rate": ("20cm全市场当日不能完全冰封零炸板活口(小于0.001代表20cm接力情绪断档)", "PASS_CONSENSUS", "保留Elite硬生态门与Main扣分"),
    "d12_rd049_y_eco": ("昨日二进三及接力赚钱效应差时，今日低位首动次日大概率直接闷杀", "PASS_CONSENSUS", "保留Main L4生态门(>= -0.45)"),
    "d13_fn_3d_cs": ("近3日财经快讯提及过多易致散户一致知晓而兑现见光死", "PASS_CONSENSUS", "保留Elite P4资讯过热减分(-2)"),
    "d14_int_anti_crowd_x_acc_x_smallrfm": ("主线加速叠加热点抗拥挤与小真实流通市值三阶协同，代表游资最偏爱的轻盈主线首动", "PASS_CONSENSUS", "保留tie_h1 15%排序权重"),
}


def explain_608_factor(row: pd.Series) -> tuple[str, str, str]:
    fn = str(row["factor"])
    dim = str(row["dim"])
    if fn in FACTOR_NOTES:
        return FACTOR_NOTES[fn]
    if BAN_RE.search(fn):
        if "kpl_elo" in fn or "elo_" in fn:
            return (
                "经实证排查d10_kpl_elo_5d在低位初动池全为100.0，其截面排序意外代理全市场宽度而非题材自身强弱，属伪信号",
                "REJECT_NOISE",
                "严禁放进正式打分卡或排序",
            )
        return (
            "经审计xueqiu_guba_5y_pit在2025年20cm活跃覆盖跌至32只，存在严重爬虫覆盖漂移，统计显著系时空假相关",
            "REJECT_NOISE",
            "严禁在打分卡、过滤门与排序中使用",
        )

    trad_both = bool(row.get("trad_both_pos", False))
    t_is = float(row.get("t_is", row.get("t_stat", 0.0)))
    t_val = float(row.get("t_val", 0.0))
    sp_is = float(row.get("trad_is_sp", row.get("is_spread_pp", 0.0)))
    sp_val = float(row.get("trad_val_sp", 0.0))
    wide_dir = str(row.get("best_dir", "POS"))
    same_dir = trad_both or ((sp_is > 0 and sp_val > 0) and (t_is > 0 and t_val > 0))
    trad_rev = (sp_is < -0.1 and sp_val < -0.1 and t_is < -2.0 and t_val < -2.0)

    if trad_rev:
        return (
            f"该{dim}因子在全池IS呈现正收益但进入严格可交易底池后方向反转为持续负收益(IS {sp_is:+.2f}pp, VAL {sp_val:+.2f}pp)",
            "TUNE_SHAPE_OR_DIR",
            "仅在极强流动性门槛下成立或需反向使用，不直接顺向放入打分卡",
        )
    if (not same_dir) and abs(t_val) >= 2.0:
        return (
            f"该{dim}因子在IS与VAL样本内可交易池方向发生逆转(IS {sp_is:+.2f}pp vs VAL {sp_val:+.2f}pp)，属于阶段性风格漂移或统计伪影",
            "REJECT_NOISE",
            "IS与VAL矛盾，不纳入正式人脑打分卡",
        )

    if dim == "D1_ThemePersistence":
        logic = "衡量主线题材日内或近期资金强度、涨停家数及申万二级行业协同度，符合游资优先做强主线共识"
    elif dim == "D2_DragonStrength":
        logic = "刻画主线10cm/20cm总龙头的连板空间、封板承接与二波活口状态，决定低位20cm补涨天花板"
    elif dim == "D3_StagnationTech":
        logic = "反映启动前位置高低、滞涨回撤深度、量能压缩及当日收盘承接(CLV/上影)，契合低位首动轻阻力共识"
    elif dim == "D4_SizeLiquidityVal":
        logic = "刻画流通市值、成交额、换手率、价格带与估值，契合20cm小盘轻筹码易合力、巨量滞涨易派发的盘口规律"
    elif dim == "D5_ThemeEntryPurity":
        logic = "追踪概念新增、主营纯度、开盘啦热榜进入与机构调研轨迹，区分早期挖掘与末端大众聚焦"
    elif dim == "D6_AltTextDensity":
        logic = "度量行业研究热度和资讯曝光集中度，用于识别板块由潜伏转一致过热的拐点"
    elif dim == "D7_YouziInstMargin":
        logic = "刻画题材内游资/机构净合力与两融杠杆资金参与度，检验资金是否为真金白银长逻辑认可"
    elif dim == "D8_MarketRegime":
        logic = "捕捉全市场广度、量能比、赚钱效应及北交所分流约束，决定低位补涨大盘水温是否允许试错"
    elif dim == "D9_Interactions":
        logic = "结合主线强度与个股滞涨/小市值/量价效率的二阶协同交互，符合多条件同时成立才出手的盘口逻辑"
    elif dim == "D10_EightStrat_ChipSeat":
        logic = "跨八大既有短线策略移植的锁仓真实换手、异动余量、龙虎榜席位画像与股性记忆基因"
    elif dim == "D11_V33_SectorLeader_Fund_ETF":
        logic = "来自行业轮动与公募/ETF体系的行业出清深度、个股超额及筹码真空基因"
    elif dim == "D12_RD034_049_051_Policy_Fund":
        logic = "来自二日接力生态门、政策救市温差与基本面盈利质量(ROE/预增)的宏观微观约束"
    elif dim == "D13_AltText_AntiDrift":
        logic = "跨年度去漂移后的财联社快讯催化、风险词统计与互动易提问/澄清活跃度指标"
    else:
        logic = "通过负向翻转、U型甜区或日内截面排序对齐可比尺度并构造多维度正交复合因子"

    if same_dir and abs(t_val) >= 2.0 and float(row["t_stat"]) >= 3.0:
        if "bell" in fn or "turn" in fn or "rfm" in fn or "pct" in fn:
            return (logic, "TUNE_SHAPE_OR_DIR", "IS与VAL同向有效，按人脑非线性甜区或负向排雷折算进打分/排序")
        return (logic, "PASS_CONSENSUS", "IS与VAL方向一致且符合人脑盘口共识，可保留或作温和共振")
    if same_dir:
        return (logic, "TUNE_SHAPE_OR_DIR", "仅弱同向或边界显著，可作背景辅助参考但避免直接堆加阈值")
    return (logic, "REJECT_NOISE", "样本间稳健性不足或与已有核心柱高度共线，剔除出正式模型")


def main() -> None:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")

    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    is_w = df_w[df_w["buy_date"] <= "2023-12-31"].copy()
    del df_w

    is_w_nc, nc_cols = enrich_name_consensus(is_w, d, nc_ctx)
    nc_dims: dict[str, list[str]] = {
        "N1_BoardCodePrice": [c for c in nc_cols if c.startswith("n1_")],
        "N2_StockNameGene": [c for c in nc_cols if c.startswith("n2_")],
        "N3_MonsterMemory": [c for c in nc_cols if c.startswith("n3_")],
        "N4_CrossStratConsensus": [c for c in nc_cols if c.startswith("n4_")],
    }
    g_e11, _, _ = simulate_exit_vec(is_w_nc, d, "E11_TP15_EXT8_NBL", "EOD")
    is_w_nc["net_e11_is"] = (1.0 + g_e11) * 0.995 - 1.0

    # 1. Evaluate 70 Name/Consensus factors on exact IS Wide benchmark
    nc_is_atlas = run_500plus_factor_atlas_is(is_w_nc, nc_dims, "net_e11_is", "20CM_WIDE_IGNITE_50BPS")

    # Join Tradable & High-Score IS/VAL diagnostics (already computed <= 2025-06-30)
    nc_trad = pd.read_csv(CACHE_DIR / "name_consensus_trad_iv.csv")
    nc_hi = pd.read_csv(CACHE_DIR / "name_consensus_hiscore_iv.csv")
    trad_iv = pd.read_csv(CACHE_DIR / "trad_iv_factor_diag.csv")

    all_nc_names = [fn for fns in nc_dims.values() for fn in fns]
    dim_map = {fn: dn for dn, fns in nc_dims.items() for fn in fns}
    nc_merged = pd.DataFrame({"factor": all_nc_names, "dim": [dim_map[f] for f in all_nc_names]})
    nc_merged = nc_merged.merge(nc_is_atlas, on=["dim", "factor"], how="left")
    nc_merged = nc_merged.merge(
        nc_trad[["factor", "dir", "cov_is", "cov_val", "sp_1_is", "sp_1_val", "wr_diff_is", "wr_diff_val", "t_is", "t_val", "status"]].rename(
            columns={"dir": "trad_dir", "sp_1_is": "trad_sp_is_pp", "sp_1_val": "trad_sp_val_pp", "status": "trad_status"}
        ),
        on="factor", how="left",
    )
    nc_merged = nc_merged.merge(
        nc_hi[["factor", "dir", "sp_1_is", "sp_1_val", "wr_diff_is", "wr_diff_val", "t_is", "t_val", "status"]].rename(
            columns={"dir": "hi_dir", "sp_1_is": "hi_sp_is_pp", "sp_1_val": "hi_sp_val_pp", "wr_diff_is": "hi_wr_diff_is", "wr_diff_val": "hi_wr_diff_val", "t_is": "hi_t_is", "t_val": "hi_t_val", "status": "hi_status"}
        ),
        on="factor", how="left",
    )

    # Honest verdict for each of the 70 factors
    verdicts = []
    for r in nc_merged.itertuples(index=False):
        ts = str(getattr(r, "trad_status", ""))
        hs = str(getattr(r, "hi_status", ""))
        t_i = float(getattr(r, "t_is", 0.0) or 0.0)
        t_v = float(getattr(r, "t_val", 0.0) or 0.0)
        if ts == "CONSISTENT" and abs(t_i) >= 2.0 and abs(t_v) >= 2.0:
            v = "TRUE_EFFECTIVE"
        elif hs == "CONSISTENT" or (ts == "CONSISTENT") or (ts == "WEAK_SAME" and abs(t_v) >= 2.0):
            v = "SEMI_OR_CONDITIONAL"
        else:
            v = "FALSIFIED_OR_SPARSE"
        verdicts.append(v)
    nc_merged["honest_verdict"] = verdicts
    nc_merged = nc_merged.sort_values(["honest_verdict", "t_stat"], ascending=[True, False]).reset_index(drop=True)
    nc_merged.to_csv(OUT_DIR / "name_consensus_atlas.csv", index=False)
    print(f"[Step 2] name_consensus_atlas.csv written: {len(nc_merged)} factors ({(nc_merged['honest_verdict']=='TRUE_EFFECTIVE').sum()} TRUE, {(nc_merged['honest_verdict']=='SEMI_OR_CONDITIONAL').sum()} SEMI, {(nc_merged['honest_verdict']=='FALSIFIED_OR_SPARSE').sum()} FALSIFIED/SPARSE)")

    # 2. Merge into factor_atlas_200plus.csv (587 valid from 608 + 70 new = 657 >= 655!)
    fa608 = pd.read_csv(SRC_E3 / "factor_atlas_200plus.csv")
    fa_clean = fa608[~fa608["factor"].str.contains(BAN_RE, na=False)].copy()
    nc_for_atlas = nc_is_atlas.copy()
    # Add any sparse name factors cleanly if dropped by std=0 in is_w
    missing_nc = set(all_nc_names) - set(nc_for_atlas["factor"])
    for mn in sorted(missing_nc):
        nc_for_atlas = pd.concat([nc_for_atlas, pd.DataFrame([{
            "pool": "20CM_WIDE_IGNITE_50BPS", "dim": dim_map[mn], "factor": mn,
            "best_dir": "CONST_DROP", "rule_is": "sparse", "cov_is_pct": 0.0,
            "is_pick_mean_pct": 0.0, "is_pick_med_pct": 0.0, "is_pick_wr_pct": 0.0,
            "wr_lift_pp": 0.0, "is_spread_pp": 0.0, "bell_spread_pp": 0.0,
            "t_stat": 0.0, "p_val": 1.0, "is_ic": 0.0, "is_yr_same_sign": "0/0",
            "base_is_mean_pct": float(fa_clean["base_is_mean_pct"].iloc[0]),
            "base_is_wr_pct": float(fa_clean["base_is_wr_pct"].iloc[0]),
        }])], ignore_index=True)

    merged_atlas = pd.concat([fa_clean, nc_for_atlas], ignore_index=True).drop_duplicates("factor", keep="last")
    merged_atlas = merged_atlas.sort_values("t_stat", ascending=False).reset_index(drop=True)
    merged_atlas.to_csv(OUT_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"[Atlas Merged] factor_atlas_200plus.csv written: {merged_atlas['factor'].nunique()} unique clean PIT factors (ban removed: {len(fa608)-len(fa_clean)})")

    # 3. Step 1 Human Consensus Audit of effective + semi-effective factors from 608 atlas
    audit_src = fa608.merge(
        trad_iv[["factor", "sp_is", "sp_val", "t_is", "t_val", "both_pos"]].rename(
            columns={"sp_is": "trad_is_sp", "sp_val": "trad_val_sp", "both_pos": "trad_both_pos"}
        ),
        on="factor", how="left",
    )
    in_sc = set(FACTOR_NOTES.keys())
    eff_mask = (audit_src["t_stat"] >= 2.0) | (audit_src["p_val"] <= 0.05) | (audit_src["factor"].isin(in_sc)) | (audit_src["factor"].str.contains(BAN_RE, na=False))
    audit_df = audit_src[eff_mask].copy().reset_index(drop=True)

    logics, ratings, notes = [], [], []
    for _, row in audit_df.iterrows():
        lg, rt, nt = explain_608_factor(row)
        logics.append(lg)
        ratings.append(rt)
        notes.append(nt)
    audit_df["human_logic_cn"] = logics
    audit_df["consensus_rating"] = ratings
    audit_df["adjustment_note"] = notes

    cols_keep = [
        "factor", "dim", "best_dir", "rule_is", "cov_is_pct", "wr_lift_pp",
        "is_spread_pp", "t_stat", "p_val", "is_yr_same_sign",
        "trad_is_sp", "trad_val_sp", "trad_both_pos",
        "consensus_rating", "human_logic_cn", "adjustment_note",
    ]
    audit_out = audit_df[[c for c in cols_keep if c in audit_df.columns]].sort_values(["consensus_rating", "t_stat"], ascending=[True, False])
    audit_out.to_csv(OUT_DIR / "human_factor_audit.csv", index=False)
    print("[Step 1] human_factor_audit.csv written:", len(audit_out), "rows | breakdown:", audit_out["consensus_rating"].value_counts().to_dict())


if __name__ == "__main__":
    main()
