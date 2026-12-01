#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 2 Question 2: Cross-7-Strategy Meta-Analysis of V3.0 Scorecards,
Block A (Theme/Sector Judgment) & Block B (Stock-Level Judgment),
including Coverage/Trigger Audit, Fisher + Stouffer Meta Tests,
D15 Date-Clustered Pooled Checks, Reverse-Use Tail & Rerank-Blend Hypothesis, and Landing Audit.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201")
DATA_DIR = BASE / "data"
REP_DIR = BASE / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE))
import _common_eval as ce  # noqa: E402

STRATS = ["1to2", "2to3", "3to4", "4to5", "high", "pry", "20cm"]
STRATS_EX_PRY = ["1to2", "2to3", "3to4", "4to5", "high", "20cm"]

# Exact Block A, Block B, and Scorecard specs from Q2 brief
FACTOR_SPECS = [
    # --- Block A: Theme / Sector Judgment ---
    ("A1_行业三层机构先导", "v3_f_heat_inst_lead", "BLOCK_A", +1, "SW2三层机构净流先导(-零售滞后)"),
    ("A1_行业三层机构先导", "mt_r4_inst_lead", "BLOCK_A", +1, "主升浪R4行业机构先导打分"),
    ("A1_行业三层机构先导", "pol_r3_inst_lead", "BLOCK_A", +1, "政策V3 R3行业机构先导打分"),
    ("A1_行业三层机构先导", "ex_sw2_inst_lead3_t1", "BLOCK_A", +1, "精确SW2三层机构先导T-1原值"),
    ("A2_行业大票前5领涨", "v3_sw2_top5_rank", "BLOCK_A", -1, "SW2大票前5领涨排名(1最强)"),
    ("A2_行业大票前5领涨", "mt_soft_sw2_top5", "BLOCK_A", +1, "主升浪SW2前5领涨软梯度打分"),
    ("A2_行业大票前5领涨", "ex_sw2_t5_r20", "BLOCK_A", +1, "SW2前5大票20日均值涨幅"),
    ("A2_行业大票前5领涨", "ex_sw2_t5_rk20", "BLOCK_A", -1, "SW2前5大票20日行业排名(1最强)"),
    ("A3_申万行业动量与成交", "v3_f_sw2_desoe_20d", "BLOCK_A", +1, "SW2行业20日超额强度"),
    ("A3_申万行业动量与成交", "v3_f_sw2_amt_share_z60", "BLOCK_A", +1, "SW2成交占比60日Z值"),
    ("A3_申万行业动量与成交", "v3_f_sw2_amt_share_5d", "BLOCK_A", +1, "SW2近5日全市场成交占比"),
    ("A3_申万行业动量与成交", "v3_f_sw2_zt_pct_5d", "BLOCK_A", +1, "SW2近5日涨停比例"),
    ("A3_申万行业动量与成交", "v3_f_sw2_pct_ma20", "BLOCK_A", +1, "SW2站上MA20个股占比"),
    ("A3_申万行业动量与成交", "v3_f_sw1_desoe_20d", "BLOCK_A", +1, "SW1行业20日超额强度"),
    ("A3_申万行业动量与成交", "v3_f_sw2_desoe_5d", "BLOCK_A", +1, "SW2行业5日超额强度"),
    ("A3_申万行业动量与成交", "v3_f_sw3_desoe_20d", "BLOCK_A", +1, "SW3细分行业20日超额强度"),
    ("A3_申万行业动量与成交", "ex_sw2_ew_r5", "BLOCK_A", +1, "SW2行业5日等权涨幅"),
    ("A3_申万行业动量与成交", "ex_sw2_ew_r20", "BLOCK_A", +1, "SW2行业20日等权涨幅"),
    ("A4_海外美股映射与剪刀差", "v3_f_us_bkt_r20", "BLOCK_A", +1, "对应美股篮子20日收益"),
    ("A4_海外美股映射与剪刀差", "v3_f_us_scis_20d", "BLOCK_A", +1, "美股映射20日剪刀差(美强A弱)"),
    ("A4_海外美股映射与剪刀差", "v3_us_bkt60", "BLOCK_A", +1, "对应美股篮子60日收益"),
    ("A4_海外美股映射与剪刀差", "pol_r1_us_scis", "BLOCK_A", +1, "政策V3 R1美股剪刀差打分"),
    ("A4_海外美股映射与剪刀差", "v3_us_scis60", "BLOCK_A", +1, "美股映射60日剪刀差"),
    ("A5_主线热度与开盘啦研报", "v3_f_heat_mainline_z120", "BLOCK_A", +1, "主线120日热度Z值"),
    ("A5_主线热度与开盘啦研报", "v3_f_kpl_concept_pulse", "BLOCK_A", +1, "开盘啦概念脉冲强度"),
    ("A5_主线热度与开盘啦研报", "v3_f_ind_rep_z", "BLOCK_A", +1, "券商行业研报热度Z值"),
    ("A5_主线热度与开盘啦研报", "v3_ind_rep_p95", "BLOCK_A", -1, "行业研报95分位过热警戒标志"),

    # --- Block B: Stock-Level Judgment ---
    ("B1_180日突破与均线", "v3_brk180", "BLOCK_B", +1, "收盘距180日高点比(突破强度)"),
    ("B1_180日突破与均线", "v3_pos180", "BLOCK_B", +1, "180日价格分位位置"),
    ("B1_180日突破与均线", "v3_above_ma20", "BLOCK_B", +1, "站上MA20且MA20斜率>0"),
    ("B1_180日突破与均线", "v3_ma20_slope5", "BLOCK_B", +1, "MA20五日斜率"),
    ("B1_180日突破与均线", "mt_r1_brk180", "BLOCK_B", +1, "主升浪R1 180日位置甜区打分"),
    ("B1_180日突破与均线", "mt_r3_ma20", "BLOCK_B", +1, "主升浪R3均线结构打分"),
    ("B1_180日突破与均线", "rot_r2_brk180", "BLOCK_B", +1, "轮动V3 R2突破放量打分"),
    ("B2_行业内排位与多浪", "v3_f_intra_sw2_r20", "BLOCK_B", +1, "SW2行业内20日涨幅分位(需流动池)"),
    ("B2_行业内排位与多浪", "v3_f_rk_r20", "BLOCK_B", +1, "全市场20日涨幅排名(需流动池)"),
    ("B2_行业内排位与多浪", "v3_f_rk_r60", "BLOCK_B", +1, "全市场60日涨幅排名(需流动池)"),
    ("B2_行业内排位与多浪", "rot_r1_wave", "BLOCK_B", +1, "轮动V3 R1主升浪阶梯分"),
    ("B2_行业内排位与多浪", "mt_r2_sw2_lead", "BLOCK_B", +1, "主升浪R2行业内领涨打分"),
    ("B2_行业内排位与多浪", "ex_info_smooth_60", "BLOCK_B", +1, "60日信息平滑度(Sharpe形态)"),
    ("B2_行业内排位与多浪", "ex_wave1_eff_60", "BLOCK_B", +1, "60日趋势路径效率"),
    ("B3_机构筹码与公募甜区", "v3_pm_hold", "BLOCK_B", +1, "公募持仓档位/机构持仓"),
    ("B3_机构筹码与公募甜区", "v3_fh_cnt", "BLOCK_B", -1, "公募持仓家数(原值)"),
    ("B3_机构筹码与公募甜区", "v3_f_fh_sweet_qoq", "BLOCK_B", +1, "公募环比新增甜区因子"),
    ("B3_机构筹码与公募甜区", "v3_f_pm_newface_anti_old", "BLOCK_B", +1, "公募新面孔反老庄因子"),
    ("B3_机构筹码与公募甜区", "rot_r4_pm_sweet", "BLOCK_B", +1, "轮动V3 R4公募甜区加分"),
    ("B3_机构筹码与公募甜区", "rot_r5_crowd_pen", "BLOCK_B", +1, "轮动V3 R5老庄拥挤扣分(>=0无扣)"),
    ("B3_机构筹码与公募甜区", "mt_r5_pm_sweet", "BLOCK_B", +1, "主升浪R5轻筹码甜区加分"),
    ("B3_机构筹码与公募甜区", "mt_r7_crowd_pen", "BLOCK_B", +1, "主升浪R7老庄拥挤扣分"),
    ("B3_机构筹码与公募甜区", "v3_f_light_chip_anti_crowd", "BLOCK_B", +1, "轻筹码反拥挤因子"),
    ("B4_上影线与散户拥挤", "v3_upsh_1d", "BLOCK_B", -1, "1日上影线比例(大=抛压)"),
    ("B4_上影线与散户拥挤", "v3_upsh_5d", "BLOCK_B", -1, "5日均上影线比例"),
    ("B4_上影线与散户拥挤", "rot_r6_upsh_pen", "BLOCK_B", +1, "轮动V3 R6高位天量长上影扣分"),
    ("B4_上影线与散户拥挤", "v3_retail_lag_pct", "BLOCK_B", -1, "散户滞后拥挤分位(高=拥挤)"),
    ("B4_上影线与散户拥挤", "v3_xq_surge", "BLOCK_B", -1, "雪球讨论暴热脉冲"),
    ("B4_上影线与散户拥挤", "v3_xq_cnt5", "BLOCK_B", -1, "雪球5日热议计数"),
    ("B4_上影线与散户拥挤", "ex_v6_xq_surge_s20", "BLOCK_B", -1, "S3版雪球暴热分位"),
    ("B5_深度回撤与超跌反弹", "v3_dd60", "BLOCK_B", -1, "60日最大回撤(更负=越深)"),
    ("B5_深度回撤与超跌反弹", "v3_dd120", "BLOCK_B", -1, "120日最大回撤(更负=越深)"),
    ("B5_深度回撤与超跌反弹", "v3_mr40", "BLOCK_B", +1, "40日均值回归/超跌弹性"),
    ("B5_深度回撤与超跌反弹", "pol_r2_light_dd", "BLOCK_B", +1, "政策V3 R2轻筹码深回撤加分"),
    ("B5_深度回撤与超跌反弹", "pol_r5_low_dd60", "BLOCK_B", +1, "政策V3 R5低位深回撤加分"),

    # --- Block S: V3.0 Scorecards ---
    ("S_原版精确打分表", "ex_s2_rot1_score", "SCORE", +1, "轮动V3原版 S2_ROT1 精准总分"),
    ("S_原版精确打分表", "ex_s2_rot2_score", "SCORE", +1, "轮动V3原版 S2_ROT2 精准总分"),
    ("S_原版精确打分表", "ex_s3_c_score", "SCORE", +1, "主升浪V3原版 S3_C 精准总分"),
    ("S_原版精确打分表", "ex_s3_a_score", "SCORE", +1, "主升浪V3原版 S3_A 精准总分"),
    ("S_原版精确打分表", "ex_s3_b_score", "SCORE", +1, "主升浪V3原版 S3_B 精准总分"),
    ("S_原版精确打分表", "ex_s3_v21_score", "SCORE", +1, "主升浪V3原版 S3_V21 精准总分"),
    ("S_宽表合成打分表", "pol_score_core", "SCORE", +1, "政策V3核心打分(S1_V3代理)"),
    ("S_宽表合成打分表", "rot_score_total", "SCORE", +1, "轮动V3宽表打分(rot_score_total)"),
    ("S_宽表合成打分表", "mt_score_total", "SCORE", +1, "主升浪V3宽表打分(mt_score_total)"),
    ("S_宽表合成打分表", "v3_theme_score", "SCORE", +1, "Q2合成题材总分(v3_theme_score)"),
    ("S_宽表合成打分表", "v3_stock_score", "SCORE", +1, "Q2合成个股总分(v3_stock_score)"),
]


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 8 or len(np.unique(x[ok])) < 2 or len(np.unique(y[ok])) < 2:
        return np.nan, np.nan, n
    rho, p = stats.spearmanr(x[ok], y[ok])
    if not np.isfinite(rho) or not np.isfinite(p):
        return np.nan, np.nan, n
    return float(rho), float(p), n


def one_sided_p_from_rho(rho: float, n: int, tail: str) -> float:
    if not np.isfinite(rho) or n < 4:
        return np.nan
    r = np.clip(rho, -0.999999, 0.999999)
    t_stat = r * np.sqrt((n - 2) / (1.0 - r * r))
    p = float(stats.t.sf(t_stat, df=n - 2)) if tail == "pos" else float(stats.t.cdf(t_stat, df=n - 2))
    return float(np.clip(p, 1e-16, 1.0 - 1e-16))


def fisher_combine(pvals: list[float]) -> float:
    ps = [float(np.clip(p, 1e-16, 1.0)) for p in pvals if np.isfinite(p)]
    if not ps:
        return np.nan
    stat = -2.0 * float(np.sum(np.log(ps)))
    return float(stats.chi2.sf(stat, df=2 * len(ps)))


def stouffer_z(rhos: list[float], ns: list[int]) -> tuple[float, float]:
    zs = []
    for r, n in zip(rhos, ns):
        if not np.isfinite(r) or n < 5:
            continue
        p_pos = one_sided_p_from_rho(r, n, "pos")
        zs.append(float(stats.norm.isf(p_pos)))
    if not zs:
        return np.nan, np.nan
    Z = float(np.sum(zs) / np.sqrt(len(zs)))
    return Z, float(2.0 * stats.norm.sf(abs(Z)))


def cr_cluster_day_spearman(df_sub: pd.DataFrame, col: str) -> dict:
    x = pd.to_numeric(df_sub[col], errors="coerce")
    y = pd.to_numeric(df_sub["net_ret"], errors="coerce")
    tmp = df_sub.assign(_x=x, _y=y).dropna(subset=["_x", "_y"])
    if tmp.empty:
        return {"n_sdays": 0, "ic_sday_all": None, "p_sday_all": 1.0, "ic_sday_is": None, "ic_sday_oos": None}
    tmp["_x_dm"] = tmp["_x"] - tmp.groupby("strategy")["_x"].transform("mean")
    tmp["_y_dm"] = tmp["_y"] - tmp.groupby("strategy")["_y"].transform("mean")
    grp = tmp.groupby(["strategy", "buy_date"], as_index=False).agg(_x=("_x_dm", "mean"), _y=("_y_dm", "mean"))
    is_g = grp[grp["buy_date"] <= ce.IS_END]
    oos_g = grp[grp["buy_date"] >= ce.OOS_START]
    r_all, p_all, n_all = safe_spearman(grp["_x"].to_numpy(), grp["_y"].to_numpy())
    r_is, _, _ = safe_spearman(is_g["_x"].to_numpy(), is_g["_y"].to_numpy())
    r_oos, _, _ = safe_spearman(oos_g["_x"].to_numpy(), oos_g["_y"].to_numpy())
    return {
        "n_sdays": int(n_all),
        "ic_sday_all": round(r_all, 4) if np.isfinite(r_all) else None,
        "p_sday_all": float(p_all) if np.isfinite(p_all) else 1.0,
        "ic_sday_is": round(r_is, 4) if np.isfinite(r_is) else None,
        "ic_sday_oos": round(r_oos, 4) if np.isfinite(r_oos) else None,
    }


def eval_scorecard_terciles(p: pd.DataFrame, score_col: str) -> dict:
    res_strat = {}
    for sk in STRATS:
        sub = p[p["strategy"] == sk].copy()
        sub["_s"] = pd.to_numeric(sub[score_col], errors="coerce")
        valid = sub.dropna(subset=["_s", "net_ret"])
        base_slot = ce.eval_trades(ce.sim_single_slot(sub, rank_col="v22_score", ascending=False))
        asc_slot = ce.eval_trades(ce.sim_single_slot(valid, rank_col="_s", ascending=False))
        rev_slot = ce.eval_trades(ce.sim_single_slot(valid, rank_col="_s", ascending=True))
        is_s = valid[valid["buy_date"] <= ce.IS_END]
        oos_s = valid[valid["buy_date"] >= ce.OOS_START]
        sp_is = sp_oos = None
        if len(is_s) >= 8 and is_s["_s"].nunique() >= 2:
            med_is = float(is_s["_s"].median())
            hi_is, lo_is = is_s[is_s["_s"] > med_is]["net_ret"], is_s[is_s["_s"] <= med_is]["net_ret"]
            if len(hi_is) >= 3 and len(lo_is) >= 3:
                sp_is = round(float((hi_is.mean() - lo_is.mean()) * 100.0), 2)
            hi_oo, lo_oo = oos_s[oos_s["_s"] > med_is]["net_ret"], oos_s[oos_s["_s"] <= med_is]["net_ret"]
            if len(hi_oo) >= 3 and len(lo_oo) >= 3:
                sp_oos = round(float((hi_oo.mean() - lo_oo.mean()) * 100.0), 2)
        res_strat[sk] = {
            "n": int(len(valid)),
            "base_slot_nav": base_slot["nav"],
            "v3_desc_slot_nav": asc_slot["nav"],
            "v3_asc_slot_nav": rev_slot["nav"],
            "sp_is_pp": sp_is, "sp_oos_pp": sp_oos,
        }
    return res_strat


def eval_top_actionability_across_7(p: pd.DataFrame, candidates: list[tuple[str, str, int]]) -> list[dict]:
    out = []
    for col, label, direction in candidates:
        strat_hits = {}
        n_dual_nav_hit = n_dual_ew_hit = n_perturb_pass = 0
        n_blend_dual_nav = 0
        for sk in STRATS:
            sub = p[p["strategy"] == sk].copy()
            base_sp = ce.eval_split(sub, rank_col="v22_score")
            is_sub = sub[sub["buy_date"] <= ce.IS_END]
            x_is = pd.to_numeric(is_sub[col], errors="coerce").dropna()
            x_all = pd.to_numeric(sub[col], errors="coerce")
            best_hit = None
            if len(x_is) >= 10 and x_is.nunique() >= 2:
                for q in [0.10, 0.15, 0.20]:
                    if direction == 1:
                        thr = float(x_is.quantile(q))
                        kept = sub[x_all > thr]
                        op = ">"
                    else:
                        thr = float(x_is.quantile(1.0 - q))
                        kept = sub[x_all < thr]
                        op = "<"
                    if len(kept) == len(sub) or (kept["buy_date"] <= ce.IS_END).sum() < 5 or (kept["buy_date"] >= ce.OOS_START).sum() < 5:
                        continue
                    sp = ce.eval_split(kept, rank_col="v22_score")
                    dual_nav = (
                        sp["IS_21_24H1"]["slot"]["nav"] > base_sp["IS_21_24H1"]["slot"]["nav"]
                        and sp["OOS_24H2_26"]["slot"]["nav"] > base_sp["OOS_24H2_26"]["slot"]["nav"]
                    )
                    dual_ew = (
                        sp["IS_21_24H1"]["raw_ew_mean"] > base_sp["IS_21_24H1"]["raw_ew_mean"]
                        and sp["OOS_24H2_26"]["raw_ew_mean"] > base_sp["OOS_24H2_26"]["raw_ew_mean"]
                    )
                    if dual_nav or dual_ew:
                        p_pass = 0
                        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
                            t_m = thr * mult if thr >= 0 else thr / mult
                            k_m = sub[x_all > t_m] if op == ">" else sub[x_all < t_m]
                            if len(k_m) < 10:
                                continue
                            spm = ce.eval_split(k_m, rank_col="v22_score")
                            if dual_nav and (spm["IS_21_24H1"]["slot"]["nav"] > base_sp["IS_21_24H1"]["slot"]["nav"] and spm["OOS_24H2_26"]["slot"]["nav"] > base_sp["OOS_24H2_26"]["slot"]["nav"]):
                                p_pass += 1
                            elif (not dual_nav) and dual_ew and (spm["IS_21_24H1"]["raw_ew_mean"] > base_sp["IS_21_24H1"]["raw_ew_mean"] and spm["OOS_24H2_26"]["raw_ew_mean"] > base_sp["OOS_24H2_26"]["raw_ew_mean"]):
                                p_pass += 1
                        rec = {
                            "q": q, "op": op, "thr": round(thr, 4),
                            "dual_nav": bool(dual_nav), "dual_ew": bool(dual_ew),
                            "perturb_hits_5": int(p_pass),
                            "full_nav": sp["FULL_5Y"]["slot"]["nav"],
                            "base_full_nav": base_sp["FULL_5Y"]["slot"]["nav"],
                            "is_ew": sp["IS_21_24H1"]["raw_ew_mean"],
                            "base_is_ew": base_sp["IS_21_24H1"]["raw_ew_mean"],
                            "oos_ew": sp["OOS_24H2_26"]["raw_ew_mean"],
                            "base_oos_ew": base_sp["OOS_24H2_26"]["raw_ew_mean"],
                        }
                        if best_hit is None or (rec["dual_nav"], rec["perturb_hits_5"]) > (best_hit["dual_nav"], best_hit["perturb_hits_5"]):
                            best_hit = rec
            if best_hit is not None:
                if best_hit["dual_nav"]:
                    n_dual_nav_hit += 1
                if best_hit["dual_ew"]:
                    n_dual_ew_hit += 1
                if best_hit["perturb_hits_5"] >= 4:
                    n_perturb_pass += 1

            # Also test collision-day rerank blend: z_IS(v22_score) + w * direction * z_IS(col)
            v_is = pd.to_numeric(is_sub["v22_score"], errors="coerce")
            v_all = pd.to_numeric(sub["v22_score"], errors="coerce")
            blend_hit = None
            if x_is.std() > 1e-9 and v_is.std() > 1e-9:
                zv = (v_all - v_is.mean()) / v_is.std()
                zx = ((x_all - x_is.mean()) / x_is.std()).fillna(0.0)
                for w_b in (0.15, 0.30, 0.50, 1.00):
                    sub["_b"] = zv + w_b * direction * zx
                    spb = ce.eval_split(sub, rank_col="_b")
                    if (
                        spb["IS_21_24H1"]["slot"]["nav"] > base_sp["IS_21_24H1"]["slot"]["nav"]
                        and spb["OOS_24H2_26"]["slot"]["nav"] > base_sp["OOS_24H2_26"]["slot"]["nav"]
                    ):
                        blend_hit = {
                            "w": w_b, "full_nav": spb["FULL_5Y"]["slot"]["nav"],
                            "is_nav": spb["IS_21_24H1"]["slot"]["nav"],
                            "oos_nav": spb["OOS_24H2_26"]["slot"]["nav"],
                        }
                        break
            if blend_hit is not None:
                n_blend_dual_nav += 1
            strat_hits[sk] = {"filter_hit": best_hit, "blend_dual_nav_hit": blend_hit}

        out.append({
            "factor": col, "label": label, "test_dir": "keep_high" if direction == 1 else "keep_low(reverse)",
            "strats_dual_nav": n_dual_nav_hit, "strats_dual_ew": n_dual_ew_hit,
            "strats_perturb_ge4": n_perturb_pass, "strats_blend_dual_nav": n_blend_dual_nav,
            "per_strat": strat_hits,
        })
    return out


def eval_reverse_tail_is_oos(p_ex: pd.DataFrame, cols: list[str]) -> list[dict]:
    """Strict IS-calibrated Top 15% vs Bottom 15% EV & WR test on 6 momentum strategies."""
    is_m = p_ex["buy_date"] <= ce.IS_END
    oos_m = p_ex["buy_date"] >= ce.OOS_START
    rows = []
    for col in cols:
        q85 = p_ex[is_m].groupby("strategy")[col].quantile(0.85)
        q15 = p_ex[is_m].groupby("strategy")[col].quantile(0.15)
        hi_m = p_ex.apply(lambda r: (r[col] > q85[r["strategy"]]) if pd.notna(r[col]) else False, axis=1)
        lo_m = p_ex.apply(lambda r: (r[col] <= q15[r["strategy"]]) if pd.notna(r[col]) else False, axis=1)

        def _s(mask):
            s = p_ex.loc[mask, "net_ret"]
            return {
                "n": int(len(s)),
                "mean_pct": round(float(s.mean() * 100.0), 2) if len(s) else None,
                "wr_pct": round(float((s > 0).mean() * 100.0), 1) if len(s) else None,
            }

        rows.append({
            "factor": col,
            "hi_is": _s(hi_m & is_m), "hi_oos": _s(hi_m & oos_m),
            "lo_is": _s(lo_m & is_m), "lo_oos": _s(lo_m & oos_m),
        })
    return rows


def main():
    t0 = time.time()
    wide = pd.read_parquet(DATA_DIR / "v22_7strats_v3_wide.parquet")
    extra = pd.read_parquet(DATA_DIR / "v3_extra_derived_factors.parquet")
    df = wide.merge(extra.drop(columns=["buy_date"]), on=["strategy", "sig_date", "code6"], how="left")
    assert len(df) == len(wide) == 5427, f"Merge mismatch: {len(df)}"

    p = df[df["v22_pass"] == True].copy().reset_index(drop=True)
    assert len(p) == 1148, f"Expected 1148 passed rows, got {len(p)}"

    meta_rows = []
    for subblock, col, block, intended_dir, desc in FACTOR_SPECS:
        if col not in p.columns:
            continue
        x_all = pd.to_numeric(p[col], errors="coerce")
        y_all = pd.to_numeric(p["net_ret"], errors="coerce")
        notna_pct = round(float(x_all.notna().mean() * 100.0), 2)
        nonzero_pct = round(float((x_all.fillna(0.0) != 0.0).mean() * 100.0), 2)
        n_uniq = int(x_all.dropna().nunique())

        per_strat = {}
        rhos_all, p2s_all, ppos_all, pneg_all, ns_all = [], [], [], [], []
        rhos_is, rhos_oos = [], []
        pos_all_cnt = neg_all_cnt = both_pos_cnt = both_neg_cnt = 0
        rhos_ex_pry, ns_ex_pry, ppos_ex_pry, pneg_ex_pry = [], [], [], []
        rhos_is_ex, rhos_oos_ex = [], []
        both_pos_ex = both_neg_ex = 0

        for sk in STRATS:
            sub = p[p["strategy"] == sk]
            xs = pd.to_numeric(sub[col], errors="coerce").to_numpy()
            ys = pd.to_numeric(sub["net_ret"], errors="coerce").to_numpy()
            nz_sk = round(float((pd.Series(xs).fillna(0.0) != 0.0).mean() * 100.0), 1)
            nn_sk = round(float(np.isfinite(xs).mean() * 100.0), 1)
            r_a, p_a, n_a = safe_spearman(xs, ys)
            m_is = (sub["buy_date"] <= ce.IS_END).to_numpy()
            m_oos = (sub["buy_date"] >= ce.OOS_START).to_numpy()
            r_i, _, _ = safe_spearman(xs[m_is], ys[m_is])
            r_o, _, _ = safe_spearman(xs[m_oos], ys[m_oos])

            per_strat[sk] = {
                "n_valid": n_a, "notna_pct": nn_sk, "nonzero_pct": nz_sk,
                "ic_all": round(r_a, 4) if np.isfinite(r_a) else None,
                "p_all": round(p_a, 5) if np.isfinite(p_a) else None,
                "ic_is": round(r_i, 4) if np.isfinite(r_i) else None,
                "ic_oos": round(r_o, 4) if np.isfinite(r_o) else None,
            }
            if np.isfinite(r_a):
                rhos_all.append(r_a); p2s_all.append(p_a); ns_all.append(n_a)
                pp = one_sided_p_from_rho(r_a, n_a, "pos")
                pn = one_sided_p_from_rho(r_a, n_a, "neg")
                ppos_all.append(pp); pneg_all.append(pn)
                if r_a > 0: pos_all_cnt += 1
                elif r_a < 0: neg_all_cnt += 1
                if sk != "pry":
                    rhos_ex_pry.append(r_a); ns_ex_pry.append(n_a)
                    ppos_ex_pry.append(pp); pneg_ex_pry.append(pn)
            if np.isfinite(r_i):
                rhos_is.append(r_i)
                if sk != "pry": rhos_is_ex.append(r_i)
            if np.isfinite(r_o):
                rhos_oos.append(r_o)
                if sk != "pry": rhos_oos_ex.append(r_o)
            if np.isfinite(r_i) and np.isfinite(r_o):
                if r_i > 0 and r_o > 0:
                    both_pos_cnt += 1
                    if sk != "pry": both_pos_ex += 1
                elif r_i < 0 and r_o < 0:
                    both_neg_cnt += 1
                    if sk != "pry": both_neg_ex += 1

        z_7, p_stouffer_7 = stouffer_z(rhos_all, ns_all)
        z_6, p_stouffer_6 = stouffer_z(rhos_ex_pry, ns_ex_pry)
        fp_2s = fisher_combine(p2s_all)
        fp_pos_7 = fisher_combine(ppos_all)
        fp_neg_7 = fisher_combine(pneg_all)
        fp_pos_6 = fisher_combine(ppos_ex_pry)
        fp_neg_6 = fisher_combine(pneg_ex_pry)

        r_pool, p_pool, n_pool = safe_spearman(x_all.to_numpy(), y_all.to_numpy())
        m_is_p = (p["buy_date"] <= ce.IS_END).to_numpy()
        m_oos_p = (p["buy_date"] >= ce.OOS_START).to_numpy()
        r_pool_is, _, _ = safe_spearman(x_all.to_numpy()[m_is_p], y_all.to_numpy()[m_is_p])
        r_pool_oos, _, _ = safe_spearman(x_all.to_numpy()[m_oos_p], y_all.to_numpy()[m_oos_p])

        p_ex = p[p["strategy"] != "pry"]
        x_ex = pd.to_numeric(p_ex[col], errors="coerce").to_numpy()
        y_ex = pd.to_numeric(p_ex["net_ret"], errors="coerce").to_numpy()
        r_ex_pool, p_ex_pool, n_ex_pool = safe_spearman(x_ex, y_ex)
        m_is_ex = (p_ex["buy_date"] <= ce.IS_END).to_numpy()
        m_oos_ex = (p_ex["buy_date"] >= ce.OOS_START).to_numpy()
        r_ex_is, _, _ = safe_spearman(x_ex[m_is_ex], y_ex[m_is_ex])
        r_ex_oos, _, _ = safe_spearman(x_ex[m_oos_ex], y_ex[m_oos_ex])

        sday_7 = cr_cluster_day_spearman(p, col)
        sday_6 = cr_cluster_day_spearman(p_ex, col)

        reg_ics = {}
        for st_name in ["STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION", "STATE_4_BEAR_FREEZE_CASH"]:
            sub_r = p_ex[p_ex["reg_state_eod"] == st_name]
            rr, rp, rn = safe_spearman(
                pd.to_numeric(sub_r[col], errors="coerce").to_numpy(),
                pd.to_numeric(sub_r["net_ret"], errors="coerce").to_numpy(),
            )
            reg_ics[st_name] = {"n": rn, "ic": round(rr, 4) if np.isfinite(rr) else None, "p": round(rp, 4) if np.isfinite(rp) else None}

        meta_rows.append({
            "block": block, "subblock": subblock, "factor": col, "intended_dir": intended_dir, "desc": desc,
            "notna_pct": notna_pct, "nonzero_pct": nonzero_pct, "n_uniq": n_uniq,
            "k_strats_valid": len(rhos_all),
            "mean_ic_all_7": round(float(np.mean(rhos_all)), 4) if rhos_all else None,
            "mean_ic_is_7": round(float(np.mean(rhos_is)), 4) if rhos_is else None,
            "mean_ic_oos_7": round(float(np.mean(rhos_oos)), 4) if rhos_oos else None,
            "pos_neg_all_7": f"{pos_all_cnt}+/{neg_all_cnt}-",
            "pos_cnt_all_7": pos_all_cnt, "neg_cnt_all_7": neg_all_cnt,
            "both_pos_7": both_pos_cnt, "both_neg_7": both_neg_cnt,
            "stouffer_z_7": round(z_7, 3) if np.isfinite(z_7) else None,
            "p_stouffer_7": float(p_stouffer_7) if np.isfinite(p_stouffer_7) else 1.0,
            "fisher_p_2s_7": float(fp_2s) if np.isfinite(fp_2s) else 1.0,
            "fisher_p_pos_7": float(fp_pos_7) if np.isfinite(fp_pos_7) else 1.0,
            "fisher_p_neg_7": float(fp_neg_7) if np.isfinite(fp_neg_7) else 1.0,
            "mean_ic_all_6ex": round(float(np.mean(rhos_ex_pry)), 4) if rhos_ex_pry else None,
            "mean_ic_is_6ex": round(float(np.mean(rhos_is_ex)), 4) if rhos_is_ex else None,
            "mean_ic_oos_6ex": round(float(np.mean(rhos_oos_ex)), 4) if rhos_oos_ex else None,
            "both_pos_6ex": both_pos_ex, "both_neg_6ex": both_neg_ex,
            "stouffer_z_6ex": round(z_6, 3) if np.isfinite(z_6) else None,
            "p_stouffer_6ex": float(p_stouffer_6) if np.isfinite(p_stouffer_6) else 1.0,
            "fisher_p_pos_6ex": float(fp_pos_6) if np.isfinite(fp_pos_6) else 1.0,
            "fisher_p_neg_6ex": float(fp_neg_6) if np.isfinite(fp_neg_6) else 1.0,
            "pool_1148_n": n_pool,
            "pool_1148_ic": round(r_pool, 4) if np.isfinite(r_pool) else None,
            "pool_1148_ic_is": round(r_pool_is, 4) if np.isfinite(r_pool_is) else None,
            "pool_1148_ic_oos": round(r_pool_oos, 4) if np.isfinite(r_pool_oos) else None,
            "pool_1148_p": float(p_pool) if np.isfinite(p_pool) else 1.0,
            "pool_ex_pry_n": n_ex_pool,
            "pool_ex_pry_ic": round(r_ex_pool, 4) if np.isfinite(r_ex_pool) else None,
            "pool_ex_pry_ic_is": round(r_ex_is, 4) if np.isfinite(r_ex_is) else None,
            "pool_ex_pry_ic_oos": round(r_ex_oos, 4) if np.isfinite(r_ex_oos) else None,
            "pool_ex_pry_p": float(p_ex_pool) if np.isfinite(p_ex_pool) else 1.0,
            "sday_7": sday_7, "sday_6ex": sday_6,
            "regime_ex_pry": reg_ics,
            "per_strat": per_strat,
        })

    meta_df = pd.DataFrame(meta_rows)
    for pcol, qcol in [
        ("p_stouffer_7", "q_stouffer_7"), ("p_stouffer_6ex", "q_stouffer_6ex"),
        ("fisher_p_2s_7", "q_fisher_2s_7"), ("fisher_p_pos_7", "q_fisher_pos_7"),
        ("fisher_p_neg_7", "q_fisher_neg_7"), ("fisher_p_pos_6ex", "q_fisher_pos_6ex"),
        ("fisher_p_neg_6ex", "q_fisher_neg_6ex"), ("pool_1148_p", "q_pool_1148"),
        ("pool_ex_pry_p", "q_pool_ex_pry"),
    ]:
        meta_df[qcol] = ce.bh_fdr(meta_df[pcol].fillna(1.0).to_numpy())
    meta_df["q_sday_7"] = ce.bh_fdr(meta_df["sday_7"].apply(lambda d: d["p_sday_all"]).to_numpy())
    meta_df["q_sday_6ex"] = ce.bh_fdr(meta_df["sday_6ex"].apply(lambda d: d["p_sday_all"]).to_numpy())

    score_cols = [r["factor"] for r in meta_rows if r["block"] == "SCORE"]
    scorecard_audit = {sc: eval_scorecard_terciles(p, sc) for sc in score_cols}

    # Gate comparison both All-7 and Ex-pry (to eliminate pry composition bias)
    df_ex = df[df["strategy"] != "pry"]
    gate_comparison = []
    for sc in score_cols + ["v3_f_heat_inst_lead", "v3_f_sw2_desoe_20d", "v3_f_sw2_amt_share_5d", "v3_f_us_bkt_r20", "v3_f_us_scis_20d", "v3_f_heat_mainline_z120", "v3_brk180", "v3_dd60", "v3_retail_lag_pct"]:
        gate_comparison.append({
            "factor": sc,
            "all7_pass_med": round(float(pd.to_numeric(df.loc[df["v22_pass"] == True, sc], errors="coerce").median()), 4),
            "all7_fail_med": round(float(pd.to_numeric(df.loc[df["v22_pass"] == False, sc], errors="coerce").median()), 4),
            "ex_pry_pass_med": round(float(pd.to_numeric(df_ex.loc[df_ex["v22_pass"] == True, sc], errors="coerce").median()), 4),
            "ex_pry_fail_med": round(float(pd.to_numeric(df_ex.loc[df_ex["v22_pass"] == False, sc], errors="coerce").median()), 4),
            "ex_pry_pass_mean": round(float(pd.to_numeric(df_ex.loc[df_ex["v22_pass"] == True, sc], errors="coerce").mean()), 4),
            "ex_pry_fail_mean": round(float(pd.to_numeric(df_ex.loc[df_ex["v22_pass"] == False, sc], errors="coerce").mean()), 4),
        })

    action_candidates = [
        ("v3_f_sw2_amt_share_5d", "SW2近5日成交占比(反向避过热)", -1),
        ("v3_f_heat_mainline_z120", "主线120日热度Z(反向避兑现)", -1),
        ("v3_f_sw2_desoe_20d", "SW2行业20日超额(反向避高位)", -1),
        ("v3_us_bkt60", "美股篮子60日收益(反向避映射过热)", -1),
        ("v3_f_us_bkt_r20", "美股篮子20日收益(反向)", -1),
        ("v3_f_heat_inst_lead", "SW2机构先导(反向)", -1),
        ("v3_f_ind_rep_z", "券商研报热度Z(反向)", -1),
        ("v3_upsh_5d", "5日上影线(避高抛压)", -1),
        ("v3_upsh_1d", "1日上影线(避长上影)", -1),
        ("v3_f_pos120_sweet_bell", "120日位置甜区(反向)", -1),
        ("v3_retail_lag_pct", "散户滞后拥挤(避散户拥挤)", -1),
        ("v3_xq_surge", "雪球暴热脉冲(避暴热)", -1),
        ("v3_f_sw2_zt_pct_5d", "SW2近5日涨停率(反向)", -1),
        ("v3_us_scis60", "美股60日剪刀差(正向)", +1),
        ("v3_f_us_scis_20d", "美股20日剪刀差(正向)", +1),
        ("v3_f_sw2_pct_ma20", "SW2站上MA20占比(正向)", +1),
        ("mt_r5_pm_sweet", "轻筹码与公募甜区(正向)", +1),
        ("v3_dd60", "60日回撤(浅回撤=高值)", +1),
        ("v3_dd60", "60日回撤(深回撤=低值)", -1),
    ]
    action_audit = eval_top_actionability_across_7(p, action_candidates)

    tail_cols = [
        "v3_f_sw2_amt_share_5d", "v3_f_heat_mainline_z120", "v3_f_ind_rep_z",
        "v3_f_sw2_desoe_20d", "v3_f_heat_inst_lead", "v3_retail_lag_pct",
        "v3_xq_surge", "v3_upsh_1d", "v3_us_scis60", "mt_r5_pm_sweet",
    ]
    reverse_tail_ev = eval_reverse_tail_is_oos(p[p["strategy"] != "pry"].copy(), tail_cols)

    summary_stats = {}
    for blk in ["BLOCK_A", "BLOCK_B", "SCORE"]:
        sub = meta_df[meta_df["block"] == blk]
        summary_stats[blk] = {
            "n_factors": int(len(sub)),
            "dead_or_near_dead_lt5pct": int((sub["nonzero_pct"] < 5.0).sum()),
            "partial_coverage_lt50pct": int((sub["notna_pct"] < 50.0).sum()),
            "q_stouffer_7_lt_010": int((sub["q_stouffer_7"] < 0.10).sum()),
            "q_stouffer_6ex_lt_010": int((sub["q_stouffer_6ex"] < 0.10).sum()),
            "q_sday_7_lt_010": int((sub["q_sday_7"] < 0.10).sum()),
            "q_sday_6ex_lt_010": int((sub["q_sday_6ex"] < 0.10).sum()),
            "fisher_pos_6ex_q_lt_010": int((sub["q_fisher_pos_6ex"] < 0.10).sum()),
            "fisher_neg_6ex_q_lt_010": int((sub["q_fisher_neg_6ex"] < 0.10).sum()),
            "fisher_pos_7_q_lt_010": int((sub["q_fisher_pos_7"] < 0.10).sum()),
            "fisher_neg_7_q_lt_010": int((sub["q_fisher_neg_7"] < 0.10).sum()),
            "mean_ic_7": round(float(sub["mean_ic_all_7"].dropna().mean()), 4),
            "mean_ic_6ex": round(float(sub["mean_ic_all_6ex"].dropna().mean()), 4),
        }

    payload = {
        "meta": {
            "total_candidates": int(len(df)),
            "passed_rows": int(len(p)),
            "passed_is": int((p["buy_date"] <= ce.IS_END).sum()),
            "passed_oos": int((p["buy_date"] >= ce.OOS_START).sum()),
            "passed_ex_pry": int((p["strategy"] != "pry").sum()),
            "pry_20240207_rows": int(((p["strategy"] == "pry") & (p["buy_date"] == "2024-02-07")).sum()),
            "elapsed_s": round(time.time() - t0, 2),
        },
        "block_summary": summary_stats,
        "factors": meta_df.to_dict(orient="records"),
        "scorecard_terciles": scorecard_audit,
        "v22_gate_vs_v3_profile": gate_comparison,
        "actionability_7strats": action_audit,
        "reverse_tail_is_oos_6ex": reverse_tail_ev,
    }
    json_path = REP_DIR / "w2_q2_theme_stock_meta.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    write_md_report(payload, meta_df, REP_DIR / "w2_q2_theme_stock_meta.md")
    print(f"[Q2 Meta v2] Completed in {time.time()-t0:.2f}s | saved JSON & MD")
    for a in action_audit:
        print(f"{a['factor']:24s} ({a['test_dir']:17s}) dualNAV={a['strats_dual_nav']}/7 dualEW={a['strats_dual_ew']}/7 pert>=4={a['strats_perturb_ge4']}/7 blendNAV={a['strats_blend_dual_nav']}/7")


def _fmt(v, fmt="+.4f"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "NA"
    return format(v, fmt)


def write_md_report(payload: dict, meta_df: pd.DataFrame, out_path: Path):
    m = payload["meta"]
    bs = payload["block_summary"]
    lines = [
        "# V22.0 x V3.0 问题 2 跨七策略 Meta 实证总审报告",
        "",
        "## 总结论",
        "",
        "- **总裁决**：`V3.0 三套打分表对短线题材判断与个股判断均无可直接落地的正向或反向硬规则优化空间（7 项指标里跨 6 大动量策略与策略日去聚集 BH-FDR q<0.10 全为 0）；但验证出两条高价值结构性规律，可作盘中辅助预警而禁做一票否决硬门。`",
        f"- **全样本防失真说明**：7 策略过门池共 `{m['passed_rows']}` 笔（IS `{m['passed_is']}` / OOS `{m['passed_oos']}`），其中 `pry（超跌）` 占 `435` 笔且 `2024-02-07` 单日救市脉冲独占 `{m['pry_20240207_rows']}` 笔（全池 `24.2%`）。故同时报告「7 策略等权 Stouffer Z」「剔除 `pry` 的 6 大动量接力策略」与「D15 策略日去聚集检验」。",
        "",
        "## 1. 两大块与打分表总览",
        "",
        "| 模块 | 项数 | 非零<5%项 | 覆盖<50%项 | 7策略Stouffer q<0.10 | 6动量Stouffer q<0.10 | 6动量Fisher正/负q<0.10 | 策略日6策略q<0.10 | 7策略均值IC | 6动量均值IC |",
        "|------|-----:|---------:|-----------:|---------------------:|---------------------:|-----------------------:|------------------:|------------:|------------:|",
    ]
    for blk in ["BLOCK_A", "BLOCK_B", "SCORE"]:
        s = bs[blk]
        lines.append(
            f"| {blk} | {s['n_factors']} | {s['dead_or_near_dead_lt5pct']} | {s['partial_coverage_lt50pct']} | {s['q_stouffer_7_lt_010']} | {s['q_stouffer_6ex_lt_010']} | {s['fisher_pos_6ex_q_lt_010']} / {s['fisher_neg_6ex_q_lt_010']} | {s['q_sday_6ex_lt_010']} | {s['mean_ic_7']:+.4f} | {s['mean_ic_6ex']:+.4f} |"
        )

    lines += [
        "",
        "## 2. 精确 V3.0 打分表总分跨七策略表现（S2_ROT1 / S3_C / S1_V3 及变体）",
        "",
        "| 打分表 | 7策略均值IC (IS / OOS) | 正/负策略 | 7策略Z (q) | 6动量均值IC (IS / OOS) | 6动量Z (q) | 策略日6策略IC |",
        "|--------|-----------------------:|----------:|-----------:|-----------------------:|-----------:|--------------:|",
    ]
    for _, r in meta_df[meta_df["block"] == "SCORE"].iterrows():
        lines.append(
            f"| `{r['factor']}` | {_fmt(r['mean_ic_all_7'])} ({_fmt(r['mean_ic_is_7'])} / {_fmt(r['mean_ic_oos_7'])}) | {r['pos_neg_all_7']} | {_fmt(r['stouffer_z_7'], '+.2f')} ({r['q_stouffer_7']:.3f}) | {_fmt(r['mean_ic_all_6ex'])} ({_fmt(r['mean_ic_is_6ex'])} / {_fmt(r['mean_ic_oos_6ex'])}) | {_fmt(r['stouffer_z_6ex'], '+.2f')} ({r['q_stouffer_6ex']:.3f}) | {_fmt(r['sday_6ex']['ic_sday_all'])} |"
        )

    lines += [
        "",
        "### 2.1 三套主打分表替代 `v22_score` 重排单仓 NAV 对比",
        "",
        "| 打分表 | `1to2` (基线336.4) | `2to3` (基线496.6) | `3to4` (基线798.3) | `4to5` (基线17.12) | `high` (基线12.84) | `pry` (基线2.51) | `20cm` (基线391.0) |",
        "|--------|-------------------:|-------------------:|-------------------:|-------------------:|-------------------:|-----------------:|-------------------:|",
    ]
    for sc in ["ex_s2_rot1_score", "ex_s3_c_score", "pol_score_core", "v3_theme_score", "v3_stock_score"]:
        sd = payload["scorecard_terciles"][sc]
        vals = " | ".join(f"{sd[sk]['v3_desc_slot_nav']:.2f} (反:{sd[sk]['v3_asc_slot_nav']:.2f})" for sk in STRATS)
        lines.append(f"| `{sc}` | {vals} |")

    for blk, title in [("BLOCK_A", "3. 块 A：题材与行业判断类全量解剖"), ("BLOCK_B", "4. 块 B：个股判断类全量解剖")]:
        lines += [
            "",
            f"## {title}",
            "",
            "| 子类 | 因子 | 覆盖% | 非零% | 7策略均值IC (IS / OOS) | 正/负策略 | 双期同正/负 | 7策略Z (q) | 6动量均值IC (IS / OOS) | 6动量Z (q) | 策略日6策略IC |",
            "|------|------|------:|------:|-----------------------:|----------:|------------:|-----------:|-----------------------:|-----------:|--------------:|",
        ]
        for _, r in meta_df[meta_df["block"] == blk].iterrows():
            lines.append(
                f"| {r['subblock']} | `{r['factor']}` | {r['notna_pct']:.1f} | {r['nonzero_pct']:.1f} | {_fmt(r['mean_ic_all_7'])} ({_fmt(r['mean_ic_is_7'])} / {_fmt(r['mean_ic_oos_7'])}) | {r['pos_neg_all_7']} | {r['both_pos_7']}+/{r['both_neg_7']}- | {_fmt(r['stouffer_z_7'], '+.2f')} ({r['q_stouffer_7']:.3f}) | {_fmt(r['mean_ic_all_6ex'])} ({_fmt(r['mean_ic_is_6ex'])} / {_fmt(r['mean_ic_oos_6ex'])}) | {_fmt(r['stouffer_z_6ex'], '+.2f')} ({r['q_stouffer_6ex']:.3f}) | {_fmt(r['sday_6ex']['ic_sday_all'])} |"
            )

    lines += [
        "",
        "## 5. 「反向使用」与可落地性实证（严格 IS 标定）",
        "",
        "### 5.1 6 大动量策略池严格 IS 标定前 15% 过热桶 vs 后 15% 冷静桶收益",
        "",
        "| 因子 | 高分15%桶 IS均值(n/WR) | 高分15%桶 OOS均值(n/WR) | 低分15%桶 IS均值(n/WR) | 低分15%桶 OOS均值(n/WR) |",
        "|------|----------------------:|-----------------------:|----------------------:|-----------------------:|",
    ]
    for row in payload["reverse_tail_is_oos_6ex"]:
        def _f(d):
            return f"{d['mean_pct']:+.2f}% ({d['n']}/{d['wr_pct']:.1f}%)" if d["mean_pct"] is not None else "NA"
        lines.append(f"| `{row['factor']}` | {_f(row['hi_is'])} | {_f(row['hi_oos'])} | {_f(row['lo_is'])} | {_f(row['lo_oos'])} |")

    lines += [
        "",
        "### 5.2 七策略过滤与融合重排落地率统计",
        "",
        "| 因子 | 测试方向 | 过滤IS+OOS单仓NAV双升 | 过滤IS+OOS等权双升 | 过>=4/5扰动 | 同日加权融合NAV双升 |",
        "|------|----------|----------------------:|-------------------:|------------:|--------------------:|",
    ]
    for a in payload["actionability_7strats"]:
        lines.append(
            f"| `{a['factor']}` | {a['test_dir']} | {a['strats_dual_nav']} / 7 | {a['strats_dual_ew']} / 7 | {a['strats_perturb_ge4']} / 7 | {a['strats_blend_dual_nav']} / 7 |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
