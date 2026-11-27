#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_pit_common.py — Strictly PIT utilities, sector/theme mappings, MTM truncation, and D15 evaluation
for V22.0 Policy-Bottom Bull Window & Mainline Filtering Empirical Audit (2026-11-27).
Zero yfinance (D12). Read-only on all production data and upstream caches.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock/v22_policy_bottom_mainline_audit_20261127"
CACHE_DIR = f"{OUT_DIR}/_cache"

P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
P5 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p5_v22_collision_priority_audit"
BW = f"{SIM}/backtests_astock/v22_broad_win_expansion_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD047 = f"{SIM}/backtests_astock2/rd047_main_theme_beta_wave2_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
RD050 = f"{SIM}/backtests_astock2/rd050_etf_auction_6strat_20261127"
RD052 = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"

RD029_DIR = f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf"
PILLAR_DIR = f"{ROOT}/output/china_policy_macro_rd027_20261125/data_pillars"

for p in (P5, P3, BW, RD038, RD049, RD052, WAVE1):
    if p not in sys.path:
        sys.path.insert(0, p)

TRD_DAYS_YEAR = 242.0

EVAL_WINDOWS = [
    ("FULL_5Y", "2021-11-16", "2026-11-16"),
    ("IS_2124", "2021-11-16", "2024-12-31"),
    ("OOS_2526", "2025-01-01", "2026-11-16"),
    ("IS_2123", "2021-11-16", "2023-12-31"),
    ("OOS_2426", "2024-01-01", "2026-11-16"),
    ("WF_2326", "2023-01-03", "2026-11-16"),
    ("Y2026", "2026-01-01", "2026-11-16"),
]

# Unified generic / non-theme tags excluded from KPL Top-N ranking
GENERIC_KPL_TAGS = {
    "", "无", "其他", "ST板块", "ST摘帽", "摘帽", "公告", "复牌", "次新股", "核准制次新股",
    "注册制次新股", "新股与次新股", "超跌", "超跌反弹", "业绩增长", "一季报增长", "半年报增长",
    "中报增长", "三季报增长", "年报增长", "年报预增", "预增", "扭亏", "高送转", "送转填权",
    "填权", "股权转让", "实控人变更", "并购重组", "壳资源", "创投", "破净", "定增", "解禁",
    "科创板", "创业板", "深股通", "沪股通", "昨日涨停", "昨日连板", "连板", "首板", "反包",
    "回购", "增持", "海峡两岸", "西部大开发", "海南", "新疆", "福建", "深圳", "雄安新区",
    "黑龙江", "山东", "四川", "重庆", "上海", "广东", "浙江", "江苏", "安徽", "湖北", "湖南",
    "北京", "天津", "河南", "河北", "辽宁", "吉林", "广西", "云南", "贵州", "陕西", "山西",
    "内蒙古", "西藏", "宁夏", "青海", "甘肃", "江西", "外贸", "一带一路", "自贸区", "RCEP", "统一大市场",
}

TECH_CORE_FAMS = {"semi", "comms", "elec", "ai", "fintech", "robot", "media"}
GROWTH_EXTRA_FAMS = {"auto", "new_energy", "mfg", "defense"}
TECH_GROWTH_FAMS = TECH_CORE_FAMS | GROWTH_EXTRA_FAMS
BROKERAGE_ETFS = {"512000", "512880", "512070"}
BANK_DIV_ETFS = {"512800", "515080", "510880", "512950"}
OLD_CYC_DEF_FAMS = {"cyc", "infra", "trans", "cons", "agri", "power"}

ETF_TO_PILLAR3_SECTOR = {
    "512480": "SEMI_HARDTECH", "159516": "SEMI_HARDTECH", "588200": "SEMI_HARDTECH",
    "159995": "SEMI_HARDTECH", "561980": "SEMI_HARDTECH", "562500": "SEMI_HARDTECH",
    "159770": "SEMI_HARDTECH", "159667": "SEMI_HARDTECH", "560280": "SEMI_HARDTECH",
    "516320": "SEMI_HARDTECH", "515000": "SEMI_HARDTECH",
    "159819": "TMT_AI_MEDIA", "516510": "TMT_AI_MEDIA", "515400": "TMT_AI_MEDIA",
    "159540": "TMT_AI_MEDIA", "515230": "TMT_AI_MEDIA", "512720": "TMT_AI_MEDIA",
    "159852": "TMT_AI_MEDIA", "515880": "TMT_AI_MEDIA", "515050": "TMT_AI_MEDIA",
    "159732": "TMT_AI_MEDIA", "515260": "TMT_AI_MEDIA", "159997": "TMT_AI_MEDIA",
    "159851": "TMT_AI_MEDIA", "515070": "TMT_AI_MEDIA",
    "512980": "EDU_INTERNET", "159869": "EDU_INTERNET", "516620": "EDU_INTERNET",
    "513360": "EDU_INTERNET",
    "159755": "NEW_ENERGY", "159566": "NEW_ENERGY", "515790": "NEW_ENERGY",
    "516160": "NEW_ENERGY", "159326": "NEW_ENERGY", "562550": "NEW_ENERGY",
    "159611": "NEW_ENERGY", "515030": "NEW_ENERGY", "516110": "NEW_ENERGY",
    "515250": "NEW_ENERGY",
    "512660": "DEFENSE_AERO", "512710": "DEFENSE_AERO", "159638": "DEFENSE_AERO",
    "159378": "DEFENSE_AERO", "159206": "DEFENSE_AERO",
    "512010": "PHARMA", "512170": "PHARMA", "159992": "PHARMA",
    "560080": "PHARMA", "159883": "PHARMA",
    "512200": "REAL_ESTATE", "159745": "REAL_ESTATE", "516950": "REAL_ESTATE",
    "512690": "CONSUMPTION_BAIJIU", "515170": "CONSUMPTION_BAIJIU",
    "159928": "CONS_OPT", "159996": "CONS_OPT", "159766": "CONS_OPT",
    "515730": "CONS_OPT", "159865": "CONS_OPT", "159825": "CONS_OPT",
    "512800": "BANK",
    "512000": "BROKERAGE", "512880": "BROKERAGE", "512070": "BROKERAGE",
    "512950": "CENTRAL_SOE_DIV", "515080": "CENTRAL_SOE_DIV", "510880": "CENTRAL_SOE_DIV",
    "512400": "SUPPLY_CYCLICAL", "560860": "SUPPLY_CYCLICAL", "517520": "SUPPLY_CYCLICAL",
    "516150": "SUPPLY_CYCLICAL", "515220": "SUPPLY_CYCLICAL", "515210": "SUPPLY_CYCLICAL",
    "561360": "SUPPLY_CYCLICAL", "159697": "SUPPLY_CYCLICAL", "516020": "SUPPLY_CYCLICAL",
    "159870": "SUPPLY_CYCLICAL", "516710": "SUPPLY_CYCLICAL", "512580": "SUPPLY_CYCLICAL",
    "561320": "SUPPLY_CYCLICAL", "516910": "SUPPLY_CYCLICAL", "510500": "SUPPLY_CYCLICAL",
}


def parse_plate_tokens(txt: str) -> list[str]:
    if not txt:
        return []
    raw_p = str(txt).split("(")[0].strip()
    parts = [x.strip() for x in re.split(r"[,，+、/]", raw_p) if x.strip()]
    return [p for p in parts if p not in GENERIC_KPL_TAGS and len(p) >= 2]


def rebuild_truncated_mtm(
    orig_segs: tuple,
    new_exit_dt: str,
    new_net_ret: float,
    idx_5y: dict[str, int],
    buy_dt: str,
) -> tuple:
    """Truncate MTM tuple strictly before `new_exit_dt` and append final exit multiplier matching `new_net_ret`."""
    ei = idx_5y.get(new_exit_dt)
    bi = idx_5y.get(buy_dt)
    if ei is None:
        return orig_segs
    kept = [(int(ti), float(m)) for ti, m in (orig_segs or ()) if int(ti) < ei]
    prod_pre = 1.0
    for _, m in kept:
        prod_pre *= float(m)
    if bi is not None and ei == bi + 1 and not kept:
        return ((bi, 1.0 + float(new_net_ret)),) if False else ((ei, 1.0 + float(new_net_ret)),)
    final_mult = (1.0 + float(new_net_ret)) / prod_pre if prod_pre > 1e-12 else (1.0 + float(new_net_ret))
    kept.append((ei, float(final_mult)))
    return tuple(kept)


def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    eps = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return round(eps[0], 2) if eps else 0.0, round(eps[1], 2) if len(eps) > 1 else 0.0


def eval_windows_full(
    tr_df: pd.DataFrame,
    dr_5y: np.ndarray,
    cal_5y: list[str],
    csi300_5y: np.ndarray,
    csi1000_5y: np.ndarray,
    ew_5y: np.ndarray,
    base_dr_5y: np.ndarray | None = None,
) -> dict:
    """Compute exact MTM & D15-compliant metrics across all 7 windows including CSI300 & CSI1000 excess."""
    import _v22_engine as v22
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    out = {}
    for wn, sdt, edt in EVAL_WINDOWS:
        pos = [idx_5y[d] for d in cal_5y if sdt <= d <= edt]
        dw = dr_5y[pos]
        c3 = csi300_5y[pos]
        c1k = csi1000_5y[pos]
        eww = ew_5y[pos]
        T_w = len(dw)
        mtm_nav = float(np.prod(1.0 + dw))
        cv = np.concatenate([[1.0], np.cumprod(1.0 + dw)])
        pk = np.maximum.accumulate(cv)
        mdd = float(np.max((pk - cv) / pk) * 100.0) if len(cv) else 0.0
        _, dd2 = calc_top2_dd(dw)
        sd = float(np.std(dw, ddof=1)) if T_w > 1 else 0.0
        sh = float(np.mean(dw) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        cagr = (mtm_nav ** (TRD_DAYS_YEAR / T_w) - 1.0) * 100.0 if mtm_nav > 0 and T_w > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        c3_pct = (float(np.prod(1.0 + c3)) - 1.0) * 100.0
        c1k_pct = (float(np.prod(1.0 + c1k)) - 1.0) * 100.0
        ew_pct = (float(np.prod(1.0 + eww)) - 1.0) * 100.0

        sub = tr_df[tr_df["buy_date"].between(sdt, edt)] if (tr_df is not None and not tr_df.empty) else pd.DataFrame()
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([], dtype=float)
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        wp, ln = rets[rets > 0], rets[rets <= 0]
        plr = float(wp.mean() / abs(ln.mean())) if (len(wp) and len(ln) and ln.mean() < 0) else (99.0 if len(wp) else 0.0)
        tr_nav = float(np.prod(1.0 + rets)) if len(rets) else 1.0
        sr = np.sort(rets)
        ex3 = float(np.prod(1.0 + sr[:-3])) if len(rets) > 3 else 1.0
        ex5 = float(np.prod(1.0 + sr[:-5])) if len(rets) > 5 else 1.0
        # D15 date-equal-weight average trade return (collapses same-day picks first)
        if not sub.empty:
            by_d_mean = float(sub.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
            by_d_wr = float((sub.groupby("buy_date")["net_ret"].mean() > 0).mean() * 100.0)
        else:
            by_d_mean, by_d_wr = 0.0, 0.0

        act_days = int(np.sum(np.abs(dw) > 1e-12))
        nav_ret_pct = (mtm_nav - 1.0) * 100.0
        paired = {}
        if base_dr_5y is not None and wn in ("FULL_5Y", "IS_2124", "OOS_2526", "IS_2123", "OOS_2426"):
            paired = v22.paired_perm_test(dw, base_dr_5y[pos], n_perm=1000, seed=20261127)

        out[wn] = {
            "n": int(len(rets)),
            "wr_pct": round(wr, 2),
            "date_ew_wr_pct": round(by_d_wr, 2),
            "plr": round(plr, 2),
            "mean_pct": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
            "date_ew_mean_pct": round(by_d_mean, 2),
            "nav": mtm_nav,
            "tr_nav": tr_nav,
            "ex_top3_nav": ex3,
            "ex_top5_nav": ex5,
            "daily_mdd_pct": round(mdd, 2),
            "second_mdd_pct": dd2,
            "daily_sharpe": round(sh, 3),
            "daily_calmar": round(calmar, 2),
            "cagr_pct": round(cagr, 2),
            "csi300_pct": round(c3_pct, 2),
            "csi1000_pct": round(c1k_pct, 2),
            "alla_ew_pct": round(ew_pct, 2),
            "excess_csi300_pp": round(nav_ret_pct - c3_pct, 2),
            "excess_csi1000_pp": round(nav_ret_pct - c1k_pct, 2),
            "excess_alla_ew_pp": round(nav_ret_pct - ew_pct, 2),
            "active_days": act_days,
            "exposure_pct": round(act_days / max(1, T_w) * 100.0, 2),
            "paired": paired,
        }
    return out
