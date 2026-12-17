# -*- coding: utf-8 -*-
"""astock_mac.shadow_config — V22 影子配置常量、五年统计、顺位裁决与 Facade 动态钩子。"""
from __future__ import annotations

import sys
from typing import Any, Optional

import fast_4to5_today as f45
import fast_shadow_4piece_today as sh21

assert "yfinance" not in sys.modules, "D12 violation: yfinance forbidden"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM_DIR}/data"
SCRIPTS_DIR = f"{SIM_DIR}/scripts"

LEDGER_V22_JSONL = f"{DATA_DIR}/shadow_v22_ledger.jsonl"
PARITY_OUT_DIR = f"{SIM_DIR}/backtests_astock/v22_grand_convergence_20261126/p6_v22_prod_engineering"
PARITY_REPORT_JSON = f"{PARITY_OUT_DIR}/v22_prod_parity_report.json"

V22_PRIORITY_CONFIG: dict[str, Any] = {
    "version": "V23.1_Full_PureV21_P2_SJ114_E4_Pos5",
    "pos_mode": "Pos5",
    "four_to_five_threshold": f45.DEFAULT_4TO5_THRESHOLD,  # 代码级硬锁 >= 110
    "p2_pos750_cut": 0.50,
    "p2_pry_mkt10_cut": 50.0,
    "p2_pry_dt_climax": 100.0,
    "tier_order": {
        "3to4_S": {"tier_group": 1, "phase": 0, "prio": 1.0},
        "high_S": {"tier_group": 1, "phase": 0, "prio": 2.0},
        "3to4_Ad": {"tier_group": 2, "phase": 0, "prio": 3.0},
        "high_Ad": {"tier_group": 2, "phase": 0, "prio": 4.0},
        "2to3": {"tier_group": 2, "phase": 0, "prio": 6.0},
        "3to4_Ac": {"tier_group": 3, "phase": 1, "prio": 9.0},
        "high_Ac": {"tier_group": 3, "phase": 1, "prio": 10.0},
        "4to5_Pos5": {"tier_group": 4, "phase": 0, "prio": 11.0},
        "1to2_d": {"tier_group": 5, "phase": 0, "prio": 12.0},
        "1to2_c": {"tier_group": 5, "phase": 1, "prio": 13.0},
        "20cm": {"tier_group": 6, "phase": 0, "prio": 20.0},
    },
}

STRATEGY_SHORT_NAMES: dict[str, str] = {
    "1to2": "一进二",
    "2to3": "二进三",
    "3to4": "三进四",
    "4to5": "四进五",
    "pry": "超跌",
    "20cm": "20cm",
    "high": "高标",
}

V22_5Y_STATS: dict[str, Any] = {
    "fee_mode": "030",
    "overall": {
        "1to2": {"n": 92, "wr": 70.7, "mean": 7.90},
        "20cm": {"n": 162, "wr": 63.0, "mean": 4.42},
        "2to3": {"n": 94, "wr": 53.2, "mean": 8.13},
        "3to4": {"n": 72, "wr": 70.8, "mean": 12.03},
        "4to5": {"n": 37, "wr": 64.9, "mean": 9.33},
        "high": {"n": 41, "wr": 73.2, "mean": 7.12},
        "pry": {"n": 11, "wr": 90.9, "mean": 8.23},
    },
    "tiers": {
        "3to4_S(>=102)": {"n": 27, "tot": 29, "wr": 63.0, "mean": 15.32},
        "3to4_A_925": {"n": 17, "tot": 17, "wr": 76.5, "mean": 14.50},
        "3to4_A_cond": {"n": 28, "tot": 37, "wr": 75.0, "mean": 7.35},
        "high_S(>=96)": {"n": 37, "tot": 42, "wr": 73.0, "mean": 6.82},
        "high_A_925": {"n": 3, "tot": 3, "wr": 66.7, "mean": 9.61},
        "high_A_cond": {"n": 1, "tot": 2, "wr": 100.0, "mean": 10.56},
        "pry_S(>=175)": {"n": 7, "tot": 7, "wr": 100.0, "mean": 11.07},
        "pry_A(165-174)": {"n": 4, "tot": 4, "wr": 75.0, "mean": 3.27},
        "2to3_S(>=96)": {"n": 28, "tot": 28, "wr": 53.6, "mean": 12.46},
        "2to3_A(90-95)": {"n": 66, "tot": 66, "wr": 53.0, "mean": 6.29},
        "1to2_925_Mon": {"n": 14, "tot": 14, "wr": 64.3, "mean": 6.27},
        "1to2_cond_S(>=340)": {"n": 35, "tot": 57, "wr": 74.3, "mean": 9.74},
        "1to2_cond_A(<340)": {"n": 43, "tot": 76, "wr": 69.8, "mean": 6.93},
        "20cm_S(>=86)": {"n": 78, "tot": 78, "wr": 64.1, "mean": 5.65},
        "20cm_A(80-85)": {"n": 84, "tot": 84, "wr": 61.9, "mean": 3.27},
        "4to5_S(>=120)": {"n": 14, "tot": 14, "wr": 64.3, "mean": 17.98},
        "4to5_A(114-119)": {"n": 23, "tot": 23, "wr": 65.2, "mean": 4.06},
    },
}

BACKFILL_WHITELIST_STRATEGIES: frozenset[str] = frozenset({"3to4", "high", "2to3"})


def _v22(attr: str, default=None):
    """Resolve attribute from fast_v22_shadow_today whether imported or run as __main__."""
    mod = sys.modules.get("fast_v22_shadow_today")
    if mod is None:
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and str(getattr(main_mod, "__file__", "")).endswith("fast_v22_shadow_today.py"):
            mod = main_mod
    return getattr(mod, attr, default) if mod is not None else default


def eval_pry_v22_gate(
    mkt10_zt_t1: float,
    dt_cnt_t1: float,
    pry_mkt_cut: float = 50.0,
    pry_dt_climax: float = 100.0,
) -> tuple[bool, str]:
    """P2_R_OPT 超跌撬板规则（温热市场放行或全A跌停>=100恐慌高潮挽救）。"""
    if float(mkt10_zt_t1) >= float(pry_mkt_cut):
        return True, "温热市场放行(昨10cm>=50)"
    if float(dt_cnt_t1) >= float(pry_dt_climax):
        return True, f"恐慌高潮挽救(全A跌停{int(dt_cnt_t1)}>={int(pry_dt_climax)})"
    return False, f"冷市撬板拦截(昨10cm={int(mkt10_zt_t1)}<50且全A跌停={int(dt_cnt_t1)}<100)"


def _arbitrate_v22(
    p_34: list[dict],
    p_hd: list[dict],
    p_pry: list[dict],
    p_23: list[dict],
    p_12: list[dict],
    p_20: list[dict],
    p_45: list[dict],
) -> tuple[str, Optional[dict]]:
    """严格按 V22_PRIORITY_CONFIG（S2C_V21 + Empty-Fill Pos5 4to5）裁决今日唯一买点。"""
    to_cfg = _v22("V22_PRIORITY_CONFIG", V22_PRIORITY_CONFIG)["tier_order"]
    top_v21: list[dict[str, Any]] = []

    p34_S = [x for x in p_34 if x["sc_base"] >= 102]
    p34_Ad = [x for x in p_34 if 90 <= x["sc_base"] < 102 and x["open_pct"] >= 0.065]
    p34_Ac = [x for x in p_34 if 90 <= x["sc_base"] < 102 and x["open_pct"] < 0.065]
    phd_S = [x for x in p_hd if x["sc_base"] >= 96]
    phd_Ad = [x for x in p_hd if 88 <= x["sc_base"] < 96 and x["is_direct_open"]]
    phd_Ac = [x for x in p_hd if 88 <= x["sc_base"] < 96 and not x["is_direct_open"]]
    p12_d = [x for x in p_12 if x.get("is_direct_open")]
    p12_c = [x for x in p_12 if not x.get("is_direct_open")]

    if p34_S:
        x = p34_S[0]
        o, c6, sc = to_cfg["3to4_S"], str(x["code"]).zfill(6), int(x["sc_base"])
        top_v21.append({**o, "strategy": "3to4", "tier": "3to4_S(>=102)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买" if x["open_pct"] >= 0.065 else "条件单(10:30撤)", "label": f"[一梯队S档]三进四 {c6} {x['name']}({sc}分)"})
    if phd_S:
        x = phd_S[0]
        o, c6, sc = to_cfg["high_S"], str(x["code"]).zfill(6), int(x["sc_base"])
        top_v21.append({**o, "strategy": "high", "tier": "high_S(>=96)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买" if x["is_direct_open"] else "条件单(11:30撤)", "label": f"[一梯队S档]高标 {c6} {x['name']}({sc}分)"})
    if p34_Ad:
        x = p34_Ad[0]
        o, c6, sc = to_cfg["3to4_Ad"], str(x["code"]).zfill(6), int(x["sc_base"])
        top_v21.append({**o, "strategy": "3to4", "tier": "3to4_A(90-101)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买", "label": f"[二梯队09:25直买]三进四A {c6} {x['name']}({sc}分)"})
    if phd_Ad:
        x = phd_Ad[0]
        o, c6, sc = to_cfg["high_Ad"], str(x["code"]).zfill(6), int(x["sc_base"])
        top_v21.append({**o, "strategy": "high", "tier": "high_A(88-95)", "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买", "label": f"[二梯队09:25直买]高标A {c6} {x['name']}({sc}分)"})
    _ = p_pry
    if p_23:
        x = p_23[0]
        o, c6, sc = to_cfg["2to3"], str(x["code"]).zfill(6), int(x["score"])
        tier_23 = "2to3_S(>=96)" if sc >= 96 else "2to3_A(90-95)"
        top_v21.append({**o, "strategy": "2to3", "tier": tier_23, "code": c6, "name": str(x["name"]), "score": sc, "order": "开盘直买", "label": f"[二梯队09:25直买]二进三 {c6} {x['name']}({sc}分 {sh21._fmt_open_zh(x['open_pct'])})"})
    if p12_d:
        x = p12_d[0]
        o, c6, sc12 = to_cfg["1to2_d"], str(x["c6"]).zfill(6), round(float(x["tot_v18"]), 1)
        tier_12 = "1to2_S(>=340)" if sc12 >= 340 else ("1to2_A(304.8-339.9)" if sc12 >= 304.8 else "1to2_FB(295-304.7)")
        top_v21.append({**o, "strategy": "1to2", "tier": tier_12, "code": c6, "name": str(x["name"]), "score": sc12, "order": "开盘直买", "label": f"[二梯队09:25直买]一进二直买 {c6} {x['name']}({sc12:.1f}分)"})
    if p_20:
        x = p_20[0]
        o, c6, sc = to_cfg["20cm"], str(x["code"]).zfill(6), int(x["score"])
        top_v21.append({**o, "strategy": "20cm", "tier": "20cm_S(>=80)", "code": c6, "name": str(x["name"]), "score": sc, "order": "09:25直买", "label": f"[二梯队09:25直买]20cm(S>=80) {c6} {x['name']}({sc}分 {sh21._fmt_open_zh(x['open_pct'])})"})
    if p34_Ac:
        x = p34_Ac[0]
        o, c6, sc = to_cfg["3to4_Ac"], str(x["code"]).zfill(6), int(x["sc_base"])
        top_v21.append({**o, "strategy": "3to4", "tier": "3to4_A(90-101)", "code": c6, "name": str(x["name"]), "score": sc, "order": "条件单(10:30撤)", "label": f"[三梯队盘中单]三进四A {c6} {x['name']}({sc}分)"})
    if phd_Ac:
        x = phd_Ac[0]
        o, c6, sc = to_cfg["high_Ac"], str(x["code"]).zfill(6), int(x["sc_base"])
        top_v21.append({**o, "strategy": "high", "tier": "high_A(88-95)", "code": c6, "name": str(x["name"]), "score": sc, "order": "条件单(11:30撤)", "label": f"[三梯队盘中单]高标A绿开 {c6} {x['name']}({sc}分)"})
    if p12_c:
        x = p12_c[0]
        o, c6, sc12 = to_cfg["1to2_c"], str(x["c6"]).zfill(6), round(float(x["tot_v18"]), 1)
        tier_12 = "1to2_S(>=340)" if sc12 >= 340 else ("1to2_A(304.8-339.9)" if sc12 >= 304.8 else "1to2_FB(295-304.7)")
        top_v21.append({**o, "strategy": "1to2", "tier": tier_12, "code": c6, "name": str(x["name"]), "score": sc12, "order": "条件单(11:30撤)", "label": f"[三梯队盘中单]一进二盘中 {c6} {x['name']}({sc12:.1f}分)"})
    if p_45:
        x = p_45[0]
        o, c6, sc = to_cfg["4to5_Pos5"], str(x["code"]).zfill(6), round(float(x["score"]), 1)
        top_v21.append({**o, "strategy": "4to5", "tier": "4to5_SJ114_E4_DtDefer", "code": c6, "name": str(x["name"]), "score": sc, "order": "09:25直买", "label": f"[四进五优先于一进二]四进五 {c6} {x['name']}({sc:g}分 {sh21._fmt_open_zh(x['open_pct'])})"})
    if top_v21:
        best = sorted(top_v21, key=lambda r: (r["tier_group"], r["phase"], r["prio"]))[0]
        return f"{best['order']} {best['label']}", best
    return "全线空仓观望", None
