#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_rules.py — Self-contained L4.6 Champion (T10_Lean4_Spread) production rules module.

100% strictly aligned to frozen T10_Lean4_Spread:
  Base: L4.5 (L4.1 5-branch B1 + M1 + A1c + ROT_AvoidDead)
  + W2C: 60d Wave-2 laggard continuous penalty (-5pt on Non-POL)
  + W4A_Spread: SUB_THEME + Buwen theme master 20d spread (w=10 on Non-POL, b2_bad upside cap)
  + W5B: US hardware deep-drawdown rebound -> A-share overseas chain (empty queue only)
  + W5C: Near-miss SG t4 blink floor (88<=sc<95, rc>=3, sw2_r20>=12%, t4<40)

Optional decoupled live display helpers (never mutate mechanical scores):
  - apply_buwen_macro_overlay(candidates_df)
  - check_boc_defense_switch(env, sig_date, top1_candidate=None)

Zero external market-quote fetch (D12). Zero future-return columns. Zero qoq fund-count column. Zero backtest _cache dependencies.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any
import urllib.request

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
US_DB = DATA_DIR / "us_price_db"
QMT_BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"
THEME_MASTER_PQ = DATA_DIR / "local_stock_theme_master.parquet"
ZSXQ_THEME_OVERLAY_PQ = FS_DIR / "zsxq_pit_theme_overlay.parquet"
ZSXQ_THEME_OVERLAY_SHADOW_PQ = SIM_DIR / "backtests_astock2/l47_zsxq_theme_upgrade_20261207/zsxq_pit_theme_overlay.parquet"
BUWEN_TAX_JSON = DATA_DIR / "buwen_theme_taxonomy.json"
BUWEN_KNOWLEDGE_JSON = DATA_DIR / "buwen_stock_knowledge.json"
M4_COLLISION_CSV = SIM_DIR / "backtests_astock" / "rd_s41_astock2_absorption_audit_20261204" / "m4_collision_audit.csv"
SW_PIT_PQ = DATA_DIR / "v3_deps" / "sw_2021_pit_clean.parquet"
MAINLINE_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
REG_TOX_5Y_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
REG_TOX_16_PQ = DATA_DIR / "pit_reg_tox_notices_2016_2020.parquet"
PM_ROSTER_PQ = DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet"
PM_HOLD_PQ = DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet"
POLICY_DIR = ROOT / "output" / "csrc_policy_100factors_20261114" / "policy_polymarket_v1"
POLICY_EVENTS_PQ = POLICY_DIR / "master_events_v2_latest.parquet"
POLICY_PANEL_PQ = POLICY_DIR / "daily_market_panel_v2_latest.parquet"

THIS_DIR = Path(__file__).resolve().parent
PROD_DIR = SIM_DIR / "backtests_astock" / "v3_long_term_strategy"
for _imp_dir in (str(THIS_DIR), str(PROD_DIR)):
    if _imp_dir not in sys.path:
        sys.path.insert(0, _imp_dir)

from l41_theme_taxonomy import (  # noqa: E402
    MAINOP_STRICT_TERMS, POL_SW2_MAP, SUB_THEME_IDS, TOX_STRICT_RE, classify_stock_domains, map_sw2_to_us_cid, wrap_term,
)
import l48_attention_rules as l48  # noqa: E402

FAM_MERGE_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "FAM_OPTICAL_INTERCONNECT": ("SUB_OPTICAL_CPO", ("SUB_OPTICAL_CPO", "SUB_FIBER_LASER_COMM", "SUB_HIGHSPEED_CONNECT_COPPER")),
    "FAM_BATTERY_SOLID": ("SUB_LITHIUM_BATTERY", ("SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY")),
    "FAM_PHARMA_CXO": ("SUB_INNOVATIVE_PHARMA", ("SUB_INNOVATIVE_PHARMA", "SUB_CXO_LIFE_SCI")),
}
SUB_TO_FAM: dict[str, str] = {}
FAM_TO_MEMBERS: dict[str, tuple[str, ...]] = {}
for _fid, (_, _mbs) in FAM_MERGE_GROUPS.items():
    FAM_TO_MEMBERS[_fid] = _mbs
    for _m in _mbs:
        SUB_TO_FAM[_m] = _fid
for _tid in SUB_THEME_IDS:
    if _tid not in SUB_TO_FAM:
        SUB_TO_FAM[_tid] = _tid
        FAM_TO_MEMBERS[_tid] = (_tid,)
FAM_IDS: tuple[str, ...] = tuple(dict.fromkeys(SUB_TO_FAM[s] for s in SUB_THEME_IDS))
FAM_TO_IDX: dict[str, int] = {fid: i for i, fid in enumerate(FAM_IDS)}

FORBIDDEN_PREFIX = "f" + "wd_"
FORBIDDEN_QOQ_COL = "fund_cnt_" + "qoq"

FROZEN_L45_SPEC: dict[str, Any] = {
    "strategy_version": "L4.5",
    "model_id": "S3_C2_Rot: L45_M1_A1c_ROT_AvoidDead",
    "m_mode": "m1_gate", "a_mode": "a1c_nonpol", "tier_mode": "a1c_then_rot",
    "m1_mk_t4": 60.0, "m1_mk_t2": 55.0, "m1_t4": 35.0, "m1_sw": 0.50,
    "a1_top_rk": 0.80, "w_op": 0.40, "w_zt": 0.30, "w_t4": 0.30,
    "rot_amp_min": 0.030, "rot_beta_min": 0.70, "top_k": 999,
}

FROZEN_L46_SPEC: dict[str, Any] = {
    **FROZEN_L45_SPEC,
    "strategy_version": "L4.7",
    "model_id": "L4.7_T10_PF7b_ZSXQ140_ConsROT_T2Catchup",
    "label": "L4.7 Full-Position Final (L4.6.1 + Slim4 + ZSXQ_Risk5d_Crowd140 + ConsROT_Cash + T2_BigDrop_Catchup)",
    "modules": ["W2C", "W4A_Spread", "W5B", "W5C", "PF7b_PM0_CounterGate", "Slim4", "ZSXQ_Risk5d_Crowd140", "ConsROT_Top1_Cash", "T2_BigDrop_Catchup"],
    "zsxq_l47_enabled": True, "zsxq_crowd_th": 140, "zsxq_win_start": "2025-02-13",
    "zsxq_b6_enabled": True, "zsxq_b6_k_thr": 3, "zsxq_b6_min_share": 0.60, "zsxq_b6_max_lag_days": 3,
    "cons_rot_cash_enabled": True,
    "t2_catchup_enabled": True, "t2_drop_th": -4.0, "t2_mkt_up_max": 30.0,
    "pf7b_enabled": True, "pf7b_bench_th": 0.015, "pf7b_up_th": 0.80, "pf7b_ew_th": -0.12,
    "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "rot_off": -3.0,
    "branch_holds": {"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8},
    "branch_cn": {
        "POL": "政策底部反转 (POL)", "US": "美股映射补涨 (US)",
        "SG": "主升突破龙头 (SG)", "PB": "缩量回踩二波 (PB)", "ROT": "平滑温和轮动 (ROT)",
    },
    "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "thr": 95.0,
    "min_gap_pct": -2.0, "max_gap_pct": 4.5,
    "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09},
    "w2c_w_lag": 5.0, "w2c_w_bon": 0.0,
    "w4_fine_mode": "sub_buw", "w4_w_fine": 10.0,
    "w5b_mode": "fresh2_al", "w5b_dd60_th": -0.12, "w5b_dd20_th": -0.12,
    "w5b_r20_hi": -0.05, "w5b_abps_th": 12.0, "w5b_ov_cnt": 2,
    "w5c_mode": "sg_t4", "w5c_sw_th": 0.12, "w5c_t4_fl": 2.0,
}

FROZEN_L48_SPEC: dict[str, Any] = {
    **FROZEN_L46_SPEC,
    "strategy_version": "L4.8",
    "model_id": "L4.8_S5_HNVETO_NOBT",
    "label": "L4.8 Full-Position Final (L4.7 + 5-Branch Customized Capital Attention)",
    "modules": [*FROZEN_L46_SPEC["modules"], "L48_Attention_S5_HNVETO_NOBT"],
    "l48_enabled": True,
}

FROZEN_L50_SPEC: dict[str, Any] = {
    **FROZEN_L48_SPEC,
    "strategy_version": "L5.0",
    "model_id": "L5_CORE_CLEAN",
    "label": "L5.0 Single-Slot 100% Core Clean (No ROT, Unclamped L4.8, Strict POL Kick + >180B Cap, US SV30 +4, POL BT60 +3, ZSXQ >25 +2, POL n>=2)",
    "modules": ["W2C", "W4A_Spread", "W5B", "W5C", "PF7b_PM0_CounterGate", "Slim4", "ZSXQ_Risk5d", "T2_BigDrop_Catchup", "L50_CORE_CLEAN"],
    "disable_rot": True,
    "zsxq_crowd_enabled": False,
    "zsxq_crowd_th": 999999,
    "cons_rot_cash_enabled": False,
    "l50_enabled": True,
    "pol_min_n": 2,
}

FROZEN_L51_SPEC: dict[str, Any] = {
    **FROZEN_L50_SPEC,
    "strategy_version": "L5.1",
    "model_id": "L51_CORE_CLEAN",
    "label": "L5.1 Single-Slot 100% Core Clean (L5.0 + Non-POL Day-1 First Volume Spike Watch Veto: prev_avm<1.5 & avm>=1.8)",
    "modules": [*FROZEN_L50_SPEC["modules"], "L51_NONPOL_VOL1D_VETO"],
    "nonpol_vol1d_veto_enabled": True,
    "nonpol_vol1d_avm_min": 1.8,
    "nonpol_vol1d_prev_avm_max": 1.5,
}

FROZEN_L52_SPEC: dict[str, Any] = {
    **FROZEN_L51_SPEC,
    "strategy_version": "L5.2",
    "model_id": "L52_CORE_CLEAN",
    "label": "L5.2 Single-Slot 100% Core Clean (L5.1 + PB MA20 Band [-3%,+8%] 15pt replacing 4-knot PWL, Delta DOF=-3)",
    "modules": [*FROZEN_L51_SPEC["modules"], "L52_PB_DMA20_BAND_15PT"],
    "pb_dma20_band_enabled": True,
    "pb_dma20_band_lo": -0.03,
    "pb_dma20_band_hi": 0.08,
    "pb_dma20_band_pts": 15.0,
}

FROZEN_L53_SPEC: dict[str, Any] = {
    **FROZEN_L52_SPEC,
    "strategy_version": "L5.3",
    "model_id": "L53_POL_HYB",
    "label": "L5.3 Single-Slot 100% (L5.2 + >=1.3T Non-POL Wave-Elo miss>=2 Cash Veto + POL T4 -10pt Rerank Floor 95.01)",
    "modules": [*FROZEN_L52_SPEC["modules"], "L53_NONPOL_MISS2_VETO", "L53_POL_T4_PENALTY_10"],
    "l53_enabled": True,
    "l53_nonpol_miss2_veto_enabled": True,
    "l53_mkt_amt_ge": 13000.0,
    "l53_miss_ge": 2,
    "l53_pol_t4_penalty_enabled": True,
    "l53_pol_t4_penalty_pts": 10.0,
    "l53_pol_t4_floor": 95.01,
}

FROZEN_L54_SPEC: dict[str, Any] = {
    **FROZEN_L53_SPEC,
    "strategy_version": "L5.4",
    "model_id": "L54_POL_HYB_POLPURE_15D",
    "label": "L5.4 Single-Slot 100% (L5.3 + L6_POL_PURE 15D Filler on Cash + Strict Causal EOD Yield + Clean F_DM_LASA5 & L5.1)",
    "modules": [*FROZEN_L53_SPEC["modules"], "L54_POLPURE_FILLER_15D", "L54_CAUSAL_YIELD_NEXT_OPEN"],
    "enable_dm_lasa5": False,
    "l54_filler_enabled": True,
    "l54_filler_strategy_id": "L6_POL_PURE",
    "l54_filler_hold_days": 15,
    "l54_filler_exit_mode": "l52_trail",
    "l54_filler_min_n": 2,
    "l54_causal_yield_enabled": True,
}

RE_TRAD = re.compile(
    r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)"
)
RE_BIO = re.compile(r"(?:生物|基因|生命)")
RE_FATAL = re.compile(r"立案调查|收到立案|立案|退市风险|违法违规|行政处罚|造假|虚增")
RE_RED = re.compile(r"减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持")
RE_ALERT = re.compile(r"股票交易风险提示|交易风险提示|严重异常波动")
RE_HARD_P = re.compile(r"立案|行政处罚|退市|违法违规|造假|虚增|警示函|责令改正|预亏|业绩快报修正|业绩预告修正|下修|问询函")

CONS_NARROW = frozenset({
    "食品加工", "调味发酵品Ⅱ", "饮料乳品", "白酒Ⅱ", "非白酒", "休闲食品",
    "一般零售", "专业连锁Ⅱ", "旅游及景区", "酒店餐饮", "旅游零售Ⅱ",
    "纺织制造", "服装家纺", "饰品", "美容护理", "化妆品", "个护用品", "家居用品",
})
CONS_SW1_L47 = frozenset({"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"})
ZSXQ_STOCK_PQ = DATA_DIR / "feature_store/zsxq_stock_pit_features.parquet"
ZSXQ_EVENTS_PQ = DATA_DIR.parent / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
_SW1_CACHE: dict[str, str] | None = None


def _get_sw1_map() -> dict[str, str]:
    global _SW1_CACHE
    if _SW1_CACHE is None:
        p = DATA_DIR / "local_stock_theme_master.parquet"
        if p.exists():
            df = pd.read_parquet(p, columns=["code6", "sw1"])
            _SW1_CACHE = dict(zip(df["code6"].astype(str).str.zfill(6), df["sw1"].astype(str)))
        else:
            _SW1_CACHE = {}
    return _SW1_CACHE


def _query_zsxq_l47_day(c6_list: list[str], target_date: str, crowd_enabled: bool = False) -> tuple[dict[str, int], dict[str, int], dict[str, Any]]:
    """Strictly PIT query for L4.7 ZSXQ reverse filters (risk_alert_5d_cnt & trailing 90d zsxq_90). Fail-closed on error/missing >= 2025-02-13."""
    c_set = {str(c).zfill(6) for c in c6_list}
    risk_map: dict[str, int] = {c: 0 for c in c_set}
    z90_map: dict[str, int] = {c: 0 for c in c_set}
    meta: dict[str, Any] = {"risk_ok": False, "crowd_ok": False, "as_of": target_date, "critical": False}
    if target_date < "2025-02-13":
        return risk_map, z90_map, meta
    if not ZSXQ_STOCK_PQ.exists():
        meta["risk_err"] = f"MISSING_ZSXQ_STOCK_PQ:{ZSXQ_STOCK_PQ}"
        meta["critical"] = True
    else:
        try:
            df_r = pd.read_parquet(
                ZSXQ_STOCK_PQ,
                columns=["trade_date", "code6", "eod_avail_flag", "risk_alert_5d_cnt"],
                filters=[("trade_date", "==", target_date)],
            )
            if not df_r.empty:
                df_r = df_r[df_r["eod_avail_flag"] == 1]
                if df_r.empty:
                    meta["risk_err"] = f"NO_EOD_AVAIL_ROWS:{target_date}"
                    meta["critical"] = True
                else:
                    meta["risk_ok"] = True
                    if c_set:
                        for r in df_r[df_r["code6"].astype(str).str.zfill(6).isin(c_set)].itertuples(index=False):
                            risk_map[str(r.code6).zfill(6)] = int(r.risk_alert_5d_cnt or 0)
            else:
                meta["risk_err"] = f"EMPTY_RISK_DAY:{target_date}"
                meta["critical"] = True
        except Exception as e:
            meta["risk_err"] = str(e)[:120]
            meta["critical"] = True
    try:
        if ZSXQ_EVENTS_PQ.exists():
            dt_end = pd.Timestamp(target_date)
            dt_lo = (dt_end - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
            df_e = pd.read_parquet(
                ZSXQ_EVENTS_PQ,
                columns=["date", "tickers", "pit_ok"],
                filters=[("date", ">", dt_lo), ("date", "<=", target_date)],
            )
            if not df_e.empty:
                max_d = str(df_e["date"].astype(str).max())[:10]
                lag_days = (dt_end - pd.Timestamp(max_d)).days
                if lag_days <= 10:
                    meta["crowd_ok"] = True
                    meta["crowd_max_date"] = max_d
                    if c_set:
                        df_e = df_e[df_e["pit_ok"].fillna(False) & (df_e["tickers"].astype(str).str.len() > 0)]
                        for tks in df_e["tickers"].astype(str):
                            for tk in tks.split(","):
                                c6 = tk.strip()[:6]
                                if c6 in z90_map:
                                    z90_map[c6] += 1
                else:
                    meta["crowd_stale_lag_days"] = int(lag_days)
                    if crowd_enabled:
                        meta["critical"] = True
        elif crowd_enabled:
            meta["crowd_err"] = f"MISSING_ZSXQ_EVENTS_PQ:{ZSXQ_EVENTS_PQ}"
            meta["critical"] = True
    except Exception as e:
        meta["crowd_err"] = str(e)[:120]
        meta["critical"] = True
    return risk_map, z90_map, meta


EXCL_TH50_SW2 = frozenset({
    "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ",
    "油气开采Ⅱ", "煤炭开采", "炼化及贸易", "焦炭Ⅱ",
})


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)
    return float(res) if np.ndim(x) == 0 else res


def compute_stock_amp_beta(
    ac_ff: np.ndarray, ah: np.ndarray, al: np.ndarray, pac: np.ndarray,
    ht: np.ndarray, c3_r: np.ndarray, t: int, j: int,
) -> tuple[float, float]:
    """Causal 20-day intraday amplitude mean and CSI300 beta up to bar t."""
    if t < 25 or j < 0:
        return 0.04, 1.0
    lo = t - 19
    ac_s = ac_ff[lo : t + 1, j]
    ah_s = ah[lo : t + 1, j]
    al_s = al[lo : t + 1, j]
    pa_s = pac[lo : t + 1, j]
    ht_s = ht[lo : t + 1, j]
    valid = ht_s & np.isfinite(ac_s) & np.isfinite(pa_s) & (pa_s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r20 = np.where(valid, ac_s / pa_s - 1.0, np.nan).astype(np.float32).astype(np.float64)
        a20 = np.where(
            valid & np.isfinite(ah_s) & np.isfinite(al_s),
            np.clip((ah_s - al_s) / pa_s, 0.0, 0.5),
            np.nan,
        ).astype(np.float32).astype(np.float64)
    m20 = c3_r[lo : t + 1]
    ok = np.isfinite(r20) & np.isfinite(a20)
    if int(ok.sum()) < 12:
        return 0.04, 1.0
    rv, av, mv = r20[ok], a20[ok], m20[ok]
    amp20 = float(np.mean(av))
    vm_var = float(np.var(mv))
    beta = float(np.cov(rv, mv)[0, 1] / vm_var) if vm_var > 1e-10 else 1.0
    return amp20, float(np.clip(beta, -2.0, 5.0))


def apply_m1_gate(
    branch: str, mkt_has_strong_t4: bool, row_sw2_t4: float, sw2_pct_r20: float, res_cnt: int,
    spec: dict[str, Any] = FROZEN_L46_SPEC,
) -> bool:
    """Return True if POL candidate should be blocked on a strong mainline day."""
    if branch != "POL" or not mkt_has_strong_t4:
        return False
    ok_pol = (
        (float(row_sw2_t4) >= float(spec["m1_t4"]))
        or (float(sw2_pct_r20) >= float(spec["m1_sw"]))
        or (int(res_cnt) >= 1)
    )
    return not ok_pol


def compute_non_dead(
    branch: str, amp20: float, beta_20d: float, spec: dict[str, Any] = FROZEN_L46_SPEC,
) -> int:
    """Return 0 if ROT candidate is low-volatility/low-beta dead water, else 1."""
    if branch != "ROT":
        return 1
    if float(amp20) < float(spec["rot_amp_min"]) or float(beta_20d) < float(spec["rot_beta_min"]):
        return 0
    return 1


def build_a1c_eod_ctx(env: dict[str, Any], t: int, sub_theme_ids: tuple[str, ...] = SUB_THEME_IDS) -> dict[str, Any]:
    """Pack T-day SW2/SUB_THEME memberships & T-day t4 ranks for T+1 09:25 A1c scoring."""
    sw2_list = [str(x) for x in env["sw2_list"]]
    unk_idx = sw2_list.index("未知") if "未知" in sw2_list else -1
    sw2_t4_sig = np.asarray(env["sw2_t4_zero"][t], dtype=np.float32)
    sub_t4_sig = np.asarray(env["sub_t4_zero"][t], dtype=np.float32)
    sw2_t4_rk = pd.Series(sw2_t4_sig).rank(pct=True, method="average").to_numpy(np.float32)
    sub_t4_rk = pd.Series(sub_t4_sig).rank(pct=True, method="average").to_numpy(np.float32)
    return {
        "schema": "l46_a1c_ctx_v1",
        "as_of_date": str(env["cal"][t]),
        "sw2_list": sw2_list, "unk_idx": unk_idx,
        "sw2_t4_rk": [float(x) for x in sw2_t4_rk],
        "sub_ids": list(sub_theme_ids),
        "sub_t4_rk": [float(x) for x in sub_t4_rk],
        "codes": [str(c) for c in env["codes"]],
        "sw2_idx": [int(x) for x in env["stock_sw2"][t]],
        "sub_mask": [int(x) for x in env["sub_mask"][t]],
        "is_20": [int(x >= 2) for x in env["board_id"]],
        "is_st": [int(bool(x)) for x in env["is_st"][t]],
        "names": [str(x or "") for x in env["names_last"]],
    }


def compute_a1c_0925_ranks(
    a1c_ctx: dict[str, Any], open_px: np.ndarray, prev_close: np.ndarray, valid_mask: np.ndarray,
    spec: dict[str, Any] = FROZEN_L46_SPEC,
) -> dict[str, Any]:
    """Compute exact L4.4/L4.5/L4.6 T+1 09:25 composite percentile ranks across SW2 & SUB_THEME."""
    sw_p = np.asarray(a1c_ctx["sw2_idx"], dtype=np.int16)
    sub_mask_sig = np.asarray(a1c_ctx["sub_mask"], dtype=np.uint64)
    is_20 = np.asarray(a1c_ctx["is_20"], dtype=bool)
    K2, unk_k, KS = len(a1c_ctx["sw2_list"]), int(a1c_ctx.get("unk_idx", -1)), len(a1c_ctx["sub_ids"])
    w_op, w_zt, w_t4 = float(spec["w_op"]), float(spec["w_zt"]), float(spec["w_t4"])

    valid = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(open_px) & (open_px > 0)
        & np.isfinite(prev_close) & (prev_close > 0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(valid, open_px / prev_close - 1.0, 0.0).astype(np.float64)
        op_zt = valid & np.where(is_20, op_ret >= 0.195, op_ret >= 0.096)

    sw2_open_mean = np.zeros(K2, dtype=np.float32)
    sw2_open_zt = np.zeros(K2, dtype=np.float32)
    m_sw = valid & (sw_p >= 0) & (sw_p != unk_k)
    if m_sw.any():
        kv = sw_p[m_sw]
        cnt = np.bincount(kv, minlength=K2)
        sw2_open_mean = np.where(
            cnt >= 3, np.bincount(kv, weights=op_ret[m_sw], minlength=K2) / np.maximum(cnt, 1), 0.0,
        ).astype(np.float32)
        sw2_open_zt = np.bincount(kv, weights=op_zt[m_sw].astype(np.float64), minlength=K2).astype(np.float32)

    sw2_op_rk = pd.Series(sw2_open_mean).rank(pct=True, method="average").to_numpy(np.float32)
    sw2_zt_rk = pd.Series(sw2_open_zt).rank(pct=True, method="average").to_numpy(np.float32)
    sw2_t4_rk = np.asarray(a1c_ctx["sw2_t4_rk"], dtype=np.float32)
    sw2_rk = pd.Series(w_op * sw2_op_rk + w_zt * sw2_zt_rk + w_t4 * sw2_t4_rk).rank(pct=True, method="average").to_numpy(np.float32)

    sub_open_mean = np.zeros(KS, dtype=np.float32)
    sub_open_zt = np.zeros(KS, dtype=np.float32)
    for s in range(KS):
        ms = valid & ((sub_mask_sig & (np.uint64(1) << np.uint64(s))) != 0)
        cs = int(ms.sum())
        sub_open_mean[s] = float(op_ret[ms].sum() / cs) if cs >= 3 else 0.0
        sub_open_zt[s] = float((ms & op_zt).sum())

    sub_op_rk = pd.Series(sub_open_mean).rank(pct=True, method="average").to_numpy(np.float32)
    sub_zt_rk = pd.Series(sub_open_zt).rank(pct=True, method="average").to_numpy(np.float32)
    sub_t4_rk = np.asarray(a1c_ctx["sub_t4_rk"], dtype=np.float32)
    sub_rk = pd.Series(w_op * sub_op_rk + w_zt * sub_zt_rk + w_t4 * sub_t4_rk).rank(pct=True, method="average").to_numpy(np.float32)
    return {
        "sw2_rk": sw2_rk, "sub_rk": sub_rk, "sw2_op_rk": sw2_op_rk, "sw2_zt_rk": sw2_zt_rk,
        "sub_op_rk": sub_op_rk, "sub_zt_rk": sub_zt_rk,
        "valid_count": int(valid.sum()), "open_zt_total": int(op_zt.sum()),
    }


def score_a1c_candidates(
    cands: list[dict[str, Any]], a1c_ctx: dict[str, Any], a1c_ranks: dict[str, Any],
    spec: dict[str, Any] = FROZEN_L46_SPEC,
) -> tuple[list[dict[str, Any]], int]:
    """Compute best_comp_rk, a1c_flag, Tier = 2*a1c_flag + non_dead (W5B locked Tier=0), and sort queue."""
    if not cands:
        return [], 0
    c2j = {str(c).zfill(6): idx for idx, c in enumerate(a1c_ctx["codes"])}
    sw2_idx_arr, sub_mask_arr = a1c_ctx["sw2_idx"], a1c_ctx["sub_mask"]
    unk_k, K2, KS = int(a1c_ctx.get("unk_idx", -1)), len(a1c_ctx["sw2_list"]), len(a1c_ctx["sub_ids"])
    sw2_rk, sub_rk, top_thr = a1c_ranks["sw2_rk"], a1c_ranks["sub_rk"], float(spec["a1_top_rk"])

    out = [dict(c) for c in cands]
    for r in out:
        c6 = str(r.get("code") or "").zfill(6)
        j = c2j.get(c6, -1)
        r_sw2, r_sub = 0.0, 0.0
        if j >= 0:
            sk = int(sw2_idx_arr[j])
            if 0 <= sk < K2 and sk != unk_k:
                r_sw2 = float(sw2_rk[sk])
            sm = int(sub_mask_arr[j])
            if sm > 0:
                for s in range(KS):
                    if (sm >> s) & 1:
                        v = float(sub_rk[s])
                        if v > r_sub:
                            r_sub = v
        best_rk = max(r_sw2, r_sub)
        br = str(r.get("branch") or r.get("strat") or "")
        is_pol = (br == "POL")
        a1c_flag = 1 if (is_pol or best_rk >= top_thr) else 0
        non_dead = int(r.get("non_dead", 1))
        tier = 0 if r.get("w5b_unlocked") else (2 * a1c_flag + non_dead)
        r["best_comp_rk"] = round(best_rk, 6)
        r["a1c_flag"] = a1c_flag
        r["non_dead"] = non_dead
        r["tier"] = tier
        if isinstance(r.get("breakdown"), dict):
            r["breakdown"] = {**r["breakdown"], "best_comp_rk": r["best_comp_rk"], "a1c_flag": a1c_flag, "non_dead": non_dead, "tier": tier}

    out.sort(key=lambda x: (-int(bool(x.get("passed", True))), -int(x.get("tier", 0)), -float(x["score"]), -float(x.get("tie_ortho", 0.0)), str(x["code"])))
    n_code6_ties = 0
    for rk, r in enumerate(out, 1):
        r["rank"] = rk
        if r.get("passed") and rk < len(out) and out[rk].get("passed"):
            nxt = out[rk]
            if (
                int(r["tier"]) == int(nxt["tier"])
                and abs(float(r["score"]) - float(nxt["score"])) <= 1e-6
                and abs(float(r.get("tie_ortho", 0.0)) - float(nxt.get("tie_ortho", 0.0))) <= 1e-6
            ):
                n_code6_ties += 1
    return out, n_code6_ties


def _safe_float(v: Any) -> float:
    try:
        x = float(v)
        return x if x == x else 0.0
    except (TypeError, ValueError):
        return 0.0


def _parse_qmt_snapshot(path: Path, expected_ymd: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = path.read_bytes().decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return None
        obj, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(obj, dict):
            return None
        snap_dt = str(obj.get("as_of_date") or str(obj.get("captured_at") or "")[:10]).replace("-", "")
        if snap_dt and snap_dt != expected_ymd:
            return None
        return obj
    except Exception:
        return None


def _fetch_tencent_full_market(
    codes: list[str], is_st_list: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
    n = len(codes)
    open_arr, prev_arr, valid_arr = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)
    quotes: dict[str, dict[str, Any]] = {}
    failed_chunks: list[str] = []
    c2j = {str(c).zfill(6): idx for idx, c in enumerate(codes)}
    clean_codes = [str(c).zfill(6) for c in codes if not str(c).zfill(6).startswith(("4", "8", "92"))]
    for i in range(0, len(clean_codes), 450):
        chunk = clean_codes[i : i + 450]
        q_str = ",".join(("sh" if c[0] in ("6", "9") else "sz") + c for c in chunk)
        raw = ""
        last_exc: Exception | None = None
        for _try in range(2):
            try:
                raw = urllib.request.urlopen(f"http://qt.gtimg.cn/q={q_str}", timeout=8).read().decode("gbk", errors="ignore")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            failed_chunks.append(f"chunk_{i}:{str(last_exc)[:80]}")
            print(f"[A1C-QT-ERR] chunk {i}..{i+len(chunk)} failed: {last_exc}")
            continue
        for line in raw.strip().split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            if len(f) < 10 or not f[2]:
                continue
            c = str(f[2]).strip().zfill(6)
            j = c2j.get(c, -1)
            if j < 0:
                continue
            nm = str(f[1] or "")
            st_flag = bool(is_st_list[j]) or ("ST" in nm.upper()) or ("退" in nm)
            px, prev_c, open_p, vol = _safe_float(f[3]), _safe_float(f[4]), _safe_float(f[5]), _safe_float(f[6])
            amt_wan = _safe_float(f[37]) if len(f) > 37 else 0.0
            turn_pct = _safe_float(f[38]) if len(f) > 38 and f[38] else None
            vr = _safe_float(f[49]) if len(f) > 49 and f[49] else None
            if open_p > 0 and prev_c > 0 and vol > 0 and not st_flag:
                open_arr[j], prev_arr[j], valid_arr[j] = open_p, prev_c, True
            quotes[c] = {
                "code": c, "name": nm, "price": px or None, "prev_close": prev_c or None,
                "open": (open_p if open_p > 0 else None),
                "open_gap_pct": round((open_p / prev_c - 1.0) * 100.0, 2) if (open_p > 0 and prev_c > 0) else None,
                "volume": vol or None, "turnover": round(amt_wan / 10000.0, 4) if amt_wan > 0 else None,
                "turnover_rate": turn_pct or None, "volume_ratio": vr or None, "source": "tencent_qt",
                "quote_date": (str(f[30]).strip()[:8] if len(f) > 30 and f[30] else ""),
            }
    if failed_chunks:
        quotes["__fetch_errors__"] = {"errors": failed_chunks}
    return open_arr, prev_arr, valid_arr, quotes


def load_full_market_0925_for_a1c(
    a1c_ctx: dict[str, Any], today_yyyymmdd: str, allow_tencent_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]], dict[str, Any]]:
    """Load 09:25 full-market snapshot (QMT 0925 -> QMT live -> Tencent 5200 batch; zero EM/yfinance)."""
    codes = [str(c).zfill(6) for c in a1c_ctx["codes"]]
    is_st_list = [int(x) for x in a1c_ctx["is_st"]]
    names_list = [str(x or c) for c, x in zip(codes, a1c_ctx.get("names") or codes)]
    n, c2j = len(codes), {c: idx for idx, c in enumerate(codes)}
    for src_tag, qpath in [("qmt_0925", QMT_BRIDGE_DIR / f"full_market_0925_{today_yyyymmdd}.json"), ("qmt_live", QMT_BRIDGE_DIR / f"full_market_live_{today_yyyymmdd}.json")]:
        obj = _parse_qmt_snapshot(qpath, today_yyyymmdd)
        if not obj:
            continue
        stocks = obj.get("stocks") or {}
        open_arr, prev_arr, valid_arr = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)
        quotes: dict[str, dict[str, Any]] = {}
        for raw_k, item in stocks.items():
            if not isinstance(item, dict):
                continue
            c = str(raw_k).split(".")[0].strip().zfill(6)
            j = c2j.get(c, -1)
            if j < 0:
                continue
            nm = str(item.get("name") or names_list[j] or c)
            st_flag = bool(is_st_list[j]) or ("ST" in nm.upper()) or ("退" in nm)
            open_p, prev_c, last_p = _safe_float(item.get("open")), _safe_float(item.get("lastClose")), _safe_float(item.get("lastPrice"))
            vol, amt = _safe_float(item.get("volume")), _safe_float(item.get("amount"))
            if open_p > 0 and prev_c > 0 and vol > 0 and not st_flag:
                open_arr[j], prev_arr[j], valid_arr[j] = open_p, prev_c, True
            quotes[c] = {
                "code": c, "name": nm, "price": (last_p if last_p > 0 else (open_p if open_p > 0 else None)), "prev_close": prev_c or None,
                "open": (open_p if open_p > 0 else None),
                "open_gap_pct": round((open_p / prev_c - 1.0) * 100.0, 2) if (open_p > 0 and prev_c > 0) else None,
                "volume": vol or None, "turnover": round(amt / 1e8, 4) if amt > 0 else None,
                "turnover_rate": None, "volume_ratio": None, "source": src_tag,
                "quote_date": str(today_yyyymmdd)[:8],
            }
        v_cnt = int(valid_arr.sum())
        if v_cnt >= 3500:
            return open_arr, prev_arr, valid_arr, quotes, {"source": src_tag, "path": str(qpath), "captured_at": obj.get("captured_at"), "valid_open": v_cnt, "total_raw": len(stocks), "failed_chunks": [], "failed_chunk_cnt": 0, "critical": False}
    if not allow_tencent_fallback:
        return np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool), {}, {"source": "NONE", "valid_open": 0, "failed_chunks": [], "failed_chunk_cnt": 0, "critical": True}
    open_arr, prev_arr, valid_arr, quotes = _fetch_tencent_full_market(codes, is_st_list)
    err_meta = quotes.pop("__fetch_errors__", {}) or {}
    f_chunks = list(err_meta.get("errors") or [])
    v_cnt = int(valid_arr.sum())
    return open_arr, prev_arr, valid_arr, quotes, {
        "source": "tencent_qt_5200", "path": None, "captured_at": None,
        "valid_open": v_cnt, "total_raw": len(quotes),
        "failed_chunks": f_chunks, "failed_chunk_cnt": len(f_chunks),
        "critical": bool(f_chunks) or (v_cnt < 3500),
    }


def _build_pit_sw3_buw_ctx(env: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly PIT <= cutoff Buwen theme master matrix & overseas mask directly from raw files."""
    T, N = int(env["T"]), int(env["N"])
    dates = env["cal"]
    codes = [str(c).zfill(6) for c in env["codes"]]
    c2j = {c: j for j, c in enumerate(codes)}

    tax = json.loads(BUWEN_TAX_JSON.read_text(encoding="utf-8"))
    sw3_rules = tax.get("sw3_default_map", {})
    master = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "primary_theme", "chain", "source"])
    master["c6"] = master["code6"].astype(str).str.zfill(6)
    ov_map = {
        str(r.c6): str(r.primary_theme)
        for r in master[master["source"].isin(["buwen_override", "buwen_knowledge"])].itertuples(index=False)
    }
    ovs_set = set(master.loc[master["chain"] == "海外链", "c6"])
    is_overseas = np.array([c in ovs_set for c in codes], dtype=bool)

    sw_df = pd.read_parquet(SW_PIT_PQ)
    sw = sw_df[sw_df["start_date"].astype(str) <= cutoff].copy()
    sw["end_s"] = sw["end_date"].fillna("9999-12-31").astype(str)
    sw["st_s"] = sw["start_date"].astype(str)
    sw_cw = sw[sw["st_s"] <= "2021-12-31"]
    sw21 = sw_cw[sw_cw["is_sw2021"] & sw_cw["sw3"].notna()].sort_values(["code", "st_s"]).drop_duplicates("code", keep="first")[["code", "sw3"]].rename(columns={"sw3": "sw3_21"})
    sw14 = sw_cw[~sw_cw["is_sw2021"]].sort_values(["code", "st_s"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    cw = sw14.merge(sw21, on="code", how="inner").groupby(["industry_code", "sw3_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt", "sw3_21"], ascending=[True, False, True], kind="mergesort"
    ).drop_duplicates("industry_code", keep="first")
    ic_to_sw3 = dict(zip(cw["industry_code"].astype(str), cw["sw3_21"].astype(str)))

    sw3_list = sorted(sw["sw3"].dropna().unique().tolist())
    def _map_buw(s3: str) -> str:
        return str(sw3_rules[s3]["theme"]) if s3 in sw3_rules else s3

    th_list = sorted(set(ov_map.values()) | {_map_buw(s3) for s3 in sw3_list})
    th2k = {s: i for i, s in enumerate(th_list)}
    stock_th = np.full((T, N), -1, dtype=np.int16)
    for r in sw.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6))
        if j is None:
            continue
        s3 = str(r.sw3) if pd.notna(r.sw3) else ic_to_sw3.get(str(r.industry_code), "")
        if not s3:
            continue
        kt = th2k.get(_map_buw(s3), -1)
        if kt < 0:
            continue
        i0 = max(0, int(np.searchsorted(dates, str(r.st_s), side="left")))
        i1 = min(T - 1, int(np.searchsorted(dates, str(r.end_s), side="right")) - 1)
        if i1 >= i0:
            stock_th[i0 : i1 + 1, j] = kt
    for c6, pth in ov_map.items():
        j = c2j.get(c6)
        if j is not None and pth in th2k:
            stock_th[:, j] = th2k[pth]
    return {"stock_th": stock_th, "KT": len(th_list), "th_list": th_list, "is_overseas": is_overseas}


def _load_sub_d1_mat(env: dict[str, Any], cutoff: str) -> np.ndarray:
    """Compute exact (T, KS) SUB_THEME Table-2 d1_inst tie-breaker for L4.4B project_t2_atoms_to_df parity."""
    T, KS = int(env["T"]), len(SUB_THEME_IDS)
    sub_d1 = np.zeros((T, KS), dtype=np.float32)
    cols = [
        "trade_date", "theme_layer", "theme_id",
        "F_big_core_up_2d", "F_big_core_net", "F_rel_spread_ratio_2d",
        "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi", "F_amt_share_2d_chg",
    ]
    assert all(not str(c).startswith(FORBIDDEN_PREFIX) for c in cols)
    mr = pd.read_parquet(MAINLINE_PQ, columns=cols, filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SUB_THEME")])
    assert not any(str(c).startswith(FORBIDDEN_PREFIX) for c in mr.columns)
    if mr.empty:
        return sub_d1
    def _v(c: str) -> np.ndarray:
        return np.nan_to_num(pd.to_numeric(mr[c], errors="coerce").to_numpy(np.float32), nan=0.0)
    d1_inst = (25.0 * (
        0.5 * np.clip(_v("F_big_core_up_2d") / 4.0, 0.0, 1.0) + 0.5 * np.clip(_v("F_big_core_net") / 3.0, 0.0, 1.0)
        + np.clip(_v("F_rel_spread_ratio_2d") / 0.50, 0.0, 1.0)
        + 0.5 * np.clip(_v("F_lhb_inst_cnt_2d") / 4.0, 0.0, 1.0) + 0.5 * np.clip(_v("F_lhb_inst_net_2d_yi") / 2.0, 0.0, 1.0)
        + np.clip(_v("F_amt_share_2d_chg") / 0.004, 0.0, 1.0)
    )).astype(np.float32)
    sub_to_k = {s: i for i, s in enumerate(SUB_THEME_IDS)}
    ti = mr["trade_date"].astype(str).map(env["d2i"]).fillna(-1).to_numpy(np.int32)
    ki = mr["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (ki >= 0)
    sub_d1[ti[ok], ki[ok]] = d1_inst[ok]
    return sub_d1


def _load_us_short_cover_series(cal: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Load strictly causal (us_dt <= A_date - 1d <= cutoff) NVDA & SOXX deep-drawdown reversal flags."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    us = pd.read_parquet(
        US_DB / "all_daily.parquet", columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", ["NVDA"]), ("date", ">=", pd.Timestamp("2020-06-01")), ("date", "<=", pd.Timestamp(cutoff))],
    )
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    us = us[us["us_dt"] <= cutoff].sort_values("us_dt").drop_duplicates("us_dt")
    nv_ac = us["adj_close"].astype(float)
    us["r1"] = nv_ac / nv_ac.shift(1) - 1.0
    us["r3"] = nv_ac / nv_ac.shift(3) - 1.0
    us["r5"] = nv_ac / nv_ac.shift(5) - 1.0
    us["dd60_p"] = nv_ac.shift(1) / nv_ac.shift(1).rolling(60, min_periods=10).max() - 1.0
    us["us_ts"] = pd.to_datetime(us["us_dt"])

    soxx = pd.read_parquet(US_DB / "sectors" / "SOXX.parquet").reset_index()
    dc = "date" if "date" in soxx.columns else ("Date" if "Date" in soxx.columns else soxx.columns[0])
    sdt = pd.to_datetime(soxx[dc])
    if isinstance(sdt.dtype, pd.DatetimeTZDtype):
        sdt = sdt.dt.tz_localize(None)
    soxx["us_ts"] = sdt
    soxx = soxx[soxx["us_ts"] <= pd.Timestamp(cutoff)].sort_values("us_ts")
    sac = soxx["adj_close" if "adj_close" in soxx.columns else "close"].astype(float)
    soxx["r1"] = sac / sac.shift(1) - 1.0
    soxx["r3"] = sac / sac.shift(3) - 1.0
    soxx["r5"] = sac / sac.shift(5) - 1.0
    soxx["dd60_p"] = sac.shift(1) / sac.shift(1).rolling(60, min_periods=10).max() - 1.0

    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    m_nv = pd.merge_asof(cal_df, us[["us_ts", "r1", "r3", "r5", "dd60_p"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
    m_sx = pd.merge_asof(cal_df, soxx[["us_ts", "r1", "r3", "r5", "dd60_p"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
    return {
        "nv_r1": m_nv["r1"].fillna(0.0).to_numpy(np.float32), "nv_r3": m_nv["r3"].fillna(0.0).to_numpy(np.float32),
        "nv_r5": m_nv["r5"].fillna(0.0).to_numpy(np.float32), "nv_dd60_p": m_nv["dd60_p"].fillna(0.0).to_numpy(np.float32),
        "sx_r1": m_sx["r1"].fillna(0.0).to_numpy(np.float32), "sx_r3": m_sx["r3"].fillna(0.0).to_numpy(np.float32),
        "sx_r5": m_sx["r5"].fillna(0.0).to_numpy(np.float32), "sx_dd60_p": m_sx["dd60_p"].fillna(0.0).to_numpy(np.float32),
    }


def _load_top50_pm_index(cutoff: str) -> dict[str, Any]:
    """Load strictly PIT <= cutoff Top-50 active equity PM roster & holdings index."""
    ros = pd.read_parquet(PM_ROSTER_PQ, columns=["year", "fund_code", "rank_end_date"])
    ros["fund_code"] = ros["fund_code"].astype(str).str.zfill(6)
    ros = ros[ros["rank_end_date"].astype(str).str[:10] <= cutoff].copy()
    ros_by_yr = {int(y): set(g["fund_code"]) for y, g in ros.groupby("year")}
    fund_min_unlock = {fc: f"{int(y) + 1}-01-01" for fc, y in ros.groupby("fund_code")["year"].min().items()}

    pm = pd.read_parquet(PM_HOLD_PQ, columns=["fund_code", "report_date", "pit_avail_date", "stock_code", "is_ashare"])
    pm = pm[pm["is_ashare"].astype(bool)].copy()
    pm["fund_code"] = pm["fund_code"].astype(str).str.zfill(6)
    pm["c6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
    pm["avail"] = pm["pit_avail_date"].astype(str).str[:10]
    pm["rdate"] = pm["report_date"].astype(str).str[:10]
    pm["unlock"] = pm["fund_code"].map(fund_min_unlock).fillna("2099-12-31")
    pm = pm[(pm["avail"] <= cutoff) & (pm["unlock"] <= cutoff)].copy()
    pm_meta = pm[["fund_code", "avail", "rdate", "unlock"]].drop_duplicates().sort_values(["fund_code", "rdate"])
    pm_by_c6 = {c: (g["fund_code"].to_numpy(), g["rdate"].to_numpy()) for c, g in pm.groupby("c6", sort=False)}
    return {"ros_by_yr": ros_by_yr, "pm_meta": pm_meta, "pm_by_c6": pm_by_c6}


def _query_pm1_cnt_day(pm_ctx: dict[str, Any], sig_date: str, codes: np.ndarray) -> np.ndarray:
    """Compute strictly PIT (avail < sig_date, unlock <= sig_date) Top-50 prior-year PM holder count."""
    yr = int(sig_date[:4])
    p1 = pm_ctx["ros_by_yr"].get(yr - 1, set())
    pm_meta = pm_ctx["pm_meta"]
    sub_m = pm_meta[(pm_meta["avail"] < sig_date) & (pm_meta["unlock"] <= sig_date)]
    lat = sub_m.groupby("fund_code")["rdate"].max().to_dict() if not sub_m.empty else {}
    pm_by_c6 = pm_ctx["pm_by_c6"]
    out = np.zeros(len(codes), dtype=np.float32)
    for ri, c6 in enumerate(codes):
        rec = pm_by_c6.get(str(c6).zfill(6))
        if rec is None:
            continue
        fcs, rds = rec
        c1 = 0
        for fc_k, rd_k in zip(fcs, rds):
            if fc_k in p1 and lat.get(fc_k) == rd_k:
                c1 += 1
        out[ri] = float(c1)
    return out


def _build_ev_ti_map(df: pd.DataFrame, cal: np.ndarray, allow_t_edge: bool = True) -> dict[str, np.ndarray]:
    if df.empty:
        return {}
    T = len(cal)
    lim = T if allow_t_edge else (T - 1)
    out: dict[str, np.ndarray] = {}
    for c6, g in df.groupby("code6", sort=False):
        ix = np.searchsorted(cal, g["eff_dt"].to_numpy(), side="left")
        ix = ix[ix <= lim] if allow_t_edge else ix[ix < T]
        if len(ix):
            out[c6] = np.sort(ix.astype(np.int32))
    return out


def _flag_90d_t1(ev_map: dict[str, np.ndarray], cand_ti: np.ndarray, cand_c6: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros(len(cand_ti), dtype=bool)
    if not ev_map:
        return out
    by_c: dict[str, list[int]] = defaultdict(list)
    for ri, c6 in enumerate(cand_c6):
        if c6 in ev_map:
            by_c[c6].append(ri)
    for c6, r_idxs in by_c.items():
        ev = ev_map[c6]
        tq = np.minimum(cand_ti[r_idxs] + 1, T)
        hi = np.searchsorted(ev, tq, side="right")
        lo = np.searchsorted(ev, tq - 89, side="left")
        out[r_idxs] = (hi > lo)
    return out


def _eval_notices_90d_t1(
    cand_ti: np.ndarray, cand_c6: np.ndarray, cal: np.ndarray, cutoff: str,
    notice_cutoff_ts: str | None = None,
) -> dict[str, Any]:
    """Evaluate 90d T+1 09:25 tox_raw and W5B decomposition (has_fatal, has_hard_p, has_alert, has_red)."""
    M, T = len(cand_ti), len(cal)
    empty = {
        "tox_raw": np.zeros(M, dtype=np.int8), "has_fatal": np.zeros(M, dtype=bool),
        "has_hard_p": np.zeros(M, dtype=bool), "has_alert": np.zeros(M, dtype=bool),
        "has_red": np.zeros(M, dtype=bool), "max_cn_ts": "",
    }
    if M == 0:
        return empty
    req_c6 = set(cand_c6.tolist())
    max_cn_ts = ""
    ntc_err = ""
    tdf = pd.DataFrame()
    if not CNINFO_DB.exists():
        ntc_err = f"MISSING_CNINFO_DB:{CNINFO_DB}"
    else:
        try:
            con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
            row_mx = con.execute("SELECT MAX(pub_datetime_cst) FROM notices").fetchone()
            max_cn_ts = str(row_mx[0] or "") if row_mx else ""
            sql_base = (
                "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE "
                + ("pub_datetime_cst <= ?" if notice_cutoff_ts else "trade_date_avail <= ?")
                + " AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')"
            )
            tdf = pd.read_sql_query(sql_base, con, params=(notice_cutoff_ts or cutoff,))
            con.close()
            tdf["code6"] = tdf["sec_code"].astype(str).str[:6].str.zfill(6)
            tdf = tdf[tdf["code6"].isin(req_c6) & tdf["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
        except Exception as exc:
            ntc_err = f"ERR_CNINFO_READ:{str(exc)[:120]}"
    if not tdf.empty:
        tdf["pub_dt"] = tdf["pub_datetime_cst"].astype(str).str[:10]
        tdf["pub_hm"] = tdf["pub_datetime_cst"].astype(str).str[11:16]
        tdf["eff_dt"] = np.where(tdf["pub_hm"] <= "09:25", tdf["pub_dt"], pd.to_datetime(tdf["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
        ttl_s = tdf["title"].astype(str)
        is_fatal = ttl_s.str.contains(RE_FATAL)
        is_red = ttl_s.str.contains(RE_RED) & (~is_fatal)
        is_alert = ttl_s.str.contains(RE_ALERT) & (~is_fatal) & (~is_red)
    else:
        is_fatal = is_red = is_alert = pd.Series(dtype=bool)

    parts_p = []
    for p_pq in (REG_TOX_16_PQ, REG_TOX_5Y_PQ):
        if p_pq.exists():
            parts_p.append(pd.read_parquet(p_pq, columns=["sec_code", "pub_datetime_cst", "title"]))
    if parts_p:
        pall = pd.concat(parts_p, ignore_index=True)
        pall["code6"] = pall["sec_code"].astype(str).str[:6].str.zfill(6)
        p_ts = pall["pub_datetime_cst"].astype(str)
        m_p = (p_ts <= notice_cutoff_ts) if notice_cutoff_ts else (p_ts.str[:10] <= cutoff)
        pall = pall[m_p & pall["code6"].isin(req_c6)].copy()
        if not pall.empty:
            pall["pub_dt"] = pall["pub_datetime_cst"].astype(str).str[:10]
            pall["pub_hm"] = pall["pub_datetime_cst"].astype(str).str[11:16]
            pall["eff_dt"] = np.where(pall["pub_hm"] <= "09:25", pall["pub_dt"], pd.to_datetime(pall["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
            pall = pall[pall["title"].astype(str).str.contains(RE_HARD_P)]
    else:
        pall = pd.DataFrame()

    return {
        "tox_raw": _flag_90d_t1(_build_ev_ti_map(tdf, cal, True), cand_ti, cand_c6, T).astype(np.int8),
        "has_fatal": _flag_90d_t1(_build_ev_ti_map(tdf[is_fatal], cal, True), cand_ti, cand_c6, T) if not tdf.empty else np.zeros(M, dtype=bool),
        "has_red": _flag_90d_t1(_build_ev_ti_map(tdf[is_red], cal, True), cand_ti, cand_c6, T) if not tdf.empty else np.zeros(M, dtype=bool),
        "has_alert": _flag_90d_t1(_build_ev_ti_map(tdf[is_alert], cal, True), cand_ti, cand_c6, T) if not tdf.empty else np.zeros(M, dtype=bool),
        "has_hard_p": _flag_90d_t1(_build_ev_ti_map(pall, cal, True), cand_ti, cand_c6, T) if not pall.empty else np.zeros(M, dtype=bool),
        "max_cn_ts": max_cn_ts,
        "err": ntc_err,
    }


def _load_cb_names_map(cutoff: str) -> dict[str, list[tuple[str, int, str]]]:
    if not CB_PIT_PQ.exists():
        return {}
    cb = pd.read_parquet(CB_PIT_PQ, columns=["pit_avail_date", "code", "name"])
    cb["c6"] = cb["code"].astype(str).str[:6].str.zfill(6)
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["dt"] <= cutoff].drop_duplicates(["c6", "dt", "name"])
    out: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for c6, dt, nm_s in zip(cb["c6"], cb["dt"], cb["name"]):
        if nm_s:
            out[c6].append((dt, 3, str(nm_s).strip().replace(" ", "")))
    return out


def _lookup_pit_names_day(
    codes_req: set[str], sig_date: str, fallback_map: dict[str, str], cb_names: dict[str, list[tuple[str, int, str]]],
) -> dict[str, str]:
    if not codes_req:
        return {}
    nm_ev: dict[str, list[tuple[str, int, str]]] = {c: [x for x in cb_names.get(c, []) if x[0] <= sig_date] for c in codes_req}
    c_list = sorted(codes_req)
    ph = ",".join("?" * len(c_list))
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        for sc_c, pub_s, nm_s in con.execute(
            f"SELECT sec_code, substr(pub_datetime_cst,1,10), sec_name FROM notices WHERE sec_code IN ({ph}) AND pub_datetime_cst <= ?",
            c_list + [sig_date + " 15:00:00"],
        ):
            if nm_s:
                nm_ev.setdefault(str(sc_c).zfill(6), []).append((str(pub_s), 2, str(nm_s).strip().replace(" ", "")))
        con.close()
    if ZT_DB.exists():
        con_z = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
        for dt_s, sc_c, nm_s in con_z.execute(
            f"SELECT trade_date, sec_code, sec_name FROM zt_micro_tape WHERE sec_code IN ({ph}) AND trade_date <= ?",
            c_list + [sig_date],
        ):
            if nm_s:
                nm_ev.setdefault(str(sc_c).zfill(6), []).append((str(dt_s)[:10], 1, str(nm_s).strip().replace(" ", "")))
        con_z.close()
    out: dict[str, str] = {}
    for c in c_list:
        evs = sorted(nm_ev.get(c, []), key=lambda y: (y[0], y[1]))
        out[c] = evs[-1][2] if evs else str(fallback_map.get(c, "")).strip().replace(" ", "")
    return out


def _load_policy_counterattack_ctx(env: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Load strictly PIT (<= cutoff) +2 hard policy events and market counterattack ignition arrays."""
    cal = env["cal"]
    T = len(cal)
    d2i = env["d2i"]
    has_p2_day = np.zeros(T, dtype=bool)
    if POLICY_EVENTS_PQ.exists():
        ev = pd.read_parquet(POLICY_EVENTS_PQ, columns=["event_date", "tradable_date", "market_rescue_signal"])
        ev = ev[ev["tradable_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        ev = ev[(ev["tradable_date"].astype(str) <= cutoff) & (ev["event_date"].astype(str) <= cutoff)]
        for td, sig in zip(ev["tradable_date"].astype(str), ev["market_rescue_signal"]):
            if int(sig) == 2 and td in d2i:
                has_p2_day[d2i[td]] = True
    has_p2_5td = pd.Series(has_p2_day.astype(int)).rolling(6, min_periods=1).max().to_numpy() > 0

    up_ratio_t = np.full(T, np.nan, dtype=np.float64)
    bench_ret_t = np.full(T, np.nan, dtype=np.float64)
    if POLICY_PANEL_PQ.exists():
        dp = pd.read_parquet(POLICY_PANEL_PQ, columns=["date", "up_ratio", "bench_cc_ret"])
        dp["ds"] = pd.to_datetime(dp["date"]).dt.strftime("%Y-%m-%d")
        dp = dp[dp["ds"] <= cutoff]
        for ds_v, ur, br_r in zip(dp["ds"], dp["up_ratio"], dp["bench_cc_ret"]):
            if ds_v in d2i:
                ti = d2i[ds_v]
                if np.isfinite(ur):
                    up_ratio_t[ti] = float(ur)
                if np.isfinite(br_r):
                    bench_ret_t[ti] = float(br_r)
    # Safe live fallback for any trailing day not yet written to policy panel
    c3 = env["c300_c"].astype(np.float64)
    for ti in range(1, T):
        if not np.isfinite(bench_ret_t[ti]):
            bench_ret_t[ti] = float(c3[ti] / max(c3[ti - 1], 1e-6) - 1.0) if (np.isfinite(c3[ti]) and np.isfinite(c3[ti - 1]) and c3[ti - 1] > 0) else 0.0
        if not np.isfinite(up_ratio_t[ti]):
            m_ok = env["ht"][ti] & env["ht"][ti - 1] & (env["ac_ff"][ti - 1] > 0)
            up_ratio_t[ti] = float(np.mean(env["ac_ff"][ti, m_ok] > env["ac_ff"][ti - 1, m_ok])) if m_ok.any() else 0.0
    up_ratio_t = np.nan_to_num(up_ratio_t, nan=0.0)
    bench_ret_t = np.nan_to_num(bench_ret_t, nan=0.0)
    return {"has_p2_5td": has_p2_5td, "up_ratio_t": up_ratio_t, "bench_ret_t": bench_ret_t}


def build_l46_aux_ctx(env: dict[str, Any], cutoff: str | None = None) -> dict[str, Any]:
    """Build strictly PIT <= cutoff auxiliary context for L4.6 T10_Lean4_Spread without _cache."""
    max_cut = str(cutoff or env["as_of"])
    sw3_ctx = _build_pit_sw3_buw_ctx(env, max_cut)
    sub_d1 = _load_sub_d1_mat(env, max_cut)
    us_sc = _load_us_short_cover_series(env["cal"], max_cut)
    pm_ctx = _load_top50_pm_index(max_cut)
    cb_names = _load_cb_names_map(max_cut)
    pol_ctx = _load_policy_counterattack_ctx(env, max_cut)
    return {**sw3_ctx, "sub_d1": sub_d1, "us_sc": us_sc, "pm_ctx": pm_ctx, "cb_names": cb_names, "pol_ctx": pol_ctx, "cutoff": max_cut}


def _build_zsxq_b6_day_ctx(
    env: dict[str, Any], aux: dict[str, Any], t: int, target_date: str,
    overlay_pq: Path | None = None, spec: dict[str, Any] = FROZEN_L46_SPEC,
) -> dict[str, Any]:
    """Build strictly PIT F5A_B6_PURITY60 (56-family + ~clean_existing + fam_share>=60%) day override."""
    if (not bool(spec.get("zsxq_b6_enabled", True))) or (target_date < str(spec.get("zsxq_win_start", "2025-02-13"))):
        return {"active": False, "meta": {"status": "PRE_WINDOW", "target_date": target_date, "n_replaced": 0, "critical": False}}
    cand_p = Path(overlay_pq) if overlay_pq is not None else (ZSXQ_THEME_OVERLAY_PQ if ZSXQ_THEME_OVERLAY_PQ.exists() else ZSXQ_THEME_OVERLAY_SHADOW_PQ)
    if not cand_p.exists():
        print(f"[ZSXQ-B6-ERROR] Missing overlay parquet {cand_p}; fail-closed critical=True")
        return {"active": False, "meta": {"status": "MISSING_FALLBACK", "path": str(cand_p), "target_date": target_date, "n_replaced": 0, "critical": True}}
    try:
        ov_df = pd.read_parquet(cand_p)
    except Exception as exc:
        print(f"[ZSXQ-B6-ERROR] Failed reading {cand_p}: {exc}; fail-closed critical=True")
        return {"active": False, "meta": {"status": "READ_ERROR_FALLBACK", "err": str(exc)[:120], "path": str(cand_p), "target_date": target_date, "n_replaced": 0, "critical": True}}
    if ov_df.empty:
        print(f"[ZSXQ-B6-ERROR] Empty overlay {cand_p}; fail-closed critical=True")
        return {"active": False, "meta": {"status": "EMPTY_FALLBACK", "path": str(cand_p), "target_date": target_date, "n_replaced": 0, "critical": True}}
    ov_df["as_of_date"] = ov_df["as_of_date"].astype(str).str[:10]
    ov_pit = ov_df[ov_df["as_of_date"] <= target_date]
    if ov_pit.empty:
        ov_asof = str(ov_df["as_of_date"].max())[:10]
        print(f"[ZSXQ-B6-ERROR] Future PIT violation ov_asof={ov_asof} > target_date={target_date}; blocked critical=True")
        return {"active": False, "meta": {"status": "FUTURE_PIT_BLOCKED", "ov_asof": ov_asof, "target_date": target_date, "path": str(cand_p), "n_replaced": 0, "critical": True}}
    ov_asof = str(ov_pit["as_of_date"].max())[:10]
    ov_df = ov_pit[ov_pit["as_of_date"] == ov_asof].copy()
    lag_days = int((pd.Timestamp(target_date) - pd.Timestamp(ov_asof)).days)
    max_lag_crit = max(5, int(spec.get("zsxq_b6_max_lag_days", 3)))
    if lag_days > 0:
        print(f"[ZSXQ-B6-WARN] Overlay lags {lag_days}d ({ov_asof} vs {target_date})")

    N = int(env["N"])
    c2j = {str(c).zfill(6): j for j, c in enumerate(env["codes"])}
    clean = np.zeros(N, dtype=bool)
    if THEME_MASTER_PQ.exists():
        tm = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "source"])
        for r in tm.itertuples(index=False):
            if str(r.source) in ("buwen_override", "buwen_knowledge", "sw3_rule"):
                j = c2j.get(str(r.code6).zfill(6))
                if j is not None:
                    clean[j] = True
    if CB_PIT_PQ.exists():
        cb = pd.read_parquet(CB_PIT_PQ, columns=["record_type", "pit_avail_date", "code", "item_name"])
        cb = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= target_date)].copy()
        if not cb.empty:
            cb["c6"] = cb["code"].astype(str).str.zfill(6)
            cb = cb[cb["c6"].isin(c2j)]
            m_rx = [re.compile("|".join(wrap_term(x) for x in terms)) for terms in MAINOP_STRICT_TERMS.values()]
            hit_items = {s: any(rx.search(s) for rx in m_rx) for s in set(cb["item_name"].astype(str))}
            for c6 in cb.loc[cb["item_name"].astype(str).map(hit_items), "c6"].unique():
                clean[c2j[c6]] = True
    clean &= (env["sub_mask"][t] != 0)

    k_thr = int(spec.get("zsxq_b6_k_thr", 3))
    min_sh = float(spec.get("zsxq_b6_min_share", 0.60))
    rep_flag = np.zeros(N, dtype=bool)
    rep_fam_idx = np.full(N, -1, dtype=np.int16)
    has_fam_col = "fam_id" in ov_df.columns
    for r in ov_df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        j = c2j.get(c6)
        if j is None or clean[j]:
            continue
        cnt_v = int(getattr(r, "fam_cnt", getattr(r, "zsxq_primary_cnt", 0)))
        sh_v = float(getattr(r, "fam_share", getattr(r, "zsxq_primary_share", 0.0)))
        if cnt_v < k_thr or sh_v < min_sh:
            continue
        fid = str(r.fam_id) if has_fam_col else SUB_TO_FAM.get(str(r.zsxq_primary_sub), "")
        fi = FAM_TO_IDX.get(fid, -1)
        if fi >= 0:
            rep_flag[j] = True
            rep_fam_idx[j] = fi

    sub_mask_t = env["sub_mask"][t]
    fam_mask_orig = np.zeros(N, dtype=np.uint64)
    for si, sid in enumerate(SUB_THEME_IDS):
        fi = FAM_TO_IDX[SUB_TO_FAM[sid]]
        m_on = (sub_mask_t & (np.uint64(1) << np.uint64(si))) != 0
        fam_mask_orig = np.where(m_on, fam_mask_orig | (np.uint64(1) << np.uint64(fi)), fam_mask_orig)
    fam_mask_eff = np.where(rep_flag, np.uint64(1) << np.maximum(rep_fam_idx, 0).astype(np.uint64), fam_mask_orig)

    KF = len(FAM_IDS)
    sub_to_k = {s: i for i, s in enumerate(SUB_THEME_IDS)}
    nc_s = np.nan_to_num(env["sub_nc"][t], nan=0.0)
    t4_s = np.nan_to_num(env["sub_t4"][t], nan=50.0)
    sp2_s, ext_s = env["sub_sp2"][t], env["sub_ext"][t]
    brk_s = env["sub_brk"][t].astype(np.float32)
    fam_t4 = np.zeros(KF, dtype=np.float32)
    fam_sp2, fam_ext = np.zeros(KF, dtype=np.float32), np.zeros(KF, dtype=np.float32)
    fam_brk = np.zeros(KF, dtype=bool)
    for fi, fid in enumerate(FAM_IDS):
        mems = [sub_to_k[m] for m in FAM_TO_MEMBERS[fid]]
        if len(mems) == 1:
            k = mems[0]
            fam_t4[fi], fam_sp2[fi], fam_ext[fi], fam_brk[fi] = t4_s[k], sp2_s[k], ext_s[k], bool(brk_s[k] > 0.5)
        else:
            w_raw = np.where(nc_s[mems] >= 3.0, nc_s[mems], 0.0)
            w_sum = float(w_raw.sum())
            w_fb = np.maximum(nc_s[mems], 1.0)
            w = (w_raw / w_sum) if w_sum > 0 else (w_fb / max(float(w_fb.sum()), 1.0))
            fam_t4[fi] = float((w * t4_s[mems]).sum())
            fam_sp2[fi] = float((w * sp2_s[mems]).sum())
            fam_ext[fi] = float((w * ext_s[mems]).sum())
            fam_brk[fi] = float((w * brk_s[mems]).sum()) >= 0.5

    return {
        "active": bool(rep_flag.any()), "rep_flag": rep_flag, "rep_fam_idx": rep_fam_idx,
        "fam_mask_eff": fam_mask_eff, "fam_t4": fam_t4, "fam_sp2": fam_sp2, "fam_ext": fam_ext, "fam_brk": fam_brk,
        "meta": {"status": "STALE_FALLBACK" if lag_days > max_lag_crit else ("OK" if lag_days == 0 else "OK_LAG"),
                 "ov_asof": ov_asof, "lag_days": lag_days, "critical": bool(lag_days > max_lag_crit),
                 "path": str(cand_p), "k_thr": k_thr, "min_share": min_sh, "n_replaced": int(rep_flag.sum())},
    }


def _compute_fine_sub_buw_day(
    env: dict[str, Any], aux: dict[str, Any], t: int, cand_jj: np.ndarray, b6_ctx: dict[str, Any] | None = None,
) -> np.ndarray:
    T, N = int(env["T"]), int(env["N"])
    ht, ac, is_st = env["ht"], env["ac_ff"], env["is_st"]
    ac_t = np.where(ht[t] & (ac[t] > 0), ac[t], np.nan)
    ac_p = np.where(ht[t - 20] & (ac[t - 20] > 0), ac[t - 20], np.nan) if t >= 20 else np.full(N, np.nan, dtype=np.float32)
    r20_t = (ac_t / np.maximum(ac_p, 1e-6) - 1.0).astype(np.float32)

    KT = int(aux["KT"])
    kt = aux["stock_th"][t]
    ok_th = ht[t] & (~is_st[t]) & (kt >= 0) & np.isfinite(r20_t)
    th_rk20 = np.full(KT, 0.5, dtype=np.float32)
    if t >= 20 and ok_th.any():
        kv = kt[ok_th]
        cnt = np.bincount(kv, minlength=KT)
        r20_g = np.where(cnt >= 2, np.bincount(kv, weights=r20_t[ok_th], minlength=KT) / np.maximum(cnt, 1), 0.0)
        act = cnt >= 2
        if int(act.sum()) >= 5:
            th_rk20[act] = pd.Series(r20_g[act]).rank(pct=True).to_numpy(np.float32)

    KS = len(SUB_THEME_IDS)
    sub_mask_t = env["sub_mask"][t]
    sub_r20 = np.full(KS, np.nan, dtype=np.float32)
    ok_base = ht[t] & (~is_st[t]) & np.isfinite(r20_t)
    for s in range(KS):
        ms = ok_base & ((sub_mask_t & (np.uint64(1) << np.uint64(s))) != 0)
        cs = int(ms.sum())
        if cs >= 3:
            sub_r20[s] = float(np.nansum(np.where(ms, r20_t, 0.0)) / cs)
    sub_rk20 = pd.Series(sub_r20).rank(pct=True).fillna(0.5).to_numpy(np.float32)

    bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)
    mem = (env["sub_mask"][t, cand_jj, None] & bits[None, :]) != 0
    m_big = mem & (env["sub_nc"][t][None, :] >= 5.0)
    mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
    has_sub = mem_eff.any(axis=1)
    sc_b = np.where(mem_eff, env["sub_t2"][t][None, :] + 1e-4 * aux["sub_d1"][t][None, :], -1e9)
    b_idx = np.argmax(sc_b, axis=1)
    r_sub = np.where(has_sub, sub_rk20[np.maximum(b_idx, 0)], 0.5).astype(np.float32)
    k_th_c = kt[cand_jj]
    has_th = k_th_c >= 0
    r_th = np.where(has_th, th_rk20[np.maximum(k_th_c, 0)], 0.5).astype(np.float32)
    res_orig = np.where(has_sub & has_th, 0.5 * r_sub + 0.5 * r_th, np.where(has_th, r_th, r_sub)).astype(np.float32)
    if (b6_ctx is None) or (not b6_ctx.get("active")):
        return res_orig
    m_rep = b6_ctx["rep_flag"][cand_jj]
    if not m_rep.any():
        return res_orig
    KF = len(FAM_IDS)
    fam_mask_t = b6_ctx["fam_mask_eff"]
    fam_r20 = np.full(KF, np.nan, dtype=np.float32)
    for fi in range(KF):
        ms = ok_base & ((fam_mask_t & (np.uint64(1) << np.uint64(fi))) != 0)
        cs = int(ms.sum())
        if cs >= 3:
            fam_r20[fi] = float(np.nansum(np.where(ms, r20_t, 0.0)) / cs)
    fam_rk20 = pd.Series(fam_r20).rank(pct=True).fillna(0.5).to_numpy(np.float32)
    r_sub_z = fam_rk20[np.maximum(b6_ctx["rep_fam_idx"][cand_jj], 0)]
    res_z = np.where(has_th, 0.5 * r_sub_z + 0.5 * r_th, r_sub_z).astype(np.float32)
    return np.where(m_rep, res_z, res_orig).astype(np.float32)


def _compute_w2c_60d_day(env: dict[str, Any], t: int, cand_jj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = max(0, t - 85)
    ht_w = env["ht"][lo : t + 1][:, cand_jj]
    ac_w = env["ac_ff"][lo : t + 1][:, cand_jj]
    ac_c = np.where(ht_w & (ac_w > 0), ac_w, np.nan)
    s_ac = pd.DataFrame(ac_c)
    pk60 = s_ac.rolling(60, min_periods=10).max().iloc[-1].to_numpy(np.float32)
    pk_prior = s_ac.shift(10).rolling(50, min_periods=5).max().iloc[-1].to_numpy(np.float32)
    mn_prior = s_ac.shift(10).rolling(70, min_periods=10).min().iloc[-1].to_numpy(np.float32)
    pwa = np.nan_to_num(np.where(mn_prior > 0, pk_prior / mn_prior - 1.0, 0.0), nan=0.0).astype(np.float32)
    dd60 = np.nan_to_num(np.where(pk60 > 0, ac_c[-1] / pk60 - 1.0, 0.0), nan=0.0).astype(np.float32)
    return pwa, dd60


def _score_b1_arrays(d: dict[str, np.ndarray], spec: dict[str, Any] = FROZEN_L46_SPEC) -> dict[str, np.ndarray]:
    def _a(k: str, default: float = 0.0) -> np.ndarray:
        v = np.asarray(d[k], dtype=np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    in_w8 = _a("in_w8") == 1
    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    ret, r20, r60 = _a("ret"), _a("ret_20d"), _a("ret_60d")
    dma20, dma60 = _a("dist_ma20"), _a("dist_ma60")
    pos60, dd20 = _a("prev_pos_60d_box", 0.5), _a("dd_from_20d_high")
    hr30, b180 = _a("hr30_t", 1.0), _a("brk_180d")
    is_zt, is20 = _a("is_zt"), _a("is_20cm")
    abps, avm20 = _a("stk_amt_mkt_bps"), _a("stk_amt_vs_ma20", 1.0)
    rturn, rt20 = _a("real_turn"), _a("real_turn_20d", 99.0)
    ma_bull, ma20_60 = _a("ma_bull_align"), _a("ma20_gt_ma60")
    sw2_r20, sw2_dd120, sw_r20 = _a("sw2_r20"), _a("sw2_dd120"), _a("sw2_pct_r20", 0.5)
    rk1, rk20 = _a("intra_sw2_rk_r1", 0.5), _a("intra_sw2_rk_r20", 0.5)
    inst1, inst10 = _a("stk_lhb_inst_to_amt"), _a("stk_lhb_inst_10d_to_amt20")
    fc, fyl = _a("fund_cnt"), _a("fund_yoy_log")
    ew_r5, ew_dd20, c3_dd120 = _a("ew_r5"), _a("ew_dd20"), _a("csi300_dd120")
    mkt_dd, mkt_zt20 = np.minimum(ew_dd20, c3_dd120 * 0.6), _a("mkt_zt20_cnt")
    lasa, lasa5, climax = _a("lhb_lasa_buy_pct"), _a("lhb_lasa_5d_max"), _a("climax_mine")
    pol_dom, mshk, pol_crk = _a("pol_dom_5d"), _a("pol_macro_shock"), _a("pol_crack_5d")
    pol_res10, pol_liq5 = _a("pol_rescue_10d"), _a("pol_liq_5d")
    ucid, usc20, usc60 = _a("us_cid", -1.0), _a("us_scissor_20d"), _a("us_scissor_60d")
    uex20, ur1 = _a("us_chain_ex20"), _a("us_chain_r1")
    t4, sp2, ext_zt = _a("t2_dual_t4", 40.0), _a("t2_bsub_sp2"), _a("t2_bsub_ext_zt_sh")
    brk, reg_d, ldays = _a("t2_any_brk"), _a("reg_dual") == 1, _a("listed_days")

    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    lasa5_term = pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0]) if bool(spec.get("enable_dm_lasa5", True)) else 0.0
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + lasa5_term
        + climax * -9.0 + brk * -3.5 + pwl(pol_crk, [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = (
        pwl(inst1, [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0])
        + pwl(inst10, [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    )

    pol_elig = safe & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0)) & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret >= 0.035) & (is_zt == 0) & (rk1 >= 0.88) & (fc >= 8.0) & (rturn <= 18.0)
    sc_pol_raw = np.where(
        pol_elig,
        (pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10.0, 22.0, 34.0, 42.0]) + pwl(pol_liq5, [0.0, 1.0, 2.0], [0.0, 10.0, 16.0])
         + pwl(pol_res10, [0.0, 1.0, 3.0], [0.0, 8.0, 15.0]) + pwl(pol_dom, [0.0, 1.0, 3.0], [0.0, 3.0, 6.0])
         + pwl(-c3_dd120, [0.03, 0.08, 0.16], [5.0, 16.0, 24.0]) + pwl(-sw2_dd120, [0.04, 0.12, 0.25], [2.0, 8.0, 14.0]))
        + pwl(pos60, [0.05, 0.30, 0.58], [16.0, 9.0, 0.0]) + pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
        + is20 * 10.0 + pwl(rturn, [3.0, 10.0, 18.0], [4.0, 0.0, -6.0]) + inst_bonus * 0.5 + demine,
        -1e9,
    ).astype(np.float32)

    us_elig = (
        safe & (abps >= 4.5) & (ucid >= 0) & ((usc20 >= 0.06) | (usc60 >= 0.12)) & (uex20 >= 0.05)
        & (r20 <= 0.10) & (ret >= 0.03) & (is_zt == 0) & (rk1 >= 0.85) & (avm20 >= 1.15) & (rturn <= 22.0)
        & ((ew_r5 >= -0.002) | (ur1 >= 0.04))
    )
    sc_us_raw = np.where(
        us_elig,
        (pwl(usc60, [0.05, 0.18, 0.35], [4.0, 18.0, 30.0]) + pwl(usc20, [0.05, 0.14, 0.25], [4.0, 14.0, 22.0])
         + pwl(uex20, [0.05, 0.11, 0.20], [6.0, 15.0, 22.0]) + pwl(sp2, [0.05, 0.25, 0.50], [0.0, 8.0, 14.0])
         + pwl(-c3_dd120, [0.0, 0.08, 0.16], [0.0, 10.0, 18.0]))
        + pwl(pos60, [0.10, 0.40, 0.70], [14.0, 7.0, 0.0]) + pwl(rturn, [3.0, 10.0, 22.0], [6.0, 0.0, -8.0])
        + is20 * 10.0 + inst_bonus * 0.5 + demine,
        -1e9,
    ).astype(np.float32)

    sg_elig = (
        safe & (abps >= 4.5) & (ma_bull == 1) & (rk20 >= 0.90) & (rk1 >= 0.84) & (b180 >= 0.88)
        & (r20 >= 0.18) & (r20 <= 0.85) & (r60 >= 0.25) & (sw2_r20 >= 0.02) & (ret >= 0.04) & (ret <= 0.165)
        & (is_zt == 0) & (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma60 <= 0.65) & (fc >= 4.0)
    )
    sc_sg_raw = np.where(
        sg_elig,
        (pwl(b180, [0.88, 0.95, 1.00], [4.0, 14.0, 22.0]) + pwl(sw2_r20, [0.02, 0.08, 0.18], [6.0, 15.0, 22.0])
         + pwl(r20, [0.18, 0.35, 0.60, 0.85], [10.0, 16.0, 12.0, 2.0]) + pwl(dma60, [0.10, 0.28, 0.45, 0.65], [12.0, 12.0, 4.0, -8.0])
         + pwl(rturn, [4.0, 10.0, 17.0, 25.0], [10.0, 10.0, 0.0, -10.0]) + pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 15.0])
         + pwl(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0]) + pwl(mkt_zt20, [4.0, 12.0, 24.0], [0.0, 4.0, 8.0]))
        + is20 * 15.0 + inst_bonus * 0.6 + demine,
        -1e9,
    ).astype(np.float32)

    pb_elig = (
        safe & (abps >= 4.2) & (ma20_60 == 1) & (rk20 >= 0.88) & (hr30 >= 1.50) & (r60 >= 0.45) & (r20 >= 0.08)
        & (sw2_r20 >= 0.025) & (ret <= 0.045) & (ret >= -0.05) & (is_zt == 0) & (dma20 >= -0.015) & (dma20 <= 0.20)
        & (avm20 >= 0.45) & (avm20 <= 1.15) & (rturn <= 24.0) & (fc >= 5.0)
    )
    # Note: L5.2 PB dma20 flat band replacement is applied AFTER W4A & L4.8/L5.0 (matches stage1_experiments.py)
    pb_dma20_pts = pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    sc_pb_raw = np.where(
        pb_elig,
        (pwl(abps, [4.2, 9.0, 18.0, 30.0], [8.0, 16.0, 14.0, 6.0]) + pwl(avm20, [0.45, 0.72, 1.00, 1.15], [18.0, 14.0, 6.0, 0.0])
         + pwl(sw2_r20, [0.025, 0.10, 0.22], [6.0, 15.0, 20.0]) + pwl(rturn, [3.0, 10.0, 18.0, 24.0], [8.0, 4.0, -4.0, -10.0])
         + pb_dma20_pts + pwl(-dd20, [0.05, 0.14, 0.24], [8.0, 15.0, 18.0])
         + pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 14.0]) + pwl(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0]))
        + is20 * 16.0 + inst_bonus * 0.5 + demine,
        -1e9,
    ).astype(np.float32)

    rot_elig = (
        safe & reg_d & (is_zt == 0) & (ldays >= 60.0)
        & (abps >= 2.0) & (abps <= 40.0) & (dma20 >= -0.01) & (dma60 <= 0.22)
        & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot_v10 = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0])
        + pwl(-sw2_dd120, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(dma60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
        + pwl(-c3_dd120, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd20, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0]) + inst_bonus * 0.7 + demine,
        -1e9,
    )

    sc_pol = np.where(in_w8, sc_pol_raw + float(spec["pol_off"]), -1e9)
    sc_us = np.where(in_w8, sc_us_raw + float(spec["us_off"]), -1e9)
    sc_sg = np.where(in_w8, sc_sg_raw + float(spec["sg_off"]), -1e9)
    sc_pb = np.where(in_w8, sc_pb_raw + float(spec["pb_off"]), -1e9)
    if bool(spec.get("disable_rot", False)):
        rot_elig = np.zeros(len(ret), dtype=bool)
        sc_rot = np.full(len(ret), -1e9, dtype=np.float32)
    else:
        sc_rot = np.where(sc_rot_v10 > -1e8, sc_rot_v10 + float(spec["rot_off"]), -1e9)

    stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot])
    names, holds = ["POL", "US", "SG", "PB", "ROT"], [15, 20, 10, 10, 8]
    idx = np.argmax(stk, axis=0)
    sc_base = stk[idx, np.arange(len(ret))]
    br_arr = np.array([names[k] for k in idx], dtype=object)
    h_arr = np.array([holds[k] for k in idx], dtype=np.int16)

    dim1 = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((t4 >= 58.0) | (sw_r20 >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (fyl >= 0.30))).astype(np.int16)
    rcnt = (dim1 + dim2 + dim3 + dim4).astype(np.int16)
    bonus = np.where(
        (sc_base >= float(spec["res_gate"])) & (rcnt >= 3), float(spec["res_b3"]),
        np.where((sc_base >= float(spec["res_gate"])) & (rcnt == 2), float(spec["res_b2"]), 0.0),
    )
    sc_out = np.where(sc_base > -1e8, sc_base + bonus, -1e9)
    return {
        "sc_out": sc_out, "sc_base": sc_base, "bonus": bonus, "rcnt": rcnt,
        "dim1": dim1, "dim2": dim2, "dim3": dim3, "dim4": dim4,
        "branch": br_arr, "hold_days": h_arr, "tie_ortho": b180 - 0.05 * rt20,
        "sc_pol": sc_pol, "sc_us": sc_us, "sc_sg": sc_sg, "sc_pb": sc_pb, "sc_rot": sc_rot,
        "in_w8": in_w8, "rot_elig": rot_elig, "reg_dual": reg_d,
    }


def _extract_day_b1_candidates(
    env: dict[str, Any], target_date: str, apply_t1_open_filter: bool = False,
    notice_cutoff_ts: str | None = None, b6_ctx: dict[str, Any] | None = None,
    spec: dict[str, Any] = FROZEN_L52_SPEC,
) -> dict[str, Any]:
    """Compute exact B1 features, base scores, and notice decomposition for all base_mask candidates on target_date."""
    d2i = env["d2i"]
    if target_date not in d2i:
        raise KeyError(f"target_date={target_date} not in calendar [{env['cal'][0]}..{env['cal'][-1]}]")
    t = int(d2i[target_date])
    cal, codes, tickers, board_id = env["cal"], env["codes"], env["tickers"], env["board_id"]
    T, ht, is_st = int(env["T"]), env["ht"], env["is_st"]

    amt_t_vec = env["amt_yi"][t]
    mkt_a = float(env["mkt_amt"][t])
    abps_t = (amt_t_vec / max(mkt_a, 100.0)) * 1e4
    amt_ratio_t = amt_t_vec / np.maximum(env["amt20_yi"][t], 0.05)

    base_mask = env["clean_base"][t] & ht[t] & (~is_st[t]) & (abps_t >= 1.5)
    cand_jj = np.flatnonzero(base_mask).astype(np.int32)
    M = len(cand_jj)
    if M == 0:
        return {"t": t, "M": 0, "cand_jj": cand_jj, "cand_c6": codes[:0]}

    cand_c6 = codes[cand_jj]
    cand_ti = np.full(M, t, dtype=np.int32)
    cand_sw2_i = env["stock_sw2"][t, cand_jj]
    sw2_list = env["sw2_list"]
    K2 = len(sw2_list)
    has_sw2 = (cand_sw2_i >= 0) & (cand_sw2_i < K2)
    sw2_safe = np.maximum(cand_sw2_i, 0)
    cand_sw2_str = np.where(has_sw2, sw2_list[sw2_safe], "未知")

    pol_ctx, us_ctx = env["pol_ctx"], env["us_ctx"]
    sw2_has_dom_pol = np.zeros(K2, dtype=bool)
    for dom, sw_tup in POL_SW2_MAP.items():
        if float(pol_ctx["dom_5d"][dom][t]) > 0.0:
            for ki, s in enumerate(sw2_list):
                if str(s) in sw_tup:
                    sw2_has_dom_pol[ki] = True
    pol_macro_day = (float(pol_ctx["rescue_5d"][t]) >= 1.5) or (float(pol_ctx["top_auth_5d"][t]) >= 1.5)
    sw2_us_cid = np.array([map_sw2_to_us_cid(str(s)) for s in sw2_list], dtype=np.int8)

    ret_t, intra_t = env["ret"][t, cand_jj], env["intra_ret"][t, cand_jj]
    r20_t, r60_t = env["r20"][t, cand_jj], env["r60"][t, cand_jj]
    dma20_t, dma60_t = env["dma20"][t, cand_jj], env["dma60"][t, cand_jj]
    zt20_t, ar_t = env["zt_cnt_20d"][t, cand_jj], amt_ratio_t[cand_jj]
    # Exact build_shared_feature_store.py limit-up flag (half-up round + 0.011 tolerance + min_zt_ret + listed_days > 5)
    cl_c64 = env["cl_raw"][t, cand_jj].astype(np.float64)
    ac_c64 = env["ac_ff"][t, cand_jj].astype(np.float64)
    pac_c64 = env["pac"][t, cand_jj].astype(np.float64)
    qfq_c64 = np.where((ac_c64 > 0) & np.isfinite(cl_c64) & np.isfinite(ac_c64), cl_c64 / ac_c64, 1.0)
    pre_c64 = pac_c64 * qfq_c64
    is20_c = (board_id[cand_jj] == 2) | (board_id[cand_jj] == 3)
    st_lim_c = np.where((~is20_c) & (target_date < "2026-07-06"), 1.05, np.where(is20_c, 1.20, 1.10))
    lim_c = np.where(is_st[t, cand_jj], st_lim_c, np.where(is20_c, 1.20, 1.10))
    zt_px_c64 = np.floor(pre_c64 * lim_c * 100.0 + 0.5) / 100.0
    min_zt_ret = np.where(is20_c, 0.190, 0.092)
    post_ipo_c = env["listed_d"][t, cand_jj] > 5
    is_zt_t = (
        ht[t, cand_jj] & (~is_st[t, cand_jj]) & post_ipo_c & (cl_c64 > 0) & (pre_c64 > 0)
        & (cl_c64 >= zt_px_c64 - 0.011) & (ret_t.astype(np.float64) >= min_zt_ret)
    )

    ch1 = is_zt_t | (ret_t >= 0.05) | (intra_t >= 0.05) | ((ret_t >= 0.03) & (ar_t >= 1.60))
    ch2 = ((r20_t >= 0.22) | (r60_t >= 0.32) | (zt20_t >= 2)) & (dma20_t >= -0.012) & (ar_t >= 0.52) & (ret_t >= -0.05)
    pol_hit_c = np.where(has_sw2, sw2_has_dom_pol[sw2_safe], False) | pol_macro_day
    ucid_init = np.where(has_sw2, sw2_us_cid[sw2_safe], -1)
    us_r20_init = np.where(ucid_init >= 0, us_ctx["r20"][t, np.maximum(ucid_init, 0)], np.nan)
    us_hit_c = (us_r20_init >= 0.04) & ((us_r20_init - r20_t) >= 0.04) & (dma20_t >= -0.015)
    in_w8 = (ch1 | ch2 | (pol_hit_c & (ret_t >= 0.015)) | (us_hit_c & (ret_t >= 0.015))).astype(np.int8)

    ok_t = ht[t] & (~is_st[t])
    s1_m: dict[int, np.ndarray] = {}
    s20_m: dict[int, np.ndarray] = {}
    rk1, rk20 = np.full(M, 0.5, dtype=np.float32), np.full(M, 0.5, dtype=np.float32)
    for ri in range(M):
        sid = int(cand_sw2_i[ri])
        if sid < 0:
            continue
        if sid not in s1_m:
            ms = ok_t & (env["stock_sw2"][t] == sid)
            s1_m[sid], s20_m[sid] = np.sort(env["ret"][t, ms]), np.sort(env["r20"][t, ms])
        a1, a20 = s1_m[sid], s20_m[sid]
        jv = int(cand_jj[ri])
        if len(a1) >= 2:
            rk1[ri] = float(np.searchsorted(a1, env["ret"][t, jv], side="right")) / len(a1)
            rk20[ri] = float(np.searchsorted(a20, env["r20"][t, jv], side="right")) / len(a20)

    hr30_v, b180_v = np.ones(M, dtype=np.float32), np.full(M, 0.5, dtype=np.float32)
    ppos60_v = np.full(M, 0.5, dtype=np.float32)
    ma20_60_v, ma_bull_v, climax_v = np.zeros(M, dtype=np.int8), np.zeros(M, dtype=np.int8), np.zeros(M, dtype=np.int8)
    inst10_v, lasa5_v = np.zeros(M, dtype=np.float32), np.zeros(M, dtype=np.float32)
    avm20_cur_v, avm20_prev_v = np.full(M, np.nan, dtype=np.float32), np.full(M, np.nan, dtype=np.float32)
    ac_m, ah_m, al_m, ao_m = env["ac_ff"], env["ah"], env["al"], env["ao"]
    amt_m, inst_m, lasa_m, a20_m = env["amt_yi"], env["lhb_inst"], env["lhb_lasa"], env["amt20_yi"]
    for ri, jv in enumerate(cand_jj):
        tr_pos = np.flatnonzero(ht[: t + 1, jv])
        if not len(tr_pos):
            continue
        k = len(tr_pos) - 1
        km1 = max(0, k - 1)
        ac_s, ah_s, al_s, ao_s, am_s = ac_m[tr_pos, jv], ah_m[tr_pos, jv], al_m[tr_pos, jv], ao_m[tr_pos, jv], amt_m[tr_pos, jv]
        hi30, lo30 = float(np.nanmax(ah_s[max(0, k - 29) : k + 1])), float(np.nanmin(al_s[max(0, k - 29) : k + 1]))
        hr30_v[ri] = hi30 / max(lo30, 1e-6)
        b180_v[ri] = float(ac_s[k]) / max(float(np.nanmax(ah_s[max(0, k - 179) : k + 1])), 1e-6)
        hi60_p, lo60_p = float(np.nanmax(ah_s[max(0, km1 - 59) : km1 + 1])), float(np.nanmin(al_s[max(0, km1 - 59) : km1 + 1]))
        ppos60_v[ri] = (float(ac_s[km1]) - lo60_p) / max(hi60_p - lo60_p, 1e-6)
        ma5, ma10 = float(np.mean(ac_s[max(0, k - 4) : k + 1])), float(np.mean(ac_s[max(0, k - 9) : k + 1]))
        ma20, ma60 = float(np.mean(ac_s[max(0, k - 19) : k + 1])), float(np.mean(ac_s[max(0, k - 59) : k + 1]))
        ma20_60_v[ri] = 1 if ma20 > ma60 else 0
        ma_bull_v[ri] = 1 if (ma5 > ma10 > ma20 > ma60) else 0
        amt20_b = float(np.mean(am_s[max(0, k - 19) : k + 1]))
        avm20_cur_v[ri] = float(am_s[k]) / max(amt20_b, 0.05)
        if k >= 1:
            amt20_prev_b = float(np.mean(am_s[max(0, km1 - 19) : km1 + 1]))
            avm20_prev_v[ri] = float(am_s[km1]) / max(amt20_prev_b, 0.05)
        clv = (float(ac_s[k]) - float(al_s[k])) / max(float(ah_s[k] - al_s[k]), 1e-6) if ah_s[k] > al_s[k] + 1e-6 else 0.5
        climax_v[ri] = 1 if (am_s[k] >= 2.8 * max(amt20_b, 0.05) and clv < 0.35 and ac_s[k] < ao_s[k]) else 0
        inst10_v[ri] = float(np.sum(inst_m[tr_pos[max(0, k - 9) : k + 1], jv])) / max(float(a20_m[tr_pos[k], jv]), 0.05)
        lasa5_v[ri] = float(np.max(lasa_m[tr_pos[max(0, k - 4) : k + 1], jv]))

    bits = np.uint64(1) << np.arange(len(SUB_THEME_IDS), dtype=np.uint64)
    mem = (env["sub_mask"][t, cand_jj, None] & bits[None, :]) != 0
    m_big = mem & (env["sub_nc"][t][None, :] >= 5.0)
    mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
    hs = mem_eff.any(axis=1)
    bi = np.argmax(np.where(mem_eff, env["sub_t4"][t][None, :] + 1e-4 * env["sub_t2"][t][None, :], -1e9), axis=1)
    bs_t4 = np.where(hs, env["sub_t4"][t, bi], env["sw2_t4"][t, sw2_safe])
    t2_dual_t4 = np.maximum(bs_t4, np.where(has_sw2, env["sw2_t4"][t, sw2_safe], 50.0))
    t2_sp2 = np.where(hs, env["sub_sp2"][t, bi], np.where(has_sw2, env["sw2_sp2"][t, sw2_safe], 0.0))
    t2_ext = np.where(hs, env["sub_ext"][t, bi], np.where(has_sw2, env["sw2_ext"][t, sw2_safe], 0.0))
    t2_any_brk = np.where(hs, (mem_eff & env["sub_brk"][t][None, :]).any(axis=1), np.where(has_sw2, env["sw2_brk"][t, sw2_safe] > 0.5, False)).astype(np.int8)
    best_sub_arr = np.where(hs, np.array(SUB_THEME_IDS, dtype=object)[bi], cand_sw2_str)
    if (b6_ctx is not None) and b6_ctx.get("active"):
        m_rep = b6_ctx["rep_flag"][cand_jj]
        if m_rep.any():
            fi_c = np.maximum(b6_ctx["rep_fam_idx"][cand_jj], 0)
            sw2_t4_v = np.where(has_sw2, env["sw2_t4"][t, sw2_safe], 50.0)
            t2_dual_t4 = np.where(m_rep, np.maximum(b6_ctx["fam_t4"][fi_c], sw2_t4_v), t2_dual_t4).astype(np.float32)
            t2_sp2 = np.where(m_rep, b6_ctx["fam_sp2"][fi_c], t2_sp2).astype(np.float32)
            t2_ext = np.where(m_rep, b6_ctx["fam_ext"][fi_c], t2_ext).astype(np.float32)
            t2_any_brk = np.where(m_rep, b6_ctx["fam_brk"][fi_c].astype(np.int8), t2_any_brk).astype(np.int8)

    pol_dom5 = np.zeros(M, dtype=np.float32)
    us_cids = np.full(M, -1, dtype=np.int8)
    kpl_m, zt_pm = env["kpl_best_plate"], env["zt_plates_map"]
    for ri in range(M):
        c6 = str(cand_c6[ri])
        s2_s, bs_s = str(cand_sw2_str[ri]), str(best_sub_arr[ri])
        extra_txt = f"{kpl_m.get((target_date, c6), '')} {zt_pm.get((target_date, c6), '')}"
        spec_doms = [d for d in classify_stock_domains(s2_s, bs_s, extra_txt) if d != "BROAD_TECH"]
        if spec_doms:
            pol_dom5[ri] = max(float(pol_ctx["dom_5d"][d][t]) for d in spec_doms)
        us_cids[ri] = map_sw2_to_us_cid(s2_s, bs_s, extra_txt)

    valid_us, us_cs = us_cids >= 0, np.maximum(us_cids, 0)
    us_r1 = np.where(valid_us, np.nan_to_num(us_ctx["r1"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_r20 = np.where(valid_us, np.nan_to_num(us_ctx["r20"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_r60 = np.where(valid_us, np.nan_to_num(us_ctx["r60"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_ex20 = np.where(valid_us, np.nan_to_num(us_ctx["ex20"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    pol_res5, pol_liq5 = float(pol_ctx["rescue_5d"][t]), float(pol_ctx["liq_5d"][t])
    pol_mshk = (pol_res5 + 0.5 * pol_liq5 + 0.8 * float(pol_ctx["top_auth_5d"][t])) * max(0.0, -float(env["c3_dd60"][t]))
    buyable_t1o = env["buyable_open"][t + 1, cand_jj].astype(np.int8) if (apply_t1_open_filter and (t + 1 < T)) else np.ones(M, dtype=np.int8)

    ntc = _eval_notices_90d_t1(cand_ti, cand_c6, cal, target_date, notice_cutoff_ts=notice_cutoff_ts)
    max_cn = str(ntc.get("max_cn_ts") or "")
    cn_crit = bool(ntc.get("err")) or (not CNINFO_DB.exists()) or (not max_cn) or (max_cn[:10] < target_date)
    env["feed_status"]["cninfo_notices"] = {
        "status": "ERR_STALE_OR_MISSING" if cn_crit else "OK",
        "max_datetime": max_cn,
        "err": ntc.get("err", ""),
        "critical": cn_crit,
    }
    lock_c = env["lock_pct"][t, cand_jj]
    real_turn_c = env["turn_pct"][t, cand_jj] / np.maximum(0.08, 1.0 - lock_c / 100.0)
    real_turn20_c = env["turn_20m"][t, cand_jj] / np.maximum(0.08, 1.0 - lock_c / 100.0)
    sw2_r20_c = np.where(has_sw2, env["sw2_r20"][t, sw2_safe], 0.0).astype(np.float32)
    sw2_pct_r20_c = np.where(has_sw2, env["sw2_pct_r20"][t, sw2_safe], 0.5).astype(np.float32)
    reg_risk_c = env["reg_risk"][t, cand_jj]
    is_yizi_c = env["is_yizi"][t, cand_jj]
    abps_c = abps_t[cand_jj]

    feat_d = {
        "in_w8": in_w8, "buyable_t1o": buyable_t1o, "tox_90d_t1_0925": ntc["tox_raw"],
        "reg_risk_10d": reg_risk_c, "is_yizi": is_yizi_c,
        "is_zt": is_zt_t, "is_20cm": (board_id[cand_jj] >= 2).astype(np.int8),
        "ret": ret_t, "ret_20d": r20_t, "ret_60d": r60_t,
        "dist_ma20": dma20_t, "dist_ma60": dma60_t, "dd_from_20d_high": env["dd20"][t, cand_jj],
        "ma_bull_align": ma_bull_v, "ma20_gt_ma60": ma20_60_v, "prev_pos_60d_box": ppos60_v,
        "hr30_t": hr30_v, "brk_180d": b180_v,
        "sw2_r20": sw2_r20_c, "sw2_dd120": np.where(has_sw2, env["sw2_dd120"][t, sw2_safe], 0.0),
        "sw2_pct_r20": sw2_pct_r20_c, "intra_sw2_rk_r1": rk1, "intra_sw2_rk_r20": rk20,
        "stk_amt_mkt_bps": abps_c, "stk_amt_vs_ma20": ar_t,
        "avm20_l51": avm20_cur_v, "prev_avm20_l51": avm20_prev_v,
        "real_turn": real_turn_c, "real_turn_20d": real_turn20_c,
        "stk_lhb_inst_to_amt": env["lhb_inst"][t, cand_jj] / np.maximum(amt_t_vec[cand_jj], 0.05),
        "stk_lhb_inst_10d_to_amt20": inst10_v,
        "fund_cnt": env["fc_pit"][t, cand_jj], "fund_yoy_log": env["fc_yoy_log"][t, cand_jj],
        "ew_r5": np.full(M, env["ew_r5"][t], dtype=np.float32),
        "ew_dd20": np.full(M, env["ew_dd20"][t], dtype=np.float32),
        "csi300_dd120": np.full(M, env["c3_dd120"][t], dtype=np.float32),
        "mkt_zt20_cnt": np.full(M, env["mkt_zt20_cnt"][t], dtype=np.float32),
        "lhb_lasa_buy_pct": env["lhb_lasa"][t, cand_jj], "lhb_lasa_5d_max": lasa5_v, "climax_mine": climax_v,
        "pol_dom_5d": pol_dom5, "pol_macro_shock": np.full(M, pol_mshk, dtype=np.float32),
        "pol_crack_5d": np.full(M, float(pol_ctx["crack_5d"][t]), dtype=np.float32),
        "pol_rescue_10d": np.full(M, float(pol_ctx["rescue_10d"][t]), dtype=np.float32),
        "pol_liq_5d": np.full(M, pol_liq5, dtype=np.float32),
        "us_cid": us_cids.astype(np.float32), "us_chain_r1": us_r1,
        "us_scissor_20d": np.where(valid_us, us_r20 - r20_t, 0.0).astype(np.float32),
        "us_scissor_60d": np.where(valid_us, us_r60 - r60_t, 0.0).astype(np.float32),
        "us_chain_ex20": us_ex20, "t2_dual_t4": t2_dual_t4,
        "t2_bsub_sp2": t2_sp2, "t2_bsub_ext_zt_sh": t2_ext, "t2_any_brk": t2_any_brk,
        "reg_dual": np.full(M, int(env["reg_dual"][t]), dtype=np.int8),
        "listed_days": env["listed_d"][t, cand_jj].astype(np.float32),
    }
    b1_res = _score_b1_arrays(feat_d, spec=spec)
    return {
        "t": t, "M": M, "cand_jj": cand_jj, "cand_c6": cand_c6,
        "cand_sw2_i": cand_sw2_i, "cand_sw2_str": cand_sw2_str, "has_sw2": has_sw2,
        "feat_d": feat_d, "b1_res": b1_res, "ntc": ntc, "amt_t_vec": amt_t_vec,
    }


def _build_l46_empty_res(target_date: str, env: dict[str, Any], t: int, mkt_str: bool, a1c_ctx: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "as_of": target_date, "strategy_version": spec.get("strategy_version", "L4.6.1"), "model_id": spec["model_id"],
        "n_eligible": 0, "n_passed": 0, "n_code6_ties": 0,
        "reg_dual": bool(env["reg_dual"][t]), "mkt_has_strong_t4": mkt_str,
        "n_m1_blocked": 0, "n_rot_dead": 0, "n_w5c_rescued": 0, "n_w5b_unlocked": 0,
        "m1_blocked": [], "l41_passed_top5": [], "candidates": [], "passed": [],
        "by_branch": {b: [] for b in ("POL", "US", "SG", "PB", "ROT")}, "a1c_ctx": a1c_ctx,
        "l48_meta": {"as_of": target_date, "n_in_passed": 0},
        "l53_meta": {"as_of": target_date, "skipped": True, "nonpol_miss2_veto": False, "pol_t4_penalized": []},
    }


def score_l46_date(
    env: dict[str, Any],
    target_date: str,
    apply_t1_open_filter: bool = False,
    notice_cutoff_ts: str | None = None,
    aux: dict[str, Any] | None = None,
    spec: dict[str, Any] = FROZEN_L53_SPEC,
    overlay_pq: Path | None = None,
    apply_l48: bool = True,
    l48_ctx: dict[str, Any] | None = None,
    l53_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score target_date with L5.3 Champion (L53_POL_HYB) or explicit spec."""
    if aux is None:
        aux = build_l46_aux_ctx(env)
    t_day = int(env["d2i"][target_date])
    b6_ctx = _build_zsxq_b6_day_ctx(env, aux, t_day, target_date, overlay_pq=overlay_pq, spec=spec)
    env["feed_status"]["zsxq_b6_overlay"] = {**b6_ctx["meta"], "critical": bool(b6_ctx["meta"].get("critical", False))}
    ext = _extract_day_b1_candidates(env, target_date, apply_t1_open_filter=apply_t1_open_filter, notice_cutoff_ts=notice_cutoff_ts, b6_ctx=b6_ctx, spec=spec)
    t = int(ext["t"]) if "t" in ext else t_day
    K2, unk_id = len(env["sw2_list"]), int(env.get("unk_id", -1))
    mkt_has_strong_t4 = bool(((env["sw2_t4_zero"][t] >= float(spec["m1_mk_t4"])) & (env["sw2_t2_zero"][t] >= float(spec["m1_mk_t2"]))).any())
    a1c_ctx = build_a1c_eod_ctx(env, t, SUB_THEME_IDS)
    if ext["M"] == 0:
        if "cninfo_notices" not in env.get("feed_status", {}):
            env.setdefault("feed_status", {})["cninfo_notices"] = {
                "status": "OK" if CNINFO_DB.exists() else "ERR_MISSING",
                "max_datetime": "", "err": "" if CNINFO_DB.exists() else "MISSING_CNINFO_DB",
                "critical": not CNINFO_DB.exists(),
            }
        res_empty = _build_l46_empty_res(target_date, env, t, mkt_has_strong_t4, a1c_ctx, spec)
        res_empty["zsxq_b6_meta"] = b6_ctx["meta"]
        res_empty["factor_stats"] = {}
        return res_empty

    M, cand_jj, cand_c6 = ext["M"], ext["cand_jj"], ext["cand_c6"]
    fd, b1_res, ntc = ext["feat_d"], ext["b1_res"], ext["ntc"]
    sc_b1 = b1_res["sc_out"].astype(np.float64, copy=True)
    br = b1_res["branch"].copy()
    rc = b1_res["rcnt"].copy()
    hd = b1_res["hold_days"].copy()
    tie_arr = np.nan_to_num(b1_res["tie_ortho"], nan=0.0)
    thr = float(spec["thr"])

    # L4.1 baseline Top-5 preview (pre-L4.6 adjustments)
    l41_idx = np.flatnonzero(sc_b1 >= thr)
    l41_ord = l41_idx[np.lexsort((cand_c6[l41_idx], -tie_arr[l41_idx], -sc_b1[l41_idx]))] if len(l41_idx) else []
    l41_passed_top5 = [
        {"rank": rk, "code": str(cand_c6[ri]), "ticker": str(env["tickers"][cand_jj[ri]]),
         "name": str(env["names_last"][cand_jj[ri]] or cand_c6[ri]), "branch": str(br[ri]),
         "score": round(float(sc_b1[ri]), 6), "sw2": str(ext["cand_sw2_str"][ri])}
        for rk, ri in enumerate(l41_ord[:5], 1)
    ]

    # 1. W5C: Near-miss SG t4 blink floor
    t4_arr, sw_r20_arr = fd["t2_dual_t4"].astype(np.float64), fd["sw2_r20"].astype(np.float64)
    t4_pwl = pwl(t4_arr, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
    m_t4 = (br == "SG") & (sc_b1 >= 88.0) & (sc_b1 < thr) & (rc >= 3) & (sw_r20_arr >= float(spec["w5c_sw_th"])) & (t4_arr < 40.0)
    adj_t4 = np.where(m_t4, np.maximum(0.0, float(spec["w5c_t4_fl"]) - t4_pwl), 0.0)
    cross = (sc_b1 < 92.0) & (sc_b1 + adj_t4 >= 92.0)
    w5c_delta = np.where(sc_b1 > -1e8, adj_t4 + np.where(cross, 6.0, 0.0), 0.0)
    sc = np.where(sc_b1 > -1e8, sc_b1 + w5c_delta, -1e9)
    w5c_rescued = m_t4 & (sc >= thr)

    # 2. M1 Gate on POL (only blocks passing POL >= thr; never poison non-POL or W5B candidates)
    row_sw2_t4 = np.array([
        float(env["sw2_t4_zero"][t, int(s)]) if (0 <= int(s) < K2 and int(s) != unk_id) else 0.0
        for s in ext["cand_sw2_i"]
    ], dtype=np.float64)
    m1_blocked = (sc >= thr) & np.array([
        apply_m1_gate(str(br[ri]), mkt_has_strong_t4, float(row_sw2_t4[ri]), float(fd["sw2_pct_r20"][ri]), int(rc[ri]), spec)
        for ri in range(M)
    ], dtype=bool)
    sc = np.where(m1_blocked, -1e9, sc)

    # 3. W2C: 60d Wave-2 Laggard Penalty (Non-POL, sc >= 95)
    pwa, dd60 = _compute_w2c_60d_day(env, t, cand_jj)
    is_np = (br != "POL")
    w2_lag_cont = (
        is_np * np.clip((pwa - 0.25) / 0.30, 0.0, 1.0)
        * np.clip((-dd60 - 0.03) / 0.12, 0.0, 1.0)
        * np.clip((0.90 - fd["intra_sw2_rk_r20"]) / 0.25, 0.0, 1.0)
    )
    w2c_pen = np.where(sc >= thr, float(spec["w2c_w_lag"]) * w2_lag_cont, 0.0)
    sc = np.where(sc >= thr, sc - w2c_pen, sc)

    # 3.5 PF7b_PM0_CounterGate: Gate pm1==0 POL on +2 policy [t-5,t] or counterattack ignition
    pm1_cnt = np.zeros(M, dtype=np.float32)
    pf7b_blocked = np.zeros(M, dtype=bool)
    pol_ctx = aux.get("pol_ctx") or _load_policy_counterattack_ctx(env, target_date)
    p2_ok_t = bool(pol_ctx["has_p2_5td"][t])
    bench_ok_t = bool(float(pol_ctx["bench_ret_t"][t]) >= float(spec.get("pf7b_bench_th", 0.015)))
    up_ok_t = bool(float(pol_ctx["up_ratio_t"][t]) >= float(spec.get("pf7b_up_th", 0.80)))
    pol_pass_idx = np.flatnonzero((br == "POL") & (sc >= thr))
    if bool(spec.get("pf7b_enabled", True)) and len(pol_pass_idx) > 0:
        pm1_cnt[pol_pass_idx] = _query_pm1_cnt_day(aux["pm_ctx"], target_date, cand_c6[pol_pass_idx])
        ew_ok = fd["ew_dd20"].astype(np.float64) <= float(spec.get("pf7b_ew_th", -0.12))
        counter_ok = (p2_ok_t or bench_ok_t or up_ok_t) | ew_ok
        pf7b_blocked = (br == "POL") & (sc >= thr) & (pm1_cnt == 0.0) & (~counter_ok)
        sc = np.where(pf7b_blocked, -1e9, sc)

    # 4. W4A_Spread: SUB_THEME + Buwen theme master 20d spread (w=10, Non-POL, clamped >= 95.01)
    elig_w4a = sc >= thr
    fine_sub_buw = _compute_fine_sub_buw_day(env, aux, t, cand_jj, b6_ctx=b6_ctx)
    b2_bad = np.zeros(M, dtype=bool)
    if elig_w4a.any():
        elig_idx = np.flatnonzero(elig_w4a)
        fb_map = {str(cand_c6[ri]): str(env["names_last"][cand_jj[ri]] or cand_c6[ri]) for ri in elig_idx}
        pit_nm_map = _lookup_pit_names_day(set(fb_map.keys()), target_date, fb_map, aux["cb_names"])
        for ri in elig_idx:
            cnm = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", pit_nm_map[str(cand_c6[ri])])
            b2_bad[ri] = bool(RE_TRAD.search(cnm)) or (bool(RE_BIO.search(cnm)) and (float(fd["fund_cnt"][ri]) < 15.0))
    adj_f = np.where(is_np, float(spec["w4_w_fine"]) * (fine_sub_buw - 0.5) * 2.0, 0.0)
    w4a_adj = np.where(elig_w4a, np.where(b2_bad, np.minimum(adj_f, 0.0), adj_f), 0.0)
    if w4a_adj.any():
        sc = np.where(elig_w4a, np.maximum(sc + w4a_adj, 95.01), sc)

    # 5. W5B: US Hardware Rebound -> A-share Overseas Chain (empty conventional queue only)
    has_day = bool((sc >= thr).any())
    ux, dd60_th = aux["us_sc"], float(spec["w5b_dd60_th"])
    us_f1 = (
        ((ux["nv_dd60_p"] <= dd60_th) & (ux["nv_r1"] >= -0.01) & (((ux["nv_r3"] >= 0.07) & (ux["nv_r5"] >= 0.04)) | (ux["nv_r1"] >= 0.07)))
        | ((ux["sx_dd60_p"] <= dd60_th) & (ux["sx_r1"] >= -0.01) & (((ux["sx_r3"] >= 0.06) & (ux["sx_r5"] >= 0.03)) | (ux["sx_r1"] >= 0.06)))
    )
    us_ok_t = bool(
        ((pd.Series(us_f1.astype(int)).rolling(2, min_periods=1).max().to_numpy() > 0) & (ux["nv_r1"] >= -0.015) & (ux["sx_r1"] >= -0.015))[t]
    )
    is_ov_c = aux["is_overseas"][cand_jj]
    ov_day_cnt = int((is_ov_c & (fd["ret"] >= 0.04) & (fd["stk_amt_mkt_bps"] >= 6.0)).sum())
    w5b_unlocked = np.zeros(M, dtype=bool)
    if (not has_day) and us_ok_t and (ov_day_cnt >= int(spec["w5b_ov_cnt"])):
        clean_5b = (fd["in_w8"] == 1) & (fd["buyable_t1o"] == 1) & (fd["reg_risk_10d"] == 0) & (fd["is_yizi"] == 0) & (fd["is_zt"] == 0)
        tox_ok = (~ntc["has_fatal"]) & (~ntc["has_hard_p"]) & ((ntc["tox_raw"] == 0) | (ntc["has_alert"] & (~ntc["has_red"])))
        pre_5b = (
            (sc < thr) & clean_5b & tox_ok & is_ov_c
            & (fd["dd_from_20d_high"] <= float(spec["w5b_dd20_th"])) & (fd["ret_20d"] <= float(spec["w5b_r20_hi"]))
            & (fd["ret"] >= 0.04) & (fd["stk_amt_mkt_bps"] >= float(spec["w5b_abps_th"])) & (fd["stk_amt_vs_ma20"] >= 0.90)
        )
        if pre_5b.any():
            p_idx = np.flatnonzero(pre_5b)
            pm1_cnt[p_idx] = _query_pm1_cnt_day(aux["pm_ctx"], target_date, cand_c6[p_idx])
            m_5b = pre_5b & (pm1_cnt >= 1.0)
            if m_5b.any():
                sc_5b = (
                    90.0 + pwl(-fd["dd_from_20d_high"], [0.12, 0.22, 0.35], [0.0, 5.0, 9.0])
                    + pwl(fd["ret"], [0.04, 0.08, 0.15], [0.0, 4.0, 8.0])
                    + pwl(fd["stk_amt_mkt_bps"], [10.0, 25.0, 60.0], [0.0, 4.0, 7.0])
                    + pwl(pm1_cnt, [1.0, 4.0, 10.0], [0.0, 3.0, 6.0])
                )
                sc = np.where(m_5b, np.maximum(sc_5b, 95.01), sc)
                br = np.where(m_5b, "US", br)
                hd = np.where(m_5b, np.int16(10), hd)
                m1_blocked = m1_blocked & (~m_5b)
                w5b_unlocked = m_5b

    # 5.5 L4.7 ZSXQ Reverse Filter: Non-POL risk_alert_5d >= 1 (L5.0 removes zsxq_90 >= 140 upper-cap ban)
    zsxq_risk_blocked = np.zeros(M, dtype=bool)
    zsxq_crowd_blocked = np.zeros(M, dtype=bool)
    zsxq_risk_vals = np.zeros(M, dtype=np.int32)
    zsxq_z90_vals = np.zeros(M, dtype=np.int32)
    zsxq_l47_meta: dict[str, Any] = {"risk_ok": False, "crowd_ok": False, "as_of": target_date, "critical": False}
    if bool(spec.get("zsxq_l47_enabled", True)) and target_date >= str(spec.get("zsxq_win_start", "2025-02-13")):
        elig_z = (sc >= thr) & (br != "POL") & (~m1_blocked)
        crowd_en = bool(spec.get("zsxq_crowd_enabled", True))
        z_idx = np.flatnonzero(elig_z) if elig_z.any() else np.empty(0, dtype=np.int64)
        rmap, zmap, zsxq_l47_meta = _query_zsxq_l47_day([str(cand_c6[ri]) for ri in z_idx], target_date, crowd_enabled=crowd_en)
        if len(z_idx) > 0:
            crowd_th = int(spec.get("zsxq_crowd_th", 140))
            for ri in z_idx:
                c6s = str(cand_c6[ri])
                rv = int(rmap.get(c6s, 0))
                zv = int(zmap.get(c6s, 0))
                zsxq_risk_vals[ri] = rv
                zsxq_z90_vals[ri] = zv
                if zsxq_l47_meta.get("risk_ok") and rv >= 1:
                    zsxq_risk_blocked[ri] = True
                if crowd_en and zsxq_l47_meta.get("crowd_ok") and zv >= crowd_th:
                    zsxq_crowd_blocked[ri] = True
            z_blk = zsxq_risk_blocked | zsxq_crowd_blocked
            if z_blk.any():
                sc = np.where(z_blk, -1e9, sc)
    env["feed_status"]["zsxq_l47"] = {**zsxq_l47_meta, "critical": bool(zsxq_l47_meta.get("critical", False))}

    # 6. Assemble L4.5-compatible candidate dicts, apply ROT_AvoidDead + optional T+1 09:25 A1c
    c3 = env["c300_c"].astype(np.float64)
    c3_r = np.zeros(len(c3), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-6) - 1.0

    active_cands: list[dict[str, Any]] = []
    m1_blocked_rows: list[dict[str, Any]] = []
    keep_mask = (sc > -1e8) | m1_blocked
    for ri in np.flatnonzero(keep_mask):
        jv = int(cand_jj[ri])
        c6, tk = str(cand_c6[ri]), str(env["tickers"][jv])
        nm = str(env["names_last"][jv] or c6)
        sw2, br_s = str(ext["cand_sw2_str"][ri]), str(br[ri])
        is_m1_b = bool(m1_blocked[ri])
        sc_v = float(sc_b1[ri] + w5c_delta[ri]) if is_m1_b else float(sc[ri])
        if sc_v <= -1e8:
            continue
        passed = (not is_m1_b) and (sc_v >= thr)
        tie_v = float(tie_arr[ri])
        cl_raw = float(env["cl_raw"][t, jv]) if np.isfinite(env["cl_raw"][t, jv]) else float(env["ac_ff"][t, jv])
        amp20, beta_20d = compute_stock_amp_beta(env["ac_ff"], env["ah"], env["al"], env["pac"], env["ht"], c3_r, t, jv)
        non_dead = compute_non_dead(br_s, amp20, beta_20d, spec) if passed else 1
        init_tier = 0 if w5b_unlocked[ri] else ((2 * 1 + non_dead) if br_s == "POL" else non_dead)
        sw1_s = _get_sw1_map().get(c6, "")
        rfm_v = float(env["rfm_l50_yi"][t, jv]) if "rfm_l50_yi" in env else 50.0
        abps_v = float(fd["stk_amt_mkt_bps"][ri])
        row = {
            "ticker": tk, "code": c6, "name": nm, "sw1": sw1_s, "sw2": sw2, "strat": br_s, "branch": br_s,
            "strategy_cn": spec["branch_cn"][br_s], "score": round(sc_v, 6),
            "sc_base": round(float(b1_res["sc_base"][ri]), 6), "bonus": round(float(b1_res["bonus"][ri]), 2),
            "res_cnt": int(rc[ri]), "thr": thr, "excess": round(sc_v - thr, 4), "passed": bool(passed),
            "hold_days": int(hd[ri]), "tie_ortho": round(tie_v, 6), "close_raw": round(cl_raw, 2),
            "r20_pct": round(float(fd["ret_20d"][ri]) * 100.0, 2), "amt_yi": round(float(ext["amt_t_vec"][jv]), 2),
            "abps": round(abps_v, 4), "float_mv_yi": round(rfm_v, 4),
            "avm20_l51": (round(float(fd["avm20_l51"][ri]), 6) if np.isfinite(fd["avm20_l51"][ri]) else None),
            "prev_avm20_l51": (round(float(fd["prev_avm20_l51"][ri]), 6) if np.isfinite(fd["prev_avm20_l51"][ri]) else None),
            "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5,
            "sweet_lo": round(cl_raw * 0.98, 2), "sweet_hi": round(cl_raw * 1.045, 2),
            "ban_cap_pct": 4.5, "ban_px": round(cl_raw * 1.045, 2),
            "m1_blocked": is_m1_b, "amp20": round(amp20, 6), "beta_20d": round(beta_20d, 6),
            "non_dead": non_dead, "a1c_flag": 1 if br_s == "POL" else None, "best_comp_rk": None,
            "tier": init_tier, "w5b_unlocked": bool(w5b_unlocked[ri]), "w5c_rescued": bool(w5c_rescued[ri]),
            "w2c_pen": round(float(w2c_pen[ri]), 4), "w4a_adj": round(float(w4a_adj[ri]), 4),
            "fine_sub_buw": round(float(fine_sub_buw[ri]), 4), "b2_bad": bool(b2_bad[ri]),
            "dist_ma20": float(fd["dist_ma20"][ri]),
            "breakdown": {
                "sc_b1": round(float(sc_b1[ri]), 6) if sc_b1[ri] > -1e8 else None,
                "w5c_delta": round(float(w5c_delta[ri]), 4), "w2c_pen": round(float(w2c_pen[ri]), 4),
                "w4a_adj": round(float(w4a_adj[ri]), 4), "fine_sub_buw": round(float(fine_sub_buw[ri]), 4),
                "b2_bad": bool(b2_bad[ri]), "w5b_unlocked": bool(w5b_unlocked[ri]),
                "pm1_cnt": int(pm1_cnt[ri]), "is_overseas": bool(is_ov_c[ri]),
                "row_sw2_t4": round(float(row_sw2_t4[ri]), 2), "mkt_has_strong_t4": mkt_has_strong_t4,
                "m1_blocked": is_m1_b, "amp20": round(amp20, 6), "beta_20d": round(beta_20d, 6),
                "non_dead": non_dead, "t2_dual_t4": round(float(fd["t2_dual_t4"][ri]), 2),
                "sw2_pct_r20": round(float(fd["sw2_pct_r20"][ri]), 4),
                "amt20_yi": round(float(env["amt20_yi"][t, jv]), 4),
                "abps": round(abps_v, 4), "float_mv_yi": round(rfm_v, 4),
                "avm20_l51": (round(float(fd["avm20_l51"][ri]), 4) if np.isfinite(fd["avm20_l51"][ri]) else None),
                "prev_avm20_l51": (round(float(fd["prev_avm20_l51"][ri]), 4) if np.isfinite(fd["prev_avm20_l51"][ri]) else None),
                "listed_days": int(fd["listed_days"][ri]),
            },
        }
        (m1_blocked_rows if is_m1_b else active_cands).append(row)

    l48_meta: dict[str, Any] = {"as_of": target_date, "skipped": True}
    if apply_l48 and bool(spec.get("l50_enabled", False)):
        l48_meta = l48.apply_l50_attention(
            active_cands, as_of=target_date, feed_status=env.get("feed_status"),
            l48_ctx=l48_ctx, thr=thr, pol_min_n=int(spec.get("pol_min_n", 2)),
            nonpol_vol1d_veto=bool(spec.get("nonpol_vol1d_veto_enabled", False)),
            vol1d_avm_min=float(spec.get("nonpol_vol1d_avm_min", 1.8)),
            vol1d_prev_avm_max=float(spec.get("nonpol_vol1d_prev_avm_max", 1.5)),
            model_id=str(spec.get("model_id", "L5_CORE_CLEAN")),
            pb_band_spec=spec,
        )
    elif apply_l48 and bool(spec.get("l48_enabled", True)) and active_cands:
        l48_meta = l48.apply_l48_attention(
            active_cands, as_of=target_date, feed_status=env.get("feed_status"),
            l48_ctx=l48_ctx, thr=thr,
        )
        l48.apply_pb_dma20_band(active_cands, spec, thr=thr)
    else:
        l48.apply_pb_dma20_band(active_cands, spec, thr=thr)

    l53_meta: dict[str, Any] = {"as_of": target_date, "skipped": True, "nonpol_miss2_veto": False, "pol_t4_penalized": [], "critical": False}
    if bool(spec.get("l53_enabled", False)):
        import l53_track_guard as l53_mod
        _ctx53 = l53_ctx if l53_ctx is not None else l53_mod.build_l53_ctx(target_date)
        l53_meta = l53_mod.apply_l53_guards(active_cands, target_date, env, t, spec, _ctx53, thr=thr)
    env["feed_status"]["l53_track_guard"] = {**l53_meta, "critical": bool(l53_meta.get("critical", False))}

    if apply_t1_open_filter and (t + 1 < int(env["T"])) and active_cands:
        valid_t1 = env["ht"][t + 1] & (~env["is_st"][t + 1]) & np.isfinite(env["ao"][t + 1]) & (env["ao"][t + 1] > 0) & np.isfinite(env["pac"][t + 1]) & (env["pac"][t + 1] > 0)
        a1c_ranks = compute_a1c_0925_ranks(a1c_ctx, env["ao"][t + 1].astype(np.float64), env["pac"][t + 1].astype(np.float64), valid_t1, spec)
        active_cands, n_code6_ties = score_a1c_candidates(active_cands, a1c_ctx, a1c_ranks, spec)
    else:
        active_cands.sort(key=lambda x: (-int(bool(x.get("passed"))), -int(x["non_dead"]), -float(x["score"]), -float(x["tie_ortho"]), str(x["code"])))
        n_code6_ties = 0
        for rk, r in enumerate(active_cands, 1):
            r["rank"] = rk
            if r["passed"] and rk < len(active_cands) and active_cands[rk]["passed"]:
                nxt = active_cands[rk]
                if int(r["non_dead"]) == int(nxt["non_dead"]) and abs(r["score"] - nxt["score"]) <= 1e-6 and abs(r["tie_ortho"] - nxt["tie_ortho"]) <= 1e-6:
                    n_code6_ties += 1

    passed_list = [r for r in active_cands if r["passed"]]
    by_br = {b: [r for r in active_cands if r["branch"] == b] for b in ("POL", "US", "SG", "PB", "ROT")}
    m1_blk_passed = [r for r in m1_blocked_rows if float(r["score"]) >= thr]
    cons_rot_veto = False
    cons_rot_veto_top1 = None
    if bool(spec.get("cons_rot_cash_enabled", True)) and passed_list:
        t0 = passed_list[0]
        if str(t0.get("branch")) == "ROT" and str(t0.get("sw1") or "") in CONS_SW1_L47:
            cons_rot_veto = True
            cons_rot_veto_top1 = {"code": t0["code"], "name": t0["name"], "sw1": t0["sw1"], "sw2": t0["sw2"], "score": t0["score"]}
    z_blk_rows = [
        {
            "code": str(cand_c6[ri]), "name": str(env["names_last"][cand_jj[ri]] or cand_c6[ri]),
            "branch": str(br[ri]), "risk_5d": int(zsxq_risk_vals[ri]), "zsxq_90": int(zsxq_z90_vals[ri]),
            "reason": ("RISK5D" if zsxq_risk_blocked[ri] else "") + ("+" if (zsxq_risk_blocked[ri] and zsxq_crowd_blocked[ri]) else "") + ("CROWD140" if zsxq_crowd_blocked[ri] else ""),
        }
        for ri in np.flatnonzero(zsxq_risk_blocked | zsxq_crowd_blocked)[:15]
    ]
    factor_stats: dict[str, dict[str, Any]] = {}
    cov_arrays: dict[str, np.ndarray] = {
        **fd,
        "amt_yi": ext["amt_t_vec"][cand_jj],
        "fine_sub_buw": fine_sub_buw,
        "b2_bad": b2_bad.astype(np.float32),
        "pwa_60d_w2c": pwa,
        "dd60_w2c": dd60,
        "pm1_cnt": pm1_cnt,
    }
    raw_t1_map = env.get("t1_raw_null_by_t") or {}
    raw_t2_map = env.get("t2_raw_null_by_t") or {}
    t1_row_cnt_arr = env.get("t1_row_cnt_by_t")
    t1_lhb_nn = env.get("t1_lhb_nonnull_by_t") or {}
    _T1_COL_MAP = {
        "ret_20d": "ret_20d", "dd_from_20d_high": "dd_from_20d_high",
        "dist_ma20": "dist_ma20", "dist_ma60": "dist_ma60",
        "real_turn": "turn_pct", "stk_amt_vs_ma20": "amt_20d_mean",
        "amt_yi": "ret", "stk_amt_mkt_bps": "ret", "is_20cm": "ret",
        "mkt_zt20_cnt": "ret", "climax_mine": "ret",
    }
    _T1_LHB_MAP = {
        "lhb_lasa_buy_pct": "lhb_lasa_buy_pct", "lhb_lasa_5d_max": "lhb_lasa_buy_pct",
        "stk_lhb_inst_to_amt": "lhb_inst_net_yi", "stk_lhb_inst_10d_to_amt20": "lhb_inst_net_yi",
    }
    _T2_COL_MAP = {
        "t2_dual_t4": "score_track4_reflex", "t2_bsub_sp2": "F_up_dn_spread_ratio_2d",
        "t2_bsub_ext_zt_sh": "ext_zt_amt_share", "t2_any_brk": "F_spiral_break_alert",
    }
    for fname, farr in cov_arrays.items():
        fa = np.asarray(farr, dtype=np.float64)
        n_tot = int(len(fa))
        n_fin = int(np.isfinite(fa).sum())
        npct = (n_tot - n_fin) / max(n_tot, 1)
        raw_npct: float | None = None
        if fname in _T1_COL_MAP and _T1_COL_MAP[fname] in raw_t1_map:
            raw_npct = float(raw_t1_map[_T1_COL_MAP[fname]][t])
            npct = max(npct, raw_npct)
        elif fname in _T2_COL_MAP and _T2_COL_MAP[fname] in raw_t2_map:
            raw_npct = float(raw_t2_map[_T2_COL_MAP[fname]][t])
            npct = max(npct, raw_npct)
        elif fname in _T1_LHB_MAP and _T1_LHB_MAP[fname] in t1_lhb_nn and t1_row_cnt_arr is not None:
            rcnt_t = int(t1_row_cnt_arr[t])
            lnn_t = int(t1_lhb_nn[_T1_LHB_MAP[fname]][t])
            raw_npct = round(1.0 - lnn_t / max(rcnt_t, 1), 6) if rcnt_t > 0 else 1.0
            if rcnt_t >= 1000 and lnn_t == 0:
                npct = 1.0
        entry: dict[str, Any] = {"n": n_tot, "null_pct": round(float(npct), 6)}
        if raw_npct is not None:
            entry["raw_null_pct"] = round(float(raw_npct), 6)
        factor_stats[fname] = entry
    return {
        "as_of": target_date, "strategy_version": spec.get("strategy_version", "L5.0"), "model_id": spec["model_id"],
        "n_zsxq_risk_blocked": int(zsxq_risk_blocked.sum()), "n_zsxq_crowd140_blocked": int(zsxq_crowd_blocked.sum()),
        "zsxq_blocked": z_blk_rows, "zsxq_l47_meta": zsxq_l47_meta, "zsxq_b6_meta": b6_ctx["meta"], "l48_meta": l48_meta, "l50_meta": l48_meta, "l53_meta": l53_meta,
        "cons_rot_veto": cons_rot_veto, "cons_rot_veto_top1": cons_rot_veto_top1,
        "n_eligible": len(active_cands), "n_passed": len(passed_list), "n_code6_ties": n_code6_ties,
        "reg_dual": bool(env["reg_dual"][t]), "mkt_has_strong_t4": mkt_has_strong_t4,
        "n_m1_blocked": len(m1_blk_passed), "n_rot_dead": sum(1 for r in passed_list if int(r["non_dead"]) == 0),
        "n_w5c_rescued": sum(1 for r in passed_list if r.get("w5c_rescued")),
        "n_w5b_unlocked": sum(1 for r in passed_list if r.get("w5b_unlocked")),
        "n_pf7b_blocked": int(pf7b_blocked.sum()),
        "pf7b_blocked": [{"code": str(cand_c6[ri]), "name": str(env["names_last"][cand_jj[ri]] or cand_c6[ri]), "sw2": str(ext["cand_sw2_str"][ri]), "score": round(float(sc_b1[ri]), 2), "pm1_cnt": int(pm1_cnt[ri])} for ri in np.flatnonzero(pf7b_blocked)[:15]],
        "policy_counter_gate": {"p2_5td": p2_ok_t, "bench_ret_pct": round(float(pol_ctx["bench_ret_t"][t])*100.0, 2), "up_ratio_pct": round(float(pol_ctx["up_ratio_t"][t])*100.0, 1), "counter_open": bool(p2_ok_t or bench_ok_t or up_ok_t)},
        "us_reb_ok": us_ok_t, "ov_day_cnt": ov_day_cnt,
        "m1_blocked": m1_blk_passed, "l41_passed_top5": l41_passed_top5,
        "candidates": active_cands, "passed": passed_list, "by_branch": by_br, "a1c_ctx": a1c_ctx,
        "factor_stats": factor_stats,
    }


def _match_live_macro_theme(
    c6: str, chain: str, p_theme: str, sw2: str, role: str, know_theme: str, know_note: str, view: dict[str, Any],
) -> tuple[float, str]:
    boost = float(view.get("theme_boost_delta", 10.0))
    avoid = float(view.get("theme_avoid_delta", -12.0))
    txt = f"{chain} {p_theme} {know_theme} {sw2} {know_note}"

    # Avoid themes from live_market_view (2026-12-04)
    if (chain == "海外链" and role in ("核心大票", "总龙头") and c6 in {"300308", "300502"}) or ("筹码偏重" in know_note and chain == "海外链"):
        return avoid, "宏观避开:前期筹码过重海外大硬件"
    if c6 == "688347" or ("晶圆代工" in p_theme and role == "核心大票"):
        return avoid, "宏观避开:筹码偏重大盘半导体权重"
    if "存储" in txt and ("周期化" in know_note or "双向联动_存储" in p_theme):
        return avoid, "宏观避开:外盘存储映射周期化"
    if chain in ("边缘避坑", "电子显示") or any(k in p_theme for k in ("商业航天", "玻璃基板", "边缘避坑")):
        return avoid, "宏观避开:无定性边缘题材"

    # Active hot themes from live_market_view (2026-12-04)
    if chain == "国内链" and any(k in txt for k in ("半导体设备", "半导体材料", "国产算力", "华为", "光芯片国产替代")):
        return boost, f"宏观加分:国产链主线({p_theme or know_theme})"
    if "机器人" in txt and (chain == "政策主题" or "机器人" in p_theme):
        return boost, "宏观加分:国产链-机器人政策托底"
    if chain == "海外链" and ("光通信" in p_theme or "CPO" in txt) and (role == "轻筹码核心" or c6 in {"688025", "688313", "300570", "300620"}):
        return boost, "宏观加分:CPO轻筹码新核心"
    return 0.0, ""




def load_zsxq_theme_overlay_map(overlay_pq: Path | None = None, target_date: str | None = None) -> dict[str, dict[str, Any]]:
    """Load read-only PIT ZSXQ theme overlay keyed by 6-digit code (display enrichment only)."""
    cand_p = overlay_pq or (ZSXQ_THEME_OVERLAY_PQ if ZSXQ_THEME_OVERLAY_PQ.exists() else ZSXQ_THEME_OVERLAY_SHADOW_PQ)
    if not cand_p.exists():
        return {}
    df = pd.read_parquet(cand_p)
    if df.empty:
        return {}
    if "as_of_date" in df.columns:
        df["as_of_date"] = df["as_of_date"].astype(str).str[:10]
        if target_date:
            df = df[df["as_of_date"] <= str(target_date)[:10]]
            if df.empty:
                return {}
        df = df[df["as_of_date"] == str(df["as_of_date"].max())[:10]]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.drop_duplicates("code6", keep="last")
    return df.set_index("code6").to_dict(orient="index")


def attach_zsxq_pit_themes(rows: list[dict[str, Any]], overlay_pq: Path | None = None, target_date: str | None = None) -> None:
    """Attach ZSXQ PIT sub-theme metadata onto candidate dicts without altering mechanical scores/ranks."""
    ov_map = load_zsxq_theme_overlay_map(overlay_pq, target_date=target_date)
    for r in rows:
        c6 = str(r.get("code") or r.get("code6") or "").split(".")[0].zfill(6)
        oi = ov_map.get(c6)
        r["zsxq_primary_sub"] = str(oi.get("zsxq_primary_sub", "")) if oi else ""
        r["zsxq_primary_name"] = str(oi.get("zsxq_primary_name", "")) if oi else ""
        r["zsxq_primary_share"] = round(float(oi.get("zsxq_primary_share", 0.0)), 3) if oi else 0.0
        r["zsxq_fam_id"] = str(oi.get("fam_id", "")) if oi else ""
        r["zsxq_fam_name"] = str(oi.get("fam_name", "")) if oi else ""
        r["zsxq_lead_pos_cnt"] = int(oi.get("lead_pos_cnt", 0)) if oi else 0
        r["zsxq_lead_pos_share"] = round(float(oi.get("lead_pos_share", 0.0)), 3) if oi else 0.0
        r["zsxq_sub_branch_note"] = str(oi.get("sub_branch_note", "")) if oi else ""
        r["zsxq_secondary_subs"] = str(oi.get("zsxq_secondary_subs", "")) if oi else ""
        r["zsxq_us_cid"] = int(oi.get("zsxq_us_cid", -1)) if oi else -1


def apply_buwen_macro_overlay(candidates_df: pd.DataFrame) -> pd.DataFrame:
    """Decoupled live display helper reading buwen_stock_knowledge.json + theme_master + ZSXQ collision list.

    Strictly read-only overlay: never alters pure mechanical `score`, `tier`, `rank`, or `passed`.
    """
    out = candidates_df.copy()
    if out.empty:
        out["buwen_macro_delta"] = pd.Series(dtype=float)
        out["buwen_reason"] = pd.Series(dtype=object)
        out["buwen_regime"] = pd.Series(dtype=object)
        out["zsxq_collision_flag"] = pd.Series(dtype=object)
        return out

    know = json.loads(BUWEN_KNOWLEDGE_JSON.read_text(encoding="utf-8")) if BUWEN_KNOWLEDGE_JSON.exists() else {}
    view = know.get("live_market_view") or {}
    regime = str(view.get("market_regime") or "")
    tier_deltas = know.get("tier_default_deltas") or {}
    stock_map = {str(s["code"]).zfill(6): s for s in (know.get("stocks") or []) if s.get("code")}

    zov_map = load_zsxq_theme_overlay_map()
    tm_map: dict[str, dict[str, str]] = {}
    if THEME_MASTER_PQ.exists():
        tm = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "primary_theme", "chain", "role", "sw2"])
        tm_map = {str(r.code6).zfill(6): {"p_theme": str(r.primary_theme or ""), "chain": str(r.chain or ""), "role": str(r.role or ""), "sw2": str(r.sw2 or "")} for r in tm.itertuples(index=False)}

    col_map: dict[str, str] = {}
    if M4_COLLISION_CSV.exists():
        cdf = pd.read_csv(M4_COLLISION_CSV, dtype={"code6": str})
        col_map = {str(r.code6).zfill(6): str(r.collision_type) for r in cdf.itertuples(index=False)}

    code_col = "code" if "code" in out.columns else ("code6" if "code6" in out.columns else "ticker")
    deltas, reasons, col_flags = [], [], []
    for _, row in out.iterrows():
        c6 = str(row.get(code_col) or "").split(".")[0].zfill(6)
        tm_i = tm_map.get(c6, {})
        kn_i = stock_map.get(c6)
        sw2 = str(row.get("sw2") or tm_i.get("sw2") or "")
        p_theme, chain, role = tm_i.get("p_theme", ""), tm_i.get("chain", ""), tm_i.get("role", "")
        kn_tier = str(kn_i.get("tier") or "") if kn_i else ""
        kn_theme = str(kn_i.get("theme") or "") if kn_i else ""
        kn_note = str(kn_i.get("note") or "") if kn_i else ""

        m_delta, m_rsn = _match_live_macro_theme(c6, chain, p_theme, sw2, role, kn_theme, kn_note, view)
        s_delta = float(tier_deltas.get(kn_tier, 0.0)) if kn_i else 0.0
        parts = []
        if m_rsn:
            parts.append(f"{m_rsn}({m_delta:+.0f})")
        elif chain or p_theme:
            zoi = zov_map.get(c6)
            if zoi:
                sn = str(zoi.get("sub_branch_note") or zoi["zsxq_primary_name"])
                parts.append(f"宏观中性({chain}/{p_theme} | ZSXQ:{sn} {zoi['zsxq_primary_cnt']}/{zoi['zsxq_total_posts']})")
            else:
                parts.append(f"宏观中性({chain}/{p_theme})")
        if kn_i:
            parts.append(f"个股[{kn_tier}]({s_delta:+.0f}):{kn_note}")
        c_typ = col_map.get(c6, "")
        if c_typ:
            parts.append(f"ZSXQ撞词黑名单:{c_typ}")
        deltas.append(round(m_delta + s_delta, 2))
        reasons.append(" | ".join(parts) if parts else f"无特殊定调({regime})")
        col_flags.append(c_typ)

    out["buwen_macro_delta"] = deltas
    out["buwen_reason"] = reasons
    out["buwen_regime"] = regime
    out["zsxq_collision_flag"] = col_flags
    return out


def check_boc_defense_switch(
    env: dict[str, Any], sig_date: str, top1_candidate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optional decoupled defense switch checking 601988.SH > MA20 and CoreLeader50/consumer conditions.

    Never alters pure mechanical T10_Lean4_Spread scores; returns live advisory status only.
    """
    t = int(env["d2i"][sig_date])
    j_boc = int(env["c2j"].get("601988", -1))
    boc_c_raw, boc_ma20_raw, boc_r20, boc_above_ma20, boc_ok = None, None, 0.0, False, False
    if j_boc >= 0 and t >= 20:
        boc_s = env["ac_ff"][max(0, t - 25) : t + 1, j_boc].astype(np.float64)
        cur_ac = float(boc_s[-1])
        ma20_ac = float(np.mean(boc_s[-20:]))
        prev20_ac = float(boc_s[-21]) if len(boc_s) >= 21 else float(boc_s[0])
        boc_r20 = (cur_ac / max(prev20_ac, 1e-6) - 1.0)
        boc_above_ma20 = bool(cur_ac > ma20_ac)
        boc_ok = bool(boc_above_ma20 and (boc_r20 > -0.02))
        cl_t = float(env["cl_raw"][t, j_boc]) if np.isfinite(env["cl_raw"][t, j_boc]) else cur_ac
        q_cur = cl_t / max(cur_ac, 1e-6)
        boc_c_raw, boc_ma20_raw = round(cl_t, 2), round(ma20_ac * q_cur, 2)

    # Top-50 non-bank/oil-coal CoreLeader thermometer at t
    pct_ma20, med_r20 = 0.5, 0.0
    if t >= 20:
        sw2_list = [str(x) for x in env["sw2_list"]]
        excl_ks = np.array([i for i, s in enumerate(sw2_list) if s in EXCL_TH50_SW2], dtype=np.int32)
        lo20 = t - 19
        amt20_t = np.mean(np.where(env["ht"][lo20 : t + 1], env["amt_yi"][lo20 : t + 1], 0.0), axis=0)
        ac_win = np.where(env["ht"][lo20 : t + 1] & (env["ac_ff"][lo20 : t + 1] > 0), env["ac_ff"][lo20 : t + 1], np.nan)
        valid_cnt = np.sum(np.isfinite(ac_win), axis=0)
        ma20_t = np.where(valid_cnt > 0, np.nansum(ac_win, axis=0) / np.maximum(valid_cnt, 1), np.nan)
        valid_c = valid_cnt >= 10
        r20_t = env["ac_ff"][t] / np.maximum(env["ac_ff"][t - 20], 1e-6) - 1.0
        sk = env["stock_sw2"][t]
        ok = env["ht"][t] & (~env["is_st"][t]) & (~np.isin(sk, excl_ks)) & (amt20_t > 0) & valid_c & np.isfinite(r20_t) & (env["ht"][t - 20])
        idx = np.flatnonzero(ok)
        if len(idx) > 0:
            sel = idx[np.argpartition(amt20_t[idx], -50)[-50:]] if len(idx) > 50 else idx
            med_r20 = float(np.median(r20_t[sel]))
            pct_ma20 = float(np.mean(env["ac_ff"][t, sel] > ma20_t[sel]))

    c_sw2 = str(top1_candidate.get("sw2") or "") if top1_candidate else ""
    c_br = str(top1_candidate.get("branch") or top1_candidate.get("strat") or "") if top1_candidate else ""
    cons_trig = bool(top1_candidate is not None and c_sw2 in CONS_NARROW and pct_ma20 < 0.35)
    weak_np_trig = bool(top1_candidate is not None and c_br != "POL" and pct_ma20 < 0.20 and med_r20 < -0.02)
    empty_trig = bool(top1_candidate is None and pct_ma20 < 0.20 and med_r20 < -0.02)
    triggered = cons_trig or weak_np_trig or empty_trig
    switch_on = bool(triggered and boc_ok)

    if switch_on:
        hint, rsn = "SWITCH_TO_BOC_5D", f"触发弱市/消费反指防守({c_sw2 or '空仓'}, pct_ma20={pct_ma20:.2f}, med_r20={med_r20:+.2%})且601988>MA20({boc_c_raw}>{boc_ma20_raw})"
    elif triggered:
        hint, rsn = "CAUTION_CASH", f"触发弱市/消费反指防守(pct_ma20={pct_ma20:.2f}, med_r20={med_r20:+.2%})，但601988未站上MA20或走弱({boc_c_raw} vs {boc_ma20_raw})"
    else:
        hint, rsn = "NORMAL_OFFENSE", f"未触发防守开关(pct_ma20={pct_ma20:.2f}, med_r20={med_r20:+.2%}; 601988 {boc_c_raw} vs MA20 {boc_ma20_raw}, ok={boc_ok})"
    return {
        "sig_date": sig_date, "boc_ticker": "601988.SH", "boc_close_raw": boc_c_raw, "boc_ma20_raw": boc_ma20_raw,
        "boc_above_ma20": boc_above_ma20, "boc_r20_pct": round(boc_r20 * 100.0, 2), "boc_ok": boc_ok,
        "th50_pct_ma20": round(pct_ma20, 4), "th50_med_r20_pct": round(med_r20 * 100.0, 2),
        "cons_weak_triggered": cons_trig or weak_np_trig, "empty_weak_triggered": empty_trig,
        "defense_switch_on": switch_on, "action_hint": hint, "reason": rsn,
    }


def check_t2_bigdrop_catchup(
    env: dict[str, Any], prev_top1: dict[str, Any] | None, target_date: str,
    prev_counter_open: bool = True, drop_th: float = -4.0, mkt_up_max: float = 30.0,
) -> dict[str, Any]:
    """L4.7 Empty-slot flexible T+2 catchup: triggers iff yesterday's Top1 is non-weak-support,
    dropped <= -4% open-to-close on target_date, AND broad market was dragged down (up_ratio < 30%).
    Historical verified win rate: 88.9% (16/18), mean +12.02%; zero false triggers in 5Y mechanical sim.
    """
    if not prev_top1 or not prev_top1.get("code"):
        return {"active": False, "reason": "昨日无过线第1名信号"}
    c6 = str(prev_top1["code"]).zfill(6)
    br = str(prev_top1.get("branch") or prev_top1.get("strat") or "")
    t = int(env["d2i"].get(target_date, -1))
    j = int(env["c2j"].get(c6, -1))
    if t < 1 or j < 0:
        return {"active": False, "code": c6, "reason": "当日行情缺失"}
    op = float(env["ao"][t, j])
    cl = float(env["ac_ff"][t, j])
    if not (np.isfinite(op) and np.isfinite(cl) and op > 0 and cl > 0):
        return {"active": False, "code": c6, "reason": "当日停牌或价格无效"}
    d1_oc_pct = (cl / op - 1.0) * 100.0
    # Compute exact broad market up_ratio on target_date from env["ac_ff"]
    prev_c_all = env["ac_ff"][t - 1]
    curr_c_all = env["ac_ff"][t]
    valid_m = np.isfinite(prev_c_all) & np.isfinite(curr_c_all) & (prev_c_all > 0) & (curr_c_all > 0) & env["ht"][t]
    d1_up_pct = float(np.mean(curr_c_all[valid_m] > prev_c_all[valid_m]) * 100.0) if valid_m.any() else 50.0
    non_weak_pol = (br != "POL") or bool(prev_counter_open)
    big_drop = bool(d1_oc_pct <= drop_th)
    mkt_drag = bool(d1_up_pct < mkt_up_max)
    trig = bool(non_weak_pol and big_drop and mkt_drag)
    cl_raw = float(env["cl_raw"][t, j]) if np.isfinite(env["cl_raw"][t, j]) else cl
    reasons = []
    if not non_weak_pol:
        reasons.append("昨日属弱政策托底不补买")
    if not big_drop:
        reasons.append(f"开收跌幅{d1_oc_pct:+.2f}%未达{drop_th:.1f}%")
    if not mkt_drag:
        reasons.append(f"大盘涨家比{d1_up_pct:.1f}%非普跌带砸")
    status_txt = "命中L4.7空仓大盘普跌带砸补买(T+2)" if trig else ("未触发: " + "; ".join(reasons))
    return {
        "active": trig,
        "sig_date": str(prev_top1.get("sig_date") or ""),
        "eval_date": target_date,
        "code": c6,
        "ticker": str(prev_top1.get("ticker") or env["tickers"][j]),
        "name": str(prev_top1.get("name") or env["names_last"][j] or c6),
        "branch": br,
        "sw1": str(prev_top1.get("sw1") or _get_sw1_map().get(c6, "")),
        "sw2": str(prev_top1.get("sw2") or ""),
        "score": float(prev_top1.get("score") or 95.0),
        "hold_days": int(prev_top1.get("hold_days") or 15),
        "close_raw": round(cl_raw, 2),
        "wave_elo_miss_streak": prev_top1.get("wave_elo_miss_streak"),
        "prev_counter_open": bool(prev_counter_open),
        "d1_oc_pct": round(d1_oc_pct, 2),
        "d1_up_pct": round(d1_up_pct, 1),
        "hint": "L47_T2_BIGDROP_CATCHUP_BUY" if trig else "NO_CATCHUP",
        "reason": f"昨日第1名 {c6} {prev_top1.get('name','')} 今日开收 {d1_oc_pct:+.2f}%、全市场涨家比 {d1_up_pct:.1f}%（{status_txt}）",
    }


CATALOG_JSON = DATA_DIR / "astock2_strategy_catalog.json"

_FACTOR_FEED_DEPS: dict[str, tuple[str, ...]] = {
    "lhb_lasa_buy_pct": ("table1_flow_chip", "a_daily"),
    "lhb_lasa_5d_max": ("table1_flow_chip", "a_daily"),
    "climax_mine": ("table1_flow_chip", "a_daily"),
    "stk_lhb_inst_to_amt": ("table1_flow_chip", "a_daily"),
    "stk_lhb_inst_10d_to_amt20": ("table1_flow_chip", "a_daily"),
    "is_20cm": ("table1_flow_chip", "a_daily"),
    "real_turn": ("table1_flow_chip", "a_daily"),
    "amt_yi": ("table1_flow_chip", "a_daily"),
    "ret_20d": ("table1_flow_chip", "a_daily"),
    "stk_amt_mkt_bps": ("table1_flow_chip", "a_daily"),
    "stk_amt_vs_ma20": ("table1_flow_chip", "a_daily"),
    "dd_from_20d_high": ("table1_flow_chip", "a_daily"),
    "mkt_zt20_cnt": ("table1_flow_chip", "a_daily"),
    "t2_any_brk": ("table2_reflexivity",),
    "t2_dual_t4": ("table2_reflexivity",),
    "t2_bsub_sp2": ("table2_reflexivity",),
    "t2_bsub_ext_zt_sh": ("table2_reflexivity",),
    "pol_crack_5d": ("policy_events",),
    "pol_macro_shock": ("policy_events", "broad_indices"),
    "pol_liq_5d": ("policy_events",),
    "pol_rescue_10d": ("policy_events",),
    "pol_dom_5d": ("policy_events",),
    "csi300_dd120": ("broad_indices",),
    "fund_yoy_log": ("fund_holdings",),
    "fund_cnt": ("fund_holdings",),
    "b2_bad": ("fund_holdings",),
    "fine_sub_buw": ("table2_reflexivity", "zsxq_b6_overlay"),
    "sw2_pct_r20": ("a_daily",), "brk_180d": ("a_daily",), "sw2_dd120": ("a_daily",),
    "prev_pos_60d_box": ("a_daily",), "pwa_60d_w2c": ("a_daily",), "dd60_w2c": ("a_daily",),
    "avm20_l51": ("a_daily",), "prev_avm20_l51": ("a_daily",), "sw2_r20": ("a_daily",),
    "dist_ma60": ("a_daily",), "dist_ma20": ("a_daily",),
    "us_scissor_60d": ("us_chains",), "us_scissor_20d": ("us_chains",), "us_chain_ex20": ("us_chains",),
    "pm1_cnt": ("top50_pm_consensus",),
    "zsxq_gap": ("zsxq_clean",), "zsxq_cnt30": ("zsxq_clean",),
    "risk_alert_5d_cnt": ("zsxq_l47",),
    "brok_cnt_90d": ("broker_reports",), "brok_gap": ("broker_reports",), "brok_orgs_90d": ("broker_reports",),
    "fund_full_cnt": ("fund_holdings_full",),
    "pm_nh": ("top50_pm_consensus",),
    "bt_inst_rfm_pct_60d": ("block_trade",),
    "sv_org_30d": ("inst_survey",), "sv_cnt_30d": ("inst_survey",),
    "lhb_inst_cnt60": ("lhb_inst",),
    "hn_clean": ("holder_num",),
    "wave_elo_miss_streak": ("l53_track_guard",), "wave_elo_score": ("l53_track_guard",),
    "mainline_core_tier": ("l53_track_guard",), "mkt_amt_yi": ("l53_track_guard",),
    "tox_90d": ("table1_flow_chip", "l54_polpure_filler"),
    "reg_risk_10d": ("table1_flow_chip",),
    "listed_days": ("table1_flow_chip",),
    "is_zt": ("table1_flow_chip", "a_daily"),
    "is_yizi": ("table1_flow_chip", "a_daily"),
    "is_financial": ("l54_polpure_filler",),
    "abps": ("table1_flow_chip", "table2_reflexivity", "l54_polpure_filler"),
    "ew_dd20": ("table1_flow_chip", "a_daily"),
    "mkt_up": ("a_daily", "l54_polpure_filler"),
    "pos60": ("a_daily", "l54_polpure_filler"),
    "ret": ("table1_flow_chip", "a_daily"),
    "clv": ("table1_flow_chip", "l54_polpure_filler"),
    "ml_any_t12": ("l53_track_guard", "l54_polpure_filler"),
    "daily_l2_r1": ("l54_polpure_filler",),
}


_GATE_FEED_DEPS: dict[str, tuple[str, ...]] = {
    "G_UNIV_CLEAN": ("table1_flow_chip", "a_daily"),
    "G_BUYABLE_T1O": ("a_daily",),
    "G_TOX_90D": ("cninfo_notices", "table1_flow_chip"),
    "G_LASA_SAFE": ("table1_flow_chip", "a_daily"),
    "G_IN_W8": ("table1_flow_chip", "a_daily", "policy_events", "us_chains"),
    "G_THR_95": ("table1_flow_chip", "a_daily", "table2_reflexivity"),
    "G_POL_ELIG": ("table1_flow_chip", "a_daily", "policy_events", "broad_indices"),
    "G_M1_POL": ("table2_reflexivity", "a_daily"),
    "G_PF7B_PM0": ("policy_events", "top50_pm_consensus"),
    "G_L50_POL_KICK": ("zsxq_clean", "broker_reports", "fund_holdings_full"),
    "G_L50_POL_N2": ("table1_flow_chip",),
    "G_US_ELIG": ("us_chains", "table1_flow_chip", "a_daily"),
    "G_ZSXQ_RISK5D": ("zsxq_l47",),
    "G_VOL1D_SPIKE": ("a_daily",),
    "G_SG_ELIG": ("table1_flow_chip", "a_daily", "table2_reflexivity"),
    "G_PB_ELIG": ("table1_flow_chip", "a_daily", "table2_reflexivity"),
    "G_PB_HN_VETO": ("holder_num",),
    "G_L53_NONPOL_MISS2": ("l53_track_guard",),
    "G_L53_POL_T4": ("l53_track_guard",),
    "G_L53_ELO_LAG": ("l53_track_guard",),
    "G_L54_FILLER_DATA": ("l54_polpure_filler", "table1_flow_chip", "a_daily", "l53_track_guard"),
    "G_L54_FILLER_RESONANCE": ("l54_polpure_filler", "table1_flow_chip"),
    "G_L54_CAUSAL_YIELD": ("l54_polpure_filler", "l53_track_guard"),
}


def verify_catalog_factor_coverage(
    res_l46: dict[str, Any] | None,
    feed_status: dict[str, Any] | None,
    as_of: str,
    stage: str = "EOD",
    extra_0925: dict[str, Any] | None = None,
    catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Verify 100% of LIVE_PROD required_factors & required_gates in astock2_strategy_catalog.json."""
    cat_p = Path(catalog_path) if catalog_path else CATALOG_JSON
    fs = feed_status if isinstance(feed_status, dict) else {}
    if not cat_p.exists():
        msg = f"[FACTOR_COVERAGE] verified=0/0 | missing=1 | upstream_dates=as_of={as_of} | status=RED_SCAN_FAULT (missing catalog)"
        return {"ok": False, "verified": 0, "total": 0, "missing": 1, "missing_names": ["CATALOG_JSON"], "missing_details": [{"name": "CATALOG_JSON", "reason": "MISSING_FILE"}], "gates_verified": 0, "gates_total": 0, "status": "RED_SCAN_FAULT", "log_line": msg}
    cat = json.loads(cat_p.read_text(encoding="utf-8"))
    req_factors: dict[str, dict[str, Any]] = {}
    req_gates: dict[str, dict[str, Any]] = {}
    legacy_l53 = str((res_l46 or {}).get("strategy_version") or "") in (
        "L4.1", "L4.5", "L4.6", "L4.6.1", "L4.7", "L4.8", "L5.0", "L5.1", "L5.2", "L5.3",
    )
    _l48_feed_only = frozenset({
        "zsxq_gap", "zsxq_cnt30", "risk_alert_5d_cnt",
        "brok_cnt_90d", "brok_gap", "brok_orgs_90d",
        "fund_full_cnt", "pm_nh", "bt_inst_rfm_pct_60d",
        "sv_org_30d", "sv_cnt_30d", "lhb_inst_cnt60", "hn_clean",
    })
    _l53_ctx_factors = {"wave_elo_miss_streak", "mkt_amt_yi"}
    if legacy_l53:
        _l53_ctx_factors |= {"wave_elo_score", "mainline_core_tier"}
    for s in cat.get("strategies", []):
        if s.get("stage") == "LIVE_PROD":
            if legacy_l53 and s.get("id") == "l54_polpure_filler":
                continue
            for f in s.get("required_factors") or []:
                req_factors[str(f["name"])] = f
            for g in s.get("required_gates") or []:
                req_gates[str(g["gate_id"])] = g

    fstats = (res_l46 or {}).get("factor_stats") or {}
    a1c_ctx = (res_l46 or {}).get("a1c_ctx") or {}
    l53_m = (res_l46 or {}).get("l53_meta") or fs.get("l53_track_guard") or {}
    missing_details: list[dict[str, Any]] = []
    verified = 0

    for fname, fmeta in req_factors.items():
        fail_code = str(fmeta.get("fail_code") or "RED_FACTOR_MISSING")
        max_null = float(fmeta.get("max_null_pct", 0.05))
        reason = ""
        deps = _FACTOR_FEED_DEPS.get(fname, ())
        for dk in deps:
            d_info = fs.get(dk)
            if not isinstance(d_info, dict):
                reason = f"MISSING_FEED:{dk}"
                break
            if d_info.get("critical"):
                reason = f"CRITICAL_FEED:{dk}({d_info.get('status', 'ERR')})"
                break
        if (not reason) and fname == "best_comp_rk":
            if not (a1c_ctx and len(a1c_ctx.get("codes") or []) > 0):
                reason = "MISSING_A1C_EOD_CTX"
            elif stage == "0925" and extra_0925 and (not extra_0925.get("a1c_ok", True)):
                reason = str(extra_0925.get("a1c_err") or "A1C_0925_UNAVAILABLE")
        elif (not reason) and fname in _l53_ctx_factors:
            if stage == "EOD" and ((not l53_m.get("elo_max_date")) or (not l53_m.get("ml_max_date"))):
                reason = "MISSING_L53_ELO_OR_ML"
        elif (not reason) and fname in fstats:
            npct = float(fstats[fname].get("null_pct", 1.0))
            if npct > max_null:
                reason = f"NULL_PCT:{npct:.4f}>{max_null:.4f}"
        elif (not reason) and fname not in _l48_feed_only:
            reason = f"MISSING_FACTOR_STAT:{fname}"
        elif (not reason) and (not deps):
            reason = "UNMAPPED_FACTOR"

        if reason:
            missing_details.append({"name": fname, "fail_code": fail_code, "reason": reason})
        else:
            verified += 1

    gates_verified = 0
    for g_id, g_meta in req_gates.items():
        g_fail_code = str(g_meta.get("fail_code") or "RED_GATE_FAULT")
        g_reason = ""
        g_deps = _GATE_FEED_DEPS.get(g_id)
        if g_deps is None:
            g_reason = "UNMAPPED_GATE"
        else:
            for dk in g_deps:
                d_info = fs.get(dk)
                if not isinstance(d_info, dict):
                    g_reason = f"MISSING_FEED:{dk}"
                    break
                if d_info.get("critical"):
                    g_reason = f"CRITICAL_FEED:{dk}({d_info.get('status', 'ERR')})"
                    break
            if (not g_reason) and g_id == "G_L53_ELO_LAG":
                if int(l53_m.get("elo_lag_td", 0) or 0) >= 999 or (bool(l53_m.get("live_mode")) and bool(l53_m.get("elo_amber_stale"))):
                    g_reason = f"ELO_LAG_CRITICAL:{l53_m.get('elo_lag_td')}"
        if g_reason:
            missing_details.append({"name": g_id, "fail_code": g_fail_code, "reason": g_reason})
        else:
            gates_verified += 1

    kpl_info = fs.get("kpl_zt_theme")
    if isinstance(kpl_info, dict) and kpl_info.get("critical"):
        missing_details.append({"name": "kpl_zt_theme", "fail_code": "RED_KPL_ZT_STALE", "reason": f"CRITICAL_FEED:kpl_zt_theme({kpl_info.get('status', 'ERR')})"})

    if stage == "0925" and extra_0925 and extra_0925.get("quote_missing_top1"):
        missing_details.append({"name": "0925_top1_quote", "fail_code": "RED_0925_QUOTE_MISSING", "reason": str(extra_0925["quote_missing_top1"])})

    total = len(req_factors)
    gates_total = len(req_gates)
    n_miss = len(missing_details)
    status = "RED_SCAN_FAULT" if n_miss > 0 else "GREEN"
    up_parts = [
        f"t1={fs.get('table1_flow_chip', {}).get('max_date', '?')}",
        f"t2={fs.get('table2_reflexivity', {}).get('max_date', '?')}",
        f"elo={l53_m.get('elo_max_date', '?')}",
        f"ml={l53_m.get('ml_max_date', '?')}",
        f"zsxq={fs.get('zsxq_clean', {}).get('max_eod', '?')}",
        f"b6={fs.get('zsxq_b6_overlay', {}).get('ov_asof', '?')}",
    ]
    up_str = ",".join(up_parts)
    log_line = f"[FACTOR_COVERAGE] verified={verified}/{total} | missing={n_miss} | gates={gates_verified}/{gates_total} | upstream_dates={up_str} | status={status}"
    if missing_details:
        log_line += " | miss_items=" + ",".join(f"{x['name']}({x['fail_code']}:{x['reason']})" for x in missing_details[:8])
    return {
        "ok": n_miss == 0,
        "stage": stage,
        "as_of": as_of,
        "verified": verified,
        "total": total,
        "missing": n_miss,
        "missing_names": [x["name"] for x in missing_details],
        "missing_details": missing_details,
        "gates_verified": gates_verified,
        "gates_total": gates_total,
        "upstream_dates": up_str,
        "status": status,
        "log_line": log_line,
    }
