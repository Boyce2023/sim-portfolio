#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_saa_data_lib.py — Pure PIT S6.1 x astock2 unified data, calendar, 5m bars, and slippage library.

Strictly adheres to D12 (no yfinance), read-only SQLite (?mode=ro), transient active windows:
  - s_5ban / s_duli_20cm >= 2026-07-01
  - s_duli_4b / s_duli_kayidong >= 2026-10-01
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sqlite3
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
ROOT = SIM.parent

for _p in (
    SIM / "backtests_astock/rd_duli_kayidong_transient_20261215",
    SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217",
    SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215",
    SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic",
    SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
    SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation",
    SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio",
    SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w2_sell_1y5y_by_strategy",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
W4D_PKL = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
S5_PKL = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
S6_PKL = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"
ABN_OPT_PQ = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b/abn_combo/opt_trades.parquet"
D20_OPT_PQ = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli20cm/opt_trades.parquet"
RD076_SUM_JSON = SIM / "backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/rd076_full_2y_summary.json"
L3_POOLS_JSON = SIM / "data/mainline_master/l3_core_pools_latest.json"
RD068_W5A_CSV = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214/w5a_trades_audit.csv"
CORE30_PQ = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2/core30_ma5_trades.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

TRANSIENT_START = {
    "s_5ban": "2026-07-01",
    "s_duli_20cm": "2026-07-01",
    "s_duli_4b": "2026-10-01",
    "s_duli_kayidong": "2026-10-01",
}
PERM_MAIN_SIDS = {
    "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12",
}
RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
BREAKOUT_SIDS = {"s_1to2", "s_3to4", "s_high"}
T1_S_TIERS = {"3to4_S(>=102)", "high_S(>=96)"}

# S6.1 official main-slot priority (strategy_astock.md L15)
S61_PRIO = {
    "s_5ban": 0.1,
    "s_duli_kayidong": 0.2,
    "s_3to4": 1.0,
    "s_high": 2.0,
    "s_2to3": 4.0,
    "s_4to5": 4.5,
    "s_1to2": 5.0,
    "s_fangong": 12.0,
    "s_20cm_l4_v11": 13.0,
    "s_20cm_l2_inst": 13.0,
    "s_20cm_l1_lowopen": 13.0,
}
S61_SUB = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def round2_half_up(x: float) -> float:
    return float(Decimal(str(round(float(x), 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def calc_dt_zt(pre_close: float, code6: str, is_st: bool = False, dt: str = "2026-01-01") -> tuple[float, float]:
    c = str(code6).zfill(6)
    is_20 = c.startswith(("300", "301", "688", "689"))
    if is_st:
        lim = Decimal("0.20") if is_20 else (Decimal("0.05") if dt < "2026-07-06" else Decimal("0.10"))
    else:
        lim = Decimal("0.20") if is_20 else Decimal("0.10")
    pc = Decimal(f"{float(pre_close):.6f}")
    dt_p = float((pc * (Decimal("1") - lim)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    zt_p = float((pc * (Decimal("1") + lim)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return dt_p, zt_p


def make_s61_rank_fn() -> Callable[[dict[str, Any], str, Any], tuple]:
    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(S61_PRIO[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in RANGLU_SIDS:
            base_mid = float(S61_SUB[sid])
            phase = 0
        elif sid in ("s_4to5", "s_fangong", "s_5ban", "s_duli_kayidong"):
            base_mid = p_val
            phase = 0
        else:
            base_mid = p_val
            phase = 0 if (bh == 925 or tier in T1_S_TIERS) else 1
        return (is_w, grp, phase, base_mid, -sc, bh, tie_last)
    return _fn


def load_all_context() -> dict[str, Any]:
    """Load unified S6.1 (2Y & 5Y-Perm), astock2 backends, SFC daily, 5m bars, and CSI300."""
    import _lib_transient as lt
    from step1_build_unified_ledger_and_features import _build_kayidong_abn95
    from step2_s6_collision_2026 import _to_tier1
    from s5_tier2_uncond_yield_engine import prepare_tier2_candidates
    from run_stage2_full_showdown import _norm_tr
    import _fm_pit_audit as pa
    import importlib.util
    _w2_spec = importlib.util.spec_from_file_location(
        "_w2_data_lib_exact",
        SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w2_sell_1y5y_by_strategy/_w2_data_lib.py",
    )
    w2l = importlib.util.module_from_spec(_w2_spec)
    _w2_spec.loader.exec_module(w2l)

    w4d = pickle.load(open(W4D_PKL, "rb"))
    s5 = pickle.load(open(S5_PKL, "rb"))
    s6 = pickle.load(open(S6_PKL, "rb"))

    cal_full = sorted({str(d)[:10] for d in (list(s5["cal_h"]) + list(s5["cal_l"]) + list(s6["cal_full"]))})
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    for i in range(1, len(cal_full)):
        prev_all.setdefault(cal_full[i], cal_full[i - 1])
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}

    # CSI300 full map from s5/s6 + index_klines_5y_cache.json
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    if IDX_CACHE_JSON.exists():
        idx_j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")).get("sh000300", {})
        for k, v in idx_j.items():
            hs300_map.setdefault(str(k)[:10], float(v))

    # RD076 2Y calendar (472 days: 2025-01-02 .. 2026-12-14)
    s76 = json.loads(RD076_SUM_JSON.read_text(encoding="utf-8"))
    dr76 = s76["daily_rows"]
    cal_2y = [str(r["trade_date"])[:10] for r in dr76]
    cal_5y = [d for d in cal_full if "2021-11-16" <= d <= cal_2y[-1]]

    # Build L3 pool code mapping
    l3_raw = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    tid_to_codes: dict[str, list[str]] = {}
    idx_l3 = 1
    for _l1, arr in l3_raw["l1_segments"].items():
        for it in arr:
            tid_to_codes[f"L3_{idx_l3:03d}"] = [str(c).zfill(6) for c in it["codes"]]
            idx_l3 += 1

    # S6.1 Pools:
    # 1) 5Y Permanent (no transient strategies, no retired s_pry)
    v2_perm = w4d["v2_plus_a"].copy()
    v2_perm = v2_perm[v2_perm["sid"].isin(PERM_MAIN_SIDS)].copy()
    v3_perm_raw = pd.concat([w4d["v3_plus_a"], s6["v3_ext"][s6["v3_ext"]["buy_date"] > "2026-12-03"]], ignore_index=True)
    v3_perm = v3_perm_raw[v3_perm_raw["sid"].isin(PERM_MAIN_SIDS)].copy()

    # 2) 2Y S6.1 Full (13 main strategies with HARD transient start dates!)
    v3_2y_s5ban = v3_perm_raw[(v3_perm_raw["sid"] == "s_5ban") & (v3_perm_raw["buy_date"].astype(str).str[:10] >= "2026-07-01")].copy()
    kd_all = _build_kayidong_abn95(s6)
    kd_act = kd_all[kd_all["buy_date"].astype(str).str[:10] >= "2026-10-01"].copy()
    v3_2y_kd = _to_tier1(kd_act, prev_all, ice_3d_max, sid="s_duli_kayidong", min_mkt_t=1.3, max_mkt_t=2.2)
    s5_2y = pd.concat([v3_perm, v3_2y_s5ban, v3_2y_kd], ignore_index=True)
    s5_2y = s5_2y[(s5_2y["buy_date"].astype(str).str[:10] >= cal_2y[0]) & (s5_2y["buy_date"].astype(str).str[:10] <= cal_2y[-1])].copy()

    # Tier 2: s_abn12 (all 5Y/2Y >=1.3T) & s_duli_4b (>=2026-10-01 ONLY!)
    abn_raw = _norm_tr(ABN_OPT_PQ)
    t2_abn_all = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_d4b_2610 = s6["t2_d4b"][s6["t2_d4b"]["buy_date"].astype(str).str[:10] >= "2026-10-01"].copy()
    t2_2y = pd.concat([t2_abn_all[t2_abn_all["buy_date"].astype(str).str[:10] >= cal_2y[0]], t2_d4b_2610], ignore_index=True)

    # Also build s_duli_20cm (>=2026-07-01, >=1.7T + L6b ON) for Scenario 1 standalone sensitivity
    d20_raw = pd.read_parquet(D20_OPT_PQ)
    d20_act = d20_raw[(d20_raw["buy_date"].astype(str).str[:10] >= "2026-07-01") & (d20_raw["l6b_on"].astype(bool)) & (d20_raw["t1_mkt_t"] >= 1.7)].copy()
    d20_act["sid"] = "s_duli_20cm"
    d20_act["strategy"] = "s_duli_20cm"
    d20_act["buy_hhmm"] = 925
    d20_act["is_untrig"] = False
    d20_act["net_ret"] = d20_act["net_ret_080"].astype(float)
    d20_act["tier"] = "s_duli_20cm"
    d20_act["is_wide"] = False
    d20_act["tie_amt_bps"] = 0.0
    d20_act["mkt_ice_3d_max"] = 0

    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())

    # Collect all codes needed across S6.1, RD076, RD068, Core30, duli4b
    all_codes: set[str] = set()
    for df_x in (v2_perm, s5_2y, t2_abn_all, t2_d4b_2610, d20_act):
        for c in df_x["code6"].astype(str):
            for p in (c.split("|") if "|" in c else [c]):
                if p.strip().isdigit():
                    all_codes.add(p.strip().zfill(6))
        if "legs_json" in df_x.columns:
            for lj in df_x["legs_json"].dropna():
                for lg in json.loads(lj):
                    all_codes.add(str(lg["code6"]).zfill(6))
    for cs in tid_to_codes.values():
        all_codes.update(cs)
    w5a = pd.read_csv(RD068_W5A_CSV)
    all_codes.update(w5a["Code6"].astype(str).str.zfill(6))
    c30_df = pd.read_parquet(CORE30_PQ)
    all_codes.update(c30_df["code6"].astype(str).str.zfill(6))

    # Load SFC daily from 2021-01-01 for all relevant codes (fast column-filtered read)
    sfc_cols = [
        "date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi",
        "real_free_mcap_yi", "is_zt", "is_dt", "is_yizi", "streak",
        "zdjk_active", "halt_10d", "reg_letter_10d", "tox_90d", "ret_20d",
    ]
    clean_codes = sorted(all_codes)
    sfc_df = pq.read_table(SFC_PQ, columns=sfc_cols, filters=[("code6", "in", clean_codes), ("date", ">=", "2021-01-01")]).to_pandas()
    sfc_df["date"] = sfc_df["date"].astype(str).str[:10]
    sfc_df["code6"] = sfc_df["code6"].astype(str).str.zfill(6)
    sfc_df = sfc_df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    sfc_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sfc_df.itertuples(index=False):
        dt_s, c6 = str(r.date), str(r.code6)
        pc = float(r.pre_close) if pd.notna(r.pre_close) else 0.0
        dt_px, zt_px = calc_dt_zt(pc, c6, bool(r.is_st), dt_s) if pc > 0 else (0.0, 0.0)
        qf = float(r.qfq_factor) if (pd.notna(r.qfq_factor) and float(r.qfq_factor) > 0) else 1.0
        op = float(r.open) if pd.notna(r.open) else 0.0
        cl = float(r.close) if pd.notna(r.close) else 0.0
        ac = float(r.adj_close) if (pd.notna(r.adj_close) and float(r.adj_close) > 0) else (cl / qf if cl > 0 else 0.0)
        sfc_map[(c6, dt_s)] = {
            "open": op, "high": float(r.high or 0.0), "low": float(r.low or 0.0), "close": cl,
            "pre_close": pc, "adj_close": ac, "qfq_factor": qf, "ao": op / qf if op > 0 else 0.0,
            "ret": float(r.ret) if pd.notna(r.ret) else 0.0,
            "open_ret": float(r.open_ret) if pd.notna(r.open_ret) else 0.0,
            "amt_yi": float(r.amt_yi) if pd.notna(r.amt_yi) else 0.0,
            "is_st": bool(r.is_st), "is_zt": bool(r.is_zt), "is_dt": bool(r.is_dt), "is_yizi": bool(r.is_yizi),
            "dt_px": dt_px, "zt_px": zt_px, "mkt": str(r.mkt),
            "ret_20d": float(r.ret_20d) if pd.notna(r.ret_20d) else 0.0,
        }

    # Build stk_map for S6.1 yield engines + universal S6.1 codes
    from _t2_yield_data import load_universal_stk_map
    s61_codes = set()
    for df_x in (v2_perm, s5_2y, t2_abn_all, t2_d4b_2610, d20_act):
        for c in df_x["code6"].astype(str):
            for p in (c.split("|") if "|" in c else [c]):
                if p.strip().isdigit():
                    s61_codes.add(p.strip().zfill(6))
        if "legs_json" in df_x.columns:
            for lj in df_x["legs_json"].dropna():
                for lg in json.loads(lj):
                    s61_codes.add(str(lg["code6"]).zfill(6))
    stk_map = load_universal_stk_map(s61_codes, min_date="2021-01-01")

    # Build RD076 daily_rows map & duli4b exact 2026-10+ pre-candidate calendar
    rd076_by_dt = {str(r["trade_date"])[:10]: r for r in dr76}
    d4b_precand = _build_duli4b_precands(cal_2y, prev_all, mkt_amt_t, t2_d4b_2610)

    # Preload 5m bars for S6.1 BO pairs + RD068 + RD076 top1 stocks + d4b precands
    m5_pairs: set[tuple[str, str]] = set()
    for df_x in (v2_perm, s5_2y, t2_abn_all, t2_d4b_2610):
        for r in df_x.itertuples(index=False):
            c_raw = str(r.code6)
            if "|" in c_raw:
                continue
            c6 = c_raw.zfill(6)
            bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
            m5_pairs.add((c6, bd))
            m5_pairs.add((c6, ed))
    for r in w5a.itertuples(index=False):
        c6 = str(r.Code6).zfill(6)
        ib = cal_full.index(r.EntryDate) if r.EntryDate in cal_full else -1
        ie = cal_full.index(r.ExitDate) if r.ExitDate in cal_full else -1
        if 0 <= ib <= ie:
            for k in range(ib, ie + 1):
                m5_pairs.add((c6, cal_full[k]))
    for dt_x, pc_list in d4b_precand.items():
        for pc_it in pc_list:
            m5_pairs.add((pc_it["code6"], dt_x))
    # Also add RD076 top-300 codes on 2025+ for intraday timing
    rd076_pool_codes = {c for cs in tid_to_codes.values() for c in cs}
    for dt_x in cal_2y:
        b0 = (rd076_by_dt.get(dt_x) or {}).get("bullish") or []
        if b0:
            for c in tid_to_codes.get(b0[0]["tid"], [])[:10]:
                m5_pairs.add((c, dt_x))
                nxt_idx = cal_2y.index(dt_x) + 1
                if nxt_idx < len(cal_2y):
                    m5_pairs.add((c, cal_2y[nxt_idx]))
    w2l_sources = list(w2l.SOURCES_5M) + [
        SIM / "data/wave2_astock2_5m_pit.parquet",
        SIM / "data/wave2_core30_dip_5m_pit.parquet",
    ]
    w2l.SOURCES_5M = w2l_sources
    m5_map = w2l.load_5m_bars_for_pairs(m5_pairs)

    return {
        "cal_full": cal_full, "cal_2y": cal_2y, "cal_5y": cal_5y,
        "prev_all": prev_all, "mkt_amt_t": mkt_amt_t, "ice_3d_max": ice_3d_max,
        "hs300_map": hs300_map, "zdjk_fn": zdjk_fn, "rank_fn": make_s61_rank_fn(),
        "v2_perm": v2_perm, "v3_perm": v3_perm, "s5_2y": s5_2y,
        "t2_abn_all": t2_abn_all, "t2_d4b_2610": t2_d4b_2610, "t2_2y": t2_2y,
        "d20_act": d20_act, "tid_to_codes": tid_to_codes, "rd076_by_dt": rd076_by_dt,
        "dr76": dr76, "w5a": w5a, "c30_df": c30_df,
        "sfc_map": sfc_map, "stk_map": stk_map, "m5_map": m5_map,
        "d4b_precand": d4b_precand,
    }


def _build_duli4b_precands(
    cal_2y: list[str],
    prev_all: dict[str, str],
    mkt_amt_t: dict[str, float],
    t2_d4b_2610: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    """Build exact 2026-10-01+ duli_4b pre-candidates (T-1 clean streak==4 + macro gate [1.30T, 1.85T] & ratio<=1.15)."""
    from _common_26h2 import BREADTH_PQ
    mb = pd.read_parquet(BREADTH_PQ, columns=["date", "t1_mkt_amt_ratio_20d"])
    mb["date"] = mb["date"].astype(str).str[:10]
    ratio_map = dict(zip(mb["date"], mb["t1_mkt_amt_ratio_20d"].astype(float)))
    # Fallback ratio from mkt_amt_t for any date beyond BREADTH_PQ
    sorted_amt_dates = sorted(mkt_amt_t.keys())
    for idx_d, ds in enumerate(sorted_amt_dates):
        if ds not in ratio_map and idx_d >= 20:
            ma20 = float(np.mean([mkt_amt_t[sorted_amt_dates[j]] for j in range(idx_d - 20, idx_d)]))
            if ma20 > 0:
                ratio_map[ds] = mkt_amt_t[ds] / ma20

    trig_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in t2_d4b_2610.itertuples(index=False)}

    df = pq.read_table(
        SFC_PQ,
        columns=[
            "date", "code6", "name", "is_st", "open", "high", "low", "close",
            "pre_close", "amt_yi", "real_free_mcap_yi", "is_zt", "is_dt",
            "streak", "zdjk_active", "halt_10d", "reg_letter_10d", "tox_90d",
        ],
        filters=[("date", ">=", "2026-09-20")],
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    for col in ("date", "is_zt", "streak", "zdjk_active", "halt_10d", "is_st", "close"):
        df["prev_" + col] = df.groupby("code6")[col].shift(1)
    is10 = ~df["code6"].str.startswith(("300", "301", "688", "689", "8", "4", "92"))
    cand = df[
        (df["date"] >= "2026-10-01")
        & is10
        & (~df["is_st"].eq(True))
        & (~df["prev_is_st"].eq(True))
        & (df["prev_is_zt"].eq(True))
        & (df["prev_streak"] == 4)
        & (df["prev_zdjk_active"] == 0)
        & (df["prev_halt_10d"] == 0)
    ].copy()

    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cand.itertuples(index=False):
        dt = str(r.date)
        t1_d = prev_all.get(dt, str(r.prev_date))
        mt = float(mkt_amt_t.get(t1_d, 0.0))
        rat = float(ratio_map.get(dt, ratio_map.get(t1_d, 1.0)))
        macro_ok = (1.30 <= mt <= 1.85) and (rat <= 1.15)
        pc = float(r.prev_close or 0.0)
        op_pct = (float(r.open) / pc - 1.0) * 100.0 if pc > 0 else 0.0
        hi_pct = (float(r.high) / pc - 1.0) * 100.0 if pc > 0 else 0.0
        cl_pct = (float(r.close) / pc - 1.0) * 100.0 if pc > 0 else 0.0
        rturn = float(r.amt_yi or 0.0) / float(r.real_free_mcap_yi or 1e9) * 100.0 if float(r.real_free_mcap_yi or 0.0) > 0 else 0.0
        a24_ok = (int(r.reg_letter_10d or 0) == 0) and (not bool(r.tox_90d))
        out[dt].append({
            "date": dt, "code6": str(r.code6), "name": str(r.name),
            "t1_mkt_t": mt, "ratio_20d": rat, "macro_ok": macro_ok, "a24_ok": a24_ok,
            "open_pct": op_pct, "high_pct": hi_pct, "close_pct": cl_pct, "rturn": rturn,
            "triggered": (dt, str(r.code6)) in trig_keys,
        })
    return dict(out)


def compute_d15_stats(
    cal: list[str] | np.ndarray,
    dr: np.ndarray,
    c300: np.ndarray,
    trade_rets: list[float] | np.ndarray,
    lo: str,
    hi: str,
) -> dict[str, Any]:
    """Compute complete D15 metrics: NAV, CAGR, MDD, Calmar, Sharpe, Monthly WR, Trade WR, PLR, CSI300 Net Excess."""
    cal_l = [str(d)[:10] for d in cal]
    idx = [i for i, d in enumerate(cal_l) if lo <= d <= hi]
    if not idx:
        return {"days": 0, "nav": 1.0, "cagr%": 0.0, "mdd%": 0.0, "calmar": 0.0, "sharpe": 0.0, "c300_x": 1.0, "ex300_x": 1.0, "ex300_pp": 0.0, "m_wr%": "0/0(0.0%)", "n_trades": 0, "wr%": 0.0, "plr": 0.0}
    dw = np.asarray(dr, dtype=np.float64)[idx]
    cw = np.asarray(c300, dtype=np.float64)[idx]
    eq = np.cumprod(1.0 + dw)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    sd = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
    shp = float(np.mean(dw) / sd * np.sqrt(242.0)) if sd > 1e-12 else 0.0
    yrs = max(len(idx) / 242.0, 1e-6)
    cagr = (nav ** (1.0 / yrs) - 1.0) * 100.0 if nav > 0 else -100.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else (99.0 if cagr > 0 else 0.0)
    ym = np.array([cal_l[i][:7] for i in idx])
    mr = pd.DataFrame({"ym": ym, "r": dw}).groupby("ym", sort=True)["r"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    pos_m, tot_m = int((mr > 0).sum()), int(len(mr))
    c3x = float(np.prod(1.0 + cw))

    tr = np.asarray(trade_rets, dtype=np.float64)
    tr = tr[np.isfinite(tr)]
    n_tr = int(len(tr))
    if n_tr > 0:
        wins = tr[tr > 0]
        losses = tr[tr <= 0]
        wr = float(len(wins) / n_tr * 100.0)
        avg_w = float(np.mean(wins)) if len(wins) else 0.0
        avg_l = float(np.mean(np.abs(losses))) if len(losses) else 0.0
        plr = float(avg_w / avg_l) if avg_l > 1e-9 else (99.0 if avg_w > 0 else 0.0)
    else:
        wr, plr = 0.0, 0.0

    return {
        "days": len(idx),
        "nav": round(nav, 4),
        "cagr%": round(cagr, 2),
        "mdd%": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(shp, 2),
        "c300_x": round(c3x, 4),
        "ex300_x": round(nav / max(c3x, 1e-9), 4),
        "ex300_pp": round((nav - c3x) * 100.0, 2),
        "m_wr%": f"{pos_m}/{tot_m}({pos_m/max(tot_m,1)*100:.1f}%)",
        "n_trades": n_tr,
        "wr%": round(wr, 1),
        "plr": round(plr, 2),
    }
