#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_data_lib.py — Pure S6.1 unified trade ledger, 1m/5m bar loaders, and ROUND_HALF_UP limits."""
from __future__ import annotations

import json
import os
import pickle
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
M1_1Y_PQ = SIM / "data/qmt_1y_1m_bars_202512_202611.parquet"
M1_ARC_PQ = SIM / "data/qmt_daily_1m_archive.parquet"

SOURCES_5M = [
    SIM / "data/all_strategies_5m_complete_pit.parquet",
    SIM / "data/cand_5m_bars_v15_complete.parquet",
    SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/exit_5m_20cm.parquet",
    SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/intraday_5m_20cm_full.parquet",
    SIM / "backtests_astock/rd_20cm_l1_l2_independent_5m_exit_20261204/_cache/exit_5m_l1_l2.parquet",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine/_cache/abn12_5m_bars.parquet",
    SIM / "backtests_astock/rd_abn10d_t1_timing_and_line_20261215/_cache_5m_pool.parquet",
    SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet",
    SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204/_cache/intraday_5m_unbiased.parquet",
    SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
]

W4D_PKL = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
S5_PKL = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
S6_PKL = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"
ABN_NOSW_PQ = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4c_switches_and_regimes/_cache/abn_combo_v3_nosw.parquet"
D4B_OPT_PQ = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli4b/opt_trades.parquet"
D20_OPT_PQ = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli20cm/opt_trades.parquet"
FIVEB_PQ = SIM / "backtests_astock/rd_duli20cm_resonance_deep_dev_20261203/_cache/five_board_trades_full.parquet"
UNIFIED_PQ = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217/unified_trades_with_prior_surge.parquet"

PERM_STRATS = [
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high",
    "s_fangong_legs", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12",
]
TRANS_STRATS = ["s_5ban", "s_duli_20cm", "s_duli_4b", "s_duli_kayidong"]
TRANSIENT_MIN_BD = {
    "s_5ban": "2026-07-01",
    "s_duli_20cm": "2026-07-01",
    "s_duli_4b": "2026-10-01",
    "s_duli_kayidong": "2026-10-01",
}


def round2_half_up(x: float) -> float:
    return float(Decimal(str(round(float(x), 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def calc_dt_zt(pre_close: float, code6: str, is_st: bool = False) -> tuple[float, float]:
    c = str(code6).zfill(6)
    is_20 = c.startswith(("300", "301", "688", "689"))
    if is_st:
        lo, hi = Decimal("0.95"), Decimal("1.05")
    elif is_20:
        lo, hi = Decimal("0.80"), Decimal("1.20")
    else:
        lo, hi = Decimal("0.90"), Decimal("1.10")
    pc = Decimal(str(round(float(pre_close), 4)))
    dt = float((pc * lo).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    zt = float((pc * hi).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return dt, zt


def load_calendar_and_caches() -> dict[str, Any]:
    w4d = pickle.load(open(W4D_PKL, "rb"))
    s5 = pickle.load(open(S5_PKL, "rb"))
    s6 = pickle.load(open(S6_PKL, "rb"))
    cal_full = sorted({str(d)[:10] for d in (list(s5["cal_h"]) + list(s5["cal_l"]) + list(s6["cal_full"]))})
    d2i_cal = {d: i for i, d in enumerate(cal_full)}
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    return {
        "w4d": w4d, "s5": s5, "s6": s6,
        "cal_full": cal_full, "d2i_cal": d2i_cal,
        "prev_all": prev_all, "mkt_amt_t": mkt_amt_t,
        "ice_3d_max": ice_3d_max, "hs300_map": hs300_map,
    }


def load_enriched_s61_ledger(caches: dict[str, Any]) -> pd.DataFrame:
    """Load pure S6.1 triggered ledger with exact exit_hhmm and exit_reason, enforcing transient windows."""
    w4d, s6 = caches["w4d"], caches["s6"]
    main_all = pd.concat(
        [w4d["v2_plus_a"], w4d["v3_plus_a"], s6["v3_ext"][s6["v3_ext"]["buy_date"] > "2026-12-03"]],
        ignore_index=True,
    )
    trig = main_all[~main_all["is_untrig"].astype(bool)].copy()

    # Build lookup maps for exit_hhmm & exit_reason
    main_ex_map: dict[tuple[str, str, str], tuple[int, str]] = {}
    fg_leg_ex_map: dict[tuple[str, str], tuple[int, str]] = {}
    for r in trig.itertuples(index=False):
        sid = str(r.sid)
        bd = str(r.buy_date)[:10]
        eh = int(r.exit_hhmm) if pd.notna(r.exit_hhmm) else 1500
        er = str(r.exit_reason) if pd.notna(r.exit_reason) else ""
        if sid == "s_fangong" and pd.notna(getattr(r, "legs_json", None)):
            for lg in json.loads(r.legs_json):
                fg_leg_ex_map[(bd, str(lg["code6"]).zfill(6))] = (
                    int(lg.get("exit_hhmm", 1500)),
                    str(lg.get("exit_reason", "")),
                )
        else:
            main_ex_map[(sid, bd, str(r.code6).zfill(6))] = (eh, er)

    abn = pd.read_parquet(ABN_NOSW_PQ)
    abn_ex_map = {
        (str(r.buy_date)[:10], str(r.code6).zfill(6)): (int(r.exit_hhmm), str(r.exit_reason))
        for r in abn.itertuples(index=False)
    }

    d4b = pd.read_parquet(D4B_OPT_PQ)
    d4b_ex_map = {
        (str(r.buy_date)[:10], str(r.code6).zfill(6)): (int(r.exit_hhmm), str(r.exit_reason))
        for r in d4b.itertuples(index=False)
    }
    for r in s6["t2_d4b"].itertuples(index=False):
        d4b_ex_map[(str(r.buy_date)[:10], str(r.code6).zfill(6))] = (
            int(r.exit_hhmm),
            str(getattr(r, "exit_reason", "") or ""),
        )

    d20 = pd.read_parquet(D20_OPT_PQ)
    d20_ex_map = {
        (str(r.buy_date)[:10], str(r.code6).zfill(6)): (int(r.exit_hhmm), str(r.exit_reason))
        for r in d20.itertuples(index=False)
    }

    fb = pd.read_parquet(FIVEB_PQ)
    fb_ex_map = {
        (str(r.buy_date)[:10], str(r.c6).zfill(6)): str(r.exit_reason)
        for r in fb.itertuples(index=False)
    }

    # Load kayidong exit_hhmm & exit_reason
    sys.path.insert(0, str(SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"))
    sys.path.insert(0, str(SIM / "backtests_astock/rd_duli_kayidong_transient_20261215"))
    from step1_build_unified_ledger_and_features import _build_kayidong_abn95  # noqa: E402
    kd = _build_kayidong_abn95(s6)
    kd_ex_map = {
        (str(r.buy_date)[:10], str(r.code6).zfill(6)): (int(r.exit_hhmm), str(r.exit_reason))
        for r in kd.itertuples(index=False)
    }

    u = pd.read_parquet(UNIFIED_PQ)
    # Strict filter: keep perm strats + active window transient strats only; exclude aggregate s_fangong & s_duli_20cm_nosw & s_abn12_ge13T duplicate
    keep_sids = set(PERM_STRATS) | set(TRANS_STRATS)
    u = u[u["strategy_id"].isin(keep_sids)].copy()
    u = u[~(u["is_transient"].astype(bool) & (~u["in_active_window"].astype(bool)))].copy()
    for ts_id, min_bd in TRANSIENT_MIN_BD.items():
        u = u[~((u["strategy_id"] == ts_id) & (u["buy_date"] < min_bd))].copy()

    eh_list, er_list = [], []
    for r in u.itertuples(index=False):
        sid = str(r.strategy_id)
        bd = str(r.buy_date)[:10]
        c6 = str(r.code6).zfill(6)
        if sid == "s_fangong_legs":
            eh, er = fg_leg_ex_map.get((bd, c6), (1500, ""))
        elif sid == "s_abn12":
            eh, er = abn_ex_map.get((bd, c6), (1500, ""))
        elif sid == "s_duli_4b":
            eh, er = d4b_ex_map.get((bd, c6), (1500, ""))
        elif sid == "s_duli_20cm":
            eh, er = d20_ex_map.get((bd, c6), (1500, ""))
        elif sid == "s_duli_kayidong":
            eh, er = kd_ex_map.get((bd, c6), (1500, ""))
        else:
            eh, er = main_ex_map.get((sid, bd, c6), (1500, ""))
            if sid == "s_5ban" and (not er):
                er = fb_ex_map.get((bd, c6), "")
        eh_list.append(eh)
        er_list.append(er)

    u["exit_hhmm"] = eh_list
    u["exit_reason"] = er_list
    u["code6"] = u["code6"].astype(str).str.zfill(6)
    return u.reset_index(drop=True)


def load_sfc_daily(codes: set[str], min_date: str = "2021-01-01") -> dict[tuple[str, str], dict[str, Any]]:
    clean = sorted({str(c).zfill(6) for c in codes if str(c).strip().isdigit()})
    cols = ["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "is_st", "is_zt", "is_dt", "is_yizi"]
    tbl = pq.read_table(SFC_PQ, columns=cols, filters=[("code6", "in", clean), ("date", ">=", min_date)])
    df = tbl.to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.drop_duplicates(["code6", "date"], keep="last")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in df.itertuples(index=False):
        dt_px, zt_px = calc_dt_zt(float(r.pre_close), r.code6, bool(r.is_st))
        out[(r.code6, r.date)] = {
            "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
            "pre_close": float(r.pre_close), "is_st": bool(r.is_st),
            "is_zt": bool(r.is_zt), "is_dt": bool(r.is_dt), "is_yizi": bool(r.is_yizi),
            "dt_px": dt_px, "zt_px": zt_px, "mkt": str(r.mkt),
        }
    return out


def load_1m_bars_for_pairs(target_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict[int, dict[str, float]]]:
    """Load 1m bars for exact (code6, YYYY-MM-DD) pairs from 1Y 1m + daily archive."""
    if not target_pairs:
        return {}
    codes = sorted({c for c, _ in target_pairs})
    parts = []
    for p in (M1_1Y_PQ, M1_ARC_PQ):
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=["c6", "dt", "hhmm", "open", "high", "low", "close", "volume"], filters=[("c6", "in", codes)])
        d = tbl.to_pandas()
        d["c6"] = d["c6"].astype(str).str.zfill(6)
        d["dt"] = d["dt"].astype(str).str[:10]
        d["hhmm"] = d["hhmm"].astype(int)
        d = d[d.apply(lambda r: (r["c6"], r["dt"]) in target_pairs, axis=1)]
        parts.append(d)
    if not parts:
        return {}
    comb = pd.concat(parts, ignore_index=True).drop_duplicates(["c6", "dt", "hhmm"], keep="last")
    out: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
    for (c6, dt), g in comb.groupby(["c6", "dt"], sort=False):
        out[(c6, dt)] = {
            int(r.hhmm): {"open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close), "vol": float(r.volume)}
            for r in g.itertuples(index=False)
        }
    return out


def load_5m_bars_for_pairs(target_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict[int, dict[str, float]]]:
    """Load 5m bars for exact (code6, YYYY-MM-DD) pairs across all verified raw-price 5m caches."""
    if not target_pairs:
        return {}
    codes = sorted({c for c, _ in target_pairs})
    out: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
    remaining = set(target_pairs)
    for p in SOURCES_5M:
        if not remaining or not p.exists():
            continue
        rem_codes = sorted({c for c, _ in remaining})
        schema = pq.ParquetFile(p).schema_arrow.names
        dcol = "date" if "date" in schema else "dt"
        hcol = "hhmm" if "hhmm" in schema else "hhmm_int"
        vcol = ["volume"] if "volume" in schema else []
        try:
            tbl = pq.read_table(p, columns=["c6", dcol, hcol, "open", "high", "low", "close"] + vcol, filters=[("c6", "in", rem_codes)])
        except Exception:
            tbl = pq.read_table(p, columns=["c6", dcol, hcol, "open", "high", "low", "close"] + vcol)
        d = tbl.to_pandas()
        d["c6"] = d["c6"].astype(str).str.zfill(6)
        d["dt_s"] = d[dcol].astype(str).str[:10]
        # Filter down fast using vectorized index membership
        mask = pd.MultiIndex.from_frame(d[["c6", "dt_s"]]).isin(remaining)
        d = d[mask].copy()
        if d.empty:
            continue
        d["h_int"] = d[hcol].astype(str).str.replace(":", "", regex=False).astype(int)
        if "volume" not in d.columns:
            d["volume"] = 0.0
        for (c6, dt), g in d.groupby(["c6", "dt_s"], sort=False):
            key = (c6, dt)
            if key in out:
                continue
            out[key] = {
                int(r.h_int): {"open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close), "vol": float(r.volume)}
                for r in g.itertuples(index=False)
            }
            remaining.discard(key)
    return out
