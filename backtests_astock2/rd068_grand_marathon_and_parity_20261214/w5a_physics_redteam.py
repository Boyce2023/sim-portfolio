#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5a_physics_redteam.py — RD068 Wave 5 Red Team A: Independent Physics, 5m Slippage, MC200 & Direct ExTopK Audit."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

from decimal import Decimal, ROUND_HALF_UP
import gc
import importlib.util
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD064_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_FLOW_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
M5_WAVE2_PQ = DATA_DIR / "wave2_astock2_5m_pit.parquet"
M5_ALL_PQ = DATA_DIR / "all_strategies_5m_complete_pit.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

IS_LO, IS_HI = "2021-01-04", "2024-12-31"
DEV_LO, DEV_HI = "2021-01-04", "2025-12-31"
NEAR3Y_LO, NEAR3Y_HI = "2023-12-01", "2026-12-08"
OOS26_LO, OOS26_HI = "2026-01-01", "2026-12-08"
H2_EXJUL_LO, H2_EXJUL_HI = "2026-08-01", "2026-12-08"
FULL_LO, FULL_HI = "2021-01-04", "2026-12-08"
CUT924_LO, CUT924_HI = "2024-09-24", "2024-10-10"
FRICTIONS = (80.0, 120.0, 150.0, 200.0)


def open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def calc_fee_indep(rt_bps: float) -> tuple[float, float]:
    """Independent fee split matching A-share convention (stamp duty 5bps on sell)."""
    if abs(rt_bps - 30.0) < 1e-6:
        return 0.00125, 0.00175
    return float(rt_bps / 20000.0 - 0.00025), float(rt_bps / 20000.0 + 0.00025)


def calc_limit_decimal_exact(prev_close_adj_raw: float, code6: str, is_st: bool, trade_date: str) -> tuple[float, float]:
    """Exact A-share Decimal ROUND_HALF_UP limit-up / limit-down on today's raw price basis."""
    c6 = str(code6).zfill(6)
    is_20cm = c6.startswith(("300", "301", "688", "689"))
    if is_st:
        lim = Decimal("0.20") if is_20cm else (Decimal("0.05") if str(trade_date) < "2026-07-06" else Decimal("0.10"))
    else:
        lim = Decimal("0.20") if is_20cm else Decimal("0.10")
    pc = Decimal(f"{float(prev_close_adj_raw):.6f}")
    zt = float((pc * (Decimal("1") + lim)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    dt = float((pc * (Decimal("1") - lim)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return zt, dt


def load_native_daily_for_codes(codes6: set[str], min_date: str = "2020-12-20", max_date: str = FULL_HI) -> dict[tuple[str, str], dict[str, float]]:
    """Directly read native a_daily + a_delisted_daily in float64 without touching l50_px cache."""
    need_tk = {f"{str(c).zfill(6)}.{'SH' if str(c).zfill(6).startswith(('6', '9')) else 'SZ'}" for c in codes6}
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    frames = []
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        dfp = pd.read_parquet(pq_p, columns=cols)
        dfp = dfp[dfp["ticker"].astype(str).isin(need_tk)].copy()
        if dfp.empty:
            continue
        dfp["ds"] = pd.to_datetime(dfp["date"]).dt.strftime("%Y-%m-%d")
        dfp = dfp[(dfp["ds"] >= min_date) & (dfp["ds"] <= max_date)]
        if not dfp.empty:
            frames.append(dfp)
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(["ds", "ticker"], keep="last") if frames else pd.DataFrame()
    out: dict[tuple[str, str], dict[str, float]] = {}
    for r in raw.itertuples(index=False):
        c6 = str(r.ticker)[:6].zfill(6)
        op, hi, lo, cl = float(r.open), float(r.high), float(r.low), float(r.close)
        ac = float(r.adj_close) if np.isfinite(r.adj_close) and r.adj_close > 0 else cl
        qf = float(r.qfq_factor) if np.isfinite(r.qfq_factor) and r.qfq_factor > 0 else (cl / ac if ac > 0 else 1.0)
        qr = ac / cl if cl > 0 else 1.0
        out[(str(r.ds), c6)] = {
            "open": op, "high": hi, "low": lo, "close": cl, "adj_close": ac,
            "qfq_factor": qf, "adj_open_qr": op * qr, "adj_open_qf": op / qf,
            "adj_high": hi * qr, "adj_low": lo * qr,
            "volume": float(r.volume) if np.isfinite(r.volume) else 0.0,
            "amount": float(r.amount) if np.isfinite(r.amount) else 0.0,
        }
    return out


def load_native_st_for_codes(codes6: set[str], max_date: str = FULL_HI) -> dict[tuple[str, str], bool]:
    """Independently load PIT is_st flags directly from stock_flow_chip_pit.parquet."""
    c_set = {str(c).zfill(6) for c in codes6}
    df_st = pd.read_parquet(STOCK_FLOW_PQ, columns=["date", "code6", "is_st"], filters=[("date", "<=", max_date)])
    df_st["c6"] = df_st["code6"].astype(str).str.zfill(6)
    df_st = df_st[df_st["c6"].isin(c_set)].copy()
    df_st["ds"] = df_st["date"].astype(str).str[:10]
    df_st = df_st.drop_duplicates(["ds", "c6"], keep="last")
    return {(str(r.ds), str(r.c6)): bool(r.is_st) for r in df_st.itertuples(index=False)}


def load_native_csi300(dates: np.ndarray) -> np.ndarray:
    """Independently load sh000300 daily close from raw index_klines_5y_cache.json."""
    j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")).get("sh000300", {})
    s = pd.Series({str(k)[:10]: float(v) for k, v in j.items()})
    return s.reindex([str(d) for d in dates]).ffill().bfill().to_numpy(np.float64)


def load_native_5m_microscope(target_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Load exact raw 5m bars (09:30/09:35/09:40 -> hhmm_int 935/940/945) from wave2_astock2_5m ∪ all_strategies_5m."""
    need_d = {d for d, _ in target_pairs}
    need_c = {c for _, c in target_pairs}
    frames = []
    for src_name, pq_p in [("wave2_astock2_5m", M5_WAVE2_PQ), ("all_strategies_5m", M5_ALL_PQ)]:
        if not pq_p.exists():
            continue
        df5 = pd.read_parquet(pq_p, columns=["date", "c6", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        df5["c6"] = df5["c6"].astype(str).str.zfill(6)
        df5["date"] = df5["date"].astype(str).str[:10]
        df5 = df5[df5["date"].isin(need_d) & df5["c6"].isin(need_c)].copy()
        if not df5.empty:
            df5["src_5m"] = src_name
            frames.append(df5)
    if not frames:
        return {}
    bars = pd.concat(frames, ignore_index=True)
    bars = bars.drop_duplicates(["date", "c6", "hhmm_int"], keep="first").sort_values(["date", "c6", "hhmm_int"])
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (dk, ck), grp in bars.groupby(["date", "c6"], sort=False):
        if (str(dk), str(ck)) not in target_pairs:
            continue
        rec: dict[str, Any] = {"src_5m": str(grp["src_5m"].iloc[0]), "n_bars": int(len(grp)), "bars": {}}
        for r in grp.itertuples(index=False):
            hh = int(r.hhmm_int)
            if hh in (935, 940, 945, 950):
                vol = float(r.volume)
                amt = float(r.amount)
                vwap = amt / vol if vol > 0 else float(r.close)
                rec["bars"][hh] = {
                    "open": float(r.open), "high": float(r.high), "low": float(r.low),
                    "close": float(r.close), "volume": vol, "amount": amt, "vwap": vwap,
                }
        out[(str(dk), str(ck))] = rec
    return out


def audit_trades_from_native_raw(
    scheme_id: str, trades_df: pd.DataFrame, px: dict[str, Any],
    raw_daily: dict[tuple[str, str], dict[str, float]],
    st_map: dict[tuple[str, str], bool],
    name_map: dict[str, str],
    swap_override_map: dict[tuple[str, str], float] | None = None,
    swap_dates: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independent Pillar 1: native a_daily+a_delisted float64 re-pricing & corrected Decimal ROUND_HALF_UP check."""
    dates = px["dates"]
    d2i = px["d2i"]
    c2m = px["c2m"]
    audit_rows: list[dict[str, Any]] = []
    max_abs_err_ent, max_rel_err_ent = 0.0, 0.0
    max_abs_err_ex, max_rel_err_ex = 0.0, 0.0
    max_qf_vs_qr_err = 0.0
    max_ret80_diff_bps = 0.0
    n_ent_viol, n_ex_viol, n_st_viol, n_susp_viol, n_exdiv_days = 0, 0, 0, 0, 0
    violations: list[dict[str, Any]] = []
    prod_eng_80 = 1.0
    prod_nat_by_bps = {int(b): 1.0 for b in FRICTIONS}

    for idx_t, r in enumerate(trades_df.itertuples(index=False)):
        c6 = str(r.code6).zfill(6)
        ed, xd = str(r.entry_date), str(r.exit_date)
        et_i, ex_i, mj = int(d2i[ed]), int(d2i[xd]), int(c2m[c6])
        is_swap_in = bool(swap_dates is not None and str(getattr(r, "src", "MAIN")) == "MAIN" and ed in swap_dates)
        was_yield = bool(getattr(r, "was_yield_exit", False))
        is_close_exit = (xd == FULL_HI)

        rr_e = raw_daily.get((ed, c6))
        rr_x = raw_daily.get((xd, c6))
        prev_ed = str(dates[et_i - 1]) if et_i > 0 else ""
        prev_xd = str(dates[ex_i - 1]) if ex_i > 0 else ""
        rp_e = raw_daily.get((prev_ed, c6))
        rp_x = raw_daily.get((prev_xd, c6))

        eng_ao_e = float(px["ao"][et_i, mj])
        eng_ex_px = float(px["ac_ff"][ex_i, mj]) if is_close_exit else float(px["ao"][ex_i, mj])

        ent_ok, ex_ok = True, True
        ent_reason, ex_reason = "OK", "OK"
        if rr_e is None or rr_e["volume"] <= 0 or rr_e["open"] <= 0:
            ent_ok, ent_reason = False, "SUSP_OR_MISSING_RAW_ENTRY"
            n_ent_viol += 1; n_susp_viol += 1
        if rr_x is None or rr_x["volume"] <= 0 or (rr_x["close"] if is_close_exit else rr_x["open"]) <= 0:
            ex_ok, ex_reason = False, "SUSP_OR_MISSING_RAW_EXIT"
            n_ex_viol += 1; n_susp_viol += 1

        st_e = st_map.get((ed, c6), bool(px["is_st"][et_i, mj]))
        st_x = st_map.get((xd, c6), bool(px["is_st"][ex_i, mj]))
        if st_e:
            ent_ok, ent_reason = False, "ST_ON_ENTRY"
            n_ent_viol += 1; n_st_viol += 1

        zt_e, dt_e, zt_x, dt_x = np.nan, np.nan, np.nan, np.nan
        exdiv_e, exdiv_x = False, False
        if rr_e is not None and rp_e is not None and rp_e["close"] > 0:
            ratio_e = rr_e["qfq_factor"] / rp_e["qfq_factor"]
            exdiv_e = abs(ratio_e - 1.0) > 1e-5
            if exdiv_e:
                n_exdiv_days += 1
            ref_pc_e = rp_e["close"] * ratio_e  # CORRECTED formula: raw_prev_close * (qf_cur / qf_prv)
            zt_e, dt_e = calc_limit_decimal_exact(ref_pc_e, c6, st_e, ed)
            if rr_e["open"] >= zt_e - 1e-6:
                ent_ok, ent_reason = False, f"OPEN_AT_LIMIT_UP({rr_e['open']:.2f}>={zt_e:.2f})"
                n_ent_viol += 1
        if rr_x is not None and rp_x is not None and rp_x["close"] > 0:
            ratio_x = rr_x["qfq_factor"] / rp_x["qfq_factor"]
            exdiv_x = abs(ratio_x - 1.0) > 1e-5
            if exdiv_x:
                n_exdiv_days += 1
            ref_pc_x = rp_x["close"] * ratio_x  # CORRECTED formula
            zt_x, dt_x = calc_limit_decimal_exact(ref_pc_x, c6, st_x, xd)
            chk_px_x = rr_x["close"] if is_close_exit else rr_x["open"]
            if (not is_close_exit) and chk_px_x <= dt_x + 1e-6:
                ex_ok, ex_reason = False, f"OPEN_AT_LIMIT_DOWN({chk_px_x:.2f}<={dt_x:.2f})"
                n_ex_viol += 1

        if not ent_ok:
            violations.append({"scheme": scheme_id, "side": "ENTRY", "date": ed, "code6": c6, "reason": ent_reason})
        if not ex_ok:
            violations.append({"scheme": scheme_id, "side": "EXIT", "date": xd, "code6": c6, "reason": ex_reason})

        nat_ao_e = rr_e["adj_open_qr"] if rr_e is not None else np.nan
        nat_ao_e_qf = rr_e["adj_open_qf"] if rr_e is not None else np.nan
        nat_ex_px = (rr_x["adj_close"] if is_close_exit else rr_x["adj_open_qr"]) if rr_x is not None else np.nan

        abs_err_e = abs(eng_ao_e - nat_ao_e) if np.isfinite(nat_ao_e) else np.nan
        rel_err_e = abs_err_e / max(nat_ao_e, 1e-12) if np.isfinite(abs_err_e) else np.nan
        abs_err_x = abs(eng_ex_px - nat_ex_px) if np.isfinite(nat_ex_px) else np.nan
        rel_err_x = abs_err_x / max(nat_ex_px, 1e-12) if np.isfinite(abs_err_x) else np.nan
        qf_qr_e = abs(nat_ao_e - nat_ao_e_qf) / max(nat_ao_e, 1e-12) if np.isfinite(nat_ao_e) else 0.0

        if np.isfinite(abs_err_e):
            max_abs_err_ent = max(max_abs_err_ent, abs_err_e)
            max_rel_err_ent = max(max_rel_err_ent, rel_err_e)
            max_qf_vs_qr_err = max(max_qf_vs_qr_err, qf_qr_e)
        if np.isfinite(abs_err_x):
            max_abs_err_ex = max(max_abs_err_ex, abs_err_x)
            max_rel_err_ex = max(max_rel_err_ex, rel_err_x)

        # Native execution price (apply native 5m override on swap-in days if provided)
        nat_ent_used = swap_override_map[(ed, c6)] if (is_swap_in and swap_override_map and (ed, c6) in swap_override_map) else nat_ao_e
        eng_ret80 = float(r.ret)
        prod_eng_80 *= (1.0 + eng_ret80)

        nat_rets: dict[int, float] = {}
        for bps in FRICTIONS:
            cb, cs = calc_fee_indep(bps)
            nr = (nat_ex_px * (1.0 - cs)) / (nat_ent_used * (1.0 + cb)) - 1.0
            nat_rets[int(bps)] = nr
            prod_nat_by_bps[int(bps)] *= (1.0 + nr)
        ret80_diff_bps = abs(nat_rets[80] - eng_ret80) * 10000.0
        max_ret80_diff_bps = max(max_ret80_diff_bps, ret80_diff_bps)

        audit_rows.append({
            "Scheme": scheme_id, "TradeIdx": idx_t + 1, "Src": str(getattr(r, "src", "MAIN")),
            "Branch": str(getattr(r, "branch", "")), "Code6": c6, "Name": name_map.get(c6, ""),
            "EntryDate": ed, "ExitDate": xd, "HoldDays": int(ex_i - et_i),
            "WasYieldExit": was_yield, "IsSwapIn": is_swap_in, "IsCloseExit": is_close_exit,
            "RawOpen_Ent": round(rr_e["open"], 4) if rr_e else np.nan,
            "QFQ_Ent": round(rr_e["qfq_factor"], 6) if rr_e else np.nan,
            "ZtPx_Dec_Ent": zt_e, "DtPx_Dec_Ent": dt_e,
            "EngAdjOpen_Ent": round(eng_ao_e, 6), "NatAdjOpen_Ent": round(nat_ao_e, 6),
            "AbsErr_Ent": abs_err_e, "RelErr_Ent": rel_err_e,
            "NatEntryUsed": round(nat_ent_used, 6),
            "RawPx_Exit": round(rr_x["close"] if is_close_exit else rr_x["open"], 4) if rr_x else np.nan,
            "QFQ_Exit": round(rr_x["qfq_factor"], 6) if rr_x else np.nan,
            "DtPx_Dec_Exit": dt_x,
            "EngAdjPx_Exit": round(eng_ex_px, 6), "NatAdjPx_Exit": round(nat_ex_px, 6),
            "AbsErr_Exit": abs_err_x, "RelErr_Exit": rel_err_x,
            "ExDiv_Ent": exdiv_e, "ExDiv_Exit": exdiv_x,
            "EntAmt_Yi": round(rr_e["amount"] / 1e8, 3) if rr_e else np.nan,
            "ExAmt_Yi": round(rr_x["amount"] / 1e8, 3) if rr_x else np.nan,
            "EngRet80_Pct": round(eng_ret80 * 100.0, 4),
            "NatRet80_Pct": round(nat_rets[80] * 100.0, 4),
            "Ret80_Diff_Bps": round(ret80_diff_bps, 4),
            "NatRet120_Pct": round(nat_rets[120] * 100.0, 4),
            "NatRet150_Pct": round(nat_rets[150] * 100.0, 4),
            "NatRet200_Pct": round(nat_rets[200] * 100.0, 4),
            "EntCheck": ent_reason, "ExitCheck": ex_reason,
        })

    summary = {
        "scheme": scheme_id, "n_trades": len(trades_df),
        "n_entry_viol": n_ent_viol, "n_exit_viol": n_ex_viol,
        "n_st_viol": n_st_viol, "n_susp_viol": n_susp_viol,
        "n_exdiv_days": n_exdiv_days,
        "max_abs_err_ent": max_abs_err_ent, "max_rel_err_ent": max_rel_err_ent,
        "max_abs_err_ex": max_abs_err_ex, "max_rel_err_ex": max_rel_err_ex,
        "max_qf_vs_qr_rel_err": max_qf_vs_qr_err,
        "max_ret80_diff_bps": round(max_ret80_diff_bps, 4),
        "eng_prod_80": round(prod_eng_80, 4),
        "nat_prod_80": round(prod_nat_by_bps[80], 4),
        "nat_prod_120": round(prod_nat_by_bps[120], 4),
        "nat_prod_150": round(prod_nat_by_bps[150], 4),
        "nat_prod_200": round(prod_nat_by_bps[200], 4),
        "violations": violations,
    }
    return audit_rows, summary


def build_5m_microscope_table(
    focus_items: list[dict[str, Any]],
    bars_5m: dict[tuple[str, str], dict[str, Any]],
    raw_daily: dict[tuple[str, str], dict[str, float]],
    st_map: dict[tuple[str, str], bool],
    px: dict[str, Any],
) -> list[dict[str, Any]]:
    """Microscope 5m OHLC + amount + Decimal limit check for all 7 FILL entries, 4 yield exits & 4 swap-ins."""
    dates = px["dates"]
    d2i = px["d2i"]
    c2m = px["c2m"]
    rows: list[dict[str, Any]] = []
    for it in focus_items:
        dk, c6, role = str(it["date"]), str(it["code6"]).zfill(6), str(it["role"])
        rr = raw_daily.get((dk, c6))
        ti = int(d2i[dk])
        mj = int(c2m[c6])
        prev_dk = str(dates[ti - 1]) if ti > 0 else ""
        rp = raw_daily.get((prev_dk, c6))
        st_f = st_map.get((dk, c6), bool(px["is_st"][ti, mj]))
        zt_px, dt_px, ref_pc = np.nan, np.nan, np.nan
        if rr is not None and rp is not None and rp["close"] > 0:
            ref_pc = rp["close"] * (rr["qfq_factor"] / rp["qfq_factor"])
            zt_px, dt_px = calc_limit_decimal_exact(ref_pc, c6, st_f, dk)

        rec5 = bars_5m.get((dk, c6))
        b935 = rec5["bars"].get(935) if rec5 else None
        b940 = rec5["bars"].get(940) if rec5 else None
        b945 = rec5["bars"].get(945) if rec5 else None

        raw_op = rr["open"] if rr else np.nan
        raw_hi = rr["high"] if rr else np.nan
        raw_lo = rr["low"] if rr else np.nan
        raw_cl = rr["close"] if rr else np.nan
        day_amt_yi = rr["amount"] / 1e8 if rr else np.nan
        open_gap_pct = (raw_op / ref_pc - 1.0) * 100.0 if (np.isfinite(raw_op) and np.isfinite(ref_pc) and ref_pc > 0) else np.nan
        dist_zt_open_pct = (zt_px / raw_op - 1.0) * 100.0 if (np.isfinite(zt_px) and np.isfinite(raw_op) and raw_op > 0) else np.nan
        dist_dt_open_pct = (raw_op / dt_px - 1.0) * 100.0 if (np.isfinite(dt_px) and np.isfinite(raw_op) and dt_px > 0) else np.nan

        def _slip_bps(px_val: float | None) -> float | None:
            if px_val is None or not (np.isfinite(px_val) and np.isfinite(raw_op) and raw_op > 0):
                return None
            return round((px_val / raw_op - 1.0) * 10000.0, 2)

        hit_zt_935 = bool(b935 and np.isfinite(zt_px) and b935["high"] >= zt_px - 1e-6)
        lock_zt_935 = bool(b935 and np.isfinite(zt_px) and b935["close"] >= zt_px - 1e-6)
        hit_zt_940 = bool(b940 and np.isfinite(zt_px) and b940["high"] >= zt_px - 1e-6)
        lock_zt_940 = bool(b940 and np.isfinite(zt_px) and b940["close"] >= zt_px - 1e-6)
        hit_dt_935 = bool(b935 and np.isfinite(dt_px) and b935["low"] <= dt_px + 1e-6)
        m5_open_err = abs(b935["open"] - raw_op) if (b935 and np.isfinite(raw_op)) else np.nan

        rows.append({
            "Role": role, "Date": dk, "Code6": c6, "Name": it.get("name", ""),
            "Note": it.get("note", ""), "Has5m": rec5 is not None,
            "Src5m": rec5["src_5m"] if rec5 else "MISSING_IN_UNION",
            "RefPrevClose": round(ref_pc, 4) if np.isfinite(ref_pc) else np.nan,
            "ZtPx_Dec": zt_px, "DtPx_Dec": dt_px,
            "Day_Open": raw_op, "Day_High": raw_hi, "Day_Low": raw_lo, "Day_Close": raw_cl,
            "Day_Amt_Yi": round(day_amt_yi, 3) if np.isfinite(day_amt_yi) else np.nan,
            "OpenGap_Pct": round(open_gap_pct, 2) if np.isfinite(open_gap_pct) else np.nan,
            "Dist_To_ZT_Open_Pct": round(dist_zt_open_pct, 2) if np.isfinite(dist_zt_open_pct) else np.nan,
            "Dist_To_DT_Open_Pct": round(dist_dt_open_pct, 2) if np.isfinite(dist_dt_open_pct) else np.nan,
            "M5_Open0_Err": round(m5_open_err, 6) if np.isfinite(m5_open_err) else np.nan,
            "B935_OHLC": f"{b935['open']:.2f}/{b935['high']:.2f}/{b935['low']:.2f}/{b935['close']:.2f}" if b935 else "",
            "B935_VWAP": round(b935["vwap"], 4) if b935 else np.nan,
            "B935_Amt_Wan": round(b935["amount"] / 1e4, 1) if b935 else np.nan,
            "Slip_0930VWAP_Bps": _slip_bps(b935["vwap"] if b935 else None),
            "B940_OHLC": f"{b940['open']:.2f}/{b940['high']:.2f}/{b940['low']:.2f}/{b940['close']:.2f}" if b940 else "",
            "B940_VWAP": round(b940["vwap"], 4) if b940 else np.nan,
            "B940_Amt_Wan": round(b940["amount"] / 1e4, 1) if b940 else np.nan,
            "Slip_0935Open_Bps": _slip_bps(b940["open"] if b940 else None),
            "Slip_0935VWAP_Bps": _slip_bps(b940["vwap"] if b940 else None),
            "Slip_0935High_Bps": _slip_bps(b940["high"] if b940 else None),
            "B945_OHLC": f"{b945['open']:.2f}/{b945['high']:.2f}/{b945['low']:.2f}/{b945['close']:.2f}" if b945 else "",
            "B945_Amt_Wan": round(b945["amount"] / 1e4, 1) if b945 else np.nan,
            "Slip_0940Open_Bps": _slip_bps(b945["open"] if b945 else None),
            "HitZT_0935": hit_zt_935, "LockZT_0935": lock_zt_935,
            "HitZT_0940": hit_zt_940, "LockZT_0940": lock_zt_940,
            "HitDT_0935": hit_dt_935,
            "Part_1000W_B935_Pct": round(1000.0 / (b935["amount"] / 1e4) * 100.0, 2) if (b935 and b935["amount"] > 0) else np.nan,
            "Part_1000W_B940_Pct": round(1000.0 / (b940["amount"] / 1e4) * 100.0, 2) if (b940 and b940["amount"] > 0) else np.nan,
        })
    return rows


def compute_independent_slice_metrics(
    dates: np.ndarray, daily_ret: np.ndarray, c300_native: np.ndarray,
    trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    """Independent 4-hard-numbers & strict direct ExTop1/3/5 (no substitute unlock) with native CSI300."""
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & ~((dates >= CUT924_LO) & (dates <= CUT924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {
            "mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "ex300_pct": 0.0,
            "c300_mult": 1.0, "n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0,
            "dEx1": 1.0, "dEx3": 1.0, "dEx5": 1.0, "top5_trades": [],
        }
    dr = np.asarray(daily_ret[idx], dtype=np.float64)
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)
    i0_c = max(0, int(idx[0]) - 1)
    c3_mult = float(c300_native[idx[-1]] / max(c300_native[i0_c], 1e-9))
    ex300 = ((mult - 1.0) - (c3_mult - 1.0)) * 100.0

    sub = pd.DataFrame()
    if trades_df is not None and not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi)
        if excl_924:
            mt = mt & ~((ed >= CUT924_LO) & (ed <= CUT924_HI))
        sub = trades_df[mt].copy()
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_p = float(np.mean(rets) * 100.0)
        med_p = float(np.median(rets) * 100.0)
        # Strict direct ExTopK: strip top k trades without unlocking any substitutes
        sf = np.sort(1.0 + rets)
        dex1 = float(np.prod(sf[:-1])) if n > 1 else 1.0
        dex3 = float(np.prod(sf[:-3])) if n > 3 else 1.0
        dex5 = float(np.prod(sf[:-5])) if n > 5 else 1.0
        top5 = [
            {"date": str(r.entry_date), "code6": str(r.code6), "src": str(getattr(r, "src", "MAIN")), "ret_pct": round(float(r.ret) * 100.0, 2)}
            for r in sub.sort_values("ret", ascending=False).head(5).itertuples(index=False)
        ]
    else:
        wr, mean_p, med_p, dex1, dex3, dex5, top5 = 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, []
    return {
        "mult": round(mult, 2), "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2),
        "c300_mult": round(c3_mult, 4), "ex300_pct": round(ex300, 1),
        "n": n, "wr_pct": round(wr, 1), "mean_pct": round(mean_p, 2), "med_pct": round(med_p, 2),
        "dEx1": round(dex1, 2), "dEx3": round(dex3, 2), "dEx5": round(dex5, 2),
        "top5_trades": top5,
    }


def run_mc200_suite(
    eng: Any, px: dict[str, Any], c300_native: np.ndarray,
    scheme_cfgs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Independent MC200: (1) 200 Staggered Start Offsets (FULL 80/120 & OOS26 80), (2) 200 Trade Bootstrap, (3) 200 Random 10% Drop."""
    dates = px["dates"]
    i0_f = int(np.searchsorted(dates, FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, OOS26_LO, side="left"))

    offs_full = np.linspace(0, min(299, i1_f - i0_f - 30), 200, dtype=int)
    n_oos_span = max(1, i1_f - i0_o - 10)
    rng = np.random.default_rng(20261214)
    offs_oos = rng.integers(0, n_oos_span, size=200)

    # Pre-generate 200 random 10% drop-date masks (shared across all schemes for paired comparison!)
    all_tis = np.arange(i0_f, i1_f + 1, dtype=np.int32)
    drop10_sets = [set(rng.choice(all_tis, size=int(len(all_tis) * 0.10), replace=False).tolist()) for _ in range(200)]

    out: dict[str, Any] = {}
    ref_full80: np.ndarray | None = None
    ref_full120: np.ndarray | None = None
    ref_oos80: np.ndarray | None = None
    ref_drop10: np.ndarray | None = None
    ref_boot80: np.ndarray | None = None

    for cfg in scheme_cfgs:
        sid = cfg["id"]
        mp, fp = cfg["pool_ex924"], cfg.get("filler_ex924")
        ym, esig, ovr = cfg.get("yield_mode", "none"), cfg.get("eod_sig"), cfg.get("ovr")

        # 1) MC200 Staggered Start Offsets: FULL 80, FULL 120, OOS26 80
        m_f80, m_f120, m_o80 = [], [], []
        for off in offs_full:
            ts = int(i0_f + off)
            dr80, t80, _ = eng.sim_1slot(mp, px, ts, i1_f, 80.0, fp, ym, esig, 0.0, ovr, None, None, True)
            dr120, t120, _ = eng.sim_1slot(mp, px, ts, i1_f, 120.0, fp, ym, esig, 0.0, ovr, None, None, True)
            m_f80.append(compute_independent_slice_metrics(dates[ts : i1_f + 1], dr80, c300_native[ts : i1_f + 1], t80, str(dates[ts]), str(dates[i1_f]), True)["mult"])
            m_f120.append(compute_independent_slice_metrics(dates[ts : i1_f + 1], dr120, c300_native[ts : i1_f + 1], t120, str(dates[ts]), str(dates[i1_f]), True)["mult"])
        for off in offs_oos:
            ts = int(i0_o + off)
            dro, to, _ = eng.sim_1slot(mp, px, ts, i1_f, 80.0, fp, ym, esig, 0.0, ovr, None, None, True)
            m_o80.append(compute_independent_slice_metrics(dates[ts : i1_f + 1], dro, c300_native[ts : i1_f + 1], to, str(dates[ts]), str(dates[i1_f]), True)["mult"])

        a_f80, a_f120, a_o80 = np.asarray(m_f80), np.asarray(m_f120), np.asarray(m_o80)

        # 2) MC200 Trade-Level Bootstrap (realized FULL 80bps trades, with replacement)
        _, t_base80, _ = eng.sim_1slot(mp, px, i0_f, i1_f, 80.0, fp, ym, esig, 0.0, ovr, None, None, True)
        rets80 = t_base80["ret"].to_numpy(np.float64) if not t_base80.empty else np.array([0.0])
        rng_b = np.random.default_rng(20261214)
        boot_m = np.array([float(np.prod(1.0 + rng_b.choice(rets80, size=len(rets80), replace=True))) for _ in range(200)])

        # 3) MC200 Random 10% Signal-Day Execution Miss Stress Test
        d10_m = []
        for ds_drop in drop10_sets:
            mp_d = mp[~mp["ent_ti"].isin(ds_drop)] if not mp.empty else mp
            fp_d = fp[~fp["ent_ti"].isin(ds_drop)] if (fp is not None and not fp.empty) else fp
            dr_d, t_d, _ = eng.sim_1slot(mp_d, px, i0_f, i1_f, 80.0, fp_d, ym, esig, 0.0, ovr, None, None, True)
            d10_m.append(compute_independent_slice_metrics(dates[i0_f : i1_f + 1], dr_d, c300_native[i0_f : i1_f + 1], t_d, FULL_LO, FULL_HI, True)["mult"])
        a_d10 = np.asarray(d10_m)

        if sid == "M0_L53_BASE":
            ref_full80, ref_full120, ref_oos80, ref_drop10, ref_boot80 = a_f80, a_f120, a_o80, a_d10, boot_m

        def _stat(arr: np.ndarray, ref_a: np.ndarray | None) -> dict[str, float]:
            return {
                "med": round(float(np.median(arr)), 2),
                "p10": round(float(np.percentile(arr, 10)), 2),
                "p25": round(float(np.percentile(arr, 25)), 2),
                "p90": round(float(np.percentile(arr, 90)), 2),
                "min": round(float(np.min(arr)), 2),
                "beat_m0_pct": round(float(np.mean(arr > ref_a) * 100.0), 1) if ref_a is not None else 50.0,
                "ge_m0_pct": round(float(np.mean(arr >= ref_a - 1e-9) * 100.0), 1) if ref_a is not None else 100.0,
            }

        out[sid] = {
            "start200_FULL80": _stat(a_f80, ref_full80),
            "start200_FULL120": _stat(a_f120, ref_full120),
            "start200_OOS26_80": _stat(a_o80, ref_oos80),
            "boot200_FULL80": _stat(boot_m, ref_boot80),
            "drop10_200_FULL80": _stat(a_d10, ref_drop10),
        }
        print(
            f"  [MC200 {sid:22s}] StFULL80={out[sid]['start200_FULL80']['med']:.1f}x(P10={out[sid]['start200_FULL80']['p10']:.1f},beat={out[sid]['start200_FULL80']['beat_m0_pct']}%) "
            f"| Drop10={out[sid]['drop10_200_FULL80']['med']:.1f}x(P10={out[sid]['drop10_200_FULL80']['p10']:.1f},beat={out[sid]['drop10_200_FULL80']['beat_m0_pct']}%) "
            f"| BootP10={out[sid]['boot200_FULL80']['p10']:.1f}x",
            flush=True,
        )
    return out


def verify_independent_physical_trunc24(
    eng: Any, w0m: Any, syn04: Any, w4a: Any, w2b: Any,
    df_full: pd.DataFrame, px: dict[str, Any], bun53_full: dict[str, Any],
    mkt_map: dict[str, float], df_pit_full: pd.DataFrame, mkt_ctx_full: dict[str, Any],
    sc_b3_full: np.ndarray, t2_full: pd.DataFrame,
) -> dict[str, Any]:
    """Independent physical 2024-12-31 truncation: physically discard all rows > 2024-12-31 before recomputing."""
    # 1) L5.3 bundle physical truncation (read raw master parquet <= 2024-12-31)
    df_m_raw = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_m_24 = df_m_raw[df_m_raw["date"].astype(str).str[:10] <= IS_HI].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_m_raw
    px_24 = eng.ref._get_px(IS_HI)
    bun24 = w0m.compute_l53_bundle(df_m_24, px_24, IS_HI)
    m24 = df_full["date"].astype(str).str[:10].to_numpy() <= IS_HI
    _md = lambda a, b: float(np.max(np.abs(np.where(a > -1e8, a, 0.0) - np.where(b > -1e8, b, 0.0))))
    d_l52 = _md(bun53_full["sc52"][m24], bun24["sc52"])
    d_l53 = _md(bun53_full["sc53"][m24], bun24["sc53"])
    d_l53h = _md(bun53_full["sc53_pol_hyb"][m24], bun24["sc53_pol_hyb"])
    d_elo = float(np.max(np.abs(bun53_full["ta_d"]["miss_s"][m24] - bun24["ta_d"]["miss_s"])))

    # 2) L6_POL_PURE physical truncation
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(FULL_HI, df_pit_full, px, mkt_ctx_full)
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(IS_HI)
    pf24 = pol_full[pol_full["sig_date"].astype(str) <= IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    pt24 = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    d_pol = float(np.max(np.abs(pf24["score"].to_numpy(np.float64) - pt24["score"].to_numpy(np.float64)))) if len(pf24) == len(pt24) else 999.0

    # 3) NONPOL_DD6R5 physical truncation
    m_dd_full = df_full[m24].groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean"))
    m_dd_tr = df_m_24.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean"))
    d_dd6r5 = float(max(
        np.max(np.abs(m_dd_full["ew_dd20"].to_numpy() - m_dd_tr["ew_dd20"].to_numpy())),
        np.max(np.abs(m_dd_full["ew_r5"].to_numpy() - m_dd_tr["ew_r5"].to_numpy())),
    ))

    # 4) BUNDLE_3_LASA_PF7B physical truncation
    ctx_24 = {
        "df": df_m_24, "px": px_24, "bun53": bun24, "avm20_mat": None,
        "mkt_map": {k: v for k, v in mkt_map.items() if k <= IS_HI},
        "m3": w4a.s4a.build_m3_resid_pit(px_24, IS_HI),
        "sw2_t2": w4a.w2a._load_sw2_t2(px_24, IS_HI),
    }
    pctx_24 = w4a.w2a.precompute_68_context(ctx_24)
    sc_b3_24, *_ = w4a.compute_multi_loo_arrays(pctx_24, {"F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0"})
    d_b3 = _md(sc_b3_full[m24], sc_b3_24)

    # 5) T2_V2 physical truncation (must run build_t2_v2_spec with IS_HI cutoff)
    orig_end = w2b.FULL_END
    w2b.FULL_END = IS_HI
    try:
        mkt_24 = {k: v for k, v in mkt_map.items() if k <= IS_HI}
        t2_tr = w2b.build_t2_v2_spec(df_m_24, mkt_24)
    finally:
        w2b.FULL_END = orig_end
    t2_f24 = t2_full[t2_full["sig_date"].astype(str) <= IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t2_t24 = t2_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    d_t2 = float(np.max(np.abs(t2_f24["score"].to_numpy(np.float64) - t2_t24["score"].to_numpy(np.float64)))) if len(t2_f24) == len(t2_t24) else 999.0

    del df_m_24, bun24, pctx_24, px_24
    gc.collect()
    res = {
        "d_l52": d_l52, "d_l53": d_l53, "d_l53h": d_l53h, "d_elo": d_elo,
        "d_l6_pol_pure": d_pol, "d_nonpol_dd6r5": d_dd6r5,
        "d_bundle3_lasa_pf7b": d_b3, "d_t2_v2": d_t2,
        "all_strict_zero": bool(max(d_l52, d_l53, d_l53h, d_elo, d_pol, d_dd6r5, d_b3, d_t2) == 0.0),
    }
    return res


def check_eod_causality_audit(
    eng: Any, df: pd.DataFrame, px: dict[str, Any], bun53: dict[str, Any],
    l53_pool: pd.DataFrame, pol_pool: pd.DataFrame, ovr_0935: dict[tuple[int, str], float],
) -> dict[str, Any]:
    """Forensic audit: does eod_l53 (from sc53h >= 95, which used T+1 orig_top1 in non_bumping) differ from strict pre-09:25 EOD?"""
    b52 = bun53["b52"]
    ds_all = df["date"].astype(str).str[:10].to_numpy()
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    sc53h = bun53["sc53_pol_hyb"]
    sc52 = bun53["sc52"]
    veto_tg = bun53["veto_d"]
    is_pol = b52["br"] == "POL"

    # Wave 4 definition (uses sc53h which applied non_bumping via T+1 orig_top1)
    m_w4 = np.isfinite(sc53h) & (sc53h >= 95.0) & (~veto_arr) & (ds_all <= FULL_HI)
    eod_w4 = set(df.loc[m_w4, "sig_ti"].to_numpy(np.int32).tolist())

    # Strict pure-EOD definition (ZERO T+1 knowledge: any row with sc52 >= 95 and NOT vetoed at EOD by Track Guard)
    m_strict_eod_all = np.isfinite(sc52) & (sc52 >= 95.0) & (~veto_arr) & (ds_all <= FULL_HI)
    m_strict_eod_tg = m_strict_eod_all & (is_pol | (~veto_tg))
    eod_strict_all = set(df.loc[m_strict_eod_all, "sig_ti"].to_numpy(np.int32).tolist())
    eod_strict_tg = set(df.loc[m_strict_eod_tg, "sig_ti"].to_numpy(np.int32).tolist())

    dates = px["dates"]
    i0_f = int(np.searchsorted(dates, FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, FULL_HI, side="right")) - 1

    res: dict[str, Any] = {
        "n_eod_w4": len(eod_w4),
        "n_eod_strict_l52": len(eod_strict_all),
        "n_eod_strict_tg_causal": len(eod_strict_tg),
        "diff_strict_all_minus_w4": sorted([str(dates[t]) for t in (eod_strict_all - eod_w4) if t < len(dates)]),
        "diff_strict_tg_minus_w4": sorted([str(dates[t]) for t in (eod_strict_tg - eod_w4) if t < len(dates)]),
        "diff_w4_minus_strict_tg": sorted([str(dates[t]) for t in (eod_w4 - eod_strict_tg) if t < len(dates)]),
        "sim_compare": {},
    }
    for tag, es in [("W4_sc53h_eod", eod_w4), ("STRICT_PURE_EOD_L52", eod_strict_all), ("STRICT_PURE_EOD_TG", eod_strict_tg)]:
        dr, tdf, st = eng.sim_1slot(l53_pool, px, i0_f, i1_f, 80.0, pol_pool, "causal_eod_0930_override", es, 0.0, ovr_0935, None, None, True)
        nav = float(np.prod(1.0 + dr[~((dates[i0_f : i1_f + 1] >= CUT924_LO) & (dates[i0_f : i1_f + 1] <= CUT924_HI))]))
        res["sim_compare"][tag] = {
            "FULL_1S80_mult": round(nav, 2), "n_trades": len(tdf),
            "n_fill": st["n_fill"], "n_yield_trig": st["n_yield_triggered"],
            "n_yield_exec": st["n_yield_executed"], "n_false_alarm": st["n_yield_false_alarm"],
            "n_main_missed": st["n_main_missed"],
        }
    return res


def main() -> None:
    t0 = time.time()
    print("[W5A] Starting independent Red Team A physical forensic audit...", flush=True)
    # In-memory read-only fallback ONLY if stock_theme_pit_20261202.npz was purged from _cache (zero disk/prod edits)
    _orig_np_load = np.load
    _npz_fallback_used = [False]
    def _safe_np_load(file: Any, *args: Any, **kwargs: Any) -> Any:
        p = Path(str(file))
        if p.name == "stock_theme_pit_20261202.npz" and not p.exists():
            _npz_fallback_used[0] = True
            p = p.parent / "stock_theme_pit_20241231.npz"
            return _orig_np_load(p, *args, **kwargs)
        return _orig_np_load(file, *args, **kwargs)
    np.load = _safe_np_load  # type: ignore[assignment]

    eng = _load_mod("eng_w5a", RD068_DIR / "w3_unified_engine.py")
    w0m = _load_mod("w0m_w5a", RD068_DIR / "w0_mother_panel_audit.py")
    w4a = _load_mod("w4a_w5a", RD068_DIR / "w4a_factor_joint.py")
    w2b = _load_mod("w2b_w5a", RD068_DIR / "w2b_era_clash.py")
    inst02 = _load_mod("inst02_w5a", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w5a", RD067_DIR / "04_l60_synthesizer.py")

    ctx = eng.load_unified_mother_and_px(FULL_HI, verify_trunc24=False, build_avm20=False)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]
    dates = px["dates"]
    i0_f = int(np.searchsorted(dates, FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, FULL_HI, side="right")) - 1

    # Native CSI300 cross-check
    c300_native = load_native_csi300(dates)
    c300_diff = float(np.max(np.abs(c300_native - px["c300_c"])))
    print(f"[W5A] Native sh000300 vs px['c300_c'] max_abs_diff = {c300_diff:.6f}", flush=True)

    # Reconstruct all 7 finalist candidate pools
    name_map = dict(zip(df["code6"].astype(str).str.zfill(6), df["name"].astype(str)))
    l53_cands = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], FULL_HI)
    l53_ex = eng.prep_cands_pool(l53_cands, px, FULL_HI, excl_924=True)
    l53_in = eng.prep_cands_pool(l53_cands, px, FULL_HI, excl_924=False)

    ds_all = df["date"].astype(str).str[:10].to_numpy()
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod = np.isfinite(sc53h) & (sc53h >= 95.0) & (~veto_arr) & (ds_all <= FULL_HI)
    eod_l53 = set(df.loc[m_eod, "sig_ti"].to_numpy(np.int32).tolist())

    m_dd = df.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean")).reset_index()
    dd_ok_dates = set(m_dd.loc[(m_dd["ew_dd20"] > -0.06) | (m_dd["ew_r5"] >= 0.0), "date"].astype(str).str[:10])
    m2_ex = l53_ex[(l53_ex["branch"] == "POL") | (l53_ex["sig_date"].isin(dd_ok_dates))].copy()
    m2_in = l53_in[(l53_in["branch"] == "POL") | (l53_in["sig_date"].isin(dd_ok_dates))].copy()
    m_eod_m2 = m_eod & ((b52["br"] == "POL") | np.isin(ds_all, list(dd_ok_dates)))
    eod_m2 = set(df.loc[m_eod_m2, "sig_ti"].to_numpy(np.int32).tolist())

    df_pit, _, mkt_ctx = inst02.load_all_pit_data(FULL_HI)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(FULL_HI, df_pit, px, mkt_ctx)
    name_map.update(dict(zip(pol_full["code6"].astype(str).str.zfill(6), pol_full["name"].astype(str))))

    def _make_pol_pools(hb: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        pc = pd.DataFrame({
            "sig_date": pol_full["sig_date"].astype(str).to_numpy(),
            "code6": pol_full["code6"].astype(str).str.zfill(6).to_numpy(),
            "name": pol_full["name"].astype(str).to_numpy(),
            "score": pol_full["score"].to_numpy(np.float64) + 100.0,
            "tie": pol_full["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
            "hold_d": np.int16(hb), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
            "mkt_yi": pd.Series(pol_full["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
        })
        return eng.prep_cands_pool(pc, px, FULL_HI, excl_924=True), eng.prep_cands_pool(pc, px, FULL_HI, excl_924=False)

    pol15_ex, pol15_in = _make_pol_pools(15)
    pol12_ex, pol12_in = _make_pol_pools(12)

    ctx["m3"] = w4a.s4a.build_m3_resid_pit(px, FULL_HI)
    ctx["sw2_t2"] = w4a.w2a._load_sw2_t2(px, FULL_HI)
    pctx = w4a.w2a.precompute_68_context(ctx)
    sc_b3, br_b3, hd_b3, tr_b3, tie_b3 = w4a.compute_multi_loo_arrays(pctx, {"F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0"})
    b3_cands = eng.build_l53_cands_df(df, mkt_map, sc_b3, br_b3, hd_b3, tr_b3, tie_b3, b52["veto"], FULL_HI)
    b3_ex = eng.prep_cands_pool(b3_cands, px, FULL_HI, excl_924=True)
    b3_in = eng.prep_cands_pool(b3_cands, px, FULL_HI, excl_924=False)
    eod_b3 = w4a.build_eod_sig_tis(df, sc_b3, b52["veto"])

    t2_raw = w2b.build_t2_v2_spec(df, mkt_map)
    t2_ex = eng.prep_cands_pool(t2_raw, px, FULL_HI, excl_924=True)
    t2_in = eng.prep_cands_pool(t2_raw, px, FULL_HI, excl_924=False)

    # Independent physical 2024-12-31 truncation check across ALL 5 model families
    print("[W5A] Running independent physical 2024-12-31 truncation check...", flush=True)
    trunc24 = verify_independent_physical_trunc24(
        eng, w0m, syn04, w4a, w2b, df, px, bun53, mkt_map, df_pit, mkt_ctx, sc_b3, t2_raw,
    )
    print(f"  [TRUNC24] {trunc24}", flush=True)

    # Collect ALL codes across all candidate pools to load native a_daily + a_delisted + is_st once
    all_codes = set()
    for p in (l53_in, pol15_in, b3_in, t2_in):
        all_codes.update(p["code6"].astype(str).str.zfill(6).unique().tolist())
    print(f"[W5A] Loading native a_daily + a_delisted_daily & is_st for {len(all_codes)} codes...", flush=True)
    raw_daily = load_native_daily_for_codes(all_codes)
    st_map = load_native_st_for_codes(all_codes)

    # Build native 5m overrides directly from native 5m parquet union (NO reliance on w4d build_5m_overrides!)
    cand_pairs = set()
    for p in (l53_in, pol15_in, b3_in):
        for r in p.itertuples(index=False):
            cand_pairs.add((str(r.ent_date), str(r.code6).zfill(6)))
    # Also add known yield exit dates for 5m microscope!
    extra_yield_exits = [
        ("2022-02-09", "300443"), ("2022-10-17", "688390"),
        ("2026-04-02", "600711"), ("2026-06-16", "301358"),
    ]
    for dk, c6 in extra_yield_exits:
        cand_pairs.add((dk, c6))
    print(f"[W5A] Loading native 5m union for {len(cand_pairs)} (date, code6) pairs...", flush=True)
    bars_5m = load_native_5m_microscope(cand_pairs)

    def _build_clock_override(clock: str, extra_slip_bps: float = 0.0) -> tuple[dict[tuple[int, str], float], dict[tuple[str, str], float]]:
        ovr_ti: dict[tuple[int, str], float] = {}
        ovr_ds: dict[tuple[str, str], float] = {}
        mult_s = 1.0 + extra_slip_bps / 10000.0
        for p in (l53_in, b3_in):
            for r in p.itertuples(index=False):
                et, dk, c6 = int(r.ent_ti), str(r.ent_date), str(r.code6).zfill(6)
                if (et, c6) in ovr_ti:
                    continue
                rr = raw_daily.get((dk, c6))
                if rr is None:
                    continue
                nat_ao = rr["adj_open_qr"]
                raw_op = rr["open"]
                rec5 = bars_5m.get((dk, c6))
                if clock == "0925_THEO" or rec5 is None:
                    px_u = nat_ao * (1.0 if clock == "0925_THEO" else 1.003) * mult_s
                else:
                    b935, b940, b945 = rec5["bars"].get(935), rec5["bars"].get(940), rec5["bars"].get(945)
                    raw_px = raw_op
                    if clock == "0930_5M_VWAP" and b935:
                        raw_px = b935["vwap"]
                    elif clock == "0935_5M_OPEN" and b940:
                        raw_px = b940["open"]
                    elif clock == "0935_5M_VWAP" and b940:
                        raw_px = b940["vwap"]
                    elif clock == "0940_5M_OPEN" and b945:
                        raw_px = b945["open"]
                    elif clock == "0935_5M_HIGH_WORST" and b940:
                        raw_px = b940["high"]
                    px_u = nat_ao * (raw_px / raw_op) * mult_s
                ovr_ti[(et, c6)] = float(px_u)
                ovr_ds[(dk, c6)] = float(px_u)
        return ovr_ti, ovr_ds

    ovr_0935_ti, ovr_0935_ds = _build_clock_override("0935_5M_OPEN", 0.0)

    # Check EOD yield trigger causality (W4 sc53h vs pure pre-09:25 EOD)
    print("[W5A] Running EOD yield trigger causality audit...", flush=True)
    eod_causality = check_eod_causality_audit(eng, df, px, bun53, l53_ex, pol15_ex, ovr_0935_ti)
    print(f"  [EOD CAUSALITY] {eod_causality['sim_compare']}", flush=True)

    # Define the 7 required finalist schemes (+ BUNDLE_3 on L5.3 standalone as well)
    scheme_cfgs = [
        {"id": "M0_L53_BASE", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": None, "filler_in924": None, "yield_mode": "none", "eod_sig": None, "ovr": None, "ovr_ds": None},
        {"id": "M1_15D_0935", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": pol15_ex, "filler_in924": pol15_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_l53, "ovr": ovr_0935_ti, "ovr_ds": ovr_0935_ds},
        {"id": "M1_12D_0935", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": pol12_ex, "filler_in924": pol12_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_l53, "ovr": ovr_0935_ti, "ovr_ds": ovr_0935_ds},
        {"id": "M2_NONPOL_DD6R5", "pool_ex924": m2_ex, "pool_in924": m2_in, "filler_ex924": None, "filler_in924": None, "yield_mode": "none", "eod_sig": None, "ovr": None, "ovr_ds": None},
        {"id": "M3_15D_0935", "pool_ex924": m2_ex, "pool_in924": m2_in, "filler_ex924": pol15_ex, "filler_in924": pol15_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_m2, "ovr": ovr_0935_ti, "ovr_ds": ovr_0935_ds},
        {"id": "BUNDLE_3_LASA_PF7B_L53", "pool_ex924": b3_ex, "pool_in924": b3_in, "filler_ex924": None, "filler_in924": None, "yield_mode": "none", "eod_sig": None, "ovr": None, "ovr_ds": None},
        {"id": "BUNDLE_3_LASA_PF7B_M1", "pool_ex924": b3_ex, "pool_in924": b3_in, "filler_ex924": pol15_ex, "filler_in924": pol15_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_b3, "ovr": ovr_0935_ti, "ovr_ds": ovr_0935_ds},
        {"id": "T2_V2", "pool_ex924": t2_ex, "pool_in924": t2_in, "filler_ex924": None, "filler_in924": None, "yield_mode": "none", "eod_sig": None, "ovr": None, "ovr_ds": None},
    ]

    # PILLAR 1 + PILLAR 3A: Independent native re-pricing, Decimal limits, 4 frictions, ex924 vs incl924, CSI300 excess, direct ExTop1/3/5
    print("[W5A] Running Pillar 1 (native a_daily+a_delisted + Decimal ROUND_HALF_UP) & Pillar 3A (metrics matrix)...", flush=True)
    all_audit_rows: list[dict[str, Any]] = []
    pillar1_summary: dict[str, Any] = {}
    metrics_matrix: dict[str, Any] = {}
    full_drs_ex924_80: dict[str, np.ndarray] = {}
    m1_15d_trades, m1_12d_trades = pd.DataFrame(), pd.DataFrame()

    WINS = [
        ("DEV25", DEV_LO, DEV_HI), ("NEAR3Y", NEAR3Y_LO, NEAR3Y_HI),
        ("OOS26", OOS26_LO, OOS26_HI), ("26H2_exJul", H2_EXJUL_LO, H2_EXJUL_HI), ("FULL", FULL_LO, FULL_HI),
    ]
    for cfg in scheme_cfgs:
        sid = cfg["id"]
        metrics_matrix[sid] = {}
        for ex924_flag in (True, False):
            tag924 = "ex924" if ex924_flag else "incl924"
            mp = cfg["pool_ex924"] if ex924_flag else cfg["pool_in924"]
            fp = cfg["filler_ex924"] if ex924_flag else cfg["filler_in924"]
            metrics_matrix[sid][tag924] = {}
            for bps in FRICTIONS:
                bkey = f"{int(bps)}bps"
                metrics_matrix[sid][tag924][bkey] = {}
                for wn, lo, hi in WINS:
                    i0_w = int(np.searchsorted(dates, lo, side="left"))
                    i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
                    dr, tdf, st = eng.sim_1slot(
                        mp, px, i0_w, i1_w, bps, fp, cfg["yield_mode"], cfg["eod_sig"],
                        0.0, cfg["ovr"], None, None, ex924_flag, close_at_end=(hi == FULL_HI),
                    )
                    mm = compute_independent_slice_metrics(dates[i0_w : i1_w + 1], dr, c300_native[i0_w : i1_w + 1], tdf, lo, hi, ex924_flag)
                    mm["n_fill"] = st["n_fill"]
                    mm["n_yield_exec"] = st["n_yield_executed"]
                    mm["n_yield_fa"] = st["n_yield_false_alarm"]
                    metrics_matrix[sid][tag924][bkey][wn] = mm
                    if ex924_flag and bps == 80.0 and wn == "FULL":
                        full_drs_ex924_80[sid] = dr
                        sw_dates = set(tdf.loc[tdf["was_yield_exit"], "exit_date"].astype(str)) if (not tdf.empty and "was_yield_exit" in tdf.columns) else set()
                        arows, asum = audit_trades_from_native_raw(sid, tdf, px, raw_daily, st_map, name_map, cfg["ovr_ds"], sw_dates)
                        all_audit_rows.extend(arows)
                        pillar1_summary[sid] = asum
                        if sid == "M1_15D_0935":
                            m1_15d_trades = tdf
                        elif sid == "M1_12D_0935":
                            m1_12d_trades = tdf
                        print(
                            f"  [P1 {sid:22s}] n={asum['n_trades']:2d} viol=(E:{asum['n_entry_viol']},X:{asum['n_exit_viol']}) "
                            f"maxRelErr=(E:{asum['max_rel_err_ent']:.2e},X:{asum['max_rel_err_ex']:.2e}) "
                            f"eng80={asum['eng_prod_80']:.2f}x nat80={asum['nat_prod_80']:.2f}x nat120={asum['nat_prod_120']:.2f}x "
                            f"dEx3={mm['dEx3']:.2f}x",
                            flush=True,
                        )

    # Save w5a_trades_audit.csv
    audit_df = pd.DataFrame(all_audit_rows)
    audit_csv = RD068_DIR / "w5a_trades_audit.csv"
    audit_df.to_csv(audit_csv, index=False)

    # PILLAR 2: 5m Microscope on ALL 7 FILL entries, 4 yield exits, 4 swap-in entries + Execution Clock x Slippage Matrix
    print("[W5A] Running Pillar 2 (5m Microscope + Clock x Slippage matrix)...", flush=True)
    focus_items: list[dict[str, Any]] = []
    for r in m1_15d_trades[m1_15d_trades["src"] == "FILL"].itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        focus_items.append({"role": "FILL_ENTRY", "date": str(r.entry_date), "code6": c6, "name": name_map.get(c6, ""), "note": f"exit={r.exit_date},yield={r.was_yield_exit}"})
    yld_15 = m1_15d_trades[m1_15d_trades["was_yield_exit"]]
    yld_12_dates = set(m1_12d_trades.loc[m1_12d_trades["was_yield_exit"], "exit_date"].astype(str))
    for r in yld_15.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        in12 = str(r.exit_date) in yld_12_dates
        focus_items.append({"role": "YIELD_EXIT_OLD", "date": str(r.exit_date), "code6": c6, "name": name_map.get(c6, ""), "note": f"in_15D=True,in_12D={in12}"})
    sw_dates_15 = set(yld_15["exit_date"].astype(str))
    for r in m1_15d_trades[(m1_15d_trades["src"] == "MAIN") & (m1_15d_trades["entry_date"].isin(sw_dates_15))].itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        in12 = str(r.entry_date) in yld_12_dates
        focus_items.append({"role": "SWAP_IN_NEW", "date": str(r.entry_date), "code6": c6, "name": name_map.get(c6, ""), "note": f"br={r.branch},in_15D=True,in_12D={in12}"})

    microscope_5m = build_5m_microscope_table(focus_items, bars_5m, raw_daily, st_map, px)

    clock_matrix: list[dict[str, Any]] = []
    for scheme_tag, mp, fp, esig in [
        ("M1_15D", l53_ex, pol15_ex, eod_l53),
        ("M1_12D", l53_ex, pol12_ex, eod_l53),
        ("M3_15D", m2_ex, pol15_ex, eod_m2),
    ]:
        for clk in ("0925_THEO", "0930_5M_VWAP", "0935_5M_OPEN", "0935_5M_VWAP", "0940_5M_OPEN", "0935_5M_HIGH_WORST"):
            for eslip in (0.0, 30.0, 50.0):
                if clk == "0935_5M_HIGH_WORST" and eslip > 0.0:
                    continue
                ov_ti, _ = _build_clock_override(clk, eslip)
                ym = "causal_eod_same0925" if clk == "0925_THEO" else "causal_eod_0930_override"
                sl_arg = eslip if clk == "0925_THEO" else 0.0
                ov_arg = None if clk == "0925_THEO" else ov_ti
                rec_c: dict[str, Any] = {"scheme": scheme_tag, "clock": clk, "extra_slip_bps": int(eslip)}
                for bps in (80.0, 120.0, 150.0, 200.0):
                    dr_f, tf, _ = eng.sim_1slot(mp, px, i0_f, i1_f, bps, fp, ym, esig, sl_arg, ov_arg, None, None, True)
                    mm_f = compute_independent_slice_metrics(dates[i0_f : i1_f + 1], dr_f, c300_native[i0_f : i1_f + 1], tf, FULL_LO, FULL_HI, True)
                    rec_c[f"FULL_{int(bps)}"] = mm_f["mult"]
                    if bps == 80.0:
                        rec_c["FULL_dEx3"] = mm_f["dEx3"]
                        rec_c["FULL_MDD"] = mm_f["mdd_pct"]
                        i0_o = int(np.searchsorted(dates, OOS26_LO, side="left"))
                        dro, to, _ = eng.sim_1slot(mp, px, i0_o, i1_f, 80.0, fp, ym, esig, sl_arg, ov_arg, None, None, True)
                        rec_c["OOS26_80"] = compute_independent_slice_metrics(dates[i0_o : i1_f + 1], dro, c300_native[i0_o : i1_f + 1], to, OOS26_LO, OOS26_HI, True)["mult"]
                clock_matrix.append(rec_c)

    # PILLAR 3B: Independent MC200 (StartOffset + TradeBootstrap + Drop10%)
    print("[W5A] Running Pillar 3B (MC200 across all finalists)...", flush=True)
    mc200_cfgs = [c for c in scheme_cfgs if c["id"] != "BUNDLE_3_LASA_PF7B_L53"]
    mc200_res = run_mc200_suite(eng, px, c300_native, mc200_cfgs)

    # Dual-Sleeve 80/20 independent verification (Annual vs Daily vs Static)
    d_full, c_full = dates[i0_f : i1_f + 1], c300_native[i0_f : i1_f + 1]
    mask924 = ~((d_full >= CUT924_LO) & (d_full <= CUT924_HI))
    dual_check: dict[str, Any] = {}
    dr_t2 = np.where(mask924, full_drs_ex924_80["T2_V2"], 0.0)
    for mid in ("M0_L53_BASE", "M1_15D_0935", "M1_12D_0935", "M3_15D_0935"):
        dr_m = np.where(mask924, full_drs_ex924_80[mid], 0.0)
        dr_daily = 0.80 * dr_m + 0.20 * dr_t2
        eq_m, eq_s, prev_yr = 0.80, 0.20, str(d_full[0])[:4]
        dr_ann = np.zeros_like(dr_m)
        for k in range(len(d_full)):
            yr = str(d_full[k])[:4]
            if yr != prev_yr:
                tot = eq_m + eq_s
                eq_m, eq_s, prev_yr = tot * 0.80, tot * 0.20, yr
            tot_p = eq_m + eq_s
            eq_m *= (1.0 + dr_m[k]); eq_s *= (1.0 + dr_t2[k])
            dr_ann[k] = (eq_m + eq_s) / max(tot_p, 1e-12) - 1.0
        dual_check[f"DUAL_{mid}_80_20_T2V2"] = {
            "daily_FULL": compute_independent_slice_metrics(d_full, dr_daily, c_full, pd.DataFrame(), FULL_LO, FULL_HI, True),
            "annual_FULL": compute_independent_slice_metrics(d_full, dr_ann, c_full, pd.DataFrame(), FULL_LO, FULL_HI, True),
            "annual_OOS26": compute_independent_slice_metrics(d_full, dr_ann, c_full, pd.DataFrame(), OOS26_LO, OOS26_HI, True),
        }

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "stock_theme_npz_fallback_used": _npz_fallback_used[0],
        "csi300_native_max_diff": c300_diff,
        "trunc24_independent": trunc24,
        "eod_causality_audit": eod_causality,
        "pillar1_native_audit": pillar1_summary,
        "pillar2_5m_microscope": microscope_5m,
        "pillar2_clock_slip_matrix": clock_matrix,
        "pillar3_metrics_matrix": metrics_matrix,
        "pillar3_mc200": mc200_res,
        "dual_sleeve_80_20_check": dual_check,
    }
    out_json = RD068_DIR / "w5a_physics_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[W5A DONE] elapsed={payload['elapsed_sec']}s rss={rss_mb}MB -> {audit_csv.name}, {out_json.name}", flush=True)


if __name__ == "__main__":
    main()
