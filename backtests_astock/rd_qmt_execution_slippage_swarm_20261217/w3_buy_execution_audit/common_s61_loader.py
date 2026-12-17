#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""common_s61_loader.py — Strict S6.1 buy-point universe, daily/5m/1m/3s loaders, and QMT V25.3 price helpers."""
from __future__ import annotations

import json
import math
import os
import pickle
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit"
OUT.mkdir(parents=True, exist_ok=True)

# 4 independent transient strategies: STRICT active windows only (NEVER run 5Y!)
TRANSIENT_START = {
    "s_5ban": "2026-07-01",
    "s_duli_20cm": "2026-07-01",
    "s_duli_4b": "2026-10-01",
    "s_duli_kayidong": "2026-10-01",
}
PERMANENT_STRATS = (
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
    "s_fangong_legs", "s_abn12",
)
STRAT_NORM = {
    "1to2": "s_1to2", "2to3": "s_2to3", "3to4": "s_3to4", "4to5": "s_4to5",
    "high": "s_high", "20cm_l4_v11": "s_20cm_l4_v11", "20cm_l2_inst": "s_20cm_l2_inst",
    "20cm_l1_lowopen": "s_20cm_l1_lowopen", "jiushi": "s_fangong", "s_5ban": "s_5ban",
}


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def is_20cm(c6: str) -> bool:
    return str(c6).zfill(6).startswith(("300", "301", "688", "689"))


def is_star(c6: str) -> bool:
    return str(c6).zfill(6).startswith(("688", "689"))


def calc_zt_px(c6: str, pre_c: float) -> float:
    if not (np.isfinite(pre_c) and pre_c > 0):
        return np.nan
    lim = 0.20 if is_20cm(c6) else 0.10
    return round2(pre_c * (1.0 + lim))


def calc_dt_px(c6: str, pre_c: float) -> float:
    if not (np.isfinite(pre_c) and pre_c > 0):
        return np.nan
    lim = 0.20 if is_20cm(c6) else 0.10
    return round2(pre_c * (1.0 - lim))


def calc_cage_buy_px(bench: float, zt_px: float = np.nan, safe_mode: bool = False) -> float:
    """CN 2% price cage buy cap: exact exchange rule max(1.02*b, b+0.10) or QMT safe max(1.018*b, b+0.08)."""
    if not (np.isfinite(bench) and bench > 0):
        return round2(zt_px) if np.isfinite(zt_px) and zt_px > 0 else np.nan
    px = round2(max(bench * 1.018, bench + 0.08)) if safe_mode else round2(max(bench * 1.02, bench + 0.10))
    if np.isfinite(zt_px) and zt_px > 0:
        px = min(px, round2(zt_px))
    return max(0.01, px)


def calc_pre_bury_px(op: float, zt_px: float, pct: float, floor_006: bool = True) -> float:
    """09:26 pre-bury limit price for pct in {0.0, 0.5, 1.0, 1.5, 1.8}."""
    if not (np.isfinite(op) and op > 0):
        return np.nan
    if pct == 1.5 and floor_006:
        px = round2(max(op * 1.015, op + 0.06))
    elif pct == 1.8 and floor_006:
        px = round2(max(op * 1.018, op + 0.08))
    else:
        px = round2(op * (1.0 + pct / 100.0))
    if np.isfinite(zt_px) and zt_px > 0:
        px = min(px, round2(zt_px))
    return max(0.01, px)


def is_ins_a_reject(pre_px: float, ask1: float) -> bool:
    """True when continuous auction ask1 drops enough so pre_px violates +2%/+0.10 buy cage."""
    if not (np.isfinite(ask1) and ask1 > 0 and np.isfinite(pre_px) and pre_px > 0):
        return False
    return pre_px > round2(max(ask1 * 1.02, ask1 + 0.10)) + 1e-9


def calc_adv_sel_stats(
    all_rows: list[dict[str, Any]],
    filled_mask: list[bool],
    filled_rets: list[float],
    slips_bps: list[float],
) -> dict[str, Any]:
    """Compute fill rate, slippage, filled vs missed net return (adverse selection), and opp EV."""
    n_tot = len(all_rows)
    if n_tot == 0:
        return {"n_total": 0, "n_filled": 0, "fill_pct": None}
    f_arr = np.asarray(filled_rets, dtype=float)
    f_arr = f_arr[np.isfinite(f_arr)]
    s_arr = np.asarray(slips_bps, dtype=float)
    s_arr = s_arr[np.isfinite(s_arr)]
    missed_rets = np.asarray([float(r["orig_ret"]) for r, ok in zip(all_rows, filled_mask) if not ok], dtype=float)
    missed_rets = missed_rets[np.isfinite(missed_rets)]
    n_fill = int(len(f_arr))
    n_miss = int(len(missed_rets))
    f_mean = float(f_arr.mean() * 100.0) if n_fill else np.nan
    m_mean = float(missed_rets.mean() * 100.0) if n_miss else np.nan
    return {
        "n_total": n_tot,
        "n_filled": n_fill,
        "n_missed": n_miss,
        "fill_pct": round(n_fill / n_tot * 100.0, 2),
        "slip_mean_bps": round(float(s_arr.mean()), 1) if len(s_arr) else None,
        "slip_med_bps": round(float(np.median(s_arr)), 1) if len(s_arr) else None,
        "slip_p90_bps": round(float(np.percentile(s_arr, 90)), 1) if len(s_arr) else None,
        "filled_ret_mean_pct": round(f_mean, 2) if np.isfinite(f_mean) else None,
        "filled_ret_med_pct": round(float(np.median(f_arr) * 100.0), 2) if n_fill else None,
        "filled_wr_pct": round(float((f_arr > 0).mean() * 100.0), 2) if n_fill else None,
        "filled_big_loss_pct": round(float((f_arr <= -0.07).mean() * 100.0), 2) if n_fill else None,
        "missed_ret_mean_pct": round(m_mean, 2) if np.isfinite(m_mean) else None,
        "missed_ret_med_pct": round(float(np.median(missed_rets) * 100.0), 2) if n_miss else None,
        "missed_wr_pct": round(float((missed_rets > 0).mean() * 100.0), 2) if n_miss else None,
        "adverse_sel_spread_pct": round(f_mean - m_mean, 2) if (np.isfinite(f_mean) and np.isfinite(m_mean)) else None,
        "opp_expected_ret_pct": round(float(f_arr.sum() / n_tot * 100.0), 2),
    }


def load_s61_universes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load S6.1 slot-executed trades (slot_df) and passing pools (pool_df), enforcing transient windows."""
    ut = pd.read_parquet(
        SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217/unified_trades_with_prior_surge.parquet",
        columns=["strategy_id", "is_transient", "in_active_window", "sig_date", "buy_date", "exit_date",
                 "code6", "name", "mkt", "gross_ret", "net_ret_080", "mkt_t1_T", "legs_codes"],
    )
    w4d = pickle.load(open(SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl", "rb"))
    s6 = pickle.load(open(SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb"))
    abn = pd.read_parquet(SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4c_switches_and_regimes/_cache/abn_combo_v3_nosw.parquet",
                          columns=["strategy", "code6", "name", "sig_date", "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "net_ret_080", "gross_ret", "t1_mkt_t"])
    d4b = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli4b/opt_trades.parquet",
                          columns=["code6", "name", "sig_date", "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "net_ret_080", "gross_ret", "t1_mkt_t"])
    d20 = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli20cm/opt_trades.parquet",
                          columns=["code6", "name", "sig_date", "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "net_ret_080", "gross_ret", "t1_mkt_t", "l6b_on"])

    hhmm_map: dict[tuple[str, str, str], int] = {}
    ex_hhmm_map: dict[tuple[str, str, str], int] = {}
    for df_src in (w4d["v2_plus_a"], w4d["v3_plus_a"], s6["v3_ext"]):
        for r in df_src.itertuples(index=False):
            raw_s = str(getattr(r, "sid", "") or getattr(r, "strategy", ""))
            sid = STRAT_NORM.get(raw_s, raw_s)
            bd = str(r.buy_date)[:10]
            bh = int(r.buy_hhmm) if pd.notna(r.buy_hhmm) else 925
            eh = int(r.exit_hhmm) if pd.notna(r.exit_hhmm) else 1500
            c_raw = str(r.code6)
            for c in (c_raw.split("|") if "|" in c_raw else [c_raw]):
                c6 = c.zfill(6)
                s_key = "s_fangong_legs" if sid == "s_fangong" else sid
                hhmm_map[(s_key, c6, bd)] = bh
                ex_hhmm_map[(s_key, c6, bd)] = eh
    for r in abn.itertuples(index=False):
        hhmm_map[("s_abn12", str(r.code6).zfill(6), str(r.buy_date)[:10])] = int(r.buy_hhmm)
        hhmm_map[("s_abn12_ge13T", str(r.code6).zfill(6), str(r.buy_date)[:10])] = int(r.buy_hhmm)
        ex_hhmm_map[("s_abn12", str(r.code6).zfill(6), str(r.buy_date)[:10])] = int(r.exit_hhmm)

    # Trigger prices from canonical breakout ledgers
    trig_px_map: dict[tuple[str, str, str], float] = {}
    for sid_l, p_l in [
        ("s_1to2", SIM / "output/six_strategies_v20_upgrade_20261124/partA_10cm_upgrades/ledger_1to2_v20_cand.csv"),
        ("s_3to4", SIM / "backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_3to4_v41_clean.csv"),
        ("s_high", SIM / "backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_high_v51_clean.csv"),
    ]:
        ldf = pd.read_csv(p_l)
        for r in ldf.itertuples(index=False):
            trig_px_map[(sid_l, str(r.code).zfill(6), str(r.buy_date)[:10])] = float(r.buy_price)

    slot = ut[(ut["strategy_id"] != "s_fangong") & (ut["strategy_id"] != "s_duli_20cm_nosw") & (ut["in_active_window"])].copy()
    slot["c6"] = slot["code6"].astype(str).str.zfill(6)
    slot["buy_date"] = slot["buy_date"].astype(str).str[:10]
    slot["exit_date"] = slot["exit_date"].astype(str).str[:10]
    slot["buy_hhmm"] = [hhmm_map.get((r.strategy_id, r.c6, r.buy_date), 1455 if r.strategy_id == "s_duli_4b" else 925) for r in slot.itertuples(index=False)]
    slot["exit_hhmm"] = [ex_hhmm_map.get((r.strategy_id, r.c6, r.buy_date), 1500) for r in slot.itertuples(index=False)]
    slot["orig_ret"] = slot["net_ret_080"].astype(float)
    slot["orig_trig_px"] = [trig_px_map.get((r.strategy_id, r.c6, r.buy_date), np.nan) for r in slot.itertuples(index=False)]
    slot["buy_mode"] = np.where(slot["strategy_id"] == "s_duli_4b", "TAIL_DIRECT",
                        np.where(slot["buy_hhmm"] > 925, "BREAKOUT", "OPEN_DIRECT"))
    # Re-verify transient active window strictly
    for t_sid, t_dt in TRANSIENT_START.items():
        bad = (slot["strategy_id"] == t_sid) & (slot["buy_date"] < t_dt)
        assert not bad.any(), f"Transient boundary violation: {t_sid} < {t_dt}"

    # Build passing candidate pool (raw_b2 + raw_b3 + abn + d4b + d20 + five_board>=2026-07 + kayidong>=2026-10)
    pool_rows: list[dict[str, Any]] = []
    for k_raw in ("raw_b2", "raw_b3"):
        rdf = w4d[k_raw]
        for r in rdf.itertuples(index=False):
            if bool(r.is_untrig):
                continue
            sid = str(r.sid)
            bd = str(r.buy_date)[:10]
            if sid in TRANSIENT_START and bd < TRANSIENT_START[sid]:
                continue
            c_raw = str(r.code6)
            if "|" in c_raw or sid == "s_fangong":
                continue
            c6 = c_raw.zfill(6)
            bh = hhmm_map.get((sid, c6, bd), 925)
            pool_rows.append({
                "strategy_id": sid, "c6": c6, "buy_date": bd, "buy_hhmm": bh,
                "orig_ret": float(r.net_ret), "buy_mode": "BREAKOUT" if bh > 925 else "OPEN_DIRECT",
                "is_transient": sid in TRANSIENT_START, "source": k_raw,
            })
    # Add slot_df rows for strategies not fully covered in raw_b2/raw_b3 (s_fangong_legs, s_abn12, s_5ban, s_duli_20cm, s_duli_kayidong, s_duli_4b, Dec ext)
    existing_pool = {(x["strategy_id"], x["c6"], x["buy_date"]) for x in pool_rows}
    for r in slot.itertuples(index=False):
        key = (r.strategy_id, r.c6, r.buy_date)
        if key not in existing_pool:
            pool_rows.append({
                "strategy_id": r.strategy_id, "c6": r.c6, "buy_date": r.buy_date, "buy_hhmm": int(r.buy_hhmm),
                "orig_ret": float(r.orig_ret), "buy_mode": r.buy_mode,
                "is_transient": bool(r.is_transient), "source": "slot_ut",
            })
            existing_pool.add(key)

    # Also add full 2026-07+ five_board_trades_full (s_5ban candidate pool) & s6['t2_abn'] (s_abn12 candidate pool)
    fb = pd.read_parquet(SIM / "backtests_astock/rd_duli20cm_resonance_deep_dev_20261203/_cache/five_board_trades_full.parquet",
                         columns=["c6", "buy_date", "net_ret_080"])
    for r in fb[fb["buy_date"].astype(str).str[:10] >= "2026-07-01"].itertuples(index=False):
        c6, bd = str(r.c6).zfill(6), str(r.buy_date)[:10]
        if ("s_5ban", c6, bd) not in existing_pool:
            pool_rows.append({
                "strategy_id": "s_5ban", "c6": c6, "buy_date": bd, "buy_hhmm": 925,
                "orig_ret": float(r.net_ret_080), "buy_mode": "OPEN_DIRECT",
                "is_transient": True, "source": "five_board_2607",
            })
            existing_pool.add(("s_5ban", c6, bd))

    pool_df = pd.DataFrame(pool_rows).drop_duplicates(["strategy_id", "c6", "buy_date"]).reset_index(drop=True)
    return slot.reset_index(drop=True), pool_df


def load_daily_context(needed_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    """Load exact unadjusted daily OHLC, pre_c, zt_px, dt_px from local price DBs (D12 safe)."""
    codes = sorted({c for c, _ in needed_pairs})
    tks = sorted({f"{c}.SH" for c in codes if c.startswith(("5", "6", "9"))} |
                 {f"{c}.SZ" for c in codes if c.startswith(("0", "3"))})
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    flt = (ds.field("date") >= pd.Timestamp("2020-12-01")) & ds.field("ticker").isin(tks)
    da = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    dd = ds.dataset(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    da["dl"], dd["dl"] = 0, 1
    df = pd.concat([da, dd], ignore_index=True)
    df = df[df["volume"] > 0].copy()
    df["c6"] = df["ticker"].astype(str).str[:6]
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["c6", "dt", "dl"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
    df["adjf"] = np.where((df["close"] > 0) & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    g = df.groupby("c6", sort=False)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    out: dict[tuple[str, str], dict[str, float]] = {}
    for r in df.itertuples(index=False):
        k = (r.c6, r.dt)
        if k in needed_pairs:
            pre_c = round2(float(r.pre_c)) if pd.notna(r.pre_c) and r.pre_c > 0 else np.nan
            out[k] = {
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "pre_c": pre_c, "zt_px": calc_zt_px(r.c6, pre_c), "dt_px": calc_dt_px(r.c6, pre_c),
                "amount": float(r.amount) if pd.notna(r.amount) else np.nan,
            }
    return out


def load_1m_context(needed_pairs: set[tuple[str, str]] | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    """Load 1-minute bars from qmt_1y_1m_bars_202512_202611 + qmt_daily_1m_archive (explicit columns)."""
    cols = ["c6", "dt", "hhmm", "open", "high", "low", "close", "volume", "amount"]
    df1 = pd.read_parquet(SIM / "data/qmt_1y_1m_bars_202512_202611.parquet", columns=cols)
    df2 = pd.read_parquet(SIM / "data/qmt_daily_1m_archive.parquet", columns=cols)
    df1["src"], df2["src"] = 0, 1
    df = pd.concat([df1, df2], ignore_index=True)
    df["c6"] = df["c6"].astype(str).str[:6].str.zfill(6)
    df["dt"] = df["dt"].astype(str).str[:10]
    if needed_pairs is not None:
        df = df[[(c, d) in needed_pairs for c, d in zip(df["c6"], df["dt"])]]
    df = df.sort_values(["c6", "dt", "hhmm", "src"]).drop_duplicates(["c6", "dt", "hhmm"], keep="first")
    m1_map: dict[tuple[str, str], dict[str, Any]] = {}
    for (c6, dt), grp in df.groupby(["c6", "dt"], sort=False):
        g = grp.sort_values("hhmm")
        m1_map[(c6, dt)] = {
            "hhmm": g["hhmm"].to_numpy(int),
            "open": g["open"].to_numpy(float),
            "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float),
            "close": g["close"].to_numpy(float),
            "vol": g["volume"].to_numpy(float),
            "amt": g["amount"].to_numpy(float),
            "by_hhmm": {int(r.hhmm): r for r in g.itertuples(index=False)},
        }
    return m1_map


def load_3s_context(needed_pairs: set[tuple[str, str]] | None = None) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[tuple[str, str], pd.DataFrame]]:
    """Load 3s ticks: (1) full 5-level archive, (2) 22-pair open15m archive (ask1/bid1 only)."""
    cols3 = ["c6", "dt", "hhmmss_ms", "last", "open", "high", "low", "volume", "amount",
             "ask1", "ask2", "ask3", "ask4", "ask5", "bid1", "bid2", "bid3", "bid4", "bid5",
             "askv1", "askv2", "askv3", "askv4", "askv5", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5"]
    tk3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols3)
    tk3["c6"] = tk3["c6"].astype(str).str[:6].str.zfill(6)
    tk3["dt"] = tk3["dt"].astype(str).str[:10]
    if needed_pairs is not None:
        tk3 = tk3[[(c, d) in needed_pairs for c, d in zip(tk3["c6"], tk3["dt"])]]
    tk3_map = {k: g.sort_values("hhmmss_ms").reset_index(drop=True) for k, g in tk3.groupby(["c6", "dt"], sort=False)}

    cols22 = ["c6", "dt", "hhmmss_ms", "last", "open", "high", "low", "volume", "amount", "ask1", "bid1", "askv1", "bidv1"]
    tk22 = pd.read_parquet(SIM / "data/qmt_1y_open15m_ticks_202611.parquet", columns=cols22)
    tk22["c6"] = tk22["c6"].astype(str).str[:6].str.zfill(6)
    tk22["dt"] = tk22["dt"].astype(str).str[:10]
    if needed_pairs is not None:
        tk22 = tk22[[(c, d) in needed_pairs for c, d in zip(tk22["c6"], tk22["dt"])]]
    tk22_map = {k: g.sort_values("hhmmss_ms").reset_index(drop=True) for k, g in tk22.groupby(["c6", "dt"], sort=False)}
    return tk3_map, tk22_map


def load_5m_context(needed_pairs: set[tuple[str, str]]) -> tuple[dict[tuple[str, str], dict[int, tuple[float, float, float, float]]], set[tuple[str, str]]]:
    """Load 5m bars from all_strategies_5m_complete_pit + local 5m caches (explicit columns)."""
    bars: dict[tuple[str, str], dict[int, tuple[float, float, float, float]]] = {}
    pit_only_pairs: set[tuple[str, str]] = set()

    def _ingest(path: Path, dc: str, hc: str, mark_pit: bool = False):
        if not path.exists():
            return
        df = pd.read_parquet(path, columns=["c6", dc, hc, "open", "high", "low", "close"])
        df["c6"] = df["c6"].astype(str).str[:6].str.zfill(6)
        df["dt"] = df[dc].astype(str).str[:10]
        sub = df[[(c, d) in needed_pairs for c, d in zip(df["c6"], df["dt"])]]
        for r in sub.itertuples(index=False):
            key = (r.c6, r.dt)
            if mark_pit:
                pit_only_pairs.add(key)
            hh = int(getattr(r, hc))
            bars.setdefault(key, {}).setdefault(hh, (float(r.open), float(r.high), float(r.low), float(r.close)))

    _ingest(SIM / "data/all_strategies_5m_complete_pit.parquet", "date", "hhmm_int", mark_pit=True)
    for rel, dc, hc in [
        ("data/cand_5m_bars_v15_complete.parquet", "date", "hhmm_int"),
        ("data/wave2_s45_lowopen_5m_pit.parquet", "date", "hhmm_int"),
        ("data/wave2_laiwuying_5m_pit.parquet", "date", "hhmm_int"),
        ("data/wave2_paofu_20cm_5m_pit.parquet", "date", "hhmm_int"),
        ("data/wave2_core30_dip_5m_pit.parquet", "date", "hhmm_int"),
        ("data/wave2_intraday_5m_pit.parquet", "date", "hhmm_int"),
        ("backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine/_cache/abn12_5m_bars.parquet", "dt", "hhmm_int"),
        ("backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/intraday_5m_20cm_full.parquet", "dt", "hhmm_int"),
        ("backtests_astock/rd_20cm_l1_l2_independent_5m_exit_20261204/_cache/exit_5m_l1_l2.parquet", "dt", "hhmm_int"),
        ("backtests_astock/rd_tgb_top10_3lines_20261211/line3_s45_5m_entry_replace/_cache/missing_gap_5m.parquet", "date", "hhmm_int"),
        ("backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet", "date", "hhmm_int"),
        ("backtests_astock2/data_5y/cand_3to4_5m_bars.parquet", "date", "hhmm_int"),
        ("backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet", "date", "hhmm_int"),
        ("backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet", "dt", "hhmm_int"),
        ("backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet", "dt", "hhmm_int"),
    ]:
        if len(needed_pairs - set(bars.keys())) == 0:
            break
        _ingest(SIM / rel, dc, hc, mark_pit=False)

    rem = needed_pairs - set(bars.keys())
    db_path = SIM / "backtests_astock2/data_5y/firstboard_5m_5y_pit.db"
    if rem and db_path.exists():
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rem_codes = sorted({c for c, _ in rem})
        qmarks = ",".join("?" for _ in rem_codes)
        q = f"SELECT sec_code, trade_date, bar_time, open, high, low, close FROM firstboard_5m_kline WHERE sec_code IN ({qmarks})"
        for c6, dt, bt, op, hi, lo, cl in con.execute(q, rem_codes):
            key = (str(c6).zfill(6), str(dt)[:10])
            if key in rem:
                hh_s = str(bt).replace(":", "")[-6:-2] if len(str(bt)) >= 12 else str(bt).replace(":", "")[:4]
                if hh_s.isdigit():
                    bars.setdefault(key, {}).setdefault(int(hh_s), (float(op), float(hi), float(lo), float(cl)))
        con.close()

    return bars, pit_only_pairs
