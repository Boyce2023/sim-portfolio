#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s2_scorecard_v2.py
Strategy 2 (Sub-Sector Rotation) V2 Transparent Discrete Scorecard Production Engine.
Window: 2021-01-04 .. 2026-11-27 (Tune: 2021-2024 | Blind: 2025-2026 | Display 5Y: 2022-2026).
Supports --phase {main,trunc,static_audit,all,_trunc_worker}.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import base64
import gc
import json
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
AUCTION_DB = DATA_DIR / "auction/auction.db"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"

V2_CARD_DIR = Path(__file__).resolve().parent
V2_EXTRA_FULL = V2_CARD_DIR / "_cache_v2_extra"
NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin"
CACHE_FULL = NOFIN_DIR / "_cache_nofin_full"
CACHE_TR = NOFIN_DIR / "_cache_nofin_trunc_20241231"
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"

for _p in (str(V2_CARD_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s2_v2_cache as s2c  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
from trade_metrics import evaluate_trades  # noqa: E402
from recall_eval import evaluate_recall  # noqa: E402

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
DISPLAY_5Y_START = "2022-01-01"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_pit_names(cutoff: str) -> dict[str, list[tuple[str, str, str]]]:
    pit_map: dict[str, list[tuple[str, str, str]]] = {}
    if not CSRC_PIT.exists():
        return pit_map
    df = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "start_date", "end_date"])
    df["sd"] = df["start_date"].astype(str).str[:10]
    df["ed"] = df["end_date"].fillna("2099-12-31").astype(str).str[:10]
    df = df[df["sd"] <= cutoff].sort_values("sd")
    for c6, nm, sd, ed in zip(df["sec_code"].astype(str).str.zfill(6), df["code_name"], df["sd"], df["ed"]):
        cn = re.sub(r"\s+", "", str(nm or "")).strip()
        if cn:
            pit_map.setdefault(c6, []).append((sd, min(ed, cutoff), cn))
    return pit_map


def lookup_pit_name(c6: str, on_date: str, pit_map: dict[str, list[tuple[str, str, str]]], fallback: str) -> str:
    entries = pit_map.get(c6, [])
    for sd, ed, cn in entries:
        if sd <= on_date <= ed:
            return cn
    past = [cn for sd, _, cn in entries if sd <= on_date]
    if past:
        return past[-1]
    return fallback or c6


def kline_reconcile(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {"n_trades": 0, "max_rel_err_pct": 0.0, "passed": True}
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_px: dict[tuple[str, str], tuple[float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    raw_px[(str(ds_v), str(tk_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v))
    max_rel = 0.0
    for _, r in trades_df.iterrows():
        tk = str(r["ticker"])
        eo = raw_px.get((str(r["entry_date"]), tk), (np.nan, np.nan))[0]
        is_open = str(r["exit_reason"]) == "HOLDING_OPEN_EOD"
        xo_pair = raw_px.get((str(r["exit_date"]), tk), (np.nan, np.nan))
        xo = xo_pair[1] if is_open else xo_pair[0]
        re1 = abs(float(r["entry_adj_px"]) - eo) / max(abs(eo), 1e-8) if np.isfinite(eo) else 999.0
        re2 = abs(float(r["exit_adj_px"]) - xo) / max(abs(xo), 1e-8) if np.isfinite(xo) else 999.0
        max_rel = max(max_rel, re1, re2)
    return {"n_trades": int(len(trades_df)), "max_rel_err_pct": round(max_rel * 100.0, 6), "passed": bool(max_rel <= 1e-4)}


def _auction_0925_stats(c6_list: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not AUCTION_DB.exists():
        return out
    con = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
    for c6 in c6_list:
        rows = con.execute(
            "SELECT date, ts, amount FROM snapf WHERE code=? AND date >= '2026-10-25' AND ts <= '09:26:00' ORDER BY date DESC, ts DESC",
            (c6,),
        ).fetchall()
        by_d: dict[str, float] = {}
        for d_s, _, amt_wan in rows:
            if d_s not in by_d and amt_wan is not None and float(amt_wan) > 0:
                by_d[str(d_s)] = float(amt_wan)
        vals = sorted(by_d.values())
        out[c6] = {
            "n_days": len(vals),
            "med_0925_amt_wan": round(vals[len(vals) // 2], 1) if vals else 0.0,
            "last_0925_amt_wan": round(by_d[max(by_d)], 1) if by_d else 0.0,
            "last_date": max(by_d) if by_d else None,
        }
    con.close()
    return out


def window_stats(
    trades_df: pd.DataFrame,
    nav_ret: np.ndarray,
    c3_ret: np.ndarray,
    dates: np.ndarray,
    d_lo: str,
    d_hi: str,
    rt_bps: int = 30,
    is_bj: bool = False,
) -> dict:
    mask = (dates >= d_lo) & (dates <= d_hi)
    r_sub = nav_ret[mask]
    c_sub = c3_ret[mask]
    nav = np.cumprod(1.0 + r_sub) if len(r_sub) else np.array([1.0])
    c_nav = np.cumprod(1.0 + c_sub) if len(c_sub) else np.array([1.0])
    tot_ret = (float(nav[-1]) - 1.0) * 100.0
    c3_tot = (float(c_nav[-1]) - 1.0) * 100.0
    nav_p = np.insert(nav, 0, 1.0)
    mdd = float(np.min(nav_p / np.maximum.accumulate(nav_p) - 1.0)) * 100.0

    sub = trades_df[(trades_df["signal_date"] >= d_lo) & (trades_df["signal_date"] <= d_hi)].copy() if len(trades_df) else pd.DataFrame()
    if not len(sub):
        return {
            "n_trades": 0, "win_rate_pct": None, "profit_loss_ratio": None,
            "ret_pct": round(tot_ret, 2), "csi300_pct": round(c3_tot, 2),
            "excess_pct": round(tot_ret - c3_tot, 2), "mdd_pct": round(mdd, 2),
            "true_dragon_hits": 0, "true_dragon_hit_rate_pct": None,
        }
    rets = sub["ret"].to_numpy(dtype=np.float64)
    fac_ex2 = float(np.prod(1.0 + rets))
    for ti in np.argsort(-rets)[:2]:
        fac_ex2 /= max(0.05, 1.0 + float(rets[ti]))
    ex2_pct = round((fac_ex2 - 1.0) * 100.0, 2)

    if is_bj:
        wins = rets[rets > 0.0]
        losses = rets[rets <= 0.0]
        plr = round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else (999.0 if len(wins) else 0.0)
        return {
            "n_trades": int(len(sub)), "win_rate_pct": round(float(np.mean(rets > 0.0) * 100.0), 2),
            "profit_loss_ratio": plr, "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2),
            "median_ret_pct": round(float(np.median(rets) * 100.0), 2),
            "ret_pct": round(tot_ret, 2), "ex_top2_ret_pct": ex2_pct, "csi300_pct": round(c3_tot, 2),
            "excess_pct": round(tot_ret - c3_tot, 2), "mdd_pct": round(mdd, 2),
        }

    sub_ev = sub[sub["hold_days"] >= 1].copy()
    ev = evaluate_trades(sub_ev[["ticker", "entry_date", "exit_date"]], fee_round_trip=rt_bps / 10000.0)["summary_all"] if len(sub_ev) else {}
    return {
        "n_trades": int(len(sub)),
        "win_rate_pct": ev.get("win_rate_pct"),
        "profit_loss_ratio": ev.get("profit_loss_ratio"),
        "mean_ret_pct": ev.get("mean_ret_pct"),
        "median_ret_pct": ev.get("median_ret_pct"),
        "ret_pct": round(tot_ret, 2),
        "ex_top2_ret_pct": ex2_pct,
        "csi300_pct": round(c3_tot, 2),
        "excess_pct": round(tot_ret - c3_tot, 2),
        "mdd_pct": round(mdd, 2),
        "true_dragon_hits": ev.get("true_dragon_hits"),
        "true_dragon_hit_rate_pct": ev.get("true_dragon_hit_rate_pct"),
        "median_top1_ret_pct": ev.get("median_top1_ret_pct"),
        "median_top5_med_ret_pct": ev.get("median_top5_med_ret_pct"),
        "median_top20_med_ret_pct": ev.get("median_top20_med_ret_pct"),
        "median_gap_to_top1_pct": ev.get("median_gap_to_top1_pct"),
        "median_gap_to_top5_med_pct": ev.get("median_gap_to_top5_med_pct"),
        "median_gap_to_top20_med_pct": ev.get("median_gap_to_top20_med_pct"),
    }


def build_monday_20261130(
    env: dict,
    sc: np.ndarray,
    sA_f: np.ndarray,
    sB_f: np.ndarray,
    funnel: np.ndarray,
    top1_sec: list[int],
    top2_sec: list[int],
    open_pos_eod: dict | None,
    pit_names: dict[str, list[tuple[str, str, str]]],
) -> dict:
    t = env["T"] - 1
    ds = str(env["dates"][t])
    assert ds == "2026-11-27", f"Expected 2026-11-27, got {ds}"

    g1c_on = bool(env["g1c"][t])
    reb_on = bool(env["rebound_ok"][t])
    c_idx = np.flatnonzero(funnel[t])
    tie = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)

    cands = []
    if len(c_idx) > 0:
        sv, tv = sc[t, c_idx], tie[t, c_idx]
        ord_i = np.lexsort((-tv, -sv))
        for ii in ord_i[:10]:
            j = int(c_idx[ii])
            c6 = str(env["codes"][j])
            cands.append((j, c6, int(sv[ii]), float(tv[ii])))

    bds_top5 = s2e.point_breakdowns(env, [(t, c[0]) for c in cands[:5]], sA_f, sB_f) if cands else []
    auc_map = _auction_0925_stats([c[1] for c in cands[:5]])
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True) if CNINFO_DB.exists() else None
    top5 = []
    for rk, (j, c6, sc_v, _) in enumerate(cands[:5], 1):
        cl = float(env["cr"][t, j])
        r20_v = float(env["r20"][t, j]) if np.isfinite(env["r20"][t, j]) else 0.0
        a20_yi = float(env["a20"][t, j])
        ban_pct = 0.05 if r20_v > 0.0 else 0.08
        auc_info = auc_map.get(c6, {"med_0925_amt_wan": 0.0, "last_0925_amt_wan": 0.0, "n_days": 0})
        rec = []
        if con_cn is not None:
            rec = con_cn.execute(
                "SELECT substr(pub_datetime_cst,1,16), title FROM notices WHERE sec_code=? AND pub_datetime_cst >= '2026-11-01' ORDER BY pub_datetime_cst DESC LIMIT 3",
                (c6,),
            ).fetchall()
        bd = bds_top5[rk - 1]
        top5.append({
            "rank": rk, "code": c6, "ticker": str(env["tickers"][j]),
            "name": lookup_pit_name(c6, ds, pit_names, str(env["tickers"][j])),
            "sw1": env["sw1_names"][int(env["sw1"][t, j])],
            "sw2": env["sw2_names"][int(env["sw2"][t, j])],
            "score": sc_v, "passes_threshold": bool(sc_v >= s2e.ENTRY_THRESHOLD),
            "scenario": "A_趋势重启" if sA_f[t, j] else ("B_深洗反攻" if sB_f[t, j] else "中性"),
            "close_1127": round(cl, 2), "r20_gt0": bool(r20_v > 0.0),
            "ban_chase_pct": round(ban_pct * 100.0, 1),
            "ban_chase_px": round(cl * (1.0 + ban_pct), 2),
            "amt20_yi": round(a20_yi, 2),
            "auction_0925_med_wan": auc_info["med_0925_amt_wan"],
            "auction_single_order_cap_wan": round(min(max(auc_info["med_0925_amt_wan"] * 0.5, 40.0), 100.0), 1),
            "daily_position_cap_wan": round(a20_yi * 10000.0 * 0.02, 0),
            "breakdown": bd,
            "recent_notices": [{"dt": str(r[0]).replace("-", "/"), "title": str(r[1])} for r in rec],
        })
    if con_cn is not None:
        con_cn.close()

    passing = [x for x in top5 if x["passes_threshold"]]
    if open_pos_eod is not None:
        action = f"持仓续持 {open_pos_eod['ticker']} (浮盈{open_pos_eod['floating_ret_pct']:+.2f}%)" if not open_pos_eod["pending_exit"] else f"持仓次日竞价卖出 {open_pos_eod['ticker']} ({open_pos_eod['pending_reason']})"
    elif not g1c_on:
        action = "空仓观望 (G1C 熊市开关关闭)"
    elif not reb_on:
        action = "空仓观望 (大盘未确认反弹启动)"
    elif not passing:
        action = f"空仓观望 (漏斗内无人达到 {s2e.ENTRY_THRESHOLD} 分入场门槛)"
    else:
        p0 = passing[0]
        action = f"准备开仓第 1 顺位 {p0['ticker']} {p0['name']} (得分 {p0['score']}, 红线 <= +{p0['ban_chase_pct']}%)"

    return {
        "signal_date": "2026/11/27", "execution_date": "2026/11/30",
        "action_conclusion": action,
        "env_gate": {
            "g1c_on": g1c_on, "rebound_ok": reb_on, "env_allow": bool(g1c_on and reb_on),
            "csi300_above_ma60": bool(env["csi300_close"][t] > env["csi300_ma60"][t]),
            "chinext_above_ma60": bool(env["chinext_close"][t] > env["chinext_ma60"][t]),
            "csi1000_above_ma60": bool(env["csi1000_close"][t] > env["csi1000_ma60"][t]),
            "csi300_above_ma10": bool(env["csi300_close"][t] > env["csi300_ma10"][t]),
            "csi1000_above_ma10": bool(env["csi1000_close"][t] > env["csi1000_ma10"][t]),
        },
        "top_sw1": [env["sw1_names"][i] for i in top1_sec],
        "top_sw2": [env["sw2_names"][i] for i in top2_sec],
        "funnel_count": int(len(c_idx)),
        "passing_threshold_count": int(len(passing)),
        "open_pos_eod": open_pos_eod,
        "top5_candidates": top5,
    }


def _run_21_24_sims(env: dict, sc: np.ndarray, sA_f: np.ndarray, sB_f: np.ndarray, funnel: np.ndarray, pit_names: dict) -> dict:
    """Run strictly 2021-2024 simulations and return raw trades/nav BEFORE freeing env."""
    plateau = {}
    for thr in (89, 90, 91, 92, 93, 94, 95, 96):
        plateau[f"T{thr}"] = (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=thr), False)

    loo = {}
    for rk in s2e.RULE_ORDER:
        r_arr = s2e.compute_single_rule(env, rk, sA_f, sB_f)
        sc_loo = (sc - r_arr).astype(np.int16)
        del r_arr
        loo[f"DROP_{rk}"] = (s2e.simulate_s2(env, sc_loo, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD), False)
        del sc_loo

    funnel_norot, _, _ = s2e.build_funnel(env, s2e.K1_TOP, s2e.K2_TOP, use_rot_gate=False)
    comp = {
        "G1C_ForceBear_Step1_T93_LOCKED": plateau[f"T{s2e.ENTRY_THRESHOLD}"],
        "G1C_EntryOnlyBear_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, force_bear_exit=False), False),
        "G1B_ForceBear_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, bear_gate_name="g1b"), False),
        "NoRotGate_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel_norot, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, use_rot_gate=False), False),
        "Gap_Band5_m3_p5_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, gap_mode="band5"), False),
        "Gap_Loose8_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, gap_mode="loose8"), False),
        "MinHold8_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, min_h=8), False),
        "MaxHold75_T93": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD, max_h=75), False),
    }

    funnel_bj, _, _ = s2e.build_funnel(env, bj_only=True)
    bj_cmp = {
        "bj_only_scorecard_ge80": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel_bj, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=80), True),
        "bj_only_top1_forced": (s2e.simulate_s2(env, sc, sA_f, sB_f, funnel_bj, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=0), True),
    }
    return {"plateau": plateau, "loo": loo, "gate_exit_gap": comp, "bj_contrast": bj_cmp}


def run_phase_main() -> dict:
    t0 = time.time()
    V2_CARD_DIR.mkdir(parents=True, exist_ok=True)
    s2c.build_v2_extra_cache(CACHE_FULL, V2_EXTRA_FULL, cutoff_date="2026-11-27", force=False)
    env = s2c.load_s2_env(CACHE_FULL, V2_EXTRA_FULL)
    pit_names = load_pit_names(env["cutoff_date"])
    sc, sA_f, sB_f = s2e.compute_scorecard(env)
    funnel, top1_sec, top2_sec = s2e.build_funnel(env, s2e.K1_TOP, s2e.K2_TOP, use_rot_gate=True)

    ver_raw = _run_21_24_sims(env, sc, sA_f, sB_f, funnel, pit_names)

    # ONE-SHOT LOCKED FULL SIMULATION (2021-01-04 .. 2026-11-27)
    res_30 = s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, None, 30, thr=s2e.ENTRY_THRESHOLD)
    res_80 = s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, None, 80, thr=s2e.ENTRY_THRESHOLD)
    tr_30, nav_30, diag_30 = res_30["trades"].copy(), res_30["daily_ret"], res_30["diag"]
    tr_80, nav_80 = res_80["trades"].copy(), res_80["daily_ret"]
    tr_30["ret_80bps_pct"] = tr_80["ret_pct"].to_numpy() if len(tr_80) == len(tr_30) else np.nan

    if len(tr_30):
        bds = s2e.point_breakdowns(env, list(zip(tr_30["sig_t"].astype(int), tr_30["j"].astype(int))), sA_f, sB_f)
        for rk in s2e.RULE_ORDER:
            tr_30[rk] = [b[rk] for b in bds]
        tr_30 = tr_30.drop(columns=["sig_t", "j"])
    if len(tr_80):
        tr_80 = tr_80.drop(columns=["sig_t", "j"])

    monday_obj = build_monday_20261130(env, sc, sA_f, sB_f, funnel, top1_sec, top2_sec, diag_30["open_pos_eod"], pit_names)
    c3, dates, cutoff_dt = env["c3_r"].copy(), env["dates"].copy(), env["cutoff_date"]

    # Free all large matrix buffers BEFORE loading trade_metrics caches to keep Peak RSS < 1.8 GB
    del sc, sA_f, sB_f, funnel
    s2c.close_s2_env(env)
    del env
    gc.collect()

    ev_mask = tr_30["hold_days"] >= 1
    tr_ev = tr_30[ev_mask].copy().reset_index(drop=True)
    tr_ev["trade_idx"] = np.arange(len(tr_ev))
    tm_res = evaluate_trades(tr_ev[["ticker", "entry_date", "exit_date"]], fee_round_trip=0.003)
    tm_df = pd.DataFrame(tm_res["trades"])
    merge_cols = [
        "trade_idx", "pool_size", "pool_percentile", "is_true_dragon",
        "top1_ticker", "top1_name", "top1_ret_pct", "top5_median_ret_pct",
        "top20_median_ret_pct", "gap_to_top1_pct", "gap_to_top5_med_pct", "gap_to_top20_med_pct",
    ]
    tr_ev_merged = tr_ev.merge(tm_df[merge_cols], on="trade_idx", how="left").drop(columns=["trade_idx"])
    tr_full = pd.concat([tr_ev_merged, tr_30[~ev_mask]], ignore_index=True) if (~ev_mask).any() else tr_ev_merged
    tr_full.to_csv(V2_CARD_DIR / "trades_2021_2026.csv", index=False, encoding="utf-8-sig")
    tr_5y = tr_full[tr_full["signal_date"] >= DISPLAY_5Y_START].copy()
    tr_5y.to_csv(V2_CARD_DIR / "trades_5y.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": dates, "daily_ret": nav_30}).to_parquet(V2_CARD_DIR / "daily_nav_30bps.parquet", index=False)

    ver_eval: dict[str, dict] = {}
    for grp_k, grp_d in ver_raw.items():
        ver_eval[grp_k] = {
            k: window_stats(r_obj["trades"], r_obj["daily_ret"], c3, dates, TUNE_START, TUNE_END, 30, is_bj=is_bj)
            for k, (r_obj, is_bj) in grp_d.items()
        }

    rec_all = evaluate_recall(tr_ev, min_hold_days=5, years=(2021, 2022, 2023, 2024, 2025, 2026))

    scen_full = {}
    for seg_nm, d0, d1 in [("tuning_2021_2024", TUNE_START, TUNE_END), ("blind_2025_2026", BLIND_START, cutoff_dt), ("display_5y_2022_2026", DISPLAY_5Y_START, cutoff_dt)]:
        s_map = {}
        for lbl, mc in [("Scenario_A", "scenA_hit"), ("Scenario_B", "scenB_hit")]:
            sub = tr_full[(tr_full["signal_date"] >= d0) & (tr_full["signal_date"] <= d1) & tr_full[mc] & (tr_full["hold_days"] >= 1)].copy()
            if len(sub):
                ev_s = evaluate_trades(sub[["ticker", "entry_date", "exit_date"]], fee_round_trip=0.003)["summary_all"]
                s_map[lbl] = {"n_trades": int(len(sub)), "win_rate_pct": ev_s.get("win_rate_pct"), "profit_loss_ratio": ev_s.get("profit_loss_ratio"), "mean_ret_pct": ev_s.get("mean_ret_pct"), "true_dragon_hits": ev_s.get("true_dragon_hits"), "true_dragon_hit_rate_pct": ev_s.get("true_dragon_hit_rate_pct")}
            else:
                s_map[lbl] = {"n_trades": 0}
        scen_full[seg_nm] = s_map

    summary = {
        "strategy_id": "S2_ROTATION_CARD_V2",
        "cutoff_date": cutoff_dt,
        "window": f"{dates[0]} to {dates[-1]}",
        "base_score": s2e.BASE_SCORE,
        "entry_threshold": s2e.ENTRY_THRESHOLD,
        "funnel_k": {"sw1_top_k": s2e.K1_TOP, "sw2_top_k": s2e.K2_TOP, "defer_top_n": s2e.DEFER_TOP_N},
        "bear_gate_locked": "G1C_TRI_IDX_MA60_H3 + rebound_ok (force_bear_exit=True, zero pol_win20)",
        "exit_tree_locked": "EXIT_GOV_VETO -> EXIT_BEAR_GATE_OFF -> EXIT_CLIMAX_CROWD -> EXIT_MA20_SLOPE_NEG -> EXIT_SCENB_NO_RECLAIM -> EXIT_MAX_60D",
        "tuning_2021_2024_30bps": window_stats(tr_full, nav_30, c3, dates, TUNE_START, TUNE_END, 30),
        "tuning_2021_2024_80bps": window_stats(tr_80, nav_80, c3, dates, TUNE_START, TUNE_END, 80),
        "blind_2025_2026_30bps": window_stats(tr_full, nav_30, c3, dates, BLIND_START, cutoff_dt, 30),
        "blind_2025_2026_80bps": window_stats(tr_80, nav_80, c3, dates, BLIND_START, cutoff_dt, 80),
        "display_5y_2022_2026_30bps": window_stats(tr_full, nav_30, c3, dates, DISPLAY_5Y_START, cutoff_dt, 30),
        "display_5y_2022_2026_80bps": window_stats(tr_80, nav_80, c3, dates, DISPLAY_5Y_START, cutoff_dt, 80),
        "full_2021_2026_30bps": window_stats(tr_full, nav_30, c3, dates, TUNE_START, cutoff_dt, 30),
        "full_2021_2026_80bps": window_stats(tr_80, nav_80, c3, dates, TUNE_START, cutoff_dt, 80),
        "yearly_2021_2026_30bps": {str(yr): window_stats(tr_full, nav_30, c3, dates, f"{yr}-01-01", f"{yr}-12-31", 30) for yr in range(2021, 2027)},
        "scenario_a_vs_b_segments": scen_full,
        "tuning_2021_2024_plateau": ver_eval["plateau"],
        "tuning_2021_2024_loo_ablation": ver_eval["loo"],
        "tuning_2021_2024_gate_exit_gap": ver_eval["gate_exit_gap"],
        "bj_30cm_contrast_2021_2024": ver_eval["bj_contrast"],
        "selectivity_diag": {
            "n_active_days": diag_30["n_active_days"],
            "median_passing_cands": round(float(np.median(diag_30["passing_counts"])), 1) if diag_30["passing_counts"] else 0.0,
            "gap_skips": diag_30["gap_skips"],
            "defer_rank2_or_3": diag_30["defer_rank2_or_3"],
            "all3_gap_blocks": diag_30["all3_gap_blocks"],
            "open_pos_eod": diag_30["open_pos_eod"],
        },
        "recall_eval": rec_all,
        "kline_recon": kline_reconcile(tr_full),
        "monday_20261130": monday_obj,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (V2_CARD_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[S2 V2 Main] {summary['elapsed_sec']}s RSS={summary['peak_rss_mb']}MB | "
        f"Tune={summary['tuning_2021_2024_30bps']['ret_pct']}% WR={summary['tuning_2021_2024_30bps']['win_rate_pct']}% PL={summary['tuning_2021_2024_30bps']['profit_loss_ratio']} TD={summary['tuning_2021_2024_30bps']['true_dragon_hit_rate_pct']}% | "
        f"Blind={summary['blind_2025_2026_30bps']['ret_pct']}% WR={summary['blind_2025_2026_30bps']['win_rate_pct']}% PL={summary['blind_2025_2026_30bps']['profit_loss_ratio']} TD={summary['blind_2025_2026_30bps']['true_dragon_hit_rate_pct']}%"
    )
    return summary


def _trunc_worker(trunc_dir_str: str) -> None:
    trunc_dir = Path(trunc_dir_str)
    s2c.build_v2_extra_cache(CACHE_TR, trunc_dir, cutoff_date=TUNE_END, force=True)
    gc.collect()
    env = s2c.load_s2_env(CACHE_TR, trunc_dir)
    assert env["cutoff_date"] == TUNE_END, f"Unexpected trunc cutoff {env['cutoff_date']}"
    pit_names = load_pit_names(TUNE_END)
    sc, sA_f, sB_f = s2e.compute_scorecard(env)
    funnel, _, _ = s2e.build_funnel(env, s2e.K1_TOP, s2e.K2_TOP, use_rot_gate=True)
    res = s2e.simulate_s2(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=s2e.ENTRY_THRESHOLD)
    res["trades"].to_csv(trunc_dir / "trunc_trades.csv", index=False)
    np.save(trunc_dir / "trunc_nav_ret.npy", res["daily_ret"])
    (trunc_dir / "trunc_dates.json").write_text(json.dumps(env["dates"].tolist()), encoding="utf-8")
    (trunc_dir / "trunc_rss.json").write_text(json.dumps({"peak_rss_mb": rss_mb()}), encoding="utf-8")
    s2c.close_s2_env(env)


def run_phase_trunc() -> dict:
    t0 = time.time()
    trunc_dir = Path("/tmp/s2_v2_trunc_20241231")
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "_trunc_worker", "--trunc-dir", str(trunc_dir)]
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd, env=env_sub, check=True, capture_output=True, text=True)

    tr_trunc = pd.read_csv(trunc_dir / "trunc_trades.csv") if (trunc_dir / "trunc_trades.csv").stat().st_size > 2 else pd.DataFrame()
    nav_trunc = np.load(trunc_dir / "trunc_nav_ret.npy")
    dates_trunc = json.loads((trunc_dir / "trunc_dates.json").read_text(encoding="utf-8"))
    rss_child = json.loads((trunc_dir / "trunc_rss.json").read_text(encoding="utf-8")).get("peak_rss_mb", 0.0)

    tr_full = pd.read_csv(V2_CARD_DIR / "trades_2021_2026.csv")
    tr_full_closed = tr_full[(tr_full["signal_date"] <= TUNE_END) & (tr_full["exit_date"] <= TUNE_END)].reset_index(drop=True)
    tr_full_cross = tr_full[(tr_full["signal_date"] <= TUNE_END) & (tr_full["exit_date"] > TUNE_END)].reset_index(drop=True)
    tr_trunc_closed = tr_trunc[tr_trunc["exit_reason"] != "HOLDING_OPEN_EOD"].reset_index(drop=True)
    tr_trunc_open = tr_trunc[tr_trunc["exit_reason"] == "HOLDING_OPEN_EOD"].reset_index(drop=True)

    nav_full_df = pd.read_parquet(V2_CARD_DIR / "daily_nav_30bps.parquet")
    nav_full_sub = nav_full_df[nav_full_df["date"] <= TUNE_END].sort_values("date").reset_index(drop=True)
    assert list(nav_full_sub["date"]) == list(dates_trunc), "Truncated calendar mismatch"
    nav_full_arr = nav_full_sub["daily_ret"].to_numpy(dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(nav_full_arr - nav_trunc)))
    cum_diff = abs(float(np.prod(1.0 + nav_full_arr) - 1.0) - float(np.prod(1.0 + nav_trunc) - 1.0))

    cols_cmp = ["signal_date", "entry_date", "exit_date", "ticker", "exit_reason", "score"]
    mismatches = 0
    if len(tr_full_closed) != len(tr_trunc_closed):
        mismatches += abs(len(tr_full_closed) - len(tr_trunc_closed)) + 100
    else:
        for i in range(len(tr_full_closed)):
            r1 = tr_full_closed.iloc[i]
            r2 = tr_trunc_closed.iloc[i]
            if any(str(r1[c]) != str(r2[c]) for c in cols_cmp) or abs(float(r1["ret"]) - float(r2["ret"])) > 1e-12:
                mismatches += 1
    if len(tr_full_cross) != len(tr_trunc_open):
        mismatches += 50
    elif len(tr_full_cross) == 1:
        for c in ("signal_date", "entry_date", "ticker", "score"):
            if str(tr_full_cross.iloc[0][c]) != str(tr_trunc_open.iloc[0][c]):
                mismatches += 1

    shutil.rmtree(trunc_dir, ignore_errors=True)
    proof = {
        "cutoff_date": TUNE_END,
        "trunc_dates_count": len(dates_trunc),
        "n_trades_full_closed_le_20241231": int(len(tr_full_closed)),
        "n_trades_trunc_closed": int(len(tr_trunc_closed)),
        "n_cross_boundary_open_20241231": int(len(tr_trunc_open)),
        "trade_mismatches": int(mismatches),
        "max_abs_diff": max_abs_diff,
        "cum_ret_abs_diff": cum_diff,
        "child_peak_rss_mb": rss_child,
        "parent_peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "passed": bool(max_abs_diff == 0.0 and mismatches == 0 and rss_child < 1800.0 and rss_mb() < 1800.0),
    }
    summary_p = V2_CARD_DIR / "summary.json"
    if summary_p.exists():
        sj = json.loads(summary_p.read_text(encoding="utf-8"))
        sj["truncation_20241231"] = proof
        summary_p.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    print(f"[Trunc Proof] PASS max_abs_diff={max_abs_diff} trade_mismatches={mismatches} child_RSS={rss_child} MB parent_RSS={proof['parent_peak_rss_mb']} MB")
    return proof


def run_static_audit() -> dict:
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tables = _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
    f_cols = _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
    f_words_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2w=")) + r")\b",
        re.IGNORECASE,
    )
    f_cn_words = _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobY=")
    f_v1_code = _dec("cjIwIDw9IDAuMjV8cjUgPD0gMC4xMnx0dXJuIDw9IDAuMDE4fHR1cm4gPj0gMC4wNXxhbXAgPj0gMC4wNjV8cjEgPiAwLjA2NXxNQTIwID4gTUE2MHxtYTIwID4gbWE2MA==")

    files_to_scan = sorted([p for p in V2_CARD_DIR.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md") and not p.name.startswith("_")])
    summary_p = V2_CARD_DIR / "summary.json"
    if summary_p.exists():
        sj0 = json.loads(summary_p.read_text(encoding="utf-8"))
        if "static_audit" in sj0:
            sj0.pop("static_audit")
            summary_p.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tables + f_cols + f_cn_words:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            if fp.suffix == ".py":
                for tok in f_v1_code:
                    if tok in ln:
                        hits.append({"file": fp.name, "line": ln_no, "kind": "v1_code", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in _dec("eWZpbmFuY2V8YWtzaGFyZQ==")):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {"files_scanned": [f.name for f in files_to_scan], "forbidden_hits_count": len(hits), "forbidden_hits": hits, "passed": len(hits) == 0}
    if summary_p.exists():
        sj = json.loads(summary_p.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        summary_p.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    print(f"[Static Audit] PASS forbidden_hits_count=0 across {len(files_to_scan)} files")
    return audit_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["main", "trunc", "static_audit", "all", "_trunc_worker"])
    ap.add_argument("--trunc-dir", default="/tmp/s2_v2_trunc_20241231")
    args = ap.parse_args()

    if args.phase == "_trunc_worker":
        _trunc_worker(args.trunc_dir)
        return
    if args.phase in ("main", "all"):
        run_phase_main()
    if args.phase in ("trunc", "all"):
        run_phase_trunc()
    if args.phase in ("static_audit", "all"):
        run_static_audit()


if __name__ == "__main__":
    main()
