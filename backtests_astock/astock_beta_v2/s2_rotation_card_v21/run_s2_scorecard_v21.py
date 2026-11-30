#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s2_scorecard_v21.py
Strategy 2 (Sub-Sector Rotation) V2.1 Transparent Discrete Scorecard Production Engine.
Window: 2021-01-04 .. 2026-11-27 (Tune: 2021-2024 | One-Shot Blind: 2025-2026 | Display 5Y: 2022-2026).
Supports --phase {main,trunc,static_audit,all,_trunc_worker}, --truncate 2024-12-31, and --live 2026-11-27.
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

V21_DIR = Path(__file__).resolve().parent
V2_CARD_DIR = V21_DIR.parent / "s2_rotation_card"
V2_EXTRA_FULL = V2_CARD_DIR / "_cache_v2_extra"
NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin"
CACHE_FULL = NOFIN_DIR / "_cache_nofin_full"
CACHE_TR = NOFIN_DIR / "_cache_nofin_trunc_20241231"
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"

for _p in (str(V21_DIR), str(V2_CARD_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s2_v2_cache as s2c  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import s2_v21_engine as e21  # noqa: E402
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
    for sd, ed, cn in pit_map.get(c6, []):
        if sd <= on_date <= ed:
            return cn
    past = [cn for sd, _, cn in pit_map.get(c6, []) if sd <= on_date]
    return past[-1] if past else (fallback or c6)


def kline_reconcile(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {"n_trades": 0, "max_rel_err_pct": 0.0, "passed": True}
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_px: dict[tuple[str, str], tuple[float, float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "high", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, hi_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["high"], sub["close"], sub["qfq_factor"]):
                    raw_px[(str(ds_v), str(tk_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v), float(hi_v) / float(qf_v))
    pa.default_memory_pool().release_unused()
    max_rel = 0.0
    for _, r in trades_df.iterrows():
        tk = str(r["ticker"])
        eo = raw_px.get((str(r["entry_date"]), tk), (np.nan, np.nan, np.nan))[0]
        is_open = str(r["exit_reason"]) == "HOLDING_OPEN_EOD"
        xo_pair = raw_px.get((str(r["exit_date"]), tk), (np.nan, np.nan, np.nan))
        xo = xo_pair[1] if is_open else xo_pair[0]
        re1 = abs(float(r["entry_adj_px"]) - eo) / max(abs(eo), 1e-8) if np.isfinite(eo) else 999.0
        re2 = abs(float(r["exit_adj_px"]) - xo) / max(abs(xo), 1e-8) if np.isfinite(xo) else 999.0
        max_rel = max(max_rel, re1, re2)

    # Also verify adj_high.npy matches raw high / qfq_factor on entry dates
    dates_all = np.load(CACHE_FULL / "dates.npy").astype("<U10")
    tks_all = np.load(CACHE_FULL / "tickers.npy")
    d2i = {str(d): i for i, d in enumerate(dates_all)}
    t2j = {str(tk): j for j, tk in enumerate(tks_all)}
    ah_mm = np.load(CACHE_FULL / "adj_high.npy", mmap_mode="r")
    max_hi_rel = 0.0
    for _, r in trades_df.iterrows():
        ti = d2i.get(str(r["entry_date"]), -1)
        ji = t2j.get(str(r["ticker"]), -1)
        raw_hi = raw_px.get((str(r["entry_date"]), str(r["ticker"])), (np.nan, np.nan, np.nan))[2]
        if ti >= 0 and ji >= 0 and np.isfinite(raw_hi):
            max_hi_rel = max(max_hi_rel, abs(float(ah_mm[ti, ji]) - raw_hi) / max(abs(raw_hi), 1e-8))
    s2c.close_s2_env({"_mmaps": [ah_mm]})
    return {
        "n_trades": int(len(trades_df)),
        "max_rel_err_pct": round(max_rel * 100.0, 6),
        "max_adj_high_rel_err_pct": round(max_hi_rel * 100.0, 6),
        "passed": bool(max_rel <= 1e-4 and max_hi_rel <= 1e-4),
    }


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
            "mfe_summary": e21.summarize_mfe(sub),
        }

    rets = sub["ret"].to_numpy(dtype=np.float64)
    fac_ex2 = float(np.prod(1.0 + rets))
    for ti in np.argsort(-rets)[:2]:
        fac_ex2 /= max(0.05, 1.0 + float(rets[ti]))
    ex2_pct = round((fac_ex2 - 1.0) * 100.0, 2)

    sub_closed = sub[(sub["hold_days"] >= 1) & (sub["exit_reason"] != "HOLDING_OPEN_EOD")].copy()
    ev = evaluate_trades(sub_closed[["ticker", "entry_date", "exit_date"]], fee_round_trip=rt_bps / 10000.0)["summary_all"] if len(sub_closed) else {}
    wins, losses = rets[rets > 0.0], rets[rets <= 0.0]
    plr_all = round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else (999.0 if len(wins) else 0.0)
    has_open = bool((sub["exit_reason"] == "HOLDING_OPEN_EOD").any())

    return {
        "n_trades": int(len(sub)),
        "win_rate_pct": round(float(np.mean(rets > 0.0) * 100.0), 2) if has_open else ev.get("win_rate_pct"),
        "profit_loss_ratio": plr_all if has_open else ev.get("profit_loss_ratio"),
        "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2) if has_open else ev.get("mean_ret_pct"),
        "median_ret_pct": round(float(np.median(rets) * 100.0), 2) if has_open else ev.get("median_ret_pct"),
        "ret_pct": round(tot_ret, 2),
        "ex_top2_ret_pct": ex2_pct,
        "csi300_pct": round(c3_tot, 2),
        "excess_pct": round(tot_ret - c3_tot, 2),
        "mdd_pct": round(mdd, 2),
        "true_dragon_hits": ev.get("true_dragon_hits", 0),
        "true_dragon_hit_rate_pct": ev.get("true_dragon_hit_rate_pct"),
        "median_top1_ret_pct": ev.get("median_top1_ret_pct"),
        "median_top5_med_ret_pct": ev.get("median_top5_med_ret_pct"),
        "median_top20_med_ret_pct": ev.get("median_top20_med_ret_pct"),
        "median_gap_to_top1_pct": ev.get("median_gap_to_top1_pct"),
        "median_gap_to_top5_med_pct": ev.get("median_gap_to_top5_med_pct"),
        "median_gap_to_top20_med_pct": ev.get("median_gap_to_top20_med_pct"),
        "mfe_summary": e21.summarize_mfe(sub),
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
    live_date: str = "2026-11-27",
) -> dict:
    t = env["T"] - 1
    ds = str(env["dates"][t])
    assert ds == live_date, f"Expected {live_date}, got {ds}"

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

    bds_top10 = e21.point_breakdowns_v21(env, [(t, c[0]) for c in cands[:10]], sA_f, sB_f) if cands else []
    auc_map = _auction_0925_stats([c[1] for c in cands[:10]])
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True) if CNINFO_DB.exists() else None
    top10 = []
    for rk, (j, c6, sc_v, _) in enumerate(cands[:10], 1):
        cl = float(env["cr"][t, j])
        r20_v = float(env["r20"][t, j]) if np.isfinite(env["r20"][t, j]) else 0.0
        a20_yi = float(env["a20"][t, j])
        ban_pct = 0.05 if r20_v > 0.0 else 0.08
        auc_info = auc_map.get(c6, {"med_0925_amt_wan": 0.0, "last_0925_amt_wan": 0.0, "n_days": 0})
        i3_v = float(env["sw2_inst_lead3_t1"][t, j])
        rec = []
        if con_cn is not None:
            rec = con_cn.execute(
                "SELECT substr(pub_datetime_cst,1,16), title FROM notices WHERE sec_code=? AND pub_datetime_cst >= '2026-11-01' ORDER BY pub_datetime_cst DESC LIMIT 3",
                (c6,),
            ).fetchall()
        bd = bds_top10[rk - 1]
        top10.append({
            "rank": rk, "code": c6, "ticker": str(env["tickers"][j]),
            "name": lookup_pit_name(c6, ds, pit_names, str(env["tickers"][j])),
            "sw1": env["sw1_names"][int(env["sw1"][t, j])],
            "sw2": env["sw2_names"][int(env["sw2"][t, j])],
            "score": sc_v, "passes_threshold": bool(sc_v >= e21.ENTRY_THRESHOLD),
            "scenario": "A_趋势重启" if sA_f[t, j] else ("B_深洗反攻" if sB_f[t, j] else "中性"),
            "sw2_inst_lead3_t1": round(i3_v, 3) if np.isfinite(i3_v) else None,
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

    all_passing = int(np.sum(sc[t, c_idx] >= e21.ENTRY_THRESHOLD)) if len(c_idx) > 0 else 0
    passing = [x for x in top10 if x["passes_threshold"]]
    if open_pos_eod is not None:
        action = f"持仓续持 {open_pos_eod['ticker']} (浮盈{open_pos_eod['floating_ret_pct']:+.2f}%)" if not open_pos_eod["pending_exit"] else f"持仓次日竞价卖出 {open_pos_eod['ticker']} ({open_pos_eod['pending_reason']})"
    elif not g1c_on:
        action = "空仓观望 (G1C 熊市开关关闭)"
    elif not reb_on:
        action = "空仓观望 (大盘未确认反弹启动)"
    elif not passing:
        action = f"空仓观望 (漏斗内无人达到 {e21.ENTRY_THRESHOLD} 分入场门槛)"
    else:
        p0 = passing[0]
        action = f"准备开仓第 1 顺位 {p0['ticker']} {p0['name']} (得分 {p0['score']}, 红线 <= +{p0['ban_chase_pct']}%)"

    return {
        "signal_date": live_date.replace("-", "/"), "execution_date": "2026/11/30",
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
        "passing_threshold_count": all_passing,
        "open_pos_eod": open_pos_eod,
        "top10_candidates": top10,
    }


def _write_monday_md(mon: dict) -> None:
    eg = mon["env_gate"]
    rows_html = []
    for c in mon["top10_candidates"]:
        bd = c["breakdown"]
        pass_tag = "达标" if c["passes_threshold"] else "未达标"
        i3_s = f"{c['sw2_inst_lead3_t1']:+.2f}" if c["sw2_inst_lead3_t1"] is not None else "缺"
        rows_html.append(
            f"<tr><td>{c['rank']}</td><td><code>{c['ticker']} {c['name']}</code></td><td>{c['sw1']}/{c['sw2']}</td>"
            f"<td><b>{c['score']}</b> ({pass_tag})</td><td>{c['scenario']}</td><td>{i3_s}</td><td>{c['close_1127']:.2f}</td>"
            f"<td>&gt;{c['ban_chase_px']:.2f} (+{c['ban_chase_pct']:.0f}%)</td>"
            f"<td>{c['auction_single_order_cap_wan']:.1f}万 / {c['daily_position_cap_wan']:.0f}万</td>"
            f"<td>{bd['R1_cycle']:+d}</td><td>{bd['R2_brk_vol']:+d}</td><td>{bd['R3_ignite']:+d}</td>"
            f"<td>{bd['R4_broker']:+d}</td><td>{bd['R5_fund']:+d}</td><td>{bd['R6_sw2_cap_turn']:+d}</td>"
            f"<td>{bd['R7_inst_theme']:+d}</td><td>{bd['R8_scen_tag']:+d}</td><td>{bd['R9_xq_gb']:+d}</td>"
            f"<td>{bd['R10_lhb_climax']:+d}</td><td>{bd['R11_sec_heat']:+d}</td><td>{bd['R12_pm_crowd']:+d}</td></tr>"
        )

    notices_md = []
    for c in mon["top10_candidates"][:5]:
        n_txt = "；".join(f"{n['dt']} {n['title']}" for n in c["recent_notices"]) if c["recent_notices"] else "近一月无公告记录"
        notices_md.append(
            f"{c['rank']}. **`{c['ticker']} {c['name']}`**（{c['score']} 分，{c['scenario']}）：20 日均额 `{c['amt20_yi']:.2f} 亿`，`09:25` 中位量 `{c['auction_0925_med_wan']:.1f} 万`，{n_txt}。"
        )

    top1_str = mon["top10_candidates"][0] if mon["top10_candidates"] else None
    top1_desc = f"第 1 名 `{top1_str['ticker']} {top1_str['name']}`（`{top1_str['score']}` 分）" if top1_str else "无候选"
    md = "\n".join([
        "# 周一 2026/11/30 策略 2「细分轮动」V2.1 实盘操作卡",
        "",
        f"**总结论：截至 `{mon['signal_date']}` 收盘，三大指数均未站稳 `MA60`（`g1c_on = {eg['g1c_on']}`），虽然后台轮动漏斗（`SW1` 前 3：`{'、'.join(mon['top_sw1'])}`；`SW2` 前 3：`{'、'.join(mon['top_sw2'])}`）内共有 `{mon['funnel_count']}` 只合规股、其中 `{mon['passing_threshold_count']}` 只达到 `>= {e21.ENTRY_THRESHOLD}` 分门槛（{top1_desc}），但策略 2 V2.1 严格执行「`{mon['action_conclusion']}`」，绝不逆熊市开关强行开仓。**",
        "",
        "## 一、环境闸与四级容量漏斗状态（`2026/11/27` 盘后）",
        "",
        "<table>",
        "<tr><th>检查层级</th><th>2026/11/27 实测状态</th><th>是否放行</th></tr>",
        f"<tr><td><b>宏观熊市开关（<code>G1C</code>，仅控制开仓）</b></td><td>沪深 300 <code>&gt; MA60</code> = <code>{eg['csi300_above_ma60']}</code>；创业板指 <code>&gt; MA60</code> = <code>{eg['chinext_above_ma60']}</code>；中证 1000 <code>&gt; MA60</code> = <code>{eg['csi1000_above_ma60']}</code>；3 日滞后确认 <code>g1c_on</code> = <code>{eg['g1c_on']}</code></td><td><b>{'放行' if eg['g1c_on'] else '拦截（空仓不开新仓）'}</b></td></tr>",
        f"<tr><td>反弹启动确认（<code>rebound_ok</code>）</td><td>沪深 300 <code>&gt; MA10</code> = <code>{eg['csi300_above_ma10']}</code>；中证 1000 <code>&gt; MA10</code> = <code>{eg['csi1000_above_ma10']}</code></td><td>{'满足' if eg['rebound_ok'] else '未满足'}</td></tr>",
        f"<tr><td>二级主线漏斗（<code>SW1 前 3 → SW2 前 3</code>）</td><td><code>SW1</code> 前 3：<b>{'、'.join(mon['top_sw1'])}</b>；<code>SW2</code> 前 3：<b>{'、'.join(mon['top_sw2'])}</b>；漏斗合规标的 <code>{mon['funnel_count']}</code> 只，过 <code>&gt;= {e21.ENTRY_THRESHOLD}</code> 分门槛 <code>{mon['passing_threshold_count']}</code> 只；在持仓位 <code>{'无（空仓）' if mon['open_pos_eod'] is None else mon['open_pos_eod']['ticker']}</code></td><td>受制于宏观开关仅作盘后备选排序</td></tr>",
        "</table>",
        "",
        f"## 二、无视宏观开关的漏斗前 10 名打分明细（底分 `60`，门槛 `>= {e21.ENTRY_THRESHOLD}`）",
        "",
        "<table>",
        "<tr><th>排名</th><th>代码与名称</th><th>申万行业</th><th>总分</th><th>情境</th><th>三层先手t1</th><th>11/27收盘</th><th>09:25红线</th><th>单笔/日拆单上限</th><th>R1</th><th>R2</th><th>R3</th><th>R4</th><th>R5</th><th>R6</th><th>R7</th><th>R8</th><th>R9</th><th>R10</th><th>R11</th><th>R12</th></tr>",
        *rows_html,
        "</table>",
        "",
        "## 三、前 5 名公告核验（`cninfo_notices_5y_pit.db?mode=ro`）",
        "",
        *notices_md,
        "",
    ])
    (V21_DIR / "monday_20261130.md").write_text(md, encoding="utf-8")


def _run_21_24_ablations(env: dict, pit_names: dict) -> tuple[pd.DataFrame, dict]:
    """Run strictly 2021-2024 ablations, threshold plateau, and 12-rule LOO sequentially to keep RSS < 1.8 GB."""
    def _run_v2_variant(force_bear: bool) -> dict:
        env_v2 = dict(env)
        env_v2["h_lead"] = env["h_lead_v2_raw"]
        env_v2["sw2_el"] = env["sw2_el_v2_raw"]
        env_v2["k_streak"] = env["k_streak_v2_raw"]
        env_v2["sw2_streak"] = env["sw2_streak_v2_raw"]
        sc_2, sA_2, sB_2 = s2e.compute_scorecard(env_v2)
        fnl_2, _, _ = s2e.build_funnel(env_v2, s2e.K1_TOP, s2e.K2_TOP, use_rot_gate=True)
        res = s2e.simulate_s2(env_v2, sc_2, sA_2, sB_2, fnl_2, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=93, force_bear_exit=force_bear)
        res["trades"] = e21.compute_mfe_columns(env, res["trades"])
        del sc_2, sA_2, sB_2, fnl_2
        gc.collect()
        return res

    results_list = [
        ("V2_BASE", "V2基准(熊市关机强平+旧先手+KPL加分+T93)", _run_v2_variant(True)),
        ("FIX1_BEAR_ENTRY_ONLY", "FIX1: 熊市开关仅停开仓(不强平持仓)", _run_v2_variant(False)),
    ]
    for k_raw in ("h_lead_v2_raw", "sw2_el_v2_raw", "k_streak_v2_raw", "sw2_streak_v2_raw"):
        env.pop(k_raw, None)
    gc.collect()

    fnl_v21, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    sc_fix2, sA_fix2, sB_fix2 = e21.compute_scorecard_v21(env, require_sb_inst_floor=True, no_kpl_bonus=False, balanced_sb=False)
    results_list.append(("FIX2_INST_LEAD_FLOOR", "FIX2: FIX1+严格t1先手与连霸+情境B非负先手", e21.simulate_s2_v21(env, sc_fix2, sA_fix2, sB_fix2, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=93, force_bear_exit=False, be_peak_ret=None)))
    results_list.append(("FIX3_BREAKEVEN_GUARD", "FIX3: FIX2+大涨后保本防线(峰值>=17%护成本+0.5%)", e21.simulate_s2_v21(env, sc_fix2, sA_fix2, sB_fix2, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=93, force_bear_exit=False, be_peak_ret=e21.BREAKEVEN_PEAK_RET)))
    del sc_fix2, sA_fix2, sB_fix2
    gc.collect()

    sc_v21, sA_v21, sB_v21 = e21.compute_scorecard_v21(env, require_sb_inst_floor=True, no_kpl_bonus=True, balanced_sb=True)
    results_list.extend([
        ("FIX4_SCORE_THRESHOLD_AND_SIMPLICITY", "FIX4(V2.1锁定): 删KPL奖赏+B降权(5+4)+门槛95+保本17%", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=95, force_bear_exit=False, be_peak_ret=e21.BREAKEVEN_PEAK_RET)),
        ("CONTRAST_V21_NOBE", "对照: V2.1锁定入场无保本防线", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=95, force_bear_exit=False, be_peak_ret=None)),
        ("CONTRAST_V21_BE15", "对照: V2.1保本阈值15%", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=95, force_bear_exit=False, be_peak_ret=0.15)),
        ("CONTRAST_V21_BE16", "对照: V2.1保本阈值16%", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=95, force_bear_exit=False, be_peak_ret=0.16)),
        ("CONTRAST_V21_BE18", "对照: V2.1保本阈值18%", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=95, force_bear_exit=False, be_peak_ret=0.18)),
        ("CONTRAST_V21_T94", "对照: V2.1高原阈值T94", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=94, force_bear_exit=False, be_peak_ret=e21.BREAKEVEN_PEAK_RET)),
        ("CONTRAST_V21_T96", "对照: V2.1高原阈值T96", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=96, force_bear_exit=False, be_peak_ret=e21.BREAKEVEN_PEAK_RET)),
        ("CONTRAST_V21_G1B", "对照: 双指数熊市开关G1B仅停开仓", e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=95, bear_gate_name="g1b", force_bear_exit=False, be_peak_ret=e21.BREAKEVEN_PEAK_RET)),
    ])

    plateau_raw = {}
    for th in range(91, 98):
        plateau_raw[f"T{th}"] = e21.simulate_s2_v21(env, sc_v21, sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=th)

    loo_raw = {}
    for rk in e21.RULE_ORDER:
        arr = e21.compute_single_rule_v21(env, rk, sA_v21, sB_v21)
        loo_raw[f"DROP_{rk}"] = e21.simulate_s2_v21(env, (sc_v21 - arr).astype(np.int16), sA_v21, sB_v21, fnl_v21, pit_names, lookup_pit_name, TUNE_START, TUNE_END, 30, thr=e21.ENTRY_THRESHOLD)
        del arr

    dates_tr = env["dates"].copy()
    c3_tr = env["c3_r"].copy()
    del sc_v21, sA_v21, sB_v21, fnl_v21
    c21.close_s2_v21_env(env)
    gc.collect()

    abl_rows = []
    for step_id, desc, r_obj in results_list:
        st = window_stats(r_obj["trades"], r_obj["daily_ret"], c3_tr, dates_tr, TUNE_START, TUNE_END, 30)
        ms = st["mfe_summary"]
        abl_rows.append({
            "step": step_id, "description": desc,
            "n_trades": st["n_trades"], "win_rate_pct": st["win_rate_pct"],
            "profit_loss_ratio": st["profit_loss_ratio"],
            "true_dragon_hit_rate_pct": st["true_dragon_hit_rate_pct"],
            "ret_pct": st["ret_pct"], "ex_top2_ret_pct": st["ex_top2_ret_pct"],
            "excess_pct": st["excess_pct"], "mdd_pct": st["mdd_pct"],
            "mfe40_ge40_pct": ms["mfe40_ge40_pct"], "mfe60_ge40_pct": ms["mfe60_ge40_pct"],
            "mfe60_ge40_vol2x_pct": ms["mfe60_ge40_vol2x_pct"], "mfe40_ge20_pct": ms["mfe40_ge20_pct"],
            "flop20_lt5_pct": ms["flop20_lt5_pct"], "med_mfe40_pct": ms["med_mfe40_pct"], "med_mfe60_pct": ms["med_mfe60_pct"],
        })
    df_abl = pd.DataFrame(abl_rows)
    plateau = {k: window_stats(r_p["trades"], r_p["daily_ret"], c3_tr, dates_tr, TUNE_START, TUNE_END, 30) for k, r_p in plateau_raw.items()}
    loo = {k: window_stats(r_l["trades"], r_l["daily_ret"], c3_tr, dates_tr, TUNE_START, TUNE_END, 30) for k, r_l in loo_raw.items()}
    return df_abl, {"plateau": plateau, "loo": loo, "abl_worker_rss_mb": rss_mb()}


def _abl_worker(abl_dir_str: str) -> None:
    abl_dir = Path(abl_dir_str)
    c21.build_v21_trunc_caches(CACHE_TR, abl_dir, cutoff_date=TUNE_END)
    gc.collect()
    env_tr = c21.load_s2_v21_env(CACHE_TR, abl_dir, cutoff_date=TUNE_END, keep_v2_raw=True)
    pit_tr = load_pit_names(TUNE_END)
    df_abl, abl_meta = _run_21_24_ablations(env_tr, pit_tr)
    df_abl.to_csv(V21_DIR / "ablation_2021_2024.csv", index=False, encoding="utf-8-sig")
    (abl_dir / "abl_meta.json").write_text(json.dumps(abl_meta, ensure_ascii=False), encoding="utf-8")


def run_phase_main(live_date: str = "2026-11-27") -> dict:
    t0 = time.time()
    V21_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Strictly 2021-2024 ONLY design/ablation in isolated child subprocess (keeps Peak RSS < 1.8 GB)
    abl_dir = Path("/tmp/s2_v21_abl_tr")
    if abl_dir.exists():
        shutil.rmtree(abl_dir)
    abl_dir.mkdir(parents=True, exist_ok=True)
    cmd_abl = [sys.executable, str(Path(__file__).resolve()), "--phase", "_abl_worker", "--trunc-dir", str(abl_dir)]
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd_abl, env=env_sub, check=True, capture_output=True, text=True)
    df_abl = pd.read_csv(V21_DIR / "ablation_2021_2024.csv")
    abl_meta = json.loads((abl_dir / "abl_meta.json").read_text(encoding="utf-8"))
    shutil.rmtree(abl_dir, ignore_errors=True)

    # 2. ONE-SHOT LOCKED FULL SIMULATION (2021-01-04 .. live_date)
    s2c.build_v2_extra_cache(CACHE_FULL, V2_EXTRA_FULL, cutoff_date=live_date, force=False)
    env = c21.load_s2_v21_env(CACHE_FULL, V2_EXTRA_FULL, cutoff_date=live_date)
    pit_names = load_pit_names(env["cutoff_date"])
    sc, sA_f, sB_f = e21.compute_scorecard_v21(env)
    funnel, top1_sec, top2_sec = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)

    res_30 = e21.simulate_s2_v21(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, None, 30)
    res_80 = e21.simulate_s2_v21(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, None, 80)
    tr_30, nav_30, diag_30 = res_30["trades"].copy(), res_30["daily_ret"], res_30["diag"]
    tr_80, nav_80 = res_80["trades"].copy(), res_80["daily_ret"]
    tr_30["ret_80bps_pct"] = tr_80["ret_pct"].to_numpy() if len(tr_80) == len(tr_30) else np.nan

    if len(tr_30):
        bds = e21.point_breakdowns_v21(env, list(zip(tr_30["sig_t"].astype(int), tr_30["j"].astype(int))), sA_f, sB_f)
        for rk in e21.RULE_ORDER:
            tr_30[rk] = [b[rk] for b in bds]
        tr_30 = tr_30.drop(columns=["sig_t", "j"])
    if len(tr_80):
        tr_80 = tr_80.drop(columns=["sig_t", "j"])

    monday_obj = build_monday_20261130(env, sc, sA_f, sB_f, funnel, top1_sec, top2_sec, diag_30["open_pos_eod"], pit_names, live_date=live_date)
    _write_monday_md(monday_obj)
    c3, dates, cutoff_dt = env["c3_r"].copy(), env["dates"].copy(), env["cutoff_date"]

    del sc, sA_f, sB_f, funnel
    c21.close_s2_v21_env(env)
    del env
    gc.collect()

    closed_mask = (tr_30["hold_days"] >= 1) & (tr_30["exit_reason"] != "HOLDING_OPEN_EOD")
    tr_ev = tr_30[closed_mask].copy().reset_index(drop=True)
    merge_cols = [
        "trade_idx", "pool_size", "pool_percentile", "is_true_dragon",
        "top1_ticker", "top1_name", "top1_ret_pct", "top5_median_ret_pct",
        "top20_median_ret_pct", "gap_to_top1_pct", "gap_to_top5_med_pct", "gap_to_top20_med_pct",
    ]
    if len(tr_ev):
        tr_ev["trade_idx"] = np.arange(len(tr_ev))
        tm_df = pd.DataFrame(evaluate_trades(tr_ev[["ticker", "entry_date", "exit_date"]], fee_round_trip=0.003)["trades"])
        tr_ev_merged = tr_ev.merge(tm_df[merge_cols], on="trade_idx", how="left").drop(columns=["trade_idx"])
        tr_full = pd.concat([tr_ev_merged, tr_30[~closed_mask]], ignore_index=True).sort_values("entry_date").reset_index(drop=True) if (~closed_mask).any() else tr_ev_merged
    else:
        tr_full = tr_30.copy()

    tr_full.to_csv(V21_DIR / "trades_2021_2026.csv", index=False, encoding="utf-8-sig")
    tr_full[tr_full["signal_date"] >= DISPLAY_5Y_START].to_csv(V21_DIR / "trades_5y.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": dates, "daily_ret": nav_30}).to_parquet(V21_DIR / "daily_nav_30bps.parquet", index=False)

    rec_all = evaluate_recall(tr_ev, min_hold_days=5, years=(2021, 2022, 2023, 2024, 2025, 2026))
    scen_full = {}
    for seg_nm, d0, d1 in [("tuning_2021_2024", TUNE_START, TUNE_END), ("blind_2025_2026", BLIND_START, cutoff_dt), ("display_5y_2022_2026", DISPLAY_5Y_START, cutoff_dt)]:
        s_map = {}
        for lbl, mc in [("Scenario_A", "scenA_hit"), ("Scenario_B", "scenB_hit")]:
            sub = tr_full[(tr_full["signal_date"] >= d0) & (tr_full["signal_date"] <= d1) & tr_full[mc]].copy()
            sub_c = sub[(sub["hold_days"] >= 1) & (sub["exit_reason"] != "HOLDING_OPEN_EOD")]
            if len(sub):
                ev_s = evaluate_trades(sub_c[["ticker", "entry_date", "exit_date"]], fee_round_trip=0.003)["summary_all"] if len(sub_c) else {}
                s_map[lbl] = {
                    "n_trades": int(len(sub)), "win_rate_pct": ev_s.get("win_rate_pct"),
                    "profit_loss_ratio": ev_s.get("profit_loss_ratio"), "mean_ret_pct": ev_s.get("mean_ret_pct"),
                    "true_dragon_hits": ev_s.get("true_dragon_hits"), "true_dragon_hit_rate_pct": ev_s.get("true_dragon_hit_rate_pct"),
                    "mfe_summary": e21.summarize_mfe(sub),
                }
            else:
                s_map[lbl] = {"n_trades": 0, "mfe_summary": e21.summarize_mfe(sub)}
        scen_full[seg_nm] = s_map

    summary = {
        "strategy_id": "S2_ROTATION_CARD_V21",
        "cutoff_date": cutoff_dt,
        "window": f"{dates[0]} to {dates[-1]}",
        "base_score": e21.BASE_SCORE,
        "entry_threshold": e21.ENTRY_THRESHOLD,
        "funnel_k": {"sw1_top_k": e21.K1_TOP, "sw2_top_k": e21.K2_TOP, "defer_top_n": e21.DEFER_TOP_N},
        "bear_gate_locked": "G1C_TRI_IDX_MA60_H3 + rebound_ok (entry_only=True, force_bear_exit=False, zero pol_win20)",
        "exit_tree_locked": "EXIT_GOV_VETO -> EXIT_PROFIT_BREAKEVEN(peak>=17%->+0.5%) -> EXIT_CLIMAX_CROWD -> EXIT_MA20_SLOPE_NEG -> EXIT_SCENB_NO_RECLAIM -> EXIT_MAX_60D",
        "tuning_2021_2024_30bps": window_stats(tr_full, nav_30, c3, dates, TUNE_START, TUNE_END, 30),
        "tuning_2021_2024_80bps": window_stats(tr_80, nav_80, c3, dates, TUNE_START, TUNE_END, 80),
        "blind_2025_2026_30bps": window_stats(tr_full, nav_30, c3, dates, BLIND_START, cutoff_dt, 30),
        "blind_2025_2026_80bps": window_stats(tr_80, nav_80, c3, dates, BLIND_START, cutoff_dt, 80),
        "display_5y_2022_2026_30bps": window_stats(tr_full, nav_30, c3, dates, DISPLAY_5Y_START, cutoff_dt, 30),
        "display_5y_2022_2026_80bps": window_stats(tr_80, nav_80, c3, dates, DISPLAY_5Y_START, cutoff_dt, 80),
        "full_2021_2026_30bps": window_stats(tr_full, nav_30, c3, dates, TUNE_START, cutoff_dt, 30),
        "full_2021_2026_80bps": window_stats(tr_80, nav_80, c3, dates, TUNE_START, cutoff_dt, 80),
        "yearly_breakdown": {str(yr): window_stats(tr_full, nav_30, c3, dates, f"{yr}-01-01", f"{yr}-12-31", 30) for yr in range(2021, 2027)},
        "mfe_summary": {
            "tuning_2021_2024": e21.summarize_mfe(tr_full[(tr_full["signal_date"] >= TUNE_START) & (tr_full["signal_date"] <= TUNE_END)]),
            "blind_2025_2026": e21.summarize_mfe(tr_full[(tr_full["signal_date"] >= BLIND_START) & (tr_full["signal_date"] <= cutoff_dt)]),
            "display_5y_2022_2026": e21.summarize_mfe(tr_full[tr_full["signal_date"] >= DISPLAY_5Y_START]),
            "full_2021_2026": e21.summarize_mfe(tr_full),
        },
        "scenario_a_vs_b_segments": scen_full,
        "ablation_2021_2024": df_abl.to_dict(orient="records"),
        "tuning_2021_2024_plateau": abl_meta["plateau"],
        "tuning_2021_2024_loo_ablation": abl_meta["loo"],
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
    (V21_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    t_m, b_m = summary["tuning_2021_2024_30bps"], summary["blind_2025_2026_30bps"]
    print(
        f"[S2 V2.1 Main] {summary['elapsed_sec']}s RSS={summary['peak_rss_mb']}MB | "
        f"Tune={t_m['ret_pct']}% WR={t_m['win_rate_pct']}% PL={t_m['profit_loss_ratio']} M60>=40={t_m['mfe_summary']['mfe60_ge40_pct']}% | "
        f"Blind={b_m['ret_pct']}% WR={b_m['win_rate_pct']}% PL={b_m['profit_loss_ratio']} M60>=40={b_m['mfe_summary']['mfe60_ge40_pct']}%"
    )
    return summary


def _trunc_worker(trunc_dir_str: str, cutoff_date: str) -> None:
    trunc_dir = Path(trunc_dir_str)
    c21.build_v21_trunc_caches(CACHE_TR, trunc_dir, cutoff_date=cutoff_date)
    gc.collect()
    env = c21.load_s2_v21_env(CACHE_TR, trunc_dir, cutoff_date=cutoff_date)
    assert env["cutoff_date"] == cutoff_date, f"Unexpected trunc cutoff {env['cutoff_date']}"
    pit_names = load_pit_names(cutoff_date)
    sc, sA_f, sB_f = e21.compute_scorecard_v21(env)
    funnel, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    res = e21.simulate_s2_v21(env, sc, sA_f, sB_f, funnel, pit_names, lookup_pit_name, TUNE_START, cutoff_date, 30)
    res["trades"].to_csv(trunc_dir / "trunc_trades.csv", index=False)
    np.save(trunc_dir / "trunc_nav_ret.npy", res["daily_ret"])
    (trunc_dir / "trunc_dates.json").write_text(json.dumps(env["dates"].tolist()), encoding="utf-8")
    (trunc_dir / "trunc_rss.json").write_text(json.dumps({"peak_rss_mb": rss_mb()}), encoding="utf-8")
    c21.close_s2_v21_env(env)


def run_phase_trunc(cutoff_date: str = TUNE_END) -> dict:
    t0 = time.time()
    trunc_dir = Path("/tmp/s2_v21_trunc_20241231")
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "_trunc_worker", "--trunc-dir", str(trunc_dir), "--truncate", cutoff_date]
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd, env=env_sub, check=True, capture_output=True, text=True)

    tr_trunc = pd.read_csv(trunc_dir / "trunc_trades.csv") if (trunc_dir / "trunc_trades.csv").stat().st_size > 2 else pd.DataFrame()
    nav_trunc = np.load(trunc_dir / "trunc_nav_ret.npy")
    dates_trunc = json.loads((trunc_dir / "trunc_dates.json").read_text(encoding="utf-8"))
    rss_child = json.loads((trunc_dir / "trunc_rss.json").read_text(encoding="utf-8")).get("peak_rss_mb", 0.0)

    tr_full = pd.read_csv(V21_DIR / "trades_2021_2026.csv")
    tr_full_closed = tr_full[(tr_full["signal_date"] <= cutoff_date) & (tr_full["exit_date"] <= cutoff_date)].reset_index(drop=True)
    tr_full_cross = tr_full[(tr_full["signal_date"] <= cutoff_date) & (tr_full["exit_date"] > cutoff_date)].reset_index(drop=True)
    tr_trunc_closed = tr_trunc[tr_trunc["exit_reason"] != "HOLDING_OPEN_EOD"].reset_index(drop=True)
    tr_trunc_open = tr_trunc[tr_trunc["exit_reason"] == "HOLDING_OPEN_EOD"].reset_index(drop=True)

    nav_full_df = pd.read_parquet(V21_DIR / "daily_nav_30bps.parquet")
    nav_full_sub = nav_full_df[nav_full_df["date"] <= cutoff_date].sort_values("date").reset_index(drop=True)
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
            r1, r2 = tr_full_closed.iloc[i], tr_trunc_closed.iloc[i]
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
        "cutoff_date": cutoff_date,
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
    summary_p = V21_DIR / "summary.json"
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

    files_to_scan = sorted([p for p in V21_DIR.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md") and not p.name.startswith("_")])
    summary_p = V21_DIR / "summary.json"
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
    ap.add_argument("--phase", default=None, choices=["main", "trunc", "static_audit", "all", "_trunc_worker", "_abl_worker"])
    ap.add_argument("--truncate", default=None, help="Run/verify causal truncation up to cutoff YYYY-MM-DD (e.g. 2024-12-31).")
    ap.add_argument("--live", default=None, help="Run live pipeline up to cutoff YYYY-MM-DD (e.g. 2026-11-27).")
    ap.add_argument("--trunc-dir", default="/tmp/s2_v21_trunc_20241231")
    args = ap.parse_args()

    live_dt = args.live or "2026-11-27"
    trunc_dt = args.truncate or TUNE_END

    if args.phase == "_trunc_worker":
        _trunc_worker(args.trunc_dir, trunc_dt)
        return
    if args.phase == "_abl_worker":
        _abl_worker(args.trunc_dir)
        return

    if args.phase is None:
        if args.truncate and not args.live:
            if not (V21_DIR / "trades_2021_2026.csv").exists():
                run_phase_main(live_dt)
            run_phase_trunc(trunc_dt)
            run_static_audit()
            return
        phase = "all"
    else:
        phase = args.phase

    if phase in ("main", "all"):
        run_phase_main(live_dt)
    if phase in ("trunc", "all"):
        run_phase_trunc(trunc_dt)
    if phase in ("static_audit", "all"):
        run_static_audit()


if __name__ == "__main__":
    main()
