#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strictly PIT anti-correlation & bellwether radar aligned to l3_core_pools_latest.json."""
from __future__ import annotations

import datetime as dt_mod
import gc
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L3_POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
A_DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
LEDGER_JSONL = Path(__file__).resolve().parent / "daily_picks_ledger.jsonl"


def load_taxonomy() -> tuple[dict[str, list[str]], dict[str, str], dict[str, list[str]], dict[str, str], dict[str, list[str]]]:
    raw = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    groups = raw["groups"]
    l1_segs = raw["l1_segments"]
    l1_to_g = {l1: g for g, l1s in groups.items() for l1 in l1s}
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in l1_segs.values() for s in segs}
    seg_to_grp = {s["seg"]: l1_to_g[l1] for l1, segs in l1_segs.items() for s in segs}
    grp_to_codes = {g: sorted({str(c)[:6] for l1 in l1s for s in l1_segs[l1] for c in s["codes"]}) for g, l1s in groups.items()}
    return groups, l1_to_g, seg_to_codes, seg_to_grp, grp_to_codes


def load_daily_matrices(start_date: str = "2026-06-01") -> dict[str, Any]:
    groups, l1_to_g, seg_to_codes, seg_to_grp, grp_to_codes = load_taxonomy()
    start_dt = dt_mod.datetime.fromisoformat(start_date)
    pl_df = (
        pl.scan_parquet(A_DAILY_PQ)
        .select(["ticker", "date", "open", "high", "close", "amount"])
        .filter(pl.col("date") >= pl.lit(start_dt))
        .with_columns(pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"))
        .sort(["code", "date"])
        .with_columns([
            pl.col("close").shift(1).over("code").alias("_prev_c"),
            pl.col("amount").rolling_mean(window_size=20, min_samples=20).shift(1).over("code").alias("amt20"),
            (pl.col("close").shift(1).over("code") / pl.col("close").shift(21).over("code") - 1.0).alias("r20_prev"),
        ])
        .with_columns([
            (pl.col("close") / pl.col("_prev_c") - 1.0).alias("ret"),
            (pl.col("open") / pl.col("_prev_c") - 1.0).alias("open_ret"),
            (pl.col("amount") / pl.col("amt20")).alias("vr20"),
        ])
        .with_columns([
            ((pl.col("ret") >= 0.095) & (pl.col("close") >= pl.col("high") * 0.999)).fill_null(False).alias("zt"),
            pl.col("ret").shift(1).over("code").alias("prev_ret"),
        ])
        .with_columns([
            pl.col("zt").cast(pl.Float64).shift(1).rolling_sum(window_size=20, min_samples=20).over("code").alias("zt_prev20"),
            ((pl.col("ret") >= 0.045) & (pl.col("vr20") >= 1.5) & (pl.col("prev_ret") <= -0.015)).fill_null(False).alias("repack"),
        ])
        .select(["date", "code", "ret", "open_ret", "vr20", "amt20", "r20_prev", "zt", "zt_prev20", "prev_ret", "repack", "amount"])
        .collect(engine="streaming")
    )
    mkt_amt_df = pl_df.group_by("date").agg(pl.col("amount").sum().alias("mkt_amt")).sort("date")
    dates_u = pd.DatetimeIndex(pl_df["date"].unique().sort().to_list(), name="date")
    mkt_amt_s = pd.Series(mkt_amt_df["mkt_amt"].to_numpy().astype(np.float64, copy=False), index=pd.DatetimeIndex(mkt_amt_df["date"].to_list())).reindex(dates_u)
    mkt_vr_s = mkt_amt_s / mkt_amt_s.rolling(20, min_periods=20).mean().shift(1).replace(0, np.nan)
    mkt_amt_t_s = mkt_amt_s / 1e12
    del mkt_amt_df, mkt_amt_s
    codes_u = pd.Index(pl_df["code"].unique().sort().to_list(), name="code")
    ti = dates_u.get_indexer(pl_df["date"].to_numpy())
    ci = codes_u.get_indexer(pl_df["code"].to_numpy())
    T, N = len(dates_u), len(codes_u)

    def _scatter_f64(src: pl.DataFrame, col: str, r_idx: np.ndarray, c_idx: np.ndarray, fill: float = np.nan) -> pd.DataFrame:
        arr = np.full((T, N), fill, dtype=np.float64)
        vals = src[col].to_numpy(writable=False).astype(np.float64, copy=False)
        arr[r_idx, c_idx] = vals
        return pd.DataFrame(arr, index=dates_u, columns=codes_u)

    def _scatter_bool(src: pl.DataFrame, col: str, r_idx: np.ndarray, c_idx: np.ndarray) -> pd.DataFrame:
        arr = np.zeros((T, N), dtype=bool)
        vals = src[col].fill_null(False).to_numpy(writable=False).astype(bool, copy=False)
        arr[r_idx, c_idx] = vals
        return pd.DataFrame(arr, index=dates_u, columns=codes_u)

    piv_r = _scatter_f64(pl_df, "ret", ti, ci)
    piv_or = _scatter_f64(pl_df, "open_ret", ti, ci)
    piv_vr = _scatter_f64(pl_df, "vr20", ti, ci)
    piv_a20 = _scatter_f64(pl_df, "amt20", ti, ci)
    piv_r20 = _scatter_f64(pl_df, "r20_prev", ti, ci)
    piv_zt = _scatter_bool(pl_df, "zt", ti, ci)
    piv_zt20 = _scatter_f64(pl_df, "zt_prev20", ti, ci, fill=0.0).fillna(0.0)
    piv_pr = _scatter_f64(pl_df, "prev_ret", ti, ci)
    piv_rp = _scatter_bool(pl_df, "repack", ti, ci)
    del pl_df, ti, ci
    gc.collect()

    all_a_r = piv_r.mean(axis=1)
    grp_r = pd.DataFrame({g: piv_r[[c for c in cs if c in piv_r.columns]].mean(axis=1) for g, cs in grp_to_codes.items()})
    grp_ex = grp_r.sub(all_a_r, axis=0)
    l3_r = pd.DataFrame({s: piv_r[[c for c in cs if c in piv_r.columns]].mean(axis=1) for s, cs in seg_to_codes.items() if any(c in piv_r.columns for c in cs)})
    piv_oc = (1.0 + piv_r) / (1.0 + piv_or) - 1.0
    l3_oc = pd.DataFrame({s: piv_oc[[c for c in cs if c in piv_oc.columns]].mean(axis=1) for s, cs in seg_to_codes.items() if any(c in piv_oc.columns for c in cs)})
    l3_ex = l3_r.sub(all_a_r, axis=0)
    grp_spark = pd.DataFrame({g: (piv_zt[[c for c in cs if c in piv_zt.columns]] | piv_rp[[c for c in cs if c in piv_rp.columns]]).sum(axis=1) for g, cs in grp_to_codes.items()})
    grp_spark_z = grp_spark / grp_spark.rolling(20).mean().replace(0, np.nan)
    return {
        "groups": groups, "l1_to_g": l1_to_g, "seg_to_codes": seg_to_codes, "seg_to_grp": seg_to_grp,
        "grp_to_codes": grp_to_codes, "dates": piv_r.index, "piv_r": piv_r, "piv_or": piv_or,
        "piv_vr": piv_vr, "piv_a20": piv_a20, "piv_r20": piv_r20, "piv_zt": piv_zt, "piv_zt20": piv_zt20,
        "piv_pr": piv_pr, "grp_ex": grp_ex, "grp_ex2": grp_ex.rolling(2).sum(),
        "l3_r": l3_r, "l3_oc": l3_oc, "l3_ex": l3_ex, "grp_spark_z": grp_spark_z, "mkt_vr": mkt_vr_s, "mkt_amt_t": mkt_amt_t_s,
    }


def _streak_l3_from_ledger(trade_date: str, nm1: str, ledger_rows: list[dict[str, Any]] | None = None) -> int:
    if ledger_rows is None:
        ledger_rows = [json.loads(ln) for ln in LEDGER_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()] if LEDGER_JSONL.exists() else []
    prev = [r for r in ledger_rows if r.get("trade_date", "") < trade_date]
    prev.sort(key=lambda x: x["trade_date"])
    st = 1
    for r in reversed(prev):
        if any(x.get("l3") == nm1 for x in (r.get("bullish") or [])[:2]):
            st += 1
        else:
            break
    return st


def _streak_l1_from_ledger(trade_date: str, l1_name: str, ledger_rows: list[dict[str, Any]] | None = None) -> int:
    if ledger_rows is None:
        ledger_rows = [json.loads(ln) for ln in LEDGER_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()] if LEDGER_JSONL.exists() else []
    prev = [r for r in ledger_rows if r.get("trade_date", "") < trade_date]
    prev.sort(key=lambda x: x["trade_date"])
    st = 1
    for r in reversed(prev):
        if any(x.get("l1") == l1_name for x in (r.get("bullish") or [])[:2]):
            st += 1
        else:
            break
    return st


def compute_eod_radar(mats: dict[str, Any], trade_date: str, nm1: str, l1_1: str, ledger_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    dates = mats["dates"]
    dt = pd.Timestamp(trade_date)
    if dt not in dates:
        raise KeyError(f"trade_date {trade_date} missing from a_daily")
    ti = int(dates.get_loc(dt))
    g1 = mats["l1_to_g"].get(l1_1, mats["seg_to_grp"].get(nm1, "其他"))
    c_mat = mats["grp_ex"].iloc[max(0, ti - 60):ti].corr()
    og1 = str(c_mat[g1].drop(g1).idxmin()) if g1 in c_mat.columns else "消费"
    st_l1 = _streak_l1_from_ledger(trade_date, l1_1, ledger_rows)
    st_l3 = _streak_l3_from_ledger(trade_date, nm1, ledger_rows)
    mkt_amt_t = float(mats["mkt_amt_t"].iloc[ti]) if ("mkt_amt_t" in mats and np.isfinite(mats["mkt_amt_t"].iloc[ti])) else 0.0

    win = mats["l3_ex"].iloc[max(0, ti - 60):ti]
    opp_l3_ex1, opp_l3_top = 0.0, []
    if nm1 in win.columns:
        bot5 = win.corrwith(win[nm1]).dropna().drop(labels=[nm1], errors="ignore").nsmallest(5).index.tolist()
        if bot5:
            opp_l3_ex1 = float(mats["l3_ex"].iloc[ti][bot5].mean() * 100.0)
            opp_l3_top = [s for s, _ in mats["l3_ex"].iloc[ti][bot5].sort_values(ascending=False).head(2).items()]

    og_ex1 = float(mats["grp_ex"].iloc[ti][og1] * 100.0)
    og_ex2 = float(mats["grp_ex2"].iloc[ti][og1] * 100.0)
    og_2d_pos = bool((mats["grp_ex"].iloc[ti][og1] > 0) and (mats["grp_ex"].iloc[ti - 1][og1] > 0))
    cons_ex1 = float(mats["grp_ex"].iloc[ti]["消费"] * 100.0)
    macro_ex1 = float(mats["grp_ex"].iloc[ti]["中国宏观"] * 100.0)
    sp_z = float(mats["grp_spark_z"].iloc[ti][og1]) if np.isfinite(mats["grp_spark_z"].iloc[ti][og1]) else 0.0

    # Strictly PIT bellwethers inside og1 (Type A top-15 amount, Type B active popular dragons)
    cs = [c for c in mats["grp_to_codes"][og1] if c in mats["piv_r"].columns]
    top15_amt = set(mats["piv_a20"].iloc[ti][cs].dropna().nlargest(15).index)
    hot_set = set(mats["piv_r20"].iloc[ti][cs].dropna().nlargest(15).index) | {c for c in cs if mats["piv_zt20"].iloc[ti][c] >= 1}
    r_now, vr_now, zt_now, pr_now = mats["piv_r"].iloc[ti], mats["piv_vr"].iloc[ti], mats["piv_zt"].iloc[ti], mats["piv_pr"].iloc[ti]
    bw_a = sorted([(c, round(float(r_now[c] * 100), 1)) for c in top15_amt if pd.notna(r_now[c]) and pd.notna(vr_now[c]) and ((r_now[c] >= 0.03 and vr_now[c] >= 1.4) or r_now[c] >= 0.045)], key=lambda x: -x[1])
    bw_b = sorted([(c, round(float(r_now[c] * 100), 1)) for c in hot_set if bool(zt_now[c]) or (pd.notna(r_now[c]) and pd.notna(vr_now[c]) and pd.notna(pr_now[c]) and r_now[c] >= 0.05 and vr_now[c] >= 1.5 and pr_now[c] <= -0.01)], key=lambda x: -x[1])

    c1_cols = [c for c in mats["seg_to_codes"].get(nm1, []) if c in mats["piv_vr"].columns]
    vr_vals = mats["piv_vr"].iloc[ti][c1_cols].to_numpy(dtype=float) if c1_cols else np.array([], dtype=float)
    vr_vals = vr_vals[np.isfinite(vr_vals)]
    t0_vr = float(np.mean(vr_vals)) if len(vr_vals) else 1.0
    mk_vr_raw = float(mats["mkt_vr"].iloc[ti]) if ("mkt_vr" in mats and np.isfinite(mats["mkt_vr"].iloc[ti])) else 1.0
    mk_vr = mk_vr_raw if mk_vr_raw > 0 else 1.0
    rel_vr = t0_vr / mk_vr
    rel_vr_climax = bool(rel_vr >= 3.0)

    tm = g1 in ("科技", "高端制造")
    t1 = opp_l3_ex1 >= 1.2
    t2 = tm and (st_l1 >= 2) and (cons_ex1 >= 1.0 or macro_ex1 >= 1.0 or (og_2d_pos and og_ex2 >= 1.2))
    t3 = (og_ex1 >= 0.7) and (sp_z >= 1.5)
    w_sharp = bool(t1 or t2 or t3)
    bw_hit = bool(len(bw_a) >= 2 or len(bw_b) >= 3)
    reasons = []
    if rel_vr_climax: reasons.append(f"前日相对大盘放量{rel_vr:.2f}倍过高")
    if t1: reasons.append(f"最反相关细分超全A +{opp_l3_ex1:.1f}%")
    if t2: reasons.append(f"连热{st_l1}天遇消费或宏观走强")
    if t3: reasons.append(f"{og1}放量且龙头反包激增")
    if (not w_sharp) and bw_hit: reasons.append(f"{og1}中军{len(bw_a)}只/人气龙{len(bw_b)}只提前启动")
    return {
        "trade_date": trade_date, "nm1": nm1, "l1_1": l1_1, "g1": g1, "og1": og1, "st_l1": st_l1, "st_l3": st_l3,
        "mkt_amt_t": round(mkt_amt_t, 2),
        "og_ex1": round(og_ex1, 2), "og_ex2": round(og_ex2, 2), "cons_ex1": round(cons_ex1, 2),
        "macro_ex1": round(macro_ex1, 2), "opp_l3_ex1": round(opp_l3_ex1, 2), "opp_l3_top": opp_l3_top,
        "og_spark_z": round(sp_z, 2), "bw_a_cnt": len(bw_a), "bw_b_cnt": len(bw_b),
        "bw_a_top": bw_a[:3], "bw_b_top": bw_b[:3], "w_sharp": w_sharp, "bw_hit": bw_hit,
        "t0_vr": round(t0_vr, 2), "mk_vr": round(mk_vr, 2), "rel_vr": round(rel_vr, 2),
        "rel_vr_climax": rel_vr_climax, "reasons": reasons,
    }
