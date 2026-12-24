#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD092 2Y-Verified Dual-Track Universal Stock Picker (generic_v1 · 双轨法: 1高弹性机构 + 1刚放量20cm + 1备选).
Strict PIT, zero PE/PB/PS/ROE, zero yfinance, never excludes non-ST stocks for losses.
Verified 2Y (443d V3 #1, 120bps ex-CSI300): ALL #1 D5 +1.01%(t=+2.21)/D10 +1.72%; S+ D5 +7.98%(t=+3.80, med +5.35%)."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in __import__("sys").modules, "D12 VIOLATION"

SFC_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
TECH_L1_KW = ("算力", "半导体", "存储", "AI", "消费电子", "量子", "网安", "软件", "通信", "光模块", "机器人")


def _safe_rk(s: pd.Series, fill_val: float | None = None) -> pd.Series:
    arr = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    fv = (float(arr.median()) if arr.notna().any() else 0.0) if fill_val is None else fill_val
    return arr.fillna(fv).rank(pct=True)


def _fmt_pick(rank_i: int, r: pd.Series, role_lbl: str, sc_val: float, has_gap: bool) -> tuple[dict[str, Any], str]:
    vr = float(r["vr_5"]) if np.isfinite(r["vr_5"]) else np.nan
    fh = float(r["fund_hold_pct_float"]) if np.isfinite(r["fund_hold_pct_float"]) else 0.0
    fm = float(r["float_mv_yi"]) if np.isfinite(r["float_mv_yi"]) else np.nan
    r20 = float(r["ret_20d"] * 100.0) if np.isfinite(r["ret_20d"]) else np.nan
    gp = round(float(r["open_gap"]), 2) if (has_gap and np.isfinite(r["open_gap"])) else None
    tags = [role_lbl]
    if np.isfinite(vr) and vr >= 1.2:
        tags.append(f"放量{vr:.1f}x")
    elif fh > 0:
        tags.append(f"公募{fh:.1f}%")
    tag_s = "·".join(tags[:2])
    pk = {
        "rank": rank_i, "code": str(r["code6"]), "name": str(r["name"]), "role": role_lbl,
        "score": round(float(sc_val), 3), "open_gap": gp,
        "fmcap_yi": round(fm, 1) if np.isfinite(fm) else None,
        "r20_pct": round(r20, 1) if np.isfinite(r20) else None, "tags": tag_s,
    }
    gp_s = f"竞价{gp:+.2f}% | " if gp is not None else ""
    vr_s = f"5日量比{vr:.1f}x" if np.isfinite(vr) else "量比未知"
    ln = f"  {rank_i}. {r['name']}({r['code6']}) | {gp_s}{vr_s} | {tag_s}"
    return pk, ln


def pick_top_k(
    seg_name: str,
    l1_name: str,
    codes: list[str],
    trade_date: str,
    slot: str,
    top_k: int = 3,
    live_gaps: dict[str, tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Return Dual-Track Top-K (Row1 机构弹性 + Row2 20cm/游资点火 + Row3 备选) strictly PIT <= trade_date."""
    is_tech = any(k in str(l1_name or "") for k in TECH_L1_KW)
    lifeline = "连破2日10日线（双轨科技）" if is_tech else "连破2日5日线（双轨非科技）"
    tier_lbl = "双轨选股(机构弹性+20cm点火)"
    codes = sorted({str(c)[:6] for c in (codes or []) if c})
    if not codes:
        return {"seg": seg_name, "tier": tier_lbl, "lifeline": lifeline, "picks": [], "lines": []}

    lo_dt = (dt.date.fromisoformat(trade_date) - dt.timedelta(days=115)).isoformat()
    # Exact market-wide daily mean return (strictly PIT <= trade_date) for exact asym_40 parity with backtest
    mkt_df = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "ret", "is_st", "mkt"])
        .filter((pl.col("date") >= lo_dt) & (pl.col("date") <= trade_date) & (~pl.col("is_st")) & (pl.col("mkt") != "30cm"))
        .group_by("date").agg(pl.col("ret").mean().alias("mkt_ret"))
        .collect(engine="streaming").to_pandas()
    )
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "mkt", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean", "float_mv_yi", "ret_20d", "fund_hold_pct_float"])
        .filter((pl.col("date") >= lo_dt) & (pl.col("date") <= trade_date) & (pl.col("code6").is_in(codes)))
        .collect(engine="streaming").to_pandas()
    )
    if sfc.empty:
        return {"seg": seg_name, "tier": tier_lbl, "lifeline": lifeline, "picks": [], "lines": []}

    sfc = sfc.drop_duplicates(subset=["code6", "date"], keep="last").sort_values(["code6", "date"]).reset_index(drop=True)
    sfc = sfc.merge(mkt_df, on="date", how="left")
    sfc["mkt_ret"] = sfc["mkt_ret"].fillna(0.0)
    sfc["ret"] = pd.to_numeric(sfc["ret"], errors="coerce").fillna(0.0)
    sfc["amt_yi"] = pd.to_numeric(sfc["amt_yi"], errors="coerce").fillna(0.0)
    sfc["ex_r"] = sfc["ret"] - sfc["mkt_ret"]

    g = sfc.groupby("code6", sort=False)
    sfc["is_big5"] = (sfc["ret"] >= 0.05).astype(float)
    sfc["act_60"] = g["is_big5"].transform(lambda s: s.rolling(60, min_periods=15).sum())
    sfc["asym_40"] = g["ex_r"].transform(lambda s: s.rolling(40, min_periods=15).mean())
    sfc["vr_5"] = sfc["amt_yi"] / g["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean()).clip(lower=0.05)

    cur = sfc[sfc["date"] == trade_date].copy()
    cur = cur[(~cur["is_st"]) & (cur["mkt"] != "30cm") & (cur["listed_days"] > 20)].copy().reset_index(drop=True)
    has_gap = (slot == "auction") and bool(live_gaps)
    if has_gap:
        gaps, buyable = [], []
        for c in cur["code6"]:
            gv = float(live_gaps[c][1]) if (c in live_gaps and np.isfinite(live_gaps[c][1])) else np.nan
            gaps.append(gv)
            lim = 19.2 if str(c).startswith(("30", "68")) else 9.2
            buyable.append(np.isfinite(gv) and gv < lim)
        cur["open_gap"] = gaps
        cur = cur[buyable].copy().reset_index(drop=True)
    else:
        cur["open_gap"] = np.nan
    if cur.empty:
        return {"seg": seg_name, "tier": tier_lbl, "lifeline": lifeline, "picks": [], "lines": []}

    cur["is_20cm"] = cur["code6"].astype(str).str.startswith(("30", "68"))
    cur["f_hold"] = pd.to_numeric(cur["fund_hold_pct_float"], errors="coerce").fillna(0.0)
    cur["amt20"] = pd.to_numeric(cur["amt_20d_mean"], errors="coerce").fillna(0.0)
    cur["fmv"] = pd.to_numeric(cur["float_mv_yi"], errors="coerce").fillna(0.0)
    cur["rk_fhold"] = _safe_rk(cur["f_hold"], fill_val=0.0)
    cur["rk_amt"] = _safe_rk(cur["amt20"], fill_val=0.0)
    cur["rk_asym40"] = _safe_rk(cur["asym_40"])
    cur["rk_vr5"] = _safe_rk(cur["vr_5"], fill_val=1.0)
    cur["rk_r20"] = _safe_rk(cur["ret_20d"])
    cur["rk_act60"] = _safe_rk(cur["act_60"])

    # Track 1: 机构弹性王 (f_hold>=P50 & amt20>=1.2亿 & fmv>=25亿 -> asym_40 + vr_5)
    inst_p = cur[(cur["rk_fhold"] >= 0.5) & (cur["amt20"] >= 1.2) & (cur["fmv"] >= 25.0)].copy()
    if len(inst_p) < 2:
        inst_p = cur.sort_values(["rk_fhold", "rk_amt"], ascending=False).head(max(2, len(cur) // 2)).copy()
    inst_p["sc_i"] = (inst_p["rk_asym40"] + inst_p["rk_vr5"]) / 2.0
    inst_p = inst_p.sort_values(["sc_i", "rk_asym40", "code6"], ascending=[False, False, True]).reset_index(drop=True)

    # Track 2: 20cm/游资点火 (20cm & amt20>=0.6亿, fallback non-inst -> low r20 + low act60 + vr_5)
    yz_p = cur[(cur["is_20cm"]) & (cur["amt20"] >= 0.6)].copy()
    yz_role = "20cm点火"
    if yz_p.empty:
        yz_p = cur[(cur["rk_fhold"] < 0.5) & (cur["amt20"] >= 0.6)].copy()
        yz_role = "游资点火"
    if yz_p.empty:
        yz_p = cur.copy()
        yz_role = "弹性点火"
    yz_p["sc_y"] = ((1.0 - yz_p["rk_r20"]) + (1.0 - yz_p["rk_act60"]) + yz_p["rk_vr5"]) / 3.0
    yz_p = yz_p.sort_values(["sc_y", "rk_vr5", "code6"], ascending=[False, False, True]).reset_index(drop=True)

    chosen: list[tuple[pd.Series, str, float]] = []
    used_codes: set[str] = set()
    # Row 1: Best institutional/capacity elasticity
    r1 = inst_p.iloc[0]
    chosen.append((r1, "弹性王", float(r1["sc_i"])))
    used_codes.add(str(r1["code6"]))
    # Row 2: Best 20cm / youzi fresh ignition (deduplicated)
    y_rem = yz_p[~yz_p["code6"].isin(used_codes)]
    if not y_rem.empty and len(chosen) < top_k:
        r2 = y_rem.iloc[0]
        chosen.append((r2, yz_role, float(r2["sc_y"])))
        used_codes.add(str(r2["code6"]))
    # Row 3: Backup (next best institutional elasticity, else next best yz/pool)
    if len(chosen) < min(top_k, len(cur)):
        i_rem = inst_p[~inst_p["code6"].isin(used_codes)]
        y_rem2 = yz_p[~yz_p["code6"].isin(used_codes)]
        c_rem = cur[~cur["code6"].isin(used_codes)]
        if not i_rem.empty:
            r3 = i_rem.iloc[0]; chosen.append((r3, "备选", float(r3["sc_i"])))
        elif not y_rem2.empty:
            r3 = y_rem2.iloc[0]; chosen.append((r3, "备选", float(r3["sc_y"])))
        elif not c_rem.empty:
            r3 = c_rem.iloc[0]; chosen.append((r3, "备选", float(r3["rk_vr5"])))

    picks, lines = [], []
    for k, (row, role, scv) in enumerate(chosen[:top_k], 1):
        pk, ln = _fmt_pick(k, row, role, scv, has_gap)
        picks.append(pk); lines.append(ln)
    return {"seg": seg_name, "tier": tier_lbl, "lifeline": lifeline, "picks": picks, "lines": lines}
