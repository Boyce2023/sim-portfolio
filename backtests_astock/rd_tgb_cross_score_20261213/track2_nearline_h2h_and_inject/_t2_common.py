#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t2_common.py — Shared rolling-PIT TGB mapper, S4.5+F061 candidate builders & metrics."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
CROSS_DIR = SIM / "backtests_astock/rd_tgb_cross_score_20261213"
OUT_DIR = CROSS_DIR / "track2_nearline_h2h_and_inject"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LINE23_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
G5_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (CROSS_DIR, LINE23_DIR, G5_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _atomic_common as _ac  # noqa: E402
for _p in (_ac.JW_DIR, _ac.T1_DIR, _ac.T3_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _jw_common as _jwc  # noqa: E402,F401

from step0_build_rolling_pit_tgb import load_kpl_stock_themes_pit, resolve_stock_themes_pit  # noqa: E402
from _pit_tags import load_sw_pit_intervals  # noqa: E402

LONG_LO, LONG_HI = "2025-12-16", "2026-12-03"
DENSE_LO, DENSE_HI = "2026-10-19", "2026-12-03"

TGB_STOCK_PQ = CROSS_DIR / "rolling_pit_stock_scores.parquet"
TGB_THEME_PQ = CROSS_DIR / "rolling_pit_theme_scores.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"


def load_tgb_bundle() -> dict[str, Any]:
    """Load Gate-0-verified rolling PIT stock & theme scores plus PIT KPL/SW maps."""
    st = pd.read_parquet(TGB_STOCK_PQ)
    st["buy_date"] = st["buy_date"].astype(str).str[:10]
    st["sig_date"] = st["sig_date"].astype(str).str[:10]
    st["code6"] = st["code6"].astype(str).str.zfill(6)
    assert st.duplicated(["buy_date", "code6"]).sum() == 0, "Duplicate (buy_date, code6) in rolling PIT stock"

    th = pd.read_parquet(TGB_THEME_PQ)
    th["buy_date"] = th["buy_date"].astype(str).str[:10]
    th_by_day: dict[str, dict[str, dict[str, Any]]] = {}
    for r in th.itertuples(index=False):
        th_by_day.setdefault(r.buy_date, {})[str(r.canon_theme)] = {
            "th_strict_grade": str(r.th_strict_grade),
            "th_strict_net": int(r.th_strict_net),
            "th_rel_net": float(r.th_rel_net),
        }

    kpl_map = load_kpl_stock_themes_pit()
    sw_map = load_sw_pit_intervals()
    st_lu = {(r.buy_date, r.code6): r for r in st.itertuples(index=False)}
    return {"st": st, "th": th, "th_by_day": th_by_day, "kpl_map": kpl_map, "sw_map": sw_map, "st_lu": st_lu}


def attach_tgb_cols(df: pd.DataFrame, tgb: dict[str, Any], prev_all: dict[str, str],
                    buy_col: str = "buy_date", sig_col: str = "sig_date", code_col: str = "code6") -> pd.DataFrame:
    """Map BOTH rolling PIT stock scores AND stock-mapped PIT theme scores onto every candidate row."""
    if df.empty:
        return df.copy()
    st_lu, th_by_day = tgb["st_lu"], tgb["th_by_day"]
    kpl_map, sw_map = tgb["kpl_map"], tgb["sw_map"]

    bds = df[buy_col].astype(str).str[:10].tolist()
    c6s = df[code_col].astype(str).str.zfill(6).tolist()
    if sig_col in df.columns:
        sds_raw = df[sig_col].astype(str).str[:10].tolist()
        sds = [prev_all.get(b, "") or (s if (len(s) == 10 and s < b) else "") for b, s in zip(bds, sds_raw)]
    else:
        sds = [prev_all.get(b, "") for b in bds]

    out_cols: dict[str, list[Any]] = {
        "tgb_has_stock": [], "strict_grade": [], "strict_bull_pts": [], "strict_avoid_pts": [],
        "strict_avoid_d": [], "strict_net_score": [], "rel_bull_score": [], "rel_avoid_score": [],
        "raw_n_kol_total": [], "raw_n_bull": [], "raw_n_bear": [],
        "stock_th_main": [], "stock_th_fade_flag": [], "stock_th_strict_net": [],
    }
    for bd, sd, c6 in zip(bds, sds, c6s):
        rec = st_lu.get((bd, c6))
        if rec is not None:
            out_cols["tgb_has_stock"].append(True)
            out_cols["strict_grade"].append(str(rec.strict_grade))
            out_cols["strict_bull_pts"].append(int(rec.strict_bull_pts))
            out_cols["strict_avoid_pts"].append(int(rec.strict_avoid_pts))
            out_cols["strict_avoid_d"].append(int(rec.strict_avoid_d))
            out_cols["strict_net_score"].append(int(rec.strict_net_score))
            out_cols["rel_bull_score"].append(float(rec.rel_bull_score))
            out_cols["rel_avoid_score"].append(float(rec.rel_avoid_score))
            out_cols["raw_n_kol_total"].append(int(rec.raw_n_kol_total))
            out_cols["raw_n_bull"].append(int(rec.raw_n_bull))
            out_cols["raw_n_bear"].append(int(rec.raw_n_bear))
        else:
            out_cols["tgb_has_stock"].append(False)
            out_cols["strict_grade"].append("")
            out_cols["strict_bull_pts"].append(0)
            out_cols["strict_avoid_pts"].append(0)
            out_cols["strict_avoid_d"].append(0)
            out_cols["strict_net_score"].append(0)
            out_cols["rel_bull_score"].append(0.0)
            out_cols["rel_avoid_score"].append(0.0)
            out_cols["raw_n_kol_total"].append(0)
            out_cols["raw_n_bull"].append(0)
            out_cols["raw_n_bear"].append(0)

        day_th = th_by_day.get(bd, {})
        if day_th and sd and "|" not in c6:
            ths = resolve_stock_themes_pit(c6, sd, kpl_map, sw_map)
            matched = [day_th[x] for x in ths if x in day_th]
        else:
            matched = []
        th_main = int(any(x["th_strict_grade"] == "主攻" for x in matched))
        th_fade = int(any(x["th_strict_grade"] == "退潮避坑" for x in matched))
        if any(x["th_strict_net"] > 0 for x in matched):
            th_snet = max(x["th_strict_net"] for x in matched)
        else:
            th_snet = min((x["th_strict_net"] for x in matched), default=0)
        if rec is not None:
            assert th_main == int(rec.stock_th_main) and th_fade == int(rec.stock_th_fade_flag), (
                f"Theme parity mismatch on ({bd}, {c6}): {th_main}/{th_fade} vs {rec.stock_th_main}/{rec.stock_th_fade_flag}"
            )
        out_cols["stock_th_main"].append(th_main)
        out_cols["stock_th_fade_flag"].append(th_fade)
        out_cols["stock_th_strict_net"].append(th_snet)

    res = pd.DataFrame(out_cols, index=df.index)
    res["H1_strict_SA"] = res["strict_grade"].isin(["S", "A"])
    res["H2_strict_SAB"] = res["strict_grade"].isin(["S", "A", "B"])
    res["H3_rel_bull"] = (res["rel_bull_score"] >= 0.8) & (res["rel_avoid_score"] == 0.0)
    res["H4_raw_pop2"] = res["raw_n_bull"] >= 2
    res["H5_raw_tot3"] = res["raw_n_kol_total"] >= 3
    return pd.concat([df.reset_index(drop=True), res.reset_index(drop=True)], axis=1)
