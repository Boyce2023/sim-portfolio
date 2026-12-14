#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_opt_lib.py — Shared strict-PIT evaluator, 5-regime D15 stats, 200x random sort, and correlation helpers."""
from __future__ import annotations

import json, os, pickle, sys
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
OUT_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RP_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"

for _p in (TRANS_DIR, RP_DIR, RD1_W3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402

WINDOWS_5R = [
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-14"),
    ("P4_26H2", "2026-07-01", "2026-12-14"),
    ("E25_26", "2025-01-01", "2026-12-14"),
]


def norm_ledger(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "sig_date" not in d.columns and "signal_date" in d.columns:
        d["sig_date"] = d["signal_date"]
    if "exit_date" not in d.columns and "sell_date" in d.columns:
        d["exit_date"] = d["sell_date"]
    if "code6" not in d.columns and "code" in d.columns:
        d["code6"] = d["code"]
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["sig_date"] = d["sig_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    if "net_ret_080" not in d.columns:
        d["net_ret_080"] = d["net_ret"].astype(float)
    d["net_ret_080"] = d["net_ret_080"].astype(float)
    if "gross_ret" not in d.columns or d["gross_ret"].isna().any():
        calc_gr = (1.0 + d["net_ret_080"]) / 0.992 - 1.0
        d["gross_ret"] = d["gross_ret"].fillna(calc_gr) if "gross_ret" in d.columns else calc_gr
    d["net_ret_120"] = (1.0 + d["gross_ret"]) * 0.988 - 1.0
    d["net_ret_150"] = (1.0 + d["gross_ret"]) * 0.985 - 1.0
    d["net_ret_200"] = (1.0 + d["gross_ret"]) * 0.980 - 1.0
    if "buy_hhmm" not in d.columns:
        d["buy_hhmm"] = 925
    if "exit_hhmm" not in d.columns:
        d["exit_hhmm"] = 1500
    if "score" not in d.columns:
        d["score"] = 0.0
    return d


def eval_full_window(
    df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    lo: str, hi: str, n_slots: int = 1, run_rand: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    d = norm_ledger(df)
    m = w3s.compute_sub_window_metrics(d, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
    cal_w = [x for x in cal if lo <= x <= hi]
    picked = w3s.pick_nslot_fifo(d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)], n_slots=n_slots, lock_same_stock=True)
    nav200, _, dr80 = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    _, _, dr80_exact = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    m["nav_200x"] = round(nav200, 4)
    c3x = float(m["c300_x"])
    m["ex300_150x"] = round(float(m["nav_150x"]) / max(c3x, 1e-9), 4)
    if not picked.empty:
        picked["ym"] = picked["buy_date"].astype(str).str[:7]
        m_rets = picked.groupby("ym")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
        m["pos_months"] = f"{int((m_rets > 0).sum())}/{len(m_rets)}"
        busy_d = set()
        for r in picked.itertuples(index=False):
            bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
            for x in cal_w:
                if bd <= x <= ed:
                    busy_d.add(x)
        m["util%"] = round(100.0 * len(busy_d) / max(len(cal_w), 1), 1)
    else:
        m["pos_months"] = "0/0"
        m["util%"] = 0.0
    if run_rand and not d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)].empty:
        sub_r = d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)].copy()
        rng = np.random.default_rng(42)
        n80s, n120s = [], []
        for _ in range(200):
            sub_r["_rnd"] = rng.random(len(sub_r))
            pk = w3s.pick_nslot_fifo(sub_r, n_slots=n_slots, lock_same_stock=True, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
            a80, _, _ = w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 80.0)
            a120, _, _ = w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 120.0)
            n80s.append(a80)
            n120s.append(a120)
        m["rand200_80_p10"] = round(float(np.percentile(n80s, 10)), 4)
        m["rand200_80_p50"] = round(float(np.percentile(n80s, 50)), 4)
        m["rand200_120_p10"] = round(float(np.percentile(n120s, 10)), 4)
        m["rand200_win%"] = round(float((np.array(n80s) > 1.0).mean() * 100.0), 1)
    else:
        m["rand200_80_p10"] = m.get("nav_80x", 1.0)
        m["rand200_80_p50"] = m.get("nav_80x", 1.0)
        m["rand200_120_p10"] = m.get("nav_120x", 1.0)
        m["rand200_win%"] = 100.0 if m.get("nav_80x", 1.0) > 1.0 else 0.0
    return m, dr80_exact
