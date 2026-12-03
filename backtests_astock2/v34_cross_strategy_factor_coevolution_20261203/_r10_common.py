#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r10_common.py — Shared Round 10 VAULT Evaluation, D15 Friction/Ex3 Matrix, V3.3 Mode B Cash Overlap,
Raw Price Audit, and Subprocess Physical Truncation Helpers. Zero yfinance (D12).
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LIB_DIR = Path(__file__).resolve().parent
V33_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_e2_e3_swing_fusion_20261203")
sys.path.insert(0, str(LIB_DIR))

from _coev_engine import compute_metrics, precompute_exit_outcomes, run_single_slot_sim  # noqa: E402


def eval_d15_suite(
    df: pd.DataFrame,
    out_map: dict[str, pd.DataFrame],
    cal_df: pd.DataFrame,
    buy_mode: str,
    exit_key: str,
    score_col: str,
    min_score: float,
    tie_col: str,
    gate: np.ndarray,
    cd_stop: int = 0,
    end_date: str = "2026-12-02",
) -> dict[str, Any]:
    """Compute complete 7-metric D15 suite across IS/VAL/VAL_EX924/VAULT/Y2026/FULL & 30/50/120 bps."""
    o_df = out_map[f"{buy_mode}_{exit_key}"]
    res: dict[str, Any] = {}
    splits = [
        ("FULL_21_26", "2021-01-04", end_date, False),
        ("IS", "2021-01-04", "2023-12-31", False),
        ("VAL", "2024-01-01", "2025-06-30", False),
        ("VAL_EX924", "2024-01-01", "2025-06-30", True),
        ("VAULT", "2025-07-01", end_date, False),
        ("Y2026", "2026-01-01", end_date, False),
    ]
    sim_30_full = None
    for bps in (30, 50, 120):
        sim_all = run_single_slot_sim(df, o_df, cal_df, score_col, min_score, tie_col, gate, "2021-01-04", end_date, rt_bps=bps, cd_stop=cd_stop, exclude_924=False)
        sim_ex = run_single_slot_sim(df, o_df, cal_df, score_col, min_score, tie_col, gate, "2024-01-01", "2025-06-30", rt_bps=bps, cd_stop=cd_stop, exclude_924=True)
        if bps == 30:
            sim_30_full = sim_all
        bps_dict: dict[str, Any] = {}
        for k, s0, s1, ex in splits:
            src_s = sim_ex if ex else sim_all
            bps_dict[k] = compute_metrics(src_s, s0, s1)
        res[f"{bps}bps"] = bps_dict
    return {"metrics": res, "sim30": sim_30_full}


def run_truncation_subprocess(track: str) -> dict[str, Any]:
    p = subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(LIB_DIR / "_verify_trunc_20241231.py"), track],
        capture_output=True, text=True, check=True,
    )
    txt = p.stdout.strip()
    idx = txt.find("{")
    return json.loads(txt[idx:])


def compute_v33_overlap(trades_df: pd.DataFrame) -> dict[str, Any]:
    """Check how often signals land on V3.3 Mode B cash days and standalone vs fused synergy."""
    sys.path.insert(0, str(V33_DIR))
    import _data_hub as dh  # noqa: E402
    import _fusion_engine as fe  # noqa: E402

    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    with open(dh.CACHE_DIR / "v33_signals.pkl", "rb") as f:
        v3_data = pickle.load(f)
    res_v3 = fe.run_single_slot_sim(hub, v3_data["sigs"], v3_data["v3_tags"], start_date="2021-01-04", end_date=str(hub["dates"][-1]), rt_bps=30, arch="V3_ONLY")
    v3_dates = [str(d) for d in res_v3["dates"]]
    held_map = {d: bool(hf > 0.5) for d, hf in zip(v3_dates, res_v3["held_frac"])}
    cash_days = sum(1 for v in held_map.values() if not v)

    tr = trades_df.copy()
    if tr.empty:
        return {"n_trades": 0, "v33_cash_days": cash_days}
    tr["in_v33_cash"] = tr["entry_date"].astype(str).map(lambda d: not held_map.get(d, True))
    tr_cash = tr[tr["in_v33_cash"]]
    tr_vault = tr[tr["entry_date"] >= "2025-07-01"]
    return {
        "v33_total_days": len(v3_dates),
        "v33_cash_days": cash_days,
        "v33_cash_pct": round(cash_days / max(1, len(v3_dates)) * 100.0, 2),
        "n_trades_total": int(len(tr)),
        "n_trades_on_v33_cash_days": int(len(tr_cash)),
        "pct_trades_on_v33_cash_days": round(len(tr_cash) / max(1, len(tr)) * 100.0, 2),
        "cash_day_trades_wr_pct": round(float((tr_cash["net_ret"] > 0).mean() * 100.0), 2) if len(tr_cash) else 0.0,
        "cash_day_trades_avg_pct": round(float(tr_cash["net_ret"].mean() * 100.0), 3) if len(tr_cash) else 0.0,
        "vault_n_trades": int(len(tr_vault)),
        "vault_n_on_v33_cash": int(tr_vault["in_v33_cash"].sum()),
        "vault_pct_on_v33_cash": round(float(tr_vault["in_v33_cash"].mean() * 100.0), 2) if len(tr_vault) else 0.0,
    }


def audit_vault_trades(trades_df: pd.DataFrame) -> dict[str, Any]:
    """Verify sanity, entry>=sig causal order, exit>entry, no NaN prices, and top-5 extremes."""
    tr = trades_df.copy()
    vt = tr[tr["sig_date"] >= "2025-07-01"].copy()
    ok_order = bool((tr["entry_date"] >= tr["sig_date"]).all() and (tr["exit_date"] > tr["entry_date"]).all()) if not tr.empty else True
    ok_px = bool((tr["p_in"] > 0).all() and (tr["p_ex"] > 0).all() and tr["net_ret"].notna().all()) if not tr.empty else True
    top5 = vt.sort_values("net_ret", ascending=False).head(5)[["sig_date", "entry_date", "exit_date", "ticker", "p_in", "p_ex", "net_ret", "exit_reason"]].to_dict("records") if not vt.empty else []
    bot5 = vt.sort_values("net_ret", ascending=True).head(5)[["sig_date", "entry_date", "exit_date", "ticker", "p_in", "p_ex", "net_ret", "exit_reason"]].to_dict("records") if not vt.empty else []
    return {"causal_order_ok": ok_order, "prices_ok": ok_px, "vault_n": int(len(vt)), "vault_top5": top5, "vault_bot5": bot5}
