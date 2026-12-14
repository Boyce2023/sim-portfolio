#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_gate.py — Ledger standardization, rolling 25-trade live 4-metrics, and V3.0 summary builder."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402
w3s = lc.w3s


def attach_px_and_slots(df: pd.DataFrame, stk_px: dict[str, dict], idx_c3: dict[str, float]) -> pd.DataFrame:
    d = le.norm_ledger(df)
    bpx, spx, hsr = [], [], []
    for r in d.itertuples(index=False):
        s = stk_px.get(r.code6)
        if not s:
            bpx.append(np.nan); spx.append(np.nan); hsr.append(0.0); continue
        bi = s["d2i"].get(r.buy_date)
        ei = s["d2i"].get(r.exit_date)
        bh, eh = int(r.buy_hhmm), int(r.exit_hhmm)
        bp = s["close"][bi] if (bi is not None and bh >= 1450) else (s["open"][bi] if bi is not None else np.nan)
        if ei is not None and eh <= 930:
            sp = s["open"][ei]
        elif ei is not None and eh >= 1450:
            sp = s["close"][ei]
        elif ei is not None and hasattr(r, "sell_px") and pd.notna(getattr(r, "sell_px")) and float(getattr(r, "sell_px")) > 0:
            sp = float(getattr(r, "sell_px"))
        elif ei is not None:
            sp = s["close"][ei]
        else:
            sp = np.nan
        bpx.append(float(bp) if np.isfinite(bp) else np.nan)
        spx.append(float(sp) if np.isfinite(sp) else np.nan)
        hsr.append(lc.c26.calc_hs_hold_ret(r.buy_date, r.exit_date, idx_c3))
    d["buy_px"] = bpx
    d["sell_px"] = spx
    d["hs_hold_ret"] = hsr
    if "exit_reason" not in d.columns:
        d["exit_reason"] = "BASE_EXIT"
    if "lhb_anchor_date" not in d.columns:
        d["lhb_anchor_date"] = ""
    p1 = w3s.pick_nslot_fifo(d, n_slots=1, lock_same_stock=True)
    p2 = w3s.pick_nslot_fifo(d, n_slots=2, lock_same_stock=True)
    k1 = set(zip(p1["buy_date"], p1["code6"])) if not p1.empty else set()
    k2 = set(zip(p2["buy_date"], p2["code6"])) if not p2.empty else set()
    d["picked_1slot"] = [(bd, c6) in k1 for bd, c6 in zip(d["buy_date"], d["code6"])]
    d["picked_2slot"] = [(bd, c6) in k2 for bd, c6 in zip(d["buy_date"], d["code6"])]
    return d


def rolling_live_4metrics(picked_df: pd.DataFrame, raw_base_df: pd.DataFrame, win_n: int = 25) -> dict[str, Any]:
    """Compute rolling last-N-trade live 4 hard metrics (WR, avg & exTop1 avg, slippage bps, excess vs raw base)."""
    if picked_df.empty:
        return {"n_window": 0, "wr_pct": 0.0, "avg_80_pct": 0.0, "ex1_avg_80_pct": 0.0, "slippage_bps": 80, "excess_vs_raw_pp": 0.0}
    sub = picked_df.sort_values(["buy_date", "code6"]).tail(win_n)
    r80 = sub["net_ret_080"].to_numpy(float)
    ex1 = np.delete(r80, int(np.argmax(r80))) if len(r80) > 1 else r80
    d_lo, d_hi = str(sub["buy_date"].min()), str(sub["buy_date"].max())
    raw_sub = raw_base_df[(raw_base_df["buy_date"] >= d_lo) & (raw_base_df["buy_date"] <= d_hi)]
    raw_avg = float(raw_sub["net_ret_080"].mean() * 100.0) if not raw_sub.empty else 0.0
    avg80 = float(r80.mean() * 100.0)
    return {
        "n_window": int(len(r80)),
        "date_range": f"{d_lo}..{d_hi}",
        "wr_pct": round(float((r80 > 0).mean() * 100.0), 1),
        "avg_80_pct": round(avg80, 2),
        "ex1_avg_80_pct": round(float(ex1.mean() * 100.0), 2),
        "slippage_bps_base": 80,
        "raw_pool_avg_80_pct": round(raw_avg, 2),
        "excess_vs_raw_pp": round(avg80 - raw_avg, 2),
    }


def write_deliverables(
    out_dir: Path, trades_df: pd.DataFrame, matrix_df: pd.DataFrame,
    summary_obj: dict[str, Any], report_md: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    trades_df.to_parquet(out_dir / "opt_trades.parquet", index=False)
    trades_df.drop(columns=["mtm_pairs_json"], errors="ignore").to_csv(out_dir / "trades_best.csv", index=False)
    matrix_df.to_csv(out_dir / "opt_matrix.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
