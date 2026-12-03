#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared OOS window evaluator + CSI300 excess + U5 intraday return attacher."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

for _p in (OUT_DIR, ISE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
from is_sim_utils import eval_trades, sim_1slot_generic  # noqa: E402


def load_csi300_map() -> tuple[list[str], dict[str, float]]:
    idx_j = json.loads(IDX_CACHE_JSON.read_text())
    sh = idx_j["sh000300"]
    dts = sorted(sh.keys())
    return dts, {dts[i]: sh[dts[i]] / sh[dts[i - 1]] - 1.0 for i in range(1, len(dts))}


def csi_cum(c3_map: dict[str, float], cal_dts: list[str], lo: str, hi: str) -> float:
    m = 1.0
    for d in cal_dts:
        if lo <= d <= hi:
            m *= (1.0 + c3_map.get(d, 0.0))
    return float(m - 1.0)


def eval_wins(
    sl: pd.DataFrame,
    ret_col: str,
    c3_map: dict[str, float],
    cal_dts: list[str],
) -> dict[str, Any]:
    wins = {}
    for wn, lo, hi in [
        ("FULL", "2021-11-16", "2026-11-16"),
        ("IS", "2021-11-16", "2024-12-31"),
        ("OOS", "2025-01-01", "2026-11-16"),
        ("Y25", "2025-01-01", "2025-12-31"),
        ("Y26", "2026-01-01", "2026-11-16"),
    ]:
        sub = sl[(sl["buy_date"] >= lo) & (sl["buy_date"] <= hi)] if not sl.empty else sl
        ev = eval_trades(sub, ret_col)
        c3 = csi_cum(c3_map, cal_dts, lo, hi)
        ev["csi_pct"] = round(c3 * 100.0, 2)
        ev["xs_pp"] = round((ev["mult"] - 1.0 - c3) * 100.0, 2)
        wins[wn] = ev
    return wins


def attach_u5_full_returns(df: pd.DataFrame, st: str, ra: dict[str, Any], rcfg: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    cal_set = set(ra["cal_5y"])
    lk = {}
    for r in ra["elig_pools"][st].to_dict("records"):
        lk[(str(r["buy_date"])[:10], str(r.get("c6") or r.get("code")).zfill(6))] = r
    rets, exdts = [], []
    for row in df.to_dict("records"):
        key = (str(row["buy_date"])[:10], str(row["c6"]).zfill(6))
        src = lk.get(key)
        if src is None:
            rets.append(float(row["net_ret_030"]))
            exdts.append(str(row["exit_date"])[:10])
        else:
            res = ise.sim_trade_causal(src, st, ra, rcfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
            rets.append(float(res["net_ret"]))
            exdts.append(str(res["exit_date"])[:10])
    return pd.Series(rets, index=df.index), pd.Series(exdts, index=df.index)


def run_slot_wins(
    df: pd.DataFrame,
    mask: np.ndarray | pd.Series,
    rk_col: str | pd.Series,
    ret_col: str,
    c3_map: dict[str, float],
    cal_dts: list[str],
    strict_gt: bool = True,
    tie_cols: list[str] | None = None,
    use_hhmm: bool = False,
) -> dict[str, Any]:
    sub = df[np.asarray(mask, dtype=bool)].copy()
    sub["_rk"] = rk_col[np.asarray(mask, dtype=bool)] if isinstance(rk_col, pd.Series) else sub[rk_col]
    sl = sim_1slot_generic(sub, "_rk", strict_gt=strict_gt, tie_cols=tie_cols, use_hhmm=use_hhmm)
    return eval_wins(sl, ret_col, c3_map, cal_dts)
