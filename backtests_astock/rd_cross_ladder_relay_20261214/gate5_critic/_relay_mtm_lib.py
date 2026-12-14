#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_relay_mtm_lib.py — Exact 80bps MTM recomputer & DtDefer verifier for exit-tree overrides."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"


def load_sfc_daily_map(codes: set[str], min_dt: str = "2021-11-01") -> dict[str, dict[str, Any]]:
    """Build per-code daily arrays from SFC PIT (dates, d2i, open, high, low, close, ac, adjf, pre_close, is_zt)."""
    cols = ["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret"]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["date"] = df["date"].astype(str).str[:10]
    df = df[df["code6"].isin(codes) & (df["date"] >= min_dt)].sort_values(["code6", "date"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].tolist()
        cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        adjf = np.where((cl > 0) & np.isfinite(ac) & (ac > 0), ac / cl, g["qfq_factor"].fillna(1.0).to_numpy(float))
        pc = g["pre_close"].to_numpy(float)
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        zt_px = np.round(pc * 1.10 + 1e-9, 2)
        dt_px = np.round(pc * 0.90 + 1e-9, 2)
        out[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": op, "high": hi, "low": lo, "close": cl, "pre_close": pc,
            "ac": ac, "adjf": adjf, "zt_px": zt_px, "dt_px": dt_px,
            "is_zt": (cl >= zt_px - 0.005) & (cl > 0),
            "is_dt_close": (cl <= dt_px + 0.005) & (cl > 0),
            "is_yizi_dt": (op <= dt_px + 0.005) & (hi <= dt_px + 0.005) & (cl > 0),
        }
    return out


def recompute_exit_mtm(
    dc: dict[str, Any], buy_date: str, orig_mtm_json: str | list,
    new_exit_date: str, new_exit_hhmm: int, new_exit_px_raw: float,
    fee_rt: float = 0.0080,
) -> tuple[float, str]:
    """Recompute exact net_ret & daily mtm_pairs_json preserving exact buy_adj from baseline day0 MTM."""
    pairs0 = json.loads(orig_mtm_json) if isinstance(orig_mtm_json, str) else orig_mtm_json
    b0 = dc["d2i"][buy_date]
    ex_i = dc["d2i"][new_exit_date]
    assert ex_i > b0, f"T+1 VIOLATION: exit {new_exit_date} <= buy {buy_date}"
    m0 = float(pairs0[0][1])
    buy_adj = float(dc["ac"][b0]) / m0
    exit_adj = float(new_exit_px_raw) * float(dc["adjf"][ex_i])
    net_ret = (exit_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_i + 1):
        if tk < ex_i:
            ac_t = float(dc["ac"][tk]) if (np.isfinite(dc["ac"][tk]) and dc["ac"][tk] > 0) else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (exit_adj * (1.0 - fee_rt)) / prev_adj
        pairs.append([dc["dates"][tk], float(m)])
    tie_err = abs(float(np.prod([x[1] for x in pairs])) - 1.0 - net_ret)
    assert tie_err < 1e-8, f"MTM tie-out failed: {tie_err}"
    return float(net_ret), json.dumps(pairs)


def make_exit_override_post_pool(
    sfc_map: dict[str, dict[str, Any]],
    override_map: dict[tuple[str, str, str], dict[str, Any]],
    fee_rt: float = 0.0080,
):
    """Build a post_pool hook overriding (exit_date, exit_hhmm, net_ret, mtm_pairs_json) for matched trades."""
    def _apply(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        for idx in range(len(d)):
            if bool(d.at[idx, "is_untrig"]) if pd.notna(d.at[idx, "is_untrig"]) else False:
                continue
            key = (str(d.at[idx, "sid"]), str(d.at[idx, "buy_date"])[:10], str(d.at[idx, "code6"]).zfill(6))
            ov = override_map.get(key)
            if ov is None:
                continue
            dc = sfc_map.get(key[2])
            if dc is None or key[1] not in dc["d2i"] or ov["exit_date"] not in dc["d2i"]:
                continue
            nr, mp = recompute_exit_mtm(
                dc, key[1], d.at[idx, "mtm_pairs_json"],
                str(ov["exit_date"])[:10], int(ov["exit_hhmm"]), float(ov["exit_px_raw"]), fee_rt=fee_rt,
            )
            d.at[idx, "exit_date"] = str(ov["exit_date"])[:10]
            d.at[idx, "exit_hhmm"] = int(ov["exit_hhmm"])
            d.at[idx, "net_ret"] = float(nr)
            d.at[idx, "mtm_pairs_json"] = mp
        return d

    def _post(v2: pd.DataFrame, v3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        return _apply(v2), _apply(v3)
    return _post
