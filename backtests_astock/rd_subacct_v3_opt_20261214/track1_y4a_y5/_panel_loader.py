#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_panel_loader.py — Fast shared loader for daily panel, abn resets, and 5m PIT bars."""
from __future__ import annotations

import pickle
from typing import Any

import pandas as pd

from _data_pit import CACHE_DIR
from _data_5m_kpl import load_5m_pit_only


def load_panel_dict() -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(CACHE_DIR / "_daily_panel.parquet").sort_values(["code6", "date"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        out[str(c6).zfill(6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)}, "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float),
            "qfq": g["qfq_factor"].to_numpy(float), "adj_close": g["adj_close"].to_numpy(float),
            "ret": g["ret"].fillna(0.0).to_numpy(float),
            "zt_px": g["zt_px"].to_numpy(float), "dt_px": g["dt_px"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "open_at_dt": g["open_at_dt"].fillna(False).to_numpy(bool),
            "close_at_dt": g["close_at_dt"].fillna(False).to_numpy(bool),
        }
    return out


def load_abn_resets() -> dict[str, tuple[list[str], list[str]]]:
    with open(CACHE_DIR / "_abn_resets.pkl", "rb") as f:
        return pickle.load(f)


def load_5m_for_pool(pool_df: pd.DataFrame, panel: dict[str, dict[str, Any]]) -> dict[tuple[str, str], Any]:
    need_p: set[tuple[str, str]] = set()
    op_m: dict[tuple[str, str], float] = {}
    cl_m: dict[tuple[str, str], float] = {}
    for r in pool_df.itertuples(index=False):
        c6, bd = str(r.code6).zfill(6), str(r.date)[:10]
        stk = panel.get(c6)
        if not stk:
            continue
        b0 = stk["d2i"].get(bd)
        if b0 is None:
            continue
        for off in range(1, 8):
            if b0 + off < len(stk["dates"]):
                dk = stk["dates"][b0 + off]
                need_p.add((c6, dk))
                op_m[(c6, dk)] = float(stk["open"][b0 + off])
                cl_m[(c6, dk)] = float(stk["close"][b0 + off])
    return load_5m_pit_only(need_p, op_m, cl_m)
