#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_astock_pools.py — Unify raw/untruncated 2Y astock scored candidate pools."""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

from _w2_data_loader import RAW_DIR, STRAT_SCALE, W2_PKL, W8_DIR


def _norm_10cm(df: pd.DataFrame, sid: str, thr_def: float) -> pd.DataFrame:
    d = df[df["sig_date"].astype(str) >= "2025-01-01"].copy()
    sc = d["s45_score"].to_numpy(float)
    thr = d["thr_vec"].to_numpy(float) if "thr_vec" in d else np.full(len(d), thr_def)
    r80 = d["net_ret_080"].to_numpy(float)
    r120 = (1.0 + r80) / 0.992 * 0.988 - 1.0
    is_pass = d["pass_s45_base"].to_numpy(bool) if "pass_s45_base" in d else (sc >= thr)
    return pd.DataFrame({
        "sid": sid,
        "sig_date": d["sig_date"].astype(str).str[:10],
        "buy_date": d["dt"].astype(str).str[:10],
        "code6": d["c6"].astype(str).str.zfill(6),
        "score": sc,
        "thr": thr,
        "is_pass": is_pass,
        "norm_margin": (sc - thr) / STRAT_SCALE[sid],
        "ratio_score": sc / np.maximum(thr, 1.0),
        "native_net120": r120,
    })


def _norm_20cm(df: pd.DataFrame, sid: str) -> pd.DataFrame:
    d = df[df["sig_date"].astype(str) >= "2025-01-01"].copy()
    sc = d["score"].to_numpy(float)
    thr = np.full(len(d), 70.0)
    gates = d["gates_active"].to_numpy(bool) if "gates_active" in d else np.ones(len(d), dtype=bool)
    return pd.DataFrame({
        "sid": sid,
        "sig_date": d["sig_date"].astype(str).str[:10],
        "buy_date": d["buy_date"].astype(str).str[:10],
        "code6": d["code6"].astype(str).str.zfill(6),
        "score": sc,
        "thr": thr,
        "is_pass": gates & (sc >= 70.0),
        "norm_margin": (sc - thr) / STRAT_SCALE[sid],
        "ratio_score": sc / 70.0,
        "native_net120": d["net_ret_120"].to_numpy(float),
    })


def load_astock_raw_pool() -> pd.DataFrame:
    """Load full pre-threshold 2025-2026 scored candidate pool across all 8 astock strategies."""
    parts = [
        _norm_10cm(pickle.load(open(RAW_DIR / "raw_1to2.pkl", "rb")), "s_1to2", 304.8),
        _norm_10cm(pickle.load(open(RAW_DIR / "raw_2to3.pkl", "rb")), "s_2to3", 90.0),
        _norm_10cm(pickle.load(open(RAW_DIR / "raw_3to4.pkl", "rb")), "s_3to4", 90.0),
        _norm_10cm(pickle.load(open(RAW_DIR / "raw_4to5.pkl", "rb")), "s_4to5", 114.0),
        _norm_20cm(pd.read_parquet(W8_DIR / "l1_5y_pool.parquet"), "s_20cm_l1_lowopen"),
        _norm_20cm(pd.read_parquet(W8_DIR / "l2_5y_pool.parquet"), "s_20cm_l2_inst"),
        _norm_20cm(pd.read_parquet(W8_DIR / "l4_5y_pool.parquet"), "s_20cm_l4_v11"),
    ]
    w2 = pickle.load(open(W2_PKL, "rb"))["pool"]
    sh = w2[w2["sid"] == "s_high"].copy()
    if not sh.empty:
        parts.append(pd.DataFrame({
            "sid": "s_high",
            "sig_date": sh["sig_date"].astype(str).str[:10],
            "buy_date": sh["buy_date"].astype(str).str[:10],
            "code6": sh["code6"].astype(str).str.zfill(6),
            "score": sh["score"].to_numpy(float),
            "thr": sh["thr"].to_numpy(float),
            "is_pass": sh["is_pass_base"].to_numpy(bool),
            "norm_margin": (sh["score"].to_numpy(float) - sh["thr"].to_numpy(float)) / STRAT_SCALE["s_high"],
            "ratio_score": sh["score"].to_numpy(float) / sh["thr"].to_numpy(float),
            "native_net120": sh["net_ret_120"].to_numpy(float),
        }))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["sig_date", "code6", "norm_margin"], ascending=[True, True, False]).reset_index(drop=True)
