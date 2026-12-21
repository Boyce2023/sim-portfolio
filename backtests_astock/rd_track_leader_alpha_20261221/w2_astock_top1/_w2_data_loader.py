#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_data_loader.py — Load SSOT signals, 221 pools, 2Y PIT tape matrices, CSI300, and astock raw pools."""
from __future__ import annotations

import json, os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_ROOT = SIM / "backtests_astock/rd_track_leader_alpha_20261221"
A1_PQ = OUT_ROOT / "a1_tape_identity_5y_pit.parquet"
C1_PQ = SIM / "backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
L3_JSON = SIM / "data/mainline_master/l3_core_pools_latest.json"
IDX_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
RAW_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache"
W8_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w8_factor_prune_20cm/_cache"
W2_PKL = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/_cache/w2_scored_pools_2y.pkl"

STRAT_SCALE = {
    "s_1to2": 300.0, "s_2to3": 100.0, "s_3to4": 100.0, "s_4to5": 100.0,
    "s_high": 100.0, "s_20cm_l4_v11": 70.0, "s_20cm_l2_inst": 70.0, "s_20cm_l1_lowopen": 70.0,
}


def load_l3_meta() -> tuple[dict[str, list[str]], dict[str, str], dict[str, str], dict[str, str]]:
    raw = json.loads(L3_JSON.read_text(encoding="utf-8"))
    l1_to_g = {l1: g for g, l1s in raw["groups"].items() for l1 in l1s}
    l3_codes, seg2id, l3_group, l3_l1 = {}, {}, {}, {}
    idx = 1
    for l1, arr in raw["l1_segments"].items():
        for it in arr:
            lid = f"L3_{idx:03d}"
            seg = str(it["seg"]).strip()
            l3_codes[lid] = list(dict.fromkeys(str(c).zfill(6) for c in it["codes"]))
            seg2id[seg] = lid
            l3_l1[lid] = l1
            l3_group[lid] = l1_to_g.get(l1, "其他")
            idx += 1
    return l3_codes, seg2id, l3_group, l3_l1


def load_market_ctx() -> dict[str, Any]:
    l3_codes, seg2id, l3_group, l3_l1 = load_l3_meta()
    c1 = pd.read_parquet(C1_PQ)
    hs300 = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    df = pd.read_parquet(A1_PQ)
    df = df[df["trade_date"] >= "2024-12-01"].copy().reset_index(drop=True)
    dates = sorted(df["trade_date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(dates)}
    codes = sorted({c for cs in l3_codes.values() for c in cs} | set(df["code6"].unique()))
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    valid_m = np.zeros((T, N), dtype=bool)
    buyable_m = np.zeros((T, N), dtype=bool)
    ret_m = np.full((T, N), np.nan, dtype=np.float64)
    intra_m = np.full((T, N), np.nan, dtype=np.float64)
    open_ret_m = np.full((T, N), np.nan, dtype=np.float64)

    mask_v = (
        (~df["is_st"].fillna(True).astype(bool)) & (df["mkt"] != "30cm")
        & (df["amt_yi"].fillna(0.0) > 0.0) & (df["listed_days"].fillna(0) > 5)
        & df["ret"].notna() & (df["open"].fillna(0.0) > 0.0) & (df["close"].fillna(0.0) > 0.0) & (df["pre_close"].fillna(0.0) > 0.0)
    )
    dv = df.loc[mask_v]
    ti = dv["trade_date"].map(d2i).to_numpy()
    cj = dv["code6"].map(c2j).to_numpy()
    valid_m[ti, cj] = True
    ret_m[ti, cj] = dv["ret"].to_numpy(np.float64)
    intra_m[ti, cj] = (dv["close"] / dv["open"] - 1.0).to_numpy(np.float64)
    open_ret_m[ti, cj] = dv["open_ret"].to_numpy(np.float64)
    unbuy = (
        (dv["is_yizi"].fillna(0).to_numpy(int) == 1)
        | (dv["mkt"].isin(["SH10", "SZ10"]).to_numpy(bool) & (dv["open_ret"].to_numpy(np.float64) >= 0.095))
        | ((dv["mkt"].to_numpy() == "20cm") & (dv["open_ret"].to_numpy(np.float64) >= 0.195))
    )
    buyable_m[ti, cj] = ~unbuy
    l3_js = {lid: np.array([c2j[c] for c in cs if c in c2j], dtype=np.int32) for lid, cs in l3_codes.items()}
    hs_arr = np.array([float(hs300.get(d, np.nan)) for d in dates], dtype=np.float64)
    return {
        "c1": c1, "df": df, "dates": dates, "d2i": d2i, "codes": codes, "c2j": c2j,
        "l3_codes": l3_codes, "l3_js": l3_js, "seg2id": seg2id, "l3_group": l3_group, "l3_l1": l3_l1,
        "valid_m": valid_m, "buyable_m": buyable_m, "ret_m": ret_m, "intra_m": intra_m,
        "open_ret_m": open_ret_m, "hs300_arr": hs_arr,
    }
