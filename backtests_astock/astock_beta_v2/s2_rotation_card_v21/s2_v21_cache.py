#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_v21_cache.py
Strictly causal read-only environment loader for A-Share Beta V2.1 Strategy 2.
Reuses _cache_nofin_full / _cache_nofin_trunc_20241231 and s2_rotation_card/_cache_v2_extra,
and overrides 3-layer institutional lead & SW2 top-3 streak with strictly causal *_t1 columns
from pit_flash_ir_industry_heat_2021_2026.parquet (direct finite check, ignoring flash_avail_flag).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.dont_write_bytecode = True

V21_DIR = Path(__file__).resolve().parent
V2_CARD_DIR = V21_DIR.parent / "s2_rotation_card"
if str(V2_CARD_DIR) not in sys.path:
    sys.path.insert(0, str(V2_CARD_DIR))

import s2_v2_cache as s2c  # noqa: E402


def load_s2_v21_env(base_cdir: Path, extra_cdir: Path, cutoff_date: str | None = None, keep_v2_raw: bool = False) -> dict:
    """Load memory-lean V2.1 environment with strictly causal *_t1 heat and high/amount mmaps."""
    env = s2c.load_s2_env(base_cdir, extra_cdir)
    eff_cut = str(cutoff_date) if cutoff_date is not None else str(env["cutoff_date"])
    assert str(env["cutoff_date"]) == eff_cut, f"Cutoff mismatch: {env['cutoff_date']} vs {eff_cut}"

    T, N = env["T"], env["N"]
    K2, unk2 = env["K2"], env["unk2"]
    dates = env["dates"]
    d2i = {str(d): i for i, d in enumerate(dates)}
    s2i = {str(nm): i for i, nm in enumerate(env["sw2_names"])}

    # Read strictly causal *_t1 columns directly from IR_HEAT_PARQ (never gated by flash_avail_flag)
    ih = pd.read_parquet(
        s2c.IR_HEAT_PARQ,
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days_t1",
        ],
    )
    pa.default_memory_pool().release_unused()
    ih["d"] = ih["trade_date"].astype(str).str.slice(0, 10)
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= str(dates[0])) & (ih["d"] <= eff_cut)]

    k2_inst3_t1 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_strk_t1 = np.zeros((T, K2), dtype=np.float32)
    for r in ih.itertuples(index=False):
        ti = d2i.get(str(r.d), -1)
        ki = s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0:
            if pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
                k2_inst3_t1[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
            if pd.notna(r.top3_streak_days_t1):
                k2_strk_t1[ti, ki] = float(r.top3_streak_days_t1)
    del ih

    sw2 = env["sw2"]
    inst3_t1 = np.full((T, N), np.nan, dtype=np.float32)
    strk_t1 = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        g2 = sw2[t]
        ok2 = (g2 >= 0) & (g2 < K2) & (g2 != unk2)
        inst3_t1[t, ok2] = k2_inst3_t1[t, g2[ok2]]
        strk_t1[t, ok2] = k2_strk_t1[t, g2[ok2]]

    sl = slice(env["i0"], env["i_end"])
    m_d20 = np.load(base_cdir / "f_sw2_desoe_20d.npy", mmap_mode="r")
    env["_mmaps"].append(m_d20)
    sw2_d20 = m_d20[sl]

    if keep_v2_raw:
        env["h_lead_v2_raw"] = env["h_lead"]
        env["sw2_el_v2_raw"] = env["sw2_el"]
        env["k_streak_v2_raw"] = env["k_streak"]
        env["sw2_streak_v2_raw"] = env["sw2_streak"]

    env["k2_inst3_t1"] = k2_inst3_t1
    env["h_lead"] = inst3_t1
    env["sw2_inst_lead3_t1"] = inst3_t1
    env["k_streak"] = k2_strk_t1
    env["sw2_streak"] = strk_t1
    env["sw2_el"] = (
        0.35 * np.nan_to_num(sw2_d20, nan=0.5)
        + 0.35 * np.nan_to_num(env["sw2_d5"], nan=0.5)
        + 0.15 * np.clip(np.nan_to_num(env["sw2_zt5"], nan=0.0) * 10.0, 0.0, 1.0)
        + 0.15 * np.nan_to_num(np.where(np.isfinite(inst3_t1), np.clip((inst3_t1 + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
    ).astype(np.float32)

    # Mmap slices for pure buy-point MFE & volume-surge audit
    for key, fn in (("ah", "adj_high.npy"), ("amt_y", "amount_yuan.npy")):
        mm = np.load(base_cdir / fn, mmap_mode="r")
        env["_mmaps"].append(mm)
        env[key] = mm[sl]

    return env


def build_v21_trunc_caches(base_tr: Path, extra_tr: Path, cutoff_date: str) -> None:
    """Build strictly causal truncated extra cache inside isolated tmp directory."""
    s2c.build_v2_extra_cache(base_tr, extra_tr, cutoff_date=cutoff_date, force=True)


def close_s2_v21_env(env: dict) -> None:
    s2c.close_s2_env(env)
