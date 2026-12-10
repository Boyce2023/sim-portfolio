#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3c_lib.py — Shared strict-PIT price, 5m bar, D15 metrics, and chain-luck utilities for Wave 3C."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
MARATHON = SIM / "backtests_astock/rd_s44_marathon_20261209"
OUT_DIR = MARATHON / "wave3c_exit_and_interaction_audit"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W1C_DIR = MARATHON / "wave1c_abn_and_s4_refine"
W2A_DIR = MARATHON / "wave2a_10cm_ladder_ablation"
W2B_DIR = MARATHON / "wave2b_20cm_ablation_merge"
W2C_DIR = MARATHON / "wave2c_high_special_ablation_merge"

for _p in (
    SIM / "scripts",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
    SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209",
    W1C_DIR, W2A_DIR, W2B_DIR, W2C_DIR, OUT_DIR,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _hd_common as hdc  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402

PARQUET_5M_SRCS = [
    (SIM / "data/all_strategies_5m_complete_pit.parquet", "c6", "date", "hhmm_int"),
    (SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet", "c6", "date", "hhmm_int"),
    (SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet", "c6", "date", "hhmm_int"),
    (SIM / "backtests_astock/rd_v25_overfitting_audit_20261203/_tmp_caches/bs_5m_true_fut.parquet", "c6", "dt", "hhmm"),
    (SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/bs_5m_rebuild_backfill.parquet", "c6", "dt", "hhmm"),
    (SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/bs_5m_4to5_patch.parquet", "c6", "dt", "hhmm"),
    (SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet", "c6", "date", "hhmm_int"),
    (W1C_DIR / "_cache/abn12_5m_bars.parquet", "c6", "dt", "hhmm_int"),
]


def build_unified_px_map(assets: dict[str, Any], px_b: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge hd_px_dict (to 2026-12-08) with ca+tf daily_by_code so all 10cm/20cm stocks have normalized keys."""
    out: dict[str, dict[str, Any]] = {}
    for c6, dc in px_b["px_dict"].items():
        out[str(c6).zfill(6)] = dc
    ca_dbc = assets["ra_full"]["c_assets_aug"]["daily_by_code"]
    tf_dbc = assets["P"]["tf_data_full"]["daily_by_code"]
    for c6 in (set(ca_dbc.keys()) | set(tf_dbc.keys())) - set(out.keys()):
        src = ca_dbc.get(c6)
        tf_s = tf_dbc.get(c6)
        if src is None:
            src = tf_s
        elif tf_s is not None and tf_s["dates"][-1] > src["dates"][-1]:
            # Splice tf dates strictly after src[-1]
            cut = src["dates"][-1]
            idx_n = [i for i, d in enumerate(tf_s["dates"]) if d > cut]
            if idx_n:
                merged = {}
                new_dts = list(src["dates"]) + [tf_s["dates"][i] for i in idx_n]
                merged["dates"] = new_dts
                merged["d2i"] = {d: i for i, d in enumerate(new_dts)}
                for k in ("open_raw", "high_raw", "low_raw", "close_raw", "ao", "ah", "al", "ac", "pac", "adjf", "ht", "is_zt", "is_ldt", "zt_px", "dt_px"):
                    merged[k] = np.concatenate([np.asarray(src[k]), np.asarray(tf_s[k])[idx_n]])
                src = merged
        if src is None:
            continue
        op_r = np.asarray(src["open_raw"], float)
        hi_r = np.asarray(src["high_raw"], float)
        cl_r = np.asarray(src["close_raw"], float)
        dt_p = np.asarray(src["dt_px"], float)
        is_dt = np.asarray(src["is_ldt"], bool) | (np.isfinite(dt_p) & (cl_r <= dt_p + 0.005))
        is_yz_dt = is_dt & (op_r <= dt_p + 0.005) & (hi_r <= dt_p + 0.005)
        out[str(c6).zfill(6)] = {
            "code6": str(c6).zfill(6),
            "dates": list(src["dates"]),
            "d2i": dict(src["d2i"]),
            "open": op_r, "high": hi_r, "close": cl_r,
            "adjf": np.asarray(src["adjf"], float),
            "ao": np.asarray(src["ao"], float),
            "ac": np.asarray(src["ac"], float),
            "is_zt": np.asarray(src["is_zt"], bool),
            "is_dt": is_dt,
            "is_yizi_dt": is_yz_dt,
            "dt_px": dt_p,
        }
    return out


def load_unified_5m_bars(assets: dict[str, Any], need_codes: set[str]) -> dict[tuple[str, str], np.ndarray]:
    """Load 5m bars [hhmm_int, open, high, low, close, volume, amount] for need_codes from engines & local parquets."""
    lu: dict[tuple[str, str], np.ndarray] = {}
    for mp in (assets["ra_full"]["c_assets_aug"]["b5m"], assets["P"]["tf_data_full"]["b5m"], assets["P"]["c_aug_45_b5m"]):
        for (c6, dt), arr in mp.items():
            c6z = str(c6).zfill(6)
            if c6z in need_codes and (c6z, str(dt)[:10]) not in lu and arr is not None and len(arr) > 0:
                lu[(c6z, str(dt)[:10])] = np.asarray(arr, dtype=np.float64)
    c_list = sorted(need_codes)
    for fp, cc, dc, hc in PARQUET_5M_SRCS:
        if not fp.exists():
            continue
        dset = ds.dataset(str(fp), format="parquet")
        cols = [cc, dc, hc, "open", "high", "low", "close", "volume", "amount"]
        tbl = dset.to_table(columns=cols, filter=ds.field(cc).isin(c_list))
        pdf = tbl.to_pandas()
        if pdf.empty:
            continue
        pdf["_c6"] = pdf[cc].astype(str).str.zfill(6)
        pdf["_dt"] = pdf[dc].astype(str).str[:10]
        pdf["_hh"] = pdf[hc].astype(str).str.replace(":", "", regex=False).astype(int)
        pdf = pdf.sort_values(["_c6", "_dt", "_hh"], kind="mergesort")
        for (c6z, dt), grp in pdf.groupby(["_c6", "_dt"], sort=False):
            if (c6z, dt) not in lu:
                lu[(c6z, dt)] = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
    return lu


def load_severe_resets_map(asof: str = "2026-12-08") -> dict[str, list[str]]:
    fp = SIM / "data/kpl/severe_his.json"
    if not fp.exists():
        return {}
    rows = json.loads(fp.read_text(encoding="utf-8")).get("rows", [])
    res: dict[str, set[str]] = {}
    for r in rows:
        if len(r) >= 19 and any(k in str(r[2]) for k in ("10日100", "30日200", "同向异动", "停牌核查")):
            dt = str(r[18])[:10]
            if "2025-12-01" <= dt <= asof:
                res.setdefault(str(r[0]).zfill(6), set()).add(dt)
    return {k: sorted(v) for k, v in res.items()}


def double_dev_px_buf(
    c6: str, dc: dict[str, Any], k: int, sh_map: dict[str, float], sz_map: dict[str, float],
    ratio: float = 0.93, resets: list[str] | None = None,
) -> float:
    """Strictly causal 10d100/30d200 buffer price using k-1 index close (optional severe_his reset floor)."""
    if k < 1:
        return 99999.0
    imap = sh_map if str(c6).startswith("60") else sz_map
    cur_d, prev_d = dc["dates"][k], dc["dates"][k - 1]
    ir = imap.get(prev_d)
    adj_k = float(dc["adjf"][k])
    if not ir or adj_k <= 0:
        return 99999.0
    floor_d = max([rd for rd in (resets or []) if rd < cur_d], default="1900-01-01")
    bp = 99999.0
    for win, dev in ((10, ratio), (30, 1.0 + ratio)):
        for m in range(1, min(win + 1, k + 1)):
            p = k - m
            pd_s = dc["dates"][p]
            if pd_s < floor_d:
                break
            bi = imap.get(pd_s)
            bc = float(dc["ac"][p]) / adj_k
            if bi and bc > 0:
                bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
    return float(bp)


def eval_d15_s43(r30: dict, r80: dict, scope: str, scheme: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    wins = [("25", "2025-01-02", "2025-12-31"), ("26a", "2026-01-01", "2026-09-30"),
            ("26b", "2026-10-15", "2026-12-03"), ("26", "2026-01-01", "2026-12-03"),
            ("2Y", "2025-01-02", "2026-12-03")]
    row: dict[str, Any] = {"scope": scope, "scheme": scheme, **(extra or {})}
    for wn, lo, hi in wins:
        m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        row[f"{wn}_n"], row[f"{wn}_80x"] = m80["n"], m80["nav_x"]
        row[f"{wn}_c300x"], row[f"{wn}_ex300x"], row[f"{wn}_ex3x"] = m80["c300_x"], m80["ex300_x"], m80["ex3_x"]
        row[f"{wn}_mdd"], row[f"{wn}_cal"], row[f"{wn}_wr"] = m80["mdd%"], m80["calmar"], m80["wr%"]
    row["25_30x"] = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2025-01-02", "2025-12-31")["nav_x"]
    row["26_30x"] = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2026-01-01", "2026-12-03")["nav_x"]
    row["2Y_30x"] = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2025-01-02", "2026-12-03")["nav_x"]
    return row
