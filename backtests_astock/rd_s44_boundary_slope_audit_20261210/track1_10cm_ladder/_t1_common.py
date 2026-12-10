#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_common.py — Shared paths, bucket decay stats, and batch SV_ORG_60D loader for Track 1."""
from __future__ import annotations

import datetime
import os
import sys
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
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAR = SIM / "backtests_astock/rd_s44_marathon_20261209"
W2A_DIR = MAR / "wave2a_10cm_ladder_ablation"
W4A_DIR = MAR / "wave4a_s44_final_showdown"
W5B_DIR = MAR / "wave5b_forward_mirror_audit"
S7B_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
A3_DIR = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock_track/wave_a3_gate5_f020_f037"
S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
S41_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
W2B_DIR = MAR / "wave2b_20cm_ablation_merge"
W3A_DIR = MAR / "wave3a_live_parity_and_20cm_drill"
S42_ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"

for _p in (
    W5B_DIR, W4A_DIR, W2A_DIR, S7B_DIR, A3_DIR, S42_LAD_DIR, S41_DIR,
    YF_DIR, W1C_DIR, W2B_DIR, W3A_DIR, S42_ATT_DIR, SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def load_sv_org60_batch(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Vectorized exact replica of astock_attention_pit_helper.load_2to3_survey_org60 for (sig_date, c6) pairs."""
    sv_pq = SIM / "data/attention_pit/inst_survey_pit_2021_2026.parquet"
    if not pairs or not sv_pq.exists():
        return {p: 0 for p in pairs}
    c_set = {str(c).strip()[-6:].zfill(6) for _, c in pairs}
    df = pd.read_parquet(sv_pq, columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
    df["c6"] = df["code6"].astype(str).str[-6:].str.zfill(6)
    df = df[df["c6"].isin(c_set)].copy()
    if df.empty:
        return {p: 0 for p in pairs}
    df["av"] = df["pit_avail_date"].astype(str).str[:10]
    df["sd"] = df["survey_date"].astype(str).str[:10]
    df["cnt"] = pd.to_numeric(df["org_cnt"], errors="coerce").fillna(0).astype(int)
    by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in df.groupby("c6", sort=False):
        by_c[str(c6)] = (grp["av"].to_numpy(str), grp["sd"].to_numpy(str), grp["cnt"].to_numpy(int))
    out: dict[tuple[str, str], int] = {}
    for sd_raw, c_raw in set(pairs):
        sd = str(sd_raw)[:10]
        c6 = str(c_raw).strip()[-6:].zfill(6)
        tup = by_c.get(c6)
        if tup is None or not sd[:4].isdigit():
            out[(sd, c6)] = 0
            continue
        lo = (datetime.date.fromisoformat(sd) - datetime.timedelta(days=59)).isoformat()
        av_a, sd_a, cnt_a = tup
        m = (av_a <= sd) & (sd_a >= lo) & (sd_a <= sd)
        out[(sd, c6)] = int(cnt_a[m].sum()) if m.any() else 0
    return out


def calc_bucket_stats(
    df: pd.DataFrame,
    strat: str,
    factor_name: str,
    val_col: str,
    bins: list[tuple[str, float, float, bool, bool]],
    dt_col: str = "dt",
    ret_col: str = "net_ret_080",
) -> list[dict[str, Any]]:
    """Compute per-bucket n, wr%, avg%, med%, bl7% across 2021-2024, 2025, 2026_OOS, and 5Y_ALL."""
    dts = df[dt_col].astype(str).str[:10]
    vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy(float)
    rets = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(float)
    periods = [
        ("21_24", (dts >= "2021-11-16") & (dts <= "2024-12-31")),
        ("2025", (dts >= "2025-01-01") & (dts <= "2025-12-31")),
        ("26_OOS", (dts >= "2026-01-01") & (dts <= "2026-12-03")),
        ("5Y_ALL", (dts >= "2021-11-16") & (dts <= "2026-12-03")),
    ]
    rows: list[dict[str, Any]] = []
    for b_idx, (lbl, lo, hi, inc_lo, inc_hi) in enumerate(bins):
        if np.isnan(lo) and np.isnan(hi):
            mb = np.isnan(vals)
        else:
            m_lo = (vals >= lo) if inc_lo else (vals > lo)
            m_hi = (vals <= hi) if inc_hi else (vals < hi)
            mb = m_lo & m_hi
        rec: dict[str, Any] = {"strategy": strat, "factor": factor_name, "bin_idx": b_idx, "bucket": lbl}
        for p_lbl, pm in periods:
            sub_r = rets[mb & pm & np.isfinite(rets)]
            n = int(len(sub_r))
            rec[f"{p_lbl}_n"] = n
            if n == 0:
                rec[f"{p_lbl}_wr%"] = np.nan
                rec[f"{p_lbl}_avg%"] = np.nan
                rec[f"{p_lbl}_med%"] = np.nan
                rec[f"{p_lbl}_bl7%"] = np.nan
            else:
                rec[f"{p_lbl}_wr%"] = round(float((sub_r > 0).mean() * 100.0), 1)
                rec[f"{p_lbl}_avg%"] = round(float(sub_r.mean() * 100.0), 2)
                rec[f"{p_lbl}_med%"] = round(float(np.median(sub_r) * 100.0), 2)
                rec[f"{p_lbl}_bl7%"] = round(float((sub_r < -0.07).mean() * 100.0), 1)
        rows.append(rec)
    return rows
