#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_common.py — Shared Track 3 paths, CSI1000 distance, B1 recency decay & bucket helpers."""
from __future__ import annotations

import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
MAR = SIM / "backtests_astock/rd_s44_marathon_20261209"
T3_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
CSI1000_JSON = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json"

for _p in (
    MAR / "wave5b_forward_mirror_audit",
    MAR / "wave4a_s44_final_showdown",
    MAR / "wave3a_live_parity_and_20cm_drill",
    MAR / "wave2b_20cm_ablation_merge",
    MAR / "wave2c_high_special_ablation_merge",
    MAR / "wave2a_10cm_ladder_ablation",
    MAR / "wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204",
    SIM / "backtests_astock/rd_20cm_unified_pwl_20261204",
    SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def load_c1k_dist_map() -> dict[str, float]:
    raw = json.loads(CSI1000_JSON.read_text(encoding="utf-8"))
    pts = sorted((str(k)[:10], float(v)) for k, v in raw.items())
    return {
        pts[i][0]: (pts[i][1] / (sum(x[1] for x in pts[i - 19 : i + 1]) / 20.0) - 1.0)
        for i in range(19, len(pts))
    }


def compute_b1_details(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    """Compute strictly <= sig_date B1_250, B1_120, B1_60, min_age & linear decay sum."""
    need: dict[str, set[str]] = defaultdict(set)
    for sd, c6 in pairs:
        if sd and str(sd)[:4].isdigit():
            need[str(c6).zfill(6)].add(str(sd)[:10])
    if not need:
        return {}
    fc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "adj_close", "ret", "ret_20d", "is_zt", "streak"],
        filters=[("code6", "in", sorted(need.keys()))],
    ).to_pandas()
    fc["date"] = fc["date"].astype(str).str[:10]
    fc["code6"] = fc["code6"].astype(str).str.zfill(6)
    fc = fc.sort_values(["code6", "date"], kind="mergesort")
    out: dict[tuple[str, str], dict[str, float]] = {}
    for c6, grp in fc.groupby("code6", sort=False):
        dts = grp["date"].to_numpy()
        d2i = {str(d): i for i, d in enumerate(dts)}
        ac = pd.to_numeric(grp["adj_close"], errors="coerce").to_numpy(np.float64)
        ret = pd.to_numeric(grp["ret"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        r20 = pd.to_numeric(grp["ret_20d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        is_zt = grp["is_zt"].fillna(False).to_numpy(bool)
        stk = pd.to_numeric(grp["streak"], errors="coerce").fillna(0).to_numpy(np.int32)
        m = len(dts)
        pac = np.empty(m, dtype=np.float64)
        pac[0] = ac[0] / (1.0 + ret[0]) if (1.0 + ret[0]) > 0 else ac[0]
        pac[1:] = ac[:-1]
        sp_thr = 0.15 if str(c6).startswith(("30", "688", "689")) else 0.095
        r20_p = np.zeros(m, dtype=np.float64)
        r20_p[1:] = r20[:-1]
        iso = (is_zt | (ret >= sp_thr)) & (r20_p < 0.25) & (stk <= 2)
        for sd in need[str(c6)]:
            pos = d2i.get(sd, -1)
            if pos < 1:
                continue
            lo = max(1, pos - 250)
            ages: list[int] = []
            last_s = -999
            for s in np.flatnonzero(iso[lo:pos]) + lo:
                if s - last_s < 8:
                    continue
                hi_u = min(pos + 1, s + 11)
                if hi_u <= s + 1 or ac[s] <= pac[s]:
                    continue
                sub_ac = ac[s + 1 : hi_u]
                if np.any((sub_ac > 0) & (sub_ac <= pac[s] + 0.30 * (ac[s] - pac[s]))):
                    ages.append(int(pos - s))
                    last_s = int(s)
            out[(sd, str(c6))] = {
                "b1_250": float(len(ages)),
                "b1_180": float(sum(1 for a in ages if a <= 180)),
                "b1_120": float(sum(1 for a in ages if a <= 120)),
                "b1_60": float(sum(1 for a in ages if a <= 60)),
                "b1_min_age": float(min(ages)) if ages else 999.0,
                "b1_decay": float(sum(max(0.0, 1.0 - a / 250.0) for a in ages)),
            }
    return out
