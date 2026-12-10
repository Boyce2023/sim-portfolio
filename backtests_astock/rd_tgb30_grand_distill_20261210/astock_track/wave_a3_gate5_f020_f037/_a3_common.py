#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_a3_common.py — Shared plugin loader, causal lookup builder, and L1 evaluators for Wave A3 Gate 5."""
from __future__ import annotations

import importlib.util
import os
import sys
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
LAB = SIM / "factor_lab"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
W4A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave4a_s44_final_showdown"
W5B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
OUT_DIR = Path(__file__).resolve().parent

for _p in (LAB, W2A_DIR, W2B_DIR, W4A_DIR, W5B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _kit_core as kc  # noqa: E402
import _w2b_lib as w2b  # noqa: E402

PLUGINS = {
    "F020": LAB / "plugins/f020_leader_break_midtier_veto.py",
    "F025": LAB / "plugins/f025_rebound_zt_high_gap_overdraft.py",
    "F027": LAB / "plugins/f027_dormant_dredge_no_memory_veto.py",
    "F029": LAB / "plugins/f029_high_open_intraday_dump_neg.py",
    "F031": LAB / "plugins/f031_high_freq_zt60_memory_gene.py",
    "F034": LAB / "plugins/f034_yizi_open_leak_turn_surge.py",
    "F036": LAB / "plugins/f036_mkt_yizi_cnt_extreme_regime.py",
    "F037": LAB / "plugins/f037_zero_inst_high_price_retail.py",
}


def load_plugin(fid: str) -> Any:
    p = PLUGINS[fid]
    spec = importlib.util.spec_from_file_location(f"plug_{fid}", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_lu_all(
    fids: list[str],
    target_pairs: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[tuple[str, str], dict[str, Any]]]]:
    mods = {fid: load_plugin(fid) for fid in fids}
    extra_cols: list[str] = []
    for m in mods.values():
        extra_cols.extend(m.FACTOR_META.get("extra_sfc_cols", []))
    sfc = kc.load_sfc(list(dict.fromkeys(extra_cols)))
    if target_pairs is not None:
        m_pair = pd.Series(list(zip(sfc["date"], sfc["code6"]))).isin(target_pairs).to_numpy(bool)
    else:
        m_pair = (sfc["date"] >= "2021-01-01").to_numpy(bool)
    lus: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for fid, mod in mods.items():
        df_f = mod.compute_sfc_factor(sfc)
        sub = df_f.loc[m_pair]
        cols = list(mod.FACTOR_META["factor_cols"])
        dts, c6s = sub["date"].tolist(), sub["code6"].tolist()
        arrs = {c: sub[c].tolist() for c in cols}
        lus[fid] = {(dts[i], c6s[i]): {c: arrs[c][i] for c in cols} for i in range(len(dts))}
    return sfc, lus


def eval_l1_with_thr(
    tag: str, l1: pd.DataFrame, sc: np.ndarray, km: np.ndarray, pack: dict[str, Any], thr: float = 70.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    mask = km & (sc >= thr) & l1["ret_use"].notna()
    sub = l1.loc[mask].copy()
    if sub.empty:
        cands = pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    else:
        cands = pd.DataFrame({
            "dt": sub["dt"], "exit_dt": sub["ed_use"], "hhmm": 925, "c6": sub["c6"],
            "name": sub["name"], "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
            "score": sc[mask], "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
            "buy_ao": sub["adj_open"].astype(float), "leg": "L1",
        }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"])
    ev = w2b.calc_slot1_5y_metrics(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"], keep_picked=True)
    pk5 = ev["FULL_5Y"]["_picked80"]
    bl7 = round(float((pk5["net_ret"].to_numpy(float) <= -0.07).mean() * 100.0), 1) if not pk5.empty else 0.0
    row = {
        "tag": tag, "thr": thr, "n_raw": int(len(cands)),
        "n_trades": ev["FULL_5Y"]["n"],
        "y21_24_n": ev["Y21_24"]["n"], "y21_24_nav80": ev["Y21_24"]["nav80x"],
        "y25_n": ev["Y2025"]["n"], "y25_nav80": ev["Y2025"]["nav80x"],
        "oos26_n": ev["OOS_2026"]["n"], "oos26_nav80": ev["OOS_2026"]["nav80x"],
        "nav80_5y": ev["FULL_5Y"]["nav80x"], "ex3_5y": ev["FULL_5Y"]["ex3_80x"],
        "mdd80": ev["FULL_5Y"]["mdd80%"], "wr80": ev["FULL_5Y"]["wr80%"],
        "avg80": ev["FULL_5Y"]["avg80%"], "bl7%": bl7,
    }
    return row, pk5
