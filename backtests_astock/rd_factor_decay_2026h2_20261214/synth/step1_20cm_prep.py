#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_20cm_prep.py — Prepare exact S4.5+F061 5Y unified atomic tables for L4, L2, L1."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2B_PKL = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl"

SD_L4 = 6.324420882616706
SD_L2 = 5.979453827899261
SD_L1 = 6.102494720850167
THR_L1 = 20.21573693817147


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.asarray(x, dtype=np.float64), xp, fp)


def _a_ok(df: pd.DataFrame, tbl: Any) -> np.ndarray:
    return (
        tbl.w1_ok_mask(df)
        & (df["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0)
        & (df["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0)
    )


def prepare_l4(base: dict[str, Any], pit: dict[str, Any], tbl: Any) -> pd.DataFrame:
    parts = []
    for dk, pk in [("d21_80", "21"), ("d25_80", "25")]:
        m = (base[dk]["sid"] == "s_20cm_l4_v11").to_numpy()
        df = base[dk].loc[m].copy().reset_index(drop=True)
        ps = pit[pk].loc[m].reset_index(drop=True)
        df["t1_margin_elig"] = ps["t1_margin_elig"].fillna(0.0).to_numpy(float)
        df["is_live"] = (dk == "d25_80")
        parts.append(df)
    d = pd.concat(parts, ignore_index=True)
    # Unbiased mother pool: open_ret in [-0.10, -0.03] & A1..A4<=18%
    op = d["open_ret"].to_numpy(float)
    m_pool = (op >= -0.10 - 1e-9) & (op <= -0.03 + 1e-9) & _a_ok(d, tbl)
    d = d.loc[m_pool].copy().reset_index(drop=True)
    # Apply S4.5 upgraded F05_sr slope & F08_yz20 gradient
    f_sr_old = d["f_sr"].to_numpy(float)
    f_yz_old = d["f_yz20"].to_numpy(float)
    f_sr_s45 = pwl(d["sr"].to_numpy(float), [0.099, 0.10, 0.15], [0.0, -2.5, -5.0])
    yz = d["yz20"].to_numpy(float)
    f_yz_s45 = np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0))
    d["f_sr_s45"] = f_sr_s45
    d["f_yz20_s45"] = f_yz_s45
    d_uni = ((f_sr_s45 - f_sr_old) + (f_yz_s45 - f_yz_old)) / SD_L4 * 10.0
    d["score_s45"] = d["score"].to_numpy(float) + d_uni
    d["gate_f061"] = d["t1_margin_elig"].to_numpy(float) > 0.5
    d["gate_sw2"] = d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
    d["gate_ice"] = d["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3
    d["gate_ov"] = ~d["is_ov_veto"].fillna(False).to_numpy(bool)
    d["km_non_sc"] = d["gate_f061"] & d["gate_sw2"] & d["gate_ice"] & d["gate_ov"]
    d["km_base"] = d["km_non_sc"] & (d["score_s45"].to_numpy(float) >= 70.0)
    d["score"] = d["score_s45"]
    return d


def prepare_l2(base: dict[str, Any], tbl: Any) -> pd.DataFrame:
    w2b = pickle.load(open(W2B_PKL, "rb"))
    l2_w = w2b["l2"][w2b["l2"]["dt"] < "2025-01-01"].copy()
    l2_w["buy_date"] = l2_w["dt"].astype(str).str[:10]
    l2_w["code6"] = l2_w["c6"].astype(str).str.zfill(6)
    l2_21 = base["d21_80"][base["d21_80"]["sid"] == "s_20cm_l2_inst"].copy().reset_index(drop=True)
    l2_21 = l2_21.merge(
        l2_w[["buy_date", "code6", "old_d_p1", "old_d_p2", "d_p3a", "hn_chg_pct", "brok_orgs90"]].drop_duplicates(["buy_date", "code6"]),
        on=["buy_date", "code6"], how="left",
    )
    mp = l2_21["m_pct"].fillna(0.5).to_numpy(float)
    op = l2_21["open_ret"].fillna(0.0).to_numpy(float)
    l2_21["sc_b"] = 0.0
    l2_21["sc_c_micro"] = -3.5 * pwl(mp, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0])
    l2_21["sc_c_op"] = pwl(op, [-0.06, -0.02, 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5])
    l2_21["sc_d_old"] = 2.5 * (0.6 * pwl(l2_21["zt60"].to_numpy(float), [0.0, 1.0, 3.0], [0.0, 0.4, 1.0]) + 0.4 * pwl(l2_21["w250"].to_numpy(float), [0.15, 0.45, 1.0], [0.0, 0.5, 1.0]))
    l2_21["sc_d_inst"] = 2.0 * pwl(l2_21["inst"].to_numpy(float), [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0])
    l2_21["sc_d_zsxq"] = 0.0
    l2_21["d_p1"] = l2_21["old_d_p1"].fillna(0.0).to_numpy(float)
    l2_21["d_p2"] = l2_21["old_d_p2"].fillna(0.0).to_numpy(float)
    l2_21["d_p3a"] = l2_21["d_p3a"].fillna(0.0).to_numpy(float)
    l2_21["is_live"] = False

    l2_25 = base["d25_80"][base["d25_80"]["sid"] == "s_20cm_l2_inst"].copy().reset_index(drop=True)
    l2_25["is_live"] = True
    # Fill missing d_p1 in d25_80 if column name differs
    if "d_p1" not in l2_25.columns:
        l2_25["d_p1"] = l2_25["score_pre_c2"] - (
            70.0 + (l2_25["score_l2"] - 4.5) / SD_L2 * 10.0 + 0.5
            + l2_25["d_p2"].fillna(0.0) + l2_25["d_p3a"].fillna(0.0)
            + l2_25["d_quad1"].fillna(0.0) + l2_25["d_nolead"].fillna(0.0)
        )
    d = pd.concat([l2_21, l2_25], ignore_index=True)
    d = d.loc[_a_ok(d, tbl)].copy().reset_index(drop=True)
    # Apply S4.5 L2_rk_slope (1.0 / 0.6 / 0.3)
    rk_new = np.where(d["amt_rk"] == 1, 1.0, np.where(d["amt_rk"] == 2, 0.6, 0.3))
    old_rk = d["rk_wt"].to_numpy(float)
    pz = d["p_zt_cnt"].fillna(0.0).to_numpy(float)
    d_core_delta = 3.0 * pwl(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - old_rk)
    d["sc_d_core_s45"] = d["sc_d_core"].fillna(0.0).to_numpy(float) + d_core_delta
    d["score_pre_s45"] = d["score_pre_c2"].to_numpy(float) + d_core_delta / SD_L2 * 10.0
    fs = d["fund_same_chg"].fillna(0.0).to_numpy(float)
    d["gate_c2_fund8"] = np.where(d["is_live"], fs < 8.0, d["l2_c2_ok"].fillna(True).to_numpy(bool))
    c2_el = d["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    d["score_s45"] = np.where((d["score_pre_s45"] >= 70.0) & c2_el, np.maximum(70.01, d["score_pre_s45"] - 5.0), d["score_pre_s45"])
    d["km_non_sc"] = d["gate_c2_fund8"].to_numpy(bool)
    d["km_base"] = d["km_non_sc"] & (d["score_pre_s45"].to_numpy(float) >= 70.0)
    d["score"] = d["score_s45"]
    return d


def prepare_l1(base: dict[str, Any], tbl: Any) -> pd.DataFrame:
    parts = []
    for dk in ("d21_80", "d25_80"):
        df = base[dk][base[dk]["sid"] == "s_20cm_l1_lowopen"].copy().reset_index(drop=True)
        df["is_live"] = (dk == "d25_80")
        parts.append(df)
    d = pd.concat(parts, ignore_index=True)
    d = d.loc[_a_ok(d, tbl)].copy().reset_index(drop=True)
    d["gate_sw2"] = d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
    d["gate_ov"] = np.where(d["is_live"], ~d["is_ov_veto"].fillna(False).to_numpy(bool), True)
    d["km_non_sc"] = d["gate_sw2"] & d["gate_ov"]
    d["km_base"] = d["km_non_sc"] & (d["score"].to_numpy(float) >= 70.0)
    return d
