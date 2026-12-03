#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Rounds 1-3: Full-Market Baseline -> Universe Stratification -> Exit/Tranche Tree + VAL Checkpoint 1."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux2 import build_aux_panel
from _hub_loader import CACHE_DIR, WORK_DIR, build_core_panel
from _sim_engine import build_sell_masks, simulate_basket_mtm, summarize_daily_returns

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def _pct(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float32)
    out[k:] = (arr[k:] / np.maximum(arr[:-k], 1e-6) - 1.0).astype(np.float32)
    return out


def compute_r1_r3_primitives(d: dict[str, Any], a: dict[str, Any]) -> dict[str, np.ndarray]:
    ac = d["adj_close_ff"]
    ret1 = d["ret1"]
    ret2 = _pct(ac, 2)
    ret3 = _pct(ac, 3)
    ret5 = _pct(ac, 5)
    ret10 = _pct(ac, 10)
    ret20 = _pct(ac, 20)
    oc_ret = np.where(d["has_trade"] & (d["open_raw"] > 0), d["close_raw"] / d["open_raw"] - 1.0, np.nan).astype(np.float32)
    rng = np.maximum(d["high_raw"] - d["low_raw"], 1e-6)
    clv = np.where(d["has_trade"], (d["close_raw"] - d["low_raw"]) / rng, 0.5).astype(np.float32)
    lsh = np.where(d["has_trade"], (np.minimum(d["open_raw"], d["close_raw"]) - d["low_raw"]) / rng, 0.0).astype(np.float32)
    ush = np.where(d["has_trade"], (d["high_raw"] - np.maximum(d["open_raw"], d["close_raw"])) / rng, 0.0).astype(np.float32)
    amt_ma5 = pd.DataFrame(np.where(d["has_trade"], d["amt"], np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)
    amt_ma20 = pd.DataFrame(np.where(d["has_trade"], d["amt"], np.nan)).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float32)
    vol_ratio_20 = np.where(amt_ma20 > 0, d["amt"] / amt_ma20, 1.0).astype(np.float32)

    sw2 = a["sw2"]
    sw2_r3_stock = np.take_along_axis(a["sw2_r3"], np.clip(sw2, 0, a["sw2_r3"].shape[1] - 1), axis=1)
    sw2_r5_stock = np.take_along_axis(a["sw2_r5"], np.clip(sw2, 0, a["sw2_r5"].shape[1] - 1), axis=1)
    sw2_zt5_stock = np.take_along_axis(a["sw2_zt5"], np.clip(sw2, 0, a["sw2_zt5"].shape[1] - 1), axis=1)
    rel_sw2_3d = ret3 - sw2_r3_stock
    rel_sw2_5d = ret5 - sw2_r5_stock

    # Count consecutive down days
    down_streak = np.zeros_like(ret1, dtype=np.int16)
    cur = np.zeros(d["N"], dtype=np.int16)
    for t in range(d["T"]):
        dn = d["has_trade"][t] & np.isfinite(ret1[t]) & (ret1[t] < 0)
        cur = np.where(dn, cur + 1, 0).astype(np.int16)
        down_streak[t] = cur

    # Base clean buyable universe: listed>=60d, not ST, traded today, not ZT, not DT, amt >= 5000w
    base_elig = (
        d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 60)
        & (~d["is_zt"]) & (~d["is_dt"]) & (d["amt"] >= 5e7)
    )
    return {
        "ret1": ret1, "ret2": ret2, "ret3": ret3, "ret5": ret5, "ret10": ret10, "ret20": ret20,
        "oc_ret": oc_ret, "clv": clv, "lsh": lsh, "ush": ush, "vol_ratio_20": vol_ratio_20,
        "sw2_r3": sw2_r3_stock, "sw2_r5": sw2_r5_stock, "sw2_zt5": sw2_zt5_stock,
        "rel_sw2_3d": rel_sw2_3d, "rel_sw2_5d": rel_sw2_5d, "down_streak": down_streak,
        "base_elig": base_elig,
    }


def run_rounds_1_to_3() -> None:
    t0 = time.time()
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=True)
    sm = build_sell_masks(d)
    p = compute_r1_r3_primitives(d, a)
    dates = d["dates"]
    i_start = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_is_end = int(np.searchsorted(dates, "2023-12-31", side="right") - 1)
    i_val_end = int(np.searchsorted(dates, "2025-06-30", side="right") - 1)
    is_wins = ("IS_20_23", "IS_21_23", "Y2021", "Y2022", "Y2023")

    # =========================================================
    # ROUND 1: Full-Market Baseline Reversal Anatomy (IS ONLY)
    # =========================================================
    elig_r1 = p["base_elig"] & (p["ret3"] < 0)
    r1_signals = {
        "B1_Ret1_Neg": (-p["ret1"], p["base_elig"] & (p["ret1"] < -0.01)),
        "B2_Ret3_Neg": (-p["ret3"], elig_r1),
        "B3_Ret5_Neg": (-p["ret5"], p["base_elig"] & (p["ret5"] < -0.02)),
        "B4_HighOpenDrop": (-p["oc_ret"], p["base_elig"] & (d["open_gap"] >= 0.005) & (p["oc_ret"] < -0.02)),
        "B5_LowerShadowRev": (p["lsh"] - 2.0 * p["ret3"], p["base_elig"] & (p["lsh"] >= 0.35) & (p["ret3"] < -0.01)),
        "B6_BasicRevCombo": (-0.6 * p["ret3"] - 0.4 * p["ret1"] + 0.04 * p["clv"], elig_r1),
    }
    r1_rows = []
    # Sweep signals x hold_days (1,2,3,5) x K (5,8,10) at 25/35/50 bps
    for sname, (sc_m, el_m) in r1_signals.items():
        for hd, kp in [(1, 8), (2, 8), (3, 8), (5, 8)]:
            res25 = simulate_basket_mtm(d, sm, sc_m, el_m, i_start, i_is_end, k_per_rebal=kp, hold_days=hd, rt_bps=25.0)
            res35 = simulate_basket_mtm(d, sm, sc_m, el_m, i_start, i_is_end, k_per_rebal=kp, hold_days=hd, rt_bps=35.0)
            res50 = simulate_basket_mtm(d, sm, sc_m, el_m, i_start, i_is_end, k_per_rebal=kp, hold_days=hd, rt_bps=50.0)
            s25 = summarize_daily_returns(res25["dates"], res25["dr"], d["csi300_c"][i_start : i_is_end + 1], is_wins, res25["daily_to"])
            s35 = summarize_daily_returns(res35["dates"], res35["dr"], d["csi300_c"][i_start : i_is_end + 1], ("IS_20_23",), res35["daily_to"])
            s50 = summarize_daily_returns(res50["dates"], res50["dr"], d["csi300_c"][i_start : i_is_end + 1], ("IS_20_23",), res50["daily_to"])
            r1_rows.append({
                "signal": sname, "H": hd, "K_tr": kp, "K_tot": hd * kp,
                "to_1w_pct": s25["IS_20_23"]["avg_1w_to_pct"],
                "cagr25": s25["IS_20_23"]["cagr_pct"], "mdd25": s25["IS_20_23"]["mdd_pct"], "sh25": s25["IS_20_23"]["sharpe"],
                "cagr35": s35["IS_20_23"]["cagr_pct"], "sh35": s35["IS_20_23"]["sharpe"],
                "cagr50": s50["IS_20_23"]["cagr_pct"], "sh50": s50["IS_20_23"]["sharpe"],
                "y21_25": s25["Y2021"]["cagr_pct"], "y22_25": s25["Y2022"]["cagr_pct"], "y23_25": s25["Y2023"]["cagr_pct"],
            })
    # Also sweep K=5,8,10 at H=2 for best baseline B6_BasicRevCombo
    for kp in (3, 5, 8, 10):
        res25 = simulate_basket_mtm(d, sm, r1_signals["B6_BasicRevCombo"][0], r1_signals["B6_BasicRevCombo"][1], i_start, i_is_end, k_per_rebal=kp, hold_days=2, rt_bps=25.0)
        res50 = simulate_basket_mtm(d, sm, r1_signals["B6_BasicRevCombo"][0], r1_signals["B6_BasicRevCombo"][1], i_start, i_is_end, k_per_rebal=kp, hold_days=2, rt_bps=50.0)
        s25 = summarize_daily_returns(res25["dates"], res25["dr"], d["csi300_c"][i_start : i_is_end + 1], is_wins, res25["daily_to"])
        s50 = summarize_daily_returns(res50["dates"], res50["dr"], d["csi300_c"][i_start : i_is_end + 1], ("IS_20_23",), res50["daily_to"])
        r1_rows.append({
            "signal": f"B6_K{kp}_H2", "H": 2, "K_tr": kp, "K_tot": 2 * kp,
            "to_1w_pct": s25["IS_20_23"]["avg_1w_to_pct"],
            "cagr25": s25["IS_20_23"]["cagr_pct"], "mdd25": s25["IS_20_23"]["mdd_pct"], "sh25": s25["IS_20_23"]["sharpe"],
            "cagr35": np.nan, "sh35": np.nan, "cagr50": s50["IS_20_23"]["cagr_pct"], "sh50": s50["IS_20_23"]["sharpe"],
            "y21_25": s25["Y2021"]["cagr_pct"], "y22_25": s25["Y2022"]["cagr_pct"], "y23_25": s25["Y2023"]["cagr_pct"],
        })
    df_r1 = pd.DataFrame(r1_rows)
    print("\n=== ROUND 1 (IS 2020-08..2023-12): BASELINE REVERSAL ANATOMY ===")
    print(df_r1.to_string(index=False))

    # =========================================================
    # ROUND 2: Universe Stratification & Toxic/Knife Surgery (IS)
    # =========================================================
    clean_veto = (a["tox_30d"] == 0) & (a["reg_30d"] == 0) & (a["pre_bear_30d"] == 0)
    no_knife = (p["down_streak"] <= 4) & (p["ret10"] > -0.25) & (p["ret20"] > -0.32)
    sc_r2 = (-0.55 * p["rel_sw2_3d"] - 0.35 * p["ret2"] + 0.04 * p["clv"] - 0.02 * np.log1p(np.maximum(d["amt"] / 1e8, 0.0)))
    r2_pools = {
        "U0_Full_50M": p["base_elig"] & (p["ret3"] < 0),
        "U0b_Full_80M": p["base_elig"] & (d["amt"] >= 8e7) & (p["ret3"] < 0),
        "U1_Small_15_80yi": p["base_elig"] & (d["float_mv"] >= 15) & (d["float_mv"] <= 80) & (p["ret3"] < 0),
        "U1b_SmallMid_15_120yi": p["base_elig"] & (d["float_mv"] >= 15) & (d["float_mv"] <= 120) & (p["ret3"] < 0),
        "U2_ActiveSector_Misprice": p["base_elig"] & (p["ret3"] < 0) & ((p["sw2_r5"] > 0) | (p["sw2_zt5"] >= 3) | (a["kpl_cnt"] >= 3)),
        "U3a_10cm_Only": p["base_elig"] & (~d["is_20_mat"]) & (p["ret3"] < 0),
        "U3b_20cm_Only": p["base_elig"] & d["is_20_mat"] & (p["ret3"] < 0),
        "U4_CleanNoKnife_Full": p["base_elig"] & (p["ret3"] < 0) & clean_veto & no_knife,
        "U5_Small_CleanNoKnife": p["base_elig"] & (d["float_mv"] >= 15) & (d["float_mv"] <= 120) & (p["ret3"] < 0) & clean_veto & no_knife,
        "U6_ActiveCleanNoKnife": p["base_elig"] & (p["ret3"] < 0) & clean_veto & no_knife & ((p["sw2_r5"] > -0.01) | (p["ret20"] > -0.05)),
    }
    r2_rows = []
    for uname, u_el in r2_pools.items():
        # Score: use B6 for U0/U1/U3/U4 and rel_sw2-aware score sc_r2 too; keep fair comparison using B6 first, then sc_r2!
        for tag_sc, scm in [("B6", r1_signals["B6_BasicRevCombo"][0]), ("RelSW2", sc_r2)]:
            if tag_sc == "RelSW2" and uname not in ("U0_Full_50M", "U4_CleanNoKnife_Full", "U5_Small_CleanNoKnife", "U6_ActiveCleanNoKnife"):
                continue
            res25 = simulate_basket_mtm(d, sm, scm, u_el, i_start, i_is_end, k_per_rebal=8, hold_days=2, rt_bps=25.0)
            res50 = simulate_basket_mtm(d, sm, scm, u_el, i_start, i_is_end, k_per_rebal=8, hold_days=2, rt_bps=50.0)
            s25 = summarize_daily_returns(res25["dates"], res25["dr"], d["csi300_c"][i_start : i_is_end + 1], is_wins, res25["daily_to"])
            s50 = summarize_daily_returns(res50["dates"], res50["dr"], d["csi300_c"][i_start : i_is_end + 1], ("IS_20_23",), res50["daily_to"])
            r2_rows.append({
                "pool": uname, "score": tag_sc, "avg_elig": round(float(u_el[i_start : i_is_end + 1].sum(axis=1).mean()), 1),
                "cagr25": s25["IS_20_23"]["cagr_pct"], "mdd25": s25["IS_20_23"]["mdd_pct"], "sh25": s25["IS_20_23"]["sharpe"],
                "cagr50": s50["IS_20_23"]["cagr_pct"], "sh50": s50["IS_20_23"]["sharpe"],
                "y21": s25["Y2021"]["cagr_pct"], "y22": s25["Y2022"]["cagr_pct"], "y23": s25["Y2023"]["cagr_pct"],
            })
    df_r2 = pd.DataFrame(r2_rows)
    print("\n=== ROUND 2 (IS): UNIVERSE & TOXIC/KNIFE SURGERY (H=2, K_tr=8) ===")
    print(df_r2.to_string(index=False))

    # =========================================================
    # ROUND 3: Holding Period, Staggered Tranches & Exit Tree + VAL Ckpt 1
    # =========================================================
    best_r2_elig = r2_pools["U4_CleanNoKnife_Full"]
    exit_variants = [
        ("E1_H1_Daily_K8", 1, 8, None, None, False, "tranche", 0, 1),
        ("E2_H2_Stag_K5", 2, 5, None, None, False, "tranche", 0, 2),
        ("E3_H2_Stag_K8", 2, 8, None, None, False, "tranche", 0, 2),
        ("E4_H3_Stag_K5", 3, 5, None, None, False, "tranche", 0, 3),
        ("E5_H3_Stag_K8", 3, 8, None, None, False, "tranche", 0, 3),
        ("E6_H2_TP8_ZT", 2, 8, 0.08, None, True, "tranche", 0, 2),
        ("E7_H3_TP10_ZT", 3, 8, 0.10, None, True, "tranche", 0, 3),
        ("E8_H3_TP12_SL8_ZT", 3, 8, 0.12, 0.08, True, "tranche", 0, 3),
        ("E9_H2_SL6_ZT", 2, 8, None, 0.06, True, "tranche", 0, 2),
        ("E10_Buf10_R30_M4", 4, 10, None, None, False, "buffer", 30, 4),
    ]
    r3_rows = []
    for ename, hd, kp, tp, sl, rzt, md, bfr, mhb in exit_variants:
        res_is25 = simulate_basket_mtm(d, sm, sc_r2, best_r2_elig, i_start, i_is_end, k_per_rebal=kp, hold_days=hd, rt_bps=25.0, tp_pct=tp, sl_pct=sl, ride_zt=rzt, buffer_rank=bfr, max_hold_buf=mhb, mode=md)
        res_is50 = simulate_basket_mtm(d, sm, sc_r2, best_r2_elig, i_start, i_is_end, k_per_rebal=kp, hold_days=hd, rt_bps=50.0, tp_pct=tp, sl_pct=sl, ride_zt=rzt, buffer_rank=bfr, max_hold_buf=mhb, mode=md)
        sis25 = summarize_daily_returns(res_is25["dates"], res_is25["dr"], d["csi300_c"][i_start : i_is_end + 1], is_wins, res_is25["daily_to"])
        sis50 = summarize_daily_returns(res_is50["dates"], res_is50["dr"], d["csi300_c"][i_start : i_is_end + 1], ("IS_20_23",), res_is50["daily_to"])
        # VAL checkpoint 1 (2024-01-01..2025-06-30 excl 924) ONLY on top structures (let's run all 10 uniformly to avoid peeking/selection)
        res_val25 = simulate_basket_mtm(d, sm, sc_r2, best_r2_elig, i_start, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=25.0, tp_pct=tp, sl_pct=sl, ride_zt=rzt, buffer_rank=bfr, max_hold_buf=mhb, mode=md)
        res_val50 = simulate_basket_mtm(d, sm, sc_r2, best_r2_elig, i_start, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=50.0, tp_pct=tp, sl_pct=sl, ride_zt=rzt, buffer_rank=bfr, max_hold_buf=mhb, mode=md)
        sval25 = summarize_daily_returns(res_val25["dates"], res_val25["dr"], d["csi300_c"][i_start : i_val_end + 1], ("VAL_EX924", "VAL_ALL"), res_val25["daily_to"])
        sval50 = summarize_daily_returns(res_val50["dates"], res_val50["dr"], d["csi300_c"][i_start : i_val_end + 1], ("VAL_EX924",), res_val50["daily_to"])
        r3_rows.append({
            "exit": ename, "to_1w": sis25["IS_20_23"]["avg_1w_to_pct"],
            "is_cagr25": sis25["IS_20_23"]["cagr_pct"], "is_mdd25": sis25["IS_20_23"]["mdd_pct"], "is_sh25": sis25["IS_20_23"]["sharpe"],
            "is_cagr50": sis50["IS_20_23"]["cagr_pct"], "is_sh50": sis50["IS_20_23"]["sharpe"],
            "val_cagr25": sval25["VAL_EX924"]["cagr_pct"], "val_mdd25": sval25["VAL_EX924"]["mdd_pct"], "val_sh25": sval25["VAL_EX924"]["sharpe"],
            "val_cagr50": sval50["VAL_EX924"]["cagr_pct"],
        })
    df_r3 = pd.DataFrame(r3_rows)
    print("\n=== ROUND 3 (IS + VAL CKPT 1): EXIT TREE & STAGGERED TRANCHES ===")
    print(df_r3.to_string(index=False))

    ledger = {"rounds": [
        {"round": 1, "name": "Full-Market Tail 14:55 Reversal Baseline (IS Only)", "results": df_r1.to_dict("records")},
        {"round": 2, "name": "Universe Stratification & Toxic/Knife Surgery (IS Only)", "results": df_r2.to_dict("records")},
        {"round": 3, "name": "Holding Horizon, Staggered Tranches & Exit Tree + VAL Ckpt 1", "results": df_r3.to_dict("records")},
    ]}
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R1-R3 Done in {time.time()-t0:.1f}s] -> {LEDGER_PATH}")


if __name__ == "__main__":
    run_rounds_1_to_3()
