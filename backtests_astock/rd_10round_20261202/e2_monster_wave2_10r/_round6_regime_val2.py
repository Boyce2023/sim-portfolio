#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round6_regime_val2.py — Round 6: Market Ecology & Regime Kill-Switches in IS +
VAL Checkpoint #2 (2024-01-01..2025-06-30 ex924) for W2_14F_Pro.
STRICTLY ZERO ACCESS TO VAULT (>= 2025-07-01)!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _exits_10r import IS_SUBPERIODS, VAL_PERIODS, eval_d15_modern
from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def _mono_val(df_sub: pd.DataFrame, score_col: str, ret_col: str) -> list[dict]:
    bins = [(-99, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    rows = []
    for lo, hi, lbl in bins:
        g = df_sub[(df_sub[score_col] >= lo) & (df_sub[score_col] < hi)]
        if len(g) == 0:
            continue
        nr = (1.0 + g[ret_col].to_numpy(float)) * 0.997 - 1.0
        ew = (1.0 + g.groupby("date")[ret_col].mean().to_numpy(float)) * 0.997 - 1.0
        aw = float(nr[nr > 0].mean()) if (nr > 0).any() else 0.0
        al = float(-nr[nr <= 0].mean()) if (nr <= 0).any() else 0.0
        rows.append({
            "bin": lbl, "n": int(len(g)), "days": int(len(ew)),
            "mean%": round(float(nr.mean() * 100), 2),
            "ew_mean%": round(float(ew.mean() * 100), 2),
            "wr%": round(float((nr > 0).mean() * 100), 1),
            "plr": round(aw / al, 2) if al > 1e-9 else 99.0,
        })
    return rows


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]
    df["days_listed"] = d["days_listed"][df["ti"].to_numpy(int), df["j"].to_numpy(int)]

    # Strictly IS + VAL ONLY (<= 2025-06-30). Never touch >= 2025-07-01!
    base = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2025-06-30") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0) & (df["amt_t_yi"] >= 1.5)].copy()
    sc14, _ = compute_w2_14f_pro(base)
    base["sc_w2_14f_pro"] = sc14

    is_df = base[base["date"] <= "2023-12-31"].copy()
    val_df = base[base["date"] >= "2024-01-01"].copy()
    val_ex924_df = val_df[~((val_df["date"] >= "2024-09-24") & (val_df["date"] <= "2024-10-10"))].copy()

    print("=== ROUND 6 VAL CHECKPOINT #2: W2_14F_Pro 6-BIN MONOTONICITY IN VAL_EX924 ===")
    val_mono_15 = _mono_val(val_ex924_df, "sc_w2_14f_pro", "r4_X_TP15_D7STALL_ret")
    val_mono_16 = _mono_val(val_ex924_df, "sc_w2_14f_pro", "r4_X_TP16_D7STALL_ret")
    print("[VAL_EX924 X_TP15_D7STALL]\n" + pd.DataFrame(val_mono_15).to_string(index=False))
    print("[VAL_EX924 X_TP16_D7STALL]\n" + pd.DataFrame(val_mono_16).to_string(index=False))

    # Compare the clean pre-selected IS switches on BOTH IS and VAL_EX924!
    switches = {
        "G0_NONE": lambda f: pd.Series(True, index=f.index),
        "G7_MEW5_GT_NEG3": lambda f: f["d8_mkt_ew_ret_5d"] > -0.03,
        "G8_ZB_LT36": lambda f: f["d8_mkt_zhaban_rate_t"] < 0.36,
        "G9_MEW5_ZTTOT35": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zt_tot_t"] >= 35),
        "G10_MEW5_ZB36": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zhaban_rate_t"] < 0.36),
        "G15_DLIST180": lambda f: f["days_listed"] >= 180,
        "G16_MEW5_ZB36_DLIST180": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zhaban_rate_t"] < 0.36) & (f["days_listed"] >= 180),
        "G18_MEW5_ZTTOT35_ZB36_DL180": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zt_tot_t"] >= 35) & (f["d8_mkt_zhaban_rate_t"] < 0.36) & (f["days_listed"] >= 180),
    }

    all_pds = {
        "IS_20_23": IS_SUBPERIODS["IS_20_23"],
        "IS_21_23": IS_SUBPERIODS["IS_21_23"],
        "VAL_EX924": VAL_PERIODS["VAL_EX924"],
        "VAL_ALL": VAL_PERIODS["VAL_ALL"],
        "Y2024_EX924": VAL_PERIODS["Y2024_EX924"],
        "Y2025H1": VAL_PERIODS["Y2025H1"],
    }

    pk_rows = []
    for thr in (83, 84, 85):
        for ex_nm, rc, ec in [
            ("X_TP15_D7STALL", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
            ("X_TP16_D7STALL", "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        ]:
            for sw_nm, sw_fn in switches.items():
                sub = base[(base["sc_w2_14f_pro"] >= thr) & sw_fn(base)]
                ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, all_pds, costs_bps=(30, 50))
                i20 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
                i21 = ev["IS_21_23"]["costs"]["30bps"]["s1"]
                vx = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
                va = ev["VAL_ALL"]["costs"]["30bps"]["s1"]
                v24 = ev["Y2024_EX924"]["costs"]["30bps"]["s1"] if ev["Y2024_EX924"].get("days", 0) > 0 else {"mult": 1.0}
                v25 = ev["Y2025H1"]["costs"]["30bps"]["s1"] if ev["Y2025H1"].get("days", 0) > 0 else {"mult": 1.0}
                vx_ew = ev["VAL_EX924"]["costs"]["30bps"]["ew_mult"]
                pk_rows.append({
                    "thr": thr, "exit": ex_nm, "switch": sw_nm,
                    "is20_n": i20["n"], "is20_mdd": i20["mdd_pct"], "is20_s1": i20["mult"], "is20_ex3": i20["ex3_mult"], "is21_s1": i21["mult"],
                    "val_ew": vx_ew, "val_n": vx["n"], "val_wr": vx["wr_pct"], "val_plr": vx["plr"], "val_mdd": vx["mdd_pct"],
                    "val_s1": vx["mult"], "val_ex3": vx["ex3_mult"],
                    "val50_s1": ev["VAL_EX924"]["costs"]["50bps"]["s1"]["mult"],
                    "val_all_s1": va["mult"],
                    "y24_ex": round(v24["mult"], 2), "y25h1": round(v25["mult"], 2),
                })

    pk_df = pd.DataFrame(pk_rows)
    for thr in (83, 84, 85):
        print(f"\n=== VAL CHECKPOINT #2: IS + VAL_EX924 (thr>={thr}, X_TP15_D7STALL & X_TP16_D7STALL, 30bps) ===")
        print(pk_df[pk_df["thr"] == thr].to_string(index=False))

    # Log Round 6
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 6]
    ledger["rounds"].append({
        "round": 6,
        "name": "High-Board & Market Sentiment Kill-Switch + VAL Checkpoint #2",
        "val_ex924_monotonicity_x15": val_mono_15,
        "val_ex924_monotonicity_x16": val_mono_16,
        "is_val_checkpoint_2": pk_rows,
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 6 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()