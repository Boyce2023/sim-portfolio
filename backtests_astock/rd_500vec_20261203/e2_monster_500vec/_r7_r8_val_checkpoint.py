#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7_r8_val_checkpoint.py — Round 7-8: Check generalization of IS-forged `sc_500vec` & Smart Exits
onto `VAL_EX924` (2024-01-01..2025-06-30 ex924) and `VAL_ALL`, plus complete Round 8 Friction/Capacity Matrix.
STRICT LOCK: `VAULT` (>= 2025-07-01) is physically excluded!
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, VAL_PERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch
from _scorecard_500vec import compute_sc_500vec

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    df_lock = df_all[df_all["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_all
    assert df_lock["date"].max() <= "2025-06-30"

    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_lock["ti_hub"] = df_lock["date"].map(d["d2i"]).astype(np.int32)
    df_lock["j_hub"] = df_lock["code"].map(d["c2j"]).astype(np.int32)
    df_lock["buy_ti_hub"] = df_lock["ti_hub"]
    df_lock["days_listed_hub"] = d["days_listed"][df_lock["ti_hub"].to_numpy(), df_lock["j_hub"].to_numpy()]
    df_lock["sc_w2"], _ = compute_w2_14f_pro(df_lock)
    df_lock["sc_500vec"], comp = compute_sc_500vec(df_lock)
    df_lock["sc_vec18"] = comp["sc_vec18"]

    # Simulate exits on ALL Liq10cm rows in IS+VAL so we can compute exact 6-bin monotonicity in BOTH IS & VAL!
    liq_m = (df_lock["is_20"] == 0) & (df_lock["amt_t_yi"] >= 1.5) & (df_lock["days_listed_hub"] >= 180) & (df_lock["true_veto_eod"] == 0)
    liq = df_lock[liq_m].copy().reset_index(drop=True)
    liq = simulate_exits_batch(
        sh, liq,
        [
            ("TP15D7", "X_TP_STALL_15_7", None),
            ("BE7_TP15D7", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.01, "stall_day": 7}),
            ("SPL30_8_15", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
            ("SPL35_7_15", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.35, "be_floor": 0.990, "stall_day": 7}),
            ("SPL50_8_18", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.50, "be_floor": 1.01, "stall_day": 5}),
        ],
        is_eod=True,
    )

    g16 = (liq["d8_mkt_ew_ret_5d"] > -0.03) & (liq["d8_mkt_zhaban_rate_t"] < 0.36)
    periods = {**{"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, **VAL_PERIODS}

    print("=== 1. BASELINE vs sc_500vec GENERALIZATION (IS vs VAL_EX924 & VAL_ALL) ===")
    cands = [
        ("BASE_W2>=85_TP15D7", "sc_w2", 85, "TP15D7", g16, "amt_t_yi"),
        ("BASE_W2>=85_SPL30", "sc_w2", 85, "SPL30_8_15", g16, "amt_t_yi"),
        ("500V>=83_TP15D7", "sc_500vec", 83, "TP15D7", g16, "amt_t_yi"),
        ("500V>=83_SPL30", "sc_500vec", 83, "SPL30_8_15", g16, "amt_t_yi"),
        ("500V>=84_TP15D7", "sc_500vec", 84, "TP15D7", g16, "amt_t_yi"),
        ("500V>=84_SPL30", "sc_500vec", 84, "SPL30_8_15", g16, "amt_t_yi"),
        ("500V>=84_SPL35", "sc_500vec", 84, "SPL35_7_15", g16, "amt_t_yi"),
        ("500V>=85_TP15D7", "sc_500vec", 85, "TP15D7", g16, "amt_t_yi"),
        ("500V>=85_BE7", "sc_500vec", 85, "BE7_TP15D7", g16, "amt_t_yi"),
        ("500V>=85_SPL30", "sc_500vec", 85, "SPL30_8_15", g16, "amt_t_yi"),
        ("500V>=85_SPL35", "sc_500vec", 85, "SPL35_7_15", g16, "amt_t_yi"),
        ("500V>=85_SPL50", "sc_500vec", 85, "SPL50_8_18", g16, "amt_t_yi"),
        ("500V>=85_tieV18_SPL30", "sc_500vec", 85, "SPL30_8_15", g16, "sc_vec18"),
        ("500V>=85_ZB3_SPL30", "sc_500vec", 85, "SPL30_8_15", g16 & (liq["d8_mkt_zb_3d_avg"] < 0.36), "amt_t_yi"),
        ("500V>=86_TP15D7", "sc_500vec", 86, "TP15D7", g16, "amt_t_yi"),
        ("500V>=86_SPL30", "sc_500vec", 86, "SPL30_8_15", g16, "amt_t_yi"),
    ]
    r7_rows = []
    for nm, scol, thr, ex, sw, tc in cands:
        ev = eval_d15_modern(liq[sw & (liq[scol] >= thr)], f"{ex}_ret", f"{ex}_ex", scol, d["dates"], d["csi300_c"], periods, costs_bps=(30,), tie_col=tc)
        is1 = ev["IS_20_23"].get("costs", {}).get("30bps", {}).get("s1", {})
        is2 = ev["IS_20_23"].get("costs", {}).get("30bps", {}).get("s2", {})
        vx1 = ev["VAL_EX924"].get("costs", {}).get("30bps", {}).get("s1", {})
        va1 = ev["VAL_ALL"].get("costs", {}).get("30bps", {}).get("s1", {})
        v24 = ev["Y2024_EX924"].get("costs", {}).get("30bps", {}).get("s1", {})
        v25 = ev["Y2025H1"].get("costs", {}).get("30bps", {}).get("s1", {})
        print(
            f"  {nm:23s} | IS: n={is1.get('n',0):2d} w={is1.get('wr_pct',0):4.1f}% m={is1.get('mean_pct',0):+5.2f}% md={is1.get('med_pct',0):+5.2f}% {is1.get('mult',1):5.2f}x(S2={is2.get('mult',1):4.2f}x) | "
            f"VALx: n={vx1.get('n',0):2d} w={vx1.get('wr_pct',0):4.1f}% m={vx1.get('mean_pct',0):+5.2f}% md={vx1.get('med_pct',0):+5.2f}% {vx1.get('mult',1):4.2f}x mdd={vx1.get('mdd_pct',0):4.1f}% | "
            f"VALall={va1.get('mult',1):4.2f}x | [24x={v24.get('mult',1):4.2f},25H1={v25.get('mult',1):4.2f}]"
        )
        r7_rows.append({"name": nm, "is_s1": is1, "is_s2": is2, "val_ex924_s1": vx1, "val_all_s1": va1, "y2024_ex924": v24, "y2025h1": v25})

    print("\n=== 2. 6-BIN MONOTONICITY IN IS AND VAL_EX924 (Liq10cm, SPL30_8_15 & TP15D7) ===")
    dt_arr = liq["date"].to_numpy(str)
    is_m = dt_arr <= "2023-12-31"
    vx_m = (dt_arr >= "2024-01-01") & (dt_arr <= "2025-06-30") & ~((dt_arr >= "2024-09-24") & (dt_arr <= "2024-10-10"))
    bins = [("<50", -1e9, 50), ("50-60", 50, 60), ("60-70", 60, 70), ("70-80", 70, 80), ("80-90", 80, 90), (">=90", 90, 1e9)]
    mono_out = {}
    for split_nm, sm in [("IS", is_m), ("VAL_EX924", vx_m)]:
        for scol in ("sc_w2", "sc_500vec"):
            for ex in ("TP15D7", "SPL30_8_15"):
                y = (1.0 + liq[f"{ex}_ret"].to_numpy(float)) * 0.997 - 1.0
                sv = liq[scol].to_numpy(float)
                ok = sm & np.isfinite(y) & np.isfinite(sv)
                rho = float(spearmanr(sv[ok], y[ok]).statistic)
                binfo = []
                for bnm, lo, hi in bins:
                    bm = ok & (sv >= lo) & (sv < hi)
                    binfo.append({"bin": bnm, "n": int(bm.sum()), "wr": round(float((y[bm] > 0).mean() * 100), 1) if bm.sum() else 0.0, "mean": round(float(y[bm].mean() * 100), 2) if bm.sum() else 0.0})
                mono_out[f"{split_nm}_{scol}_{ex}"] = {"rho": round(rho, 4), "bins": binfo}
                print(f"  {split_nm:9s} {scol:9s} {ex:10s} (rho={rho:+.4f}): " + " ; ".join(f"{x['bin']}:n={x['n']}|w={x['wr']:.0f}%|m={x['mean']:+.2f}%" for x in binfo))

    print("\n=== 3. ROUND 8: FRICTION MATRIX (30/50/80/100/120 bps) & LIQUIDITY CAPACITY (amt>=1.5/2.0/3.0) ===")
    r8_rows = {}
    for nm, scol, thr, ex in [("500V>=85_TP15D7", "sc_500vec", 85, "TP15D7"), ("500V>=85_SPL30", "sc_500vec", 85, "SPL30_8_15"), ("500V>=84_SPL30", "sc_500vec", 84, "SPL30_8_15")]:
        ev_f = eval_d15_modern(liq[g16 & (liq[scol] >= thr)], f"{ex}_ret", f"{ex}_ex", scol, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "VAL_EX924": VAL_PERIODS["VAL_EX924"]}, costs_bps=(30, 50, 80, 100, 120))
        r8_rows[nm] = ev_f
        for pnm in ("IS_20_23", "VAL_EX924"):
            line = " | ".join(f"{bps}bps:{ev_f[pnm]['costs'][f'{bps}bps']['s1']['mult']:.2f}x({ev_f[pnm]['costs'][f'{bps}bps']['s1']['wr_pct']:.1f}%)" for bps in (30, 50, 80, 100, 120))
            print(f"  {nm:16s} {pnm:9s} -> {line}")
        for min_a in (1.5, 2.0, 3.0):
            eva = eval_d15_modern(liq[g16 & (liq[scol] >= thr) & (liq["amt_t_yi"] >= min_a)], f"{ex}_ret", f"{ex}_ex", scol, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "VAL_EX924": VAL_PERIODS["VAL_EX924"]}, costs_bps=(30,))
            is_a = eva["IS_20_23"]["costs"]["30bps"]["s1"]
            vx_a = eva["VAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"    amt>={min_a:.1f}yi | IS n={is_a['n']:2d} {is_a['mult']:5.2f}x wr={is_a['wr_pct']:4.1f}% | VALx n={vx_a['n']:2d} {vx_a['mult']:4.2f}x wr={vx_a['wr_pct']:4.1f}%")

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] not in (7, 8)]
    ledger["rounds"].append({"round": 7, "name": "Orthogonal W2_VEC18 + sc_500vec Scorecard & VAL Checkpoint 2", "candidates": r7_rows, "monotonicity": mono_out})
    ledger["rounds"].append({"round": 8, "name": "Friction Matrix (30-120bps) & Capacity Sweep (IS & VAL)", "friction": r8_rows})
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R7+R8+VAL2 Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
