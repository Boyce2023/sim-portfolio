#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round3_exit_surgery.py — Round 3: Exit Tree Surgery (Uncap Wave-2 Fat Tail + Fast Dead-Hold Cut)
+ VAL Checkpoint #1 (2024-01-01..2025-06-30 ex924).
STRICTLY NO VAULT (>= 2025-07-01) ACCESS!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _exits_10r import IS_SUBPERIODS, VAL_PERIODS, _defer_close, _try_tp, build_sell_helpers, eval_d15_modern

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def sim_round3_exit(sh: dict[str, Any], sig_ti: int, buy_ti: int, j: int, p_in: float, mode: str) -> tuple[int, float, str] | None:
    T = sh["T"]
    first_sell = buy_ti + 1
    if first_sell >= T or not (np.isfinite(p_in) and p_in > 0):
        return None
    ht, ac, ah, al, ao = sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ao"]
    ma5, ma10 = sh["ma5"], sh["ma10"]
    is_zt, sc, so = sh["is_zt"], sh["sellable_close"], sh["sellable_open"]

    lo_s = max(0, sig_ti - 2)
    lows_3d = al[lo_s : sig_ti + 1, j]
    fin = lows_3d[np.isfinite(lows_3d)]
    stop_3d = max(p_in * 0.89, float(np.min(fin)) if len(fin) > 0 else p_in * 0.90)

    if mode == "X_TP15":
        tgt = p_in * 1.15
        max_tr = min(buy_ti + 10, T - 1)
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            hit, px = _try_tp(sh, tr, j, tgt)
            if hit: return tr, float(px / p_in - 1.0), "TP15"
            if is_zt[tr, j] and tr < T - 1: continue
            cv = float(ac[tr, j])
            rsn = "STOP_3DLOW" if cv < stop_3d else ("MAX_10D" if tr == max_tr else "")
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode in ("X_TP20", "X_TP25", "X_TP30", "X_TP35"):
        tp = float(mode[-2:]) / 100.0
        tgt = p_in * (1.0 + tp)
        max_h = 15 if tp <= 0.25 else 20
        max_tr = min(buy_ti + max_h, T - 1)
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            hit, px = _try_tp(sh, tr, j, tgt)
            if hit: return tr, float(px / p_in - 1.0), f"TP{int(tp*100)}"
            if is_zt[tr, j] and tr < T - 1: continue
            cv = float(ac[tr, j])
            rsn = "STOP_3DLOW" if cv < stop_3d else ("MAX_D" if tr == max_tr else "")
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode == "X_TP20_D5STALL":
        # TP20 + cut stalled non-movers at Day 5 (if peak_h < +8% and close < +2%)
        tgt = p_in * 1.20
        max_tr = min(buy_ti + 15, T - 1)
        pk_h = float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else float(ac[tr, j])
            pk_h = max(pk_h, hv)
            hit, px = _try_tp(sh, tr, j, tgt)
            if hit: return tr, float(px / p_in - 1.0), "TP20"
            if is_zt[tr, j] and tr < T - 1: continue
            cv = float(ac[tr, j])
            d_h = tr - buy_ti
            rsn = ""
            if cv < stop_3d: rsn = "STOP_3DLOW"
            elif d_h >= 5 and (pk_h / p_in - 1.0 < 0.08) and (cv < p_in * 1.02): rsn = "STALL_5D"
            elif tr == max_tr: rsn = "MAX_15D"
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode == "X_TP15_ZT_UNCAP":
        # If no ZT yet -> TP15; once a ZT occurs, unlock uncapped ZT + MA5/DD10 ride!
        tgt = p_in * 1.15
        max_tr = min(buy_ti + 20, T - 1)
        had_zt = False
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            if is_zt[tr, j]:
                had_zt = True
                if tr < T - 1: continue
            if not had_zt:
                hit, px = _try_tp(sh, tr, j, tgt)
                if hit: return tr, float(px / p_in - 1.0), "TP15"
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            rsn = ""
            if cv < stop_3d: rsn = "STOP_3DLOW"
            elif had_zt and (cv <= pk_c * 0.90 or cv < m5v): rsn = "ZT_TRAIL"
            elif (not had_zt) and d_h >= 5 and (cv < p_in * 1.02): rsn = "STALL_5D"
            elif tr == max_tr: rsn = "MAX_20D"
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode == "X_TP20_ZT_UNCAP":
        tgt = p_in * 1.20
        max_tr = min(buy_ti + 20, T - 1)
        had_zt = False
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            if is_zt[tr, j]:
                had_zt = True
                if tr < T - 1: continue
            if not had_zt:
                hit, px = _try_tp(sh, tr, j, tgt)
                if hit: return tr, float(px / p_in - 1.0), "TP20"
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            rsn = ""
            if cv < stop_3d: rsn = "STOP_3DLOW"
            elif had_zt and (cv <= pk_c * 0.90 or cv < m5v): rsn = "ZT_TRAIL"
            elif (not had_zt) and d_h >= 5 and (cv < p_in * 1.02): rsn = "STALL_5D"
            elif tr == max_tr: rsn = "MAX_20D"
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode == "X_STEP_FLOOR_RIDE":
        # Pure causal stepped floor + D5 stall cut + ZT ride + MA5/DD10 after +20%
        # Peak>=+12% -> floor +3% close; Peak>=+20% -> floor +10% close or MA5; Peak>=+35% -> DD12 or MA5
        max_tr = min(buy_ti + 20, T - 1)
        pk_c, pk_h = p_in, float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c, pk_h = max(pk_c, cv), max(pk_h, hv)
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            g_pk_h = pk_h / p_in - 1.0
            g_pk_c = pk_c / p_in - 1.0
            rsn = ""
            if cv < stop_3d: rsn = "STOP_3DLOW"
            elif g_pk_c >= 0.35 and (cv <= pk_c * 0.88 or cv < m5v): rsn = "TRAIL_35"
            elif g_pk_h >= 0.20 and (cv < p_in * 1.10 or (cv < m5v and cv <= pk_c * 0.92)): rsn = "TRAIL_20"
            elif g_pk_h >= 0.12 and (cv < p_in * 1.03): rsn = "FLOOR_12"
            elif g_pk_h < 0.12 and d_h >= 5 and (cv < p_in * 1.02): rsn = "STALL_5D"
            elif tr == max_tr: rsn = "MAX_20D"
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode == "X_PREV_ARM_ITRAIL":
        # Conservative Intraday Floor armed strictly by PREVIOUS day (<= tr-1) peak!
        # If prev_pk_h >= +15%, protect +6% intraday (open if open<=floor, else low<=floor -> sell at floor)
        # If prev_pk_h >= +25%, protect +15% intraday or close < MA5 / DD10; ZT never sold at close
        max_tr = min(buy_ti + 20, T - 1)
        prev_pk_h = float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        prev_pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            aov, alv, ahv, cv = float(ao[tr, j]), float(al[tr, j]), float(ah[tr, j]), float(ac[tr, j])
            # Check prev-day armed intraday floor first (conservative: open first, then low)
            floor_px = None
            if prev_pk_c / p_in - 1.0 >= 0.35:
                floor_px = max(p_in * 1.20, prev_pk_c * 0.88)
            elif prev_pk_h / p_in - 1.0 >= 0.22:
                floor_px = max(p_in * 1.12, prev_pk_c * 0.90)
            elif prev_pk_h / p_in - 1.0 >= 0.14:
                floor_px = p_in * 1.05
            if floor_px is not None:
                if so[tr, j] and np.isfinite(aov) and aov <= floor_px:
                    return tr, float(aov / p_in - 1.0), "IFLOOR_OPEN"
                if (not is_zt[tr, j]) and np.isfinite(alv) and alv <= floor_px * 0.997 and sc[tr, j]:
                    return tr, float(floor_px / p_in - 1.0), "IFLOOR_HIT"
            prev_pk_h = max(prev_pk_h, ahv if np.isfinite(ahv) else cv)
            prev_pk_c = max(prev_pk_c, cv)
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            rsn = ""
            if cv < stop_3d: rsn = "STOP_3DLOW"
            elif prev_pk_h / p_in - 1.0 >= 0.18 and cv < m5v: rsn = "TRAIL_MA5"
            elif prev_pk_h / p_in - 1.0 < 0.12 and d_h >= 5 and cv < p_in * 1.02: rsn = "STALL_5D"
            elif tr == max_tr: rsn = "MAX_20D"
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    if mode == "X_SPLIT_TP15_RIDE":
        # 50% fixed TP15 + 50% uncapped ZT/MA5/DD10 trail (if one exits earlier, slot held until both exit)
        r_tp = sim_round3_exit(sh, sig_ti, buy_ti, j, p_in, "X_TP15")
        r_rd = sim_round3_exit(sh, sig_ti, buy_ti, j, p_in, "X_STEP_FLOOR_RIDE")
        if r_tp is None or r_rd is None:
            return None
        return max(r_tp[0], r_rd[0]), float(0.5 * r_tp[1] + 0.5 * r_rd[1]), f"50TP({r_tp[2]})+50RD({r_rd[2]})"

    if mode == "X_CLOSE_MA5_G4":
        # Grace 4 days (only stop_3d), D5 stall cut, from D5 exit close < MA5 (ZT rides)
        max_tr = min(buy_ti + 20, T - 1)
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]: continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            if is_zt[tr, j] and tr < T - 1: continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            rsn = ""
            if cv < stop_3d: rsn = "STOP_3DLOW"
            elif d_h >= 5 and (pk_c / p_in - 1.0 < 0.08) and (cv < p_in * 1.02): rsn = "STALL_5D"
            elif d_h >= 4 and (cv < m5v): rsn = "BRK_MA5_G4"
            elif tr == max_tr: rsn = "MAX_20D"
            if rsn:
                if sc[tr, j]: return tr, float(cv / p_in - 1.0), rsn
                ei, ep = _defer_close(sh, tr + 1, j, T)
                return ei, float(ep / p_in - 1.0), rsn + "_DEF"
        ei, ep = _defer_close(sh, max_tr, j, T)
        return ei, float(ep / p_in - 1.0), "END"

    raise ValueError(mode)


def run_exit_batch(sh: dict[str, Any], df_sub: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    out = df_sub.copy().reset_index(drop=True)
    ti_a = out["ti"].to_numpy(dtype=np.int32)
    j_a = out["j"].to_numpy(dtype=np.int32)
    ac = sh["ac"]
    for m in modes:
        rets = np.full(len(out), np.nan, dtype=np.float64)
        exs = np.full(len(out), -1, dtype=np.int32)
        rsns = [""] * len(out)
        for i in range(len(out)):
            ti, j = int(ti_a[i]), int(j_a[i])
            res = sim_round3_exit(sh, ti, ti, j, float(ac[ti, j]), m)
            if res is not None:
                exs[i], rets[i], rsns[i] = res
        out[f"r3_{m}_ex"] = exs
        out[f"r3_{m}_ret"] = rets
        out[f"r3_{m}_rsn"] = rsns
    return out


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df = pd.read_parquet(CACHE_DIR / "modern_candidates.parquet")

    # Test pools strictly inside IS (2020-08-24 .. 2023-12-31)
    # Pool A: 10cm, B1..B6, amt >= 1.5yi, Wide_12F >= 85 (from Round 2 findings!)
    # Pool B: 10cm, V2 pool, Wide_12F >= 90 (V2 baseline core)
    # Pool C: 10cm, B1..B6, amt >= 1.5yi, Wide_12F >= 82 (higher frequency check)
    is_base = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0)].copy()
    is_base["buy_ti"] = is_base["ti"]

    pool_a = is_base[(is_base["is_20"] == 0) & (is_base["amt_t_yi"] >= 1.5) & (is_base["sc_wide_12f"] >= 85)].copy()
    pool_b = is_base[(is_base["is_20"] == 0) & (is_base["is_v2_eod"] == 1) & (is_base["sc_wide_12f"] >= 90)].copy()

    modes = [
        "X_TP15", "X_TP20", "X_TP25", "X_TP35",
        "X_TP20_D5STALL", "X_TP15_ZT_UNCAP", "X_TP20_ZT_UNCAP",
        "X_STEP_FLOOR_RIDE", "X_PREV_ARM_ITRAIL", "X_SPLIT_TP15_RIDE", "X_CLOSE_MA5_G4",
    ]

    print(f"=== ROUND 3A: 11 EXIT TREES PK IN IS (Pool A: 10cm, amt>=1.5yi, Wide_12F>=85, n={len(pool_a)}) ===")
    pool_a_sim = run_exit_batch(sh, pool_a, modes)
    rows_a = []
    for m in modes:
        ev = eval_d15_modern(pool_a_sim, f"r3_{m}_ret", f"r3_{m}_ex", "sc_wide_12f", dates, csi, {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}, costs_bps=(30, 50))
        c20 = ev["IS_20_23"]["costs"]["30bps"]
        c21 = ev["IS_21_23"]["costs"]["30bps"]
        rows_a.append({
            "exit": m, "ew_20_23": c20["ew_mult"], "ew_21_23": c21["ew_mult"],
            "s1_n": c20["s1"]["n"], "wr%": c20["s1"]["wr_pct"], "plr": c20["s1"]["plr"],
            "mean%": c20["s1"]["mean_pct"], "hold": c20["s1"]["avg_hold"], "mdd%": c20["s1"]["mdd_pct"],
            "s1_20_23": c20["s1"]["mult"], "ex3_20_23": c20["s1"]["ex3_mult"],
            "s1_21_23": c21["s1"]["mult"], "ex3_21_23": c21["s1"]["ex3_mult"],
            "s1_50bps": ev["IS_20_23"]["costs"]["50bps"]["s1"]["mult"],
            "s2_20_23": c20["s2"]["mult"],
        })
    df_ra = pd.DataFrame(rows_a).sort_values("s1_20_23", ascending=False)
    print(df_ra.to_string(index=False))

    print(f"\n=== ROUND 3B: EXIT TREES PK IN IS (Pool B: 10cm, V2>=90, n={len(pool_b)}) ===")
    pool_b_sim = run_exit_batch(sh, pool_b, modes)
    rows_b = []
    for m in modes:
        ev = eval_d15_modern(pool_b_sim, f"r3_{m}_ret", f"r3_{m}_ex", "sc_wide_12f", dates, csi, {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}, costs_bps=(30,))
        c20 = ev["IS_20_23"]["costs"]["30bps"]
        c21 = ev["IS_21_23"]["costs"]["30bps"]
        rows_b.append({
            "exit": m, "s1_n": c20["s1"]["n"], "wr%": c20["s1"]["wr_pct"], "plr": c20["s1"]["plr"],
            "hold": c20["s1"]["avg_hold"], "mdd%": c20["s1"]["mdd_pct"],
            "s1_20_23": c20["s1"]["mult"], "ex3_20_23": c20["s1"]["ex3_mult"],
            "s1_21_23": c21["s1"]["mult"], "ex3_21_23": c21["s1"]["ex3_mult"],
        })
    print(pd.DataFrame(rows_b).sort_values("s1_20_23", ascending=False).to_string(index=False))

    # Pick Top-4 Exit Trees from IS (plus baseline X_TP15) -> VAL CHECKPOINT #1 (2024-01-01..2025-06-30 ex924 ONLY!)
    top_modes = ["X_TP15"] + [m for m in df_ra["exit"].head(5).tolist() if m != "X_TP15"]
    val_base = df[(df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & (df["true_veto_eod"] == 0)].copy()
    val_base["buy_ti"] = val_base["ti"]
    val_a = val_base[(val_base["is_20"] == 0) & (val_base["amt_t_yi"] >= 1.5) & (val_base["sc_wide_12f"] >= 85)].copy()
    val_a_sim = run_exit_batch(sh, val_a, top_modes)

    print(f"\n=== ROUND 3 VAL CHECKPOINT #1 (VAL_EX924: 2024-01-01..2025-06-30 ex924, Pool A n={len(val_a)}) ===")
    rows_val = []
    for m in top_modes:
        ev = eval_d15_modern(val_a_sim, f"r3_{m}_ret", f"r3_{m}_ex", "sc_wide_12f", dates, csi, VAL_PERIODS, costs_bps=(30, 50))
        vx = ev["VAL_EX924"]["costs"]["30bps"]
        va = ev["VAL_ALL"]["costs"]["30bps"]
        rows_val.append({
            "exit": m,
            "val_ex924_ew": vx["ew_mult"],
            "val_ex924_n": vx["s1"]["n"], "val_wr%": vx["s1"]["wr_pct"], "val_plr": vx["s1"]["plr"],
            "val_mdd%": vx["s1"]["mdd_pct"], "val_ex924_s1": vx["s1"]["mult"], "val_ex3": vx["s1"]["ex3_mult"],
            "val_50bps": ev["VAL_EX924"]["costs"]["50bps"]["s1"]["mult"],
            "val_all_s1": va["s1"]["mult"],
        })
    print(pd.DataFrame(rows_val).to_string(index=False))

    # Update rounds_ledger.json
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 3]
    ledger["rounds"].append({
        "round": 3,
        "name": "Exit Tree Surgery (11 Exits PK in IS) + VAL Checkpoint #1",
        "is_pool_a_pk": rows_a,
        "is_pool_b_pk": rows_b,
        "val_checkpoint_1": rows_val,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 3 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
