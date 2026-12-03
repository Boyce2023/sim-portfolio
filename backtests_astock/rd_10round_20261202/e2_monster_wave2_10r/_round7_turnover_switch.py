#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round7_turnover_switch.py — Round 7: Same-Day Tie-Breaking, Dynamic Stagnant-Position
Switching (with Full Double Friction), and S1 vs S2 Slot Comparison.
STRICTLY IS (2020-08-24..2023-12-31) ONLY! ZERO access to VAL or VAULT!
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _exits_10r import IS_SUBPERIODS, build_sell_helpers, csi300_period_mult, eval_d15_modern, in_period_mask, simulate_k_slots_mtm
from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def simulate_s1_with_switch(
    sh: dict[str, Any],
    df_sub: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    rt_bps: float = 30.0,
    min_hold_sw: int = 3,
    ret_hi_sw: float = 0.02,
    ret_lo_sw: float = -0.05,
    new_min_sc: float = 90.0,
    min_delta_sc: float = 4.0,
) -> dict[str, Any]:
    """
    Strictly causal S1 simulation with optional intraday/14:55 switch from stagnant holding
    (d_h >= min_hold_sw, ret in [ret_lo_sw, ret_hi_sw], not ZT, sellable_close) to a new
    candidate with score >= max(new_min_sc, held_score + min_delta_sc).
    Full round-trip friction `rt_bps` is charged on BOTH the switched-out trade and new trade!
    """
    pm = in_period_mask(dates, IS_SUBPERIODS["IS_20_23"])
    pm21 = in_period_mask(dates, IS_SUBPERIODS["IS_21_23"])
    sub = df_sub.dropna(subset=[ret_col, "sc_w2_14f_pro"]).copy()
    sub = sub[sub[ex_col] >= 0]

    by_day: dict[int, list[Any]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        bti = int(r.buy_ti)
        if pm[bti]:
            by_day[bti].append(r)
    for bti in by_day:
        by_day[bti].sort(key=lambda r: (float(r.sc_w2_14f_pro), float(r.amt_t_yi)), reverse=True)

    ac, is_zt, sc = sh["ac"], sh["is_zt"], sh["sellable_close"]
    c = rt_bps / 10000.0

    # Active position dict or None
    pos = None
    trades = []
    switch_cnt = 0

    for ti in np.flatnonzero(pm):
        # 1. Check if active position naturally exits BEFORE or ON day ti
        # Note: if pos exits naturally on pos.ex_ti == ti, slot becomes free at ti + 1 (consistent with simulate_k_slots_mtm: slot_free = ex_ti + 1)
        if pos is not None and ti > pos["ex_ti"]:
            trades.append(pos)
            pos = None

        # 2. Check switch opportunity at 14:55 on day ti while pos is open and NOT naturally exiting today
        if pos is not None and ti < pos["ex_ti"] and ti > pos["buy_ti"] and ti in by_day:
            d_h = ti - pos["buy_ti"]
            j_cur = pos["j"]
            if d_h >= min_hold_sw and sc[ti, j_cur] and (not is_zt[ti, j_cur]):
                cur_ret = float(ac[ti, j_cur]) / pos["p_in"] - 1.0
                if ret_lo_sw <= cur_ret <= ret_hi_sw:
                    top = by_day[ti][0]
                    if str(top.code) != pos["code"] and float(top.sc_w2_14f_pro) >= max(new_min_sc, pos["sc"] + min_delta_sc):
                        # Execute switch: close pos at ti close, record switched trade, open top at ti close
                        trades.append({
                            "buy_ti": pos["buy_ti"], "ex_ti": ti, "g_ret": cur_ret,
                            "code": pos["code"], "sc": pos["sc"], "switched": True,
                        })
                        switch_cnt += 1
                        p_new = float(ac[ti, int(top.j)])
                        pos = {
                            "buy_ti": ti, "ex_ti": int(getattr(top, ex_col)),
                            "g_ret": float(getattr(top, ret_col)),
                            "code": str(top.code), "j": int(top.j),
                            "sc": float(top.sc_w2_14f_pro), "p_in": p_new, "switched": False,
                        }
                        continue

        # 3. If slot free and signal today
        if pos is None and ti in by_day:
            top = by_day[ti][0]
            p_new = float(ac[ti, int(top.j)])
            pos = {
                "buy_ti": ti, "ex_ti": int(getattr(top, ex_col)),
                "g_ret": float(getattr(top, ret_col)),
                "code": str(top.code), "j": int(top.j),
                "sc": float(top.sc_w2_14f_pro), "p_in": p_new, "switched": False,
            }

    if pos is not None:
        trades.append(pos)

    net = np.array([(1.0 + t["g_ret"]) * (1.0 - c) - 1.0 for t in trades], dtype=float)
    b_tis = np.array([t["buy_ti"] for t in trades], dtype=int)
    eq = np.cumprod(1.0 + np.clip(net, -0.99, 10.0))
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(-np.min(eq / pk - 1.0)) if len(eq) > 0 else 0.0
    mult = float(eq[-1]) if len(eq) > 0 else 1.0
    ex3 = float(np.prod(1.0 + np.sort(net)[:-3])) if len(net) > 3 else 1.0
    ex5 = float(np.prod(1.0 + np.sort(net)[:-5])) if len(net) > 5 else 1.0
    net21 = net[pm21[b_tis]] if len(net) > 0 else np.array([])
    mult21 = float(np.prod(1.0 + net21)) if len(net21) > 0 else 1.0
    ex3_21 = float(np.prod(1.0 + np.sort(net21)[:-3])) if len(net21) > 3 else 1.0
    w = net > 0
    aw = float(net[w].mean()) if w.any() else 0.0
    al = float(-net[~w].mean()) if (~w).any() else 0.0
    plr = float(aw / al) if al > 1e-9 else 99.0
    holds = np.array([t["ex_ti"] - t["buy_ti"] for t in trades], dtype=float)
    return {
        "n": int(len(net)), "sw_cnt": int(switch_cnt), "wr%": round(float(w.mean() * 100), 2) if len(net) else 0.0,
        "plr": round(plr, 3), "mdd%": round(mdd * 100, 2), "hold": round(float(holds.mean()), 2) if len(holds) else 0.0,
        "s1_20": round(mult, 4), "ex3_20": round(ex3, 4), "ex5_20": round(ex5, 4),
        "s1_21": round(mult21, 4), "ex3_21": round(ex3_21, 4),
    }


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]
    df["days_listed"] = d["days_listed"][df["ti"].to_numpy(int), df["j"].to_numpy(int)]

    is_df = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0) & (df["amt_t_yi"] >= 1.5)].copy()
    sc14, _ = compute_w2_14f_pro(is_df)
    is_df["sc_w2_14f_pro"] = sc14
    is_df["neg_turn"] = -is_df["d6_turn_pct_t"]
    is_df["neg_vpk"] = -is_df["d2_vol_ratio_pk"]

    # G16 & G18 in IS
    g16 = (is_df["d8_mkt_ew_ret_5d"] > -0.03) & (is_df["d8_mkt_zhaban_rate_t"] < 0.36) & (is_df["days_listed"] >= 180)
    g18 = g16 & (is_df["d8_mkt_zt_tot_t"] >= 35)

    pds = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}

    # 1. Same-Day Tie-Breaking PK
    print("=== ROUND 7A: SAME-DAY TIE-BREAKER PK IN IS ===")
    tie_rows = []
    for cfg_nm, mask, thr, rc, ec in [
        ("G16_thr85_TP16D7", g16, 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        ("G16_thr85_TP15D7", g16, 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        ("G18_thr83_TP15D7", g18, 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
    ]:
        sub = is_df[mask & (is_df["sc_w2_14f_pro"] >= thr)]
        for tnm, tcol, tasc in [
            ("1_amt_t_yi_DESC", "amt_t_yi", False),
            ("2_vol_ratio_pk_ASC", "d2_vol_ratio_pk", True),
            ("3_hr10_released_DESC", "d5_hr10_released", False),
            ("4_turn_pct_ASC", "d6_turn_pct_t", True),
            ("5_pk_amt_yi_DESC", "d1_pk_amt_yi", False),
        ]:
            ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, pds, costs_bps=(30,), tie_col=tcol, tie_asc=tasc)
            s20 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
            s21 = ev["IS_21_23"]["costs"]["30bps"]["s1"]
            s2_20 = ev["IS_20_23"]["costs"]["30bps"]["s2"]
            tie_rows.append({
                "cfg": cfg_nm, "tie": tnm, "n": s20["n"], "wr%": s20["wr_pct"], "plr": s20["plr"],
                "mdd%": s20["mdd_pct"], "s1_20": s20["mult"], "ex3_20": s20["ex3_mult"],
                "s1_21": s21["mult"], "s2_20": s2_20["mult"],
            })
    print(pd.DataFrame(tie_rows).to_string(index=False))

    # 2. Dynamic Stagnant-Position Switching PK (Full Double Friction!)
    print("\n=== ROUND 7B: DYNAMIC SWITCHING PK IN IS (30bps & 50bps double friction) ===")
    sw_rows = []
    for cfg_nm, mask, thr, rc, ec in [
        ("G16_thr85_TP16D7", g16, 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        ("G16_thr85_TP15D7", g16, 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        ("G18_thr83_TP15D7", g18, 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
    ]:
        sub = is_df[mask & (is_df["sc_w2_14f_pro"] >= thr)]
        for rule_nm, mhold, rlo, rhi, nsc, dsc in [
            ("NO_SWITCH", 99, 0.0, 0.0, 999.0, 999.0),
            ("SW_d2_sc90_d4", 2, -0.05, 0.02, 90.0, 4.0),
            ("SW_d3_sc90_d4", 3, -0.05, 0.02, 90.0, 4.0),
            ("SW_d3_sc88_d3", 3, -0.04, 0.03, 88.0, 3.0),
            ("SW_d2_sc92_d5", 2, -0.06, 0.02, 92.0, 5.0),
        ]:
            r30 = simulate_s1_with_switch(sh, sub, rc, ec, dates, csi, rt_bps=30.0, min_hold_sw=mhold, ret_lo_sw=rlo, ret_hi_sw=rhi, new_min_sc=nsc, min_delta_sc=dsc)
            r50 = simulate_s1_with_switch(sh, sub, rc, ec, dates, csi, rt_bps=50.0, min_hold_sw=mhold, ret_lo_sw=rlo, ret_hi_sw=rhi, new_min_sc=nsc, min_delta_sc=dsc)
            sw_rows.append({"cfg": cfg_nm, "rule": rule_nm, **r30, "s1_20_50bps": r50["s1_20"]})
    print(pd.DataFrame(sw_rows).to_string(index=False))

    # 3. S1 vs S2 vs S3 Comparison in IS (using simulate_k_slots_mtm)
    print("\n=== ROUND 7C: S1 vs S2 vs S3 SLOT COMPARISON IN IS (30bps) ===")
    pm20 = in_period_mask(dates, IS_SUBPERIODS["IS_20_23"])
    pm21 = in_period_mask(dates, IS_SUBPERIODS["IS_21_23"])
    slot_rows = []
    for cfg_nm, mask, thr, rc, ec in [
        ("G16_thr85_TP16D7", g16, 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        ("G16_thr85_TP15D7", g16, 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        ("G18_thr83_TP15D7", g18, 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        ("G18_thr84_TP16D7", g18, 84, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
    ]:
        sub = is_df[mask & (is_df["sc_w2_14f_pro"] >= thr)].sort_values(["buy_ti", "sc_w2_14f_pro", "amt_t_yi"], ascending=[True, False, False])
        tr_list = [(int(r.buy_ti), int(getattr(r, ec)), float(getattr(r, rc)), str(r.code), float(r.sc_w2_14f_pro)) for r in sub.itertuples(index=False) if int(getattr(r, ec)) >= 0]
        for k in (1, 2, 3):
            r20 = simulate_k_slots_mtm([t for t in tr_list if pm20[t[0]]], k, 30.0, dates, pm20)
            r21 = simulate_k_slots_mtm([t for t in tr_list if pm21[t[0]]], k, 30.0, dates, pm21)
            slot_rows.append({"cfg": cfg_nm, "slots": f"S{k}", "n_20": r20["n"], "wr%": r20["wr_pct"], "plr": r20["plr"], "mdd%": r20["mdd_pct"], "hold": r20["avg_hold"], "mult_20": r20["mult"], "ex3_20": r20["ex3_mult"], "mult_21": r21["mult"]})
    print(pd.DataFrame(slot_rows).to_string(index=False))

    # Log Round 7
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 7]
    ledger["rounds"].append({
        "round": 7,
        "name": "Same-Day Tie-Breaking, Dynamic Switching & S1 vs S2 vs S3 (IS ONLY)",
        "tie_breakers_is": tie_rows,
        "dynamic_switching_is": sw_rows,
        "slot_comparison_is": slot_rows,
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 7 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()