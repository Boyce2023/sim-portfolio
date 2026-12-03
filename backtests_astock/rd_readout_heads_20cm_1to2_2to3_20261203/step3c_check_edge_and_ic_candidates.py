#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3c_check_edge_and_ic_candidates.py
Exhaustive check of remaining cross-layer candidates (Table 1 + Table 2 combinations,
20cm big_up/margin/turn20d, 1to2 rz_amt_share/oth_zt, 2to3 bcn08 promotion/sort,
high A->S promotion, fangong oversold spring) across IS, blind OOS, and +/-25% perturbation.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
RD036_P2 = SIM / "backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"

for _p in (OUT_DIR, ISE_DIR, RD036_P2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_rd036 as cm  # noqa: E402
from is_sim_utils import eval_trades, sim_1slot_generic  # noqa: E402
from oos_eval_lib import attach_u5_full_returns, eval_wins, load_csi300_map, run_slot_wins  # noqa: E402


def _p(lbl: str, w: dict[str, Any]) -> None:
    i, o, y25, y26, f = w["IS"], w["OOS"], w["Y25"], w["Y26"], w["FULL"]
    print(f"  {lbl:34s} | IS(n={i['n']:2d} wr={i['wr']:4.1f}% {i['mult']:6.2f}x mdd={i['mdd']:4.1f}%) | OOS(n={o['n']:2d} wr={o['wr']:4.1f}% {o['mult']:5.2f}x mdd={o['mdd']:4.1f}% [25:{y25['mult']:.2f} 26:{y26['mult']:.2f}]) | 5Y={f['mult']:7.2f}x")


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))
    cal, c3 = load_csi300_map()

    # 1. 20cm: check Table1+2 combinations on Elig & >=76 Edge
    print("=== [1] 20cm (Table 1 + Table 2) ===", flush=True)
    d20 = pools["20cm"].copy()
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    d20["u5_ret"], d20["u5_ex"] = attach_u5_full_returns(d20, "20cm", ra, r_20_tr)
    e20 = d20[d20["elig_v231"]].copy()
    e20_u = e20.assign(exit_date=e20["u5_ex"])
    b20 = run_slot_wins(e20_u, np.ones(len(e20_u), dtype=bool), "sc_v23", "u5_ret", c3, cal, strict_gt=True)
    _p("Base_20cm (U5)", b20)
    for nm, gm, rks in [
        ("Sort_Margin2_BigUp2_Turn2", np.ones(len(e20_u), dtype=bool), e20_u["sc_v23"] + 2.0 * e20_u["t1_margin_elig"].fillna(0) + 2.0 * (e20_u["bs_big_up"] >= 1).astype(float) + 2.0 * (e20_u["t1_turn_20d_mean"].fillna(0) >= 12.0).astype(float)),
        ("Sort_BigUp3_NoBrk", np.ones(len(e20_u), dtype=bool), e20_u["sc_v23"] + 3.0 * (e20_u["bs_big_up"] >= 1).astype(float) - 3.0 * e20_u["bs_brk"]),
        ("Sort_Bcn08_3_Margin_2", np.ones(len(e20_u), dtype=bool), e20_u["sc_v23"] + 3.0 * e20_u["any_bcn08"] + 2.0 * e20_u["t1_margin_elig"].fillna(0)),
        ("Gate_Turn20>=5", e20_u["t1_turn_20d_mean"].fillna(0) >= 5.0, e20_u["sc_v23"]),
        ("Gate_MarginOrBigUp", (e20_u["t1_margin_elig"].fillna(0) >= 1) | (e20_u["bs_big_up"] >= 1), e20_u["sc_v23"]),
    ]:
        w = run_slot_wins(e20_u, gm, rks, "u5_ret", c3, cal, strict_gt=True)
        _p(nm, w)

    # Also test 20cm >= 76 promotion with BigUp + Margin + Turn20 + NoBrk
    p76 = d20[d20["sc_v23"] >= 76.0].copy()
    p76_u = p76.assign(exit_date=p76["u5_ex"])
    d_add = 2.0 * p76_u["t1_margin_elig"].fillna(0) + 2.0 * (p76_u["bs_big_up"] >= 1).astype(float) - 4.0 * p76_u["bs_brk"]
    w76 = run_slot_wins(p76_u, (p76_u["sc_v23"] + p76_u["delta_thm"] + d_add) >= p76_u["thr_v231"], p76_u["sc_v23"], "u5_ret", c3, cal, strict_gt=True)
    _p("P76_Marg2_BigUp2_BrkM4", w76)

    # Check 20cm perturbation for Sort_Margin2_BigUp2_Turn2 & Sort_Bcn08_3_Margin_2
    for base_w_name, f_fn in [
        ("Marg_BigUp_Turn", lambda w: e20_u["sc_v23"] + w * (e20_u["t1_margin_elig"].fillna(0) + (e20_u["bs_big_up"] >= 1).astype(float) + (e20_u["t1_turn_20d_mean"].fillna(0) >= 12.0).astype(float))),
        ("BigUp_Brk", lambda w: e20_u["sc_v23"] + w * ((e20_u["bs_big_up"] >= 1).astype(float) - e20_u["bs_brk"])),
    ]:
        hits_is, hits_oos = 0, 0
        grid = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
        g_res = []
        for w in grid:
            ww = run_slot_wins(e20_u, np.ones(len(e20_u), dtype=bool), f_fn(w), "u5_ret", c3, cal, strict_gt=True)
            bi, bo = ww["IS"]["mult"] > b20["IS"]["mult"], ww["OOS"]["mult"] > b20["OOS"]["mult"]
            hits_is += int(bi)
            hits_oos += int(bo)
            g_res.append((w, ww["IS"]["mult"], ww["OOS"]["mult"], ww["Y26"]["mult"]))
        print(f"  Pert {base_w_name:18s}: IS {hits_is}/{len(grid)}, OOS {hits_oos}/{len(grid)} | {g_res}")

    # 2. 1to2: test rz_amt_share / lasa / oth_zt_sh / top50_pm
    print("\n=== [2] 1to2 (Table 1 + Table 2) ===", flush=True)
    d12 = pools["1to2"].copy()
    d12["net_ret"] = d12["net_ret_030"].astype(float)
    _, sb12 = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float), wf_only=False)
    wb12 = eval_wins(sb12, "net_ret_030", c3, cal)
    _p("Base_1to2_V20", wb12)
    for nm, dv in [
        ("Bon_RzSh8_15_Pen_OthZt18_15", 15.0 * (d12["t1_rz_amt_share"].fillna(0) >= 0.08).astype(float) - 15.0 * (d12["bs_oth_zt_sh"] >= 0.018).astype(float)),
        ("Bon_RzSh8_20", 20.0 * (d12["t1_rz_amt_share"].fillna(0) >= 0.08).astype(float)),
        ("Pen_OthZt18_20", -20.0 * (d12["bs_oth_zt_sh"] >= 0.018).astype(float)),
        ("Pen_Bcn08_20", -20.0 * d12["bs_bcn08"].astype(float)),
        ("Bon_Top50_20", 20.0 * (d12["t1_top50_pm_cnt"].fillna(0) >= 1).astype(float)),
    ]:
        _, sm = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + dv.to_numpy(float), wf_only=False)
        _p(nm, eval_wins(sm, "net_ret_030", c3, cal))

    # 3. 2to3: test bs_bcn08 promotion [84, 89] + sorting + mkt_pct_above_ma20 penalty
    print("\n=== [3] 2to3 (Table 1 + Table 2 + Edge Bcn08) ===", flush=True)
    d23 = pools["2to3"].copy()
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}
    d23["u5_ret"], d23["u5_ex"] = attach_u5_full_returns(d23, "2to3", ra, r_23_combo)
    d23_u = d23.assign(exit_date=d23["u5_ex"])
    tie23 = ["open_pct", "plate_sz", "c6"]
    b23 = run_slot_wins(d23_u, d23_u["elig_v231"], "sc_m2", "u5_ret", c3, cal, strict_gt=False, tie_cols=tie23, use_hhmm=True)
    _p("Base_2to3 (U5)", b23)
    for nm, mk, rks in [
        ("Sort_Bcn08_p5", d23_u["elig_v231"], d23_u["sc_m2"] + 5.0 * d23_u["bs_bcn08"]),
        ("Prom_Bcn08_p6_ge90", (d23_u["sc_m2"] + 6.0 * d23_u["bs_bcn08"]) >= 90.0, d23_u["sc_m2"] + 6.0 * d23_u["bs_bcn08"]),
        ("Prom_AnyBcn08_p6_ge90", (d23_u["sc_m2"] + 6.0 * d23_u["any_bcn08"]) >= 90.0, d23_u["sc_m2"] + 6.0 * d23_u["any_bcn08"]),
        ("Prom_FundQoQ5_p4_ge90", (d23_u["sc_m2"] + 4.0 * (d23_u["t1_fund_cnt_qoq"].fillna(0) >= 5).astype(float)) >= 90.0, d23_u["sc_m2"]),
        ("Prom_Sp2_Bcn05_p4_ge90", (d23_u["sc_m2"] + 4.0 * ((d23_u["bs_sp"] >= 2.0) & (d23_u["any_bcn05"] == 1)).astype(float)) >= 90.0, d23_u["sc_m2"]),
    ]:
        _p(nm, run_slot_wins(d23_u, mk, rks, "u5_ret", c3, cal, strict_gt=False, tie_cols=tie23, use_hhmm=True))

    # 4. 3to4 & high & fangong check
    print("\n=== [4] 3to4 / high / fangong Remaining Checks ===", flush=True)
    e34_ra = ra["elig_pools"]["3to4"].copy()
    e34_ra["c6"] = e34_ra["code"].astype(str).str.zfill(6)
    e34_ra["buy_date"] = e34_ra["buy_date"].astype(str).str[:10]
    cols_ml = [c for c in pools["3to4"].columns if c.startswith(("ml_", "dual_", "sw2_", "bs_", "any_", "all_", "max_", "mkt_", "t1_", "cx_"))]
    e34 = e34_ra.merge(pools["3to4"][["buy_date", "c6"] + cols_ml].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    e34["u5_ret"], e34["u5_ex"] = attach_u5_full_returns(e34, "3to4", ra, r_34_full)
    e34["_prio"] = e34["score_v231"].astype(float) * 10.0 + pd.to_numeric(e34["prio_tie"], errors="coerce").fillna(0.0) * 0.1
    e34_u = e34.assign(exit_date=e34["u5_ex"])
    _p("3to4_Base (U5)", run_slot_wins(e34_u, np.ones(len(e34_u), dtype=bool), "_prio", "u5_ret", c3, cal, strict_gt=False, use_hhmm=True))
    _p("3to4_Drop_AnyQ3 (U5)", run_slot_wins(e34_u, e34_u["any_q3"] == 0, "_prio", "u5_ret", c3, cal, strict_gt=False, use_hhmm=True))
    _p("3to4_Drop_BsBrk (U5)", run_slot_wins(e34_u, e34_u["bs_brk"] == 0, "_prio", "u5_ret", c3, cal, strict_gt=False, use_hhmm=True))

    fg = pools["fangong"].copy()
    for cn, cmk in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub = fg[cmk].copy()
        for nm, rk in [
            ("Base", sub["sc_v231"]),
            ("IrZ_p2_Sp1d_m2", sub["sc_v231"] + 2.0 * (sub["bs_ir_z"] >= 0.5).astype(float) - 2.0 * (sub["bs_sp_1d"] >= 0.2).astype(float)),
            ("ExtYzCnt_p2_AmtSh_m2", sub["sc_v231"] + 2.0 * (sub["bs_ext_yz_cnt"] >= 5).astype(float) - 2.0 * (sub["bs_amt_sh1"] >= 0.003).astype(float)),
        ]:
            sub["_rk"] = rk
            top3 = sub.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w = top3.groupby("t0_date").agg(ret=("ret_h5", "mean"), bd=("buy_date", "first"))
            w_is, w_oos = w[w["bd"] <= "2024-12-31"]["ret"], w[w["bd"] >= "2025-01-01"]["ret"]
            print(f"  fg_{cn}_{nm:20s} | IS({len(w_is):2d}): {np.prod(1+w_is):.3f}x | OOS({len(w_oos):2d}): {np.prod(1+w_oos):.3f}x")


if __name__ == "__main__":
    main()
