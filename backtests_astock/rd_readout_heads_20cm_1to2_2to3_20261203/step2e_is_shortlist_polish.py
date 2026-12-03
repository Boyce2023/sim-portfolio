#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2e_is_shortlist_polish.py
Verify & refine IS-only (<= 2024-12-31) shortlist on BOTH V23.1 base returns AND U5_Full causal intraday returns,
so we lock clean 2-3 factor readout heads before running blind OOS!
Zero 2025-2026 data is read or inspected!
"""
from __future__ import annotations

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
import intraday_sell_engine as ise  # noqa: E402
from is_sim_utils import close_gap_flip_rank, eval_collision_flip, eval_trades, sim_1slot_generic  # noqa: E402

IS_CUT = "2024-12-31"


def attach_u5_is_returns(df: pd.DataFrame, st: str, ra: dict[str, Any], rcfg: dict[str, Any]) -> pd.Series:
    cal_set = set(ra["cal_5y"])
    lk = {}
    for r in ra["elig_pools"][st].to_dict("records"):
        lk[(str(r["buy_date"])[:10], str(r.get("c6") or r.get("code")).zfill(6))] = r
    rets = []
    for row in df.to_dict("records"):
        key = (str(row["buy_date"])[:10], str(row["c6"]).zfill(6))
        src = lk.get(key)
        if src is None:
            rets.append(float(row["net_ret_030"]))
        else:
            res = ise.sim_trade_causal(src, st, ra, rcfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
            rets.append(float(res["net_ret"]))
    return pd.Series(rets, index=df.index)


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))

    # STRICTLY IS <= 2024-12-31!
    is_p = {k: v[v["buy_date"] <= IS_CUT].copy().reset_index(drop=True) for k, v in pools.items()}
    del pools

    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}

    # =========================================================================
    # 1. 20cm IS Polish (on elig_v231, both V23.1 return & U5 return)
    # =========================================================================
    print("=== [1] 20cm IS POLISH (V23.1 & U5 Returns) ===", flush=True)
    e20 = is_p["20cm"][is_p["20cm"]["elig_v231"]].copy()
    e20["sc_base"] = e20["sc_v23"]
    e20["u5_ret"] = attach_u5_is_returns(e20, "20cm", ra, r_20_tr)

    # Print all 26 IS collision days details
    vc20 = e20["buy_date"].value_counts()
    c_dts = sorted(vc20[vc20 >= 2].index)
    print(f"20cm IS collision days: {len(c_dts)}")
    # Test clean 2-3 factor readout combinations on 20cm Elig
    cand_20 = [
        ("Base_V231", np.ones(len(e20), dtype=bool), "sc_base"),
        ("Veto_ExtYz>=0.0005", e20["bs_ext_yz_sh"] < 0.0005, "sc_base"),
        ("Veto_OthYz>=0.00035", e20["bs_oth_yz_sh"] < 0.00035, "sc_base"),
        ("Veto_OthYz>=0.0003_And_Cw>=4", ~((e20["bs_oth_yz_sh"] >= 0.0003) & (e20["bs_cw"] >= 4)), "sc_base"),
        ("Veto_Seal>=0.06_And_OthYz>=3e-4", ~((e20["t1_seal_ratio"].fillna(0) >= 0.06) & (e20["bs_oth_yz_sh"] >= 0.0003)), "sc_base"),
        ("Sort_CG_g6_d10", np.ones(len(e20), dtype=bool), close_gap_flip_rank(e20, "sc_base", "dual_t4", 6.0, 10.0, True)),
        ("Sort_CG_g6_d10_nb", np.ones(len(e20), dtype=bool), close_gap_flip_rank(e20, "sc_base", "dual_t4_nb", 6.0, 10.0, True)),
        ("Sort_ExtYzVeto_Plus_CG6_10", e20["bs_ext_yz_sh"] < 0.0005, close_gap_flip_rank(e20, "sc_base", "dual_t4", 6.0, 10.0, True)),
        ("Sort_RkRot_Bonus3_ExtYzVeto", e20["bs_ext_yz_sh"] < 0.0005, e20["sc_base"] + 3.0 * (e20["bs_rk_rot"] >= 0.80).astype(float)),
        ("Sort_SealLow3_TurnHi3_ExtYzVeto", e20["bs_ext_yz_sh"] < 0.0005, e20["sc_base"] - 3.0 * (e20["t1_seal_ratio"].fillna(0) >= 0.06).astype(float) + 2.0 * (e20["t1_turn_20d_mean"].fillna(0) >= 15.0).astype(float)),
    ]
    for nm, gm, rkv in cand_20:
        sub = e20[gm].copy()
        sub["_rk"] = rkv[gm] if isinstance(rkv, pd.Series) else e20[rkv][gm]
        sl = sim_1slot_generic(sub, "_rk", strict_gt=True)
        ev_v = eval_trades(sl, "net_ret_030")
        ev_u = eval_trades(sl, "u5_ret")
        print(f"  {nm:32s} | pool={len(sub):3d} 1S_n={ev_v['n']:2d} | V231: {ev_v['mult']:6.2f}x mdd={ev_v['mdd']:4.1f}% wr={ev_v['wr']:4.1f}% | U5: {ev_u['mult']:6.2f}x mdd={ev_u['mdd']:4.1f}%")

    # Also test >= 76 scorecard promotion+demotion in IS on U5
    p76 = is_p["20cm"][is_p["20cm"]["sc_v23"] >= 76.0].copy()
    p76["sc_sum"] = p76["sc_v23"] + p76["delta_thm"]
    p76["d_ml"] = 3 * (p76["bs_rk_rot"] >= 0.80).astype(float) * (p76["bs_brk"] == 0).astype(float) - 4 * (p76["bs_oth_yz_sh"] >= 0.0003).astype(float) - 4 * (p76["bs_brk"] == 1).astype(float)
    sub76 = p76[(p76["sc_sum"] + p76["d_ml"]) >= p76["thr_v231"]].copy()
    sub76["u5_ret"] = attach_u5_is_returns(sub76, "20cm", ra, r_20_tr)
    sl76 = sim_1slot_generic(sub76, "sc_v23", strict_gt=True)
    print(f"  P76_d_ml_PureSort                | pool={len(sub76):3d} 1S_n={len(sl76):2d} | V231: {eval_trades(sl76,'net_ret_030')['mult']:6.2f}x | U5: {eval_trades(sl76,'u5_ret')['mult']:6.2f}x")

    # =========================================================================
    # 2. 1to2 IS Polish (V20 exact causal)
    # =========================================================================
    print("\n=== [2] 1to2 IS POLISH ===", flush=True)
    d12 = is_p["1to2"].copy()
    d12["net_ret"] = d12["net_ret_030"].astype(float)
    _, sb12 = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float), wf_only=False)
    ev12 = eval_trades(sb12, "net_ret_030")
    print(f"  Base_V20                 | 1S: n={ev12['n']:2d} wr={ev12['wr']:4.1f}% mean={ev12['mean']:+5.2f}% mult={ev12['mult']:5.2f}x mdd={ev12['mdd']:4.1f}%")
    for nm, d_arr in [
        ("Pen_Sw2Sp20_OthZt15", -20.0 * (d12["sw2_sp"] > 0).astype(float) - 15.0 * (d12["bs_oth_zt_sh"] >= 0.018).astype(float)),
        ("Pen_Sw2Sp25_DistMa5_15", -25.0 * (d12["sw2_sp"] > 0).astype(float) - 15.0 * (d12["t1_dist_ma5"].fillna(0) >= 0.08).astype(float)),
        ("Pen_Sw2Sp20_ExtYz15", -20.0 * (d12["sw2_sp"] > 0).astype(float) - 15.0 * (d12["mkt_ext_yizi_cnt"] >= 6).astype(float)),
        ("Bon_Rz8_15_Pen_Sw2Sp20", 15.0 * (d12["t1_rz_amt_share"].fillna(0) >= 0.08).astype(float) - 20.0 * (d12["sw2_sp"] > 0).astype(float)),
        ("Bon_Top50_20_Pen_Sw2Sp20", 20.0 * (d12["t1_top50_pm_cnt"].fillna(0) >= 1).astype(float) - 20.0 * (d12["sw2_sp"] > 0).astype(float)),
    ]:
        pm, slm = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + d_arr.to_numpy(float), wf_only=False)
        ev = eval_trades(slm, "net_ret_030")
        print(f"  {nm:26s} | pass={len(pm):3d} 1S: n={ev['n']:2d} wr={ev['wr']:4.1f}% mean={ev['mean']:+5.2f}% mult={ev['mult']:5.2f}x mdd={ev['mdd']:4.1f}%")

    # =========================================================================
    # 3. 2to3 IS Polish (V23.1 & U5 Returns)
    # =========================================================================
    print("\n=== [3] 2to3 IS POLISH (V23.1 & U5 Returns) ===", flush=True)
    e23 = is_p["2to3"][is_p["2to3"]["elig_v231"]].copy()
    e23["u5_ret"] = attach_u5_is_returns(e23, "2to3", ra, r_23_combo)
    tie23 = ["open_pct", "plate_sz", "c6"]
    b23 = sim_1slot_generic(e23, "sc_m2", strict_gt=False, tie_cols=tie23, use_hhmm=True)
    print(f"  Base_M2>=90              | pool={len(e23):3d} 1S_n={len(b23):2d} | V231: {eval_trades(b23,'net_ret_030')['mult']:5.2f}x | U5: {eval_trades(b23,'u5_ret')['mult']:5.2f}x mdd={eval_trades(b23,'u5_ret')['mdd']:4.1f}%")
    for nm, gm, rkv in [
        ("Drop_BigUp2d>=6", e23["bs_big_up2d"] < 6, "sc_m2"),
        ("Drop_Rzye>=3.5", e23["t1_rzye_yi"].fillna(0) < 3.5, "sc_m2"),
        ("Drop_Seal>=0.035", e23["t1_seal_ratio"].fillna(0) < 0.035, "sc_m2"),
        ("Sort_Q4_p4_Q1_m4", np.ones(len(e23), dtype=bool), e23["sc_m2"] + 4.0 * e23["any_q4"] - 4.0 * e23["any_q1"]),
        ("Sort_IrPen4_BigUpPen4", np.ones(len(e23), dtype=bool), e23["sc_m2"] - 4.0 * (e23["bs_ir_z"] >= 0.8).astype(float) - 4.0 * (e23["bs_big_up2d"] >= 6).astype(float)),
        ("Sort_Reopen1_p4_SealPen4", np.ones(len(e23), dtype=bool), e23["sc_m2"] + 4.0 * (e23["t1_reopen_cnt"].fillna(1) >= 1).astype(float) - 4.0 * (e23["t1_seal_ratio"].fillna(0) >= 0.035).astype(float)),
    ]:
        sub = e23[gm].copy()
        sub["_rk"] = rkv[gm] if isinstance(rkv, pd.Series) else e23[rkv][gm]
        sl = sim_1slot_generic(sub, "_rk", strict_gt=False, tie_cols=tie23, use_hhmm=True)
        print(f"  {nm:26s} | pool={len(sub):3d} 1S_n={len(sl):2d} | V231: {eval_trades(sl,'net_ret_030')['mult']:5.2f}x | U5: {eval_trades(sl,'u5_ret')['mult']:5.2f}x mdd={eval_trades(sl,'u5_ret')['mdd']:4.1f}%")

    # =========================================================================
    # 4. 3to4 IS Polish (exact ra elig_pools['3to4'] vs U5_Full!)
    # =========================================================================
    print("\n=== [4] 3to4 IS POLISH (Exact ra['elig_pools']['3to4'] V23.1 & U5 Returns) ===", flush=True)
    e34_ra = ra["elig_pools"]["3to4"].copy()
    e34_ra["c6"] = e34_ra["code"].astype(str).str.zfill(6)
    e34_ra["buy_date"] = e34_ra["buy_date"].astype(str).str[:10]
    e34_ra = e34_ra[e34_ra["buy_date"] <= IS_CUT].copy()
    # Merge rich features onto exact e34_ra
    cols_ml = [c for c in is_p["3to4"].columns if c.startswith(("ml_", "dual_", "sw2_", "bs_", "any_", "all_", "max_", "mkt_", "t1_", "cx_"))]
    e34 = e34_ra.merge(is_p["3to4"][["buy_date", "c6"] + cols_ml].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    e34["u5_ret"] = attach_u5_is_returns(e34, "3to4", ra, r_34_full)
    e34["_prio"] = e34["score_v231"].astype(float) * 10.0 + pd.to_numeric(e34["prio_tie"], errors="coerce").fillna(0.0) * 0.1
    b34 = sim_1slot_generic(e34, "_prio", strict_gt=False, use_hhmm=True)
    print(f"  Base_ra_elig_3to4        | pool={len(e34):2d} 1S_n={len(b34):2d} | V231: {eval_trades(b34,'net_ret_030')['mult']:6.2f}x mdd={eval_trades(b34,'net_ret_030')['mdd']:4.1f}% | U5: {eval_trades(b34,'u5_ret')['mult']:6.2f}x mdd={eval_trades(b34,'u5_ret')['mdd']:4.1f}%")
    for nm, gm in [
        ("Drop_AnyQ4", e34["any_q4"] == 0),
        ("Drop_BsNbBrk", e34["bs_nb_brk"] == 0),
        ("Drop_AnyBrk", e34["any_brk"] == 0),
        ("Drop_AnyQ3", e34["any_q3"] == 0),
        ("Drop_Q4_Or_Brk", (e34["any_q4"] == 0) & (e34["bs_nb_brk"] == 0)),
        ("Drop_FundCnt>=10", e34["t1_fund_cnt"].fillna(0) < 10),
        ("Drop_FundQoQ>=10", e34["t1_fund_cnt_qoq"].fillna(0) < 10),
        ("Drop_LhbNet>=0.3", e34["bs_lhb_net"] < 0.3),
    ]:
        sl = sim_1slot_generic(e34[gm], "_prio", strict_gt=False, use_hhmm=True)
        print(f"  {nm:24s} | pool={int(gm.sum()):2d} 1S_n={len(sl):2d} | V231: {eval_trades(sl,'net_ret_030')['mult']:6.2f}x mdd={eval_trades(sl,'net_ret_030')['mdd']:4.1f}% | U5: {eval_trades(sl,'u5_ret')['mult']:6.2f}x mdd={eval_trades(sl,'u5_ret')['mdd']:4.1f}%")

    # =========================================================================
    # 5. fangong IS Polish with Table 1+2
    # =========================================================================
    print("\n=== [5] fangong IS POLISH (Table 1 + Table 2) ===", flush=True)
    fg = is_p["fangong"].copy()
    for cname, cmask in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub = fg[cmask].copy()
        for nm, rk_expr in [
            ("Base_V231", sub["sc_v231"]),
            ("Plus_FundQoQ2_Ret20Pen2", sub["sc_v231"] + 2.0 * (sub["t1_fund_cnt_qoq"].fillna(0) >= 2).astype(float) - 2.0 * (sub["t1_ret_20d"].fillna(0) >= 0.05).astype(float)),
            ("Plus_FundQoQ2_OthPen2", sub["sc_v231"] + 2.0 * (sub["t1_fund_cnt_qoq"].fillna(0) >= 2).astype(float) - 2.0 * (sub["bs_oth_top1_r1"] >= 0.08).astype(float)),
            ("Plus_Ret20Low2_IrZ2", sub["sc_v231"] + 2.0 * (sub["t1_ret_20d"].fillna(0) <= -0.05).astype(float) + 1.5 * np.clip(sub["bs_ir_z"], -1.0, 2.0)),
        ]:
            sub["_rk"] = rk_expr
            top3 = sub.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w = top3.groupby("t0_date")["ret_h5"].mean()
            print(f"  {cname:7s} {nm:24s} | waves={len(w):2d} wr={(w>0).mean()*100:4.1f}% mean={w.mean()*100:+5.2f}% mult={np.prod(1+w):.3f}x")


if __name__ == "__main__":
    main()
