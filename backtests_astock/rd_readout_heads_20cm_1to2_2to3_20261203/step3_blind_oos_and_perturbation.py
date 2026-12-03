#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_blind_oos_and_perturbation.py
Pure blind OOS (2025, 2026, 2025-2026) & +/-20..30% parameter perturbation evaluation
of ALL IS-locked shortlist readout heads across all 8 strategies.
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
from is_sim_utils import close_gap_flip_rank, eval_collision_flip  # noqa: E402
from oos_eval_lib import attach_u5_full_returns, eval_wins, load_csi300_map, run_slot_wins  # noqa: E402


def _fmt(lbl: str, w: dict[str, Any]) -> str:
    i, o, y25, y26, f = w["IS"], w["OOS"], w["Y25"], w["Y26"], w["FULL"]
    return f"  {lbl:30s} | IS(n={i['n']:2d} wr={i['wr']:4.1f}% {i['mult']:6.2f}x mdd={i['mdd']:4.1f}%) | OOS(n={o['n']:2d} wr={o['wr']:4.1f}% {o['mult']:5.2f}x mdd={o['mdd']:4.1f}% xs={o['xs_pp']:+6.1f}pp [25:{y25['mult']:.2f} 26:{y26['mult']:.2f}]) | 5Y={f['mult']:7.2f}x"


def run_20cm(pools: dict[str, pd.DataFrame], ra: dict[str, Any], c3: dict[str, float], cal: list[str]) -> dict[str, Any]:
    print("\n================ [OOS 20cm] ================", flush=True)
    d20 = pools["20cm"].copy()
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    e20 = d20[d20["elig_v231"]].copy()
    e20["sc_base"] = e20["sc_v23"]
    e20["u5_ret"], e20["u5_ex"] = attach_u5_full_returns(e20, "20cm", ra, r_20_tr)

    out = {"models": {}, "coll_oos": {}, "pert": {}}
    configs = [
        ("Base_V231", np.ones(len(e20), dtype=bool), e20["sc_base"]),
        ("H1_ExtYzVeto_5bp", e20["bs_ext_yz_sh"] < 0.0005, e20["sc_base"]),
        ("H2_OthYzVeto_3.5bp", e20["bs_oth_yz_sh"] < 0.00035, e20["sc_base"]),
        ("H3_CloseGap_6_10", np.ones(len(e20), dtype=bool), close_gap_flip_rank(e20, "sc_base", "dual_t4", 6.0, 10.0, True)),
        ("H4_ExtYz5_Plus_CG6_10", e20["bs_ext_yz_sh"] < 0.0005, close_gap_flip_rank(e20, "sc_base", "dual_t4", 6.0, 10.0, True)),
        ("H5_ExtYz5_SealLow_TurnHi", e20["bs_ext_yz_sh"] < 0.0005, e20["sc_base"] - 3.0 * (e20["t1_seal_ratio"].fillna(0) >= 0.06).astype(float) + 2.0 * (e20["t1_turn_20d_mean"].fillna(0) >= 15.0).astype(float)),
        ("H7_SealOthVeto", ~((e20["t1_seal_ratio"].fillna(0) >= 0.06) & (e20["bs_oth_yz_sh"] >= 0.0003)), e20["sc_base"]),
        ("H8_CloseGap_5_8", np.ones(len(e20), dtype=bool), close_gap_flip_rank(e20, "sc_base", "dual_t4", 5.0, 8.0, True)),
    ]
    for nm, gm, rks in configs:
        wv = run_slot_wins(e20, gm, rks, "net_ret_030", c3, cal, strict_gt=True)
        e20_u = e20.assign(exit_date=e20["u5_ex"])
        wu = run_slot_wins(e20_u, gm, rks, "u5_ret", c3, cal, strict_gt=True)
        out["models"][nm] = {"v231": wv, "u5": wu}
        print(_fmt(nm + " (V231)", wv))
        print(_fmt(nm + " (U5)", wu))

    # H6 P76 Scorecard
    p76 = d20[d20["sc_v23"] >= 76.0].copy()
    p76["d_ml"] = 3 * (p76["bs_rk_rot"] >= 0.80).astype(float) * (p76["bs_brk"] == 0).astype(float) - 4 * (p76["bs_oth_yz_sh"] >= 0.0003).astype(float) - 4 * (p76["bs_brk"] == 1).astype(float)
    m76 = (p76["sc_v23"] + p76["delta_thm"] + p76["d_ml"]) >= p76["thr_v231"]
    w76 = run_slot_wins(p76, m76, "sc_v23", "net_ret_030", c3, cal, strict_gt=True)
    out["models"]["H6_P76_Scorecard_d1"] = {"v231": w76}
    print(_fmt("H6_P76_Scorecard_d1 (V231)", w76))

    # Collision-days only IS vs OOS for CloseGap
    for nm, rks in [("CG_6_10", configs[3][2]), ("CG_5_8", configs[7][2]), ("CG_6_10_nb", close_gap_flip_rank(e20, "sc_base", "dual_t4_nb", 6.0, 10.0, True))]:
        e20["_tmp"] = rks
        c_is = eval_collision_flip(e20[e20["buy_date"] <= "2024-12-31"], "sc_base", "_tmp", "u5_ret")
        c_oos = eval_collision_flip(e20[e20["buy_date"] >= "2025-01-01"], "sc_base", "_tmp", "u5_ret")
        out["coll_oos"][nm] = {"IS": c_is, "OOS": c_oos}
        print(f"  CollOnly {nm:12s} | IS({c_is['n_days']}d diff={c_is['diffs']}): {c_is['base']['mult']:.3f}x->{c_is['new']['mult']:.3f}x | OOS({c_oos['n_days']}d diff={c_oos['diffs']}): {c_oos['base']['mult']:.3f}x->{c_oos['new']['mult']:.3f}x")

    # Perturbation on H1_ExtYzVeto & H2_OthYzVeto (+/-30%)
    bu_is, bu_oos = out["models"]["Base_V231"]["u5"]["IS"]["mult"], out["models"]["Base_V231"]["u5"]["OOS"]["mult"]
    for p_nm, col, grid in [
        ("H1_ExtYz", "bs_ext_yz_sh", [0.00035, 0.00040, 0.00045, 0.00050, 0.00055, 0.00060, 0.00065]),
        ("H2_OthYz", "bs_oth_yz_sh", [0.00025, 0.00030, 0.00035, 0.00040, 0.00045]),
    ]:
        rows = []
        e20_u = e20.assign(exit_date=e20["u5_ex"])
        for thr in grid:
            wu = run_slot_wins(e20_u, e20_u[col] < thr, e20_u["sc_base"], "u5_ret", c3, cal, strict_gt=True)
            rows.append({"thr": thr, "is": wu["IS"]["mult"], "oos": wu["OOS"]["mult"], "y26": wu["Y26"]["mult"], "b_is": wu["IS"]["mult"] > bu_is, "b_oos": wu["OOS"]["mult"] > bu_oos})
        out["pert"][p_nm] = rows
        print(f"  Pert {p_nm:10s}: IS beat {sum(x['b_is'] for x in rows)}/{len(rows)}, OOS beat {sum(x['b_oos'] for x in rows)}/{len(rows)} | grid={[(x['thr'], x['is'], x['oos']) for x in rows]}")
    return out


def run_1to2(pools: dict[str, pd.DataFrame], c3: dict[str, float], cal: list[str]) -> dict[str, Any]:
    print("\n================ [OOS 1to2] ================", flush=True)
    d12 = pools["1to2"].copy()
    d12["net_ret"] = d12["net_ret_030"].astype(float)
    _, sb = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float), wf_only=False)
    wb = eval_wins(sb, "net_ret_030", c3, cal)
    print(_fmt("Base_V20_Exact", wb))
    out = {"models": {"Base_V20_Exact": wb}, "pert": {}}
    cfgs = [
        ("H1_Sw2Sp20_OthZt15", -20.0 * (d12["sw2_sp"] > 0).astype(float) - 15.0 * (d12["bs_oth_zt_sh"] >= 0.018).astype(float), None),
        ("H2_Sw2Sp25_DistMa5_15", -25.0 * (d12["sw2_sp"] > 0).astype(float) - 15.0 * (d12["t1_dist_ma5"].fillna(0) >= 0.08).astype(float), None),
        ("H3_Top50PM20_Sw2Sp20", 20.0 * (d12["t1_top50_pm_cnt"].fillna(0) >= 1).astype(float) - 20.0 * (d12["sw2_sp"] > 0).astype(float), None),
        ("H4_Sw2Sp_Mask", np.zeros(len(d12)), (d12["sw2_sp"] <= 0).to_numpy(bool)),
    ]
    for nm, dv, mk in cfgs:
        _, sm = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + np.asarray(dv, float), mask=mk, wf_only=False)
        wm = eval_wins(sm, "net_ret_030", c3, cal)
        out["models"][nm] = wm
        print(_fmt(nm, wm))

    # Perturbation on H1 & H2
    bi, bo = wb["IS"]["mult"], wb["OOS"]["mult"]
    p_rows = []
    for p_sw in [15.0, 20.0, 25.0, 30.0]:
        for p_zt in [10.0, 15.0, 20.0]:
            dv = -p_sw * (d12["sw2_sp"] > 0).astype(float) - p_zt * (d12["bs_oth_zt_sh"] >= 0.018).astype(float)
            _, sm = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + dv.to_numpy(float), wf_only=False)
            wm = eval_wins(sm, "net_ret_030", c3, cal)
            p_rows.append({"p_sw": p_sw, "p_zt": p_zt, "is": wm["IS"]["mult"], "oos": wm["OOS"]["mult"], "b_is": wm["IS"]["mult"] > bi, "b_oos": wm["OOS"]["mult"] > bo})
    out["pert"]["H1"] = p_rows
    print(f"  Pert H1 (12 pts): IS beat {sum(x['b_is'] for x in p_rows)}/12, OOS beat {sum(x['b_oos'] for x in p_rows)}/12")
    return out


def run_2to3(pools: dict[str, pd.DataFrame], ra: dict[str, Any], c3: dict[str, float], cal: list[str]) -> dict[str, Any]:
    print("\n================ [OOS 2to3] ================", flush=True)
    e23 = pools["2to3"][pools["2to3"]["elig_v231"]].copy()
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}
    e23["u5_ret"], e23["u5_ex"] = attach_u5_full_returns(e23, "2to3", ra, r_23_combo)
    tie23 = ["open_pct", "plate_sz", "c6"]
    e23_u = e23.assign(exit_date=e23["u5_ex"])

    out = {"models": {}, "pert": {}}
    cfgs = [
        ("Base_M2>=90", np.ones(len(e23), dtype=bool), e23["sc_m2"]),
        ("H1_Sort_Q4p4_Q1m4", np.ones(len(e23), dtype=bool), e23["sc_m2"] + 4.0 * e23["any_q4"] - 4.0 * e23["any_q1"]),
        ("H2_Sort_IrPen4_BigUpPen4", np.ones(len(e23), dtype=bool), e23["sc_m2"] - 4.0 * (e23["bs_ir_z"] >= 0.8).astype(float) - 4.0 * (e23["bs_big_up2d"] >= 6).astype(float)),
        ("H3_Sort_Reopen1_SealPen4", np.ones(len(e23), dtype=bool), e23["sc_m2"] + 4.0 * (e23["t1_reopen_cnt"].fillna(1) >= 1).astype(float) - 4.0 * (e23["t1_seal_ratio"].fillna(0) >= 0.035).astype(float)),
        ("H4_Drop_BigUp2d6", e23["bs_big_up2d"] < 6, e23["sc_m2"]),
    ]
    for nm, gm, rks in cfgs:
        wv = run_slot_wins(e23, gm, rks, "net_ret_030", c3, cal, strict_gt=False, tie_cols=tie23, use_hhmm=True)
        wu = run_slot_wins(e23_u, gm, rks, "u5_ret", c3, cal, strict_gt=False, tie_cols=tie23, use_hhmm=True)
        out["models"][nm] = {"v231": wv, "u5": wu}
        print(_fmt(nm + " (V231)", wv))
        print(_fmt(nm + " (U5)", wu))
    return out


def run_other5(pools: dict[str, pd.DataFrame], ra: dict[str, Any], c3: dict[str, float], cal: list[str]) -> dict[str, Any]:
    print("\n================ [OOS OTHER 5: 3to4 / high / pry / 4to5 / fangong] ================", flush=True)
    out = {}
    # 3to4 exact ra elig
    e34_ra = ra["elig_pools"]["3to4"].copy()
    e34_ra["c6"] = e34_ra["code"].astype(str).str.zfill(6)
    e34_ra["buy_date"] = e34_ra["buy_date"].astype(str).str[:10]
    cols_ml = [c for c in pools["3to4"].columns if c.startswith(("ml_", "dual_", "sw2_", "bs_", "any_", "all_", "max_", "mkt_", "t1_", "cx_"))]
    e34 = e34_ra.merge(pools["3to4"][["buy_date", "c6"] + cols_ml].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    e34["u5_ret"], e34["u5_ex"] = attach_u5_full_returns(e34, "3to4", ra, r_34_full)
    e34["_prio"] = e34["score_v231"].astype(float) * 10.0 + pd.to_numeric(e34["prio_tie"], errors="coerce").fillna(0.0) * 0.1
    e34_u = e34.assign(exit_date=e34["u5_ex"])
    out["3to4"] = {
        "Base": run_slot_wins(e34_u, np.ones(len(e34_u), dtype=bool), "_prio", "u5_ret", c3, cal, strict_gt=False, use_hhmm=True),
        "Drop_AnyQ4": run_slot_wins(e34_u, e34_u["any_q4"] == 0, "_prio", "u5_ret", c3, cal, strict_gt=False, use_hhmm=True),
        "Drop_Q4_Or_Brk": run_slot_wins(e34_u, (e34_u["any_q4"] == 0) & (e34_u["bs_nb_brk"] == 0), "_prio", "u5_ret", c3, cal, strict_gt=False, use_hhmm=True),
    }
    for k, v in out["3to4"].items():
        print(_fmt(f"3to4_{k} (U5)", v))

    # high
    ehi = pools["high"][pools["high"]["elig_v231"]].copy()
    out["high"] = {
        "Base": run_slot_wins(ehi, np.ones(len(ehi), dtype=bool), "sc_v231", "net_ret_030", c3, cal, strict_gt=False, use_hhmm=True),
        "Drop_Q4": run_slot_wins(ehi, ehi["any_q4"] == 0, "sc_v231", "net_ret_030", c3, cal, strict_gt=False, use_hhmm=True),
    }
    for k, v in out["high"].items():
        print(_fmt(f"high_{k}", v))

    # pry
    epr = pools["pry"][pools["pry"]["elig_v231"]].copy()
    tie_p = ["bias10", "c6"] if "bias10" in epr.columns else ["c6"]
    out["pry"] = {
        "Base": run_slot_wins(epr, np.ones(len(epr), dtype=bool), "sc_m1", "net_ret_030", c3, cal, strict_gt=True, tie_cols=tie_p),
        "MktExtYz>=2": run_slot_wins(epr, epr["mkt_ext_yizi_cnt"] >= 2, "sc_m1", "net_ret_030", c3, cal, strict_gt=True, tie_cols=tie_p),
    }
    for k, v in out["pry"].items():
        print(_fmt(f"pry_{k}", v))

    # 4to5
    e45 = pools["4to5_elig"].copy()
    out["4to5"] = {
        "Base": run_slot_wins(e45, np.ones(len(e45), dtype=bool), "score", "net_ret_030", c3, cal, strict_gt=False, use_hhmm=True),
        "NoAnyQ3": run_slot_wins(e45, e45["any_q3"] == 0, "score", "net_ret_030", c3, cal, strict_gt=False, use_hhmm=True),
    }
    for k, v in out["4to5"].items():
        print(_fmt(f"4to5_{k}", v))

    # fangong
    fg = pools["fangong"].copy()
    out["fangong"] = {}
    for cn, cmk in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub = fg[cmk].copy()
        for nm, rk in [
            ("Base", sub["sc_v231"]),
            ("FundQoQ2_OthPen2", sub["sc_v231"] + 2.0 * (sub["t1_fund_cnt_qoq"].fillna(0) >= 2).astype(float) - 2.0 * (sub["bs_oth_top1_r1"] >= 0.08).astype(float)),
            ("DualT4_k05", sub["sc_v231"] + 0.05 * (sub["dual_t4"] - 50.0)),
        ]:
            sub["_rk"] = rk
            top3 = sub.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w = top3.groupby("t0_date").agg(ret=("ret_h5", "mean"), bd=("buy_date", "first"))
            w_is, w_oos = w[w["bd"] <= "2024-12-31"]["ret"], w[w["bd"] >= "2025-01-01"]["ret"]
            print(f"  fg_{cn}_{nm:16s} | IS({len(w_is):2d}): {np.prod(1+w_is):.3f}x | OOS({len(w_oos):2d}): {np.prod(1+w_oos):.3f}x")
            out["fangong"][f"{cn}_{nm}"] = {"IS": round(float(np.prod(1 + w_is)), 4), "OOS": round(float(np.prod(1 + w_oos)), 4)}
    return out


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))
    cal_300, c3_map = load_csi300_map()

    res = {
        "20cm": run_20cm(pools, ra, c3_map, cal_300),
        "1to2": run_1to2(pools, c3_map, cal_300),
        "2to3": run_2to3(pools, ra, c3_map, cal_300),
        "other5": run_other5(pools, ra, c3_map, cal_300),
    }
    (CACHE_DIR / "step3_blind_oos_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
