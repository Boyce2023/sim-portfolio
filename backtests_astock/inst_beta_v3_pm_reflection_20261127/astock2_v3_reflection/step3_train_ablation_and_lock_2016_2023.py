#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_train_ablation_and_lock_2016_2023.py
Subprocess-isolated + 4-chunk low-RSS (<1.2 GB) ablation & locking strictly on 2016-01-04 .. 2023-12-29.
ZERO access to 2024-2026!
"""
from __future__ import annotations
import os, sys, gc, json, time, argparse, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

REF_DIR = os.path.dirname(os.path.abspath(__file__))
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

from v3_reflection_engine import (
    A2_V2_DIR, P3_DIR, OUT_DIR, REF_CACHE, STRAT_IDS_REF,
    ReflectionMarketArrays, build_reflection_gates, get_wide_rail_exit_cfgs,
    prep_pm_w03_cache, score_variant_chunk_to_npz, merge_variant_chunks,
    get_grid_meta, check_mem,
)
from exit_engine_v3 import simulate_pure_strategy_v3, simulate_priority_relay_v3

SCORE_CACHE = f"{REF_CACHE}/scores_train23"
PM_W03_DIR = f"{REF_CACHE}/pm_w03_train23"
CUT = "2023-12-31"


def load_p3_base_npz(T_e: int) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {}
    for sid in STRAT_IDS_REF:
        z = np.load(f"{P3_DIR}/_cache/scores_v3/{sid}_top30.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        out[sid] = [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_e)]
    return out


def load_npz(tag: str, T_e: int) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {}
    for sid in STRAT_IDS_REF:
        z = np.load(f"{SCORE_CACHE}/{tag}__{sid}.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        out[sid] = [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_e)]
    return out


def calc_metrics_2016_2023(sim_res: dict, mkt: ReflectionMarketArrays, csi500_c: np.ndarray, start: str, end: str, n_slots: int) -> dict:
    dates = mkt.dates
    idx = np.flatnonzero((dates >= start) & (dates <= end))
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0:i1 + 1] / max(base_nav, 1e-12)
    tot = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0)
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1:i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    mdd = float(np.min(np.concatenate(([1.0], sub_nav)) / pk - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0

    tr = sim_res["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if (tr is not None and not tr.empty) else pd.DataFrame()
    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        win_p = float((r_arr > 0).mean() * 100.0)
        pay = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        rs = np.sort(r_arr)
        ex2 = float(np.prod(1.0 + rs[:-2] / float(n_slots)) - 1.0) if len(rs) > 2 else 0.0
        avg_hold = float(tr_e["hold_days"].mean())
    else:
        win_p, pay, ex2, avg_hold = 0.0, np.nan, 0.0, 0.0

    c300 = mkt.bm["csi300_close"]
    b300 = float(c300[i1] / max(c300[i0 - 1], 1e-9) - 1.0)
    b500 = float(csi500_c[i1] / max(csi500_c[i0 - 1], 1e-9) - 1.0)
    return {
        "tot_ret_pct": round(tot * 100.0, 2),
        "ex_csi300_pct": round((tot - b300) * 100.0, 2),
        "ex_csi500_pct": round((tot - b500) * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "n_trades": int(len(tr_e)),
        "win_pct": round(win_p, 1),
        "payoff": round(pay, 2) if np.isfinite(pay) else None,
        "avg_hold_d": round(avg_hold, 1),
        "ex_top2_pct": round(ex2 * 100.0, 2),
    }


def eval_pm_capture(df_win: pd.DataFrame, cands_dict: dict, gates_dict: dict, floors: dict) -> float:
    T_e = len(next(iter(gates_dict.values())))
    open_top10 = []
    for t in range(T_e):
        s = set()
        for sid in STRAT_IDS_REF:
            if not gates_dict[sid][t]:
                continue
            cols, scs = cands_dict[sid][t]
            fl = floors[sid]
            vc = [int(c) for c, sc in zip(cols, scs) if sc >= fl][:10]
            s.update(vc)
        open_top10.append(s)
    cap = sum(1 for w in df_win.itertuples(index=False) if any(int(w.j) in open_top10[t] for t in range(int(w.t0_q), int(w.t1_q) + 1)))
    return round(cap / len(df_win) * 100.0, 2)


def run_eval() -> None:
    t0 = time.time()
    meta = get_grid_meta()
    mkt = ReflectionMarketArrays(meta, cutoff_date=CUT)
    dates = mkt.dates
    T_e = mkt.T_e
    assert dates[-1] <= "2023-12-31"

    a2_vp = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet", columns=["date", "csi500_close"])
    a2_vp = a2_vp[a2_vp["date"] <= CUT]
    csi500_c = pd.DataFrame({"date": dates}).merge(a2_vp, on="date", how="left")["csi500_close"].ffill().to_numpy(np.float64)
    df_win = pd.read_parquet(f"{OUT_DIR}/pm_true_winners_2016_2023.parquet")

    cands_base = load_p3_base_npz(T_e)
    cands_r1 = load_npz("r1", T_e)
    cands_r12 = load_npz("r12", T_e)
    uni_day = np.load(f"{PM_W03_DIR}/train23__unipolar_day.npy")[:T_e]

    gates_old = build_reflection_gates(dates, mkt.gates_df, uni_day, use_r3_gates=False)
    gates_r3 = build_reflection_gates(dates, mkt.gates_df, uni_day, use_r3_gates=True)
    ex_old = get_wide_rail_exit_cfgs(use_r4_wide_rail=False)
    ex_r4 = get_wide_rail_exit_cfgs(use_r4_wide_rail=True)

    floors_base = {"S1_GrowthMainline": 72.0, "S2_CycleEnergyAero": 70.0, "S3_PolicyEvent": 70.0, "S4_FreshFaceRotation": 72.0}
    floors_ref = {"S1_GrowthMainline": 72.0, "S2_CycleEnergyAero": 72.0, "S3_PolicyEvent": 70.0, "S4_FreshFaceRotation": 72.0}

    prio_old = ["S2_CycleEnergyAero", "S1_GrowthMainline", "S3_PolicyEvent", "S4_FreshFaceRotation"]
    prio_new = ["S1_GrowthMainline", "S3_PolicyEvent", "S4_FreshFaceRotation", "S2_CycleEnergyAero"]
    prio_s13 = ["S1_GrowthMainline", "S3_PolicyEvent"]

    def _run_case(lbl: str, cands_u: dict, gates_u: dict, ex_u: dict, prio_u: list[str], fl_u: dict, arch: str = "RELAY", cbps: int = 30):
        bc, sc = (0.00125, 0.00175) if cbps == 30 else (0.00225, 0.00275)
        specs = {
            sid: {
                "cands": cands_u[sid], "gate": gates_u[sid], "min_score": fl_u[sid],
                "gap_lo": -0.03, "gap_hi": 0.04 if sid == "S3_PolicyEvent" else 0.045, "exit_cfg": ex_u[sid],
            }
            for sid in STRAT_IDS_REF
        }
        if arch == "RELAY":
            sim = simulate_priority_relay_v3(mkt, prio_u, specs, n_slots=3, buy_cost=bc, sell_cost=sc, relay_name=lbl)
        elif arch == "CORE2_SAT1":
            sim_c2 = simulate_pure_strategy_v3(
                mkt, specs["S1_GrowthMainline"]["cands"], specs["S1_GrowthMainline"]["gate"], specs["S1_GrowthMainline"]["exit_cfg"],
                n_slots=2, min_score_entry=fl_u["S1_GrowthMainline"], gap_lo=-0.03, gap_hi=0.045, buy_cost=bc, sell_cost=sc, strat_name="Core2_S1",
            )
            sat_o = ["S3_PolicyEvent", "S4_FreshFaceRotation", "S2_CycleEnergyAero"]
            sim_st1 = simulate_priority_relay_v3(mkt, sat_o, specs, n_slots=1, buy_cost=bc, sell_cost=sc, relay_name="Sat1")
            r1_d = np.zeros_like(sim_c2["nav"]); r1_d[1:] = sim_c2["nav"][1:] / sim_c2["nav"][:-1] - 1.0
            r2_d = np.zeros_like(sim_st1["nav"]); r2_d[1:] = sim_st1["nav"][1:] / sim_st1["nav"][:-1] - 1.0
            r_cs = (2.0 / 3.0) * r1_d + (1.0 / 3.0) * r2_d
            tr_cs = pd.concat([sim_c2["trades"], sim_st1["trades"]], ignore_index=True)
            sim = {"nav": np.cumprod(1.0 + r_cs), "active_days": sim_c2["active_days"] + sim_st1["active_days"], "trades": tr_cs}
        else:
            sp = specs[arch]
            sim = simulate_pure_strategy_v3(
                mkt, sp["cands"], sp["gate"], sp["exit_cfg"], n_slots=3,
                min_score_entry=fl_u[arch], gap_lo=sp["gap_lo"], gap_hi=sp["gap_hi"],
                buy_cost=bc, sell_cost=sc, strat_name=arch,
            )

        m_all = calc_metrics_2016_2023(sim, mkt, csi500_c, "2016-01-04", "2023-12-29", 3)
        m_16_20 = calc_metrics_2016_2023(sim, mkt, csi500_c, "2016-01-04", "2020-12-31", 3)
        m_21_23 = calc_metrics_2016_2023(sim, mkt, csi500_c, "2021-01-04", "2023-12-29", 3)
        cap_pct = eval_pm_capture(df_win, cands_u, gates_u, fl_u)
        return {
            "case": lbl, "arch": arch, "cost_bps": cbps, "pm_win_cap_pct": cap_pct,
            "ret_16_23": m_all["tot_ret_pct"], "ex300_16_23": m_all["ex_csi300_pct"], "ex500_16_23": m_all["ex_csi500_pct"],
            "mdd_16_23": m_all["mdd_pct"], "sharpe_16_23": m_all["sharpe"], "calmar_16_23": m_all["calmar"],
            "win_16_23": m_all["win_pct"], "pay_16_23": m_all["payoff"], "hold_16_23": m_all["avg_hold_d"],
            "n_16_23": m_all["n_trades"], "ex2_16_23": m_all["ex_top2_pct"],
            "ret_16_20": m_16_20["tot_ret_pct"], "ret_21_23": m_21_23["tot_ret_pct"],
            "win_21_23": m_21_23["win_pct"], "sh_21_23": m_21_23["sharpe"],
        }

    rows = []
    ab_cases = [
        ("0_Base_P3_Relay", cands_base, gates_old, ex_old, prio_old, floors_base, "RELAY"),
        ("1_Plus_R5_PriorityRelay", cands_base, gates_old, ex_old, prio_new, floors_base, "RELAY"),
        ("2_Plus_R4_WideRail", cands_base, gates_old, ex_r4, prio_new, floors_base, "RELAY"),
        ("3_Plus_R3_RealBetaGates", cands_base, gates_r3, ex_r4, prio_new, floors_base, "RELAY"),
        ("4_Plus_R1_PM_FreshFace", cands_r1, gates_r3, ex_r4, prio_new, floors_ref, "RELAY"),
        ("5_Full_V3_Ref_Relay_4S", cands_r12, gates_r3, ex_r4, prio_new, floors_ref, "RELAY"),
        ("5b_Full_V3_Ref_Core2Sat1", cands_r12, gates_r3, ex_r4, prio_new, floors_ref, "CORE2_SAT1"),
        ("5c_Full_V3_Ref_Relay_S1S3", cands_r12, gates_r3, ex_r4, prio_s13, floors_ref, "RELAY"),
    ]
    for lbl, cu, gu, eu, pu, fu, ar in ab_cases:
        rows.append(_run_case(lbl, cu, gu, eu, pu, fu, ar, 30))

    for sid in STRAT_IDS_REF:
        rows.append(_run_case(f"Base_{sid}", cands_base, gates_old, ex_old, prio_old, floors_base, sid, 30))
        rows.append(_run_case(f"V3Ref_{sid}", cands_r12, gates_r3, ex_r4, prio_new, floors_ref, sid, 30))

    for fl_val in (68.0, 70.0, 72.0, 74.0):
        fl_t = {k: fl_val for k in STRAT_IDS_REF}
        rows.append(_run_case(f"Plateau_Relay4S_fl{int(fl_val)}", cands_r12, gates_r3, ex_r4, prio_new, fl_t, "RELAY", 30))
        rows.append(_run_case(f"Plateau_Core2Sat1_fl{int(fl_val)}", cands_r12, gates_r3, ex_r4, prio_new, fl_t, "CORE2_SAT1", 30))
    rows.append(_run_case("Stress50_V3Ref_Relay4S", cands_r12, gates_r3, ex_r4, prio_new, floors_ref, "RELAY", 50))
    rows.append(_run_case("Stress50_V3Ref_Core2Sat1", cands_r12, gates_r3, ex_r4, prio_new, floors_ref, "CORE2_SAT1", 50))

    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(f"{REF_CACHE}/train_2016_2023_ablation.csv", index=False, encoding="utf-8-sig")

    print("\n=== TRAINING PERIOD (2016-2023) ABLATION RESULTS ===")
    cols_p = ["case", "pm_win_cap_pct", "ret_16_23", "ex300_16_23", "mdd_16_23", "sharpe_16_23", "calmar_16_23", "win_16_23", "hold_16_23", "n_16_23", "ex2_16_23", "ret_16_20", "ret_21_23"]
    print(df_ab[cols_p].to_string(index=False))

    check_mem("step3_eval", limit_mb=1750.0)
    print(f"[STEP3 DONE] elapsed={time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--score-variant", type=str, default=None)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    if args.prep:
        prep_pm_w03_cache("train23", CUT, PM_W03_DIR)
        return
    if args.score_variant == "r1":
        score_variant_chunk_to_npz("r1", CUT, {"use_r1_pm_fresh": True, "use_r2_w03_lmr": False, "use_cninfo_gates": False}, SCORE_CACHE, PM_W03_DIR, "train23", args.chunk, 4)
        return
    if args.score_variant == "r12":
        score_variant_chunk_to_npz("r12", CUT, {"use_r1_pm_fresh": True, "use_r2_w03_lmr": True, "use_cninfo_gates": False}, SCORE_CACHE, PM_W03_DIR, "train23", args.chunk, 4)
        return
    if args.eval:
        run_eval()
        return

    subprocess.run([sys.executable, os.path.abspath(__file__), "--prep"], check=True)
    for v in ("r1", "r12"):
        for ck in range(4):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--score-variant", v, "--chunk", str(ck)], check=True)
        merge_variant_chunks(v, SCORE_CACHE, 4)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--eval"], check=True)


if __name__ == "__main__":
    main()
