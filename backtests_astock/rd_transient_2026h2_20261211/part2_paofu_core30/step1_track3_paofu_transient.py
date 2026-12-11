#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_track3_paofu_transient.py — Full-market 09:25 + 5m intraday transient scan for Track 3 (Paofu 20cm)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _tr_common as tc  # noqa: E402
import _tr_nodes as tn  # noqa: E402
import _tr_eval as te  # noqa: E402

PAOFU_NODES = [
    "B0_0925_OpenDirect",
    "E1_OpenDip_ReclaimVWAP", "D_AM_DipMA5", "L1_DropFromOpen_3pct",
    "L4a_Touch_PIT_MA5", "L4b_Touch_PIT_MA10", "L8_DeepGreen_ReclaimVWAP",
    "E2_Push3_AboveVWAP", "E3_StrongOpen_HoldVWAP",
    "M1_BreakAMHigh", "M2_DipVWAP_Turn", "M3_VolSurge_Trend",
    "N_1040_Strong", "N_1345_Strong",
    "P1_PM_BreakAMHigh", "P2_PM_VWAP_Reclaim_1345", "P3_TailStrong_1430_1445",
]
PAOFU_EXITS = (
    "X1_T1Open", "X3_T1Close", "X4_T2Close", "X5_T3Close", "X6_T5Close",
    "X7_MA5_TrendHold", "X8_MA10_TrendHold",
    "X9_Asym_T1Cut_T3", "X10_Asym_T1Cut_T5", "X11_Asym_T1Cut_MA5", "X12_Asym_T1Cut_MA10",
)


def build_paofu_pools(df: pd.DataFrame) -> dict[str, pd.Series]:
    b = (df["mkt"] == "20cm") & (~df["t1_is_zt"].fillna(True)) & (df["t1_ret"].fillna(99.0) < 0.195)
    pf01 = b & (df["t1_margin_elig"].fillna(0) == 1) & (df["t1_fund_cnt_strict_pit"].fillna(0) >= 5) & (df["t1_amt_yi"].fillna(0) >= 5.0)
    pf02 = b & (df["t1_margin_elig"].fillna(0) == 1) & (df["t1_fund_cnt_strict_pit"].fillna(0) >= 5) & (df["t1_amt_yi"].fillna(0) >= 10.0)
    abv20 = df["t1_adj_close"] > df["t1_ma20_adj"]
    ar = df["t1_amt_ratio_20d"].fillna(-1.0)
    dm20 = df["t1_dist_ma20"].fillna(-99.0)
    bull = (df["t1_adj_close"] > df["t1_ma5_adj"]) & (df["t1_ma5_adj"] > df["t1_ma10_adj"]) & (df["t1_ma10_adj"] > df["t1_ma20_adj"])
    pm1 = df["t1_top50_pm_curr_yr_cnt"].fillna(0) >= 1
    sw20 = df["t1_sw2_rk_nb"].fillna(999) <= 26
    sw10 = df["t1_sw2_rk_nb"].fillna(999) <= 13
    pf03 = pf01 & abv20 & ar.between(1.0, 2.5)
    pf04 = pf01 & dm20.between(0.0, 0.08) & ar.between(1.0, 2.5)
    pf05 = pf01 & dm20.between(-0.03, 0.08) & ar.between(0.85, 2.0)
    pf07 = pf01 & abv20 & sw20
    pf10 = pf01 & bull
    pf11 = pf10 & (df["t1_amt_yi"] >= 10.0) & sw20
    return {
        "PF00_QueueAll": b & df["in_q_paofu"],
        "PF01_MarginFund5_Amt5": pf01,
        "PF02_Fund5_Amt10": pf02,
        "PF03_AboveMA20_MildVol": pf03,
        "PF04_NearMA20_0_8": pf04,
        "PF05_NearMA20_m3_8": pf05,
        "PF06_Top50PM": pf01 & abv20 & pm1,
        "PF07_MainlineTop20": pf07,
        "PF08_MainlineTop10": pf01 & abv20 & sw10,
        "PF09_Mainline_PM_Amt10": pf02 & abv20 & pm1 & sw20,
        "PF10_BullAlign_5E": pf10,
        "PF11_BullAlign_ML_10E": pf11,
        "PF12_BullML_PM": pf11 & pm1,
        "PF13_NearMA20_ML_PM": pf04 & sw20 & pm1,
        "PF14_OpenMild_ML": pf07 & df["open_ret"].between(-0.015, 0.03),
        "PF15_QueueU4b_Core": b & df["in_q_paofu"] & (df["t1_amt_yi"] >= 10.0) & (df["t1_float_mv_yi"] >= 80.0) & bull & ((df["t1_fund_cnt_strict_pit"] >= 5) | pm1) & sw20,
        "PF16_Pullback_Red": pf01 & abv20 & ((df["t1_ret_10d"] >= 0.10) | (df["t1_ret_20d"] >= 0.15)) & df["t1_ret"].between(-0.06, 0.01),
    }


def scan_daily_0925(df20: pd.DataFrame, pools: dict[str, pd.Series], stk: dict[str, Any], cal_slices: dict[str, tuple[list[str], float]]) -> pd.DataFrame:
    fill_rows = []
    miss_dts_by_pool: dict[str, list[str]] = {k: [] for k in pools}
    any_mask = pd.Series(False, index=df20.index)
    for m in pools.values():
        any_mask |= m
    sub = df20.loc[any_mask].copy()
    p_cols = list(pools.keys())
    for pc in p_cols:
        sub[pc] = pools[pc].loc[sub.index].to_numpy(bool)

    for r in sub.itertuples(index=False):
        c6, bd = str(r.c6), str(r.date)
        zt_cut = tn.calc_zt_px(float(r.pre_close), "20cm") - 0.005
        op_px = float(r.open)
        flags = {pc: bool(getattr(r, pc)) for pc in p_cols}
        if op_px <= 0.0 or op_px >= zt_cut:
            for pc, fl in flags.items():
                if fl:
                    miss_dts_by_pool[pc].append(bd)
            continue
        ex_m = te.sim_all_exits(stk[c6], c6, bd, op_px, None, PAOFU_EXITS)
        if not ex_m:
            continue
        sc_v = float(r.t1_amt_yi)
        for xr, ex in ex_m.items():
            fill_rows.append({
                "c6": c6, "name": str(r.name), "buy_date": bd, "exit_rule": xr,
                "buy_hhmm": 925, "buy_px": op_px, "exit_date": ex["exit_date"],
                "exit_hhmm": ex["exit_hhmm"], "net_ret_080": ex["net_ret_080"],
                "net_ret_120": ex["net_ret_120"], "score": sc_v, **flags,
            })
    fdf = pd.DataFrame(fill_rows)
    fdf.to_pickle(tc.OUT_DIR / "track3_daily_fills.pkl")
    fdf_h2 = fdf[fdf["buy_date"] >= "2026-07-01"] if not fdf.empty else fdf
    res_rows = []
    scan_wins = ["W_07", "W_09", "W_10", "W_11", "L2M", "L1M"]
    for xr in PAOFU_EXITS:
        sl_x = fdf_h2[fdf_h2["exit_rule"] == xr] if not fdf_h2.empty else fdf_h2
        for pc in p_cols:
            cov_h2 = float(sub.loc[sub[pc] & (sub["date"] >= "2026-07-01"), "has_5m"].mean() * 100.0) if (sub[pc] & (sub["date"] >= "2026-07-01")).any() else 0.0
            sl = sl_x[sl_x[pc]] if not sl_x.empty else sl_x
            by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
            for w in scan_wins:
                csp, hsx, lo, hi = cal_slices[w]
                met = te.eval_window(sl, by_dt, miss_dts_by_pool[pc], csp, hsx, stk, lo, hi, compute_strips=False)
                if met["s1_n"] >= 6 and met["s1_80x"] >= 1.25:
                    tk = te.sim_fast_kslot(by_dt, csp, hsx, stk, 1)["taken"]
                    met["s1_st1"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 1)
                    met["s1_st3"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 3) if met["s1_n"] > 3 else 1.0
                res_rows.append({"mode": "Daily0925_FullMkt", "pool": pc, "node": "B0_0925_OpenDirect", "exit": xr, "win": w, "cov5m_h2%": round(cov_h2, 1), **met})
    return pd.DataFrame(res_rows)


def scan_5m_intraday(df20: pd.DataFrame, pools: dict[str, pd.Series], stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray], is_curve: np.ndarray, cal_slices: dict[str, tuple[list[str], float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    any_mask = pd.Series(False, index=df20.index)
    for m in pools.values():
        any_mask |= m
    sub = df20.loc[any_mask & df20["has_5m"]].copy()
    p_cols = list(pools.keys())
    for pc in p_cols:
        sub[pc] = pools[pc].loc[sub.index].to_numpy(bool)

    fill_rows = []
    miss_rows = []
    for r in sub.itertuples(index=False):
        c6, bd = str(r.c6), str(r.date)
        arr = bars_5m.get((c6, bd))
        if arr is None or c6 not in stk:
            continue
        t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
        hits = tn.eval_all_nodes_causal(
            arr, float(r.pre_close), float(r.open), "20cm", t1_avm, is_curve,
            float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.t1_ma10_adj), float(r.today_adj_mult_pit),
        )
        flags = {pc: bool(getattr(r, pc)) for pc in p_cols}
        sc_v = float(r.t1_amt_yi)
        for nr in PAOFU_NODES:
            info = hits.get(nr)
            if not info:
                continue
            if info["status"] == "MISS_ZT":
                miss_rows.append({"buy_date": bd, "node_rule": nr, **flags})
                continue
            ex_m = te.sim_all_exits(stk[c6], c6, bd, float(info["buy_px"]), None, PAOFU_EXITS)
            if not ex_m:
                continue
            for xr, ex in ex_m.items():
                fill_rows.append({
                    "c6": c6, "name": str(r.name), "buy_date": bd,
                    "node_rule": nr, "exit_rule": xr,
                    "sig_hhmm": int(info["sig_hhmm"]), "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]),
                    "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "hold_days": ex["hold_days"],
                    "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"],
                    "score": sc_v, **flags,
                })

    fdf = pd.DataFrame(fill_rows)
    mdf = pd.DataFrame(miss_rows)
    fdf_h2 = fdf[fdf["buy_date"] >= "2026-07-01"] if not fdf.empty else fdf
    mdf_h2 = mdf[mdf["buy_date"] >= "2026-07-01"] if not mdf.empty else mdf
    cov_map = {pc: round(float(df20.loc[pools[pc] & (df20["date"] >= "2026-07-01"), "has_5m"].mean() * 100.0), 1) if (pools[pc] & (df20["date"] >= "2026-07-01")).any() else 0.0 for pc in p_cols}

    res_rows = []
    scan_wins = ["W_07", "W_09", "W_10", "W_11", "L2M", "L1M"]
    by_nx = {(nr, xr): g for (nr, xr), g in fdf_h2.groupby(["node_rule", "exit_rule"], sort=False)} if not fdf_h2.empty else {}
    miss_by_n = {nr: g for nr, g in mdf_h2.groupby("node_rule", sort=False)} if not mdf_h2.empty else {}
    for nr in PAOFU_NODES:
        mn = miss_by_n.get(nr)
        for xr in PAOFU_EXITS:
            sl_nx = by_nx.get((nr, xr))
            for pc in p_cols:
                sl = sl_nx[sl_nx[pc]] if (sl_nx is not None and not sl_nx.empty) else pd.DataFrame()
                miss_dts = mn.loc[mn[pc], "buy_date"].tolist() if (mn is not None and not mn.empty) else []
                by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
                for w in scan_wins:
                    csp, hsx, lo, hi = cal_slices[w]
                    met = te.eval_window(sl, by_dt, miss_dts, csp, hsx, stk, lo, hi, compute_strips=False)
                    if met["s1_n"] >= 6 and met["s1_80x"] >= 1.25:
                        tk = te.sim_fast_kslot(by_dt, csp, hsx, stk, 1)["taken"]
                        met["s1_st1"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 1)
                        met["s1_st3"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 3) if met["s1_n"] > 3 else 1.0
                    res_rows.append({"mode": "5m_Intraday", "pool": pc, "node": nr, "exit": xr, "win": w, "cov5m_h2%": cov_map[pc], **met})
    return pd.DataFrame(res_rows), fdf


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(tc.OUT_DIR / "base_cache.pkl", "rb"))
    cand: pd.DataFrame = pkg["cand"]
    stk, bars_5m, cal_win, hs300_map, is_curve = pkg["stk"], pkg["bars_5m"], pkg["cal_win"], pkg["hs300_map"], pkg["is_curve"]
    df20 = cand[cand["mkt"] == "20cm"].copy().reset_index(drop=True)
    pools = build_paofu_pools(df20)

    cal_slices = {}
    for wn, lo, hi in te.TRANSIENT_WINDOWS:
        csp = [d for d in cal_win if lo <= d <= hi]
        hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp])) if csp else 1.0
        cal_slices[wn] = (csp, hsx, lo, hi)

    print("[Track 3A] Scanning Full-Market 09:25 across 17 Paofu pools x 11 exits...", flush=True)
    df_d = scan_daily_0925(df20, pools, stk, cal_slices)
    df_d.to_csv(tc.OUT_DIR / "track3_daily0925_matrix.csv", index=False)

    print("[Track 3B] Scanning 5m Intraday across 17 Paofu pools x 17 nodes x 11 exits...", flush=True)
    df_5m, fdf_5m = scan_5m_intraday(df20, pools, stk, bars_5m, is_curve, cal_slices)
    df_5m.to_csv(tc.OUT_DIR / "track3_5m_matrix.csv", index=False)
    fdf_5m.to_pickle(tc.OUT_DIR / "track3_5m_fills.pkl")

    comb = pd.concat([df_d, df_5m], ignore_index=True)
    for w in ["W_07", "W_09", "W_10", "W_11"]:
        sub = comb[(comb["win"] == w) & (comb["s1_n"] >= 6) & (comb["s1_80x"] >= 1.30)].sort_values("s1_80x", ascending=False)
        print(f"\n=== Track 3 [{w}] s1_n>=6 & s1_80x>=1.30 (count={len(sub)}) ===", flush=True)
        if not sub.empty:
            cols = ["mode", "pool", "node", "exit", "cov5m_h2%", "n", "s1_n", "wr%", "avg80%", "s1_80x", "s1_120x", "s1_st1", "s1_st3", "s1_mdd80%"]
            print(sub[cols].head(15).to_string(index=False), flush=True)
    print(f"[Track 3 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
