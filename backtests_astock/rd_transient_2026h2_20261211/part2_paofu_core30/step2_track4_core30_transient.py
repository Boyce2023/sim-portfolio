#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_track4_core30_transient.py — Full-market 09:25 + 5m dips & strength scan for Track 4 (Core30)."""
from __future__ import annotations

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

CORE30_NODES = tn.ALL_NODE_RULES
CORE30_EXITS = (
    "X1_T1Open", "X2_T1_1030", "X3_T1Close", "X4_T2Close", "X5_T3Close",
    "X7_MA5_TrendHold", "X9_Asym_T1Cut_T3", "X11_Asym_T1Cut_MA5",
)


def build_core30_pools(df: pd.DataFrame) -> dict[str, pd.Series]:
    q = df["in_q_core30"]
    amt30 = df["t1_amt_yi"].fillna(0.0) >= 30.0
    is10 = df["mkt"].isin(["SH10", "SZ10"])
    is20 = df["mkt"] == "20cm"
    d1 = (df["t1_ret"].fillna(-9.0) >= 0.05) | df["t1_is_zt"].fillna(False)
    mom = (df["t1_ret_10d"].fillna(-9.0) >= 0.10) | (df["t1_ret_20d"].fillna(-9.0) >= 0.15)
    abv20 = df["t1_adj_close"] > df["t1_ma20_adj"]
    pb = mom & abv20 & (df["t1_ret"].fillna(9.0) <= 0.0)
    wash2 = pb & (df["t2_ret"].fillna(9.0) <= 0.0)
    bull = (df["t1_adj_close"] > df["t1_ma10_adj"]) & (df["t1_ma5_adj"] > df["t1_ma20_adj"])
    lt35 = df["t1_adv_pct"].fillna(50.0) < 35.0
    ge35 = df["t1_adv_pct"].fillna(50.0) >= 35.0
    return {
        "Q_D0_AllQueue": q,
        "Q_D0_Amt30": q & amt30,
        "Q_D1_FirstDip": q & amt30 & d1,
        "Q_D2_Pullback": q & pb,
        "Q_D2b_Amt30": q & amt30 & pb,
        "Q_D2w_TwoDayWash": q & amt30 & wash2,
        "Q_D3_BullTrend": q & amt30 & bull,
        "Q_D4a_Lt35": q & lt35,
        "Q_D4c_Ge35": q & ge35,
        "Q_D4d_Amt30_Lt35": q & amt30 & lt35,
        "Q_D4e_Amt30_Ge35": q & amt30 & ge35,
        "Q_D5a_10cm": q & is10,
        "Q_D5a_10cm_Amt30": q & is10 & amt30,
        "Q_D5b_20cm": q & is20,
        "Q_D5b_20cm_Amt30": q & is20 & amt30,
        "F_C30_All": amt30,
        "F_C30_10cm": amt30 & is10,
        "F_C30_20cm": amt30 & is20,
        "F_C30_FirstDip": amt30 & d1,
        "F_C30_TwoDayWash": amt30 & wash2,
        "F_C30_Pullback": amt30 & pb,
        "F_C30_BullTrend": amt30 & bull,
        "F_C30_Bull_10cm": amt30 & bull & is10,
        "F_C30_Bull_20cm": amt30 & bull & is20,
        "F_C30_Lt35": amt30 & lt35,
        "F_C30_Ge35": amt30 & ge35,
        "F_C30_Bull_Lt35": amt30 & bull & lt35,
        "F_C30_Bull_Ge35": amt30 & bull & ge35,
        "F_C30_FirstDip_Lt35": amt30 & d1 & lt35,
        "F_C30_Wash2_Lt35": amt30 & wash2 & lt35,
    }


def scan_daily_0925(cand: pd.DataFrame, pools: dict[str, pd.Series], stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray], cal_slices: dict[str, Any]) -> pd.DataFrame:
    any_mask = pd.Series(False, index=cand.index)
    for m in pools.values():
        any_mask |= m
    sub = cand.loc[any_mask].copy()
    p_cols = list(pools.keys())
    for pc in p_cols:
        sub[pc] = pools[pc].loc[sub.index].to_numpy(bool)

    fill_rows = []
    miss_dts: dict[str, list[str]] = {k: [] for k in p_cols}
    for r in sub.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        zt_cut = tn.calc_zt_px(float(r.pre_close), mkt) - 0.005
        op_px = float(r.open)
        flags = {pc: bool(getattr(r, pc)) for pc in p_cols}
        if op_px <= 0.0 or op_px >= zt_cut:
            for pc, fl in flags.items():
                if fl:
                    miss_dts[pc].append(bd)
            continue
        ex_m = te.sim_all_exits(stk[c6], c6, bd, op_px, bars_5m, CORE30_EXITS)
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
    fdf.to_pickle(tc.OUT_DIR / "track4_daily_fills.pkl")
    fdf_h2 = fdf[fdf["buy_date"] >= "2026-07-01"] if not fdf.empty else fdf
    res_rows = []
    scan_wins = ["W_07", "W_09", "W_10", "W_11", "L2M", "L1M"]
    for xr in CORE30_EXITS:
        sl_x = fdf_h2[fdf_h2["exit_rule"] == xr] if not fdf_h2.empty else fdf_h2
        for pc in p_cols:
            cov_h2 = float(sub.loc[sub[pc] & (sub["date"] >= "2026-07-01"), "has_5m"].mean() * 100.0) if (sub[pc] & (sub["date"] >= "2026-07-01")).any() else 0.0
            sl = sl_x[sl_x[pc]] if not sl_x.empty else sl_x
            by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
            for w in scan_wins:
                csp, hsx, lo, hi = cal_slices[w]
                met = te.eval_window(sl, by_dt, miss_dts[pc], csp, hsx, stk, lo, hi, compute_strips=False)
                if met["s1_n"] >= 6 and met["s1_80x"] >= 1.25:
                    tk = te.sim_fast_kslot(by_dt, csp, hsx, stk, 1)["taken"]
                    met["s1_st1"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 1)
                    met["s1_st3"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 3) if met["s1_n"] > 3 else 1.0
                res_rows.append({"mode": "Daily0925_FullMkt", "pool": pc, "node": "B0_0925_OpenDirect", "exit": xr, "win": w, "cov5m_h2%": round(cov_h2, 1), **met})
    return pd.DataFrame(res_rows)


def scan_5m_intraday(cand: pd.DataFrame, pools: dict[str, pd.Series], stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray], is_curve: np.ndarray, cal_slices: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    any_mask = pd.Series(False, index=cand.index)
    for m in pools.values():
        any_mask |= m
    sub = cand.loc[any_mask & cand["has_5m"]].copy()
    p_cols = list(pools.keys())
    for pc in p_cols:
        sub[pc] = pools[pc].loc[sub.index].to_numpy(bool)

    fill_rows, miss_rows = [], []
    for r in sub.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars_5m.get((c6, bd))
        if arr is None or c6 not in stk:
            continue
        t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
        hits = tn.eval_all_nodes_causal(
            arr, float(r.pre_close), float(r.open), mkt, t1_avm, is_curve,
            float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.t1_ma10_adj), float(r.today_adj_mult_pit),
        )
        flags = {pc: bool(getattr(r, pc)) for pc in p_cols}
        sc_v = float(r.t1_amt_yi)
        for nr in CORE30_NODES:
            info = hits.get(nr)
            if not info:
                continue
            if info["status"] == "MISS_ZT":
                miss_rows.append({"buy_date": bd, "node_rule": nr, **flags})
                continue
            ex_m = te.sim_all_exits(stk[c6], c6, bd, float(info["buy_px"]), bars_5m, CORE30_EXITS)
            if not ex_m:
                continue
            for xr, ex in ex_m.items():
                fill_rows.append({
                    "c6": c6, "name": str(r.name), "mkt": mkt, "buy_date": bd,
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
    cov_map = {pc: round(float(cand.loc[pools[pc] & (cand["date"] >= "2026-07-01"), "has_5m"].mean() * 100.0), 1) if (pools[pc] & (cand["date"] >= "2026-07-01")).any() else 0.0 for pc in p_cols}

    res_rows = []
    scan_wins = ["W_07", "W_09", "W_10", "W_11", "L2M", "L1M"]
    by_nx = {(nr, xr): g for (nr, xr), g in fdf_h2.groupby(["node_rule", "exit_rule"], sort=False)} if not fdf_h2.empty else {}
    miss_by_n = {nr: g for nr, g in mdf_h2.groupby("node_rule", sort=False)} if not mdf_h2.empty else {}
    for nr in CORE30_NODES:
        mn = miss_by_n.get(nr)
        for xr in CORE30_EXITS:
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
    pools = build_core30_pools(cand)

    cal_slices = {}
    for wn, lo, hi in te.TRANSIENT_WINDOWS:
        csp = [d for d in cal_win if lo <= d <= hi]
        hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp])) if csp else 1.0
        cal_slices[wn] = (csp, hsx, lo, hi)

    print("[Track 4A] Scanning Full-Market 09:25 across 30 Core30 pools x 8 exits...", flush=True)
    df_d = scan_daily_0925(cand, pools, stk, bars_5m, cal_slices)
    df_d.to_csv(tc.OUT_DIR / "track4_daily0925_matrix.csv", index=False)

    print("[Track 4B] Scanning 5m Intraday across 30 Core30 pools x 23 nodes x 8 exits...", flush=True)
    df_5m, fdf_5m = scan_5m_intraday(cand, pools, stk, bars_5m, is_curve, cal_slices)
    df_5m.to_csv(tc.OUT_DIR / "track4_5m_matrix.csv", index=False)
    fdf_5m.to_pickle(tc.OUT_DIR / "track4_5m_fills.pkl")

    comb = pd.concat([df_d, df_5m], ignore_index=True)
    for w in ["W_07", "W_09", "W_10", "W_11"]:
        sub = comb[(comb["win"] == w) & (comb["s1_n"] >= 6) & (comb["s1_80x"] >= 1.35)].sort_values("s1_80x", ascending=False)
        print(f"\n=== Track 4 [{w}] s1_n>=6 & s1_80x>=1.35 (count={len(sub)}) ===", flush=True)
        if not sub.empty:
            cols = ["mode", "pool", "node", "exit", "cov5m_h2%", "n", "s1_n", "wr%", "avg80%", "s1_80x", "s1_120x", "s1_st1", "s1_st3", "s1_mdd80%"]
            print(sub[cols].head(18).to_string(index=False), flush=True)
    print(f"[Track 4 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
