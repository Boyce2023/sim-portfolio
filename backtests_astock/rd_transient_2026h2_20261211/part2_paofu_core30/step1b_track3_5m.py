#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_track3_5m.py — Fast 2026H2 5m intraday scan for Track 3 (Paofu 20cm)."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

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
from step1_track3_paofu_transient import PAOFU_EXITS, PAOFU_NODES, build_paofu_pools  # noqa: E402


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(tc.OUT_DIR / "base_cache.pkl", "rb"))
    cand: pd.DataFrame = pkg["cand"]
    stk, bars_5m, cal_win, hs300_map, is_curve = pkg["stk"], pkg["bars_5m"], pkg["cal_win"], pkg["hs300_map"], pkg["is_curve"]
    df20 = cand[(cand["mkt"] == "20cm") & (cand["date"] >= "2026-07-01")].copy().reset_index(drop=True)
    pools = build_paofu_pools(df20)
    p_cols = list(pools.keys())
    any_mask = pd.Series(False, index=df20.index)
    for m in pools.values():
        any_mask |= m
    sub = df20.loc[any_mask & df20["has_5m"]].copy()
    for pc in p_cols:
        sub[pc] = pools[pc].loc[sub.index].to_numpy(bool)
    print(f"[Track 3B] Scanning {len(sub):,} 2026H2 5m pairs...", flush=True)

    fill_rows, miss_rows = [], []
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
                    "c6": c6, "name": str(r.name), "buy_date": bd, "node_rule": nr, "exit_rule": xr,
                    "sig_hhmm": int(info["sig_hhmm"]), "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]),
                    "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "hold_days": ex["hold_days"],
                    "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "score": sc_v, **flags,
                })

    fdf = pd.DataFrame(fill_rows)
    mdf = pd.DataFrame(miss_rows)
    fdf.to_pickle(tc.OUT_DIR / "track3_5m_fills_h2.pkl")
    cov_map = {pc: round(float(df20.loc[pools[pc], "has_5m"].mean() * 100.0), 1) if pools[pc].any() else 0.0 for pc in p_cols}
    cal_slices = {wn: ([d for d in cal_win if lo <= d <= hi], float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_win if lo <= d <= hi])) if any(lo <= d <= hi for d in cal_win) else 1.0, lo, hi) for wn, lo, hi in te.TRANSIENT_WINDOWS[:6]}

    res_rows = []
    by_nx = {(nr, xr): g for (nr, xr), g in fdf.groupby(["node_rule", "exit_rule"], sort=False)} if not fdf.empty else {}
    miss_by_n = {nr: g for nr, g in mdf.groupby("node_rule", sort=False)} if not mdf.empty else {}
    for nr in PAOFU_NODES:
        mn = miss_by_n.get(nr)
        for xr in PAOFU_EXITS:
            sl_nx = by_nx.get((nr, xr))
            for pc in p_cols:
                sl = sl_nx[sl_nx[pc]] if (sl_nx is not None and not sl_nx.empty) else pd.DataFrame()
                miss_dts = mn.loc[mn[pc], "buy_date"].tolist() if (mn is not None and not mn.empty) else []
                by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
                for w in ["W_07", "W_09", "W_10", "W_11", "L2M", "L1M"]:
                    csp, hsx, lo, hi = cal_slices[w]
                    met = te.eval_window(sl, by_dt, miss_dts, csp, hsx, stk, lo, hi, compute_strips=False)
                    if met["s1_n"] >= 6 and met["s1_80x"] >= 1.25:
                        tk = te.sim_fast_kslot(by_dt, csp, hsx, stk, 1)["taken"]
                        met["s1_st1"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 1)
                        met["s1_st3"] = te.strip_top_k(by_dt, tk, csp, hsx, stk, 1, 3) if met["s1_n"] > 3 else 1.0
                    res_rows.append({"mode": "5m_Intraday", "pool": pc, "node": nr, "exit": xr, "win": w, "cov5m_h2%": cov_map[pc], **met})

    df_5m = pd.DataFrame(res_rows)
    df_5m.to_csv(tc.OUT_DIR / "track3_5m_matrix.csv", index=False)
    for w in ["W_07", "W_09", "W_10", "W_11"]:
        sub_w = df_5m[(df_5m["win"] == w) & (df_5m["s1_n"] >= 6) & (df_5m["s1_80x"] >= 1.30)].sort_values("s1_80x", ascending=False)
        print(f"\n=== Track 3B 5m [{w}] s1_n>=6 & s1_80x>=1.30 (count={len(sub_w)}) ===", flush=True)
        if not sub_w.empty:
            print(sub_w[["pool", "node", "exit", "cov5m_h2%", "n", "s1_n", "wr%", "avg80%", "s1_80x", "s1_120x", "s1_st1", "s1_st3", "s1_mdd80%"]].head(15).to_string(index=False), flush=True)
    print(f"[Track 3B DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
