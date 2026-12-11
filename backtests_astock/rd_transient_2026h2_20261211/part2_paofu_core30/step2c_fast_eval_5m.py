#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2c_fast_eval_5m.py — Vectorized/pre-cached 5m evaluator for Track 3B & Track 4B."""
from __future__ import annotations

import pickle
import sys
import time
from collections import defaultdict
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
from step1_track3_paofu_transient import PAOFU_EXITS, PAOFU_NODES, build_paofu_pools  # noqa: E402
from step2_track4_core30_transient import CORE30_EXITS, CORE30_NODES, build_core30_pools  # noqa: E402


def eval_track_5m(
    tag: str, fdf_path: Path, df_sub: pd.DataFrame, pools: dict[str, pd.Series],
    nodes: list[str], exits: tuple[str, ...], stk: dict[str, Any],
    bars_5m: dict[tuple[str, str], np.ndarray], is_curve: np.ndarray,
    cal_win: list[str], hs300_map: dict[str, float],
) -> pd.DataFrame:
    t0 = time.time()
    fdf: pd.DataFrame = pickle.load(open(fdf_path, "rb"))
    p_cols = list(pools.keys())
    cov_map = {pc: round(float(df_sub.loc[pools[pc], "has_5m"].mean() * 100.0), 1) if pools[pc].any() else 0.0 for pc in p_cols}

    # Quick scan of MISS_ZT counts only (no exits, ~2s)
    any_mask = pd.Series(False, index=df_sub.index)
    for m in pools.values():
        any_mask |= m
    sub_m = df_sub.loc[any_mask & df_sub["has_5m"]].copy()
    for pc in p_cols:
        sub_m[pc] = pools[pc].loc[sub_m.index].to_numpy(bool)
    miss_rows = []
    for r in sub_m.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars_5m.get((c6, bd))
        if arr is None:
            continue
        t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
        hits = tn.eval_all_nodes_causal(
            arr, float(r.pre_close), float(r.open), mkt, t1_avm, is_curve,
            float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.t1_ma10_adj), float(r.today_adj_mult_pit),
        )
        flags = None
        for nr in nodes:
            info = hits.get(nr)
            if info and info["status"] == "MISS_ZT":
                if flags is None:
                    flags = {pc: bool(getattr(r, pc)) for pc in p_cols}
                miss_rows.append({"buy_date": bd, "node_rule": nr, **flags})
    mdf = pd.DataFrame(miss_rows)
    miss_by_n = {nr: g for nr, g in mdf.groupby("node_rule", sort=False)} if not mdf.empty else {}

    cal_slices = {}
    for wn, lo, hi in te.TRANSIENT_WINDOWS[:6]:
        csp = [d for d in cal_win if lo <= d <= hi]
        hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp])) if csp else 1.0
        cal_slices[wn] = (csp, hsx, lo, hi)

    # Pre-build MTM dicts once per row in fdf!
    print(f"[{tag}] Precomputing MTM maps for {len(fdf):,} fill rows ({time.time()-t0:.1f}s)...", flush=True)
    recs = fdf.to_dict("records")
    by_nx_dt: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for rec in recs:
        sc_c = stk[rec["c6"]]
        rec["_m80"] = te.build_trade_mtm_map(sc_c, rec["buy_date"], rec["buy_px"], rec["exit_date"], rec["net_ret_080"])
        rec["_m120"] = te.build_trade_mtm_map(sc_c, rec["buy_date"], rec["buy_px"], rec["exit_date"], rec["net_ret_120"])
        nx = (rec["node_rule"], rec["exit_rule"])
        by_nx_dt.setdefault(nx, {}).setdefault(rec["buy_date"], []).append(rec)
    for nx in by_nx_dt:
        for dt in by_nx_dt[nx]:
            by_nx_dt[nx][dt].sort(key=lambda x: (int(x["buy_hhmm"]), -float(x["score"]), str(x["c6"])))

    res_rows = []
    for nr in nodes:
        mn = miss_by_n.get(nr)
        miss_by_pc = {pc: mn.loc[mn[pc], "buy_date"].tolist() for pc in p_cols} if (mn is not None and not mn.empty) else {pc: [] for pc in p_cols}
        for xr in exits:
            all_dt = by_nx_dt.get((nr, xr), {})
            for pc in p_cols:
                by_dt = {}
                flat_recs = []
                for dt, lst in all_dt.items():
                    sub_l = [c for c in lst if c[pc]]
                    if sub_l:
                        by_dt[dt] = sub_l
                        flat_recs.extend(sub_l)
                miss_dts = miss_by_pc[pc]
                for w in ["W_07", "W_09", "W_10", "W_11", "L2M", "L1M"]:
                    csp, hsx, lo, hi = cal_slices[w]
                    ep = [c for c in flat_recs if lo <= c["buy_date"] <= hi]
                    n = len(ep)
                    miss_n = sum(1 for d in miss_dts if lo <= d <= hi)
                    if n == 0:
                        res_rows.append({"mode": "5m_Intraday", "pool": pc, "node": nr, "exit": xr, "win": w, "cov5m_h2%": cov_map[pc], "n": 0, "miss_zt": miss_n, "miss_zt%": round(100.0 if miss_n > 0 else 0.0, 2), "wr%": np.nan, "avg80%": np.nan, "avg120%": np.nan, "s1_n": 0, "s1_80x": 1.0, "s1_120x": 1.0, "s1_mdd80%": 0.0, "s1_net_ex300_x": round(1.0 - hsx, 4), "s1_st1": 1.0, "s1_st3": 1.0, "s2_n": 0, "s2_80x": 1.0, "hs300_x": round(hsx, 4)})
                        continue
                    r80 = np.array([c["net_ret_080"] for c in ep], dtype=float)
                    r120 = np.array([c["net_ret_120"] for c in ep], dtype=float)
                    s1 = te.sim_fast_kslot(by_dt, csp, hsx, stk, 1)
                    st1, st3, s2_n, s2_80x = np.nan, np.nan, np.nan, np.nan
                    if s1["slot_n"] >= 6 and s1["slot_80x"] >= 1.25:
                        st1 = te.strip_top_k(by_dt, s1["taken"], csp, hsx, stk, 1, 1)
                        st3 = te.strip_top_k(by_dt, s1["taken"], csp, hsx, stk, 1, 3) if s1["slot_n"] > 3 else 1.0
                        s2 = te.sim_fast_kslot(by_dt, csp, hsx, stk, 2)
                        s2_n, s2_80x = s2["slot_n"], s2["slot_80x"]
                    res_rows.append({
                        "mode": "5m_Intraday", "pool": pc, "node": nr, "exit": xr, "win": w, "cov5m_h2%": cov_map[pc],
                        "n": n, "miss_zt": miss_n, "miss_zt%": round(miss_n / max(1, n + miss_n) * 100.0, 2),
                        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
                        "avg80%": round(float(r80.mean() * 100.0), 2), "avg120%": round(float(r120.mean() * 100.0), 2),
                        "s1_n": s1["slot_n"], "s1_80x": s1["slot_80x"], "s1_120x": s1["slot_120x"], "s1_mdd80%": s1["mdd80%"],
                        "s1_net_ex300_x": s1["net_ex300_x"], "s1_st1": st1, "s1_st3": st3,
                        "s2_n": s2_n, "s2_80x": s2_80x, "hs300_x": round(hsx, 4),
                    })
    print(f"[{tag}] Finished eval in {time.time()-t0:.1f}s!", flush=True)
    return pd.DataFrame(res_rows)


def main() -> None:
    pkg = pickle.load(open(tc.OUT_DIR / "base_cache.pkl", "rb"))
    cand_all: pd.DataFrame = pkg["cand"]
    stk, bars_5m, cal_win, hs300_map, is_curve = pkg["stk"], pkg["bars_5m"], pkg["cal_win"], pkg["hs300_map"], pkg["is_curve"]

    df20 = cand_all[(cand_all["mkt"] == "20cm") & (cand_all["date"] >= "2026-07-01")].copy().reset_index(drop=True)
    df3 = eval_track_5m("Track3B", tc.OUT_DIR / "track3_5m_fills_h2.pkl", df20, build_paofu_pools(df20), PAOFU_NODES, PAOFU_EXITS, stk, bars_5m, is_curve, cal_win, hs300_map)
    df3.to_csv(tc.OUT_DIR / "track3_5m_matrix.csv", index=False)

    cand_h2 = cand_all[cand_all["date"] >= "2026-07-01"].copy().reset_index(drop=True)
    df4 = eval_track_5m("Track4B", tc.OUT_DIR / "track4_5m_fills_h2.pkl", cand_h2, build_core30_pools(cand_h2), CORE30_NODES, CORE30_EXITS, stk, bars_5m, is_curve, cal_win, hs300_map)
    df4.to_csv(tc.OUT_DIR / "track4_5m_matrix.csv", index=False)

    for lbl, df in [("Track 3B", df3), ("Track 4B", df4)]:
        for w in ["W_07", "W_09", "W_10", "W_11"]:
            sub_w = df[(df["win"] == w) & (df["s1_n"] >= 6) & (df["s1_80x"] >= 1.30)].sort_values("s1_80x", ascending=False)
            print(f"\n=== {lbl} [{w}] s1_n>=6 & s1_80x>=1.30 (count={len(sub_w)}) ===", flush=True)
            if not sub_w.empty:
                print(sub_w[["pool", "node", "exit", "cov5m_h2%", "n", "s1_n", "wr%", "avg80%", "s1_80x", "s1_120x", "s1_st1", "s1_st3", "s1_mdd80%"]].head(15).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
