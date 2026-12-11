#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_plateau_and_exact_check.py — Positive-avg check, 2025/26H1 regime check & parameter plateau."""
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
from step1_track3_paofu_transient import build_paofu_pools  # noqa: E402
from step2_track4_core30_transient import build_core30_pools  # noqa: E402


def print_positive_avg_hits() -> dict[str, Any]:
    out = {}
    for track, files in [("T3", ["track3_daily0925_matrix.csv", "track3_5m_matrix.csv"]), ("T4", ["track4_daily0925_matrix.csv", "track4_5m_matrix.csv"])]:
        df = pd.concat([pd.read_csv(tc.OUT_DIR / f) for f in files], ignore_index=True)
        key = ["mode", "pool", "node", "exit"]
        l2 = df[df["win"] == "L2M"][key + ["n", "avg80%", "s1_80x"]].rename(columns={"n": "l2_n", "avg80%": "l2_avg", "s1_80x": "l2_80x"})
        l1 = df[df["win"] == "L1M"][key + ["n", "avg80%", "s1_80x"]].rename(columns={"n": "l1_n", "avg80%": "l1_avg", "s1_80x": "l1_80x"})
        m = df[df["win"].isin(["W_07", "W_09", "W_10", "W_11"])].merge(l2, on=key, how="left").merge(l1, on=key, how="left")
        pos = m[(m["avg80%"] > 0) & (m["s1_n"] >= 6) & (m["s1_80x"] >= 1.35) & (m["l1_avg"] > 0) & (m["l2_avg"] > 0)].sort_values(["win", "s1_80x"], ascending=[True, False])
        print(f"\n=== {track}: POSITIVE avg80 & L1M_avg>0 & L2M_avg>0 & s1_80x>=1.35 (count={len(pos)}) ===")
        if not pos.empty:
            cols = ["win", "mode", "pool", "node", "exit", "cov5m_h2%", "n", "s1_n", "wr%", "avg80%", "s1_80x", "s1_120x", "s1_st1", "s1_st3", "l2_avg", "l2_80x", "l1_avg", "l1_80x"]
            print(pos[cols].head(30).to_string(index=False))
        out[track] = pos.to_dict("records")
    return out


def eval_5m_2025_26h1(
    cand_all: pd.DataFrame, stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray],
    is_curve: np.ndarray, cal_win: list[str], hs300_map: dict[str, float],
) -> list[dict[str, Any]]:
    # Evaluate 2025 & 2026H1 for key 5m pairs
    sub_pre = cand_all[cand_all["date"] < "2026-07-01"].copy().reset_index(drop=True)
    p3 = build_paofu_pools(sub_pre)
    p4 = build_core30_pools(sub_pre)
    need_mask = (p3["PF04_NearMA20_0_8"] | p3["PF10_BullAlign_5E"] | p3["PF13_NearMA20_ML_PM"] | p4["Q_D4c_Ge35"] | p4["Q_D4d_Amt30_Lt35"] | p4["Q_D3_BullTrend"]) & sub_pre["has_5m"]
    scan_df = sub_pre.loc[need_mask].copy()
    for k in ("PF04_NearMA20_0_8", "PF10_BullAlign_5E", "PF13_NearMA20_ML_PM"):
        scan_df[k] = p3[k].loc[scan_df.index].to_numpy(bool)
    for k in ("Q_D4c_Ge35", "Q_D4d_Amt30_Lt35", "Q_D3_BullTrend"):
        scan_df[k] = p4[k].loc[scan_df.index].to_numpy(bool)

    nodes_chk = ("E3_StrongOpen_HoldVWAP", "L4a_Touch_PIT_MA5", "L4b_Touch_PIT_MA10", "D_AM_DipMA5", "L2_DropFromOpen_5pct")
    exits_chk = ("X4_T2Close", "X5_T3Close", "X6_T5Close", "X9_Asym_T1Cut_T3")
    rows = []
    for r in scan_df.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars_5m.get((c6, bd))
        if arr is None or c6 not in stk:
            continue
        t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
        hits = tn.eval_all_nodes_causal(arr, float(r.pre_close), float(r.open), mkt, t1_avm, is_curve, float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.t1_ma10_adj), float(r.today_adj_mult_pit))
        sc_v = float(r.t1_amt_yi)
        fl = {k: bool(getattr(r, k)) for k in ("PF04_NearMA20_0_8", "PF10_BullAlign_5E", "PF13_NearMA20_ML_PM", "Q_D4c_Ge35", "Q_D4d_Amt30_Lt35", "Q_D3_BullTrend")}
        for nr in nodes_chk:
            info = hits.get(nr)
            if not info or info["status"] != "FILL":
                continue
            ex_m = te.sim_all_exits(stk[c6], c6, bd, float(info["buy_px"]), None, exits_chk)
            if not ex_m:
                continue
            for xr, ex in ex_m.items():
                rows.append({"c6": c6, "name": str(r.name), "buy_date": bd, "node_rule": nr, "exit_rule": xr, "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]), "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "score": sc_v, **fl})
    fdf = pd.DataFrame(rows)
    targets = [
        ("PF04_NearMA20_0_8", "E3_StrongOpen_HoldVWAP", "X6_T5Close"),
        ("PF13_NearMA20_ML_PM", "L4b_Touch_PIT_MA10", "X5_T3Close"),
        ("PF10_BullAlign_5E", "L4b_Touch_PIT_MA10", "X4_T2Close"),
        ("Q_D4c_Ge35", "L2_DropFromOpen_5pct", "X4_T2Close"),
        ("Q_D4d_Amt30_Lt35", "L4a_Touch_PIT_MA5", "X9_Asym_T1Cut_T3"),
        ("Q_D4d_Amt30_Lt35", "D_AM_DipMA5", "X9_Asym_T1Cut_T3"),
        ("Q_D3_BullTrend", "L4a_Touch_PIT_MA5", "X9_Asym_T1Cut_T3"),
    ]
    out = []
    for pl, nr, xr in targets:
        sl = fdf[fdf[pl] & (fdf["node_rule"] == nr) & (fdf["exit_rule"] == xr)] if not fdf.empty else pd.DataFrame()
        by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
        for wn, lo, hi in [("Y25", "2025-01-01", "2025-12-31"), ("26H1", "2026-01-01", "2026-06-30")]:
            csp = [d for d in cal_win if lo <= d <= hi]
            hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp]))
            met = te.eval_window(sl, by_dt, [], csp, hsx, stk, lo, hi, compute_strips=True)
            out.append({"target": f"{pl}|{nr}|{xr}", "win": wn, **{k: met[k] for k in ("n", "s1_n", "wr%", "avg80%", "s1_80x", "s1_120x", "s1_st1", "s1_st3", "hs300_x")}})
    return out


def param_plateau_and_trades(
    cand_all: pd.DataFrame, stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray],
    is_curve: np.ndarray, cal_win: list[str], hs300_map: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    h2 = cand_all[cand_all["date"] >= "2026-07-01"].copy().reset_index(drop=True)
    p4 = build_core30_pools(h2)
    # 1. Perturb L2 (drop from open: -3%, -4%, -5%, -6%) on Q_D4c_Ge35 & Q_D0_AllQueue with X3_T1C, X4_T2C, X5_T3C
    scan_q = h2[p4["Q_D0_AllQueue"] & h2["has_5m"]].copy()
    for k in ("Q_D0_AllQueue", "Q_D4c_Ge35", "Q_D4a_Lt35", "Q_D4d_Amt30_Lt35", "Q_D3_BullTrend"):
        scan_q[k] = p4[k].loc[scan_q.index].to_numpy(bool)

    plat_rows = []
    # L2 threshold grid
    for l2_op, l2_ret in [(-0.03, -0.04), (-0.04, -0.05), (-0.05, -0.06), (-0.06, -0.07)]:
        tr = []
        for r in scan_q.itertuples(index=False):
            c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
            arr = bars_5m.get((c6, bd))
            if arr is None or c6 not in stk:
                continue
            t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
            hits = tn.eval_all_nodes_causal(arr, float(r.pre_close), float(r.open), mkt, t1_avm, is_curve, float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.t1_ma10_adj), float(r.today_adj_mult_pit), params={"l2_op": l2_op, "l2_ret": l2_ret})
            info = hits.get("L2_DropFromOpen_5pct")
            if not info or info["status"] != "FILL":
                continue
            ex_m = te.sim_all_exits(stk[c6], c6, bd, float(info["buy_px"]), None, ("X3_T1Close", "X4_T2Close", "X5_T3Close"))
            if not ex_m:
                continue
            for xr, ex in ex_m.items():
                tr.append({"c6": c6, "name": str(r.name), "buy_date": bd, "exit_rule": xr, "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]), "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "score": float(r.t1_amt_yi), "Q_D4c_Ge35": bool(r.Q_D4c_Ge35), "Q_D0_AllQueue": bool(r.Q_D0_AllQueue)})
        tdf = pd.DataFrame(tr)
        for pl in ("Q_D4c_Ge35", "Q_D0_AllQueue"):
            for xr in ("X3_T1Close", "X4_T2Close", "X5_T3Close"):
                sl = tdf[tdf[pl] & (tdf["exit_rule"] == xr)] if not tdf.empty else pd.DataFrame()
                by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
                for wn, lo, hi in [("W_09", "2026-09-01", "2026-12-10"), ("W_10", "2026-10-01", "2026-12-10"), ("L1M", "2026-11-10", "2026-12-10")]:
                    csp = [d for d in cal_win if lo <= d <= hi]
                    hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp]))
                    met = te.eval_window(sl, by_dt, [], csp, hsx, stk, lo, hi, compute_strips=True)
                    plat_rows.append({"group": "L2_Plateau", "pool": pl, "param": f"op{l2_op}_r{l2_ret}", "exit": xr, "win": wn, "n": met["n"], "s1_n": met["s1_n"], "wr%": met["wr%"], "avg80%": met["avg80%"], "s1_80x": met["s1_80x"], "s1_st1": met["s1_st1"], "s1_st3": met["s1_st3"]})

    # 2. Perturb L4a (ma5_tol: 0.998, 1.000, 1.003, 1.006, 1.010) on Q_D4d_Amt30_Lt35 & Q_D3_BullTrend
    for tol in (0.998, 1.000, 1.003, 1.006, 1.010):
        tr = []
        for r in scan_q.itertuples(index=False):
            c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
            arr = bars_5m.get((c6, bd))
            if arr is None or c6 not in stk:
                continue
            t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
            hits = tn.eval_all_nodes_causal(arr, float(r.pre_close), float(r.open), mkt, t1_avm, is_curve, float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.t1_ma10_adj), float(r.today_adj_mult_pit), params={"ma5_tol": tol})
            info = hits.get("L4a_Touch_PIT_MA5")
            if not info or info["status"] != "FILL":
                continue
            ex_m = te.sim_all_exits(stk[c6], c6, bd, float(info["buy_px"]), None, ("X3_T1Close", "X5_T3Close", "X7_MA5_TrendHold", "X9_Asym_T1Cut_T3"))
            if not ex_m:
                continue
            for xr, ex in ex_m.items():
                tr.append({"c6": c6, "name": str(r.name), "buy_date": bd, "exit_rule": xr, "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]), "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "score": float(r.t1_amt_yi), "Q_D4d_Amt30_Lt35": bool(r.Q_D4d_Amt30_Lt35), "Q_D3_BullTrend": bool(r.Q_D3_BullTrend), "Q_D4a_Lt35": bool(r.Q_D4a_Lt35)})
        tdf = pd.DataFrame(tr)
        for pl in ("Q_D4d_Amt30_Lt35", "Q_D3_BullTrend", "Q_D4a_Lt35"):
            for xr in ("X3_T1Close", "X5_T3Close", "X7_MA5_TrendHold", "X9_Asym_T1Cut_T3"):
                sl = tdf[tdf[pl] & (tdf["exit_rule"] == xr)] if not tdf.empty else pd.DataFrame()
                by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")} if not sl.empty else {}
                for wn, lo, hi in [("W_10", "2026-10-01", "2026-12-10"), ("W_11", "2026-11-01", "2026-12-10")]:
                    csp = [d for d in cal_win if lo <= d <= hi]
                    hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp]))
                    met = te.eval_window(sl, by_dt, [], csp, hsx, stk, lo, hi, compute_strips=True)
                    plat_rows.append({"group": "MA5_Plateau", "pool": pl, "param": f"tol{tol:.3f}", "exit": xr, "win": wn, "n": met["n"], "s1_n": met["s1_n"], "wr%": met["wr%"], "avg80%": met["avg80%"], "s1_80x": met["s1_80x"], "s1_st1": met["s1_st1"], "s1_st3": met["s1_st3"]})

    # 3. Dump exact W_09/W_11 single-slot trade logs for top 2 Core30 shapes
    f4_5m = pickle.load(open(tc.OUT_DIR / "track4_5m_fills_h2.pkl", "rb"))
    tlogs = {}
    for lbl, pl, nr, xr, lo in [
        ("Q_D4c_Ge35|L2|X4_W09", "Q_D4c_Ge35", "L2_DropFromOpen_5pct", "X4_T2Close", "2026-09-01"),
        ("Q_D4d_Amt30_Lt35|L4a|X9_W11", "Q_D4d_Amt30_Lt35", "L4a_Touch_PIT_MA5", "X9_Asym_T1Cut_T3", "2026-11-01"),
    ]:
        sl = f4_5m[f4_5m[pl] & (f4_5m["node_rule"] == nr) & (f4_5m["exit_rule"] == xr) & (f4_5m["buy_date"] >= lo)]
        by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sl.groupby("buy_date")}
        csp = [d for d in cal_win if lo <= d <= "2026-12-10"]
        s1 = te.sim_fast_kslot(by_dt, csp, 1.0, stk, 1)
        tlogs[lbl] = [{"c6": t["c6"], "name": t["name"], "buy_date": t["buy_date"], "buy_hhmm": t["buy_hhmm"], "buy_px": round(t["buy_px"], 2), "exit_date": t["exit_date"], "exit_hhmm": t["exit_hhmm"], "ret80%": round(t["net_ret_080"] * 100.0, 2)} for t in s1["taken"]]
    return plat_rows, tlogs


def main() -> None:
    t0 = time.time()
    pos = print_positive_avg_hits()
    pkg = pickle.load(open(tc.OUT_DIR / "base_cache.pkl", "rb"))
    cand, stk, bars_5m, cal_win, hs300_map, is_curve = pkg["cand"], pkg["stk"], pkg["bars_5m"], pkg["cal_win"], pkg["hs300_map"], pkg["is_curve"]
    reg = eval_5m_2025_26h1(cand, stk, bars_5m, is_curve, cal_win, hs300_map)
    plat, tlogs = param_plateau_and_trades(cand, stk, bars_5m, is_curve, cal_win, hs300_map)
    pd.DataFrame(plat).to_csv(tc.OUT_DIR / "plateau_grid.csv", index=False)
    (tc.OUT_DIR / "step4_results.json").write_text(json.dumps({"regime_pre_h2": reg, "trade_logs": tlogs}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== REGIME 2025 & 2026H1 (5m) ===", flush=True)
    print(pd.DataFrame(reg).to_string(index=False))
    print("\n=== L2 PLATEAU (Q_D4c_Ge35 W_09 & L1M) ===", flush=True)
    pdf = pd.DataFrame(plat)
    print(pdf[(pdf["group"] == "L2_Plateau") & (pdf["pool"] == "Q_D4c_Ge35") & (pdf["exit"] == "X4_T2Close")].to_string(index=False))
    print("\n=== MA5 PLATEAU (Q_D4d_Amt30_Lt35 W_11) ===", flush=True)
    print(pdf[(pdf["group"] == "MA5_Plateau") & (pdf["pool"] == "Q_D4d_Amt30_Lt35") & (pdf["win"] == "W_11")].to_string(index=False))
    print("\n=== TRADE LOGS ===", flush=True)
    for k, v in tlogs.items():
        print(f"--- {k} (n={len(v)}) ---")
        print(pd.DataFrame(v).to_string(index=False))
    print(f"[Step 4 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
