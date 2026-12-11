#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_perturbation_and_extremes.py — Neighborhood perturbation, 10:40/13:45 check & raw 5-trade verification."""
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

import _w2b2_data as wd  # noqa: E402
import _w2b2_signals as ws  # noqa: E402
import _w2b2_exits_and_eval as we  # noqa: E402
import _w2b2_fast_eval as wf  # noqa: E402


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(wd.OUT_DIR / "step1_cache.pkl", "rb"))
    fills_df: pd.DataFrame = pkg["fills_df"]
    m: pd.DataFrame = pkg["panel_m"]
    stk, cal_all, hs300_map = pkg["stk"], pkg["cal_all"], pkg["hs300_map"]
    is_curve = pkg["is_curve"]

    cal_slices = {}
    for ep_lbl, lo, hi in wf.ALL_EPOCHS:
        csp = [d for d in cal_all if lo <= d <= hi]
        hs_x = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp])) if csp else 1.0
        cal_slices[ep_lbl] = (csp, hs_x)

    # 1. Verify top-5 winners & top-5 losers for U4_SectorLeader + E3 + X4 & X3 against raw 5m/SFC
    p5_raw = pd.read_parquet(wd.PAOFU_5M_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "amount"])
    p5_raw["c6"] = p5_raw["c6"].astype(str).str.zfill(6)
    p5_raw["date"] = p5_raw["date"].astype(str).str[:10]
    p5_map = {(c, d): g.set_index("hhmm_int") for (c, d), g in p5_raw.groupby(["c6", "date"], sort=False)}

    ext_rows = []
    for pl, nr, xr in [
        ("U4b_SectorCore", "E3_StrongOpen_HoldVWAP", "X4_MA5_TrendHold"),
        ("U4_SectorLeader", "E3_StrongOpen_HoldVWAP", "X4_MA5_TrendHold"),
        ("U4_SectorLeader", "E3_StrongOpen_HoldVWAP", "X3_T3Close"),
    ]:
        sub = fills_df[fills_df[pl] & (fills_df["node_rule"] == nr) & (fills_df["exit_rule"] == xr)].copy()
        s1_res = wf._sim_fast_kslot(
            {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sub.groupby("buy_date")},
            cal_slices["ALL"][0], cal_slices["ALL"][1], stk, 1,
        )
        tk_df = pd.DataFrame(s1_res["taken"])
        top5 = tk_df.sort_values("net_ret_080", ascending=False).head(5)
        bot5 = tk_df.sort_values("net_ret_080", ascending=True).head(5)
        for kind, df_k in [("TOP5_WIN", top5), ("BOT5_LOSS", bot5)]:
            for r in df_k.itertuples(index=False):
                b5 = p5_map[(r.c6, r.buy_date)]
                raw_open_bar = float(b5.loc[int(r.buy_hhmm), "open"])
                sc_c = stk[r.c6]
                i0, ed_i = sc_c["d2i"][r.buy_date], sc_c["d2i"][r.exit_date]
                raw_ex_px = float(sc_c["open"][ed_i] if r.exit_hhmm == 925 else sc_c["close"][ed_i])
                recalc_r80 = (raw_ex_px * float(sc_c["adj_mult"][ed_i])) / (raw_open_bar * float(sc_c["adj_mult"][i0])) * (1.0 - 0.0080) - 1.0
                ext_rows.append({
                    "config": f"{pl}|{nr}|{xr}", "kind": kind, "c6": r.c6, "name": r.name,
                    "buy_date": r.buy_date, "sig_hhmm": r.sig_hhmm, "buy_hhmm": r.buy_hhmm, "buy_px": r.buy_px,
                    "exit_date": r.exit_date, "exit_hhmm": r.exit_hhmm, "hold_days": r.hold_days,
                    "net_ret_080%": round(r.net_ret_080 * 100.0, 2), "raw_recalc_diff": round(abs(recalc_r80 - r.net_ret_080), 8),
                })
    pd.DataFrame(ext_rows).to_csv(wd.OUT_DIR / "extreme_top5_audit.csv", index=False)

    # 2. Exact Buwen 10:40 (1035..1045) & 13:45 (1340..1350) slice check on U1/U4
    for lbl, hh_lo, hh_hi in [("Node_1040_only", 1035, 1045), ("Node_1345_only", 1340, 1350)]:
        sub_b = fills_df[fills_df["U4_SectorLeader"] & (fills_df["exit_rule"] == "X1_T1Close") & (fills_df["sig_hhmm"].between(hh_lo, hh_hi))]
        print(f"{lbl} (U4 X1): n={len(sub_b)}, wr={(sub_b['net_ret_080']>0).mean()*100:.1f}%, avg80={sub_b['net_ret_080'].mean()*100:+.2f}%, paired={sub_b['paired_d80'].mean()*100:+.2f}pp")

    # 3. E3 neighborhood perturbation on U4b_SectorCore & U4_SectorLeader
    _, _, px_maps = wd.load_sfc_20cm_pit()
    bars, _ = wd.load_clean_paofu_5m(px_maps)
    scan_u4 = m[m["U4_SectorLeader"]].copy()
    p_grid = [
        ("E3_BASE_1_6_v12", {"e3_ol": 0.01, "e3_oh": 0.06, "e3_vm": 1.2}),
        ("E3_ol05_oh6_v12", {"e3_ol": 0.005, "e3_oh": 0.06, "e3_vm": 1.2}),
        ("E3_ol15_oh6_v12", {"e3_ol": 0.015, "e3_oh": 0.06, "e3_vm": 1.2}),
        ("E3_ol1_oh5_v12", {"e3_ol": 0.01, "e3_oh": 0.05, "e3_vm": 1.2}),
        ("E3_ol1_oh7_v12", {"e3_ol": 0.01, "e3_oh": 0.07, "e3_vm": 1.2}),
        ("E3_ol1_oh6_v10", {"e3_ol": 0.01, "e3_oh": 0.06, "e3_vm": 1.0}),
        ("E3_ol1_oh6_v15", {"e3_ol": 0.01, "e3_oh": 0.06, "e3_vm": 1.5}),
    ]
    pert_rows = []
    for ptag, prm in p_grid:
        tr_l = []
        for r in scan_u4.itertuples(index=False):
            arr = bars.get((str(r.c6), str(r.date)))
            if arr is None or str(r.c6) not in stk:
                continue
            t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
            hits = ws.eval_10nodes_causal(arr, float(r.pre_close), float(r.open), t1_avm, is_curve, params=prm)
            info = hits.get("E3_StrongOpen_HoldVWAP")
            if not info or info["status"] != "FILL":
                continue
            ex_map = we.sim_5_exits(stk[str(r.c6)], str(r.date), float(info["buy_px"]))
            if not ex_map:
                continue
            for xr in ("X3_T3Close", "X4_MA5_TrendHold"):
                ex = ex_map[xr]
                tr_l.append({"pool": "U4_SectorLeader", "exit_rule": xr, "c6": str(r.c6), "buy_date": str(r.date), "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]), "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]), "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "t0_zt": ex["t0_zt"], "t0_c_to_ex80": ex["t0_c_to_ex80"], "paired_d80": np.nan, "score": float(r.t1_amt_yi), "u4b": bool(r.U4b_SectorCore)})
        tdf_p = pd.DataFrame(tr_l)
        for pl_name, m_pl in [("U4_SectorLeader", pd.Series(True, index=tdf_p.index)), ("U4b_SectorCore", tdf_p["u4b"])]:
            for xr in ("X3_T3Close", "X4_MA5_TrendHold"):
                sub_p = tdf_p[m_pl & (tdf_p["exit_rule"] == xr)]
                res_e = {er["epoch"]: er for er in wf.eval_subset_all_epochs(sub_p, [], cal_slices, stk)}
                pert_rows.append({"variant": ptag, "pool": pl_name, "exit_rule": xr, "ALL_n": res_e["ALL"]["n"], "ALL_s1_80x": res_e["ALL"]["s1_80x"], "ALL_st1": res_e["ALL"]["s1_stripTop1_80x"], "IS_80x": res_e["21_23_IS"]["s1_80x"], "VAL_80x": res_e["24_25_VAL"]["s1_80x"], "OOS_80x": res_e["26_OOS"]["s1_80x"]})
    pdf = pd.DataFrame(pert_rows)
    pdf.to_csv(wd.OUT_DIR / "e3_neighborhood_perturbation.csv", index=False)
    print(f"\n[Step 2B DONE in {time.time()-t0:.1f}s]")
    print("\n=== E3 NEIGHBORHOOD PERTURBATION ===")
    print(pdf.to_string(index=False))
    print("\n=== EXTREME TOP5 AUDIT (U4b|E3|X4) ===")
    print(pd.DataFrame(ext_rows).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
