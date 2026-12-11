#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_perturbation_and_extremes.py — L3/L1/L7 perturbation, clock slices & raw top5/bot5 verification."""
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

import _w2b3_data as wd  # noqa: E402
import _w2b3_signals as ws  # noqa: E402
import _w2b3_exits_and_eval as we  # noqa: E402
import _w2b3_fast_eval as wf  # noqa: E402


def _eval_l3_variant(
    m_sub: pd.DataFrame, bars: dict[tuple[str, str], np.ndarray], stk: dict[str, dict[str, Any]],
    cal_slices: dict[str, tuple[list[str], float]], excl_bar0: bool, vm: float, ret_th: float, xr: str,
) -> list[dict[str, Any]]:
    tr_l = []
    for r in m_sub.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars.get((c6, bd))
        if arr is None or c6 not in stk:
            continue
        hh, op, lo, cl, vol = arr[:, 0], arr[:, 1], arr[:, 3], arr[:, 4], arr[:, 5]
        lo_sf = np.minimum.accumulate(lo)
        zt_cut = ws.calc_zt_px(float(r.pre_close), mkt) - 0.005
        dt_cut = ws.calc_dt_px(float(r.pre_close), mkt) + 0.005
        for t in range(2, 47):
            ht = int(hh[t])
            if not (945 <= ht <= 1125) or vol[t] <= 0.0:
                continue
            v_hist = vol[1:t] if excl_bar0 else vol[:t]
            if len(v_hist) == 0 or float(np.mean(v_hist)) <= 0.0:
                continue
            if (lo_sf[t] / float(r.pre_close) - 1.0 <= ret_th) and (lo_sf[t] / float(r.open) - 1.0 <= -0.025) and cl[t] > op[t] and vol[t] >= vm * float(np.mean(v_hist)) and (cl[t] / float(r.open) - 1.0 <= -0.01):
                o1, v1 = float(op[t + 1]), float(vol[t + 1])
                if cl[t] >= zt_cut or o1 <= 0.0 or v1 <= 0.0 or o1 >= zt_cut:
                    break
                ex_map = we.sim_6_exits(stk[c6], c6, bd, o1, bars)
                if ex_map and xr in ex_map:
                    ex = ex_map[xr]
                    tr_l.append({
                        "c6": c6, "buy_date": bd, "buy_hhmm": int(hh[t + 1]), "buy_px": o1,
                        "dt_touch": bool((cl[t] <= dt_cut) or (o1 <= dt_cut)), "cost_vs_open": o1 / float(r.open) - 1.0,
                        "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]),
                        "dt_carry": ex["dt_carry"], "t0_zt": ex["t0_zt"], "t0_c_to_ex80": ex["t0_c_to_ex80"],
                        "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"],
                        "paired_d80": np.nan, "score": float(r.t1_amt_yi),
                        "d2b": bool(r.D2b_Pullback_Amt30), "d4d": bool(r.D4d_Core30_Breadth_lt35),
                    })
                break
    tdf = pd.DataFrame(tr_l)
    res_l = []
    for pl_name, col in [("D0_AllCore30", None), ("D2b_Pullback_Amt30", "d2b"), ("D4d_Core30_Breadth_lt35", "d4d")]:
        sub_p = tdf if (col is None or tdf.empty) else tdf[tdf[col]]
        ep_m = {er["epoch"]: er for er in wf.eval_subset_all_epochs(sub_p, [], cal_slices, stk)}
        res_l.append({
            "pool": pl_name, "exit_rule": xr, "excl_bar0": excl_bar0, "vm": vm, "ret_th": ret_th,
            "ALL_n": ep_m["ALL"]["n"], "ALL_avg80%": ep_m["ALL"]["avg80%"], "ALL_s1_80x": ep_m["ALL"]["s1_80x"],
            "ALL_st1": ep_m["ALL"]["s1_stripTop1_80x"], "IS_80x": ep_m["21_23_IS"]["s1_80x"],
            "VAL_80x": ep_m["24_25_VAL"]["s1_80x"], "OOS_80x": ep_m["26_OOS"]["s1_80x"],
        })
    return res_l


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(wd.OUT_DIR / "step1_cache.pkl", "rb"))
    fills_df: pd.DataFrame = pkg["fills_df"]
    m: pd.DataFrame = pkg["panel_m"]
    stk, cal_all, hs300_map = pkg["stk"], pkg["cal_all"], pkg["hs300_map"]
    cal_slices = {ep: ([d for d in cal_all if lo <= d <= hi], float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_all if lo <= d <= hi])) if any(lo <= d <= hi for d in cal_all) else 1.0) for ep, lo, hi in wf.ALL_EPOCHS}

    p5_raw = pd.read_parquet(wd.CORE30_5M_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    p5_raw["c6"] = p5_raw["c6"].astype(str).str.zfill(6)
    p5_raw["date"] = p5_raw["date"].astype(str).str[:10]
    p5_map = {(c, d): g.set_index("hhmm_int") for (c, d), g in p5_raw.groupby(["c6", "date"], sort=False)}

    ext_rows = []
    for pl, nr, xr in [
        ("D2b_Pullback_Amt30", "L3_PanicReversalBar", "X4_T2Close"),
        ("D4d_Core30_Breadth_lt35", "L3_PanicReversalBar", "X6_Asym_T1Cut_T3Ride"),
        ("D4d_Core30_Breadth_lt35", "L1_DropFromOpen_3pct", "X2_T1_1030"),
        ("D4d_Core30_Breadth_lt35", "L7_TailPanic_1430_1445", "X5_T3Close"),
    ]:
        sub = fills_df[fills_df[pl] & (fills_df["node_rule"] == nr) & (fills_df["exit_rule"] == xr)].copy()
        s1_res = wf._sim_fast_kslot({dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sub.groupby("buy_date")}, cal_slices["ALL"][0], cal_slices["ALL"][1], stk, 1)
        tk_df = pd.DataFrame(s1_res["taken"])
        for kind, df_k in [("TOP5_WIN", tk_df.sort_values("net_ret_080", ascending=False).head(5)), ("BOT5_LOSS", tk_df.sort_values("net_ret_080", ascending=True).head(5))]:
            for r in df_k.itertuples(index=False):
                raw_buy = float(p5_map[(r.c6, r.buy_date)].loc[int(r.buy_hhmm), "open"])
                sc_c = stk[r.c6]
                i0, ed_i = sc_c["d2i"][r.buy_date], sc_c["d2i"][r.exit_date]
                if int(r.exit_hhmm) == 1030:
                    raw_ex = float(p5_map[(r.c6, r.exit_date)].loc[1035, "open"])
                elif int(r.exit_hhmm) == 925:
                    raw_ex = float(sc_c["open"][ed_i])
                else:
                    raw_ex = float(sc_c["close"][ed_i])
                rec_r80 = (raw_ex * float(sc_c["adj_mult"][ed_i])) / (raw_buy * float(sc_c["adj_mult"][i0])) * (1.0 - 0.0080) - 1.0
                ext_rows.append({
                    "config": f"{pl}|{nr}|{xr}", "kind": kind, "c6": r.c6, "name": r.name,
                    "buy_date": r.buy_date, "sig_hhmm": r.sig_hhmm, "buy_hhmm": r.buy_hhmm, "buy_px": r.buy_px,
                    "exit_date": r.exit_date, "exit_hhmm": r.exit_hhmm, "hold_days": r.hold_days,
                    "net_ret_080%": round(r.net_ret_080 * 100.0, 2), "raw_recalc_diff": round(abs(rec_r80 - r.net_ret_080), 8),
                })
    pd.DataFrame(ext_rows).to_csv(wd.OUT_DIR / "extreme_top5_audit.csv", index=False)

    for lbl, hh_lo, hh_hi in [("Node_1040_only", 1035, 1045), ("Node_1345_only", 1340, 1350)]:
        for pl in ("D0_AllCore30", "D3_TrendCore_MA5_10"):
            sb = fills_df[fills_df[pl] & (~fills_df["node_rule"].isin(["B0_0925_OpenDirect", "C1_ChasePop"])) & (fills_df["exit_rule"] == "X2_T1_1030") & (fills_df["sig_hhmm"].between(hh_lo, hh_hi))]
            print(f"{lbl} ({pl} X2_1030): n={len(sb)}, wr={(sb['net_ret_080']>0).mean()*100:.1f}%, avg80={sb['net_ret_080'].mean()*100:+.2f}%, paired={sb['paired_d80'].mean()*100:+.2f}pp")

    _, _, px_maps = wd.load_sfc_pit_for_codes(set(m["c6"]))
    bars, _ = wd.load_clean_core30_5m(px_maps)
    scan_d0 = m[m["D0_AllCore30"]].copy()
    pert_rows = []
    for excl_b0, vm, rth in [(False, 1.5, -0.04), (True, 1.5, -0.04), (True, 1.2, -0.04), (True, 1.0, -0.04), (True, 2.0, -0.04), (False, 1.2, -0.04), (True, 1.5, -0.03), (True, 1.5, -0.05)]:
        for xr in ("X4_T2Close", "X6_Asym_T1Cut_T3Ride"):
            pert_rows.extend(_eval_l3_variant(scan_d0, bars, stk, cal_slices, excl_b0, vm, rth, xr))
    pdf = pd.DataFrame(pert_rows)
    pdf.to_csv(wd.OUT_DIR / "l3_neighborhood_perturbation.csv", index=False)
    print(f"\n[Step 2B DONE in {time.time()-t0:.1f}s]")
    print("\n=== L3 NEIGHBORHOOD PERTURBATION (D2b & D4d) ===")
    print(pdf[pdf["pool"] != "D0_AllCore30"].to_string(index=False))
    print("\n=== EXTREME TOP5 AUDIT MAX DIFF ===")
    edf = pd.DataFrame(ext_rows)
    print("max raw_recalc_diff:", edf["raw_recalc_diff"].max(), "rows:", len(edf))
    print(edf.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
