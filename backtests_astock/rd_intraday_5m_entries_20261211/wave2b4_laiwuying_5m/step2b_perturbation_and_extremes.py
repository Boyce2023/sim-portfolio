#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_perturbation_and_extremes.py — Clock slices (09:35/10:40/13:45), L3/E2 perturbation & raw top5 verification."""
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

import _w2b4_data as wd  # noqa: E402
import _w2b4_signals as ws  # noqa: E402
import _w2b4_exits_and_eval as we  # noqa: E402
import _w2b4_fast_eval as wf  # noqa: E402


def _eval_node_variant(
    m_sub: pd.DataFrame, bars: dict[tuple[str, str], np.ndarray], stk: dict[str, dict[str, Any]],
    cal_slices: dict[str, tuple[list[str], float]], node_name: str, params: dict[str, float], xr: str,
) -> list[dict[str, Any]]:
    tr_l = []
    for r in m_sub.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars.get((c6, bd))
        if arr is None or c6 not in stk:
            continue
        hits = ws.eval_laiwuying_nodes_causal(
            arr, float(r.pre_close), float(r.open), mkt,
            float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.today_adj_mult_pit), params=params,
        )
        info = hits.get(node_name)
        if not info or info["status"] != "FILL":
            continue
        ex_map = we.sim_6_exits(stk[c6], c6, bd, float(info["buy_px"]), bars)
        if not ex_map or xr not in ex_map:
            continue
        ex = ex_map[xr]
        tr_l.append({
            "c6": c6, "buy_date": bd, "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]),
            "dt_touch": bool(info["dt_touch"]), "cost_vs_open": float(info["buy_px"]) / float(r.open) - 1.0,
            "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]),
            "dt_carry": ex["dt_carry"], "t0_zt": ex["t0_zt"], "t0_c_to_ex80": ex["t0_c_to_ex80"],
            "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"],
            "paired_d80": np.nan, "score": float(r.t1_comp_score),
            "c2": bool(r.C2_NonZT_20cm), "c4a": bool(r.C4a_LHB_YouziPos),
        })
    tdf = pd.DataFrame(tr_l)
    res_l = []
    for pl_name, col in [("C0_AllQueue", None), ("C2_NonZT_20cm", "c2"), ("C4a_LHB_YouziPos", "c4a")]:
        sub_p = tdf if (col is None or tdf.empty) else tdf[tdf[col]]
        ep_m = {er["epoch"]: er for er in wf.eval_subset_all_epochs(sub_p, [], cal_slices, stk)}
        res_l.append({
            "pool": pl_name, "node_rule": node_name, "exit_rule": xr, "params": str(params),
            "ALL_n": ep_m["ALL"]["n"], "ALL_avg80%": ep_m["ALL"]["avg80%"], "ALL_s1_80x": ep_m["ALL"]["s1_80x"],
            "IS_80x": ep_m["21_23_IS"]["s1_80x"], "VAL_80x": ep_m["24_25_VAL"]["s1_80x"], "OOS_80x": ep_m["26_OOS"]["s1_80x"],
        })
    return res_l


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(wd.OUT_DIR / "step1_cache.pkl", "rb"))
    fills_df: pd.DataFrame = pkg["fills_df"]
    m: pd.DataFrame = pkg["panel_m"]
    stk, cal_all, hs300_map = pkg["stk"], pkg["cal_all"], pkg["hs300_map"]
    cal_slices = {
        ep: ([d for d in cal_all if lo <= d <= hi], float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_all if lo <= d <= hi])) if any(lo <= d <= hi for d in cal_all) else 1.0)
        for ep, lo, hi in wf.ALL_EPOCHS
    }

    p5_raw = pd.read_parquet(wd.LWY_5M_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    p5_raw["c6"] = p5_raw["c6"].astype(str).str.zfill(6)
    p5_raw["date"] = p5_raw["date"].astype(str).str[:10]
    p5_map = {(c, d): g.set_index("hhmm_int") for (c, d), g in p5_raw.groupby(["c6", "date"], sort=False)}

    ext_rows = []
    for pl, nr, xr in [
        ("C2_NonZT_20cm", "L3_PanicReversalBar", "X4_T3Close"),
        ("C4a_LHB_YouziPos", "E2_MidAM_1040_Break", "X2_T1_1030"),
        ("C6b_NonZT_10cm_FlatDip", "L4_Touch_PIT_MA5", "X2_T1_1030"),
        ("C6b_NonZT_10cm_FlatDip", "E1_DipOpen_TurnRedVWAP", "X2_T1_1030"),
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

    clock_rows = []
    for lbl, hh_lo, hh_hi in [("Clock_0935_0945", 935, 945), ("Clock_1035_1045", 1035, 1045), ("Clock_1340_1350", 1340, 1350)]:
        for pl in ("C0_AllQueue", "C1_NonZT_10cm", "C6b_NonZT_10cm_FlatDip", "C2_NonZT_20cm"):
            for grp_nm, nr_flt in [("ALL_INTRA", fills_df["node_rule"] != "B0_0925_OpenDirect"), ("DIP_L1_L5", fills_df["node_rule"].str.startswith("L")), ("CONFIRM_E1_E4", fills_df["node_rule"].str.startswith("E"))]:
                sb = fills_df[fills_df[pl] & nr_flt & (fills_df["exit_rule"] == "X2_T1_1030") & (fills_df["sig_hhmm"].between(hh_lo, hh_hi))]
                clock_rows.append({
                    "clock": lbl, "pool": pl, "track": grp_nm, "n": len(sb),
                    "wr%": round(float((sb["net_ret_080"] > 0).mean() * 100.0), 1) if len(sb) else np.nan,
                    "avg80%": round(float(sb["net_ret_080"].mean() * 100.0), 2) if len(sb) else np.nan,
                    "paired_d80_pp": round(float(sb["paired_d80"].mean() * 100.0), 2) if len(sb) else np.nan,
                })
    pd.DataFrame(clock_rows).to_csv(wd.OUT_DIR / "clock_slices_audit.csv", index=False)

    _, _, px_maps = wd.load_sfc_pit_for_codes(set(m["c6"]))
    bars, _ = wd.load_clean_laiwuying_5m(px_maps)
    scan_c0 = m[m["C0_AllQueue"]].copy()
    c0_m = scan_c0["C0_AllQueue"]
    scan_c0["t1_comp_score"] = (
        scan_c0["t1_ret_20d"].where(c0_m).groupby(scan_c0["date"]).rank(pct=True).fillna(0.0)
        + scan_c0["t1_amt_ratio_20d"].where(c0_m).groupby(scan_c0["date"]).rank(pct=True).fillna(0.0)
    )
    pert_rows = []
    for excl_b0, vm, rth in [(False, 1.5, -0.03), (True, 1.5, -0.03), (True, 1.2, -0.03), (True, 2.0, -0.03), (True, 1.5, -0.04), (False, 1.2, -0.04)]:
        pert_rows.extend(_eval_node_variant(scan_c0, bars, stk, cal_slices, "L3_PanicReversalBar", {"excl_bar0_l3": int(excl_b0), "l3_vm": vm, "l3_ret": rth}, "X4_T3Close"))
    for e2_cap in (0.06, 0.08, 0.10):
        pert_rows.extend(_eval_node_variant(scan_c0, bars, stk, cal_slices, "E2_MidAM_1040_Break", {"e2_hi": e2_cap}, "X2_T1_1030"))
    pdf = pd.DataFrame(pert_rows)
    pdf.to_csv(wd.OUT_DIR / "neighborhood_perturbation.csv", index=False)
    print(f"[Step 2B DONE in {time.time()-t0:.1f}s] max_recalc_diff={pd.DataFrame(ext_rows)['raw_recalc_diff'].max()}")
    print("\n=== CLOCK SLICES (0935 / 1040 / 1345) ===")
    print(pd.DataFrame(clock_rows).to_string(index=False))
    print("\n=== PERTURBATION (C2 & C4a) ===")
    print(pdf[pdf["pool"] != "C0_AllQueue"].to_string(index=False))


if __name__ == "__main__":
    main()
