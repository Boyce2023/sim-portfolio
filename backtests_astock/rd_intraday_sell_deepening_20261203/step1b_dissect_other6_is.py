#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_dissect_other6_is.py
Strictly IS (<= 2024-12-31) forensic intraday 5m anatomy for:
  20cm, high, 1to2, 2to3, 4to5, fangong (Tape17 legs).
Zero OOS peeking. Zero yfinance (D12).
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import step0_audit_baseline_and_coverage as s0  # noqa: E402


def _inspect_intraday_features(c6: str, dt: str, b_adj: float, dc: dict, b5m: dict) -> dict:
    k = dc["d2i"][dt]
    pc = float(dc["pac"][k] / dc["adjf"][k])
    adjf_k = float(dc["adjf"][k])
    op = float(dc["open_raw"][k])
    hi = float(dc["high_raw"][k])
    lo = float(dc["low_raw"][k])
    cl = float(dc["close_raw"][k])
    zt = float(dc["zt_px"][k])
    arr = b5m.get((c6, dt))
    info = {
        "op_pct": (op / pc - 1.0) * 100.0 if pc > 0 else 0.0,
        "hi_pct": (hi / pc - 1.0) * 100.0 if pc > 0 else 0.0,
        "lo_pct": (lo / pc - 1.0) * 100.0 if pc > 0 else 0.0,
        "cl_pct": (cl / pc - 1.0) * 100.0 if pc > 0 else 0.0,
        "cl_vs_buy": (cl * adjf_k / b_adj - 1.0) * 100.0 if b_adj > 0 else 0.0,
        "hi_vs_buy": (hi * adjf_k / b_adj - 1.0) * 100.0 if b_adj > 0 else 0.0,
        "is_zt": bool(dc["is_zt"][k]),
        "is_dt": bool(dc["is_ldt"][k]),
    }
    if arr is not None and len(arr) > 0:
        cv = np.cumsum(arr[:, 5])
        ca = np.cumsum(arr[:, 6])
        vw = np.where(cv > 0, ca / cv, arr[:, 4])
        # Peak time and morning peak
        idx_hi = int(np.argmax(arr[:, 2]))
        info["pk_hh"] = int(arr[idx_hi, 0])
        am_mask = arr[:, 0] <= 1130
        am_hi = float(np.max(arr[am_mask, 2])) if am_mask.any() else op
        info["am_hi_pct"] = (am_hi / pc - 1.0) * 100.0 if pc > 0 else 0.0
        for hh in (1000, 1030, 1130, 1345, 1430):
            m = arr[:, 0] == hh
            if m.any():
                c_hh = float(arr[m, 4][0])
                v_hh = float(vw[m][0])
                info[f"c{hh}_pct"] = (c_hh / pc - 1.0) * 100.0 if pc > 0 else 0.0
                info[f"c{hh}_vs_vw"] = (c_hh / v_hh - 1.0) * 100.0 if v_hh > 0 else 0.0
        # Count board breaks
        reopen = 0
        was_zt = False
        for row5 in arr:
            if row5[2] >= zt - 0.01 and row5[4] >= zt - 0.01:
                was_zt = True
            elif was_zt and row5[4] < zt - 0.01:
                reopen += 1
                was_zt = False
        info["reopen"] = reopen
    return info


def main() -> None:
    v23_base = pickle.load(open(s0.TEN_CACHE / "v23_pools_full.pkl", "rb"))
    rd38 = pickle.load(open(s0.RD038_DIR / "_cache/rd038_master_cache.pkl", "rb"))
    feat_full = pickle.load(open(s0.V231_CACHE / "pit_features_full.pkl", "rb"))
    d_full = s0.e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    vp = s0.s4_v231.build_modified_v23_pools(
        v23_base, rd38, feat_full, d_full,
        mode_20="filter_puresort", mode_hi="dual_m1bonus", use_fg_5f=True, fees=("030",),
    )
    blk = vp["pools_by_fee"]["030"]
    p6 = blk["pool6"]

    all_codes = set(p6["code6"]) | set(blk["ep45"]["code6"])
    for lj in blk["fangong"]["legs_json"]:
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))

    rom, dbc = s0.build_raw_open_and_daily(d_full, all_codes)
    b5m = s0.load_intraday_indexes(all_codes, rom)["b5m_full"]

    # Map 20cm exit_reason from rd38["pools_ext"]["20cm"]
    df20_raw = rd38["pools_ext"]["20cm"].copy()
    df20_raw["c6"] = df20_raw["code"].astype(str).str.zfill(6)
    df20_raw["bd"] = df20_raw["buy_date"].astype(str).str[:10]
    rsn20_map = dict(zip(zip(df20_raw["bd"], df20_raw["c6"]), df20_raw["exit_reason"].astype(str)))

    for st, pdf in [
        ("20cm", p6[p6["strategy"] == "20cm"]),
        ("high", p6[p6["strategy"] == "high"]),
        ("1to2", p6[p6["strategy"] == "1to2"]),
        ("2to3", p6[p6["strategy"] == "2to3"]),
        ("4to5", blk["ep45"]),
    ]:
        is_sub = pdf[pdf["buy_date"] <= "2024-12-31"].copy().reset_index(drop=True)
        print(f"\n================ {st.upper()} IS (<=2024-12-31, n={len(is_sub)}) ================")
        rows = []
        for r in is_sub.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            dc = dbc[c6]
            bi, ei = dc["d2i"][r.buy_date], dc["d2i"][r.exit_date]
            if r.buy_hhmm <= 925:
                b_adj = float(dc["ao"][bi])
            elif r.exit_hhmm == 1500:
                b_adj = float(dc["ac"][ei]) * 0.997 / max(1e-6, 1.0 + r.net_ret)
            elif r.exit_hhmm == 925:
                b_adj = float(dc["ao"][ei]) * 0.997 / max(1e-6, 1.0 + r.net_ret)
            else:
                b_adj = float(dc["ac"][bi])
            pk = (float(np.max(dc["ah"][bi + 1 : ei + 1])) / b_adj * 0.997 - 1.0) * 100.0
            b0_zt = bool(dc["is_zt"][bi])
            # Inspect T+1 (bi+1) and exit_date (ei) intraday features
            f_t1 = _inspect_intraday_features(c6, dc["dates"][bi + 1], b_adj, dc, b5m)
            f_ed = _inspect_intraday_features(c6, r.exit_date, b_adj, dc, b5m) if ei > bi + 1 else f_t1
            rsn = rsn20_map.get((r.buy_date, c6), f"eh_{r.exit_hhmm}") if st == "20cm" else f"eh_{r.exit_hhmm}"
            rows.append({
                "bd": r.buy_date, "ed": r.exit_date, "c6": c6, "nm": r.name, "rsn": rsn,
                "b0zt": int(b0_zt), "hb": ei - bi, "ret": round(r.net_ret * 100, 2),
                "pk": round(pk, 2), "gb": round(pk - r.net_ret * 100, 2),
                "t1_op": round(f_t1["op_pct"], 1), "t1_hi": round(f_t1["hi_pct"], 1),
                "t1_cl": round(f_t1["cl_pct"], 1), "t1_1030": round(f_t1.get("c1030_pct", 0), 1),
                "t1_1345": round(f_t1.get("c1345_pct", 0), 1), "t1_vw35": round(f_t1.get("c1345_vs_vw", 0), 1),
                "ed_hi": round(f_ed["hi_pct"], 1), "ed_cl": round(f_ed["cl_pct"], 1),
                "ed_1345": round(f_ed.get("c1345_pct", 0), 1), "ed_vw35": round(f_ed.get("c1345_vs_vw", 0), 1),
                "ed_pk_hh": f_ed.get("pk_hh", 0),
            })
        df_s = pd.DataFrame(rows)
        # Print grouped summary by rsn / b0zt
        for (rsn, b0z), g in df_s.groupby(["rsn", "b0zt"]):
            print(f"  [{rsn:18s} b0zt={b0z}] n={len(g):2d} wr={(g['ret']>0).mean()*100:5.1f}% mean={g['ret'].mean():+6.2f}% pk={g['pk'].mean():+6.2f}% gb={g['gb'].mean():5.2f}pp")
        # Print worst 10 & biggest giveback 10
        bad = df_s[(df_s["ret"] < 0) | (df_s["gb"] >= 5.0)].sort_values("ret").head(18)
        if not bad.empty:
            print("  Worst / Big-Giveback IS rows:")
            print(bad[["bd", "c6", "nm", "rsn", "b0zt", "hb", "ret", "pk", "gb", "t1_op", "t1_hi", "t1_1030", "t1_1345", "t1_vw35", "t1_cl", "ed_pk_hh"]].to_string(index=False))

    # Fangong IS legs
    print("\n================ FANGONG IS (<=2024-12-31, 14 waves) ================")
    fg_rows = []
    for r in blk["fangong"][blk["fangong"]["buy_date"] <= "2024-12-31"].itertuples(index=False):
        dc_b = None
        for lg in json.loads(r.legs_json):
            c6 = str(lg["code6"]).zfill(6)
            dc = dbc[c6]
            bi, ei = dc["d2i"][r.buy_date], dc["d2i"][lg["exit_date"]]
            b_adj = float(lg["p_in"])
            pk = (float(np.max(dc["ah"][bi + 1 : ei + 1])) / b_adj * 0.997 - 1.0) * 100.0
            tr = (float(np.min(dc["al"][bi + 1 : ei + 1])) / b_adj * 0.997 - 1.0) * 100.0
            # Find which day k achieved peak
            rel_d = [((float(dc["ah"][k]) / b_adj - 1) * 100, (float(dc["ac"][k]) / b_adj - 1) * 100) for k in range(bi, ei + 1)]
            pk_day = int(np.argmax([x[0] for x in rel_d]))
            fg_rows.append({
                "bd": r.buy_date, "c6": c6, "nm": lg["name"], "hb": ei - bi,
                "ret": round(float(lg["net_ret"]) * 100, 2), "pk": round(pk, 2), "tr": round(tr, 2),
                "gb": round(pk - float(lg["net_ret"]) * 100, 2), "pk_day": pk_day,
                "d1_cl": round(rel_d[1][1], 1) if len(rel_d) > 1 else 0.0,
                "d2_cl": round(rel_d[2][1], 1) if len(rel_d) > 2 else 0.0,
                "d3_cl": round(rel_d[3][1], 1) if len(rel_d) > 3 else 0.0,
            })
    fg_df = pd.DataFrame(fg_rows)
    print(f"  IS legs n={len(fg_df)}, wr={(fg_df['ret']>0).mean()*100:.1f}%, mean={fg_df['ret'].mean():+.2f}%, pk={fg_df['pk'].mean():+.2f}%, gb={fg_df['gb'].mean():.2f}pp")
    print("  Peak day distribution (0=buy_day, 1=T+1..5=T+5):", fg_df["pk_day"].value_counts().sort_index().to_dict())
    print("  Top givebacks (>=8pp) & losers:")
    print(fg_df[(fg_df["ret"] < 0) | (fg_df["gb"] >= 8.0)].sort_values("gb", ascending=False).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
