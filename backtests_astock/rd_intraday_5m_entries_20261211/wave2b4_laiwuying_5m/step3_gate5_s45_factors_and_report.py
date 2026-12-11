#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_s45_factors_and_report.py — Run Gate 5 (Line 1), S4.5 Line 2/3, and export JSON."""
from __future__ import annotations

import json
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

import _w2b4_data as wd  # noqa: E402
import _w2b4_gate5 as wg  # noqa: E402
import _w2b4_s45_runner as wsr  # noqa: E402

if str(wd.JW_DIR) not in sys.path:
    sys.path.insert(0, str(wd.JW_DIR))
import _jw_assembler as jwa  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402


def main() -> None:
    t0 = time.time()
    print("[Step 3] Loading step1_cache & _cache_joint...", flush=True)
    pkg = pickle.load(open(wd.OUT_DIR / "step1_cache.pkl", "rb"))
    fills_df: pd.DataFrame = pkg["fills_df"]
    stk = pkg["stk"]
    gate0 = pkg["gate0"]

    base = jwa.load_joint_base()
    rp = base["raw_pit"]
    b2_nar, b3_nar = jwa.assemble_joint_dfs(base, wg.LIST1_FLAGS, set(), sh_cb_mode="CB_thresh5_preW1")
    rk2 = wg.make_gate5_rk(base["pm_h"], base["sp_h"])
    rk3 = wg.make_gate5_rk(base["pm_l"], base["sp_l"])
    base_r2 = fe.run_daybyday_forward_mirror(base["assets"], b2_nar, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    base_r3 = fe.run_daybyday_forward_mirror(base["assets"], b3_nar, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    busy2 = wg.s45_busy_dates(b2_nar, base_r2["tdf"], base["cal_h"], base["prev_all"], base["zdjk_fn"], False, False, rp["mkt_amt_t"])
    busy3 = wg.s45_busy_dates(b3_nar, base_r3["tdf"], base["cal_l"], base["prev_all"], base["zdjk_fn"], True, True, rp["mkt_amt_t"])

    specs = [
        ("00_List1_Narrow_BASE", None, True),
        ("G5_1_C2_L3_X4_T3C", ("C2_NonZT_20cm", "L3_PanicReversalBar", "X4_T3Close"), True),
        ("G5_2_C2_L3_X3_T1C", ("C2_NonZT_20cm", "L3_PanicReversalBar", "X3_T1Close"), True),
        ("G5_3_C4a_E2_X2_1030", ("C4a_LHB_YouziPos", "E2_MidAM_1040_Break", "X2_T1_1030"), True),
        ("G5_4_C6b_L4_MA5_X2", ("C6b_NonZT_10cm_FlatDip", "L4_Touch_PIT_MA5", "X2_T1_1030"), True),
        ("G5_5_C6b_E1_Red_X2", ("C6b_NonZT_10cm_FlatDip", "E1_DipOpen_TurnRedVWAP", "X2_T1_1030"), True),
        ("G5_6_C0_L1_25_X2", ("C0_AllQueue", "L1_DropFromOpen_2_5pct", "X2_T1_1030"), True),
    ]

    g5_rows = []
    for tag, cfg, emp in specs:
        if cfg is None:
            df_i = pd.DataFrame()
        else:
            pl, nr, xr = cfg
            sub = fills_df[fills_df[pl] & (fills_df["node_rule"] == nr) & (fills_df["exit_rule"] == xr)].copy()
            sub = sub.sort_values(["buy_date", "buy_hhmm", "score", "c6"], ascending=[True, True, False, True])
            df_i = wg.to_gate5_rows(sub, stk, tag)
        row = wg.eval_gate5_scenario(tag, base, b2_nar, b3_nar, base_r2, base_r3, busy2, busy3, df_i, empty_only=emp)
        g5_rows.append(row)
        print(f"  [{tag:22s}] M2={row['m2_80x']}x (in={row['m2_in']},stCasc={row['m2_stCasc']}x,MDD={row['m2_mdd%']}%) | M3={row['m3_80x']}x (in={row['m3_in']},stCasc={row['m3_stCasc']}x,MDD={row['m3_mdd%']}%) | 26OOS={row['o26_80x']}x (in={row['o26_in']})", flush=True)
    pd.DataFrame(g5_rows).to_csv(wd.OUT_DIR / "gate5_s45_results.csv", index=False)

    print("\n[Step 3B] Running S4.5 Line 2 (Filter/Weight) & Line 3 (n1_open<-1% Exit Replace)...", flush=True)
    s45_res = wsr.run_line2_and_line3(base, b2_nar, b3_nar, base_r2, base_r3)
    s45_res["buckets"].to_csv(wd.OUT_DIR / "s45_factor_buckets.csv", index=False)
    s45_res["line2_port"].to_csv(wd.OUT_DIR / "s45_line2_filter_weight.csv", index=False)
    s45_res["line3_trades"].to_csv(wd.OUT_DIR / "s45_line3_paired_trades.csv", index=False)
    s45_res["line3_port"].to_csv(wd.OUT_DIR / "s45_line3_exit_replace_port.csv", index=False)

    print("\n=== LINE 2 S4.5 FILTER / WEIGHT PORTFOLIO RESULTS ===")
    print(s45_res["line2_port"].to_string(index=False))
    print("\n=== LINE 3 S4.5 PAIRED TRADE CUT AUDIT ===")
    print(s45_res["line3_trades"].to_string(index=False))
    print("\n=== LINE 3 S4.5 PORTFOLIO EXIT REPLACEMENT ===")
    print(s45_res["line3_port"].to_string(index=False))

    d15_df = pd.read_csv(wd.OUT_DIR / "full_d15_matrix.csv")
    paired_df = pd.read_csv(wd.OUT_DIR / "paired_exit_summary.csv")
    pert_df = pd.read_csv(wd.OUT_DIR / "neighborhood_perturbation.csv")
    ext_df = pd.read_csv(wd.OUT_DIR / "extreme_top5_audit.csv")
    clk_df = pd.read_csv(wd.OUT_DIR / "clock_slices_audit.csv")
    yr_df = pd.read_csv(wd.OUT_DIR / "gate0_yearly_coverage.csv")

    out_json = {
        "verdict_new_strategy": "FAIL",
        "reason_new_strategy": "0/780 intraday configurations (13 sub-pools x 10 nodes x 6 exits) reach >1.0x across ALL 2021-2026 or pass 3-period D15 stability (IS 21-23 / VAL 24-25 / OOS 26 + 21-24 / 25). Max ALL 1-slot 80bps NAV is 0.1508x. Contrarian dip nodes buy -1.9% to -4.3% cheaper than 09:25 open but suffer post-dip overnight/T+1 bleed (-1.2% to -1.9%), while confirmation nodes buy +3.0% to +8.8% more expensive than 09:25 and still bleed -1.3% to -1.9% post-close.",
        "gate0": gate0,
        "gate0_yearly": yr_df.to_dict("records"),
        "paired_exit_summary": paired_df.to_dict("records"),
        "top20_all_period": d15_df[(d15_df["epoch"] == "ALL") & (d15_df["node_rule"] != "B0_0925_OpenDirect")].sort_values("s1_80x", ascending=False).head(20).replace({np.nan: None}).to_dict("records"),
        "clock_slices": clk_df.replace({np.nan: None}).to_dict("records"),
        "perturbation": pert_df.replace({np.nan: None}).to_dict("records"),
        "extreme_top5_audit": ext_df.replace({np.nan: None}).to_dict("records"),
        "gate5_s45_results": g5_rows,
        "s45_line2_filter_weight": s45_res["line2_port"].replace({np.nan: None}).to_dict("records"),
        "s45_line3_paired_trades": s45_res["line3_trades"].replace({np.nan: None}).to_dict("records"),
        "s45_line3_exit_replace_port": s45_res["line3_port"].replace({np.nan: None}).to_dict("records"),
    }
    (wd.OUT_DIR / "wave2b4_laiwuying_5m_metrics.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
