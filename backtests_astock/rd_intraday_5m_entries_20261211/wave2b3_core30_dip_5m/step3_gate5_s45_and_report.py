#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_s45_and_report.py — Run Gate 5 S4.5 empty-day injection and export Wave 2B-3 JSON."""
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

import _w2b3_data as wd  # noqa: E402
import _w2b3_gate5 as wg  # noqa: E402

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
        ("G5_1_D2b_L3_X4_T2C", ("D2b_Pullback_Amt30", "L3_PanicReversalBar", "X4_T2Close"), True),
        ("G5_2_D4d_L3_X6_Asym", ("D4d_Core30_Breadth_lt35", "L3_PanicReversalBar", "X6_Asym_T1Cut_T3Ride"), True),
        ("G5_3_D4d_L3_X1_T1O", ("D4d_Core30_Breadth_lt35", "L3_PanicReversalBar", "X1_T1Open"), True),
        ("G5_4_D4d_L1_X2_1030", ("D4d_Core30_Breadth_lt35", "L1_DropFromOpen_3pct", "X2_T1_1030"), True),
        ("G5_5_D4d_L7_X5_T3C", ("D4d_Core30_Breadth_lt35", "L7_TailPanic_1430_1445", "X5_T3Close"), True),
        ("G5_6_D0_L7_X2_1030", ("D0_AllCore30", "L7_TailPanic_1430_1445", "X2_T1_1030"), True),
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

    d15_df = pd.read_csv(wd.OUT_DIR / "full_d15_matrix.csv")
    paired_df = pd.read_csv(wd.OUT_DIR / "paired_exit_summary.csv")
    pert_df = pd.read_csv(wd.OUT_DIR / "l3_neighborhood_perturbation.csv")
    ext_df = pd.read_csv(wd.OUT_DIR / "extreme_top5_audit.csv")
    yr_df = pd.read_csv(wd.OUT_DIR / "gate0_yearly_coverage.csv")

    out_json = {
        "verdict": "FAIL",
        "reason": "0/780 core30 dip configurations pass 3-period D15 stability (IS 21-23 / VAL 24-25 / OOS 26 + 21-24 / 25). Buying intraday -1.0% to -5.4% cheaper than 09:25 beats same-day open by +1.0pp to +5.3pp, yet suffers severe adverse selection (post-dip overnight/T+1 bleed yields -0.31% to -2.19% net avg80 per trade on all n>=50 rules). Only two tiny-n L3 configs (n=12, n=26) scrape >1.0x overall and both fail cross-period consistency and neighborhood perturbation.",
        "gate0": gate0,
        "gate0_yearly": yr_df.to_dict("records"),
        "paired_exit_summary": paired_df.to_dict("records"),
        "top15_all_period": d15_df[(d15_df["epoch"] == "ALL") & (~d15_df["node_rule"].isin(["B0_0925_OpenDirect", "C1_ChasePop"]))].sort_values("s1_80x", ascending=False).head(15).replace({np.nan: None}).to_dict("records"),
        "l3_perturbation": pert_df.replace({np.nan: None}).to_dict("records"),
        "extreme_top5_audit": ext_df.replace({np.nan: None}).to_dict("records"),
        "gate5_s45_results": g5_rows,
    }
    (wd.OUT_DIR / "wave2b3_core30_dip_5m_metrics.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
