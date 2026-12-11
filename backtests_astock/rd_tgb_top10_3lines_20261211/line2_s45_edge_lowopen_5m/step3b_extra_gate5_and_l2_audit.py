#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_extra_gate5_and_l2_audit.py — Extra Gate 5 checks on E2a/E6b_UNB + L2 warehouse bias check."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent.parent
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
for _p in (CUR, JW_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _jw_assembler as jwa  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _l2_common as lc  # noqa: E402
import _l2_signals_and_exits as lse  # noqa: E402
import step3_gate5_and_overfit_audit as s3  # noqa: E402


def main() -> None:
    s1 = pickle.load(open(lc.OUT_DIR / "step1_cache.pkl", "rb"))
    s2 = pickle.load(open(lc.OUT_DIR / "step2_results.pkl", "rb"))
    tdf = s2["trades_df"]

    # 1) Check exact warehouse origin of E6b_20cm_L2_Edge_UNB D1_DropFromOpen_3pct trades
    sub_l2 = tdf[(tdf["leg"] == "E6b_20cm_L2_Edge_UNB") & (tdf["entry_rule"] == "D1_DropFromOpen_3pct") & (tdf["exit_rule"] == "X2_T1_1030")].copy()
    w2_k = set(zip(pd.read_parquet(lc.W2_LOW_PQ, columns=["c6"])["c6"].astype(str).str.zfill(6), pd.read_parquet(lc.W2_LOW_PQ, columns=["date"])["date"].astype(str).str[:10]))
    m5_k = set(zip(pd.read_parquet(lc.MAIN_5M_PQ, columns=["c6"])["c6"].astype(str).str.zfill(6), pd.read_parquet(lc.MAIN_5M_PQ, columns=["date"])["date"].astype(str).str[:10]))
    extra_map = {}
    for ep in lc.EXTRA_UNB_PQS:
        if ep.exists():
            d = pd.read_parquet(ep, columns=["c6", "date"]).drop_duplicates()
            extra_map[ep.name] = set(zip(d["c6"].astype(str).str.zfill(6), d["date"].astype(str).str[:10]))
    srcs = []
    for r in sub_l2.itertuples(index=False):
        k = (str(r.code6).zfill(6), str(r.buy_date)[:10])
        if k in w2_k: srcs.append("w2_s45")
        elif k in m5_k: srcs.append("main_5m")
        else:
            hit = [fn for fn, ks in extra_map.items() if k in ks]
            srcs.append(hit[0] if hit else "other")
    sub_l2["src_wh"] = srcs
    print("E6b D1_DropFromOpen_3pct source breakdown:")
    print(sub_l2.groupby("src_wh")["net_ret_080"].agg(["count", "mean", lambda s: (s > 0).mean()]).to_string())

    # 2) Perturbation of E6b_20cm_L2_Edge_UNB (D1_Drop_thr: -2%/-3%/-4%) & E2a score thr (75/80/85)
    sfc_idx = lc.load_sfc_index()
    need_c6 = {str(r.code6).zfill(6) for df in s1["pools"].values() for r in df.itertuples(index=False)}
    wh = lc.load_5m_warehouses(sfc_idx["open_map"], sfc_idx["close_map"], need_c6=need_c6)
    bars_unb = {**wh["w2m5"], **wh["sub2"], **wh["extra_unb"]}
    stk_map = sfc_idx["stk"]

    pert_extra = []
    df_l2 = s1["pools"]["E6b_20cm_L2_Edge_Sc65"]
    sub_p = df_l2[df_l2["pit_a1_a4_ok"].astype(bool)]
    for val, lbl in [(-0.02, "-2.0%"), (-0.03, "-3.0%_base"), (-0.04, "-4.0%")]:
        tr_rows = []
        for r in sub_p.itertuples(index=False):
            c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
            arr = bars_unb.get((c6, bd))
            if arr is None or c6 not in stk_map: continue
            opx, pc = float(r.open_px), float(r.pre_close)
            cl, op, hh = arr[:, 4], arr[:, 1], arr[:, 0]
            dt_c = lse.calc_dt_px(pc, True) + 0.005
            ht = next((t for t in range(47) if 935 <= int(hh[t]) <= 1450 and float(cl[t]) <= opx * (1.0 + val) and float(cl[t]) > dt_c), None)
            if ht is None: continue
            o1 = float(op[ht + 1])
            if o1 <= dt_c or o1 >= lse.calc_zt_px(pc, True) - 0.005: continue
            ex = lse.sim_4_exits(stk_map[c6], c6, bd, o1, bars_unb)["X2_T1_1030"]
            tr_rows.append({"buy_date": bd, "code6": c6, "buy_hhmm": int(hh[ht + 1]), "score": float(r.score), "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]), "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "vs_open_pct": o1/opx-1, "t0_c_to_ex80": ex["t0_c_to_ex80"], "t1_5m_used": ex["t1_5m_used"], "mtm_080": ex["mtm_080"], "mtm_120": ex["mtm_120"]})
        dt_df = pd.DataFrame(tr_rows)
        rec = {"leg": "E6b_20cm_L2_Edge_UNB", "param": "D1_Drop_thr_X2", "val": lbl}
        for sp_lbl, lo_d, hi_d in lc.SPLITS_A + [("ALL", "2021-01-01", "2026-12-10")]:
            m = lse.calc_d15_split_metrics(dt_df, {}, {}, sfc_idx["cal_all"], sfc_idx["hs300_map"], lo_d, hi_d)
            rec[f"{sp_lbl}_n"], rec[f"{sp_lbl}_wr%"], rec[f"{sp_lbl}_avg80%"], rec[f"{sp_lbl}_slot80x"] = m["n"], m["wr%"], m["avg80%"], m["slot_80x"]
        pert_extra.append(rec)

    # Check E2b (AllSc) N2_Push3_VWAP + X2_T1_1030 across score thresholds 70 / 75 / 80 / 85
    df_23 = s1["pools"]["E2b_2to3_OutWin_OpLe3_AllSc"]
    for sthr in (70.0, 75.0, 80.0, 85.0):
        sub_23 = df_23[df_23["pit_a1_a4_ok"].astype(bool) & (df_23["score"] >= sthr)]
        tr_rows = []
        for r in sub_23.itertuples(index=False):
            c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
            arr = bars_unb.get((c6, bd))
            if arr is None or c6 not in stk_map: continue
            hits = lse.eval_entries_causal(arr, float(r.pre_close), float(r.open_px), False)
            info = hits.get("N2_Push3_VWAP")
            if not info or info["status"] != "FILL": continue
            ex = lse.sim_4_exits(stk_map[c6], c6, bd, float(info["buy_px"]), bars_unb)["X2_T1_1030"]
            tr_rows.append({"buy_date": bd, "code6": c6, "buy_hhmm": int(info["buy_hhmm"]), "score": float(r.score), "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]), "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"], "vs_open_pct": info["buy_px"]/r.open_px-1, "t0_c_to_ex80": ex["t0_c_to_ex80"], "t1_5m_used": ex["t1_5m_used"], "mtm_080": ex["mtm_080"], "mtm_120": ex["mtm_120"]})
        dt_df = pd.DataFrame(tr_rows)
        rec = {"leg": "E2b_2to3_OutWin_OpLe3", "param": "score_thr_N2_X2", "val": f">={int(sthr)}"}
        for sp_lbl, lo_d, hi_d in lc.SPLITS_A + [("ALL", "2021-01-01", "2026-12-10")]:
            m = lse.calc_d15_split_metrics(dt_df, {}, {}, sfc_idx["cal_all"], sfc_idx["hs300_map"], lo_d, hi_d)
            rec[f"{sp_lbl}_n"], rec[f"{sp_lbl}_wr%"], rec[f"{sp_lbl}_avg80%"], rec[f"{sp_lbl}_slot80x"] = m["n"], m["wr%"], m["avg80%"], m["slot_80x"]
        pert_extra.append(rec)

    pe_df = pd.DataFrame(pert_extra)
    print("\n=== EXTRA PERTURBATION (E6b UNB & E2b score cliff) ===")
    print(pe_df.to_string(index=False))

    # 3) Run Gate 5 specifically for E2a_2to3_N2_X2 and E6b_20cm_L2_UNB_D1_X2 and E6b_20cm_L2_UNB_D1_X4
    base = jwa.load_joint_base()
    rp = base["raw_pit"]
    b2_nar, b3_nar = jwa.assemble_joint_dfs(base, s3.LIST1_FLAGS, set(), sh_cb_mode="CB_thresh5_preW1")
    rk2, rk3 = s3._make_gate5_rk(base["pm_h"], base["sp_h"]), s3._make_gate5_rk(base["pm_l"], base["sp_l"])
    base_r2 = fe.run_daybyday_forward_mirror(base["assets"], b2_nar, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    base_r3 = fe.run_daybyday_forward_mirror(base["assets"], b3_nar, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    busy2 = s3._busy_dates(b2_nar, base_r2["tdf"], base["cal_h"], base["prev_all"], base["zdjk_fn"], False, False, rp["mkt_amt_t"])
    busy3 = s3._busy_dates(b3_nar, base_r3["tdf"], base["cal_l"], base["prev_all"], base["zdjk_fn"], True, True, rp["mkt_amt_t"])

    extra_specs = [
        ("G5_E2a_2to3_N2_X2_1030", [("E2a_2to3_OutWin_OpLe3_Sc80", "N2_Push3_VWAP", "X2_T1_1030")], True),
        ("G5_E6b_L2_UNB_D1_X2_1030", [("E6b_20cm_L2_Edge_UNB", "D1_DropFromOpen_3pct", "X2_T1_1030")], True),
        ("G5_E6b_L2_UNB_D1_X4_ZTRide", [("E6b_20cm_L2_Edge_UNB", "D1_DropFromOpen_3pct", "X4_ZTRide_ElseT1Cut")], True),
        ("G5_E2a_Plus_E6b_UNB", [("E2a_2to3_OutWin_OpLe3_Sc80", "N2_Push3_VWAP", "X2_T1_1030"), ("E6b_20cm_L2_Edge_UNB", "D1_DropFromOpen_3pct", "X2_T1_1030")], True),
    ]
    ex_g5 = []
    for tag, rules, emp in extra_specs:
        df_i = s3._to_gate5_rows(tdf, rules, {})
        row = s3._eval_gate5(tag, base, b2_nar, b3_nar, base_r2["tdf"], base_r3["tdf"], busy2, busy3, df_i, emp)
        ex_g5.append(row)
        print(f"  [{tag:28s}] M2={row['m2_80x']}x(in={row['m2_in']},120x={row['m2_120x']},MDD={row['m2_mdd%']}%) | M3={row['m3_80x']}x(in={row['m3_in']},120x={row['m3_120x']},MDD={row['m3_mdd%']}%) | 26OOS={row['o26_80x']}x(in={row['o26_in']})", flush=True)

    # Append to CSVs and JSON
    g5_all = pd.concat([pd.read_csv(lc.OUT_DIR / "gate5_multiwatch_results.csv"), pd.DataFrame(ex_g5)], ignore_index=True)
    g5_all.to_csv(lc.OUT_DIR / "gate5_multiwatch_results.csv", index=False)
    pert_all = pd.concat([pd.read_csv(lc.OUT_DIR / "perturbation_audit.csv"), pe_df], ignore_index=True)
    pert_all.to_csv(lc.OUT_DIR / "perturbation_audit.csv", index=False)
    obj = json.loads((lc.OUT_DIR / "s45_edge_5m_metrics.json").read_text(encoding="utf-8"))
    obj["gate5_multiwatch"] = g5_all.to_dict("records")
    obj["perturbation_audit"] = pert_all.to_dict("records")
    obj["e6b_unb_source_breakdown"] = sub_l2.groupby("src_wh")["net_ret_080"].agg(["count", "mean"]).reset_index().to_dict("records")
    (lc.OUT_DIR / "s45_edge_5m_metrics.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
