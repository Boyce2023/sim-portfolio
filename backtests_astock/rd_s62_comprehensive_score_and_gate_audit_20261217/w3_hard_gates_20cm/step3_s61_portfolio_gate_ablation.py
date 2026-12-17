#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s61_portfolio_gate_ablation.py — Dual-base (P0 + F_Joint) S6.1 single-slot LOO gate ablation + Luck-Strip."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w3_gate_lib import (
    OUT_DIR, RD_OH, RD_PREV, SD_L1, SD_L4, SIM, apply_f_joint, apply_l2_m30_on_dict, build_d20_and_risk_5y, p3,
)
from _w3_s61_helper import run_s61_one_variant, swap_20cm_leg
from _w3_single_leg_eval import select_l4_daily
from step2_single_leg_gate_ablation import _select_l2_daily


def _build_l4_variants(df_l4: pd.DataFrame) -> list[tuple[str, str, str, pd.DataFrame]]:
    sc0 = df_l4["score"].to_numpy(float)
    sc_nob1 = df_l4["score_no_b1"].to_numpy(float)
    sc_nof05 = sc0 - df_l4["f_sr_s45"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
    sc_nof08 = sc0 - df_l4["f_yz20_s45"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
    sc_nof58 = sc0 - (df_l4["f_sr_s45"].fillna(0.0) + df_l4["f_yz20_s45"].fillna(0.0)).to_numpy(float) / SD_L4 * 10.0

    g_f061 = df_l4["gate_f061"].to_numpy(bool)
    g_h16 = df_l4["gate_halt16"].to_numpy(bool)
    g_sw2 = df_l4["gate_sw2"].to_numpy(bool)
    g_ice = df_l4["gate_ice3"].to_numpy(bool)
    g_ov = df_l4["gate_ov"].to_numpy(bool)
    g_b2 = df_l4["gate_b2"].to_numpy(bool)
    g_a13 = (df_l4["gate_a1"] & df_l4["gate_a2"] & df_l4["gate_halt10"] & df_l4["gate_a3"]).to_numpy(bool)
    g_a4 = df_l4["gate_a4"].to_numpy(bool)
    g_tox = df_l4["gate_tox"].to_numpy(bool)
    g_op = df_l4["gate_open"].to_numpy(bool)
    sw2_v = df_l4["sw2_max_stk"].fillna(0.0).to_numpy(float)
    pm20 = df_l4["prev_mkt20_zt"].fillna(0).to_numpy(int)
    ice_v = df_l4["mkt_ice_3d_max"].fillna(0).to_numpy(int)

    base_m = g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op
    non_f061 = g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op

    defs = [
        ("L4_BASE_RECON", "Prod", base_m, sc0, "NO_PROMOTE"),
        ("L4_LOO_F061_DEL", "F061", non_f061, sc0, "NO_PROMOTE"),
        ("L4_F061_SOFT_M2", "F061", non_f061, sc0 - np.where(g_f061, 0.0, 2.0), "NO_PROMOTE"),
        ("L4_F061_SOFT_M4", "F061", non_f061, sc0 - np.where(g_f061, 0.0, 4.0), "NO_PROMOTE"),
        ("L4_F061_SOFT_M6", "F061", non_f061, sc0 - np.where(g_f061, 0.0, 6.0), "NO_PROMOTE"),
        ("L4_LOO_HALT16_DEL", "Halt16", g_f061 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_HALT16_PERT_12", "Halt16", (pm20 < 12) & g_f061 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_HALT16_PERT_20", "Halt16", (pm20 < 20) & g_f061 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_ICE3_DEL", "Ice3d", g_f061 & g_h16 & g_sw2 & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_ICE3_PERT_2", "Ice3d", (ice_v < 2) & g_f061 & g_h16 & g_sw2 & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_ICE3_PERT_4", "Ice3d", (ice_v < 4) & g_f061 & g_h16 & g_sw2 & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_SW2_DEL", "SW2", g_f061 & g_h16 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_SW2_SOFT_EQ4_M4", "SW2", (sw2_v < 5.0) & g_f061 & g_h16 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0 - np.where(sw2_v == 4.0, 4.0, 0.0), "NO_PROMOTE"),
        ("L4_LOO_OV_DEL", "Overseas", g_f061 & g_h16 & g_sw2 & g_ice & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_B1_DEL", "B1", base_m, sc_nob1, "NO_PROMOTE"),
        ("L4_LOO_B2_DEL", "B2", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_F05_SR_DEL", "F05_F08", base_m, sc_nof05, "NO_PROMOTE"),
        ("L4_LOO_F08_YZ20_DEL", "F05_F08", base_m, sc_nof08, "NO_PROMOTE"),
        ("L4_LOO_F05_F08_DEL", "F05_F08", base_m, sc_nof58, "NO_PROMOTE"),
        ("L4_S5_E02_ALLOW_PROMOTE", "S5_E02", base_m, sc0, "ALLOW_PROMOTE"),
        ("L4_LOO_S5_E02_DEL", "S5_E02", base_m, sc0, "DELETE"),
        ("L4_LOO_A1_A4_DEL", "A1_A4", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_A4_ONLY_DEL", "A1_A4", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_TOX90_DEL", "Tox90", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_op, sc0, "NO_PROMOTE"),
    ]
    return [("s_20cm_l4_v11", nm, sc, select_l4_daily(df_l4, m, s_v, e02)) for nm, sc, m, s_v, e02 in defs]


def _build_l2_variants(df_l2: pd.DataFrame, d20: dict[str, Any], cal_set: set[str]) -> list[tuple[str, str, str, pd.DataFrame]]:
    sc_pre = df_l2["score_pre_c2"].to_numpy(float)
    sc_out = df_l2["score"].to_numpy(float)
    c2_el = df_l2["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    sc_unfl = np.where((sc_pre >= 70.0) & c2_el, sc_pre - 5.0, sc_pre)
    inst = df_l2["inst_net_yi"].to_numpy(float)
    g_i08 = df_l2["gate_inst08"].to_numpy(bool)
    g_c2 = df_l2["gate_c2_fund8"].to_numpy(bool)
    fc = df_l2["fund_same_chg"].fillna(0.0).to_numpy(float)
    g_a = (df_l2["gate_a1"] & df_l2["gate_a2"] & df_l2["gate_halt10"] & df_l2["gate_a3"] & df_l2["gate_a4"]).to_numpy(bool)
    g_tox = df_l2["gate_tox"].to_numpy(bool)
    base_m = (sc_pre >= 70.0) & g_i08 & g_c2 & g_a

    defs = [
        ("L2_BASE_RECON", "Prod", base_m, sc_pre, sc_out, "M30"),
        ("L2_INST_GE_050", "Inst", (sc_pre >= 70.0) & (inst >= 0.50) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_INST_GE_030", "Inst", (sc_pre >= 70.0) & (inst >= 0.30) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_LOO_INST_DEL", "Inst", (sc_pre >= 70.0) & (inst >= 0.00) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_INST_GE_100", "Inst", (sc_pre >= 70.0) & (inst >= 1.00) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_LOO_C2_FUND8_DEL", "C2_Fund8", (sc_pre >= 70.0) & g_i08 & g_a, sc_pre, sc_out, "M30"),
        ("L2_C2_FUND8_SOFT_M6", "C2_Fund8", ((sc_pre - np.where(g_c2, 0.0, 6.0)) >= 70.0) & g_i08 & g_a, sc_pre - np.where(g_c2, 0.0, 6.0), sc_out - np.where(g_c2, 0.0, 6.0), "M30"),
        ("L2_C2_FUND8_SOFT_M8", "C2_Fund8", ((sc_pre - np.where(g_c2, 0.0, 8.0)) >= 70.0) & g_i08 & g_a, sc_pre - np.where(g_c2, 0.0, 8.0), sc_out - np.where(g_c2, 0.0, 8.0), "M30"),
        ("L2_C2_FUND_PERT_6", "C2_Fund8", (sc_pre >= 70.0) & g_i08 & (fc < 6.0) & g_a, sc_pre, sc_out, "M30"),
        ("L2_C2_FUND_PERT_10", "C2_Fund8", (sc_pre >= 70.0) & g_i08 & (fc < 10.0) & g_a, sc_pre, sc_out, "M30"),
        ("L2_C2_YIELD_UNFLOORED", "C2_Yield", (sc_unfl >= 70.0) & g_i08 & g_c2 & g_a, sc_pre, sc_unfl, "M30"),
        ("L2_LOO_C2_YIELD_DEL", "C2_Yield", base_m, sc_pre, sc_pre, "M30"),
        ("L2_LOO_M30_DEL", "L2_M30", base_m, sc_pre, sc_out, "SIMP2"),
        ("L2_M30_PERT_M225", "L2_M30", base_m, sc_pre, sc_out, "M30_-0.0225"),
        ("L2_M30_PERT_M375", "L2_M30", base_m, sc_pre, sc_out, "M30_-0.0375"),
        ("L2_LOO_A1_A4_DEL", "A1_A4", (sc_pre >= 70.0) & g_i08 & g_c2, sc_pre, sc_out, "M30"),
        ("L2_ADD_TOX90_VETO", "Tox90", base_m & g_tox, sc_pre, sc_out, "M30"),
    ]
    return [("s_20cm_l2_inst", nm, sc, _select_l2_daily(df_l2, m, sp, so, em, d20, cal_set)) for nm, sc, m, sp, so, em in defs]


def _build_l1_variants(df_l1: pd.DataFrame) -> list[tuple[str, str, str, pd.DataFrame]]:
    sc0 = df_l1["score"].to_numpy(float)
    sc_noyz = sc0 - df_l1["a_yz20"].fillna(0.0).to_numpy(float) / SD_L1 * 10.0
    g_sw2 = df_l1["gate_sw2"].to_numpy(bool)
    sw2_v = df_l1["sw2_max_stk"].fillna(0.0).to_numpy(float)
    g_ov_m3 = np.where(df_l1["buy_date"].to_numpy(str) >= "2025-01-01", df_l1["gate_ov"].to_numpy(bool), True)
    g_ov_all = df_l1["gate_ov"].to_numpy(bool)
    g_a = (df_l1["gate_a1"] & df_l1["gate_a2"] & df_l1["gate_halt10"] & df_l1["gate_a3"] & df_l1["gate_a4"]).to_numpy(bool)
    g_tox = df_l1["gate_tox"].to_numpy(bool)

    defs = [
        ("L1_BASE_RECON", "Prod", (sc0 >= 70.0) & g_sw2 & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_BASE_ALL_OV", "Overseas", (sc0 >= 70.0) & g_sw2 & g_ov_all & g_a & g_tox, sc0),
        ("L1_LOO_SW2_DEL", "SW2", (sc0 >= 70.0) & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_SW2_PERT_3", "SW2", (sc0 >= 70.0) & (sw2_v < 3.0) & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_SW2_PERT_5", "SW2", (sc0 >= 70.0) & (sw2_v < 5.0) & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_LOO_OV_DEL", "Overseas", (sc0 >= 70.0) & g_sw2 & g_a & g_tox, sc0),
        ("L1_LOO_A1_A4_DEL", "A1_A4", (sc0 >= 70.0) & g_sw2 & g_ov_m3 & g_tox, sc0),
        ("L1_LOO_TOX90_DEL", "Tox90", (sc0 >= 70.0) & g_sw2 & g_ov_m3 & g_a, sc0),
        ("L1_LOO_YZ20_PEN_DEL", "YZ20_0925", (sc_noyz >= 70.0) & g_sw2 & g_ov_m3 & g_a & g_tox, sc_noyz),
    ]
    out = []
    for nm, sc_lbl, m, sc_v in defs:
        sub = df_l1.loc[m].copy()
        sub["score"] = sc_v[m]
        sel = sub.sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort").drop_duplicates(["buy_date"], keep="first").reset_index(drop=True)
        out.append(("s_20cm_l1_lowopen", nm, sc_lbl, sel))
    return out


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(OUT_DIR / "_cache_w3_20cm_gates.pkl", "rb"))
    df_l4, df_l2, df_l1 = pack["df_l4"], pack["df_l2"], pack["df_l1"]
    cal_set = set(pack["all_dts"])
    d20, _, _, _, _ = build_d20_and_risk_5y()

    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    oh = pq.read_table(RD_OH / "s61_overhead_features_all.parquet").to_pandas()
    oh["buy_date"] = oh["buy_date"].astype(str).str[:10]
    oh["code6"] = oh["code6"].astype(str).str.zfill(6)
    fmap = {(r.strategy_id, r.buy_date, r.code6): r._asdict() for r in oh.itertuples(index=False)}

    cal_h, cal_l, cal_26 = [str(d) for d in s5["cal_h"]], [str(d) for d in s5["cal_l"]], [str(d) for d in s6["cal_2026"]]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    v2_p0, v3_p0, vext_p0 = pools["v2_plus_a"].copy(), pools["v3_plus_a"].copy(), pools["v3_ext"].copy()
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_m3 = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_m3, pools["t2_d4b_26"]], ignore_index=True)

    all_codes = (
        set(v2_p0["code6"]) | set(v3_p0["code6"]) | set(vext_p0["code6"]) | set(t2_ext["code6"])
        | set(df_l4["code6"]) | set(df_l2.loc[df_l2["score_pre_c2"] >= 65.0, "code6"]) | set(df_l1.loc[df_l1["score"] >= 65.0, "code6"])
    )
    for lj in pd.concat([v2_p0["legs_json"], v3_p0["legs_json"], vext_p0["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map({str(c).zfill(6) for c in all_codes}, min_date="2021-01-01")
    print(f"[Step3] stk_map loaded ({len(stk_map)} codes) in {time.time()-t0:.1f}s", flush=True)

    variants = _build_l4_variants(df_l4) + _build_l2_variants(df_l2, d20, cal_set) + _build_l1_variants(df_l1)

    all_rows, all_diffs = [], []
    for base_tag, is_fj in [("P0", False), ("F_Joint", True)]:
        v2_ref = apply_f_joint(v2_p0, fmap) if is_fj else v2_p0.copy()
        v3_ref = apply_f_joint(v3_p0, fmap) if is_fj else v3_p0.copy()
        ve_ref = apply_f_joint(vext_p0, fmap) if is_fj else vext_p0.copy()
        r2_ref = p3.run_s6_forward_mirror(v2_ref, t2_m3, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_ref = p3.run_s6_forward_mirror(v3_ref, t2_m3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        b_rows, _ = run_s61_one_variant(
            base_tag, "BASE", "Base", v2_ref, v3_ref, ve_ref, t2_m3, t2_ext, r2_ref, r3_ref,
            v2_ref, v3_ref, ve_ref, stk_map, rk_fn, cal_h, cal_l, cal_26, prev_all, hs300_map, zdjk_fn, mkt_amt_t,
        )
        all_rows.extend(b_rows)
        bm2 = next(r for r in b_rows if r["window"] == "M2_IS")
        bm3 = next(r for r in b_rows if r["window"] == "M3_OOS")
        bex = next(r for r in b_rows if r["window"] == "Ext26")
        print(f"[{base_tag} BASE] M2={bm2['nav120x']:.1f}x, M3={bm3['nav120x']:.1f}x, Ext26={bex['nav120x']:.1f}x", flush=True)

        for sid, vname, sc_lbl, df_leg in variants:
            v2_f = swap_20cm_leg(v2_ref, sid, df_leg, is_fj, cal_h[0], cal_h[-1])
            v3_f = swap_20cm_leg(v3_ref, sid, df_leg, is_fj, cal_l[0], cal_l[-1])
            ve_f = swap_20cm_leg(ve_ref, sid, df_leg, is_fj, "2026-01-05", cal_26[-1])
            rows, diffs = run_s61_one_variant(
                base_tag, vname, sc_lbl, v2_ref, v3_ref, ve_ref, t2_m3, t2_ext, r2_ref, r3_ref,
                v2_f, v3_f, ve_f, stk_map, rk_fn, cal_h, cal_l, cal_26, prev_all, hs300_map, zdjk_fn, mkt_amt_t,
            )
            all_rows.extend(rows)
            all_diffs.extend(diffs)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "w3_s61_gate_ablation.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT_DIR / "w3_s61_gate_diffs.csv", index=False)
    print(f"[Step3 DONE in {time.time()-t0:.1f}s] rows={len(all_rows)}, diffs={len(all_diffs)}", flush=True)


if __name__ == "__main__":
    main()
