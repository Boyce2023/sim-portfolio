#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_converge_is_val.py — Step 3 (Rounds 1-3) strictly on IS (21-23) & VAL (24), ZERO VAULT peek!"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _lib_20cm_metrics as met  # noqa: E402
from step2_bare_spectrum_scan import build_2to3_physical_primitives  # noqa: E402


def eval_cand(clean: pd.DataFrame, mask: np.ndarray, raw_base: pd.DataFrame, cal: list[str], c300: np.ndarray, exit_mode: str = "simp", prio_col: str = "_prio") -> dict:
    sub = clean[mask].copy()
    if prio_col not in sub.columns:
        sub["_prio"] = sub["prev_amt_yi"].fillna(0.0)
        prio_col = "_prio"
    rc = f"{exit_mode}_ret_030"
    mc = f"{exit_mode}_mtm_030"
    ec = f"{exit_mode}_exit_date"
    hc = f"{exit_mode}_exit_hhmm"
    sl = met.select_single_slot(sub, prio_col, exit_col=ec, hhmm_col=hc)
    res30 = met.eval_dual_epochs(sub, sl, raw_base, cal, c300, ret_col=rc, mtm_col=mc, o2t1_col="o2t1c_ret_030")
    res80 = met.eval_dual_epochs(sub, sl, raw_base, cal, c300, ret_col=f"{exit_mode}_ret_080", mtm_col=f"{exit_mode}_mtm_080", o2t1_col="o2t1c_ret_030")
    return {"pool_n": len(sub), "slot_n": len(sl), "r30": res30, "r80": res80, "sl": sl, "sub": sub}


def show(name: str, d: dict, dof: int) -> None:
    s_is = d["r30"]["slot"].get("IS_21_23", {})
    s_va = d["r30"]["slot"].get("VAL_2024", {})
    s_24 = d["r30"]["slot"].get("IS_21_24", {})
    e_24 = d["r30"]["daily_ew"].get("IS_21_24", {})
    s_80 = d["r80"]["slot"].get("IS_21_24", {})
    print(
        f"  {name:34s} | DOF={dof:2d} n={d['slot_n']:3d}({d['slot_n']/dof:4.1f}) | "
        f"IS: {s_is.get('mean_pct') or 0:+5.2f}%(ex3={s_is.get('ex3_mean_pct') or 0:+5.2f}) | "
        f"VAL: {s_va.get('mean_pct') or 0:+5.2f}%(n={s_va.get('n',0):2d},ex3={s_va.get('ex3_mean_pct') or 0:+5.2f}) | "
        f"21-24: sl={s_24.get('mean_pct') or 0:+5.2f}%(sel={s_24.get('sel_alpha_simp_pp') or 0:+5.2f},nav={s_24.get('nav',1):6.2f}x,mdd={s_24.get('mdd_pct',0):4.1f}%) "
        f"ew={e_24.get('mean_pct') or 0:+5.2f}% | 80b={s_80.get('mean_pct') or 0:+5.2f}%",
        flush=True,
    )


def main() -> None:
    u_tr = pickle.load(open(CACHE_DIR / "universe_trunc2024.pkl", "rb"))
    elig = u_tr["elig"]
    cal = u_tr["cal_dates"]
    c300 = u_tr["csi300_ret"]
    clean = elig[elig["non_yizi_prev"]].copy().reset_index(drop=True)
    f = build_2to3_physical_primitives(clean)
    is_12 = (clean["prev_streak"] == 1).to_numpy()
    is_23 = (clean["prev_streak"] == 2).to_numpy()
    raw_12 = clean[is_12].copy()
    raw_23 = clean[is_23].copy()
    op = clean["open_ret"].to_numpy(float)

    print("================ ROUND 1 & 2: ARCHETYPE A (IS & VAL) ================", flush=True)
    # 5 clean IS-motivated binary primitives for mild divergence:
    #   mkt20_lt16 (hard), no_yz20_0925, seal_lt10, zt60d_ge2, prev_shake_low, lhb_inst_pos, not_monday
    sc_a_5 = f["no_yz20_0925"] + f["seal_lt10"] + f["zt60d_ge2"] + f["prev_shake_low"] + f["mkt10_gt55"]
    clean["_sc_a5"] = sc_a_5
    for nm, m, dof, em in [
        ("A_R1_[-6,-3)+lt16+noYZ+zt60", is_12 & (op >= -0.060) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["zt60d_ge2"] == 1), 7, "simp"),
        ("A_R1_[-6,-3)+lt16+seal10+zt60", is_12 & (op >= -0.060) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 7, "simp"),
        ("A_R1_[-7,-3)+lt16+seal10+zt60", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 7, "simp"),
        ("A_R1_[-7,-3)+lt16+noYZ+seal10+zt60", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 8, "simp"),
        ("A_R2_[-7,-3)+lt16+sc5>=3", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (sc_a_5 >= 3), 10, "simp"),
        ("A_R2_[-7,-3)+lt16+sc5>=4", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (sc_a_5 >= 4), 10, "simp"),
        ("A_R2_[-6,-3)+lt16+sc5>=3", is_12 & (op >= -0.060) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (sc_a_5 >= 3), 10, "simp"),
        ("A_R2_[-6,+2)+lt16+sc5>=4", is_12 & (op >= -0.060) & (op < 0.020) & (f["mkt20_lt16"] == 1) & (sc_a_5 >= 4), 10, "simp"),
        ("A_R3_[-7,-3)+lt16+sc5>=3(zt1imm)", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (sc_a_5 >= 3), 11, "zt1imm"),
        ("A_R3_[-7,-3)+lt16+noYZ+sl10+zt60(o2)", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 7, "o2t1c"),
    ]:
        show(nm, eval_cand(clean, m, raw_12, cal, c300, exit_mode=em, prio_col="_sc_a5"), dof)

    print("\n================ ROUND 1 & 2: ARCHETYPE B (IS & VAL) ================", flush=True)
    sc_b_5 = f["seal_lt05"] + f["rturn_ge25"] + f["no_yz20_0925"] + f["dist3d30_ge08"] + f["kpl_in_plate"]
    clean["_sc_b5"] = sc_b_5
    for nm, m, dof, em in [
        ("B_R1_[+7,+12)+lt16+rturn25", is_12 & (op >= 0.070) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["rturn_ge25"] == 1), 6, "simp"),
        ("B_R1_[+7,+12)+lt16+seal10", is_12 & (op >= 0.070) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["seal_lt10"] == 1), 6, "simp"),
        ("B_R1_[+7,+12)+lt16+rturn25+seal10", is_12 & (op >= 0.070) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["rturn_ge25"] == 1) & (f["seal_lt10"] == 1), 7, "simp"),
        ("B_R1_[+5,+12)+lt16+seal05", is_12 & (op >= 0.050) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["seal_lt05"] == 1), 6, "simp"),
        ("B_R1_[+3,+12)+lt16+seal05", is_12 & (op >= 0.030) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["seal_lt05"] == 1), 6, "simp"),
        ("B_R1_[+5,+12)+lt16+rturn25+seal10", is_12 & (op >= 0.050) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["rturn_ge25"] == 1) & (f["seal_lt10"] == 1), 7, "simp"),
        ("B_R2_[+3,+12)+lt16+sc5>=3", is_12 & (op >= 0.030) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (sc_b_5 >= 3), 10, "simp"),
        ("B_R2_[+3,+12)+lt16+sc5>=4", is_12 & (op >= 0.030) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (sc_b_5 >= 4), 10, "simp"),
        ("B_R2_[+5,+12)+lt16+sc5>=3", is_12 & (op >= 0.050) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (sc_b_5 >= 3), 10, "simp"),
        ("B_R3_[+7,+12)+lt16+rturn25(zt1imm)", is_12 & (op >= 0.070) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["rturn_ge25"] == 1), 7, "zt1imm"),
        ("B_R3_[+7,+12)+lt16+rturn25(o2)", is_12 & (op >= 0.070) & (op < 0.120) & (f["mkt20_lt16"] == 1) & (f["rturn_ge25"] == 1), 5, "o2t1c"),
    ]:
        show(nm, eval_cand(clean, m, raw_12, cal, c300, exit_mode=em, prio_col="_sc_b5"), dof)

    print("\n================ ROUND 1 & 2: ARCHETYPE C 2->3 (IS & VAL) ================", flush=True)
    for nm, m, dof, em in [
        ("C_bare_2to3_[+3,+8)", is_23 & (op >= 0.030) & (op < 0.080), 4, "simp"),
        ("C_2to3_[+3,+8)+lt16+amt>=3", is_23 & (op >= 0.030) & (op < 0.080) & (f["mkt20_lt16"] == 1) & (f["amt_ge3yi"] == 1), 6, "simp"),
        ("C_2to3_[+3,+8)+lt16+reopen+amt3", is_23 & (op >= 0.030) & (op < 0.080) & (f["mkt20_lt16"] == 1) & (f["reopen_ge1"] == 1) & (f["amt_ge3yi"] == 1), 7, "simp"),
        ("C_2to3_[+3,+8)+zt1imm", is_23 & (op >= 0.030) & (op < 0.080), 5, "zt1imm"),
        ("C_2to3_ALL+lt16+amt3+sw2zt+reop", is_23 & (f["mkt20_lt16"] == 1) & (f["amt_ge3yi"] == 1) & (f["sw2_zt_ge2"] == 1) & (f["reopen_ge1"] == 1), 6, "simp"),
    ]:
        show(nm, eval_cand(clean, m, raw_23, cal, c300, exit_mode=em), dof)


if __name__ == "__main__":
    main()
