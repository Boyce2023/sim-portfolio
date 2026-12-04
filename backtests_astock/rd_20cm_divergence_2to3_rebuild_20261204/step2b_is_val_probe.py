#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_is_val_probe.py — Strictly IS (21-23) & VAL (24) 1-4 rule bare-logic probe for Arch A/B/C (ZERO VAULT peek!)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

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


def _eval_is_val(df_all: pd.DataFrame, mask: np.ndarray, raw_base: pd.DataFrame, cal_dates: list[str], c300: np.ndarray, name: str) -> None:
    sub = df_all[mask].copy()
    sub["_prio"] = sub["prev_amt_yi"].fillna(0.0)
    sl = met.select_single_slot(sub, "_prio")
    res = met.eval_dual_epochs(sub, sl, raw_base, cal_dates, c300, ret_col="simp_ret_030", mtm_col="simp_mtm_030", o2t1_col="o2t1c_ret_030")
    s1 = res["slot"].get("IS_21_23", {})
    s2 = res["slot"].get("VAL_2024", {})
    e1 = res["daily_ew"].get("IS_21_23", {})
    e2 = res["daily_ew"].get("VAL_2024", {})
    print(
        f"  {name:34s} | pool={len(sub):4d} sl={len(sl):3d} | "
        f"IS: sl(n={s1.get('n',0):3d})={s1.get('mean_pct',0) or 0:+5.2f}%(sel={s1.get('sel_alpha_simp_pp',0) or 0:+5.2f},ex3={s1.get('ex3_mean_pct',0) or 0:+5.2f}) ew(d={e1.get('n',0):3d})={e1.get('mean_pct',0) or 0:+5.2f}% | "
        f"VAL: sl(n={s2.get('n',0):3d})={s2.get('mean_pct',0) or 0:+5.2f}%(sel={s2.get('sel_alpha_simp_pp',0) or 0:+5.2f},ex3={s2.get('ex3_mean_pct',0) or 0:+5.2f}) ew(d={e2.get('n',0):3d})={e2.get('mean_pct',0) or 0:+5.2f}%",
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
    print("\n--- ARCHETYPE A: 20cm 1->2 Mild Divergence (IS & VAL only) ---", flush=True)
    m_a1 = is_12 & (op >= -0.060) & (op < -0.030)
    m_a2 = is_12 & (op >= -0.060) & (op < 0.020)
    for nm, m in [
        ("A0_bare_[-6,-3)", m_a1),
        ("A1_[-6,-3)+lt16+noYZ", m_a1 & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1)),
        ("A2_[-6,-3)+lt16+noYZ+shake", m_a1 & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["prev_shake_low"] == 1)),
        ("A3_[-6,-3)+lt16+noYZ+zt60", m_a1 & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["zt60d_ge2"] == 1)),
        ("A4_[-6,-3)+lt16+seal10+zt60", m_a1 & (f["mkt20_lt16"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1)),
        ("A5_[-6,-3)+lt16+inst_or_shake", m_a1 & (f["mkt20_lt16"] == 1) & ((f["lhb_inst_pos"] == 1) | (f["prev_shake_low"] == 1))),
        ("A6_[-6,+2)+lt16+noYZ+seal05", m_a2 & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt05"] == 1)),
        ("A7_[-6,+2)+lt16+noYZ+seal05+shk", m_a2 & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt05"] == 1) & (f["prev_shake_low"] == 1)),
        ("A8_[-7,-3)+lt16+noYZ+seal10+zt60", is_12 & (op >= -0.070) & (op < -0.030) & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1)),
    ]:
        _eval_is_val(clean, m, raw_12, cal, c300, nm)

    print("\n--- ARCHETYPE B: 20cm 1->2 Strong Acceptance High-Open (IS & VAL only) ---", flush=True)
    m_b1 = is_12 & (op >= 0.030) & (op < 0.120)
    m_b2 = is_12 & (op >= 0.070) & (op < 0.120)
    for nm, m in [
        ("B0_bare_[+3,+12)", m_b1),
        ("B1_[+3,+12)+seal_lt05", m_b1 & (f["seal_lt05"] == 1)),
        ("B2_[+3,+12)+seal_lt05+lt16", m_b1 & (f["seal_lt05"] == 1) & (f["mkt20_lt16"] == 1)),
        ("B3_[+3,+12)+seal05+rturn25+lt16", m_b1 & (f["seal_lt05"] == 1) & (f["rturn_ge25"] == 1) & (f["mkt20_lt16"] == 1)),
        ("B4_[+3,+12)+seal10+rturn25+lt16", m_b1 & (f["seal_lt10"] == 1) & (f["rturn_ge25"] == 1) & (f["mkt20_lt16"] == 1)),
        ("B5_[+3,+12)+seal05+dist3d+lt16", m_b1 & (f["seal_lt05"] == 1) & (f["dist3d30_ge08"] == 1) & (f["mkt20_lt16"] == 1)),
        ("B6_bare_[+7,+12)", m_b2),
        ("B7_[+7,+12)+lt16", m_b2 & (f["mkt20_lt16"] == 1)),
        ("B8_[+7,+12)+lt16+seal10", m_b2 & (f["mkt20_lt16"] == 1) & (f["seal_lt10"] == 1)),
        ("B9_[+7,+12)+lt16+rturn25", m_b2 & (f["mkt20_lt16"] == 1) & (f["rturn_ge25"] == 1)),
    ]:
        _eval_is_val(clean, m, raw_12, cal, c300, nm)

    print("\n--- ARCHETYPE C: 20cm 2->3 High-Open / Divergence (IS & VAL only) ---", flush=True)
    m_c1 = is_23 & (op >= 0.030) & (op < 0.080)
    m_c2 = is_23 & (op >= 0.030) & (op < 0.120)
    for nm, m in [
        ("C0_bare_2to3_[+3,+8)", m_c1),
        ("C1_[+3,+8)+amt>=3", m_c1 & (f["amt_ge3yi"] == 1)),
        ("C2_[+3,+8)+amt>=3+reopen", m_c1 & (f["amt_ge3yi"] == 1) & (f["reopen_ge1"] == 1)),
        ("C3_[+3,+8)+amt>=3+sw2zt", m_c1 & (f["amt_ge3yi"] == 1) & (f["sw2_zt_ge2"] == 1)),
        ("C4_[+3,+8)+d1_not_yz+lt16", m_c1 & (f["d1_not_yizi"] == 1) & (f["mkt20_lt16"] == 1)),
        ("C5_bare_2to3_[+3,+12)", m_c2),
        ("C6_2to3_[+3,+12)+amt>=3+reop", m_c2 & (f["amt_ge3yi"] == 1) & (f["reopen_ge1"] == 1)),
        ("C7_2to3_ALL+lt16+noYZ+amt>=3", is_23 & (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["amt_ge3yi"] == 1)),
        ("C8_2to3_[-6,+8)+lt16+amt>=3+sw2", is_23 & (op >= -0.060) & (op < 0.080) & (f["mkt20_lt16"] == 1) & (f["amt_ge3yi"] == 1) & (f["sw2_zt_ge2"] == 1)),
    ]:
        _eval_is_val(clean, m, raw_23, cal, c300, nm)


if __name__ == "__main__":
    main()
