#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3d_final_is_val_tune.py — Final Round 3 IS+VAL check for Arch A/B/C BEFORE freezing & opening VAULT."""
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
from step2_bare_spectrum_scan import build_2to3_physical_primitives, eval_is_val_primitives  # noqa: E402


def eval_row(name: str, sub: pd.DataFrame, raw_base: pd.DataFrame, cal: list[str], c300: np.ndarray, dof: int, em: str = "simp", prio: str = "_prio") -> None:
    if sub.empty:
        print(f"  {name:38s} | n=0", flush=True)
        return
    sl = met.select_single_slot(sub, prio, exit_col=f"{em}_exit_date", hhmm_col=f"{em}_exit_hhmm")
    r30 = met.eval_dual_epochs(sub, sl, raw_base, cal, c300, ret_col=f"{em}_ret_030", mtm_col=f"{em}_mtm_030", o2t1_col="o2t1c_ret_030")
    r80 = met.eval_dual_epochs(sub, sl, raw_base, cal, c300, ret_col=f"{em}_ret_080", mtm_col=f"{em}_mtm_080", o2t1_col="o2t1c_ret_030")
    s_is = r30["slot"].get("IS_21_23", {})
    s_va = r30["slot"].get("VAL_2024", {})
    s_24 = r30["slot"].get("IS_21_24", {})
    e_24 = r30["daily_ew"].get("IS_21_24", {})
    s_80 = r80["slot"].get("IS_21_24", {})
    print(
        f"  {name:38s} | D={dof:2d} sl={len(sl):3d}({len(sl)/dof:4.1f}) | "
        f"IS:{s_is.get('mean_pct') or 0:+5.2f}%(ex3={s_is.get('ex3_mean_pct') or 0:+5.2f}) | "
        f"VAL(n={s_va.get('n',0):2d}):{s_va.get('mean_pct') or 0:+5.2f}%(ex3={s_va.get('ex3_mean_pct') or 0:+5.2f}) | "
        f"21-24:{s_24.get('mean_pct') or 0:+5.2f}%(sel={s_24.get('sel_alpha_simp_pp') or 0:+5.2f},nav={s_24.get('nav',1):6.2f}x,mdd={s_24.get('mdd_pct',0):4.1f}%) "
        f"ew={e_24.get('mean_pct') or 0:+5.2f}% 80b={s_80.get('mean_pct') or 0:+5.2f}%",
        flush=True,
    )


def main() -> None:
    u_tr = pickle.load(open(CACHE_DIR / "universe_trunc2024.pkl", "rb"))
    elig = u_tr["elig"]
    cal = u_tr["cal_dates"]
    c300 = u_tr["csi300_ret"]
    clean = elig[elig["non_yizi_prev"]].copy().reset_index(drop=True)
    f = build_2to3_physical_primitives(clean)
    op = clean["open_ret"].to_numpy(float)
    is_12 = (clean["prev_streak"] == 1).to_numpy()
    is_23 = (clean["prev_streak"] == 2).to_numpy()
    raw_12 = clean[is_12].copy()
    raw_23 = clean[is_23].copy()
    clean["_prio"] = clean["prev_amt_yi"].fillna(0.0)

    # 1. Arch B primitives specifically inside 1->2 [+7%, +12%)
    b712 = clean[is_12 & (op >= 0.070) & (op < 0.120)].copy()
    eval_is_val_primitives(b712, "ArchB 1->2 [+7%,+12%)")

    print("\n=== Arch A Boundary & Simplest Clean Configs (IS+VAL) ===", flush=True)
    sc_a5 = f["no_yz20_0925"] + f["seal_lt10"] + f["zt60d_ge2"] + f["prev_shake_low"] + f["mkt10_gt55"]
    sc_a4 = f["no_yz20_0925"] + f["seal_lt10"] + f["zt60d_ge2"] + f["prev_shake_low"]
    clean["_sca5"] = sc_a5
    clean["_sca4"] = sc_a4
    for nm, lo, hi, m_extra, dof, prio in [
        ("A_[-8,-3)+lt16+noYZ+sl10+zt60", -0.08, -0.03, (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 8, "_prio"),
        ("A_[-7,-3)+lt16+noYZ+sl10+zt60", -0.07, -0.03, (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 8, "_prio"),
        ("A_[-6,-3)+lt16+noYZ+sl10+zt60", -0.06, -0.03, (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 8, "_prio"),
        ("A_[-7,-2)+lt16+noYZ+sl10+zt60", -0.07, -0.02, (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["seal_lt10"] == 1) & (f["zt60d_ge2"] == 1), 8, "_prio"),
        ("A_[-7,-3)+lt16+noYZ+zt60+shake", -0.07, -0.03, (f["mkt20_lt16"] == 1) & (f["no_yz20_0925"] == 1) & (f["zt60d_ge2"] == 1) & (f["prev_shake_low"] == 1), 8, "_prio"),
        ("A_[-7,-3)+lt16+sc4>=3", -0.07, -0.03, (f["mkt20_lt16"] == 1) & (sc_a4 >= 3), 9, "_sca4"),
        ("A_[-8,-3)+lt16+sc4>=3", -0.08, -0.03, (f["mkt20_lt16"] == 1) & (sc_a4 >= 3), 9, "_sca4"),
        ("A_[-7,-3)+lt16+sc5>=3", -0.07, -0.03, (f["mkt20_lt16"] == 1) & (sc_a5 >= 3), 10, "_sca5"),
        ("A_[-8,-3)+lt16+sc5>=3", -0.08, -0.03, (f["mkt20_lt16"] == 1) & (sc_a5 >= 3), 10, "_sca5"),
    ]:
        m = is_12 & (op >= lo) & (op < hi) & m_extra
        eval_row(nm, clean[m].copy(), raw_12, cal, c300, dof, em="simp", prio=prio)

    print("\n=== Arch B Clean Configs Inside [+7,+12) & [+5,+12) (IS+VAL) ===", flush=True)
    sc_b4 = f["seal_lt05"] + f["rturn_ge25"] + f["no_yz20_0925"] + f["dist3d30_ge08"]
    clean["_scb4"] = sc_b4
    for nm, lo, hi, m_extra, dof, prio in [
        ("B_bare_[+7,+12)", 0.07, 0.12, np.ones(len(clean), dtype=bool), 4, "_prio"),
        ("B_[+7,+12)+lt16", 0.07, 0.12, (f["mkt20_lt16"] == 1), 5, "_prio"),
        ("B_[+7,+12)+lt16+dist08", 0.07, 0.12, (f["mkt20_lt16"] == 1) & (f["dist3d30_ge08"] == 1), 6, "_prio"),
        ("B_[+7,+12)+lt16+seal10+dist08", 0.07, 0.12, (f["mkt20_lt16"] == 1) & (f["seal_lt10"] == 1) & (f["dist3d30_ge08"] == 1), 7, "_prio"),
        ("B_[+7,+12)+lt16+amt3+seal10", 0.07, 0.12, (f["mkt20_lt16"] == 1) & (f["amt_ge3yi"] == 1) & (f["seal_lt10"] == 1), 7, "_prio"),
        ("B_[+7,+12)+lt16+scb4>=2", 0.07, 0.12, (f["mkt20_lt16"] == 1) & (sc_b4 >= 2), 9, "_scb4"),
        ("B_[+7,+12)+lt16+scb4>=3", 0.07, 0.12, (f["mkt20_lt16"] == 1) & (sc_b4 >= 3), 9, "_scb4"),
        ("B_[+5,+12)+lt16+seal05+dist08", 0.05, 0.12, (f["mkt20_lt16"] == 1) & (f["seal_lt05"] == 1) & (f["dist3d30_ge08"] == 1), 7, "_prio"),
    ]:
        m = is_12 & (op >= lo) & (op < hi) & m_extra
        eval_row(nm, clean[m].copy(), raw_12, cal, c300, dof, em="simp", prio=prio)

    print("\n=== Arch C 2->3 Exhaustive Simple Probe (IS+VAL) ===", flush=True)
    for nm, m, dof in [
        ("C_bare_2to3_[+3,+8)", is_23 & (op >= 0.03) & (op < 0.08), 4),
        ("C_2to3_[+2,+9)+amt3", is_23 & (op >= 0.02) & (op < 0.09) & (f["amt_ge3yi"] == 1), 5),
        ("C_2to3_[+3,+8)+sw2zt2", is_23 & (op >= 0.03) & (op < 0.08) & (f["sw2_zt_ge2"] == 1), 5),
        ("C_2to3_[0,+10)+mkt10>55", is_23 & (op >= 0.00) & (op < 0.10) & (f["mkt10_gt55"] == 1), 5),
        ("C_2to3_[0,+10)+amt3+sw2zt2", is_23 & (op >= 0.00) & (op < 0.10) & (f["amt_ge3yi"] == 1) & (f["sw2_zt_ge2"] == 1), 6),
        ("C_2to3_[-5,+8)+lt16+mkt10>55", is_23 & (op >= -0.05) & (op < 0.08) & (f["mkt20_lt16"] == 1) & (f["mkt10_gt55"] == 1), 6),
    ]:
        eval_row(nm, clean[m].copy(), raw_23, cal, c300, dof, em="simp", prio="_prio")


if __name__ == "__main__":
    main()
