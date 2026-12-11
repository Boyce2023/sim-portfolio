#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_gate5_bonus_check.py — Gate 5 test for OPPOSITE direction (bonus on low breadth L1/L2/3to4 vs T9)."""
from __future__ import annotations

import json
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import JW_DIR, OUT_DIR, SIM
from _breadth_legs import load_breadth_lu

if str(JW_DIR) not in sys.path:
    sys.path.insert(0, str(JW_DIR))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _t3_slope_specs_l4l2 as sp42  # noqa: E402
from step3_gate5_joint_s45 import eval_one_s45  # noqa: E402


def _assemble_with_20cm_bonus(base: dict[str, Any], b_map: dict[str, float], main_flags: set[str], thr: float, bonus_l1: float, bonus_l2: float, naked_l1_thr: float = 70.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    orig_eval = jb3._eval_leg

    def _eval_mod(df: pd.DataFrame, sid: str, is_live: bool, flags: set[str]):
        km, sc = orig_eval(df, sid, is_live, flags)
        if df.empty:
            return km, sc
        adv = df["buy_date"].astype(str).str[:10].map(b_map).to_numpy(float)
        hit = np.isfinite(adv) & (adv < thr)
        if sid == "s_20cm_l1_lowopen" and (bonus_l1 != 0.0 or naked_l1_thr != 70.0):
            sc2 = sc + np.where(hit, bonus_l1, 0.0)
            km2 = (sc2 >= naked_l1_thr) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            if is_live:
                km2 &= ~df["is_ov_veto"].to_numpy(bool)
            return km2, sc2
        if sid == "s_20cm_l2_inst" and bonus_l2 != 0.0:
            sc2 = sc + np.where(hit, bonus_l2, 0.0)
            # Re-check >= 70.0 threshold cleanly
            base_pass = sc >= 70.0
            new_pass = sc2 >= 70.0
            km2 = (km & new_pass) if bonus_l2 < 0 else (km | (new_pass & (~base_pass)))
            return km2, sc2
        return km, sc

    jb3._eval_leg = _eval_mod
    try:
        return jwa.assemble_joint_dfs(base, main_flags, set(), sh_cb_mode="CB_thresh5_preW1", k_cap=None)
    finally:
        jb3._eval_leg = orig_eval


def main() -> None:
    t0 = time.time()
    base = jwa.load_joint_base()
    b_map = load_breadth_lu().set_index("buy_date")["t1_adv_pct"].to_dict()
    rules = json.loads(open(SIM / "data/s45_wide_band_rules.json").read())
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    rp = base["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")

    b2, b3 = jwa.assemble_joint_dfs(base, l1, set(), sh_cb_mode="CB_thresh5_preW1", k_cap=None)
    rb2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    tests = [
        ("00_S45_Narrow_BASE", 35.0, 0.0, 0.0, 70.0),
        ("L1_Naked_Thr65_T9", 35.0, 0.0, 0.0, 65.0),
        ("L1_POS_lt35_+5", 35.0, 5.0, 0.0, 70.0),
        ("L1_POS_lt37_+3", 37.0, 3.0, 0.0, 70.0),
        ("L2_POS_lt35_+5", 35.0, 0.0, 5.0, 70.0),
        ("L1L2_POS_lt35_+5", 35.0, 5.0, 5.0, 70.0),
    ]
    rows = []
    for nm, thr, bl1, bl2, nl1 in tests:
        v2, v3 = _assemble_with_20cm_bonus(base, b_map, l1, thr, bl1, bl2, nl1)
        r, _ = eval_one_s45(base, b2, rb2["tdf"], b3, rb3["tdf"], v2, v3, "S45_BonusCheck", nm)
        rows.append(r)
        print(f"[{nm:20s}] M2={r['m2_80x']:9.2f}x(stC {r['m2_stCasc_80x']:9.2f}) M3={r['m3_80x']:10.2f}x(stC {r['m3_stCasc_80x']:10.2f}) 26OOS={r['oos26_80x']:6.2f}x", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "gate5_bonus_check.csv", index=False)
    print(f"[Gate 5 Bonus Check DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
