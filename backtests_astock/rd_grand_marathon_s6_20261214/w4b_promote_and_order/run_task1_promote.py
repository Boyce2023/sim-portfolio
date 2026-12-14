#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task1_promote.py — Task 1: Promote V3 subaccounts to Tier 0 (0.05/0.15) & Mid-Tier (6.0/11.0/12.5) vs Tier-2."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w4b_data as wd  # noqa: E402
import _w4b_eval as we  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = wd.load_w4b_env()
    base = env["ctx"]["base"]
    prev_all, ice_3d = base["prev_all"], base["raw_pit"]["ice_3d_max"]
    base_res = we.build_base_res(env)

    v3 = env["v3"]
    strats: list[tuple[str, pd.DataFrame]] = [
        ("Abn_All", v3["Abn_All"]),
        ("Abn_S4Pure", v3["Abn_S4Pure"]),
        ("Abn_C3", v3["Abn_C3"]),
        ("Y5_GE13T", v3["Y5_V3"][v3["Y5_V3"]["t1_mkt_t"] >= 1.3].copy()),
        ("Y5_ALL", v3["Y5_V3"]),
        ("Y4a_V3", v3["Y4a_V3"]),
        ("M5b_V3", v3["M5b_V3"]),
        ("C1_V3", v3["C1_V3"]),
        ("Duli20cm_ALL", v3["Duli20cm_V3"]),
        ("Duli20cm_GE17T", v3["Duli20cm_V3"][v3["Duli20cm_V3"]["t1_mkt_t"] >= 1.7].copy()),
    ]
    prio_slots = [0.05, 0.15, 6.0, 11.0, 12.5]

    rows: list[dict[str, Any]] = [
        we.eval_w4b_row(env, base_res, "00_S5_BASE", None, yield_mode="plan_A", extra_meta={"strat": "BASE", "slot_type": "BASE", "prio": 0.0})
    ]
    b_m2, b_p1a, b_m3 = rows[0]["M2_120x"], rows[0]["P1a_120x"], rows[0]["M3_120x"]

    for sname, sdf in strats:
        # 1. Promote into Tier 0 / Mid-Tier (native hold, no 09:25 yield)
        for pv in prio_slots:
            inj = wd.make_cand_rows(sdf, sname, prev_all, ice_3d, is_tier2=False, promo_prio=pv)
            slot_lbl = "Tier0" if pv < 1.0 else "MidTier"
            r = we.eval_w4b_row(
                env, base_res, f"{sname}_P{pv}", inj, yield_mode="plan_A",
                extra_meta={"strat": sname, "slot_type": slot_lbl, "prio": pv},
            )
            rows.append(r)
        # 2. Tier-2 reference (plan_A & plan_B)
        inj_t2 = wd.make_cand_rows(sdf, sname, prev_all, ice_3d, is_tier2=True, sub_prio=0.0)
        for ym in ("plan_A", "plan_B"):
            r = we.eval_w4b_row(
                env, base_res, f"{sname}_T2_{ym}", inj_t2, yield_mode=ym,
                extra_meta={"strat": sname, "slot_type": "Tier2_Ref", "prio": 14.0},
            )
            rows.append(r)

    df = pd.DataFrame(rows)
    df["M2_lift120%"] = ((df["M2_120x"] / b_m2 - 1.0) * 100.0).round(2)
    df["P1a_lift120%"] = ((df["P1a_120x"] / b_p1a - 1.0) * 100.0).round(2)
    df["M3_lift120%"] = ((df["M3_120x"] / b_m3 - 1.0) * 100.0).round(2)
    df["M3_stCasc_lift120%"] = ((df["M3_stCasc_120x"] / b_m3 - 1.0) * 100.0).round(2)
    df.to_csv(CUR / "w4b_promote_matrix.csv", index=False)
    print(f"[TASK 1 DONE in {time.time()-t0:.1f}s] rows={len(df)}")
    cols = ["tag", "M2_inj_n", "M2_lift120%", "P1a_lift120%", "M3_inj_n", "M3_drop", "M3_casc", "M3_120x", "M3_lift120%", "M3_stCasc_120x", "M3_inj_ex1", "M3_inj_ex3", "M3_mdd120", "P3_120x", "P4_120x"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
