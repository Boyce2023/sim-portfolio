#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task2_order.py — Task 2: Independent strategy ordering (Tier-0 top vs Tier-2 yield queue)."""
from __future__ import annotations

import itertools, os, sys, time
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
import _w4b_engine as eng  # noqa: E402
import _w4b_eval as we  # noqa: E402
import _rp_common as rpc  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = wd.load_w4b_env()
    base = env["ctx"]["base"]
    prev_all, ice_3d = base["prev_all"], base["raw_pit"]["ice_3d_max"]
    base_res = we.build_base_res(env)
    v3 = env["v3"]
    s4_df, c3_df = v3["Abn_S4Pure"], v3["Abn_C3"]
    y5_13 = v3["Y5_V3"][v3["Y5_V3"]["t1_mkt_t"] >= 1.3].copy()
    d20_all = v3["Duli20cm_V3"]
    d20_17 = d20_all[d20_all["t1_mkt_t"] >= 1.7].copy()

    rows: list[dict[str, Any]] = [
        we.eval_w4b_row(env, base_res, "00_S5_BASE", None, yield_mode="plan_A", extra_meta={"group": "BASE"})
    ]
    b_m2, b_p1a, b_m3 = rows[0]["M2_120x"], rows[0]["P1a_120x"], rows[0]["M3_120x"]

    # Part 2A: Tier-0 Top Ordering (s_5ban vs Duli20cm vs S4_Pure)
    for d20_lbl, d20_df in [("D20ALL", d20_all), ("D20GE17T", d20_17)]:
        for ord_t in itertools.permutations(["5ban", "D20", "S4"]):
            p_map = {k: (i + 1) * 0.1 for i, k in enumerate(ord_t)}
            pm = {**rpc.S45_PRIO_DEFAULT, "s_5ban": p_map["5ban"]}
            rk = eng.make_w4b_rank_fn(pm=pm)
            inj = pd.concat([
                wd.make_cand_rows(d20_df, d20_lbl, prev_all, ice_3d, is_tier2=False, promo_prio=p_map["D20"]),
                wd.make_cand_rows(s4_df, "S4_Pure", prev_all, ice_3d, is_tier2=False, promo_prio=p_map["S4"]),
            ], ignore_index=True)
            tag = f"T0_3WAY_{d20_lbl}_{'>'.join(ord_t)}"
            rows.append(we.eval_w4b_row(env, base_res, tag, inj, yield_mode="plan_A", rank_fn=rk, extra_meta={"group": f"2A_3WAY_{d20_lbl}"}))

    for a, b, p1, p2 in [("5ban", "S4", 0.1, 0.2), ("S4", "5ban", 0.2, 0.1), ("5ban", "D20ALL", 0.1, 0.2), ("D20ALL", "5ban", 0.2, 0.1), ("5ban", "D20GE17T", 0.1, 0.2), ("D20GE17T", "5ban", 0.2, 0.1)]:
        p5 = p1 if a == "5ban" else p2
        pm = {**rpc.S45_PRIO_DEFAULT, "s_5ban": p5}
        rk = eng.make_w4b_rank_fn(pm=pm)
        other = b if a == "5ban" else a
        oprio = p2 if a == "5ban" else p1
        odf = s4_df if other == "S4" else (d20_all if other == "D20ALL" else d20_17)
        inj = wd.make_cand_rows(odf, other, prev_all, ice_3d, is_tier2=False, promo_prio=oprio)
        rows.append(we.eval_w4b_row(env, base_res, f"T0_2WAY_{a}>{b}", inj, yield_mode="plan_A", rank_fn=rk, extra_meta={"group": "2A_2WAY"}))

    # Part 2B: Tier-2 Queue Order (20cm ranglu vs 10cm Tier-2; S4 vs C3 vs Y5)
    for t2_tag, specs in [
        ("Abn_S4gtC3", [(s4_df, "S4", 0.1), (c3_df, "C3", 0.2)]),
        ("Abn_C3gtS4", [(c3_df, "C3", 0.1), (s4_df, "S4", 0.2)]),
        ("Y5_GE13T", [(y5_13, "Y5", 0.1)]),
        ("Abn_gt_Y5", [(s4_df, "S4", 0.1), (c3_df, "C3", 0.2), (y5_13, "Y5", 0.3)]),
        ("Y5_gt_Abn", [(y5_13, "Y5", 0.1), (s4_df, "S4", 0.2), (c3_df, "C3", 0.3)]),
        ("S4_gt_Y5_gt_C3", [(s4_df, "S4", 0.1), (y5_13, "Y5", 0.2), (c3_df, "C3", 0.3)]),
    ]:
        for pos_lbl, before_20cm, scope in [
            ("After20cm", False, "all_t1"),
            ("Before20cm_YieldAllT1", True, "all_t1"),
            ("Before20cm_YieldHigher", True, "higher_only"),
        ]:
            if pos_lbl != "After20cm" and t2_tag not in ("Abn_S4gtC3", "Y5_GE13T", "Abn_gt_Y5"):
                continue
            rk = eng.make_w4b_rank_fn(tier2_before_20cm=before_20cm, tier2_p_val=12.5)
            inj = pd.concat([wd.make_cand_rows(d, nm, prev_all, ice_3d, is_tier2=True, sub_prio=sp, t2_yield_scope=scope) for d, nm, sp in specs], ignore_index=True)
            for ym in ("plan_A", "plan_B"):
                rows.append(we.eval_w4b_row(env, base_res, f"T2_{t2_tag}_{pos_lbl}_{ym}", inj, yield_mode=ym, rank_fn=rk, extra_meta={"group": f"2B_{pos_lbl}"}))

    # 20cm internal sub-order check with Abn_S4gtC3 in Tier-2
    for sp_lbl, sp_d in [("L2>L4>L1", {"s_20cm_l4_v11": 2.0, "s_20cm_l2_inst": 1.0, "s_20cm_l1_lowopen": 3.0}), ("L4>L1>L2", {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 3.0, "s_20cm_l1_lowopen": 2.0})]:
        rk = eng.make_w4b_rank_fn(sp=sp_d)
        inj = pd.concat([wd.make_cand_rows(s4_df, "S4", prev_all, ice_3d, is_tier2=True, sub_prio=0.1), wd.make_cand_rows(c3_df, "C3", prev_all, ice_3d, is_tier2=True, sub_prio=0.2)], ignore_index=True)
        for ym in ("plan_A", "plan_B"):
            rows.append(we.eval_w4b_row(env, base_res, f"20CM_{sp_lbl}_AbnT2_{ym}", inj, yield_mode=ym, rank_fn=rk, extra_meta={"group": "2B_20CM_SUB"}))

    df = pd.DataFrame(rows)
    df["M2_lift120%"] = ((df["M2_120x"] / b_m2 - 1.0) * 100.0).round(2)
    df["P1a_lift120%"] = ((df["P1a_120x"] / b_p1a - 1.0) * 100.0).round(2)
    df["M3_lift120%"] = ((df["M3_120x"] / b_m3 - 1.0) * 100.0).round(2)
    df.to_csv(CUR / "w4b_indep_order_matrix.csv", index=False)
    print(f"[TASK 2 DONE in {time.time()-t0:.1f}s] rows={len(df)}")
    cols = ["tag", "M2_lift120%", "P1a_lift120%", "M3_inj_n", "M3_drop", "M3_casc", "M3_120x", "M3_lift120%", "M3_stCasc_120x", "M3_inj_ex1", "M3_inj_ex3", "M3_mdd120", "P3_120x", "P4_120x"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
