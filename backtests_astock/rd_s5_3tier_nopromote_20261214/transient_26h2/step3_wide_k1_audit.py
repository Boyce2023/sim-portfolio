#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_wide_k1_audit.py — Exact 20-item wide k=1 retirement vs keep audit + Dec04-11 check."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

HERE = Path(__file__).resolve().parent
DECAY_DIR = HERE.parent.parent / "rd_factor_decay_2026h2_20261214/ten_cm"
for _p in (HERE, DECAY_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _wide_k1_lib as wkl  # noqa: E402


def main() -> None:
    t0 = time.time()
    wjson = json.loads((DECAY_DIR / "wide_k1_decay_check.json").read_text(encoding="utf-8"))
    rules = json.loads((c26.SIM / "data/s45_wide_band_rules.json").read_text(encoding="utf-8"))
    main_flags = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    wide_items = rules["list2_wide_fallback_pool_k1"]

    # Classify each of the 20 rules strictly from wide_k1_decay_check.json
    rows = []
    for item in wide_items:
        rid = item["id"]
        pr = next(x for x in wjson["per_rule"] if x["id"] == rid)
        ak = pr["all_k1_pool"]
        zn = pr["zero_narrow_pool"]
        pk = pr["joint_picked"]
        loo = pr.get("loo") or {}
        d_m2 = (loo.get("delta_vs_wide20") or {}).get("P1_Old", {}).get("d_nav80x", 0.0)
        d_25 = (loo.get("delta_vs_wide20") or {}).get("P2_2025", {}).get("d_nav80x", 0.0)
        d_1y = (loo.get("delta_vs_wide20") or {}).get("P3_1Y", {}).get("d_nav80x", 0.0)
        d_h2 = (loo.get("delta_vs_wide20") or {}).get("P4_Recent", {}).get("d_nav80x", 0.0)
        n5, n25, n1y, nh2 = ak["P0_5Y"]["n"], ak["P2_2025"]["n"], ak["P3_1Y"]["n"], ak["P4_Recent"]["n"]
        zn5, pk5 = zn["P0_5Y"]["n"], pk["P0_5Y"]["n"]

        if n5 == 0:
            verdict, reason = "RETIRE_ZOMBIE", "5Y累计触发0次(僵尸规则)"
        elif rid in ("S12_open_hi85", "L2_thr695", "L4_sw2_eq4_pen4"):
            verdict, reason = "RETIRE_TOXIC", f"零窄日/全期拖累(5Y ZN={zn['P0_5Y']['nav80x']}x, 26H2={ak['P4_Recent']['nav80x']}x)"
        elif rid == "L1_thr690":
            verdict, reason = "KEEP", f"唯一双期/高胜率活跃宽口径(5Y n={n5} ZN={zn['P0_5Y']['nav80x']}x Pick={pk5}, 26H2 n={nh2} +7.82%)"
        elif (n25 == 0 and n1y == 0) or (zn5 == 0 and pk5 == 0 and n1y == 0):
            verdict, reason = "RETIRE_DEAD_1HIT", f"5Y仅1次且25/1Y零有效贡献(ZN={zn5}, Pick={pk5})"
        else:
            verdict, reason = "RETIRE_SINGLE_NOISE", f"5Y仅{n5}次孤例(ZN={zn5}, Pick={pk5}, d26H2={d_h2})"
        rows.append({
            "id": rid, "sid": item["sid"], "narrow": item["narrow"], "wide": item["wide"],
            "n_5Y": n5, "wr_5Y%": ak["P0_5Y"]["wr%"], "avg_5Y%": ak["P0_5Y"]["avg80%"], "nav_5Y": ak["P0_5Y"]["nav80x"],
            "n_25": n25, "n_1Y": n1y, "n_26H2": nh2, "avg_26H2%": ak["P4_Recent"]["avg80%"],
            "zn_n": zn5, "zn_nav": zn["P0_5Y"]["nav80x"], "pick_n": pk5, "pick_nav": pk["P0_5Y"]["nav80x"],
            "loo_dM2": d_m2, "loo_d25": d_25, "loo_d1Y": d_1y, "loo_d26H2": d_h2,
            "verdict": verdict, "reason": reason,
        })
    df_r = pd.DataFrame(rows)
    df_r.to_csv(c26.OUT_DIR / "wide_k1_20rules_audit.csv", index=False)
    print(df_r[["id", "n_5Y", "n_25", "n_26H2", "zn_n", "zn_nav", "pick_n", "pick_nav", "verdict"]].to_string(index=False))

    # Counterfactual joint backtest: Narrow vs Wide20 vs KeepOnly vs KeepPlusMarginal
    raw_base = jwa.load_joint_base()
    m_map = wkl.load_margin_map()
    base = dict(raw_base)
    for k in ("d21_80", "d25_80"):
        base[k] = wkl.apply_f061_l4(raw_base[k], raw_base["prev_all"], m_map)

    keep_core = set(df_r.loc[df_r["verdict"] == "KEEP", "id"])
    keep_non_zombie = set(df_r.loc[~df_r["verdict"].isin(["RETIRE_ZOMBIE", "RETIRE_TOXIC"]), "id"])
    cf_rows = []
    for tag, wf in [("00_Narrow_Only", set()), ("01_Wide20_Current", {x["id"] for x in wide_items}), ("02_Keep_L1_Only", keep_core), ("03_Keep_NonToxicNonZombie", keep_non_zombie)]:
        v2, v3 = jwa.assemble_joint_dfs(base, main_flags, wf, sh_cb_mode="CB_thresh5_preW1", use_pack_fg=True, k_cap=1, k_col="k_wide")
        sim = wkl.run_joint_sim(base, v2, v3)
        win = wkl.eval_sim_windows(sim)
        for wn in ("P1_Old", "P2_2025", "P3_1Y", "P4_Recent"):
            cf_rows.append({"cfg": tag, "win": wn, "n": win[wn]["n"], "wide_n": win[wn]["wide_n"], "wr%": win[wn]["wr%"], "nav80x": win[wn]["nav_80x"], "mdd%": win[wn]["mdd%"]})
    cf_df = pd.DataFrame(cf_rows)
    cf_df.to_csv(c26.OUT_DIR / "wide_k1_counterfactual_joint.csv", index=False)
    print("\n=== COUNTERFACTUAL JOINT BACKTEST ===")
    print(cf_df.to_string(index=False))
    print(f"[step3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
