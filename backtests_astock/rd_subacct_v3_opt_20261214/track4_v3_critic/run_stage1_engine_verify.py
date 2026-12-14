#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_stage1_engine_verify.py — Parity check + Stage 1 baseline Tier-2 09:25 Unconditional Yield benchmark."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
for _p in (CUR, W3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import (  # noqa: E402
    eval_tier2_config,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)


def load_baseline_strats() -> dict[str, pd.DataFrame]:
    uni = pd.read_parquet(SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt/subacct_unified_ledger.parquet")
    y4_all = pd.read_parquet(SIM / "backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban/y3_y4_trades.parquet")
    y4 = y4_all[(y4_all["strategy_id"] == "Y4a_GZB_10_O10_60") & (y4_all["exit_mode"] == "T1_C")].copy()
    y5_all = pd.read_parquet(SIM / "backtests_astock/rd_youzi_full_playbook_20261214/w3_c4_refine_and_zhongjun/y5_y6_trades.parquet")
    y5 = y5_all[y5_all["family"].astype(str).str.startswith("Y5")].copy()
    y5["score"] = y5["t1_amt_yi"].fillna(0.0)
    return {
        "A_Combo": uni[uni["subacct_id"] == "A_Combo_b35_C3A14"].copy(),
        "Y5": y5,
        "Y4a": y4,
        "D1_M5b": uni[uni["subacct_id"] == "D1_M5b_exS4_A14_T1"].copy(),
        "R_C1": uni[uni["subacct_id"] == "R_C1_DeepDip_GE13T"].copy(),
        "B_20cm": uni[uni["subacct_id"] == "B_duli20cm_Cap2_TR8D3C"].copy(),
    }


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]

    # 1. Zero-Injection Parity Check at 80bps vs canonical S5.0 cache
    p2 = run_s5_tier2_forward_mirror(
        base["assets"], cache["v2_p13"], None, {}, ctx["rk_h"], cache["cal_h"],
        prev_all, rp["hs300_map"], fee_bps=80.0, preempt_bps=30.0, yield_mode="plan_A", ice_3d_map=rp["ice_3d_max"],
    )
    p3 = run_s5_tier2_forward_mirror(
        base["assets"], cache["v3_clean"], None, {}, ctx["rk_l"], cache["cal_l"],
        prev_all, rp["hs300_map"], fee_bps=80.0, preempt_bps=30.0, yield_mode="plan_A",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    d_m2 = abs(float(np.prod(1.0 + p2["dr"])) - float(np.prod(1.0 + cache["r2_p13"]["dr"])))
    d_m3 = abs(float(np.prod(1.0 + p3["dr"])) - float(np.prod(1.0 + cache["r3_clean"]["dr"])))
    print(f"[PARITY 80bps] M2 diff={d_m2:.2e} (n={len(p2['tdf'])} vs {len(cache['r2_p13']['tdf'])}) | M3 diff={d_m3:.2e} (n={len(p3['tdf'])} vs {len(cache['r3_clean']['tdf'])})")
    assert d_m2 < 1e-4 and d_m3 < 1e-4, f"Parity failed: {d_m2}, {d_m3}"

    base_res = {}
    for fb in (120.0, 150.0):
        base_res[fb] = {
            "r2": run_s5_tier2_forward_mirror(base["assets"], cache["v2_p13"], None, {}, ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", ice_3d_map=rp["ice_3d_max"]),
            "r3": run_s5_tier2_forward_mirror(base["assets"], cache["v3_clean"], None, {}, ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"]),
        }

    raw_strats = load_baseline_strats()
    all_codes = set()
    for df in raw_strats.values():
        all_codes.update(df["code6"].astype(str).str.zfill(6).tolist())
    stk_map = load_universal_stk_map(all_codes)
    print(f"Loaded universal 10cm+20cm stk_map for {len(stk_map)} codes in {time.time()-t0:.1f}s")

    def _prep(name: str, min_amt: float | None, sp: float = 0.0) -> pd.DataFrame:
        return prepare_tier2_candidates(raw_strats[name], name, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt, sub_prio=sp)

    configs: list[tuple[str, pd.DataFrame | None, str]] = [
        ("00_S5_BASE", None, "plan_A"),
    ]
    for sname in ("A_Combo", "Y5", "Y4a", "D1_M5b", "R_C1", "B_20cm"):
        for amt_tag, min_amt in [("ALL", None), ("GE13T", 1.3)]:
            t2_df = _prep(sname, min_amt, 0.0)
            for ym in ("plan_A", "plan_B"):
                configs.append((f"{sname}_{amt_tag}_{ym}", t2_df, ym))

    # Combined Tier-2 stacks (priority: A_Combo > Y5 > Y4a > R_C1 > D1_M5b > B_20cm)
    for st_tag, names, min_amt in [
        ("STACK_ACombo_Y5_GE13T", ["A_Combo", "Y5"], 1.3),
        ("STACK_ACombo_Y5_Y4a_GE13T", ["A_Combo", "Y5", "Y4a"], 1.3),
        ("STACK_ACombo_Y5_Y4a_C1_GE13T", ["A_Combo", "Y5", "Y4a", "R_C1"], 1.3),
        ("STACK_ALL6_GE13T", ["A_Combo", "Y5", "Y4a", "R_C1", "D1_M5b", "B_20cm"], 1.3),
    ]:
        stk_df = pd.concat([_prep(n, min_amt, i * 0.1) for i, n in enumerate(names)], ignore_index=True)
        for ym in ("plan_A", "plan_B"):
            configs.append((f"{st_tag}_{ym}", stk_df, ym))

    rows, full_json = [], {}
    b120_m2 = eval_tier2_config(ctx, base_res, None, stk_map, "00_S5_BASE", "plan_A")["by_fee"][120]["M2"]["nav"]
    b120_m3 = eval_tier2_config(ctx, base_res, None, stk_map, "00_S5_BASE", "plan_A")["by_fee"][120]["M3"]["nav"]

    for tag, t2_df, ym in configs:
        res = eval_tier2_config(ctx, base_res, t2_df, stk_map, tag, yield_mode=ym, fee_list=(120.0, 150.0), preempt_bps=30.0)
        full_json[tag] = res
        f120, f150 = res["by_fee"][120], res["by_fee"][150]
        rows.append({
            "tag": tag, "yield_mode": ym,
            "M2_n_t2": f120["M2"]["n_t2"], "M2_drop": f120["drop_s5_M2"], "M2_blk": f120["blk_M2"],
            "M2_120x": f120["M2"]["nav"], "M2_lift%": round((f120["M2"]["nav"] / b120_m2 - 1.0) * 100.0, 2),
            "P1a_120x": f120["P1a"]["nav"], "M2_mdd120": f120["M2"]["mdd%"],
            "M3_n_t2": f120["M3"]["n_t2"], "M3_t2_wr%": f120["M3"]["t2_wr%"],
            "M3_y_n": f120["M3"]["t2_yield_n"], "M3_untrig_y": f120["untrig_y_M3"],
            "M3_drop": f120["drop_s5_M3"], "M3_blk": f120["blk_M3"],
            "M3_120x": f120["M3"]["nav"], "M3_lift120%": round((f120["M3"]["nav"] / b120_m3 - 1.0) * 100.0, 2),
            "M3_ex1_120x": f120["M3"]["nav_exTop1"], "M3_ex3_120x": f120["M3"]["nav_exTop3"],
            "M3_mdd120": f120["M3"]["mdd%"], "26H2_120x": f120["26H2"]["nav"],
            "M3_150x": f150["M3"]["nav"], "M3_mdd150": f150["M3"]["mdd%"],
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(CUR / "stage1_tier2_baseline_benchmark.csv", index=False)
    with open(CUR / "stage1_tier2_baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_json, f, ensure_ascii=False, indent=2)
    print(f"\n[STAGE 1 VERIFY DONE in {time.time()-t0:.1f}s]")
    show_c = ["tag", "M2_n_t2", "M2_drop", "M2_blk", "M2_lift%", "M3_n_t2", "M3_y_n", "M3_untrig_y", "M3_drop", "M3_blk", "M3_120x", "M3_lift120%", "M3_ex3_120x", "M3_mdd120", "26H2_120x", "M3_150x"]
    print(out_df[show_c].to_string(index=False))


if __name__ == "__main__":
    main()
