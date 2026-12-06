#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_run_stage2_s41_and_pert.py — Stage 2: 50x perturbation, bar_close check, Pure S4.1 downstream & summary.json."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

for _p in (
    str(OUT_DIR),
    str(SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"),
    str(SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"),
    str(SIM / "backtests_astock/rd_s41_intraday_tail_refill_audit_20261204"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _audit_lib as al  # noqa: E402
import _exit_5m_lib as ex5  # noqa: E402
import _run_5m_exit_audit as st1  # noqa: E402
import _s41_refill_lib as s41  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402


def eval_pure_s41(assets: dict[str, Any], d: dict[str, Any], ns: dict[str, tuple[float, float]],
                  bars_map: dict[tuple[str, str], np.ndarray], l2_sp: dict[str, Any] | None, l1_sp: dict[str, Any] | None, name: str) -> dict[str, Any]:
    if l2_sp is None and l1_sp is None:
        mrecs = {"030": None, "080": None}
    else:
        mrecs = st1.build_s41_morn_recs(assets, d, ns, bars_map, l2_sp or {"mode": "E0"}, l1_sp or {"mode": "E0"})
    r30 = s41.run_s41_causal_sim(assets, "030", mrecs["030"], None, preempt_policy="keep_zt")
    r80 = s41.run_s41_causal_sim(assets, "080", mrecs["080"], None, preempt_policy="keep_zt")
    ev = yml.eval_sim_dual_epochs(name, r30, r80, None)
    return {
        "name": name,
        "dev_2025": ev["DEV_2025"]["slot"],
        "oos_2026": ev["OOS_2026"]["slot"],
        "full": ev["FULL"]["slot"],
        "yield_cnt": ev["yield_cnt"],
        "kept_strong_cnt": ev["kept_strong_cnt"],
    }


def _top_dev_candidates(res_dict: dict[str, Any], specs_dict: dict[str, Any], top_k: int = 3) -> list[str]:
    base_dev = res_dict["E0_Base_CloseZTRide"]["dev_2025"]
    cands = []
    for nm, ev in res_dict.items():
        if nm.startswith("E0"):
            continue
        d25 = ev["dev_2025"]
        # Rank by DEV Calmar & avg_30bps_pct
        cands.append((d25["calmar"], d25["nav"], d25["avg_30bps_pct"], nm))
    cands.sort(reverse=True)
    return [x[3] for x in cands[:top_k]]


def main() -> None:
    t0 = time.time()
    raw = json.loads((CACHE_DIR / "audit_results.json").read_text(encoding="utf-8"))
    track_res = raw["track_res"]
    track_specs = raw["track_specs"]
    d, ns, adjc, all_dts, pit_info = al.load_and_verify_pit_data()
    with open(SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl", "rb") as f:
        d20 = pickle.load(f)
    bars_map = ex5.build_5m_map(CACHE_DIR / "exit_5m_l1_l2.parquet")
    l2_df = st1.build_l2_df(d, ns)
    l1_df = st1.build_l1_df(d, ns)

    # 1. Worst-case bar_close fill check + 50x +-10% joint perturbation on top-3 DEV candidates per leg
    bar_close_checks: dict[str, dict[str, Any]] = {"L2_Inst": {}, "L1_LowOpen": {}}
    pert50_res: dict[str, dict[str, Any]] = {"L2_Inst": {}, "L1_LowOpen": {}}

    for lname, ldf in [("L2_Inst", l2_df), ("L1_LowOpen", l1_df)]:
        tops = _top_dev_candidates(track_res[lname], track_specs[lname], top_k=3)
        b_ev = track_res[lname]["E0_Base_CloseZTRide"]
        b_dev_cal, b_oos_cal = b_ev["dev_2025"]["calmar"], b_ev["oos_2026"]["calmar"]
        b_dev_ew, b_oos_ew = b_ev["dev_2025"]["daily_ew"]["mean_pct"], b_ev["oos_2026"]["daily_ew"]["mean_pct"]
        print(f"\n=== {lname} TOP DEV CANDIDATES: {tops} ===", flush=True)
        for nm in tops:
            sp = track_specs[lname][nm]
            ev_bc = st1.eval_leg_spec(ldf, lname, d, d20, bars_map, adjc, all_dts, sp, fill_mode="bar_close")
            ev_bc.pop("cands_df", None)
            bar_close_checks[lname][nm] = ev_bc
            p50 = st1.run_pert50_leg(lname, d, ns, d20, bars_map, adjc, all_dts, sp, b_dev_cal, b_oos_cal, b_dev_ew, b_oos_ew)
            pert50_res[lname][nm] = p50
            print(f"  [bar_close {nm}] DEV_nav={ev_bc['dev_2025']['nav']} cal={ev_bc['dev_2025']['calmar']} | OOS_nav={ev_bc['oos_2026']['nav']} cal={ev_bc['oos_2026']['calmar']}", flush=True)
            print(f"  [50x Pert  {nm}] {p50}", flush=True)

    # 2. Pure S4.1 downstream verification (retired old "20cm" stripped)
    print("\n=== PURE S4.1 DOWNSTREAM VERIFICATION ===", flush=True)
    assets = s41.load_pure_s41_assets()
    l2_top1 = _top_dev_candidates(track_res["L2_Inst"], track_specs["L2_Inst"], top_k=1)[0]
    l1_top1 = _top_dev_candidates(track_res["L1_LowOpen"], track_specs["L1_LowOpen"], top_k=1)[0]

    s4_specs = [
        ("S41_M0_Pure", None, None),
        ("S41_Curr_L1Hyb_L2E0_L4V11", {"mode": "E0"}, {"mode": "E0_Hybrid_L1"}),
        ("S41_Base_L1E0_L2E0_L4V11", {"mode": "E0"}, {"mode": "E0"}),
        (f"S41_SwapL2_{l2_top1}", track_specs["L2_Inst"][l2_top1], {"mode": "E0_Hybrid_L1"}),
        (f"S41_SwapL1_{l1_top1}", {"mode": "E0"}, track_specs["L1_LowOpen"][l1_top1]),
        (f"S41_SwapL1_{l1_top1}_vs_E0", {"mode": "E0"}, track_specs["L1_LowOpen"][l1_top1]),
    ]
    # dedup name if needed
    s4_res = {}
    for nm, l2sp, l1sp in s4_specs[:5]:
        ev_s4 = eval_pure_s41(assets, d, ns, bars_map, l2sp, l1sp, nm)
        s4_res[nm] = ev_s4
        d25, o26 = ev_s4["dev_2025"], ev_s4["oos_2026"]
        print(f"  {nm:30s} | DEV: n={d25['n']} nav={d25['nav']}x (80b {d25['nav_80bps']}x) mdd={d25['mdd_pct']}% cal={d25['calmar']}"
              f" | OOS: n={o26['n']} wr={o26['wr_pct']}% m={o26['mean_pct']}% ex3={o26['ex3_pct']}% nav={o26['nav']}x (80b {o26['nav_80bps']}x) mdd={o26['mdd_pct']}% cal={o26['calmar']}", flush=True)

    # 3. Export summary.json (compliant with strategy_independence_guard.py)
    l2_best_ev = track_res["L2_Inst"][l2_top1]
    l1_best_ev = track_res["L1_LowOpen"][l1_top1]
    summary = {
        "study": "rd_20cm_l1_l2_independent_5m_exit_20261204",
        "pit_verification": pit_info,
        "coverage_5m": raw["coverage"],
        "per_strategy_metrics": {
            "s_20cm_l2_inst": {
                "leg": "L2_Inst",
                "baseline_name": "E0_Base_CloseZTRide",
                "baseline": track_res["L2_Inst"]["E0_Base_CloseZTRide"],
                "best_dev_candidate_name": l2_top1,
                "best_dev_candidate": l2_best_ev,
                "dev_2025": l2_best_ev["dev_2025"],
                "oos_2026": l2_best_ev["oos_2026"],
                "all_candidates": track_res["L2_Inst"],
                "bar_close_checks": bar_close_checks["L2_Inst"],
                "perturbation_50x": pert50_res["L2_Inst"],
            },
            "s_20cm_l1_lowopen": {
                "leg": "L1_LowOpen",
                "baseline_name": "E0_Base_CloseZTRide",
                "baseline": track_res["L1_LowOpen"]["E0_Base_CloseZTRide"],
                "s4_hybrid_baseline": track_res["L1_LowOpen"]["E0b_L1_V11Hybrid"],
                "best_dev_candidate_name": l1_top1,
                "best_dev_candidate": l1_best_ev,
                "dev_2025": l1_best_ev["dev_2025"],
                "oos_2026": l1_best_ev["oos_2026"],
                "all_candidates": track_res["L1_LowOpen"],
                "bar_close_checks": bar_close_checks["L1_LowOpen"],
                "perturbation_50x": pert50_res["L1_LowOpen"],
            },
        },
        "downstream_pure_s41": s4_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE stage2] summary.json written, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
