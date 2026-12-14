#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate5_baseline_decomp.py — Full S4.5+F061 Gate 5 baseline across 6 windows + per-leg breakdown."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
for _p in (
    HERE,
    SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace",
    SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def eval_gate5_windows(r2: dict[str, Any], r3: dict[str, Any], hi_l: str) -> dict[str, Any]:
    wins = [
        ("P1_Old", r2, "2021-11-16", "2024-12-31"),
        ("P2_2025", r3, "2025-02-13", "2025-12-31"),
        ("P3_1Y", r3, "2025-12-14", hi_l),
        ("Y2026_OOS", r3, "2026-01-01", hi_l),
        ("P4_Recent", r3, "2026-07-01", hi_l),
        ("P4_AugSens", r3, "2026-08-01", hi_l),
        ("M3_Live2Y", r3, "2025-02-13", hi_l),
    ]
    out: dict[str, Any] = {}
    for lbl, r, lo, hi in wins:
        m = fe.calc_full_d15_metrics(r["dr"], r["dr"], r["c300"], r["tdf"], r["cal"], lo, hi)
        nav120, _ = calc_120bps_daily_nav(r, lo, hi)
        sub = r["tdf"][(r["tdf"]["buy_date"] >= lo) & (r["tdf"]["buy_date"] <= hi)]
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([])
        st1 = float(np.prod(1.0 + np.sort(rets)[:-1])) if len(rets) > 1 else 1.0
        g = sub.groupby("buy_date")["net_ret"].mean() if not sub.empty else pd.Series(dtype=float)
        by_sid = {}
        if not sub.empty:
            for sid, sg in sub.groupby("sid"):
                sr = sg["net_ret"].to_numpy(float)
                by_sid[str(sid)] = {
                    "n": int(len(sr)), "nav80x": round(float(np.prod(1.0 + sr)), 3),
                    "wr%": round(float((sr > 0).mean() * 100.0), 1),
                    "avg%": round(float(sr.mean() * 100.0), 2),
                }
        out[lbl] = {
            "lo": lo, "hi": hi, "n": m["n"], "nav_80x": m["nav_80x"], "nav_120x": nav120,
            "c300_x": m["c300_x"], "geo_ex300_x": m["geo_ex300_x"], "mdd%": m["mdd%"],
            "wr%": m["wr%"], "plr": m["plr"], "avg%": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
            "stripTop1_x": round(st1, 3), "dew_avg%": round(float(g.mean() * 100.0), 2) if len(g) else 0.0,
            "by_sid": by_sid,
        }
    return out


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    base = ctx["base"]
    rp = base["raw_pit"]
    hi_l = str(base["cal_l"][-1])
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")

    def _run(hooks: dict[str, Any]):
        b2, b3 = assemble_with_hooks(ctx, hooks)
        r2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        return r2, r3

    r2_b, r3_b = _run(_l4_f061_hook())
    res_base = eval_gate5_windows(r2_b, r3_b, hi_l)
    # Test dropping L4_F04_zt60d_ge2 alone in Gate 5
    r2_z, r3_z = _run(_l4_f061_hook(zt60_drop_cond=lambda psub: np.ones(len(psub), dtype=bool)))
    res_z = eval_gate5_windows(r2_z, r3_z, hi_l)
    # Also compute exact stripCasc & stripTop1 for drop_L4_F04 vs base
    out = {"cutoff": hi_l, "baseline": res_base, "drop_L4_F04_zt60": res_z}
    (HERE / "gate5_baseline_decomp.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE in {time.time()-t0:.1f}s] cutoff={hi_l}")
    for lbl in ("P1_Old", "P2_2025", "P3_1Y", "Y2026_OOS", "P4_Recent", "P4_AugSens"):
        b, z = res_base[lbl], res_z[lbl]
        print(f"BASE {lbl:10s}: n={b['n']:3d} 80bps={b['nav_80x']:9.2f}x c300={b['c300_x']:.3f}x geoEx={b['geo_ex300_x']:9.2f}x mdd={b['mdd%']:6.2f}% wr={b['wr%']:4.1f}% avg={b['avg%']:+.2f}% st1={b['stripTop1_x']:.2f}x")
        print(f"dF04 {lbl:10s}: n={z['n']:3d} 80bps={z['nav_80x']:9.2f}x c300={z['c300_x']:.3f}x geoEx={z['geo_ex300_x']:9.2f}x mdd={z['mdd%']:6.2f}% wr={z['wr%']:4.1f}% avg={z['avg%']:+.2f}% st1={z['stripTop1_x']:.2f}x")
    print("\n=== BASE P4_Recent by_sid ===")
    for s, d in sorted(res_base["P4_Recent"]["by_sid"].items()):
        print(f"  {s:20s}: n={d['n']:2d} nav={d['nav80x']:6.3f}x wr={d['wr%']:4.1f}% avg={d['avg%']:+.2f}%")


if __name__ == "__main__":
    main()
