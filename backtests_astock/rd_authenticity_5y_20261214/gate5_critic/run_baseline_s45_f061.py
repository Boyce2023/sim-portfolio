#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_baseline_s45_f061.py — Run & verify exact S4.5+F061 Gate 5 baseline."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = Path(__file__).resolve().parent
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (LINE23, OLD_T3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import calc_120bps_daily_nav
from _atomic_joint_engine import assemble_with_hooks, init_s45_context
from run_partA_gate5 import _l4_f061_hook
import _fm_daybyday_engine as fe
import _jw_common as jwc


def _dew_ret(tdf: pd.DataFrame, lo: str, hi: str) -> dict[str, float]:
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    if sub.empty:
        return {"days": 0, "dew_avg%": 0.0, "dew_wr%": 0.0}
    g = sub.groupby("buy_date")["net_ret"].mean()
    return {"days": int(len(g)), "dew_avg%": round(float(g.mean() * 100), 3), "dew_wr%": round(float((g > 0).mean() * 100), 1)}


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    base = ctx["base"]
    rp = base["raw_pit"]
    b2, b3 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    hi_l = str(base["cal_l"][-1])
    wins = [
        ("M2_Hist9S", r2, "2021-11-16", "2024-12-31"),
        ("IS_21_23", r2, "2021-11-16", "2023-12-31"),
        ("Y2024", r2, "2024-01-01", "2024-12-31"),
        ("M3_Live2Y", r3, "2025-02-13", hi_l),
        ("Y2025", r3, "2025-02-13", "2025-12-31"),
        ("OOS_2026", r3, "2026-01-01", hi_l),
    ]
    summary = {"cal_h_range": [str(base["cal_h"][0]), str(base["cal_h"][-1]), len(base["cal_h"])],
               "cal_l_range": [str(base["cal_l"][0]), hi_l, len(base["cal_l"])], "windows": {}}
    for lbl, r, lo, hi in wins:
        m = fe.calc_full_d15_metrics(r["dr"], r["dr"], r["c300"], r["tdf"], r["cal"], lo, hi)
        nav120, _ = calc_120bps_daily_nav(r, lo, hi)
        dew = _dew_ret(r["tdf"], lo, hi)
        summary["windows"][lbl] = {**m, "nav_120x": nav120, **dew}
        print(f"[{lbl:10s}] {lo}..{hi} | n={m['n']:3d} | 80bps={m['nav_80x']:10.2f}x (120bps={nav120:9.2f}x) | HS300={m['c300_x']:.4f}x | geoEx300={m['geo_ex300_x']:10.2f}x | MDD={m['mdd%']:6.2f}% | WR={m['wr%']:4.1f}% | PLR={m['plr']:.2f} | DEW={dew['dew_avg%']:+.2f}%", flush=True)

    (OUT / "baseline_s45_f061.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    r2["tdf"].to_csv(OUT / "base_m2_trades.csv", index=False)
    r3["tdf"].to_csv(OUT / "base_m3_trades.csv", index=False)
    print(f"[DONE in {time.time()-t0:.1f}s] cal_h={summary['cal_h_range']} cal_l={summary['cal_l_range']}", flush=True)


if __name__ == "__main__":
    main()
