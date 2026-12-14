#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_gate5_lib.py — Shared 5-segment + M2/M3 Gate 5 Forward-Mirror engine for S4.5+F061."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/gate5_critic"
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (LINE23, OLD_T3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def get_era_windows(hi_l: str) -> list[tuple[str, str, str, str]]:
    """Return canonical 5-segment + M2/M3 windows: (label, epoch, lo, hi)."""
    return [
        ("P1a_21_24Q3", "M2", "2021-11-16", "2024-09-23"),
        ("P1b_24Q4_924", "M2", "2024-09-24", "2024-12-31"),
        ("P2_2025", "M3", "2025-02-13", "2025-12-31"),
        ("P3_2026_OOS", "M3", "2026-01-01", hi_l),
        ("P4_26H2", "M3", "2026-07-01", hi_l),
        ("M2_Hist9S", "M2", "2021-11-16", "2024-12-31"),
        ("M3_Live2Y", "M3", "2025-02-13", hi_l),
    ]


def init_era_gate5() -> dict[str, Any]:
    """Load exact S4.5+F061 baseline context, pools, and forward-mirror ledgers."""
    ctx = init_s45_context()
    base = ctx["base"]
    rp = base["raw_pit"]
    b2, b3 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rb2 = fe.run_daybyday_forward_mirror(
        base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080",
        ice_3d_map=rp["ice_3d_max"],
    )
    rb3 = fe.run_daybyday_forward_mirror(
        base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    return {
        "ctx": ctx, "b2": b2, "b3": b3, "rb2": rb2, "rb3": rb3,
        "rk2": rk2, "rk3": rk3, "hi_l": str(base["cal_l"][-1]),
    }


def eval_window_metrics(
    r_res: dict[str, Any], lo: str, hi: str,
    mkt_amt_t: dict[str, float], prev_all: dict[str, str],
) -> dict[str, Any]:
    """Compute full D15 + 120bps + DEW + stripTop1 + mkt_amt_t1 regime metrics for [lo, hi]."""
    m = fe.calc_full_d15_metrics(r_res["dr"], r_res["dr"], r_res["c300"], r_res["tdf"], r_res["cal"], lo, hi)
    nav120, mdd120 = calc_120bps_daily_nav(r_res, lo, hi)
    tdf = r_res["tdf"]
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)].copy()
    rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([], dtype=float)
    st1 = float(np.prod(1.0 + np.sort(rets)[:-1])) if len(rets) > 1 else 1.0
    bl7 = float((rets < -0.07).mean() * 100.0) if len(rets) else 0.0
    if not sub.empty:
        g = sub.groupby("buy_date")["net_ret"].mean()
        dew_avg, dew_wr = round(float(g.mean() * 100.0), 3), round(float((g > 0).mean() * 100.0), 1)
    else:
        dew_avg, dew_wr = 0.0, 0.0
    cal_w = [str(d) for d in r_res["cal"] if lo <= str(d) <= hi]
    amts = np.array([mkt_amt_t.get(prev_all.get(d, ""), np.nan) for d in cal_w], dtype=float)
    amts_v = amts[np.isfinite(amts)]
    t_amts = np.array([mkt_amt_t.get(prev_all.get(str(d)[:10], ""), np.nan) for d in sub["buy_date"]], dtype=float) if not sub.empty else np.array([])
    t_amts_v = t_amts[np.isfinite(t_amts)]
    by_sid = {}
    if not sub.empty:
        for sid, sg in sub.groupby("sid"):
            sr = sg["net_ret"].to_numpy(float)
            by_sid[str(sid)] = {
                "n": int(len(sr)), "nav80x": round(float(np.prod(1.0 + sr)), 3),
                "wr%": round(float((sr > 0).mean() * 100.0), 1),
                "avg%": round(float(sr.mean() * 100.0), 2),
                "bl7%": round(float((sr < -0.07).mean() * 100.0), 1),
            }
    c300 = float(m["c300_x"])
    ex120 = round(nav120 / c300, 2) if c300 > 0 else np.nan
    return {
        "lo": lo, "hi": hi, "tdays": len(cal_w), "n": int(m["n"]),
        "nav_80x": round(float(m["nav_80x"]), 2), "nav_120x": nav120,
        "c300_x": round(c300, 4), "geo_ex300_80x": round(float(m["geo_ex300_x"]), 2),
        "geo_ex300_120x": ex120, "mdd_80%": round(float(m["mdd%"]), 2), "mdd_120%": mdd120,
        "wr%": round(float(m["wr%"]), 1), "plr": round(float(m["plr"]), 2),
        "avg%": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
        "bl7%": round(bl7, 1), "dew_avg%": dew_avg, "dew_wr%": dew_wr,
        "stripTop1_80x": round(st1, 2), "calmar": round(float(m["calmar"]), 2),
        "amt_t1_med_T": round(float(np.median(amts_v)), 3) if len(amts_v) else np.nan,
        "amt_ge11_pct": round(float((amts_v >= 1.1).mean() * 100.0), 1) if len(amts_v) else 0.0,
        "amt_ge12_pct": round(float((amts_v >= 1.2).mean() * 100.0), 1) if len(amts_v) else 0.0,
        "amt_ge13_pct": round(float((amts_v >= 1.3).mean() * 100.0), 1) if len(amts_v) else 0.0,
        "amt_ge14_pct": round(float((amts_v >= 1.4).mean() * 100.0), 1) if len(amts_v) else 0.0,
        "amt_ge15_pct": round(float((amts_v >= 1.5).mean() * 100.0), 1) if len(amts_v) else 0.0,
        "trd_ge13_pct": round(float((t_amts_v >= 1.3).mean() * 100.0), 1) if len(t_amts_v) else 0.0,
        "by_sid": by_sid,
    }


def eval_all_7_windows(state: dict[str, Any], r2: dict[str, Any], r3: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Evaluate all 5 era segments + M2_Hist9S + M3_Live2Y."""
    base = state["ctx"]["base"]
    mkt_amt_t, prev_all = base["raw_pit"]["mkt_amt_t"], base["prev_all"]
    out: dict[str, dict[str, Any]] = {}
    for lbl, ep, lo, hi in get_era_windows(state["hi_l"]):
        rr = r2 if ep == "M2" else r3
        out[lbl] = eval_window_metrics(rr, lo, hi, mkt_amt_t, prev_all)
    return out
