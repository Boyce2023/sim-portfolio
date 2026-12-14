#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2a_common.py — Shared loader & D15+luck-strip helpers for Wave 2A Main Factor Trim."""
from __future__ import annotations

import os, pickle, sys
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
OUT_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim"
OUT_DIR.mkdir(parents=True, exist_ok=True)
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
CACHE_PKL = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"

for _p in (S5_DIR / "gate5_s5", S5_DIR / "tier3", S5_DIR / "regime_prio"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _g5_helper as gh  # noqa: E402
import _s5_metrics as s5m  # noqa: E402
import _s5_portfolio as s5p  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402

MAIN_10_SIDS = [
    "s_5ban", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2",
    "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
]


def load_s5_env() -> dict[str, Any]:
    cache = pickle.load(open(CACHE_PKL, "rb"))
    st = s5p.prepare_portfolio_state(gh.eg5.init_era_gate5())
    all_dts = sorted(set(cache["cal_h"]) | set(cache["cal_l"]))
    amt_t1_by_dt = {d: float(cache["mkt_amt_t"].get(cache["prev_all"].get(d, ""), np.nan)) for d in all_dts}
    rk_p01 = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)
    rk_p125 = rpe.make_regime_rank_fn(amt_t1_by_dt, {**rpc.S45_PRIO_DEFAULT, "s_5ban": 12.5}, rpc.S45_SUB_DEFAULT, [], True)
    return {"cache": cache, "st": st, "amt_t1_by_dt": amt_t1_by_dt, "rk_p01": rk_p01, "rk_p125": rk_p125}


def run_s5_pair(env: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame, rk3=None) -> tuple[dict[str, Any], dict[str, Any]]:
    st, cache = env["st"], env["cache"]
    base = st["ctx"]["base"]
    rk3_use = rk3 or env["rk_p01"]
    r2 = fe.run_daybyday_forward_mirror(
        base["assets"], v2, st["rk2"], cache["cal_h"], cache["prev_all"], cache["hs300_map"], "080", ice_3d_map=cache["ice_3d_max"],
    )
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, rk3_use, cache["cal_l"], cache["prev_all"], cache["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=cache["mkt_amt_t"], ice_3d_map=cache["ice_3d_max"],
    )
    return r2, r3


def enrich_w8(st: dict[str, Any], r2: dict[str, Any], r3: dict[str, Any]) -> dict[str, dict[str, Any]]:
    w8 = s5m.eval_all_8_windows(st, r2, r3)
    ry3 = s5m.stitch_y3(r2, r3)
    for lbl, ep, lo, hi in s5m.get_8_windows(st["hi_l"]):
        rr = r2 if ep == "M2" else (ry3 if ep == "Y3" else r3)
        tdf = rr["tdf"]
        sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else pd.DataFrame()
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([], float)
        if len(rets) > 1 and np.max(rets) > 0:
            ex1_avg = float(np.delete(rets, int(np.argmax(rets))).mean() * 100.0)
        else:
            ex1_avg = float(rets.mean() * 100.0) if len(rets) else 0.0
        w8[lbl]["exTop1_avg%"] = round(ex1_avg, 2)
        w8[lbl]["arith_ex300_80pp"] = round((w8[lbl]["nav_80x"] - w8[lbl]["c300_x"]) * 100.0, 1)
        w8[lbl]["arith_ex300_120pp"] = round((w8[lbl]["nav_120x"] - w8[lbl]["c300_x"]) * 100.0, 1)
    return w8
