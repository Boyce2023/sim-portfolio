#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_s5_loader.py — Build & cache BND4_REF3_P13 + s_5ban[1.3T,2.2T) baseline & 4 subaccounts."""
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
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W3_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PKL = W3_DIR / "s5_p13_baseline_cache.pkl"

for _p in (S5_DIR / "gate5_s5", S5_DIR / "tier3", S5_DIR / "regime_prio", S5_DIR / "transient_26h2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _g5_helper as gh  # noqa: E402
import _s5_portfolio as s5p  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402


def build_and_cache_s5_p13() -> dict[str, Any]:
    if CACHE_PKL.exists():
        with open(CACHE_PKL, "rb") as f:
            return pickle.load(f)

    env = gh.load_track1_env()
    st, hub, sp = env["st"], env["hub"], env["specs_map"]
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]

    def _cl(cid: str, trk: str) -> dict[str, Any]:
        d = dict(sp[cid])
        d["track"] = trk
        return d

    specs_p13 = [
        _cl("G2_1to2_S1c_exit0935", "AMT_13T"),
        _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"),
        _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"),
        _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"),
    ]
    v2_p13 = s5p._filter_nopromote_pool(
        st["b2_rk1"], specs_p13, hub, mkt_amt_t, prev_all, st["thr_1to2"],
        "TIERED_CUSTOM", env["tox_lu"], env["ov_maps"], env["sfc_map"],
    )
    v3_g5 = s5p._filter_nopromote_pool(
        st["b3_rk1"], specs_p13, hub, mkt_amt_t, prev_all, st["thr_1to2"],
        "TIERED_CUSTOM", env["tox_lu"], env["ov_maps"], env["sfc_map"],
    )
    r2_p13 = fe.run_daybyday_forward_mirror(
        base["assets"], v2_p13, st["rk2"], base["cal_h"], prev_all,
        rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"],
    )
    r3_g5 = fe.run_daybyday_forward_mirror(
        base["assets"], v3_g5, st["rk3"], base["cal_l"], prev_all,
        rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"],
        apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
    )

    # S5 Clean: BND4_REF3_P13 on main9 + s_5ban [1.3T, 2.2T) across M3 (duli_20cm isolated)
    t0_df = pd.read_parquet(S5_DIR / "regime_prio/tier0_full_25_26_pit.parquet")
    cal_l_set = set(base["cal_l"])
    t5_clean = t0_df[
        (t0_df["sid"] == "s_5ban") & t0_df["buy_date"].isin(cal_l_set)
        & (t0_df["amt_t1_T"] >= 1.3) & (t0_df["amt_t1_T"] < 2.2)
    ].copy()
    v3_main9 = v3_g5[~v3_g5["sid"].isin(["s_5ban", "s_duli_20cm"])].copy()
    v3_clean = pd.concat([v3_main9, t5_clean], ignore_index=True)

    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_p01 = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)
    r3_clean = fe.run_daybyday_forward_mirror(
        base["assets"], v3_clean, rk_p01, base["cal_l"], prev_all,
        rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"],
        apply_u1_zdjk=True, apply_u6_5ban_amt=False,
        mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
    )
    rk_p125 = rpe.make_regime_rank_fn(amt_t1_by_dt, {**rpc.S45_PRIO_DEFAULT, "s_5ban": 12.5}, rpc.S45_SUB_DEFAULT, [], True)
    r3_clean_p125 = fe.run_daybyday_forward_mirror(
        base["assets"], v3_clean, rk_p125, base["cal_l"], prev_all,
        rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"],
        apply_u1_zdjk=True, apply_u6_5ban_amt=False,
        mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
    )

    payload = {
        "v2_p13": v2_p13, "v3_g5": v3_g5, "v3_clean": v3_clean,
        "r2_p13": {k: r2_p13[k] for k in ("cal", "dr", "c300", "tdf")},
        "r3_g5": {k: r3_g5[k] for k in ("cal", "dr", "c300", "tdf")},
        "r3_clean": {k: r3_clean[k] for k in ("cal", "dr", "c300", "tdf")},
        "r3_clean_p125": {k: r3_clean_p125[k] for k in ("cal", "dr", "c300", "tdf")},
        "cal_h": list(base["cal_h"]), "cal_l": list(base["cal_l"]),
        "prev_all": prev_all, "mkt_amt_t": mkt_amt_t,
        "hs300_map": rp["hs300_map"], "ice_3d_max": rp["ice_3d_max"],
    }
    with open(CACHE_PKL, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return payload
