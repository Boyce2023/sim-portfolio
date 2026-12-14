#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_joint_eval.py — Track 1: Strict S5.0 idle-day filler evaluator with casc/stCasc/stTop1/120bps."""
from __future__ import annotations

import json, os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W3_DIR = Path(__file__).resolve().parent
S5_DIR = W3_DIR.parent.parent / "rd_s5_3tier_nopromote_20261214"
LINE23 = W3_DIR.parent.parent / "rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
JW_DIR = W3_DIR.parent.parent / "rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
WAVE5B = W3_DIR.parent.parent / "rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
for _p in (W3_DIR, S5_DIR / "tier3", S5_DIR / "regime_prio", LINE23, JW_DIR, WAVE5B):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_s5_loader import build_and_cache_s5_p13  # noqa: E402
from _atomic_common import calc_120bps_daily_nav  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402


def load_track1_fast_ctx() -> dict[str, Any]:
    cache = build_and_cache_s5_p13()
    base = jwa.load_joint_base()
    rp = base["raw_pit"]
    s5_cal = pd.read_parquet(W3_DIR / "s5_daily_occupancy_calendar.parquet")
    all_dts = sorted(set(cache["cal_h"]) | set(cache["cal_l"]))
    amt_t1_by_dt = {d: float(rp["mkt_amt_t"].get(base["prev_all"].get(d, ""), np.nan)) for d in all_dts}
    pm_fill = {**rpc.S45_PRIO_DEFAULT, "ld_filler": 14.0}
    rk_h = rpe.make_regime_rank_fn(amt_t1_by_dt, {**base["pm_h"], "ld_filler": 14.0}, base["sp_h"], [], True)
    rk_l = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_fill, rpc.S45_SUB_DEFAULT, [], True)
    return {"cache": cache, "base": base, "s5_cal": s5_cal, "rk_h": rk_h, "rk_l": rk_l}


def _win_stats(r_res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    m = fe.calc_full_d15_metrics(r_res["dr"], r_res["dr"], r_res["c300"], r_res["tdf"], r_res["cal"], lo, hi)
    nav120, mdd120 = calc_120bps_daily_nav(r_res, lo, hi)
    c300 = float(m["c300_x"])
    return {
        "n": int(m["n"]), "wr%": round(float(m["wr%"]), 1),
        "nav_80x": round(float(m["nav_80x"]), 2), "nav_120x": round(float(nav120), 2),
        "mdd_80%": round(float(m["mdd%"]), 2), "mdd_120%": round(float(mdd120), 2),
        "ex300_80x": round(float(m["geo_ex300_x"]), 2),
        "ex300_120x": round(float(nav120) / max(c300, 1e-9), 2),
    }


def eval_s5_idle_filler(
    t1_ctx: dict[str, Any], tag: str, cand_df: pd.DataFrame, keep_zt_yield: bool = False,
) -> dict[str, Any]:
    """Inject candidate ONLY on S5.0 idle days at lowest priority (p=14.0) and run full forward mirror."""
    cache, base, s5_cal = t1_ctx["cache"], t1_ctx["base"], t1_ctx["s5_cal"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    idle_0925 = set(s5_cal.loc[s5_cal["s5_is_idle_0925"], "date"].astype(str))
    idle_eod = set(s5_cal.loc[s5_cal["s5_is_idle_eod"], "date"].astype(str))
    cal_h_s, cal_l_s = set(cache["cal_h"]), set(cache["cal_l"])
    sid_use = "s_20cm_l1_lowopen" if keep_zt_yield else "ld_filler"

    rows = []
    for r in cand_df.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        bh = int(getattr(r, "buy_hhmm", 925))
        if bd not in (cal_h_s | cal_l_s):
            continue
        if bh <= 925 and bd not in idle_0925:
            continue
        if bh > 925 and bd not in idle_eod:
            continue
        sd = str(r.sig_date)[:10]
        zd_k = prev_all.get(bd, sd) if bh >= 1450 else sd
        segs = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
        if not segs:
            continue
        nr_mtm = float(np.prod([float(m) for _, m in segs]) - 1.0)
        if not np.isfinite(nr_mtm):
            continue
        rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": bh,
            "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
            "code6": str(r.code6).zfill(6), "name": str(r.name),
            "sid": sid_use, "strategy": sid_use, "tier": "ld_filler",
            "score": float(getattr(r, "score", 0.0)),
            "net_ret": nr_mtm,
            "is_untrig": False, "mtm_pairs_json": str(r.mtm_pairs_json),
            "tie_amt_bps": float(getattr(r, "tie_amt_bps", 0.0) or 0.0),
            "is_wide": False, "mkt_ice_3d_max": int(rp["ice_3d_max"].get(zd_k, 0)),
        })
    f_df = pd.DataFrame(rows)
    # Use a distinct ranglu sid? Wait: s_20cm_l1_lowopen has prio 13.3 in S45_PRIO_DEFAULT, and only fills idle days (so never competes on buy day)!
    # Wait: on T+1, s_20cm_l1_lowopen triggers KeepZT yield in fe.run_daybyday_forward_mirror against sids NOT in ranglu_sids!
    # To avoid confusion in tdf sid counts, mark injected rows with tier="ld_filler_keepzt"!
    if keep_zt_yield and not f_df.empty:
        f_df["tier"] = "ld_filler_keepzt"
    f_h = f_df[f_df["buy_date"].isin(cal_h_s)] if not f_df.empty else f_df
    f_l = f_df[f_df["buy_date"].isin(cal_l_s)] if not f_df.empty else f_df
    v2_i = pd.concat([cache["v2_p13"], f_h], ignore_index=True)
    v3_i = pd.concat([cache["v3_clean"], f_l], ignore_index=True)

    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2_i, t1_ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3_i, t1_ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    lk2 = jwe._strip_luck_joint(base["assets"], cache["v2_p13"], cache["r2_p13"]["tdf"], v2_i, r2["tdf"], t1_ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], cache["v3_clean"], cache["r3_clean"]["tdf"], v3_i, r3["tdf"], t1_ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], base["zdjk_fn"], True, False, rp["mkt_amt_t"], rp["ice_3d_max"], True)

    hi_l = cache["cal_l"][-1]
    return {
        "tag": tag,
        "fill_n_M2": int(r2["tdf"]["tier"].isin(["ld_filler", "ld_filler_keepzt"]).sum()) if not r2["tdf"].empty else 0,
        "fill_n_M3": int(r3["tdf"]["tier"].isin(["ld_filler", "ld_filler_keepzt"]).sum()) if not r3["tdf"].empty else 0,
        "drop_M2": lk2["drop_n"], "casc_M2": lk2["casc_n"], "stC_M2": lk2["stripCasc_80x"], "st1_M2": lk2["stripTop1_80x"],
        "drop_M3": lk3["drop_n"], "casc_M3": lk3["casc_n"], "stC_M3": lk3["stripCasc_80x"], "st1_M3": lk3["stripTop1_80x"],
        "P1a": _win_stats(r2, "2021-11-16", "2024-09-23"),
        "P1b": _win_stats(r2, "2024-09-24", "2024-12-31"),
        "M2": _win_stats(r2, "2021-11-16", "2024-12-31"),
        "P2": _win_stats(r3, "2025-02-13", "2025-12-31"),
        "P3": _win_stats(r3, "2026-01-01", hi_l),
        "P4": _win_stats(r3, "2026-07-01", hi_l),
        "M3": _win_stats(r3, "2025-02-13", hi_l),
    }
