#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b7_is_lock_candidates.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) final calibration & locking of top 3 candidate adapters
(including Tiered S3_D0 + Short-Slot Institutional Contrarian Card), BEFORE any OOS blind testing.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_midday_extension_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _midday_helpers as mh  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    ctx_tr = vs.load_v32_context(mh.r0.NF_TRUNC, Path("/tmp/v3_refine_bundle_trunc"), cutoff_str="2024-12-31")
    s3_res, _ = vs.sim_v32(ctx_tr, strat_spec={"S3": vs.V32_SPEC["S3"]}, mode="PURE_TIME_NO_SL",
                           arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    s3_tr = s3_res["trades"]
    # Build S3_D0 picks strictly IS
    s3_d0_picks: dict[int, list[dict]] = {}
    for tr in s3_tr.itertuples(index=False):
        ds = str(tr.entry_date)
        t_ad = env["d2i"].get(ds, -1)
        j_ad = env["c2j"].get(str(tr.code).zfill(6), -1)
        if t_ad >= 0 and j_ad >= 0 and env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad]:
            op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
            if -0.04 <= op_g <= 0.04:
                s3_d0_picks.setdefault(t_ad, []).append({
                    "j": j_ad, "code": str(tr.code).zfill(6), "name": str(tr.name),
                    "strat": "S3_D0", "slice_tag": "S3_D0", "score": float(tr.score),
                })

    nf_dir = env["nf_dir"]; cal = env["cal"]; T = env["T"]
    is_c = [t for t in range(1, T - 1) if env["c_strict_mask"][t]]
    t_arr = np.array(is_c, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    streak_prev = np.zeros(T, dtype=np.int32)
    cur = 0
    for t in range(T):
        streak_prev[t] = cur
        cur = 0 if env["st_busy"][t] else (cur + 1)
    sp_is = streak_prev[t_arr]

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool); trad_ts = _ts("tradable_T", bool); isst_ts = _ts("is_st", bool); gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed"); cr_ts = _ts("close_raw"); a20_ts = _ts("amt20_yi")
    op_t = env["op_ret"][t_arr]
    base_elig = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 3.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0) & np.isfinite(op_t)
    )
    r5 = _ts("r5"); r20 = _ts("r20"); tmv = _ts("total_mv_yi"); pm_hold = _ts("pm_hold"); fh_cnt = _ts("fh_cnt")
    f_clean = _ts("f_clean_lockup"); f_sw2_dd60 = _ts("f_sw2_dd60"); f_sw1_zt5 = _ts("f_sw1_zt_pct_5d"); xq5 = _ts("xq_surge_5v60")

    # V1_LEAN (8 pure orthogonal pillars, dropped redundant c_tn)
    sc_lean = (
        50
        + np.where(pm_hold >= 10.0, 14, np.where(pm_hold >= 5.0, 8, np.where(pm_hold >= 2.0, 3, 0)))
        + np.where(fh_cnt >= 150.0, 8, np.where(fh_cnt >= 60.0, 4, 0))
        + np.where(tmv >= 500.0, 10, np.where(tmv >= 200.0, 5, 0))
        + np.where(f_sw2_dd60 <= -0.15, 10, np.where(f_sw2_dd60 <= -0.08, 5, 0))
        + np.where(f_sw1_zt5 <= 0.008, 6, 0)
        + np.where(r5 <= -0.03, 5, np.where(r5 > 0.05, -6, 0))
        + np.where(f_clean >= 0.7, 6, 0)
        + np.where(op_t <= 0.0, 4, 0)
    ).astype(np.int32)

    # V3_BAL_LEAN (capped pm_hold=10 + r20 cool, dropped c_tn)
    sc_bal = (
        50
        + np.where(pm_hold >= 8.0, 10, np.where(pm_hold >= 4.0, 6, np.where(pm_hold >= 1.5, 2, 0)))
        + np.where(fh_cnt >= 150.0, 8, np.where(fh_cnt >= 60.0, 4, 0))
        + np.where(tmv >= 500.0, 10, np.where(tmv >= 200.0, 5, 0))
        + np.where(f_sw2_dd60 <= -0.15, 10, np.where(f_sw2_dd60 <= -0.08, 5, 0))
        + np.where(f_sw1_zt5 <= 0.008, 6, 0)
        + np.where(r5 <= -0.03, 5, np.where(r5 > 0.05, -6, 0))
        + np.where(f_clean >= 0.7, 6, 0)
        + np.where(op_t <= 0.0, 4, 0)
        + np.where((r20 >= -0.15) & (r20 <= 0.05), 4, np.where(r20 > 0.15, -6, 0))
    ).astype(np.int32)

    cands = [
        ("LEAN_s2_t94", sc_lean, 94, 2, -0.03, 0.015, False),
        ("LEAN_s2_t96", sc_lean, 96, 2, -0.03, 0.015, False),
        ("LEAN_s2_t98", sc_lean, 98, 2, -0.03, 0.015, False),
        ("LEAN_s2_t94_plusS3D0", sc_lean, 94, 2, -0.03, 0.015, True),
        ("LEAN_s2_t96_plusS3D0", sc_lean, 96, 2, -0.03, 0.015, True),
        ("BAL_s2_t96", sc_bal, 96, 2, -0.03, 0.015, False),
        ("BAL_s2_t98", sc_bal, 98, 2, -0.03, 0.015, False),
        ("BAL_s2_t100", sc_bal, 100, 2, -0.03, 0.015, False),
        ("BAL_s2_t100_plusS3D0", sc_bal, 100, 2, -0.03, 0.015, True),
        ("LEAN_s2_t94_gapm25p1", sc_lean, 94, 2, -0.025, 0.01, False),
    ]

    for lbl, sc_m, th, sm, glo, ghi, add_s3 in cands:
        gate = base_elig & (op_t >= glo) & (op_t <= ghi) & (r20 <= 0.25) & (xq5 < 2.5)
        picks = {}
        for k, t in enumerate(is_c):
            if add_s3 and t in s3_d0_picks:
                picks[t] = list(s3_d0_picks[t])
                continue
            if sp_is[k] < sm:
                continue
            mk = gate[k] & (sc_m[k] >= th)
            if not mk.any():
                continue
            js = np.flatnonzero(mk)
            ord_i = np.lexsort((-a20_ts[k, js], f_sw2_dd60[k, js], -sc_m[k, js]))[:3]
            picks[t] = [{"j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]),
                         "strat": lbl, "slice_tag": lbl, "score": float(sc_m[k, js[i]])} for i in ord_i]
        sr120 = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=120)
        ev120 = core.eval_adapter_metrics(env, sr120)
        sr30 = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=30)
        ev30 = core.eval_adapter_metrics(env, sr30)
        w120, w30 = ev120["windows"]["IS_21_24"], ev30["windows"]["IS_21_24"]
        tr = sr120["ad_trades"]
        y22 = ev120["windows"].get("Y2022", {}).get("ratio_vs_base", 1.0)
        y23 = ev120["windows"].get("Y2023", {}).get("ratio_vs_base", 1.0)
        y24 = ev120["windows"].get("Y2024", {}).get("ratio_vs_base", 1.0)
        print(f"{lbl:24s} | n={w120['n_ad']:2d} uq={tr['code'].nunique() if not tr.empty else 0:2d} fill={ev120['empty_filled_pct']:4.1f}% "
              f"wr={w120['ad_wr_pct']:4.1f}% mn={w120['ad_mean_pct']:+5.2f}% | "
              f"120bp: r={w120['ratio_vs_base']:.4f} ex3={w120['ratio_ex_top3']:.4f} mdd={w120['mdd_pct']:.2f}% | "
              f"30bp: r={w30['ratio_vs_base']:.4f} ex3={w30['ratio_ex_top3']:.4f} | y={y22:.3f}/{y23:.3f}/{y24:.3f}")


if __name__ == "__main__":
    main()
