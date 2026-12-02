#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b3_nonoverlap_is_search.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) non-overlapping search inside the REAL V23.0 simulator!
Tests:
  1. Empty-streak & market-regime continuation probability + EW spell return on IS
  2. Every NF_TRUNC zero-financial feature (POS & NEG) in actual non-overlapping V23 C_STRICT sim (30bps & 120bps)
  3. Selective threshold & market-regime filters + max_hold caps in IS
ZERO OOS data is touched.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
sys.path.insert(0, str(OUT_DIR))
import _adapter_sim_core as core  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    nf_dir = env["nf_dir"]
    cal = env["cal"]
    T = env["T"]

    is_c = [t for t in range(1, T - 1) if env["c_strict_mask"][t]]
    K = len(is_c)
    t_arr = np.array(is_c, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    # Compute empty streak ending at t-1 and actual remaining spell length
    streak_prev = np.zeros(T, dtype=np.int32)
    cur = 0
    for t in range(T):
        streak_prev[t] = cur
        cur = 0 if env["st_busy"][t] else (cur + 1)

    rem_spell = np.zeros(K, dtype=np.int32)
    for k, t in enumerate(is_c):
        nxt = t + 1
        while nxt < T - 1 and (not env["st_busy"][nxt]):
            nxt += 1
        rem_spell[k] = nxt - t

    print("[StepB3] IS Empty Streak vs Remaining Spell Length (C_STRICT days):")
    sp_is = streak_prev[t_arr]
    for sv in (0, 1, 2, 3, 4):
        m = (sp_is == sv) if sv < 4 else (sp_is >= 4)
        lbl = f"streak_prev=={sv}" if sv < 4 else "streak_prev>=4"
        if m.any():
            print(f"  {lbl:16s}: n={m.sum():3d}, avg_rem={rem_spell[m].mean():.2f}d, P(rem>=2)={(rem_spell[m]>=2).mean()*100:.1f}%, P(rem>=3)={(rem_spell[m]>=3).mean()*100:.1f}%")

    # Load gating arrays on ts
    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool)
    trad_ts = _ts("tradable_T", bool)
    isst_ts = _ts("is_st", bool)
    gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed")
    cr_ts = _ts("close_raw")
    a20_ts = _ts("amt20_yi")
    op_t = env["op_ret"][t_arr]
    elig = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 2.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= -0.04) & (op_t <= 0.04)
    )
    del ht_ts, trad_ts, isst_ts, gov_ts, dl_ts, cr_ts

    # Scan single features inside REAL non-overlapping simulator (IS only!)
    nf_features = [
        "r1", "r3", "r5", "r20", "r60", "dd60", "pos120", "ma20_slope5",
        "amt20_yi", "amt5v20", "amt20v60", "amt_ratio20", "turn60", "upsh_1d", "upsh_5d",
        "float_mv_yi", "total_mv_yi", "pm_hold", "pm_prev4q_max", "fh_cnt",
        "retail_lag_pct", "f_br_cov_accel", "f_clean_lockup", "f_fh_sweet_qoq",
        "f_fmv_compact_bell", "f_fresh_brk_nochase", "f_heat_inst_lead", "f_heat_mainline_z120",
        "f_ind_rep_z", "f_intra_sw2_r3", "f_intra_sw2_r20", "f_intra_sw2_r60",
        "f_kpl_concept_pulse", "f_light_chip_anti_crowd", "f_margin_sweet",
        "f_pm_newface_anti_old", "f_pm_sweet_1_6", "f_pos120_sweet_bell",
        "f_rk_amt5v20", "f_rk_r20", "f_rk_r60",
        "f_sw1_amt_share_z60", "f_sw1_desoe_20d", "f_sw1_desoe_5d", "f_sw1_zt_pct_5d",
        "f_sw2_amt_share_5d", "f_sw2_amt_share_z60", "f_sw2_dd60", "f_sw2_desoe_20d",
        "f_sw2_desoe_5d", "f_sw2_liq_cnt", "f_sw2_pct_ma20", "f_sw2_zt_pct_5d",
        "f_sw3_desoe_20d", "f_us_bkt_r20", "f_us_scis_20d", "f_washout_ignition",
    ]

    # Precompute derived features
    ac_ts = _ts("adj_close"); ao_ts = _ts("adj_open"); ah_ts = _ts("adj_high"); al_ts = _ts("adj_low")
    m10_ts = _ts("ma10"); m20_ts = _ts("ma20"); m60_ts = _ts("ma60"); hi60_ts = _ts("hi60")
    amty_ts = _ts("amount_yuan")
    with np.errstate(divide="ignore", invalid="ignore"):
        derived = {
            "open_gap_t": op_t.astype(np.float32),
            "prev_oc_ret": (ac_ts / np.maximum(ao_ts, 1e-4) - 1.0).astype(np.float32),
            "prev_close_pos": ((ac_ts - al_ts) / np.maximum(ah_ts - al_ts, 1e-4)).astype(np.float32),
            "prev_lower_shad": ((np.minimum(ao_ts, ac_ts) - al_ts) / np.maximum(ac_ts, 1e-4)).astype(np.float32),
            "bias_ma10": (ac_ts / np.maximum(m10_ts, 1e-4) - 1.0).astype(np.float32),
            "bias_ma20": (ac_ts / np.maximum(m20_ts, 1e-4) - 1.0).astype(np.float32),
            "bias_ma60": (ac_ts / np.maximum(m60_ts, 1e-4) - 1.0).astype(np.float32),
            "dist_hi60": (ac_ts / np.maximum(hi60_ts, 1e-4) - 1.0).astype(np.float32),
            "turn_1v20_est": ((amty_ts / 1e8) / np.maximum(a20_ts, 0.01)).astype(np.float32),
        }
    del ac_ts, ao_ts, ah_ts, al_ts, m10_ts, m20_ts, m60_ts, hi60_ts, amty_ts

    def _sim_matrix(mat: np.ndarray, sign: float, label: str, cap_d: int | None = None, bps: int = 120, day_mask: np.ndarray | None = None) -> dict | None:
        picks = {}
        x = mat * sign
        for k, t in enumerate(is_c):
            if day_mask is not None and not day_mask[k]:
                continue
            mk = elig[k] & np.isfinite(x[k])
            if not mk.any():
                continue
            js = np.flatnonzero(mk)
            xk = x[k, js]
            if np.std(xk) < 1e-9:
                continue
            # Top 3 by xk (tie-break by a20 desc)
            ord_idx = np.lexsort((-a20_ts[k, js], -xk))[:3]
            picks[t] = [{"j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]), "strat": label, "score": float(xk[i])} for i in ord_idx]
        if len(picks) < 15:
            return None
        sr = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=bps, max_hold_days=cap_d)
        ev = core.eval_adapter_metrics(env, sr, label)
        wis = ev["windows"]["IS_21_24"]
        tr = sr["ad_trades"]
        n_uniq = int(tr["code"].nunique()) if not tr.empty else 0
        y22 = ev["windows"].get("Y2022", {}).get("ratio_vs_base", 1.0)
        y23 = ev["windows"].get("Y2023", {}).get("ratio_vs_base", 1.0)
        y24 = ev["windows"].get("Y2024", {}).get("ratio_vs_base", 1.0)
        return {
            "label": label, "bps": bps, "cap": cap_d or 99,
            "n_ad": wis["n_ad"], "uniq_codes": n_uniq, "wr_pct": wis["ad_wr_pct"],
            "mean_pct": wis["ad_mean_pct"], "med_pct": wis["ad_med_pct"], "avg_hold": wis["ad_avg_hold"],
            "ratio_is": wis["ratio_vs_base"], "ratio_ex3": wis["ratio_ex_top3"],
            "mdd_is": wis["mdd_pct"], "n_missed": ev["n_missed_short"],
            "y22": y22, "y23": y23, "y24": y24,
        }

    rows = []
    for fn in nf_features:
        arr = _ts(fn)
        for sign, dl in ((1.0, "POS"), (-1.0, "NEG")):
            r = _sim_matrix(arr, sign, f"{fn}_{dl}", cap_d=None, bps=120)
            if r:
                rows.append(r)
        del arr
    for fn, arr in derived.items():
        for sign, dl in ((1.0, "POS"), (-1.0, "NEG")):
            r = _sim_matrix(arr, sign, f"{fn}_{dl}", cap_d=None, bps=120)
            if r:
                rows.append(r)
    gc.collect()

    df_out = pd.DataFrame(rows).sort_values("ratio_is", ascending=False).reset_index(drop=True)
    df_out.to_csv(OUT_DIR / "step_b3_nonoverlap_is_120bps.csv", index=False)
    print(f"\n[StepB3] Top 25 single features in REAL non-overlapping IS V23 C_STRICT at 120 bps ({time.time()-t0:.1f}s, RSS={core.peak_rss_mb()} MB):")
    print(df_out.head(25).to_string(index=False))

    # Also inspect top 10 at 30 bps!
    top_names = [(r["label"].rsplit("_", 1)[0], 1.0 if r["label"].endswith("_POS") else -1.0, r["label"]) for _, r in df_out.head(10).iterrows()]
    print("\n[StepB3] Top 10 at 30 bps vs 120 bps vs CAP=3:")
    for fn, sign, lbl in top_names:
        arr = derived[fn] if fn in derived else _ts(fn)
        r30 = _sim_matrix(arr, sign, lbl, cap_d=None, bps=30)
        rc3 = _sim_matrix(arr, sign, lbl, cap_d=3, bps=120)
        print(f"  {lbl:28s}: 30bp={r30['ratio_is']:.3f}x(ex3={r30['ratio_ex3']:.3f}x) | 120bp_CAP3={rc3['ratio_is']:.3f}x(n={rc3['n_ad']})")
        if fn not in derived:
            del arr


if __name__ == "__main__":
    main()
