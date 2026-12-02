#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2d_is_engine2_and_stacking.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC + BD_TRUNC):
  1. Compare V32_MERGE wave picks vs INDEP_FAM (S3_ALONE + S2_ALONE + S1_ALONE + S4_ALONE) wave picks
     inside exogenous slump regimes (120 bps, PREEMPT_0930, 0 missed V23).
  2. Re-build & calibrate Engine 2 (`SLUMP_SLOWBULL_LEAN`) with genuine high-selectivity thresholds
     matching IS R5/R6 factor scan (strong ma20_slope5 + non-crowded SW1/SW2 + institutional/US/broker).
  3. Test exact Stacking with `C1_S3_D0_ALONE` (extracted from S3_ALONE, matching 1.36x champion!).
  4. Lock clean, well-spaced candidate suite (`IS_LOCKED_CANDIDATES`) BEFORE touching OOS (2025-2026)!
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

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_slump_regime_switch_20261202"
ADAPT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ADAPT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
from step2a_is_slump_and_v32 import build_exogenous_regime_features  # noqa: E402
from step2b_is_slump_slowbull_card import build_causal_v32_wave_picks  # noqa: E402
from step2c_is_calibrate_and_compare import compute_exogenous_masks, merge_picks_priority  # noqa: E402


def build_high_precision_slowbull_picks(
    env: dict,
    regime_mask: np.ndarray,
    thr: int = 80,
    min_slope: float = 0.010,
    min_a20: float = 4.0,
    gap_lo: float = -0.03,
    gap_hi: float = 0.03,
    max_r20: float = 0.30,
) -> tuple[dict[int, list[dict]], list[int]]:
    """
    Ultra-lean, high-precision Institutional Slow-Bull Sub-Card for Exogenous Slump:
    Built directly from IS R5/R6 top monotonic factors (ma20_slope5, non-crowded SW1/SW2,
    institutional/broker/US linkage, trend-intact ma20>ma60, zero financials).
    """
    T = env["T"]
    cal = env["cal"]
    nf_dir = env["nf_dir"]
    target_days = [t for t in range(1, T - 1) if regime_mask[t]]
    if not target_days:
        return {}, []

    t_arr = np.array(target_days, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool)
    trad_ts = _ts("tradable_T", bool)
    isst_ts = _ts("is_st", bool)
    gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed")
    cr_ts = _ts("close_raw")
    a20_ts = _ts("amt20_yi")
    ac_ts = _ts("adj_close")
    m20_ts = _ts("ma20")
    m60_ts = _ts("ma60")
    m20s = _ts("ma20_slope5")
    r1 = _ts("r1")
    r5 = _ts("r5")
    r20 = _ts("r20")
    xq5 = _ts("xq_surge_5v60")
    zt_ts = _ts("zt_flag", bool)

    f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    f_sw2_ash = _ts("f_sw2_amt_share_z60")
    f_sw2_d20 = _ts("f_sw2_desoe_20d")
    f_fh_qoq = _ts("f_fh_sweet_qoq")
    f_br_acc = _ts("f_br_cov_accel")
    f_us_bk = _ts("f_us_bkt_r20")
    f_fmv = _ts("f_fmv_compact_bell")
    pm_hold = _ts("pm_hold")

    op_t = env["op_ret"][t_arr]

    gate = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 120) & (cr_ts >= 1.5) & (a20_ts >= min_a20)
        & np.isfinite(m20_ts) & np.isfinite(m60_ts) & (m20_ts > m60_ts)
        & np.isfinite(ac_ts) & (ac_ts >= m20_ts) & np.isfinite(m20s) & (m20s >= min_slope)
        & (~zt_ts) & (np.nan_to_num(xq5, nan=0.0) < 2.5)
        & np.isfinite(r20) & (r20 >= 0.0) & (r20 <= max_r20)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= gap_lo) & (op_t <= gap_hi)
    )

    # Clean, non-inflated discrete integer score (50..100 scale)
    c_slp = np.where(m20s >= 0.025, 14, np.where(m20s >= 0.018, 9, np.where(m20s >= 0.012, 5, 0)))
    c_sw1 = np.where(f_sw1_zt5 <= 0.008, 8, np.where(f_sw1_zt5 <= 0.015, 4, 0))
    c_ash = np.where(f_sw2_ash <= -0.2, 8, np.where(f_sw2_ash <= 0.3, 4, 0))
    c_fh = np.where(f_fh_qoq >= 0.75, 6, np.where(pm_hold >= 3.0, 4, 0))
    c_br = np.where(f_br_acc >= 1.5, 6, np.where(f_br_acc >= 1.2, 3, 0))
    c_us = np.where(f_us_bk >= 0.06, 6, np.where(f_us_bk >= 0.02, 3, 0))
    c_d20 = np.where(f_sw2_d20 >= 0.65, 4, 0)
    c_fmv = np.where(f_fmv <= 0.3, 4, 0)
    c_pull = np.where((r1 >= -0.02) & (r1 <= 0.03) & (r5 <= 0.06), 4, 0)

    sc_mat = 50 + c_slp + c_sw1 + c_ash + c_fh + c_br + c_us + c_d20 + c_fmv + c_pull

    picks: dict[int, list[dict]] = {}
    top_scores: list[int] = []
    for k, t in enumerate(target_days):
        if gate[k].any():
            top_scores.append(int(np.max(sc_mat[k, gate[k]])))
        mk = gate[k] & (sc_mat[k] >= thr)
        if not mk.any():
            continue
        js = np.flatnonzero(mk)
        ord_i = np.lexsort((-a20_ts[k, js], -m20s[k, js], -sc_mat[k, js]))[:3]
        picks[t] = [{
            "j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]),
            "strat": "SLUMP_SB", "slice_tag": f"SLUMP_SB_T{thr}", "day_offset": 0, "score": float(sc_mat[k, js[i]]),
        } for i in ord_i]
    return picks, top_scores


def build_raw_v32_candidates_picks(
    env: dict,
    ctx: dict,
    fam: str,
    thr: int,
    regime_mask: np.ndarray,
    gap_lo: float = -0.04,
    gap_hi: float = 0.04,
) -> dict[int, list[dict]]:
    """Use V3.2 raw EOD signal pool (ctx['sigs'][sig_key]) directly on slump days (post-s5a_strict for S1-S3)."""
    sig_key = vs.V32_SPEC[fam][0]
    v3_env = ctx["env"]
    v3_tags = ctx["v3_tags"]
    use_s5a = fam in ("S1", "S2", "S3")
    picks: dict[int, list[dict]] = {}
    for ts_i, lst in ctx["sigs"][sig_key].items():
        t_v3 = ts_i + 1
        if t_v3 >= v3_env.T:
            continue
        ds = str(v3_env.dates[t_v3])
        t_ad = env["d2i"].get(ds, -1)
        if t_ad < 0 or not regime_mask[t_ad]:
            continue
        cands = []
        for c in lst:
            sc = int(c["score"])
            if sc < thr:
                continue
            if use_s5a and v3_tags.get((ts_i, c["m"]), {}).get("s5a_strict", False):
                continue
            c6 = str(v3_env.codes[c["m"]]).zfill(6)
            j_ad = env["c2j"].get(c6, -1)
            if j_ad < 0 or not (env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad] and env["ao"][t_ad, j_ad] > 0):
                continue
            op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
            if not (gap_lo <= op_g <= gap_hi):
                continue
            cands.append({
                "j": j_ad, "code": c6, "name": str(c["name"]),
                "strat": f"{fam}_RAW", "slice_tag": f"{fam}_RAW_T{thr}", "day_offset": 0, "score": float(sc),
            })
        if cands:
            cands.sort(key=lambda x: -x["score"])
            picks[t_ad] = cands[:3]
    return picks


def main() -> None:
    t0 = time.time()
    env_is = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    cal_is = env_is["cal"]
    exo = build_exogenous_regime_features(cal_is, cutoff_str="2024-12-31")
    masks = compute_exogenous_masks(exo)

    ctx_is = vs.load_v32_context(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    r_merge, _ = vs.sim_v32(ctx_is, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    tr_merge = r_merge["trades"]

    # Standalone strategies
    tr_indep = {}
    for fam in ("S1", "S2", "S3", "S4"):
        r_f, _ = vs.sim_v32(ctx_is, strat_spec={fam: vs.V32_SPEC[fam]}, mode="PURE_TIME_NO_SL",
                            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
        tr_indep[fam] = r_f["trades"]
    tr_indep_all = pd.concat([tr_indep["S1"], tr_indep["S3"], tr_indep["S2"], tr_indep["S4"]], ignore_index=True)

    # Exact C1_S3_D0_ALONE (from S3_ALONE!)
    pk_c1 = build_causal_v32_wave_picks(env_is, ctx_is, tr_indep["S3"], max_day_offset=0, regime_mask=None, allowed_strats=("S3",))

    def _eval(name: str, pk: dict) -> dict:
        sr = core.simulate_short_slot_overlay(env_is, pk, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
        ev = core.eval_adapter_metrics(env_is, sr, name)
        wis = ev["windows"]["IS_21_24"]
        tdf = sr["ad_trades"]
        n22 = int((tdf["entry_date"].str[:4] == "2022").sum()) if not tdf.empty else 0
        n23 = int((tdf["entry_date"].str[:4] == "2023").sum()) if not tdf.empty else 0
        n24 = int((tdf["entry_date"].str[:4] == "2024").sum()) if not tdf.empty else 0
        return {
            "name": name, "n_ad": wis["n_ad"], "y22_23_24": f"{n22}/{n23}/{n24}",
            "wr": wis["ad_wr_pct"], "mean": wis["ad_mean_pct"], "hold": wis["ad_avg_hold"],
            "IS_ratio": wis["ratio_vs_base"], "IS_ex3": wis["ratio_ex_top3"],
            "y22": ev["windows"]["Y2022"]["ratio_vs_base"], "y23": ev["windows"]["Y2023"]["ratio_vs_base"], "y24": ev["windows"]["Y2024"]["ratio_vs_base"],
            "mdd": wis["mdd_pct"], "dmdd": wis["delta_mdd_pp"],
        }

    rows = [_eval("C1_S3_D0_ALONE_REF", pk_c1)]

    # Test 1: Merged V3.2 vs Independent-Fam V3.2 waves in EXO3_NB_ANY / EXO2_NB_ANY / VOL15_AMT45_NB
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY", "EXO3_NB_G1B", "VOL15_AMT45_NB"):
        rm = masks[rnm]
        for dmax in (0, 2, 3, 5):
            pk_m = build_causal_v32_wave_picks(env_is, ctx_is, tr_merge, max_day_offset=dmax, regime_mask=rm)
            rows.append(_eval(f"MERGE_{rnm}_D0_{dmax}", pk_m))
            rows.append(_eval(f"STACK_C1_plus_MERGE_{rnm}_D0_{dmax}", merge_picks_priority(pk_c1, pk_m)))

            pk_s3i = build_causal_v32_wave_picks(env_is, ctx_is, tr_indep["S3"], max_day_offset=dmax, regime_mask=rm)
            pk_s2i = build_causal_v32_wave_picks(env_is, ctx_is, tr_indep["S2"], max_day_offset=dmax, regime_mask=rm)
            pk_s32 = merge_picks_priority(pk_s3i, pk_s2i)
            rows.append(_eval(f"INDEP_S32_{rnm}_D0_{dmax}", pk_s32))
            rows.append(_eval(f"STACK_C1_plus_INDEP_S32_{rnm}_D0_{dmax}", merge_picks_priority(pk_c1, pk_s32)))

    # Test 2: Raw V3.2 candidate pools (relaxed/exact thr) inside EXO3_NB_ANY & EXO2_NB_ANY
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY"):
        for fam, th in [("S3", 118), ("S3", 112), ("S3", 108), ("S2", 91), ("S2", 85)]:
            pk_raw = build_raw_v32_candidates_picks(env_is, ctx_is, fam, th, masks[rnm])
            rows.append(_eval(f"RAW_{fam}_T{th}_{rnm}", pk_raw))
            rows.append(_eval(f"STACK_C1_plus_RAW_{fam}_T{th}_{rnm}", merge_picks_priority(pk_c1, pk_raw)))

    # Test 3: High-Precision Slow-Bull Card across thresholds
    _, ts_dbg = build_high_precision_slowbull_picks(env_is, masks["EXO3_NB_ANY"], thr=80)
    print(f"[Step2d] SLUMP_SB score distribution on EXO3_NB_ANY: n={len(ts_dbg)}, p25/p50/p75/max={np.percentile(ts_dbg,[25,50,75,100]) if ts_dbg else []}")
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY", "VOL15_AMT45_NB"):
        for thr in (70, 76, 80, 84, 88, 92):
            pk_sb, _ = build_high_precision_slowbull_picks(env_is, masks[rnm], thr=thr)
            rows.append(_eval(f"SLUMP_SB_T{thr}_{rnm}", pk_sb))
            if thr in (80, 84, 88):
                rows.append(_eval(f"STACK_C1_plus_SB_T{thr}_{rnm}", merge_picks_priority(pk_c1, pk_sb)))

    df = pd.DataFrame(rows).drop_duplicates(subset=["name"]).sort_values("IS_ratio", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "step2d_is_comparison.csv", index=False)

    print("\n=== [Step2d IS] Top 30 Overall (120 bps, 0 missed V23) ===")
    print(df.head(30).to_string(index=False))

    print("\n=== [Step2d IS] SLUMP_SB Results (120 bps) ===")
    print(df[df["name"].str.contains("SLUMP_SB")].head(15).to_string(index=False))

    print("\n=== [Step2d IS] RAW V3.2 Candidate Pool Results (120 bps) ===")
    print(df[df["name"].str.contains("RAW_")].head(15).to_string(index=False))

    del ctx_is
    gc.collect()
    print(f"\n[Step2d] Done in {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
