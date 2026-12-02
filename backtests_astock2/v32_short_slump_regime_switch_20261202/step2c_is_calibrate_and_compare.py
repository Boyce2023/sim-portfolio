#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2c_is_calibrate_and_compare.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC + BD_TRUNC) design, calibration & comparison:
  1. Inspect IS distribution of exogenous slump regimes (2022 vs 2023 vs 2024) & all R5/R6 empty spells.
  2. Build discrete integer Slump-Specialized Institutional Slow-Bull Sub-Card (`SLUMP_SLOWBULL`)
     using IS-validated TREND_UP_POOL + institutional/low-crowding/US-mapping factors.
  3. Head-to-head IS comparison at 120 bps friction (PREEMPT_0930 zero-miss vs HOLD_TO_EXIT):
     - C1_S3_D0_ALONE (benchmark baseline)
     - Engine 1: Original V3.2 in Exogenous Slump (V32_D0_D3, V32_D0_D5, S23_D0_D3, S3_D0_D3)
     - Engine 2: Slump-Specialized Institutional Slow-Bull Card (across thresholds & gap caps)
     - Engine 3: Stacked C1_S3_D0_ALONE + V32_SLUMP + SLUMP_SLOWBULL
  4. Lock IS-grounded candidate specifications (`LOCKED_CANDIDATES`) for blind OOS & 6-gate audit!
ZERO OOS (2025-2026) data is loaded or inspected!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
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


def compute_exogenous_masks(exo: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute strictly T-1 causal exogenous slump + non-bear masks (scale-invariant)."""
    nb_any = exo["any_ab60_prev"].to_numpy(bool)
    nb_g1b = exo["g1b_prev"].to_numpy(bool)
    nb_c3 = exo["c3_ab60_prev"].to_numpy(bool)
    nb_nocrash = (exo["c3_r20_prev"].to_numpy(float) > -0.04) & (exo["c3_r60_prev"].to_numpy(float) > -0.08)

    # 4 exogenous short-term slump conditions (scale-invariant!)
    c_amt = (exo["amt_pct250_5m_prev"].to_numpy(float) <= 0.40) | (exo["amt_5v60_prev"].to_numpy(float) <= 0.88)
    c_vol = (exo["vol20_prev"].to_numpy(float) <= 0.15)
    c_zt = (exo["zt_5m_prev"].to_numpy(float) <= 50.0) | (exo["zt_5v60_prev"].to_numpy(float) <= 0.85)
    c_b4 = (exo["b4p_5m_prev"].to_numpy(float) <= 2.0) | (exo["strk_5m_prev"].to_numpy(float) <= 5.0)
    c_dt = (exo["dt_5m_prev"].to_numpy(float) <= 15.0)
    score = c_amt.astype(int) + c_vol.astype(int) + c_zt.astype(int) + c_b4.astype(int)

    # Slightly looser / tighter neighbors for plateau testing
    c_vol16 = (exo["vol20_prev"].to_numpy(float) <= 0.16)
    c_vol14 = (exo["vol20_prev"].to_numpy(float) <= 0.14)
    c_amt45 = (exo["amt_pct250_5m_prev"].to_numpy(float) <= 0.45) | (exo["amt_5v60_prev"].to_numpy(float) <= 0.90)

    return {
        "EXO3_NB_ANY": (score >= 3) & c_dt & nb_any,
        "EXO2_NB_ANY": (score >= 2) & c_dt & nb_any,
        "EXO3_NB_G1B": (score >= 3) & c_dt & nb_g1b,
        "EXO3_NB_C3": (score >= 3) & c_dt & nb_c3,
        "EXO3_NOCRASH": (score >= 3) & c_dt & nb_nocrash,
        "EXO4_NB_ANY": (score == 4) & c_dt & nb_any,
        "VOL15_AMT45_NB": c_vol & c_amt45 & c_dt & nb_any,
        "VOL16_ZT_B4_NB": c_vol16 & (c_zt | c_b4) & c_dt & nb_any,
        "VOL14_ZT_NB": c_vol14 & c_zt & c_dt & nb_any,
    }


def build_slump_slowbull_picks(
    env: dict,
    regime_mask: np.ndarray,
    thr: int = 90,
    gap_lo: float = -0.03,
    gap_hi: float = 0.03,
    min_a20: float = 4.0,
    variant: str = "INST_SLOWBULL_V1",
) -> dict[int, list[dict]]:
    """
    Build strictly causal Slump-Specialized Institutional Slow-Bull discrete integer scorecard picks
    only on days where `regime_mask[t]` is True.
    Zero financial statement items, purely from NF_FULL / NF_TRUNC (T-1 close) + T 09:25 gap.
    """
    T = env["T"]
    cal = env["cal"]
    nf_dir = env["nf_dir"]
    target_days = [t for t in range(1, T - 1) if regime_mask[t]]
    if not target_days:
        return {}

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
    r5 = _ts("r5")
    r20 = _ts("r20")
    dd60 = _ts("dd60")
    xq5 = _ts("xq_surge_5v60")
    zt_ts = _ts("zt_flag", bool)

    pm_hold = _ts("pm_hold")
    fh_cnt = _ts("fh_cnt")
    f_fh_qoq = _ts("f_fh_sweet_qoq")
    f_br_acc = _ts("f_br_cov_accel")
    f_inst = _ts("f_heat_inst_lead")
    f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    f_sw2_ash = _ts("f_sw2_amt_share_z60")
    f_sw2_d20 = _ts("f_sw2_desoe_20d")
    f_us_bk = _ts("f_us_bkt_r20")
    f_clean = _ts("f_clean_lockup")
    f_fmv = _ts("f_fmv_compact_bell")

    op_t = env["op_ret"][t_arr]

    # Trend-intact institutional liquid slow-bull eligibility gate
    gate = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 120) & (cr_ts >= 1.5) & (a20_ts >= min_a20)
        & np.isfinite(m20_ts) & np.isfinite(m60_ts) & (m20_ts > m60_ts)
        & np.isfinite(ac_ts) & (ac_ts >= m20_ts) & np.isfinite(m20s) & (m20s > 0)
        & (~zt_ts) & (np.nan_to_num(xq5, nan=0.0) < 2.5)
        & np.isfinite(r20) & (r20 >= -0.02) & (r20 <= 0.35)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= gap_lo) & (op_t <= gap_hi)
    )

    # Discrete integer scorecard (base 50) grounded in IS R5/R6 slow-bull physics
    c_slp = np.where(m20s >= 0.015, 12, np.where(m20s >= 0.008, 7, np.where(m20s >= 0.003, 3, 0)))
    c_liq = np.where(a20_ts >= 12.0, 8, np.where(a20_ts >= 7.0, 4, 0))
    c_inst = np.where(pm_hold >= 5.0, 8, np.where(pm_hold >= 1.5, 4, 0)) + np.where(f_fh_qoq >= 0.70, 6, 0)
    c_br = np.where(f_br_acc >= 1.5, 6, np.where(f_br_acc >= 1.1, 3, 0)) + np.where(f_inst >= 0.25, 4, 0)
    # Non-crowded sector (retail limit-up cool & SW2 volume share not climaxed)
    c_sec = np.where(f_sw1_zt5 <= 0.010, 6, np.where(f_sw1_zt5 <= 0.020, 3, 0)) + np.where(f_sw2_ash <= 0.0, 6, 0)
    c_us = np.where(f_us_bk >= 0.06, 6, np.where(f_us_bk >= 0.02, 3, 0))
    c_pull = np.where((r5 >= -0.04) & (r5 <= 0.03), 5, np.where(r5 > 0.08, -6, 0))
    c_lk = np.where(f_clean >= 0.70, 4, 0)
    c_gp = np.where((op_t >= -0.015) & (op_t <= 0.015), 4, 0)

    if variant == "INST_SLOWBULL_V1":
        sc_mat = 50 + c_slp + c_liq + c_inst + c_br + c_sec + c_us + c_pull + c_lk + c_gp
    elif variant == "TREND_NONCROWD_V2":
        # Leaner version without fund-holding bias (relies on slope, liquidity, non-crowded sector, broker/US, mild pullback)
        c_sw2 = np.where(f_sw2_d20 >= 0.60, 6, 0)
        sc_mat = 50 + c_slp + c_liq + c_br + c_sec + c_us + c_pull + c_sw2 + c_gp
    else:
        raise ValueError(variant)

    picks: dict[int, list[dict]] = {}
    for k, t in enumerate(target_days):
        mk = gate[k] & (sc_mat[k] >= thr)
        if not mk.any():
            continue
        js = np.flatnonzero(mk)
        # Deterministic tie-break: higher score, higher ma20_slope5, higher amt20_yi
        ord_i = np.lexsort((-a20_ts[k, js], -m20s[k, js], -sc_mat[k, js]))[:3]
        picks[t] = [{
            "j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]),
            "strat": variant, "slice_tag": f"{variant}_T{thr}", "day_offset": 0, "score": float(sc_mat[k, js[i]]),
        } for i in ord_i]
    return picks


def merge_picks_priority(*pick_dicts: dict[int, list[dict]]) -> dict[int, list[dict]]:
    """Priority-ordered merge across multiple pick dicts on each day t (dedup by code)."""
    out: dict[int, list[dict]] = {}
    all_ts = sorted({t for d in pick_dicts for t in d})
    for t in all_ts:
        seen = set()
        merged = []
        for d in pick_dicts:
            for c in d.get(t, []):
                if c["code"] not in seen:
                    seen.add(c["code"])
                    merged.append(c)
        if merged:
            out[t] = merged
    return out


def main() -> None:
    t0 = time.time()
    print("[Step2c IS] Loading IS-truncated environment...", flush=True)
    env_is = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    cal_is = env_is["cal"]
    exo = build_exogenous_regime_features(cal_is, cutoff_str="2024-12-31")
    masks = compute_exogenous_masks(exo)

    # Year coverage of EXO3_NB_ANY & EXO2_NB_ANY in IS
    print("\n=== [Step2c IS] Exogenous Slump Yearly Coverage in IS ===")
    for nm in ("EXO3_NB_ANY", "EXO2_NB_ANY", "VOL15_AMT45_NB", "VOL16_ZT_B4_NB"):
        m = masks[nm]
        mc = m & env_is["c_strict_mask"]
        yr_s = []
        for y in ("2021", "2022", "2023", "2024"):
            ym = np.array([d.startswith(y) for d in cal_is])
            yr_s.append(f"{y}:{int((m&ym).sum())}d({int((mc&ym).sum())}e)")
        print(f"  {nm:16s} | tot={int(m.sum()):3d}d ({int(mc.sum()):3d}e) | " + " | ".join(yr_s))

    # Load V3.2 IS trades
    ctx_is = vs.load_v32_context(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    r_v32, _ = vs.sim_v32(ctx_is, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                          arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    tr_v32 = r_v32["trades"]

    # Baseline C1_S3_D0_ALONE on IS
    pk_c1_s3d0 = build_causal_v32_wave_picks(env_is, ctx_is, tr_v32, max_day_offset=0, regime_mask=None, allowed_strats=("S3",))

    def _eval_is(name: str, pk: dict) -> dict:
        sr = core.simulate_short_slot_overlay(env_is, pk, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
        ev = core.eval_adapter_metrics(env_is, sr, name)
        wis = ev["windows"]["IS_21_24"]
        tdf = sr["ad_trades"]
        n22 = int((tdf["entry_date"].str[:4] == "2022").sum()) if not tdf.empty else 0
        n23 = int((tdf["entry_date"].str[:4] == "2023").sum()) if not tdf.empty else 0
        n24 = int((tdf["entry_date"].str[:4] == "2024").sum()) if not tdf.empty else 0
        return {
            "name": name, "n_ad": wis["n_ad"], "y22_23_24": f"{n22}/{n23}/{n24}",
            "wr": wis["ad_wr_pct"], "mean_pct": wis["ad_mean_pct"], "med_pct": wis["ad_med_pct"],
            "hold": wis["ad_avg_hold"], "missed": ev["n_missed_short"],
            "IS_ratio": wis["ratio_vs_base"], "IS_ex3": wis["ratio_ex_top3"],
            "y22": ev["windows"]["Y2022"]["ratio_vs_base"],
            "y23": ev["windows"]["Y2023"]["ratio_vs_base"],
            "y24": ev["windows"]["Y2024"]["ratio_vs_base"],
            "mdd": wis["mdd_pct"], "dmdd": wis["delta_mdd_pp"],
        }

    rows = [_eval_is("BASE_C1_S3_D0_ALONE", pk_c1_s3d0)]

    # Engine 1: V3.2 in Exogenous Slump across detectors & wave offsets
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY", "EXO3_NB_G1B", "EXO3_NOCRASH", "VOL15_AMT45_NB", "VOL16_ZT_B4_NB"):
        for dmax, strats, lbl in [
            (3, ("S1", "S2", "S3", "S4"), "V32_D0_D3"),
            (5, ("S1", "S2", "S3", "S4"), "V32_D0_D5"),
            (3, ("S2", "S3"), "S23_D0_D3"),
            (3, ("S3",), "S3_D0_D3"),
        ]:
            pk = build_causal_v32_wave_picks(env_is, ctx_is, tr_v32, max_day_offset=dmax, regime_mask=masks[rnm], allowed_strats=strats)
            rows.append(_eval_is(f"E1_{rnm}__{lbl}", pk))
            # Stack with C1_S3_D0_ALONE
            if lbl in ("V32_D0_D3", "S23_D0_D3") and rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY", "VOL15_AMT45_NB", "VOL16_ZT_B4_NB"):
                pk_st = merge_picks_priority(pk_c1_s3d0, pk)
                rows.append(_eval_is(f"STACK_C1_plus_{rnm}__{lbl}", pk_st))

    # Engine 2: Reconstructed Slump Slow-Bull Scorecards
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY", "VOL15_AMT45_NB", "VOL16_ZT_B4_NB"):
        for var in ("INST_SLOWBULL_V1", "TREND_NONCROWD_V2"):
            for thr in (80, 84, 88, 92) if var == "INST_SLOWBULL_V1" else (72, 76, 80, 84):
                pk_sb = build_slump_slowbull_picks(env_is, masks[rnm], thr=thr, gap_lo=-0.03, gap_hi=0.03, variant=var)
                rows.append(_eval_is(f"E2_{rnm}__{var}_T{thr}", pk_sb))
                if thr in (84, 88, 76, 80):
                    rows.append(_eval_is(f"STACK_C1_plus_{rnm}__{var}_T{thr}", merge_picks_priority(pk_c1_s3d0, pk_sb)))

    # Engine 3: Triple Stack C1_S3_D0 + V32_D0_D3(Slump) + SLUMP_SLOWBULL(fallback)
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY"):
        pk_v3 = build_causal_v32_wave_picks(env_is, ctx_is, tr_v32, max_day_offset=3, regime_mask=masks[rnm])
        pk_sb1 = build_slump_slowbull_picks(env_is, masks[rnm], thr=84, variant="INST_SLOWBULL_V1")
        pk_sb2 = build_slump_slowbull_picks(env_is, masks[rnm], thr=76, variant="TREND_NONCROWD_V2")
        rows.append(_eval_is(f"E3_TRIPLE_C1_V32D3_SB1_{rnm}", merge_picks_priority(pk_c1_s3d0, pk_v3, pk_sb1)))
        rows.append(_eval_is(f"E3_TRIPLE_C1_V32D3_SB2_{rnm}", merge_picks_priority(pk_c1_s3d0, pk_v3, pk_sb2)))

    df_res = pd.DataFrame(rows).sort_values("IS_ratio", ascending=False).reset_index(drop=True)
    df_res.to_csv(OUT_DIR / "step2c_is_candidates.csv", index=False)

    print("\n=== [Step2c IS] Top 30 Candidates on IS (120 bps, PREEMPT_0930, 0 missed V23) ===")
    print(df_res.head(30).to_string(index=False))

    print("\n=== [Step2c IS] Top Engine 2 (SLUMP_SLOWBULL) Standalone ===")
    print(df_res[df_res["name"].str.startswith("E2_")].head(15).to_string(index=False))

    del ctx_is
    gc.collect()
    print(f"\n[Step2c] Done in {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
