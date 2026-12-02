#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_is_slump_slowbull_card.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC + BD_TRUNC) deep exploration:
  1. Dissect V3.2 trades inside exogenous slump regimes (V32_D0_D3, V32_D0_D5, S2/S3/S4 subsets, HOLD_TO_EXIT fix).
  2. Bidirectional zero-financial factor scan specifically INSIDE IS Exogenous Slump + Non-Bear empty days
     (R6_ECO2of4_NB: 70 IS C_STRICT days, R5_ECO3of4_NB: 46 IS C_STRICT days).
  3. Design & evaluate clean Slump-Specialized Institutional Slow-Bull Sub-Cards on IS (120 bps):
     - Standalone vs Original V3.2 in Slump vs Stacked with C1_S3_D0_ALONE!
ZERO OOS (2025-2026) data is loaded or touched!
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


def build_causal_v32_wave_picks(
    env: dict,
    ctx: dict,
    trades_df: pd.DataFrame,
    max_day_offset: int = 3,
    regime_mask: np.ndarray | None = None,
    gap_lo: float = -0.04,
    gap_hi: float = 0.04,
    allowed_strats: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
) -> dict[int, list[dict]]:
    """
    Strictly causal wave picks from V3.2 Mode B trades:
    For any trade in `trades_df`, at t_v3 = ent_t + d (0 <= d <= max_day_offset),
    V3.2's exit decision for t_v3 open was ALREADY known at t_v3 - 1 close!
    So checking `t_v3 < ex_t` (i.e. V3.2 did NOT exit at or before t_v3 open) is 100% causal!
    """
    v3_env = ctx["env"]
    picks: dict[int, list[dict]] = {}
    for tr in trades_df.itertuples(index=False):
        st = str(tr.orig_strat)
        if st not in allowed_strats:
            continue
        c6 = str(tr.code).zfill(6)
        j_ad = env["c2j"].get(c6, -1)
        if j_ad < 0:
            continue
        ent_v3 = int(tr.ent_t)
        ex_v3 = int(tr.ex_t)
        for d in range(0, max_day_offset + 1):
            t_v3 = ent_v3 + d
            # At t_v3 open: if ex_v3 <= t_v3, V3.2 decided at <= t_v3-1 close to exit at/before t_v3 open!
            if d > 0 and t_v3 >= ex_v3:
                break
            if t_v3 >= v3_env.T:
                break
            ds = str(v3_env.dates[t_v3])
            t_ad = env["d2i"].get(ds, -1)
            if t_ad < 0:
                continue
            if regime_mask is not None and not regime_mask[t_ad]:
                continue
            if not (env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad] and env["ao"][t_ad, j_ad] > 0):
                continue
            op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
            if not (gap_lo <= op_g <= gap_hi):
                continue
            picks.setdefault(t_ad, []).append({
                "j": j_ad, "code": c6, "name": str(tr.name),
                "strat": st, "slice_tag": f"{st}_D{d}",
                "day_offset": d, "score": float(tr.score),
                "v3_exit_date": str(tr.exit_date),
            })
    return picks


def scan_slump_empty_factors_is(env: dict, mask_days: np.ndarray, label: str) -> pd.DataFrame:
    """Bidirectional zero-financial factor scan strictly inside IS slump C_STRICT empty days."""
    cal = env["cal"]
    T = env["T"]
    nf_dir = env["nf_dir"]
    target_days = [t for t in range(1, T - 1) if env["c_strict_mask"][t] and mask_days[t]]
    K = len(target_days)
    t_arr = np.array(target_days, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    # Spell end (next V23 busy day) & 3d forward return
    next_v23 = np.zeros(K, dtype=np.int32)
    for k, t in enumerate(target_days):
        nxt = t + 1
        while nxt < T - 1 and not env["st_busy"][nxt]:
            nxt += 1
        next_v23[k] = min(nxt, T - 1)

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
        & (dl_ts >= 120) & (cr_ts >= 1.5) & (a20_ts >= 3.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= -0.04) & (op_t <= 0.04)
    )
    del ht_ts, trad_ts, isst_ts, gov_ts, dl_ts, cr_ts

    M = len(env["tickers"])
    ret_sp = np.full((K, M), np.nan, dtype=np.float32)
    ret_3d = np.full((K, M), np.nan, dtype=np.float32)
    ao, sell_d, ht = env["ao"], env["sell_d"], env["ht"]
    for k, t in enumerate(target_days):
        te = int(next_v23[k])
        t3 = min(t + 3, T - 1)
        for j in np.flatnonzero(elig[k]):
            tx = te
            while tx < T and not (ht[tx, j] and sell_d[tx, j] and np.isfinite(ao[tx, j]) and ao[tx, j] > 0):
                tx += 1
            if tx < T and ao[t, j] > 0:
                ret_sp[k, j] = float(ao[tx, j]) / float(ao[t, j]) - 1.0
            tx3 = t3
            while tx3 < T and not (ht[tx3, j] and sell_d[tx3, j] and np.isfinite(ao[tx3, j]) and ao[tx3, j] > 0):
                tx3 += 1
            if tx3 < T and ao[t, j] > 0:
                ret_3d[k, j] = float(ao[tx3, j]) / float(ao[t, j]) - 1.0

    print(f"[Scan {label}] K={K} empty slump days | Pool EW spell={np.nanmean(ret_sp)*1e4:+.1f}bps | EW 3d={np.nanmean(ret_3d)*1e4:+.1f}bps", flush=True)

    nf_features = [
        "r1", "r3", "r5", "r20", "r60", "dd60", "pos120", "ma20_slope5",
        "amt20_yi", "amt5v20", "amt20v60", "amt_ratio20", "turn60", "upsh_1d",
        "float_mv_yi", "total_mv_yi", "pm_hold", "pm_prev4q_max", "fh_cnt",
        "retail_lag_pct", "xq_surge_5v60", "f_br_cov_accel", "f_clean_lockup",
        "f_fh_sweet_qoq", "f_fmv_compact_bell", "f_fresh_brk_nochase",
        "f_heat_inst_lead", "f_heat_mainline_z120", "f_ind_rep_z",
        "f_intra_sw2_r3", "f_intra_sw2_r20", "f_intra_sw2_r60",
        "f_light_chip_anti_crowd", "f_margin_sweet", "f_pm_newface_anti_old",
        "f_pm_sweet_1_6", "f_pos120_sweet_bell", "f_rk_r20", "f_rk_r60",
        "f_sw1_amt_share_z60", "f_sw1_desoe_20d", "f_sw1_zt_pct_5d",
        "f_sw2_amt_share_5d", "f_sw2_amt_share_z60", "f_sw2_dd60",
        "f_sw2_desoe_20d", "f_sw2_desoe_5d", "f_sw2_pct_ma20", "f_sw2_zt_pct_5d",
        "f_sw3_desoe_20d", "f_us_bkt_r20", "f_us_scis_20d", "f_washout_ignition",
    ]

    # Also test trend-intact institutional pool (ma20 > ma60 & ac >= ma20 & r20 > 0)
    ac_ts = _ts("adj_close")
    m20_ts = _ts("ma20")
    m60_ts = _ts("ma60")
    m20s_ts = _ts("ma20_slope5")
    trend_up = np.isfinite(m20_ts) & np.isfinite(m60_ts) & (m20_ts > m60_ts) & (ac_ts >= m20_ts) & (m20s_ts > 0)
    del ac_ts, m20_ts, m60_ts, m20s_ts

    rows = []
    for pool_nm, pool_mask in [("ALL_ELIG", elig), ("TREND_UP_POOL", elig & trend_up)]:
        for fn in nf_features:
            arr = _ts(fn)
            for sgn, dir_l in ((1.0, "POS"), (-1.0, "NEG")):
                x = arr * sgn
                val = pool_mask & np.isfinite(x) & np.isfinite(ret_sp)
                top1_sp, top1_3d, q90_sp, q10_sp = [], [], [], []
                for k in range(K):
                    mk = val[k]
                    if int(mk.sum()) < 10:
                        continue
                    xk = x[k, mk]
                    if np.nanstd(xk) < 1e-9:
                        continue
                    rk_sp = ret_sp[k, mk]
                    rk_3d = ret_3d[k, mk]
                    bi = int(np.argmax(xk))
                    top1_sp.append(float(rk_sp[bi]))
                    if np.isfinite(rk_3d[bi]):
                        top1_3d.append(float(rk_3d[bi]))
                    q90_sp.append(float(np.mean(rk_sp[xk >= np.nanpercentile(xk, 90)])))
                    q10_sp.append(float(np.mean(rk_sp[xk <= np.nanpercentile(xk, 10)])))
                if len(top1_sp) < int(K * 0.7):
                    continue
                t_sp = np.array(top1_sp)
                rows.append({
                    "pool": pool_nm, "factor": fn, "dir": dir_l, "n_days": len(t_sp),
                    "top1_sp_gross_bp": round(float(t_sp.mean() * 1e4), 1),
                    "top1_sp_net120_bp": round(float((t_sp - 0.012).mean() * 1e4), 1),
                    "top1_sp_wr120": round(float(((t_sp - 0.012) > 0).mean() * 100.0), 1),
                    "top1_3d_gross_bp": round(float(np.mean(top1_3d) * 1e4), 1) if top1_3d else np.nan,
                    "q_spread_bp": round(float((np.mean(q90_sp) - np.mean(q10_sp)) * 1e4), 1),
                })
            del arr
    return pd.DataFrame(rows).sort_values("top1_sp_net120_bp", ascending=False).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    env_is = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    cal_is = env_is["cal"]
    T_is = env_is["T"]
    exo = build_exogenous_regime_features(cal_is, cutoff_str="2024-12-31")

    non_bear_any = exo["any_ab60_prev"].to_numpy(bool)
    amt_c1 = (exo["amt_pct250_5m_prev"].to_numpy(float) <= 0.40) | (exo["amt_5v60_prev"].to_numpy(float) <= 0.88)
    vol_c1 = (exo["vol20_prev"].to_numpy(float) <= 0.15)
    zt_c1 = (exo["zt_5m_prev"].to_numpy(float) <= 50.0) | (exo["zt_5v60_prev"].to_numpy(float) <= 0.85)
    b4_c1 = (exo["b4p_5m_prev"].to_numpy(float) <= 2.0) | (exo["strk_5m_prev"].to_numpy(float) <= 5.0)
    dt_ok = (exo["dt_5m_prev"].to_numpy(float) <= 15.0)
    exo_score = amt_c1.astype(int) + vol_c1.astype(int) + zt_c1.astype(int) + b4_c1.astype(int)

    r5_mask = (exo_score >= 3) & dt_ok & non_bear_any
    r6_mask = (exo_score >= 2) & dt_ok & non_bear_any

    # 1. Dissect V3.2 trades in R5 & R6 (causal D0..D3, D0..D5, S2/S3/S4 subsets)
    ctx_is = vs.load_v32_context(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    r_v32, _ = vs.sim_v32(ctx_is, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                          arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    tr_v32 = r_v32["trades"]

    print("=== [Step2b IS] V3.2 Wave Variants in R5 / R6 / R2 (120 bps, PREEMPT_0930, 0 missed V23) ===", flush=True)
    for rnm, rm in [("R5_ECO3_NB", r5_mask), ("R6_ECO2_NB", r6_mask), ("ALL_NB", non_bear_any)]:
        for dmax in (0, 2, 3, 5):
            for strats_nm, strats_t in [("ALL4", ("S1", "S2", "S3", "S4")), ("S2_S3", ("S2", "S3")), ("S2_ONLY", ("S2",)), ("S3_ONLY", ("S3",))]:
                pk = build_causal_v32_wave_picks(env_is, ctx_is, tr_v32, max_day_offset=dmax, regime_mask=rm, allowed_strats=strats_t)
                sr = core.simulate_short_slot_overlay(env_is, pk, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
                ev = core.eval_adapter_metrics(env_is, sr, f"{rnm}|{strats_nm}|D0_{dmax}")
                wis = ev["windows"]["IS_21_24"]
                if wis["n_ad"] >= 2 and wis["ratio_vs_base"] > 1.05:
                    print(f"  {rnm:12s} | {strats_nm:8s} | D0..D{dmax} | n={wis['n_ad']:2d} | wr={wis['ad_wr_pct']:5.1f}% | mean={wis['ad_mean_pct']:+6.2f}% | hold={wis['ad_avg_hold']:4.2f}d | IS={wis['ratio_vs_base']:.4f}x | ex3={wis['ratio_ex_top3']:.4f}x | mdd={wis['mdd_pct']:.2f}%")

    # Print exact trades of R5_ECO3_NB | ALL4 | D0..D3
    pk_r5_d3 = build_causal_v32_wave_picks(env_is, ctx_is, tr_v32, max_day_offset=3, regime_mask=r5_mask, allowed_strats=("S1", "S2", "S3", "S4"))
    sr_r5_d3 = core.simulate_short_slot_overlay(env_is, pk_r5_d3, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
    print("\n=== [Step2b IS] Exact Trades of R5_ECO3_NB + V32_D0_D3 (120 bps) ===")
    print(sr_r5_d3["ad_trades"][["entry_date", "exit_date", "hold_days", "strat", "slice_tag", "day_offset", "code", "name", "score", "ret_pct", "exit_reason"]].to_string(index=False))

    del ctx_is
    gc.collect()

    # 2. Factor scan inside R6_ECO2_NB & R5_ECO3_NB C_STRICT empty days
    df_r6 = scan_slump_empty_factors_is(env_is, r6_mask, "R6_ECO2_NB")
    df_r6.to_csv(OUT_DIR / "step2b_is_factor_scan_r6.csv", index=False)
    print("\n=== [Step2b IS] Top 20 Factors in R6_ECO2_NB Empty Days (70d IS) ===")
    print(df_r6.head(20).to_string(index=False))

    df_r5 = scan_slump_empty_factors_is(env_is, r5_mask, "R5_ECO3_NB")
    df_r5.to_csv(OUT_DIR / "step2b_is_factor_scan_r5.csv", index=False)
    print("\n=== [Step2b IS] Top 20 Factors in R5_ECO3_NB Empty Days (46d IS) ===")
    print(df_r5.head(20).to_string(index=False))

    print(f"\n[Step2b] Done in {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
