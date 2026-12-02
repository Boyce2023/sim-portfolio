#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b1_short_slot_factor_scan.py
Strictly IS-only (<= 2024-12-31, ZERO OOS peeking!) bidirectional factor scan on V23.0 C_STRICT empty days.
Evaluates ~80 zero-financial NF_FULL/NF_TRUNC factors + microstructure features on:
  - 1d open-to-open return (ao[t+1]/ao[t] - 1)
  - Actual V23 empty-spell return (ao[t_next_v23]/ao[t] - 1)
  - 2d/3d open-to-open return & next-day sellable/limit-down lock rate
  - Top-10% vs Bottom-10% spread + Top-1-per-day 120bps net & 2022/2023/2024 consistency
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


def _eval_factor_bidir(
    name: str,
    vals: np.ndarray,  # (K_days, M) float32 aligned with day_idx
    elig: np.ndarray,  # (K_days, M) bool
    ret1: np.ndarray,  # (K_days, M) float32
    ret_sp: np.ndarray,
    ld1: np.ndarray,
    yr_idx: np.ndarray,
) -> list[dict]:
    """Evaluate both positive (+vals) and negative (-vals) directions strictly on IS days."""
    rows = []
    K, M = vals.shape
    for sign, dir_lbl in ((1.0, "POS"), (-1.0, "NEG")):
        x = vals * sign
        valid = elig & np.isfinite(x) & np.isfinite(ret1) & np.isfinite(ret_sp)
        top1_r1, top1_sp, top1_ld, top1_yr = [], [], [], []
        q90_r1, q10_r1, q90_sp, q10_sp = [], [], [], []

        for k in range(K):
            mk = valid[k]
            cnt = int(mk.sum())
            if cnt < 20:
                continue
            xk = x[k, mk]
            if np.nanstd(xk) < 1e-9:
                continue
            r1k = ret1[k, mk]
            spk = ret_sp[k, mk]
            ldk = ld1[k, mk]
            # Deterministic Top-1 (tie break small random/index not biased; here first argmax)
            best_i = int(np.argmax(xk))
            top1_r1.append(float(r1k[best_i]))
            top1_sp.append(float(spk[best_i]))
            top1_ld.append(bool(ldk[best_i]))
            top1_yr.append(int(yr_idx[k]))

            # Top 10% vs Bottom 10%
            q90 = np.nanpercentile(xk, 90)
            q10 = np.nanpercentile(xk, 10)
            m_hi = xk >= q90
            m_lo = xk <= q10
            if m_hi.any() and m_lo.any():
                q90_r1.append(float(np.mean(r1k[m_hi])))
                q10_r1.append(float(np.mean(r1k[m_lo])))
                q90_sp.append(float(np.mean(spk[m_hi])))
                q10_sp.append(float(np.mean(spk[m_lo])))

        if len(top1_r1) < 50 or len(q90_r1) < 50:
            continue
        t1_r1 = np.array(top1_r1)
        t1_sp = np.array(top1_sp)
        t1_yr = np.array(top1_yr)
        sp_spread_bp = (float(np.mean(q90_sp)) - float(np.mean(q10_sp))) * 1e4
        r1_spread_bp = (float(np.mean(q90_r1)) - float(np.mean(q10_r1))) * 1e4

        # Net after 120 bps switch cost!
        net120_sp = t1_sp - 0.0120
        yr_means = {}
        for y in (2022, 2023, 2024):
            my = t1_yr == y
            yr_means[y] = round(float(np.mean(t1_sp[my]) * 100.0), 2) if my.any() else np.nan
        pos_yrs = sum(1 for y in (2022, 2023, 2024) if np.isfinite(yr_means[y]) and yr_means[y] > 0.4)

        rows.append({
            "factor": name, "dir": dir_lbl, "n_days": int(len(t1_r1)),
            "top1_1d_gross_bps": round(float(np.mean(t1_r1) * 1e4), 1),
            "top1_sp_gross_bps": round(float(np.mean(t1_sp) * 1e4), 1),
            "top1_sp_net120_bps": round(float(np.mean(net120_sp) * 1e4), 1),
            "top1_sp_wr120_pct": round(float((net120_sp > 0).mean() * 100.0), 1),
            "top1_ld_pct": round(float(np.mean(top1_ld) * 100.0), 2),
            "q90_sp_bps": round(float(np.mean(q90_sp) * 1e4), 1),
            "q10_sp_bps": round(float(np.mean(q10_sp) * 1e4), 1),
            "q_sp_spread_bps": round(sp_spread_bp, 1),
            "q_1d_spread_bps": round(r1_spread_bp, 1),
            "is_2022_sp_pct": yr_means[2022], "is_2023_sp_pct": yr_means[2023], "is_2024_sp_pct": yr_means[2024],
            "is_pos_yrs": int(pos_yrs),
        })
    return rows


def main() -> None:
    t0 = time.time()
    print("[StepB1] Loading IS-truncated V23 environment (<= 2024-12-31)...", flush=True)
    # Strictly load NF_TRUNC so OOS is physically invisible!
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    nf_dir = env["nf_dir"]
    cal = env["cal"]
    T = env["T"]

    # IS c_strict days (entry t, signal ts = t - 1 >= 1)
    is_c_days = [t for t in range(1, T - 1) if env["c_strict_mask"][t]]
    K = len(is_c_days)
    t_arr = np.array(is_c_days, dtype=np.int32)
    ts_arr = t_arr - 1
    yr_idx = np.array([int(cal[t][:4]) for t in is_c_days], dtype=np.int32)

    # Map cal t -> NF_TRUNC row index
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_t_idx = np.array([nf_d2i[cal[t]] for t in t_arr], dtype=np.int32)
    nf_ts_idx = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    # Next V23 trigger index for each IS c_strict day (for spell-end return target)
    next_v23_t = np.zeros(K, dtype=np.int32)
    for k, t in enumerate(is_c_days):
        nxt = t + 1
        while nxt < T - 1 and (not env["st_busy"][nxt]):
            nxt += 1
        next_v23_t[k] = min(nxt, T - 1)

    # Load core gating arrays only for ts_arr
    _load_ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts_idx], dtype=dt)
    ht_ts = _load_ts("has_trade", bool)
    trad_ts = _load_ts("tradable_T", bool)
    isst_ts = _load_ts("is_st", bool)
    gov_ts = _load_ts("gov_block", bool)
    dl_ts = _load_ts("days_listed", np.float32)
    cr_ts = _load_ts("close_raw", np.float32)
    a20_ts = _load_ts("amt20_yi", np.float32)

    # Buyable on t, non-.BJ, liquid, gap in [-5%, +5%]
    op_t = env["op_ret"][t_arr]
    elig = (
        env["non_bj"][None, :]
        & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 2.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= -0.05) & (op_t <= 0.05)
    )
    del ht_ts, trad_ts, isst_ts, gov_ts, dl_ts, cr_ts

    # Precompute target matrices (K, M)
    M = len(env["tickers"])
    ret1 = np.full((K, M), np.nan, dtype=np.float32)
    ret_sp = np.full((K, M), np.nan, dtype=np.float32)
    ld1 = np.zeros((K, M), dtype=bool)
    ao = env["ao"]
    sell_d = env["sell_d"]
    ht = env["ht"]
    for k, t in enumerate(is_c_days):
        ao_in = ao[t]
        ao_1 = ao[t + 1]
        ok1 = elig[k] & np.isfinite(ao_1) & (ao_1 > 0)
        ret1[k, ok1] = ao_1[ok1] / ao_in[ok1] - 1.0
        ld1[k] = elig[k] & (~(ht[t + 1] & sell_d[t + 1]))
        te = int(next_v23_t[k])
        # Roll forward to first sellable open >= te
        for j in np.flatnonzero(elig[k]):
            tx = te
            while tx < T and not (ht[tx, j] and sell_d[tx, j] and np.isfinite(ao[tx, j]) and ao[tx, j] > 0):
                tx += 1
            if tx < T and ao[t, j] > 0:
                ret_sp[k, j] = float(ao[tx, j]) / float(ao_in[j]) - 1.0

    # Baseline pool EW on IS c_strict days
    print(f"[StepB1] IS c_strict days={K}, avg elig stocks/day={elig.sum()/K:.0f}, "
          f"EW_1d={np.nanmean(ret1)*1e4:+.1f}bps, EW_spell={np.nanmean(ret_sp)*1e4:+.1f}bps, ld_rate={ld1[elig].mean()*100:.2f}%")

    # List of all NF_TRUNC precomputed features to scan
    nf_features = [
        "r1", "r3", "r5", "r20", "r60", "dd60", "pos120", "ma20_slope5",
        "amt20_yi", "amt5v20", "amt20v60", "amt_ratio20", "turn60", "upsh_1d", "upsh_5d",
        "float_mv_yi", "total_mv_yi", "zt_flag", "ind_rep_p95",
        "pm_hold", "pm_prev4q_max", "fh_cnt", "retail_lag_pct", "xq_surge_5v60",
        "f_br_cov_accel", "f_clean_lockup", "f_fh_sweet_qoq", "f_fmv_compact_bell",
        "f_fresh_brk_nochase", "f_heat_inst_lead", "f_heat_mainline_z120", "f_ind_rep_z",
        "f_intra_sw2_r3", "f_intra_sw2_r20", "f_intra_sw2_r60", "f_kpl_concept_pulse",
        "f_light_chip_anti_crowd", "f_margin_sweet", "f_pm_newface_anti_old", "f_pm_sweet_1_6",
        "f_pos120_sweet_bell", "f_rk_amt5v20", "f_rk_r20", "f_rk_r60",
        "f_sw1_amt_share_z60", "f_sw1_desoe_20d", "f_sw1_desoe_5d", "f_sw1_zt_pct_5d",
        "f_sw2_amt_share_5d", "f_sw2_amt_share_z60", "f_sw2_dd60", "f_sw2_desoe_20d",
        "f_sw2_desoe_5d", "f_sw2_liq_cnt", "f_sw2_pct_ma20", "f_sw2_zt_pct_5d",
        "f_sw3_desoe_20d", "f_us_bkt_r20", "f_us_scis_20d", "f_washout_ignition",
    ]

    all_rows: list[dict] = []
    for fn in nf_features:
        arr = _load_ts(fn, np.float32)
        all_rows.extend(_eval_factor_bidir(fn, arr, elig, ret1, ret_sp, ld1, yr_idx))
        del arr

    # Derived causal microstructure features strictly <= ts (or 09:25 open gap on t)
    ac_ts = _load_ts("adj_close", np.float32)
    ao_ts = _load_ts("adj_open", np.float32)
    ah_ts = _load_ts("adj_high", np.float32)
    al_ts = _load_ts("adj_low", np.float32)
    m10_ts = _load_ts("ma10", np.float32)
    m20_ts = _load_ts("ma20", np.float32)
    m60_ts = _load_ts("ma60", np.float32)
    hi60_ts = _load_ts("hi60", np.float32)
    r1_ts = _load_ts("r1", np.float32)
    amty_ts = _load_ts("amount_yuan", np.float32)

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
            "open_gap_minus_r1": (op_t - r1_ts).astype(np.float32),
        }
    for dname, darr in derived.items():
        all_rows.extend(_eval_factor_bidir(dname, darr, elig, ret1, ret_sp, ld1, yr_idx))
    del ac_ts, ao_ts, ah_ts, al_ts, m10_ts, m20_ts, m60_ts, hi60_ts, r1_ts, amty_ts, derived
    gc.collect()

    df_res = pd.DataFrame(all_rows).sort_values("top1_sp_net120_bps", ascending=False).reset_index(drop=True)
    df_res.to_csv(OUT_DIR / "step_b1_factor_scan_is.csv", index=False)

    print(f"\n[StepB1] Top 25 factors by IS Top-1 spell net120 (bps) | elapsed {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB:")
    cols_show = ["factor", "dir", "n_days", "top1_1d_gross_bps", "top1_sp_gross_bps", "top1_sp_net120_bps", "top1_sp_wr120_pct", "top1_ld_pct", "q_sp_spread_bps", "is_2022_sp_pct", "is_2023_sp_pct", "is_2024_sp_pct", "is_pos_yrs"]
    print(df_res.head(25)[cols_show].to_string(index=False))

    print("\n[StepB1] Top 15 factors by Q90-Q10 spell spread (bps):")
    print(df_res.sort_values("q_sp_spread_bps", ascending=False).head(15)[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
