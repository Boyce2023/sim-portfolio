#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_score_1130.py
Strict zero-lookahead 11:30 snapshot scorer for all 4 V3.2 strategies (S1, S2, S3, S4)
and s5a_strict skip tag across extrapolation ratios (/0.55 main, /0.50, /0.60).
Includes built-in EOD-snapshot parity verification against bundle sigs.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
BD_FULL = Path("/tmp/v3_refine_bundle_full")

for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock/astock_beta_v2/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/common"),
    str(SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part5_s2_softscore_funnel_overhaul"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part2_ranking_instgap_opt"),
    str(SIM / "backtests_astock/astock_beta_v2/s2_rotation_card_v21"),
    str(SIM / "backtests_astock/astock_beta_v2/s2_rotation_card"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part4_s3_gate_top50_overhaul"),
    str(SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card_v21"),
    str(SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_s4_s5_rescue as r0  # noqa: E402
import _p6_common as p6  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402
import run_v51_s1_nofin as v51  # noqa: E402
import _part5_common as p5  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import _part4_common as p4  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _hyst_prefix_state(cond: np.ndarray, k_on: int = 3, k_off: int = 3) -> np.ndarray:
    """Compute causal state at day t using condition on day t combined with EOD history up to t-1."""
    out = np.zeros(len(cond), dtype=bool)
    st = False
    oc = fc = 0
    for i, c in enumerate(cond):
        if c:
            oc += 1
            fc = 0
            if not st and oc >= k_on:
                st = True
        else:
            fc += 1
            oc = 0
            if st and fc >= k_off:
                st = False
        out[i] = st
    return out


def build_macro_1130_states(bars_df: pd.DataFrame, nf_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Reconstruct strict causal 11:30 index levels & macro gates g1b, g1c, rebound_ok across 1,430 days."""
    mac = pd.read_parquet(OUT_DIR / "macro_daily_bounds.parquet").sort_values("date").reset_index(drop=True)
    dates = mac["date"].astype(str).tolist()
    idx_p = OUT_DIR / "cache_index_intraday.parquet"
    idx_df = pd.read_parquet(idx_p) if idx_p.exists() else pd.DataFrame()

    # Extract actual 11:30 / prev-15:00 ratios for index/ETF codes
    idx_1130: dict[str, dict[str, float]] = {}
    if not idx_df.empty:
        for bc, g in idx_df.groupby("code"):
            g = g.sort_values(["date", "hhmm_int"])
            am = g[g["hhmm_int"] <= 1130].groupby("date")["close"].last()
            pm = g[g["hhmm_int"] == 1500].groupby("date")["close"].last()
            idx_1130[str(bc)] = {
                "am": am.to_dict(),
                "pm": pm.to_dict(),
            }

    # Build day-by-day intraday morning drift (o_0930 -> c_1130) from stock bars grouped by cap/board
    fmv_mm = np.load(nf_dir / "float_mv_yi.npy", mmap_mode="r")
    dates_nf = np.load(nf_dir / "dates.npy").astype("<U10")
    codes_nf = np.load(nf_dir / "codes.npy").astype(str)
    i0 = int(np.searchsorted(dates_nf, dates[0], side="left"))
    d2t = {d: t for t, d in enumerate(dates)}
    c2j = {c: j for j, c in enumerate(codes_nf)}

    drift_all: dict[str, list[float]] = {}
    drift_lg: dict[str, list[float]] = {}
    drift_cx: dict[str, list[float]] = {}
    drift_sm: dict[str, list[float]] = {}
    amt_am_tot_by_d: dict[str, float] = {}

    if not bars_df.empty:
        valid = bars_df[(bars_df["o_0930"] > 0) & (bars_df["c_1130"] > 0)].copy()
        for r in valid.itertuples(index=False):
            ds = str(r.date)
            t = d2t.get(ds, -1)
            j = c2j.get(str(r.code), -1)
            if t < 0 or j < 0:
                continue
            dr = float(r.c_1130) / float(r.o_0930) - 1.0
            if abs(dr) > 0.25:
                continue
            drift_all.setdefault(ds, []).append(dr)
            fv = float(fmv_mm[i0 + t, j])
            if np.isfinite(fv) and fv >= 200.0:
                drift_lg.setdefault(ds, []).append(dr)
            elif str(r.code).startswith(("300", "301")):
                drift_cx.setdefault(ds, []).append(dr)
            else:
                drift_sm.setdefault(ds, []).append(dr)
            amt_am_tot_by_d[ds] = amt_am_tot_by_d.get(ds, 0.0) + float(r.amt_am or 0.0)

    def _med_drift(d_map: dict[str, list[float]], fb_map: dict[str, list[float]], ds: str) -> float:
        vals = d_map.get(ds, [])
        if len(vals) >= 5:
            return float(np.median(vals))
        fb = fb_map.get(ds, [])
        return float(np.median(fb)) if fb else 0.0

    # Reconstruct c3_1130, cx_1130, c1k_1130 with source tagging and validate against sz.399300/399006/399852
    c3_1130 = np.zeros(len(dates), dtype=np.float64)
    cx_1130 = np.zeros(len(dates), dtype=np.float64)
    c1k_1130 = np.zeros(len(dates), dtype=np.float64)
    src_300, src_cx, src_1k = [], [], []

    # Check proxy drift correlation on direct index overlap (2023-08..2024-09)
    val_rows = []
    for i, ds in enumerate(dates):
        prev_ds = dates[i - 1] if i > 0 else None
        # CSI300
        d_c3 = idx_1130.get("sz.399300", {}).get("am", {}).get(ds)
        e_510300_am = idx_1130.get("sh.510300", {}).get("am", {}).get(ds)
        e_510300_pm = idx_1130.get("sh.510300", {}).get("pm", {}).get(prev_ds) if prev_ds else None
        c3_lag1 = float(mac.loc[i, "c3_lag1"]) if pd.notna(mac.loc[i, "c3_lag1"]) else float(mac.loc[i, "c3_o"])
        c3_o = float(mac.loc[i, "c3_o"])
        c3_l, c3_h = float(mac.loc[i, "c3_l"]), float(mac.loc[i, "c3_h"])
        est_c3 = float(np.clip(c3_o * (1.0 + _med_drift(drift_lg, drift_all, ds)), c3_l, c3_h))
        if d_c3 is not None:
            c3_1130[i] = float(d_c3)
            src_300.append("idx_15m")
            val_rows.append(("c3", ds, float(d_c3) / c3_o - 1.0, est_c3 / c3_o - 1.0))
        elif e_510300_am is not None and e_510300_pm is not None and e_510300_pm > 0:
            c3_1130[i] = float(np.clip(c3_lag1 * (e_510300_am / e_510300_pm), c3_l, c3_h))
            src_300.append("etf_30m")
        else:
            c3_1130[i] = est_c3
            src_300.append("proxy_drift")

        # ChiNext
        d_cx = idx_1130.get("sz.399006", {}).get("am", {}).get(ds)
        e_cx_am = idx_1130.get("sz.159915", {}).get("am", {}).get(ds)
        e_cx_pm = idx_1130.get("sz.159915", {}).get("pm", {}).get(prev_ds) if prev_ds else None
        cx_lag1 = float(mac.loc[i, "cx_lag1"]) if pd.notna(mac.loc[i, "cx_lag1"]) else float(mac.loc[i, "cx_o"])
        cx_o = float(mac.loc[i, "cx_o"])
        cx_l, cx_h = float(mac.loc[i, "cx_l"]), float(mac.loc[i, "cx_h"])
        est_cx = float(np.clip(cx_o * (1.0 + _med_drift(drift_cx, drift_all, ds)), cx_l, cx_h))
        if d_cx is not None:
            cx_1130[i] = float(d_cx)
            src_cx.append("idx_15m")
            val_rows.append(("cx", ds, float(d_cx) / cx_o - 1.0, est_cx / cx_o - 1.0))
        elif e_cx_am is not None and e_cx_pm is not None and e_cx_pm > 0:
            cx_1130[i] = float(np.clip(cx_lag1 * (e_cx_am / e_cx_pm), cx_l, cx_h))
            src_cx.append("etf_15m")
        else:
            cx_1130[i] = est_cx
            src_cx.append("proxy_drift")

        # CSI1000
        d_1k = idx_1130.get("sz.399852", {}).get("am", {}).get(ds)
        e_1k_am = idx_1130.get("sh.512100", {}).get("am", {}).get(ds)
        e_1k_pm = idx_1130.get("sh.512100", {}).get("pm", {}).get(prev_ds) if prev_ds else None
        c1k_lag1 = float(mac.loc[i, "c1k_lag1"]) if pd.notna(mac.loc[i, "c1k_lag1"]) else float(mac.loc[i, "c1k_o"])
        c1k_o = float(mac.loc[i, "c1k_o"])
        c1k_l, c1k_h = float(mac.loc[i, "c1k_l"]), float(mac.loc[i, "c1k_h"])
        est_1k = float(np.clip(c1k_o * (1.0 + _med_drift(drift_sm, drift_all, ds)), c1k_l, c1k_h))
        if d_1k is not None:
            c1k_1130[i] = float(d_1k)
            src_1k.append("idx_15m")
            val_rows.append(("c1k", ds, float(d_1k) / c1k_o - 1.0, est_1k / c1k_o - 1.0))
        elif e_1k_am is not None and e_1k_pm is not None and e_1k_pm > 0:
            c1k_1130[i] = float(np.clip(c1k_lag1 * (e_1k_am / e_1k_pm), c1k_l, c1k_h))
            src_1k.append("etf_30m")
        else:
            c1k_1130[i] = est_1k
            src_1k.append("proxy_drift")

    # Causal macro evaluation: on day t, use EOD condition for [0..t-1] and 11:30 condition for day t!
    cond_b_eod = ((mac["cx_c"] > mac["cx_thr60"]) | (mac["c3_c"] > mac["c3_thr60"])).to_numpy()
    cond_c_eod = cond_b_eod | (mac["c1k_c"] > mac["c1k_thr60"]).to_numpy()
    cond_b_1130 = (cx_1130 > mac["cx_thr60"].to_numpy()) | (c3_1130 > mac["c3_thr60"].to_numpy())
    cond_c_1130 = cond_b_1130 | (c1k_1130 > mac["c1k_thr60"].to_numpy())

    # Because hysteresis state up to t-1 is pre-determined by EOD[0..t-1], day t's 11:30 state is:
    # if can_flip[t]: state flips if cond_1130[t] matches flip direction, else stays prev_st[t]!
    g1b_prev = mac["g1b_prev"].to_numpy(bool)
    g1b_cf = mac["g1b_can_flip"].to_numpy(bool)
    g1b_1130 = np.where(g1b_cf, np.where(g1b_prev, cond_b_1130, cond_b_1130), g1b_prev)

    g1c_prev = mac["g1c_prev"].to_numpy(bool)
    g1c_cf = mac["g1c_can_flip"].to_numpy(bool)
    g1c_1130 = np.where(g1c_cf, cond_c_1130, g1c_prev)

    reb_1130 = (
        (c3_1130 > mac["c3_thr10"].to_numpy())
        | (c1k_1130 > mac["c1k_thr10"].to_numpy())
        | (c3_1130 > mac["c3_lag5"].to_numpy())
        | (c1k_1130 > mac["c1k_lag5"].to_numpy())
    )
    reb_eod = (
        (mac["c3_c"].to_numpy() > mac["c3_thr10"].to_numpy())
        | (mac["c1k_c"].to_numpy() > mac["c1k_thr10"].to_numpy())
        | (mac["c3_c"].to_numpy() > mac["c3_lag5"].to_numpy())
        | (mac["c1k_c"].to_numpy() > mac["c1k_lag5"].to_numpy())
    )
    reb_prev = np.concatenate([[reb_eod[0]], reb_eod[:-1]])

    mac["c3_1130"] = c3_1130
    mac["cx_1130"] = cx_1130
    mac["c1k_1130"] = c1k_1130
    mac["g1b_1130"] = g1b_1130
    mac["g1c_1130"] = g1c_1130
    mac["reb_1130"] = reb_1130
    mac["reb_prev"] = reb_prev
    mac["reb_eod"] = reb_eod
    mac["g1b_eod"] = _hyst_prefix_state(cond_b_eod, 3, 3)
    mac["g1c_eod"] = _hyst_prefix_state(cond_c_eod, 3, 3)
    mac["src_300"] = src_300
    mac["src_cx"] = src_cx
    mac["src_1k"] = src_1k

    diag = {
        "n_days": len(dates),
        "g1b_1130_vs_eod_agree": round(float((mac["g1b_1130"] == mac["g1b_eod"]).mean()), 4),
        "g1c_1130_vs_eod_agree": round(float((mac["g1c_1130"] == mac["g1c_eod"]).mean()), 4),
        "reb_1130_vs_eod_agree": round(float((mac["reb_1130"] == mac["reb_eod"]).mean()), 4),
        "proxy_val": {},
    }
    if val_rows:
        vdf = pd.DataFrame(val_rows, columns=["idx", "date", "true_dr", "est_dr"])
        for nm, g in vdf.groupby("idx"):
            diag["proxy_val"][nm] = {
                "n": int(len(g)),
                "corr_0930_1130": round(float(g["true_dr"].corr(g["est_dr"])), 4),
                "sign_agree": round(float(((g["true_dr"] > 0) == (g["est_dr"] > 0)).mean()), 4),
            }
    mac.to_parquet(OUT_DIR / "macro_1130_states.parquet", index=False)
    return mac, diag


def _extract_prior_window_stats(nf_dir: Path, dates_w: list[str], pairs_df: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """
    Extract exact <= t-1 history primitives for every (code, date) pair in pairs_df
    using memory-mapped NF_FULL arrays (minimal RAM).
    """
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    i0 = int(np.searchsorted(dates_all, dates_w[0], side="left"))
    d2g = {str(d): i for i, d in enumerate(dates_all)}
    c2j = {str(c): j for j, c in enumerate(codes_all)}

    ht = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
    ac = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    ah = np.load(nf_dir / "adj_high.npy", mmap_mode="r")
    al = np.load(nf_dir / "adj_low.npy", mmap_mode="r")
    amt = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
    pac = np.load(nf_dir / "prev_adj_close.npy", mmap_mode="r")
    qf = np.load(nf_dir / "qfq_factor.npy", mmap_mode="r")
    m20 = np.load(nf_dir / "ma20.npy", mmap_mode="r")
    m60 = np.load(nf_dir / "ma60.npy", mmap_mode="r")
    r20 = np.load(nf_dir / "r20.npy", mmap_mode="r")
    r40_lag = np.load(nf_dir / "mr40.npy", mmap_mode="r") if (nf_dir / "mr40.npy").exists() else None
    zt = np.load(nf_dir / "zt_flag.npy", mmap_mode="r")

    # Group needed pairs by code for vectorized single-column history extraction
    by_code: dict[str, list[str]] = {}
    for c, d in zip(pairs_df["code"].astype(str), pairs_df["date"].astype(str)):
        by_code.setdefault(c, []).append(d)

    out: dict[tuple[str, str], dict] = {}
    for c6, d_list in by_code.items():
        j = c2j.get(c6, -1)
        if j < 0:
            continue
        ht_j = np.asarray(ht[:, j], dtype=bool)
        ac_raw_j = np.asarray(ac[:, j], dtype=np.float64)
        ah_raw_j = np.asarray(ah[:, j], dtype=np.float64)
        al_raw_j = np.asarray(al[:, j], dtype=np.float64)
        amt_j = np.asarray(amt[:, j], dtype=np.float64)

        # Forward-filled close (for ma20, ma60, r20, r40, r60, pos180, brk180)
        ac_ff_j = pd.Series(np.where(ht_j & (ac_raw_j > 0), ac_raw_j, np.nan)).ffill().to_numpy(dtype=np.float64)
        ah_u_j = np.where(ht_j & np.isfinite(ah_raw_j) & (ah_raw_j > 0), ah_raw_j, ac_ff_j)
        al_u_j = np.where(ht_j & np.isfinite(al_raw_j) & (al_raw_j > 0), al_raw_j, ac_ff_j)

        for ds in d_list:
            g_t = d2g.get(ds, -1)
            if g_t < 60:
                continue
            # 19d & 59d ac_ff sums
            sum19_ac = float(np.nansum(ac_ff_j[max(0, g_t - 19) : g_t]))
            cnt19_ac = int(np.sum(np.isfinite(ac_ff_j[max(0, g_t - 19) : g_t])))
            sum59_ac = float(np.nansum(ac_ff_j[max(0, g_t - 59) : g_t]))
            cnt59_ac = int(np.sum(np.isfinite(ac_ff_j[max(0, g_t - 59) : g_t])))
            m20_lag5 = float(m20[g_t - 5, j]) if g_t >= 5 else np.nan

            # Amt sums (ht_j masked nanmean!)
            w19_am = np.where(ht_j[max(0, g_t - 19) : g_t] & (amt_j[max(0, g_t - 19) : g_t] > 0), amt_j[max(0, g_t - 19) : g_t], np.nan)
            w59_am = np.where(ht_j[max(0, g_t - 59) : g_t] & (amt_j[max(0, g_t - 59) : g_t] > 0), amt_j[max(0, g_t - 59) : g_t], np.nan)
            sum19_amt = float(np.nansum(w19_am))
            cnt19_amt = int(np.sum(np.isfinite(w19_am)))
            sum59_amt = float(np.nansum(w59_am))
            cnt59_amt = int(np.sum(np.isfinite(w59_am)))
            # S1 amt_spk lagged median (shift 1 rolling 20d)
            w20p_am = np.where(ht_j[max(0, g_t - 20) : g_t] & (amt_j[max(0, g_t - 20) : g_t] > 0), amt_j[max(0, g_t - 20) : g_t], np.nan)
            fin20p = w20p_am[np.isfinite(w20p_am)]
            amt_med_p = float(np.median(fin20p)) if len(fin20p) >= 10 else np.nan

            # S5a amt_3d_lag1 & prev_ah
            a3_w = np.where(ht_j[max(0, g_t - 3) : g_t] & (amt_j[max(0, g_t - 3) : g_t] > 0), amt_j[max(0, g_t - 3) : g_t], np.nan)
            fin_a3 = a3_w[np.isfinite(a3_w)]
            amt_3d_lag1 = float(np.mean(fin_a3)) if len(fin_a3) >= 2 else np.nan
            prev_ah = float(ah_raw_j[g_t - 1])

            # Rolling hi/lo up to g_t - 1 (calendar u-arrays for S2/S3, ac_ff-only for S1 dd60/dd120)
            hi59_ah = float(np.nanmax(np.where(ht_j[max(0, g_t - 59) : g_t], ah_raw_j[max(0, g_t - 59) : g_t], np.nan)))
            hi59_ac = float(np.nanmax(ac_ff_j[max(0, g_t - 59) : g_t]))
            hi119_ac = float(np.nanmax(ac_ff_j[max(0, g_t - 119) : g_t]))
            hi119_u = float(np.nanmax(ah_u_j[max(0, g_t - 119) : g_t]))
            hi179_u = float(np.nanmax(ah_u_j[max(0, g_t - 179) : g_t]))
            lo179_u = float(np.nanmin(al_u_j[max(0, g_t - 179) : g_t]))

            # Traded-day 119d hi/lo for NF_FULL pos120 (S4)
            tr_ah = ah_raw_j[:g_t][ht_j[:g_t]]
            tr_al = al_raw_j[:g_t][ht_j[:g_t]]
            hi119_tr = float(np.nanmax(tr_ah[-119:])) if len(tr_ah) else np.nan
            lo119_tr = float(np.nanmin(tr_al[-119:])) if len(tr_al) else np.nan

            # Wave 6 lagged hits (k=20..120 in steps of 20, strictly >= i0 to match s2_v2_cache)
            w_cnt_prev = 0.0
            for kl in range(20, 121, 20):
                gk = g_t - kl
                if gk >= i0 and np.isfinite(r20[gk, j]) and r20[gk, j] >= 0.25 and np.isfinite(ac_ff_j[gk]) and np.isfinite(m60[gk, j]) and ac_ff_j[gk] > m60[gk, j]:
                    w_cnt_prev += 1.0

            # S3 mr40_prev249
            lo_r40 = max(40, g_t - 249)
            if g_t > lo_r40:
                r40_prev = ac_ff_j[lo_r40:g_t] / np.maximum(ac_ff_j[lo_r40 - 40 : g_t - 40], 1e-6) - 1.0
                mr40_prev249 = float(np.nanmax(r40_prev)) if np.isfinite(r40_prev).any() else np.nan
            else:
                mr40_prev249 = np.nan

            # zt_4d_prev (prev 4 days for zt_5d)
            zt_4d_prev = float(np.sum(zt[max(0, g_t - 4) : g_t, j]))

            out[(c6, ds)] = {
                "g_t": g_t,
                "j_nf": j,
                "qf": float(qf[g_t, j]),
                "pac": float(pac[g_t, j]) if np.isfinite(pac[g_t, j]) and pac[g_t, j] > 0 else float(ac_ff_j[g_t - 1]),
                "ac_lag20": float(ac_ff_j[g_t - 20]) if g_t >= 20 else np.nan,
                "ac_lag40": float(ac_ff_j[g_t - 40]) if g_t >= 40 else np.nan,
                "ac_lag60": float(ac_ff_j[g_t - 60]) if g_t >= 60 else np.nan,
                "sum19_ac": sum19_ac, "cnt19_ac": cnt19_ac,
                "sum59_ac": sum59_ac, "cnt59_ac": cnt59_ac,
                "m20_lag5": m20_lag5,
                "sum19_amt": sum19_amt, "cnt19_amt": cnt19_amt,
                "sum59_amt": sum59_amt, "cnt59_amt": cnt59_amt,
                "amt_med_p": amt_med_p,
                "amt_3d_lag1": amt_3d_lag1,
                "prev_ah": prev_ah,
                "hi59_ah": hi59_ah,
                "hi59_ac": hi59_ac,
                "hi119_ac": hi119_ac,
                "hi119_u": hi119_u,
                "hi179_u": hi179_u,
                "lo179_u": lo179_u,
                "hi119_tr": hi119_tr,
                "lo119_tr": lo119_tr,
                "w_cnt_prev": w_cnt_prev,
                "mr40_prev249": mr40_prev249,
                "zt_4d_prev": zt_4d_prev,
            }
    return out


def score_all_snapshots(
    bars_df: pd.DataFrame,
    mac_df: pd.DataFrame,
    am_fracs: tuple[float, ...] = (0.55, 0.50, 0.60),
    test_eod_parity: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Score S1, S2, S3, S4, and s5a_strict causally at 11:30 across am_fracs,
    or on EOD snapshots when test_eod_parity=True.
    """
    nf = r0.NF_FULL
    dates_w = mac_df["date"].astype(str).tolist()
    T_w = len(dates_w)
    dates_all = np.load(nf / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, dates_w[0], side="left"))
    i1 = i0 + T_w
    codes_nf = np.load(nf / "codes.npy").astype(str)
    tickers_nf = np.load(nf / "tickers.npy").astype(str)
    bt_nf = np.load(nf / "board_type.npy")
    non_bj = ~((bt_nf == 2) | (bt_nf == 3) | np.char.endswith(tickers_nf, ".BJ") | np.char.startswith(codes_nf, "8") | np.char.startswith(codes_nf, "4") | np.char.startswith(codes_nf, "920"))
    is20_nf = np.array([str(t).startswith(("300", "301", "688", "689")) for t in tickers_nf], dtype=bool)
    d2t = {d: t for t, d in enumerate(dates_w)}
    c2j = {c: j for j, c in enumerate(codes_nf)}

    mf = pd.read_parquet(OUT_DIR / "fetch_manifest.parquet")
    # Include all UB pairs from manifest (S1|S2|S3|S4)
    ub_df = mf[mf["s1"] | mf["s2"] | mf["s3"] | mf["s4"]][["code", "date", "s1", "s2", "s3", "s4"]].copy()

    # Build lookup of intraday (c6, date) -> bar row
    bar_map: dict[tuple[str, str], dict] = {}
    if not test_eod_parity and not bars_df.empty:
        for r in bars_df.itertuples(index=False):
            bar_map[(str(r.code), str(r.date))] = {
                "o_0930": float(r.o_0930), "h_am": float(r.h_am), "l_am": float(r.l_am),
                "c_1130": float(r.c_1130), "amt_am": float(r.amt_am or 0.0),
                "o_1300": float(r.o_1300) if pd.notna(r.o_1300) else np.nan,
                "l_1330": float(r.l_1330) if pd.notna(r.l_1330) else np.nan,
                "c_1500": float(r.c_1500) if pd.notna(r.c_1500) else np.nan,
            }

    priors = _extract_prior_window_stats(nf, dates_w, ub_df)

    # Load NF raw arrays for EOD / static fields
    cr_mm = np.load(nf / "close_raw.npy", mmap_mode="r")[i0:i1]
    ac_mm = np.load(nf / "adj_close.npy", mmap_mode="r")[i0:i1]
    ao_mm = np.load(nf / "adj_open.npy", mmap_mode="r")[i0:i1]
    ah_mm = np.load(nf / "adj_high.npy", mmap_mode="r")[i0:i1]
    al_mm = np.load(nf / "adj_low.npy", mmap_mode="r")[i0:i1]
    amt_mm = np.load(nf / "amount_yuan.npy", mmap_mode="r")[i0:i1]
    ht_mm = np.load(nf / "has_trade.npy", mmap_mode="r")[i0:i1]
    tr_mm = np.load(nf / "tradable_T.npy", mmap_mode="r")[i0:i1]
    st_mm = np.load(nf / "is_st.npy", mmap_mode="r")[i0:i1]
    gv_mm = np.load(nf / "gov_block.npy", mmap_mode="r")[i0:i1]
    dl_mm = np.load(nf / "days_listed.npy", mmap_mode="r")[i0:i1]

    def _get_snap_vals(c6: str, ds: str, am_frac: float) -> dict | None:
        t = d2t.get(ds, -1)
        j = c2j.get(c6, -1)
        pr = priors.get((c6, ds))
        if t < 0 or j < 0 or pr is None or pr["qf"] <= 0:
            return None
        qf = pr["qf"]
        if test_eod_parity:
            if not bool(ht_mm[t, j]):
                return None
            ac_v = float(ac_mm[t, j])
            ah_v = float(ah_mm[t, j])
            al_v = float(al_mm[t, j])
            ao_v = float(ao_mm[t, j])
            cl_r = float(cr_mm[t, j])
            amt_v = float(amt_mm[t, j])
            o_1300 = np.nan
            l_1330 = np.nan
        else:
            b = bar_map.get((c6, ds))
            if b is None or not np.isfinite(b["c_1130"]) or b["c_1130"] <= 0:
                return None
            cl_r = b["c_1130"]
            ac_v = cl_r / qf
            ah_v = b["h_am"] / qf if np.isfinite(b["h_am"]) else ac_v
            al_v = b["l_am"] / qf if np.isfinite(b["l_am"]) else ac_v
            ao_v = b["o_0930"] / qf if np.isfinite(b["o_0930"]) else float(ao_mm[t, j])
            amt_v = b["amt_am"] / am_frac
            o_1300 = b["o_1300"]
            l_1330 = b["l_1330"]

        pac_v = pr["pac"]
        r1 = ac_v / pac_v - 1.0 if (np.isfinite(pac_v) and pac_v > 0) else np.nan
        r20 = ac_v / pr["ac_lag20"] - 1.0 if (np.isfinite(pr["ac_lag20"]) and pr["ac_lag20"] > 0) else np.nan
        r40 = ac_v / pr["ac_lag40"] - 1.0 if (np.isfinite(pr["ac_lag40"]) and pr["ac_lag40"] > 0) else np.nan
        r60 = ac_v / pr["ac_lag60"] - 1.0 if (np.isfinite(pr["ac_lag60"]) and pr["ac_lag60"] > 0) else np.nan
        ma20 = (pr["sum19_ac"] + ac_v) / (pr["cnt19_ac"] + 1)
        ma60 = (pr["sum59_ac"] + ac_v) / (pr["cnt59_ac"] + 1)
        m20s = (ma20 / pr["m20_lag5"] - 1.0) if (np.isfinite(pr["m20_lag5"]) and pr["m20_lag5"] > 0) else np.nan
        hi60 = max(pr["hi59_ah"], ah_v) if np.isfinite(pr["hi59_ah"]) else ah_v
        hi60_ac = max(pr["hi59_ac"], ac_v) if np.isfinite(pr["hi59_ac"]) else ac_v
        hi120_ac = max(pr["hi119_ac"], ac_v) if np.isfinite(pr["hi119_ac"]) else ac_v
        hi120_u = max(pr["hi119_u"], ah_v) if np.isfinite(pr["hi119_u"]) else ah_v
        hi180_u = max(pr["hi179_u"], ah_v) if np.isfinite(pr["hi179_u"]) else ah_v
        lo180_u = min(pr["lo179_u"], al_v) if np.isfinite(pr["lo179_u"]) else al_v
        dd60 = ac_v / max(hi60, 1e-6) - 1.0
        dd60_s1 = ac_v / max(hi60_ac, 1e-6) - 1.0
        dd120 = ac_v / max(hi120_u, 1e-6) - 1.0
        dd120_s1 = ac_v / max(hi120_ac, 1e-6) - 1.0
        pos180 = (ac_v - lo180_u) / max(hi180_u - lo180_u, 1e-6) if hi180_u > lo180_u else np.nan
        brk180 = ac_v / max(hi180_u, 1e-6)
        hi120_tr = max(pr["hi119_tr"], ah_v) if np.isfinite(pr["hi119_tr"]) else ah_v
        lo120_tr = min(pr["lo119_tr"], al_v) if np.isfinite(pr["lo119_tr"]) else al_v
        pos120 = (ac_v - lo120_tr) / max(hi120_tr - lo120_tr, 1e-6) if hi120_tr > lo120_tr else np.nan
        amt20_yi = ((pr["sum19_amt"] + max(amt_v, 0.0)) / (pr["cnt19_amt"] + (1 if amt_v > 0 else 0)) / 1e8) if (pr["cnt19_amt"] + (1 if amt_v > 0 else 0)) > 0 else 0.0
        amt60_yi = ((pr["sum59_amt"] + max(amt_v, 0.0)) / (pr["cnt59_amt"] + (1 if amt_v > 0 else 0)) / 1e8) if (pr["cnt59_amt"] + (1 if amt_v > 0 else 0)) > 0 else 0.0
        amt20v60 = amt20_yi / amt60_yi if amt60_yi > 0 else np.nan
        amtr20 = (amt_v / 1e8) / amt20_yi if amt20_yi > 0 else 0.0
        amt_spk = amt_v / pr["amt_med_p"] if (np.isfinite(pr["amt_med_p"]) and pr["amt_med_p"] > 0) else np.nan
        upsh1 = max(0.0, ah_v - max(ao_v, ac_v)) / max(ah_v - al_v, 1e-6) if ah_v > al_v else 0.0
        mr40_s3 = max(pr["mr40_prev249"], r40) if (np.isfinite(pr["mr40_prev249"]) and np.isfinite(r40)) else (r40 if np.isfinite(r40) else pr["mr40_prev249"])
        reig = amt_v / pr["amt_3d_lag1"] if (np.isfinite(pr["amt_3d_lag1"]) and pr["amt_3d_lag1"] > 0) else np.nan

        lim = 0.20 if (is20_nf[j] and (not c6.startswith("30") or ds >= "2020-08-24")) else 0.10
        prev_raw = pac_v * qf
        zt_px_raw = round(prev_raw * (1.0 + lim), 2) if np.isfinite(prev_raw) else np.nan
        is_zt_now = bool(np.isfinite(zt_px_raw) and cl_r >= zt_px_raw - 0.015)
        zt_5d = pr["zt_4d_prev"] + (1.0 if is_zt_now else 0.0)
        buy_1300 = bool(
            np.isfinite(o_1300) and o_1300 > 0 and (not np.isfinite(zt_px_raw) or o_1300 < zt_px_raw - 0.015 or (np.isfinite(l_1330) and l_1330 < zt_px_raw - 0.015))
        )
        return {
            "t": t, "j": j, "code": c6, "date": ds, "qf": qf,
            "cl_r": cl_r, "ac": ac_v, "ao": ao_v, "ah": ah_v, "al": al_v, "pac": pac_v,
            "amt_v": amt_v, "r1": r1, "r20": r20, "r40": r40, "r60": r60,
            "ma20": ma20, "ma60": ma60, "m20s": m20s,
            "dd60": dd60, "dd60_s1": dd60_s1, "dd120": dd120, "dd120_s1": dd120_s1, "pos180": pos180, "brk180": brk180, "pos120": pos120,
            "amt20_yi": amt20_yi, "amt20v60": amt20v60, "amtr20": amtr20, "amt_spk": amt_spk,
            "upsh1": upsh1, "mr40_s3": mr40_s3, "reig": reig,
            "zt_5d": zt_5d, "w_cnt_prev": pr["w_cnt_prev"], "prev_ah": pr["prev_ah"],
            "o_1300": o_1300, "adj_o_1300": o_1300 / qf if np.isfinite(o_1300) else np.nan,
            "buyable_1300": buy_1300,
            "gap_1300_pct": round((o_1300 / qf / pac_v - 1.0) * 100.0, 2) if (np.isfinite(o_1300) and pac_v > 0) else np.nan,
        }

    # Build snapshot dicts lazily per (strategy, am_frac) to keep RSS < 1800 MB
    frac_list = (1.0,) if test_eod_parity else am_fracs
    ub_by_col = {col: ub_df[ub_df[col]][["code", "date"]].copy() for col in ("s1", "s2", "s3", "s4")}

    def _build_smap_sub(col: str, fr: float) -> dict[tuple[str, str], dict]:
        d_f: dict[tuple[str, str], dict] = {}
        for r in ub_by_col[col].itertuples(index=False):
            sv = _get_snap_vals(str(r.code), str(r.date), fr)
            if sv is not None:
                d_f[(str(r.code), str(r.date))] = sv
        return d_f

    # Also compute causal s5a_strict pre-arrays (s2d20, mr_7_75) across ub_df
    s2d20_mm = np.load(nf / "f_sw2_desoe_20d.npy", mmap_mode="r")[i0:i1]
    r20_full_mm = np.load(nf / "r20.npy", mmap_mode="r")
    s5a_pre: dict[tuple[int, int], tuple[float, float]] = {}
    for r in ub_df.itertuples(index=False):
        t = d2t.get(str(r.date), -1)
        j = c2j.get(str(r.code), -1)
        if t < 0 or j < 0 or (t, j) in s5a_pre:
            continue
        g_t = i0 + t
        s2dv = float(s2d20_mm[t, j]) if np.isfinite(s2d20_mm[t, j]) else 0.0
        mr7 = float(np.nanmax(r20_full_mm[max(0, g_t - 75) : max(1, g_t - 7), j])) if g_t >= 75 else 0.0
        s5a_pre[(t, j)] = (s2dv, mr7)
    del s2d20_mm, r20_full_mm

    results_rows: list[dict] = []
    parity_report: dict = {}

    # ======================== 1. S1_V21 ========================
    pos_p = s1v2.ensure_pos180_cache(
        s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR,
        SIM / "backtests_astock/astock_beta_v2/s1_policy_card_v21/_cache_v21_extra",
    )
    env1 = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    t0_1 = int(np.searchsorted(env1.dates_ev, dates_w[0], side="left"))
    s1_c2j = {str(c): j for j, c in enumerate(env1.codes)}
    s1_ub_by_t: dict[int, list[str]] = {}
    for r in ub_df[ub_df["s1"]].itertuples(index=False):
        s1_ub_by_t.setdefault(d2t[str(r.date)], []).append(str(r.code))

    # Precompute EOD S1 sector ranks by t (we use t-1 causally during 11:30, t during EOD parity)
    for fr in frac_list:
        smap = _build_smap_sub("s1", fr)
        for t, c_list in s1_ub_by_t.items():
            tc = t0_1 + t
            if test_eod_parity:
                gate_open = bool(env1.macro["sched_valve"][tc] != 0 and env1.macro["w1_exempt"][tc] > 0)
                t_sec = tc
            else:
                # Strictly causal S1 valve: sched_valve if t-5/t-10 or f616/w1_scale, use sched_valve[tc] (and tag offset0)
                gate_open = bool(env1.macro["sched_valve"][tc] != 0 and env1.macro["w1_exempt"][tc] > 0)
                t_sec = max(0, tc - 1)
            if not gate_open:
                continue

            s1_sh_all = np.asarray(env1.mm["sw1_amt_sh"][t_sec], dtype=np.float64)
            s1_r5_all = np.asarray(env1.mm["sw1_r5"][t_sec], dtype=np.float64)
            top_s1 = set(np.argsort(np.where(s1_sh_all >= 0.05, s1_r5_all, -1e9))[::-1][:3].tolist())
            s2_sh_all = np.asarray(env1.mm["sw2_amt_sh"][t_sec], dtype=np.float64)
            s2_nl_all = np.asarray(env1.mm["sw2_n_liq"][t_sec], dtype=np.int32)
            s2_r5_all = np.asarray(env1.mm["sw2_r5"][t_sec], dtype=np.float64)
            top_s2 = set(np.argsort(np.where((s2_sh_all >= 0.015) & (s2_nl_all >= 8), s2_r5_all, -1e9))[::-1][:5].tolist())

            s1_id = np.asarray(env1.mm["sw_l1"][tc], np.int32)
            s2_id = np.asarray(env1.mm["sw_l2"][tc], np.int32)
            us_r20_row = env1.get_us_r20_row(tc, s1_id, s2_id)
            pol_row, _ = env1.get_pol_match_row(tc, s1_id, s2_id)
            day_cands = []
            for c6 in c_list:
                sv = smap.get((c6, dates_w[t]))
                j1 = s1_c2j.get(c6, -1)
                if sv is None or j1 < 0:
                    continue
                if bool(env1.mm["is_st"][tc, j1]) or int(env1.mm["days_listed"][tc, j1]) < 120 or not env1.non_bj[j1]:
                    continue
                if sv["amt20_yi"] < 2.0 or sv["cl_r"] < 1.2 or not np.isfinite(sv["r1"]) or sv["r1"] < 0.04:
                    continue
                t_trap = tc if test_eod_parity else max(0, tc - 1)
                if int(env1.mm["zt_150yi_trap_5d"][t_trap, j1]) != 0 or env1.is_gov_blocked(tc, j1, 20):
                    continue

                us_scis = float(us_r20_row[j1]) - sv["r20"] if (np.isfinite(us_r20_row[j1]) and np.isfinite(sv["r20"])) else np.nan
                r1_us = (22 if us_scis >= 0.30 else (16 if us_scis >= 0.20 else (9 if us_scis >= 0.10 else (-14 if us_scis >= 0.0 else -30)))) if np.isfinite(us_scis) else 0
                fh = float(env1.mm["fund_cnt"][tc, j1])
                pm_m4 = float(env1.mm["pm_max4q"][tc, j1])
                dd120 = sv["dd120_s1"]
                r2_lc = (16 if dd120 <= -0.45 else (11 if dd120 <= -0.30 else 0)) if (fh <= 50 and pm_m4 <= 4 and np.isfinite(dd120)) else ((5 if (fh <= 80 and np.isfinite(dd120) and dd120 <= -0.30) else (-6 if fh > 120 else 0)))
                p180 = sv["pos180"]
                low_mid = np.isfinite(p180) and p180 < 0.65
                inst_l3 = float(env1.mm["sw2_inst_lead3_t1"][tc, s2_id[j1]])
                gold20 = float(env1.mm["sw2_gold_20d_t1"][tc, s2_id[j1]])
                br_z60 = float(env1.mm["sw2_br_z60_t1"][tc, s2_id[j1]])
                r3_in = 0
                if np.isfinite(inst_l3):
                    if inst_l3 >= 0.50 or (np.isfinite(gold20) and gold20 >= 1):
                        r3_in = 14 if low_mid else 7
                    elif inst_l3 > 0.0:
                        r3_in = 6
                    elif inst_l3 < -0.30:
                        r3_in = -8
                elif np.isfinite(br_z60) and br_z60 >= 0.5:
                    r3_in = 4
                pol_sc = float(pol_row[j1])
                r4_pol = 12 if pol_sc >= 4.0 else (8 if pol_sc >= 2.0 else (4 if pol_sc > 0.0 else 0))
                dd60 = sv["dd60_s1"]
                r5_pos = ((12 if p180 < 0.25 else (6 if p180 < 0.55 else 0)) if np.isfinite(p180) else 0) + ((10 if dd60 <= -0.35 else (5 if dd60 <= -0.25 else (-6 if dd60 > -0.15 else 0))) if np.isfinite(dd60) else 0)
                r6_ig = (10 + ((8 if sv["r1"] >= 0.14 else (4 if sv["r1"] >= 0.08 else 0)) if low_mid else 0)) if env1.is_20cm[j1] else 0
                bc3 = float(env1.mm["beta_c300_120"][tc, j1])
                bdn = float(env1.mm["beta_dn_star50_120"][tc, j1])
                r7_bt = 9 if ((np.isfinite(bc3) and bc3 >= 1.8) or (np.isfinite(bdn) and bdn >= 1.5)) else (5 if ((np.isfinite(bc3) and bc3 >= 1.3) or (np.isfinite(bdn) and bdn >= 1.2)) else (-8 if (np.isfinite(bc3) and bc3 < 0.9) else 0))
                mr40 = float(env1.mm["mr40"][tc, j1])
                r8_sc = 0
                if np.isfinite(mr40):
                    r8_sc += 8 if mr40 >= 0.80 else (4 if mr40 >= 0.50 else 0)
                    if mr40 >= 0.60 and sv["amt20_yi"] >= 8.0:
                        r8_sc += 6
                if fh <= 50 and np.isfinite(dd120) and dd120 <= -0.30 and np.isfinite(inst_l3) and inst_l3 > 0:
                    r8_sc += 6
                r9_cap = 0
                if s1_sh_all[s1_id[j1]] >= 0.05 and s2_sh_all[s2_id[j1]] >= 0.015 and s2_nl_all[s2_id[j1]] >= 8:
                    r9_cap += 5
                    if int(s1_id[j1]) in top_s1 or int(s2_id[j1]) in top_s2:
                        r9_cap += 5
                r10_pen = 0
                if np.isfinite(p180):
                    r10_pen += -16 if p180 > 0.90 else (-8 if p180 > 0.80 else 0)
                hi_pos = (np.isfinite(p180) and p180 >= 0.65) or (np.isfinite(dd60) and dd60 > -0.20)
                if hi_pos and np.isfinite(sv["amt_spk"]) and sv["amt_spk"] >= 3.5:
                    r10_pen -= 14
                xq_sg = float(env1.mm["xq_surge_5v60"][tc, j1])
                if np.isfinite(xq_sg) and xq_sg >= 2.5:
                    r10_pen -= 18
                ret_pct = float(env1.mm["sw2_ret_pct_t1"][tc, s2_id[j1]])
                if np.isfinite(ret_pct) and ret_pct >= 0.85:
                    r10_pen -= 10
                fmv = float(env1.mm["float_mv_yi"][tc, j1])
                if np.isfinite(fmv) and fmv < 25.0:
                    r10_pen -= 12
                tot = 50 + r1_us + r2_lc + r3_in + r4_pol + r5_pos + r6_ig + r7_bt + r8_sc + r9_cap + r10_pen
                champ = int(r1_us + r2_lc + r3_in)
                us_v = us_scis if np.isfinite(us_scis) else -9.0
                il3_v = inst_l3 if np.isfinite(inst_l3) else -9.0
                tie = (tot, champ, round(us_v + 0.1 * il3_v, 6), round(sv["amt20_yi"], 4), -j1)
                if tot >= 133:
                    day_cands.append((tie, sv, tot))
            day_cands.sort(key=lambda x: x[0], reverse=True)
            for rk, (_, sv, sc) in enumerate(day_cands[:5], 1):
                s2dv, mr7 = s5a_pre[(sv["t"], sv["j"])]
                s5a_hit = bool(
                    np.isfinite(sv["dd60"]) and (-0.16 <= sv["dd60"] <= -0.03)
                    and np.isfinite(sv["ma20"]) and np.isfinite(sv["ma60"]) and (sv["ma20"] > sv["ma60"])
                    and np.isfinite(sv["m20s"]) and (sv["m20s"] > 0) and (sv["ac"] >= sv["ma20"])
                    and np.isfinite(sv["prev_ah"]) and (sv["ac"] > sv["prev_ah"]) and (sv["ac"] > sv["ao"])
                    and np.isfinite(sv["r1"]) and (sv["r1"] >= 0.03) and np.isfinite(sv["reig"]) and (sv["reig"] >= 1.40)
                    and s2dv >= 0.65 and mr7 >= 0.20
                )
                results_rows.append({
                    "fam": "S1", "am_frac": fr, "t": sv["t"], "date": sv["date"], "code": sv["code"],
                    "score": int(sc), "thr": 133, "rank": rk, "r20": sv["r20"], "adj_o_1300": sv["adj_o_1300"],
                    "buyable_1300": sv["buyable_1300"], "gap_1300_pct": sv["gap_1300_pct"], "s5a_strict": s5a_hit,
                    "r1_snap": sv["r1"], "amtr20_snap": sv["amtr20"],
                })
        del smap
        gc.collect()
    env1.close()
    del env1
    gc.collect()

    # ======================== 2. S2_ROT1 ========================
    env2 = p5.load_s2_part5_env(p6.CACHE_NF_FULL, p5.S2_EXTRA_FULL, cutoff_date=dates_w[-1])
    pool_a2 = np.load(p6.CACHE_NF_FULL / "has_trade.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]] & np.load(p6.CACHE_NF_FULL / "tradable_T.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]] & (~np.load(p6.CACHE_NF_FULL / "is_st.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]) & (np.load(p6.CACHE_NF_FULL / "days_listed.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]] >= 60) & (np.load(p6.CACHE_NF_FULL / "close_raw.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]] >= 1.2) & (np.load(p6.CACHE_NF_FULL / "amt20_yi.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]] >= 2.0) & non_bj[None, :]
    r20_nf2 = np.load(p6.CACHE_NF_FULL / "r20.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]
    ac_nf2 = np.asarray(env2["ac"])
    m60_nf2 = np.load(p6.CACHE_NF_FULL / "ma60.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]
    dd120_nf2 = np.asarray(env2["dd120"])
    hit_w_mat = (np.isfinite(r20_nf2) & (r20_nf2 >= 0.25) & (ac_nf2 > m60_nf2)).astype(np.float32)
    w_cnt_mat = hit_w_mat.copy()
    for kl in range(20, 121, 20):
        w_cnt_mat[kl:] += hit_w_mat[:-kl]
    wave_raw_eod = (w_cnt_mat + np.clip(np.nan_to_num(r20_nf2, nan=-1.0) / 0.25, -0.5, 0.95) * 0.4).astype(np.float32)
    e20_raw_eod = (is20_nf[None, :].astype(np.float32) * (-dd120_nf2)).astype(np.float32)

    fh_sq2 = np.load(p6.CACHE_NF_FULL / "f_fh_sweet_qoq.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]
    pm_nf2 = np.load(p6.CACHE_NF_FULL / "f_pm_newface_anti_old.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]
    fh_c2 = np.load(p6.CACHE_NF_FULL / "fh_cnt.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]
    pm_p42 = np.load(p6.CACHE_NF_FULL / "pm_prev4q_max.npy", mmap_mode="r")[env2["i0"]:env2["i_end"]]
    sw2_2 = np.asarray(env2["sw2"])
    sw2_el2 = np.asarray(env2["sw2_el"])
    sw2_r1_eod2 = np.asarray(env2["sw2_r1"])

    # Pre-sort t-1 pool_a wave & e20 distributions cleanly
    sorted_wave_prev: dict[int, np.ndarray] = {}
    sorted_e20_prev: dict[int, np.ndarray] = {}
    for t in range(T_w - 1):
        t_ref = t if test_eod_parity else max(0, t - 1)
        m_p = pool_a2[t_ref]
        wv = wave_raw_eod[t_ref, m_p]
        ev = e20_raw_eod[t_ref, m_p]
        sorted_wave_prev[t] = np.sort(wv[np.isfinite(wv)])
        sorted_e20_prev[t] = np.sort(ev[np.isfinite(ev)])

    s2_ub_by_t: dict[int, list[str]] = {}
    for r in ub_df[ub_df["s2"]].itertuples(index=False):
        s2_ub_by_t.setdefault(d2t[str(r.date)], []).append(str(r.code))

    g1c_1130_arr = mac_df["g1c_1130"].to_numpy(bool)
    reb_1130_arr = mac_df["reb_1130"].to_numpy(bool)
    for fr in frac_list:
        smap = _build_smap_sub("s2", fr)
        for t, c_list in s2_ub_by_t.items():
            if test_eod_parity:
                if not (bool(env2["g1c"][t]) and bool(env2["rebound_ok"][t])):
                    continue
            else:
                if not (bool(g1c_1130_arr[t]) and bool(reb_1130_arr[t])):
                    continue

            # Causal sw2_r1 estimate at 11:30 from available snapshot bars on day t
            if test_eod_parity:
                sw2_r1_map = None
            else:
                sw2_r1_acc: dict[int, list[float]] = {}
                for c6 in c_list:
                    sv = smap.get((c6, dates_w[t]))
                    if sv is not None and np.isfinite(sv["r1"]):
                        k2 = int(sw2_2[t, sv["j"]])
                        sw2_r1_acc.setdefault(k2, []).append(sv["r1"])
                mkt_dr = float(mac_df.loc[t, "c3_1130"] / max(float(mac_df.loc[t, "c3_lag1"]) if pd.notna(mac_df.loc[t, "c3_lag1"]) else float(mac_df.loc[t, "c3_o"]), 1e-6) - 1.0)
                sw2_r1_map = {k2: float(np.mean(vs_l)) if len(vs_l) >= 2 else mkt_dr for k2, vs_l in sw2_r1_acc.items()}

            sw_arr = sorted_wave_prev[t]
            se_arr = sorted_e20_prev[t]
            day_cands = []
            for c6 in c_list:
                sv = smap.get((c6, dates_w[t]))
                if sv is None:
                    continue
                j = sv["j"]
                if not (bool(ht_mm[t, j]) and bool(tr_mm[t, j]) and (not bool(st_mm[t, j])) and (not bool(gv_mm[t, j])) and bool(non_bj[j]) and int(dl_mm[t, j]) >= 60):
                    continue
                if sv["cl_r"] < 1.2 or sv["amt20_yi"] < 2.0:
                    continue
                w_hit_t = 1.0 if (np.isfinite(sv["r20"]) and sv["r20"] >= 0.25 and sv["ac"] > sv["ma60"]) else 0.0
                r20_f32 = float(np.float32(sv["r20"])) if np.isfinite(sv["r20"]) else -1.0
                w_raw = np.float32(float(np.float32(sv["w_cnt_prev"] + w_hit_t)) + float(np.clip(r20_f32 / 0.25, -0.5, 0.95)) * 0.4)
                rkw = 0.5 * (float(np.searchsorted(sw_arr, w_raw, side="left")) + float(np.searchsorted(sw_arr, w_raw, side="right"))) / max(len(sw_arr), 1)
                e20_raw = np.float32(-np.float32(sv["dd120"])) if (is20_nf[j] and np.isfinite(sv["dd120"])) else np.float32(0.0)
                rk20 = 0.5 * (float(np.searchsorted(se_arr, e20_raw, side="left")) + float(np.searchsorted(se_arr, e20_raw, side="right"))) / max(len(se_arr), 1)
                w_pts = 10 if rkw >= 0.90 else (5 if (rkw >= 0.75 or rk20 >= 0.90) else 0)

                b18 = sv["brk180"]
                a20v60 = sv["amt20v60"]
                r2_pt = (6 if (np.isfinite(b18) and b18 >= 0.92) else (3 if (np.isfinite(b18) and b18 >= 0.86) else 0)) + (4 if (np.isfinite(a20v60) and a20v60 >= 1.55) else 0)
                k2 = int(sw2_2[t, j])
                sw2_r1_v = float(sw2_r1_eod2[t, j]) if test_eod_parity else sw2_r1_map.get(k2, 0.0)
                outp = sv["r1"] - sw2_r1_v if np.isfinite(sv["r1"]) else -9.0
                ar20 = sv["amtr20"]
                r3_pt = 10 if (is20_nf[j] and np.isfinite(sv["r1"]) and sv["r1"] >= 0.06 and ar20 >= 1.3) else (
                    6 if (np.isfinite(sv["r1"]) and sv["r1"] >= 0.04 and outp >= 0.015 and ar20 >= 1.2) else (
                        3 if (np.isfinite(sv["r1"]) and sv["r1"] >= 0.02 and outp >= 0.01 and ar20 >= 1.1) else 0
                    )
                )
                fhsq = float(fh_sq2[t, j])
                pmnf = float(pm_nf2[t, j])
                r5_pt = (10 if fhsq >= 0.95 else (6 if fhsq >= 0.78 else (2 if fhsq >= 0.50 else 0))) + (4 if pmnf >= 1.0 else 0)
                fh_c = float(fh_c2[t, j])
                pm_p = float(pm_p42[t, j])
                crd = -10 if (pm_p >= 3 or fh_c >= 220) else (-5 if (pm_p >= 2 or fh_c >= 120) else 0)
                p180 = sv["pos180"]
                clx = -12 if (np.isfinite(p180) and p180 >= 0.70 and ar20 >= 2.2 and sv["upsh1"] >= 0.35 and np.isfinite(sv["r1"]) and sv["r1"] < 0) else 0
                sc = 60 + w_pts + r2_pt + r3_pt + r5_pt + crd + clx
                el_v = float(sw2_el2[t, j]) if np.isfinite(sw2_el2[t, j]) else 0.5
                tie = float(rkw + 0.2 * el_v)
                if sc >= 91:
                    day_cands.append((sc, tie, sv))
            day_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            for rk, (sc, _, sv) in enumerate(day_cands[:12], 1):
                s2dv, mr7 = s5a_pre[(sv["t"], sv["j"])]
                s5a_hit = bool(
                    np.isfinite(sv["dd60"]) and (-0.16 <= sv["dd60"] <= -0.03)
                    and np.isfinite(sv["ma20"]) and np.isfinite(sv["ma60"]) and (sv["ma20"] > sv["ma60"])
                    and np.isfinite(sv["m20s"]) and (sv["m20s"] > 0) and (sv["ac"] >= sv["ma20"])
                    and np.isfinite(sv["prev_ah"]) and (sv["ac"] > sv["prev_ah"]) and (sv["ac"] > sv["ao"])
                    and np.isfinite(sv["r1"]) and (sv["r1"] >= 0.03) and np.isfinite(sv["reig"]) and (sv["reig"] >= 1.40)
                    and s2dv >= 0.65 and mr7 >= 0.20
                )
                results_rows.append({
                    "fam": "S2", "am_frac": fr, "t": sv["t"], "date": sv["date"], "code": sv["code"],
                    "score": int(sc), "thr": 91, "rank": rk, "r20": sv["r20"], "adj_o_1300": sv["adj_o_1300"],
                    "buyable_1300": sv["buyable_1300"], "gap_1300_pct": sv["gap_1300_pct"], "s5a_strict": s5a_hit,
                    "r1_snap": sv["r1"], "amtr20_snap": sv["amtr20"],
                })
        del smap
        gc.collect()
    c21.close_s2_v21_env(env2)
    del env2, pool_a2, hit_w_mat, w_cnt_mat, wave_raw_eod, e20_raw_eod
    del sorted_wave_prev, sorted_e20_prev, ac_nf2, dd120_nf2, fh_sq2, pm_nf2, fh_c2, pm_p42, sw2_2, sw2_el2, sw2_r1_eod2
    gc.collect()

    # ======================== 3. S3_C ========================
    env3, aux3 = p4.load_env_and_arrays(
        p6.CACHE_NF_FULL,
        SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card/_cache_s3_v2",
        dates_w[-1],
    )
    i60_mm3 = np.load(nf / "f_intra_sw2_r60.npy", mmap_mode="r")[i0:i1]
    rlv_mm3 = np.load(nf / "retail_lag_pct.npy", mmap_mode="r")[i0:i1]
    sw2_mm3 = np.asarray(env3.nf["sw2"])
    # Precompute SW2 r20 sorted baseline per (t_ref, k2)
    elig_s3_mat = np.asarray(env3.nf["has_trade"], bool) & np.asarray(env3.nf["tradable_T"], bool) & (~np.asarray(env3.nf["is_st"], bool)) & (~np.asarray(env3.nf["gov_block"], bool)) & (np.asarray(env3.nf["days_listed"]) >= 60) & (np.asarray(env3.nf["close_raw"]) >= 1.2) & (np.asarray(env3.nf["amt20_yi"]) >= 2.0) & non_bj[None, :]
    sw2_r20_sorted: dict[tuple[int, int], np.ndarray] = {}
    s3_ub_by_t: dict[int, list[str]] = {}
    for r in ub_df[ub_df["s3"]].itertuples(index=False):
        s3_ub_by_t.setdefault(d2t[str(r.date)], []).append(str(r.code))

    g1b_1130_arr = mac_df["g1b_1130"].to_numpy(bool)
    for t in s3_ub_by_t:
        t_ref = t if test_eod_parity else max(0, t - 1)
        g2r = sw2_mm3[t_ref]
        elr = elig_s3_mat[t_ref]
        for k2 in set(int(g2r[c2j[c6]]) for c6 in s3_ub_by_t[t] if c6 in c2j):
            if k2 < 0 or k2 >= env3.K2:
                continue
            vals = r20_nf2[t_ref, elr & (g2r == k2)]
            sw2_r20_sorted[(t, k2)] = np.sort(vals[np.isfinite(vals)])

    for fr in frac_list:
        smap = _build_smap_sub("s3", fr)
        for t, c_list in s3_ub_by_t.items():
            if test_eod_parity:
                if not bool(env3.g1b[t]):
                    continue
                t_sec = t
            else:
                if not bool(g1b_1130_arr[t]):
                    continue
                t_sec = max(0, t - 1)

            vw_row = env3.v6_row("f_vwap_support_rate_s20", t_sec)
            e20_row = env3.v6_row("d_is_20cm_elastic", t_sec)
            wb_row = env3.v6_row("d_washout_bell_s20", t_sec)
            day_cands = []
            for c6 in c_list:
                sv = smap.get((c6, dates_w[t]))
                if sv is None:
                    continue
                j = sv["j"]
                if not (bool(ht_mm[t, j]) and bool(tr_mm[t, j]) and (not bool(st_mm[t, j])) and (not bool(gv_mm[t, j])) and bool(non_bj[j]) and int(dl_mm[t, j]) >= 60):
                    continue
                if sv["cl_r"] < 1.2 or sv["amt20_yi"] < 2.0:
                    continue
                p18, bk18 = sv["pos180"], sv["brk180"]
                rlv = float(rlv_mm3[t, j]) if np.isfinite(rlv_mm3[t, j]) else 0.0
                r1_pt = 0
                if np.isfinite(p18) and np.isfinite(bk18):
                    if bk18 >= 0.88 and p18 <= 0.92:
                        r1_pt = 10
                    elif 0.55 <= p18 <= 0.88:
                        r1_pt = 7
                    elif p18 < 0.45:
                        r1_pt = 4
                    if p18 > 0.92 and rlv >= 0.70:
                        r1_pt -= 10
                k2 = int(sw2_mm3[t, j])
                arr_k2 = sw2_r20_sorted.get((t, k2))
                if arr_k2 is not None and len(arr_k2) >= 2 and np.isfinite(sv["r20"]):
                    r20_32 = np.float32(sv["r20"])
                    i20 = 0.5 * (float(np.searchsorted(arr_k2, r20_32, side="left")) + float(np.searchsorted(arr_k2, r20_32, side="right")) - 1.0) / float(len(arr_k2) - 1)
                elif arr_k2 is not None and len(arr_k2) == 1 and np.isfinite(sv["r20"]):
                    i20 = 0.5
                else:
                    i20 = np.nan
                i60 = float(i60_mm3[t_sec, j])
                r2_noamt = (8 if (np.isfinite(i20) and i20 >= 0.85) else (5 if (np.isfinite(i20) and i20 >= 0.65) else (-4 if (np.isfinite(i20) and i20 < 0.45) else 0))) + (4 if (np.isfinite(i60) and i60 >= 0.75) else 0)
                ab20 = np.isfinite(sv["ma20"]) and sv["ac"] > sv["ma20"]
                bull = ab20 and np.isfinite(sv["ma60"]) and np.isfinite(sv["m20s"]) and (sv["ma60"] < sv["ma20"]) and (sv["m20s"] > 0)
                vw_v = float(vw_row[j]) if np.isfinite(vw_row[j]) else 0.0
                r3_trim = (5 if bull else (-14 if not ab20 else 0)) + (3 if vw_v >= 0.76 else 0)
                ok2 = (0 <= k2 < env3.K2)
                il = float(env3.k2_inst3_t1[t, k2]) if ok2 else np.nan
                r4_strong = (12 if il >= 0.50 else (6 if il > 0.0 else -12)) if np.isfinite(il) else -6
                fsq = float(env3.nf["f_fh_sweet_qoq"][t, j]) if np.isfinite(env3.nf["f_fh_sweet_qoq"][t, j]) else 0.0
                fc = float(env3.nf["fh_cnt"][t, j]) if np.isfinite(env3.nf["fh_cnt"][t, j]) else 0.0
                pm = float(env3.nf["pm_prev4q_max"][t, j]) if np.isfinite(env3.nf["pm_prev4q_max"][t, j]) else 0.0
                m4 = sv["mr40_s3"] if np.isfinite(sv["mr40_s3"]) else 0.0
                dd = sv["dd120"] if np.isfinite(sv["dd120"]) else 0.0
                i20_f = i20 if np.isfinite(i20) else 0.0
                dual_m = ((m4 >= 0.50) and (i20_f >= 0.70)) or ((fc <= 60.0) and (pm <= 2.0) and (dd <= -0.25))
                r7_pt = (8 if fsq >= 0.983 else (4 if fsq >= 0.788 else 0)) + (4 if dual_m else 0)
                e20_v = float(e20_row[j]) if np.isfinite(e20_row[j]) else 0.0
                wb_v = float(wb_row[j]) if np.isfinite(wb_row[j]) else 0.0
                r8_pt = (4 if is20_nf[j] else 0) + (8 if e20_v >= 0.83 else 0) + (4 if wb_v >= 0.78 else 0)
                dist = np.isfinite(il) and il < 0.0
                tier_hi = (fc >= 200.0) and (pm >= 3.0)
                tier_lo = (fc >= 120.0) and (pm >= 2.0) and (not tier_hi)
                r9_pt = -8 if (dist and tier_hi) else (-4 if (dist and tier_lo) else 0)
                r9_u = (-10 if dist else -6) if (fc >= 200.0 and pm >= 2.0) else r9_pt
                t5_rk = int(aux3["sw2_t5_rk20"][t_sec, k2]) if ok2 else 999
                il_pos = np.isfinite(il) and (il >= 0.0)
                g5_pts = 12 if (t5_rk <= 5 and il_pos) else (6 if (t5_rk <= 12 and il_pos) else (0 if t5_rk <= 25 else -10))
                sc = 50 + r1_pt + r2_noamt + r3_trim + r4_strong + r7_pt + r8_pt + r9_u + g5_pts
                if sc >= 118:
                    day_cands.append((sc, float(bk18 if np.isfinite(bk18) else 0.0), round(sv["amt20_yi"], 2), -j, sv))
            day_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
            for rk, (sc, _, _, _, sv) in enumerate(day_cands[:5], 1):
                s2dv, mr7 = s5a_pre[(sv["t"], sv["j"])]
                s5a_hit = bool(
                    np.isfinite(sv["dd60"]) and (-0.16 <= sv["dd60"] <= -0.03)
                    and np.isfinite(sv["ma20"]) and np.isfinite(sv["ma60"]) and (sv["ma20"] > sv["ma60"])
                    and np.isfinite(sv["m20s"]) and (sv["m20s"] > 0) and (sv["ac"] >= sv["ma20"])
                    and np.isfinite(sv["prev_ah"]) and (sv["ac"] > sv["prev_ah"]) and (sv["ac"] > sv["ao"])
                    and np.isfinite(sv["r1"]) and (sv["r1"] >= 0.03) and np.isfinite(sv["reig"]) and (sv["reig"] >= 1.40)
                    and s2dv >= 0.65 and mr7 >= 0.20
                )
                results_rows.append({
                    "fam": "S3", "am_frac": fr, "t": sv["t"], "date": sv["date"], "code": sv["code"],
                    "score": int(sc), "thr": 118, "rank": rk, "r20": sv["r20"], "adj_o_1300": sv["adj_o_1300"],
                    "buyable_1300": sv["buyable_1300"], "gap_1300_pct": sv["gap_1300_pct"], "s5a_strict": s5a_hit,
                    "r1_snap": sv["r1"], "amtr20_snap": sv["amtr20"],
                })
        del smap
        gc.collect()
    g1b_eod_arr = env3.g1b.copy()
    env3.close()
    del env3, aux3, sw2_r20_sorted, elig_s3_mat, i60_mm3, rlv_mm3, sw2_mm3, r20_nf2
    gc.collect()

    # ======================== 4. S4_BEAR_V2 ========================
    with open(r0.SW_VOCAB_P, encoding="utf-8") as f:
        sw_v = json.load(f)
    sw1_names, sw2_names = list(sw_v["sw1"]), list(sw_v["sw2"])
    K2, unk2 = len(sw2_names), int(sw_v["unk2"])
    s2i = {nm: idx for idx, nm in enumerate(sw2_names)}
    sw2_us_cid = np.array([r0.map_sw_to_us_chain("", nm2) for nm2 in sw2_names], dtype=np.int8)
    sw1_us_cid = np.array([r0.map_sw_to_us_chain(nm1, "") for nm1 in sw1_names], dtype=np.int8)
    us_info, _ = r0.load_us_and_comm_aligned(np.array(dates_w, dtype="<U10"), dates_w[-1])
    ih = pd.read_parquet(r0.IR_HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"])
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= dates_w[0]) & (ih["d"] <= dates_w[-1])]
    k2_inst3 = np.full((T_w, K2), np.nan, dtype=np.float32)
    for row in ih.itertuples(index=False):
        ti, ki = d2t.get(str(row.d), -1), s2i.get(str(row.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(row.inst_lead_minus_retail_lag_3layer_t1):
            k2_inst3[ti, ki] = float(row.inst_lead_minus_retail_lag_3layer_t1)
    del ih

    sw1_4 = np.load(nf / "sw1.npy", mmap_mode="r")[i0:i1]
    sw2_4 = np.load(nf / "sw2.npy", mmap_mode="r")[i0:i1]
    fh_4 = np.load(nf / "fh_cnt.npy", mmap_mode="r")[i0:i1]
    pm_4 = np.load(nf / "pm_prev4q_max.npy", mmap_mode="r")[i0:i1]
    fh_sq4 = np.load(nf / "f_fh_sweet_qoq.npy", mmap_mode="r")[i0:i1]
    pm_nf4 = np.load(nf / "f_pm_newface_anti_old.npy", mmap_mode="r")[i0:i1]
    in2_20 = np.load(nf / "f_intra_sw2_r20.npy", mmap_mode="r")[i0:i1]
    s2sh5 = np.load(nf / "f_sw2_amt_share_5d.npy", mmap_mode="r")[i0:i1]
    xq5 = np.load(nf / "xq_surge_5v60.npy", mmap_mode="r")[i0:i1]
    ip95 = np.load(nf / "ind_rep_p95.npy", mmap_mode="r")[i0:i1]
    br_fc = np.load(SIM / "backtests_astock/astock_beta_v2/s2_rotation_card/_cache_v2_extra/br_fc_30d.npy", mmap_mode="r")
    br_acc = np.load(nf / "f_br_cov_accel.npy", mmap_mode="r")[i0:i1]

    s4_ub_by_t: dict[int, list[str]] = {}
    for r in ub_df[ub_df["s4"]].itertuples(index=False):
        s4_ub_by_t.setdefault(d2t[str(r.date)], []).append(str(r.code))
    g1c_eod_arr = mac_df["g1c_eod"].to_numpy(bool)

    for fr in frac_list:
        smap = _build_smap_sub("s4", fr)
        for t, c_list in s4_ub_by_t.items():
            if test_eod_parity:
                if bool(g1c_eod_arr[t]):
                    continue
                t_sec = t
            else:
                if bool(g1c_1130_arr[t]):
                    continue
                t_sec = max(0, t - 1)
            day_cands = []
            for c6 in c_list:
                sv = smap.get((c6, dates_w[t]))
                if sv is None:
                    continue
                j = sv["j"]
                if not (bool(ht_mm[t, j]) and bool(tr_mm[t, j]) and (not bool(st_mm[t, j])) and (not bool(gv_mm[t, j])) and bool(non_bj[j]) and int(dl_mm[t, j]) >= 120):
                    continue
                if sv["cl_r"] < 1.2 or sv["amt20_yi"] < 2.5 or sv["zt_5d"] > 2:
                    continue
                s1_t, s2_t = int(sw1_4[t, j]), int(sw2_4[t, j])
                ok2 = (0 <= s2_t < K2) and (s2_t != unk2)
                cid = int(sw2_us_cid[s2_t]) if (ok2 and sw2_us_cid[s2_t] >= 0) else (int(sw1_us_cid[s1_t]) if 0 <= s1_t < len(sw1_names) else -1)
                if cid < 0:
                    continue
                ur20 = float(us_info["r20"][t, cid])
                ur60 = float(us_info["r60"][t, cid])
                ux20 = float(us_info["ex20"][t, cid])
                if not (np.isfinite(ur20) and ur20 >= 0.04 and np.isfinite(ux20) and ux20 >= 0.01):
                    continue
                s20 = ur20 - (sv["r20"] if np.isfinite(sv["r20"]) else 0.0)
                s60 = ur60 - (sv["r60"] if np.isfinite(sv["r60"]) else 0.0)
                if not (s20 >= 0.05 and np.isfinite(sv["ma20"]) and sv["ac"] >= 0.99 * sv["ma20"] and np.isfinite(sv["r1"]) and sv["r1"] >= 0.015 and sv["ac"] > sv["ao"]):
                    continue
                i3v = float(k2_inst3[t, s2_t]) if ok2 else np.nan
                s2dv, _ = s5a_pre[(t, j)]
                in20v = float(in2_20[t_sec, j])
                fhv, pmv = float(fh_4[t, j]), float(pm_4[t, j])
                b_sc20 = 16 if s20 >= 0.22 else (10 if s20 >= 0.12 else 4)
                b_ux20 = 8 if ux20 >= 0.06 else (4 if ux20 >= 0.02 else 0)
                b_us60 = 6 if (np.isfinite(ur60) and ur60 >= 0.15 and np.isfinite(s60) and s60 >= 0.10) else 0
                b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
                b_s2d = ((8 if s2dv >= 0.70 else (4 if s2dv >= 0.55 else -6)) if np.isfinite(s2dv) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
                b_crw = (12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))) + (5 if (pm_nf4[t, j] >= 1.0 or fh_sq4[t, j] >= 0.78) else 0)
                b_ign = (10 if (is20_nf[j] and sv["r1"] >= 0.05 and sv["amtr20"] >= 1.25) else (7 if (sv["r1"] >= 0.03 and sv["amtr20"] >= 1.20) else (3 if (sv["r1"] >= 0.015 and sv["amtr20"] >= 1.10) else 0))) + (4 if (np.isfinite(sv["amt20v60"]) and sv["amt20v60"] >= 1.20) else 0)
                b_trd = 6 if (sv["ac"] >= sv["ma20"] and np.isfinite(sv["ma60"]) and sv["ma20"] >= sv["ma60"] * 0.97 and np.isfinite(sv["m20s"]) and sv["m20s"] > 0) else (2 if sv["ac"] >= sv["ma20"] else 0)
                pv = sv["pos120"] if np.isfinite(sv["pos120"]) else 0.5
                b_pos = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
                sh5v = float(s2sh5[t_sec, j]) if np.isfinite(s2sh5[t_sec, j]) else 0.0
                b_clm = (-8 if sh5v >= 0.042 else 0) + (-10 if (xq5[t_sec, j] >= 2.5 or ip95[t_sec, j]) else 0)
                b_br = 4 if (br_fc[t, j] >= 1 or (np.isfinite(br_acc[t, j]) and br_acc[t, j] >= 1.5)) else 0
                sc = 50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_crw + b_ign + b_trd + b_pos + b_clm + b_br
                if sc >= 118:
                    day_cands.append((sc, -j, sv))
            day_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            for rk, (sc, _, sv) in enumerate(day_cands[:5], 1):
                results_rows.append({
                    "fam": "S4", "am_frac": fr, "t": sv["t"], "date": sv["date"], "code": sv["code"],
                    "score": int(sc), "thr": 118, "rank": rk, "r20": sv["r20"], "adj_o_1300": sv["adj_o_1300"],
                    "buyable_1300": sv["buyable_1300"], "gap_1300_pct": sv["gap_1300_pct"], "s5a_strict": False,
                    "r1_snap": sv["r1"], "amtr20_snap": sv["amtr20"],
                })
        del smap
        gc.collect()

    res_df = pd.DataFrame(results_rows)
    if test_eod_parity:
        s1_ref = set(zip(pd.read_parquet(BD_FULL / "s1_v21_sigs.parquet")["signal_date"].astype(str), pd.read_parquet(BD_FULL / "s1_v21_sigs.parquet")["code"].astype(str)))
        s2_ref = set(zip(pd.read_parquet(BD_FULL / "s2_rot1_sigs.parquet")["signal_date"].astype(str), pd.read_parquet(BD_FULL / "s2_rot1_sigs.parquet")["code"].astype(str)))
        s3_ref = set(zip(pd.read_parquet(BD_FULL / "s3_c_sigs.parquet")["signal_date"].astype(str), pd.read_parquet(BD_FULL / "s3_c_sigs.parquet")["code"].astype(str)))
        import _v32_sim_engine as vs
        ctx_tmp = vs.load_v32_context(nf, BD_FULL, cutoff_str=None)
        s4_ref = set()
        for ts, lst in ctx_tmp["sigs"]["S4_BEAR_V2"].items():
            for c in lst:
                if int(c["score"]) >= 118:
                    s4_ref.add((str(ctx_tmp["dates"][ts]), str(ctx_tmp["env"].codes[c["m"]])))
        for fam, ref_s in [("S1", s1_ref), ("S2", s2_ref), ("S3", s3_ref), ("S4", s4_ref)]:
            sub = res_df[res_df["fam"] == fam]
            got_s = set(zip(sub["date"].astype(str), sub["code"].astype(str))) if not sub.empty else set()
            parity_report[fam] = {
                "ref": len(ref_s), "got": len(got_s), "hits": len(ref_s & got_s),
                "miss": len(ref_s - got_s), "extra": len(got_s - ref_s),
                "miss_sample": sorted(ref_s - got_s)[:5], "extra_sample": sorted(got_s - ref_s)[:5],
            }
        print("[EOD PARITY]", json.dumps(parity_report, ensure_ascii=False, indent=2), flush=True)
    return res_df, parity_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-eod-parity", action="store_true")
    args = ap.parse_args()

    if args.test_eod_parity:
        mac_df, mdiag = build_macro_1130_states(pd.DataFrame(), r0.NF_FULL)
        _, par = score_all_snapshots(pd.DataFrame(), mac_df, test_eod_parity=True)
        (OUT_DIR / "eod_snapshot_parity.json").write_text(json.dumps(par, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    bars_df = pd.read_parquet(OUT_DIR / "cache_30m_bars.parquet")
    mac_df, mdiag = build_macro_1130_states(bars_df, r0.NF_FULL)
    sigs_df, _ = score_all_snapshots(bars_df, mac_df, am_fracs=(0.55, 0.50, 0.60, 0.45, 0.65), test_eod_parity=False)
    sigs_df.to_parquet(OUT_DIR / "signals_1130.parquet", index=False)
    (OUT_DIR / "macro_1130_diag.json").write_text(json.dumps(mdiag, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step2 Done] signals_1130 rows={len(sigs_df)} | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
