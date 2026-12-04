#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_weekly_monthly_rotation.py — Prepare Wave 2 PIT caches, verify 2025-12-31 truncation drift == 0.0, and build monthly/weekly rotation matrix."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w2_data_lib as w2  # noqa: E402


def verify_physical_truncation(
    cal_dates: list[str],
    ev_full: pd.DataFrame,
    tables_full: dict[str, pd.DataFrame],
    raw12_full: pd.DataFrame,
    adapt_full: pd.DataFrame,
) -> dict[str, Any]:
    """Physically truncate all ZSXQ event, KPL, astock2, and rolling adaptive pipelines at 2025-12-31 and assert drift == 0.0."""
    ev_tr = w2.build_event_matrix(max_dt=w2.DEV_HI)
    tb_tr = w2.load_kpl_and_astock2_tables(cal_dates, max_dt=w2.DEV_HI)

    # Compare event matrix <= 2025-12-31
    ef_sub = ev_full[ev_full["dt"] <= w2.DEV_HI].sort_values(["dt", "c6"]).reset_index(drop=True)
    et_sub = ev_tr.sort_values(["dt", "c6"]).reset_index(drop=True)
    assert len(ef_sub) == len(et_sub), f"Event row mismatch: {len(ef_sub)} vs {len(et_sub)}"
    ev_cols = [c for c in ef_sub.columns if c.startswith("ev_")]
    ev_diff = float(np.max(np.abs(ef_sub[ev_cols].to_numpy(float) - et_sub[ev_cols].to_numpy(float)))) if len(ef_sub) else 0.0

    # Compare rolling adaptive on raw_1to2 <= 2025-12-31
    r12_tr = raw12_full[raw12_full["dt"] <= w2.DEV_HI].copy().reset_index(drop=True)
    # Re-attach truncated tables/events cleanly
    base_cols = [c for c in r12_tr.columns if not c.startswith(("ev_", "kpl_", "adapt_", "top3_", "eod_neg_", "sm_", "F2_", "F3_", "F4_")) or c in ("dt", "c6")]
    r12_tr = w2.attach_all_w2_features(r12_tr[base_cols], tb_tr, ev_tr)
    ad_tr = w2.compute_pit_rolling_adaptive_signals(r12_tr, cal_dates, max_dt=w2.DEV_HI)

    ad_f_sub = adapt_full.loc[raw12_full["dt"] <= w2.DEV_HI].reset_index(drop=True)
    ad_cols = list(ad_tr.columns)
    ad_diff = float(np.max(np.abs(ad_f_sub[ad_cols].to_numpy(float) - ad_tr[ad_cols].to_numpy(float))))

    max_diff = max(ev_diff, ad_diff)
    assert max_diff <= 1e-12, f"TRUNCATION DRIFT DETECTED: {max_diff}"
    return {"truncation_cutoff": w2.DEV_HI, "event_max_diff": ev_diff, "adaptive_max_diff": ad_diff, "max_abs_diff": max_diff}


def build_signal_matrix(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, str]]:
    """Build 14 standardized continuous/indicator signals for monthly & weekly rotation audit."""
    sd_burst = df["sm_days_since_burst"].fillna(99.0).to_numpy(float)
    mon5 = df["kpl_ind_money_confirm_5d"].fillna(0.0).to_numpy(float)
    sp_brk = df["kpl_spiral_break_flag"].fillna(False).to_numpy(bool)
    # Fatigue + money exemption: fresh (<=3d) +1, mid (4-15d) 0, late (>=16d) -1 unless mon5>0 & not spiral_break
    fat_score = np.where(sd_burst <= 3.0, 1.0, np.where((sd_burst >= 16.0) & ((mon5 <= 0.0) | sp_brk), -1.0, 0.0))

    # Hard good news but market acts negatively (high open & fade OR shrink/dump)
    has_hard = (df["ev_hard_cnt"].fillna(0.0).to_numpy(float) > 0.0) | (df["f2_01_hard_rmb_share"].fillna(0.0).to_numpy(float) > 0.0)
    hard_negdiv = np.where(has_hard & ((df["f6_04_buzz_shrink_vol"].fillna(0.0).to_numpy(float) > 0) | (df["f6_05_buzz_price_drop"].fillna(0.0).to_numpy(float) > 0) | (df["sm_S_negdiv_5d"].fillna(0.0).to_numpy(float) > 1.0)), -1.0, 0.0)

    return {
        "kpl_solid_ewma_7d": (df["kpl_solid_ewma_7d"].fillna(0.0).to_numpy(float), "cont"),
        "kpl_ind_money_5d": (df["kpl_ind_money_confirm_5d"].fillna(0.0).to_numpy(float), "cont"),
        "neg_kpl_flaky_5d": (-df["kpl_flaky_ratio_5d"].fillna(0.5).to_numpy(float), "cont"),
        "ev_shortage": (df["ev_shortage"].fillna(0.0).to_numpy(float), "bin"),
        "ev_tier1_solid": (df["ev_tier1_solid"].fillna(0.0).to_numpy(float), "bin"),
        "ev_price_hike": (df["ev_price_hike"].fillna(0.0).to_numpy(float), "bin"),
        "ev_preopen_semi": (df["ev_preopen_semi"].fillna(0.0).to_numpy(float), "bin"),
        "ev_preopen_ai": (df["ev_preopen_ai"].fillna(0.0).to_numpy(float), "bin"),
        "ev_earnings_beat": (df["ev_earnings_beat"].fillna(0.0).to_numpy(float), "bin"),
        "f5_03_burst_x_money_up": (df["f5_03_burst_x_money_up"].fillna(0.0).to_numpy(float), "cont"),
        "f5_23_order_x_midcap": (df["f5_23_order_x_midcap"].fillna(0.0).to_numpy(float), "cont"),
        "f5_17_burst_x_sw2_spread": (df["f5_17_burst_x_sw2_spread"].fillna(0.0).to_numpy(float), "cont"),
        "a2_hard_negdiv": (hard_negdiv, "bin_neg"),
        "a2_fatigue_exempt": (fat_score, "cont"),
    }


def _block_spread_ic(sub_x: np.ndarray, sub_ex: np.ndarray, kind: str) -> tuple[float | None, float | None, int]:
    if len(sub_x) < 10 or np.std(sub_x) < 1e-12:
        return None, None, 0
    ic = float(stats.spearmanr(sub_x, sub_ex)[0])
    if not np.isfinite(ic):
        ic = None
    if kind == "bin":
        hi = sub_x > 0.0
        lo = ~hi
    elif kind == "bin_neg":
        hi = sub_x == 0.0
        lo = sub_x < 0.0
    else:
        med = float(np.median(sub_x))
        hi = sub_x > med
        lo = sub_x <= med
        if not hi.any() or not lo.any():
            hi = sub_x >= med
            lo = sub_x < med
    if hi.sum() < 3 or lo.sum() < 3:
        return ic, None, int(hi.sum())
    sp = float((sub_ex[hi].mean() - sub_ex[lo].mean()) * 100.0)
    return ic, round(sp, 3), int(hi.sum())


def eval_rotation_matrix(df: pd.DataFrame, pool_name: str, cal_dates: list[str]) -> dict[str, Any]:
    """Compute monthly + 1w(5d)/2w(10d)/4w(20d) factor effectiveness & regime switching speed."""
    wdf = df.copy()
    wdf["ym"] = wdf["dt"].str[:7]
    wdf["ex_t1"] = wdf["ret_t1_030"] - wdf.groupby("dt")["ret_t1_030"].transform("mean")
    sigs = build_signal_matrix(wdf)
    ex_all = wdf["ex_t1"].to_numpy(float)
    dt_arr = wdf["dt"].to_numpy()
    ym_arr = wdf["ym"].to_numpy()

    # 1. Monthly matrix
    months = sorted(wdf["ym"].unique().tolist())
    monthly_rows = []
    for ym in months:
        m_ym = ym_arr == ym
        row: dict[str, Any] = {"pool": pool_name, "ym": ym, "n_obs": int(m_ym.sum())}
        sp_map = {}
        for sname, (svec, skind) in sigs.items():
            ic, sp, n_hi = _block_spread_ic(svec[m_ym], ex_all[m_ym], skind)
            row[f"{sname}_sp_pp"] = sp
            row[f"{sname}_ic"] = round(ic, 4) if ic is not None else None
            if sp is not None:
                sp_map[sname] = sp
        if sp_map:
            ranked = sorted(sp_map.items(), key=lambda x: x[1], reverse=True)
            row["top1_sig"] = f"{ranked[0][0]}({ranked[0][1]:+.2f}pp)"
            row["top2_sig"] = f"{ranked[1][0]}({ranked[1][1]:+.2f}pp)" if len(ranked) > 1 else ""
            row["bot1_sig"] = f"{ranked[-1][0]}({ranked[-1][1]:+.2f}pp)"
        monthly_rows.append(row)

    # 2. Rolling / Block Weekly rotation (5d=1w, 10d=2w, 20d=4w)
    cal_ok = sorted([d for d in cal_dates if d >= w2.DEV_LO and d <= w2.OOS_HI])
    freq_stats: dict[str, Any] = {}
    blocks_2w_rows = []
    for w_lbl, step in [("1w_5d", 5), ("2w_10d", 10), ("4w_20d", 20)]:
        blks = [cal_ok[i : i + step] for i in range(0, len(cal_ok), step) if len(cal_ok[i : i + step]) >= max(3, step // 2)]
        sig_series: dict[str, list[float]] = {s: [] for s in sigs}
        ic_series: dict[str, list[float]] = {s: [] for s in sigs}
        for bi, b_dts in enumerate(blks):
            mb = np.isin(dt_arr, b_dts)
            b_sp: dict[str, float] = {}
            for sname, (svec, skind) in sigs.items():
                ic, sp, _ = _block_spread_ic(svec[mb], ex_all[mb], skind)
                if sp is not None:
                    sig_series[sname].append(sp)
                    b_sp[sname] = sp
                if ic is not None:
                    ic_series[sname].append(ic)
            if w_lbl == "2w_10d" and b_sp:
                rk = sorted(b_sp.items(), key=lambda x: x[1], reverse=True)
                blocks_2w_rows.append({
                    "pool": pool_name, "block_id": bi + 1, "start_dt": b_dts[0], "end_dt": b_dts[-1],
                    "n_obs": int(mb.sum()),
                    "top1": f"{rk[0][0]}({rk[0][1]:+.2f}pp)",
                    "top2": f"{rk[1][0]}({rk[1][1]:+.2f}pp)" if len(rk) > 1 else "",
                    "worst": f"{rk[-1][0]}({rk[-1][1]:+.2f}pp)",
                })

        s_summary = {}
        for sname in sigs:
            arr_sp = np.array(sig_series[sname], dtype=float)
            arr_ic = np.array(ic_series[sname], dtype=float)
            if len(arr_sp) >= 4:
                pos_rate = float((arr_sp > 0).mean() * 100.0)
                flips = float((arr_sp[1:] * arr_sp[:-1] < 0).mean() * 100.0)
                ac1 = float(np.corrcoef(arr_sp[:-1], arr_sp[1:])[0, 1]) if np.std(arr_sp[:-1]) > 1e-9 and np.std(arr_sp[1:]) > 1e-9 else 0.0
                s_summary[sname] = {
                    "n_blocks": int(len(arr_sp)),
                    "mean_sp_pp": round(float(arr_sp.mean()), 2),
                    "med_sp_pp": round(float(np.median(arr_sp)), 2),
                    "pos_block_pct": round(pos_rate, 1),
                    "sign_flip_pct": round(flips, 1),
                    "lag1_autocorr": round(ac1, 3),
                    "mean_ic": round(float(arr_ic.mean()), 4) if len(arr_ic) else None,
                }
        freq_stats[w_lbl] = s_summary

    # Macro Top3_SOV_Sub_5d monthly effect on pool daily mean
    day_df = wdf.groupby("dt", as_index=False).agg(day_ret=("ret_t1_030", "mean"), top3_sov=("top3_sov_sub_5d", "first"))
    day_df["ym"] = day_df["dt"].str[:7]
    m_dev = day_df["dt"] <= w2.DEV_HI
    m_oos = day_df["dt"] >= w2.OOS_LO
    mac_corr_dev = float(stats.spearmanr(day_df.loc[m_dev, "top3_sov"].fillna(0), day_df.loc[m_dev, "day_ret"])[0])
    mac_corr_oos = float(stats.spearmanr(day_df.loc[m_oos, "top3_sov"].fillna(0), day_df.loc[m_oos, "day_ret"])[0])

    return {
        "monthly_rows": monthly_rows,
        "blocks_2w": blocks_2w_rows,
        "freq_stability": freq_stats,
        "macro_top3_sov_corr": {"dev_rho": round(mac_corr_dev, 4), "oos_rho": round(mac_corr_oos, 4)},
    }


def main() -> None:
    t0 = time.time()
    print("[Step1] Loading Wave 1 & S4 upstream caches...", flush=True)
    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    with open(w2.W1_ATLAS_PKL, "rb") as f:
        atlas_pk = pickle.load(f)

    cal_dates = atlas_pk["cal_dates"]
    c300_ret = atlas_pk["c300_ret"]
    tables = w2.load_kpl_and_astock2_tables(cal_dates, max_dt=w2.OOS_HI)
    ev_df = w2.build_event_matrix(max_dt=w2.OOS_HI)

    print("[Step1] Building 20cm unified universe (simple2 + S4 intraday sell-tree)...", flush=True)
    cand_20cm = w2.build_20cm_unified_pool(tables, ev_df, ra_full, max_dt=w2.OOS_HI)
    # Attach 130 ZSXQ factors onto cand_20cm from Wave 1 panel_130f
    p130_pq = w2.SIM / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204/_cache/panel_130f_2025_2026.parquet"
    from _zsxq_factor_lib import FACTOR_NAMES  # noqa: E402
    f130_20 = pd.read_parquet(
        p130_pq, columns=["dt", "c6"] + FACTOR_NAMES,
        filters=[("c6", "in", cand_20cm["c6"].unique().tolist())],
    ).drop_duplicates(["dt", "c6"])
    cand_20cm = cand_20cm.merge(f130_20, on=["dt", "c6"], how="left")
    for fc in FACTOR_NAMES:
        cand_20cm[fc] = cand_20cm[fc].fillna(0.0).astype(np.float32)
    raw_1to2 = w2.attach_all_w2_features(atlas_pk["datasets"]["raw_1to2"]["df"], tables, ev_df)
    raw_2to3 = w2.attach_all_w2_features(atlas_pk["datasets"]["raw_2to3"]["df"], tables, ev_df)

    # Compute strictly PIT rolling adaptive signals separately on clean pools
    print("[Step1] Computing strictly PIT rolling 1w/2w/4w adaptive weights (signal_dt <= T-2)...", flush=True)
    ad_12 = w2.compute_pit_rolling_adaptive_signals(raw_1to2, cal_dates, max_dt=w2.OOS_HI)
    ad_20 = w2.compute_pit_rolling_adaptive_signals(cand_20cm, cal_dates, max_dt=w2.OOS_HI)
    for col in ad_12.columns:
        raw_1to2[col] = ad_12[col].to_numpy(np.float32)
        cand_20cm[col] = ad_20[col].to_numpy(np.float32)

    print("[Step1] Running physical 2025-12-31 truncation drift audit...", flush=True)
    trunc_res = verify_physical_truncation(cal_dates, ev_df, tables, raw_1to2, ad_12)
    print(f"  [TRUNC PASS] max_abs_diff={trunc_res['max_abs_diff']:.2e}", flush=True)

    print("[Step1] Building Monthly & Weekly (1w/2w/4w) Factor Rotation Matrix...", flush=True)
    rot_12 = eval_rotation_matrix(raw_1to2, "raw_1to2", cal_dates)
    rot_20 = eval_rotation_matrix(cand_20cm[cand_20cm["pwl_elig_a"]].copy(), "raw_20cm_a", cal_dates)

    # Save monthly CSV & JSON
    df_m = pd.DataFrame(rot_12["monthly_rows"] + rot_20["monthly_rows"])
    df_m.to_csv(OUT_DIR / "monthly_factor_rotation.csv", index=False)
    rot_out = {"truncation_audit": trunc_res, "raw_1to2": rot_12, "raw_20cm_a": rot_20}
    (w2.CACHE_DIR / "step1_rotation.json").write_text(json.dumps(w2.sanitize_json(rot_out), ensure_ascii=False, indent=2), encoding="utf-8")

    # Cache prepared Wave 2 dataframes for Step 2 & Step 3
    prep = {
        "cal_dates": cal_dates, "c300_ret": c300_ret,
        "cand_20cm": cand_20cm, "raw_1to2": raw_1to2, "raw_2to3": raw_2to3,
        "tables": tables, "ev_df": ev_df, "trunc_res": trunc_res,
    }
    with open(w2.CACHE_DIR / "w2_prepared_data.pkl", "wb") as f:
        pickle.dump(prep, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n=== [2w_10d & 4w_20d Factor Rotation Speed Summary on raw_1to2] ===")
    for k, v in rot_12["freq_stability"]["2w_10d"].items():
        print(f"  {k:25s}: mean={v['mean_sp_pp']:+.2f}pp | pos_blk={v['pos_block_pct']:5.1f}% | flip={v['sign_flip_pct']:5.1f}% | ac1={v['lag1_autocorr']:+.3f}")
    print("\n=== [2w_10d & 4w_20d Factor Rotation Speed Summary on raw_20cm_a] ===")
    for k, v in rot_20["freq_stability"]["2w_10d"].items():
        print(f"  {k:25s}: mean={v['mean_sp_pp']:+.2f}pp | pos_blk={v['pos_block_pct']:5.1f}% | flip={v['sign_flip_pct']:5.1f}% | ac1={v['lag1_autocorr']:+.3f}")
    print(f"[Step1] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
