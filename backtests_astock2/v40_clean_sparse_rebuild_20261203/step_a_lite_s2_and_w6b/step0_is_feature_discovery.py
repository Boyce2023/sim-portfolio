#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_is_feature_discovery.py — Strict IS-only (2021..2023) Purged 5-Fold CV & 3/3 Cross-Year
Sign Consistency discovery for Lite_S2_Rotation & Lite_W6B_FirstBoard.

Zero yfinance (D12). Zero fwd_* leakage. Zero VAL/VAULT touch during discovery.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from scipy import stats
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
V32_DIR = SIM_DIR / "backtests_astock2/v32_s2_sector_first_leader_20261202"
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(COEV_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _zflib_inst_chip import load_inst_chip_matrices  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_causal_fwd_10d(hub: dict[str, Any], dates_s: np.ndarray, tickers_s: np.ndarray, hold_days: int = 10) -> tuple[np.ndarray, np.ndarray]:
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac, ht = hub["ao"], hub["ac_ff"], hub["ht"]
    bv3, sv3 = hub["buyable_v3"], hub["sellable_open_v3"]
    c_buy, c_sell = 0.00125, 0.00175
    n = len(dates_s)
    buy_ok = np.zeros(n, dtype=bool)
    ret_net = np.full(n, np.nan, dtype=np.float32)
    for idx in range(n):
        sig_t = d2i.get(str(dates_s[idx]), -1)
        m = t2m.get(str(tickers_s[idx]), -1)
        if sig_t < 0 or m < 0 or sig_t + 1 >= T:
            continue
        ent_t = sig_t + 1
        if not (ht[ent_t, m] and bv3[ent_t, m] and np.isfinite(ao[ent_t, m]) and ao[ent_t, m] > 0):
            continue
        buy_ok[idx] = True
        p_in = float(ao[ent_t, m])
        tgt_ex = min(ent_t + hold_days, T - 1)
        ex_t = tgt_ex
        while ex_t < T - 1 and not (ht[ex_t, m] and sv3[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0):
            ex_t += 1
        if ht[ex_t, m] and sv3[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0:
            p_ex = float(ao[ex_t, m])
        else:
            p_ex = float(ac[T - 1, m])
            if not (np.isfinite(p_ex) and p_ex > 0):
                p_ex = p_in
        ret_net[idx] = float((p_ex / p_in) / (1.0 + c_buy) * (1.0 - c_sell) - 1.0)
    return buy_ok, ret_net


def build_s2_enriched_cache() -> Path:
    out_pq = CACHE_DIR / "s2_full_enriched.parquet"
    if out_pq.exists():
        print(f"[S2 cache] Using existing {out_pq.name}", flush=True)
        return out_pq

    t0 = time.time()
    s2 = pd.read_parquet(V32_DIR / "_cand_full_compact.parquet")
    s2["date"] = s2["date"].astype(str).str[:10]
    s2["code6"] = s2["ticker"].astype(str).str[:6].str.zfill(6)
    s2 = s2.sort_values(["date", "ticker"]).reset_index(drop=True)

    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    b_ok, r10 = compute_causal_fwd_10d(hub, s2["date"].to_numpy(), s2["ticker"].to_numpy(), 10)
    s2["buyable_v3"] = b_ok
    s2["ret_10d_net"] = r10
    s2["buyable_all"] = s2["buyable_next"].astype(bool) & s2["buyable_v3"].astype(bool)
    del hub; gc.collect()

    # Attach PIT stock_flow_chip_pit columns
    dates_s2 = sorted(s2["date"].unique())
    sfc_cols = [
        "date", "code6", "ret", "open_ret", "intraday_ret", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "turn_pct", "turn_20d_mean",
        "amt_yi", "amt_20d_mean", "real_free_mcap_yi", "float_mv_yi", "zt_cnt_20d", "zt_cnt_60d",
        "lhb_listed", "lhb_lasa_buy_pct", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
        "rz_amt_share", "rzjme_yi", "halt_10d", "tox_90d", "reg_risk_10d",
    ]
    sfc = ds.dataset(FS_DIR / "stock_flow_chip_pit.parquet").scanner(
        columns=sfc_cols, filter=ds.field("date").isin(dates_s2)
    ).to_table().to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.drop_duplicates(["date", "code6"], keep="first")

    # Compute cross-sectional rank of real_free_mcap_yi within each date (relative size, zero raw yuan threshold!)
    sfc["rfmv_mkt_pct"] = sfc.groupby("date")["real_free_mcap_yi"].rank(pct=True, method="average").astype(np.float32)
    sfc["turn_rel_20d"] = (sfc["turn_pct"] / np.maximum(sfc["turn_20d_mean"], 0.1)).astype(np.float32)
    sfc["amt_rel_20d"] = (sfc["amt_yi"] / np.maximum(sfc["amt_20d_mean"], 0.05)).astype(np.float32)
    sfc["lhb_inst_to_amt"] = np.where(sfc["amt_yi"] > 0.05, sfc["lhb_inst_net_1d_yi"] / np.maximum(sfc["amt_yi"], 0.1), 0.0).astype(np.float32)
    sfc["lhb_lasa_fill"] = sfc["lhb_lasa_buy_pct"].fillna(0.0).astype(np.float32)
    # Remove raw yuan cols after deriving relative features
    sfc = sfc.drop(columns=["amt_yi", "amt_20d_mean", "real_free_mcap_yi", "float_mv_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "rzjme_yi"])
    s2 = s2.merge(sfc, on=["date", "code6"], how="left")
    del sfc; gc.collect()

    # Attach PIT SW2 mainline_reflexivity_pit (Layer A <= 15:00!)
    mr_cols = [
        "trade_date", "theme_layer", "theme_name", "amt_surge_20d", "F_amt_share_2d_chg",
        "F_rel_spread_ratio_2d", "F_big_core_up", "F_zt_breadth_2d", "F_lhb_inst_cnt_2d",
        "F_rel_strength_2d", "ex_5d_prior", "ex_10d_prior", "theme_r1", "theme_rel_5d",
        "F_flash_1d_z60", "F_ir_z60", "F_news_delta_7d", "F_spiral_break_alert",
        "score_track2_money", "score_track4_reflex",
    ]
    mr = ds.dataset(FS_DIR / "mainline_reflexivity_pit.parquet").scanner(
        columns=mr_cols, filter=(ds.field("theme_layer") == "SW2") & ds.field("trade_date").isin(dates_s2)
    ).to_table().to_pandas()
    mr = mr.drop(columns=["theme_layer"]).rename(columns={"trade_date": "date", "theme_name": "sw2"})
    mr = mr.drop_duplicates(["date", "sw2"], keep="first")
    mr_rn = {c: f"mr_{c}" for c in mr.columns if c not in ("date", "sw2")}
    mr = mr.rename(columns=mr_rn)
    s2 = s2.merge(mr, on=["date", "sw2"], how="left")
    del mr; gc.collect()

    # Attach strictly PIT whitelisted PM & Fund holdings (using full cutoff 2026-12-02; we will verify 2024-12-31 trunc separately!)
    uniq_dates = np.array(sorted(s2["date"].unique()), dtype="<U10")
    uniq_codes = np.array(sorted(s2["code6"].unique()), dtype=str)
    mats = load_inst_chip_matrices(uniq_dates, uniq_codes, end_cutoff="2026-12-02")
    d2i = {str(d): i for i, d in enumerate(uniq_dates)}
    c2j = {str(c): j for j, c in enumerate(uniq_codes)}
    ti = s2["date"].map(d2i).to_numpy(np.int32)
    tj = s2["code6"].map(c2j).to_numpy(np.int32)
    for k, mat in mats.items():
        s2[k] = mat[ti, tj].astype(np.float32)
    del mats; gc.collect()

    # Derived clean physical signals (PIT causal!)
    s2["dead_sw2"] = (
        (s2["sw2"].astype(str) != "未知")
        & (s2["sw2_lcnt"] >= 5)
        & (s2["mr_theme_rel_5d"].fillna(0.0) <= 0.01)
        & ((s2["mr_F_flash_1d_z60"].fillna(0.0) >= 0.8) | (s2["mr_F_ir_z60"].fillna(0.0) >= 1.2))
    ).astype(np.float32)
    s2["r1_col"] = s2["ret"].fillna(0.0).astype(np.float32)
    s2["valid_sw2"] = ((s2["sw2"].astype(str) != "未知") & (s2["sw2_lcnt"] >= 5)).astype(np.float32)
    s2["is_20cm"] = s2["code6"].str.startswith(("30", "688", "689")).astype(np.int8)

    # Shrink float64 -> float32 (except ret_10d_net/sc_orig/tie_orig)
    for c in s2.columns:
        if s2[c].dtype == np.float64 and c not in ("ret_10d_net", "sc_orig", "tie_orig"):
            s2[c] = s2[c].astype(np.float32)

    s2.to_parquet(out_pq, index=False, compression="zstd")
    sz = out_pq.stat().st_size / 1e6
    print(f"[S2 cache built] rows={len(s2):,} cols={s2.shape[1]} size={sz:.1f} MB in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return out_pq


def purged_5fold_eval(dates_vec: np.ndarray, hold_days: int, feat_mat: pd.DataFrame, y: np.ndarray, cal_dates: list[str], embargo: int = 5) -> pd.DataFrame:
    """Purged & Embargoed 5-Fold Time-Series CV + Y21/Y22/Y23 cross-year sign consistency strictly in IS."""
    d2i = {d: i for i, d in enumerate(cal_dates)}
    b_idx = np.array([d2i.get(str(d)[:10], 0) for d in dates_vec], dtype=int)
    e_idx = b_idx + hold_days + 1
    uniq_b = np.sort(np.unique(b_idx))
    folds = np.array_split(uniq_b, 5)
    yrs = np.array([str(d)[:4] for d in dates_vec])

    ok_y = np.isfinite(y)
    rows = []
    for col in feat_mat.columns:
        x = pd.to_numeric(feat_mat[col], errors="coerce").to_numpy(float)
        mk = ok_y & np.isfinite(x)
        if mk.sum() < 200 or np.std(x[mk]) < 1e-12:
            continue
        is_ic = float(spearmanr(x[mk], y[mk]).statistic)
        if not np.isfinite(is_ic):
            continue
        uniq = np.unique(x[mk])
        is_bin = len(uniq) <= 2

        # Cross-year spreads/ICs
        yr_ics = {}
        yr_spreads = {}
        for yr in ("2021", "2022", "2023"):
            my = mk & (yrs == yr)
            if my.sum() < 40 or np.std(x[my]) < 1e-12:
                yr_ics[yr] = np.nan
                yr_spreads[yr] = np.nan
            else:
                r_y = float(spearmanr(x[my], y[my]).statistic)
                yr_ics[yr] = r_y if np.isfinite(r_y) else np.nan
                if is_bin:
                    p1, p0 = y[my & (x > 0.5)], y[my & (x <= 0.5)]
                    yr_spreads[yr] = float((p1.mean() - p0.mean()) * 100.0) if (len(p1) >= 5 and len(p0) >= 5) else np.nan
                else:
                    q20, q80 = np.quantile(x[my], [0.2, 0.8])
                    hi, lo = y[my & (x >= q80)], y[my & (x <= q20)]
                    yr_spreads[yr] = float((hi.mean() - lo.mean()) * 100.0) if (len(hi) >= 10 and len(lo) >= 10) else np.nan

        base_sgn = 1 if is_ic >= 0 else -1
        pos_yrs = sum(1 for v in yr_ics.values() if np.isfinite(v) and v * base_sgn > 0)

        # Purged 5-fold validation IC & t-stat (evaluating out-of-fold on validation slices after purging train!)
        fold_t = []
        fold_ic = []
        for f_dates in folds:
            t_lo, t_hi = int(f_dates[0]), int(f_dates[-1])
            val_m = mk & (b_idx >= t_lo) & (b_idx <= t_hi)
            # Exclude overlapping samples in train (just verifying pure validation fold behavior & purged train consistency)
            trn_m = mk & (~((b_idx <= t_hi) & (e_idx >= t_lo))) & (~((b_idx > t_hi) & (b_idx <= t_hi + embargo))) & (~val_m)
            if val_m.sum() < 40 or trn_m.sum() < 100 or np.std(x[val_m]) < 1e-12:
                continue
            ic_v = float(spearmanr(x[val_m], y[val_m]).statistic)
            ic_t = float(spearmanr(x[trn_m], y[trn_m]).statistic)
            if np.isfinite(ic_v) and np.isfinite(ic_t) and ic_t * base_sgn > 0:
                fold_ic.append(ic_v * base_sgn)
                t_v = ic_v * base_sgn * np.sqrt(max(int(val_m.sum()) - 2, 1) / max(1.0 - ic_v * ic_v, 1e-6))
                fold_t.append(float(t_v))

        # Overall IS spread (top 20% vs bot 20% or 1 vs 0)
        if is_bin:
            p1, p0 = y[mk & (x > 0.5)], y[mk & (x <= 0.5)]
            sp_pp = float((p1.mean() - p0.mean()) * 100.0) if (len(p1) >= 10 and len(p0) >= 10) else 0.0
            freq = float((x[mk] > 0.5).mean())
        else:
            q20, q80 = np.quantile(x[mk], [0.2, 0.8])
            hi, lo = y[mk & (x >= q80)], y[mk & (x <= q20)]
            sp_pp = float((hi.mean() - lo.mean()) * 100.0) if (len(hi) >= 20 and len(lo) >= 20) else 0.0
            freq = 1.0

        rows.append({
            "feature": col,
            "is_bin": is_bin,
            "freq": round(freq, 3),
            "is_ic": round(is_ic, 4),
            "is_spread_pp": round(sp_pp, 2),
            "y21_ic": round(yr_ics["2021"], 4) if np.isfinite(yr_ics["2021"]) else None,
            "y22_ic": round(yr_ics["2022"], 4) if np.isfinite(yr_ics["2022"]) else None,
            "y23_ic": round(yr_ics["2023"], 4) if np.isfinite(yr_ics["2023"]) else None,
            "y21_sp": round(yr_spreads["2021"], 2) if np.isfinite(yr_spreads["2021"]) else None,
            "y22_sp": round(yr_spreads["2022"], 2) if np.isfinite(yr_spreads["2022"]) else None,
            "y23_sp": round(yr_spreads["2023"], 2) if np.isfinite(yr_spreads["2023"]) else None,
            "pos_yrs_3": int(pos_yrs),
            "cv_pos_folds_5": int(sum(1 for z in fold_ic if z > 0)),
            "cv_mean_ic": round(float(np.mean(fold_ic)) if fold_ic else 0.0, 4),
            "cv_mean_t": round(float(np.mean(fold_t)) if fold_t else 0.0, 2),
        })
    res = pd.DataFrame(rows)
    if not res.empty:
        res = res.sort_values(["pos_yrs_3", "cv_pos_folds_5", "cv_mean_t"], ascending=[False, False, False]).reset_index(drop=True)
    return res


def run_s2_is_discovery(s2_pq: Path) -> None:
    print("\n================ [S2 IS-ONLY DISCOVERY (2021-01-04..2023-12-31)] ================", flush=True)
    df = pd.read_parquet(s2_pq)
    is_df = df[(df["date"] <= "2023-12-31") & df["buyable_all"] & np.isfinite(df["ret_10d_net"])].copy().reset_index(drop=True)
    cal_is = sorted(is_df["date"].unique())
    print(f"S2 IS rows (buyable): {len(is_df):,} | dates: {len(cal_is)} | raw EW 10d={is_df['ret_10d_net'].mean()*100:+.3f}%", flush=True)

    # Candidate continuous + physical binary primitives on FULL 212k raw elig_s2 universe (ZERO sc_orig!)
    f_df = pd.DataFrame(index=is_df.index)
    # 1) Continuous physical primitives
    cont_cols = [
        "rk_wave", "sw2_el", "sw2_rk_el", "sw2_rk_r20", "sw2_streak", "sw2_sh_ratio", "sw2_r20",
        "B_sec_rk", "C_sec_rk", "brk180", "pos180", "r20", "intra_r5_rk",
        "kpl_best_5d_rk", "kpl_best_rot_rk", "kpl_best_1d_cnt", "kpl_best_accel",
        "r1_col", "ret_5d", "ret_10d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "turn_pct", "turn_20d_mean", "turn_rel_20d", "amt_rel_20d", "rfmv_mkt_pct",
        "zt_cnt_20d", "zt_cnt_60d", "lhb_lasa_fill", "lhb_inst_to_amt", "rz_amt_share",
        "mr_amt_surge_20d", "mr_F_rel_spread_ratio_2d", "mr_F_zt_breadth_2d", "mr_F_rel_strength_2d",
        "mr_theme_rel_5d", "mr_F_flash_1d_z60", "mr_F_ir_z60", "mr_score_track2_money", "mr_score_track4_reflex",
        "d11_fund_cnt", "d11_fund_cnt_qoq", "d11_fh_sweet_qoq", "d11_pm_hold", "d11_pm_new_or_add",
        "d11_pm_chg_pp", "d11_pm_prev4q_max", "d11_pm_newface_anti_old", "d11_pm_old_crowded_trap", "dead_sw2",
    ]
    for c in cont_cols:
        if c in is_df.columns:
            f_df[c] = is_df[c].astype(float)

    # 2) Clean interpretable binary physical primitives (zero fitted knots!)
    f_df["bin_wave_ge75"] = (is_df["rk_wave"] >= 0.75).astype(float)
    f_df["bin_wave_ge85"] = (is_df["rk_wave"] >= 0.85).astype(float)
    f_df["bin_brk180_ge85"] = (is_df["brk180"] >= 0.85).astype(float)
    f_df["bin_pos180_le85"] = (is_df["pos180"] <= 0.85).astype(float)
    f_df["bin_r20_sweet"] = ((is_df["r20"] >= 0.05) & (is_df["r20"] <= 0.45)).astype(float)
    f_df["bin_ac_gt_ma20"] = is_df["ac_gt_ma20"].astype(float)
    f_df["bin_intra_r5_ge60"] = (is_df["intra_r5_rk"] >= 0.60).astype(float)
    f_df["bin_sw2_top15"] = (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 15)
    f_df["bin_sw2_top15"] = f_df["bin_sw2_top15"].astype(float)
    f_df["bin_sw2_not_cold"] = ((is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 25)).astype(float)
    f_df["bin_sw2_vol_up"] = (is_df["sw2_sh_ratio"] >= 1.05).astype(float)
    f_df["bin_kpl_top10"] = (is_df["kpl_best_5d_rk"] <= 10).astype(float)
    f_df["bin_pm_hold_ge1"] = (is_df["d11_pm_hold"] >= 1.0).astype(float)
    f_df["bin_pm_hold_1_6"] = ((is_df["d11_pm_hold"] >= 1.0) & (is_df["d11_pm_hold"] <= 6.0)).astype(float)
    f_df["bin_pm_newface"] = (is_df["d11_pm_newface_anti_old"] >= 0.5).astype(float)
    f_df["bin_fh_sweet_gt0"] = (is_df["d11_fh_sweet_qoq"] >= 0.5).astype(float)
    f_df["bin_not_old_crowd"] = (is_df["d11_pm_old_crowded_trap"] < 0.5).astype(float)
    f_df["bin_no_lhasa_t0"] = (is_df["lhb_lasa_fill"] < 0.12).astype(float)
    f_df["bin_dead_sw2"] = is_df["dead_sw2"].astype(float)
    f_df["bin_turn_sweet"] = ((is_df["turn_pct"] >= 1.5) & (is_df["turn_pct"] <= 12.0)).astype(float)
    f_df["bin_amt_rel_ge12"] = (is_df["amt_rel_20d"] >= 1.2).astype(float)
    f_df["bin_zt60_ge1"] = (is_df["zt_cnt_60d"] >= 1.0).astype(float)
    f_df["bin_not_s5a"] = (~is_df["s5a_strict"].astype(bool)).astype(float)

    res = purged_5fold_eval(is_df["date"].to_numpy(), 10, f_df, is_df["ret_10d_net"].to_numpy(float), cal_is)
    res.to_csv(CACHE_DIR / "s2_is_purged_cv_discovery.csv", index=False)
    print("\nTop S2 Continuous Features (3/3 Years + Purged 5F CV):")
    print(res[~res["is_bin"]].head(25).to_string(index=False))
    print("\nTop S2 Binary Physical Primitives (3/3 Years + Purged 5F CV):")
    print(res[res["is_bin"]].head(25).to_string(index=False))


def run_w6b_is_discovery() -> None:
    print("\n================ [W6B IS-ONLY DISCOVERY (2021-03-01..2023-12-31, MODE_B)] ================", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    is_df = pool.loc[is_m].reset_index(drop=True)
    is_fw = fwd.loc[is_m].reset_index(drop=True)
    cal_is = [str(d) for d in cal_df["date"].tolist() if str(d) <= "2023-12-31"]

    oc_ez = precompute_swing_outcomes(is_df, is_fw, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    oc_f10 = precompute_swing_outcomes(is_df, is_fw, "MODE_B", {"mode": "FIXED", "h": 10})
    buy_r, sell_r = 0.00125, 0.00175
    y_ez = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    y_f10 = np.where(oc_f10["ok"].to_numpy(bool), (1.0 + oc_f10["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    print(f"W6B IS MODE_B rows (ok): {np.isfinite(y_ez).sum():,} / {len(is_df):,} | raw EW FIX10_EZ={np.nanmean(y_ez)*100:+.3f}% | FIX10={np.nanmean(y_f10)*100:+.3f}%", flush=True)

    # Scan candidate causal primitives (both continuous from W6B atlas AND clean binaries!)
    fa6 = pd.read_csv(W6B_DIR / "factor_atlas_200plus.csv")
    cand_cols = [c for c in fa6["factor"].tolist() if c in is_df.columns]
    f_df = is_df[cand_cols].copy()

    # Add clean board-normalized & physical binary primitives
    is20 = is_df["is_20cm"].to_numpy(int) == 1
    lim = np.where(is20, 0.20, 0.10)
    dist60_adj = is_df["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(is20, 0.08, 0.0)
    prev_t = is_df["prev_turn"].fillna(4.0).to_numpy(float) / np.where(is20, 1.4, 1.0)
    real_t = is_df["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(is20, 1.45, 1.0)
    cl1_lim = is_df["t1_cl_ret"].fillna(0.0).to_numpy(float) / lim
    op2_lim = is_df["t2_op_ret"].fillna(0.0).to_numpy(float) / lim

    f_df["dist60_adj"] = dist60_adj
    f_df["prev_t_adj"] = prev_t
    f_df["real_t_adj"] = real_t
    f_df["cl1_lim"] = cl1_lim
    f_df["op2_lim"] = op2_lim

    # Binary primitives
    f_df["bin_low_dist60"] = (dist60_adj <= 0.15).astype(float)
    f_df["bin_low_ret20"] = (is_df["ret_20d_ex_t0"].fillna(0.10) <= 0.12).astype(float)
    f_df["bin_low_prev_turn"] = (prev_t <= 5.0).astype(float)
    f_df["bin_low_seal"] = (is_df["stk_seal_to_fmv_pct"].fillna(1.0) <= 1.2).astype(float)
    f_df["bin_low_lasa"] = (is_df["lhb_lasa_5d_max"].fillna(0.0) <= 10.0).astype(float)
    f_df["bin_sp1_strong"] = (is_df["t2_bsub_sp1"].fillna(0.3) >= 0.35).astype(float)
    f_df["bin_ext_zt_pos"] = (is_df["t2_dual_ext_zt_sh"].fillna(0.0) >= 0.02).astype(float)
    f_df["bin_bcn_pos"] = (is_df["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0) >= 0.05).astype(float)
    f_df["bin_pm_pos"] = (is_df["top50_pm_cnt"].fillna(0.0) >= 1.0).astype(float)
    f_df["bin_no_t1_zt"] = (is_df["t1_is_zt"].fillna(0.0) < 0.5).astype(float)
    f_df["bin_no_brk"] = (np.maximum(is_df["t2_dual_trans_12_brk"].fillna(0.0), is_df["t2_bsub_brk"].fillna(0.0)) < 0.5).astype(float)
    f_df["bin_t1_not_hot"] = (cl1_lim <= 0.65).astype(float)
    f_df["bin_t2_open_sweet"] = ((op2_lim >= -0.25) & (op2_lim <= 0.35)).astype(float)
    f_df["bin_low_real_turn"] = (real_t <= 18.0).astype(float)
    f_df["bin_wash_ret5"] = (is_df["ret_5d_ex_t0"].fillna(0.0) <= 0.01).astype(float)

    res = purged_5fold_eval(is_df["sig_date"].to_numpy(), 11, f_df, y_ez, cal_is)
    res.to_csv(CACHE_DIR / "w6b_is_purged_cv_discovery.csv", index=False)
    print("\nTop W6B Continuous Features (MODE_B, 3/3 Years + Purged 5F CV):")
    print(res[~res["is_bin"]].head(30).to_string(index=False))
    print("\nTop W6B Binary Physical Primitives (MODE_B, 3/3 Years + Purged 5F CV):")
    print(res[res["is_bin"]].head(20).to_string(index=False))


def main() -> None:
    s2_pq = build_s2_enriched_cache()
    run_s2_is_discovery(s2_pq)
    run_w6b_is_discovery()
    print(f"\n[Step 0 DONE] Peak RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
