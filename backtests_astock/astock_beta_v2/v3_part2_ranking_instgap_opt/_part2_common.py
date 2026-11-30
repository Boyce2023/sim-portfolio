#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part2_common.py
Shared read-only metrics, Top-20 Spearman & rule attribution, Institutional-Leader Gap,
North-Star evaluator, and Static Audit utilities for V3 Part 2 Study.
Zero financials, zero valuation, local price db and readonly SQLite only, RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
import base64
import json
import re
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"

CACHE_NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
S2_V21_DIR = SIM / "backtests_astock/astock_beta_v2/s2_rotation_card_v21"
S2_V2_DIR = SIM / "backtests_astock/astock_beta_v2/s2_rotation_card"
S3_V21_DIR = SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card_v21"
S3_V2_DIR = SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card"
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
OUT_DIR = Path(__file__).resolve().parent

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
FIVE_Y_START = "2022-01-01"
CUTOFF_DATE = "2026-11-27"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def close_mm(arr: np.ndarray | None) -> None:
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def load_pit_names(cutoff: str = CUTOFF_DATE) -> dict[str, list[tuple[str, str, str]]]:
    pit_map: dict[str, list[tuple[str, str, str]]] = {}
    if not CSRC_PIT.exists():
        return pit_map
    df = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "start_date", "end_date"])
    df["sd"] = df["start_date"].astype(str).str[:10]
    df["ed"] = df["end_date"].fillna("2099-12-31").astype(str).str[:10]
    df = df[df["sd"] <= cutoff].sort_values("sd")
    for c6, nm, sd, ed in zip(df["sec_code"].astype(str).str.zfill(6), df["code_name"], df["sd"], df["ed"]):
        cn = re.sub(r"\s+", "", str(nm or "")).strip()
        if cn:
            pit_map.setdefault(c6, []).append((sd, min(ed, cutoff), cn))
    return pit_map


def lookup_pit_name(c6: str, on_date: str, pit_map: dict[str, list[tuple[str, str, str]]], fallback: str) -> str:
    for sd, ed, cn in pit_map.get(c6, []):
        if sd <= on_date <= ed:
            return cn
    past = [cn for sd, _, cn in pit_map.get(c6, []) if sd <= on_date]
    return past[-1] if past else (fallback or c6)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 3:
        return np.nan
    xv, yv = x[ok], y[ok]
    if np.unique(xv).size < 2 or np.unique(yv).size < 2:
        return np.nan
    val = float(spearmanr(xv, yv).statistic)
    return val if np.isfinite(val) else np.nan


def compute_forward_mfe_vx(
    ent_t: int,
    ts: int,
    js: np.ndarray,
    ht: np.ndarray,
    ao: np.ndarray,
    ah: np.ndarray,
    ac_ff: np.ndarray,
    amt_y: np.ndarray,
    a20: np.ndarray,
    T: int,
    horizons: tuple[int, ...] = (20, 30, 40, 60),
) -> dict[str, np.ndarray]:
    """Vectorized buy-point intraday MFE (%) and volume surge (vs pre-signal amt20) from entry open."""
    px_in = np.asarray(ao[ent_t, js], dtype=np.float64)
    pre_amt = np.maximum(np.asarray(a20[ts, js], dtype=np.float64) * 1e8, 1.0)
    out: dict[str, np.ndarray] = {}
    for w in horizons:
        hi_t = min(T, ent_t + w)
        ht_s = np.asarray(ht[ent_t:hi_t, js], dtype=bool)
        ah_s = np.asarray(ah[ent_t:hi_t, js], dtype=np.float64)
        ac_s = np.asarray(ac_ff[ent_t:hi_t, js], dtype=np.float64)
        h_seg = np.where(ht_s & np.isfinite(ah_s) & (ah_s > 0), ah_s, ac_s)
        with np.errstate(all="ignore"):
            pk = np.nanmax(h_seg, axis=0)
            mfe = (pk / px_in - 1.0) * 100.0
        out[f"mfe{w}"] = mfe
        if w in (40, 60):
            am_s = np.asarray(amt_y[ent_t:hi_t, js], dtype=np.float64)
            with np.errstate(all="ignore"):
                vx = np.nanmax(am_s, axis=0) / pre_amt
            out[f"vx{w}"] = np.where(np.isfinite(vx), vx, 0.0)
    return out


def summarize_top20_table(
    obs_df: pd.DataFrame,
    strategy: str,
    sample_type: str,
    rule_cols: list[str],
    extra_cols: list[str],
    cutoff_date: str = CUTOFF_DATE,
) -> list[dict]:
    """Build RANK_SUMMARY and RULE_ATTRIBUTION rows for top20_ranking_attribution.csv."""
    if obs_df.empty:
        return []

    periods = [
        ("2021_2024", TUNE_START, TUNE_END),
        ("2025_2026", BLIND_START, cutoff_date),
        ("2022_2026", FIVE_Y_START, cutoff_date),
        ("2021_2026", TUNE_START, cutoff_date),
    ] + [(f"YEAR_{yr}", f"{yr}-01-01", f"{yr}-12-31") for yr in range(2021, 2027)]

    rows_out: list[dict] = []
    for p_lbl, d0, d1 in periods:
        sub = obs_df[(obs_df["signal_date"] >= d0) & (obs_df["signal_date"] <= d1)]
        if sub.empty:
            continue
        rho_rk60, rho_sc60, rho_rk30, rho_sc30 = [], [], [], []
        for _, grp in sub.groupby("signal_date", sort=False):
            rks = -grp["rank"].to_numpy(dtype=np.float64)
            scs = grp["score"].to_numpy(dtype=np.float64)
            m60 = grp["mfe60"].to_numpy(dtype=np.float64)
            m30 = grp["mfe30"].to_numpy(dtype=np.float64)
            for lst, x, y in ((rho_rk60, rks, m60), (rho_sc60, scs, m60), (rho_rk30, rks, m30), (rho_sc30, scs, m30)):
                v = safe_spearman(x, y)
                if np.isfinite(v):
                    lst.append(v)

        def _seg(m: pd.Series) -> dict:
            ss = sub[m]
            if ss.empty:
                return {"n": 0}
            return {
                "n": int(len(ss)),
                "med30": round(float(ss["mfe30"].median()), 2),
                "mean30": round(float(ss["mfe30"].mean()), 2),
                "med60": round(float(ss["mfe60"].median()), 2),
                "mean60": round(float(ss["mfe60"].mean()), 2),
                "m60_40": round(float((ss["mfe60"] >= 40.0).mean() * 100.0), 2),
                "td60_2x": round(float(ss["td60"].mean() * 100.0), 2),
                "m30_30": round(float((ss["mfe30"] >= 30.0).mean() * 100.0), 2),
                "m30_40": round(float((ss["mfe30"] >= 40.0).mean() * 100.0), 2),
            }

        s1 = _seg(sub["rank"] == 1)
        s5 = _seg(sub["rank"] <= 5)
        s6 = _seg(sub["rank"] >= 6)
        rows_out.append({
            "strategy": strategy, "sample_type": sample_type, "period": p_lbl,
            "record_kind": "RANK_SUMMARY", "feature": "TOP20_OVERALL",
            "n_nodes": int(sub["signal_date"].nunique()), "n_obs": int(len(sub)),
            "mean_rho_rank_mfe60": round(float(np.mean(rho_rk60)), 4) if rho_rk60 else None,
            "med_rho_rank_mfe60": round(float(np.median(rho_rk60)), 4) if rho_rk60 else None,
            "mean_rho_score_mfe60": round(float(np.mean(rho_sc60)), 4) if rho_sc60 else None,
            "mean_rho_rank_mfe30": round(float(np.mean(rho_rk30)), 4) if rho_rk30 else None,
            "mean_rho_score_mfe30": round(float(np.mean(rho_sc30)), 4) if rho_sc30 else None,
            "top1_med_mfe30": s1.get("med30"), "top1_mean_mfe30": s1.get("mean30"),
            "top1_med_mfe60": s1.get("med60"), "top1_mean_mfe60": s1.get("mean60"),
            "top1_mfe60_ge40_pct": s1.get("m60_40"), "top1_td60_2x_pct": s1.get("td60_2x"),
            "top1_mfe30_ge30_pct": s1.get("m30_30"), "top1_mfe30_ge40_pct": s1.get("m30_40"),
            "top5_med_mfe30": s5.get("med30"), "top5_mean_mfe30": s5.get("mean30"),
            "top5_med_mfe60": s5.get("med60"), "top5_mean_mfe60": s5.get("mean60"),
            "top5_mfe60_ge40_pct": s5.get("m60_40"), "top5_td60_2x_pct": s5.get("td60_2x"),
            "top5_mfe30_ge30_pct": s5.get("m30_30"), "top5_mfe30_ge40_pct": s5.get("m30_40"),
            "r6_20_med_mfe30": s6.get("med30"), "r6_20_mean_mfe30": s6.get("mean30"),
            "r6_20_med_mfe60": s6.get("med60"), "r6_20_mean_mfe60": s6.get("mean60"),
            "r6_20_mfe60_ge40_pct": s6.get("m60_40"), "r6_20_td60_2x_pct": s6.get("td60_2x"),
            "r6_20_mfe30_ge30_pct": s6.get("m30_30"), "r6_20_mfe30_ge40_pct": s6.get("m30_40"),
            "top5_minus_r6_20_med_mfe60_pp": round(s5["med60"] - s6["med60"], 2) if s5.get("n") and s6.get("n") else None,
            "top5_minus_r6_20_mean_mfe60_pp": round(s5["mean60"] - s6["mean60"], 2) if s5.get("n") and s6.get("n") else None,
            "top5_minus_r6_20_td60_pp": round(s5["td60_2x"] - s6["td60_2x"], 2) if s5.get("n") and s6.get("n") else None,
            "top5_minus_r6_20_med_mfe30_pp": round(s5["med30"] - s6["med30"], 2) if s5.get("n") and s6.get("n") else None,
        })

        if p_lbl in ("2021_2024", "2025_2026", "2021_2026"):
            for feat in rule_cols + extra_cols:
                vals = sub[feat].to_numpy(dtype=np.float64)
                m60 = sub["mfe60"].to_numpy(dtype=np.float64)
                m30 = sub["mfe30"].to_numpy(dtype=np.float64)
                td60 = sub["td60"].to_numpy(dtype=np.float64)
                p_r60 = safe_spearman(vals, m60)
                p_r30 = safe_spearman(vals, m30)
                p_rtd = safe_spearman(vals, td60)
                d_r60, d_r30 = [], []
                for _, grp in sub.groupby("signal_date", sort=False):
                    gx = grp[feat].to_numpy(dtype=np.float64)
                    v6 = safe_spearman(gx, grp["mfe60"].to_numpy(dtype=np.float64))
                    v3 = safe_spearman(gx, grp["mfe30"].to_numpy(dtype=np.float64))
                    if np.isfinite(v6):
                        d_r60.append(v6)
                    if np.isfinite(v3):
                        d_r30.append(v3)
                t5_m = float(np.nanmean(sub.loc[sub["rank"] <= 5, feat])) if sub.loc[sub["rank"] <= 5, feat].notna().any() else np.nan
                r6_m = float(np.nanmean(sub.loc[sub["rank"] >= 6, feat])) if sub.loc[sub["rank"] >= 6, feat].notna().any() else np.nan

                fin = np.isfinite(vals)
                if fin.any():
                    fv = vals[fin]
                    if np.nanmin(fv) < 0 and np.nanmax(fv) <= 0:
                        split_lbl = "==0 vs <0"
                        hi_m = fin & (vals == 0)
                        lo_m = fin & (vals < 0)
                    elif np.nanmin(fv) >= 0 and np.nanmax(fv) > 0 and feat in rule_cols:
                        split_lbl = ">0 vs <=0"
                        hi_m = fin & (vals > 0)
                        lo_m = fin & (vals <= 0)
                    else:
                        med_v = float(np.nanmedian(fv))
                        split_lbl = f">={med_v:.2f} vs <{med_v:.2f}"
                        hi_m = fin & (vals >= med_v)
                        lo_m = fin & (vals < med_v)
                else:
                    split_lbl, hi_m, lo_m = "NA", np.zeros(len(vals), dtype=bool), np.zeros(len(vals), dtype=bool)

                rows_out.append({
                    "strategy": strategy, "sample_type": sample_type, "period": p_lbl,
                    "record_kind": "RULE_ATTRIBUTION", "feature": feat,
                    "n_nodes": int(sub["signal_date"].nunique()), "n_obs": int(fin.sum()),
                    "pool_rho_mfe60": round(p_r60, 4) if np.isfinite(p_r60) else None,
                    "day_rho_mfe60": round(float(np.mean(d_r60)), 4) if d_r60 else None,
                    "pool_rho_mfe30": round(p_r30, 4) if np.isfinite(p_r30) else None,
                    "day_rho_mfe30": round(float(np.mean(d_r30)), 4) if d_r30 else None,
                    "pool_rho_td60": round(p_rtd, 4) if np.isfinite(p_rtd) else None,
                    "top5_feat_mean": round(t5_m, 3) if np.isfinite(t5_m) else None,
                    "r6_20_feat_mean": round(r6_m, 3) if np.isfinite(r6_m) else None,
                    "top5_minus_r6_20_feat": round(t5_m - r6_m, 3) if (np.isfinite(t5_m) and np.isfinite(r6_m)) else None,
                    "branch_split": split_lbl,
                    "hi_branch_n": int(hi_m.sum()),
                    "hi_branch_med_mfe60": round(float(np.nanmedian(m60[hi_m])), 2) if hi_m.any() else None,
                    "hi_branch_td60_pct": round(float(np.nanmean(td60[hi_m]) * 100.0), 2) if hi_m.any() else None,
                    "lo_branch_n": int(lo_m.sum()),
                    "lo_branch_med_mfe60": round(float(np.nanmedian(m60[lo_m])), 2) if lo_m.any() else None,
                    "lo_branch_td60_pct": round(float(np.nanmean(td60[lo_m]) * 100.0), 2) if lo_m.any() else None,
                })
    return rows_out


def eval_inst_leader_gaps(
    trades_df: pd.DataFrame,
    std_w: int,
    dates: np.ndarray,
    tickers: np.ndarray,
    codes: np.ndarray,
    sw1: np.ndarray,
    sw2: np.ndarray,
    sw1_names: list[str],
    sw2_names: list[str],
    elig_base: np.ndarray,
    fh_cnt: np.ndarray,
    pm_prev4q: np.ndarray,
    ht: np.ndarray,
    sell_d: np.ndarray,
    ao: np.ndarray,
    ah: np.ndarray,
    ac_ff: np.ndarray,
    amt_y: np.ndarray,
    a20: np.ndarray,
    pit_names: dict,
    classify_fn,
) -> pd.DataFrame:
    """Evaluate holding-window & standard-W institutional leader gaps + forensic missed-rocket autopsy."""
    T = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}
    tk2j = {str(tk): j for j, tk in enumerate(tickers)}
    rows_out: list[dict] = []

    for idx_t, r in enumerate(trades_df.itertuples(index=False), 1):
        sig_ds = str(r.signal_date)[:10]
        ent_ds = str(r.entry_date)[:10]
        ext_ds = str(r.exit_date)[:10]
        ts = d2i[sig_ds]
        ent_t = d2i[ent_ds]
        ext_t = d2i[ext_ds]
        our_j = int(r.j) if hasattr(r, "j") else tk2j[str(r.ticker)]
        is_open_eod = str(r.exit_reason) == "HOLDING_OPEN_EOD"
        hold_end_excl = min(T, ext_t + 1) if is_open_eod else max(ent_t + 1, ext_t)
        std_end_excl = min(T, ent_t + std_w)

        our_px = float(ao[ent_t, our_j])
        our_hold_mfe = compute_forward_mfe_vx(ent_t, ts, np.array([our_j]), ht, ao, ah, ac_ff, amt_y, a20, T, horizons=(hold_end_excl - ent_t,))[f"mfe{hold_end_excl - ent_t}"][0]
        our_std = compute_forward_mfe_vx(ent_t, ts, np.array([our_j]), ht, ao, ah, ac_ff, amt_y, a20, T, horizons=(std_w, 60))
        our_hold_exit_px = float(ac_ff[ext_t, our_j]) if (is_open_eod or not (bool(ht[ext_t, our_j]) and bool(sell_d[ext_t, our_j]) and np.isfinite(ao[ext_t, our_j]) and ao[ext_t, our_j] > 0)) else float(ao[ext_t, our_j])
        our_hold_gross_ret = (our_hold_exit_px / our_px - 1.0) * 100.0
        our_std_ret = (float(ac_ff[std_end_excl - 1, our_j]) / our_px - 1.0) * 100.0

        base_t = np.asarray(elig_base[ts], dtype=bool) & np.asarray(ht[ent_t], dtype=bool) & np.isfinite(ao[ent_t]) & (np.asarray(ao[ent_t]) > 0)
        fh_t = np.asarray(fh_cnt[ts], dtype=np.float64)
        pm_t = np.asarray(pm_prev4q[ts], dtype=np.float64)
        inst20_m = base_t & ((fh_t >= 20.0) | (pm_t >= 1.0))
        inst50_m = base_t & (fh_t >= 50.0)

        def _pool_stats(mask_p: np.ndarray, end_excl: int, is_hold: bool) -> dict:
            pjs = np.flatnonzero(mask_p)
            if len(pjs) == 0:
                return {"n": 0}
            w_len = max(1, end_excl - ent_t)
            mfe_arr = compute_forward_mfe_vx(ent_t, ts, pjs, ht, ao, ah, ac_ff, amt_y, a20, T, horizons=(w_len,))[f"mfe{w_len}"]
            p_in = np.asarray(ao[ent_t, pjs], dtype=np.float64)
            if is_hold and not is_open_eod:
                ok_x = np.asarray(ht[ext_t, pjs], bool) & np.asarray(sell_d[ext_t, pjs], bool) & np.isfinite(ao[ext_t, pjs]) & (np.asarray(ao[ext_t, pjs]) > 0)
                p_out = np.where(ok_x, np.asarray(ao[ext_t, pjs], dtype=np.float64), np.asarray(ac_ff[ext_t, pjs], dtype=np.float64))
            else:
                p_out = np.asarray(ac_ff[end_excl - 1, pjs], dtype=np.float64)
            ret_arr = (p_out / p_in - 1.0) * 100.0
            ok_v = np.isfinite(mfe_arr) & np.isfinite(ret_arr)
            pjs, mfe_arr, ret_arr = pjs[ok_v], mfe_arr[ok_v], ret_arr[ok_v]
            ord_m = np.argsort(-mfe_arr, kind="mergesort")
            ord_r = np.argsort(-ret_arr, kind="mergesort")
            bj = int(pjs[ord_m[0]])
            c6_b = str(codes[bj])
            nm_b = lookup_pit_name(c6_b, sig_ds, pit_names, str(tickers[bj]))
            k2_b = int(sw2[ts, bj])
            top3_str = "; ".join(
                f"{tickers[pjs[ii]]}({lookup_pit_name(str(codes[pjs[ii]]), sig_ds, pit_names, str(tickers[pjs[ii]]))}:{mfe_arr[ii]:.1f}%)"
                for ii in ord_m[:3]
            )
            return {
                "n": int(len(pjs)),
                "top1_j": bj, "top1_tk": str(tickers[bj]), "top1_nm": nm_b,
                "top1_sw2": sw2_names[k2_b] if 0 <= k2_b < len(sw2_names) else "未知",
                "top1_fh": int(fh_t[bj]) if np.isfinite(fh_t[bj]) else 0,
                "top1_mfe": round(float(mfe_arr[ord_m[0]]), 2),
                "top1_mfe_ret": round(float(ret_arr[ord_m[0]]), 2),
                "top1_close_ret": round(float(ret_arr[ord_r[0]]), 2),
                "top3_med_mfe": round(float(np.median(mfe_arr[ord_m[:min(3, len(pjs))]])), 2),
                "top5_med_mfe": round(float(np.median(mfe_arr[ord_m[:min(5, len(pjs))]])), 2),
                "top20_med_mfe": round(float(np.median(mfe_arr[ord_m[:min(20, len(pjs))]])), 2),
                "top5_med_ret": round(float(np.median(ret_arr[ord_r[:min(5, len(pjs))]])), 2),
                "mfe_arr": mfe_arr, "ret_arr": ret_arr, "top3_str": top3_str,
            }

        i20_h = _pool_stats(inst20_m, hold_end_excl, True)
        i20_s = _pool_stats(inst20_m, std_end_excl, False)
        i50_h = _pool_stats(inst50_m, hold_end_excl, True)
        i50_s = _pool_stats(inst50_m, std_end_excl, False)

        aut20_h = classify_fn(ts, ent_t, i20_h["top1_j"], our_j)
        aut50_h = classify_fn(ts, ent_t, i50_h["top1_j"], our_j)
        aut20_s = classify_fn(ts, ent_t, i20_s["top1_j"], our_j)

        our_c6 = str(codes[our_j])
        our_nm = lookup_pit_name(our_c6, sig_ds, pit_names, str(r.name))
        k1_o, k2_o = int(sw1[ts, our_j]), int(sw2[ts, our_j])

        rows_out.append({
            "trade_idx": idx_t, "year": int(sig_ds[:4]),
            "signal_date": sig_ds, "entry_date": ent_ds, "exit_date": ext_ds,
            "hold_days": int(ext_t - ent_t),
            "ticker": str(tickers[our_j]), "name": our_nm,
            "sw1": sw1_names[k1_o] if 0 <= k1_o < len(sw1_names) else "未知",
            "sw2": sw2_names[k2_o] if 0 <= k2_o < len(sw2_names) else "未知",
            "score": int(r.score), "pick_rank": int(r.pick_rank), "exit_reason": str(r.exit_reason),
            "our_fh_cnt": int(fh_t[our_j]) if np.isfinite(fh_t[our_j]) else 0,
            "our_pm_prev4q": int(pm_t[our_j]) if np.isfinite(pm_t[our_j]) else 0,
            "our_in_inst20": bool(inst20_m[our_j]), "our_in_inst50": bool(inst50_m[our_j]),
            "our_hold_gross_ret_pct": round(our_hold_gross_ret, 2),
            "our_hold_net_ret_pct": round(float(r.ret_pct), 2),
            "our_hold_mfe_pct": round(float(our_hold_mfe), 2),
            f"our_{std_w}d_mfe_pct": round(float(our_std[f"mfe{std_w}"][0]), 2),
            f"our_{std_w}d_ret_pct": round(our_std_ret, 2),
            "our_60d_mfe_pct": round(float(our_std["mfe60"][0]), 2),
            "our_vol_x_60": round(float(our_std["vx60"][0]), 2),
            # Inst20 Hold
            "inst20_pool_n": i20_h["n"],
            "inst20_hold_our_mfe_pctile": round(float(np.mean(i20_h["mfe_arr"] <= our_hold_mfe) * 100.0), 2),
            "inst20_hold_our_ret_pctile": round(float(np.mean(i20_h["ret_arr"] <= our_hold_gross_ret) * 100.0), 2),
            "inst20_hold_top1_ticker": i20_h["top1_tk"], "inst20_hold_top1_name": i20_h["top1_nm"],
            "inst20_hold_top1_sw2": i20_h["top1_sw2"], "inst20_hold_top1_fh": i20_h["top1_fh"],
            "inst20_hold_top1_mfe_pct": i20_h["top1_mfe"], "inst20_hold_top1_ret_pct": i20_h["top1_close_ret"],
            "inst20_hold_top3_med_mfe_pct": i20_h["top3_med_mfe"],
            "inst20_hold_top5_med_mfe_pct": i20_h["top5_med_mfe"],
            "inst20_hold_top20_med_mfe_pct": i20_h["top20_med_mfe"],
            "inst20_hold_top5_med_ret_pct": i20_h["top5_med_ret"],
            "inst20_hold_gap_top1_mfe_pp": round(i20_h["top1_mfe"] - float(our_hold_mfe), 2),
            "inst20_hold_gap_top5_mfe_pp": round(i20_h["top5_med_mfe"] - float(our_hold_mfe), 2),
            "inst20_hold_gap_top20_mfe_pp": round(i20_h["top20_med_mfe"] - float(our_hold_mfe), 2),
            "inst20_hold_gap_top1_ret_pp": round(i20_h["top1_close_ret"] - our_hold_gross_ret, 2),
            "inst20_hold_top3_list": i20_h["top3_str"],
            "inst20_hold_autopsy_bucket": aut20_h["bucket"],
            "inst20_hold_top1_score": aut20_h["score"],
            "inst20_hold_top1_rank_funnel": aut20_h["rank_funnel"],
            "inst20_hold_top1_rank_broad": aut20_h["rank_broad"],
            "inst20_hold_autopsy_detail": aut20_h["detail"],
            # Inst20 Standard W
            f"inst20_{std_w}d_our_mfe_pctile": round(float(np.mean(i20_s["mfe_arr"] <= our_std[f"mfe{std_w}"][0]) * 100.0), 2),
            f"inst20_{std_w}d_top1_ticker": i20_s["top1_tk"], f"inst20_{std_w}d_top1_name": i20_s["top1_nm"],
            f"inst20_{std_w}d_top1_mfe_pct": i20_s["top1_mfe"],
            f"inst20_{std_w}d_top5_med_mfe_pct": i20_s["top5_med_mfe"],
            f"inst20_{std_w}d_top20_med_mfe_pct": i20_s["top20_med_mfe"],
            f"inst20_{std_w}d_gap_top1_mfe_pp": round(i20_s["top1_mfe"] - float(our_std[f"mfe{std_w}"][0]), 2),
            f"inst20_{std_w}d_gap_top5_mfe_pp": round(i20_s["top5_med_mfe"] - float(our_std[f"mfe{std_w}"][0]), 2),
            f"inst20_{std_w}d_autopsy_bucket": aut20_s["bucket"],
            # Inst50 Hold & Standard W
            "inst50_pool_n": i50_h["n"],
            "inst50_hold_our_mfe_pctile": round(float(np.mean(i50_h["mfe_arr"] <= our_hold_mfe) * 100.0), 2),
            "inst50_hold_top1_ticker": i50_h["top1_tk"], "inst50_hold_top1_name": i50_h["top1_nm"],
            "inst50_hold_top1_sw2": i50_h["top1_sw2"], "inst50_hold_top1_fh": i50_h["top1_fh"],
            "inst50_hold_top1_mfe_pct": i50_h["top1_mfe"], "inst50_hold_top1_ret_pct": i50_h["top1_close_ret"],
            "inst50_hold_top3_med_mfe_pct": i50_h["top3_med_mfe"],
            "inst50_hold_top5_med_mfe_pct": i50_h["top5_med_mfe"],
            "inst50_hold_top20_med_mfe_pct": i50_h["top20_med_mfe"],
            "inst50_hold_gap_top1_mfe_pp": round(i50_h["top1_mfe"] - float(our_hold_mfe), 2),
            "inst50_hold_gap_top5_mfe_pp": round(i50_h["top5_med_mfe"] - float(our_hold_mfe), 2),
            "inst50_hold_gap_top20_mfe_pp": round(i50_h["top20_med_mfe"] - float(our_hold_mfe), 2),
            "inst50_hold_autopsy_bucket": aut50_h["bucket"],
            "inst50_hold_autopsy_detail": aut50_h["detail"],
            f"inst50_{std_w}d_our_mfe_pctile": round(float(np.mean(i50_s["mfe_arr"] <= our_std[f"mfe{std_w}"][0]) * 100.0), 2),
            f"inst50_{std_w}d_top1_ticker": i50_s["top1_tk"], f"inst50_{std_w}d_top1_name": i50_s["top1_nm"],
            f"inst50_{std_w}d_top1_mfe_pct": i50_s["top1_mfe"],
            f"inst50_{std_w}d_top5_med_mfe_pct": i50_s["top5_med_mfe"],
            f"inst50_{std_w}d_gap_top1_mfe_pp": round(i50_s["top1_mfe"] - float(our_std[f"mfe{std_w}"][0]), 2),
            f"inst50_{std_w}d_gap_top5_mfe_pp": round(i50_s["top5_med_mfe"] - float(our_std[f"mfe{std_w}"][0]), 2),
        })
    return pd.DataFrame(rows_out)


def summarize_north_star(tr_df: pd.DataFrame, d_lo: str, d_hi: str) -> dict:
    """Summarize North-Star entry quality & single-trade MFE metrics over [d_lo, d_hi]."""
    if tr_df.empty:
        return {"n_trades": 0}
    sub = tr_df[(tr_df["signal_date"] >= d_lo) & (tr_df["signal_date"] <= d_hi)]
    n = int(len(sub))
    if n == 0:
        return {"n_trades": 0}
    m20 = sub["mfe_h_20"].to_numpy(dtype=np.float64)
    m30 = sub["mfe_h_30"].to_numpy(dtype=np.float64)
    m40 = sub["mfe_h_40"].to_numpy(dtype=np.float64)
    m60 = sub["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = sub["vol_x_60"].to_numpy(dtype=np.float64)
    rets = sub["ret"].to_numpy(dtype=np.float64)
    wins, losses = rets[rets > 0.0], rets[rets <= 0.0]
    plr = round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else (999.0 if len(wins) else 0.0)
    return {
        "n_trades": n,
        "mfe60_ge40_pct": round(float(np.mean(m60 >= 40.0) * 100.0), 2),
        "mfe60_ge40_vol2x_pct": round(float(np.mean((m60 >= 40.0) & (vx60 >= 2.0)) * 100.0), 2),
        "mfe30_ge30_pct": round(float(np.mean(m30 >= 30.0) * 100.0), 2),
        "mfe30_ge40_pct": round(float(np.mean(m30 >= 40.0) * 100.0), 2),
        "mfe40_ge20_pct": round(float(np.mean(m40 >= 20.0) * 100.0), 2),
        "flop20_lt5_pct": round(float(np.mean(m20 < 5.0) * 100.0), 2),
        "med_mfe30_pct": round(float(np.median(m30)), 2),
        "mean_mfe30_pct": round(float(np.mean(m30)), 2),
        "med_mfe60_pct": round(float(np.median(m60)), 2),
        "mean_mfe60_pct": round(float(np.mean(m60)), 2),
        "win_rate_pct": round(float(np.mean(rets > 0.0) * 100.0), 2),
        "profit_loss_ratio": plr,
        "mean_trade_ret_pct": round(float(np.mean(rets) * 100.0), 2),
        "med_trade_ret_pct": round(float(np.median(rets) * 100.0), 2),
    }


def kline_reconcile_samples(trades_df: pd.DataFrame) -> dict:
    """Verify adj = price / qfq_factor directly against a_daily & a_delisted_daily parquet."""
    if trades_df.empty:
        return {"n_trades": 0, "max_rel_err_pct": 0.0, "passed": True}
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_px: dict[tuple[str, str], tuple[float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    raw_px[(str(ds_v), str(tk_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v))
    pa.default_memory_pool().release_unused()
    max_rel = 0.0
    for r in trades_df.itertuples(index=False):
        tk = str(r.ticker)
        eo = raw_px.get((str(r.entry_date), tk), (np.nan, np.nan))[0]
        is_open = str(r.exit_reason) in ("HOLDING_OPEN_EOD", "EOD_OPEN")
        xo_pair = raw_px.get((str(r.exit_date), tk), (np.nan, np.nan))
        xo = xo_pair[1] if is_open else xo_pair[0]
        re1 = abs(float(r.entry_adj_px) - eo) / max(abs(eo), 1e-8) if np.isfinite(eo) else 999.0
        re2 = abs(float(r.exit_adj_px) - xo) / max(abs(xo), 1e-8) if np.isfinite(xo) else 999.0
        max_rel = max(max_rel, re1, re2)
    return {"n_trades": int(len(trades_df)), "max_rel_err_pct": round(max_rel * 100.0, 6), "passed": bool(max_rel <= 1e-4)}


def run_static_audit(target_dir: Path = OUT_DIR) -> dict:
    """Strict union of S2 & S3 V2.1 static regex/AST audits across all files in target_dir."""
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tok = (
        _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
        + _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
        + _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobZ86auY5oyv5bmF5omj5YiGfOa2qOWBnOaJo+WIhnzluILplIB855uu5qCH5Lu3fOS9juazouWKqHzmjK/luYXmg6nnvZo=")
    )
    f_word_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2x8c3RkMjB8c3RkNjB8dm9sMjB8dm9sNjB8YW1wMjB8enRfMXk=")) + r")\b",
        re.IGNORECASE,
    )
    f_v1_code = _dec("cjIwIDw9IDAuMjV8cjUgPD0gMC4xMnx0dXJuIDw9IDAuMDE4fHR1cm4gPj0gMC4wNXxhbXAgPj0gMC4wNjV8cjEgPiAwLjA2NXxNQTIwID4gTUE2MHxtYTIwID4gbWE2MA==")
    f_mod = _dec("eWZpbmFuY2V8YWtzaGFyZQ==")

    files_to_scan = sorted([p for p in target_dir.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md")])
    summary_p = target_dir / "summary.json"
    if summary_p.exists():
        sj0 = json.loads(summary_p.read_text(encoding="utf-8"))
        if "static_audit" in sj0:
            sj0.pop("static_audit")
            summary_p.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tok:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            if fp.suffix == ".py":
                for tok in f_v1_code:
                    if tok in ln:
                        hits.append({"file": fp.name, "line": ln_no, "kind": "v1_code", "match": tok})
            for m in f_word_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in f_mod):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {"files_scanned": [f.name for f in files_to_scan], "forbidden_hits_count": len(hits), "forbidden_hits": hits[:20], "passed": len(hits) == 0}
    if summary_p.exists():
        sj = json.loads(summary_p.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        summary_p.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    return audit_obj
