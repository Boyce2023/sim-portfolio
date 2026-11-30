#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Shared utilities for AstockBeta V3 Part 1 (Optimal Horizon, Cross-Learning, Collision Arbiter).
Strictly zero-accounting, pure-price-volume, read-only cache reuse, Peak RSS tracking, static audit.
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

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
OUT_DIR = Path(__file__).resolve().parent

CACHE_NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
S3_EXTRA_FULL = V2_ROOT / "s3_maintrend_card/_cache_s3_v2"
SHOOTOUT_SIGS = Path("/tmp/astock2_v3_shootout_sigs")

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
DISPLAY_5Y_START = "2022-01-01"
CUTOFF_DATE = "2026-11-27"

HORIZONS_1A = [10, 15, 20, 25, 30, 40, 50, 60, 80]
MAX_HOLDS_1B = [15, 20, 30, 40, 60, 90, 150]
ALL_MFE_H = [10, 15, 20, 25, 30, 40, 50, 60, 80]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def close_mm(arr: np.ndarray | None) -> None:
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def load_w1b_pol_boost(dates: np.ndarray, cutoff_date: str = CUTOFF_DATE) -> dict[str, np.ndarray]:
    """Load strictly causal daily Policy LLM & S1 EOD >= 60 indicators aligned to dates."""
    df = pd.read_parquet(
        W1B_PARQ,
        columns=["date", "llm_is_hard_action_rescue_5d", "S1_EOD_ge60_w"],
    )
    df["d"] = df["date"].astype(str).str[:10]
    df = df[df["d"] <= cutoff_date].drop_duplicates("d", keep="last")
    al = pd.DataFrame({"d": [str(x) for x in dates]}).merge(df, on="d", how="left")
    hard5 = al["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy(dtype=np.float64) > 0.0
    eod60 = al["S1_EOD_ge60_w"].fillna(0.0).to_numpy(dtype=np.float64) > 0.0
    return {
        "hard_action_5d": hard5,
        "s1_eod_ge60": eod60,
        "pol_any": hard5 | eod60,
    }


def compute_multi_horizon_mfe(
    trades_df: pd.DataFrame,
    dates: np.ndarray,
    nf_tickers: np.ndarray,
    ht: np.ndarray,
    ah: np.ndarray,
    ac_ff: np.ndarray,
    amt_yuan: np.ndarray,
    amt20_yi: np.ndarray,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    """Compute uniform market-calendar MFE_H, close_ret_H, and vol_x_60 using ticker lookup."""
    hs = horizons if horizons is not None else ALL_MFE_H
    if trades_df.empty:
        df = trades_df.copy()
        for h in hs:
            df[f"mfe_h_{h}"] = pd.Series(dtype=float)
            df[f"cl_ret_h_{h}"] = pd.Series(dtype=float)
        df["vol_x_60"] = pd.Series(dtype=float)
        df["avail_days"] = pd.Series(dtype=int)
        return df

    T = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(tk): j for j, tk in enumerate(nf_tickers)}

    mfe_cols = {h: [] for h in hs}
    cl_cols = {h: [] for h in hs}
    vx60_l, avail_l = [], []

    for row in trades_df.itertuples(index=False):
        ts = d2i[str(row.signal_date)]
        ent_t = d2i[str(row.entry_date)]
        j = t2j[str(row.ticker)]
        px_in = float(row.entry_adj_px)
        pre_amt = float(amt20_yi[ts, j]) * 1e8
        avail = int(T - ent_t)
        avail_l.append(avail)

        for h in hs:
            hi_t = min(T, ent_t + h)
            h_raw = ah[ent_t:hi_t, j]
            c_raw = ac_ff[ent_t:hi_t, j]
            ht_seg = ht[ent_t:hi_t, j]
            h_seg = np.where(ht_seg & np.isfinite(h_raw) & (h_raw > 0), h_raw, c_raw)
            pk = (float(np.nanmax(h_seg)) / px_in - 1.0) * 100.0 if np.isfinite(h_seg).any() else np.nan
            end_t = min(T - 1, ent_t + h - 1)
            cl_v = float(ac_ff[end_t, j])
            cl_r = (cl_v / px_in - 1.0) * 100.0 if (np.isfinite(cl_v) and cl_v > 0) else np.nan
            mfe_cols[h].append(round(pk, 2))
            cl_cols[h].append(round(cl_r, 2))

        hi60 = min(T, ent_t + 60)
        a_seg = amt_yuan[ent_t:hi60, j]
        vx60 = (float(np.nanmax(a_seg)) / max(pre_amt, 1.0)) if (np.isfinite(a_seg).any() and pre_amt > 0) else np.nan
        vx60_l.append(round(vx60, 2))

    df = trades_df.copy()
    for h in hs:
        df[f"mfe_h_{h}"] = mfe_cols[h]
        df[f"cl_ret_h_{h}"] = cl_cols[h]
    df["vol_x_60"] = vx60_l
    df["avail_days"] = avail_l
    return df


def attach_mfe_from_cache(trades_df: pd.DataFrame, nf_dir: Path = CACHE_NF_FULL, cutoff: str = CUTOFF_DATE) -> pd.DataFrame:
    """Load minimal NF arrays, compute multi-horizon MFE, and close mmaps immediately."""
    if trades_df.empty:
        return compute_multi_horizon_mfe(trades_df, np.array([]), np.array([]), np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0)))

    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, TUNE_START, side="left"))
    i1 = int(np.searchsorted(dates_all, cutoff, side="right"))
    dates = dates_all[i0:i1]
    nf_tks = np.load(nf_dir / "tickers.npy").astype(str)
    T, N = len(dates), len(nf_tks)
    sl = slice(i0, i1)

    ht_m = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
    ac_m = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    ah_m = np.load(nf_dir / "adj_high.npy", mmap_mode="r")
    amt_m = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
    a20_m = np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")

    t2j = {str(tk): j for j, tk in enumerate(nf_tks)}
    need_j = sorted({t2j[str(tk)] for tk in trades_df["ticker"].astype(str) if str(tk) in t2j})
    j_map = {j_orig: k for k, j_orig in enumerate(need_j)}

    ht_sub = np.array(ht_m[sl, need_j], dtype=bool)
    ac_raw = np.array(ac_m[sl, need_j], dtype=np.float32)
    ac_ff = pd.DataFrame(np.where(ht_sub & np.isfinite(ac_raw) & (ac_raw > 0), ac_raw, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    ah_sub = np.array(ah_m[sl, need_j], dtype=np.float32)
    amt_sub = np.array(amt_m[sl, need_j], dtype=np.float32)
    a20_sub = np.array(a20_m[sl, need_j], dtype=np.float32)

    for m in (ht_m, ac_m, ah_m, amt_m, a20_m):
        close_mm(m)

    sub_tks = np.array([nf_tks[j] for j in need_j], dtype=str)
    res = compute_multi_horizon_mfe(trades_df, dates, sub_tks, ht_sub, ah_sub, ac_ff, amt_sub, a20_sub)
    del ht_sub, ac_raw, ac_ff, ah_sub, amt_sub, a20_sub
    return res


def north_star_metrics(trades_df: pd.DataFrame, dates: np.ndarray, d_lo: str, d_hi: str) -> dict:
    """Compute unified Buwen North-Star metrics over [d_lo, d_hi] by signal_date."""
    d_arr = np.asarray(dates, dtype="<U10")
    n_days = int(((d_arr >= d_lo) & (d_arr <= d_hi)).sum())
    years = max(n_days / 242.0, 1e-6)

    empty = {
        "n_trades": 0,
        "mfe60_ge40_cnt": 0, "mfe60_ge40_pct": None,
        "mfe60_ge40_vol2x_cnt": 0, "mfe60_ge40_vol2x_pct": None,
        "mfe30_ge30_cnt": 0, "mfe30_ge30_pct": None,
        "mfe30_ge40_pct": None, "mfe20_ge30_pct": None, "mfe40_ge20_pct": None,
        "med_mfe60_pct": None, "mean_mfe60_pct": None, "max_mfe60_pct": None,
        "med_mfe30_pct": None, "mean_mfe30_pct": None,
        "mean_peak_held_pct": None, "med_peak_held_pct": None,
        "avg_hold_days": None, "med_hold_days": None,
        "daily_mfe60_vel_pct": None, "daily_held_peak_vel_pct": None,
        "daily_close_vel_pct": None,
        "flop20_lt5_cnt": 0, "flop20_lt5_pct": None,
        "annual_dragons_60d40": 0.0, "annual_dragons_60d40_2x": 0.0,
    }
    if trades_df.empty:
        return empty

    sub = trades_df[(trades_df["signal_date"] >= d_lo) & (trades_df["signal_date"] <= d_hi)]
    n = int(len(sub))
    if n == 0:
        return empty

    m20 = sub["mfe_h_20"].to_numpy(dtype=np.float64)
    m30 = sub["mfe_h_30"].to_numpy(dtype=np.float64)
    m40 = sub["mfe_h_40"].to_numpy(dtype=np.float64)
    m60 = sub["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = sub["vol_x_60"].to_numpy(dtype=np.float64)
    hd = sub["hold_days"].to_numpy(dtype=np.float64)
    avg_hd = float(np.mean(hd))

    c60 = m60 >= 40.0
    c60_2x = c60 & (vx60 >= 2.0)
    c30_30 = m30 >= 30.0
    c_flop = m20 < 5.0

    pk_col = "peak_held_pct" if "peak_held_pct" in sub.columns else None
    pk_arr = sub[pk_col].to_numpy(dtype=np.float64) if pk_col else None
    ret_col = "ret_pct" if "ret_pct" in sub.columns else ("ret" if "ret" in sub.columns else None)
    ret_arr = (sub["ret_pct"].to_numpy(dtype=np.float64) if "ret_pct" in sub.columns else sub["ret"].to_numpy(dtype=np.float64) * 100.0) if ret_col else None

    mean_m60 = float(np.mean(m60))
    mean_pk = float(np.mean(pk_arr)) if pk_arr is not None else mean_m60
    mean_ret = float(np.mean(ret_arr)) if ret_arr is not None else np.nan

    return {
        "n_trades": n,
        "mfe60_ge40_cnt": int(np.sum(c60)),
        "mfe60_ge40_pct": round(float(np.mean(c60) * 100.0), 2),
        "mfe60_ge40_vol2x_cnt": int(np.sum(c60_2x)),
        "mfe60_ge40_vol2x_pct": round(float(np.mean(c60_2x) * 100.0), 2),
        "mfe30_ge30_cnt": int(np.sum(c30_30)),
        "mfe30_ge30_pct": round(float(np.mean(c30_30) * 100.0), 2),
        "mfe30_ge40_pct": round(float(np.mean(m30 >= 40.0) * 100.0), 2),
        "mfe20_ge30_pct": round(float(np.mean(m20 >= 30.0) * 100.0), 2),
        "mfe40_ge20_pct": round(float(np.mean(m40 >= 20.0) * 100.0), 2),
        "med_mfe60_pct": round(float(np.median(m60)), 2),
        "mean_mfe60_pct": round(mean_m60, 2),
        "max_mfe60_pct": round(float(np.max(m60)), 2),
        "med_mfe30_pct": round(float(np.median(m30)), 2),
        "mean_mfe30_pct": round(float(np.mean(m30)), 2),
        "mean_peak_held_pct": round(mean_pk, 2) if pk_arr is not None else None,
        "med_peak_held_pct": round(float(np.median(pk_arr)), 2) if pk_arr is not None else None,
        "avg_hold_days": round(avg_hd, 1),
        "med_hold_days": round(float(np.median(hd)), 1),
        "daily_mfe60_vel_pct": round(mean_m60 / max(avg_hd, 1.0), 3),
        "daily_held_peak_vel_pct": round(mean_pk / max(avg_hd, 1.0), 3) if pk_arr is not None else None,
        "daily_close_vel_pct": round(mean_ret / max(avg_hd, 1.0), 3) if (ret_arr is not None and np.isfinite(mean_ret)) else None,
        "flop20_lt5_cnt": int(np.sum(c_flop)),
        "flop20_lt5_pct": round(float(np.mean(c_flop) * 100.0), 2),
        "annual_dragons_60d40": round(float(np.sum(c60)) / years, 2),
        "annual_dragons_60d40_2x": round(float(np.sum(c60_2x)) / years, 2),
    }


def make_comparison_row(meta: dict, trades_df: pd.DataFrame, dates: np.ndarray) -> dict:
    row = dict(meta)
    for pref, d_lo, d_hi in (
        ("is_21_24", TUNE_START, TUNE_END),
        ("oos_25_26", BLIND_START, CUTOFF_DATE),
        ("five_y_22_26", DISPLAY_5Y_START, CUTOFF_DATE),
    ):
        st = north_star_metrics(trades_df, dates, d_lo, d_hi)
        for k, v in st.items():
            row[f"{pref}_{k}"] = v
    return row


def run_static_audit(target_dir: Path = OUT_DIR) -> dict:
    """Zero-accounting / pure-price-volume static regex + AST import audit across all files in target_dir."""
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tok = (
        _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
        + _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
        + _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobZ86auY5oyv5bmF5omj5YiGfOa2qOWBnOaJo+WIhnzluILplIB855uu5qCH5Lu3fOS9juazouWKqHzmjK/luYXmg6nnvZo=")
        + _dec("cjIwIDw9IDAuMjV8cjUgPD0gMC4xMnx0dXJuIDw9IDAuMDE4fHR1cm4gPj0gMC4wNXxhbXAgPj0gMC4wNjV8cjEgPiAwLjA2NXxNQTIwID4gTUE2MHxtYTIwID4gbWE2MA==")
    )
    f_words_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2x8c3RkMjB8c3RkNjB8dm9sMjB8dm9sNjB8YW1wMjB8enRfMXk=")) + r")\b",
        re.IGNORECASE,
    )
    f_mod = _dec("eWZpbmFuY2V8YWtzaGFyZQ==")

    files_to_scan = sorted([p for p in target_dir.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md")])
    sp = target_dir / "summary.json"
    if sp.exists():
        sj0 = json.loads(sp.read_text(encoding="utf-8"))
        if "static_audit" in sj0:
            sj0.pop("static_audit")
            sp.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tok:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in f_mod):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {"files_scanned": [f.name for f in files_to_scan], "forbidden_hits_count": len(hits), "forbidden_hits": hits[:20], "passed": len(hits) == 0}
    if sp.exists():
        sj = json.loads(sp.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        sp.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    return audit_obj
