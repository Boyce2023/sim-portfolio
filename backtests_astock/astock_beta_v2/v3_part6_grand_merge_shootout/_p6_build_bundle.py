#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_build_bundle.py
Subprocess worker: takes the union of candidate tickers across S1/S2/S3 signal parquets,
slices ONLY those M candidate columns from NF base cache into a compact sim_bundle.npz (~20 MB),
and enriches every signal parquet with uniform causal entry_px, gap_pct, buyable_next, mfe20/30/40/60, vx60.
Peak RSS < 1.0 GB so downstream merge simulation runs in < 300 MB.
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _p6_common as p6  # noqa: E402

SIG_FILES = [
    ("S1", "s1_v3_sigs.parquet"),
    ("S1", "s1_v21_sigs.parquet"),
    ("S2", "s2_rot2_sigs.parquet"),
    ("S2", "s2_rot1_sigs.parquet"),
    ("S2", "s2_v21_sigs.parquet"),
    ("S3", "s3_b_sigs.parquet"),
    ("S3", "s3_a_sigs.parquet"),
    ("S3", "s3_c_sigs.parquet"),
    ("S3", "s3_v21_sigs.parquet"),
]


def build_bundle(sig_dir: Path, cutoff_date: str, use_trunc: bool) -> None:
    t0 = time.time()
    nf_dir = p6.CACHE_NF_TRUNC if use_trunc else p6.CACHE_NF_FULL

    all_tks: set[str] = set()
    dfs: dict[str, pd.DataFrame] = {}
    for _, fn in SIG_FILES:
        p = sig_dir / fn
        df = pd.read_parquet(p)
        dfs[fn] = df
        if not df.empty:
            all_tks.update(df["ticker"].astype(str).tolist())

    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, p6.TUNE_START, side="left"))
    i1 = int(np.searchsorted(dates_all, cutoff_date, side="right"))
    dates = dates_all[i0:i1]
    T = len(dates)
    assert str(dates[-1]) == cutoff_date, f"Cutoff mismatch: {dates[-1]} != {cutoff_date}"
    sl = slice(i0, i1)

    nf_tks = np.load(nf_dir / "tickers.npy").astype(str)
    nf_codes = np.load(nf_dir / "codes.npy").astype(str)
    t2j = {tk: j for j, tk in enumerate(nf_tks)}

    sel_tks = sorted([tk for tk in all_tks if tk in t2j])
    need_j = np.array([t2j[tk] for tk in sel_tks], dtype=np.int32)
    M = len(need_j)
    tk2m = {tk: m for m, tk in enumerate(sel_tks)}
    codes_sub = np.array([str(nf_codes[j]).zfill(6) for j in need_j], dtype=str)

    def _slice(name: str, dtype):
        mm = np.load(nf_dir / f"{name}.npy", mmap_mode="r")
        arr = np.array(mm[sl, need_j], dtype=dtype)
        p6.close_mm(mm)
        return arr

    ht = _slice("has_trade", bool)
    buy_d = _slice("buyable_day", bool)
    sell_d = _slice("sellable_day", bool)
    gov = _slice("gov_block", bool)
    ao = _slice("adj_open", np.float32)
    ac_raw = _slice("adj_close", np.float32)
    ah = _slice("adj_high", np.float32)
    pac = _slice("prev_adj_close", np.float32)
    amt_y = _slice("amount_yuan", np.float32)
    a20 = _slice("amt20_yi", np.float32)
    ma20 = _slice("ma20", np.float32)
    ma20_sl5 = _slice("ma20_slope5", np.float32)
    r1 = _slice("r1", np.float32)
    r20 = _slice("r20", np.float32)
    amtr20 = _slice("amt_ratio20", np.float32)
    upsh1 = _slice("upsh_1d", np.float32)
    ret_lag = _slice("retail_lag_pct", np.float32)
    xq_5v60 = _slice("xq_surge_5v60", np.float32)
    sw2_sub = _slice("sw2", np.int32)

    ac_ff = pd.DataFrame(np.where(ht & np.isfinite(ac_raw) & (ac_raw > 0), ac_raw, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    del ac_raw

    last_idx = np.full(M, -1, dtype=np.int32)
    for m in range(M):
        nz = np.flatnonzero(ht[:, m])
        if len(nz) > 0:
            last_idx[m] = int(nz[-1])

    # Align S1 exit flags (climax_cond, gov_mat) to sel_tks
    s1z = np.load(sig_dir / "s1_exit_flags.npz")
    s1_tk_map = {str(tk): k for k, tk in enumerate(s1z["tk_list"])}
    s1_climax = np.zeros((T, M), dtype=bool)
    s1_gov = gov.copy()
    for m, tk in enumerate(sel_tks):
        if tk in s1_tk_map:
            k = s1_tk_map[tk]
            s1_climax[:, m] = s1z["climax_cond"][:, k]
            s1_gov[:, m] = s1z["gov_mat"][:, k]
    s1z.close()

    # Align S3 exit arrays (g1b, s3_xq_surge, s3_xq_cnt5) to sel_tks
    s3z = np.load(sig_dir / "s3_exit_arrays.npz")
    g1b = np.array(s3z["g1b"], dtype=bool)
    s3_tk_map = {str(tk): k for k, tk in enumerate(s3z["tk_list"])}
    s3_xq_surge = np.full((T, M), np.nan, dtype=np.float32)
    s3_xq_cnt5 = np.full((T, M), np.nan, dtype=np.float32)
    for m, tk in enumerate(sel_tks):
        if tk in s3_tk_map:
            k = s3_tk_map[tk]
            s3_xq_surge[:, m] = s3z["s3_xq_surge"][:, k]
            s3_xq_cnt5[:, m] = s3z["s3_xq_cnt5"][:, k]
    s3z.close()

    # Macro from S2
    s2z = np.load(sig_dir / "s2_macro.npz")
    g1c = np.array(s2z["g1c"], dtype=bool)
    rebound_ok = np.array(s2z["rebound_ok"], dtype=bool)
    c3o = np.array(s2z["c3o"], dtype=np.float64)
    c3c = np.array(s2z["c3c"], dtype=np.float64)
    s2z.close()

    # Enrich each signal parquet with entry_px, gap_pct, buyable_next, mfe20/30/40/60, vx60, and m_idx
    for strat_fam, fn in SIG_FILES:
        df = dfs[fn]
        if df.empty:
            continue
        m_arr = np.array([tk2m[str(tk)] for tk in df["ticker"]], dtype=np.int32)
        ts_arr = df["ts"].to_numpy(dtype=np.int32)
        ent_arr = ts_arr + 1
        r20_arr = df["r20"].to_numpy(dtype=np.float64)

        buy_ok_l, ent_px_l, gap_l, ent_ds_l = [], [], [], []
        m20_l, m30_l, m40_l, m60_l, vx60_l = [], [], [], [], []
        for ts, ent_t, m, r20v in zip(ts_arr, ent_arr, m_arr, r20_arr):
            if ent_t >= T:
                buy_ok_l.append(False); ent_px_l.append(np.nan); gap_l.append(np.nan); ent_ds_l.append("")
                m20_l.append(np.nan); m30_l.append(np.nan); m40_l.append(np.nan); m60_l.append(np.nan); vx60_l.append(np.nan)
                continue
            ent_ds_l.append(str(dates[ent_t]))
            ok_b = bool(ht[ent_t, m] and buy_d[ent_t, m] and np.isfinite(ao[ent_t, m]) and ao[ent_t, m] > 0)
            px_e = float(ao[ent_t, m]) if (np.isfinite(ao[ent_t, m]) and ao[ent_t, m] > 0) else np.nan
            ref_px = float(ac_ff[ts, m]) if strat_fam in ("S1", "S3") else float(pac[ent_t, m])
            if np.isfinite(px_e) and np.isfinite(ref_px) and ref_px > 0:
                gap = px_e / ref_px - 1.0
                gap_ok = not (gap > 0.08 or (r20v > 0.0 and gap > 0.05))
            else:
                gap = np.nan
                gap_ok = False
            buy_ok_l.append(bool(ok_b and gap_ok))
            ent_px_l.append(px_e)
            gap_l.append(round(gap * 100.0, 2) if np.isfinite(gap) else np.nan)

            if np.isfinite(px_e) and px_e > 0:
                pre_amt = float(a20[ts, m]) * 1e8
                vals = {}
                for h in (20, 30, 40, 60):
                    hi_t = min(T, ent_t + h)
                    h_seg = np.where(ht[ent_t:hi_t, m] & np.isfinite(ah[ent_t:hi_t, m]) & (ah[ent_t:hi_t, m] > 0), ah[ent_t:hi_t, m], ac_ff[ent_t:hi_t, m])
                    pk = (float(np.nanmax(h_seg)) / px_e - 1.0) * 100.0 if np.isfinite(h_seg).any() else np.nan
                    vals[h] = round(pk, 2)
                hi60 = min(T, ent_t + 60)
                a_seg = amt_y[ent_t:hi60, m]
                vx = float(np.nanmax(a_seg)) / max(pre_amt, 1.0) if (np.isfinite(a_seg).any() and pre_amt > 0) else np.nan
                m20_l.append(vals[20]); m30_l.append(vals[30]); m40_l.append(vals[40]); m60_l.append(vals[60])
                vx60_l.append(round(vx, 2))
            else:
                m20_l.append(np.nan); m30_l.append(np.nan); m40_l.append(np.nan); m60_l.append(np.nan); vx60_l.append(np.nan)

        df["m_idx"] = m_arr
        df["entry_date"] = ent_ds_l
        df["entry_px"] = ent_px_l
        df["gap_pct"] = gap_l
        df["buyable_next"] = buy_ok_l
        df["mfe20"] = m20_l
        df["mfe30"] = m30_l
        df["mfe40"] = m40_l
        df["mfe60"] = m60_l
        df["vx60"] = vx60_l
        df.to_parquet(sig_dir / fn, index=False)

    np.savez_compressed(
        sig_dir / "sim_bundle.npz",
        dates=dates, tickers=np.array(sel_tks, dtype=str), codes=codes_sub, last_idx=last_idx,
        ht=ht, buy_d=buy_d, sell_d=sell_d, gov=gov, ao=ao, ac_ff=ac_ff, ah=ah, pac=pac,
        amt_y=amt_y, a20=a20, ma20=ma20, ma20_sl5=ma20_sl5, r1=r1, r20=r20,
        amtr20=amtr20, upsh1=upsh1, ret_lag=ret_lag, xq_5v60=xq_5v60,
        s1_climax=s1_climax, s1_gov=s1_gov,
        g1b=g1b, s3_xq_surge=s3_xq_surge, s3_xq_cnt5=s3_xq_cnt5,
        g1c=g1c, rebound_ok=rebound_ok, c3o=c3o, c3c=c3c,
    )
    gc.collect()
    rss = p6.rss_mb()
    assert rss < 1800.0, f"Build bundle RSS exceeded 1.8 GB: {rss}"
    meta = {"worker": "bundle", "cutoff_date": cutoff_date, "T": T, "M_cand_tks": M, "rss_mb": rss, "sec": round(time.time() - t0, 1)}
    (sig_dir / "bundle_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"[Build Bundle] {meta}", flush=True)


if __name__ == "__main__":
    build_bundle(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1")
