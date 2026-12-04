#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_prep_step2_pools.py — Build strictly <=2025-06-30 IS+VAL causal forward-return targets (<1350 MB RSS)."""
from __future__ import annotations

import gc
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w7a_common import CACHE_DIR, VAL_HI, W2B_DIR, W3B_DIR, W6A_DIR, W6B_DIR, assert_no_fwd, rss_mb
from _w7a_policy_amp import load_causal_policy_context, score_policy_amplifier_for_df


def _compute_causal_fwd(dates: np.ndarray, d2i: dict[str, int], c2m: dict[str, int], ao: np.ndarray, ht: np.ndarray, sig_dates: np.ndarray, codes: np.ndarray, buy_h: int = 1, horizons: tuple[int, ...] = (5, 10, 15)) -> dict[str, np.ndarray]:
    T, M = ao.shape
    n = len(sig_dates)
    out = {f"fwd_{h}d": np.full(n, np.nan, dtype=np.float32) for h in horizons}
    for i in range(n):
        st = d2i.get(str(sig_dates[i])[:10], -1)
        m = c2m.get(str(codes[i]).zfill(6), -1)
        et = st + buy_h
        if st < 0 or m < 0 or et >= T - 1 or not ht[et, m]:
            continue
        pin = float(ao[et, m])
        if not np.isfinite(pin) or pin <= 0:
            continue
        for h in horizons:
            xt = min(et + h, T - 1)
            while xt < T - 1 and (not ht[xt, m] or not np.isfinite(ao[xt, m]) or ao[xt, m] <= 0):
                xt += 1
            if xt > et and ht[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0:
                out[f"fwd_{h}d"][i] = float(ao[xt, m] / pin - 1.0 - 0.003)
    return out


def main() -> None:
    with open("/tmp/w3b_tmp/w3b_px_hub_2026-12-02.pkl", "rb") as f:
        hub = pickle.load(f)
    dates, d2i, c2m, ao, ht = hub["dates"], hub["d2i"], hub["c2m"], hub["ao"], hub["ht"]
    # Market EW 20d return for bull/bear slicing inside IS
    ret1 = np.where(ht[1:] & ht[:-1] & (hub["ac_ff"][:-1] > 0), hub["ac_ff"][1:] / np.maximum(hub["ac_ff"][:-1], 1e-6) - 1.0, np.nan)
    ew_r1 = np.concatenate([[0.0], np.nanmean(ret1, axis=1)])
    ew_idx = np.cumprod(1.0 + np.nan_to_num(ew_r1, nan=0.0))
    ew_ma20 = pd.Series(ew_idx).rolling(20, min_periods=5).mean().to_numpy()
    mkt_bull = ew_idx >= ew_ma20
    del hub, ret1, ew_r1, ew_idx, ew_ma20
    gc.collect()

    pol_ctx = load_causal_policy_context(dates, cutoff=VAL_HI)
    bull_map = {str(d): bool(b) for d, b in zip(dates, mkt_bull) if str(d) <= VAL_HI}

    # 1. S1..S4 causal targets + policy amp
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(W2B_DIR / f"_cache/pool_{fam.lower()}_isval.parquet")
        assert_no_fwd(df)
        df = df[df["date"].astype(str) <= VAL_HI].reset_index(drop=True)
        fw = _compute_causal_fwd(dates, d2i, c2m, ao, ht, df["date"].to_numpy(), df["ticker"].astype(str).str[:6].to_numpy(), buy_h=1)
        pa_df = score_policy_amplifier_for_df(df, pol_ctx, date_col="date", sector_col="sw2")
        tgt = pd.DataFrame({"date": df["date"].astype(str), "code": df["ticker"].astype(str).str[:6].str.zfill(6),
                            "is_bull": df["date"].astype(str).map(lambda d: bull_map.get(d, True))})
        for k, v in fw.items():
            tgt[k] = v
        for c in pa_df.columns:
            tgt[c] = pa_df[c].to_numpy(np.float32)
        tgt.to_parquet(CACHE_DIR / f"step2_tgt_{fam.lower()}.parquet", index=False)
        del df, fw, pa_df, tgt
        gc.collect()

    # 2. ERBO & CM20 (compute directly from their f_ao_* columns -> fast!)
    for kind in ("erbo", "20cm"):
        df = pd.concat([
            pd.read_parquet(W3B_DIR / f"_cache/pool_{kind}_is.parquet", columns=["sig_date", "code", "f_ht_1", "f_ao_1", "f_ht_6", "f_ao_6", "f_ht_11", "f_ao_11", "f_ht_14", "f_ao_14"]),
            pd.read_parquet(W3B_DIR / f"_cache/pool_{kind}_val.parquet", columns=["sig_date", "code", "f_ht_1", "f_ao_1", "f_ht_6", "f_ao_6", "f_ht_11", "f_ao_11", "f_ht_14", "f_ao_14"]),
        ], ignore_index=True)
        df = df[df["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
        ok_in = (df["f_ht_1"] == 1) & (df["f_ao_1"] > 0)
        pin = df["f_ao_1"].to_numpy(np.float64)
        pa_df = score_policy_amplifier_for_df(df, pol_ctx, date_col="sig_date", sector_col="sw2")
        tgt = pd.DataFrame({
            "sig_date": df["sig_date"].astype(str), "code": df["code"].astype(str).str.zfill(6),
            "is_bull": df["sig_date"].astype(str).map(lambda d: bull_map.get(d, True)),
            "fwd_5d": np.where(ok_in & (df["f_ht_6"] == 1) & (df["f_ao_6"] > 0), df["f_ao_6"] / np.maximum(pin, 1e-6) - 1.003, np.nan).astype(np.float32),
            "fwd_10d": np.where(ok_in & (df["f_ht_11"] == 1) & (df["f_ao_11"] > 0), df["f_ao_11"] / np.maximum(pin, 1e-6) - 1.003, np.nan).astype(np.float32),
            "fwd_15d": np.where(ok_in & (df["f_ht_14"] == 1) & (df["f_ao_14"] > 0), df["f_ao_14"] / np.maximum(pin, 1e-6) - 1.003, np.nan).astype(np.float32),
        })
        for c in pa_df.columns:
            tgt[c] = pa_df[c].to_numpy(np.float32)
        tgt.to_parquet(CACHE_DIR / f"step2_tgt_{kind}.parquet", index=False)
        del df, pa_df, tgt
        gc.collect()

    # 3. W6A Spiral (use ao, ht directly; for missing tickers fall back to exec_cube_2026-12-02.npz)
    p6a = pd.read_parquet(W6A_DIR / "_cache/pool_w6_isval.parquet", columns=["date", "code6"])
    p6a = p6a[p6a["date"].astype(str) <= VAL_HI].reset_index(drop=True)
    fw6a = _compute_causal_fwd(dates, d2i, c2m, ao, ht, p6a["date"].to_numpy(), p6a["code6"].to_numpy(), buy_h=1)
    # Fill any missing W6A codes from exec_cube
    miss_m = np.isnan(fw6a["fwd_5d"])
    if miss_m.any() and (W6A_DIR / "_cache/exec_cube_2026-12-02.npz").exists():
        npz = np.load(W6A_DIR / "_cache/exec_cube_2026-12-02.npz", allow_pickle=False)
        cd2i = {str(d): i for i, d in enumerate(npz["cal"])}
        cc2j = {str(c).zfill(6): j for j, c in enumerate(npz["codes"])}
        fw_fill = _compute_causal_fwd(npz["cal"], cd2i, cc2j, npz["ao"], npz["ht"], p6a["date"].to_numpy()[miss_m], p6a["code6"].to_numpy()[miss_m], buy_h=1)
        for k in fw6a:
            fw6a[k][miss_m] = fw_fill[k]
        npz.close()
    pa6a = score_policy_amplifier_for_df(p6a, pol_ctx, date_col="date", sector_col="sw2")
    t6a = pd.DataFrame({"date": p6a["date"].astype(str), "code6": p6a["code6"].astype(str).str.zfill(6),
                        "is_bull": p6a["date"].astype(str).map(lambda d: bull_map.get(d, True))})
    for k, v in fw6a.items():
        t6a[k] = v
    for c in pa6a.columns:
        t6a[c] = pa6a[c].to_numpy(np.float32)
    t6a.to_parquet(CACHE_DIR / "step2_tgt_w6a.parquet", index=False)
    del p6a, fw6a, pa6a, t6a
    gc.collect()

    # 4. W6B FirstBoard (from fwd_isval.parquet Mode B buy_h=2)
    f6b = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet", columns=["sig_date", "code6", "f_ht_2", "f_ao_2", "f_ht_7", "f_ao_7", "f_ht_12", "f_ao_12", "f_ht_14", "f_ao_14"])
    p6b_k = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet", columns=["sig_date", "code6", "best_sub_id"])
    f6b = f6b[f6b["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
    p6b_k = p6b_k[p6b_k["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
    ok2 = (f6b["f_ht_2"] == 1) & (f6b["f_ao_2"] > 0)
    pin2 = f6b["f_ao_2"].to_numpy(np.float64)
    pa6b = score_policy_amplifier_for_df(p6b_k, pol_ctx, date_col="sig_date", sector_col="best_sub_id")
    t6b = pd.DataFrame({
        "sig_date": f6b["sig_date"].astype(str), "code6": f6b["code6"].astype(str).str.zfill(6),
        "is_bull": f6b["sig_date"].astype(str).map(lambda d: bull_map.get(d, True)),
        "fwd_5d": np.where(ok2 & (f6b["f_ht_7"] == 1) & (f6b["f_ao_7"] > 0), f6b["f_ao_7"] / np.maximum(pin2, 1e-6) - 1.003, np.nan).astype(np.float32),
        "fwd_10d": np.where(ok2 & (f6b["f_ht_12"] == 1) & (f6b["f_ao_12"] > 0), f6b["f_ao_12"] / np.maximum(pin2, 1e-6) - 1.003, np.nan).astype(np.float32),
        "fwd_15d": np.where(ok2 & (f6b["f_ht_14"] == 1) & (f6b["f_ao_14"] > 0), f6b["f_ao_14"] / np.maximum(pin2, 1e-6) - 1.003, np.nan).astype(np.float32),
    })
    for c in pa6b.columns:
        t6b[c] = pa6b[c].to_numpy(np.float32)
    t6b.to_parquet(CACHE_DIR / "step2_tgt_w6b.parquet", index=False)
    print(f"[_w7a_prep_step2_pools] all 8 targets saved | Peak RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


if __name__ == "__main__":
    main()
