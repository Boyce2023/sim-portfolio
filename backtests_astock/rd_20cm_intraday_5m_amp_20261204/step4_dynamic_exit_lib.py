#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_dynamic_exit_lib.py — Strictly causal intraday 5m exit simulator (ZT-ride + VWAP profit-lock + stop-loss)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_dynamic_exits(
    df: pd.DataFrame,
    bars_5m_map: dict[tuple[str, str], np.ndarray],
    truth_df: pd.DataFrame,
    base_hold_days: int = 1,
    max_hold_days: int = 5,
    sl_thr: float = -0.06,
    surge_thr: float = 0.08,
    vwap_buf: float = 0.005,
) -> tuple[np.ndarray, list[str]]:
    """Simulate causal 5m dynamic exit starting T+1 for each row in df."""
    t20 = truth_df[truth_df["is_20cm"]].sort_values(["c6", "dt"], kind="mergesort").copy()
    dts_all = sorted(truth_df["dt"].unique().tolist())
    d2idx_g = {d: i for i, d in enumerate(dts_all)}

    by_c: dict[str, tuple[list[str], dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in t20.groupby("c6", sort=False):
        ds = grp["dt"].tolist()
        by_c[c6] = (
            ds, {d: i for i, d in enumerate(ds)},
            grp["open"].to_numpy(np.float64),
            grp["adj_c"].to_numpy(np.float64),
            grp["adjf"].to_numpy(np.float64),
            grp["pre_c"].to_numpy(np.float64),
            grp["is_zt"].fillna(False).to_numpy(bool),
            grp["is_dt_exact"].fillna(False).to_numpy(bool),
        )

    rets = np.full(len(df), np.nan, dtype=np.float64)
    ex_dts = [""] * len(df)

    for i, r in enumerate(df.itertuples(index=False)):
        c_pack = by_c.get(r.c6)
        if c_pack is None:
            continue
        ds, d2i, opens, acs, adjfs, precs, zts, dts_f = c_pack
        idx_t = d2i.get(r.dt)
        if idx_t is None or idx_t + 1 >= len(ds):
            continue
        g_t = d2idx_g.get(r.dt, -1)
        if g_t < 0 or (d2idx_g.get(ds[idx_t + 1], -1) - g_t) > 5:
            continue

        buy_ao = float(r.buy_ao)
        peak_ret = float(r.ret_t0_max) if hasattr(r, "ret_t0_max") else 0.0
        sold = False

        for k in range(1, max_hold_days + 1):
            ei = idx_t + k
            if ei >= len(ds):
                break
            d_k = ds[ei]
            d_open = float(opens[ei])
            adjf_k = float(adjfs[ei])
            pre_k = float(precs[ei])
            zt_px = np.floor(pre_k * 1.20 * 100.0 + 0.5) / 100.0
            dt_px = np.floor(pre_k * 0.80 * 100.0 + 0.5) / 100.0

            arr = bars_5m_map.get((r.c6, d_k))
            if arr is not None and len(arr) >= 2 and d_open > 0:
                if arr[0, 1] > 0 and abs(arr[0, 1] / d_open - 1.0) > 0.02:
                    sc = d_open / arr[0, 1]
                    arr = arr.copy()
                    arr[:, 1:5] *= sc
                    arr[:, 6] *= sc  # keep amount consistent with rescaled price if needed
                cum_vol = 0.0
                cum_amt = 0.0
                for b in range(len(arr) - 1):
                    b_hi = float(arr[b, 2])
                    b_cl = float(arr[b, 4])
                    b_vol = float(arr[b, 5])
                    b_amt = float(arr[b, 6])
                    cum_vol += b_vol
                    cum_amt += b_amt
                    vwap_b = (cum_amt / cum_vol) if cum_vol > 0 else b_cl
                    peak_ret = max(peak_ret, (b_hi * adjf_k) / buy_ao - 1.0)
                    cur_ret = (b_cl * adjf_k) / buy_ao - 1.0

                    not_zt = b_cl < (zt_px - 0.011)
                    hit_sl = (cur_ret <= sl_thr) and not_zt
                    hit_vwap_lock = (peak_ret >= surge_thr) and not_zt and (b_cl < vwap_b * (1.0 - vwap_buf))

                    if hit_sl or hit_vwap_lock:
                        nxt_open = float(arr[b + 1, 1])
                        nxt_hi = float(arr[b + 1, 2])
                        # Cannot sell if next 5m bar is locked at limit-down
                        if nxt_hi > dt_px + 0.011 or nxt_open > dt_px + 0.011:
                            rets[i] = (nxt_open * adjf_k) / buy_ao - 1.0
                            ex_dts[i] = d_k
                            sold = True
                            break
                if sold:
                    break

            # End-of-day check on day T+k
            is_zt_k = bool(zts[ei])
            is_dt_k = bool(dts_f[ei])
            if k < base_hold_days:
                continue
            if is_zt_k and k < max_hold_days:
                # Limit-up sealed at close -> ride to next day!
                continue
            # Defer if locked limit-down at close
            while ei + 1 < len(ds) and dts_f[ei]:
                ei += 1
            rets[i] = float(acs[ei] / buy_ao - 1.0)
            ex_dts[i] = ds[ei]
            sold = True
            break

        if not sold:
            ei = min(idx_t + max_hold_days, len(ds) - 1)
            while ei + 1 < len(ds) and dts_f[ei]:
                ei += 1
            rets[i] = float(acs[ei] / buy_ao - 1.0)
            ex_dts[i] = ds[ei]

    return rets, ex_dts
