#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""lib_abn_limits.py — Zero-drift causal 10d100/30d200 space & trigger price calculator."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
DEVS_TEST = (0.93, 0.95, 0.97, 0.99, 1.00)


def compute_causal_abn_with_limits(
    df_in: pd.DataFrame,
    cal: list[str],
    idx_raw: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Exact replica of s44_rules_engine._calc_abn_and_px93_from_arrays + px_93/95/97/99/100."""
    df = df_in.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    n_all = len(df)
    d2i = {d: i for i, d in enumerate(cal)}
    imaps = {
        p2: np.array([float(idx_raw[sym].get(d, 0.0)) for d in cal], dtype=np.float64)
        for p2, sym in BENCH_MAP.items()
    }

    mi_all = np.array([d2i[d] for d in df["date"].to_numpy()], dtype=np.int32)
    c6_arr = df["code6"].to_numpy()
    p2_arr = df["code6"].str[:2].to_numpy()
    ac_all = df["adj_close"].fillna(0.0).to_numpy(dtype=np.float64)
    qf_all = df["qfq_factor"].fillna(1.0).to_numpy(dtype=np.float64)
    qf_all = np.where(qf_all > 0.0, qf_all, 1.0)
    ld_all = df["listed_days"].fillna(0.0).to_numpy(dtype=np.float64)

    same_stk = np.zeros(n_all, dtype=bool)
    same_stk[1:] = c6_arr[1:] == c6_arr[:-1]

    idx_val = np.zeros(n_all, dtype=np.float64)
    idx_step = np.ones(n_all, dtype=np.float64)
    for p2, iarr in imaps.items():
        mp = p2_arr == p2
        idx_val[mp] = iarr[mi_all[mp]]
        m = mp & same_stk & (mi_all >= 1)
        vc, vp = iarr[mi_all[m]], iarr[mi_all[m] - 1]
        idx_step[m] = np.where((vc > 0.0) & (vp > 0.0), vc / vp, 1.0)

    min10 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(1, 11):
        m = np.zeros(n_all, dtype=bool)
        m[k:] = c6_arr[k:] == c6_arr[:-k]
        sh = np.roll(ac_all, k)
        min10 = np.minimum(min10, np.where(m & (sh > 0.0), sh, np.inf))

    min30 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(1, 31):
        m = np.zeros(n_all, dtype=bool)
        m[k:] = c6_arr[k:] == c6_arr[:-k]
        sh = np.roll(ac_all, k)
        min30 = np.minimum(min30, np.where(m & (sh > 0.0), sh, np.inf))

    cand10 = (ac_all >= 1.45 * min10) & (min10 < np.inf)
    cand30 = (ac_all >= 2.25 * min30) & (min30 < np.inf)
    mi_gap = np.zeros(n_all, dtype=bool)
    mi_gap[1:] = same_stk[1:] & ((mi_all[1:] - mi_all[:-1]) > 1)
    bad_px = (ld_all <= 5.0) | (ac_all <= 0.0)
    bad_prev = np.zeros(n_all, dtype=bool)
    bad_prev[1:] = ac_all[:-1] <= 0.0
    need_chk = cand10 | cand30 | mi_gap | bad_px | bad_prev

    chg = np.flatnonzero(~same_stk)
    starts, ends = chg, np.append(chg[1:], n_all)
    chain_all = np.ones(n_all, dtype=np.float64)
    f10_post = np.zeros(n_all, dtype=np.int32)
    f30_post = np.zeros(n_all, dtype=np.int32)
    trig10_all = np.zeros(n_all, dtype=bool)
    trig30_all = np.zeros(n_all, dtype=bool)
    v10_all = np.full(n_all, np.nan, dtype=np.float64)
    v30_all = np.full(n_all, np.nan, dtype=np.float64)
    bad_row_all = np.zeros(n_all, dtype=bool)

    for st, en in zip(starts, ends):
        n = en - st
        if n < 2:
            f10_post[st:en] = st
            f30_post[st:en] = st
            continue
        ch = np.cumprod(idx_step[st:en])
        chain_all[st:en] = ch
        ac, ld, mi = ac_all[st:en], ld_all[st:en], mi_all[st:en]
        chk, c10, c30 = need_chk[st:en], cand10[st:en], cand30[st:en]
        f10 = f30 = 0
        f10_post[st] = f30_post[st] = st
        for t in range(1, n):
            if not chk[t]:
                f10_post[st + t] = st + f10
                f30_post[st + t] = st + f30
                continue
            if ld[t] <= 5.0 or ac[t] <= 0.0 or ac[t - 1] <= 0.0:
                f10 = f30 = t
                f10_post[st + t] = st + f10
                f30_post[st + t] = st + f30
                bad_row_all[st + t] = True
                continue
            if mi[t] - mi[t - 1] > 1:
                if t - 1 > f10:
                    f10 = t - 1
                if t - 1 > f30:
                    f30 = t - 1
            lo10 = f10 if f10 > t - 10 else t - 10
            if lo10 <= t - 1 and c10[t]:
                v10 = float(np.max((ac[t] / ac[lo10:t] - ch[t] / ch[lo10:t]) * 100.0))
                if v10 >= 100.0:
                    trig10_all[st + t] = True
                    v10_all[st + t] = v10
                    f10 = t
            lo30 = f30 if f30 > t - 30 else t - 30
            if lo30 <= t - 1 and c30[t]:
                v30 = float(np.max((ac[t] / ac[lo30:t] - ch[t] / ch[lo30:t]) * 100.0))
                if v30 >= 200.0:
                    trig30_all[st + t] = True
                    v30_all[st + t] = v30
                    f30 = t
            f10_post[st + t] = st + f10
            f30_post[st + t] = st + f30

    idx_vec = np.arange(n_all, dtype=np.int32)
    sp10 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(0, 10):
        b_idx = idx_vec - k
        valid = (b_idx >= f10_post) & (~bad_row_all) & same_stk & (ac_all > 0.0)
        b_safe = np.maximum(b_idx, 0)
        ac_b = np.where(valid, ac_all[b_safe], 1.0)
        ch_b = np.where(valid, chain_all[b_safe], 1.0)
        cand_sp = np.where(valid & (ac_b > 0.0) & (ch_b > 0.0), (ac_b / np.maximum(ac_all, 1e-12) * (1.0 + chain_all / ch_b) - 1.0) * 100.0, np.inf)
        sp10 = np.minimum(sp10, cand_sp)
    sp10 = np.where(trig10_all, 100.0 - v10_all, sp10)
    sp10 = np.where((~same_stk) | bad_row_all | (~np.isfinite(sp10)), 100.0, sp10)

    sp30 = np.full(n_all, np.inf, dtype=np.float64)
    for k in range(0, 30):
        b_idx = idx_vec - k
        valid = (b_idx >= f30_post) & (~bad_row_all) & same_stk & (ac_all > 0.0)
        b_safe = np.maximum(b_idx, 0)
        ac_b = np.where(valid, ac_all[b_safe], 1.0)
        ch_b = np.where(valid, chain_all[b_safe], 1.0)
        cand_sp = np.where(valid & (ac_b > 0.0) & (ch_b > 0.0), (ac_b / np.maximum(ac_all, 1e-12) * (2.0 + chain_all / ch_b) - 1.0) * 100.0, np.inf)
        sp30 = np.minimum(sp30, cand_sp)
    sp30 = np.where(trig30_all, 200.0 - v30_all, sp30)
    sp30 = np.where((~same_stk) | bad_row_all | (~np.isfinite(sp30)), 200.0, sp30)

    out_cols: dict[str, Any] = {
        "date": df["date"].to_numpy(),
        "code6": c6_arr,
        "sp10": sp10,
        "sp30": sp30,
        "trig10": trig10_all,
        "trig30": trig30_all,
        "qf_sig": qf_all,
    }
    has_hist = same_stk & (idx_val > 0.0)
    for dev in DEVS_TEST:
        tag = int(round(dev * 100))
        d30 = 1.0 + dev
        bp10 = np.full(n_all, 99999.0, dtype=np.float64)
        for k in range(0, 10):
            b_idx = idx_vec - k
            valid = has_hist & (b_idx >= f10_post)
            b_safe = np.maximum(b_idx, 0)
            bi = np.where(valid, idx_val[b_safe], 0.0)
            bc = np.where(valid, ac_all[b_safe] * qf_all, 0.0)
            ok_v = valid & (bi > 0.0) & (bc > 0.0)
            cand = np.where(ok_v, bc * (dev + idx_val / np.maximum(bi, 1e-12)), 99999.0)
            bp10 = np.minimum(bp10, cand)
        bp30 = np.full(n_all, 99999.0, dtype=np.float64)
        for k in range(0, 30):
            b_idx = idx_vec - k
            valid = has_hist & (b_idx >= f30_post)
            b_safe = np.maximum(b_idx, 0)
            bi = np.where(valid, idx_val[b_safe], 0.0)
            bc = np.where(valid, ac_all[b_safe] * qf_all, 0.0)
            ok_v = valid & (bi > 0.0) & (bc > 0.0)
            cand = np.where(ok_v, bc * (d30 + idx_val / np.maximum(bi, 1e-12)), 99999.0)
            bp30 = np.minimum(bp30, cand)
        out_cols[f"px10_{tag}"] = bp10
        out_cols[f"px_{tag}"] = np.minimum(bp10, bp30)
    return pd.DataFrame(out_cols)
