#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_v21_data.py
Read-only data loader extending S3DataEnv with SW3 fast-ignition ranks and adj_high
for S3 V2.1 Main-Trend Scorecard. Zero external APIs, SQLite mode=ro, RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V21_DIR = Path(__file__).resolve().parent
V2_DIR = V21_DIR.parent / "s3_maintrend_card"
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

import s3_v2_data as s3d  # noqa: E402


def _fill_trailing_sw3_day(
    nf_dir: Path, i0: int, t: int, sw3_row: np.ndarray, K3: int, unk3: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact PIT SW3 metrics from nf_dir for any trailing day beyond SW2_PARQ."""
    idx = i0 + t
    ht_mm = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
    tr_mm = np.load(nf_dir / "tradable_T.npy", mmap_mode="r")
    amt_mm = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
    a20_mm = np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")
    fmv_mm = np.load(nf_dir / "float_mv_yi.npy", mmap_mode="r")
    ac_mm = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    m20_mm = np.load(nf_dir / "ma20.npy", mmap_mode="r")
    r20_mm = np.load(nf_dir / "r20.npy", mmap_mode="r")
    r60_mm = np.load(nf_dir / "r60.npy", mmap_mode="r")
    sw3_mm = np.load(nf_dir / "sw3.npy", mmap_mode="r")

    ht_t = np.asarray(ht_mm[idx], dtype=bool)
    tr_t = np.asarray(tr_mm[idx], dtype=bool)
    a20_t = np.asarray(a20_mm[idx], dtype=np.float64)
    fmv_t = np.asarray(fmv_mm[idx], dtype=np.float64)
    ac_t = np.asarray(ac_mm[idx], dtype=np.float64)
    m20_t = np.asarray(m20_mm[idx], dtype=np.float64)
    r20_t = np.asarray(r20_mm[idx], dtype=np.float64)
    r60_t = np.asarray(r60_mm[idx], dtype=np.float64)

    iw0 = max(0, idx - 4)
    amt_5 = np.nan_to_num(np.array(amt_mm[iw0:idx + 1], dtype=np.float64), nan=0.0)
    ht_5 = np.array(ht_mm[iw0:idx + 1], dtype=bool) & np.array(tr_mm[iw0:idx + 1], dtype=bool)
    sw3_5 = np.array(sw3_mm[iw0:idx + 1], dtype=np.int32)
    sh5_mat = np.zeros((len(amt_5), K3), dtype=np.float64)
    for d_i in range(len(amt_5)):
        m_ok = ht_5[d_i] & (sw3_5[d_i] >= 0) & (sw3_5[d_i] != unk3) & (sw3_5[d_i] < K3)
        tot = float(amt_5[d_i, m_ok].sum())
        if tot > 1.0:
            np.add.at(sh5_mat[d_i], sw3_5[d_i, m_ok], amt_5[d_i, m_ok] / tot)
    sh5_out = sh5_mat.mean(axis=0).astype(np.float32)

    nliq_out = np.zeros(K3, dtype=np.float32)
    r20_out = np.full(K3, np.nan, dtype=np.float32)
    r60_out = np.full(K3, np.nan, dtype=np.float32)
    pab20_out = np.full(K3, np.nan, dtype=np.float32)

    ok_base = ht_t & tr_t & (sw3_row >= 0) & (sw3_row != unk3) & (sw3_row < K3)
    for ki in range(K3):
        js = np.flatnonzero(ok_base & (sw3_row == ki))
        if len(js) == 0:
            continue
        nliq_out[ki] = float(np.sum(np.isfinite(a20_t[js]) & (a20_t[js] >= 2.0)))
        ab20_m = np.isfinite(ac_t[js]) & np.isfinite(m20_t[js]) & (m20_t[js] > 0)
        if ab20_m.any():
            pab20_out[ki] = float(np.mean(ac_t[js][ab20_m] > m20_t[js][ab20_m]))
        if len(js) > 3:
            order = js[np.argsort(-np.nan_to_num(fmv_t[js], nan=-1.0), kind="mergesort")]
            js_ex = order[3:]
        else:
            js_ex = js
        v20 = r20_t[js_ex][np.isfinite(r20_t[js_ex])]
        v60 = r60_t[js_ex][np.isfinite(r60_t[js_ex])]
        if len(v20):
            r20_out[ki] = float(np.mean(v20))
        if len(v60):
            r60_out[ki] = float(np.mean(v60))

    for m in (ht_mm, tr_mm, amt_mm, a20_mm, fmv_mm, ac_mm, m20_mm, r20_mm, r60_mm, sw3_mm):
        s3d._close_mm(m)
    return nliq_out, sh5_out, r20_out, r60_out, pab20_out


class S3V21Env(s3d.S3DataEnv):
    """Extends S3DataEnv with adj_high, SW3 fast-ignition matrices, and V2.1 SW2/SW3 leadership."""

    def __init__(self, nf_dir: Path, extra_dir: Path, cutoff_date: str):
        super().__init__(nf_dir, extra_dir, cutoff_date)

        for k in ("adj_high", "sw3"):
            m = np.load(nf_dir / f"{k}.npy", mmap_mode="r")
            self.mm_handles.append(m)
            self.nf[k] = m[self.i0:self.i1]

        with open(s3d.SW_VOCAB_P, encoding="utf-8") as f:
            sw_vocab = json.load(f)
        self.sw3_names = list(sw_vocab["sw3"])
        self.K3 = len(self.sw3_names)
        self.unk3 = int(sw_vocab["unk3"])

        d2i = {str(d): i for i, d in enumerate(self.dates)}
        s3i = {str(nm): i for i, nm in enumerate(self.sw3_names)}

        self.k3_nliq = np.zeros((self.T, self.K3), dtype=np.float32)
        self.k3_sh5 = np.zeros((self.T, self.K3), dtype=np.float32)
        self.k3_r20 = np.full((self.T, self.K3), np.nan, dtype=np.float32)
        self.k3_r60 = np.full((self.T, self.K3), np.nan, dtype=np.float32)
        self.k3_pab20 = np.full((self.T, self.K3), np.nan, dtype=np.float32)

        sw3_df = pd.read_parquet(
            s3d.SW2_PARQ,
            columns=[
                "trade_date", "layer", "ind_name", "n_stocks_amt20_ge2y",
                "ind_amt_share_5d", "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d", "pct_above_ma20",
            ],
        )
        sw3_df["d"] = sw3_df["trade_date"].astype(str).str[:10]
        sw3_df = sw3_df[(sw3_df["layer"] == "SW3") & (sw3_df["d"] >= s3d.START_21) & (sw3_df["d"] <= cutoff_date)]
        seen_t3 = set()
        for r in sw3_df.itertuples(index=False):
            ti = d2i.get(str(r.d), -1)
            ki = s3i.get(str(r.ind_name), -1)
            if ti < 0 or ki < 0:
                continue
            seen_t3.add(ti)
            if pd.notna(r.n_stocks_amt20_ge2y):
                self.k3_nliq[ti, ki] = float(r.n_stocks_amt20_ge2y)
            if pd.notna(r.ind_amt_share_5d):
                self.k3_sh5[ti, ki] = float(r.ind_amt_share_5d)
            if pd.notna(r.ex_top3_ew_ret_20d):
                self.k3_r20[ti, ki] = float(r.ex_top3_ew_ret_20d)
            if pd.notna(r.ex_top3_ew_ret_60d):
                self.k3_r60[ti, ki] = float(r.ex_top3_ew_ret_60d)
            if pd.notna(r.pct_above_ma20):
                self.k3_pab20[ti, ki] = float(r.pct_above_ma20)
        del sw3_df

        for ti in range(self.T):
            if ti not in seen_t3:
                nl, s5, rr2, rr6, p2 = _fill_trailing_sw3_day(
                    nf_dir, self.i0, ti, np.asarray(self.nf["sw3"][ti]), self.K3, self.unk3
                )
                self.k3_nliq[ti] = nl
                self.k3_sh5[ti] = s5
                self.k3_r20[ti] = rr2
                self.k3_r60[ti] = rr6
                self.k3_pab20[ti] = p2

        # V2.1 Fast SW2 & SW3 capacity-qualified rank matrices (fixes Deadlock 3 lag!)
        self.sw2_rk20_fast = np.full((self.T, self.K2), 999, dtype=np.int16)
        self.sw2_rk60_fast = np.full((self.T, self.K2), 999, dtype=np.int16)
        self.sw2_v21_ok = np.zeros((self.T, self.K2), dtype=bool)
        self.sw3_rk20 = np.full((self.T, self.K3), 999, dtype=np.int16)
        self.sw3_v21_ok = np.zeros((self.T, self.K3), dtype=bool)

        for t in range(self.T):
            ok_f = (
                (self.k2_sh5[t] >= 0.010) & (self.k2_nliq[t] >= 8.0)
                & np.isfinite(self.k2_r20[t]) & np.isfinite(self.k2_r60[t])
            )
            for ki in np.flatnonzero(ok_f):
                p1 = self.k2_parent_s1[ki]
                if p1 < 0 or (self.sh1_5[t, p1] < 0.035 and self.k2_sh5[t, ki] < 0.020):
                    ok_f[ki] = False
            ks2 = np.flatnonzero(ok_f)
            if len(ks2):
                for rk, ki in enumerate(ks2[np.argsort(-self.k2_r20[t, ks2], kind="mergesort")], 1):
                    self.sw2_rk20_fast[t, ki] = rk
                for rk, ki in enumerate(ks2[np.argsort(-self.k2_r60[t, ks2], kind="mergesort")], 1):
                    self.sw2_rk60_fast[t, ki] = rk
                for ki in ks2:
                    rk20 = self.sw2_rk20_fast[t, ki]
                    pab = self.k2_pab20[t, ki]
                    r20 = self.k2_r20[t, ki]
                    r60 = self.k2_r60[t, ki]
                    if (
                        rk20 <= 5
                        and np.isfinite(pab) and pab >= 0.55
                        and r20 >= 0.03
                        and (r60 >= 0.05 or (rk20 <= 2 and pab >= 0.75))
                    ):
                        self.sw2_v21_ok[t, ki] = True

            ok_3 = (self.k3_sh5[t] >= 0.008) & (self.k3_nliq[t] >= 5.0) & np.isfinite(self.k3_r20[t])
            ks3 = np.flatnonzero(ok_3)
            if len(ks3):
                for rk, ki in enumerate(ks3[np.argsort(-self.k3_r20[t, ks3], kind="mergesort")], 1):
                    self.sw3_rk20[t, ki] = rk
                for ki in ks3:
                    rk3 = self.sw3_rk20[t, ki]
                    pab3 = self.k3_pab20[t, ki]
                    r20_3 = self.k3_r20[t, ki]
                    r60_3 = self.k3_r60[t, ki]
                    if (
                        rk3 <= 5
                        and np.isfinite(pab3) and pab3 >= 0.55
                        and r20_3 >= 0.05
                        and ((np.isfinite(r60_3) and r60_3 >= 0.05) or (rk3 <= 2 and pab3 >= 0.75))
                    ):
                        self.sw3_v21_ok[t, ki] = True

        # Pure 20cm board flag (300*/301*/688*, non-BJ)
        self.is_20cm = np.array(
            [str(c).startswith(("300", "301", "688")) for c in self.codes], dtype=bool
        ) & self.non_bj
        gc.collect()
