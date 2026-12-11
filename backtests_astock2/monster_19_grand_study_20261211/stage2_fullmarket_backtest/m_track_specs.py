#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m_track_specs.py — Frozen Track A / B / C definitions with joint parameter perturbation support."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from typing import Any
import numpy as np
import pandas as pd

from m_pit_hub import load_name_and_sw2_maps, query_tox_t1_0925


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    xv = np.asarray(x, dtype=np.float64)
    out = np.interp(np.where(np.isfinite(xv), xv, xp[0]), xp, fp)
    return np.where(np.isfinite(xv), out, fp[0])


DEFAULT_FROZEN_SPECS: dict[str, dict[str, Any]] = {
    "TrackA": {
        "name": "M_WAVE1_RIDE_EARLY", "mode": "EARLY", "exit_mode": "THICK_20_10_H30", "thr": 114.0,
        "rfm_cap": 40.0, "fc_cap": 0.70, "pos60_cap": 0.75, "gap_lo": -2.5, "gap_hi": 4.5,
        "w": {"rfm": 1.0, "fc": 1.0, "pos60": 1.0, "dm10": 1.0, "st": 1.0, "is20": 14.0, "rturn": 1.0, "pavm": 1.0, "lasa": 1.0, "sw4": 1.0, "gap": 1.0},
    },
    "TrackB": {
        "name": "M_WAVE2_REIGNITE_SHRINK_DIP", "mode": "SHRINK_DIP", "exit_mode": "WAVE_MA10_H25", "thr": 125.0,
        "rfm_cap": 45.0, "fc_cap": 0.70, "avpk_cap": 0.40, "dm20_floor": -0.02, "r1_cap": 0.02, "gap_lo": -2.0, "gap_hi": 2.5,
        "w": {"rfm": 1.0, "fc": 1.0, "avpk": 1.0, "rturn": 1.0, "abps": 1.0, "dm10": 1.0, "dhi": 1.0, "dd20": 1.0, "mr20": 1.0, "mkt_r": 1.0, "sw4": 1.0, "r1": 1.0},
    },
    "TrackC": {
        "name": "M_TREND_ALL_1ST", "mode": "ALL_1ST", "exit_mode": "THICK_20_10_H30", "thr": 107.0,
        "rfm_cap": 35.0, "fc_cap": 0.70, "pavm_cap": 1.5, "gap_lo": -2.0, "gap_hi": 4.5,
        "w": {"rfm": 1.0, "fc": 1.0, "rturn": 1.0, "abps": 1.0, "dm60": 1.0, "mzt": 1.0, "pavm": 1.0, "r1": 1.0, "mkt_r": 1.0},
    },
}


def build_df_from_mask(px: dict[str, Any], pit: dict[str, Any], mask: np.ndarray, i_end: int, cutoff: str) -> pd.DataFrame:
    ti, jj = np.nonzero(mask[: i_end - 1])
    dates = px["dates"]
    ent_t = ti + 1
    ds_sig, ds_buy, c6 = dates[ti], dates[ent_t], px["codes"][jj]
    tox = query_tox_t1_0925(ds_buy, c6, cutoff)
    ok = (tox == 0)
    ti, jj, ent_t, ds_sig, ds_buy, c6 = ti[ok], jj[ok], ent_t[ok], ds_sig[ok], ds_buy[ok], c6[ok]
    c6_name, c6_sw2 = load_name_and_sw2_maps(cutoff)
    tech = px["tech"]
    return pd.DataFrame({
        "date": ds_sig, "buy_date": ds_buy, "sig_ti": ti, "ent_t": ent_t, "j": jj, "code6": c6,
        "name": [c6_name.get(str(c), str(c)) for c in c6], "sw2": [c6_sw2.get(str(c), "未知") for c in c6],
        "buyable_t1o": np.ones(len(ti), dtype=np.int8), "is_20cm": (px["board_id"][jj] >= 2).astype(np.int8),
        "t1_open_gap_pct": np.round(px["op_ret"][ent_t, jj].astype(np.float64) * 100.0, 2),
        "ret1": tech["ret1"][ti, jj].astype(np.float64), "ret3": tech["ret3"][ti, jj].astype(np.float64),
        "ret20": tech["ret20"][ti, jj].astype(np.float64), "max_r20": tech["max_ret20_in_25d"][ti, jj].astype(np.float64),
        "max_zt20": tech["max_zt20_in_25d"][ti, jj].astype(np.float64), "streak": pit["streak_sfc"][ti, jj].astype(np.float64),
        "rfm": pit["rfm_yi"][ti, jj].astype(np.float64), "fc_rk": pit["fc_rk"][ti, jj].astype(np.float64),
        "abps": pit["abps"][ti, jj].astype(np.float64), "avm20": tech["amt_vs_ma20"][ti, jj].astype(np.float64),
        "prev_avm20": tech["prev_avm20"][ti, jj].astype(np.float64), "avpk": tech["amt_vs_pk20"][ti, jj].astype(np.float64),
        "d_hi20": tech["days_since_hi20"][ti, jj].astype(np.float64), "dd20": tech["dd_20"][ti, jj].astype(np.float64),
        "dm10": tech["dist_ma10"][ti, jj].astype(np.float64), "dm20": tech["dist_ma20"][ti, jj].astype(np.float64),
        "dm60": tech["dist_ma60"][ti, jj].astype(np.float64), "pos60": tech["pos60"][ti, jj].astype(np.float64),
        "brk_120d": tech["brk_120d"][ti, jj].astype(np.float64), "brk_180d": tech["brk_180d"][ti, jj].astype(np.float64),
        "real_turn": pit["real_turn"][ti, jj].astype(np.float64), "lhb_lasa": pit["lhb_lasa"][ti, jj].astype(np.float64),
        "sw2_t4_pct": pit["sw2_t4_pct"][ti, jj].astype(np.float64), "mkt_amt_r": pit["mkt_amt_ratio"][ti].astype(np.float64),
    }).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)


def build_track_dfs(px: dict[str, Any], pit: dict[str, Any], i_end: int, cutoff: str, specs: dict[str, dict[str, Any]] | None = None) -> dict[str, pd.DataFrame]:
    sp = specs or DEFAULT_FROZEN_SPECS
    tech, safe, ld, rfm, fc_rk, st_px = px["tech"], pit["safe_hyg"][:i_end], pit["listed_days"][:i_end], pit["rfm_yi"][:i_end], pit["fc_rk"][:i_end], pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 50.0) & (fc_rk <= 0.78) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 50.0) & (fc_rk <= 0.78) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03)
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.78) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    return {
        "TrackA": build_df_from_mask(px, pit, m_a, i_end, cutoff),
        "TrackB": build_df_from_mask(px, pit, m_b, i_end, cutoff),
        "TrackC": build_df_from_mask(px, pit, m_c, i_end, cutoff),
    }


def score_frozen_a(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = cfg["w"]
    rfm, fc, pos60 = df["rfm"].to_numpy(), df["fc_rk"].to_numpy(), df["pos60"].to_numpy()
    dm10, st, is20 = df["dm10"].to_numpy(), df["streak"].to_numpy(), df["is_20cm"].to_numpy()
    pavm, rturn, abps = df["prev_avm20"].to_numpy(), df["real_turn"].to_numpy(), df["abps"].to_numpy()
    sw4, lasa, gap = df["sw2_t4_pct"].to_numpy(), df["lhb_lasa"].to_numpy(), df["t1_open_gap_pct"].to_numpy()
    sc = (
        w["rfm"] * pwl(rfm, [8.0, 18.0, 28.0, 40.0], [22.0, 18.0, 10.0, 0.0])
        + w["fc"] * pwl(fc, [0.15, 0.35, 0.55, 0.70], [12.0, 10.0, 5.0, 0.0])
        + w["pos60"] * pwl(pos60, [0.15, 0.40, 0.65, 0.90], [20.0, 15.0, 6.0, -6.0])
        + w["dm10"] * pwl(dm10, [0.05, 0.15, 0.28, 0.45], [16.0, 10.0, 0.0, -14.0])
        + w["st"] * pwl(st, [1.0, 2.0, 3.0, 5.0], [12.0, 10.0, 2.0, -12.0])
        + is20 * w["is20"]
        + w["rturn"] * pwl(rturn, [5.0, 15.0, 28.0, 45.0], [10.0, 6.0, 0.0, -10.0])
        + w["pavm"] * pwl(pavm, [0.8, 1.5, 2.5, 4.0], [8.0, 4.0, -2.0, -8.0])
        + w["lasa"] * pwl(lasa, [0.0, 8.0, 18.0, 32.0], [4.0, 2.0, -4.0, -12.0])
        + w["sw4"] * pwl(sw4, [0.3, 0.6, 0.85], [0.0, 4.0, 8.0])
        + w["gap"] * pwl(gap, [-3.0, -1.0, 2.5, 5.0, 8.0], [-4.0, 8.0, 8.0, 0.0, -12.0])
    )
    m = (rfm <= cfg["rfm_cap"]) & (fc <= cfg["fc_cap"]) & ((is20 == 1) | ((st >= 2) & (st <= 3))) & (pos60 <= cfg["pos60_cap"]) & (gap >= cfg["gap_lo"]) & (gap <= cfg["gap_hi"])
    tie = 0.1 * df["brk_180d"].to_numpy() - 0.005 * rturn - 0.01 * abps + 0.01 * sw4
    return m & (sc >= cfg["thr"]), sc, tie


def score_frozen_b(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = cfg["w"]
    rfm, fc, avpk = df["rfm"].to_numpy(), df["fc_rk"].to_numpy(), df["avpk"].to_numpy()
    dhi, dd20, dm10, dm20 = df["d_hi20"].to_numpy(), df["dd20"].to_numpy(), df["dm10"].to_numpy(), df["dm20"].to_numpy()
    rturn, abps, r1 = df["real_turn"].to_numpy(), df["abps"].to_numpy(), df["ret1"].to_numpy()
    mr20, sw4, mkt_r, gap = df["max_r20"].to_numpy(), df["sw2_t4_pct"].to_numpy(), df["mkt_amt_r"].to_numpy(), df["t1_open_gap_pct"].to_numpy()
    sc = (
        w["rfm"] * pwl(rfm, [8.0, 20.0, 30.0, 45.0], [18.0, 14.0, 8.0, 0.0])
        + w["fc"] * pwl(fc, [0.15, 0.35, 0.55, 0.70], [10.0, 8.0, 4.0, 0.0])
        + w["avpk"] * pwl(avpk, [0.12, 0.25, 0.40, 0.60], [22.0, 16.0, 6.0, -10.0])
        + w["rturn"] * pwl(rturn, [3.0, 8.0, 16.0, 30.0], [16.0, 10.0, 0.0, -14.0])
        + w["abps"] * pwl(abps, [1.5, 4.0, 9.0, 20.0], [14.0, 8.0, 0.0, -12.0])
        + w["dm10"] * pwl(dm10, [-0.08, -0.02, 0.04, 0.14], [14.0, 10.0, 2.0, -12.0])
        + w["dhi"] * pwl(dhi, [2.0, 4.0, 8.0, 12.0], [2.0, 10.0, 10.0, 4.0])
        + w["dd20"] * pwl(-dd20, [0.06, 0.12, 0.22, 0.28], [2.0, 10.0, 12.0, 4.0])
        + w["mr20"] * pwl(mr20, [0.35, 0.55, 0.90, 1.50], [8.0, 12.0, 6.0, -6.0])
        + w["mkt_r"] * pwl(mkt_r, [0.75, 0.95, 1.15], [-6.0, 2.0, 8.0])
        + w["sw4"] * pwl(sw4, [0.4, 0.7, 0.9], [0.0, 4.0, 8.0])
        + w["r1"] * pwl(r1, [-0.05, -0.01, 0.02, 0.06], [10.0, 12.0, 4.0, -10.0])
    )
    m = (rfm <= cfg["rfm_cap"]) & (fc <= cfg["fc_cap"]) & (r1 <= cfg["r1_cap"]) & (avpk <= cfg["avpk_cap"]) & (dm20 >= cfg["dm20_floor"]) & (gap >= cfg["gap_lo"]) & (gap <= cfg["gap_hi"])
    tie = -0.01 * abps - 0.005 * rturn + 0.05 * sw4 + 0.1 * df["brk_180d"].to_numpy()
    return m & (sc >= cfg["thr"]), sc, tie


def score_frozen_c(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = cfg["w"]
    rfm, fc = df["rfm"].to_numpy(), df["fc_rk"].to_numpy()
    rturn, abps, dm60 = df["real_turn"].to_numpy(), df["abps"].to_numpy(), df["dm60"].to_numpy()
    pavm, mzt = df["prev_avm20"].to_numpy(), df["max_zt20"].to_numpy()
    r1, mkt_r, gap = df["ret1"].to_numpy(), df["mkt_amt_r"].to_numpy(), df["t1_open_gap_pct"].to_numpy()
    sc = (
        w["rfm"] * pwl(rfm, [8.0, 16.0, 25.0, 35.0], [14.0, 10.0, 6.0, 0.0])
        + w["fc"] * pwl(fc, [0.15, 0.40, 0.65], [4.0, 8.0, 4.0])
        + w["rturn"] * pwl(rturn, [3.0, 7.0, 14.0, 25.0], [22.0, 14.0, 0.0, -18.0])
        + w["abps"] * pwl(abps, [1.5, 4.0, 9.0, 20.0], [20.0, 12.0, 0.0, -16.0])
        + w["dm60"] * pwl(dm60, [0.05, 0.16, 0.30, 0.48], [16.0, 10.0, 0.0, -14.0])
        + w["mzt"] * pwl(mzt, [0.0, 1.0, 3.0, 6.0], [16.0, 10.0, -4.0, -18.0])
        + w["pavm"] * pwl(pavm, [0.8, 1.4, 2.0, 3.0], [14.0, 8.0, -6.0, -14.0])
        + w["r1"] * pwl(r1, [0.04, 0.07, 0.11, 0.18], [14.0, 8.0, 0.0, -12.0])
        + w["mkt_r"] * pwl(mkt_r, [0.75, 0.95, 1.15], [-6.0, 2.0, 12.0])
    )
    m = (rfm <= cfg["rfm_cap"]) & (fc <= cfg["fc_cap"]) & (pavm < cfg["pavm_cap"]) & (gap >= cfg["gap_lo"]) & (gap <= cfg["gap_hi"])
    tie = -0.02 * rturn - 0.02 * abps + 0.05 * mkt_r - 0.05 * dm60
    return m & (sc >= cfg["thr"]), sc, tie
