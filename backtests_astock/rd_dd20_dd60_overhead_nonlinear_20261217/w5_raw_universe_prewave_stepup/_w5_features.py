#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_features.py — Data loader, strict causal features & D15 stats helpers for W5."""
from __future__ import annotations

import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
ADD_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
RD_DIR = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
S61_PQ = RD_DIR / "s61_overhead_features_all.parquet"
W5_DIR = RD_DIR / "w5_raw_universe_prewave_stepup"

BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def zt_px_half_up(pre_close: float, mkt: str) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan
    lim = Decimal("1.20") if mkt == "20cm" else Decimal("1.10")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_index_and_hs300() -> tuple[list[str], dict[str, int], dict[str, np.ndarray], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    cal = sorted({str(d)[:10] for d in raw["sh000002"].keys()})
    d2i = {d: i for i, d in enumerate(cal)}
    imaps: dict[str, np.ndarray] = {}
    for p2, sym in BENCH_MAP.items():
        mp = raw[sym]
        arr = np.zeros(len(cal), dtype=np.float64)
        last_v = 0.0
        for i, d in enumerate(cal):
            v = mp.get(d)
            if v is not None and float(v) > 0:
                last_v = float(v)
            arr[i] = last_v
        imaps[p2] = arr
    hs300 = {str(k)[:10]: float(v) for k, v in raw["sh000300"].items()}
    return cal, d2i, imaps, hs300


def _max_runup_pairs(arr_lo: np.ndarray, arr_hi: np.ndarray, strict_after: bool = True) -> float:
    n = len(arr_lo)
    if n < 2:
        return 0.0
    best_r = 0.0
    min_v = float(arr_lo[0])
    for j in range(n):
        if strict_after and j == 0:
            continue
        hi_v = float(arr_hi[j])
        if min_v > 0 and hi_v > 0:
            r = hi_v / min_v - 1.0
            if r > best_r:
                best_r = r
        lo_v = float(arr_lo[j])
        if lo_v > 0 and (min_v <= 0 or lo_v < min_v):
            min_v = lo_v
    return float(best_r)


def compute_abn_for_stock(
    dts: list[str], ac: np.ndarray, ld: np.ndarray, idx_d2i: dict[str, int], imap_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal (sp10, sp30) arrays aligned to dts."""
    n = len(dts)
    sp10_arr = np.full(n, 100.0, dtype=np.float64)
    sp30_arr = np.full(n, 200.0, dtype=np.float64)
    valid_i = [i for i, d in enumerate(dts) if d in idx_d2i]
    if len(valid_i) < 2:
        return sp10_arr, sp30_arr
    mi = [idx_d2i[dts[i]] for i in valid_i]
    im_l = imap_arr.tolist()
    ac_l = ac[valid_i].tolist()
    ld_l = ld[valid_i].tolist()
    m = len(valid_i)

    chain = [1.0] * m
    for t in range(1, m):
        vc, vp = im_l[mi[t]], im_l[mi[t - 1]] if mi[t - 1] >= 0 else 0.0
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]

    f10 = f30 = 0
    for t in range(1, m):
        at = ac_l[t]
        if ld_l[t] <= 5.0 or at <= 0.0 or ac_l[t - 1] <= 0.0:
            f10 = f30 = t
            continue
        if mi[t] - mi[t - 1] > 1:
            f10 = max(f10, t - 1)
            f30 = max(f30, t - 1)
        ct = chain[t]
        lo10, trig10, s10 = max(f10, t - 10), False, 100.0
        if lo10 <= t - 1 and at >= 1.45 * min(ac_l[lo10:t]):
            v10 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
            if v10 >= 100.0:
                trig10, s10 = True, 100.0 - v10
        if not trig10:
            ln10 = max(f10, t - 9)
            best10 = 1e9
            for b in range(ln10, t):
                if ac_l[b] > 0:
                    cand = (ac_l[b] * (ct / chain[b] + 1.0) / at - 1.0) * 100.0
                    if cand < best10:
                        best10 = cand
            if best10 < 1e8:
                s10 = best10
        lo30, trig30, s30 = max(f30, t - 30), False, 200.0
        if lo30 <= t - 1 and at >= 2.40 * min(ac_l[lo30:t]):
            v30 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
            if v30 >= 200.0:
                trig30, s30 = True, 200.0 - v30
        if not trig30:
            ln30 = max(f30, t - 29)
            best30 = 1e9
            for b in range(ln30, t):
                if ac_l[b] > 0:
                    cand = (ac_l[b] * (ct / chain[b] + 2.0) / at - 1.0) * 100.0
                    if cand < best30:
                        best30 = cand
            if best30 < 1e8:
                s30 = best30
        if trig10:
            f10 = t
        if trig30:
            f30 = t
        orig_i = valid_i[t]
        sp10_arr[orig_i] = float(s10)
        sp30_arr[orig_i] = float(s30)
    return sp10_arr, sp30_arr


def extract_ws_features(
    ac: np.ndarray, ao: np.ndarray, ah: np.ndarray, al: np.ndarray,
    amt: np.ndarray, iz: np.ndarray, ws: int,
) -> dict[str, Any]:
    """Extract strictly causal features up to ws (day immediately before current wave 1st board)."""
    ws_c = float(ac[ws])
    feats: dict[str, Any] = {}

    for w in (20, 60):
        lo = max(0, ws - w + 1)
        ah_w, al_w, ac_w = ah[lo : ws + 1], al[lo : ws + 1], ac[lo : ws + 1]
        hi_hl = float(np.max(ah_w)) if len(ah_w) > 0 else ws_c
        feats[f"dd{w}_hl"] = float(ws_c / hi_hl - 1.0) if hi_hl > 0 else np.nan
        ap_w = (ao[lo : ws + 1] + ah_w + al_w + ac_w) * 0.25
        amt_w = amt[lo : ws + 1]
        tot_amt = float(np.sum(amt_w))
        oh_amt = float(np.sum(amt_w[ap_w > ws_c]))
        feats[f"overhead_amt_ratio_{w}d"] = float(oh_amt / tot_amt) if tot_amt > 1e-9 else 0.0

    # Problem A: 20d prior net return & max runup before wave start
    lo20_c = max(0, ws - 20)
    feats["prior_net_ret_20d"] = float(ws_c / ac[lo20_c] - 1.0) if ac[lo20_c] > 0 else 0.0
    feats["prior_max_runup_20d_cc"] = _max_runup_pairs(ac[lo20_c : ws + 1], ac[lo20_c : ws + 1], strict_after=True)
    lo20_b = max(0, ws - 19)
    feats["prior_max_runup_20d_hl"] = _max_runup_pairs(al[lo20_b : ws + 1], ah[lo20_b : ws + 1], strict_after=False)

    # Problem B: prior 10d ZT before wave start (in [ws-9 .. ws], i.e. 10 bars before 1B)
    lo10 = max(0, ws - 9)
    zt_idx = [j for j in range(lo10, ws + 1) if bool(iz[j])]
    feats["prior_10d_zt_cnt"] = int(len(zt_idx))
    feats["prior_10d_has_zt"] = bool(len(zt_idx) > 0)
    if len(zt_idx) > 0:
        lz = zt_idx[-1]
        fz = zt_idx[0]
        feats["days_since_last_zt_10d"] = int(ws - lz)
        feats["post_zt_cum_ret"] = float(ws_c / ac[lz] - 1.0) if ac[lz] > 0 else np.nan
        feats["post_first_zt_cum_ret"] = float(ws_c / ac[fz] - 1.0) if ac[fz] > 0 else np.nan
        min_after = float(np.min(ac[lz : ws + 1]))
        feats["post_zt_min_dd"] = float(min_after / ac[lz] - 1.0) if ac[lz] > 0 else np.nan
    else:
        feats["days_since_last_zt_10d"] = 999
        feats["post_zt_cum_ret"] = np.nan
        feats["post_first_zt_cum_ret"] = np.nan
        feats["post_zt_min_dd"] = np.nan
    return feats


def calc_d15_metrics(
    sub: pd.DataFrame,
    ret_col_080: str,
    ret_col_120: str,
    ex_col_120: str | None = None,
    rest: pd.DataFrame | None = None,
) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {"N": 0, "days": 0, "WR_120": np.nan, "avg_080": np.nan, "avg_120": np.nan, "med_120": np.nan}
    r080 = sub[ret_col_080].to_numpy(float)
    r120 = sub[ret_col_120].to_numpy(float)
    wins = r120[r120 > 0]
    losses = r120[r120 <= 0]
    payoff = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-12) else (99.9 if len(losses) == 0 else 0.0)
    pf = float(np.sum(wins) / abs(np.sum(losses))) if (len(losses) > 0 and abs(np.sum(losses)) > 1e-12) else (99.9 if len(wins) > 0 else 0.0)
    dew_120 = float(sub.groupby("buy_date")[ret_col_120].mean().mean() * 100.0)
    dew_080 = float(sub.groupby("buy_date")[ret_col_080].mean().mean() * 100.0)
    ex_mean = float(sub[ex_col_120].mean() * 100.0) if (ex_col_120 and ex_col_120 in sub.columns) else np.nan
    ex_dew = float(sub.groupby("buy_date")[ex_col_120].mean().mean() * 100.0) if (ex_col_120 and ex_col_120 in sub.columns) else np.nan
    nxt_zt = float(sub["t1_is_zt"].mean() * 100.0) if "t1_is_zt" in sub.columns else np.nan
    pw = pm = np.nan
    if rest is not None and len(rest) >= 2 and n >= 2:
        ro = rest[ret_col_120].to_numpy(float)
        _, pw = stats.ttest_ind(r120, ro, equal_var=False)
        try:
            _, pm = stats.mannwhitneyu(r120, ro, alternative="two-sided")
        except Exception:
            pm = np.nan
    return {
        "N": int(n),
        "days": int(sub["buy_date"].nunique()),
        "nxt_ZT_pct": round(nxt_zt, 2) if np.isfinite(nxt_zt) else np.nan,
        "WR_120": round(float(np.mean(r120 > 0) * 100.0), 2),
        "avg_080": round(float(np.mean(r080) * 100.0), 3),
        "avg_120": round(float(np.mean(r120) * 100.0), 3),
        "med_120": round(float(np.median(r120) * 100.0), 3),
        "dew_080": round(dew_080, 3),
        "dew_120": round(dew_120, 3),
        "ex300_120": round(ex_mean, 3) if np.isfinite(ex_mean) else np.nan,
        "dew_ex300_120": round(ex_dew, 3) if np.isfinite(ex_dew) else np.nan,
        "payoff": round(payoff, 3),
        "PF": round(pf, 3),
        "L8_pct": round(float(np.mean(r120 <= -0.08) * 100.0), 2),
        "p_welch": round(float(pw), 4) if np.isfinite(pw) else np.nan,
        "p_mw": round(float(pm), 4) if np.isfinite(pm) else np.nan,
    }
