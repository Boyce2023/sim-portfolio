#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Round 4: Strictly PIT 244-Factor Cross-Sectional Scan on IS (2020-08-24..2023-12-22). Zero VAL/VAULT access."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _factors_lib import compute_d1_to_d5
from _factors_lib2 import compute_d6_to_d9
from _hub_aux2 import build_aux_panel
from _hub_loader import WORK_DIR, build_core_panel
from _sim_engine import build_sell_masks


def build_deferred_fwd_rets(d: dict[str, Any], sm: dict[str, np.ndarray], i_is_end: int) -> dict[int, np.ndarray]:
    T_is = i_is_end + 1
    ac = d["adj_close"][:T_is]
    sc = sm["sell_close"][:T_is]
    next_px = np.full_like(ac, np.nan, dtype=np.float32)
    last_px = np.full(d["N"], np.nan, dtype=np.float32)
    for t in range(T_is - 1, -1, -1):
        m = sc[t] & np.isfinite(ac[t]) & (ac[t] > 0)
        last_px = np.where(m, ac[t], last_px)
        next_px[t] = last_px
    out = {}
    for h in (1, 2, 3, 5):
        fr = np.full_like(ac, np.nan, dtype=np.float32)
        valid_t = T_is - h
        fr[:valid_t] = next_px[h:T_is] / np.maximum(ac[:valid_t], 1e-6) - 1.0
        out[h] = fr
    return out


def eval_factor_cs(
    mat_is: np.ndarray,
    day_indices: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    day_yr: np.ndarray,
) -> dict[str, Any]:
    """Fast daily cross-sectional Spearman IC, Q10-Q1 spread, Top10/Bot10 gross bps, and liq100m IC."""
    ic1, ic2, ic3, ic5, ic2_liq = [], [], [], [], []
    q1_l, q10_l, top10_l, bot10_l, sp_yr = [], [], [], [], {0: [], 1: [], 2: [], 3: []}
    n_tot = 0
    for step_idx, (t, idx, r1, r2, r3, r5, liq_m) in enumerate(day_indices):
        fv = mat_is[t, idx]
        ok = np.isfinite(fv)
        k = int(ok.sum())
        if k < 50:
            continue
        n_tot += k
        f_ok = fv[ok]
        # Fast rank via argsort twice (handles small ties smoothly enough; exact rank for spread)
        rf = np.empty(k, dtype=np.float64)
        rf[np.argsort(f_ok, kind="mergesort")] = np.arange(k, dtype=np.float64)
        rf -= rf.mean()
        rf_n = np.linalg.norm(rf)
        if rf_n < 1e-9:
            continue

        def _corr(rv: np.ndarray) -> float:
            v = rv[ok]
            rr = np.empty(k, dtype=np.float64)
            rr[np.argsort(v, kind="mergesort")] = np.arange(k, dtype=np.float64)
            rr -= rr.mean()
            dnm = rf_n * np.linalg.norm(rr)
            return float(np.dot(rf, rr) / dnm) if dnm > 1e-9 else 0.0

        ic1.append(_corr(r1))
        ic2.append(_corr(r2))
        ic3.append(_corr(r3))
        ic5.append(_corr(r5))

        r2_ok = r2[ok]
        ord_f = np.argsort(f_ok, kind="mergesort")
        dec = max(k // 10, 5)
        q1_m = float(np.mean(r2_ok[ord_f[:dec]]))
        q10_m = float(np.mean(r2_ok[ord_f[-dec:]]))
        q1_l.append(q1_m)
        q10_l.append(q10_m)
        sp_yr[int(day_yr[step_idx])].append(q10_m - q1_m)
        bot10_l.append(float(np.mean(r2_ok[ord_f[:10]])))
        top10_l.append(float(np.mean(r2_ok[ord_f[-10:]])))

        lm = liq_m[ok]
        if lm.sum() >= 40:
            f_l, r_l = f_ok[lm], r2_ok[lm]
            kl = len(f_l)
            rfl = np.empty(kl, dtype=np.float64); rfl[np.argsort(f_l, kind="mergesort")] = np.arange(kl)
            rrl = np.empty(kl, dtype=np.float64); rrl[np.argsort(r_l, kind="mergesort")] = np.arange(kl)
            rfl -= rfl.mean(); rrl -= rrl.mean()
            dnm = np.linalg.norm(rfl) * np.linalg.norm(rrl)
            if dnm > 1e-9:
                ic2_liq.append(float(np.dot(rfl, rrl) / dnm))

    m_ic2 = float(np.mean(ic2)) if ic2 else 0.0
    sd_ic2 = float(np.std(ic2, ddof=1)) if len(ic2) > 1 else 1.0
    m_sp = float(np.mean(q10_l) - np.mean(q1_l)) if q10_l else 0.0
    sgn = 1.0 if m_sp >= 0 else -1.0
    yr_ok = sum(1 for y in range(4) if sp_yr[y] and np.mean(sp_yr[y]) * sgn > 0)
    t10 = np.array(top10_l, dtype=float)
    b10 = np.array(bot10_l, dtype=float)
    best_arr = t10 if m_ic2 >= 0 else b10
    aw = float(best_arr[best_arr > 0].mean()) if (best_arr > 0).any() else 0.0
    al = float(-best_arr[best_arr <= 0].mean()) if (best_arr <= 0).any() else 0.0
    return {
        "n_is": int(n_tot),
        "ic_t1": round(float(np.mean(ic1)) if ic1 else 0.0, 4),
        "ic_t2": round(m_ic2, 4),
        "ic_t3": round(float(np.mean(ic3)) if ic3 else 0.0, 4),
        "ic_t5": round(float(np.mean(ic5)) if ic5 else 0.0, 4),
        "icir_t2": round(m_ic2 / max(sd_ic2, 1e-6), 3),
        "q10_t2_pct": round(float(np.mean(q10_l) * 100), 3),
        "q1_t2_pct": round(float(np.mean(q1_l) * 100), 3),
        "q10_q1_spread_pct": round(m_sp * 100, 3),
        "top10_t2_bps": round(float(np.mean(t10) * 10000), 1),
        "bot10_t2_bps": round(float(np.mean(b10) * 10000), 1),
        "best10_t2_bps": round(float(np.mean(best_arr) * 10000), 1),
        "best10_wr_pct": round(float((best_arr > 0).mean() * 100), 1),
        "best10_plr": round(aw / al, 2) if al > 1e-9 else 99.0,
        "yr_consistency": f"{yr_ok}/4",
        "liq100m_ic_t2": round(float(np.mean(ic2_liq)) if ic2_liq else 0.0, 4),
    }


def main() -> None:
    t0 = time.time()
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=True)
    sm = build_sell_masks(d)
    dates = d["dates"]
    i_start = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_is_end = int(np.searchsorted(dates, "2023-12-31", side="right") - 1)
    T_eval_end = i_is_end - 5  # zero VAL bleed even for 5d fwd returns!
    fwd = build_deferred_fwd_rets(d, sm, i_is_end)

    clean_elig = (
        d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 60)
        & (~d["is_zt"]) & (~d["is_dt"]) & (d["amt"] >= 5e7)
        & (a["tox_30d"] == 0) & (a["reg_30d"] == 0) & (a["pre_bear_30d"] == 0)
    )
    day_indices = []
    yr_list = []
    for t in range(i_start, T_eval_end + 1):
        idx = np.flatnonzero(clean_elig[t] & np.isfinite(fwd[1][t]) & np.isfinite(fwd[2][t]) & np.isfinite(fwd[3][t]) & np.isfinite(fwd[5][t]))
        if len(idx) >= 100:
            dt_s = str(dates[t])
            yr_code = 0 if dt_s < "2021-01-01" else (1 if dt_s < "2022-01-01" else (2 if dt_s < "2023-01-01" else 3))
            day_indices.append((t, idx, fwd[1][t, idx], fwd[2][t, idx], fwd[3][t, idx], fwd[5][t, idx], d["amt"][t, idx] >= 1e8))
            yr_list.append(yr_code)
    day_yr = np.array(yr_list, dtype=np.int32)

    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    def emit(name: str, dim: str, mat: np.ndarray) -> None:
        if name in seen_names:
            return
        seen_names.add(name)
        st = eval_factor_cs(mat[: i_is_end + 1], day_indices, day_yr)
        records.append({"factor": name, "dimension": dim, **st})

    p = compute_d1_to_d5(d, a, emit)
    compute_d6_to_d9(d, a, p, emit)

    fa = pd.DataFrame(records)
    fa["abs_ic_t2"] = fa["ic_t2"].abs()
    fa = fa.sort_values("abs_ic_t2", ascending=False).drop(columns=["abs_ic_t2"]).reset_index(drop=True)
    out_csv = WORK_DIR / "factor_atlas_200plus.csv"
    fa.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[R4 Atlas Done in {time.time()-t0:.1f}s] {len(fa)} unique PIT factors -> {out_csv}")
    print("\n=== TOP 35 FACTORS BY |IC_T2| ===")
    print(fa.head(35)[["factor", "dimension", "ic_t1", "ic_t2", "ic_t3", "icir_t2", "q10_q1_spread_pct", "top10_t2_bps", "bot10_t2_bps", "best10_t2_bps", "yr_consistency", "liq100m_ic_t2"]].to_string(index=False))
    print("\n=== TOP 20 BY BEST10_T2_BPS (HIGHEST GROSS BASKET EDGE) ===")
    print(fa.sort_values("best10_t2_bps", ascending=False).head(20)[["factor", "dimension", "ic_t2", "q10_q1_spread_pct", "top10_t2_bps", "bot10_t2_bps", "best10_t2_bps", "best10_wr_pct", "yr_consistency"]].to_string(index=False))


if __name__ == "__main__":
    main()
