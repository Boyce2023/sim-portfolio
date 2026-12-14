#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_common.py — Shared constants, 5-era D15+stripTop1 evaluator, PIT 21-24 normalization & mkt_amt_t1 map."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_ERA = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214"
INJ_DIR = RD_ERA / "injector"
INJ_DIR.mkdir(parents=True, exist_ok=True)

AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
MLR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"

T1_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234"
AUTH_G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
W2C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"

for _p in (AUTH_G14_DIR, T1_DIR, W2A_DIR, W2B_DIR, W2C_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 5 core era segments + 2 summary windows
ERA_WINDOWS = [
    ("21_24Q3", "2021-01-04", "2024-09-23"),
    ("24Q4", "2024-09-24", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-12-03"),
    ("26H2", "2026-07-01", "2026-12-03"),
    ("21_24", "2021-01-04", "2024-12-31"),
    ("5Y", "2021-01-04", "2026-12-03"),
]

# Strict non-financial ban list (word-boundary matched)
FORBIDDEN_FIN_PAT = re.compile(
    r"(^|_)(pe|pb|ps|pcf|roe|roa|roic|eps|bvps|ebit|ebitda|gross_margin|net_margin|net_profit|revenue|rev_yoy|profit_yoy|ocf|fcf|cashflow|debt_ratio|dividend|div_yield|valuation|pe_ttm|pb_mrq)(_|$)",
    re.IGNORECASE,
)


def assert_non_financial(factor_name: str) -> None:
    if FORBIDDEN_FIN_PAT.search(factor_name):
        raise ValueError(f"FORBIDDEN FINANCIAL/VALUATION FACTOR BLOCKED: {factor_name}")


def load_mkt_amt_map() -> dict[str, float]:
    """Load strictly PIT daily total A-share turnover (in 亿元) keyed by date YYYY-MM-DD."""
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "amt_yi"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    s = sfc.groupby("date", sort=True)["amt_yi"].sum()
    return {str(k): float(v) for k, v in s.items()}


def normalize_pit_21_24(
    v_raw: np.ndarray,
    dts: np.ndarray,
    is_bin: bool = False,
    is_rank: bool = False,
    is_neg: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Strictly PIT normalization using ONLY <= 2024-12-31 quantiles (zero 2025/2026 leak).
    Returns (s_pos_01, is_low_tail_mask, stats_dict).
    """
    v = np.asarray(v_raw, dtype=float)
    dt_arr = np.asarray(dts, dtype="<U10")
    fin = np.isfinite(v)
    is_m = fin & (dt_arr <= "2024-12-31")
    ref = v[is_m] if is_m.sum() >= 20 else v[fin]
    if len(ref) == 0:
        return np.zeros_like(v), np.zeros(len(v), dtype=bool), {"q10": 0.0, "q25": 0.0, "q75": 0.0, "q90": 0.0}
    q10, q25, q75, q90 = [float(np.percentile(ref, p)) for p in (10, 25, 75, 90)]
    st = {"q10": q10, "q25": q25, "q75": q75, "q90": q90, "ref_n": int(len(ref))}
    if is_bin:
        s_norm = np.where(fin, v, 0.0)
    elif q90 - q10 < 1e-9:
        s_norm = np.where(fin & (v > q10), 1.0, 0.0)
    else:
        s_norm = np.where(fin, np.clip((v - q10) / (q90 - q10), 0.0, 1.0), 0.0)
    if is_rank:
        s_pos = 1.0 - np.clip(s_norm, 0.0, 1.0)
        low_tail = fin & (v >= max(5.0, q75))
    else:
        # Never invert 0->1 on negative/sparse flags (prevents T9 bare-threshold illusion!)
        s_pos = s_norm
        if is_bin:
            low_tail = fin & (v <= 0.5)
        else:
            low_tail = (~fin) | (v <= q25)
    return s_pos, low_tail, st


def _period_trade_stats(
    tdf: pd.DataFrame | None,
    dt_col: str,
    ret_col: str,
    lo: str,
    hi: str,
    dr80: np.ndarray | None = None,
    cal_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    if tdf is None or tdf.empty:
        r = np.array([], dtype=float)
    else:
        dts = tdf[dt_col].astype(str).str[:10].to_numpy()
        m = (dts >= lo) & (dts <= hi)
        r = tdf.loc[m, ret_col].astype(float).to_numpy()
    n = int(len(r))
    if dr80 is not None and cal_arr is not None:
        mc = (cal_arr >= lo) & (cal_arr <= hi)
        s80 = dr80[mc]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        cv = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
    else:
        nav80 = float(np.prod(1.0 + r)) if n else 1.0
        cv = np.cumprod(1.0 + r) if n else np.array([1.0])
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd80 = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
    wr80 = float(np.mean(r > 0) * 100.0) if n else 0.0
    bl80 = float(np.mean(r <= -0.05) * 100.0) if n else 0.0
    dew80 = float(np.mean(r) * 100.0) if n else 0.0
    w, l = r[r > 0], r[r <= 0]
    plr80 = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else (9.99 if len(w) else 0.0)
    max_pos = float(np.max(r)) if (n and np.max(r) > 0) else 0.0
    st1_nav80 = nav80 / (1.0 + max_pos) if max_pos > 0 else nav80
    return {
        "n": n, "nav80": round(nav80, 4), "st1_nav80": round(st1_nav80, 4),
        "wr80": round(wr80, 1), "bl80": round(bl80, 1), "dew80": round(dew80, 2),
        "mdd80": round(mdd80, 2), "plr80": round(plr80, 2),
    }


def eval_5era_metrics(
    tdf: pd.DataFrame | None,
    base_tdf: pd.DataFrame | None,
    dt_col: str,
    c6_col: str,
    ret_col: str,
    dr80: np.ndarray | None = None,
    cal_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute uniform 5-era (+ 21_24 & 5Y) metrics, marginal drop/add & strict stripTop1 edge."""
    out: dict[str, Any] = {}
    bmap: dict[tuple[str, str], float] = {}
    if base_tdf is not None and not base_tdf.empty:
        for d, c, rv in base_tdf[[dt_col, c6_col, ret_col]].itertuples(index=False):
            bmap[(str(d)[:10], str(c).zfill(6))] = float(rv)
    vmap: dict[tuple[str, str], float] = {}
    if tdf is not None and not tdf.empty:
        for d, c, rv in tdf[[dt_col, c6_col, ret_col]].itertuples(index=False):
            vmap[(str(d)[:10], str(c).zfill(6))] = float(rv)
    drops = [(k[0], bmap[k]) for k in (set(bmap) - set(vmap))]
    adds = [(k[0], vmap[k]) for k in (set(vmap) - set(bmap))]

    for ep, lo, hi in ERA_WINDOWS:
        st = _period_trade_stats(tdf, dt_col, ret_col, lo, hi, dr80, cal_arr)
        for k, v in st.items():
            out[f"{ep}_{k}"] = v
        dp = np.array([v for d, v in drops if lo <= d <= hi], dtype=float)
        ad = np.array([v for d, v in adds if lo <= d <= hi], dtype=float)
        out[f"{ep}_drop_n"] = int(len(dp))
        out[f"{ep}_add_n"] = int(len(ad))
        out[f"{ep}_drop_avg"] = round(float(np.mean(dp) * 100.0), 2) if len(dp) else np.nan
        out[f"{ep}_add_avg"] = round(float(np.mean(ad) * 100.0), 2) if len(ad) else np.nan
        # Exact marginal ratio & stripTop1 marginal ratio (strip #1 luckiest single drop/add)
        factors = [1.0 / max(0.05, 1.0 + float(x)) for x in dp] + [max(0.05, 1.0 + float(x)) for x in ad]
        tot_ratio = float(np.prod(factors)) if factors else 1.0
        best_one = max(factors) if factors else 1.0
        st1_ratio = tot_ratio / best_one if best_one > 1.0 else tot_ratio
        out[f"{ep}_marg_ratio"] = round(tot_ratio, 4)
        out[f"{ep}_st1_marg_ratio"] = round(st1_ratio, 4)
    return out


def make_era_ladder_specs(
    v_raw: np.ndarray,
    dts: np.ndarray,
    is_20cm: bool = False,
    is_bin: bool = False,
    is_rank: bool = False,
    is_neg: bool = False,
    custom_rule: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray | None]], dict[str, float]]:
    """Build smooth bidirectional ladder specs using STRICT <=2024-12-31 PIT quantiles."""
    s_pos, low_tail, st = normalize_pit_21_24(v_raw, dts, is_bin=is_bin, is_rank=is_rank, is_neg=is_neg)
    w_list = [3.0, 5.0, 8.0, 10.0] if is_20cm else [5.0, 10.0, 15.0, 25.0]
    p_list = [3.0, 5.0, 8.0] if is_20cm else [5.0, 10.0, 15.0, 25.0]
    specs: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for w in w_list:
        specs.append((f"POS_+{int(w)}", s_pos * w, None))
    for w in w_list:
        specs.append((f"REV_-{int(w)}", -s_pos * w, None))
    for p in p_list:
        specs.append((f"PEN_LOW_-{int(p)}", np.where(low_tail, -p, 0.0), None))
    specs.append(("VETO_LOW", np.zeros_like(s_pos), ~low_tail))
    high_tail = (s_pos >= 0.75) if not is_bin else (s_pos > 0.5)
    for p in p_list:
        specs.append((f"PEN_HIGH_-{int(p)}", np.where(high_tail, -p, 0.0), None))
    specs.append(("VETO_HIGH", np.zeros_like(s_pos), ~high_tail))
    if custom_rule:
        cname = str(custom_rule["name"])
        cdelta = np.asarray(custom_rule["delta"], dtype=float)
        cmask = custom_rule.get("keep_mask")
        specs.append((cname, cdelta, cmask))
    return specs, st


def apply_regime_switch(
    delta: np.ndarray,
    keep_mask: np.ndarray | None,
    dts_buy: np.ndarray,
    mkt_amt_t1: np.ndarray,
    track: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply era/liquidity regime switch: ALL_TIME, AMT_11T..15T (in 亿元), ERA_2025P."""
    if track == "ALL_TIME":
        return delta, keep_mask
    if track == "ERA_2025P":
        active = dts_buy >= "2025-01-01"
    elif track.startswith("AMT_") and track.endswith("T"):
        thr_yi = float(track[4:-1]) * 1000.0  # e.g. AMT_13T -> 13000 亿
        active = np.isfinite(mkt_amt_t1) & (mkt_amt_t1 >= thr_yi)
    else:
        raise ValueError(f"Unknown switch track: {track}")
    d_out = np.where(active, delta, 0.0)
    km_out = None if keep_mask is None else np.where(active, keep_mask, True)
    return d_out, km_out


def judge_era_divergence(
    rows: list[dict[str, Any]],
    base_row: dict[str, Any],
    max_abs_r: float = 0.0,
) -> dict[str, Any]:
    """Judge era-divergence candidate: requires 2025 & 2026 OOS dual gain + stripTop1 + chg>=5 + anti-foldback/bidir + ortho."""
    b21q3 = float(base_row["21_24Q3_nav80"])
    b24q4 = float(base_row["24Q4_nav80"])
    b25 = float(base_row["2025_nav80"])
    b26 = float(base_row["2026_nav80"])
    b25_st1 = float(base_row["2025_st1_nav80"])
    b26_st1 = float(base_row["2026_st1_nav80"])

    pass_vars, pos_wins, rev_wins = [], [], []
    ladder_by_dir: dict[str, list[tuple[str, float, float, bool]]] = {"POS": [], "REV": [], "PEN_LOW": [], "PEN_HIGH": []}

    for r in rows:
        vn = str(r["variant"])
        v25, v26 = float(r["2025_nav80"]), float(r["2026_nav80"])
        r25_m, r26_m = float(r["2025_st1_marg_ratio"]), float(r["2026_st1_marg_ratio"])
        v25_st1, v26_st1 = float(r["2025_st1_nav80"]), float(r["2026_st1_nav80"])
        chg_25_26 = int(r["2025_drop_n"]) + int(r["2025_add_n"]) + int(r["2026_drop_n"]) + int(r["2026_add_n"])
        chg_5y = int(r["5Y_drop_n"]) + int(r["5Y_add_n"])
        dual_gain = (v25 > b25 * 1.005) and (v26 > b26 * 1.005)
        st1_ok = (v25_st1 > b25_st1 * 1.001 or r25_m > 1.001) and (v26_st1 > b26_st1 * 1.001 or r26_m > 1.001)
        st1_strict = (r25_m > 1.0) and (r26_m > 1.0)
        n_ok = chg_5y >= 5
        trap_ok = len(r.get("traps", [])) == 0
        ok = dual_gain and st1_ok and n_ok and (max_abs_r < 0.60) and trap_ok
        dkey = "POS" if vn.startswith("POS_") else ("REV" if vn.startswith("REV_") else ("PEN_LOW" if vn.startswith("PEN_LOW_") else ("PEN_HIGH" if vn.startswith("PEN_HIGH_") else "OTHER")))
        if dkey in ladder_by_dir:
            ladder_by_dir[dkey].append((vn, v25 / max(b25, 1e-9), v26 / max(b26, 1e-9), ok))
        if ok:
            pass_vars.append({"variant": vn, "r25": round(v25 / max(b25, 1e-9), 4), "r26": round(v26 / max(b26, 1e-9), 4),
                              "r24q4": round(float(r["24Q4_nav80"]) / max(b24q4, 1e-9), 4),
                              "r21q3": round(float(r["21_24Q3_nav80"]) / max(b21q3, 1e-9), 4),
                              "st1_strict": st1_strict, "chg_5y": chg_5y, "chg_25_26": chg_25_26})
            if dkey in ("POS", "PEN_LOW"):
                pos_wins.append(vn)
            elif dkey in ("REV", "PEN_HIGH"):
                rev_wins.append(vn)

    flags: list[str] = []
    if max_abs_r >= 0.60:
        flags.append(f"正交超标(|r|={max_abs_r:.3f}>=0.60)")
    if pos_wins and rev_wins:
        flags.append("双向同涨否决(正反两向均增厚)")
    for dk, seq in ladder_by_dir.items():
        if any(x[3] for x in seq):
            fi = next(i for i, x in enumerate(seq) if x[3])
            if any(seq[j][2] < 0.97 or seq[j][1] < 0.97 for j in range(fi)):
                flags.append(f"{dk}阶梯折返(轻档下跌>3%而重档反弹)")
    return {
        "pass": bool(len(pass_vars) >= 1 and not flags),
        "n_pass_variants": len(pass_vars),
        "pass_variants": pass_vars,
        "flags": flags,
        "max_abs_r": round(max_abs_r, 4),
    }
