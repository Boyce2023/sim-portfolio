"""Wave 2B Core Engine: Exact V3.3 Production Queue Builder + Uninterrupted Single-Slot Slicer.

Zero-deviation wrapper around read-only V3.3 `_fusion_engine.py`.
Strictly enforces uninterrupted single-slot equity curve slicing by `entry_date` (no cash=1.0 reset!).
"""
from __future__ import annotations

import math
import pickle
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V33_DIR = ROOT_DIR / "backtests_astock2" / "v33_e2_e3_swing_fusion_20261203"
V33_THEME_DIR = ROOT_DIR / "backtests_astock2" / "v33_s1_s3_local_pit_theme_20261202"
V32_S2_DIR = ROOT_DIR / "backtests_astock2" / "v32_s2_sector_first_leader_20261202"
WAVE2B_DIR = Path(__file__).resolve().parent
CACHE_DIR = WAVE2B_DIR / "_cache"

PARQ_PATHS = {
    "S1": V33_THEME_DIR / "s1_theme_candidates_full.parquet",
    "S2": V32_S2_DIR / "_cand_full_compact.parquet",
    "S3": V33_THEME_DIR / "s3_theme_candidates_full.parquet",
    "S4": V33_THEME_DIR / "s4_theme_candidates_full.parquet",
}

STRAT_NAMES_CN = {
    "S1": "政策",
    "S2": "轮动",
    "S3": "主升浪",
    "S4": "美股映射",
    "E2": "20cm 补涨",
    "E3": "缩量二波",
}

NATIVE_THR = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
NATIVE_SC_COL = {
    "S1": "sc_C_sector_leader",
    "S2": "sc_orig",
    "S3": "score",
    "S4": "orig_sc",
}

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VAL_924_LO, VAL_924_HI = "2024-09-24", "2024-10-10"
VAULT_LO, VAULT_HI = "2025-07-01", "2026-12-02"
PARITY_END = "2026-11-27"

if str(V33_DIR) not in sys.path:
    sys.path.insert(0, str(V33_DIR))
import _fusion_engine as fe  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_ro_hub_and_ref() -> tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], bool]]:
    with open(V33_DIR / "_cache" / "px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    with open(V33_DIR / "_cache" / "v33_signals.pkl", "rb") as f:
        ref = pickle.load(f)
    return hub, ref["sigs"], ref["v3_tags"]


def extend_tags_from_dfs(
    base_tags: dict[tuple[int, int], bool],
    hub: dict[str, Any],
    dfs: dict[str, pd.DataFrame],
) -> dict[tuple[int, int], bool]:
    """Merge native s5a_strict tags (S1, S2, S3 fallback d6_s5a_strict) into v3_tags."""
    tags = dict(base_tags)
    d2i, t2m = hub["d2i"], hub["t2m"]
    for fam in ("S1", "S2", "S3"):
        df = dfs.get(fam)
        if df is None or df.empty:
            continue
        col = "s5a_strict" if "s5a_strict" in df.columns else ("d6_s5a_strict" if "d6_s5a_strict" in df.columns else None)
        if col is None:
            continue
        for r in df[["date", "ticker", col]].itertuples(index=False):
            ts = d2i.get(str(r[0]), -1)
            m = t2m.get(str(r[1]), -1)
            if ts >= 0 and m >= 0 and (ts, m) not in tags:
                tags[(ts, m)] = bool(r[2])
    return tags


def recompute_s1_buyable_post_1127(s1_df: pd.DataFrame, hub: dict[str, Any]) -> pd.DataFrame:
    """Match _prep_candidates.py _recompute_buy on date >= 2026-11-27 for S1."""
    post = s1_df["date"].astype(str) >= "2026-11-27"
    if not post.any():
        return s1_df
    out = s1_df.copy()
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ac = hub["ac_ff"]
    r20 = np.full_like(ac, np.nan, dtype=np.float32)
    r20[20:] = np.where((ac[:-20] > 0) & np.isfinite(ac[:-20]), ac[20:] / np.maximum(ac[:-20], 1e-6) - 1.0, np.nan)
    for idx in np.flatnonzero(post.to_numpy()):
        ts = d2i.get(str(out.iloc[idx]["date"]), -1)
        m = t2m.get(str(out.iloc[idx]["ticker"]), -1)
        if ts < 0 or ts + 1 >= T or m < 0:
            out.iat[idx, out.columns.get_loc("buyable_next")] = False
            out.iat[idx, out.columns.get_loc("gap_pct")] = 0.0
            continue
        ent_t = ts + 1
        ok_px = bool(hub["ht"][ent_t, m] and hub["buyable_v3"][ent_t, m] and np.isfinite(hub["ao"][ent_t, m]) and hub["ao"][ent_t, m] > 0)
        pac_v = float(hub["pac"][ent_t, m])
        ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(ac[ts, m])
        if ok_px and np.isfinite(ref_px) and ref_px > 0:
            gap = float(hub["ao"][ent_t, m]) / ref_px - 1.0
            rv = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
            gap_ok = not (gap > 0.08 or (rv > 0.0 and gap > 0.05))
            out.iat[idx, out.columns.get_loc("buyable_next")] = bool(gap_ok)
            out.iat[idx, out.columns.get_loc("gap_pct")] = round(gap * 100.0, 2)
        else:
            out.iat[idx, out.columns.get_loc("buyable_next")] = False
            out.iat[idx, out.columns.get_loc("gap_pct")] = 0.0
    return out


def build_fam_queue(
    df: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    sc_col: str,
    thr: float,
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Exact V3.3 deterministic signal queue matching _prep_candidates.py."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    m_keep = np.isfinite(df[sc_col].to_numpy(np.float64)) & (df[sc_col].to_numpy(np.float64) >= float(thr))
    if fam == "S4" and "orig_pass_gate" in df.columns:
        m_keep &= df["orig_pass_gate"].to_numpy(bool)
    if end_cutoff is not None:
        m_keep &= df["date"].astype(str).to_numpy() <= end_cutoff
    if fam == "S1":
        sort_cols, sort_asc, top_k = ["date", sc_col, "pol_sc", "r1", "amt20_yi", "j"], [True, False, False, False, False, True], 5
    elif fam == "S2":
        sort_cols, sort_asc, top_k = ["date", sc_col, "tie_orig", "j"], [True, False, False, True], 12
    elif fam == "S3":
        sort_cols, sort_asc, top_k = ["date", sc_col], [True, False], 5
    elif fam == "S4":
        sort_cols, sort_asc, top_k = ["date", sc_col, "j"], [True, False, True], 5
    else:
        raise ValueError(f"Unknown fam {fam}")

    need_cols = list(dict.fromkeys(sort_cols + ["date", "ticker", sc_col, "buyable_next", "gap_pct", "name", "sw2"]))
    keep_cols = [c for c in need_cols if c in df.columns]
    sub = df.loc[m_keep, keep_cols].copy()
    if sub.empty:
        return {}

    sub = sub.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    has_gap = "gap_pct" in sub.columns
    has_buy = "buyable_next" in sub.columns
    for ds, g in sub.groupby("date", sort=False):
        ts = d2i.get(str(ds), -1)
        if ts < 0 or ts >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        for rk, r in enumerate(g.head(top_k).itertuples(index=False), 1):
            m = t2m.get(str(r.ticker), -1)
            if m < 0:
                continue
            gp = float(r.gap_pct) if (has_gap and pd.notna(r.gap_pct)) else 0.0
            bn = bool(r.buyable_next) if has_buy else True
            lst.append({
                "m": int(m),
                "score": float(getattr(r, sc_col)),
                "rank": rk,
                "buyable_next": bn,
                "gap_pct": gp,
                "name": str(r.name),
                "sw2": str(r.sw2),
            })
        if lst:
            q[int(ts)] = lst
    return q


def run_continuous_sim(
    hub: dict[str, Any],
    sigs: dict[str, dict[int, list[dict[str, Any]]]],
    v3_tags: dict[tuple[int, int], bool],
    end_date: str,
    fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    rt_bps: float = 30.0,
    v3_mode: str = "PURE_TIME_NO_SL",
) -> dict[str, Any]:
    return fe.run_single_slot_sim(
        hub, sigs, v3_tags,
        start_date="2021-01-04",
        end_date=end_date,
        v3_mode=v3_mode,
        v3_fams=fams,
        rt_bps=rt_bps,
        arch="BASELINE",
    )


def slice_continuous_7metrics(
    res: dict[str, Any],
    lo: str,
    hi: str,
    exclude_924: bool = False,
) -> dict[str, Any]:
    """Slice ONE uninterrupted single-slot equity curve; filter trades strictly by `entry_date`."""
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= VAL_924_LO) & (dates <= VAL_924_HI))
    if not m.any():
        return {"n": 0, "mult": 1.0, "ret_pct": 0.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0, "excess_csi300_pp": 0.0}

    dr = res["daily_ret"][m].copy()
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    mdd = float(np.min(nav / pk - 1.0)) * 100.0
    n_days = int(len(dr))
    yrs = max(n_days / 242.0, 1e-6)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = (cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    ann_vol = float(np.std(dr, ddof=1) * math.sqrt(242.0)) if n_days > 2 else 0.0
    sharpe = (float(np.mean(dr) * 242.0) / ann_vol) if ann_vol > 1e-9 else 0.0

    c3 = res["c300"]
    c3_r = np.zeros(len(dates), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    c3_sub = c3_r[m].copy()
    if lo == str(dates[0]) and len(c3_sub) > 0:
        c3_sub[0] = 0.0
    c3_mult = float(np.prod(1.0 + c3_sub))
    c3_ret_pct = (c3_mult - 1.0) * 100.0
    ret_pct = (mult - 1.0) * 100.0
    excess_csi300_pp = ret_pct - c3_ret_pct
    bps_per_day = float(np.mean(dr) * 10000.0)

    tr = res["trades"]
    if not tr.empty:
        tm = (tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)
        if exclude_924:
            tm &= ~((tr["entry_date"] >= VAL_924_LO) & (tr["entry_date"] <= VAL_924_HI))
        sub = tr.loc[tm]
    else:
        sub = tr

    n_tr = int(len(sub))
    if n_tr > 0:
        ra = sub["ret"].to_numpy(np.float64)
        wins = ra[ra > 0]
        losses = ra[ra <= 0]
        wr = float((ra > 0).mean() * 100.0)
        mean_r = float(ra.mean() * 100.0)
        med_r = float(np.median(ra) * 100.0)
        hd = float(sub["hold_days"].mean())
        plr = (float(wins.mean()) / abs(float(losses.mean()))) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (99.0 if len(wins) else 0.0)
        sr = np.sort(ra)
        ex3 = mult
        for rt in sr[-min(3, len(sr)):]:
            if rt > 0:
                ex3 /= max(0.05, 1.0 + float(rt))
        by_s = sub["strat"].value_counts().to_dict()
        mean_by_s = {k: round(float(g["ret"].mean() * 100.0), 2) for k, g in sub.groupby("strat")}
    else:
        wr = mean_r = med_r = hd = plr = 0.0
        ex3 = mult
        by_s, mean_by_s = {}, {}

    hf = res["held_frac"][m]
    util_pct = float(hf.mean() * 100.0)
    return {
        "n": n_tr,
        "wr_pct": round(wr, 1),
        "mean_pct": round(mean_r, 2),
        "med_pct": round(med_r, 2),
        "mult": round(mult, 4),
        "ret_pct": round(ret_pct, 2),
        "ex3_mult": round(ex3, 4),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "bps_per_day": round(bps_per_day, 2),
        "avg_hold_days": round(hd, 2),
        "plr": round(plr, 2),
        "csi300_ret_pct": round(c3_ret_pct, 2),
        "excess_csi300_pp": round(excess_csi300_pp, 2),
        "util_pct": round(util_pct, 1),
        "n_days": n_days,
        "by_strat": by_s,
        "mean_by_strat": mean_by_s,
    }


def yearly_is_check(res: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        y: slice_continuous_7metrics(res, f"{y}-01-01", f"{y}-12-31")
        for y in ("2021", "2022", "2023")
    }
