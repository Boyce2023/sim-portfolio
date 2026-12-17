#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_common.py — Shared strict-PIT metrics, Luck-Strip, BH-FDR, and S6.1 swap helpers for W5."""
from __future__ import annotations

import math, os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

WINDOWS_5Y = [
    ("IS_21_24", "2021-11-15", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-12-16"),
    ("2026", "2026-01-01", "2026-12-16"),
    ("2026H2", "2026-07-01", "2026-12-16"),
    ("5Y", "2021-11-15", "2026-12-16"),
]


def ret80_to_120(r80: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + r80) / 0.992 * 0.988 - 1.0


def ret30_to_80(r30: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + r30) / 0.997 * 0.992 - 1.0


def summarize_trades(r80_arr: np.ndarray) -> dict[str, Any]:
    r80 = np.asarray(r80_arr, dtype=float)
    r80 = r80[np.isfinite(r80)]
    n = int(len(r80))
    if n == 0:
        return {
            "n": 0, "wr80%": 0.0, "wr120%": 0.0, "avg80%": 0.0, "avg120%": 0.0,
            "med80%": 0.0, "l8_80%": 0.0, "l8_120%": 0.0,
            "exTop2_avg80%": 0.0, "exTop2_avg120%": 0.0, "nav80x": 1.0, "nav120x": 1.0, "pval": 1.0,
        }
    r120 = ret80_to_120(r80)
    sr80, sr120 = np.sort(r80), np.sort(r120)
    t2_80 = sr80[:-2] if n > 2 else sr80
    t2_120 = sr120[:-2] if n > 2 else sr120
    pval = float(stats.ttest_1samp(r80, 0.0).pvalue) if n >= 3 and np.std(r80) > 1e-12 else 1.0
    return {
        "n": n,
        "wr80%": round(float((r80 > 0).mean() * 100.0), 1),
        "wr120%": round(float((r120 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2),
        "avg120%": round(float(r120.mean() * 100.0), 2),
        "med80%": round(float(np.median(r80) * 100.0), 2),
        "l8_80%": round(float((r80 <= -0.08).mean() * 100.0), 1),
        "l8_120%": round(float((r120 <= -0.08).mean() * 100.0), 1),
        "exTop2_avg80%": round(float(t2_80.mean() * 100.0), 2),
        "exTop2_avg120%": round(float(t2_120.mean() * 100.0), 2),
        "nav80x": round(float(np.prod(1.0 + r80)), 3),
        "nav120x": round(float(np.prod(1.0 + r120)), 3),
        "pval": round(pval, 4),
    }


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def welch_diff_pval(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3 or (np.std(a) < 1e-12 and np.std(b) < 1e-12):
        return 1.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def eval_single_slot_periods_df(
    tdf: pd.DataFrame, cal: list[str], c300: np.ndarray,
    dt_col: str = "dt", ret80_col: str = "net_ret_080",
    windows: list[tuple[str, str, str]] = WINDOWS_5Y,
) -> dict[str, dict[str, Any]]:
    """Run non-overlapping single-slot 80/120bps MTM evaluation from trade rows."""
    d2i = {d: i for i, d in enumerate(cal)}
    cal_arr = np.asarray(cal, dtype="<U10")
    m80 = np.ones(len(cal), dtype=np.float64)
    m120 = np.ones(len(cal), dtype=np.float64)
    picked_rows = []
    if tdf is not None and not tdf.empty:
        df_s = tdf.copy()
        if "is_untrig" in df_s.columns:
            df_s = df_s[~df_s["is_untrig"].astype(bool)]
        sort_cols = [c for c in [dt_col, "_sc_use", "sort_key_extra", "c6"] if c in df_s.columns]
        asc = [True if c in (dt_col, "c6") else False for c in sort_cols]
        df_s = df_s.sort_values(sort_cols, ascending=asc)
        busy_until = ""
        for _, g in df_s.groupby(dt_col, sort=True):
            dt = str(g[dt_col].iloc[0])[:10]
            if dt <= busy_until:
                continue
            r = g.iloc[0]
            ed = str(r.get("exit_dt", dt))[:10]
            busy_until = ed
            picked_rows.append(r)
            r80 = float(r[ret80_col])
            r120 = float(ret80_to_120(r80))
            pairs = r.get("mtm_pairs_030", None)
            if pairs:
                r30 = float(r.get("net_ret_030", (1.0 + r80) / 0.992 * 0.997 - 1.0))
                rat80 = (1.0 + r80) / max(1e-8, 1.0 + r30)
                rat120 = (1.0 + r120) / max(1e-8, 1.0 + r30)
                vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
                for ki, (ti, mv) in enumerate(vp):
                    m80[ti] *= (mv * rat80 if ki == len(vp) - 1 else mv)
                    m120[ti] *= (mv * rat120 if ki == len(vp) - 1 else mv)
            elif ed in d2i:
                m80[d2i[ed]] *= (1.0 + r80)
                m120[d2i[ed]] *= (1.0 + r120)
    pk = pd.DataFrame(picked_rows)
    dr80, dr120 = m80 - 1.0, m120 - 1.0
    out: dict[str, dict[str, Any]] = {}
    for wn, lo, hi in windows:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s80, s120, c3 = dr80[m], dr120[m], c300[m]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        nav120 = float(np.prod(1.0 + s120)) if len(s120) else 1.0
        c3x = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv120 = np.cumprod(1.0 + s120) if len(s120) else np.array([1.0])
        pk120 = np.maximum.accumulate(np.concatenate([[1.0], cv120]))[1:]
        mdd120 = float(np.min(cv120 / pk120 - 1.0) * 100.0) if len(cv120) else 0.0
        st = pk[(pk[dt_col] >= lo) & (pk[dt_col] <= hi)] if not pk.empty else pd.DataFrame()
        r80 = st[ret80_col].to_numpy(float) if not st.empty else np.array([])
        ts = summarize_trades(r80)
        sr80 = np.sort(r80); sr120 = np.sort(ret80_to_120(r80)) if len(r80) else np.array([])
        out[wn] = {
            **ts,
            "slot_nav80x": round(nav80, 4), "slot_nav120x": round(nav120, 4),
            "exTop2_80x": round(float(np.prod(1.0 + sr80[:-2])) if len(sr80) > 2 else 1.0, 3),
            "exTop2_120x": round(float(np.prod(1.0 + sr120[:-2])) if len(sr120) > 2 else 1.0, 3),
            "mdd120%": round(mdd120, 2),
            "c300x": round(c3x, 4),
            "ex300_120pp": round((nav120 - c3x) * 100.0, 2),
        }
    return out


def _mtm_to_80_json(pairs: Any, r80: float, r30: float | None, ed: str) -> str:
    import json
    if pairs:
        r30_v = float(r30) if (r30 is not None and np.isfinite(r30)) else ((1.0 + r80) / 0.992 * 0.997 - 1.0)
        rat = (1.0 + r80) / max(1e-8, 1.0 + r30_v)
        out = [[str(d)[:10], float(mv)] for d, mv in pairs]
        out[-1][1] = float(out[-1][1]) * rat
        return json.dumps(out)
    return json.dumps([[str(ed)[:10], float(1.0 + r80)]])


def format_s61_rows_from_trades(
    tdf: pd.DataFrame, base_ref: pd.DataFrame, strat: str, prio: float,
) -> pd.DataFrame:
    """Format daily top1 strategy rows to match S6.1 schema, preserving base_ref columns when matched."""
    sid = f"s_{strat}"
    if tdf is None or tdf.empty:
        return pd.DataFrame(columns=base_ref.columns)
    ref_map = {(str(r["buy_date"])[:10], str(r["code6"]).zfill(6)): r for _, r in base_ref.iterrows()}
    rows = []
    for _, r in tdf.iterrows():
        bd = str(r["dt"])[:10]
        c6 = str(r["c6"]).zfill(6)
        k = (bd, c6)
        r80 = float(r["net_ret_080"])
        r30 = r.get("net_ret_030", None)
        ed = str(r["exit_dt"])[:10]
        if k in ref_map:
            row = ref_map[k].to_dict()
            changed = (abs(r80 - float(row["net_ret"])) > 1e-6) or (ed != str(row["exit_date"])[:10])
            row["score"] = float(r["score"])
            row["net_ret"] = r80
            row["exit_date"] = ed
            row["exit_hhmm"] = int(r["exit_hhmm"])
            row["is_untrig"] = bool(r["is_untrig"])
            if changed:
                row["mtm_pairs_json"] = _mtm_to_80_json(r.get("mtm_pairs_030"), r80, r30, ed)
            rows.append(row)
        else:
            row = {col: np.nan for col in base_ref.columns}
            row.update({
                "buy_date": bd, "buy_hhmm": int(r.get("buy_hhmm", 925)),
                "exit_date": ed, "exit_hhmm": int(r["exit_hhmm"]),
                "code6": c6, "name": str(r.get("name", "")),
                "strategy": strat, "sid": sid, "tier": f"{strat}_W5",
                "score": float(r["score"]), "net_ret": r80,
                "is_untrig": bool(r["is_untrig"]), "prio": float(prio),
                "tie_amt_bps": 0.0, "zdjk_active": float(r.get("zdjk_active", 0.0)),
                "reg_risk_10d": float(r.get("reg_risk_10d", 0.0)),
                "space_10d100_t1": float(r.get("space_10d100_t1", 0.0)),
                "space_30d200_t1": float(r.get("space_30d200_t1", 0.0)),
                "t1_max_dt": r.get("t1_max_dt", np.nan),
                "t1_dt_cnt": r.get("t1_dt_cnt", np.nan),
                "t1_wave1_dt": r.get("t1_wave1_dt", np.nan),
                "t1_wave2_dt": r.get("t1_wave2_dt", np.nan),
                "pos20_cc": float(r.get("pos20_cc", np.nan)),
                "days_since_peak_60d": float(r.get("days_since_peak_60d", np.nan)),
            })
            row["mtm_pairs_json"] = _mtm_to_80_json(r.get("mtm_pairs_030"), r80, r30, ed)
            rows.append(row)
    return pd.DataFrame(rows, columns=base_ref.columns) if rows else pd.DataFrame(columns=base_ref.columns)


def swap_strategy_in_s61(ctx: dict[str, Any], strat: str, top1_df: pd.DataFrame, prio: float, base_kind: str = "P0"):
    """Replace strategy `strat` rows in v2, v3, ve (<= 2026-11-27) using top1_df."""
    import _w5_s61 as s61
    v2b = ctx["v2_p0"] if base_kind == "P0" else ctx["v2_fj"]
    v3b = ctx["v3_p0"] if base_kind == "P0" else ctx["v3_fj"]
    veb = ctx["ve_p0"] if base_kind == "P0" else ctx["ve_fj"]
    ref_all = pd.concat([ctx["v2_p0"], ctx["v3_p0"]], ignore_index=True)
    ref_s = ref_all[ref_all["strategy"] == strat]

    t_is = top1_df[top1_df["dt"] <= "2024-12-31"]
    t_oos = top1_df[(top1_df["dt"] >= "2025-01-01") & (top1_df["dt"] <= "2026-11-27")]
    t_ext = top1_df[(top1_df["dt"] >= "2026-01-01") & (top1_df["dt"] <= "2026-11-27")]

    r2 = format_s61_rows_from_trades(t_is, ref_s, strat, prio)
    r3 = format_s61_rows_from_trades(t_oos, ref_s, strat, prio)
    re_ = format_s61_rows_from_trades(t_ext, ref_s, strat, prio)

    if base_kind != "P0":
        r2 = s61.apply_f_joint(r2) if not r2.empty else r2
        r3 = s61.apply_f_joint(r3) if not r3.empty else r3
        re_ = s61.apply_f_joint(re_) if not re_.empty else re_

    v2_new = pd.concat([v2b[v2b["strategy"] != strat], r2], ignore_index=True)
    v3_new = pd.concat([v3b[v3b["strategy"] != strat], r3], ignore_index=True)
    ve_new = pd.concat([veb[veb["strategy"] != strat], re_], ignore_index=True)
    return v2_new, v3_new, ve_new
