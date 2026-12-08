#!/usr/bin/env python3
"""Build strictly causal 39-PM Union5Y10Y quarterly signals (wt >= 1.0%, Floor 30 default for V4)."""
from __future__ import annotations

import bisect
import importlib.util
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OPS_DIR = Path(__file__).resolve().parent
HOT_DEPS = ROOT / "sim-portfolio/data/us_hot_deps"
THEME = ROOT / "research/themes/us_buyside_scoring_30y_20261207"
OUT_PARQUET = HOT_DEPS / "pm_causal_quarterly_signals_union5y10y.parquet"
ROSTER_JSON = HOT_DEPS / "permanent_tracking_roster_ready.json"


def _load(name: str, rel: str) -> Any:
    cand = OPS_DIR / Path(rel).name
    p = cand if cand.exists() else (THEME / rel)
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_union5y10y_pm_parquet(out_path: Path = OUT_PARQUET, min_wt_holder: float = 0.01) -> pd.DataFrame:
    pm_eng = _load("pm_eng", "scripts/02_build_pm_30_10_5_3y_engine.py")
    hof = pm_eng.load_hof_module()
    cal_dates, _, spy_arr, px_mat, tk_to_col, first_idx, last_idx, delisted_meta = pm_eng.build_fast_pricedb(hof)
    qdf, pos_df = pm_eng.load_panel_and_pm_quarters(
        hof, cal_dates, spy_arr, px_mat, tk_to_col, first_idx, last_idx, delisted_meta, recompute_pm=False,
    )

    std_qs = sorted([q for q in pos_df["cal_q"].unique() if "1999-03-31" <= q <= "2026-09-30"])
    q_cutoffs: Dict[str, Any] = {}
    for q in std_qs:
        sub_f = pos_df[(pos_df["cal_q"] == q) & (pos_df["lag_days"] <= 60) & (pos_df["lag_days"] >= 0)]
        fd_max = str(sub_f["filing_date"].max())
        e_idx = bisect.bisect_right(cal_dates, fd_max)
        q_cutoffs[q] = (fd_max, cal_dates[e_idx] if e_idx < len(cal_dates) else None)

    pm_q_wts, pm_q_list = {}, {}
    for (mgr, cq), g in pos_df.groupby(["manager", "cal_q"]):
        fd = str(g["filing_date"].iloc[0])
        pm_q_wts[(mgr, cq)] = (
            fd, dict(zip(g["sig_ticker"], g["wt"])), set(g[g["rank"] <= 5]["sig_ticker"]),
            dict(zip(g["sig_ticker"], g["issuer"])),
        )
        pm_q_list.setdefault(mgr, []).append(cq)
    for mgr in pm_q_list:
        pm_q_list[mgr] = sorted(pm_q_list[mgr])

    rows: List[Dict[str, Any]] = []
    q3_pms: List[str] = []
    for cq in std_qs:
        fd_max, entry_td = q_cutoffs[cq]
        if entry_td is None:
            continue
        sc = pm_eng.score_pms_at_quarter(qdf, cq, cutoff_td=entry_td, include_t=False, min_q_30y=76)
        act = sc[sc["status"] == "active"]
        sel: Dict[str, float] = {}
        for r in act.itertuples(index=False):
            c_ok = (r.composite_excess_pp is not None) and np.isfinite(r.composite_excess_pp) and (r.composite_excess_pp > 0)
            g_ok = ((r.ex_5y is not None and np.isfinite(r.ex_5y) and r.ex_5y > 0)
                    or (r.ex_10y is not None and np.isfinite(r.ex_10y) and r.ex_10y > 0))
            if c_ok:
                sel[r.manager] = min(float(r.composite_excess_pp), 12.0)
            elif g_ok:
                best_g = max(float(v) for v in (r.ex_10y, r.ex_5y) if v is not None and np.isfinite(v))
                sel[r.manager] = min(max(best_g, 0.25), 12.0)
        active_filers = {m: w for m, w in sel.items() if (m, cq) in pm_q_wts and pm_q_wts[(m, cq)][0] <= fd_max}
        if cq == "2026-09-30":
            q3_pms = sorted(active_filers.keys())
        w_sum = sum(active_filers.values())
        if w_sum <= 0:
            continue

        stk: Dict[str, Dict[str, Any]] = {}
        for mgr, sk_wt in active_filers.items():
            w_norm = sk_wt / w_sum
            _, wmap, t5set, iss_map = pm_q_wts[(mgr, cq)]
            idx_q = bisect.bisect_left(pm_q_list[mgr], cq)
            w_m1 = pm_q_wts[(mgr, pm_q_list[mgr][idx_q - 1])][1] if idx_q >= 1 else {}
            w_m2 = pm_q_wts[(mgr, pm_q_list[mgr][idx_q - 2])][1] if idx_q >= 2 else {}
            for tk, w_t in wmap.items():
                if w_t < 0.005:
                    continue
                rec = stk.setdefault(tk, {"issuer": iss_map.get(tk, tk), "n_h": 0, "conv": 0.0, "inc2q": 0.0, "n_add": 0, "top5": 0, "holders": [], "adds": []})
                rec["conv"] += w_norm * w_t
                if w_t >= min_wt_holder:
                    rec["n_h"] += 1
                    rec["holders"].append((w_t, f"{mgr}({w_t*100:.1f}%)"))
                if tk in t5set:
                    rec["top5"] += 1
                p1_w, p2_w = w_m1.get(tk, 0.0), w_m2.get(tk, 0.0)
                if w_t >= p1_w - 0.002:
                    step = 0.5 * max(0.0, w_t - p1_w) + 0.5 * max(0.0, w_t - p2_w)
                    rec["inc2q"] += w_norm * step
                    if w_t >= 0.02 and ((w_t - p1_w >= 0.015) or (w_t - p2_w >= 0.015)):
                        rec["n_add"] += 1
                        rec["adds"].append((step, f"{mgr}(+{step*100:.1f}pp)"))
        for tk, r in stk.items():
            rows.append({
                "report_date": cq, "filing_date_max": fd_max, "entry_td": entry_td, "ticker": tk, "issuer": r["issuer"],
                "n_winning_pms_active": len(active_filers), "pm_win_n_holders": r["n_h"],
                "pm_win_wtd_conviction": round(r["conv"], 6), "pm_win_wtd_wt_increase_2q": round(r["inc2q"], 6),
                "pm_win_n_new_or_add_2q": r["n_add"], "pm_win_top5_count": r["top5"],
                "pm_win_holders_detail": "; ".join(x[1] for x in sorted(r["holders"], reverse=True)[:8]),
                "pm_win_add_2q_detail": "; ".join(x[1] for x in sorted(r["adds"], reverse=True)[:6]),
            })
    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"Built {out_path.name}: rows={len(out_df)} | Q3_2026 active_pms={len(q3_pms)}")
    return out_df


if __name__ == "__main__":
    build_union5y10y_pm_parquet()
