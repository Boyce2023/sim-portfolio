#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_yf_metrics_lib.py — D15 dual-accounting metrics, monthly table, and Gate V3 statistical audits."""
from __future__ import annotations

import itertools
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _yf_data_lib as ydl  # noqa: E402


def vec_stats(arr: np.ndarray) -> dict[str, Any]:
    if len(arr) == 0:
        return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "ex3_pct": 0.0, "plr": 0.0}
    wr = float(np.mean(arr > 0) * 100.0)
    mn = float(np.mean(arr) * 100.0)
    md = float(np.median(arr) * 100.0)
    sr = np.sort(arr)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else mn
    w, l = arr[arr > 0], arr[arr <= 0]
    plr = float(np.mean(w) / abs(np.mean(l))) if (len(w) and len(l) and abs(np.mean(l)) > 1e-9) else 99.0
    return {
        "n": int(len(arr)), "wr_pct": round(wr, 2), "mean_pct": round(mn, 2),
        "med_pct": round(md, 2), "ex3_pct": round(ex3, 2), "plr": round(plr, 2),
    }


def eval_sim_dual_epochs(
    name: str,
    sim30: dict[str, Any],
    sim80: dict[str, Any],
    all_cands_30: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute D15 dual-accounting metrics (Slot 30/80bps + Daily EW, ex3, CSI300/1000, monthly)."""
    cal = sim30["cal"]
    dr30, dr80 = sim30["dr"], sim80["dr"]
    c300, c1k = sim30["c300"], sim30["c1k"]
    tdf30, tdf80 = sim30["tdf"], sim80["tdf"]

    ew_s = pd.Series(dtype=float)
    dr_ew = np.zeros(len(cal), dtype=float)
    if all_cands_30 is not None and not all_cands_30.empty:
        ew_s = all_cands_30.groupby("buy_date")["net_ret"].mean()
        d2i = {d: i for i, d in enumerate(cal)}
        for dt_s, v in ew_s.items():
            if str(dt_s)[:10] in d2i:
                dr_ew[d2i[str(dt_s)[:10]]] = float(v)

    def _win(lo: str, hi: str) -> dict[str, Any]:
        m = (cal >= lo) & (cal <= hi)
        s30, s80 = dr30[m], dr80[m]
        c3, c1 = c300[m], c1k[m]
        nav30, nav80 = float(np.prod(1.0 + s30)), float(np.prod(1.0 + s80))
        c3_nav, c1_nav = float(np.prod(1.0 + c3)), float(np.prod(1.0 + c1))

        sub30 = tdf30[(tdf30["buy_date"] >= lo) & (tdf30["buy_date"] <= hi)] if not tdf30.empty else tdf30
        sub80 = tdf80[(tdf80["buy_date"] >= lo) & (tdf80["buy_date"] <= hi)] if not tdf80.empty else tdf80
        vs30 = vec_stats(sub30["net_ret"].to_numpy(float) if not sub30.empty else np.array([]))
        vs80 = vec_stats(sub80["net_ret"].to_numpy(float) if not sub80.empty else np.array([]))

        cv3 = np.cumprod(1.0 + s30)
        pk3 = np.maximum.accumulate(np.concatenate([[1.0], cv3]))[1:]
        mdd30 = float(np.max((pk3 - cv3) / np.maximum(pk3, 1e-12)) * 100.0) if len(cv3) else 0.0

        cv8 = np.cumprod(1.0 + s80)
        pk8 = np.maximum.accumulate(np.concatenate([[1.0], cv8]))[1:]
        mdd80 = float(np.max((pk8 - cv8) / np.maximum(pk8, 1e-12)) * 100.0) if len(cv8) else 0.0

        nd = max(1, int(m.sum()))
        cagr30 = (nav30 ** (242.0 / nd) - 1.0) * 100.0 if nav30 > 0 else -100.0
        sd30 = float(np.std(s30, ddof=1)) if len(s30) > 1 else 0.0
        sh30 = float(np.mean(s30) / sd30 * np.sqrt(242.0)) if sd30 > 1e-12 else 0.0
        calmar30 = cagr30 / max(mdd30, 1e-4)

        ew_sub = ew_s[(ew_s.index >= lo) & (ew_s.index <= hi)] if not ew_s.empty else ew_s
        ew_vs = vec_stats(ew_sub.to_numpy(float) if len(ew_sub) else np.array([]))
        ew_nav = float(np.prod(1.0 + dr_ew[m]))
        return {
            "slot": {
                **vs30, "nav": round(nav30, 4), "nav_80bps": round(nav80, 4),
                "mean_80_pct": vs80["mean_pct"], "ex3_80_pct": vs80["ex3_pct"], "wr_80_pct": vs80["wr_pct"],
                "mdd_pct": round(mdd30, 2), "mdd_80_pct": round(mdd80, 2),
                "sharpe": round(sh30, 3), "calmar": round(calmar30, 2), "cagr_pct": round(cagr30, 2),
                "csi300_nav": round(c3_nav, 4), "csi300_ex_pp": round((nav30 - c3_nav) * 100.0, 2),
                "csi1000_nav": round(c1_nav, 4), "csi1000_ex_pp": round((nav30 - c1_nav) * 100.0, 2),
                "strats": sub30["strategy"].value_counts().to_dict() if not sub30.empty else {},
            },
            "daily_ew": {**ew_vs, "nav": round(ew_nav, 4), "csi300_ex_pp": round((ew_nav - c3_nav) * 100.0, 2)},
        }

    months = sorted(set(str(d)[:7] for d in cal))
    m_rows = []
    for ym in months:
        mm = np.array([str(d)[:7] == ym for d in cal], dtype=bool)
        mr30 = float(np.prod(1.0 + dr30[mm]) - 1.0) * 100.0
        mr80 = float(np.prod(1.0 + dr80[mm]) - 1.0) * 100.0
        mc3 = float(np.prod(1.0 + c300[mm]) - 1.0) * 100.0
        mc1 = float(np.prod(1.0 + c1k[mm]) - 1.0) * 100.0
        cv_m = np.cumprod(1.0 + dr30[mm])
        pk_m = np.maximum.accumulate(np.concatenate([[1.0], cv_m]))[1:]
        mdd_m = float(np.max((pk_m - cv_m) / np.maximum(pk_m, 1e-12)) * 100.0) if len(cv_m) else 0.0
        st_m = tdf30[tdf30["buy_date"].str[:7] == ym] if not tdf30.empty else tdf30
        m_rows.append({
            "ym": ym, "n": int(len(st_m)),
            "ret_30_pct": round(mr30, 2), "ret_80_pct": round(mr80, 2),
            "csi300_pct": round(mc3, 2), "csi1000_pct": round(mc1, 2),
            "excess_300_pp": round(mr30 - mc3, 2), "mdd_pct": round(mdd_m, 2),
            "wr_pct": round(float((st_m["net_ret"] > 0).mean() * 100.0), 1) if len(st_m) else None,
        })

    return {
        "name": name,
        "DEV_2025": _win(ydl.DEV_LO, ydl.DEV_HI),
        "OOS_2026": _win(ydl.OOS_LO, ydl.OOS_HI),
        "FULL": _win(ydl.DEV_LO, ydl.OOS_HI),
        "monthly": m_rows,
        "yield_cnt": len(sim30["yield_events"]),
        "kept_strong_cnt": len(sim30["kept_strong_events"]),
        "limitdown_blocked_cnt": len(sim30["limitdown_blocked"]),
    }


def compute_sleeve_gate_v3_metrics(
    assets: dict[str, Any],
    legs: set[str],
    preempt_policy: str = "always",
    yield_scope: str = "925_only",
) -> dict[str, Any]:
    """Compute Gate V3 metrics: truncation drift, selection alpha, Spearman, threshold cliff, PBO, tie_rate."""
    u_full, u_trunc = assets["u_full"], assets["u_trunc"]
    d20 = assets["d20"]

    # 1. Truncation drift on 2025-12-31
    r_full = ydl.build_20cm_morning_records(u_full, d20, assets["mkt_risk_full"], assets["stk_inst_full"], legs, "v11_4b_hybrid")
    r_tr = ydl.build_20cm_morning_records(u_trunc, d20, assets["mkt_risk_tr"], assets["stk_inst_tr"], legs, "v11_4b_hybrid")
    df_f25 = pd.DataFrame([x for x in r_full["030"] if x["buy_date"] <= ydl.DEV_HI]).sort_values(["buy_date", "code6"]).reset_index(drop=True)
    df_t25 = pd.DataFrame(r_tr["030"]).sort_values(["buy_date", "code6"]).reset_index(drop=True)
    assert len(df_f25) == len(df_t25), f"Trunc len mismatch: {len(df_f25)} vs {len(df_t25)}"
    sc_diff = float(np.max(np.abs(df_f25["score"].to_numpy(float) - df_t25["score"].to_numpy(float))))
    ret_diff = float(np.max(np.abs(df_f25["net_ret"].to_numpy(float) - df_t25["net_ret"].to_numpy(float))))
    trunc_drift = max(sc_diff, ret_diff)

    # 2. Selection alpha & Spearman on OOS morning 20cm base pool
    ns = ydl.sc31.compute_dev_norm_stats(u_full)
    all_scored = ydl.sc31.build_unified_candidates(u_full, ns, None, ydl.FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True, return_all_scored=True)
    all_morn_oos = all_scored[all_scored["leg"].isin(legs) & (all_scored["dt"] >= ydl.OOS_LO)].copy()
    all_morn_oos["net_030"] = (1.0 + all_morn_oos["ret_gross"].to_numpy(float)) * (1.0 - 0.0030) - 1.0
    base_ew_oos = float(all_morn_oos.groupby("dt")["net_030"].mean().mean() * 100.0)

    sel_df_oos = pd.DataFrame([x for x in r_full["030"] if x["buy_date"] >= ydl.OOS_LO])
    sel_ew_oos = float(sel_df_oos.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
    sel_alpha_oos_pp = round(sel_ew_oos - base_ew_oos, 3)

    all_elig = all_morn_oos[all_morn_oos["score"] >= 55.0].copy()
    all_elig["q5"] = pd.qcut(all_elig["score"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    q5_means = [round(float(all_elig.loc[all_elig["q5"] == q, "net_030"].mean() * 100.0), 3) for q in [1, 2, 3, 4, 5]]
    spearman = round(float(stats.spearmanr([1, 2, 3, 4, 5], q5_means).statistic), 4)

    # 3. Threshold cliff & CSCV PBO across thr_uni in [66, 68, 70, 72, 74]
    import _yf_sim_engine as yse
    cliff_pts, dr_cols = [], []
    for tv in (66.0, 68.0, 70.0, 72.0, 74.0):
        rt = ydl.build_20cm_morning_records(u_full, d20, assets["mkt_risk_full"], assets["stk_inst_full"], legs, "v11_4b_hybrid", thr_uni=tv)
        s3 = yse.run_unified_s4_yield_sim(assets, "030", rt["030"], preempt_policy, yield_scope, use_zero_code6=True)
        dr_cols.append(s3["dr"])
        sub_o = pd.DataFrame([x for x in rt["030"] if x["buy_date"] >= ydl.OOS_LO])
        ew_m = float(sub_o.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_o.empty else 0.0
        m26 = s3["cal"] >= ydl.OOS_LO
        cliff_pts.append({
            "thr": tv, "n_20cm": len(rt["030"]), "oos_ew_pct": round(ew_m, 3),
            "oos_s4_nav": round(float(np.prod(1.0 + s3["dr"][m26])), 2),
        })
    max_cliff = round(max(abs(cliff_pts[i + 1]["oos_ew_pct"] - cliff_pts[i]["oos_ew_pct"]) for i in range(len(cliff_pts) - 1)), 3)

    # 8-block CSCV PBO on full 441-day S4+Yield daily returns
    mat = np.column_stack(dr_cols)
    blocks = np.array_split(mat, 8, axis=0)
    ranks_pbo = []
    for is_idx in itertools.combinations(range(8), 4):
        os_idx = [i for i in range(8) if i not in is_idx]
        is_m = np.vstack([blocks[i] for i in is_idx])
        os_m = np.vstack([blocks[i] for i in os_idx])
        is_s = np.mean(is_m, axis=0) / (np.std(is_m, axis=0) + 1e-8)
        os_s = np.mean(os_m, axis=0) / (np.std(os_m, axis=0) + 1e-8)
        bj = int(np.argmax(is_s))
        ranks_pbo.append(float(np.sum(os_s <= os_s[bj])) / (len(cliff_pts) + 1.0))
    pbo = round(float(np.mean(np.array(ranks_pbo) < 0.5)), 4)

    # 4. Tie rate (zero code6)
    df_all = pd.DataFrame(r_full["030"])
    tie_cnt = df_all.groupby(["buy_date", "score", "tie_amt_bps"]).size()
    tie_rate = round(float((tie_cnt > 1).mean()), 6) if len(tie_cnt) else 0.0

    return {
        "truncation_drift": trunc_drift,
        "base_pool_oos_ew_pct": round(base_ew_oos, 3),
        "sel_ew_oos_pct": round(sel_ew_oos, 3),
        "selection_alpha_oos_pp": sel_alpha_oos_pp,
        "quintile_oos_means_pct": q5_means,
        "spearman": spearman,
        "cliff_pts": cliff_pts,
        "max_threshold_cliff_pp": max_cliff,
        "pbo": pbo,
        "tie_rate": tie_rate,
    }
