#!/usr/bin/env python3
"""Exp 1 pain-point diagnostic, plateau, and true rolling Walk-Forward helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from meeting_common import WEIGHT_GRID


def _fwd_open_ret(env, t_ent: int, j: int, hold: int, net_mult: float) -> float:
    t_ex = min(int(env.last_idx[j]), int(t_ent + hold))
    p0 = float(env.adj_open[t_ent, j])
    p1 = float(env.adj_open[t_ex, j])
    if not (np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0):
        return np.nan
    return float((p1 / p0) * net_mult - 1.0)


def compute_sw2_overlap_metrics(trades_df: pd.DataFrame, env, stock_sw2_rank: np.ndarray) -> dict:
    """Compute Top-5 / Top-10 SW2 overlap rates for Burst and Stage-2 CD4 trades."""
    if trades_df is None or len(trades_df) == 0:
        return {"burst_top5_pct": 0.0, "burst_top10_pct": 0.0, "cd4_top5_pct": 0.0, "cd4_top10_pct": 0.0}
    bu = trades_df[trades_df["leg"] == "Burst"].copy()
    if len(bu) == 0:
        return {"burst_top5_pct": 0.0, "burst_top10_pct": 0.0, "cd4_top5_pct": 0.0, "cd4_top10_pct": 0.0}
    sig_t = np.maximum(0, bu["entry_t"].to_numpy(int) - 1)
    j_arr = bu["j"].to_numpy(int)
    rks = np.array([int(stock_sw2_rank[int(t), int(j)]) for t, j in zip(sig_t, j_arr)], dtype=np.int16)
    cd4_mask = (bu["stage"].astype(str) == "CD4_UX2_W2AC").to_numpy(bool)
    out = {
        "n_burst": int(len(bu)),
        "burst_top5_pct": round(float((rks <= 5).mean() * 100.0), 1),
        "burst_top10_pct": round(float((rks <= 10).mean() * 100.0), 1),
        "burst_med_sw2_rk": float(np.median(rks)),
        "n_cd4": int(cd4_mask.sum()),
        "cd4_top5_pct": round(float((rks[cd4_mask] <= 5).mean() * 100.0), 1) if cd4_mask.any() else 0.0,
        "cd4_top10_pct": round(float((rks[cd4_mask] <= 10).mean() * 100.0), 1) if cd4_mask.any() else 0.0,
        "cd4_med_sw2_rk": float(np.median(rks[cd4_mask])) if cd4_mask.any() else 999.0,
    }
    return out


def run_pain_point_diagnostic(env, ks_eng, bl_base: dict, feats: dict) -> dict:
    """Quantitative pain-point diagnosis on S1_V41_W1_KS Burst & Stage-2 CD4 entries."""
    tr = bl_base["trades"].copy()
    stock_sw2_rank = feats["stock_sw2_rank"]
    p_cap = feats["S2_CAP_LDR"]
    p_fwd = feats["S2_FWD_ORDER"]
    p_swbr = feats["S2_SW_BR_LDR"]
    net_mult = (1.0 - 0.00175) / (1.0 + 0.00125)

    # Pre-check KS only for Top-5 SW2 eligible candidates on Burst entry days
    bu_tr = tr[tr["leg"] == "Burst"].copy()
    records = []
    for _, row in bu_tr.iterrows():
        t_ent = int(row["entry_t"])
        t_sig = t_ent - 1
        j = int(row["j"])
        rk_pick = int(stock_sw2_rank[t_sig, j])
        sw2_pick = env.sw2_names[int(env.sw_l2[t_sig, j])] if 0 <= env.sw_l2[t_sig, j] < len(env.sw2_names) else "未知"

        # CD4 candidate funnel size on Stage-2 signal day
        cd4_idx, _ = env.get_supp_candidates(t_sig, "CD4_UX2_W2AC")
        cd4_rks = stock_sw2_rank[t_sig, cd4_idx] if len(cd4_idx) else np.array([], dtype=np.int16)

        # Eligible Top-5 SW2 Dragon-1 pool at t_sig (<= T-1 PIT)
        dr1_row = 0.40 * (p_cap[t_sig].astype(np.float32) + 0.5) + 0.35 * (p_fwd[t_sig].astype(np.float32) + 0.5) + 0.25 * (p_swbr[t_sig].astype(np.float32) + 0.5)
        gap = env.adj_open[t_ent] / np.maximum(env.adj_c_ff[t_sig], 1e-9) - 1.0
        elig = (
            env.is_non_bj
            & (~env.is_st[t_sig])
            & (env.dl[t_sig] >= 60)
            & (env.amt20_yi[t_sig] >= 2.0)
            & env.buy_open[t_ent]
            & (gap >= -0.025)
            & (gap <= 0.055)
            & (stock_sw2_rank[t_sig] <= 5)
            & (dr1_row > 0.0)
        )
        ej = np.flatnonzero(elig)
        if len(ej) > 0:
            ev_ks = ks_eng.evaluate_pairs([env.dates[t_ent]] * len(ej), [env.tickers[k] for k in ej], mode="full_pit")
            ej = ej[~ev_ks["hard_kill"].to_numpy(bool)]

        best_dr1_r20, best_dr1_r40 = np.nan, np.nan
        ew5_r20, ew5_r40 = np.nan, np.nan
        best_dr1_tk = ""
        if len(ej) > 0:
            sc_ej = dr1_row[ej]
            j_best = int(ej[int(np.argmax(sc_ej))])
            best_dr1_tk = str(env.tickers[j_best])
            best_dr1_r20 = _fwd_open_ret(env, t_ent, j_best, 20, net_mult)
            best_dr1_r40 = _fwd_open_ret(env, t_ent, j_best, 40, net_mult)
            # One #1 Dragon-1 per Top-5 SW2 sector
            per_sec = {}
            for k in ej:
                sid = int(env.sw_l2[t_sig, k])
                if sid not in per_sec or dr1_row[k] > dr1_row[per_sec[sid]]:
                    per_sec[sid] = int(k)
            r20s = [_fwd_open_ret(env, t_ent, k, 20, net_mult) for k in per_sec.values()]
            r40s = [_fwd_open_ret(env, t_ent, k, 40, net_mult) for k in per_sec.values()]
            ew5_r20 = float(np.nanmean(r20s))
            ew5_r40 = float(np.nanmean(r40s))

        records.append({
            "entry_date": str(row["entry_date"]),
            "year": int(row["year"]),
            "stage": str(row["stage"]),
            "ticker": str(row["ticker"]),
            "sw2": sw2_pick,
            "sw2_rank": rk_pick,
            "in_top5_sw2": bool(rk_pick <= 5),
            "in_top10_sw2": bool(rk_pick <= 10),
            "cd4_pool_n": int(len(cd4_idx)),
            "cd4_pool_top5_n": int((cd4_rks <= 5).sum()) if len(cd4_rks) else 0,
            "cd4_pool_top10_n": int((cd4_rks <= 10).sum()) if len(cd4_rks) else 0,
            "pick_r20": _fwd_open_ret(env, t_ent, j, 20, net_mult),
            "pick_r40": _fwd_open_ret(env, t_ent, j, 40, net_mult),
            "dr1_best_tk": best_dr1_tk,
            "dr1_r20": best_dr1_r20,
            "dr1_r40": best_dr1_r40,
            "ew5_r20": ew5_r20,
            "ew5_r40": ew5_r40,
        })

    df_d = pd.DataFrame(records)

    def _agg(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "top5_sw2_overlap_pct": round(float(sub["in_top5_sw2"].mean() * 100.0), 1),
            "top10_sw2_overlap_pct": round(float(sub["in_top10_sw2"].mean() * 100.0), 1),
            "median_sw2_rank": float(sub["sw2_rank"].median()),
            "cd4_pool_mean_n": round(float(sub["cd4_pool_n"].mean()), 1),
            "cd4_pool_top5_mean_n": round(float(sub["cd4_pool_top5_n"].mean()), 2),
            "s1_r20_pct": round(float(sub["pick_r20"].mean() * 100.0), 2),
            "s1_r40_pct": round(float(sub["pick_r40"].mean() * 100.0), 2),
            "top5_dr1_best_r20_pct": round(float(sub["dr1_r20"].mean() * 100.0), 2),
            "top5_dr1_best_r40_pct": round(float(sub["dr1_r40"].mean() * 100.0), 2),
            "top5_dr1_ew5_r20_pct": round(float(sub["ew5_r20"].mean() * 100.0), 2),
            "top5_dr1_ew5_r40_pct": round(float(sub["ew5_r40"].mean() * 100.0), 2),
            "gap_s1_minus_best_dr1_r20_pp": round(float((sub["pick_r20"] - sub["dr1_r20"]).mean() * 100.0), 2),
            "gap_s1_minus_best_dr1_r40_pp": round(float((sub["pick_r40"] - sub["dr1_r40"]).mean() * 100.0), 2),
            "gap_s1_minus_ew5_dr1_r20_pp": round(float((sub["pick_r20"] - sub["ew5_r20"]).mean() * 100.0), 2),
            "gap_s1_minus_ew5_dr1_r40_pp": round(float((sub["pick_r40"] - sub["ew5_r40"]).mean() * 100.0), 2),
        }

    df_d["year_int"] = df_d["year"].astype(int)
    cd4_sub = df_d[df_d["stage"] == "CD4_UX2_W2AC"]
    return {
        "burst_all": _agg(df_d),
        "stage2_cd4_all": _agg(cd4_sub),
        "stage2_cd4_is1623": _agg(cd4_sub[cd4_sub["year_int"] <= 2023]),
        "stage2_cd4_oos2426": _agg(cd4_sub[cd4_sub["year_int"] >= 2024]),
        "burst_is1623": _agg(df_d[df_d["year_int"] <= 2023]),
        "burst_oos2426": _agg(df_d[df_d["year_int"] >= 2024]),
        "cd4_trades_detail": cd4_sub[["entry_date", "ticker", "sw2", "sw2_rank", "cd4_pool_n", "cd4_pool_top5_n", "pick_r20", "dr1_best_tk", "dr1_r20"]].to_dict("records"),
    }


def run_exp1_walk_forward(env, by_tk, shc, buc, sh30, H, make_hook_fn, family_variants: list[tuple[str, float]], base_bu_trades: pd.DataFrame) -> dict:
    """
    True rolling Walk-Forward 2020->2026: for each test year Y in 2020..2026,
    select weight w solely on IS years <= Y-1 (max Burst/Blended IS return subject to WR >= 88%),
    then collect test year Y trades strictly OOS.
    """
    from exp1_helpers import sim_burst_with_hook

    runs_by_w = {}
    for lbl, w in family_variants:
        bu, bl = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=make_hook_fn(w))
        tr_w = bl["trades"].copy()
        tr_w["year_int"] = tr_w["year"].astype(int)
        runs_by_w[w] = (lbl, bu, tr_w)

    wf_trades = []
    chosen_w_by_yr = {}
    for yr in range(2020, 2027):
        best_w = family_variants[0][1]
        best_score = -1e9
        for _, w in family_variants:
            tr_w = runs_by_w[w][2]
            tr_is = tr_w[tr_w["year_int"] < yr]
            gk_is = H.gk_summary(env, by_tk, tr_is, 30, d_end=f"{yr - 1}-12-31")["10Y"]
            if (gk_is.get("wr_pct") or 0.0) >= 88.0:
                sc = float(gk_is.get("ret_pct") or 0.0) * 0.7 + float(gk_is.get("calmar") or 0.0) * 100.0
                if sc > best_score:
                    best_score = sc
                    best_w = w
        chosen_w_by_yr[str(yr)] = best_w
        tr_y = runs_by_w[best_w][2]
        wf_trades.append(tr_y[tr_y["year_int"] == yr].copy())

    df_oos_wf = pd.concat(wf_trades, ignore_index=True) if wf_trades else pd.DataFrame()
    gk_wf_oos = H.gk_summary(env, by_tk, df_oos_wf, 30)
    tr_base = (H.sim_dual(env, shc, buc, 30)[2]["trades"] if base_bu_trades is None else base_bu_trades).copy()
    tr_base["year_int"] = tr_base["year"].astype(int)
    gk_base_2026 = H.gk_summary(env, by_tk, tr_base[tr_base["year_int"] >= 2020], 30)
    return {
        "chosen_w_by_year": chosen_w_by_yr,
        "wf_2020_2026_n": int(len(df_oos_wf)),
        "wf_2020_2026_ret_pct": gk_wf_oos["10Y"]["ret_pct"],
        "wf_2020_2026_wr_pct": gk_wf_oos["10Y"]["wr_pct"],
        "wf_2020_2026_mdd_pct": gk_wf_oos["10Y"]["mdd_pct"],
        "base_2020_2026_ret_pct": gk_base_2026["10Y"]["ret_pct"],
        "base_2020_2026_wr_pct": gk_base_2026["10Y"]["wr_pct"],
        "base_2020_2026_mdd_pct": gk_base_2026["10Y"]["mdd_pct"],
        "wf_beats_sealed": bool((gk_wf_oos["10Y"]["ret_pct"] or 0.0) > (gk_base_2026["10Y"]["ret_pct"] or 0.0)),
    }
