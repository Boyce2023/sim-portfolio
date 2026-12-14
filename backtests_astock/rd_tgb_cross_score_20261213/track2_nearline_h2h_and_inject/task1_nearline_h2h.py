#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task1_nearline_h2h.py — Buwen Spotlight: Near-Threshold Hot TGB vs Active Rank #1 H2H, Tie-Break & Empty-Day."""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t2_common import DENSE_HI, DENSE_LO, LONG_HI, LONG_LO, OUT_DIR, load_tgb_bundle
from _t2_pools import build_all_pools_long
from _atomic_joint_engine import assemble_with_hooks, init_s45_context
from run_partA_gate5 import _l4_f061_hook
import _jw_common as jwc  # noqa: E402

TRIGGERS = ["H1_strict_SA", "H2_strict_SAB", "H3_rel_bull", "H4_raw_pop2", "H5_raw_tot3"]

EDGE_BANDS: dict[str, list[tuple[str, float, float]]] = {
    "s_1to2": [("b1_[285,304.8)", 285.0, 304.8), ("b2_[270,304.8)", 270.0, 304.8), ("b3_[250,304.8)", 250.0, 304.8)],
    "s_2to3": [("b1_[85,90)", 85.0, 90.0), ("b2_[80,90)", 80.0, 90.0), ("b3_[75,90)", 75.0, 90.0)],
    "s_3to4": [("b1_[85,90)", 85.0, 90.0), ("b2_[80,90)", 80.0, 90.0), ("b3_[75,90)", 75.0, 90.0)],
    "s_4to5": [("b1_[108,114)", 108.0, 114.0), ("b2_[102,114)", 102.0, 114.0), ("b3_[95,114)", 95.0, 114.0)],
    "s_20cm_l4_v11": [("b1_[67,70)", 67.0, 70.0), ("b2_[64,70)", 64.0, 70.0), ("b3_[60,70)", 60.0, 70.0)],
    "s_20cm_l2_inst": [("b1_[67,70)", 67.0, 70.0), ("b2_[64,70)", 64.0, 70.0), ("b3_[60,70)", 60.0, 70.0)],
    "s_20cm_l1_lowopen": [("b1_[67,70)", 67.0, 70.0), ("b2_[64,70)", 64.0, 70.0), ("b3_[60,70)", 60.0, 70.0)],
    "s_high": [("b1_[83,88)", 83.0, 88.0), ("b2_[78,88)", 78.0, 88.0), ("b3_[73,88)", 73.0, 88.0)],
}


def _summarize_pairs(df: pd.DataFrame, window: str, mode: str, strat: str, band: str, trig: str) -> dict:
    if df.empty:
        return {}
    hr = df["hot_ret80%"].to_numpy(float)
    n_days = int(df["buy_date"].nunique())
    n_p = int(len(df))
    hot_dew = float(df.groupby("buy_date")["hot_ret80%"].mean().mean())
    base = {
        "window": window, "mode": mode, "strategy": strat, "edge_band": band, "trigger": trig,
        "n_match_days": n_days, "n_pairs": n_p,
        "hot_avg_ret%": round(float(hr.mean()), 2), "hot_dew%": round(hot_dew, 2),
        "hot_wr%": round(float((hr > 0).mean() * 100.0), 1),
        "hot_bl7%": round(float((hr < -7.0).mean() * 100.0), 1),
        "n_hot_untrig": int(df["hot_is_untrig"].sum()),
    }
    if "rk1_ret80%" in df.columns and df["rk1_ret80%"].notna().any():
        rr = df["rk1_ret80%"].to_numpy(float)
        rk1_dew = float(df.groupby("buy_date")["rk1_ret80%"].mean().mean())
        base.update({
            "hot_win_vs_rk1%": round(float((hr > rr).mean() * 100.0), 1),
            "rk1_avg_ret%": round(float(rr.mean()), 2), "rk1_dew%": round(rk1_dew, 2),
            "spread_pp": round(float(hr.mean() - rr.mean()), 2),
            "rk1_wr%": round(float((rr > 0).mean() * 100.0), 1),
            "rk1_bl7%": round(float((rr < -7.0).mean() * 100.0), 1),
            "n_rk1_untrig": int(df["rk1_is_untrig"].sum()),
        })
    else:
        base.update({
            "hot_win_vs_rk1%": np.nan, "rk1_avg_ret%": np.nan, "rk1_dew%": np.nan,
            "spread_pp": np.nan, "rk1_wr%": np.nan, "rk1_bl7%": np.nan, "n_rk1_untrig": 0,
        })
    return base


def _make_pair(mode: str, strat: str, band: str, trig: str, bd: str, rk1: pd.Series | None,
               hot: pd.Series, n_hot_cands: int = 1) -> dict:
    hr = float(hot["net_ret_080"]) * 100.0
    rr = float(rk1["net_ret_080"]) * 100.0 if rk1 is not None else np.nan
    return {
        "mode": mode, "strategy": strat, "edge_band": band, "trigger": trig, "buy_date": bd,
        "in_long": LONG_LO <= bd <= LONG_HI, "in_dense": DENSE_LO <= bd <= DENSE_HI,
        "rk1_code6": str(rk1["code6"]) if rk1 is not None else "",
        "rk1_name": str(rk1["name"]) if rk1 is not None else "",
        "rk1_score": round(float(rk1["score"]), 2) if rk1 is not None else np.nan,
        "rk1_ret80%": round(rr, 2) if np.isfinite(rr) else np.nan,
        "rk1_is_hot": bool(rk1[trig]) if rk1 is not None else False,
        "rk1_is_untrig": bool(rk1["is_untrig"]) if rk1 is not None else False,
        "hot_code6": str(hot["code6"]), "hot_name": str(hot["name"]),
        "hot_score": round(float(hot["score"]), 2), "hot_gap": round(float(hot["gap"]), 2),
        "hot_ret80%": round(hr, 2), "hot_is_untrig": bool(hot["is_untrig"]),
        "hot_strict_grade": str(hot["strict_grade"]), "hot_strict_bull_pts": int(hot["strict_bull_pts"]),
        "hot_rel_bull_score": round(float(hot["rel_bull_score"]), 3),
        "hot_raw_n_bull": int(hot["raw_n_bull"]), "hot_raw_n_kol_total": int(hot["raw_n_kol_total"]),
        "hot_th_main": int(hot["stock_th_main"]), "hot_th_fade": int(hot["stock_th_fade_flag"]),
        "diff_pp": round(hr - rr, 2) if np.isfinite(rr) else np.nan,
        "n_hot_cands_in_band": n_hot_cands,
    }


def main() -> None:
    tgb = load_tgb_bundle()
    ctx = init_s45_context()
    pools = build_all_pools_long(ctx, tgb)
    base = ctx["base"]
    cal_long = [d for d in base["cal_l"] if LONG_LO <= d <= LONG_HI]

    pair_rows: list[dict] = []
    for sid, df in pools.items():
        if df.empty:
            continue
        p_all = df[df["is_pass"] & (~df["is_untrig"])].copy()
        p_by_d = {d: g.sort_values("rank_tuple", ascending=True) for d, g in p_all.groupby("buy_date")}
        bands = EDGE_BANDS.get(sid, [("near_miss", None, None)])

        for b_lbl, lo, hi in bands:
            if lo is not None:
                # For s_1to2, also require gap < 0 so elevated thr_vec=329.8 rows above 304.8 aren't confused
                eb_df = df[(~df["is_pass"]) & (~df["is_untrig"]) & (df["gap"] < 0) & (df["score"] >= lo) & (df["score"] < hi)].copy()
            else:
                eb_df = df[(~df["is_pass"]) & (~df["is_untrig"])].copy()
            for trig in TRIGGERS:
                h_eb = eb_df[eb_df[trig]].copy()
                h_by_d = {d: g.sort_values("rank_tuple", ascending=True) for d, g in h_eb.groupby("buy_date")}
                # 1. Head-to-Head on days with >=1 passing AND >=1 hot edge
                for bd in sorted(set(p_by_d) & set(h_by_d)):
                    rk1 = p_by_d[bd].iloc[0]
                    hg = h_by_d[bd]
                    pair_rows.append(_make_pair("H2H_EDGE_ALL", sid, b_lbl, trig, bd, rk1, hg.iloc[0], len(hg)))
                    if not bool(rk1[trig]):
                        pair_rows.append(_make_pair("H2H_EDGE_RK1_NOT_HOT", sid, b_lbl, trig, bd, rk1, hg.iloc[0], len(hg)))
                # 2. Promote-on-Empty-Day (strategy has 0 passing stocks on day t)
                for bd in sorted(set(h_by_d) - set(p_by_d)):
                    if bd not in cal_long:
                        continue
                    hg = h_by_d[bd]
                    pair_rows.append(_make_pair("EMPTY_STRAT_DAY", sid, b_lbl, trig, bd, None, hg.iloc[0], len(hg)))

        # 3. Same-Day Passing Tie-Break within strategy (>=2 passing, Rank #1 not hot, Rank #2+ hot)
        for trig in TRIGGERS:
            for bd, g in sorted(p_by_d.items()):
                if len(g) < 2:
                    continue
                rk1 = g.iloc[0]
                if bool(rk1[trig]):
                    continue
                rest_hot = g.iloc[1:][g.iloc[1:][trig]]
                if not rest_hot.empty:
                    pair_rows.append(_make_pair("TIEBREAK_WITHIN_STRAT", sid, "passing_rk2p", trig, bd, rk1, rest_hot.iloc[0], len(rest_hot)))


    # 4. Portfolio-level Tie-Break & Empty-Portfolio-Day across S4.5+F061
    _, v3_f061 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk_fn = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    keep_z = [not bool(base["zdjk_fn"](base["prev_all"].get(str(r.buy_date)[:10], ""), str(r.buy_date)[:10], str(r.code6).zfill(6))) for r in v3_f061.itertuples(index=False)]
    v3_l = v3_f061.loc[keep_z].copy()
    v3_l = v3_l[v3_l["buy_date"].astype(str).str[:10].between(LONG_LO, LONG_HI) & (~v3_l["is_untrig"].fillna(False))].copy()
    from _t2_common import attach_tgb_cols
    v3_l = attach_tgb_cols(v3_l, tgb, base["prev_all"])
    v3_l["net_ret_080"] = v3_l["net_ret"].astype(float)
    v3_l["gap"] = 0.0
    v3_l["jrk"] = [rk_fn(r, str(r["buy_date"])[:10], None) for r in v3_l.to_dict("records")]
    v3_by_d = {d: g.sort_values("jrk", ascending=True) for d, g in v3_l.groupby("buy_date")}

    for trig in TRIGGERS:
        for bd, g in sorted(v3_by_d.items()):
            if len(g) < 2:
                continue
            rk1 = g.iloc[0]
            if bool(rk1[trig]):
                continue
            rest_hot = g.iloc[1:][g.iloc[1:][trig]]
            if not rest_hot.empty:
                pair_rows.append(_make_pair("TIEBREAK_PORTFOLIO", f"{rk1['sid']}=>{rest_hot.iloc[0]['sid']}", "portfolio_passing", trig, bd, rk1, rest_hot.iloc[0], len(rest_hot)))

    # Empty Portfolio Day: day has 0 passing trades across all S4.5+F061 strategies, check near-threshold hot edge
    all_edge_wide = []
    for sid, df in pools.items():
        if df.empty or sid not in EDGE_BANDS:
            continue
        _, lo_w, hi_w = EDGE_BANDS[sid][-1]
        sub = df[(~df["is_pass"]) & (~df["is_untrig"]) & (df["gap"] < 0) & (df["score"] >= lo_w) & (df["score"] < hi_w)].copy()
        all_edge_wide.append(sub)
    edge_all = pd.concat(all_edge_wide, ignore_index=True) if all_edge_wide else pd.DataFrame()
    empty_days = set(cal_long) - set(v3_by_d.keys())
    if not edge_all.empty:
        # Cross-strategy Portfolio H2H: day has >=1 S4.5+F061 passing pick AND any strategy's widest edge has Hot TGB
        eb_port = edge_all[edge_all["buy_date"].isin(v3_by_d.keys())].copy()
        for trig in TRIGGERS:
            sub_p = eb_port[eb_port[trig]].sort_values(["buy_date", "score"], ascending=[True, False])
            for bd, g in sub_p.groupby("buy_date"):
                rk1 = v3_by_d[str(bd)].iloc[0]
                if not bool(rk1[trig]):
                    pair_rows.append(_make_pair("H2H_PORTFOLIO_EDGE", f"{rk1['sid']}=>{g.iloc[0]['sid']}", "widest_edge", trig, str(bd), rk1, g.iloc[0], len(g)))
        eb_empty = edge_all[edge_all["buy_date"].isin(empty_days)].copy()
        for trig in TRIGGERS:
            sub_t = eb_empty[eb_empty[trig]].sort_values(["buy_date", "score"], ascending=[True, False])
            for bd, g in sub_t.groupby("buy_date"):
                pair_rows.append(_make_pair("EMPTY_PORTFOLIO_DAY", str(g.iloc[0]["sid"]), "widest_edge", trig, str(bd), None, g.iloc[0], len(g)))

    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(OUT_DIR / "h2h_match_pairs.csv", index=False)

    sum_rows: list[dict] = []
    if not pairs_df.empty:
        for w_lbl, w_col in [("Long(251216-261203)", "in_long"), ("Dense(261019-261203)", "in_dense")]:
            wdf = pairs_df[pairs_df[w_col]]
            for (mode, strat, band, trig), g in wdf.groupby(["mode", "strategy", "edge_band", "trigger"], sort=True):
                r = _summarize_pairs(g, w_lbl, mode, strat, band, trig)
                if r:
                    sum_rows.append(r)
            # Also pool across ALL score-based strategies for each (mode, band_tier, trigger)
            for mode in ("H2H_EDGE_ALL", "H2H_EDGE_RK1_NOT_HOT", "EMPTY_STRAT_DAY", "TIEBREAK_WITHIN_STRAT", "TIEBREAK_PORTFOLIO", "H2H_PORTFOLIO_EDGE", "EMPTY_PORTFOLIO_DAY"):
                mdf = wdf[wdf["mode"] == mode]
                if mdf.empty:
                    continue
                if mode in ("H2H_EDGE_ALL", "H2H_EDGE_RK1_NOT_HOT", "EMPTY_STRAT_DAY"):
                    for b_idx, b_tag in [("b1_", "ALL_BAND1_TIGHT"), ("b2_", "ALL_BAND2_MID"), ("b3_", "ALL_BAND3_WIDE")]:
                        bdf = mdf[mdf["edge_band"].str.startswith(b_idx)]
                        for trig in TRIGGERS:
                            r = _summarize_pairs(bdf[bdf["trigger"] == trig], w_lbl, mode, "ALL_SCORE_STRATS", b_tag, trig)
                            if r:
                                sum_rows.append(r)
                else:
                    for trig in TRIGGERS:
                        r = _summarize_pairs(mdf[mdf["trigger"] == trig], w_lbl, mode, "ALL_STRATS", mdf["edge_band"].iloc[0], trig)
                        if r:
                            sum_rows.append(r)

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "h2h_nearline_vs_rank1.csv", index=False)
    print(f"Task 1 DONE: pairs={len(pairs_df)}, summary={len(sum_df)}")
    if not sum_df.empty:
        show = sum_df[sum_df["strategy"].isin(["ALL_SCORE_STRATS", "ALL_STRATS"]) | (sum_df["n_match_days"] >= 3)]
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
