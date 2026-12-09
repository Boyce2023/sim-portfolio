#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3b: Complete 4-question empirical audit, player walk-forward OOS, PIT filters & S4.3 integration."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_danghongburang_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"


def summarize_weekly_portfolio(df_picks: pd.DataFrame, ret_col: str, c3_col: str = "c300_e1", all_weeks: list[str] | None = None) -> dict:
    """Compute weekly equal-weight portfolio metrics (zero cash illusion vs matched CSI300)."""
    if df_picks.empty:
        return {"n_wks": 0, "n_picks": 0}
    wk_g = df_picks.groupby("week_end", as_index=False).agg(
        port_ret=(ret_col, "mean"),
        c3_ret=(c3_col, "mean"),
        n_pos=("week_end", "count"),
    ).sort_values("week_end")
    if all_weeks:
        base = pd.DataFrame({"week_end": sorted(all_weeks)})
        wk_g = base.merge(wk_g, on="week_end", how="left")
        wk_g["port_ret"] = wk_g["port_ret"].fillna(0.0)
        wk_g["c3_ret"] = wk_g["c3_ret"].fillna(0.0)
        wk_g["n_pos"] = wk_g["n_pos"].fillna(0).astype(int)
    pr = wk_g["port_ret"].to_numpy(float)
    cr = wk_g["c3_ret"].fillna(0.0).to_numpy(float)
    nav = np.cumprod(1.0 + pr)
    c3_nav = np.cumprod(1.0 + cr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    act_pr = pr[wk_g["n_pos"].to_numpy() > 0]
    wins = act_pr[act_pr > 0]
    losses = act_pr[act_pr <= 0]
    pl_ratio = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else np.nan
    ex_arr = pr - cr
    return {
        "n_wks": int((wk_g["n_pos"] > 0).sum()),
        "n_tot_wks": len(wk_g),
        "n_picks": int(len(df_picks)),
        "pick_mean_pct": round(float(df_picks[ret_col].mean() * 100), 2),
        "pick_wr_pct": round(float((df_picks[ret_col] > 0).mean() * 100), 1),
        "wk_mean_pct": round(float(act_pr.mean() * 100), 2) if len(act_pr) else 0.0,
        "wk_wr_pct": round(float((act_pr > 0).mean() * 100), 1) if len(act_pr) else 0.0,
        "pl_ratio": round(pl_ratio, 2) if pd.notna(pl_ratio) else np.nan,
        "nav_x": round(float(nav[-1]), 3),
        "tot_ret_pct": round(float((nav[-1] - 1.0) * 100), 2),
        "c300_ret_pct": round(float((c3_nav[-1] - 1.0) * 100), 2),
        "excess_nav_pp": round(float((nav[-1] - c3_nav[-1]) * 100), 2),
        "wk_excess_mean_pp": round(float(ex_arr[wk_g["n_pos"].to_numpy() > 0].mean() * 100), 2) if len(act_pr) else 0.0,
        "mdd_pct": round(mdd, 2),
    }

def run_q1(e: pd.DataFrame, top5: pd.DataFrame) -> dict:
    act = e[(~e["is_cash"]) & e["has_buy_bar"]].copy()
    tr = act[~act["is_yizi_buy"]].copy()
    all_wks = sorted(e["week_end"].unique())
    active_12 = set(e[e["week_end"] >= "2026-11-01"]["player"].unique())

    # 1. Illusion vs Tradable summary table
    q1_rows = []
    # TV Illusion row
    tv_v = tr[tr["tv_max_ret"].notna()]
    q1_rows.append({
        "cohort": "ALL_64WKS", "rule": "TV_ILLUSION_MAX", "fee_bps": 0,
        "n_wks": tv_v["week_end"].nunique(), "n_picks": len(tv_v),
        "pick_mean_pct": round(float(tv_v["tv_max_ret"].mean()), 2),
        "pick_wr_pct": round(float((tv_v["tv_max_ret"] > 0).mean() * 100), 1),
        "wk_mean_pct": round(float(tv_v.groupby("week_end")["tv_max_ret"].mean().mean()), 2),
    })
    for cohort_nm, sub, wks_scope in [
        ("ALL_64WKS", tr, all_wks),
        ("ERA2_2405_2612", tr[tr["week_end"] >= "2024-05-01"], [w for w in all_wks if w >= "2024-05-01"]),
        ("ACTIVE12_ONLY", tr[tr["player"].isin(active_12)], all_wks),
    ]:
        for rule, rc, c3c in [
            ("E1_FriClose", "e1_net", "c300_e1"),
            ("E2_T1Close", "e2_net", "c300_e2"),
            ("E3_T2Close", "e3_net", "c300_e3"),
            ("E4_TrailClose", "e4_net", "c300_e4"),
            ("E4i_IntraBracket", "e4i_net", "c300_e1"),
            ("EraAligned_FriClose", "era_e1_net", "c300_e1"),
        ]:
            for fee in (30, 80):
                col = f"{rc}{fee}"
                valid = sub[sub[col].notna()]
                if rule == "EraAligned_FriClose":
                    valid = act[(~act["era_e1_yizi"]) & act[col].notna()] if cohort_nm == "ALL_64WKS" else valid
                    if cohort_nm != "ALL_64WKS":
                        continue
                s = summarize_weekly_portfolio(valid, col, c3c, wks_scope)
                q1_rows.append({"cohort": cohort_nm, "rule": rule, "fee_bps": fee, **s})

    # Survivor-bias contrast: TOP5_ONLY (14 wks)
    t5_tr = top5[(~top5["is_cash"]) & top5["has_buy_bar"] & (~top5["is_yizi_buy"])]
    q1_rows.append({"cohort": "TOP5_BIASED_14WKS", "rule": "E1_FriClose", "fee_bps": 30, **summarize_weekly_portfolio(t5_tr, "e1_net30", "c300_e1")})
    q1_rows.append({"cohort": "TOP5_BIASED_14WKS", "rule": "E2_T1Close", "fee_bps": 30, **summarize_weekly_portfolio(t5_tr, "e2_net30", "c300_e2")})

    pd.DataFrame(q1_rows).to_csv(OUT_DIR / "q1_tradable_vs_tv_summary.csv", index=False)

    # 2. Yearly breakdown (E1_FriClose & E2_T1Close at 30bps & 80bps)
    yr_rows = []
    for yr, g in tr.groupby(tr["week_end"].str[:4]):
        ywks = [w for w in all_wks if w.startswith(yr)]
        for rule, rc, c3c in [("E1_FriClose", "e1_net", "c300_e1"), ("E2_T1Close", "e2_net", "c300_e2"), ("E4_Trail", "e4_net", "c300_e4")]:
            s30 = summarize_weekly_portfolio(g[g[f"{rc}30"].notna()], f"{rc}30", c3c, ywks)
            s80 = summarize_weekly_portfolio(g[g[f"{rc}80"].notna()], f"{rc}80", c3c, ywks)
            yr_rows.append({"year": yr, "rule": rule, "n_wks": s30["n_wks"], "n_picks": s30["n_picks"],
                            "tot30_pct": s30["tot_ret_pct"], "tot80_pct": s80["tot_ret_pct"],
                            "c300_pct": s30["c300_ret_pct"], "ex30_pp": s30["excess_nav_pp"], "ex80_pp": s80["excess_nav_pp"],
                            "pick_wr": s30["pick_wr_pct"], "wk_wr": s30["wk_wr_pct"], "mdd_pct": s30["mdd_pct"]})
    pd.DataFrame(yr_rows).to_csv(OUT_DIR / "q1_yearly_breakdown.csv", index=False)

    # 3. TV Broadcast Effect (Monday Gap vs Market EW Open Gap, plus gap buckets)
    gap_rows = []
    for era_nm, sub in [("ERA2_FRI_BROADCAST", act[act["week_end"] >= "2024-05-01"]), ("ERA1_MON_PLACEBO", act[act["week_end"] <= "2024-04-15"]), ("ALL_64WKS", act)]:
        v = sub[sub["buy_open_ret"].notna() & sub["mkt_ew_open_ret"].notna()].copy()
        v["rel_open"] = v["buy_open_ret"] - v["mkt_ew_open_ret"]
        t_st, p_val = stats.ttest_1samp(v["rel_open"].dropna(), 0.0) if len(v) > 5 else (np.nan, np.nan)
        gap_rows.append({
            "era": era_nm, "n": len(v),
            "pick_open_mean_pct": round(float(v["buy_open_ret"].mean() * 100), 3),
            "pick_open_med_pct": round(float(v["buy_open_ret"].median() * 100), 3),
            "mkt_open_mean_pct": round(float(v["mkt_ew_open_ret"].mean() * 100), 3),
            "excess_open_pp": round(float(v["rel_open"].mean() * 100), 3),
            "t_stat": round(float(t_st), 2), "p_val": round(float(p_val), 4),
            "yizi_pct": round(float(v["is_yizi_buy"].mean() * 100), 2),
            "open_gt2_pct": round(float((v["buy_open_ret"] >= 0.02).mean() * 100), 1),
        })
    pd.DataFrame(gap_rows).to_csv(OUT_DIR / "q1_tv_broadcast_open_gap.csv", index=False)

    tr_g = tr[tr["buy_open_ret"].notna()].copy()
    bins = [-1.0, -0.02, 0.0, 0.02, 0.05, 1.0]
    labels = ["<-2%", "[-2%,0%)", "[0%,+2%)", "[+2%,+5%)", ">=+5%"]
    tr_g["gap_bin"] = pd.cut(tr_g["buy_open_ret"], bins=bins, labels=labels)
    bkt = tr_g.groupby("gap_bin", observed=False).agg(
        n=("e1_net30", "count"),
        open_mean=("buy_open_ret", lambda s: round(float(s.mean() * 100), 2)),
        intraday_mean=("buy_intraday_ret", lambda s: round(float(s.mean() * 100), 2)),
        e2_t1_mean=("e2_net30", lambda s: round(float(s.mean() * 100), 2)),
        e2_wr=("e2_net30", lambda s: round(float((s > 0).mean() * 100), 1)),
        e1_fri_mean=("e1_net30", lambda s: round(float(s.mean() * 100), 2)),
        e1_wr=("e1_net30", lambda s: round(float((s > 0).mean() * 100), 1)),
        e1_ex300=("e1_net30", lambda s: round(float((s - tr_g.loc[s.index, "c300_e1"]).mean() * 100), 2)),
    ).reset_index()
    bkt.to_csv(OUT_DIR / "q1_monday_gap_buckets.csv", index=False)
    return {"active_12": sorted(active_12)}

def run_q2(e: pd.DataFrame) -> None:
    act = e[(~e["is_cash"]) & e["has_buy_bar"]].copy()
    tr = act[~act["is_yizi_buy"]].copy()

    # 1. S4.3 Overlap analysis
    ov_rows = []
    for label, mask in [
        ("S43_EXACT_DAY", tr["in_s43_exact"] == True),
        ("S43_SAME_WEEK", tr["in_s43_week"] == True),
        ("S43_PASS_WEEK", (tr["in_s43_week"] == True) & (tr["s43_is_pass"] == True)),
        ("NOT_IN_S43", tr["in_s43_week"] == False),
    ]:
        sub = tr[mask]
        ov_rows.append({
            "group": label, "n": len(sub), "pct_of_tr": round(len(sub) / len(tr) * 100, 2),
            "e1_net30_mean": round(float(sub["e1_net30"].mean() * 100), 2) if len(sub) else np.nan,
            "e1_wr": round(float((sub["e1_net30"] > 0).mean() * 100), 1) if len(sub) else np.nan,
            "e2_net30_mean": round(float(sub["e2_net30"].mean() * 100), 2) if len(sub) else np.nan,
            "e2_wr": round(float((sub["e2_net30"] > 0).mean() * 100), 1) if len(sub) else np.nan,
            "e1_ex300_mean": round(float((sub["e1_net30"] - sub["c300_e1"]).mean() * 100), 2) if len(sub) else np.nan,
        })
    pd.DataFrame(ov_rows).to_csv(OUT_DIR / "q2_s43_overlap_summary.csv", index=False)
    tr[tr["in_s43_week"]][["week_end", "player", "code6", "matched_name", "s43_strategies", "s43_is_pass", "s43_base_score", "e1_net30", "e2_net30"]].to_csv(
        OUT_DIR / "q2_s43_overlap_detail.csv", index=False
    )

    # 2. Style Profile vs Market Cross-Section on exact sig_dates
    sig_dates = sorted(tr["sig_date"].dropna().unique())
    sfc_cs = pq.read_table(
        SFC_PQ,
        columns=["date", "is_zt", "float_mv_yi", "real_free_mcap_yi", "ret_5d", "ret_20d", "turn_pct", "amt_yi", "zdjk_active"],
        filters=[("date", "in", sig_dates)],
    ).to_pandas()
    style_rows = []
    for col, nm, scale in [
        ("sig_is_zt", "Friday_ZT_Rate(%)", 100.0),
        ("sig_float_mv_yi", "Float_Mcap_Median(yi)", 1.0),
        ("sig_real_free_mcap_yi", "RealFree_Mcap_Median(yi)", 1.0),
        ("sig_ret_5d", "Prior_5d_Ret_Mean(%)", 100.0),
        ("sig_ret_20d", "Prior_20d_Ret_Mean(%)", 100.0),
        ("sig_turn_pct", "Turnover_Median(%)", 1.0),
        ("sig_amt_yi", "Daily_Amt_Median(yi)", 1.0),
        ("sig_zdjk_active", "ZDJK_Active_Rate(%)", 100.0),
    ]:
        mkt_col = col.replace("sig_", "")
        s_pick = pd.to_numeric(tr[col], errors="coerce").dropna()
        s_mkt = pd.to_numeric(sfc_cs[mkt_col], errors="coerce").dropna()
        use_med = "Median" in nm
        pv = float(s_pick.median() if use_med else s_pick.mean()) * scale
        mv = float(s_mkt.median() if use_med else s_mkt.mean()) * scale
        style_rows.append({"metric": nm, "tv_picks": round(pv, 2), "mkt_same_dates": round(mv, 2), "diff": round(pv - mv, 2)})
    for col, nm, scale, use_med in [
        ("buy_open_ret", "Monday_Open_Gap_Mean(%)", 100.0, False),
        ("mr_t4_reflex", "Mainline_T4_Score_Median", 1.0, True),
        ("zsxq_indep_cnt", "ZSXQ_Indep_Cnt_Mean(25+)", 1.0, False),
        ("c2_sv_org_60d", "Survey_Org_60d_Median", 1.0, True),
        ("c2_hn_chg_pct", "HolderNum_Chg_Pct_Median", 1.0, True),
        ("c2_brok_orgs90", "Broker_Orgs90_Mean", 1.0, False),
    ]:
        s_pick = pd.to_numeric(tr[col], errors="coerce").dropna()
        val = float(s_pick.median() if use_med else s_pick.mean()) * scale
        style_rows.append({"metric": nm, "tv_picks": round(val, 2), "mkt_same_dates": np.nan, "diff": np.nan})
    pd.DataFrame(style_rows).to_csv(OUT_DIR / "q2_style_vs_market.csv", index=False)

    # 3. Secondary PIT Filtering (Testing full sample + <=2025 vs 2026 OOS!)
    all_wks = sorted(e["week_end"].unique())
    filters_spec = [
        ("F0_ALL_TRADABLE", tr["has_buy_bar"] == True),
        ("F1_OPEN_GAP_LE2", tr["buy_open_ret"] <= 0.02),
        ("F2_OPEN_GAP_NEG2_2", (tr["buy_open_ret"] >= -0.02) & (tr["buy_open_ret"] <= 0.02)),
        ("F3_NO_MON_CHASE_5D_LE12", (tr["sig_ret_5d"] <= 0.12) & (tr["buy_open_ret"] <= 0.02)),
        ("F4_NO_FRI_ZT", tr["sig_is_zt"] == False),
        ("F5_NON_CROWD_HN_LT5", tr["c2_hn_chg_pct"].fillna(0) < 5.0),
        ("F6_MAINLINE_T4_POS", tr["mr_t4_reflex"].fillna(0) >= 60.0),
        ("F7_MAINLINE_AND_LOWGAP", (tr["mr_t4_reflex"].fillna(0) >= 60.0) & (tr["buy_open_ret"] <= 0.02) & (tr["sig_ret_5d"] <= 0.15)),
        ("F8_AVOID_ZDJK_HIGHGAP", (tr["sig_zdjk_active"].fillna(False) == False) & (tr["buy_open_ret"] <= 0.025) & (tr["sig_ret_20d"] <= 0.30)),
        ("F9_HIGH_LIQ_RFM_GE50", (tr["sig_real_free_mcap_yi"].fillna(0) >= 50.0) & (tr["buy_open_ret"] <= 0.02)),
    ]
    f_rows = []
    for fname, m in filters_spec:
        for split_nm, sm, swks in [
            ("ALL", m, all_wks),
            ("IS_LE2025", m & (tr["week_end"] <= "2025-12-31"), [w for w in all_wks if w <= "2025-12-31"]),
            ("OOS_2026", m & (tr["week_end"] >= "2026-01-01"), [w for w in all_wks if w >= "2026-01-01"]),
        ]:
            sub = tr[sm]
            s1 = summarize_weekly_portfolio(sub, "e1_net30", "c300_e1", swks)
            s2 = summarize_weekly_portfolio(sub, "e2_net30", "c300_e2", swks)
            f_rows.append({
                "filter": fname, "split": split_nm, "n_wks": s1["n_wks"], "n_picks": s1["n_picks"],
                "e1_pick_mean": s1["pick_mean_pct"], "e1_pick_wr": s1["pick_wr_pct"],
                "e1_tot30": s1["tot_ret_pct"], "e1_c300": s1["c300_ret_pct"], "e1_ex30_pp": s1["excess_nav_pp"],
                "e2_pick_mean": s2["pick_mean_pct"], "e2_pick_wr": s2["pick_wr_pct"], "e2_tot30": s2["tot_ret_pct"], "e2_ex30_pp": s2["excess_nav_pp"],
            })
    pd.DataFrame(f_rows).to_csv(OUT_DIR / "q2_pit_filter_purification.csv", index=False)

def run_q3(e: pd.DataFrame) -> None:
    all_wks = sorted(e["week_end"].unique())
    active_12 = set(e[e["week_end"] >= "2026-11-01"]["player"].unique())

    # 1. Dynamic player roster & leaderboard (complete weeks only!)
    roster_rows = []
    for pl, g in e.groupby("player"):
        g = g.sort_values("week_end")
        n_wks = int(g["week_end"].nunique())
        n_cash = int(g["is_cash"].sum())
        act = g[(~g["is_cash"]) & g["has_buy_bar"]]
        tr = act[~act["is_yizi_buy"]]
        # incl cash = 0% for E1 / E2
        g_incl = g[g["is_cash"] | (g["has_buy_bar"] & (~g["is_yizi_buy"]))].copy()
        g_incl["e1_ic"] = np.where(g_incl["is_cash"], 0.0, g_incl["e1_net30"])
        g_incl["e2_ic"] = np.where(g_incl["is_cash"], 0.0, g_incl["e2_net30"])
        g_incl["ex_ic"] = np.where(g_incl["is_cash"], -g_incl["c300_e1"].fillna(0.0), g_incl["e1_net30"] - g_incl["c300_e1"])

        e1_vals = tr["e1_net30"].dropna().to_numpy(float)
        wins = e1_vals[e1_vals > 0]
        losses = e1_vals[e1_vals <= 0]
        pl_r = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else np.nan
        roster_rows.append({
            "player": pl,
            "status": "ACTIVE_26Q4" if pl in active_12 else "RETIRED",
            "first_wk": g["week_end"].min(),
            "last_wk": g["week_end"].max(),
            "n_wks": n_wks,
            "n_cash": n_cash,
            "n_yizi": int(act["is_yizi_buy"].sum()),
            "n_tradable": len(tr),
            "tv_max_mean": round(float(act["tv_max_ret"].dropna().mean()), 2) if act["tv_max_ret"].notna().any() else np.nan,
            "e1_mean_pct": round(float(tr["e1_net30"].mean() * 100), 2) if len(tr) else np.nan,
            "e1_wr_pct": round(float((tr["e1_net30"] > 0).mean() * 100), 1) if len(tr) else np.nan,
            "e1_pl_ratio": round(pl_r, 2) if pd.notna(pl_r) else np.nan,
            "e1_ex300_pp": round(float((tr["e1_net30"] - tr["c300_e1"]).mean() * 100), 2) if len(tr) else np.nan,
            "e1_ex300_wr": round(float(((tr["e1_net30"] - tr["c300_e1"]) > 0).mean() * 100), 1) if len(tr) else np.nan,
            "e2_mean_pct": round(float(tr["e2_net30"].mean() * 100), 2) if len(tr) else np.nan,
            "e2_wr_pct": round(float((tr["e2_net30"] > 0).mean() * 100), 1) if len(tr) else np.nan,
            "e1_incl_cash_pct": round(float(g_incl["e1_ic"].mean() * 100), 2) if len(g_incl) else np.nan,
        })
    rdf = pd.DataFrame(roster_rows).sort_values(["n_wks", "e1_mean_pct"], ascending=[False, False])
    rdf.to_csv(OUT_DIR / "q3_player_roster_full.csv", index=False)
    rdf[rdf["n_wks"] >= 10].sort_values("e1_mean_pct", ascending=False).to_csv(OUT_DIR / "q3_player_leaderboard_ge10.csv", index=False)

    # 2. Strict Walk-Forward OOS Persistence Test (rolling 12w, 20w, expanding)
    # Build causal per-(week_end, player) return table (tradable active or cash=0%)
    e_tr = e[e["is_cash"] | (e["has_buy_bar"] & (~e["is_yizi_buy"]))].copy()
    e_tr["e1_use"] = np.where(e_tr["is_cash"], 0.0, e_tr["e1_net30"])
    e_tr["e2_use"] = np.where(e_tr["is_cash"], 0.0, e_tr["e2_net30"])
    e_tr["e1_act"] = np.where(e_tr["is_cash"], np.nan, e_tr["e1_net30"])
    e_tr["e2_act"] = np.where(e_tr["is_cash"], np.nan, e_tr["e2_net30"])

    wf_specs = [
        ("WF_12W_TOP1", 12, 6, "top", 1, "e1_use"),
        ("WF_12W_TOP3", 12, 6, "top", 3, "e1_use"),
        ("WF_12W_BOT3", 12, 6, "bot", 3, "e1_use"),
        ("WF_20W_TOP1", 20, 10, "top", 1, "e1_use"),
        ("WF_20W_TOP3", 20, 10, "top", 3, "e1_use"),
        ("WF_20W_BOT3", 20, 10, "bot", 3, "e1_use"),
        ("WF_EXP_TOP1", 999, 10, "top", 1, "e1_use"),
        ("WF_EXP_TOP3", 999, 10, "top", 3, "e1_use"),
        ("WF_12W_TOP3_E2", 12, 6, "top", 3, "e2_use"),
        ("WF_20W_TOP3_E2", 20, 10, "top", 3, "e2_use"),
    ]
    wf_summary = []
    ic_12_e1, ic_12_e2 = [], []
    for name, win, min_obs, side, k_n, metric in wf_specs:
        c3_col = "c300_e2" if "E2" in name else "c300_e1"
        wk_trades = []
        for idx_t in range(min_obs, len(all_wks)):
            wt = all_wks[idx_t]
            hist_wks = set(all_wks[max(0, idx_t - win):idx_t])
            prev_wk = all_wks[idx_t - 1]
            # Strictly causal: players seen in prev_wk (or active in wt among prev_wk participants)
            h_df = e_tr[e_tr["week_end"].isin(hist_wks)]
            cur_df = e_tr[e_tr["week_end"] == wt]
            prev_players = set(e_tr[e_tr["week_end"] == prev_wk]["player"])
            # Eligible = appeared in prev_wk AND has >= min_obs in hist_wks
            stats_h = h_df.groupby("player")[metric].agg(["count", "mean"]).reset_index()
            elig = stats_h[(stats_h["count"] >= min_obs) & (stats_h["player"].isin(prev_players))].copy()
            if elig.empty:
                continue
            elig = elig.sort_values("mean", ascending=(side == "bot"))
            chosen = set(elig.head(k_n)["player"])
            picks_t = cur_df[cur_df["player"].isin(chosen)]
            # IC calculation once for WF_12W_TOP3
            if name == "WF_12W_TOP3":
                merged_ic = stats_h[stats_h["count"] >= min_obs].merge(cur_df[["player", "e1_use", "e2_use"]], on="player")
                if len(merged_ic) >= 5:
                    ic_12_e1.append(stats.spearmanr(merged_ic["mean"], merged_ic["e1_use"]).statistic)
                    ic_12_e2.append(stats.spearmanr(merged_ic["mean"], merged_ic["e2_use"]).statistic)
            if not picks_t.empty:
                wk_trades.append({
                    "week_end": wt,
                    "port_ret": float(picks_t[metric].mean()),
                    "c3_ret": float(picks_t[c3_col].mean()),
                    "n_pos": len(picks_t),
                })
        if wk_trades:
            wt_df = pd.DataFrame(wk_trades)
            pr, cr = wt_df["port_ret"].to_numpy(), wt_df["c3_ret"].fillna(0.0).to_numpy()
            nav, c3n = np.cumprod(1.0 + pr), np.cumprod(1.0 + cr)
            pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
            wf_summary.append({
                "strategy": name, "n_wks": len(wt_df),
                "wk_mean_pct": round(float(pr.mean() * 100), 2),
                "wk_wr_pct": round(float((pr > 0).mean() * 100), 1),
                "tot_ret_pct": round(float((nav[-1] - 1) * 100), 2),
                "c300_ret_pct": round(float((c3n[-1] - 1) * 100), 2),
                "excess_nav_pp": round(float((nav[-1] - c3n[-1]) * 100), 2),
                "mdd_pct": round(float(np.min(nav / pk - 1) * 100), 2),
            })
    pd.DataFrame(wf_summary).to_csv(OUT_DIR / "q3_walkforward_oos.csv", index=False)
    ic_df = pd.DataFrame([
        {"window": "12W_Spearman_IC_E1_FriClose", "n_wks": len(ic_12_e1), "mean_ic": round(float(np.nanmean(ic_12_e1)), 4)},
        {"window": "12W_Spearman_IC_E2_T1Close", "n_wks": len(ic_12_e2), "mean_ic": round(float(np.nanmean(ic_12_e2)), 4)},
    ])
    ic_df.to_csv(OUT_DIR / "q3_persistence_ic.csv", index=False)

def run_q4(e: pd.DataFrame) -> None:
    act = e[(~e["is_cash"]) & e["has_buy_bar"]].copy()
    tr = act[~act["is_yizi_buy"]].copy()
    all_wks = sorted(e["week_end"].unique())
    active_12 = set(e[e["week_end"] >= "2026-11-01"]["player"].unique())

    # Identify consensus picks (same week_end & code6 picked by >=2 players) & sector consensus (>=3 players same sw2)
    stk_cnt = e[~e["is_cash"] & e["code6"].notna()].groupby(["week_end", "code6"])["player"].nunique().rename("stk_consensus_cnt")
    sw2_cnt = e[~e["is_cash"] & e["sw2"].notna()].groupby(["week_end", "sw2"])["player"].nunique().rename("sw2_consensus_cnt")
    tr = tr.merge(stk_cnt, on=["week_end", "code6"], how="left").merge(sw2_cnt, on=["week_end", "sw2"], how="left")
    tr["stk_consensus_cnt"] = tr["stk_consensus_cnt"].fillna(1)
    tr["sw2_consensus_cnt"] = tr["sw2_consensus_cnt"].fillna(1)

    # 5 Utilization Modes across Full, 2025-2026, and 2026
    modes = [
        ("M1_BLIND_ALL_E1", tr, "e1_net", "c300_e1"),
        ("M1_BLIND_ALL_E2_T1", tr, "e2_net", "c300_e2"),
        ("M1_ACTIVE12_E1", tr[tr["player"].isin(active_12)], "e1_net", "c300_e1"),
        ("M1_ACTIVE12_E2_T1", tr[tr["player"].isin(active_12)], "e2_net", "c300_e2"),
        ("M2_STK_CONSENSUS_GE2_E1", tr[tr["stk_consensus_cnt"] >= 2], "e1_net", "c300_e1"),
        ("M2_STK_CONSENSUS_GE2_E2", tr[tr["stk_consensus_cnt"] >= 2], "e2_net", "c300_e2"),
        ("M2_SW2_CONSENSUS_GE3_E1", tr[tr["sw2_consensus_cnt"] >= 3], "e1_net", "c300_e1"),
        ("M2_SW2_CONSENSUS_GE3_E2", tr[tr["sw2_consensus_cnt"] >= 3], "e2_net", "c300_e2"),
        ("M3_PIT_FILTER_E1", tr[(tr["buy_open_ret"] <= 0.02) & (tr["sig_ret_5d"] <= 0.15) & (tr["mr_t4_reflex"].fillna(0) >= 60.0)], "e1_net", "c300_e1"),
        ("M3_PIT_FILTER_E2", tr[(tr["buy_open_ret"] <= 0.02) & (tr["sig_ret_5d"] <= 0.15) & (tr["mr_t4_reflex"].fillna(0) >= 60.0)], "e2_net", "c300_e2"),
        ("M4_HIGHGAP_GT3_AVOID_E1", tr[tr["buy_open_ret"] >= 0.03], "e1_net", "c300_e1"),
        ("M4_HIGHGAP_GT3_AVOID_E2", tr[tr["buy_open_ret"] >= 0.03], "e2_net", "c300_e2"),
        ("M4_MON_GAP_SHORT_PROXY_E1", tr[tr["buy_open_ret"] >= 0.03].assign(e1_net30=-tr["e1_gross"]-0.003, e1_net80=-tr["e1_gross"]-0.008), "e1_net", "c300_e1"),
    ]
    q4_rows = []
    for mname, sub, rc, c3c in modes:
        for p_nm, lo_w in [("ALL_64W", "2023-01-01"), ("Y25_26", "2025-01-01"), ("Y26", "2026-01-01")]:
            sw = [w for w in all_wks if w >= lo_w]
            ss = sub[sub["week_end"] >= lo_w]
            s30 = summarize_weekly_portfolio(ss, f"{rc}30", c3c, sw)
            s80 = summarize_weekly_portfolio(ss, f"{rc}80", c3c, sw)
            q4_rows.append({
                "mode": mname, "period": p_nm, "n_wks": s30["n_wks"], "n_picks": s30["n_picks"],
                "pick_mean30": s30["pick_mean_pct"], "pick_wr": s30["pick_wr_pct"],
                "tot30_pct": s30["tot_ret_pct"], "tot80_pct": s80["tot_ret_pct"],
                "c300_pct": s30["c300_ret_pct"], "ex30_pp": s30["excess_nav_pp"], "ex80_pp": s80["excess_nav_pp"],
                "mdd_pct": s30["mdd_pct"],
            })
    pd.DataFrame(q4_rows).to_csv(OUT_DIR / "q4_5modes_summary.csv", index=False)

    # Top-5 extreme picks audit (by |e1_net30| and top tv_max_ret)
    top_ex = pd.concat([
        tr.sort_values("tv_max_ret", ascending=False).head(3),
        tr.sort_values("e1_net30", ascending=False).head(3),
        tr.sort_values("e1_net30", ascending=True).head(3),
    ]).drop_duplicates(["week_end", "player", "code6"])
    top_ex[["week_end", "buy_date", "player", "stock_raw", "code6", "matched_name", "tv_max_ret", "tv_exp_std", "tv_status",
            "is_yizi_buy", "buy_open_ret", "e1_net30", "e2_net30", "src_file"]].to_csv(OUT_DIR / "audit_top_extreme_picks.csv", index=False)

    # Direct comparison & overlap with active S4.3 C2_LIVE_F8 single-slot (2025-01-02..2026-12-03)
    try:
        import pickle
        sys.path.insert(0, str(SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"))
        sys.path.insert(0, str(SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"))
        sys.path.insert(0, str(SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"))
        import _yf_data_lib as ydl  # noqa: E402
        import step2b_9strat_swap_sim as s2b  # noqa: E402
        import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
        import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402

        assets = ydl.load_all_assets()
        bundle = pickle.load(open(SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl", "rb"))
        cal_full = [str(d)[:10] for d in assets["cal_full"]]
        prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
        df30 = s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m)
        df80 = s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m)
        c30 = s5.apply_live_c2(df30, 8.0)
        c80 = s5.apply_live_c2(df80, 8.0)
        rank_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)
        r_base30, r_base80 = s2b.run_9strat_slot_sim(assets, c30, c80, rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        tdf_base = r_base30["tdf"]
        # Check how many S4.3 executed trades overlap with TV picks in same week [buy_date-4d..week_end]
        tv_wk_pairs = set()
        for r in tr.itertuples():
            if pd.notna(r.code6):
                for dt_off in range(-4, 5):
                    d_str = (pd.Timestamp(r.buy_date) + pd.Timedelta(days=dt_off)).strftime("%Y-%m-%d")
                    tv_wk_pairs.add((d_str, r.code6))
        tdf_base["in_tv_wk"] = [((str(r.buy_date)[:10], str(r.code6).zfill(6)) in tv_wk_pairs) for r in tdf_base.itertuples()]
        n_ov = int(tdf_base["in_tv_wk"].sum())
        ov_ret = float(tdf_base.loc[tdf_base["in_tv_wk"], "net_ret"].mean() * 100) if n_ov else np.nan
        # Test vetoing TV-overlapping candidates from S4.3
        c30_v = c30[~c30.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in tv_wk_pairs, axis=1)].reset_index(drop=True)
        c80_v = c80[~c80.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in tv_wk_pairs, axis=1)].reset_index(drop=True)
        r_veto30, r_veto80 = s2b.run_9strat_slot_sim(assets, c30_v, c80_v, rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        sb = s4.summarize_sim(r_base30, r_base80, "2025-01-02", "2026-12-03")
        sv = s4.summarize_sim(r_veto30, r_veto80, "2025-01-02", "2026-12-03")
        pd.DataFrame([
            {"scheme": "S43_C2_BASE", "ov_trades": n_ov, "ov_mean_pct": round(ov_ret, 2) if pd.notna(ov_ret) else np.nan, **sb},
            {"scheme": "S43_C2_VETO_TV", "ov_trades": 0, "ov_mean_pct": np.nan, **sv},
        ]).to_csv(OUT_DIR / "q4_s43_integration.csv", index=False)
    except Exception as ex:
        print("S4.3 sim check error:", ex)


def main():
    t0 = time.time()
    e = pd.read_parquet(OUT_DIR / "enriched_complete_picks.parquet")
    top5 = pd.read_parquet(OUT_DIR / "enriched_top5only_picks.parquet")
    run_q1(e, top5)
    run_q2(e)
    run_q3(e)
    run_q4(e)
    print(f"All 4 audits finished in {time.time()-t0:.1f}s!")

if __name__ == "__main__":
    main()
