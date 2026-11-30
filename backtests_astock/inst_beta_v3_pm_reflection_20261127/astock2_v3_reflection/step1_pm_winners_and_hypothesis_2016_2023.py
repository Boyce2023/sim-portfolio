#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_pm_winners_and_hypothesis_2016_2023.py
Strictly isolated TRAINING PERIOD ONLY (2016-01-04 .. 2023-12-29, 32 quarters).
ZERO access to 2024-2026 `curr_year_top50` or 2024-2026 stock price outcomes!

Builds:
1) `pm_true_winners_2016_2023.parquet` (32 quarters True Main-Wave Top-50 PM Champion Stocks, strict non-overlapping returns)
2) Tests Buwen's hypothesis: Old Heavy-Crowded Kings vs Fresh Faces (New Format IPO / Old Sector Fresh Face)
   with exact percentages, era split (2016-2020 White-Horse vs 2021-2023 Style-Rotation), and t-tests.
"""
from __future__ import annotations
import os, sys, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W3_CACHE = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards/_cache"
P2_AUTOPSY_TRUNC = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy/_cache/trunc2024"
CONS_PARQ = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/astock2_v3_reflection"
CACHE_DIR = f"{OUT_DIR}/_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def quarter_bounds(q_str: str) -> tuple[str, str]:
    yr = int(q_str[:4])
    q = int(q_str[-1])
    if q == 1:
        return f"{yr}-01-01", f"{yr}-03-31"
    if q == 2:
        return f"{yr}-04-01", f"{yr}-06-30"
    if q == 3:
        return f"{yr}-07-01", f"{yr}-09-30"
    return f"{yr}-10-01", f"{yr}-12-31"


def main():
    t0 = time.time()
    d2b = np.load(f"{W2B_MMAP}/raw/dates.npy")
    i0_2b = int(np.flatnonzero(d2b >= "2015-01-05")[0])
    i23_end_2b = int(np.searchsorted(d2b, "2023-12-31", side="right"))
    dates_ev = np.array([str(x) for x in d2b[i0_2b:i23_end_2b]], dtype="<U10")
    T_e = len(dates_ev)
    assert dates_ev[-1] <= "2023-12-31"

    codes_2b = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")], dtype="<U6")
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    c6_to_j = {c: j for j, c in enumerate(codes_2b)}

    non_bj_idx = np.load(f"{P2_AUTOPSY_TRUNC}/non_bj_idx.npy")
    j_to_p2 = np.full(len(codes_2b), -1, dtype=np.int32)
    for p2_i, j in enumerate(non_bj_idx):
        j_to_p2[j] = p2_i

    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[:i23_end_2b]
    ac_raw = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[:i23_end_2b]
    ac_ff = pd.DataFrame(np.where(ht, ac_raw, np.nan)).ffill().to_numpy(dtype=np.float64)[i0_2b:]
    del ht, ac_raw

    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0_2b:i23_end_2b]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0_2b:i23_end_2b]
    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0_2b:i23_end_2b]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0_2b:i23_end_2b]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0_2b:i23_end_2b] / np.float32(1e8)

    hp_semi_p2 = np.load(f"{P2_AUTOPSY_TRUNC}/hp_semi.npy", mmap_mode="r")[:T_e]
    fc_semi_p2 = np.load(f"{P2_AUTOPSY_TRUNC}/fc_semi.npy", mmap_mode="r")[:T_e]
    ret250_p2 = np.load(f"{P2_AUTOPSY_TRUNC}/ret_250d.npy", mmap_mode="r")[:T_e]
    ret180_p2 = np.load(f"{P2_AUTOPSY_TRUNC}/ret_180d.npy", mmap_mode="r")[:T_e]
    hp_all_p2 = np.load(f"{P2_AUTOPSY_TRUNC}/hp_all.npy", mmap_mode="r")[:T_e]

    bm = np.load(f"{W3_CACHE}/benchmarks.npz")
    c300 = bm["csi300_close"][:T_e].astype(np.float64)

    names = {}
    sm_path = f"{W3_CACHE}/stock_names_map.json"
    if os.path.exists(sm_path):
        for k, v in json.load(open(sm_path, encoding="utf-8")).items():
            names[str(k).zfill(6)] = str(v)

    cons_all = pd.read_parquet(CONS_PARQ)
    cons_curr = cons_all[(cons_all["pool_type"] == "curr_year_top50") & (cons_all["year"] <= 2023)].copy()
    assert cons_curr["year"].max() <= 2023

    aux15 = pd.read_parquet(f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/aux_2015_pm_holdings_pit.parquet")
    q4_15 = aux15[(aux15["quarter"] == "2015-Q4") & (aux15["is_ashare"])].groupby("stock_code")["fund_code"].nunique().to_dict()

    quarters = [f"{y}-Q{q}" for y in range(2016, 2024) for q in range(1, 5)]
    prev_q_hold_map = dict(q4_15)
    past_q_pm_hold_hist: dict[str, list[int]] = {}

    winner_rows = []
    all_pm_added_rows = []
    q_summary_rows = []

    for q_str in quarters:
        qs, qe = quarter_bounds(q_str)
        idx_q = np.flatnonzero((dates_ev >= qs) & (dates_ev <= qe))
        t0_q, t1_q = int(idx_q[0]), int(idx_q[-1])
        t_pre = max(0, t0_q - 1)
        t_mid = (t0_q + t1_q) // 2
        t_60_s = min(T_e - 1, t0_q + 59)
        t_60_m = min(T_e - 1, t_mid + 59)
        t_60_e = min(T_e - 1, t1_q + 60)

        p_pre = ac_ff[t_pre]
        p_qend = ac_ff[t1_q]
        p_qmid = ac_ff[t_mid]
        p_s60 = ac_ff[t_60_s]
        p_m60 = ac_ff[t_60_m]
        p_e60 = ac_ff[t_60_e]

        ret_q_all = np.where((p_pre > 0) & (p_qend > 0), p_qend / p_pre - 1.0, np.nan)
        ret_s60_all = np.where((p_pre > 0) & (p_s60 > 0), p_s60 / p_pre - 1.0, np.nan)
        ret_m60_all = np.where((p_qmid > 0) & (p_m60 > 0), p_m60 / p_qmid - 1.0, np.nan)
        ret_e60_all = np.where((p_qend > 0) & (p_e60 > 0), p_e60 / p_qend - 1.0, np.nan)

        c300_q = c300[t1_q] / c300[t_pre] - 1.0
        c300_s60 = c300[t_60_s] / c300[t_pre] - 1.0
        c300_m60 = c300[t_60_m] / c300[t_mid] - 1.0 if t_60_m > t_mid else 0.0
        c300_e60 = c300[t_60_e] / c300[t1_q] - 1.0 if t_60_e > t1_q else 0.0

        with np.errstate(all="ignore"):
            amt_q_med = np.nanmedian(amt20[t0_q:t1_q + 1], axis=0)
        liq_mask = (bt != 2) & trad[t1_q] & (~is_st[t1_q]) & (ldays[t1_q] >= 60) & (amt_q_med >= 1.0)
        p90_q = float(np.nanpercentile(ret_q_all[liq_mask & np.isfinite(ret_q_all)], 90))
        p90_e60 = float(np.nanpercentile(ret_e60_all[liq_mask & np.isfinite(ret_e60_all)], 90)) if t_60_e > t1_q else p90_q

        sub_c = cons_curr[cons_curr["quarter"] == q_str].copy()
        curr_hold_map = {}
        n_sig_pm = 0
        n_win_q = 0

        for row in sub_c.itertuples(index=False):
            c6 = str(row.stock_code).zfill(6)
            curr_hold_map[c6] = int(row.n_top_pm_hold)
            j = c6_to_j.get(c6, -1)
            if j < 0 or bt[j] == 2:
                continue
            p2i = int(j_to_p2[j])
            if p2i < 0:
                continue

            prev_hold = prev_q_hold_map.get(c6, 0)
            delta_hold = int(row.n_top_pm_hold) - prev_hold
            n_nh = int(row.n_top_pm_new_or_heavy_add)
            n_new = int(row.n_top_pm_new_entry)
            w_chg = float(row.sum_weight_chg_pp)

            # Strict PM significant build/first-entry definition
            is_pm_sig = (n_nh >= 2) or (delta_hold >= 2)
            if not is_pm_sig:
                continue
            n_sig_pm += 1

            amt_med = float(amt_q_med[j]) if np.isfinite(amt_q_med[j]) else 0.0
            amt_end = float(amt20[t1_q, j]) if np.isfinite(amt20[t1_q, j]) else 0.0
            is_liq = (amt_med >= 1.0) or (amt_end >= 1.0)
            not_st_q = (not bool(is_st[t1_q, j])) and (ldays[t1_q, j] >= 30)

            rq = float(ret_q_all[j]) if np.isfinite(ret_q_all[j]) else np.nan
            rs60 = float(ret_s60_all[j]) if np.isfinite(ret_s60_all[j]) else np.nan
            rm60 = float(ret_m60_all[j]) if np.isfinite(ret_m60_all[j]) else np.nan
            re60 = float(ret_e60_all[j]) if np.isfinite(ret_e60_all[j]) else np.nan

            ex_q = (rq - c300_q) if np.isfinite(rq) else -9.0
            ex_s60 = (rs60 - c300_s60) if np.isfinite(rs60) else -9.0
            ex_m60 = (rm60 - c300_m60) if np.isfinite(rm60) else -9.0
            ex_e60 = (re60 - c300_e60) if np.isfinite(re60) else -9.0

            valid_rs = [x for x in (rq, rs60, rm60, re60) if np.isfinite(x)]
            best_ret = max(valid_rs) if valid_rs else np.nan
            best_ex300 = max(ex_q, ex_s60, ex_m60, ex_e60)

            # Pre-quarter strictly PIT attributes (at t_pre = t0_q - 1)
            hp_pre = float(hp_semi_p2[t_pre, p2i]) if np.isfinite(hp_semi_p2[t_pre, p2i]) else 0.0
            hp_all_pre = float(hp_all_p2[t_pre, p2i]) if np.isfinite(hp_all_p2[t_pre, p2i]) else 0.0
            fc_pre = float(fc_semi_p2[t_pre, p2i]) if np.isfinite(fc_semi_p2[t_pre, p2i]) else 0.0
            ld_pre = int(ldays[t_pre, j]) if np.isfinite(ldays[t_pre, j]) else 0
            r250_pre = float(ret250_p2[t_pre, p2i]) if np.isfinite(ret250_p2[t_pre, p2i]) else np.nan
            r180_pre = float(ret180_p2[t_pre, p2i]) if np.isfinite(ret180_p2[t_pre, p2i]) else np.nan
            fmv_pre = float(fmv[t_pre, j]) if np.isfinite(fmv[t_pre, j]) else 0.0
            amt_pre = float(amt20[t_pre, j]) if np.isfinite(amt20[t_pre, j]) else 0.0

            lo_4q = max(0, t_pre - 252)
            lo_8q = max(0, t_pre - 504)
            with np.errstate(all="ignore"):
                max_hp_4q = float(np.nanmax(hp_semi_p2[lo_4q:t_pre + 1, p2i]))
                max_hp_8q = float(np.nanmax(hp_semi_p2[lo_8q:t_pre + 1, p2i]))
            if not np.isfinite(max_hp_4q):
                max_hp_4q = hp_pre
            if not np.isfinite(max_hp_8q):
                max_hp_8q = hp_pre
            hist_pm = past_q_pm_hold_hist.get(c6, [])
            max_pm_4q = max(hist_pm[-4:]) if hist_pm else 0
            max_pm_8q = max(hist_pm[-8:]) if hist_pm else 0

            # Clean archetype definition (spot + cycle peak without misclassifying washed-out low-crowding turnarounds)
            is_old_heavy_king = (
                (hp_pre >= 15.0)
                or (max_hp_8q >= 15.0 and (hp_pre >= 10.0 or (np.isfinite(r250_pre) and r250_pre >= 0.50)))
                or (hp_pre >= 12.0 and np.isfinite(r250_pre) and r250_pre >= 0.60)
            )
            is_fresh_light = (hp_pre < 8.0) and (max_hp_4q < 10.0) and (max_pm_4q <= 2)
            if is_old_heavy_king:
                archetype = "OLD_HEAVY_KING"
            elif is_fresh_light and ld_pre <= 980:
                archetype = "FRESH_NEW_IPO"
            elif is_fresh_light:
                archetype = "FRESH_OLD_SECTOR"
            else:
                archetype = "MID_CROWDED_CONT"

            in_top10pct_mkt = (np.isfinite(rq) and rq >= p90_q) or (np.isfinite(re60) and re60 >= p90_e60)
            beat_300_25 = (best_ex300 >= 0.25)
            is_true_winner = is_liq and not_st_q and (in_top10pct_mkt or beat_300_25) and (np.isfinite(best_ret) and best_ret >= 0.20)

            rec = {
                "quarter": q_str,
                "year": int(q_str[:4]),
                "q_num": int(q_str[-1]),
                "q_start": dates_ev[t0_q],
                "q_end": dates_ev[t1_q],
                "t0_q": t0_q,
                "t1_q": t1_q,
                "j": j,
                "stock_code": c6,
                "stock_name": str(row.stock_name) or names.get(c6, ""),
                "sw1_2021": str(row.sw1_2021),
                "sw2_2021": str(row.sw2_2021),
                "sw3_2021": str(row.sw3_2021),
                "n_top_pm_hold": int(row.n_top_pm_hold),
                "prev_q_pm_hold": prev_hold,
                "delta_pm_hold": delta_hold,
                "n_top_pm_new_entry": n_new,
                "n_top_pm_heavy_add": int(row.n_top_pm_heavy_add),
                "n_top_pm_new_or_heavy_add": n_nh,
                "sum_nav_weight": float(row.sum_nav_weight),
                "sum_weight_chg_pp": w_chg,
                "top_holding_funds": str(row.top_holding_funds),
                "amt_q_med_yi": round(amt_med, 2),
                "amt_q_end_yi": round(amt_end, 2),
                "ret_q": round(rq, 4) if np.isfinite(rq) else np.nan,
                "ret_s60": round(rs60, 4) if np.isfinite(rs60) else np.nan,
                "ret_m60": round(rm60, 4) if np.isfinite(rm60) else np.nan,
                "ret_e60": round(re60, 4) if np.isfinite(re60) else np.nan,
                "best_ret": round(best_ret, 4) if np.isfinite(best_ret) else np.nan,
                "best_ex300": round(best_ex300, 4) if np.isfinite(best_ex300) else np.nan,
                "p90_q_thr": round(p90_q, 4),
                "p90_e60_thr": round(p90_e60, 4),
                "hp_semi_pre": round(hp_pre, 2),
                "hp_all_pre": round(hp_all_pre, 2),
                "fc_semi_pre": round(fc_pre, 0),
                "max_hp_semi_4q": round(max_hp_4q, 2),
                "max_hp_semi_8q": round(max_hp_8q, 2),
                "max_pm_hold_4q": max_pm_4q,
                "max_pm_hold_8q": max_pm_8q,
                "days_listed_pre": ld_pre,
                "ret_250d_pre": round(r250_pre, 4) if np.isfinite(r250_pre) else np.nan,
                "ret_180d_pre": round(r180_pre, 4) if np.isfinite(r180_pre) else np.nan,
                "fmv_pre_yi": round(fmv_pre, 2),
                "amt20_pre_yi": round(amt_pre, 2),
                "archetype": archetype,
                "is_old_heavy_king": bool(is_old_heavy_king),
                "is_fresh_face": bool(is_fresh_light),
                "is_fresh_new_ipo": bool(archetype == "FRESH_NEW_IPO"),
                "is_fresh_old_sec": bool(archetype == "FRESH_OLD_SECTOR"),
                "is_super_dragon": bool(np.isfinite(best_ret) and best_ret >= 0.50),
                "is_true_winner": bool(is_true_winner),
            }
            all_pm_added_rows.append(rec)
            if is_true_winner:
                n_win_q += 1
                winner_rows.append(rec)

        for c6_k, h_cnt in curr_hold_map.items():
            past_q_pm_hold_hist.setdefault(c6_k, []).append(h_cnt)
        prev_q_hold_map = curr_hold_map

        q_summary_rows.append({
            "quarter": q_str, "n_pm_sig_add": n_sig_pm, "n_true_winners": n_win_q,
            "p90_q_pct": round(p90_q * 100, 1), "csi300_q_pct": round(c300_q * 100, 1),
        })

    df_all_pm = pd.DataFrame(all_pm_added_rows)
    df_win = pd.DataFrame(winner_rows)
    df_win.to_parquet(f"{OUT_DIR}/pm_true_winners_2016_2023.parquet", index=False)
    df_win.to_csv(f"{OUT_DIR}/pm_true_winners_2016_2023.csv", index=False, encoding="utf-8-sig")
    df_all_pm.to_parquet(f"{CACHE_DIR}/pm_sig_added_all_2016_2023.parquet", index=False)

    n_w = len(df_win)
    arch_counts = df_win["archetype"].value_counts().to_dict()
    fresh_share = float(df_win["is_fresh_face"].mean() * 100.0)
    fresh_ipo_share = float(df_win["is_fresh_new_ipo"].mean() * 100.0)
    fresh_old_share = float(df_win["is_fresh_old_sec"].mean() * 100.0)
    old_king_share = float(df_win["is_old_heavy_king"].mean() * 100.0)
    mid_share = float((df_win["archetype"] == "MID_CROWDED_CONT").mean() * 100.0)

    hp_lt8_pct = float((df_win["hp_semi_pre"] < 8.0).mean() * 100.0)
    hp_ge15_pct = float((df_win["hp_semi_pre"] >= 15.0).mean() * 100.0)
    hp8q_ge15_pct = float((df_win["max_hp_semi_8q"] >= 15.0).mean() * 100.0)

    # Era split (2016-2020 vs 2021-2023)
    era_stats = {}
    for elbl, m_era in [("2016_2020_WhiteHorse", df_win["year"] <= 2020), ("2021_2023_Rotation", df_win["year"] >= 2021)]:
        sub = df_win[m_era]
        era_stats[elbl] = {
            "n_winners": int(len(sub)),
            "hp_lt8_pct": round(float((sub["hp_semi_pre"] < 8.0).mean() * 100.0), 2),
            "hp_spot_ge15_pct": round(float((sub["hp_semi_pre"] >= 15.0).mean() * 100.0), 2),
            "hp_8q_ge15_pct": round(float((sub["max_hp_semi_8q"] >= 15.0).mean() * 100.0), 2),
            "fresh_face_pct": round(float(sub["is_fresh_face"].mean() * 100.0), 2),
            "old_heavy_king_pct": round(float(sub["is_old_heavy_king"].mean() * 100.0), 2),
        }

    # Super dragons >= +50%
    w50 = df_win[df_win["is_super_dragon"]]
    super_stats = {
        "n_super_dragons_ge50pct": int(len(w50)),
        "hp_lt8_pct": round(float((w50["hp_semi_pre"] < 8.0).mean() * 100.0), 2),
        "hp_spot_ge15_pct": round(float((w50["hp_semi_pre"] >= 15.0).mean() * 100.0), 2),
        "fresh_face_pct": round(float(w50["is_fresh_face"].mean() * 100.0), 2),
        "old_heavy_king_pct": round(float(w50["is_old_heavy_king"].mean() * 100.0), 2),
    }

    q_grp = df_win.groupby("quarter").agg(
        n=("stock_code", "count"),
        fresh_pct=("is_fresh_face", "mean"),
        old_pct=("is_old_heavy_king", "mean"),
        hp_lt8_pct=("hp_semi_pre", lambda s: (s < 8.0).mean()),
        hp_ge15_pct=("hp_semi_pre", lambda s: (s >= 15.0).mean()),
    ).reindex(quarters).fillna(0.0)
    t_share_paired, p_share_paired = stats.ttest_rel(q_grp["fresh_pct"], q_grp["old_pct"])
    t_hp_paired, p_hp_paired = stats.ttest_rel(q_grp["hp_lt8_pct"], q_grp["hp_ge15_pct"])

    # Conditional outcomes on ALL PM-added stocks
    g_fresh = df_all_pm[df_all_pm["is_fresh_face"]]
    g_old = df_all_pm[df_all_pm["is_old_heavy_king"]]
    g_spot_lt8 = df_all_pm[df_all_pm["hp_semi_pre"] < 8.0]
    g_spot_ge15 = df_all_pm[df_all_pm["hp_semi_pre"] >= 15.0]

    r_f = g_fresh["best_ret"].dropna().to_numpy(float)
    r_o = g_old["best_ret"].dropna().to_numpy(float)
    r_8 = g_spot_lt8["best_ret"].dropna().to_numpy(float)
    r_15 = g_spot_ge15["best_ret"].dropna().to_numpy(float)
    ex_f = g_fresh["best_ex300"].dropna().to_numpy(float)
    ex_o = g_old["best_ex300"].dropna().to_numpy(float)
    t_ret_welch, p_ret_welch = stats.ttest_ind(r_f, r_o, equal_var=False)
    t_ex_welch, p_ex_welch = stats.ttest_ind(ex_f, ex_o, equal_var=False)
    t_hp_welch, p_hp_welch = stats.ttest_ind(r_8, r_15, equal_var=False)
    mw_u, p_mw = stats.mannwhitneyu(r_f, r_o, alternative="greater")

    hyp_audit = {
        "training_period": "2016-Q1 .. 2023-Q4 (32 quarters, max_date <= 2023-12-31)",
        "n_pm_sig_added_all": int(len(df_all_pm)),
        "n_true_pm_winners": int(n_w),
        "winners_per_quarter_mean": round(n_w / 32.0, 1),
        "archetype_counts": arch_counts,
        "true_winner_shares_pct": {
            "Fresh_Face_Total_lt8pct": round(fresh_share, 2),
            "Fresh_New_IPO_le4y": round(fresh_ipo_share, 2),
            "Fresh_Old_Sector": round(fresh_old_share, 2),
            "Old_Heavy_King_ge15pct": round(old_king_share, 2),
            "Mid_Crowded_Cont_8_15pct": round(mid_share, 2),
        },
        "pure_single_threshold_sensitivity_pct": {
            "hp_semi_pre_lt_8pct": round(hp_lt8_pct, 2),
            "hp_semi_pre_ge_15pct_spot": round(hp_ge15_pct, 2),
            "max_hp_semi_past8q_ge_15pct": round(hp8q_ge15_pct, 2),
        },
        "era_breakdown": era_stats,
        "super_dragons_ge50pct": super_stats,
        "per_quarter_paired_ttest": {
            "mean_fresh_q_pct": round(float(q_grp["fresh_pct"].mean() * 100), 2),
            "mean_old_q_pct": round(float(q_grp["old_pct"].mean() * 100), 2),
            "fresh_vs_old_t": round(float(t_share_paired), 3),
            "fresh_vs_old_p": float(p_share_paired),
            "hp_lt8_vs_spot_ge15_t": round(float(t_hp_paired), 3),
            "hp_lt8_vs_spot_ge15_p": float(p_hp_paired),
        },
        "conditional_pm_added_performance": {
            "n_fresh_added": int(len(g_fresh)),
            "n_old_king_added": int(len(g_old)),
            "fresh_mean_best_ret_pct": round(float(r_f.mean() * 100), 2),
            "old_mean_best_ret_pct": round(float(r_o.mean() * 100), 2),
            "welch_t_best_ret": round(float(t_ret_welch), 3),
            "welch_p_best_ret": float(p_ret_welch),
            "fresh_mean_ex300_pct": round(float(ex_f.mean() * 100), 2),
            "old_mean_ex300_pct": round(float(ex_o.mean() * 100), 2),
            "welch_t_ex300": round(float(t_ex_welch), 3),
            "welch_p_ex300": float(p_ex_welch),
            "hp_lt8_mean_best_ret_pct": round(float(r_8.mean() * 100), 2),
            "hp_spot_ge15_mean_best_ret_pct": round(float(r_15.mean() * 100), 2),
            "hp_lt8_vs_ge15_welch_t": round(float(t_hp_welch), 3),
            "hp_lt8_vs_ge15_welch_p": float(p_hp_welch),
            "mann_whitney_p_greater": float(p_mw),
            "fresh_tail_ge50pct_rate": round(float((r_f >= 0.50).mean() * 100.0), 2),
            "old_tail_ge50pct_rate": round(float((r_o >= 0.50).mean() * 100.0), 2),
        },
        "quarter_counts": q_summary_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{CACHE_DIR}/step1_hypothesis_2016_2023.json", "w", encoding="utf-8") as f:
        json.dump(hyp_audit, f, ensure_ascii=False, indent=2)

    print(f"[STEP1 STRICT DONE] 32Q true PM winners={n_w} ({n_w/32:.1f}/Q) from {len(df_all_pm)} PM-sig-added | {time.time()-t0:.1f}s")
    print(f"  Pure HP: <8%={hp_lt8_pct:.1f}% vs spot>=15%={hp_ge15_pct:.1f}% (32Q paired t={t_hp_paired:.3f}, p={p_hp_paired:.2e})")
    print(f"  Archetype: FreshFace={fresh_share:.1f}% (NewIPO={fresh_ipo_share:.1f}%, OldSec={fresh_old_share:.1f}%) vs OldHeavyKing={old_king_share:.1f}% vs Mid={mid_share:.1f}%")
    print(f"  Era split: 2016-2020 (hp<8%={era_stats['2016_2020_WhiteHorse']['hp_lt8_pct']}% vs spot>=15%={era_stats['2016_2020_WhiteHorse']['hp_spot_ge15_pct']}%) | 2021-2023 (hp<8%={era_stats['2021_2023_Rotation']['hp_lt8_pct']}% vs spot>=15%={era_stats['2021_2023_Rotation']['hp_spot_ge15_pct']}%)")
    print(f"  Cond PM-Added BestRet: hp<8%={r_8.mean()*100:.2f}% vs spot>=15%={r_15.mean()*100:.2f}% (t={t_hp_welch:.3f}, p={p_hp_welch:.2e})")


if __name__ == "__main__":
    main()
