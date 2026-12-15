#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_part1_2_regime_collision.py — Task 1 (Regime Changepoint) & Task 2 (Abnormal Collision)."""
from __future__ import annotations

import math
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = os.path.dirname(os.path.abspath(__file__))
if CUR not in sys.path:
    sys.path.insert(0, CUR)
import lib_abn_fast as lib


def _binom_ll(k: int, n: int) -> float:
    if n <= 0 or k <= 0 or k >= n:
        return 0.0
    p = k / n
    return k * math.log(p) + (n - k) * math.log(1.0 - p)


def detect_changepoints(mdf: pd.DataFrame, k_col: str, n_col: str, label: str) -> dict:
    """Scan all monthly split points using Binomial LR test, BIC, and Pettitt rank test."""
    ms = mdf["ym"].tolist()
    ks = mdf[k_col].to_numpy(int)
    ns = mdf[n_col].to_numpy(int)
    tot_k, tot_n = int(ks.sum()), int(ns.sum())
    ll0 = _binom_ll(tot_k, tot_n)

    best_lr, best_idx = -1.0, -1
    lr_rows = []
    for i in range(6, len(ms)):
        k1, n1 = int(ks[:i].sum()), int(ns[:i].sum())
        k2, n2 = int(ks[i:].sum()), int(ns[i:].sum())
        if n1 < 20 or n2 < 20:
            continue
        lr = 2.0 * ((_binom_ll(k1, n1) + _binom_ll(k2, n2)) - ll0)
        p1, p2 = k1 / n1, k2 / n2
        lr_rows.append({"ym": ms[i], "lr": lr, "p_pre": round(p1 * 100, 2), "p_post": round(p2 * 100, 2), "n1": n1, "n2": n2})
        if lr > best_lr:
            best_lr, best_idx = lr, i

    # Restrict recent surge scan to >= 2023-01 to check latest upward structural shift
    rec_rows = [r for r in lr_rows if r["ym"] >= "2023-01" and r["p_post"] > r["p_pre"]]
    best_up = max(rec_rows, key=lambda r: r["lr"]) if rec_rows else {}

    # Two-break scan (BIC penalty = 2 * log(tot_n) per extra param)
    best_2_lr, best_pair = -1.0, None
    for i in range(6, len(ms) - 12):
        for j in range(i + 6, len(ms) - 3):
            k1, n1 = int(ks[:i].sum()), int(ns[:i].sum())
            k2, n2 = int(ks[i:j].sum()), int(ns[i:j].sum())
            k3, n3 = int(ks[j:].sum()), int(ns[j:].sum())
            if min(n1, n2, n3) < 20:
                continue
            lr2 = 2.0 * ((_binom_ll(k1, n1) + _binom_ll(k2, n2) + _binom_ll(k3, n3)) - ll0)
            if lr2 > best_2_lr:
                best_2_lr = lr2
                best_pair = (ms[i], ms[j], round(k1 / n1 * 100, 2), round(k2 / n2 * 100, 2), round(k3 / n3 * 100, 2))

    # Pettitt test on monthly ratios (valid months with n>=5)
    valid = ns >= 5
    rates = np.where(valid, ks / np.maximum(ns, 1), np.nan)
    vm = [m for m, ok in zip(ms, valid) if ok]
    vr = rates[valid]
    T = len(vr)
    U = np.array([sum(np.sign(vr[j] - vr[i]) for i in range(t + 1) for j in range(t + 1, T)) for t in range(T - 1)])
    p_idx = int(np.argmax(np.abs(U)))
    K_pet = float(np.abs(U[p_idx]))
    p_pet = min(1.0, 2.0 * math.exp(-6.0 * (K_pet ** 2) / (T ** 3 + T ** 2)))
    best_row = [r for r in lr_rows if r["ym"] == ms[best_idx]][0]
    bic_delta = (best_2_lr - best_lr) - math.log(max(tot_n, 2))
    return {
        "series": label, "tot_k": tot_k, "tot_n": tot_n, "base_pct": round(tot_k / tot_n * 100, 2),
        "mle_1break_ym": best_row["ym"], "mle_lr": round(best_row["lr"], 2),
        "mle_p_pre%": best_row["p_pre"], "mle_p_post%": best_row["p_post"],
        "up_2023plus_ym": best_up.get("ym", ""), "up_2023plus_lr": round(best_up.get("lr", 0.0), 2),
        "up_p_pre%": best_up.get("p_pre", np.nan), "up_p_post%": best_up.get("p_post", np.nan),
        "pettitt_ym": vm[min(p_idx + 1, T - 1)], "pettitt_pval": round(p_pet, 6),
        "two_break_pair": str(best_pair), "two_break_bic_gain": round(bic_delta, 2),
    }


def agg_period_table(df: pd.DataFrame, group_col: str, tag: str) -> pd.DataFrame:
    """Summarize PreWave & FlatBase counts and shares over period column."""
    rows = []
    for key, g in df.groupby(group_col, sort=True):
        n = len(g)
        pw = (g["wave_class"] == "PreWave_1_8d").sum()
        pw1 = (g["pw_sub"] == "PW_1B").sum()
        pw2 = (g["pw_sub"] == "PW_2B").sum()
        pw3 = (g["pw_sub"] == "PW_3pB").sum()
        pw12 = pw1 + pw2
        fw = (g["wave_class"] == "Far_Washout_9_11d").sum()
        fb = (g["wave_class"] == "Clean_FlatBase").sum()
        pb = ((g["wave_class"] == "PreWave_1_8d") & (g["wash_pullback_close"])).sum()
        rows.append({
            "tag": tag, group_col: key, "n_tot": int(n),
            "n_pw": int(pw), "pct_pw": round(pw / n * 100, 1) if n else 0.0,
            "n_pw12": int(pw12), "pct_pw12": round(pw12 / n * 100, 1) if n else 0.0,
            "n_pw1": int(pw1), "pct_pw1": round(pw1 / n * 100, 1) if n else 0.0,
            "n_pw2": int(pw2), "pct_pw2": round(pw2 / n * 100, 1) if n else 0.0,
            "n_pw3p": int(pw3), "pct_pw3p": round(pw3 / n * 100, 1) if n else 0.0,
            "pct_pw_pullback": round(pb / max(pw, 1) * 100, 1),
            "n_fw": int(fw), "pct_fw": round(fw / n * 100, 1) if n else 0.0,
            "n_fb": int(fb), "pct_fb": round(fb / n * 100, 1) if n else 0.0,
        })
    return pd.DataFrame(rows)


def task2_collision_analysis(w10: pd.DataFrame, cp_ym: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare sp10 remaining & collision rates at 3B/4B/5B/6B + first board hitting <=10%."""
    periods = [
        ("ALL_21_26", "2021-01-01", "2026-12-31"),
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("P2_25_26", "2025-01-01", "2026-12-31"),
        ("POST_2410", "2024-10-01", "2026-12-31"),
        ("POST_CP", f"{cp_ym}-01", "2026-12-31"),
    ]
    groups = [
        ("PreWave_All", w10["wave_class"] == "PreWave_1_8d"),
        ("PW_1_2B", w10["pw_sub"].isin(["PW_1B", "PW_2B"])),
        ("PW_1B", w10["pw_sub"] == "PW_1B"),
        ("PW_2B", w10["pw_sub"] == "PW_2B"),
        ("PW_3pB", w10["pw_sub"] == "PW_3pB"),
        ("Clean_FlatBase", w10["wave_class"] == "Clean_FlatBase"),
    ]
    rows = []
    for ep, lo, hi in periods:
        ep_m = (w10["start_date"] >= lo) & (w10["start_date"] <= hi)
        for k in (3, 4, 5, 6):
            has_k = ep_m & (w10["len"] >= k) & w10[f"sp10_b{k}"].notna()
            for gname, gm in groups:
                sub = w10[has_k & gm]
                if sub.empty:
                    continue
                sp = sub[f"sp10_b{k}"].to_numpy(float)
                ctrig = sub[f"cum_trig10_b{k}"].to_numpy(bool)
                # Prior reset before board k makes sp10 jump ~80%; cap effective space at 0 if triggered in [s..t_k]
                prior_trig = ctrig & (sp > 0.0)
                eff_sp = np.where(prior_trig, 0.0, sp)
                untrig_sp = sp[~prior_trig]
                hit10 = ctrig | (sp <= 10.0)
                hit12 = ctrig | (sp <= 12.0)
                rows.append({
                    "epoch": ep, "board": f"{k}B", "group": gname, "n": int(len(sub)),
                    "eff_sp10_med%": round(float(np.median(eff_sp)), 2),
                    "eff_sp10_mean%": round(float(np.mean(eff_sp)), 2),
                    "untrig_sp10_med%": round(float(np.median(untrig_sp)), 2) if len(untrig_sp) else np.nan,
                    "hit_or_1b10%": round(float(hit10.mean() * 100), 1),
                    "hit_or_near12%": round(float(hit12.mean() * 100), 1),
                    "cum_trig10%": round(float(ctrig.mean() * 100), 1),
                })

    # Also compute which board (3/4/5/6) first hit <=10% or <=12% among >=5B waves
    first_rows = []
    w5 = w10[w10["len"] >= 5].copy()
    groups_w5 = [
        ("PreWave_All", w5["wave_class"] == "PreWave_1_8d"),
        ("PW_1_2B", w5["pw_sub"].isin(["PW_1B", "PW_2B"])),
        ("PW_1B", w5["pw_sub"] == "PW_1B"),
        ("PW_2B", w5["pw_sub"] == "PW_2B"),
        ("PW_3pB", w5["pw_sub"] == "PW_3pB"),
        ("Clean_FlatBase", w5["wave_class"] == "Clean_FlatBase"),
    ]
    for ep, lo, hi in periods:
        em = (w5["start_date"] >= lo) & (w5["start_date"] <= hi)
        for gname, gm in groups_w5:
            sub = w5[em & gm]
            if sub.empty:
                continue
            b_hit10, b_hit12 = [], []
            for r in sub.itertuples(index=False):
                f10 = f12 = 7
                for k in (3, 4, 5, 6):
                    if k > r.len:
                        break
                    spv = getattr(r, f"sp10_b{k}")
                    ctv = getattr(r, f"cum_trig10_b{k}")
                    if f10 == 7 and (ctv or (pd.notna(spv) and spv <= 10.0)):
                        f10 = k
                    if f12 == 7 and (ctv or (pd.notna(spv) and spv <= 12.0)):
                        f12 = k
                b_hit10.append(f10)
                b_hit12.append(f12)
            a10, a12 = np.array(b_hit10), np.array(b_hit12)
            first_rows.append({
                "epoch": ep, "group": gname, "n_ge5B": int(len(sub)),
                "avg_first_b10": round(float(a10.mean()), 2),
                "med_first_b10": round(float(np.median(a10)), 1),
                "pct_hit10_by_4B": round(float((a10 <= 4).mean() * 100), 1),
                "pct_hit10_by_5B": round(float((a10 <= 5).mean() * 100), 1),
                "avg_first_b12": round(float(a12.mean()), 2),
                "pct_hit12_by_4B": round(float((a12 <= 4).mean() * 100), 1),
                "pct_hit12_by_5B": round(float((a12 <= 5).mean() * 100), 1),
            })
    return pd.DataFrame(rows), pd.DataFrame(first_rows)


def main() -> None:
    w = pd.read_parquet(lib.OUT_DIR / "waves_events.parquet")
    w["yr"] = w["start_date"].str[:4]
    w["qtr"] = w["start_date"].str[:4] + "Q" + (((w["start_date"].str[5:7].astype(int) - 1) // 3) + 1).astype(str)
    w["ym"] = w["start_date"].str[:7]

    w10_3 = w[w["is_10cm"] & (w["len"] >= 3)].copy()
    w10_4 = w[w["is_10cm"] & (w["len"] >= 4)].copy()
    w20_2 = w[(~w["is_10cm"]) & (w["len"] >= 2)].copy()
    w20_3 = w[(~w["is_10cm"]) & (w["len"] >= 3)].copy()
    w20_4 = w[(~w["is_10cm"]) & (w["len"] >= 4)].copy()

    # Yearly & Quarterly summaries
    yr_df = pd.concat([
        agg_period_table(w10_3, "yr", "10cm_ge3B"),
        agg_period_table(w10_4, "yr", "10cm_ge4B"),
        agg_period_table(w20_2, "yr", "20cm_ge2B"),
        agg_period_table(w20_3, "yr", "20cm_ge3B"),
        agg_period_table(w20_4, "yr", "20cm_ge4B"),
    ], ignore_index=True)
    qtr_df = pd.concat([
        agg_period_table(w10_3, "qtr", "10cm_ge3B"),
        agg_period_table(w10_4, "qtr", "10cm_ge4B"),
    ], ignore_index=True)
    yr_df.to_csv(lib.OUT_DIR / "part1_yearly_regime.csv", index=False)
    qtr_df.to_csv(lib.OUT_DIR / "part1_quarterly_regime.csv", index=False)

    # Monthly 2021-01..2026-12 for changepoint detection
    m10_3 = agg_period_table(w10_3, "ym", "10cm_ge3B")
    m10_4 = agg_period_table(w10_4, "ym", "10cm_ge4B")
    # Also clean-calendar sensitivity (no gap/ST in pre12)
    w10_3_clean = w10_3[(w10_3["cal_gap_pre12"] == 12) & (~w10_3["any_st_pre12"]) & (~w10_3["has_wave_gap"])]
    m10_3_clean = agg_period_table(w10_3_clean, "ym", "10cm_ge3B_clean")

    cp_rows = [
        detect_changepoints(m10_3, "n_pw", "n_tot", "10cm_ge3B_PreWave_All"),
        detect_changepoints(m10_3, "n_pw12", "n_tot", "10cm_ge3B_PW_1_2B"),
        detect_changepoints(m10_3, "n_pw1", "n_tot", "10cm_ge3B_PW_1B"),
        detect_changepoints(m10_4, "n_pw", "n_tot", "10cm_ge4B_PreWave_All"),
        detect_changepoints(m10_4, "n_pw12", "n_tot", "10cm_ge4B_PW_1_2B"),
        detect_changepoints(m10_3_clean, "n_pw", "n_tot", "10cm_ge3B_CleanCal_PW"),
    ]
    cp_df = pd.DataFrame(cp_rows)
    cp_df.to_csv(lib.OUT_DIR / "part1_changepoints.csv", index=False)
    m24_26 = pd.concat([m10_3[m10_3["ym"] >= "2024-01"], m10_4[m10_4["ym"] >= "2024-01"]], ignore_index=True)
    m24_26.to_csv(lib.OUT_DIR / "part1_monthly_2024_2026.csv", index=False)

    # Top 15 2026-07..2026-12 PreWave cases (focus PW_1B/2B & long streaks)
    cands = w10_3[(w10_3["start_date"] >= "2026-07-01") & (w10_3["wave_class"] == "PreWave_1_8d")].copy()
    cands["is_pw12"] = cands["pw_sub"].isin(["PW_1B", "PW_2B"])
    top15 = cands.sort_values(["is_pw12", "len", "peak_sp10", "start_date"], ascending=[False, False, True, False]).head(15)
    top15_cols = [
        "code6", "name", "start_date", "peak_date", "pw_sub", "pre_stk", "gap_days",
        "wash_pullback_close", "wash_ret_net", "len", "peak_sp10", "min_sp10_wave", "any_trig10_wave",
    ]
    top15[top15_cols].to_csv(lib.OUT_DIR / "part1_top15_2026h2_cases.csv", index=False)

    # Use upward 2023+ MLE changepoint of 10cm_ge3B_PreWave_All for Task 2/3 post-CP slice
    cp_ym = str(cp_df.loc[cp_df["series"] == "10cm_ge3B_PreWave_All", "up_2023plus_ym"].iloc[0])
    col_df, fb_df = task2_collision_analysis(w10_3, cp_ym)
    col_df.to_csv(lib.OUT_DIR / "part2_collision_by_board.csv", index=False)
    fb_df.to_csv(lib.OUT_DIR / "part2_first_abn_board.csv", index=False)

    print("=== YEARLY REGIME (10cm >=3B & >=4B) ===")
    print(yr_df[yr_df["tag"].isin(["10cm_ge3B", "10cm_ge4B"])][["tag","yr","n_tot","n_pw","pct_pw","pct_pw12","pct_pw1","pct_pw2","pct_pw3p","pct_fb"]].to_string(index=False))
    print("\n=== CHANGEPOINT DETECTION ===")
    print(cp_df.to_string(index=False))
    print("\n=== COLLISION BY BOARD (ALL_21_26 & POST_CP) ===")
    print(col_df[col_df["epoch"].isin(["ALL_21_26", "POST_CP"]) & col_df["group"].isin(["PreWave_All","PW_1_2B","Clean_FlatBase"])].to_string(index=False))
    print("\n=== FIRST BOARD HITTING <=10% / <=12% (AMONG >=5B) ===")
    print(fb_df[fb_df["epoch"].isin(["ALL_21_26", "POST_CP"]) & fb_df["group"].isin(["PreWave_All","PW_1_2B","Clean_FlatBase"])].to_string(index=False))


if __name__ == "__main__":
    main()
