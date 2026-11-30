#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_audit_subsector_leaders.py
Low-RSS (<700 MB) standalone verification of Buwen's hard acceptance rule:
1) Catalogs all 2021-2026 institutional fine sub-industry (SW3) #1 leaders achieving >= +60% forward 60d rally
2) Computes Top-3 Signal Recall & Actual Executed Portfolio Capture across IB1..IB6 + Regime_Router
3) Exports captured_subsector_leaders_2021_2026.csv & subsector_60pct_leaders_recall_2021_2026.csv
4) Writes inst_beta_scorecards_v1.json with scorecard metadata + empirical optimal exits + leader recall audit
Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import W2B_MMAP, OUT_DIR, CACHE_DIR, get_grid_meta, check_mem, rss_mb
from scorecard_definitions import STRAT_IDS, SCORECARD_METADATA

SCORE_DIR = f"{CACHE_DIR}/scores"


def main():
    t0 = time.time()
    meta = get_grid_meta()
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    dates = meta["dates_ev"]
    codes = meta["codes_2b"]
    is_beta_on = (meta["reg_df"]["is_beta_on"].fillna(0).to_numpy() == 1)

    i21 = int(np.searchsorted(dates, "2021-01-04"))
    names_map = json.load(open(f"{CACHE_DIR}/stock_names_map.json", encoding="utf-8"))
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    sw2_names, sw3_names = vocab["sw2"], vocab["sw3"]
    unk3 = int(vocab["unk3"])

    # Only map 2021-2026 slice [i21:] so total memory stays < 500 MB!
    s_raw = i0 + i21
    sw2_21 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[s_raw:]
    sw3_21 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[s_raw:]
    rf60_21 = np.load(f"{W2B_MMAP}/raw/ret_fwd_60.npy", mmap_mode="r")[s_raw:]
    trad_21 = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[s_raw:]
    is_st_21 = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[s_raw:]
    ldays_21 = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[s_raw:]
    fmv_21 = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[s_raw:]
    amt20_21 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[s_raw:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")

    # 1) Load Top-3 signals across IB1..IB5 (and IB6) in 2021-2026
    top3_days_by_j: dict[int, list[tuple[int, str, int]]] = {}
    for sid in STRAT_IDS:
        npz = np.load(f"{SCORE_DIR}/{sid}_top30.npz")
        cols_flat, ptr = npz["cols"], npz["ptr"]
        for t in range(i21, T_e):
            for rk, cj in enumerate(cols_flat[ptr[t] : min(ptr[t] + 3, ptr[t + 1])], 1):
                top3_days_by_j.setdefault(int(cj), []).append((t, sid, rk))

    # 2) Load executed portfolio trades
    tr_all = pd.read_parquet(f"{CACHE_DIR}/best_port_trades.parquet")
    tr21 = tr_all[tr_all["entry_t"] >= i21].copy()
    trades_by_j: dict[int, list[tuple[int, int, float, str]]] = {}
    captured_rows = []
    for _, r in tr21.iterrows():
        j = int(r["j"])
        et, xt = int(r["entry_t"]), int(r["exit_t"])
        ret_pct = float(r["ret"] * 100.0)
        pn = str(r["portfolio_strategy"])
        trades_by_j.setdefault(j, []).append((et, xt, ret_pct, pn))
        if ret_pct >= 18.0:
            et_21 = et - i21
            s2i, s3i = int(sw2_21[et_21, j]), int(sw3_21[et_21, j])
            c6 = str(codes[j])
            captured_rows.append({
                "code": c6,
                "name": names_map.get(c6, ""),
                "sw2": sw2_names[s2i] if s2i < len(sw2_names) else "",
                "sw3": sw3_names[s3i] if s3i < len(sw3_names) else "",
                "capture_type": "ACTUAL_PORTFOLIO_TRADE",
                "portfolio_strategy": pn,
                "entry_date": str(dates[et]),
                "exit_date": str(dates[xt]),
                "hold_days": int(r["hold_days"]),
                "trade_ret_pct": round(ret_pct, 2),
                "exit_reason": str(r["reason"]),
            })

    # 3) Catalog unique ground-truth >=60% SW3 sub-industry #1 bull leaders in 2021-2026
    true_waves = []
    last_wave_t: dict[int, int] = {}
    T_21 = T_e - i21
    for t21 in range(0, T_21 - 20, 5):
        t = i21 + t21
        if not is_beta_on[t]:
            continue
        r60 = rf60_21[t21]
        pool = (
            trad_21[t21] & (~is_st_21[t21]) & (bt != 2) & (ldays_21[t21] >= 120)
            & ((amt20_21[t21] / 1e8) >= 3.0) & (fmv_21[t21] >= 60.0)
            & (sw3_21[t21] != unk3) & np.isfinite(r60)
        )
        cols = np.flatnonzero(pool)
        if len(cols) < 50:
            continue
        df_w = pd.DataFrame({"j": cols, "g3": sw3_21[t21, cols], "r60": r60[cols]})
        df_w["fwd_rk"] = df_w.groupby("g3")["r60"].rank(ascending=False, method="min")
        df_w["g3_cnt"] = df_w.groupby("g3")["j"].transform("count")
        leaders = df_w[(df_w["g3_cnt"] >= 3) & (df_w["fwd_rk"] == 1) & (df_w["r60"] >= 0.60)]
        for _, lr in leaders.iterrows():
            j = int(lr["j"])
            if j in last_wave_t and t - last_wave_t[j] < 75:
                continue
            last_wave_t[j] = t
            true_waves.append((j, t, float(lr["r60"] * 100.0), int(lr["g3"])))

    n_waves = len(true_waves)
    top3_hits, actual_hits, either_hits = 0, 0, 0
    leader_wave_rows = []
    for j, t_w, max_r60, g3 in true_waves:
        c6 = str(codes[j])
        nm = names_map.get(c6, "")
        t_w21 = t_w - i21
        s2i = int(sw2_21[t_w21, j])
        s2n = sw2_names[s2i] if s2i < len(sw2_names) else ""
        s3n = sw3_names[g3] if g3 < len(sw3_names) else ""

        sig_hits = [(st, sid, rk) for st, sid, rk in top3_days_by_j.get(j, []) if t_w - 5 <= st <= t_w + 35]
        tr_hits = [(et, xt, rp, pn) for et, xt, rp, pn in trades_by_j.get(j, []) if t_w - 5 <= et <= t_w + 45]
        if sig_hits:
            top3_hits += 1
        if tr_hits:
            actual_hits += 1
        if sig_hits or tr_hits:
            either_hits += 1

        best_tr = max(tr_hits, key=lambda x: x[2]) if tr_hits else None
        first_sig = sig_hits[0] if sig_hits else None
        leader_wave_rows.append({
            "code": c6,
            "name": nm,
            "sw2": s2n,
            "sw3": s3n,
            "wave_start_date": str(dates[t_w]),
            "fwd_60d_pct": round(max_r60, 1),
            "top3_signal_captured": int(len(sig_hits) > 0),
            "first_top3_strat": f"{first_sig[1]}(#{first_sig[2]}@{dates[first_sig[0]]})" if first_sig else "",
            "actual_bought": int(len(tr_hits) > 0),
            "best_actual_trade": f"{best_tr[3]}:{best_tr[2]:+.1f}%({dates[best_tr[0]]}..{dates[best_tr[1]]})" if best_tr else "",
        })

    df_waves = pd.DataFrame(leader_wave_rows)
    df_waves.to_csv(f"{OUT_DIR}/subsector_60pct_leaders_recall_2021_2026.csv", index=False, encoding="utf-8-sig")

    df_cap = pd.DataFrame(captured_rows)
    if not df_cap.empty:
        df_cap = df_cap.sort_values(["trade_ret_pct", "entry_date"], ascending=[False, True]).drop_duplicates(["code", "entry_date", "portfolio_strategy"])
    df_cap.to_csv(f"{OUT_DIR}/captured_subsector_leaders_2021_2026.csv", index=False, encoding="utf-8-sig")

    audit_summary = {
        "total_60pct_sw3_leader_waves_2021_2026": int(n_waves),
        "top3_signal_captured": int(top3_hits),
        "top3_signal_recall_pct": round(100.0 * top3_hits / max(1, n_waves), 1),
        "actual_portfolio_bought": int(actual_hits),
        "actual_portfolio_recall_pct": round(100.0 * actual_hits / max(1, n_waves), 1),
        "combined_recall_pct": round(100.0 * either_hits / max(1, n_waves), 1),
        "total_captured_gt18pct_trades": int(len(df_cap)),
    }

    # Summarize optimal 1-slot & 3-slot exits directly from inst_beta_backtest_summary.csv
    df_sum = pd.read_csv(f"{OUT_DIR}/inst_beta_backtest_summary.csv")
    opt_tbl = {}
    s5 = df_sum[(df_sum["era"] == "5Y_21_26") & (df_sum["cost_rt_bps"] == 30) & (df_sum["slots"] == 1)]
    for sid, grp in s5.groupby("strategy"):
        best_r = grp.sort_values(["calmar", "cagr_pct"], ascending=[False, False]).iloc[0]
        opt_tbl[sid] = {
            "best_1slot_exit": str(best_r["exit_mode"]),
            "5Y_cagr_pct": float(best_r["cagr_pct"]),
            "5Y_mdd_pct": float(best_r["mdd_pct"]),
            "5Y_sharpe": float(best_r["sharpe"]),
            "5Y_calmar": float(best_r["calmar"]) if pd.notna(best_r["calmar"]) else None,
        }

    out_json = {
        "version": "Wave3A_InstBeta_Scorecards_v1",
        "generated_date": "2026-11-27",
        "universe_notes": "Strict PIT A-share (adj_close = close / qfq_factor, isST==0, incl 255 delisted + BSE patch), T-1 signal -> T open buy (30bps RT + 50bps stress).",
        "red_team_veto_rules": {
            "fund_hold_pct_float_cap": "< 25.0%",
            "notice_veto": "real_reg_tox_120d == 0 & f2_not_unlock_20d == 0 & not_resign_45d == False (plus -6pt active reduce_60d penalty)",
            "single_q_deterioration_veto": "NOT ((f2_trap_gm_collapse_h09 >= 1 & ocf/np < 0) OR (gm_qoq < -5pp & np_qoq < -20% & ocf/np < 0)) (plus -8pt GM/NP warning penalty)",
        },
        "scorecards": SCORECARD_METADATA,
        "empirical_optimal_5y_1slot": opt_tbl,
        "subsector_leader_capture_audit": audit_summary,
    }
    with open(f"{OUT_DIR}/inst_beta_scorecards_v1.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    check_mem("step2b complete")
    print(f"[step2b DONE] Leader audit: {audit_summary} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
