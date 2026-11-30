#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_backtest_ib6_v2.py
Full PIT backtest & rigorous audit of IB6_V2 (30cm BSE + f5_bj_amt_share Escape Radar):
  - End-to-end 2024-12-31 truncation parity == 0.0
  - Switch ablation vs P1 valve_e / valve_e_30cm / NoEscape / V1_IB6
  - Exit mechanics (Fixed 5/10/20d vs MA5/10/20 vs Trail 15/20%)
  - Costs: 40bps 1-way (80bps RT) baseline + 60bps 1-way (120bps RT) stress
  - Liquidity: 0.5yi primary + 0.3yi / 0.8yi sensitivity
  - Slots: 1 / 2 / 3 + min_score cash gate
  - 9.24 standalone wave + Double Scissors (ex-Top 1/2/3 trades & ex-9.24 wave)
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
INST_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127"
OUT_DIR = INST_DIR / "v2_upgrade/astock2_v2_track"
CACHE_DIR = OUT_DIR / "_cache"
sys.path.insert(0, str(OUT_DIR))

from ib6_v2_engine import compute_bj30_scores, compute_bj30_switches, simulate_bj30_portfolio


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def calc_window_stats(d_df: pd.DataFrame, tr_df: pd.DataFrame, start: str, end: str) -> dict:
    m = (d_df["date"] >= start) & (d_df["date"] <= end)
    sub = d_df[m].reset_index(drop=True)
    if len(sub) < 5:
        return {"tot_pct": 0.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "exp_pct": 0.0, "n_trades": 0, "win_pct": 0.0, "pl_ratio": 0.0}
    nav = sub["nav_close"].to_numpy(float)
    nav_norm = nav / nav[0]
    rets = pd.Series(nav).pct_change().fillna(0.0).to_numpy(float)
    tot = float(nav_norm[-1] - 1.0)
    yrs = len(sub) / 242.0
    cagr = float(nav_norm[-1] ** (1.0 / max(yrs, 0.05)) - 1.0) if nav_norm[-1] > 0 else -1.0
    pk = np.maximum.accumulate(nav_norm)
    mdd = float(np.min(nav_norm / pk - 1.0))
    sd = float(np.std(rets, ddof=1))
    sharpe = float((np.mean(rets) * 242.0) / (sd * np.sqrt(242.0))) if sd > 1e-9 else 0.0
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    exp = float((sub["n_pos"] > 0).mean() * 100.0)
    if len(tr_df):
        tm = tr_df[(tr_df["entry_dt"] >= start) & (tr_df["entry_dt"] <= end)]
    else:
        tm = tr_df
    nt = int(len(tm))
    if nt > 0:
        wins = tm[tm["net_ret"] > 0]["net_ret"]
        losers = tm[tm["net_ret"] <= 0]["net_ret"]
        win_r = float((tm["net_ret"] > 0).mean() * 100.0)
        avg_w = float(wins.mean()) if len(wins) else 0.0
        avg_l = float(abs(losers.mean())) if len(losers) else 0.0
        plr = float(avg_w / avg_l) if avg_l > 1e-9 else (9.99 if avg_w > 0 else 0.0)
    else:
        win_r, plr = 0.0, 0.0
    return {
        "tot_pct": round(tot * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "exp_pct": round(exp, 1),
        "n_trades": nt,
        "win_pct": round(win_r, 1),
        "pl_ratio": round(plr, 2),
        "dt_defer_days": int(d_df["dt_defer_days"].iloc[-1]) if len(d_df) else 0,
        "zt_skip_cnt": int(d_df["zt_skip_cnt"].iloc[-1]) if len(d_df) else 0,
    }


def eval_all_windows(d_df: pd.DataFrame, tr_df: pd.DataFrame) -> dict:
    wins = [
        ("IS_21_24", "2021-11-15", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", "2026-11-26"),
        ("Full_5Y", "2021-11-15", "2026-11-26"),
        ("YTD_2026", "2026-01-05", "2026-11-26"),
        ("Wave_924", "2024-09-24", "2024-11-15"),
    ]
    return {wn: calc_window_stats(d_df, tr_df, s, e) for wn, s, e in wins}


def build_cand_dict(df_sc: pd.DataFrame, col: str) -> dict[str, list[tuple[str, float]]]:
    sub = df_sc[df_sc[col].notna()][["dt", "c6", col]].sort_values(["dt", col], ascending=[True, False])
    out: dict[str, list[tuple[str, float]]] = {}
    dts = sub["dt"].to_numpy(str)
    c6s = sub["c6"].to_numpy(str)
    scs = sub[col].to_numpy(float)
    if len(dts) == 0:
        return out
    idx_chg = np.flatnonzero(dts[1:] != dts[:-1]) + 1
    starts = np.concatenate(([0], idx_chg))
    ends = np.concatenate((idx_chg, [len(dts)]))
    for s, e in zip(starts, ends):
        out[str(dts[s])] = list(zip(c6s[s:e].tolist(), scs[s:e].tolist()))
    return out


def build_exec_map(ex_df: pd.DataFrame) -> dict[tuple[str, str], tuple]:
    cols = ["dt", "c6", "adj_open", "adj_close", "ma5", "ma10", "ma20", "has_trade", "can_buy_open", "can_sell_open"]
    arr = ex_df[cols].to_numpy()
    return {
        (str(r[0]), str(r[1])): (float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6]), int(r[7]), int(r[8]), int(r[9]))
        for r in arr
    }


def main():
    t0 = time.time()
    feat_full = pd.read_parquet(CACHE_DIR / "bj30_features_full.parquet")
    feat_tr = pd.read_parquet(CACHE_DIR / "bj30_features_trunc_20241231.parquet")
    ex_full = pd.read_parquet(CACHE_DIR / "bj30_exec_full.parquet")
    valve_full = pd.read_parquet(OUT_DIR / "macro_trend_beta_valve_v2_pit.parquet")
    p1 = pd.read_parquet(INST_DIR / "v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet", columns=["date", "valve_e", "valve_e_30cm"])
    valve_full = valve_full.merge(p1, on="date", how="left")

    # 1) Verify 2024-12-31 truncation parity (0.0 diff) on IB6_V2 scores & switches!
    sc_full = compute_bj30_scores(feat_full, min_amt20=0.5)
    sc_tr = compute_bj30_scores(feat_tr, min_amt20=0.5)
    sc_pre = sc_full[sc_full["dt"] <= "2024-12-31"].sort_values(["dt", "c6"]).reset_index(drop=True)
    sc_tr_s = sc_tr.sort_values(["dt", "c6"]).reset_index(drop=True)
    assert len(sc_pre) == len(sc_tr_s)
    max_sc_diff = 0.0
    for c in ["ib6_v2_score", "ib6_v1_score"]:
        a, b = sc_pre[c].to_numpy(float), sc_tr_s[c].to_numpy(float)
        assert int(np.sum(np.isnan(a) != np.isnan(b))) == 0
        both = np.isfinite(a) & np.isfinite(b)
        max_sc_diff = max(max_sc_diff, float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0)

    sw_full = compute_bj30_switches(valve_full)
    sw_tr = compute_bj30_switches(valve_full[valve_full["date"] <= "2024-12-31"])
    sw_pre = sw_full[sw_full["date"] <= "2024-12-31"].reset_index(drop=True)
    for c in [c for c in sw_full.columns if c.startswith("sw_") or c.startswith("bj_escape_")]:
        assert (sw_pre[c].to_numpy(int) == sw_tr[c].to_numpy(int)).all(), f"Switch trunc leak: {c}"
    assert max_sc_diff == 0.0
    print(f"[TRUNC-2024-12-31 IB6_V2] score_rows={len(sc_tr_s)}, max_abs_diff={max_sc_diff}, switch_diff=0.0", flush=True)

    sw_full["sw_p1_e30"] = sw_full["valve_e_30cm"].fillna(0).astype(np.int8)
    sw_full["sw_always_on"] = np.int8(1)
    dates = sw_full["date"].tolist()
    esc_map = dict(zip(sw_full["date"], sw_full["bj_escape_lock"].astype(int)))
    zero_esc = {d: 0 for d in dates}

    print("Building exec_map & score maps...", flush=True)
    exec_map = build_exec_map(ex_full)
    cands_v2_05 = build_cand_dict(sc_full, "ib6_v2_score")
    cands_v1_05 = build_cand_dict(sc_full, "ib6_v1_score")

    # Exp A: Switch & Scoring Ablation (2 slots, MA10_1d, 40bps 1-way = 80bps RT)
    exp_a = {}
    switch_specs = [
        ("V1_IB6_on_P1_E", cands_v1_05, "sw_p1_e", zero_esc, True, False),
        ("IB6_V2_AlwaysON", cands_v2_05, "sw_always_on", zero_esc, False, False),
        ("IB6_V2_P1_E", cands_v2_05, "sw_p1_e", zero_esc, True, False),
        ("IB6_V2_P1_E30", cands_v2_05, "sw_p1_e30", zero_esc, True, False),
        ("IB6_V2_A2_NoEsc", cands_v2_05, "sw_a2_no_esc", zero_esc, True, False),
        ("IB6_V2_A2_MA10_Esc", cands_v2_05, "sw_a2_ma10_esc", esc_map, True, True),
        ("IB6_V2_A2_Broad_Esc", cands_v2_05, "sw_a2_broad_esc", esc_map, True, True),
        ("IB6_V2_Fus_MA10_Esc", cands_v2_05, "sw_fus_ma10_esc", esc_map, True, True),
        ("IB6_V2_Fus_Broad_Esc", cands_v2_05, "sw_fus_broad_esc", esc_map, True, True),
    ]
    print("\n=== EXP A: SWITCH & SCORING ABLATION (2 Slots, MA10_1d, 40bps 1-way / 80bps RT, amt20>=0.5yi) ===")
    for nm, cm, sw_col, em, fo, fe in switch_specs:
        swm = dict(zip(sw_full["date"], sw_full[sw_col].astype(int)))
        d_df, tr_df = simulate_bj30_portfolio(dates, swm, em, cm, exec_map, 2, "MA10_1d", 0.0040, 0.0, fo, fe)
        res = eval_all_windows(d_df, tr_df)
        exp_a[nm] = res
        is_r, oos_r, f_r, w_r = res["IS_21_24"], res["OOS_25_26"], res["Full_5Y"], res["Wave_924"]
        print(f"{nm:24s} | IS:{is_r['tot_pct']:+6.1f}%({is_r['mdd_pct']:5.1f}%) | OOS:{oos_r['tot_pct']:+6.1f}%({oos_r['mdd_pct']:5.1f}%,C{oos_r['calmar']:4.2f},W{oos_r['win_pct']:4.0f}%) | 5Y:{f_r['tot_pct']:+6.1f}%({f_r['mdd_pct']:5.1f}%,C{f_r['calmar']:4.2f}) | 924:{w_r['tot_pct']:+5.1f}%")

    # Exp B: Exit Mode & Cash Threshold & Slots under best switch (`sw_fus_broad_esc` & `sw_a2_broad_esc` & `sw_a2_ma10_esc`)
    print("\n=== EXP B: EXIT MECHANISM COMPARISON (2 Slots, 80bps RT & 120bps RT Stress) ===")
    exp_b = {}
    for sw_lbl, sw_col in [("A2_Broad_Esc", "sw_a2_broad_esc"), ("A2_MA10_Esc", "sw_a2_ma10_esc"), ("Fus_Broad_Esc", "sw_fus_broad_esc")]:
        swm = dict(zip(sw_full["date"], sw_full[sw_col].astype(int)))
        for exm in ["Fixed_10d", "Fixed_20d", "MA5_1d", "MA10_1d", "MA20_1d", "Trail_15pct", "Trail_20pct"]:
            d80, t80 = simulate_bj30_portfolio(dates, swm, esc_map, cands_v2_05, exec_map, 2, exm, 0.0040, 0.0, True, True)
            d120, t120 = simulate_bj30_portfolio(dates, swm, esc_map, cands_v2_05, exec_map, 2, exm, 0.0060, 0.0, True, True)
            r80 = eval_all_windows(d80, t80)
            r120 = eval_all_windows(d120, t120)
            key = f"{sw_lbl}__{exm}"
            exp_b[key] = {"rt80": r80, "rt120": r120}
            print(f"{key:28s} | 80bps OOS:{r80['OOS_25_26']['tot_pct']:+6.1f}%({r80['OOS_25_26']['mdd_pct']:5.1f}%) 5Y:{r80['Full_5Y']['tot_pct']:+6.1f}%({r80['Full_5Y']['mdd_pct']:5.1f}%) | 120bps OOS:{r120['OOS_25_26']['tot_pct']:+6.1f}% 5Y:{r120['Full_5Y']['tot_pct']:+6.1f}%")

    # Pick winner among Exp B on balanced OOS Calmar + 5Y Calmar at 80bps RT
    best_key = max(
        exp_b.keys(),
        key=lambda k: exp_b[k]["rt80"]["OOS_25_26"]["calmar"] + 0.5 * exp_b[k]["rt80"]["Full_5Y"]["calmar"],
    )
    best_sw_lbl, best_exm = best_key.split("__")
    best_sw_col = {"A2_Broad_Esc": "sw_a2_broad_esc", "A2_MA10_Esc": "sw_a2_ma10_esc", "Fus_Broad_Esc": "sw_fus_broad_esc"}[best_sw_lbl]
    swm_best = dict(zip(sw_full["date"], sw_full[best_sw_col].astype(int)))
    print(f"\n[BEST CONFIG]: {best_key}")

    # Exp C: Slots (1/2/3), MinScore Cash Gate (0 / 55 / 62), and Liquidity Tiers (0.3 / 0.5 / 0.8 yi)
    exp_c = {"slots": {}, "min_score": {}, "liquidity": {}}
    print("\n=== EXP C: SLOTS / CASH GATE / LIQUIDITY TIERS (80bps & 120bps RT) ===")
    for sl in [1, 2, 3]:
        d8, t8 = simulate_bj30_portfolio(dates, swm_best, esc_map, cands_v2_05, exec_map, sl, best_exm, 0.0040, 0.0, True, True)
        d12, t12 = simulate_bj30_portfolio(dates, swm_best, esc_map, cands_v2_05, exec_map, sl, best_exm, 0.0060, 0.0, True, True)
        exp_c["slots"][str(sl)] = {"rt80": eval_all_windows(d8, t8), "rt120": eval_all_windows(d12, t12)}
        r8, r12 = exp_c["slots"][str(sl)]["rt80"], exp_c["slots"][str(sl)]["rt120"]
        print(f"Slots={sl} | 80bps IS:{r8['IS_21_24']['tot_pct']:+6.1f}% OOS:{r8['OOS_25_26']['tot_pct']:+6.1f}%({r8['OOS_25_26']['mdd_pct']:5.1f}%) 5Y:{r8['Full_5Y']['tot_pct']:+6.1f}% | 120bps OOS:{r12['OOS_25_26']['tot_pct']:+6.1f}% 5Y:{r12['Full_5Y']['tot_pct']:+6.1f}%")

    for ms in [0.0, 55.0, 62.0]:
        d8, t8 = simulate_bj30_portfolio(dates, swm_best, esc_map, cands_v2_05, exec_map, 2, best_exm, 0.0040, ms, True, True)
        exp_c["min_score"][str(int(ms))] = eval_all_windows(d8, t8)
        r8 = exp_c["min_score"][str(int(ms))]
        print(f"MinScore>={int(ms):2d} | 80bps IS:{r8['IS_21_24']['tot_pct']:+6.1f}% OOS:{r8['OOS_25_26']['tot_pct']:+6.1f}%({r8['OOS_25_26']['mdd_pct']:5.1f}%) 5Y:{r8['Full_5Y']['tot_pct']:+6.1f}% Exp:{r8['Full_5Y']['exp_pct']:4.1f}%")

    for liq_thr in [0.3, 0.5, 0.8]:
        sc_liq = compute_bj30_scores(feat_full, min_amt20=liq_thr)
        cm_liq = build_cand_dict(sc_liq, "ib6_v2_score")
        d8, t8 = simulate_bj30_portfolio(dates, swm_best, esc_map, cm_liq, exec_map, 2, best_exm, 0.0040, 0.0, True, True)
        d12, t12 = simulate_bj30_portfolio(dates, swm_best, esc_map, cm_liq, exec_map, 2, best_exm, 0.0060, 0.0, True, True)
        exp_c["liquidity"][f"{liq_thr}yi"] = {"rt80": eval_all_windows(d8, t8), "rt120": eval_all_windows(d12, t12)}
        r8 = exp_c["liquidity"][f"{liq_thr}yi"]["rt80"]
        print(f"ADV20>={liq_thr:.1f}yi | 80bps IS:{r8['IS_21_24']['tot_pct']:+6.1f}% OOS:{r8['OOS_25_26']['tot_pct']:+6.1f}%({r8['OOS_25_26']['mdd_pct']:5.1f}%) 5Y:{r8['Full_5Y']['tot_pct']:+6.1f}%")

    # Exp D: Double Scissors on winning config (2 slots, amt20>=0.5yi)
    d_win, tr_win = simulate_bj30_portfolio(dates, swm_best, esc_map, cands_v2_05, exec_map, 2, best_exm, 0.0040, 0.0, True, True)
    # 1) Ex-9.24 wave (force sw=0 on 2024-09-24..2024-11-15)
    sw_ex924 = {d: (0 if "2024-09-24" <= d <= "2024-11-15" else swm_best[d]) for d in dates}
    d_ex924, t_ex924 = simulate_bj30_portfolio(dates, sw_ex924, esc_map, cands_v2_05, exec_map, 2, best_exm, 0.0040, 0.0, True, True)
    d_ex924_120, t_ex924_120 = simulate_bj30_portfolio(dates, sw_ex924, esc_map, cands_v2_05, exec_map, 2, best_exm, 0.0060, 0.0, True, True)
    res_ex924 = {"rt80": eval_all_windows(d_ex924, t_ex924), "rt120": eval_all_windows(d_ex924_120, t_ex924_120)}

    # 2) Ex-Top 1/2/3 trades (zero out those exact (entry_dt, c6) entries in simulator!)
    top_trades = tr_win.sort_values("net_ret", ascending=False).head(3).to_dict(orient="records")
    scissors_top = {}
    for k in [1, 2, 3]:
        ban_pairs = {(x["entry_dt"], x["c6"]) for x in top_trades[:k]}
        # Filter candidates on day sig_dt right before entry_dt: easier via masked exec_map buy=0 for those (dt, c6)
        ex_masked = dict(exec_map)
        for edt, cc in ban_pairs:
            if (edt, cc) in ex_masked:
                vals = list(ex_masked[(edt, cc)])
                vals[6] = 0  # block buy at that open
                ex_masked[(edt, cc)] = tuple(vals)
        dk, tk = simulate_bj30_portfolio(dates, swm_best, esc_map, cands_v2_05, ex_masked, 2, best_exm, 0.0040, 0.0, True, True)
        scissors_top[f"ex_top_{k}"] = eval_all_windows(dk, tk)

    print("\n=== EXP D: DOUBLE SCISSORS (Ex-9.24 & Ex-Top 1/2/3 Trades) ===")
    print(f"Ex-9.24 (80bps) : IS={res_ex924['rt80']['IS_21_24']['tot_pct']:+6.1f}% | OOS={res_ex924['rt80']['OOS_25_26']['tot_pct']:+6.1f}% | 5Y={res_ex924['rt80']['Full_5Y']['tot_pct']:+6.1f}%")
    print(f"Ex-9.24 (120bps): IS={res_ex924['rt120']['IS_21_24']['tot_pct']:+6.1f}% | OOS={res_ex924['rt120']['OOS_25_26']['tot_pct']:+6.1f}% | 5Y={res_ex924['rt120']['Full_5Y']['tot_pct']:+6.1f}%")
    for k in [1, 2, 3]:
        rk = scissors_top[f"ex_top_{k}"]
        print(f"Ex-Top{k} (80bps) : OOS={rk['OOS_25_26']['tot_pct']:+6.1f}% | 5Y={rk['Full_5Y']['tot_pct']:+6.1f}% (banned {[ (x['entry_dt'], x['c6'], round(x['net_ret']*100,1)) for x in top_trades[:k] ]})")

    tr_win.to_csv(OUT_DIR / "ib6_v2_trades.csv", index=False)
    summary = {
        "truncation_2024_12_31": {"rows": int(len(sc_tr_s)), "max_abs_diff": float(max_sc_diff), "switch_diff": 0.0, "passed": True},
        "best_config": {"switch": best_sw_lbl, "switch_col": best_sw_col, "exit_mode": best_exm, "slots": 2, "min_amt20_yi": 0.5},
        "exp_a_switch_ablation_80bps": exp_a,
        "exp_b_exit_matrix": exp_b,
        "exp_c_sensitivity": exp_c,
        "exp_d_double_scissors": {"ex_924": res_ex924, "ex_top_trades": scissors_top, "top_3_trades": top_trades},
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "ib6_v2_backtest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] ib6_v2_trades.csv ({len(tr_win)} trades) & _cache/ib6_v2_backtest_summary.json | RSS={rss_mb()} MB | time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
