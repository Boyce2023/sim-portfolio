#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
audit_part1_code_and_trades.py
Red-team empirical forensic audit (Part 1):
1) Code/mmap zero-lookahead, QFQ ex-div limit-price check, ST 5% check, slippage & unused-engine check, static -U check.
2) Top-5 Win & Top-5 Loss trades (Stage2 + Stage3, 1-slot & 3-slot) reconciled row-by-row vs raw a_daily/delisted/bj parquet.
3) Stage3 stress tests missing from P3: 120bps RT cost, double-scissors (ex-top1/2/3), ±20% perturbation plateau on fl=71 & E7.
4) Guard_15_20 (2015-2020) yearly + 3-layer decomposition (fl=71 & missingness vs Valve_H vs E7) + astock2 v2_fusion_p1_a2 / v2_m2_binary_full valve swaps.

Zero yfinance / Zero akshare. Peak RSS < 1.8 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, sqlite3, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
INST = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127"
W3_DIR = f"{INST}/astock_track/wave3_interactions_and_scorecards"
P2_DIR = f"{INST}/v2_upgrade/p2_exit_and_entry_floor"
P3_DIR = f"{INST}/v2_upgrade/p3_scorecards_v2"
A2_V2_DIR = f"{INST}/v2_upgrade/astock2_v2_track"
OUT_AUDIT = f"{A2_V2_DIR}/v2_redteam_audit"
os.makedirs(OUT_AUDIT, exist_ok=True)

for p in (P3_DIR, P2_DIR, W3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _common_v2 import W2B_MMAP, W3_CACHE, C1_FAC_DIR, V2_ALT_DIR, V2_SCORE_DIR, CACHE_DIR as P3_CACHE, get_grid_meta
from step2_build_and_backtest_scorecards import ensure_all_daily_scores, build_router_candidates, build_regimes
from exit_engine_v2 import MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras, load_p1_valves, get_strategy_champion_cfg, E7_CHAMPION_DEFAULTS
from step3_run_v2_backtest_and_audit import _load_top30, _load_is_u_col


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def calc_period_metrics(sim_res: dict, mkt: MarketArraysV2, start: str, end: str, n_slots: int) -> dict:
    dates = mkt.dates
    mask = (dates >= start) & (dates <= end)
    idx = np.flatnonzero(mask)
    if len(idx) < 5:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0:i1 + 1] / max(base_nav, 1e-12)
    tot = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0) if yrs > 0 else np.nan
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1:i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    mdd = float(np.min(np.concatenate(([1.0], sub_nav)) / pk - 1.0))
    exp = float((sim_res["active_days"][i0:i1 + 1] > 0).mean() * 100.0)
    tr = sim_res["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if not tr.empty else pd.DataFrame()
    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        win_p = float((r_arr > 0).mean() * 100.0)
        pay = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        rs = np.sort(r_arr)
        ex1 = float(np.prod(1.0 + rs[:-1] / float(n_slots)) - 1.0) if len(rs) > 1 else 0.0
        ex2 = float(np.prod(1.0 + rs[:-2] / float(n_slots)) - 1.0) if len(rs) > 2 else ex1
        ex3 = float(np.prod(1.0 + rs[:-3] / float(n_slots)) - 1.0) if len(rs) > 3 else ex2
    else:
        win_p, pay, ex1, ex2, ex3 = 0.0, np.nan, 0.0, 0.0, 0.0
    c300 = mkt.bm["csi300_close"]
    b_base = c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]
    b_tot = float(c300[i1] / max(b_base, 1e-9) - 1.0)
    return {
        "tot_ret_pct": round(tot * 100.0, 2),
        "ex_csi300_pct": round((tot - b_tot) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "exposure_pct": round(exp, 1),
        "n_trades": int(len(tr_e)),
        "win_pct": round(win_p, 1),
        "payoff": round(pay, 2) if np.isfinite(pay) else None,
        "ex_top1_pct": round(ex1 * 100.0, 2),
        "ex_top2_pct": round(ex2 * 100.0, 2),
        "ex_top3_pct": round(ex3 * 100.0, 2),
    }


def check_code_and_pit_invariants(meta: dict, mkt: MarketArraysV2, router_1sl_trades: pd.DataFrame) -> dict:
    """Audit QFQ/ex-div limit math, ST 5%, static -U leak, and unused backtest_engine_v2.py."""
    i0 = meta["i0_2b"]
    dates = meta["dates_ev"]
    tickers = meta["tickers_2b"]
    codes = meta["codes_2b"]
    T_e, N = meta["T_e"], meta["N"]

    # 1) Check ex-dividend prev_ref = prev_ac * qf vs actual raw previous close / ex-div ratio on sample dividend events
    qf = np.load(f"{W2B_MMAP}/raw/qfq_factor.npy", mmap_mode="r")[i0:]
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]
    op = np.load(f"{W2B_MMAP}/raw/open_raw.npy", mmap_mode="r")[i0:]
    cl_raw = np.load(f"{W2B_MMAP}/raw/close_raw.npy", mmap_mode="r")[i0:]
    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[i0:]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")

    # Check if ac == cl_raw / qf (or * qf) across random active cells
    rng = np.random.default_rng(42)
    mask_active = (ht & (cl_raw > 0) & (qf > 0))
    idx_pairs = np.argwhere(mask_active)
    pick = idx_pairs[rng.choice(len(idx_pairs), size=min(5000, len(idx_pairs)), replace=False)]
    ac_vals = ac[pick[:, 0], pick[:, 1]]
    cl_vals = cl_raw[pick[:, 0], pick[:, 1]]
    qf_vals = qf[pick[:, 0], pick[:, 1]]
    max_qfq_rel_err = float(np.max(np.abs(ac_vals - (cl_vals / qf_vals)) / np.maximum(ac_vals, 1e-6)))

    # Check ex-div transition day t: prev_ac = ac_ff[t-1], prev_ref = prev_ac * qf[t].
    # Note: on t, if dividend paid at t, qf[t] < qf[t-1]. Then prev_ref = (cl_raw[t-1]/qf[t-1]) * qf[t] = ex_div_ref!
    # Check if buyable_open/sellable_open match raw limits on mainboard ST stocks (5%) vs normal 10%
    st_cells = np.argwhere((bt[None, :] == 0) & is_st & ht & (op > 0))
    st_5pct_ok = 0
    st_false_sellable = 0
    for r, c in st_cells[:2000]:
        if r == 0:
            continue
        prev_ref = float(mkt.adj_c_ff[r - 1, c]) * float(qf[r, c])
        dt_5 = round(prev_ref * 0.95, 2)
        if op[r, c] <= dt_5 + 0.01 and not mkt.sellable_open[r, c]:
            st_5pct_ok += 1
        elif op[r, c] <= dt_5 + 0.01 and mkt.sellable_open[r, c]:
            st_false_sellable += 1

    # Check if any limit-up open in Stage3 1-slot trades slipped through!
    lu_buy_leaks = 0
    ld_sell_leaks = 0
    zero_vol_leaks = 0
    for _, tr in router_1sl_trades.iterrows():
        j = int(tr["j"])
        te, tx = int(tr["entry_t"]), int(tr["exit_t"])
        if not ht[te, j]:
            zero_vol_leaks += 1
        if not mkt.buyable_T1[te - 1, j]:
            lu_buy_leaks += 1
        if tr["reason"] not in ("EOD_OPEN", "DELIST_END") and not mkt.sellable_open[tx, j]:
            ld_sell_leaks += 1

    # 2) Audit static -U leak! Check which historical stocks ever carried "-U" in CNINFO/3-stmt names OR became profitable after being unprofitable
    is_u_static = _load_is_u_col(codes)
    unprof_mat = np.load(f"{P3_CACHE}/is_unprofitable_pit.npy", mmap_mode="r")
    # Check a_three_statements_pit name column for historical '-U' names that are NOT in is_u_static
    df_n = pd.read_parquet(f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet", columns=["code", "name", "NOTICE_DATE"])
    df_n["c6"] = df_n["code"].astype(str).str.zfill(6)
    u_hist_3s = set(df_n[df_n["name"].astype(str).str.contains("-U")]["c6"].unique())
    conn = sqlite3.connect(f"file:{DATA_DIR}/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    u_cn_rows = conn.execute("SELECT DISTINCT sec_code, sec_name FROM notices WHERE sec_name LIKE '%-U%'").fetchall()
    conn.close()
    u_hist_cn = {str(r[0]).zfill(6): str(r[1]) for r in u_cn_rows}
    u_static_codes = set(codes[is_u_static])
    former_u_codes = (u_hist_3s | set(u_hist_cn.keys())) - u_static_codes

    # Check if any former -U stocks (like 688256 寒武纪, 688981 中芯国际, etc.) were traded in Stage3 1-slot or had >0 score!
    r_mat = np.load(f"{V2_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")
    c2j = {str(c): j for j, c in enumerate(codes)}
    former_u_leaks = []
    for fc in sorted(former_u_codes):
        j = c2j.get(fc, -1)
        if j < 0:
            continue
        # Check trades in router_1sl_trades
        tr_f = router_1sl_trades[router_1sl_trades["j"] == j]
        unprof_days_pos_score = int(((r_mat[:, j] >= 71.0) & (unprof_mat[:, j] == 1)).sum())
        if len(tr_f) > 0 or unprof_days_pos_score > 0:
            tr_unprof = int(sum(unprof_mat[int(r["entry_t"]) - 1, j] == 1 for _, r in tr_f.iterrows()))
            former_u_leaks.append({
                "code": fc,
                "hist_name": u_hist_cn.get(fc, "3stmt_U"),
                "n_trades_router1sl": int(len(tr_f)),
                "n_trades_while_unprof": tr_unprof,
                "days_score_ge71_while_unprof": unprof_days_pos_score,
                "trade_rets_pct": [round(float(x) * 100, 2) for x in tr_f["ret"].tolist()],
            })
    del df_n
    gc.collect()

    # Check whether Stage3 trades include ANY loss-making companies (is_unprof==1 at entry_t-1)
    tr_unprof_all = []
    for _, tr in router_1sl_trades.iterrows():
        j, te = int(tr["j"]), int(tr["entry_t"])
        if int(unprof_mat[te - 1, j]) == 1:
            tr_unprof_all.append({
                "code": str(codes[j]),
                "entry_date": str(dates[te]),
                "ret_pct": round(float(tr["ret"]) * 100.0, 2),
                "is_u_static": bool(is_u_static[j]),
                "in_former_u": str(codes[j]) in former_u_codes,
            })

    # 3) Check unused backtest_engine_v2.py differences (cost/logic audit)
    with open(f"{P3_DIR}/backtest_engine_v2.py", encoding="utf-8") as f:
        be2_src = f.read()
    has_e7_in_be2 = "E7_Hybrid_Champion" in be2_src
    has_valve_cash_in_be2 = "valve_cash_exit" in be2_src

    return {
        "max_qfq_rel_err_vs_adj_close": max_qfq_rel_err,
        "st_5pct_limit_down_blocked": st_5pct_ok,
        "st_5pct_false_sellable": st_false_sellable,
        "router1sl_lu_buy_leaks": lu_buy_leaks,
        "router1sl_ld_sell_leaks": ld_sell_leaks,
        "router1sl_zero_vol_leaks": zero_vol_leaks,
        "unused_backtest_engine_v2_has_E7": has_e7_in_be2,
        "unused_backtest_engine_v2_has_valve_cash_exit": has_valve_cash_in_be2,
        "u_static_count": int(len(u_static_codes)),
        "former_u_dropped_before_20261127": sorted(list(former_u_codes)),
        "former_u_leaks_detail": former_u_leaks,
        "router1sl_trades_with_unprof_pit": tr_unprof_all,
    }


def reconcile_trades_against_raw(trades_dict: dict[str, pd.DataFrame], meta: dict) -> tuple[pd.DataFrame, dict]:
    """
    Export Top-5 Win & Top-5 Loss per portfolio (`Stage2_1sl`, `Stage2_3sl`, `Stage3_1sl`, `Stage3_3sl`)
    and strictly reconcile entry/exit open/close/qfq_factor/tradability against raw parquet DBs.
    """
    dates = meta["dates_ev"]
    tickers = meta["tickers_2b"]
    codes = meta["codes_2b"]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[meta["i0_2b"]:]

    sel_rows = []
    need_tickers = set()
    for tag, tdf in trades_dict.items():
        if tdf.empty:
            continue
        tdf = tdf.copy()
        tdf["tag"] = tag
        t5w = tdf.sort_values("ret", ascending=False).head(5).copy()
        t5w["bucket"] = "TOP5_WIN"
        t5l = tdf.sort_values("ret", ascending=True).head(5).copy()
        t5l["bucket"] = "TOP5_LOSS"
        comb = pd.concat([t5w, t5l], ignore_index=True)
        for _, r in comb.iterrows():
            j = int(r["j"])
            need_tickers.add(str(tickers[j]))
            sel_rows.append((tag, r["bucket"], r))

    # Load ONLY needed tickers from a_daily / a_delisted_daily / bj_daily
    need_list = sorted(need_tickers)
    raw_frames = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = f"{DATA_DIR}/cn_hk_price_db/{fn}"
        if os.path.exists(fp):
            dpart = pd.read_parquet(
                fp,
                columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"],
                filters=[("ticker", "in", need_list)],
            )
            if not dpart.empty:
                dpart["src_db"] = fn
                raw_frames.append(dpart)
    raw_df = pd.concat(raw_frames, ignore_index=True)
    raw_df["d"] = pd.to_datetime(raw_df["date"]).dt.strftime("%Y-%m-%d")
    raw_df = raw_df.sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first")
    # Also map previous trading row per ticker in raw_df
    raw_df["prev_raw_close"] = raw_df.groupby("ticker")["close"].shift(1)
    raw_df["prev_raw_qfq"] = raw_df.groupby("ticker")["qfq_factor"].shift(1)
    raw_idx = raw_df.set_index(["ticker", "d"])

    nm_map = json.load(open(f"{W3_CACHE}/stock_names_map.json", encoding="utf-8"))
    out_recs = []
    max_diff_pct = 0.0
    n_trad_fail = 0
    for tag, bucket, r in sel_rows:
        j = int(r["j"])
        tk = str(tickers[j])
        c6 = str(codes[j])
        te, tx = int(r["entry_t"]), int(r["exit_t"])
        de, dx = str(dates[te]), str(dates[tx])
        is_bj = (int(bt[j]) == 2)
        bc, sc = (0.0060, 0.0065) if is_bj else (0.00125, 0.00175)

        def _lim(t_idx):
            if int(bt[j]) == 2:
                return 0.30
            if int(bt[j]) == 0 and bool(is_st[t_idx, j]):
                return 0.05
            if tk.startswith(("688", "689")) or (tk.startswith(("300", "301")) and str(dates[t_idx]) >= "2020-08-24"):
                return 0.20
            return 0.10

        re_row = raw_idx.loc[(tk, de)] if (tk, de) in raw_idx.index else None
        rx_row = raw_idx.loc[(tk, dx)] if (tk, dx) in raw_idx.index else None

        if re_row is not None and rx_row is not None:
            e_open, e_qfq = float(re_row["open"]), float(re_row["qfq_factor"])
            e_vol = float(re_row["volume"])
            e_prev_c = float(re_row["prev_raw_close"]) if pd.notna(re_row["prev_raw_close"]) else np.nan
            e_prev_q = float(re_row["prev_raw_qfq"]) if pd.notna(re_row["prev_raw_qfq"]) else e_qfq
            e_ref = (e_prev_c / e_prev_q) * e_qfq if np.isfinite(e_prev_c) and e_prev_q > 0 else np.nan
            e_zt = round(e_ref * (1.0 + _lim(te)), 2) if np.isfinite(e_ref) else np.nan
            e_trad_ok = bool((e_vol > 0) and (e_open > 0) and (not np.isfinite(e_zt) or e_open < e_zt - 0.01))

            use_close_exit = str(r["reason"]) in ("EOD_OPEN", "DELIST_END")
            x_px_raw = float(rx_row["close"]) if use_close_exit else float(rx_row["open"])
            x_qfq = float(rx_row["qfq_factor"])
            x_vol = float(rx_row["volume"])
            x_prev_c = float(rx_row["prev_raw_close"]) if pd.notna(rx_row["prev_raw_close"]) else np.nan
            x_prev_q = float(rx_row["prev_raw_qfq"]) if pd.notna(rx_row["prev_raw_qfq"]) else x_qfq
            x_ref = (x_prev_c / x_prev_q) * x_qfq if np.isfinite(x_prev_c) and x_prev_q > 0 else np.nan
            x_dt = round(x_ref * (1.0 - _lim(tx)), 2) if np.isfinite(x_ref) else np.nan
            x_trad_ok = True if use_close_exit else bool((x_vol > 0) and (x_px_raw > 0) and (not np.isfinite(x_dt) or x_px_raw > x_dt + 0.01))

            e_adj = (e_open / e_qfq) * (1.0 + bc)
            x_adj = (x_px_raw / x_qfq) * (1.0 - sc)
            hand_ret = x_adj / e_adj - 1.0
            diff_pct = abs(float(r["ret"]) - hand_ret) * 100.0
            max_diff_pct = max(max_diff_pct, diff_pct)
            if not (e_trad_ok and x_trad_ok):
                n_trad_fail += 1
        else:
            e_open = e_qfq = e_vol = e_zt = x_px_raw = x_qfq = x_vol = x_dt = hand_ret = diff_pct = np.nan
            e_trad_ok = x_trad_ok = False
            n_trad_fail += 1

        out_recs.append({
            "portfolio": tag,
            "bucket": bucket,
            "code": c6,
            "name": nm_map.get(c6, tk),
            "entry_date": de,
            "exit_date": dx,
            "hold_days": int(r["hold_days"]),
            "reason": str(r["reason"]),
            "entry_score": round(float(r.get("entry_score", np.nan)), 2),
            "engine_ret_pct": round(float(r["ret"]) * 100.0, 4),
            "raw_hand_ret_pct": round(float(hand_ret) * 100.0, 4) if np.isfinite(hand_ret) else np.nan,
            "abs_diff_pct": round(float(diff_pct), 5) if np.isfinite(diff_pct) else np.nan,
            "entry_raw_open": e_open,
            "entry_zt_px": e_zt,
            "entry_qfq": e_qfq,
            "entry_vol": e_vol,
            "entry_tradable_ok": e_trad_ok,
            "exit_raw_px": x_px_raw,
            "exit_dt_px": x_dt,
            "exit_qfq": x_qfq,
            "exit_vol": x_vol,
            "exit_tradable_ok": x_trad_ok,
        })

    df_rec = pd.DataFrame(out_recs)
    df_rec.to_csv(f"{OUT_AUDIT}/top5_trades_raw_reconciliation.csv", index=False, encoding="utf-8-sig")
    summary = {
        "total_checked": int(len(df_rec)),
        "max_abs_diff_pct": round(float(max_diff_pct), 5),
        "all_under_0_1pct": bool(max_diff_pct < 0.1),
        "tradability_failures": int(n_trad_fail),
    }
    return df_rec, summary


def main():
    t0 = time.time()
    meta = get_grid_meta()
    dates = meta["dates_ev"]
    T_e, N = meta["T_e"], meta["N"]

    top_v1, mat_v1 = ensure_all_daily_scores(meta)
    r_cands_v1, r_mat_v1 = build_router_candidates(top_v1, mat_v1, meta)
    act_v1 = build_regimes(meta)
    mkt = MarketArraysV2(meta)
    p1 = load_p1_valves(meta, act_v1)

    top_r_v2 = _load_top30(f"{V2_SCORE_DIR}/Regime_Router_top30.npz", T_e)
    mat_r_v2 = np.load(f"{V2_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")
    mat_r_v1 = np.load(r_mat_v1, mmap_mode="r")

    # 1) Reproduce Stage2 & Stage3 1sl/3sl trades for K-line reconciliation
    cfg_r1 = get_strategy_champion_cfg("Regime_Router", 1, "V2_Valve_H")
    cfg_r3 = get_strategy_champion_cfg("Regime_Router", 3, "V2_Valve_H")

    s2_1 = simulate_portfolio_v2(mkt, r_cands_v1, mat_r_v1, p1["gates_h"]["Regime_Router"], n_slots=1,
        exit_mode=cfg_r1["exit_mode"], gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0,
        buy_cost=0.00125, sell_cost=0.00175, exit_params=cfg_r1["exit_params"], valve_cash_exit=True,
        valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
    s2_3 = simulate_portfolio_v2(mkt, r_cands_v1, mat_r_v1, p1["gates_h"]["Regime_Router"], n_slots=3,
        exit_mode=cfg_r3["exit_mode"], gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0,
        buy_cost=0.00125, sell_cost=0.00175, exit_params=cfg_r3["exit_params"], valve_cash_exit=True,
        valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
    s3_1 = simulate_portfolio_v2(mkt, top_r_v2, mat_r_v2, p1["gates_h"]["Regime_Router"], n_slots=1,
        exit_mode=cfg_r1["exit_mode"], gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
        buy_cost=0.00125, sell_cost=0.00175, exit_params=cfg_r1["exit_params"], valve_cash_exit=True,
        valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
    s3_3 = simulate_portfolio_v2(mkt, top_r_v2, mat_r_v2, p1["gates_h"]["Regime_Router"], n_slots=3,
        exit_mode=cfg_r3["exit_mode"], gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
        buy_cost=0.00125, sell_cost=0.00175, exit_params=cfg_r3["exit_params"], valve_cash_exit=True,
        valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])

    # Also build Stage0 & Stage1 for attribution
    s0_1 = simulate_portfolio_v2(mkt, r_cands_v1, mat_r_v1, act_v1["Regime_Router"], n_slots=1,
        exit_mode="Hyst_Swap_15", gap_lo=-0.03, gap_hi=0.06, min_score_entry=10.0,
        buy_cost=0.00125, sell_cost=0.00175, valve_cash_exit=False)
    s1_1 = simulate_portfolio_v2(mkt, r_cands_v1, mat_r_v1, p1["gates_h"]["Regime_Router"], n_slots=1,
        exit_mode="Hyst_Swap_15", gap_lo=-0.03, gap_hi=0.06, min_score_entry=10.0,
        buy_cost=0.00125, sell_cost=0.00175, valve_cash_exit=True, valve_off_confirm_days=1,
        board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])

    # Code & PIT invariants
    code_audit = check_code_and_pit_invariants(meta, mkt, s3_1["trades"])

    # Filter 5Y_21_26 trades vs ALL trades for Top5 reconciliation
    i21 = int(np.searchsorted(dates, "2021-01-04"))
    trades_5y = {
        "Stage2_5Y_1sl": s2_1["trades"][s2_1["trades"]["entry_t"] >= i21],
        "Stage2_5Y_3sl": s2_3["trades"][s2_3["trades"]["entry_t"] >= i21],
        "Stage3_5Y_1sl": s3_1["trades"][s3_1["trades"]["entry_t"] >= i21],
        "Stage3_5Y_3sl": s3_3["trades"][s3_3["trades"]["entry_t"] >= i21],
        "Stage3_Guard1520_1sl": s3_1["trades"][s3_1["trades"]["entry_t"] < i21],
    }
    df_rec, rec_summary = reconcile_trades_against_raw(trades_5y, meta)

    # 2) Stress 120bps RT + Double Scissors (ex-top1/2/3) on Stage3 V2.0
    s3_1_120 = simulate_portfolio_v2(mkt, top_r_v2, mat_r_v2, p1["gates_h"]["Regime_Router"], n_slots=1,
        exit_mode=cfg_r1["exit_mode"], gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
        buy_cost=0.00575, sell_cost=0.00625, exit_params=cfg_r1["exit_params"], valve_cash_exit=True,
        valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
    s3_3_120 = simulate_portfolio_v2(mkt, top_r_v2, mat_r_v2, p1["gates_h"]["Regime_Router"], n_slots=3,
        exit_mode=cfg_r3["exit_mode"], gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
        buy_cost=0.00575, sell_cost=0.00625, exit_params=cfg_r3["exit_params"], valve_cash_exit=True,
        valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])

    stress_120_and_scissors = {}
    for nm, sim_o, sl in [("Stage3_1sl_30bps", s3_1, 1), ("Stage3_1sl_120bps", s3_1_120, 1), ("Stage3_3sl_30bps", s3_3, 3), ("Stage3_3sl_120bps", s3_3_120, 3)]:
        stress_120_and_scissors[nm] = {
            e: calc_period_metrics(sim_o, mkt, es, ee, sl)
            for e, es, ee in [("5Y_21_26","2021-01-04","2026-11-26"), ("IS_21_24","2021-01-04","2024-12-31"), ("OOS_25_26","2025-01-02","2026-11-26"), ("Guard_15_20","2015-01-05","2020-12-31")]
        }

    # 3) +/-20% Parameter Perturbation directly on Stage3 V2.0 (Regime_Router 1sl & 3sl)
    perturb_specs = [
        ("base_fl71", 71.0, 0.04, {}),
        ("fl_57_minus20pct", 57.0, 0.04, {}),
        ("fl_65", 65.0, 0.04, {}),
        ("fl_68", 68.0, 0.04, {}),
        ("fl_70", 70.0, 0.04, {}),
        ("fl_72", 72.0, 0.04, {}),
        ("fl_74", 74.0, 0.04, {}),
        ("fl_77", 77.0, 0.04, {}),
        ("fc_pct_5.6", 71.0, 0.04, {"e1_fast_cut_pct": 0.056}),
        ("fc_pct_8.4", 71.0, 0.04, {"e1_fast_cut_pct": 0.084}),
        ("fc_days_5", 71.0, 0.04, {"e1_fast_cut_days": 5}),
        ("fc_days_9", 71.0, 0.04, {"e1_fast_cut_days": 9}),
        ("trail_12", 71.0, 0.04, {"e1_wide_trail_pct": 0.12}),
        ("trail_18", 71.0, 0.04, {"e1_wide_trail_pct": 0.18}),
        ("be_trig_9.6", 71.0, 0.04, {"e1_be_trig_pct": 0.096}),
        ("be_trig_14.4", 71.0, 0.04, {"e1_be_trig_pct": 0.144}),
        ("gap_hi_3.2", 71.0, 0.032, {}),
        ("gap_hi_4.8", 71.0, 0.048, {}),
        ("swap_gap_12", 71.0, 0.04, {"e5_score_gap": 12.0}),
        ("swap_gap_18", 71.0, 0.04, {"e5_score_gap": 18.0}),
    ]
    perturb_rows = []
    for tag, fl, ghi, ep_ovr in perturb_specs:
        ep = dict(E7_CHAMPION_DEFAULTS)
        ep.update(ep_ovr)
        for sl in (1, 3):
            sim_p = simulate_portfolio_v2(mkt, top_r_v2, mat_r_v2, p1["gates_h"]["Regime_Router"], n_slots=sl,
                exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=ghi, min_score_entry=fl,
                buy_cost=0.00125, sell_cost=0.00175, exit_params=ep, valve_cash_exit=True,
                valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
            for el, es, ee in [("5Y_21_26","2021-01-04","2026-11-26"), ("IS_21_24","2021-01-04","2024-12-31"), ("OOS_25_26","2025-01-02","2026-11-26"), ("Guard_15_20","2015-01-05","2020-12-31")]:
                m = calc_period_metrics(sim_p, mkt, es, ee, sl)
                perturb_rows.append({"tag": tag, "slots": sl, "era": el, **m})

    # 4) Yearly breakdown 2015..2026 & 3-Layer Guard_15_20 Decomposition
    yearly_rows = []
    for yr in range(2015, 2027):
        ys, ye = f"{yr}-01-01", f"{yr}-12-31"
        for tag, sim_o, sl in [("Stage0_1sl", s0_1, 1), ("Stage1_1sl", s1_1, 1), ("Stage2_1sl", s2_1, 1), ("Stage3_1sl", s3_1, 1), ("Stage3_3sl", s3_3, 3)]:
            m = calc_period_metrics(sim_o, mkt, ys, ye, sl)
            if m:
                yearly_rows.append({"year": yr, "model": tag, **m})

    # Score distribution & factor coverage by year in 2015..2026 (checking missing 2B/2C effect on fl=71!)
    sc_cov_rows = []
    w2c_xq = np.load(f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy", mmap_mode="r")
    w2c_con = np.load(f"{V2_ALT_DIR}/f5_etf_all_concept_cnt_t1.npy", mmap_mode="r")
    w2b_ep = np.load(f"{W2B_MMAP}/factors/f5_pre_implied_ep.npy", mmap_mode="r")
    w2b_dbl = np.load(f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy", mmap_mode="r")
    w2b_sw3p = np.load(f"{W2B_MMAP}/factors/f6_sw3_prosperity_combo.npy", mmap_mode="r")
    c1_hp = np.load(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy", mmap_mode="r")
    c1_cl = np.load(f"{W2B_MMAP}/factors/f1_cl_qoq.npy", mmap_mode="r")
    for yr in range(2015, 2027):
        ym = (dates >= f"{yr}-01-01") & (dates <= f"{yr}-12-31")
        yi = np.flatnonzero(ym)
        r_pos_v2 = (mat_r_v2[yi] > 0)
        r_pos_v1 = (mat_r_v1[yi] > 0)
        sc_cov_rows.append({
            "year": yr,
            "v2_cands_per_day": round(float(r_pos_v2.sum() / len(yi)), 2),
            "v2_ge71_days_pct": round(float(((mat_r_v2[yi] >= 71.0).any(axis=1)).mean() * 100.0), 1),
            "v1_ge65_days_pct": round(float(((mat_r_v1[yi] >= 65.0).any(axis=1)).mean() * 100.0), 1),
            "v2_max_score_med": round(float(np.median(np.max(mat_r_v2[yi], axis=1))), 2),
            "v1_max_score_med": round(float(np.median(np.max(mat_r_v1[yi], axis=1))), 2),
            "cov_xq60_pct": round(float(np.isfinite(w2c_xq[yi]).mean() * 100.0), 2),
            "cov_concept_pct": round(float(np.isfinite(w2c_con[yi]).mean() * 100.0), 2),
            "cov_w2b_ep_pct": round(float(np.isfinite(w2b_ep[yi]).mean() * 100.0), 2),
            "cov_w2b_dbl_pct": round(float(np.isfinite(w2b_dbl[yi]).mean() * 100.0), 2),
            "cov_w2b_sw3p_pct": round(float(np.isfinite(w2b_sw3p[yi]).mean() * 100.0), 2),
            "cov_c1_hp_pct": round(float(np.isfinite(c1_hp[yi]).mean() * 100.0), 2),
            "cov_c1_cl_pct": round(float(np.isfinite(c1_cl[yi]).mean() * 100.0), 2),
        })

    # Layer B & C: Valve swaps + Exit swaps on P3 V2.0
    a2_vp = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet")
    a2_m = pd.DataFrame({"date": dates}).merge(
        a2_vp[["date", "v2_fusion_p1_a2", "v2_m2_binary_full", "v2_m1_dual_lock", "v2_m3_tiered_guard", "v2_intersect_p1_a2"]],
        on="date", how="left"
    )
    valve_variants = {
        "P1_Valve_H": (p1["gates_h"]["Regime_Router"], True, True),
        "V1_Orig_Valve": (act_v1["Regime_Router"], False, False),
        "A2_v2_fusion_p1_a2_STANDALONE": (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5, True, False),
        "A2_v2_m2_binary_full_STANDALONE": (a2_m["v2_m2_binary_full"].fillna(0).to_numpy() > 0.5, True, False),
        "A2_v2_m1_dual_lock_STANDALONE": (a2_m["v2_m1_dual_lock"].fillna(0).to_numpy() > 0.5, True, False),
        "P1_H_AND_A2_fusion_Stage3B": (p1["gates_h"]["Regime_Router"] & (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5), True, True),
        "P1_H_AND_A2_m2": (p1["gates_h"]["Regime_Router"] & (a2_m["v2_m2_binary_full"].fillna(0).to_numpy() > 0.5), True, True),
        "AlwaysOn_E7_NoValve": (np.ones(T_e, dtype=bool), False, False),
    }

    valve_swap_rows = []
    for vname, (v_gate, v_cash, use_bg) in valve_variants.items():
        for sl in (1, 3):
            sim_v = simulate_portfolio_v2(
                mkt, top_r_v2, mat_r_v2, v_gate, n_slots=sl,
                exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
                buy_cost=0.00125, sell_cost=0.00175, exit_params=dict(E7_CHAMPION_DEFAULTS),
                valve_cash_exit=v_cash, valve_off_confirm_days=1,
                board_gates=p1["board_gates"] if use_bg else None,
                stock_board_id=p1["stock_board_id"] if use_bg else None,
            )
            for el, es, ee in [("12Y_15_26","2015-01-05","2026-11-26"),("Guard_15_20","2015-01-05","2020-12-31"),("5Y_21_26","2021-01-04","2026-11-26"),("IS_21_24","2021-01-04","2024-12-31"),("OOS_25_26","2025-01-02","2026-11-26")]:
                m = calc_period_metrics(sim_v, mkt, es, ee, sl)
                valve_swap_rows.append({"valve": vname, "slots": sl, "era": el, **m})
            # Also store yearly Guard_15_20 for key valves
            if sl == 1 and vname in ("P1_Valve_H", "A2_v2_fusion_p1_a2_STANDALONE", "A2_v2_m2_binary_full_STANDALONE", "V1_Orig_Valve", "AlwaysOn_E7_NoValve"):
                for yr in range(2015, 2021):
                    ym = calc_period_metrics(sim_v, mkt, f"{yr}-01-01", f"{yr}-12-31", 1)
                    yearly_rows.append({"year": yr, "model": f"V_SWAP_{vname}_1sl", **ym})

    # Layer C: Exit comparison on Guard_15_20 vs 5Y_21_26 (with P3 V2.0 + Valve_H)
    exit_cmp_rows = []
    for elbl, em, ep, vce in [
        ("E7_Hybrid_Champion_vce1", "E7_Hybrid_Champion", dict(E7_CHAMPION_DEFAULTS), True),
        ("E2_Ratchet_Tiered_vce1", "E2_Ratchet_Tiered", {}, True),
        ("MA20_1d_vce1", "MA20_1d", {}, True),
        ("MA20_1d_vce0", "MA20_1d", {}, False),
        ("Regime_Defense_vce0", "Regime_Defense", {}, False),
        ("Fixed_20d_vce0", "Fixed_20d", {}, False),
    ]:
        sim_e = simulate_portfolio_v2(
            mkt, top_r_v2, mat_r_v2, p1["gates_h"]["Regime_Router"], n_slots=1,
            exit_mode=em, gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
            buy_cost=0.00125, sell_cost=0.00175, exit_params=ep, valve_cash_exit=vce,
            valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
        )
        for el, es, ee in [("Guard_15_20","2015-01-05","2020-12-31"),("5Y_21_26","2021-01-04","2026-11-26"),("IS_21_24","2021-01-04","2024-12-31"),("OOS_25_26","2025-01-02","2026-11-26")]:
            m = calc_period_metrics(sim_e, mkt, es, ee, 1)
            exit_cmp_rows.append({"exit": elbl, "era": el, **m})

    # Also test Layer A/B/C: V1 scorecards + V2_Valve_H + E7 vs V2_scorecards + V2_Valve_H + E7 at fl=55/65/71
    sc_guard_rows = []
    for sc_lbl, c_use, m_use in [("V1_Scorecards", r_cands_v1, mat_r_v1), ("V2_Scorecards", top_r_v2, mat_r_v2)]:
        for fl in (55.0, 65.0, 71.0):
            sim_g = simulate_portfolio_v2(
                mkt, c_use, m_use, p1["gates_h"]["Regime_Router"], n_slots=1,
                exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=fl,
                buy_cost=0.00125, sell_cost=0.00175, exit_params=dict(E7_CHAMPION_DEFAULTS),
                valve_cash_exit=True, valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
            )
            for el, es, ee in [("Guard_15_20","2015-01-05","2020-12-31"),("5Y_21_26","2021-01-04","2026-11-26"),("OOS_25_26","2025-01-02","2026-11-26")]:
                sc_guard_rows.append({"sc": sc_lbl, "fl": fl, "era": el, **calc_period_metrics(sim_g, mkt, es, ee, 1)})

    # 5) Run IB1..IB5 at 120bps RT stress too
    ib_120_rows = []
    for sid in ("IB1_PolicySurge", "IB2_MainTrend", "IB3_SubBetaRotation", "IB4_USMappingScissor", "IB5_SlowBullQuality"):
        c_s = _load_top30(f"{V2_SCORE_DIR}/{sid}_top30.npz", T_e)
        m_s = np.load(f"{V2_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r")
        for sl in (1, 3):
            cfg_s = get_strategy_champion_cfg(sid, sl, "V2_Valve_H")
            sim_120 = simulate_portfolio_v2(
                mkt, c_s, m_s, p1["gates_h"][sid], n_slots=sl,
                exit_mode=cfg_s["exit_mode"], gap_lo=cfg_s["gap_lo"], gap_hi=cfg_s["gap_hi"],
                min_score_entry=cfg_s["min_score_entry"], buy_cost=0.00575, sell_cost=0.00625,
                exit_params=cfg_s["exit_params"], valve_cash_exit=cfg_s["valve_cash_exit"],
                valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
            )
            for el, es, ee in [("5Y_21_26","2021-01-04","2026-11-26"),("OOS_25_26","2025-01-02","2026-11-26")]:
                ib_120_rows.append({"strategy": sid, "slots": sl, "era": el, **calc_period_metrics(sim_120, mkt, es, ee, sl)})
        del m_s

    res = {
        "rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
        "code_audit": code_audit,
        "top5_trade_reconciliation_summary": rec_summary,
        "stress_120_and_scissors": stress_120_and_scissors,
        "ib1_to_5_stress_120bps": ib_120_rows,
        "perturbation_plateau": perturb_rows,
        "yearly_breakdown": yearly_rows,
        "yearly_score_and_factor_coverage": sc_cov_rows,
        "valve_swaps": valve_swap_rows,
        "exit_swaps_on_v2": exit_cmp_rows,
        "sc_vs_fl_guard_test": sc_guard_rows,
    }
    with open(f"{OUT_AUDIT}/part1_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"[PART1 OK] rss={res['rss_mb']}MB elapsed={res['elapsed_sec']}s")
    print("CODE_AUDIT:", json.dumps({k: v for k, v in code_audit.items() if k != "former_u_leaks_detail"}, ensure_ascii=False))
    print("FORMER_U_LEAKS_NONZERO:", len(code_audit["former_u_leaks_detail"]), code_audit["former_u_leaks_detail"][:8])
    print("TOP5_RECON:", rec_summary)
    print("\n--- 120bps & Scissors (5Y_21_26 & OOS_25_26) ---")
    for k, d in stress_120_and_scissors.items():
        print(f"  {k:18s} | 5Y={d['5Y_21_26']['tot_ret_pct']:+7.1f}% (ex1={d['5Y_21_26']['ex_top1_pct']:+6.1f}%, ex2={d['5Y_21_26']['ex_top2_pct']:+6.1f}%, ex3={d['5Y_21_26']['ex_top3_pct']:+6.1f}%) | OOS={d['OOS_25_26']['tot_ret_pct']:+6.1f}% (ex2={d['OOS_25_26']['ex_top2_pct']:+6.1f}%)")
    print("\n--- Yearly Stage3_1sl vs Stage3_3sl ---")
    ydf = pd.DataFrame(yearly_rows)
    print(ydf[ydf["model"].isin(["Stage2_1sl","Stage3_1sl","Stage3_3sl"])].pivot(index="year", columns="model", values="tot_ret_pct").to_string())
    print("\n--- Valve Swaps (1sl) Guard_15_20 vs 5Y_21_26 vs IS vs OOS ---")
    vdf = pd.DataFrame(valve_swap_rows)
    print(vdf[vdf["slots"] == 1].pivot(index="valve", columns="era", values="tot_ret_pct").to_string())
    print("\n--- Valve Swaps (3sl) ---")
    print(vdf[vdf["slots"] == 3].pivot(index="valve", columns="era", values="tot_ret_pct").to_string())


if __name__ == "__main__":
    main()
