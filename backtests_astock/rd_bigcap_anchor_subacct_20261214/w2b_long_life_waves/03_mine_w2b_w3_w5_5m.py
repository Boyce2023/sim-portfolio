#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_mine_w2b_w3_w5_5m.py — Real verified 48-bar 5m backtest for W2b(14:55), W3(intraday break), W5b."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2B_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves")
if str(W2B_DIR) not in sys.path:
    sys.path.insert(0, str(W2B_DIR))

from _w2b_sim import WINDOWS_W2B, load_cal_hs300_full, load_l60_panel_dict, load_verified_5m_bars, sim_w2b_exit  # noqa: E402
from _w2b_eval import eval_w2b_window  # noqa: E402

POOL_PQ = W2B_DIR / "l60_long_life_pit.parquet"


def audit_5m_selection_bias(p: pd.DataFrame) -> None:
    sub = p[p["a14_pass"].fillna(False) & p["t1_days_since_zt"].between(5, 60) & p["t0_buyable_open"].fillna(False)].copy()
    sub["t0_c2o"] = sub["t0_eod_close"] / sub["t0_open"] - 1.0
    print("\n=== 5m Selection Bias Audit (L60 D5..D60 A14 BuyableOpen) ===")
    for hv in (True, False):
        s = sub[sub["has_5m"] == hv]
        print(f"  has_5m={str(hv):5s}: n={len(s):6d} ({len(s)/len(sub)*100:4.1f}%) | t0_open_ret={s['t0_open_ret'].mean()*100:+.2f}% | t0_c2o={s['t0_c2o'].mean()*100:+.2f}% | t0_eod_ret={s['t0_eod_ret'].mean()*100:+.2f}%")


def scan_5m_strategies(p: pd.DataFrame, bars: dict[tuple[str, str], np.ndarray], panel: dict[str, dict[str, Any]], cal: list[str], c3: dict[str, float]) -> None:
    sub = p[p["has_5m"] & p["a14_pass"].fillna(False)].copy()
    sub["t1_amt_5d_mean_approx"] = sub["t1_amt_20d_mean"].fillna(5.0)
    # Build signals for W2b, W3, W5b
    trig_lists: dict[str, list[dict[str, Any]]] = {
        "W2b_1455_All": [], "W2b_1455_TrendAccel": [], "W2b_1455_PoolB": [],
        "W3_5mBrk_5dHigh": [], "W3_5mBrk_10dHigh": [], "W3_5mBrk_15dHigh": [], "W3_5mBrk_10d_PoolB": [],
        "W5b_5mNRev_BreakT1Hi": [],
    }
    miss_zt = {"W3_5d": 0, "W3_10d": 0, "W3_15d": 0, "W5b": 0}
    raw_trig = {"W3_5d": 0, "W3_10d": 0, "W3_15d": 0, "W5b": 0}

    for r in sub.itertuples(index=False):
        k = (str(r.code6), str(r.date))
        bmat = bars.get(k)
        if bmat is None or bmat.shape[0] != 48:
            continue
        pc = float(r.t0_pre_close)
        zt_px = float(r.t0_zt_px)
        qfq = float(r.qfq_factor) if float(r.qfq_factor) > 0 else 1.0
        is20 = (r.mkt == "20cm")
        ds = int(r.t1_days_since_zt)
        amt_base = max(float(r.t1_amt_20d_mean) if np.isfinite(r.t1_amt_20d_mean) else 5.0, 1.0)
        cum_amt = np.cumsum(bmat[:, 6]) / 1e8

        # W2b (14:55 bar = idx 46, execute bar 47 open)
        if 5 <= ds <= 60 and int(bmat[46, 0]) == 1455:
            c46 = float(bmat[46, 4])
            o47 = float(bmat[47, 1])
            ret46 = c46 / pc - 1.0
            ok_band = (0.06 <= ret46 <= 0.18) if is20 else (0.04 <= ret46 <= 0.095)
            if ok_band and (c46 < zt_px - 1e-4) and (o47 < zt_px - 1e-4) and (o47 > 0) and (cum_amt[46] >= 1.2 * amt_base):
                base_ev = {"buy_date": str(r.date), "code6": str(r.code6), "name": str(r.name), "buy_px": o47, "buy_hhmm": 1455, "score": float(amt_base), "is_intra": False}
                trig_lists["W2b_1455_All"].append(base_ev)
                if np.isfinite(r.t1_ret_5d) and r.t1_ret_5d >= 0 and np.isfinite(r.t1_dist_ma20) and r.t1_dist_ma20 > 0:
                    trig_lists["W2b_1455_TrendAccel"].append(base_ev)
                if bool(r.in_pool_B):
                    trig_lists["W2b_1455_PoolB"].append(base_ev)

        # W3 (intraday breakout 5d/10d/15d high)
        if 5 <= ds <= 60:
            for lbl, h_adj in [("W3_5d", r.high_5d_prev), ("W3_10d", r.high_10d_prev), ("W3_15d", r.high_15d_prev)]:
                if not np.isfinite(h_adj) or h_adj <= 0:
                    continue
                h_raw = float(h_adj) * qfq
                for idx in range(46):
                    c_i = float(bmat[idx, 4])
                    r_i = c_i / pc - 1.0
                    in_b = (0.05 <= r_i <= 0.13) if is20 else (0.035 <= r_i <= 0.075)
                    v_ok = (bmat[idx, 6] / 1e8 >= 1.5 * (amt_base / 48.0)) and (cum_amt[idx] >= 1.2 * amt_base * (idx + 1) / 48.0)
                    if c_i > h_raw and in_b and v_ok:
                        raw_trig[lbl] += 1
                        nx_o = float(bmat[idx + 1, 1])
                        if nx_o >= zt_px - 1e-4 or nx_o <= 0:
                            miss_zt[lbl] += 1
                        else:
                            ev = {"buy_date": str(r.date), "code6": str(r.code6), "name": str(r.name), "buy_px": nx_o, "buy_hhmm": int(bmat[idx + 1, 0]), "score": float(amt_base), "is_intra": True}
                            tkey = "W3_5mBrk_5dHigh" if lbl == "W3_5d" else ("W3_5mBrk_10dHigh" if lbl == "W3_10d" else "W3_5mBrk_15dHigh")
                            trig_lists[tkey].append(ev)
                            if lbl == "W3_10d" and bool(r.in_pool_B):
                                trig_lists["W3_5mBrk_10d_PoolB"].append(ev)
                        break

        # W5b (N-shape 5m break T-1 high after <= -4% drop)
        if 3 <= ds <= 45 and np.isfinite(r.t1_ret) and r.t1_ret <= -0.04 and (-0.03 <= float(r.t0_open_ret) <= 0.02):
            t1_hi = float(r.t1_adj_high) * qfq
            if t1_hi > 0:
                for idx in range(46):
                    c_i = float(bmat[idx, 4])
                    if c_i > t1_hi and (c_i < zt_px - 1e-4):
                        raw_trig["W5b"] += 1
                        nx_o = float(bmat[idx + 1, 1])
                        if nx_o >= zt_px - 1e-4 or nx_o <= 0:
                            miss_zt["W5b"] += 1
                        else:
                            trig_lists["W5b_5mNRev_BreakT1Hi"].append({"buy_date": str(r.date), "code6": str(r.code6), "name": str(r.name), "buy_px": nx_o, "buy_hhmm": int(bmat[idx + 1, 0]), "score": float(amt_base), "is_intra": True})
                        break
    print("5m ZT-miss rates:", {k: f"{miss_zt[k]}/{raw_trig[k]}" for k in raw_trig})
    _eval_and_save_5m(trig_lists, panel, cal, c3)


def _eval_and_save_5m(trig_lists: dict[str, list[dict[str, Any]]], panel: dict[str, dict[str, Any]], cal: list[str], c3: dict[str, float]) -> None:
    rows = []
    exits_map = {
        "W2b": ["T1_C", "T2_C", "T3_C", "MA10_BRK_5"],
        "W3": ["T1_C", "T2_C", "T3_C", "ZT_LOCK_C"],
        "W5b": ["T1_C", "T2_C", "T3_C", "ZT_LOCK_C"],
    }
    for sid, evs in trig_lists.items():
        if not evs:
            continue
        fam = sid.split("_")[0]
        for ex in exits_map[fam]:
            recs = []
            for ev in evs:
                stk = panel.get(ev["code6"])
                if stk is None:
                    continue
                res = sim_w2b_exit(stk, ev["buy_date"], ev["buy_px"], ev["buy_hhmm"], ex, 0.0080, is_intraday=ev["is_intra"])
                if res.get("ok"):
                    recs.append({
                        "buy_date": ev["buy_date"], "buy_hhmm": ev["buy_hhmm"],
                        "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                        "code6": ev["code6"], "name": ev["name"], "score": ev["score"],
                        "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
                        "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
                    })
            tdf = pd.DataFrame(recs)
            if tdf.empty:
                continue
            for n_sl in (1, 2):
                rec: dict[str, Any] = {"strategy_id": sid, "family": fam, "exit_mode": ex, "slots": n_sl, "raw_n": len(tdf)}
                for wn, lo, hi in WINDOWS_W2B:
                    m = eval_w2b_window(tdf, cal, c3, lo, hi, n_slots=n_sl)
                    for mk in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "nav200", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTopStk"):
                        rec[f"{wn}_{mk}"] = m[mk]
                rows.append(rec)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(W2B_DIR / "_cache_w2b_w3_w5_5m.csv", index=False)
    s1 = res_df[res_df["slots"] == 1]
    cols = ["strategy_id", "exit_mode", "ALL_21_26_exec_n", "ALL_21_26_nav120", "P1a_Pre924_nav80", "P1b_924_nav80", "P2_2025_nav80", "P3_2026_nav80", "P4_26H2_nav80", "E25_26_exec_n", "E25_26_wr%", "E25_26_dew80%", "E25_26_nav120", "E25_26_exTopStk"]
    print("\n=== 5m Strategies (W2b / W3 / W5b) 1-slot Summary ===")
    print(s1.sort_values("E25_26_nav120", ascending=False)[cols].to_string(index=False))


def main() -> None:
    t0 = time.time()
    p = pd.read_parquet(POOL_PQ)
    audit_5m_selection_bias(p)
    sub5 = p[p["has_5m"] & p["a14_pass"].fillna(False)]
    need_pairs = set(zip(sub5["code6"].astype(str), sub5["date"].astype(str)))
    op_map = dict(zip(zip(sub5["code6"].astype(str), sub5["date"].astype(str)), sub5["t0_open"].astype(float)))
    cl_map = dict(zip(zip(sub5["code6"].astype(str), sub5["date"].astype(str)), sub5["t0_eod_close"].astype(float)))
    bars = load_verified_5m_bars(need_pairs, op_map, cl_map)
    print(f"Loaded {len(bars)}/{len(need_pairs)} verified 48-bar 5m days in {time.time()-t0:.1f}s")
    panel = load_l60_panel_dict()
    cal, c3 = load_cal_hs300_full()
    scan_5m_strategies(p, bars, panel, cal, c3)


if __name__ == "__main__":
    main()
