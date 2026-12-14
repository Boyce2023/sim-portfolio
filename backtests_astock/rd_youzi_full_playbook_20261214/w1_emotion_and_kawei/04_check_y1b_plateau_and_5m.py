#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_check_y1b_plateau_and_5m.py — Check Y1b plateau, exact trades, Y4a overlap, and 5m same-sample exit delta."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W1_DIR = Path(__file__).resolve().parent
W2_DIR = W1_DIR.parent / "w2_ditian_and_zhaban"
W2C_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2c_youzi_washout_rhythm")
for _p in (W1_DIR, W2C_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w1_common as w1c  # noqa: E402
import _w1_eval as w1e  # noqa: E402
import _w2c_common as w2c  # noqa: E402
import _w2c_sim as w2cs  # noqa: E402


def load_sim_panel_dict() -> dict[str, dict]:
    df = pd.read_parquet(w1c.OUT_DIR / "_cache_panel_sim.parquet").sort_values(["code6", "date"], kind="mergesort")
    out = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        out[str(c6).zfill(6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
            "zt_px": g["zt_px"].to_numpy(float), "dt_px": g["dt_px"].to_numpy(float),
            "is_zt": g["is_zt_b"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt_b"].fillna(False).to_numpy(bool),
            "open_at_dt": g["open_at_dt"].fillna(False).to_numpy(bool),
            "close_at_dt": g["close_at_dt"].fillna(False).to_numpy(bool),
        }
    return out


def main() -> None:
    t0 = time.time()
    cal, hs_ret, _ = w1c.load_cal_and_hs300()
    ov_sets = w1c.load_all_overlaps()
    # Add Y4a overlap check from w2_ditian_and_zhaban if present
    y4_pq = W2_DIR / "y3_y4_trades.parquet"
    if y4_pq.exists():
        y4t = pd.read_parquet(y4_pq, columns=["strategy_id", "buy_date", "code6"])
        y4s = y4t[y4t["strategy_id"].str.contains("Y4a_GZB", na=False)]
        ov_sets["Y4a_GZB"] = set(zip(y4s["buy_date"].astype(str).str[:10], y4s["code6"].astype(str).str.zfill(6)))

    cand = pd.read_parquet(w1c.OUT_DIR / "_cache_y1_y2_pool.parquet").reset_index(drop=True)
    cand["cid"] = np.arange(len(cand), dtype=np.int32)
    pdict = load_sim_panel_dict()

    a14 = cand["a14_pass"].fillna(False)
    is10 = cand["mkt"] != "20cm"
    is20 = cand["mkt"] == "20cm"
    pure_y1 = (~cand["ov_s5_trig"]) & (~cand["ov_s_fangong"])

    # Test Y1b Prem2d neighborhood + 20cm with max_stk_20d>=2
    zhaban = (cand["t1_high_ret"] >= 0.08) & (~cand["t1_is_zt_b"]) & (cand["t1_max_stk_20d"] >= 2)
    bigyin = (cand["t1_ret"] <= -0.03) & (cand["t1_max_stk_20d"] >= 2)
    yin_or_zha_zt1 = ((cand["t1_high_ret"] >= 0.08) & (~cand["t1_is_zt_b"]) | (cand["t1_ret"] <= -0.03)) & (cand["t1_zt_cnt_20d"] >= 1)
    ice_adv25 = cand["t1_mkt_adv_pct"].fillna(100) < 25.0
    ice_dt25 = cand["t1_mkt_dt_cnt"].fillna(0) >= 25
    ice_prem20 = cand["t1_lb_prem_avg"].fillna(0) < -0.020
    ice_combo = ice_adv25 | ice_dt25 | (ice_prem20 & (cand["t1_mkt_adv_pct"].fillna(100) < 35.0))

    prem2d_10 = (cand["t1_lb_prem_avg"].fillna(0) < -0.010) & (cand["t2_lb_prem_avg"].fillna(0) < -0.010)
    prem2d_15 = (cand["t1_lb_prem_avg"].fillna(0) < -0.015) & (cand["t2_lb_prem_avg"].fillna(0) < -0.015)
    prem2d_20 = (cand["t1_lb_prem_avg"].fillna(0) < -0.020) & (cand["t2_lb_prem_avg"].fillna(0) < -0.020)
    prem_sum3 = (cand["t1_lb_prem_avg"].fillna(0) + cand["t2_lb_prem_avg"].fillna(0)) <= -0.030

    specs = [
        ("Y1b_Prem2d10_Stk2_Amt5", a14 & cand["in_y1_broad"] & prem2d_10 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_Prem2d15_Stk2_Amt5", a14 & cand["in_y1_broad"] & prem2d_15 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_Prem2d20_Stk2_Amt5", a14 & cand["in_y1_broad"] & prem2d_20 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_PremSum3_Stk2_Amt5", a14 & cand["in_y1_broad"] & prem_sum3 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_Prem2d15_Zt1_Amt5", a14 & cand["in_y1_broad"] & prem2d_15 & yin_or_zha_zt1 & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_Prem2d15_Stk2_Amt5_YinOnly", a14 & cand["in_y1_broad"] & prem2d_15 & bigyin & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_20cm_Combo_Stk2_Amt5", a14 & cand["in_y1_broad"] & is20 & ice_combo & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_20cm_Combo_Stk2_Amt3", a14 & cand["in_y1_broad"] & is20 & ice_combo & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 3.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_20cm_Combo_Stk2_Amt8", a14 & cand["in_y1_broad"] & is20 & ice_combo & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 8.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
        ("Y1b_20cm_Combo_Stk2_YinOnly", a14 & cand["in_y1_broad"] & is20 & ice_combo & bigyin & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1),
    ]

    um = np.zeros(len(cand), bool)
    for _, m in specs:
        um |= m.to_numpy(bool)
    recs = []
    for r in cand[um].itertuples(index=False):
        stk = pdict.get(str(r.code6))
        if stk is None:
            continue
        res = w1e.sim_trade_daily_w1(stk, str(r.date), float(r.open), "E1_ZT", 0.0080)
        if res["ok"]:
            recs.append({
                "cid": int(r.cid), "code6": str(r.code6), "name": str(r.name), "mkt": str(r.mkt),
                "sig_date": str(r.t1_date), "buy_date": str(r.date), "buy_hhmm": 925,
                "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "exit_reason": res["exit_reason"],
                "buy_px": res["buy_px"], "sell_px": res["sell_px"],
                "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"],
                "mtm_pairs_json": res["mtm_pairs_json"],
                "score": float(r.t1_amt_yi) if np.isfinite(r.t1_amt_yi) else 0.0,
            })
    sdf = pd.DataFrame(recs)

    for nm, m in specs:
        cids = set(np.flatnonzero(m.to_numpy(bool)))
        tdf = sdf[sdf["cid"].isin(cids)].copy()
        ov = w1e.overlap_stats(tdf, ov_sets)
        s_5y = w1e.eval_window_w1(tdf, cal, hs_ret, "2021-11-01", "2026-12-11", 1, True)
        s_p1 = w1e.eval_window_w1(tdf, cal, hs_ret, "2021-11-01", "2024-09-23", 1, False)
        s_p2 = w1e.eval_window_w1(tdf, cal, hs_ret, "2025-01-01", "2025-12-31", 1, False)
        s_p3 = w1e.eval_window_w1(tdf, cal, hs_ret, "2026-01-01", "2026-12-11", 1, False)
        s_25 = w1e.eval_window_w1(tdf, cal, hs_ret, "2025-01-01", "2026-12-11", 1, True)
        print(f"{nm:30s} | n={s_5y['pool_n']:3d}/{s_5y['exec_n']:3d} wr={s_5y['wr%']:4.1f}% | 5Y={s_5y['nav_120x']:.3f}x exT3={s_5y['exTop3_120x']:.3f} p10={s_5y['rand200_120_p10']:.3f} | P1a={s_p1['nav_120x']:.3f} P2={s_p2['nav_120x']:.3f} P3={s_p3['nav_120x']:.3f} E25_26={s_25['nav_120x']:.3f} | ov_Y4a={ov.get('ov_Y4a_GZB%',0):.1f}%")

    # Same-sample 5m test on Y1b_20cm_Combo_Stk2_Amt3/5 & Y1b_Prem2d15_Stk2_Amt5
    op_map = {(r.code6, r.buy_date): float(r.buy_px) for r in sdf.itertuples(index=False)}
    cl_map = {}
    for r in sdf.itertuples(index=False):
        stk = pdict.get(r.code6)
        if stk:
            # need exit_date+1 close check
            k = stk["d2i"].get(r.buy_date)
            if k is not None:
                cl_map[(r.code6, r.buy_date)] = float(stk["close"][k])
                if k + 1 < len(stk["dates"]):
                    d1 = stk["dates"][k + 1]
                    op_map[(r.code6, d1)] = float(stk["open"][k + 1])
                    cl_map[(r.code6, d1)] = float(stk["close"][k + 1])
    bars_5m = w2c.load_verified_5m_bars(set(op_map.keys()), op_map, cl_map)
    print(f"\nLoaded {len(bars_5m)} verified 5m days for Y1b candidates")

    for nm in ("Y1b_20cm_Combo_Stk2_Amt3", "Y1b_Prem2d15_Stk2_Amt5"):
        m = dict(specs)[nm]
        cids = set(np.flatnonzero(m.to_numpy(bool)))
        tdf = sdf[sdf["cid"].isin(cids)].copy()
        e1_list, e2_list = [], []
        for r in tdf.itertuples(index=False):
            stk = pdict[r.code6]
            b0 = stk["d2i"][r.buy_date]
            k = b0 + 1
            if stk["is_zt"][b0]:
                while k < len(stk["dates"]) - 1 and (k - b0) < 8 and stk["is_zt"][k] and (not stk["close_at_dt"][k]):
                    k += 1
            if (r.code6, stk["dates"][k]) in bars_5m:
                r1 = w1e.sim_trade_daily_w1(stk, r.buy_date, r.buy_px, "E1_ZT", 0.0080)
                r2 = w2cs.sim_trade_5m(stk, bars_5m, r.code6, r.buy_date, r.buy_px, "E2_Youzi5m", 0.0080)
                if r1["ok"] and r2["ok"]:
                    e1_list.append((1 + r1["gross_ret"]) * (1 - 0.012) - 1)
                    e2_list.append((1 + r2["gross_ret"]) * (1 - 0.012) - 1)
        if e1_list:
            print(f"5m same-sample {nm} (n={len(e1_list)}/{len(tdf)}): E1_ZT avg120={np.mean(e1_list)*100:.2f}% vs E2_Youzi5m avg120={np.mean(e2_list)*100:.2f}% (delta={(np.mean(e2_list)-np.mean(e1_list))*100:+.2f}%)")


if __name__ == "__main__":
    main()
