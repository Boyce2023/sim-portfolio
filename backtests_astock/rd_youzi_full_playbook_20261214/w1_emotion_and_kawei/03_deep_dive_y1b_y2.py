#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_deep_dive_y1b_y2.py — Deep sub-mechanics, sorting priorities, pure-incremental & plateau tests for Y1b & Y2."""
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
if str(W1_DIR) not in sys.path:
    sys.path.insert(0, str(W1_DIR))
import _w1_common as w1c  # noqa: E402
import _w1_eval as w1e  # noqa: E402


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
    cand = pd.read_parquet(w1c.OUT_DIR / "_cache_y1_y2_pool.parquet").reset_index(drop=True)
    cand["cid"] = np.arange(len(cand), dtype=np.int32)
    pdict = load_sim_panel_dict()

    a14 = cand["a14_pass"].fillna(False)
    is10 = cand["mkt"] != "20cm"
    is20 = cand["mkt"] == "20cm"
    pure_y1 = (~cand["ov_s5_trig"]) & (~cand["ov_s_fangong"])
    pure_y2 = ~cand["ov_s5_trig"]

    ice_adv25 = cand["t1_mkt_adv_pct"].fillna(100) < 25.0
    ice_adv20 = cand["t1_mkt_adv_pct"].fillna(100) < 20.0
    ice_dt20 = cand["t1_mkt_dt_cnt"].fillna(0) >= 20
    ice_dt25 = cand["t1_mkt_dt_cnt"].fillna(0) >= 25
    ice_prem15 = cand["t1_lb_prem_avg"].fillna(0) < -0.015
    ice_prem20 = cand["t1_lb_prem_avg"].fillna(0) < -0.020
    ice_prem2d15 = (cand["t1_lb_prem_avg"].fillna(0) < -0.015) & (cand["t2_lb_prem_avg"].fillna(0) < -0.015)
    ice_prem2d20 = (cand["t1_lb_prem_avg"].fillna(0) < -0.020) & (cand["t2_lb_prem_avg"].fillna(0) < -0.020)
    ice_combo = ice_adv25 | ice_dt25 | (ice_prem20 & (cand["t1_mkt_adv_pct"].fillna(100) < 35.0))

    # Sub-patterns for Y1b
    zhaban = (cand["t1_high_ret"] >= 0.08) & (~cand["t1_is_zt_b"]) & (cand["t1_max_stk_20d"] >= 2)
    bigyin = (cand["t1_ret"] <= -0.03) & (cand["t1_max_stk_20d"] >= 2)
    zha_20 = (cand["t1_high_ret"] >= 0.12) & (~cand["t1_is_zt_b"]) & is20 & (cand["t1_zt_cnt_20d"] >= 1)
    yin_20 = (cand["t1_ret"] <= -0.05) & is20 & (cand["t1_zt_cnt_20d"] >= 1)

    y2_newmax = a14 & cand["in_y2_broad"] & is10 & (cand["t2_max_lb"] >= 4) & (cand["t1_streak"] >= 2) & (cand["t1_streak"] == cand["t1_max_lb"])
    old_t0w2 = cand["t0_old_max_open"].fillna(0) < -0.02
    old_t0w0 = cand["t0_old_max_open"].fillna(0) < 0.0
    old_die = (cand["t1_old_min_ret"].fillna(0) <= -0.03) | cand["t1_old_any_dt"].fillna(False)

    specs: list[tuple[str, str, pd.Series, str, str]] = [
        # (name, fam, mask, exit_mode, sort_key)
        ("Y1b20_Combo_Amt5", "Y1b", a14 & is20 & ice_combo & (zha_20 | yin_20) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1b20_Combo_Amt10", "Y1b", a14 & is20 & ice_combo & (zha_20 | yin_20) & (cand["t1_amt_yi"] >= 10.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1b20_Combo_ZhaOnly", "Y1b", a14 & is20 & ice_combo & zha_20 & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1b20_Combo_YinOnly", "Y1b", a14 & is20 & ice_combo & yin_20 & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1b20_Combo_Mkt13T", "Y1b", a14 & is20 & ice_combo & (zha_20 | yin_20) & (cand["t1_amt_yi"] >= 5.0) & (cand["t1_mkt_amt_t"] >= 1.3) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1b20_Combo_TurnSort", "Y1b", a14 & is20 & ice_combo & (zha_20 | yin_20) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "turn"),
        ("Y1b20_Combo_T1C", "Y1b", a14 & is20 & ice_combo & (zha_20 | yin_20) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "T1C", "amt"),
        ("Y1b20_Combo_T2C", "Y1b", a14 & is20 & ice_combo & (zha_20 | yin_20) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "T2C", "amt"),
        ("Y1bAll_Prem15_Amt5", "Y1b", a14 & cand["in_y1_broad"] & ice_prem15 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1bAll_Prem20_Amt5", "Y1b", a14 & cand["in_y1_broad"] & ice_prem20 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1bAll_Prem2d15_Amt5", "Y1b", a14 & cand["in_y1_broad"] & ice_prem2d15 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1bAll_Prem2d20_Amt5", "Y1b", a14 & cand["in_y1_broad"] & ice_prem2d20 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1bAll_Prem2d15_Amt3", "Y1b", a14 & cand["in_y1_broad"] & ice_prem2d15 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 3.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT", "amt"),
        ("Y1bAll_Prem2d20_T1C", "Y1b", a14 & cand["in_y1_broad"] & ice_prem2d20 & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "T1C", "amt"),
        # Y2 refinements
        ("Y2a_NewMax_Pure", "Y2a", y2_newmax & cand["open_ret"].between(0.01, 0.06) & pure_y2, "E1_ZT", "amt"),
        ("Y2a_NewMax_TurnSort", "Y2a", y2_newmax & cand["open_ret"].between(0.01, 0.06), "E1_ZT", "turn"),
        ("Y2a_NewMax_OpenSort", "Y2a", y2_newmax & cand["open_ret"].between(0.01, 0.06), "E1_ZT", "open"),
        ("Y2a_NewMax_T0W2", "Y2a", y2_newmax & old_t0w2 & cand["open_ret"].between(0.01, 0.06), "E1_ZT", "amt"),
        ("Y2a_NewMax_T0W0", "Y2a", y2_newmax & old_t0w0 & cand["open_ret"].between(0.01, 0.06), "E1_ZT", "amt"),
        ("Y2a_NewMax_Die", "Y2a", y2_newmax & old_die & cand["open_ret"].between(0.01, 0.06), "E1_ZT", "amt"),
        ("Y2a_NewMax_T1C", "Y2a", y2_newmax & cand["open_ret"].between(0.01, 0.06), "T1C", "amt"),
        ("Y2b_SameL1_TurnSort", "Y2b", a14 & cand["in_y2_broad"] & is10 & (cand["t2_max_lb"] >= 4) & cand["same_sw1_old"] & cand["t1_streak"].isin([1, 2, 3]) & cand["open_ret"].between(0.01, 0.06) & pure_y2, "E1_ZT", "turn"),
        ("Y2b_SameL1_T0W0", "Y2b", a14 & cand["in_y2_broad"] & is10 & (cand["t2_max_lb"] >= 4) & old_t0w0 & cand["same_sw1_old"] & cand["t1_streak"].isin([1, 2, 3]) & cand["open_ret"].between(0.01, 0.06) & pure_y2, "E1_ZT", "amt"),
    ]

    need_ex = {"E1_ZT": np.zeros(len(cand), bool), "T1C": np.zeros(len(cand), bool), "T2C": np.zeros(len(cand), bool)}
    for _, _, m, ex, _ in specs:
        need_ex[ex] |= m.to_numpy(bool)

    sim_by_exit: dict[str, pd.DataFrame] = {}
    for ex, emask in need_ex.items():
        if not emask.any():
            continue
        recs = []
        for r in cand[emask].itertuples(index=False):
            stk = pdict.get(str(r.code6))
            if stk is None:
                continue
            res = w1e.sim_trade_daily_w1(stk, str(r.date), float(r.open), ex, 0.0080)
            if res["ok"]:
                recs.append({
                    "cid": int(r.cid), "code6": str(r.code6), "name": str(r.name), "mkt": str(r.mkt),
                    "sig_date": str(r.t1_date), "buy_date": str(r.date), "buy_hhmm": 925,
                    "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "exit_reason": res["exit_reason"],
                    "buy_px": res["buy_px"], "sell_px": res["sell_px"],
                    "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"],
                    "mtm_pairs_json": res["mtm_pairs_json"],
                    "score_amt": float(r.t1_amt_yi) if np.isfinite(r.t1_amt_yi) else 0.0,
                    "score_turn": float(r.t1_real_turn) if np.isfinite(r.t1_real_turn) else 0.0,
                    "score_open": float(r.open_ret) if np.isfinite(r.open_ret) else 0.0,
                })
        sim_by_exit[ex] = pd.DataFrame(recs)
        print(f"presim {ex}: {len(sim_by_exit[ex])} rows")

    rows = []
    for nm, fam, mask, ex, sk in specs:
        cids = set(np.flatnonzero(mask.to_numpy(bool)))
        tdf = sim_by_exit[ex][sim_by_exit[ex]["cid"].isin(cids)].copy()
        tdf["score"] = tdf[f"score_{sk}"]
        ov = w1e.overlap_stats(tdf, ov_sets)
        for n_slots in (1, 2):
            for wname, lo, hi in w1c.WINDOWS_7:
                do_rand = wname in ("ALL_5Y", "E25_26")
                st = w1e.eval_window_w1(tdf, cal, hs_ret, lo, hi, n_slots=n_slots, run_rand=do_rand)
                rows.append({"strategy": nm, "family": fam, "exit_mode": ex, "sort_key": sk, "window": wname, **st, **ov})

    res = pd.DataFrame(rows)
    res.to_csv(w1c.OUT_DIR / "_cache_y1b_y2_deep.csv", index=False)
    for wname in ("ALL_5Y", "E25_26", "P4_26H2"):
        sub = res[(res["window"] == wname) & (res["n_slots"] == 1)].sort_values("nav_120x", ascending=False)
        print(f"\n=== {wname} 1-SLOT DEEP DIVE ===")
        cols = ["strategy", "pool_n", "exec_n", "wr%", "dew80%", "nav_120x", "nav_150x", "ex300_120x", "mdd_120%", "exTop3_120x", "rand200_120_p10", "ov_s5_trig%", "ov_s_duli_20cm%"]
        print(sub[cols].head(15).to_string(index=False))
    print(f"[03_deep_dive_y1b_y2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
