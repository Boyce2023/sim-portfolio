#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_build_y1_y2_deliverables.py — Build final y1_y2_matrix.csv, y1_y2_trades.parquet, and y1_y2_report.md."""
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
    pure_y2 = ~cand["ov_s5_trig"]

    ice_adv25 = cand["t1_mkt_adv_pct"].fillna(100) < 25.0
    ice_dt25 = cand["t1_mkt_dt_cnt"].fillna(0) >= 25
    ice_prem20 = cand["t1_lb_prem_avg"].fillna(0) < -0.020
    ice_combo = ice_adv25 | ice_dt25 | (ice_prem20 & (cand["t1_mkt_adv_pct"].fillna(100) < 35.0))
    zhaban = (cand["t1_high_ret"] >= 0.08) & (~cand["t1_is_zt_b"]) & (cand["t1_max_stk_20d"] >= 2)
    bigyin = (cand["t1_ret"] <= -0.03) & (cand["t1_max_stk_20d"] >= 2)

    prem2d_05 = (cand["t1_lb_prem_avg"].fillna(0) < -0.005) & (cand["t2_lb_prem_avg"].fillna(0) < -0.005)
    prem2d_10 = (cand["t1_lb_prem_avg"].fillna(0) < -0.010) & (cand["t2_lb_prem_avg"].fillna(0) < -0.010)
    prem2d_15 = (cand["t1_lb_prem_avg"].fillna(0) < -0.015) & (cand["t2_lb_prem_avg"].fillna(0) < -0.015)
    prem2d_20 = (cand["t1_lb_prem_avg"].fillna(0) < -0.020) & (cand["t2_lb_prem_avg"].fillna(0) < -0.020)

    y1a_top2 = a14 & cand["in_y1_broad"] & is10 & (cand["t1_streak"] >= np.maximum(2, cand["t1_max_lb"] - 1))
    y1b_base = a14 & cand["in_y1_broad"] & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05)
    y1c_core = a14 & cand["in_y1_broad"] & (cand["t1_ds_zt"] == 1) & (cand["t2_streak"] >= 2) & (cand["t1_ret"] < 0)
    y2_base = a14 & cand["in_y2_broad"] & is10 & (cand["t2_max_lb"] >= 4)

    rep_specs = [
        ("Y1a_Combo_Top2_05_5", "Y1a", ice_combo & y1a_top2 & cand["open_ret"].between(0.005, 0.05), "E1_ZT"),
        ("Y1a_Combo_Top2_Pure", "Y1a", ice_combo & y1a_top2 & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT"),
        ("Y1b_Prem2d05_Stk2_Amt5", "Y1b", y1b_base & prem2d_05 & pure_y1, "E1_ZT"),
        ("Y1b_Prem2d10_Stk2_Amt5", "Y1b", y1b_base & prem2d_10 & pure_y1, "E1_ZT"),
        ("Y1b_Prem2d15_Stk2_Amt5", "Y1b", y1b_base & prem2d_15 & pure_y1, "E1_ZT"),
        ("Y1b_Prem2d20_Stk2_Amt5", "Y1b", y1b_base & prem2d_20 & pure_y1, "E1_ZT"),
        ("Y1b_20cm_Combo_Stk2_Amt5", "Y1b", a14 & cand["in_y1_broad"] & is20 & ice_combo & (zhaban | bigyin) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.005, 0.05) & pure_y1, "E1_ZT"),
        ("Y1c_Combo_S2_Pure", "Y1c", ice_combo & y1c_core & cand["open_ret"].between(0.005, 0.055) & pure_y1 & (~cand["ov_s_high"]), "E1_ZT"),
        ("Y2a_MLB4_NewMaxLB_1_6", "Y2a", y2_base & (cand["t1_streak"] >= 2) & (cand["t1_streak"] == cand["t1_max_lb"]) & cand["open_ret"].between(0.01, 0.06), "E1_ZT"),
        ("Y2a_MLB4_NewMaxLB_Pure", "Y2a", y2_base & (cand["t1_streak"] >= 2) & (cand["t1_streak"] == cand["t1_max_lb"]) & cand["open_ret"].between(0.01, 0.06) & pure_y2, "E1_ZT"),
        ("Y2a_MLB4_LB23_1_6", "Y2a", y2_base & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06), "E1_ZT"),
        ("Y2b_SameL1_LB13_Pure", "Y2b", y2_base & cand["same_sw1_old"] & cand["t1_streak"].isin([1, 2, 3]) & cand["open_ret"].between(0.01, 0.06) & pure_y2, "E1_ZT"),
        ("Y2c_MLB4_LB1_Amt10_1_6", "Y2c", y2_base & (cand["t1_streak"] == 1) & (cand["t1_amt_yi"] >= 10.0) & cand["open_ret"].between(0.01, 0.06), "E1_ZT"),
    ]

    um = np.zeros(len(cand), bool)
    for _, _, m, _ in rep_specs:
        um |= m.to_numpy(bool)

    base_sim: dict[int, dict] = {}
    for r in cand[um].itertuples(index=False):
        stk = pdict.get(str(r.code6))
        if stk is None:
            continue
        res = w1e.sim_trade_daily_w1(stk, str(r.date), float(r.open), "E1_ZT", 0.0080)
        if res["ok"]:
            gr = float(res["gross_ret"])
            base_sim[int(r.cid)] = {
                "code6": str(r.code6), "name": str(r.name), "mkt": str(r.mkt),
                "signal_date": str(r.t1_date), "buy_date": str(r.date), "buy_hhmm": 925,
                "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "exit_reason": res["exit_reason"],
                "buy_px": res["buy_px"], "sell_px": res["sell_px"],
                "gross_ret": gr,
                "net_ret_080": (1.0 + gr) * (1.0 - 0.0080) - 1.0,
                "net_ret_120": (1.0 + gr) * (1.0 - 0.0120) - 1.0,
                "net_ret_150": (1.0 + gr) * (1.0 - 0.0150) - 1.0,
                "net_ret_200": (1.0 + gr) * (1.0 - 0.0200) - 1.0,
                "mtm_pairs_json": res["mtm_pairs_json"],
                "score": float(r.t1_amt_yi) if np.isfinite(r.t1_amt_yi) else 0.0,
                "t1_mkt_adv_pct": float(r.t1_mkt_adv_pct) if np.isfinite(r.t1_mkt_adv_pct) else np.nan,
                "t1_mkt_dt_cnt": float(r.t1_mkt_dt_cnt) if np.isfinite(r.t1_mkt_dt_cnt) else np.nan,
                "t1_lb_prem_avg": float(r.t1_lb_prem_avg) if np.isfinite(r.t1_lb_prem_avg) else np.nan,
                "t2_lb_prem_avg": float(r.t2_lb_prem_avg) if np.isfinite(r.t2_lb_prem_avg) else np.nan,
            }

    trade_rows = []
    extra_matrix_rows = []
    for nm, fam, m, ex in rep_specs:
        cids = np.flatnonzero(m.to_numpy(bool))
        recs = []
        for cid in cids:
            if int(cid) in base_sim:
                d = dict(base_sim[int(cid)])
                d["strategy"] = nm
                d["family"] = fam
                d["exit_mode"] = ex
                recs.append(d)
        tdf = pd.DataFrame(recs)
        if not tdf.empty:
            pairs = list(zip(tdf["buy_date"], tdf["code6"]))
            for k, s in ov_sets.items():
                tdf[f"ov_{k}"] = [p in s for p in pairs]
            trade_rows.append(tdf)
        ov = w1e.overlap_stats(tdf, ov_sets)
        if nm.startswith("Y1b_Prem2d"):
            for n_slots in (1, 2):
                for wname, lo, hi in w1c.WINDOWS_7:
                    do_rand = wname in ("ALL_5Y", "E25_26")
                    st = w1e.eval_window_w1(tdf, cal, hs_ret, lo, hi, n_slots=n_slots, run_rand=do_rand)
                    extra_matrix_rows.append({"strategy": nm, "family": fam, "exit_mode": ex, "window": wname, **st, **ov})

    all_trades = pd.concat(trade_rows, ignore_index=True) if trade_rows else pd.DataFrame()
    all_trades.to_parquet(w1c.OUT_DIR / "y1_y2_trades.parquet", index=False)

    # Combine scan + deep_dive + extra_matrix_rows into unified y1_y2_matrix.csv
    df_scan = pd.read_csv(w1c.OUT_DIR / "_cache_y1_y2_scan.csv")
    df_deep = pd.read_csv(w1c.OUT_DIR / "_cache_y1b_y2_deep.csv")
    df_ext = pd.DataFrame(extra_matrix_rows)
    mat = pd.concat([df_scan, df_deep, df_ext], ignore_index=True)
    mat = mat.drop_duplicates(subset=["strategy", "exit_mode", "window", "n_slots"], keep="last").reset_index(drop=True)
    mat.to_csv(w1c.OUT_DIR / "y1_y2_matrix.csv", index=False)
    print(f"[05_build_y1_y2_deliverables DONE in {time.time()-t0:.1f}s] matrix={mat.shape}, trades={all_trades.shape}")


if __name__ == "__main__":
    main()
