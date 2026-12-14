#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_y1_y2.py — Sweep Y1 (Emotion Ice-Break) & Y2 (Old-Dragon Kawei) across 5Y strict PIT + pure incremental."""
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


def presim_candidates_single(cand_sub: pd.DataFrame, pdict: dict, ex_mode: str) -> dict[str, pd.DataFrame]:
    recs = []
    for r in cand_sub.itertuples(index=False):
        stk = pdict.get(str(r.code6))
        if stk is None:
            continue
        res = w1e.sim_trade_daily_w1(stk, str(r.date), float(r.open), ex_mode, 0.0080)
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
    df_out = pd.DataFrame(recs)
    print(f"  presim {ex_mode}: {len(df_out)} ok rows")
    return {ex_mode: df_out}


def build_specs(cand: pd.DataFrame) -> list[tuple[str, str, pd.Series, str]]:
    a14 = cand["a14_pass"].fillna(False)
    is10 = cand["mkt"] != "20cm"
    is20 = cand["mkt"] == "20cm"
    pure_y1 = (~cand["ov_s5_trig"]) & (~cand["ov_s_fangong"])
    pure_y2 = ~cand["ov_s5_trig"]

    ice_dt20 = cand["t1_mkt_dt_cnt"].fillna(0) >= 20
    ice_dt30 = cand["t1_mkt_dt_cnt"].fillna(0) >= 30
    ice_adv25 = cand["t1_mkt_adv_pct"].fillna(100) < 25.0
    ice_adv20 = cand["t1_mkt_adv_pct"].fillna(100) < 20.0
    ice_mlb3 = cand["t1_max_lb"].fillna(99) <= 3
    ice_mlb4 = cand["t1_max_lb"].fillna(99) <= 4
    ice_prem1 = cand["t1_lb_prem_avg"].fillna(0) < -0.02
    ice_prem2 = (cand["t1_lb_prem_avg"].fillna(0) < -0.02) & (cand["t2_lb_prem_avg"].fillna(0) < -0.02)
    ice_combo = ice_adv25 | (cand["t1_mkt_dt_cnt"].fillna(0) >= 25) | (ice_prem1 & (cand["t1_mkt_adv_pct"].fillna(100) < 35.0))

    y1a_top2 = a14 & cand["in_y1_broad"] & is10 & (cand["t1_streak"] >= np.maximum(2, cand["t1_max_lb"] - 1))
    y1a_top1 = a14 & cand["in_y1_broad"] & is10 & (cand["t1_streak"] >= 2) & (cand["t1_streak"] == cand["t1_max_lb"])
    y1b_core = a14 & cand["in_y1_broad"] & ((cand["t1_ret"] <= -0.03) | ((cand["t1_high_ret"] >= 0.08) & (~cand["t1_is_zt_b"])) | cand["t1_is_dt_b"]) & (cand["t1_max_stk_20d"] >= 2) & (cand["t1_amt_yi"] >= 5.0)
    y1c_core = a14 & cand["in_y1_broad"] & (cand["t1_ds_zt"] == 1) & (cand["t2_streak"] >= 2) & (cand["t1_ret"] < 0)

    specs: list[tuple[str, str, pd.Series, str]] = []
    # Y1a variants
    for nm, m in [
        ("Y1a_DT20_Top2_1_6", ice_dt20 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_DT30_Top2_1_6", ice_dt30 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Adv25_Top2_1_6", ice_adv25 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Adv20_Top2_1_6", ice_adv20 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_MaxLB4_Top2_1_6", ice_mlb4 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_MaxLB3_Top2_1_6", ice_mlb3 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Prem1_Top2_1_6", ice_prem1 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Prem2_Top2_1_6", ice_prem2 & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Combo_Top2_1_6", ice_combo & y1a_top2 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Combo_Top1_1_6", ice_combo & y1a_top1 & cand["open_ret"].between(0.01, 0.06)),
        ("Y1a_Combo_Top2_05_5", ice_combo & y1a_top2 & cand["open_ret"].between(0.005, 0.05)),
        ("Y1a_Combo_Top2_Pure", ice_combo & y1a_top2 & cand["open_ret"].between(0.01, 0.06) & pure_y1),
    ]:
        specs.append((nm, "Y1a", m, "E1_ZT"))
    specs.append(("Y1a_Combo_Top2_1_6_T1C", "Y1a", ice_combo & y1a_top2 & cand["open_ret"].between(0.01, 0.06), "T1C"))

    # Y1b variants
    for nm, m in [
        ("Y1b_Combo_05_5", ice_combo & y1b_core & cand["open_ret"].between(0.005, 0.05)),
        ("Y1b_DT20_05_5", ice_dt20 & y1b_core & cand["open_ret"].between(0.005, 0.05)),
        ("Y1b_Adv25_05_5", ice_adv25 & y1b_core & cand["open_ret"].between(0.005, 0.05)),
        ("Y1b_Prem2_05_5", ice_prem2 & y1b_core & cand["open_ret"].between(0.005, 0.05)),
        ("Y1b_Combo_10cm_05_5", ice_combo & y1b_core & is10 & cand["open_ret"].between(0.005, 0.05)),
        ("Y1b_Combo_20cm_05_5", ice_combo & y1b_core & is20 & cand["open_ret"].between(0.005, 0.05)),
        ("Y1b_Combo_Pure", ice_combo & y1b_core & cand["open_ret"].between(0.005, 0.05) & pure_y1),
    ]:
        specs.append((nm, "Y1b", m, "E1_ZT"))
    specs.append(("Y1b_Combo_05_5_T1C", "Y1b", ice_combo & y1b_core & cand["open_ret"].between(0.005, 0.05), "T1C"))

    # Y1c variants
    for nm, m in [
        ("Y1c_Combo_S2_05_55", ice_combo & y1c_core & cand["open_ret"].between(0.005, 0.055)),
        ("Y1c_Combo_S3_05_55", ice_combo & y1c_core & (cand["t2_streak"] >= 3) & cand["open_ret"].between(0.005, 0.055)),
        ("Y1c_DT20_S2_05_55", ice_dt20 & y1c_core & cand["open_ret"].between(0.005, 0.055)),
        ("Y1c_Adv25_S2_05_55", ice_adv25 & y1c_core & cand["open_ret"].between(0.005, 0.055)),
        ("Y1c_Prem2_S2_05_55", ice_prem2 & y1c_core & cand["open_ret"].between(0.005, 0.055)),
        ("Y1c_Combo_S2_Pure", ice_combo & y1c_core & cand["open_ret"].between(0.005, 0.055) & pure_y1 & (~cand["ov_s_high"])),
    ]:
        specs.append((nm, "Y1c", m, "E1_ZT"))
    specs.append(("Y1c_Combo_S2_05_55_T1C", "Y1c", ice_combo & y1c_core & cand["open_ret"].between(0.005, 0.055), "T1C"))

    # Y2 Old-Dragon Breakdown Kawei variants
    y2_base = a14 & cand["in_y2_broad"] & is10
    old_mlb4 = cand["t2_max_lb"] >= 4
    old_mlb5 = cand["t2_max_lb"] >= 5
    old_mlb3 = cand["t2_max_lb"] >= 3
    old_die = (cand["t1_old_min_ret"].fillna(0) <= -0.03) | cand["t1_old_any_dt"].fillna(False)
    old_t0w = cand["t0_old_max_open"].fillna(0) < -0.02
    old_t0n = cand["t0_old_max_open"].fillna(0) < 0.0

    for nm, m in [
        ("Y2a_MLB4_LB23_1_6", y2_base & old_mlb4 & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB5_LB23_1_6", y2_base & old_mlb5 & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB3_LB23_1_6", y2_base & old_mlb3 & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB4_Die_LB23_1_6", y2_base & old_mlb4 & old_die & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB4_T0W2_LB23_1_6", y2_base & old_mlb4 & old_t0w & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB4_T0W0_LB23_1_6", y2_base & old_mlb4 & old_t0n & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB4_NewMaxLB_1_6", y2_base & old_mlb4 & (cand["t1_streak"] >= 2) & (cand["t1_streak"] == cand["t1_max_lb"]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2a_MLB4_LB23_Pure", y2_base & old_mlb4 & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06) & pure_y2),
        ("Y2b_SameL1_LB13_1_6", y2_base & old_mlb4 & cand["same_sw1_old"] & cand["t1_streak"].isin([1, 2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2b_SameL1_LB1_1_6", y2_base & old_mlb4 & cand["same_sw1_old"] & (cand["t1_streak"] == 1) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2b_SameL1_LB23_1_6", y2_base & old_mlb4 & cand["same_sw1_old"] & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2b_SameL1_LB13_Pure", y2_base & old_mlb4 & cand["same_sw1_old"] & cand["t1_streak"].isin([1, 2, 3]) & cand["open_ret"].between(0.01, 0.06) & pure_y2),
        ("Y2c_MLB4_LB1_Amt5_1_6", y2_base & old_mlb4 & (cand["t1_streak"] == 1) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2c_MLB4_LB1_Amt10_1_6", y2_base & old_mlb4 & (cand["t1_streak"] == 1) & (cand["t1_amt_yi"] >= 10.0) & cand["open_ret"].between(0.01, 0.06)),
        ("Y2c_MLB4_LB1_Turn15_1_6", y2_base & old_mlb4 & (cand["t1_streak"] == 1) & (cand["t1_real_turn"] >= 15.0) & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(0.01, 0.06)),
    ]:
        specs.append((nm, nm[:3], m, "E1_ZT"))
    specs.append(("Y2a_MLB4_LB23_1_6_T1C", "Y2a", y2_base & old_mlb4 & cand["t1_streak"].isin([2, 3]) & cand["open_ret"].between(0.01, 0.06), "T1C"))
    specs.append(("Y2b_SameL1_LB13_1_6_T1C", "Y2b", y2_base & old_mlb4 & cand["same_sw1_old"] & cand["t1_streak"].isin([1, 2, 3]) & cand["open_ret"].between(0.01, 0.06), "T1C"))
    return specs


def main() -> None:
    t0 = time.time()
    cal, hs_ret, _ = w1c.load_cal_and_hs300()
    ov_sets = w1c.load_all_overlaps()
    cand = pd.read_parquet(w1c.OUT_DIR / "_cache_y1_y2_pool.parquet").reset_index(drop=True)
    pdict = load_sim_panel_dict()
    print(f"Loaded pool={len(cand)}, stocks={len(pdict)} in {time.time()-t0:.1f}s")

    specs = build_specs(cand)
    union_mask = np.zeros(len(cand), dtype=bool)
    need_exits: dict[str, np.ndarray] = {"E1_ZT": np.zeros(len(cand), dtype=bool), "T1C": np.zeros(len(cand), dtype=bool), "T2C": np.zeros(len(cand), dtype=bool)}
    for _, _, m, ex_mode in specs:
        arr = m.to_numpy(bool)
        union_mask |= arr
        need_exits[ex_mode] |= arr
    cand["cid"] = np.arange(len(cand), dtype=np.int32)
    cand_sub = cand[union_mask].copy()
    print(f"Matched spec union: {len(cand_sub)} / {len(cand)} rows")
    sim_by_exit = {}
    for ex_mode, emask in need_exits.items():
        if emask.any():
            sim_by_exit.update(presim_candidates_single(cand[emask].copy(), pdict, ex_mode))
    rows = []
    for nm, fam, mask, ex_mode in specs:
        cids = set(np.flatnonzero(mask.to_numpy(bool)))
        sdf = sim_by_exit[ex_mode]
        tdf = sdf[sdf["cid"].isin(cids)].copy()
        ov = w1e.overlap_stats(tdf, ov_sets)
        for n_slots in (1, 2):
            for wname, lo, hi in w1c.WINDOWS_7:
                do_rand = wname in ("ALL_5Y", "E25_26")
                st = w1e.eval_window_w1(tdf, cal, hs_ret, lo, hi, n_slots=n_slots, run_rand=do_rand)
                rec = {"strategy": nm, "family": fam, "exit_mode": ex_mode, "window": wname, **st, **ov}
                rows.append(rec)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(w1c.OUT_DIR / "_cache_y1_y2_scan.csv", index=False)

    # Print quick summary of ALL_5Y and E25_26 1-slot & 2-slot sorted by nav_120x
    for wname in ("ALL_5Y", "E25_26", "P4_26H2"):
        sub = res_df[(res_df["window"] == wname) & (res_df["n_slots"] == 1)].sort_values("nav_120x", ascending=False)
        print(f"\n=== {wname} 1-SLOT TOP 15 (by nav_120x) ===")
        cols = ["strategy", "pool_n", "exec_n", "wr%", "dew80%", "nav_80x", "nav_120x", "nav_150x", "ex300_120x", "mdd_120%", "exTop3_120x", "rand200_120_p10", "ov_s5_trig%", "ov_s_high%", "ov_s_fangong%"]
        print(sub[cols].head(15).to_string(index=False))
    print(f"[02_mine_y1_y2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
