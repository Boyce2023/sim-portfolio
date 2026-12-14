#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_washout_daily.py — 100% unbiased 5Y daily scan of Youzi washout-rebound rhythm across ds_zt/shape/open/exit."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))

import _w2c_common as w2c  # noqa: E402
import _w2c_sim as w2s  # noqa: E402
import _w2c_eval as w2e  # noqa: E402


def sim_subset_daily(cand: pd.DataFrame, panel: dict[str, dict[str, Any]], exit_mode: str) -> pd.DataFrame:
    rows = []
    for r in cand.itertuples(index=False):
        stk = panel.get(r.code6)
        if stk is None:
            continue
        res = w2s.sim_trade_daily(stk, r.date, float(r.open), exit_mode, 0.0080)
        if not res["ok"]:
            continue
        rows.append({
            "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
            "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
            "score": float(r.t1_amt_yi if np.isfinite(r.t1_amt_yi) else 0.0),
            "t1_ds_zt": int(r.t1_ds_zt), "t1_ret": float(r.t1_ret), "t0_open_ret": float(r.open_ret),
            "a14_pass": bool(r.a14_pass), "above_ma20": bool(r.above_ma20), "above_ma10": bool(r.above_ma10),
            "t1_amt_yi": float(r.t1_amt_yi), "t1_real_turn": float(r.t1_real_turn),
            "t1_min_abn_space": float(r.t1_min_abn_space), "t1_yz_anchor_15d": bool(r.t1_yz_anchor_15d),
            "t1_lhb_lasa_pct": float(r.t1_lhb_1d_lasa_pct), "t1_mkt_t": float(r.t1_mkt_t) if np.isfinite(r.t1_mkt_t) else np.nan,
            "has_5m": bool(r.has_5m), "ov_s5_trig": bool(r.ov_s5_trig),
            "ov_univ_shigh_d1": bool(r.ov_univ_shigh_d1), "ov_univ_shigh_exact": bool(r.ov_univ_shigh_exact),
            "ov_abn12": bool(r.ov_abn12), "ov_c3_a14": bool(r.ov_c3_a14), "ov_m5b_a14": bool(r.ov_m5b_a14),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    cand = pd.read_parquet(W2C_DIR / "washout_panel_pit.parquet")
    cand = cand[cand["buyable_open"]].copy()
    panel = w2s.load_panel_dict()
    print(f"Loaded buyable_open washout_panel={len(cand)} rows in {time.time()-t0:.1f}s")

    # Pre-simulate the broad superset across 4 daily exits once!
    # Superset: open_ret in [-0.07, 0.055]
    sup = cand[cand["open_ret"].between(-0.07 - 1e-9, 0.055 + 1e-9)].copy()
    print(f"Pre-simulating daily exits on superset n={len(sup)}...")
    sim_cache: dict[str, pd.DataFrame] = {}
    for exm in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C", "E4_T5C"):
        sim_cache[exm] = sim_subset_daily(sup, panel, exm)
        print(f"  {exm}: {len(sim_cache[exm])} trades ({time.time()-t0:.1f}s)")

    # Helper masks on any simulated df (joined with sup shape flags via index or recomputed)
    # Attach wash shape flags to sup first
    sup["w1_3"] = sup["t1_ret"] <= -0.03
    sup["w1_4"] = sup["t1_ret"] <= -0.04
    sup["w1_5"] = sup["t1_ret"] <= -0.05
    sup["w2_fade"] = (sup["t1_high_ret"] - sup["t1_ret"] >= 0.06) & (sup["t1_ret"] < 0.0)
    sup["w3_deep"] = (sup["t1_ret"] <= -0.03) & ((sup["t1_open_ret"] <= -0.03) | (sup["t1_consec_down"] >= 2))
    sup["w_union"] = sup["w1_3"] | sup["w2_fade"]
    sup["t1_high_gap"] = sup["t1_high_ret"] - sup["t1_ret"]

    # Map (buy_date, code6) -> wash flags
    wmap = sup.set_index(["date", "code6"])[["w1_3", "w1_4", "w1_5", "w2_fade", "w3_deep", "w_union", "t1_consec_down", "t1_high_gap"]].to_dict("index")
    for exm, sdf in sim_cache.items():
        keys = list(zip(sdf["buy_date"], sdf["code6"]))
        for kcol in ("w1_3", "w1_4", "w1_5", "w2_fade", "w3_deep", "w_union"):
            sdf[kcol] = [bool(wmap[k][kcol]) for k in keys]

    # Define systematic grid of clean strategies (zero overfitting)
    specs: list[tuple[str, str, Any]] = []

    # 1) ds_zt 4-bucket anatomy (Entry_A [0%, +3.5%], A14, w1_3, above_ma20)
    base_e = lambda d: d["a14_pass"] & d["w1_3"] & d["t0_open_ret"].between(0.0, 0.035)
    specs.extend([
        ("G1_ds1_All_0_35_E1", "E1_ZT", lambda d: base_e(d) & (d["t1_ds_zt"] == 1)),
        ("G1_ds1_ExSHigh_0_35_E1", "E1_ZT", lambda d: base_e(d) & (d["t1_ds_zt"] == 1) & (~d["ov_univ_shigh_d1"]) & (~d["ov_s5_trig"])),
        ("G1_ds2_3_0_35_E1", "E1_ZT", lambda d: base_e(d) & d["t1_ds_zt"].between(2, 3)),
        ("G1_ds4_10_0_35_E1", "E1_ZT", lambda d: base_e(d) & d["t1_ds_zt"].between(4, 10)),
        ("G1_ds11_45_0_35_E1", "E1_ZT", lambda d: base_e(d) & d["t1_ds_zt"].between(11, 45)),
        ("G1_ds2_45_0_35_E1", "E1_ZT", lambda d: base_e(d) & d["t1_ds_zt"].between(2, 45)),
        ("G1_ds2_5_0_35_E1", "E1_ZT", lambda d: base_e(d) & d["t1_ds_zt"].between(2, 5)),
    ])

    # 2) Open-ret grid (plus negative control [-7%, -2%]) on tight ds_zt [1,3] & [2,5] & [2,10] (w_union & above_ma20 & amt>=10)
    for ds_tag, ds_lo, ds_hi in [("ds1_3", 1, 3), ("ds2_5", 2, 5), ("ds2_10", 2, 10), ("ds1_5", 1, 5)]:
        for op_tag, olo, ohi in [("Op_Neg7_m2", -0.07, -0.02), ("Op_m05_25", -0.005, 0.025), ("Op_0_35", 0.0, 0.035), ("Op_05_50", 0.005, 0.050), ("Op_10_55", 0.010, 0.055)]:
            for exm in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C"):
                specs.append((
                    f"G2_{ds_tag}_MA20_A10_{op_tag}_{exm}", exm,
                    lambda d, dl=ds_lo, dh=ds_hi, ol=olo, oh=ohi: d["a14_pass"] & d["w_union"] & d["above_ma20"] & (d["t1_amt_yi"] >= 10.0) & d["t1_ds_zt"].between(dl, dh) & d["t0_open_ret"].between(ol, oh),
                ))

    # 3) Factor dimensions on tight D1..D5 & D2..D10 (Entry_A [0%, +3.5%], A14, w_union)
    for ds_tag, ds_lo, ds_hi in [("ds1_3", 1, 3), ("ds2_5", 2, 5), ("ds2_10", 2, 10)]:
        for f_tag, f_fn in [
            ("Base", lambda d: pd.Series(True, index=d.index)),
            ("MA20", lambda d: d["above_ma20"]),
            ("MA10", lambda d: d["above_ma10"]),
            ("W2_Fade", lambda d: d["w2_fade"]),
            ("W3_Deep", lambda d: d["w3_deep"]),
            ("W1_4pct", lambda d: d["w1_4"]),
            ("Amt10_Lasa20", lambda d: (d["t1_amt_yi"] >= 10.0) & (d["t1_lhb_lasa_pct"] < 20.0)),
            ("Amt15_YzAnc", lambda d: (d["t1_amt_yi"] >= 15.0) & d["t1_yz_anchor_15d"]),
            ("Amt10_MA20_YzAnc", lambda d: (d["t1_amt_yi"] >= 10.0) & d["above_ma20"] & d["t1_yz_anchor_15d"] & (d["t1_lhb_lasa_pct"] < 20.0)),
            ("AbnCtrl_0_15", lambda d: d["t1_min_abn_space"].between(0.001, 15.0)),
            ("Mkt_GE17T", lambda d: d["t1_mkt_t"] >= 1.7),
            ("Mkt_13_17T", lambda d: d["t1_mkt_t"].between(1.3, 1.7)),
            ("Pure_ExSHigh_ExAbn", lambda d: (~d["ov_s5_trig"]) & (~d["ov_univ_shigh_d1"]) & (~d["ov_abn12"]) & (~d["ov_c3_a14"]) & (~d["ov_m5b_a14"])),
        ]:
            specs.append((
                f"G3_{ds_tag}_{f_tag}_E1", "E1_ZT",
                lambda d, dl=ds_lo, dh=ds_hi, fn=f_fn: d["a14_pass"] & d["w_union"] & d["t1_ds_zt"].between(dl, dh) & d["t0_open_ret"].between(0.0, 0.035) & fn(d),
            ))

    # 4) Compare E4_T5C on best candidates too
    specs.append(("G4_ds1_5_MA20_Amt10_0_35_E4T5", "E4_T5C", lambda d: d["a14_pass"] & d["w_union"] & d["above_ma20"] & (d["t1_amt_yi"] >= 10.0) & d["t1_ds_zt"].between(1, 5) & d["t0_open_ret"].between(0.0, 0.035)))
    specs.append(("G4_ds2_5_MA20_Amt10_0_35_E4T5", "E4_T5C", lambda d: d["a14_pass"] & d["w_union"] & d["above_ma20"] & (d["t1_amt_yi"] >= 10.0) & d["t1_ds_zt"].between(2, 5) & d["t0_open_ret"].between(0.0, 0.035)))

    rows_mat = []
    for sid, exm, mfn in specs:
        sdf = sim_cache[exm]
        sub = sdf[mfn(sdf)].copy()
        ov_s5 = round(float(sub["ov_s5_trig"].mean() * 100.0), 1) if len(sub) else 0.0
        ov_sh = round(float(sub["ov_univ_shigh_d1"].mean() * 100.0), 1) if len(sub) else 0.0
        ov_abn = round(float((sub["ov_abn12"] | sub["ov_c3_a14"] | sub["ov_m5b_a14"]).mean() * 100.0), 1) if len(sub) else 0.0
        rec: dict[str, Any] = {"strat_id": sid, "exit_mode": exm, "ov_s5%": ov_s5, "ov_shigh%": ov_sh, "ov_abn_all%": ov_abn}
        for wnm, lo, hi in [("ALL_5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
            st = w2e.eval_window_2c(sub, cal, c3_ret, lo, hi, n_slots=1, run_rand=False)
            for k in ("pool_n", "exec_n", "wr%", "dew80%", "avg80%", "nav_80x", "nav_120x", "nav_150x", "mdd_80%", "exTop1_80x", "exTop3_80x"):
                rec[f"{wnm}_{k}"] = st[k]
        rows_mat.append(rec)

    mat = pd.DataFrame(rows_mat)
    mat.to_csv(W2C_DIR / "_cache_daily_scan.csv", index=False)

    print("\n=== G1: ds_zt 4-BUCKET ANATOMY (w1_3, A14, Open [0%,+3.5%], E1_ZT, 1-slot) ===")
    g1 = mat[mat["strat_id"].str.startswith("G1_")]
    print(g1[["strat_id", "ALL_5Y_pool_n", "ALL_5Y_wr%", "ALL_5Y_dew80%", "ALL_5Y_nav_120x", "P1a_nav_120x", "P2_nav_120x", "P3_nav_120x", "P4_nav_120x", "E25_26_nav_120x", "ov_shigh%"]].to_string(index=False))

    print("\n=== TOP 20 BY E25_26_nav_120x (pool_n>=15) ===")
    top = mat[mat["E25_26_pool_n"] >= 15].sort_values("E25_26_nav_120x", ascending=False).head(20)
    print(top[["strat_id", "E25_26_pool_n", "E25_26_exec_n", "E25_26_wr%", "E25_26_dew80%", "E25_26_nav_80x", "E25_26_nav_120x", "E25_26_exTop1_80x", "P1a_nav_120x", "P2_nav_120x", "P3_nav_120x", "P4_nav_120x", "ov_shigh%", "ov_abn_all%"]].to_string(index=False))

    print("\n=== NEGATIVE CONTROL (Open [-7%, -2%]) vs OPEN [0%, +3.5%] ===")
    g2 = mat[mat["strat_id"].str.contains("G2_ds2_5.*_E1_ZT|G2_ds1_5.*_E1_ZT")].sort_values("strat_id")
    print(g2[["strat_id", "E25_26_pool_n", "E25_26_wr%", "E25_26_dew80%", "E25_26_nav_120x", "P1a_nav_120x", "P2_nav_120x", "P3_nav_120x"]].to_string(index=False))

    print(f"\n[02_mine_washout_daily DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
