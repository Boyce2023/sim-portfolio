#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Round 8: Capacity, Liquidity Floors (50M-200M), 25-100bps Friction Matrix & Real 14:55 5m/1m Audit (IS+VAL)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux2 import build_aux_panel
from _hub_loader import CACHE_DIR, SIM, WORK_DIR, build_core_panel
from _scorecard_14f import compute_scorecard_and_regime
from _sim_engine import build_sell_masks, simulate_basket_mtm, summarize_daily_returns

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
PARQ_5M = SIM / "data/all_strategies_5m_complete_pit.parquet"
QMT_1M = SIM / "data/qmt_1y_1m_bars_202512_202611.parquet"
BS_CACHE = CACHE_DIR / "r8_baostock_5m_is_val.parquet"


def _bs_code(c6: str) -> str:
    return f"sh.{c6}" if c6.startswith(("6", "9")) else f"sz.{c6}"


def run_round8() -> None:
    t0 = time.time()
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=True)
    sm = build_sell_masks(d)
    dates = d["dates"]
    i0 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_is_end = int(np.searchsorted(dates, "2023-12-31", side="right") - 1)
    i_val_end = int(np.searchsorted(dates, "2025-06-30", side="right") - 1)

    # Strictly <= i_val_end (VAULT >= 2025-07-01 UNTOUCHED!)
    sr = compute_scorecard_and_regime(d, a, max_ti=i_val_end, min_amt=5e7)
    score, elig = sr["score"], sr["elig"]
    dip_ab = (sr["mkt_ew3"] < -0.012) | (sr["mkt_ew5"] < -0.020)

    # 1. Full friction matrix (25, 35, 50, 80, 100 bps) on Primary & Secondary
    specs = [
        ("Primary_Buf_K10_R40_m3_M5", "buffer", 5, 10, 40, 3, 5),
        ("Secondary_Tr_H3_K10", "tranche", 3, 10, 0, 3, 3),
    ]
    fric_rows = []
    trades_map: dict[str, pd.DataFrame] = {}
    for snm, md, hd, kp, bfr, mnh, mxh in specs:
        for bps in (25, 35, 50, 80, 100):
            r_v = simulate_basket_mtm(d, sm, score, elig, i0, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=float(bps), allow_buy=dip_ab, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True, record_trades=(bps == 25))
            if bps == 25:
                trades_map[snm] = r_v["trades_df"]
            sv = summarize_daily_returns(r_v["dates"], r_v["dr"], d["csi300_c"][i0 : i_val_end + 1], ("IS_20_23", "VAL_EX924"), r_v["daily_to"])
            fric_rows.append({
                "spec": snm, "bps": bps,
                "is_cagr": sv["IS_20_23"]["cagr_pct"], "is_mdd": sv["IS_20_23"]["mdd_pct"], "is_sh": sv["IS_20_23"]["sharpe"],
                "val_cagr": sv["VAL_EX924"]["cagr_pct"], "val_mdd": sv["VAL_EX924"]["mdd_pct"], "val_sh": sv["VAL_EX924"]["sharpe"],
            })
    df_fric = pd.DataFrame(fric_rows)
    print("\n=== ROUND 8.1: FRICTION STRESS MATRIX (25 - 100 bps, IS & VAL_EX924) ===")
    print(df_fric.to_string(index=False))

    # 2. Liquidity floor curve (30M, 50M, 80M, 100M, 200M)
    liq_rows = []
    for min_a, lbl in [(3e7, "30M"), (5e7, "50M"), (8e7, "80M"), (1e8, "100M"), (2e8, "200M")]:
        sr_l = compute_scorecard_and_regime(d, a, max_ti=i_val_end, min_amt=min_a)
        dip_l = (sr_l["mkt_ew3"] < -0.012) | (sr_l["mkt_ew5"] < -0.020)
        for snm, md, hd, kp, bfr, mnh, mxh in specs:
            r25 = simulate_basket_mtm(d, sm, sr_l["score"], sr_l["elig"], i0, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=25.0, allow_buy=dip_l, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True)
            r50 = simulate_basket_mtm(d, sm, sr_l["score"], sr_l["elig"], i0, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=50.0, allow_buy=dip_l, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True)
            s25 = summarize_daily_returns(r25["dates"], r25["dr"], d["csi300_c"][i0 : i_val_end + 1], ("IS_20_23", "VAL_EX924"), r25["daily_to"])
            s50 = summarize_daily_returns(r50["dates"], r50["dr"], d["csi300_c"][i0 : i_val_end + 1], ("IS_20_23", "VAL_EX924"), r50["daily_to"])
            liq_rows.append({
                "spec": snm, "min_amt": lbl,
                "is_c25": s25["IS_20_23"]["cagr_pct"], "is_c50": s50["IS_20_23"]["cagr_pct"], "is_sh25": s25["IS_20_23"]["sharpe"],
                "val_c25": s25["VAL_EX924"]["cagr_pct"], "val_c50": s50["VAL_EX924"]["cagr_pct"], "val_sh25": s25["VAL_EX924"]["sharpe"],
            })
    df_liq = pd.DataFrame(liq_rows)
    print("\n=== ROUND 8.2: LIQUIDITY FLOOR SENSITIVITY (30M - 200M) ===")
    print(df_liq.to_string(index=False))

    # 3. Trade-level liquidity & capacity profile
    tr_p = trades_map["Primary_Buf_K10_R40_m3_M5"].copy()
    tr_p["amt_yi"] = d["amt"][tr_p["ent_ti"].to_numpy(int), tr_p["j"].to_numpy(int)] / 1e8
    tr_p["fmv_yi"] = d["float_mv"][tr_p["ent_ti"].to_numpy(int), tr_p["j"].to_numpy(int)]
    cap_stats = {
        "n_trades_is_val": int(len(tr_p)),
        "amt_yi_p10": round(float(tr_p["amt_yi"].quantile(0.10)), 3),
        "amt_yi_p25": round(float(tr_p["amt_yi"].quantile(0.25)), 3),
        "amt_yi_med": round(float(tr_p["amt_yi"].median()), 3),
        "amt_yi_mean": round(float(tr_p["amt_yi"].mean()), 3),
        "fmv_yi_med": round(float(tr_p["fmv_yi"].median()), 2),
        # At 1% daily volume participation per slot (10 slots), capacity = 10 * 0.01 * p25_amt_yi
        "est_capacity_yi_1pct_p25": round(float(10.0 * 0.01 * tr_p["amt_yi"].quantile(0.25)), 2),
        "est_capacity_yi_2pct_med": round(float(10.0 * 0.02 * tr_p["amt_yi"].median()), 2),
    }
    print("\n=== ROUND 8.3: LIQUIDITY & CAPACITY PROFILE (Primary IS+VAL) ===")
    print(json.dumps(cap_stats, indent=2))

    # 4. Real 14:55 vs 15:00 5m & 1m Intraday Audit (strictly <= 2025-06-30 for trades!)
    m5 = pd.read_parquet(PARQ_5M, filters=[("date", "<=", "2025-06-30")], columns=["c6", "date", "hhmm_int", "close"])
    p5 = m5[m5["hhmm_int"].isin([1455, 1500])].pivot_table(index=["c6", "date"], columns="hhmm_int", values="close").dropna()
    tr_p["in_slip_bps"] = np.nan
    tr_p["out_slip_bps"] = np.nan
    # Match against local 5m parquet first
    for idx_r, r in tr_p.iterrows():
        c6, ed, xd = str(r.code), str(r.entry_date), str(r.exit_date)
        if (c6, ed) in p5.index:
            tr_p.at[idx_r, "in_slip_bps"] = (float(p5.loc[(c6, ed), 1455]) / float(p5.loc[(c6, ed), 1500]) - 1.0) * 1e4
        if (c6, xd) in p5.index:
            tr_p.at[idx_r, "out_slip_bps"] = (float(p5.loc[(c6, xd), 1455]) / float(p5.loc[(c6, xd), 1500]) - 1.0) * 1e4

    # Also sample 120 trades across IS & VAL via Baostock 5m for independent direct verification
    if BS_CACHE.exists():
        bs_df = pd.read_parquet(BS_CACHE)
    else:
        samp = tr_p.iloc[:: max(1, len(tr_p) // 120)].copy()
        lg = bs.login()
        rows_b = []
        if lg.error_code == "0":
            for r in samp.itertuples(index=False):
                rs = bs.query_history_k_data_plus(_bs_code(str(r.code)), "date,time,close", start_date=str(r.entry_date), end_date=str(r.exit_date), frequency="5", adjustflag="3")
                while rs.error_code == "0" and rs.next():
                    rw = rs.get_row_data()
                    hh = rw[1][8:12]
                    if hh in ("1455", "1500"):
                        rows_b.append((str(r.code), str(rw[0]), int(hh), float(rw[2])))
            bs.logout()
        bs_df = pd.DataFrame(rows_b, columns=["c6", "date", "hhmm", "close"])
        bs_df.to_parquet(BS_CACHE, index=False)

    bs_piv = bs_df.drop_duplicates(["c6", "date", "hhmm"]).pivot(index=["c6", "date"], columns="hhmm", values="close").dropna() if not bs_df.empty else pd.DataFrame()
    bs_in, bs_out, bs_diff = [], [], []
    for r in tr_p.itertuples(index=False):
        k_in, k_out = (str(r.code), str(r.entry_date)), (str(r.code), str(r.exit_date))
        if not bs_piv.empty and k_in in bs_piv.index and k_out in bs_piv.index:
            c55_in, c00_in = float(bs_piv.loc[k_in, 1455]), float(bs_piv.loc[k_in, 1500])
            c55_ex, c00_ex = float(bs_piv.loc[k_out, 1455]), float(bs_piv.loc[k_out, 1500])
            bs_in.append((c55_in / c00_in - 1.0) * 1e4)
            bs_out.append((c55_ex / c00_ex - 1.0) * 1e4)
            # 14:55->14:55 gross return vs 15:00->15:00 gross return (adjusting by qfq ratio!)
            q_rat = float(d["qfq"][int(r.ent_ti), int(r.j)]) / float(d["qfq"][int(r.ex_ti), int(r.j)])
            ret_55 = (c55_ex * q_rat) / c55_in - 1.0
            ret_00 = (c00_ex * q_rat) / c00_in - 1.0
            bs_diff.append((ret_55 - ret_00) * 1e4)

    # Generic QMT 1m microstructure (14:55 vs 15:00 across market stocks)
    qmt = pd.read_parquet(QMT_1M, columns=["c6", "dt", "hhmm", "close"])
    qp = qmt[qmt["hhmm"].isin([1455, 1500])].pivot_table(index=["c6", "dt"], columns="hhmm", values="close").dropna()
    q_diff = (qp[1455] / qp[1500] - 1.0) * 1e4

    micro_1455 = {
        "local_5m_matched_entries": int(tr_p["in_slip_bps"].notna().sum()),
        "local_5m_in_1455_vs_1500_med_bps": round(float(tr_p["in_slip_bps"].median()), 2) if tr_p["in_slip_bps"].notna().any() else None,
        "local_5m_in_1455_vs_1500_mean_bps": round(float(tr_p["in_slip_bps"].mean()), 2) if tr_p["in_slip_bps"].notna().any() else None,
        "local_5m_out_1455_vs_1500_mean_bps": round(float(tr_p["out_slip_bps"].mean()), 2) if tr_p["out_slip_bps"].notna().any() else None,
        "baostock_5m_sample_pairs": int(len(bs_diff)),
        "bs_in_1455_vs_1500_mean_bps": round(float(np.mean(bs_in)), 2) if bs_in else None,
        "bs_out_1455_vs_1500_mean_bps": round(float(np.mean(bs_out)), 2) if bs_out else None,
        "bs_roundtrip_1455_minus_1500_mean_bps": round(float(np.mean(bs_diff)), 2) if bs_diff else None,
        "bs_roundtrip_1455_minus_1500_med_bps": round(float(np.median(bs_diff)), 2) if bs_diff else None,
        "qmt_1y_1m_generic_n_stockdays": int(len(q_diff)),
        "qmt_1m_1455_vs_1500_med_bps": round(float(q_diff.median()), 2),
        "qmt_1m_1455_vs_1500_p90_abs_bps": round(float(q_diff.abs().quantile(0.90)), 2),
    }
    print("\n=== ROUND 8.4: REAL 14:55 vs 15:00 EXECUTION AUDIT ===")
    print(json.dumps(micro_1455, indent=2))

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 8]
    ledger["rounds"].append({
        "round": 8,
        "name": "Capacity, Liquidity Floors, 25-100bps Friction Matrix & 14:55 5m/1m Microstructure Audit",
        "friction_matrix": df_fric.to_dict("records"),
        "liquidity_floors": df_liq.to_dict("records"),
        "capacity_profile": cap_stats,
        "microstructure_1455": micro_1455,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R8 Done in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    run_round8()
