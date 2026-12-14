#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_y5_c4_refine.py — Y5: C4_ds2_5 ecology/trend/chip/abn-space/sort refinement + 5m delta."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from typing import Any
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np, pandas as pd

W3R_DIR = Path(__file__).resolve().parent
if str(W3R_DIR) not in sys.path:
    sys.path.insert(0, str(W3R_DIR))
import _y_common as yc
import _w2c_common as w2c
import _w2c_sim as w2s


def sim_y5(y5: pd.DataFrame, panel: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in y5.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk:
            continue
        res = yc.sim_trade_y(stk, r.date, float(r.open), "E1_ZT", 0.0080)
        if not res["ok"]:
            continue
        gr = float(res["gross_ret"])
        rows.append({
            "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
            "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "gross_ret": gr, "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
            "score": float(r.t1_amt_yi if np.isfinite(r.t1_amt_yi) else 0.0),
            "t1_ds_zt": int(r.t1_ds_zt), "t1_max_stk": float(r.t1_max_stk_45d or 0.0),
            "t0_open_ret": float(r.open_ret), "t1_amt_yi": float(r.t1_amt_yi or 0.0),
            "t1_real_turn": float(r.t1_real_turn or 0.0), "amt_vs_ma5": float(r.amt_vs_ma5 or 1.0),
            "above_ma10": bool(r.above_ma10), "above_ma20": bool(r.above_ma20),
            "t1_lasa": float(r.t1_lhb_1d_lasa_pct or 0.0), "t1_yz": bool(r.t1_yz_anchor_15d),
            "t1_min_abn": float(r.t1_min_abn_space), "t1_mkt_max_lb": float(r.t1_mkt_max_lb or 0.0),
            "t1_zt_cnt": float(r.t1_zt_cnt or 0.0), "t1_dt_cnt": float(r.t1_dt_cnt or 0.0),
            "t1_lb_prem": float(r.t1_lb_prem if np.isfinite(r.t1_lb_prem) else -99.0),
            "t1_lb_promo": float(r.t1_lb_promo if np.isfinite(r.t1_lb_promo) else -99.0),
            "t1_adv_pct": float(r.t1_adv_pct or 50.0), "t1_mkt_t": float(r.t1_mkt_t or 0.0),
            "has_5m": bool(r.has_5m),
            "ov_s5": bool(r.ov_S5_0), "ov_c30": bool(r.ov_Core30_full), "ov_d20": bool(r.ov_duli20cm_full),
            "ov_l52": bool(r.ov_L5_2), "ov_abn": bool(r.ov_abn12 or r.ov_c3_a14 or r.ov_m5b_a14),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    y5 = pd.read_parquet(W3R_DIR / "_cache_y5_panel.parquet")
    panel = yc.load_panel_y(yc.W2C_DIR / "_cache_daily_panel.parquet")
    df = sim_y5(y5, panel)

    c4_b = lambda d: d["t1_ds_zt"].between(2, 5) & d["t0_open_ret"].between(0.005, 0.050)
    specs = [
        ("Y5_Base_C4_ds2_5_2s", 2, None, None, c4_b),
        ("Y5_Base_C4_ds2_5_1s", 1, None, None, c4_b),
        ("Y5_D1_MaxLB4_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_mkt_max_lb"] >= 4)),
        ("Y5_D1_MaxLB5_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_mkt_max_lb"] >= 5)),
        ("Y5_D1_MaxLB6_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_mkt_max_lb"] >= 6)),
        ("Y5_D1_ZTCnt40_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_zt_cnt"] >= 40)),
        ("Y5_D1_ZTCnt50_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_zt_cnt"] >= 50)),
        ("Y5_D1_ZTCnt60_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_zt_cnt"] >= 60)),
        ("Y5_D1_LBPrem0_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lb_prem"] >= 0.0)),
        ("Y5_D1_LBPrem1_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lb_prem"] >= 1.0)),
        ("Y5_D1_LBPrem2_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lb_prem"] >= 2.0)),
        ("Y5_D1_LBPromo25_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lb_promo"] >= 25.0)),
        ("Y5_D1_DTCnt15_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_dt_cnt"] <= 15)),
        ("Y5_D1_DTCnt20_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_dt_cnt"] <= 20)),
        ("Y5_D1_Eco_LB4_DT20_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_mkt_max_lb"] >= 4) & (d["t1_dt_cnt"] <= 20)),
        ("Y5_D1_Eco_ZT45_DT15_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_zt_cnt"] >= 45) & (d["t1_dt_cnt"] <= 15)),
        ("Y5_D1_Eco_Prem0_DT20_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lb_prem"] >= 0.0) & (d["t1_dt_cnt"] <= 20)),
        ("Y5_D2_MA10_2s", 2, None, None, lambda d: c4_b(d) & d["above_ma10"]),
        ("Y5_D2_MA20_2s", 2, None, None, lambda d: c4_b(d) & d["above_ma20"]),
        ("Y5_D3_Shrink10_2s", 2, None, None, lambda d: c4_b(d) & (d["amt_vs_ma5"] <= 1.0)),
        ("Y5_D3_Shrink085_2s", 2, None, None, lambda d: c4_b(d) & (d["amt_vs_ma5"] <= 0.85)),
        ("Y5_D3_Expand10_2s", 2, None, None, lambda d: c4_b(d) & (d["amt_vs_ma5"] >= 1.0)),
        ("Y5_D3_NoLasa20_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lasa"] < 20.0)),
        ("Y5_D3_YzAnc15_2s", 2, None, None, lambda d: c4_b(d) & d["t1_yz"]),
        ("Y5_D4_AbnSp2_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_min_abn"] > 2.0)),
        ("Y5_D4_AbnSp3_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_min_abn"] > 3.0)),
        ("Y5_D4_AbnSp5_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_min_abn"] > 5.0)),
        ("Y5_D5_SortStkDesc_2s", 2, ["buy_date", "buy_hhmm", "t1_max_stk", "t1_amt_yi", "code6"], [True, True, False, False, True], c4_b),
        ("Y5_D5_SortOpenDesc_2s", 2, ["buy_date", "buy_hhmm", "t0_open_ret", "code6"], [True, True, False, True], c4_b),
        ("Y5_D5_SortTurnDesc_2s", 2, ["buy_date", "buy_hhmm", "t1_real_turn", "code6"], [True, True, False, True], c4_b),
        ("Y5_Combo_EcoLB4DT20_MA20_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_mkt_max_lb"] >= 4) & (d["t1_dt_cnt"] <= 20) & d["above_ma20"]),
        ("Y5_Combo_EcoZT45DT15_MA20_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_zt_cnt"] >= 45) & (d["t1_dt_cnt"] <= 15) & d["above_ma20"]),
        ("Y5_Combo_EcoPrem0DT20_Abn2_2s", 2, None, None, lambda d: c4_b(d) & (d["t1_lb_prem"] >= 0.0) & (d["t1_dt_cnt"] <= 20) & (d["t1_min_abn"] > 2.0)),
        ("Y5_Combo_Shrink10_MA20_2s", 2, None, None, lambda d: c4_b(d) & (d["amt_vs_ma5"] <= 1.0) & d["above_ma20"]),
    ]
    rows = []
    for sid, ns, sc, asc, fn in specs:
        sub = df[fn(df)].copy()
        rec: dict[str, Any] = {"strat_id": sid, "n_slots": ns, "ov_s5%": round(float(sub["ov_s5"].mean()*100), 1) if len(sub) else 0.0, "ov_abn%": round(float(sub["ov_abn"].mean()*100), 1) if len(sub) else 0.0}
        for wnm, lo, hi in yc.WINDOWS_5P:
            st = yc.eval_window_y(sub, cal, c3_ret, lo, hi, n_slots=ns, run_rand=False, sort_cols=sc, asc=asc)
            for k in ("pool_n", "exec_n", "wr%", "dew80%", "nav_120x", "nav_150x", "mdd_120%", "exTop3_120x", "exTop3_150x"):
                rec[f"{wnm}_{k}"] = st[k]
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(W3R_DIR / "_cache_y5_scan.csv", index=False)
    cols = ["strat_id", "ALL_5Y_pool_n", "ALL_5Y_nav_120x", "P1a_Pre924_nav_120x", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x", "E25_26_pool_n", "E25_26_nav_120x", "E25_26_mdd_120%", "E25_26_exTop3_120x", "E25_26_exTop3_150x"]
    print("=== Y5 C4_ds2_5 REFINEMENT SCAN ===")
    print(out[cols].to_string(index=False))
    print(f"[02_mine_y5_c4_refine DONE in {time.time()-t0:.1f}s]")

if __name__ == "__main__":
    main()
