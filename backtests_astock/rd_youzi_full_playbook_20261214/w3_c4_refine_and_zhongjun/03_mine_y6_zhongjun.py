#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_mine_y6_zhongjun.py — Y6: Large-cap trend core pullback to MA5/MA10 + next-day open rebound."""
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


def pre_sim_y6(y6: pd.DataFrame, panel: dict[str, dict[str, Any]], exm: str) -> pd.DataFrame:
    rows = []
    for r in y6.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk:
            continue
        res = yc.sim_trade_y(stk, r.date, float(r.open), exm, 0.0080)
        if not res["ok"]:
            continue
        rows.append({
            "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
            "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
            "score": float(r.t1_amt_20d_mean if np.isfinite(r.t1_amt_20d_mean) else 0.0),
            "t1_amt20": float(r.t1_amt_20d_mean or 0.0), "t1_amt_yi": float(r.t1_amt_yi or 0.0),
            "t1_ret": float(r.t1_ret), "t0_open_ret": float(r.open_ret),
            "t1_ret20": float(r.t1_ret_20d or 0.0), "t1_zt20": int(r.t1_zt_cnt_20d or 0),
            "t1_stk20": int(r.t1_max_stk_20d or 0), "t1_real_turn": float(r.t1_real_turn or 0.0),
            "t1_c_ma5": float(r.t1_adj_close / r.t1_ma5_adj) if r.t1_ma5_adj else 9.0,
            "t1_l_ma10": float(r.t1_adj_low / r.t1_ma10_adj) if r.t1_ma10_adj else 9.0,
            "t1_c_ma10": float(r.t1_adj_close / r.t1_ma10_adj) if r.t1_ma10_adj else 9.0,
            "t1_c_ma20": float(r.t1_adj_close / r.t1_ma20_adj) if r.t1_ma20_adj else 0.0,
            "a14_pass": bool(r.a14_pass), "t1_yz": bool(r.t1_yz_anchor_15d),
            "t1_lasa": float(r.t1_lhb_1d_lasa_pct or 0.0),
            "t1_mkt_t": float(r.t1_mkt_t or 0.0), "t1_mkt_max_lb": float(r.t1_mkt_max_lb or 0.0),
            "has_5m": bool(r.has_5m),
            "ov_s5": bool(r.ov_S5_0), "ov_c30": bool(r.ov_Core30_full), "ov_d20": bool(r.ov_duli20cm_full),
            "ov_l52": bool(r.ov_L5_2), "ov_m5b": bool(r.ov_m5b_a14),
        })
    return pd.DataFrame(rows)


def audit_y6_5m(y6: pd.DataFrame, panel: dict[str, dict[str, Any]], cal: list[str], c3_ret: dict[str, float]) -> None:
    sub = y6[(y6["mkt"] != "20cm") & (y6["t1_amt_20d_mean"] >= 15.0) & (y6["t1_ret"] <= -0.03) & (y6["t1_adj_close"] >= y6["t1_ma20_adj"]) & ((y6["t1_zt_cnt_20d"] >= 1) | (y6["t1_ret_20d"] >= 0.25)) & y6["open_ret"].between(0.0, 0.04)].copy()
    print(f"\n=== Y6 (10cm, Amt20>=15, Open[0,4%]) 5m BIAS AUDIT: total={len(sub)}, has_5m={int(sub['has_5m'].sum())} ({sub['has_5m'].mean()*100:.1f}%) ===")
    for hv in (True, False):
        ss = sub[sub["has_5m"] == hv]
        rs = [yc.sim_trade_y(panel[r.code6], r.date, float(r.open), "E1_ZT", 0.0080)["net_ret_080"] for r in ss.itertuples(index=False) if r.code6 in panel]
        print(f"  has_5m={str(hv):5s}: n={len(rs):4d} | E1_ZT wr={np.mean(np.array(rs)>0)*100:.1f}% avg={np.mean(rs)*100:+.2f}%")
    need_p, opm, clm = set(), {}, {}
    for r in sub.itertuples(index=False):
        stk = panel.get(r.code6)
        b0 = stk["d2i"].get(r.date) if stk else None
        if b0 is None: continue
        for off in range(0, 8):
            if b0 + off < len(stk["dates"]):
                dk = stk["dates"][b0 + off]
                need_p.add((r.code6, dk)); opm[(r.code6, dk)] = float(stk["open"][b0 + off]); clm[(r.code6, dk)] = float(stk["close"][b0 + off])
    bars_5m = w2c.load_verified_5m_bars(need_p, opm, clm)
    same = {k: [] for k in ("E1_ZT", "E2_Youzi5m", "E3_Fast5m", "E_T1C", "E_MA5")}
    for r in sub.itertuples(index=False):
        stk = panel.get(r.code6)
        b0 = stk["d2i"].get(r.date) if stk else None
        if b0 is None or b0 + 1 >= len(stk["dates"]): continue
        kx = b0 + 1
        if stk["is_zt"][b0]:
            while kx < len(stk["dates"]) - 1 and (kx - b0) < 8 and stk["is_zt"][kx] and (not stk["close_at_dt"][kx]): kx += 1
        if (r.code6, stk["dates"][kx]) not in bars_5m: continue
        for exm in same:
            res = w2s.sim_trade_5m(stk, bars_5m, r.code6, r.date, float(r.open), exm, 0.0080) if exm in ("E2_Youzi5m", "E3_Fast5m") else yc.sim_trade_y(stk, r.date, float(r.open), exm, 0.0080)
            if res["ok"]:
                same[exm].append({"code6": r.code6, "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"], "score": float(r.t1_amt_20d_mean)})
    out = []
    for exm, lst in same.items():
        dfx = pd.DataFrame(lst)
        s5 = yc.eval_window_y(dfx, cal, c3_ret, "2021-11-01", "2026-12-11", 1, False)
        s2 = yc.eval_window_y(dfx, cal, c3_ret, "2025-01-01", "2026-12-11", 1, False)
        out.append({"exit": exm, "5Y_n": s5["pool_n"], "5Y_wr%": s5["wr%"], "5Y_avg120%": s5["avg120%"], "5Y_120x": s5["nav_120x"], "E25_26_n": s2["pool_n"], "E25_26_wr%": s2["wr%"], "E25_26_avg120%": s2["avg120%"], "E25_26_120x": s2["nav_120x"]})
    pd.DataFrame(out).to_csv(W3R_DIR / "_cache_y6_5m_same_sample.csv", index=False)
    print(f"=== Y6 SAME-SAMPLE 5m EXIT DELTA (exact n={len(same['E1_ZT'])}) ===")
    print(pd.DataFrame(out).to_string(index=False))


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    y6 = pd.read_parquet(W3R_DIR / "_cache_y6_panel.parquet")
    panel = yc.load_panel_y(W3R_DIR / "_cache_y6_daily_panel.parquet")
    audit_y6_5m(y6, panel, cal, c3_ret)

    sim_e = {exm: pre_sim_y6(y6, panel, exm) for exm in ("E1_ZT", "E_T1C", "E_T2C", "E4_T3C", "E_MA5")}
    base_core = lambda d: (d["t1_amt20"] >= 15.0) & ((d["t1_zt20"] >= 1) | (d["t1_ret20"] >= 0.25)) & (d["t1_ret"] <= -0.03) & (d["t1_c_ma20"] >= 1.0) & d["t0_open_ret"].between(0.0, 0.04)

    specs = [
        ("Y6_10cm_A15_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A15_BelowMA5_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_c_ma5"] <= 1.0)),
        ("Y6_10cm_A15_AboveMA20_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm")),
        ("Y6_10cm_A20_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_amt20"] >= 20.0) & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A20_BelowMA5_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_amt20"] >= 20.0) & (d["t1_c_ma5"] <= 1.0)),
        ("Y6_10cm_A15_ZT2_TouchMA10_E1", "E1_ZT", 1, lambda d: (d["mkt"] != "20cm") & (d["t1_amt20"] >= 15.0) & (d["t1_zt20"] >= 2) & (d["t1_ret"] <= -0.03) & (d["t1_c_ma20"] >= 1.0) & (d["t1_l_ma10"] <= 1.01) & d["t0_open_ret"].between(0.0, 0.04)),
        ("Y6_10cm_A15_A14_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01) & d["a14_pass"]),
        ("Y6_10cm_A15_Yz15_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01) & d["t1_yz"]),
        ("Y6_10cm_A15_Mkt13T_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01) & (d["t1_mkt_t"] >= 1.3)),
        ("Y6_10cm_A15_Op05_45_TouchMA10_E1", "E1_ZT", 1, lambda d: (d["mkt"] != "20cm") & (d["t1_amt20"] >= 15.0) & ((d["t1_zt20"] >= 1) | (d["t1_ret20"] >= 0.25)) & (d["t1_ret"] <= -0.03) & (d["t1_c_ma20"] >= 1.0) & (d["t1_l_ma10"] <= 1.01) & d["t0_open_ret"].between(0.005, 0.045)),
        ("Y6_10cm_A15_W4_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_ret"] <= -0.04) & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A15_TouchMA10_2s_E1", "E1_ZT", 2, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A15_TouchMA10_E_T1C", "E_T1C", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A15_TouchMA10_E_T2C", "E_T2C", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A15_TouchMA10_E4_T3C", "E4_T3C", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_A15_TouchMA10_E_MA5", "E_MA5", 1, lambda d: base_core(d) & (d["mkt"] != "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_20cm_A15_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] == "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_20cm_A15_BelowMA5_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["mkt"] == "20cm") & (d["t1_c_ma5"] <= 1.0)),
        ("Y6_20cm_A15_TouchMA10_E_T1C", "E_T1C", 1, lambda d: base_core(d) & (d["mkt"] == "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_20cm_A15_TouchMA10_E_MA5", "E_MA5", 1, lambda d: base_core(d) & (d["mkt"] == "20cm") & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_20cm_A15_W4_Mkt17T_E_MA5", "E_MA5", 2, lambda d: (d["mkt"] == "20cm") & (d["t1_amt20"] >= 15.0) & ((d["t1_zt20"] >= 1) | (d["t1_ret20"] >= 0.25)) & (d["t1_ret"] <= -0.04) & (d["t1_c_ma20"] >= 1.0) & (d["t1_l_ma10"] <= 1.01) & (d["t1_mkt_t"] >= 1.7) & d["t0_open_ret"].between(0.0, 0.04)),
        ("Y6_All_A20_TouchMA10_E1", "E1_ZT", 1, lambda d: base_core(d) & (d["t1_amt20"] >= 20.0) & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_All_A20_TouchMA10_E_MA5", "E_MA5", 1, lambda d: base_core(d) & (d["t1_amt20"] >= 20.0) & (d["t1_l_ma10"] <= 1.01)),
        ("Y6_10cm_NegCtrl_Op_Neg7_m2", "E1_ZT", 1, lambda d: (d["mkt"] != "20cm") & (d["t1_amt20"] >= 15.0) & ((d["t1_zt20"] >= 1) | (d["t1_ret20"] >= 0.25)) & (d["t1_ret"] <= -0.03) & (d["t1_c_ma20"] >= 1.0) & (d["t1_l_ma10"] <= 1.01) & d["t0_open_ret"].between(-0.07, -0.02)),
    ]

    rows = []
    for sid, exm, ns, fn in specs:
        sdf = sim_e[exm]
        sub = sdf[fn(sdf)].copy()
        n_s = max(len(sub), 1)
        rec: dict[str, Any] = {
            "strat_id": sid, "exit_mode": exm, "n_slots": ns,
            "ov_s5%": round(float(sub["ov_s5"].sum() / n_s * 100), 1),
            "ov_c30%": round(float(sub["ov_c30"].sum() / n_s * 100), 1),
            "ov_d20%": round(float(sub["ov_d20"].sum() / n_s * 100), 1),
            "ov_l52%": round(float(sub["ov_l52"].sum() / n_s * 100), 1),
            "ov_m5b%": round(float(sub["ov_m5b"].sum() / n_s * 100), 1),
        }
        for wnm, lo, hi in yc.WINDOWS_5P:
            st = yc.eval_window_y(sub, cal, c3_ret, lo, hi, n_slots=ns, run_rand=False)
            for k in ("pool_n", "exec_n", "wr%", "dew80%", "nav_120x", "nav_150x", "mdd_120%", "exTop3_120x", "exTop3_150x"):
                rec[f"{wnm}_{k}"] = st[k]
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(W3R_DIR / "_cache_y6_scan.csv", index=False)
    cols = ["strat_id", "ALL_5Y_pool_n", "ALL_5Y_dew80%", "ALL_5Y_nav_120x", "P1a_Pre924_nav_120x", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x", "E25_26_pool_n", "E25_26_dew80%", "E25_26_nav_120x", "E25_26_exTop3_120x", "ov_s5%", "ov_c30%", "ov_l52%"]
    print("=== Y6 ZHONGJUN TREND WASHOUT SCAN ===")
    print(out[cols].to_string(index=False))
    print(f"[03_mine_y6_zhongjun DONE in {time.time()-t0:.1f}s]")

if __name__ == "__main__":
    main()
