#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02b_y5_plateau_and_y6_extra.py — Y5 Shrink+Eco neighborhood & 5m delta + Y6 mega-turnover check."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

W3R_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(W3R_DIR))
import _y_common as yc
import _w2c_common as w2c
import _w2c_sim as w2s

def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    y5_raw = pd.read_parquet(W3R_DIR / "_cache_y5_panel.parquet")
    p5 = yc.load_panel_y(yc.W2C_DIR / "_cache_daily_panel.parquet")
    from importlib import import_module
    m2 = import_module("02_mine_y5_c4_refine")
    df5 = m2.sim_y5(y5_raw, p5)

    # Y5 Shrink + Eco neighborhood plateau
    plat = []
    for ds_hi in (4, 5):
        for olo, ohi, ot in [(0.0, 0.045, "0_45"), (0.005, 0.050, "05_50"), (0.005, 0.055, "05_55")]:
            for sh_max, sht in [(0.90, "Sh09"), (1.00, "Sh10"), (1.10, "Sh11"), (99.0, "NoSh")]:
                for pr_min, prt in [(0.0, "NoPr"), (20.0, "Pr20"), (25.0, "Pr25"), (30.0, "Pr30")]:
                    if sh_max > 50 and pr_min == 0: continue
                    m = df5["t1_ds_zt"].between(2, ds_hi) & df5["t0_open_ret"].between(olo, ohi) & (df5["amt_vs_ma5"] <= sh_max) & (df5["t1_lb_promo"] >= pr_min)
                    sub = df5[m].copy()
                    rec = {"id": f"ds2_{ds_hi}_Op{ot}_{sht}_{prt}"}
                    for wnm, lo, hi in [("5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
                        st = yc.eval_window_y(sub, cal, c3_ret, lo, hi, n_slots=2, run_rand=False)
                        rec[f"{wnm}_n"] = st["pool_n"]; rec[f"{wnm}_120x"] = st["nav_120x"]; rec[f"{wnm}_mdd"] = st["mdd_120%"]; rec[f"{wnm}_ex3"] = st["exTop3_120x"]
                    plat.append(rec)
    pdf = pd.DataFrame(plat)
    pdf.to_csv(W3R_DIR / "_cache_y5_plateau.csv", index=False)
    print("=== Y5 SHRINK + LBPROMO PLATEAU (E25_26_n >= 40, sorted by E25_26_120x) ===")
    print(pdf[pdf["E25_26_n"] >= 40].sort_values("E25_26_120x", ascending=False).head(20)[["id", "5Y_n", "5Y_120x", "P1a_120x", "P2_120x", "P3_120x", "P4_120x", "E25_26_n", "E25_26_120x", "E25_26_mdd", "E25_26_ex3"]].to_string(index=False))

    # Y5 same-sample 5m delta on C4_ds2_5 and Shrink10
    c4_sub = y5_raw[y5_raw["t1_ds_zt"].between(2, 5) & y5_raw["open_ret"].between(0.005, 0.050)].copy()
    need_p, opm, clm = set(), {}, {}
    for r in c4_sub.itertuples(index=False):
        stk = p5.get(r.code6); b0 = stk["d2i"].get(r.date) if stk else None
        if b0 is None: continue
        for off in range(0, 8):
            if b0 + off < len(stk["dates"]):
                dk = stk["dates"][b0 + off]; need_p.add((r.code6, dk)); opm[(r.code6, dk)] = float(stk["open"][b0 + off]); clm[(r.code6, dk)] = float(stk["close"][b0 + off])
    bars_5m = w2c.load_verified_5m_bars(need_p, opm, clm)
    print(f"\n=== Y5 C4_ds2_5 5m BIAS & SAME-SAMPLE EXIT (total={len(c4_sub)}, has_5m_T0={int(c4_sub['has_5m'].sum())}) ===")
    for tag, msub in [("C4_ds2_5_All", c4_sub), ("C4_ds2_5_Shrink10", c4_sub[c4_sub["amt_vs_ma5"] <= 1.0])]:
        same = {k: [] for k in ("E1_ZT", "E2_Youzi5m", "E3_Fast5m")}
        for r in msub.itertuples(index=False):
            stk = p5.get(r.code6); b0 = stk["d2i"].get(r.date) if stk else None
            if b0 is None or b0 + 1 >= len(stk["dates"]): continue
            kx = b0 + 1
            if stk["is_zt"][b0]:
                while kx < len(stk["dates"]) - 1 and (kx - b0) < 8 and stk["is_zt"][kx] and (not stk["close_at_dt"][kx]): kx += 1
            if (r.code6, stk["dates"][kx]) not in bars_5m: continue
            for exm in same:
                res = w2s.sim_trade_5m(stk, bars_5m, r.code6, r.date, float(r.open), exm, 0.0080) if exm != "E1_ZT" else yc.sim_trade_y(stk, r.date, float(r.open), exm, 0.0080)
                if res["ok"]: same[exm].append({"code6": r.code6, "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"], "score": float(r.t1_amt_yi)})
        for exm, lst in same.items():
            dfx = pd.DataFrame(lst)
            s5 = yc.eval_window_y(dfx, cal, c3_ret, "2021-11-01", "2026-12-11", 2, False)
            s2 = yc.eval_window_y(dfx, cal, c3_ret, "2025-01-01", "2026-12-11", 2, False)
            print(f"  {tag:18s} {exm:10s}: 5Y(n={s5['pool_n']}) avg120={s5['avg120%']:+.2f}% 120x={s5['nav_120x']:.3f} | E25_26(n={s2['pool_n']}) avg120={s2['avg120%']:+.2f}% 120x={s2['nav_120x']:.3f} mdd={s2['mdd_120%']:.1f}%")

    # Y6 extra mega-turnover & 30yi/50yi check
    y6_raw = pd.read_parquet(W3R_DIR / "_cache_y6_panel.parquet")
    p6 = yc.load_panel_y(W3R_DIR / "_cache_y6_daily_panel.parquet")
    from importlib import import_module as im
    m3 = im("03_mine_y6_zhongjun")
    d6 = m3.pre_sim_y6(y6_raw, p6, "E1_ZT")
    d6m = m3.pre_sim_y6(y6_raw, p6, "E_MA5")
    print("\n=== Y6 EXTRA ANTI-FALSE-NEGATIVE MEGA-TURNOVER CHECK ===")
    for nm, src, fn in [
        ("10cm_A30_T20_TouchMA10_E1", d6, lambda d: (d["mkt"]!="20cm")&(d["t1_amt_yi"]>=30)&(d["t1_real_turn"]>=20)&(d["t1_c_ma20"]>=1)&(d["t1_l_ma10"]<=1.01)&d["t0_open_ret"].between(0,0.045)),
        ("10cm_A50_T25_TouchMA10_E1", d6, lambda d: (d["mkt"]!="20cm")&(d["t1_amt_yi"]>=50)&(d["t1_real_turn"]>=25)&(d["t1_c_ma20"]>=1)&(d["t1_l_ma10"]<=1.01)&d["t0_open_ret"].between(0,0.045)),
        ("10cm_A30_T20_Stk2_Op1_5_E1", d6, lambda d: (d["mkt"]!="20cm")&(d["t1_amt_yi"]>=30)&(d["t1_real_turn"]>=20)&(d["t1_stk20"]>=2)&(d["t1_c_ma20"]>=1)&d["t0_open_ret"].between(0.01,0.05)),
        ("All_A30_T20_Stk2_MA5", d6m, lambda d: (d["t1_amt_yi"]>=30)&(d["t1_real_turn"]>=20)&(d["t1_stk20"]>=2)&(d["t1_c_ma20"]>=1)&d["t0_open_ret"].between(0,0.045)),
        ("All_A30_T25_Yz_Op1_5_E1", d6, lambda d: (d["t1_amt_yi"]>=30)&(d["t1_real_turn"]>=25)&d["t1_yz"]&(d["t1_c_ma20"]>=1)&d["t0_open_ret"].between(0.01,0.05)),
    ]:
        sub = src[fn(src)]
        s5 = yc.eval_window_y(sub, cal, c3_ret, "2021-11-01", "2026-12-11", 1, False)
        s2 = yc.eval_window_y(sub, cal, c3_ret, "2025-01-01", "2026-12-11", 1, False)
        print(f"  {nm:28s}: 5Y n={s5['pool_n']:3d} dew80={s5['dew80%']:+.2f}% 120x={s5['nav_120x']:.3f} | E25_26 n={s2['pool_n']:3d} dew80={s2['dew80%']:+.2f}% 120x={s2['nav_120x']:.3f}")
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
