#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02b_y9_y10_deep_check.py — Deep anti-false-negative & 5m same-sample audit on Y9 and Y10."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from importlib import import_module
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

W6_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(W6_DIR))
import _y9_common as y9c
import _y_common as yc
import _w2c_common as w2c
import _w2c_sim as w2s

def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    panel = yc.load_panel_y(W6_DIR / "_cache_y9_y10_daily_panel.parquet")
    y9_raw = pd.read_parquet(W6_DIR / "_cache_y9_panel.parquet")
    y10_raw = pd.read_parquet(W6_DIR / "_cache_y10_panel.parquet")
    m2 = import_module("02_mine_y9_y10")
    d9 = m2.pre_sim(y9_raw, panel, "E1_ZT")
    d9t = m2.pre_sim(y9_raw, panel, "E_T1C")
    d10 = m2.pre_sim(y10_raw, panel, "E1_ZT")
    d10t = m2.pre_sim(y10_raw, panel, "E_T1C")

    extra = [
        # Y9 extra angles: gap==1 only, 1-slot, 20cm, turnover>=20, shrink+promo, no-A14
        ("Y9_10cm_P3_g1_A10_Opm1_4_T1C_1s", "E_T1C", 1, d9t, lambda d: d["a14_pass"]&(d["mkt"]!="20cm")&(d["t1_n_prev_stk"]>=3)&(d["t1_n_gap"]==1)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(-0.01,0.04)),
        ("Y9_10cm_P4_g1_2_A10_Opm1_4_T1C_1s", "E_T1C", 1, d9t, lambda d: d["a14_pass"]&(d["mkt"]!="20cm")&(d["t1_n_prev_stk"]>=4)&d["t1_n_gap"].between(1,2)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(-0.01,0.04)),
        ("Y9_10cm_P3_g1_3_Shrk_Pr20_T1C_2s", "E_T1C", 2, d9t, lambda d: d["a14_pass"]&(d["mkt"]!="20cm")&(d["t1_n_prev_stk"]>=3)&d["t1_n_gap"].between(1,3)&d["t1_n_brk_shrink"]&(d["t1_lb_promo"]>=20)&(d["t1_amt_yi"]>=5)&d["t0_open_ret"].between(0.0,0.05)),
        ("Y9_10cm_P3_g1_3_Turn20_T1C_2s", "E_T1C", 2, d9t, lambda d: d["a14_pass"]&(d["mkt"]!="20cm")&(d["t1_n_prev_stk"]>=3)&d["t1_n_gap"].between(1,3)&(d["t1_real_turn"]>=20)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.0,0.05)),
        ("Y9_10cm_P2_g1_3_NoA14_Op1_6_T1C_2s", "E_T1C", 2, d9t, lambda d: (d["mkt"]!="20cm")&(d["t1_n_prev_stk"]>=2)&d["t1_n_gap"].between(1,3)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.01,0.06)),
        ("Y9_20cm_P2_g1_3_A5_Op1_6_E1_2s", "E1_ZT", 2, d9, lambda d: d["a14_pass"]&(d["mkt"]=="20cm")&(d["t1_n_prev_stk"]>=2)&d["t1_n_gap"].between(1,3)&(d["t1_amt_yi"]>=5)&d["t0_open_ret"].between(0.01,0.06)),
        # Y10 extra angles: ZBG pure, ZBG 1s, Fade12, Fade+Mkt>=1.7T, Washout+Mkt>=1.3T/1.7T, Washout+MaxStk20>=2, No-A14
        ("Y10a_ZBG_A10_Op1_8_E1_2s", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&d["t1_hit_zt"]&(~d["t1_is_zt"])&(d["t1_ret"]<0)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.01,0.08)),
        ("Y10a_ZBG_A10_Op1_8_T1C_1s", "E_T1C", 1, d10t, lambda d: d["a14_pass"]&d["t1_hit_zt"]&(~d["t1_is_zt"])&(d["t1_ret"]<0)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.01,0.08)),
        ("Y10a_ZBG_A5_Op1_8_T1C_2s", "E_T1C", 2, d10t, lambda d: d["a14_pass"]&d["t1_hit_zt"]&(~d["t1_is_zt"])&(d["t1_ret"]<0)&(d["t1_amt_yi"]>=5)&d["t0_open_ret"].between(0.01,0.08)),
        ("Y10a_Fade12_A10_Op1_8_E1_2s", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&(d["t1_high_gap"]>=0.12)&(d["t1_ret"]<0)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.01,0.08)),
        ("Y10a_Fade10_A10_Mkt17T_Op1_8_E1_2s", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&(d["t1_high_gap"]>=0.10)&(d["t1_ret"]<0)&(d["t1_amt_yi"]>=10)&(d["t1_mkt_t"]>=1.7)&d["t0_open_ret"].between(0.01,0.08)),
        ("Y10b_ds1_5_Sh10_A10_Mkt17T_Op05_6_E1", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&d["t1_ds_zt"].between(1,5)&(d["t1_ret"]<=-0.03)&(d["t1_amt_vs_ma5"]<=1.0)&(d["t1_amt_yi"]>=10)&(d["t1_mkt_t"]>=1.7)&d["t0_open_ret"].between(0.005,0.06)),
        ("Y10b_ds1_5_Sh10_Stk2_A10_Op05_6_E1", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&d["t1_ds_zt"].between(1,5)&(d["t1_max_stk20"]>=2)&(d["t1_ret"]<=-0.03)&(d["t1_amt_vs_ma5"]<=1.0)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.005,0.06)),
        ("Y10b_ds1_5_NoSh_A10_Op05_6_Yz15_E1", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&d["t1_ds_zt"].between(1,5)&(d["t1_ret"]<=-0.03)&(d["t1_amt_yi"]>=10)&d["t1_yz"]&d["t0_open_ret"].between(0.005,0.06)),
        ("Y10b_ds1_5_W5_Sh10_A10_Op05_6_E1", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&d["t1_ds_zt"].between(1,5)&(d["t1_ret"]<=-0.05)&(d["t1_amt_vs_ma5"]<=1.0)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.005,0.06)),
        ("Y10b_ds1_3_Sh10_A10_Op05_6_PureEx_2s", "E1_ZT", 2, d10, lambda d: d["a14_pass"]&d["t1_ds_zt"].between(1,3)&(d["t1_ret"]<=-0.03)&(d["t1_amt_vs_ma5"]<=1.0)&(d["t1_amt_yi"]>=10)&d["t0_open_ret"].between(0.005,0.06)&(~(d["ov_s5"]|d["ov_d20"]|d["ov_rc1"]))),
    ]
    df_ex = m2.run_specs(extra, cal, c3_ret)
    cols = ["strat_id", "5Y_n", "5Y_wr", "5Y_120x", "P1a_120x", "P2_120x", "P3_120x", "P4_120x", "E25_26_n", "E25_26_120x", "E25_26_mdd", "E25_26_ex3", "ov_s5%", "ov_d20%", "ov_rc1%"]
    print("=== Y9 & Y10 DEEP ANTI-FALSE-NEGATIVE CHECK ===")
    print(df_ex[cols].to_string(index=False))

    # Same-sample 5m exit delta on Y9 (P3_g1_3_A5_Op1_6) and Y10b (ds1_5_Sh10_A10_Op05_6) & Y10a (ZBG_A5_Op1_8)
    for label, sub_raw in [
        ("Y9_P3_g1_3_A5_Op1_6", y9_raw[y9_raw["a14_pass"]&(y9_raw["mkt"]!="20cm")&(y9_raw["t1_n_prev_stk"]>=3)&y9_raw["t1_n_gap"].between(1,3)&(y9_raw["t1_amt_yi"]>=5)&y9_raw["open_ret"].between(0.01,0.06)]),
        ("Y10b_ds1_5_Sh10_A10", y10_raw[y10_raw["a14_pass"]&y10_raw["t1_ds_zt"].between(1,5)&(y10_raw["t1_ret"]<=-0.03)&(y10_raw["t1_amt_vs_ma5"]<=1.0)&(y10_raw["t1_amt_yi"]>=10)&y10_raw["open_ret"].between(0.005,0.06)]),
        ("Y10a_Fade10_A10_Op1_8", y10_raw[y10_raw["a14_pass"]&((y10_raw["t1_high_ret"]-y10_raw["t1_ret"])>=0.10)&(y10_raw["t1_ret"]<0)&(y10_raw["t1_amt_yi"]>=10)&y10_raw["open_ret"].between(0.01,0.08)]),
    ]:
        need_p, opm, clm = set(), {}, {}
        for r in sub_raw.itertuples(index=False):
            stk = panel.get(r.code6); b0 = stk["d2i"].get(r.date) if stk else None
            if b0 is None: continue
            for off in range(0, 8):
                if b0 + off < len(stk["dates"]):
                    dk = stk["dates"][b0 + off]; need_p.add((r.code6, dk)); opm[(r.code6, dk)] = float(stk["open"][b0 + off]); clm[(r.code6, dk)] = float(stk["close"][b0 + off])
        b5 = w2c.load_verified_5m_bars(need_p, opm, clm)
        same = {k: [] for k in ("E1_ZT", "E2_Youzi5m", "E3_Fast5m", "E_T1C")}
        for r in sub_raw.itertuples(index=False):
            stk = panel.get(r.code6); b0 = stk["d2i"].get(r.date) if stk else None
            if b0 is None or b0 + 1 >= len(stk["dates"]): continue
            kx = b0 + 1
            if stk["is_zt"][b0]:
                while kx < len(stk["dates"]) - 1 and (kx - b0) < 8 and stk["is_zt"][kx] and (not stk["close_at_dt"][kx]): kx += 1
            if (r.code6, stk["dates"][kx]) not in b5: continue
            for exm in same:
                res = w2s.sim_trade_5m(stk, b5, r.code6, r.date, float(r.open), exm, 0.0080) if exm in ("E2_Youzi5m", "E3_Fast5m") else yc.sim_trade_y(stk, r.date, float(r.open), exm, 0.0080)
                if res["ok"]: same[exm].append({"code6": r.code6, "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"], "score": float(r.t1_amt_yi)})
        print(f"\n=== 5m SAME-SAMPLE DELTA: {label} (total={len(sub_raw)}, T0_5m={int(sub_raw['has_5m'].sum())}, Tk_5m={len(same['E1_ZT'])}) ===")
        for exm, lst in same.items():
            dfx = pd.DataFrame(lst)
            s5 = yc.eval_window_y(dfx, cal, c3_ret, "2021-11-01", "2026-12-11", 2, False)
            s2 = yc.eval_window_y(dfx, cal, c3_ret, "2025-01-01", "2026-12-11", 2, False)
            print(f"  {exm:10s}: 5Y(n={s5['pool_n']}) avg120={s5['avg120%']:+.2f}% 120x={s5['nav_120x']:.3f} | E25_26(n={s2['pool_n']}) avg120={s2['avg120%']:+.2f}% 120x={s2['nav_120x']:.3f}")
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
