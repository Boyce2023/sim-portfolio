#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7_is_scorecard_and_exit_forge.py — STRICT IS ONLY (<= 2023-12-31)!
VAL & VAULT are physically excluded here so zero VAL leakage occurs during vector/exit forging.
1. Check year-by-year (2020-21, 2022, 2023) conditional consistency of cross-strategy & alt vectors inside W2>=75 & G16.
2. Forge clean Fractional-Ladder & ZT-Ride Exits (e.g., 30% @ +7..8%, 70% @ +18..22%/ZT) in IS.
3. Build & test clean Cross-Strategy Scorecard (`W2_500VEC`) + Orthogonal Gates vs `W2_14F_Pro` in IS.
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    # STRICT IS ONLY!
    df_is = df[df["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del df
    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["days_listed_hub"] = d["days_listed"][df_is["ti_hub"].to_numpy(), df_is["j_hub"].to_numpy()]
    df_is["sc_w2"], comp = compute_w2_14f_pro(df_is)
    for c in comp.columns:
        df_is[f"w2_{c}"] = comp[c]

    g16 = (df_is["d8_mkt_ew_ret_5d"] > -0.03) & (df_is["d8_mkt_zhaban_rate_t"] < 0.36)
    base_m = (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180) & (df_is["true_veto_eod"] == 0)
    sub70 = df_is[base_m & g16 & (df_is["sc_w2"] >= 70)].copy().reset_index(drop=True)
    print(f"[IS W2>=70 & G16 pool] n={len(sub70)}, W2>=80: {(sub70['sc_w2']>=80).sum()}, W2>=85: {(sub70['sc_w2']>=85).sum()}")

    # Part 1: Test High-WR + High-Mult Fractional Exit Variants on W2>=85 in IS
    exit_specs = [
        ("BASE_TP15D7", "X_TP_STALL_15_7", None),
        ("BE7_TP15D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
        ("BE7_TP15D7", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.01, "stall_day": 7}),
        ("BE7_TP16D7", "X_BE_WIN_RIDE", {"tp": 0.16, "arm_h": 0.07, "be_floor": 1.005, "stall_day": 7}),
        ("SPL_w30_7_16_D6", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.30, "be_floor": 1.00, "stall_day": 6}),
        ("SPL_w30_7_18_D7", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.18, "w1": 0.30, "be_floor": 0.995, "stall_day": 7}),
        ("SPL_w30_8_18_D6", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.30, "be_floor": 1.00, "stall_day": 6}),
        ("SPL_w25_7_18_D7", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.18, "w1": 0.25, "be_floor": 0.995, "stall_day": 7}),
        ("SPL_w40_7_18_D6", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.18, "w1": 0.40, "be_floor": 1.00, "stall_day": 6}),
        ("SPL_w50_8_18_D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.50, "be_floor": 1.01, "stall_day": 5}),
        ("ZTU_10_25_D6", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.10, "tp_zt": 0.25, "stall_day": 6}),
        ("ZTU_12_25_D7", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.12, "tp_zt": 0.25, "stall_day": 7}),
    ]
    sub70 = simulate_exits_batch(sh, sub70, exit_specs, is_eod=True)

    print("\n=== PART 1: Exit Matrix on W2>=85 (IS) + EW on W2>=75 ===")
    sub85 = sub70[sub70["sc_w2"] >= 85].copy()
    sub75 = sub70[sub70["sc_w2"] >= 75].copy()
    for pfx, _, _ in exit_specs:
        ev = eval_d15_modern(sub85, f"{pfx}_ret", f"{pfx}_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        s2 = ev["IS_20_23"]["costs"]["30bps"]["s2"]
        r75 = (1.0 + sub75[f"{pfx}_ret"].dropna()) * 0.997 - 1.0
        print(f"  {pfx:17s} | S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x mdd={s1['mdd_pct']:4.1f}% | S2={s2['mult']:5.2f}x | EW75 wr={(r75>0).mean()*100:4.1f}% m={r75.mean()*100:+4.2f}%")

    # Part 2: Check 3-period IS consistency of ONLY strict 606 PIT factors CONDITIONED inside W2>=75 & G16!
    print("\n=== PART 2: Conditional Factor Census inside W2>=75 & G16 (3-yr IS consistency on TP15D7 & SPL_w30_7_18_D7) ===")
    fmeta = json.loads((CACHE_DIR / "factor_meta_600.json").read_text(encoding="utf-8"))
    # Exclude alt_gb_read/cmt_ratio due to coverage drift
    cand_cols = [c for c in fmeta.keys() if c in sub75.columns and c not in ("alt_gb_read_cs_pct", "alt_gb_cmt_ratio") and not c.startswith("t1o_")]

    y15 = (1.0 + sub75["BASE_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y_spl = (1.0 + sub75["SPL_w30_7_18_D7_ret"].to_numpy(float)) * 0.997 - 1.0
    yr = sub75["date"].str[:4].to_numpy()
    m1, m2, m3 = (yr <= "2021"), (yr == "2022"), (yr == "2023")

    rows = []
    for col in cand_cols:
        x = sub75[col].to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y15) & np.isfinite(y_spl)
        if ok.sum() < 120 or np.nanstd(x[ok]) < 1e-8:
            continue
        ic15 = float(spearmanr(x[ok], y15[ok]).statistic)
        ic_sp = float(spearmanr(x[ok], y_spl[ok]).statistic)
        if abs(ic15) < 0.06 and abs(ic_sp) < 0.06:
            continue
        ic_y = []
        for ym in (m1, m2, m3):
            ok_y = ok & ym
            ic_y.append(float(spearmanr(x[ok_y], y15[ok_y]).statistic) if ok_y.sum() >= 25 and np.nanstd(x[ok_y]) > 1e-8 else 0.0)
        sign = 1 if ic15 >= 0 else -1
        cons3 = sum(1 for v in ic_y if v * sign > 0)
        # Top vs Bottom quartile (directed)
        if len(np.unique(x[ok])) >= 4:
            q75, q25 = np.nanpercentile(x[ok], 75), np.nanpercentile(x[ok], 25)
            hi = ok & (x >= q75) if sign > 0 else ok & (x <= q25)
            lo = ok & (x <= q25) if sign > 0 else ok & (x >= q75)
            wr_diff = (float((y_spl[hi] > 0).mean()) - float((y_spl[lo] > 0).mean())) * 100.0 if hi.sum() >= 20 and lo.sum() >= 20 else 0.0
            m_diff = (float(np.mean(y15[hi])) - float(np.mean(y15[lo]))) * 100.0 if hi.sum() >= 20 and lo.sum() >= 20 else 0.0
        else:
            wr_diff, m_diff = 0.0, 0.0
        rows.append({
            "col": col, "ic15": round(ic15, 4), "ic_sp": round(ic_sp, 4), "cons3": cons3,
            "ic_20_21": round(ic_y[0], 3), "ic_22": round(ic_y[1], 3), "ic_23": round(ic_y[2], 3),
            "wr_diff_spl": round(wr_diff, 1), "mean_diff15": round(m_diff, 2),
        })
    res = pd.DataFrame(rows).sort_values(["cons3", "ic15"], key=lambda s: np.abs(s) if s.name == "ic15" else s, ascending=[False, False])
    print("Top 35 3/3-Consistent Conditional Vectors inside W2>=75:")
    print(res[res["cons3"] == 3].head(35).to_string(index=False))

    # Also test key binary/regime/mine filters on W2>=85 in IS
    print("\n=== PART 3: Clean Individual Traps / Boosters inside W2>=85 (IS, BASE_TP15D7 & SPL_w30_7_18_D6) ===")
    filters = [
        ("ALL_W2>=85", np.ones(len(sub85), dtype=bool)),
        ("ex_xq_trap", sub85["alt_xq_crowd_trap"] < 0.5),
        ("ex_clx_mine", sub85["v33_clx_mine"] < 0.5),
        ("ex_rzyezb>=0.045", sub85["d6_rzyezb_pct"].fillna(0) < 0.045),
        ("ex_fh_z>=1.2", sub85["alt_fh_heat_20d_z"].fillna(0) < 1.2),
        ("ex_d2_lsh>=0.38", sub85["d2_lsh_t"].fillna(0) < 0.38),
        ("ex_quant_sell", sub85["cs_4to5_quant_sell"].fillna(0) < 0.5),
        ("ex_neg_earn90", sub85["d7_earn_pre_neg_90d"].fillna(0) < 0.5),
        ("only_pk_open>=1", sub85["d1_pk_tot_open_cnt"].fillna(0) >= 1),
        ("only_zb3<0.36", sub85["d8_mkt_zb_3d_avg"] < 0.36),
        ("only_pb_llm_rescue", sub85["v33_llm_rescue_5d"].fillna(0) >= 0),
        ("only_v33_score>=5", sub85["v33_score_eod"].fillna(0) >= 5),
        ("ex_rzye_vs_amt>=8", sub85["d6_rzye_vs_amt"].fillna(0) < 8.0),
    ]
    for nm, fm in filters:
        ev1 = eval_d15_modern(sub85[fm], "BASE_TP15D7_ret", "BASE_TP15D7_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        ev2 = eval_d15_modern(sub85[fm], "SPL_w30_7_18_D7_ret", "SPL_w30_7_18_D7_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        a = ev1["IS_20_23"]["costs"]["30bps"]["s1"]
        b = ev2["IS_20_23"]["costs"]["30bps"]["s1"]
        print(f"  {nm:20s} | TP15D7: n={a['n']:2d} wr={a['wr_pct']:4.1f}% m={a['mean_pct']:+4.2f}% {a['mult']:5.2f}x | SPL30: n={b['n']:2d} wr={b['wr_pct']:4.1f}% m={b['mean_pct']:+4.2f}% md={b['med_pct']:+4.2f}% {b['mult']:5.2f}x")

    print(f"\n[R7 Forge Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
