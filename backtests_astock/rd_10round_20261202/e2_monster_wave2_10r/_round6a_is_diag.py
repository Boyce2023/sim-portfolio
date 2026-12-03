#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round6a_is_diag.py — Round 6A: Strictly IS (2020-08-24..2023-12-31) Market Ecology &
Regime Kill-Switch Discovery. ZERO access to VAL or VAULT!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _exits_10r import IS_SUBPERIODS, eval_d15_modern
from _modern_hub import CACHE_DIR, load_modern_hub
from _scorecard_14f import compute_w2_14f_pro


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]

    is_10 = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0) & (df["amt_t_yi"] >= 1.5)].copy()
    sc14, _ = compute_w2_14f_pro(is_10)
    is_10["sc_w2_14f_pro"] = sc14

    sub85 = is_10[is_10["sc_w2_14f_pro"] >= 85].copy()
    sub83 = is_10[is_10["sc_w2_14f_pro"] >= 83].copy()

    # 1. Inspect IS S1 MDD episode & distribution of d8 market factors on winning vs losing candidates (thr>=83)
    print(f"=== ROUND 6A: IS REGIME DIAGNOSTIC (10cm, amt>=1.5yi, >=83 n={len(sub83)}, >=85 n={len(sub85)}) ===")
    sub85["net16"] = (1.0 + sub85["r4_X_TP16_D7STALL_ret"]) * 0.997 - 1.0
    sub85["net15"] = (1.0 + sub85["r4_X_TP15_D7STALL_ret"]) * 0.997 - 1.0

    # Check market variables across >=83 pool (winning vs big-loss <=-5%)
    d8_cols = [
        "d8_mkt_ew_ret_t", "d8_mkt_ew_ret_3d", "d8_mkt_ew_ret_5d", "d8_mkt_up_ratio_t",
        "d8_mkt_zt_tot_t", "d8_mkt_dt_tot_t", "d8_mkt_zhaban_rate_t", "d8_mkt_zb_3d_avg",
        "d8_mkt_max_str_t", "d8_mkt_zt2plus_cnt", "d8_mkt_hb_bigloss_cnt",
        "d8_mkt_amt_vs_20d", "d8_csi300_r5_t", "d8_zt_premium_prev",
    ]
    print("\n--- Candidate-Level D8 Environment Cutoffs in IS (>=83, n=398, X_TP15_D7STALL 30bps) ---")
    sub83["net15"] = (1.0 + sub83["r4_X_TP15_D7STALL_ret"]) * 0.997 - 1.0
    for col in d8_cols:
        v = sub83[col].to_numpy(float)
        fin = np.isfinite(v)
        if fin.sum() < 50:
            continue
        q10, q25, q50, q75, q90 = np.nanpercentile(v, [10, 25, 50, 75, 90])
        lo_m = float(sub83.loc[v <= q25, "net15"].mean() * 100)
        hi_m = float(sub83.loc[v >= q75, "net15"].mean() * 100)
        lo90 = float(sub83.loc[v <= q10, "net15"].mean() * 100)
        hi90 = float(sub83.loc[v >= q90, "net15"].mean() * 100)
        print(f"  {col:24s} | Q10={q10:6.2f}({lo90:+5.2f}%) Q25={q25:6.2f}({lo_m:+5.2f}%) Q75={q75:6.2f}({hi_m:+5.2f}%) Q90={q90:6.2f}({hi90:+5.2f}%)")

    # Also print IS S1 trade sequence for thr=85 (X_TP15_D7STALL) around drawdowns and big winners
    s1_rows = []
    sf = -1
    for r in sub85.sort_values(["buy_ti", "sc_w2_14f_pro", "amt_t_yi"], ascending=[True, False, False]).itertuples(index=False):
        if r.buy_ti >= sf:
            sf = int(r.r4_X_TP15_D7STALL_ex) + 1
            nr = (1.0 + float(r.r4_X_TP15_D7STALL_ret)) * 0.997 - 1.0
            s1_rows.append({
                "date": r.date, "code": r.code, "sc": r.sc_w2_14f_pro, "net%": round(nr * 100, 2),
                "rsn": r.r4_X_TP15_D7STALL_rsn, "dt": int(r.d8_mkt_dt_tot_t), "zb": round(float(r.d8_mkt_zhaban_rate_t), 2),
                "hb_bl": int(r.d8_mkt_hb_bigloss_cnt), "max_s": int(r.d8_mkt_max_str_t),
                "zt_tot": int(r.d8_mkt_zt_tot_t), "zt_prem": round(float(r.d8_zt_premium_prev) * 100, 2),
                "mew3": round(float(r.d8_mkt_ew_ret_3d) * 100, 2), "csi5": round(float(r.d8_csi300_r5_t) * 100, 2),
            })
    tdf = pd.DataFrame(s1_rows)
    eq = np.cumprod(1.0 + tdf["net%"].to_numpy() / 100.0)
    pk = np.maximum.accumulate(eq)
    tdf["dd%"] = np.round((eq / pk - 1.0) * 100, 1)
    print(f"\n--- IS S1 Trades during/causing Drawdown >= 20% or Losing >= 5% (n={len(tdf)}) ---")
    print(tdf[(tdf["dd%"] <= -20.0) | (tdf["net%"] <= -5.0)].to_string(index=False))

    # 2. Test Clean Physical Market Kill-Switches in IS (NO overfit multi-clause hacks!)
    pds = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}
    switches = {
        "NONE (Base)": lambda f: pd.Series(True, index=f.index),
        "S1_DT_LT15": lambda f: f["d8_mkt_dt_tot_t"] < 15,
        "S2_DT_LT20": lambda f: f["d8_mkt_dt_tot_t"] < 20,
        "S3_ZB_LT36": lambda f: f["d8_mkt_zhaban_rate_t"] < 0.36,
        "S4_ZB_LT38": lambda f: f["d8_mkt_zhaban_rate_t"] < 0.38,
        "S5_HB_BIGLOSS_LT4": lambda f: f["d8_mkt_hb_bigloss_cnt"] < 4,
        "S6_MAXSTR_GE4": lambda f: f["d8_mkt_max_str_t"] >= 4,
        "S7_ZTPREM_GE_NEG1": lambda f: f["d8_zt_premium_prev"] >= -0.01,
        "S8_ZTPREM_GE0": lambda f: f["d8_zt_premium_prev"] >= 0.0,
        "S9_ZTTOT_GE30": lambda f: f["d8_mkt_zt_tot_t"] >= 30,
        "S10_MEW5_GT_NEG3": lambda f: f["d8_mkt_ew_ret_5d"] > -0.03,
        "S11_DT15_AND_ZB38": lambda f: (f["d8_mkt_dt_tot_t"] < 15) & (f["d8_mkt_zhaban_rate_t"] < 0.38),
        "S12_DT20_AND_ZTPREM0": lambda f: (f["d8_mkt_dt_tot_t"] < 20) & (f["d8_zt_premium_prev"] >= 0.0),
        "S13_DT20_AND_HB4": lambda f: (f["d8_mkt_dt_tot_t"] < 20) & (f["d8_mkt_hb_bigloss_cnt"] < 4),
        "S14_ICE_GUARD (dt<18 & zb<0.38 & max_s>=4)": lambda f: (f["d8_mkt_dt_tot_t"] < 18) & (f["d8_mkt_zhaban_rate_t"] < 0.38) & (f["d8_mkt_max_str_t"] >= 4),
        "S15_DT18_ZB38_HB4": lambda f: (f["d8_mkt_dt_tot_t"] < 18) & (f["d8_mkt_zhaban_rate_t"] < 0.38) & (f["d8_mkt_hb_bigloss_cnt"] < 4),
        "S16_MEW_GT_NEG15": lambda f: f["d8_mkt_ew_ret_t"] > -0.015,
        "S17_DT18_MEW_NEG15": lambda f: (f["d8_mkt_dt_tot_t"] < 18) & (f["d8_mkt_ew_ret_t"] > -0.015),
    }

    for thr, exit_nm, rc, ec in [
        (85, "X_TP15_D7STALL", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        (85, "X_TP16_D7STALL", "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        (83, "X_TP15_D7STALL", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
    ]:
        base_sub = is_10[is_10["sc_w2_14f_pro"] >= thr]
        rows = []
        for nm, fn in switches.items():
            sub = base_sub[fn(base_sub)]
            ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, {**pds, "Y2020H2": IS_SUBPERIODS["Y2020H2"], "Y2021": IS_SUBPERIODS["Y2021"], "Y2022": IS_SUBPERIODS["Y2022"], "Y2023": IS_SUBPERIODS["Y2023"]}, costs_bps=(30,))
            c20 = ev["IS_20_23"]["costs"]["30bps"]
            c21 = ev["IS_21_23"]["costs"]["30bps"]
            s20, s21 = c20["s1"], c21["s1"]
            mdd = max(s20["mdd_pct"], 1.0)
            calmar20 = round(((s20["mult"] ** (1 / 3.35) - 1.0) * 100.0) / mdd, 2) if s20["mult"] > 1 else 0.0
            y_str = "/".join(f"{ev[yk]['costs']['30bps']['s1']['mult']:.2f}" if ev[yk].get("days", 0) > 0 else "1.00" for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023"))
            rows.append({
                "switch": nm, "cand": len(sub), "ew20": c20["ew_mult"],
                "n": s20["n"], "wr%": s20["wr_pct"], "plr": s20["plr"],
                "mdd%": s20["mdd_pct"], "cal20": calmar20,
                "s1_20": s20["mult"], "ex3_20": s20["ex3_mult"], "s1_21": s21["mult"], "ex3_21": s21["ex3_mult"],
                "y_20h2/21/22/23": y_str,
            })
        print(f"\n--- Kill-Switch Sweep in IS (thr>={thr}, {exit_nm}, 30bps) ---")
        print(pd.DataFrame(rows).sort_values(["cal20", "s1_20"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()