#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round6b_is_deep.py — Strictly IS (2020-08-24..2023-12-31) deeper check of:
1) Why 2020H2..2021Q1 had a -45% MDD (market breadth zt_tot, zt2plus, mkt_amt_vs_20d, mew_5d, cooldown after stop-loss)
2) Combinatorial 1-2 physical market regime switches in IS ONLY.
ZERO VAL/VAULT ACCESS!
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
    sub85["days_listed"] = d["days_listed"][sub85["ti"].to_numpy(int), sub85["j"].to_numpy(int)]

    # Print 2020-08..2021-04 S1 trades with details
    sf = -1
    early_rows = []
    for r in sub85[sub85["date"] <= "2021-05-15"].sort_values(["buy_ti", "sc_w2_14f_pro", "amt_t_yi"], ascending=[True, False, False]).itertuples(index=False):
        if r.buy_ti >= sf:
            sf = int(r.r4_X_TP15_D7STALL_ex) + 1
            nr = (1.0 + float(r.r4_X_TP15_D7STALL_ret)) * 0.997 - 1.0
            early_rows.append({
                "date": r.date, "code": r.code, "sc": r.sc_w2_14f_pro, "net%": round(nr * 100, 2),
                "rsn": r.r4_X_TP15_D7STALL_rsn, "d_list": int(r.days_listed),
                "pk_1w": int(r.d1_one_word_cnt_20), "zt_tot": int(r.d8_mkt_zt_tot_t),
                "zt2p": int(r.d8_mkt_zt2plus_cnt), "mamt": round(float(r.d8_mkt_amt_vs_20d), 2),
                "mew5": round(float(r.d8_mkt_ew_ret_5d) * 100, 2), "zb": round(float(r.d8_mkt_zhaban_rate_t), 2),
                "hr10": round(float(r.d5_hr10_t), 2), "mhr": round(float(r.d5_min_hr10_wave), 2),
            })
    print("=== 2020-08 .. 2021-05 S1 Trades (W2_14F_Pro >= 85) ===")
    print(pd.DataFrame(early_rows).to_string(index=False))

    # Test clean single/dual market-regime gates in IS (no overfit micro-cuts)
    pds = {
        "IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"],
        "Y2020H2": IS_SUBPERIODS["Y2020H2"], "Y2021": IS_SUBPERIODS["Y2021"],
        "Y2022": IS_SUBPERIODS["Y2022"], "Y2023": IS_SUBPERIODS["Y2023"],
    }
    gates = {
        "G0_NONE": lambda f: pd.Series(True, index=f.index),
        "G1_ZTTOT_GE35": lambda f: f["d8_mkt_zt_tot_t"] >= 35,
        "G2_ZTTOT_GE40": lambda f: f["d8_mkt_zt_tot_t"] >= 40,
        "G3_ZT2P_GE5": lambda f: f["d8_mkt_zt2plus_cnt"] >= 5,
        "G4_ZT2P_GE6": lambda f: f["d8_mkt_zt2plus_cnt"] >= 6,
        "G5_MAMT_GE080": lambda f: f["d8_mkt_amt_vs_20d"] >= 0.80,
        "G6_MAMT_GE085": lambda f: f["d8_mkt_amt_vs_20d"] >= 0.85,
        "G7_MEW5_GT_NEG3": lambda f: f["d8_mkt_ew_ret_5d"] > -0.03,
        "G8_ZB_LT36": lambda f: f["d8_mkt_zhaban_rate_t"] < 0.36,
        "G9_MEW5_AND_ZTTOT35": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zt_tot_t"] >= 35),
        "G10_MEW5_AND_ZB36": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zhaban_rate_t"] < 0.36),
        "G11_ZTTOT40_AND_ZB36": lambda f: (f["d8_mkt_zt_tot_t"] >= 40) & (f["d8_mkt_zhaban_rate_t"] < 0.36),
        "G12_ZT2P6_AND_ZB36": lambda f: (f["d8_mkt_zt2plus_cnt"] >= 6) & (f["d8_mkt_zhaban_rate_t"] < 0.36),
        "G13_MEW5_ZB36_ZTTOT35": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zhaban_rate_t"] < 0.36) & (f["d8_mkt_zt_tot_t"] >= 35),
        "G14_MEW5_MAMT80_ZB36": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_amt_vs_20d"] >= 0.80) & (f["d8_mkt_zhaban_rate_t"] < 0.36),
        "G15_DLIST_GE180": lambda f: pd.Series(d["days_listed"][f["ti"].to_numpy(int), f["j"].to_numpy(int)] >= 180, index=f.index),
        "G16_MEW5_ZB36_DLIST180": lambda f: (f["d8_mkt_ew_ret_5d"] > -0.03) & (f["d8_mkt_zhaban_rate_t"] < 0.36) & (d["days_listed"][f["ti"].to_numpy(int), f["j"].to_numpy(int)] >= 180),
        "G17_NO_REENTER_AFTER_STOP": None,  # special stateful test: skip candidate if same code stopped out within past 10d
    }

    for thr, rc, ec in [
        (85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        (85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        (83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
    ]:
        base = is_10[is_10["sc_w2_14f_pro"] >= thr].copy()
        rows = []
        for nm, fn in gates.items():
            if fn is None:
                # stateful cooldown: do not buy code if previous Wave-2 trade in last 10 trading days on that code exited via STOP_3DLOW
                keep = []
                last_stop = {}
                for row in base.sort_values("buy_ti").itertuples(index=False):
                    bti = int(row.buy_ti)
                    if bti - last_stop.get(row.code, -999) <= 10:
                        keep.append(False)
                    else:
                        keep.append(True)
                    rsn = getattr(row, rc.replace("_ret", "_rsn"))
                    if "STOP" in str(rsn):
                        ex = int(getattr(row, ec))
                        last_stop[row.code] = ex
                sub = base.sort_values("buy_ti")[keep]
            else:
                sub = base[fn(base)]
            ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, pds, costs_bps=(30,))
            c20 = ev["IS_20_23"]["costs"]["30bps"]
            c21 = ev["IS_21_23"]["costs"]["30bps"]
            s20, s21 = c20["s1"], c21["s1"]
            mdd = max(s20["mdd_pct"], 1.0)
            cal20 = round(((s20["mult"] ** (1 / 3.35) - 1.0) * 100.0) / mdd, 2) if s20["mult"] > 1 else 0.0
            y_str = "/".join(f"{ev[yk]['costs']['30bps']['s1']['mult']:.2f}" if ev[yk].get("days", 0) > 0 else "1.00" for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023"))
            rows.append({
                "gate": nm, "cand": len(sub), "ew20": c20["ew_mult"], "n": s20["n"],
                "wr%": s20["wr_pct"], "plr": s20["plr"], "mdd%": s20["mdd_pct"], "cal20": cal20,
                "s1_20": s20["mult"], "ex3_20": s20["ex3_mult"], "s1_21": s21["mult"], "ex3_21": s21["ex3_mult"],
                "y20/21/22/23": y_str,
            })
        print(f"\n=== ROUND 6B GATES IN IS (thr>={thr}, {rc[3:-4]}, 30bps) ===")
        print(pd.DataFrame(rows).sort_values(["cal20", "s1_20"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()