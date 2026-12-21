#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_backtest_pit_youzi_rankers.py — Full 2Y PIT youzi rankers, composites, splits, and perturbations."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import numpy as np
import pandas as pd
from _w2_data_loader import load_market_ctx
from _w2_step2_helpers import build_signal_rows, run_selector
from _w2_step3_rankers import select_by_rule
from _w2_summary_lib import summarize_strategy

RULES_TOP1 = [
    "Y01_ZT60", "Y02_ZT120", "Y03_ZT250", "Y04_STREAK120", "Y05_WAVE_ELO",
    "L01_T0_RET", "L02_RET5D", "L03_REPACK_RET", "L04_HIGH_POS20", "L05_LOW_POS20",
    "F01_VR5D", "F02_VR20_T0", "F03_AMT_T0", "F04_RUSH5D", "F05_LHB_YZ5D",
    "B01_20CM_PRIO", "B01b_20CM_STRICT", "B02_10CM_ONLY",
    "M01_EX_MICRO", "M02_EX_MEGA", "M03_MID_SWEET", "M04_SMALL_MCAP", "M05_LARGE_MCAP",
    "C01_ZT120_T0RET", "C02_ZT120_VR5_RUSH", "C03_ELO_RET_VR5",
    "C04_ZT120_RET_EXMIC", "C05_ZT120_RET_MID", "C06_20CM_RET_ZT60",
]


def main() -> None:
    t0 = time.time()
    ctx = load_market_ctx()
    df_tape = ctx["df"]
    tape_2y = df_tape[df_tape["trade_date"] >= "2025-01-01"].copy()
    d2i, c2j, bm = ctx["d2i"], ctx["c2j"], ctx["buyable_m"]
    tape_by_dt = {}
    for sd, g in tape_2y.groupby("trade_date"):
        if sd not in d2i or d2i[sd] + 1 >= bm.shape[0]:
            continue
        ti = d2i[sd]
        keep = [c in c2j and bm[ti + 1, c2j[c]] for c in g["code6"]]
        sub = g.loc[keep].copy()
        if not sub.empty:
            tape_by_dt[sd] = sub
    l3_sets = {k: set(v) for k, v in ctx["l3_codes"].items()}

    all_rows, grp_rows, m24_rows = [], [], []
    for scope, mode in [("ZSXQ_FULL15", "Top1"), ("ALL_FULL15", "Top1"), ("C1_ZSXQ_FULL15", "Top1"), ("ZSXQ_FULL15", "Top3"), ("ALL_OPENED", "Top1")]:
        sigs = build_signal_rows(ctx, scope, mode)
        yr_cnt = {
            "2Y": len({r["trade_date"] for r in sigs}),
            "2025": len({r["trade_date"] for r in sigs if r["ym"].startswith("2025")}),
            "2026": len({r["trade_date"] for r in sigs if r["ym"].startswith("2026")}),
        }
        # Track benchmark + all Top1 rules + Top2 composites
        rule_list = [("00_TRACK_EW", None, 0)] + [(r, r, 1) for r in RULES_TOP1] + [
            ("T2_C01_ZT120_RET", "C01_ZT120_T0RET", 2),
            ("T2_C02_ZT120_VR5_RUSH", "C02_ZT120_VR5_RUSH", 2),
            ("T2_C04_EXMIC", "C04_ZT120_RET_EXMIC", 2),
            ("T2_Y02_ZT120", "Y02_ZT120", 2),
            ("T2_L01_T0_RET", "L01_T0_RET", 2),
        ]
        # Only run full 35 rules on primary scopes; run key subset on Top3/ALL_OPENED to save runtime
        if (scope, mode) not in [("ZSXQ_FULL15", "Top1"), ("C1_ZSXQ_FULL15", "Top1")]:
            keep_s = {"00_TRACK_EW", "Y01_ZT60", "Y02_ZT120", "Y05_WAVE_ELO", "L01_T0_RET", "L05_LOW_POS20",
                      "F01_VR5D", "F04_RUSH5D", "B01_20CM_PRIO", "M01_EX_MICRO", "M02_EX_MEGA", "M04_SMALL_MCAP", "M05_LARGE_MCAP",
                      "C01_ZT120_T0RET", "C02_ZT120_VR5_RUSH", "C04_ZT120_RET_EXMIC", "C05_ZT120_RET_MID", "T2_C01_ZT120_RET", "T2_C02_ZT120_VR5_RUSH"}
            rule_list = [x for x in rule_list if x[0] in keep_s]

        for label, rname, tk in rule_list:
            if rname is None:
                fn = lambda sr: ctx["l3_codes"][sr["l3_id"]]
            else:
                def fn(sr, _rn=rname, _tk=tk):
                    g = tape_by_dt.get(sr["trade_date"])
                    if g is None: return None
                    sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
                    return select_by_rule(sub, _rn, top_k=_tk)
            recs, _ = run_selector(ctx, sigs, fn)
            for row in summarize_strategy(f"{scope}_{mode}|{label}", recs, yr_cnt):
                row["scope"] = scope; row["mode"] = mode; row["strat"] = label
                all_rows.append(row)
            if scope == "ZSXQ_FULL15" and mode == "Top1" and recs:
                df_r = pd.DataFrame(recs)
                for grp, gd in df_r.groupby("group"):
                    for hz in ("max15", "d5", "live"):
                        v = gd[np.isfinite(gd[f"{hz}_r0"])]
                        if v.empty: continue
                        ex = (v[f"{hz}_r0"] - v[f"trk_{hz}_r0"]).mean()
                        grp_rows.append({"strat": label, "group": grp, "horizon": hz, "n": len(v),
                                         "mean_0": round(float(v[f"{hz}_r0"].mean()), 2),
                                         "trk_0": round(float(v[f"trk_{hz}_r0"].mean()), 2),
                                         "ex_trk_pp": round(float(ex), 2)})
                if label in ("Y02_ZT120", "L01_T0_RET", "F01_VR5D", "B01_20CM_PRIO", "M01_EX_MICRO", "M04_SMALL_MCAP", "M05_LARGE_MCAP", "C01_ZT120_T0RET", "C02_ZT120_VR5_RUSH", "C04_ZT120_RET_EXMIC", "T2_C02_ZT120_VR5_RUSH"):
                    for ym, yd in df_r.groupby("ym"):
                        m24_rows.append({"strat": label, "ym": ym, "n": len(yd),
                                         "m15_0": round(float(yd["max15_r0"].mean()), 2), "trk_m15_0": round(float(yd["trk_max15_r0"].mean()), 2),
                                         "d5_0": round(float(yd["d5_r0"].mean()), 2), "trk_d5_0": round(float(yd["trk_d5_r0"].mean()), 2),
                                         "live_0": round(float(yd["live_r0"].mean()), 2), "trk_live_0": round(float(yd["trk_live_r0"].mean()), 2)})

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(CUR / "w2_task3_youzi_rankers_summary.csv", index=False)
    pd.DataFrame(grp_rows).to_csv(CUR / "w2_sector_group_split.csv", index=False)
    pd.DataFrame(m24_rows).to_csv(CUR / "w2_24m_monthly_consistency.csv", index=False)
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s] rows={len(out_df)}")
    sub = out_df[(out_df["scope"]=="ZSXQ_FULL15") & (out_df["mode"]=="Top1") & (out_df["year"]=="2Y") & (out_df["bps"]==120) & (out_df["horizon"]=="max15")]
    print(sub.sort_values("ex_trk", ascending=False)[["strat","n_days","wr","mean","med","ex_trk","ex_hs","m_beat","m_tot"]].to_string(index=False))


if __name__ == "__main__":
    main()
