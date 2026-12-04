#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_track1_veto_and_track4_upgrade.py — Quantify Track 1/2 Veto uplift & Track 4 Money-First+ZSXQ in DEV vs BLIND OOS."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_pit_upgrade_20261204")
sys.path.insert(0, str(OUT_DIR))
from _eval_lib import build_daily_index, load_csi300_series, batch_simulate, select_single_slot, eval_dual_epochs, audit_zero_code6_lottery


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "_cache/pit_panel_2025_2026.parquet")
    df = df[df["dt"] >= "2025-02-13"].copy()
    cal_dates = sorted(df["dt"].unique().tolist())
    c300_ret = load_csi300_series(cal_dates)
    idx_map = build_daily_index(df)

    # Daily cross-sectional 90th pct of share_pos_3d
    hyg_all = (~df["is_st"]) & (df["listed_days"] > 5) & (~df["is_yizi_open"]) & (df["open"] > 0)
    q90_3d = df.loc[hyg_all & (df["share_pos_3d"] > 0)].groupby("dt")["share_pos_3d"].transform(lambda s: s.quantile(0.90))
    df["_q90_3d"] = np.nan
    df.loc[q90_3d.index, "_q90_3d"] = q90_3d
    df["_q90_3d"] = df.groupby("dt")["_q90_3d"].transform("max").fillna(1e9)

    # Track 1/2 Unified Climax & Crowding Veto (frozen physical rule):
    # (A) Spiral-Break Climax OR (B) Extreme 3d ZSXQ Crowding after >=15% 5d surge
    spiral_break = (
        ((df["prev_ret_5d"].fillna(0) >= 0.15) | (df["prev_ret_10d"].fillna(0) >= 0.25))
        & ((df["cnt_pos"] + df["cnt_policy"]) > 0)
        & (
            ((df["prev_amt_ratio_20d"].fillna(0) >= 1.4) & ((df["prev_ret_1d"].fillna(0) < 0) | (df["prev_intraday_ret"].fillna(0) < -0.02)))
            | (df["prev_lhb_lasa_buy_pct"].fillna(0) >= 18.0)
            | (df["sw2_prev_F_spiral_break_alert"].fillna(0) >= 1.0)
        )
    )
    crowd_after_surge = (df["share_pos_3d"] >= df["_q90_3d"]) & (df["prev_ret_5d"].fillna(0) >= 0.15)
    df["veto_climax_crowd"] = spiral_break | crowd_after_surge

    # 1. Test Track 4 Money-First + ZSXQ Confirmation in 1to2 and 2to3
    print("=== TRACK 4: MONEY-FIRST + ZSXQ CONFIRMATION (1to2 & 2to3) ===")
    hyg10 = hyg_all & (~df["is_20cm"]) & (~df["prev_tox_90d"].eq(True)) & (df["prev_reg_risk_10d"].fillna(0) == 0)
    t4_res = {}
    for sn, ps, op_lo, op_hi, seal_cut in [
        ("1to2", 1, 0.01, 0.06, 1130),
        ("2to3", 2, -0.02, 0.04, 1430),
    ]:
        raw_m = hyg10 & (df["prev_streak"] == ps)
        raw_df = df.loc[raw_m, ["dt", "c6", "prev_stk_amt_mkt_bps", "prev_first_seal_hhmm", "prev_reopen_cnt",
                                "prev_amt_ratio_20d", "open_ret", "cnt_pos", "cnt_order", "cnt_price", "cnt_report",
                                "burst60_pos", "veto_climax_crowd"]].copy()
        raw_sim = batch_simulate(raw_df, idx_map, mode="zt_chain_t1", max_hold=10)
        raw_day = raw_sim.groupby("dt")["ret_030"].mean()

        mf = (
            raw_sim["open_ret"].between(op_lo, op_hi)
            & (raw_sim["prev_first_seal_hhmm"].fillna(1500) <= seal_cut)
            & (raw_sim["prev_reopen_cnt"].fillna(9) <= 1)
            & (raw_sim["prev_amt_ratio_20d"].fillna(0) >= 1.1)
        )
        # Rank tiebreak by prev_stk_amt_mkt_bps
        subsets = {
            "money_first_all": mf,
            "money_first_no_zsxq": mf & (raw_sim["cnt_pos"] == 0),
            "money_first_plus_zsxq": mf & (raw_sim["cnt_pos"] > 0),
            "money_first_plus_zsxq_noveto": mf & (raw_sim["cnt_pos"] > 0) & (~raw_sim["veto_climax_crowd"]),
            "money_first_plus_order_price": mf & ((raw_sim["cnt_order"] > 0) | (raw_sim["cnt_price"] > 0)) & (~raw_sim["veto_climax_crowd"]),
        }
        t4_res[sn] = {}
        print(f"\n--- {sn} (zt_chain_t1) ---")
        for kn, km in subsets.items():
            sub = raw_sim.loc[km].copy()
            if sub.empty:
                continue
            sub["rank_sc"] = np.where(sub["cnt_pos"] > 0, 1.0, 0.0) * 10.0 + sub["prev_stk_amt_mkt_bps"]
            sl = select_single_slot(sub, "rank_sc", "prev_stk_amt_mkt_bps")
            ev30 = eval_dual_epochs(sub, sl, raw_day, cal_dates, c300_ret, "ret_030", "mtm_030")
            ev80 = eval_dual_epochs(sub, sl, raw_day, cal_dates, c300_ret, "ret_080", "mtm_080")
            t4_res[sn][kn] = {"fee_30bps": ev30, "fee_80bps": ev80}
            d25, o26 = ev30["daily_ew"]["DEV_2025"], ev30["daily_ew"]["OOS_2026"]
            s25, s26 = ev30["slot"]["DEV_2025"], ev30["slot"]["OOS_2026"]
            print(f"  {kn:30s} | 25 ew={d25['mean_pct']:+.2f}% sel={d25['sel_alpha_pp']:+.2f}pp slot={s25['mean_pct']:+.2f}% (n={d25['n_signals']}) | 26 ew={o26['mean_pct']:+.2f}% sel={o26['sel_alpha_pp']:+.2f}pp ex3={o26['ex3_pct']} 80bps={ev80['daily_ew']['OOS_2026']['mean_pct']:+.2f}% slot={s26['mean_pct']:+.2f}% (n={o26['n_signals']})")

    # 2. Quantify Track 1/2 Veto Uplift on 10cm_1to2 & 20cm_1to2 & broad active stocks
    print("\n=== TRACK 1/2 VETO UPLIFT (Avoided Climax/Crowding Losers) ===")
    for pname, pm, hm in [
        ("10cm_1to2_t2", hyg10 & (df["prev_streak"] == 1), "t2_close"),
        ("20cm_1to2_t2", hyg_all & df["is_20cm"] & (df["prev_streak"] == 1), "t2_close"),
        ("zsxq_cat_t2", hyg_all & (df["burst60_pos"] >= 2.0) & df["open_ret"].between(-0.02, 0.05), "t2_close"),
        ("zsxq_cat_t3", hyg_all & (df["burst60_pos"] >= 2.0) & df["open_ret"].between(-0.02, 0.05), "t3_close"),
    ]:
        cand = df.loc[pm, ["dt", "c6", "veto_climax_crowd", "prev_stk_amt_mkt_bps"]].copy()
        sim = batch_simulate(cand, idx_map, mode=hm, max_hold=10)
        vetoed = sim[sim["veto_climax_crowd"]]
        clean = sim[~sim["veto_climax_crowd"]]
        for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]:
            v_sub = vetoed[(vetoed["dt"] >= lo) & (vetoed["dt"] <= hi)]
            c_sub = clean[(clean["dt"] >= lo) & (clean["dt"] <= hi)]
            v_ew = v_sub.groupby("dt")["ret_030"].mean().mean() * 100 if len(v_sub) else None
            c_ew = c_sub.groupby("dt")["ret_030"].mean().mean() * 100 if len(c_sub) else None
            v_80 = v_sub.groupby("dt")["ret_080"].mean().mean() * 100 if len(v_sub) else None
            c_80 = c_sub.groupby("dt")["ret_080"].mean().mean() * 100 if len(c_sub) else None
            print(f"  {pname:14s} {ep}: vetoed(n={len(v_sub):4d}) ew30={v_ew:+.2f}% (80bps={v_80:+.2f}%) vs clean(n={len(c_sub):5d}) ew30={c_ew:+.2f}% (80bps={c_80:+.2f}%) | spread={c_ew - v_ew:+.2f}pp")

    (OUT_DIR / "_cache/track4_upgrade_and_veto.json").write_text(json.dumps(t4_res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
