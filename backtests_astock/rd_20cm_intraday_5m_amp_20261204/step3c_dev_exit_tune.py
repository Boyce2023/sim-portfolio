#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3c_dev_exit_tune.py — Tune dynamic 5m exit parameters STRICTLY on 2025 DEV only (zero OOS peeking)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR, DAILY_TRUTH_PQ, pwl  # noqa: E402
from step4_dynamic_exit_lib import compute_dynamic_exits  # noqa: E402
from step4_portfolio_lib import calc_daily_ew, simulate_mtm_slots  # noqa: E402


def compute_model_scores(df: pd.DataFrame, perturb: np.ndarray | None = None) -> pd.DataFrame:
    d = df.copy()
    p = perturb if perturb is not None else np.ones(13, dtype=np.float64)
    r_norm = d["ret_now"].to_numpy(float) / 0.20

    d["c_focus"] = d["f_focus"].to_numpy(float)
    d["c_scarcity_solid"] = 0.55 * d["f_scarcity"].to_numpy(float) + 0.45 * d["f_solid"].to_numpy(float)
    d["c_20_kpl_sweet"] = pwl(d["f_kpl_solid"].to_numpy(float), [0.0, 0.35 * p[0], 0.70 * p[1], 0.95, 1.0], [0.30, 0.75, 1.00, 0.50, 0.25])
    d["c_roll_1_4w"] = d["f_roll_1_4w"].to_numpy(float)
    d["c_pre_cap"] = (
        0.55 * d["f_pre_cap"].to_numpy(float) + 0.25 * 1.0
        + 0.20 * pwl(d["prev_ret_5d"].to_numpy(float), [-0.10, 0.05 * p[2], 0.25 * p[3]], [0.20, 0.60, 1.00])
    )
    d["c_5m_ret"] = pwl(r_norm, [-0.40, -0.05, 0.20 * p[4], 0.45 * p[5], 0.75, 0.98], [0.15, 0.30, 0.75, 1.00, 0.70, 0.25])
    d["c_20_vwap_sweet"] = (
        0.60 * pwl(d["dist_vwap"].to_numpy(float), [-0.03, -0.005, 0.015 * p[6], 0.04, 0.07], [0.25, 0.70, 1.00, 0.65, 0.20])
        + 0.40 * pwl(d["day_pos"].to_numpy(float), [0.0, 0.25, 0.65, 0.95], [0.85, 1.00, 0.65, 0.25])
    )
    d["c_5m_vol_sweet"] = pwl(d["vol_slope"].to_numpy(float), [0.0, 0.6 * p[7], 1.4 * p[8], 2.2, 4.5], [0.35, 0.55, 1.00, 0.45, 0.20])
    d["c_5m_time"] = pwl(d["hhmm_int"].to_numpy(float), [930, 1020, 1045, 1200, 1345, 1445], [0.30, 0.20, 1.00, 1.00, 0.65, 0.45])
    d["c_us_cycle"] = (
        0.65 * pwl(d["us_tech_dd60"].to_numpy(float), [-0.18, -0.10 * p[9], -0.04, -0.01], [0.0, 0.25, 0.85, 1.00])
        + 0.35 * pwl(d["us_tech_ma20_dev"].to_numpy(float), [-0.07, -0.02, 0.005, 0.03], [0.0, 0.35, 0.85, 1.00])
    )
    d["c_inst_proxy"] = (
        0.30 * pwl(d["is_rpt_180d"].to_numpy(float), [0, 3, 15 * p[10], 45, 150], [0.15, 0.55, 1.00, 0.85, 0.30])
        + 0.30 * pwl(d["prev_fund_cnt"].to_numpy(float), [0, 8, 35 * p[11], 120], [0.15, 0.50, 0.90, 1.00])
        + 0.20 * pwl(d["brk_cnt_90d"].to_numpy(float), [0, 1, 3, 8], [0.25, 0.60, 0.90, 1.00])
        + 0.20 * pwl(d["prev_real_free_mcap_yi"].to_numpy(float), [12, 25, 50, 150, 600], [0.10, 0.55, 1.00, 0.85, 0.65])
    )
    d["c_leader_echelon"] = (
        0.35 * pwl(d["prev_ret_60d"].to_numpy(float), [-0.20, 0.05, 0.35, 0.85], [0.15, 0.55, 1.00, 0.75])
        + 0.25 * pwl(d["prev_ret_250d"].to_numpy(float), [-0.20, 0.25, 0.85, 2.00], [0.15, 0.50, 0.90, 1.00])
        + 0.25 * pwl(d["prev_zt20_cnt_60d"].to_numpy(float), [0, 1, 2, 4], [0.20, 0.85, 1.00, 0.75])
        + 0.15 * pwl(d["intra_theme_tk_sofar"].to_numpy(float), [1, 2, 4, 7], [0.65, 1.00, 0.60, 0.25])
    )

    weights = {
        "c_focus": 5, "c_scarcity_solid": 13, "c_20_kpl_sweet": 7, "c_roll_1_4w": 13,
        "c_pre_cap": 8, "c_5m_ret": 9, "c_20_vwap_sweet": 8, "c_5m_vol_sweet": 5,
        "c_5m_time": 4, "c_us_cycle": 10, "c_inst_proxy": 9, "c_leader_echelon": 9,
    }
    d["score_amp"] = sum(float(w) * d[k].to_numpy(float) for k, w in weights.items()) * p[12]
    # Also compute frozen base9 score for ablation baseline
    w_base = {"c_focus":10,"c_scarcity_solid":15,"c_20_kpl_sweet":0,"c_roll_1_4w":15,"c_pre_cap":10,"c_5m_ret":15,"c_5m_vol_sweet":6,"c_5m_time":7}
    c_kpl_orig = d["f_kpl_solid"].to_numpy(float)
    c_vwap_orig = 0.65 * pwl(d["dist_vwap"].to_numpy(float), [-0.025, -0.003, 0.005, 0.030, 0.070], [0.10, 0.35, 0.75, 1.00, 0.75]) + 0.35 * np.clip(d["day_pos"].to_numpy(float), 0.0, 1.0)
    d["score_base9"] = sum(float(w) * d[k].to_numpy(float) for k, w in w_base.items()) + 10.0 * c_kpl_orig + 12.0 * c_vwap_orig
    d["score"] = d["score_amp"]
    return d


def load_exit_5m_map() -> dict[tuple[str, str], np.ndarray]:
    frames = [pd.read_parquet(CACHE_DIR / "intraday_5m_20cm_full.parquet")]
    ex_pq = CACHE_DIR / "exit_5m_20cm.parquet"
    if ex_pq.exists():
        frames.append(pd.read_parquet(ex_pq))
    b5 = pd.concat(frames, ignore_index=True)
    b5["c6"] = b5["c6"].astype(str).str.zfill(6)
    b5["dt"] = b5["dt"].astype(str).str[:10]
    b5 = b5.drop_duplicates(["c6", "dt", "hhmm_int"], keep="last").sort_values(["c6", "dt", "hhmm_int"])
    mp: dict[tuple[str, str], np.ndarray] = {}
    for (c6, dt), grp in b5.groupby(["c6", "dt"], sort=False):
        arr = grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
        if len(arr) >= 2:
            mp[(c6, dt)] = arr
    return mp


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "scored_20cm_pool.parquet")
    df = compute_model_scores(df)
    truth = pd.read_parquet(DAILY_TRUTH_PQ)
    adjc = {(r.c6, r.dt): float(r.adj_c) for r in truth[truth["is_20cm"]].itertuples(index=False)}
    bars_map = load_exit_5m_map()

    dev = df[df["dt"] <= "2025-12-31"].copy()
    dev_dts = [d for d in sorted(truth[truth["dt"] <= "2025-12-31"]["dt"].unique().tolist()) if d >= "2025-02-18"]
    thr_p80 = float(dev["score_amp"].quantile(0.80))
    sub = dev[dev["score_amp"] >= thr_p80].copy()
    print(f"[DEV Exit Tune ONLY] thr_p80={thr_p80:.2f}, n={len(sub)}")

    # Compare fixed T+1, T+3, ZT-ride, and dynamic 5m trees strictly on DEV
    for rc, ec, label in [("ret_t1_close", "exit_dt_t1", "Fixed_T+1"), ("ret_t3_close", "exit_dt_t3", "Fixed_T+3"), ("ret_ztride", "exit_dt_ztride", "ZT_Ride_T1")]:
        ew = calc_daily_ew(sub, rc, 30.0)
        s1 = simulate_mtm_slots(sub, rc, ec, dev_dts, adjc, 30.0, 1, "highest")
        s2 = simulate_mtm_slots(sub, rc, ec, dev_dts, adjc, 30.0, 2, "fifo")
        print(f"  {label:18s}: EW={ew['mean_pct']:+.2f}% | 1sl_hi nav={s1['nav']:.2f}x mdd={s1['mdd_pct']:.1f}% cal={s1['calmar']:.2f} | 2sl_fifo nav={s2['nav']:.2f}x mdd={s2['mdd_pct']:.1f}% cal={s2['calmar']:.2f}")

    for bh in (1, 3):
        for sl in (-0.05, -0.06, -0.08):
            for sg in (0.06, 0.08, 0.10):
                r_dyn, ed_dyn = compute_dynamic_exits(sub, bars_map, truth, base_hold_days=bh, max_hold_days=5, sl_thr=sl, surge_thr=sg, vwap_buf=0.005)
                sub["ret_dyn"] = r_dyn
                sub["exit_dt_dyn"] = ed_dyn
                ew = calc_daily_ew(sub, "ret_dyn", 30.0)
                s1 = simulate_mtm_slots(sub, "ret_dyn", "exit_dt_dyn", dev_dts, adjc, 30.0, 1, "highest")
                s2 = simulate_mtm_slots(sub, "ret_dyn", "exit_dt_dyn", dev_dts, adjc, 30.0, 2, "fifo")
                print(f"  Dyn(bh={bh},sl={sl:+.2f},sg={sg:+.2f}): EW={ew['mean_pct']:+.2f}% | 1sl_hi nav={s1['nav']:.2f}x mdd={s1['mdd_pct']:.1f}% cal={s1['calmar']:.2f} | 2sl_fifo nav={s2['nav']:.2f}x mdd={s2['mdd_pct']:.1f}% cal={s2['calmar']:.2f}")


if __name__ == "__main__":
    main()
