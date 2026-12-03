#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7c_vector_direction_length_is.py — STRICT IS ONLY (<= 2023-12-31)!
Inspect exact bin-by-bin direction / bell curve of key W2 inputs + Cross-Strategy Vectors
inside `Liq10cm` (17,871) and `W2 >= 65` (3,700+) to design an evidence-backed
0-100 Cross-Strategy Scorecard (`W2_500VEC`) + Orthogonal Ridge Vector!
Zero yfinance (D12).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, load_price_hub
from _exits_500vec import build_sell_helpers, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro


def show_bins(name: str, x: np.ndarray, y_tp15: np.ndarray, y_spl: np.ndarray, mask: np.ndarray, cuts: list[float] | None = None) -> None:
    xv = x[mask]
    y1 = y_tp15[mask]
    y2 = y_spl[mask]
    ok = np.isfinite(xv) & np.isfinite(y1) & np.isfinite(y2)
    xv, y1, y2 = xv[ok], y1[ok], y2[ok]
    if cuts is None:
        qs = np.unique(np.nanpercentile(xv, [0, 20, 40, 60, 80, 100]))
        if len(qs) < 3:
            print(f"  [{name}] too few unique values")
            return
        edges = qs
    else:
        edges = np.array([-1e12] + cuts + [1e12], dtype=float)
    print(f"  [{name}] (N={len(xv)}):")
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        bm = (xv >= lo) & (xv <= hi if i == len(edges) - 2 else xv < hi)
        if bm.sum() < 15:
            continue
        print(f"    [{lo:7.3g}, {hi:7.3g}): n={bm.sum():4d} | TP15 wr={(y1[bm]>0).mean()*100:4.1f}% m={y1[bm].mean()*100:+5.2f}% md={np.median(y1[bm])*100:+5.2f}% | SPL wr={(y2[bm]>0).mean()*100:4.1f}% m={y2[bm].mean()*100:+5.2f}%")


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    df_is = df[df["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del df
    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["days_listed_hub"] = d["days_listed"][df_is["ti_hub"].to_numpy(), df_is["j_hub"].to_numpy()]
    df_is["sc_w2"], _ = compute_w2_14f_pro(df_is)

    g16 = (df_is["d8_mkt_ew_ret_5d"] > -0.03) & (df_is["d8_mkt_zhaban_rate_t"] < 0.36)
    base_m = (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180) & (df_is["true_veto_eod"] == 0)
    sub65 = df_is[base_m & g16 & (df_is["sc_w2"] >= 65)].copy().reset_index(drop=True)
    sub65 = simulate_exits_batch(
        sh, sub65,
        [
            ("TP15", "X_TP_STALL_15_7", None),
            ("SPL", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
        ],
        is_eod=True,
    )
    y15 = (1.0 + sub65["TP15_ret"].to_numpy(float)) * 0.997 - 1.0
    yspl = (1.0 + sub65["SPL_ret"].to_numpy(float)) * 0.997 - 1.0
    m65 = np.ones(len(sub65), dtype=bool)
    m75 = (sub65["sc_w2"] >= 75).to_numpy()

    print("=== BIN INSPECTION INSIDE W2>=65 (N~3700) & W2>=75 ===")
    specs = [
        ("d2_ret1_t [inside W2>=65]", "d2_ret1_t", m65, [-0.02, 0.0, 0.012, 0.025, 0.045]),
        ("d2_clv_t [inside W2>=65]", "d2_clv_t", m65, [0.35, 0.55, 0.75, 0.90]),
        ("d6_turn_pct_t [inside W2>=65]", "d6_turn_pct_t", m65, [3.0, 5.0, 8.0, 11.0, 15.0]),
        ("cs_real_turn [inside W2>=65]", "cs_real_turn", m65, [4.5, 7.5, 11.0, 16.0, 24.0]),
        ("d2_vol_ratio_pk [inside W2>=65]", "d2_vol_ratio_pk", m65, [0.16, 0.25, 0.36, 0.50]),
        ("d5_min_hr10_wave [inside W2>=65]", "d5_min_hr10_wave", m65, [0.10, 0.20, 0.32, 0.45]),
        ("d5_hr10_t [inside W2>=65]", "d5_hr10_t", m65, [0.18, 0.28, 0.40, 0.55]),
        ("d2_dist_ma20 [inside W2>=65]", "d2_dist_ma20", m65, [-0.02, 0.03, 0.08, 0.14, 0.22]),
        ("d2_amp_t [inside W2>=65]", "d2_amp_t", m65, [0.035, 0.055, 0.075, 0.10]),
        ("d2_amp_ratio [inside W2>=65]", "d2_amp_ratio", m65, [0.55, 0.75, 0.95, 1.20]),
        ("d6_rzyezb_pct [inside W2>=75]", "d6_rzyezb_pct", m75, [0.01, 2.5, 4.0, 6.0]),
        ("v33_etf22_amt_spike [inside W2>=75]", "v33_etf22_amt_spike", m75, [0.80, 1.00, 1.20, 1.45]),
        ("rd35_l1_duanban_damian [inside W2>=75]", "rd35_l1_duanban_damian", m75, [5.0, 12.0, 22.0, 35.0]),
        ("alt_fh_heat_20d_z [inside W2>=75]", "alt_fh_heat_20d_z", m75, [-0.8, -0.1, 0.5, 1.2]),
        ("d1_pk_tot_open_cnt [inside W2>=75]", "d1_pk_tot_open_cnt", m75, [0.5, 1.5, 3.5]),
        ("d4_sw2_ex5_t [inside W2>=75]", "d4_sw2_ex5_t", m75, [-0.03, 0.0, 0.02, 0.05]),
        ("d8_mkt_zb_3d_avg [inside W2>=75]", "d8_mkt_zb_3d_avg", m75, [0.24, 0.29, 0.34]),
        ("d8_mkt_amt_vs_20d [inside W2>=75]", "d8_mkt_amt_vs_20d", m75, [0.85, 0.96, 1.08]),
        ("rd50_prim_etf_ret1 [inside W2>=75]", "rd50_prim_etf_ret1", m75, [-0.008, 0.002, 0.012]),
        ("d1_wave_len_days [inside W2>=75]", "d1_wave_len_days", m75, [12, 16, 21]),
        ("d6_free_float_ratio [inside W2>=75]", "d6_free_float_ratio", m75, [0.70, 0.90, 0.99]),
        ("cs_3to4_org_sell_2kw [inside W2>=75]", "cs_3to4_org_sell_2kw", m75, [0.5]),
        ("v33_sw2_dd120 [inside W2>=75]", "v33_sw2_dd120", m75, [-0.15, -0.08, -0.03]),
    ]
    for title, col, m, cuts in specs:
        show_bins(title, sub65[col].to_numpy(float), y15, yspl, m, cuts)

    print(f"\n[R7c Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
