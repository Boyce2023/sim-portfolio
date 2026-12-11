#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import w1c_data_hub as hub  # noqa: E402
import w1c_exec_eval as ev  # noqa: E402


def main() -> None:
    t0 = time.time()
    px = hub.load_exec_px("2026-12-10")
    df_all = hub.build_mother_pool(px, "2026-12-10", use_cache=True)
    cut_val = "2025-12-31"
    i1_cut = int(np.searchsorted(px["dates"], cut_val, side="right")) - 1
    df = df_all[df_all["date"] <= cut_val].reset_index(drop=True)
    del df_all

    # 1. Full market baseline D1/D3/D5 close vectorized (fast matrix lookup, 30/80bps)
    # Use vectorized D3 close lookup on all buyable_t1o == 1 for universe benchmark!
    sig_all = df["sig_ti"].to_numpy(np.int32)
    ent_all = sig_all + 1
    jj_all = df["j"].to_numpy(np.int32)
    buy_all = (df["buyable_t1o"].to_numpy() == 1) & (ent_all + 5 <= i1_cut)
    cb30, cs30 = ev.calc_fee_rates(30.0)
    cb80, cs80 = ev.calc_fee_rates(80.0)
    idx_b = np.flatnonzero(buy_all)
    et_b, j_b = ent_all[idx_b], jj_all[idx_b]
    pin = px["ao"][et_b, j_b].astype(np.float64)
    p_d1 = px["ac_ff"][et_b + 1, j_b].astype(np.float64)
    p_d3 = px["ac_ff"][et_b + 3, j_b].astype(np.float64)
    p_d5 = px["ac_ff"][et_b + 5, j_b].astype(np.float64)
    d_b = df["date"].to_numpy()[idx_b]
    ex924_b = ~((d_b >= ev.CUTOFF_924_LO) & (d_b <= ev.CUTOFF_924_HI))
    univ_df = pd.DataFrame({
        "date": d_b[ex924_b],
        "d1_30": ((p_d1[ex924_b] * (1 - cs30)) / (pin[ex924_b] * (1 + cb30)) - 1.0) * 100.0,
        "d3_30": ((p_d3[ex924_b] * (1 - cs30)) / (pin[ex924_b] * (1 + cb30)) - 1.0) * 100.0,
        "d5_30": ((p_d5[ex924_b] * (1 - cs30)) / (pin[ex924_b] * (1 + cb30)) - 1.0) * 100.0,
        "d3_80": ((p_d3[ex924_b] * (1 - cs80)) / (pin[ex924_b] * (1 + cb80)) - 1.0) * 100.0,
    })
    ug = univ_df.groupby("date").mean()
    print("=== UNIVERSE BASELINE (all clean buyable non-BJ/ST ld>=60) ===")
    for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31")]:
        s = ug[(ug.index >= lo) & (ug.index <= hi)]
        print(f"  {wnm} ({len(s)}d): D1_30={s['d1_30'].mean():+.3f}% D3_30={s['d3_30'].mean():+.3f}% D5_30={s['d5_30'].mean():+.3f}% D3_80={s['d3_80'].mean():+.3f}%")
    del univ_df, ug, idx_b, et_b, j_b, pin, p_d1, p_d3, p_d5

    # 2. Exact swing pool: non-ZT, buyable, zt_cnt_20d >= 1 OR ret20_pct_rk >= 0.80, amt_pct_rk >= 0.70
    m_sub = (
        (df["buyable_t1o"].to_numpy() == 1)
        & (df["sig_ti"].to_numpy() + 1 < i1_cut)
        & (df["amt_pct_rk"].to_numpy() >= 0.70)
        & ((df["ret20_pct_rk"].to_numpy() >= 0.80) | (df["zt_cnt_20d"].to_numpy() >= 1))
    )
    idx_s = np.flatnonzero(m_sub)
    sub = df.iloc[idx_s].copy().reset_index(drop=True)
    ent_s = sub["sig_ti"].to_numpy(np.int32) + 1
    jj_s = sub["j"].to_numpy(np.int32)

    r_d1_30 = np.empty(len(sub), dtype=np.float64)
    r_d2_30 = np.empty(len(sub), dtype=np.float64)
    r_d3_30 = np.empty(len(sub), dtype=np.float64)
    r_d5_30 = np.empty(len(sub), dtype=np.float64)
    r_a3_30 = np.empty(len(sub), dtype=np.float64)
    r_d3_80 = np.empty(len(sub), dtype=np.float64)
    for k, (et, mj) in enumerate(zip(ent_s, jj_s)):
        _, _, r_d1_30[k], _ = ev.trace_swing_trade(px, int(mj), int(et), i1_cut, "D1", -0.01, cb30, cs30)
        _, _, r_d2_30[k], _ = ev.trace_swing_trade(px, int(mj), int(et), i1_cut, "D2", -0.01, cb30, cs30)
        _, _, r_d3_30[k], _ = ev.trace_swing_trade(px, int(mj), int(et), i1_cut, "D3", -0.01, cb30, cs30)
        _, _, r_d5_30[k], _ = ev.trace_swing_trade(px, int(mj), int(et), i1_cut, "D5", -0.01, cb30, cs30)
        _, _, r_a3_30[k], _ = ev.trace_swing_trade(px, int(mj), int(et), i1_cut, "ASYM_D3", -0.01, cb30, cs30)
        _, _, r_d3_80[k], _ = ev.trace_swing_trade(px, int(mj), int(et), i1_cut, "D3", -0.01, cb80, cs80)

    sub["d1_30"] = r_d1_30 * 100.0
    sub["d2_30"] = r_d2_30 * 100.0
    sub["d3_30"] = r_d3_30 * 100.0
    sub["d5_30"] = r_d5_30 * 100.0
    sub["a3_30"] = r_a3_30 * 100.0
    sub["d3_80"] = r_d3_80 * 100.0
    sub["d5_80"] = ((1.0 + r_d5_30) * ((1 - cs80) / (1 - cs30)) * ((1 + cb30) / (1 + cb80)) - 1.0) * 100.0

    ds = sub["date"].to_numpy()
    ex924 = ~((ds >= ev.CUTOFF_924_LO) & (ds <= ev.CUTOFF_924_HI))
    w_is = (ds >= "2021-01-04") & (ds <= "2023-12-31")
    w_vl = (ds >= "2024-01-01") & (ds <= "2025-12-31") & ex924

    def _scan_bins(title: str, col_vals: np.ndarray, bins: list[tuple[str, float, float]], base_m: np.ndarray) -> None:
        print(f"\n--- {title} ---")
        for lbl, lo, hi in bins:
            m = base_m & (col_vals >= lo) & (col_vals < hi)
            parts = []
            for wnm, wm in [("IS", w_is), ("VAL", w_vl)]:
                mw = m & wm
                if mw.sum() < 20:
                    parts.append(f"{wnm}:n={int(mw.sum())}")
                    continue
                g = sub.loc[mw].groupby("date")[["d1_30", "d3_30", "d5_30", "d3_80", "d5_80"]].mean()
                parts.append(f"{wnm}({len(g)}d,{int(mw.sum())}r): D1={g['d1_30'].mean():+.2f} D3={g['d3_30'].mean():+.2f} D5={g['d5_30'].mean():+.2f} D3_80={g['d3_80'].mean():+.2f} D5_80={g['d5_80'].mean():+.2f}")
            print(f"  {lbl:<22s} | " + " | ".join(parts))

    # Base: strong momentum & active (non-ZT)
    bm = (sub["is_zt"].fillna(0).to_numpy() == 0) & (sub["ret20_pct_rk"].to_numpy() >= 0.85) & (sub["amt_pct_rk"].to_numpy() >= 0.80)
    _scan_bins("1. dist_ma20 (NonZT, r20>=85%, amt>=80%)", sub["dist_ma20"].fillna(-99).to_numpy(),
               [("<-5%", -99, -0.05), ("[-5,0%)", -0.05, 0.0), ("[0,5%)", 0.0, 0.05), ("[5,12%)", 0.05, 0.12), ("[12,25%)", 0.12, 0.25), (">=25%", 0.25, 99)], bm)
    _scan_bins("2. dd_from_20d_high (NonZT, r20>=85%, amt>=80%)", sub["dd_from_20d_high"].fillna(-99).to_numpy(),
               [("<-20%", -99, -0.20), ("[-20,-12%)", -0.20, -0.12), ("[-12,-6%)", -0.12, -0.06), ("[-6,-2%)", -0.06, -0.02), ("[-2,0]", -0.02, 0.01)], bm)
    _scan_bins("3. avm20 (NonZT, r20>=85%, amt>=80%)", sub["avm20"].fillna(0).to_numpy(),
               [("<0.7", 0, 0.7), ("[0.7,1.0)", 0.7, 1.0), ("[1.0,1.4)", 1.0, 1.4), ("[1.4,2.0)", 1.4, 2.0), ("[2.0,3.0)", 2.0, 3.0), (">=3.0", 3.0, 999)], bm)
    _scan_bins("4. t1_open_gap_pct (NonZT, r20>=85%, amt>=80%)", sub["t1_open_gap_pct"].fillna(99).to_numpy(),
               [("<-4%", -99, -4.0), ("[-4,-2%)", -4.0, -2.0), ("[-2,-0.5%)", -2.0, -0.5), ("[-0.5,0.5%)", -0.5, 0.5), ("[0.5,2.0%)", 0.5, 2.0), ("[2.0,4.5)", 2.0, 4.5), (">=4.5%", 4.5, 99)], bm)
    _scan_bins("5. rfm_pct_rk (NonZT, r20>=85%, amt>=80%)", sub["rfm_pct_rk"].fillna(0.5).to_numpy(),
               [("[0,0.3)", 0, 0.3), ("[0.3,0.6)", 0.3, 0.6), ("[0.6,0.8)", 0.6, 0.8), ("[0.8,0.9)", 0.8, 0.9), (">=0.9", 0.9, 1.01)], bm)
    _scan_bins("6. adv_pct (NonZT, r20>=85%, amt>=80%)", sub["adv_pct"].fillna(50).to_numpy(),
               [("<15%", 0, 15), ("[15,30%)", 15, 30), ("[30,50%)", 30, 50), ("[50,70%)", 50, 70), (">=70%", 70, 101)], bm)
    _scan_bins("7. sw2_rk_t4 (NonZT, r20>=85%, amt>=80%)", sub["sw2_rk_t4"].fillna(999).to_numpy(),
               [("[1,5]", 1, 6), ("[6,15]", 6, 16), ("[16,35]", 16, 36), ("[36,70]", 36, 71), (">70", 71, 9999)], bm)
    _scan_bins("8. zt_cnt_20d (NonZT, r20>=85%, amt>=80%)", sub["zt_cnt_20d"].fillna(0).to_numpy(),
               [("0", 0, 1), ("1", 1, 2), ("2", 2, 3), ("3-4", 3, 5), (">=5", 5, 99)], bm)
    _scan_bins("9. ret_1d (NonZT, r20>=85%, amt>=80%)", sub["ret"].fillna(0).to_numpy(),
               [("<-4%", -99, -0.04), ("[-4,-1%)", -0.04, -0.01), ("[-1,1%)", -0.01, 0.01), ("[1,4%)", 0.01, 0.04), (">=4%", 0.04, 99)], bm)
    _scan_bins("10. fund_cnt_strict_pit (NonZT, r20>=85%, amt>=80%)", sub["fund_cnt_strict_pit"].fillna(0).to_numpy(),
               [("0", 0, 1), ("1-9", 1, 10), ("10-39", 10, 40), ("40-120", 40, 121), (">=121", 121, 9999)], bm)

    # Also test: what if ret20_pct_rk >= 0.80 and zt_cnt_20d >= 1 AND dist_ma20 in [-0.04, +0.06] (deep pullback to MA20)?
    bm_zt = (sub["is_zt"].fillna(0).to_numpy() == 0) & (sub["zt_cnt_20d"].fillna(0).to_numpy() >= 1) & (sub["amt_pct_rk"].to_numpy() >= 0.80)
    _scan_bins("11. dist_ma20 (NonZT, zt20>=1, amt>=80%)", sub["dist_ma20"].fillna(-99).to_numpy(),
               [("<-5%", -99, -0.05), ("[-5,0%)", -0.05, 0.0), ("[0,5%)", 0.0, 0.05), ("[5,12%)", 0.05, 0.12), (">=12%", 0.12, 99)], bm_zt)
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
