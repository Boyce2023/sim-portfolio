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


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def main() -> None:
    t0 = time.time()
    px = hub.load_exec_px("2026-12-10")
    df_all = hub.build_mother_pool(px, "2026-12-10", use_cache=True)
    cut_val = "2025-12-31"
    i1_cut = int(np.searchsorted(px["dates"], cut_val, side="right")) - 1
    df = df_all[df_all["date"] <= cut_val].reset_index(drop=True)
    del df_all

    # Check high-order Class C candidates + Top-1 PWL variants on IS+VAL ONLY
    is_zt = df["is_zt"].fillna(0).to_numpy() == 1
    is20 = df["is_20cm"].to_numpy() == 1
    amt_rk = df["amt_pct_rk"].fillna(0).to_numpy(np.float64)
    r20_rk = df["ret20_pct_rk"].fillna(0).to_numpy(np.float64)
    r20 = df["ret_20d"].fillna(0).to_numpy(np.float64)
    r1 = df["ret"].fillna(0).to_numpy(np.float64)
    r5 = df["ret_5d"].fillna(0).to_numpy(np.float64)
    dm20 = df["dist_ma20"].fillna(-99).to_numpy(np.float64)
    dm5 = df["dist_ma5"].fillna(-99).to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].fillna(-99).to_numpy(np.float64)
    zt20 = df["zt_cnt_20d"].fillna(0).to_numpy(np.float64)
    avm = df["avm20"].fillna(0).to_numpy(np.float64)
    pavm = df["prev_avm20"].fillna(0).to_numpy(np.float64)
    rfm_rk = df["rfm_pct_rk"].fillna(0.5).to_numpy(np.float64)
    rfm = df["rfm_yi"].fillna(0).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50).to_numpy(np.float64)
    sw2_t4 = df["sw2_t4"].fillna(50).to_numpy(np.float64)
    sw2_rk = df["sw2_rk_t4"].fillna(999).to_numpy(np.float64)
    lasa = df["lhb_lasa_buy_pct"].fillna(0).to_numpy(np.float64)
    inst = df["lhb_inst_net_yi"].fillna(0).to_numpy(np.float64)
    fc = df["fund_cnt_strict_pit"].fillna(0).to_numpy(np.float64)
    pm = df["top50_pm_curr_yr_cnt"].fillna(0).to_numpy(np.float64)
    turn = df["turn_pct"].fillna(0).to_numpy(np.float64)

    # Continuous orthogonal tie-breaker (zero code6!)
    tie = amt_rk * 1e-2 + r20_rk * 1e-3 + np.clip(avm, 0.0, 5.0) * 1e-4 - np.abs(dm20) * 1e-5

    # Candidate PWL scoring formulas grounded in IS+VAL anatomy + #3 来无影 physical profile
    # V1: Pure #3 来无影 Continuous PWL (liquidity + r20 + mild MA20 + pullback dd20 + cont vol - overextension - lasa)
    sc_v1 = (
        pwl(amt_rk, [0.80, 0.88, 0.94, 0.99], [0, 12, 20, 24])
        + pwl(r20_rk, [0.85, 0.92, 0.97, 0.995], [0, 14, 18, 12])
        + pwl(dm20, [-0.04, 0.02, 0.10, 0.22, 0.40], [0, 14, 18, 8, -10])
        + pwl(-dd20, [0.00, 0.02, 0.06, 0.12, 0.20], [0, 10, 16, 12, 0])
        + pwl(avm, [0.60, 1.00, 1.60, 2.60, 4.50], [4, 10, 14, 8, 0])
        + np.where((pavm >= 1.2) & (avm >= 1.5), 6.0, np.where((pavm < 1.5) & (avm >= 1.8), -8.0, 0.0))
        + np.where(zt20 >= 1, 6.0, 0.0)
        + pwl(rfm_rk, [0.20, 0.50, 0.80, 0.95], [0, 6, 12, 14])
        + pwl(lasa, [0.0, 10.0, 25.0], [4, 0, -10])
    )
    m_v1 = (~is_zt) & (amt_rk >= 0.80) & (r20_rk >= 0.85) & (dm20 >= -0.02) & (sc_v1 >= 65.0)

    # V2: Moderate Momentum + Healthy Trend + Institutional/Mainline Backing + Shrink/Controlled Pullback
    sc_v2 = (
        pwl(amt_rk, [0.80, 0.90, 0.96], [0, 14, 22])
        + pwl(r20_rk, [0.80, 0.88, 0.94, 0.985], [4, 16, 14, 4])
        + pwl(dm20, [-0.02, 0.04, 0.10, 0.20], [6, 18, 12, -8])
        + pwl(-dd20, [0.01, 0.04, 0.10, 0.18], [4, 14, 14, 2])
        + pwl(avm, [0.50, 0.90, 1.40, 2.20, 3.50], [6, 14, 12, 4, -8])
        + pwl(rfm_rk, [0.30, 0.60, 0.85, 0.95], [-6, 8, 16, 20])
        + pwl(sw2_t4, [40.0, 55.0, 70.0], [0, 8, 14])
        + pwl(fc, [0.0, 15.0, 60.0], [-4, 6, 12])
        + pwl(pm, [0.0, 1.0, 3.0], [0, 5, 8])
    )
    m_v2 = (~is_zt) & (amt_rk >= 0.80) & (r20_rk >= 0.80) & (dm20 >= -0.02) & (dm20 <= 0.22) & (sc_v2 >= 72.0)

    # V3: Pure #3 来无影 Strict (high momentum + continuous vol + zt20>=1 + slight gap-down)
    sc_v3 = (
        pwl(amt_rk, [0.85, 0.93, 0.98], [6, 18, 24])
        + pwl(r20_rk, [0.92, 0.96, 0.995], [6, 16, 20])
        + pwl(dm20, [0.0, 0.12, 0.25, 0.45], [6, 16, 12, -4])
        + pwl(-dd20, [0.01, 0.05, 0.10, 0.18], [4, 16, 12, 0])
        + pwl(avm, [1.0, 1.5, 2.5, 4.5], [4, 14, 16, 10])
        + pwl(rfm_rk, [0.20, 0.55, 0.85], [0, 8, 14])
    )
    m_v3 = (~is_zt) & (amt_rk >= 0.85) & (r20_rk >= 0.92) & (dm20 > 0.0) & (dd20 >= -0.15) & (dd20 <= -0.01) & (zt20 >= 1) & (pavm >= 1.2) & (avm >= 1.5) & (sc_v3 >= 60.0)

    # Also test V4: Contrarian Strong-Trend Dip (non-ZT, r20 in [0.80,0.95], red pullback r1<0, avm<1.2, large-cap rfm_rk>=0.6, near MA20)
    sc_v4 = (
        pwl(rfm_rk, [0.50, 0.75, 0.92], [0, 14, 22])
        + pwl(amt_rk, [0.80, 0.90, 0.97], [4, 14, 20])
        + pwl(r20_rk, [0.80, 0.88, 0.95, 0.99], [6, 16, 12, 0])
        + pwl(dm20, [-0.03, 0.02, 0.08, 0.15], [6, 16, 12, 0])
        + pwl(-r1, [0.0, 0.02, 0.05, 0.08], [0, 10, 14, 6])
        + pwl(avm, [0.4, 0.8, 1.2, 2.0], [10, 14, 8, -4])
        + pwl(fc, [0.0, 20.0, 80.0], [0, 8, 14])
    )
    m_v4 = (~is_zt) & (amt_rk >= 0.80) & (r20_rk >= 0.80) & (r20_rk <= 0.96) & (rfm_rk >= 0.55) & (dm20 >= -0.03) & (dm20 <= 0.14) & (r1 <= 0.01) & (sc_v4 >= 62.0)

    specs = [
        ("V1_L3_PWL_GapM35P05", m_v1 & (gap >= -3.5) & (gap <= 0.5), sc_v1, "D3"),
        ("V1_L3_PWL_GapM40P20", m_v1 & (gap >= -4.0) & (gap <= 2.0), sc_v1, "D3"),
        ("V1_L3_PWL_NoGap", m_v1, sc_v1, "D3"),
        ("V1_L3_PWL_Adv35", m_v1 & (gap >= -3.5) & (gap <= 0.5) & (adv >= 35.0), sc_v1, "D3"),
        ("V2_ModMom_GapM35P05", m_v2 & (gap >= -3.5) & (gap <= 0.5), sc_v2, "D3"),
        ("V2_ModMom_GapM25P10_D5", m_v2 & (gap >= -2.5) & (gap <= 1.0), sc_v2, "D5"),
        ("V2_ModMom_Adv35_D5", m_v2 & (gap >= -2.5) & (gap <= 1.0) & (adv >= 35.0), sc_v2, "D5"),
        ("V3_L3_Strict_ContVol", m_v3 & (gap >= -3.5) & (gap <= 0.5), sc_v3, "D3"),
        ("V3_L3_Strict_Adv35", m_v3 & (gap >= -3.5) & (gap <= 0.5) & (adv >= 35.0), sc_v3, "D3"),
        ("V4_BigDip_GapM25P10_D3", m_v4 & (gap >= -2.5) & (gap <= 1.0), sc_v4, "D3"),
        ("V4_BigDip_GapM25P10_D5", m_v4 & (gap >= -2.5) & (gap <= 1.0), sc_v4, "D5"),
        ("V4_BigDip_Adv35_D5", m_v4 & (gap >= -2.5) & (gap <= 1.0) & (adv >= 35.0), sc_v4, "D5"),
    ]

    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    i0 = 0
    rows = []
    for nm, m, sc_v, exm in specs:
        pool = ev.build_pool_by_ent(df, m, sc_v, tie, i1_cut)
        rec: dict[str, Any] = {"Variant": nm, "Exit": exm, "nDays": len(pool)}
        for bps in (30, 80, 120):
            dr1, hf1, tr1 = ev.eval_ew_pool(px, df, pool, exm, -0.01, float(bps), i1_cut, max_per_day=1, excl_924=True)
            dr2s, hf2s, tr2s = ev.eval_k_slot_swing(px, df, pool, exm, -0.01, float(bps), 2, i0, i1_cut, excl_924=True)
            dr1s, hf1s, tr1s = ev.eval_k_slot_swing(px, df, pool, exm, -0.01, float(bps), 1, i0, i1_cut, excl_924=True)
            for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31")]:
                m1 = ev.slice_metrics(dates, dr1, hf1, c300, tr1, lo, hi, excl_924=True)
                m2s = ev.slice_metrics(dates, dr2s, hf2s, c300, tr2s, lo, hi, excl_924=True)
                m1s = ev.slice_metrics(dates, dr1s, hf1s, c300, tr1s, lo, hi, excl_924=True)
                rec[f"EW1_{wnm}_{bps}"] = m1["mult"]
                rec[f"2S_{wnm}_{bps}"] = m2s["mult"]
                rec[f"1S_{wnm}_{bps}"] = m1s["mult"]
                if bps == 80:
                    rec[f"EW1_{wnm}_n"] = m1["n"]
                    rec[f"EW1_{wnm}_wr"] = m1["wr_pct"]
                    rec[f"EW1_{wnm}_xs"] = m1["ex300_pct"]
                    rec[f"EW1_{wnm}_mean"] = m1["mean_ret_pct"]
        rows.append(rec)

    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "step1d_pwl_probe_isval.csv", index=False)
    cols = ["Variant", "Exit", "nDays", "EW1_IS_30", "EW1_IS_80", "EW1_IS_120", "EW1_IS_mean", "EW1_IS_wr",
            "EW1_VAL_30", "EW1_VAL_80", "EW1_VAL_120", "EW1_VAL_mean", "EW1_VAL_wr", "2S_IS_80", "2S_VAL_80", "1S_IS_80", "1S_VAL_80"]
    print(f"=== STEP 1D TOP-1 PWL PROBE (IS 21-23 & VAL 24-25 ONLY, elapsed={time.time()-t0:.1f}s) ===")
    print(rdf[cols].to_string(index=False))


if __name__ == "__main__":
    main()
