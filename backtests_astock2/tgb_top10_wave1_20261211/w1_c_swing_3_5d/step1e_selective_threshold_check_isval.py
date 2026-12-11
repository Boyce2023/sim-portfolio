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

    is_zt = df["is_zt"].fillna(0).to_numpy() == 1
    amt_rk = df["amt_pct_rk"].fillna(0).to_numpy(np.float64)
    r20_rk = df["ret20_pct_rk"].fillna(0).to_numpy(np.float64)
    r1 = df["ret"].fillna(0).to_numpy(np.float64)
    dm20 = df["dist_ma20"].fillna(-99).to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].fillna(-99).to_numpy(np.float64)
    zt20 = df["zt_cnt_20d"].fillna(0).to_numpy(np.float64)
    avm = df["avm20"].fillna(0).to_numpy(np.float64)
    pavm = df["prev_avm20"].fillna(0).to_numpy(np.float64)
    rfm_rk = df["rfm_pct_rk"].fillna(0.5).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50).to_numpy(np.float64)
    sw2_t4 = df["sw2_t4"].fillna(50).to_numpy(np.float64)
    sw2_rk = df["sw2_rk_t4"].fillna(999).to_numpy(np.float64)
    lasa = df["lhb_lasa_buy_pct"].fillna(0).to_numpy(np.float64)
    inst = df["lhb_inst_net_yi"].fillna(0).to_numpy(np.float64)
    fc = df["fund_cnt_strict_pit"].fillna(0).to_numpy(np.float64)
    pm = df["top50_pm_curr_yr_cnt"].fillna(0).to_numpy(np.float64)

    tie = amt_rk * 1e-2 + r20_rk * 1e-3 + np.clip(avm, 0.0, 5.0) * 1e-4 - np.abs(dm20) * 1e-5

    # Score 1: Selective #3-Style Momentum Pullback (rewards liquidity, moderate MA20, pullback dd20, cont-vol, mainline, inst)
    sc_s1 = (
        pwl(amt_rk, [0.85, 0.92, 0.97], [0, 14, 22])
        + pwl(r20_rk, [0.88, 0.94, 0.985], [0, 14, 20])
        + pwl(dm20, [0.0, 0.06, 0.14, 0.25], [4, 16, 10, -8])
        + pwl(-dd20, [0.01, 0.04, 0.09, 0.16], [0, 14, 14, 2])
        + np.where((pavm >= 1.2) & (avm >= 1.5), 10.0, np.where((pavm < 1.5) & (avm >= 1.8), -10.0, 4.0))
        + pwl(rfm_rk, [0.40, 0.70, 0.90], [-4, 8, 16])
        + pwl(sw2_t4, [45.0, 60.0, 75.0], [0, 10, 16])
        + np.where(zt20 >= 1, 5.0, 0.0)
        + pwl(lasa, [0.0, 12.0, 25.0], [3, 0, -10])
    )
    m_s1 = (~is_zt) & (amt_rk >= 0.85) & (r20_rk >= 0.88) & (dm20 >= 0.0) & (dd20 >= -0.15) & (dd20 <= -0.01) & (gap >= -3.5) & (gap <= 1.0)

    # Score 2: High-Score Institutional / Mainline Strong-Trend Swing (still Class C non-ZT pullback)
    sc_s2 = (
        pwl(amt_rk, [0.85, 0.93, 0.98], [0, 14, 22])
        + pwl(r20_rk, [0.85, 0.90, 0.96, 0.99], [4, 16, 12, 2])
        + pwl(dm20, [-0.02, 0.04, 0.12, 0.22], [6, 18, 10, -8])
        + pwl(-dd20, [0.01, 0.05, 0.11, 0.18], [4, 14, 14, 2])
        + pwl(fc, [0.0, 20.0, 80.0, 200.0], [-4, 8, 16, 22])
        + pwl(pm, [0.0, 1.0, 4.0], [0, 6, 10])
        + pwl(sw2_t4, [45.0, 60.0, 75.0], [0, 8, 14])
        + np.where((pavm >= 1.2) & (avm >= 1.5), 6.0, np.where((pavm < 1.5) & (avm >= 1.8), -8.0, 2.0))
    )
    m_s2 = (~is_zt) & (amt_rk >= 0.85) & (r20_rk >= 0.85) & (dm20 >= -0.02) & (gap >= -3.0) & (gap <= 1.0)

    # Check high quantiles of sc_s1, sc_s2, and extreme raw #3 gates
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]

    tests = []
    for thr in [80, 90, 95, 100, 105]:
        tests.append((f"S1_thr{thr}_D3", m_s1 & (sc_s1 >= thr), sc_s1, "D3"))
        tests.append((f"S1_thr{thr}_D5", m_s1 & (sc_s1 >= thr), sc_s1, "D5"))
    for thr in [85, 92, 98, 104]:
        tests.append((f"S2_thr{thr}_D3", m_s2 & (sc_s2 >= thr), sc_s2, "D3"))
        tests.append((f"S2_thr{thr}_D5", m_s2 & (sc_s2 >= thr), sc_s2, "D5"))
    # Also test extreme raw #3 + strict mainline + inst + breadth
    m_s3 = (~is_zt) & (amt_rk >= 0.90) & (r20_rk >= 0.95) & (dm20 > 0.05) & (dd20 >= -0.12) & (dd20 <= -0.02) & (zt20 >= 1) & (sw2_rk <= 5) & (gap >= -3.5) & (gap <= 0.5)
    tests.append(("S3_RawL3_SW2Top5_D3", m_s3, sc_s1, "D3"))
    tests.append(("S3_RawL3_SW2Top5_ContVol_D3", m_s3 & (pavm >= 1.2) & (avm >= 1.5), sc_s1, "D3"))
    tests.append(("S3_RawL3_SW2Top5_Adv40_D3", m_s3 & (adv >= 40.0), sc_s1, "D3"))
    tests.append(("S3_RawL3_Inst_D3", (~is_zt) & (amt_rk >= 0.90) & (r20_rk >= 0.92) & (dm20 > 0.0) & (dm20 <= 0.15) & (dd20 >= -0.12) & (dd20 <= -0.02) & (inst > 0.0) & (gap >= -3.0) & (gap <= 1.0), sc_s1, "D3"))

    rows = []
    for nm, m, sc_v, exm in tests:
        pool = ev.build_pool_by_ent(df, m, sc_v, tie, i1_cut)
        dr1, hf1, tr1 = ev.eval_ew_pool(px, df, pool, exm, -0.01, 80.0, i1_cut, max_per_day=1, excl_924=True)
        dr30, hf30, tr30 = ev.eval_ew_pool(px, df, pool, exm, -0.01, 30.0, i1_cut, max_per_day=1, excl_924=True)
        m_is80 = ev.slice_metrics(dates, dr1, hf1, c300, tr1, "2021-01-04", "2023-12-31", True)
        m_vl80 = ev.slice_metrics(dates, dr1, hf1, c300, tr1, "2024-01-01", "2025-12-31", True)
        m_is30 = ev.slice_metrics(dates, dr30, hf30, c300, tr30, "2021-01-04", "2023-12-31", True)
        m_vl30 = ev.slice_metrics(dates, dr30, hf30, c300, tr30, "2024-01-01", "2025-12-31", True)
        rows.append({
            "Spec": nm, "nD": len(pool),
            "IS_n": m_is80["n"], "IS_30": m_is30["mult"], "IS_80": m_is80["mult"], "IS_mean80": m_is80["mean_ret_pct"], "IS_wr": m_is80["wr_pct"],
            "VL_n": m_vl80["n"], "VL_30": m_vl30["mult"], "VL_80": m_vl80["mult"], "VL_mean80": m_vl80["mean_ret_pct"], "VL_wr": m_vl80["wr_pct"],
        })
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "step1e_selective_isval.csv", index=False)
    print(f"=== STEP 1E SELECTIVE THRESHOLD SCAN (IS & VAL ONLY, elapsed={time.time()-t0:.1f}s) ===")
    print(rdf.to_string(index=False))


if __name__ == "__main__":
    main()
