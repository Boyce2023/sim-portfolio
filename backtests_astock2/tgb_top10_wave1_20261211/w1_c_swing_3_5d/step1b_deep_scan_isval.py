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
    # Print 30bps / ex300 summary from step1 first
    s1 = pd.read_csv(OUT_DIR / "step1_anatomy_isval.csv")
    print("=== STEP 1 (30bps & ex300) ===")
    print(s1[["Contrast", "IS_n", "IS_30_mult", "IS_30_mean%", "IS_30_xs300", "VAL_n", "VAL_30_mult", "VAL_30_mean%", "VAL_30_xs300"]].head(20).to_string(index=False))

    px = hub.load_exec_px("2026-12-10")
    df_all = hub.build_mother_pool(px, "2026-12-10", use_cache=True)
    cut_val = "2025-12-31"
    i1_cut = int(np.searchsorted(px["dates"], cut_val, side="right")) - 1
    df = df_all[df_all["date"] <= cut_val].reset_index(drop=True)
    del df_all

    # Compute fast vectorized D1/D3/D5/ASYM_D3 gross & net30/net80 returns ONLY on candidate pool (ret20_pct_rk >= 0.80 or random sample? Let's compute on all ret20_pct_rk >= 0.80 & buyable_t1o == 1!)
    m_cand = (df["ret20_pct_rk"].to_numpy() >= 0.80) & (df["buyable_t1o"].to_numpy() == 1) & (df["sig_ti"].to_numpy() + 1 < i1_cut)
    # Also compute market baseline for all buyable_t1o == 1 on a 1-in-10 or full D3 close vectorized!
    # Wait: vectorized D1/D3/D5 close returns for ALL rows in df take <0.2s! Let's compute exact trace on m_cand!
    idx_c = np.flatnonzero(m_cand)
    sig_ti = df["sig_ti"].to_numpy(np.int32)[idx_c]
    ent_ti = sig_ti + 1
    jj = df["j"].to_numpy(np.int32)[idx_c]
    cb30, cs30 = ev.calc_fee_rates(30.0)
    cb80, cs80 = ev.calc_fee_rates(80.0)
    cb120, cs120 = ev.calc_fee_rates(120.0)

    r_d1_30 = np.empty(len(idx_c), dtype=np.float64)
    r_d3_30 = np.empty(len(idx_c), dtype=np.float64)
    r_d5_30 = np.empty(len(idx_c), dtype=np.float64)
    r_a3_30 = np.empty(len(idx_c), dtype=np.float64)
    r_d3_80 = np.empty(len(idx_c), dtype=np.float64)
    r_d3_120 = np.empty(len(idx_c), dtype=np.float64)
    for k, (et, m_j) in enumerate(zip(ent_ti, jj)):
        _, _, r_d1_30[k], _ = ev.trace_swing_trade(px, int(m_j), int(et), i1_cut, "D1", -0.01, cb30, cs30)
        _, _, r_d3_30[k], _ = ev.trace_swing_trade(px, int(m_j), int(et), i1_cut, "D3", -0.01, cb30, cs30)
        _, _, r_d5_30[k], _ = ev.trace_swing_trade(px, int(m_j), int(et), i1_cut, "D5", -0.01, cb30, cs30)
        _, _, r_a3_30[k], _ = ev.trace_swing_trade(px, int(m_j), int(et), i1_cut, "ASYM_D3", -0.01, cb30, cs30)
        _, _, r_d3_80[k], _ = ev.trace_swing_trade(px, int(m_j), int(et), i1_cut, "D3", -0.01, cb80, cs80)
        _, _, r_d3_120[k], _ = ev.trace_swing_trade(px, int(m_j), int(et), i1_cut, "D3", -0.01, cb120, cs120)

    sub = df.iloc[idx_c].copy().reset_index(drop=True)
    sub["r_d1_30"] = r_d1_30 * 100.0
    sub["r_d3_30"] = r_d3_30 * 100.0
    sub["r_d5_30"] = r_d5_30 * 100.0
    sub["r_a3_30"] = r_a3_30 * 100.0
    sub["r_d3_80"] = r_d3_80 * 100.0
    sub["r_d3_120"] = r_d3_120 * 100.0
    d_str = sub["date"].to_numpy()
    ex924 = ~((d_str >= ev.CUTOFF_924_LO) & (d_str <= ev.CUTOFF_924_HI))
    w_is = (d_str >= "2021-01-04") & (d_str <= "2023-12-31")
    w_vl = (d_str >= "2024-01-01") & (d_str <= "2025-12-31") & ex924

    def _stat(name: str, m: np.ndarray) -> dict[str, Any]:
        rec: dict[str, Any] = {"Slice": name}
        for wnm, wm in [("IS", w_is), ("VAL", w_vl)]:
            mw = m & wm
            if mw.sum() == 0:
                rec[f"{wnm}_n"], rec[f"{wnm}_d"] = 0, 0
                continue
            g = sub.loc[mw].groupby("date")[["r_d1_30", "r_d3_30", "r_d5_30", "r_a3_30", "r_d3_80", "r_d3_120"]].mean()
            rec[f"{wnm}_n"] = int(mw.sum())
            rec[f"{wnm}_d"] = int(len(g))
            rec[f"{wnm}_D1_30"] = round(float(g["r_d1_30"].mean()), 3)
            rec[f"{wnm}_D3_30"] = round(float(g["r_d3_30"].mean()), 3)
            rec[f"{wnm}_D5_30"] = round(float(g["r_d5_30"].mean()), 3)
            rec[f"{wnm}_A3_30"] = round(float(g["r_a3_30"].mean()), 3)
            rec[f"{wnm}_D3_80"] = round(float(g["r_d3_80"].mean()), 3)
            rec[f"{wnm}_D3_120"] = round(float(g["r_d3_120"].mean()), 3)
        return rec

    is_zt = sub["is_zt"].fillna(0).to_numpy() == 1
    is20 = sub["is_20cm"].to_numpy() == 1
    amt_rk = sub["amt_pct_rk"].to_numpy()
    r20_rk = sub["ret20_pct_rk"].to_numpy()
    r1 = sub["ret"].to_numpy()
    dm20 = sub["dist_ma20"].fillna(-99).to_numpy()
    dm5 = sub["dist_ma5"].fillna(-99).to_numpy()
    dd20 = sub["dd_from_20d_high"].fillna(-99).to_numpy()
    zt20 = sub["zt_cnt_20d"].fillna(0).to_numpy()
    avm = sub["avm20"].fillna(0).to_numpy()
    pavm = sub["prev_avm20"].fillna(0).to_numpy()
    rfm_rk = sub["rfm_pct_rk"].fillna(0.5).to_numpy()
    rfm = sub["rfm_yi"].fillna(0).to_numpy()
    gap = sub["t1_open_gap_pct"].fillna(99).to_numpy()
    adv = sub["adv_pct"].fillna(50).to_numpy()
    sw2_rk = sub["sw2_rk_t4"].fillna(999).to_numpy()
    sw2_t4 = sub["sw2_t4"].fillna(50).to_numpy()
    lasa = sub["lhb_lasa_buy_pct"].fillna(0).to_numpy()
    fc = sub["fund_cnt_strict_pit"].fillna(0).to_numpy()
    pm = sub["top50_pm_curr_yr_cnt"].fillna(0).to_numpy()

    slices = [
        ("00_All_r20_ge80", np.ones(len(sub), bool)),
        ("01_r20_80_90", (r20_rk >= 0.80) & (r20_rk < 0.90)),
        ("02_r20_90_95", (r20_rk >= 0.90) & (r20_rk < 0.95)),
        ("03_r20_95_98", (r20_rk >= 0.95) & (r20_rk < 0.98)),
        ("04_r20_ge98", r20_rk >= 0.98),
        ("05_NonZT_dm20_0_08", (~is_zt) & (dm20 >= -0.02) & (dm20 <= 0.08) & (r20_rk >= 0.90)),
        ("06_NonZT_dm20_08_20", (~is_zt) & (dm20 > 0.08) & (dm20 <= 0.20) & (r20_rk >= 0.90)),
        ("07_NonZT_dm20_gt20", (~is_zt) & (dm20 > 0.20) & (r20_rk >= 0.90)),
        ("08_NonZT_dd20_m18_m06", (~is_zt) & (dd20 >= -0.18) & (dd20 <= -0.06) & (r20_rk >= 0.90)),
        ("09_NonZT_dd20_m06_0", (~is_zt) & (dd20 > -0.06) & (dd20 <= 0.0) & (r20_rk >= 0.90)),
        ("10_NonZT_avm_lt08", (~is_zt) & (avm < 0.8) & (r20_rk >= 0.90)),
        ("11_NonZT_avm_08_13", (~is_zt) & (avm >= 0.8) & (avm < 1.3) & (r20_rk >= 0.90)),
        ("12_NonZT_avm_13_20", (~is_zt) & (avm >= 1.3) & (avm < 2.0) & (r20_rk >= 0.90)),
        ("13_NonZT_avm_ge20", (~is_zt) & (avm >= 2.0) & (r20_rk >= 0.90)),
        ("14_NonZT_ShrinkRed", (~is_zt) & (r20_rk >= 0.90) & (r1 < 0) & (avm < 1.0) & (dm20 >= -0.02) & (dm20 <= 0.10)),
        ("15_NonZT_ShrinkRed_GapDown", (~is_zt) & (r20_rk >= 0.90) & (r1 < 0) & (avm < 1.0) & (dm20 >= -0.02) & (dm20 <= 0.10) & (gap >= -3.5) & (gap <= 0.5)),
        ("16_Mainline_NonZT_NearMA", (~is_zt) & (r20_rk >= 0.90) & (sw2_rk <= 10) & (dm20 >= -0.02) & (dm20 <= 0.10) & (avm < 1.5)),
        ("17_Mainline_NonZT_ContVol", (~is_zt) & (r20_rk >= 0.90) & (sw2_rk <= 10) & (pavm >= 1.2) & (avm >= 1.5)),
        ("18_BigCap_r20_90_amt90", (~is_zt) & (r20_rk >= 0.90) & (amt_rk >= 0.90) & (rfm >= 80.0) & (dm20 >= 0.0) & (dm20 <= 0.15)),
        ("19_Inst_r20_90_pm1_dm10", (~is_zt) & (r20_rk >= 0.90) & (pm >= 1) & (fc >= 15) & (dm20 >= -0.02) & (dm20 <= 0.12) & (avm < 1.5)),
        ("20_Inst_GapDown_m3_0", (~is_zt) & (r20_rk >= 0.90) & (pm >= 1) & (fc >= 15) & (dm20 >= -0.02) & (dm20 <= 0.12) & (gap >= -3.0) & (gap <= 0.5)),
        ("21_Adv_ge60_r20_90", (~is_zt) & (r20_rk >= 0.90) & (adv >= 60.0) & (dm20 >= 0.0) & (dm20 <= 0.15)),
        ("22_Adv_le20_r20_90", (~is_zt) & (r20_rk >= 0.90) & (adv <= 20.0) & (dm20 >= 0.0) & (dm20 <= 0.15)),
        ("23_Gap_m25_p05_r20_90_amt90", (~is_zt) & (r20_rk >= 0.90) & (amt_rk >= 0.90) & (dm20 >= -0.02) & (dm20 <= 0.12) & (gap >= -2.5) & (gap <= 0.5)),
        ("24_L3_Profile_Strict", (~is_zt) & (amt_rk >= 0.85) & (r20_rk >= 0.98) & (dm20 > 0.10) & (dd20 >= -0.10) & (dd20 <= -0.02) & (zt20 >= 1) & (gap >= -3.0) & (gap <= 1.0)),
        ("25_L3_Profile_ContVol", (~is_zt) & (amt_rk >= 0.85) & (r20_rk >= 0.98) & (dm20 > 0.10) & (dd20 >= -0.10) & (dd20 <= -0.02) & (zt20 >= 1) & (pavm >= 1.2) & (avm >= 1.5) & (gap >= -3.0) & (gap <= 1.0)),
        ("26_L3_Profile_AmtGE90_RFM80", (~is_zt) & (amt_rk >= 0.90) & (r20_rk >= 0.94) & (rfm >= 80.0) & (dd20 >= -0.10) & (dd20 <= -0.02) & (zt20 >= 1) & (gap >= -2.5) & (gap <= 1.0)),
        ("27_20cm_r20_95_GapDown", (~is_zt) & is20 & (r20_rk >= 0.95) & (amt_rk >= 0.85) & (dd20 >= -0.12) & (dd20 <= -0.02) & (gap >= -4.0) & (gap <= 0.0)),
        ("28_10cm_r20_95_GapDown", (~is_zt) & (~is20) & (r20_rk >= 0.95) & (amt_rk >= 0.85) & (dd20 >= -0.12) & (dd20 <= -0.02) & (gap >= -3.0) & (gap <= 0.0)),
        ("29_GapUp_gt2_r20_90", (~is_zt) & (r20_rk >= 0.90) & (amt_rk >= 0.85) & (gap >= 1.5) & (gap <= 4.5)),
    ]

    out_rows = [_stat(nm, m) for nm, m in slices]
    odf = pd.DataFrame(out_rows)
    odf.to_csv(OUT_DIR / "step1b_deep_scan_isval.csv", index=False)
    print(f"\n=== STEP 1B DEEP SCAN (IS 21-23 & VAL 24-25 daily-EW mean %, elapsed={time.time()-t0:.1f}s) ===")
    print(odf.to_string(index=False))


if __name__ == "__main__":
    main()
