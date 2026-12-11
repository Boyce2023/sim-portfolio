#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates, trace_swing_trade  # noqa: E402
from w1b_eval_lib import build_pool_by_ent, eval_ew_pool, slice_metrics  # noqa: E402


def load_isval_data() -> tuple[dict[str, Any], pd.DataFrame, int]:
    """Load strictly <= 2025-12-31 slice (ZERO 2026 rows!)."""
    z = np.load(CACHE_DIR / "w1b_px_20261210.npz", allow_pickle=False)
    dates_all = z["dates"].astype("<U10")
    T_cut = int(np.sum(dates_all <= "2025-12-31"))
    px = {k: z[k][:T_cut] if z[k].ndim >= 1 and len(z[k]) == len(dates_all) else z[k] for k in z.files}
    px["T"] = T_cut
    px["N"] = len(px["codes"])
    z.close()

    df = pd.read_parquet(CACHE_DIR / "w1b_panel_20261210.parquet", filters=[("date", "<=", "2025-12-31")])
    df = df.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    assert df["date"].max() <= "2025-12-31", "2026 LEAKAGE!"
    i1_cut = T_cut - 1
    return px, df, i1_cut


def audit_seasonality(df: pd.DataFrame) -> list[dict[str, Any]]:
    ym = df["date"].astype(str).str[5:7]
    checks = [
        ("fund_cnt_strict_pit >= 5", df["fund_cnt_strict_pit"] >= 5),
        ("fund_cnt_strict_pit >= 10", df["fund_cnt_strict_pit"] >= 10),
        ("fc_strict_pct_rk >= 0.50", df["fc_strict_pct_rk"] >= 0.50),
        ("fc_strict_pct_rk >= 0.60", df["fc_strict_pct_rk"] >= 0.60),
        ("fc_strict_pct_rk_20 >= 0.50", df["fc_strict_pct_rk_20"] >= 0.50),
        ("fund_full_cnt >= 10", df["fund_full_cnt"] >= 10),
        ("fund_full_cnt >= 30", df["fund_full_cnt"] >= 30),
        ("top50_pm_cnt >= 1", df["top50_pm_cnt"] >= 1),
        ("fund_yoy_log >= 0.0", df["fund_yoy_log"] >= 0.0),
        ("fund_yoy_log >= 0.2", df["fund_yoy_log"] >= 0.2),
        ("fund_hold_pct_float >= 1.0", df["fund_hold_pct_float"] >= 1.0),
        ("margin_elig == 1", df["margin_elig"] == 1),
    ]
    rows = []
    for nm, s in checks:
        m = s.fillna(False).groupby(ym).mean()
        rows.append({
            "feature": nm, "mean_rate": round(float(s.mean()), 4),
            "min_mo": round(float(m.min()), 4), "max_mo": round(float(m.max()), 4),
            "spread_12m": round(float(m.max() - m.min()), 4),
            "pass_le_035": bool((m.max() - m.min()) <= 0.35),
        })
    return rows


def precompute_exit_returns(px: dict[str, Any], df: pd.DataFrame, i1_cut: int, exit_mode: str = "D3") -> tuple[np.ndarray, np.ndarray]:
    """Precompute net80 and net120 returns for every buyable row on IS+VAL for fast building block scan."""
    n = len(df)
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    jj = df["j"].to_numpy(np.int32)
    buy_ok = (df["buyable_t1o"].to_numpy(np.int8) == 1) & (ent_ti < i1_cut)
    # Use vectorized D3 close lookup where possible, fallback to exact trace on DT/halt
    c_b80, c_s80 = calc_fee_rates(80.0)
    c_b120, c_s120 = calc_fee_rates(120.0)
    base_hold = {"D1": 1, "D2": 2, "D3": 3, "D5": 5}[exit_mode]
    T = i1_cut + 1
    ao, ac_ff, ht, is_dt, sell_o = px["ao"], px["ac_ff"], px["ht"], px["is_dt"], px["sellable_open"]
    r80 = np.full(n, np.nan, dtype=np.float64)
    r120 = np.full(n, np.nan, dtype=np.float64)
    idxs = np.flatnonzero(buy_ok)
    et = ent_ti[idxs]
    jv = jj[idxs]
    tgt = np.minimum(et + base_hold, i1_cut)
    px_in = ao[et, jv].astype(np.float64)
    clean_ex = (tgt < i1_cut) & ht[tgt, jv] & (~is_dt[tgt, jv]) & np.isfinite(ac_ff[tgt, jv]) & (ac_ff[tgt, jv] > 0)
    idx_c = idxs[clean_ex]
    ex_px_c = ac_ff[tgt[clean_ex], jv[clean_ex]].astype(np.float64)
    pin_c = px_in[clean_ex]
    r80[idx_c] = (ex_px_c * (1.0 - c_s80)) / (pin_c * (1.0 + c_b80)) - 1.0
    r120[idx_c] = (ex_px_c * (1.0 - c_s120)) / (pin_c * (1.0 + c_b120)) - 1.0
    for ii in idxs[~clean_ex]:
        _, _, nr80, _ = trace_swing_trade(px, int(jj[ii]), int(ent_ti[ii]), i1_cut, exit_mode, -0.01, c_b80, c_s80)
        _, _, nr120, _ = trace_swing_trade(px, int(jj[ii]), int(ent_ti[ii]), i1_cut, exit_mode, -0.01, c_b120, c_s120)
        r80[ii], r120[ii] = nr80, nr120
    return r80, r120


def eval_fast_ew_block(
    name: str, mask: np.ndarray, df: pd.DataFrame, px: dict[str, Any],
    r80: np.ndarray, r120: np.ndarray, i1_cut: int,
) -> dict[str, Any]:
    """Fast cohort-level EW evaluation (80/120bps, ExTop5 crowded days, ExC300 crash days) on IS & VAL."""
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    c3_1d = np.zeros_like(c300)
    c3_1d[1:] = c300[1:] / np.maximum(c300[:-1], 1e-6) - 1.0

    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    m = mask & (df["buyable_t1o"].to_numpy(np.int8) == 1) & (ent_ti < i1_cut) & np.isfinite(r80)
    if not m.any():
        return {"Block": name, "IS_nD": 0, "VAL_nD": 0}
    sub = pd.DataFrame({
        "ent_ti": ent_ti[m], "date": dates[ent_ti[m]],
        "r80": r80[m], "r120": r120[m], "c3_ret": c3_1d[ent_ti[m]],
    })
    day = sub.groupby(["ent_ti", "date"], as_index=False).agg(
        n=("r80", "size"), r80=("r80", "mean"), r120=("r120", "mean"), c3_ret=("c3_ret", "first")
    )
    # 3-day D3 cohort compound scaling (approx daily EW = prod(1+r)^(1/3) or exact overlap EW)
    # Use exact EW_Pool for top-level precision when n_days <= 1250, here fast non-overlapping/overlapping cohort check:
    def _win(d_df: pd.DataFrame, lo: str, hi: str, excl_924: bool) -> dict[str, Any]:
        w = d_df[(d_df["date"] >= lo) & (d_df["date"] <= hi)]
        if excl_924:
            w = w[~((w["date"] >= CUTOFF_924_LO) & (w["date"] <= CUTOFF_924_HI))]
        if w.empty:
            return {"nD": 0, "nT": 0, "mean80": 0.0, "mean120": 0.0, "wr80": 0.0, "ex5_80": 0.0, "exc_80": 0.0}
        # Strip top-5 best days (and top-5 most crowded days) & CSI300 crash days (<-2.0%)
        r80_v = w["r80"].to_numpy()
        r120_v = w["r120"].to_numpy()
        ex5_best = np.sort(r80_v)[:-5] if len(r80_v) > 5 else r80_v
        w_nocrowd = w.sort_values("n").iloc[:-5] if len(w) > 5 else w
        w_nocrash = w[w["c3_ret"] > -0.02]
        # CSI300 3d excess over exact window trading dates
        idx_w = np.flatnonzero((dates >= lo) & (dates <= hi) & (~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI)) if excl_924 else True))
        return {
            "nD": int(len(w)), "nT": int(w["n"].sum()),
            "mean80": round(float(r80_v.mean() * 100.0), 3),
            "mean120": round(float(r120_v.mean() * 100.0), 3),
            "wr80": round(float((r80_v > 0).mean() * 100.0), 1),
            "ex5_best80": round(float(ex5_best.mean() * 100.0), 3),
            "ex5_crd80": round(float(w_nocrowd["r80"].mean() * 100.0), 3),
            "nocrash80": round(float(w_nocrash["r80"].mean() * 100.0), 3) if not w_nocrash.empty else 0.0,
        }

    s_is = _win(day, "2021-01-04", "2023-12-31", True)
    s_v_ex = _win(day, "2024-01-01", "2025-12-31", True)
    s_v_fu = _win(day, "2024-01-01", "2025-12-31", False)
    return {
        "Block": name,
        "IS_nD": s_is["nD"], "IS_nT": s_is["nT"], "IS_m80": s_is["mean80"], "IS_m120": s_is["mean120"],
        "IS_WR": s_is["wr80"], "IS_Ex5B": s_is["ex5_best80"], "IS_Ex5C": s_is["ex5_crd80"],
        "VL_nD": s_v_ex["nD"], "VL_nT": s_v_ex["nT"], "VL_m80": s_v_ex["mean80"], "VL_m120": s_v_ex["mean120"],
        "VL_WR": s_v_ex["wr80"], "VL_Ex5B": s_v_ex["ex5_best80"], "VL_Ex5C": s_v_ex["ex5_crd80"],
        "VLF_m80": s_v_fu["mean80"], "VLF_nD": s_v_fu["nD"],
    }


def main() -> None:
    t0 = time.time()
    px, df, i1_cut = load_isval_data()
    print(f"[Step1a] Loaded IS+VAL: {len(df):,} rows, max_date={df['date'].max()} ({time.time()-t0:.1f}s)")

    # 1. Seasonality audit
    seas = audit_seasonality(df)
    seas_df = pd.DataFrame(seas)
    seas_df.to_csv(OUT_DIR / "isval_fund_seasonality.csv", index=False)
    print("\n=== 12-Month Seasonality Audit (2021-2025) ===")
    print(seas_df.to_string(index=False))

    # Precompute D3 exact returns at 80/120bps for rapid building-block scan
    r80_d3, r120_d3 = precompute_exit_returns(px, df, i1_cut, "D3")
    r80_d1, r120_d1 = precompute_exit_returns(px, df, i1_cut, "D1")

    # Variables
    rk_amt = df["amt_pct_rk"].to_numpy(np.float64)
    rk_amt20 = df["amt_pct_rk_20"].to_numpy(np.float64)
    amt_yi = df["amt_yi"].to_numpy(np.float64)
    fc_pit = df["fund_cnt_strict_pit"].to_numpy(np.float64)
    fc_rk = df["fc_strict_pct_rk"].to_numpy(np.float64)
    f_full = df["fund_full_cnt"].to_numpy(np.float64)
    f_yoy = df["fund_yoy_log"].to_numpy(np.float64)
    pm1 = df["top50_pm_cnt"].to_numpy(np.float64)
    fhp = df["fund_hold_pct_float"].to_numpy(np.float64)
    mrg = df["margin_elig"].fillna(0).to_numpy(np.int8) == 1
    dm20 = df["dist_ma20"].to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].to_numpy(np.float64)
    avm = df["avm20"].to_numpy(np.float64)
    fvs = df["first_vol_surge"].to_numpy(np.int8) == 1
    sw2_rk4 = df["sw2_rk_t4"].fillna(999).to_numpy(np.float64)
    sw2_rk2 = df["sw2_rk_t2"].fillna(999).to_numpy(np.float64)
    sub_rk4 = df["kpl_sub_rk_t4"].fillna(99).to_numpy(np.float64)
    sub_rk2 = df["kpl_sub_rk_t2"].fillna(99).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50.0).to_numpy(np.float64)

    all_on = np.ones(len(df), dtype=bool)
    liq90 = rk_amt >= 0.90
    liq93 = rk_amt >= 0.93
    inst_raw = (fc_pit >= 5) & (pm1 >= 1) & mrg
    inst_rk50 = (fc_rk >= 0.50) & (pm1 >= 1) & mrg
    inst_full10 = (f_full >= 10) & (pm1 >= 1) & mrg
    ma20_mild = (dm20 >= -0.03) & (dm20 <= 0.08) & (dd20 >= -0.18) & (dd20 <= -0.04) & (avm >= 0.85) & (avm <= 1.60) & (~fvs)
    t2_sw2_t4 = sw2_rk4 <= 10
    t2_sw2_t2 = sw2_rk2 <= 10
    t2_sw2_any = (sw2_rk4 <= 10) | (sw2_rk2 <= 10)
    t2_dual = (sw2_rk4 <= 10) | (sub_rk4 <= 10)

    blocks = [
        ("00_MOTHER_20CM_CLEAN", all_on),
        ("01a_LIQ_PCT_RK90", liq90),
        ("01b_LIQ_PCT_RK93", liq93),
        ("01c_LIQ_20CM_RK90", rk_amt20 >= 0.90),
        ("01d_LIQ_AMT_GE8", amt_yi >= 8.0),
        ("01e_LIQ_AMT_GE10", amt_yi >= 10.0),
        ("02a_INST_FC5_RAW", fc_pit >= 5),
        ("02b_INST_FCRK50", fc_rk >= 0.50),
        ("02c_INST_FFULL10", f_full >= 10),
        ("02d_INST_PM1", pm1 >= 1),
        ("02e_INST_MRG1", mrg),
        ("02f_INST_FHP1", fhp >= 1.0),
        ("02g_INST_YOY_POS", f_yoy > 0.0),
        ("02h_INST_RAW_3AND", inst_raw),
        ("02i_INST_RK50_3AND", inst_rk50),
        ("02j_INST_FULL10_3AND", inst_full10),
        ("03a_TR_DM20_M3_P8", (dm20 >= -0.03) & (dm20 <= 0.08)),
        ("03b_TR_DD20_M18_M4", (dd20 >= -0.18) & (dd20 <= -0.04)),
        ("03c_TR_AVM_085_160", (avm >= 0.85) & (avm <= 1.60)),
        ("03d_TR_NO_FVS", ~fvs),
        ("03e_TR_FVS_ONLY", fvs),
        ("03f_TR_MA20_4AND", ma20_mild),
        ("04a_T2_SW2_T4_TOP10", t2_sw2_t4),
        ("04b_T2_SW2_T2_TOP10", t2_sw2_t2),
        ("04c_T2_SW2_ANY10", t2_sw2_any),
        ("04d_T2_SW2_BOTH10", (sw2_rk4 <= 10) & (sw2_rk2 <= 10)),
        ("04e_T2_SW2_T4_TOP20", sw2_rk4 <= 20),
        ("04f_T2_KPL_SUB_T4_10", sub_rk4 <= 10),
        ("04g_T2_SW2_OR_KPL10", t2_dual),
        # Joint stacks
        ("05a_LIQ90_INST_RAW", liq90 & inst_raw),
        ("05b_LIQ90_INST_RK50", liq90 & inst_rk50),
        ("05c_LIQ90_INST_FULL10", liq90 & inst_full10),
        ("05d_LIQ90_INST_RAW_MA20", liq90 & inst_raw & ma20_mild),
        ("05e_LIQ90_INST_RK50_MA20", liq90 & inst_rk50 & ma20_mild),
        ("05f_LIQ90_INST_RAW_MA20_T2T4", liq90 & inst_raw & ma20_mild & t2_sw2_t4),
        ("05g_LIQ90_INST_RK50_MA20_T2T4", liq90 & inst_rk50 & ma20_mild & t2_sw2_t4),
        ("05h_LIQ90_INST_RK50_MA20_T2ANY", liq90 & inst_rk50 & ma20_mild & t2_sw2_any),
        ("05i_LIQ93_INST_RK50_MA20_T2ANY", liq93 & inst_rk50 & ma20_mild & t2_sw2_any),
        ("05j_AMT8_INST_RAW_MA20_T2T4", (amt_yi >= 8.0) & inst_raw & ma20_mild & t2_sw2_t4),
        ("05k_LIQ90_INST_RK50_MA20_DUALT2", liq90 & inst_rk50 & ma20_mild & t2_dual),
        # Gap sweet zones on 05g & 05h
        ("06a_05g_GAP_M1_P25", liq90 & inst_rk50 & ma20_mild & t2_sw2_t4 & (gap >= -1.0) & (gap <= 2.5)),
        ("06b_05g_GAP_M2_P30", liq90 & inst_rk50 & ma20_mild & t2_sw2_t4 & (gap >= -2.0) & (gap <= 3.0)),
        ("06c_05h_GAP_M1_P25", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (gap >= -1.0) & (gap <= 2.5)),
        ("06d_05h_GAP_M2_P30", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (gap >= -2.0) & (gap <= 3.0)),
        # Breadth gate on 05g & 05h
        ("07a_05h_ADV30", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (adv >= 30.0)),
        ("07b_05h_ADV35", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (adv >= 35.0)),
        ("07c_05h_ADV40", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (adv >= 40.0)),
        ("07d_05h_GAP23_ADV35", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (gap >= -2.0) & (gap <= 3.0) & (adv >= 35.0)),
        ("07e_05g_GAP23_ADV35", liq90 & inst_rk50 & ma20_mild & t2_sw2_t4 & (gap >= -2.0) & (gap <= 3.0) & (adv >= 35.0)),
        ("07f_05h_ADV_LT30_ONLY", liq90 & inst_rk50 & ma20_mild & t2_sw2_any & (adv < 30.0)),
    ]

    res_d3 = [eval_fast_ew_block(nm, mk, df, px, r80_d3, r120_d3, i1_cut) for nm, mk in blocks]
    df_d3 = pd.DataFrame(res_d3)
    df_d3.to_csv(OUT_DIR / "isval_block_scan_d3.csv", index=False)
    print("\n=== IS (2021-2023) & VAL (2024-2025) Building Block Scan [D3 Close, cohort EW @ 80/120bps] ===")
    print(df_d3.to_string(index=False))

    # Also check D1 on key stacks to see horizon sensitivity!
    key_blocks = [b for b in blocks if b[0].startswith(("00_", "01", "02h", "02i", "03f", "04", "05", "06", "07"))]
    res_d1 = [eval_fast_ew_block(nm, mk, df, px, r80_d1, r120_d1, i1_cut) for nm, mk in key_blocks]
    df_d1 = pd.DataFrame(res_d1)
    df_d1.to_csv(OUT_DIR / "isval_block_scan_d1.csv", index=False)
    print("\n=== IS & VAL Key Stacks [D1 Close, cohort EW @ 80/120bps] ===")
    print(df_d1.to_string(index=False))
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
