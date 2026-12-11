#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_isval_calibrate.py — Strictly IS+VAL (<=2025-12-31) PWL calibration, thresholds & paired exits."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import load_px_hub  # noqa: E402
from m_pit_hub import load_name_and_sw2_maps, load_pit_mats, query_tox_t1_0925  # noqa: E402
from m_exec_eval import CUTOFF_924_HI, CUTOFF_924_LO, build_pool_by_ent, eval_full_d15, eval_paired_exits  # noqa: E402


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.nan_to_num(np.asarray(x, dtype=np.float64), nan=xp[-1]), xp, fp)


def build_df_from_mask(px: dict, pit: dict, mask: np.ndarray, i_end: int, cutoff: str) -> pd.DataFrame:
    ti, jj = np.nonzero(mask[: i_end - 1])
    dates = px["dates"]
    ent_t = ti + 1
    ds_sig, ds_buy, c6 = dates[ti], dates[ent_t], px["codes"][jj]
    tox = query_tox_t1_0925(ds_buy, c6, cutoff)
    ok = (tox == 0)
    ti, jj, ent_t, ds_sig, ds_buy, c6 = ti[ok], jj[ok], ent_t[ok], ds_sig[ok], ds_buy[ok], c6[ok]
    c6_name, c6_sw2 = load_name_and_sw2_maps(cutoff)
    tech = px["tech"]
    return pd.DataFrame({
        "date": ds_sig, "buy_date": ds_buy, "sig_ti": ti, "ent_t": ent_t, "j": jj, "code6": c6,
        "name": [c6_name.get(str(c), str(c)) for c in c6],
        "sw2": [c6_sw2.get(str(c), "未知") for c in c6],
        "buyable_t1o": np.ones(len(ti), dtype=np.int8),
        "is_20cm": (px["board_id"][jj] >= 2).astype(np.int8),
        "t1_open_gap_pct": np.round(px["op_ret"][ent_t, jj].astype(np.float64) * 100.0, 2),
        "ret1": tech["ret1"][ti, jj].astype(np.float64), "ret3": tech["ret3"][ti, jj].astype(np.float64),
        "ret20": tech["ret20"][ti, jj].astype(np.float64), "ret30": tech["ret30"][ti, jj].astype(np.float64),
        "max_r20": tech["max_ret20_in_25d"][ti, jj].astype(np.float64),
        "max_zt20": tech["max_zt20_in_25d"][ti, jj].astype(np.float64),
        "streak": pit["streak_sfc"][ti, jj].astype(np.float64),
        "rfm": pit["rfm_yi"][ti, jj].astype(np.float64), "rfm_rk": pit["rfm_rk"][ti, jj].astype(np.float64),
        "fc_rk": pit["fc_rk"][ti, jj].astype(np.float64), "abps": pit["abps"][ti, jj].astype(np.float64),
        "amt_yi": px["amt_yi"][ti, jj].astype(np.float64),
        "avm5": tech["amt_vs_ma5"][ti, jj].astype(np.float64), "avm20": tech["amt_vs_ma20"][ti, jj].astype(np.float64),
        "prev_avm20": tech["prev_avm20"][ti, jj].astype(np.float64), "avpk": tech["amt_vs_pk20"][ti, jj].astype(np.float64),
        "d_hi20": tech["days_since_hi20"][ti, jj].astype(np.float64), "dd20": tech["dd_20"][ti, jj].astype(np.float64),
        "dm5": tech["dist_ma5"][ti, jj].astype(np.float64), "dm10": tech["dist_ma10"][ti, jj].astype(np.float64),
        "dm20": tech["dist_ma20"][ti, jj].astype(np.float64), "dm60": tech["dist_ma60"][ti, jj].astype(np.float64),
        "pos60": tech["pos60"][ti, jj].astype(np.float64), "brk_120d": tech["brk_120d"][ti, jj].astype(np.float64),
        "brk_180d": tech["brk_180d"][ti, jj].astype(np.float64), "real_turn": pit["real_turn"][ti, jj].astype(np.float64),
        "clv": tech["clv"][ti, jj].astype(np.float64), "lhb_inst": pit["lhb_inst"][ti, jj].astype(np.float64),
        "lhb_lasa": pit["lhb_lasa"][ti, jj].astype(np.float64),
        "sw2_t4_pct": pit["sw2_t4_pct"][ti, jj].astype(np.float64), "sw2_r20_pct": pit["sw2_r20_pct"][ti, jj].astype(np.float64),
        "sw2_zt1d": pit["sw2_zt1d"][ti, jj].astype(np.float64), "mkt_amt_r": pit["mkt_amt_ratio"][ti].astype(np.float64),
        "mkt_adv": pit["mkt_adv_pct"][ti].astype(np.float64),
    }).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)


def score_track_a(df: pd.DataFrame, mode: str = "ALL") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rfm, fc, pos60 = df["rfm"].to_numpy(), df["fc_rk"].to_numpy(), df["pos60"].to_numpy()
    dm10, st, is20 = df["dm10"].to_numpy(), df["streak"].to_numpy(), df["is_20cm"].to_numpy()
    avm, pavm = df["avm20"].to_numpy(), df["prev_avm20"].to_numpy()
    rturn, abps = df["real_turn"].to_numpy(), df["abps"].to_numpy()
    sw4, lasa, gap = df["sw2_t4_pct"].to_numpy(), df["lhb_lasa"].to_numpy(), df["t1_open_gap_pct"].to_numpy()
    sc = (
        pwl(rfm, [8.0, 18.0, 28.0, 40.0], [22.0, 18.0, 10.0, 0.0])
        + pwl(fc, [0.15, 0.35, 0.55, 0.70], [12.0, 10.0, 5.0, 0.0])
        + pwl(pos60, [0.15, 0.40, 0.65, 0.90], [20.0, 15.0, 6.0, -6.0])
        + pwl(dm10, [0.05, 0.15, 0.28, 0.45], [16.0, 10.0, 0.0, -14.0])
        + pwl(st, [1.0, 2.0, 3.0, 5.0], [12.0, 10.0, 2.0, -12.0])
        + is20 * 14.0
        + pwl(rturn, [5.0, 15.0, 28.0, 45.0], [10.0, 6.0, 0.0, -10.0])
        + pwl(pavm, [0.8, 1.5, 2.5, 4.0], [8.0, 4.0, -2.0, -8.0])
        + pwl(lasa, [0.0, 8.0, 18.0, 32.0], [4.0, 2.0, -4.0, -12.0])
        + pwl(sw4, [0.3, 0.6, 0.85], [0.0, 4.0, 8.0])
        + pwl(gap, [-3.0, -1.0, 2.5, 5.0, 8.0], [-4.0, 8.0, 8.0, 0.0, -12.0])
    )
    if mode == "20CM":
        m = (is20 == 1) & (gap >= -2.5) & (gap <= 5.0)
    elif mode == "EARLY":
        m = ((is20 == 1) | ((st >= 2) & (st <= 3))) & (pos60 <= 0.75) & (gap >= -2.5) & (gap <= 4.5)
    else:
        m = (gap >= -2.5) & (gap <= 5.0)
    tie = 0.1 * df["brk_180d"].to_numpy() - 0.005 * rturn - 0.01 * abps + 0.01 * sw4
    return m, sc, tie


def score_track_b(df: pd.DataFrame, mode: str = "HYBRID") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rfm, fc, avpk = df["rfm"].to_numpy(), df["fc_rk"].to_numpy(), df["avpk"].to_numpy()
    dhi, dd20, dm10, dm20 = df["d_hi20"].to_numpy(), df["dd20"].to_numpy(), df["dm10"].to_numpy(), df["dm20"].to_numpy()
    rturn, abps, r1 = df["real_turn"].to_numpy(), df["abps"].to_numpy(), df["ret1"].to_numpy()
    mr20, sw4, mkt_r = df["max_r20"].to_numpy(), df["sw2_t4_pct"].to_numpy(), df["mkt_amt_r"].to_numpy()
    gap = df["t1_open_gap_pct"].to_numpy()
    sc = (
        pwl(rfm, [8.0, 20.0, 30.0, 45.0], [18.0, 14.0, 8.0, 0.0])
        + pwl(fc, [0.15, 0.35, 0.55, 0.70], [10.0, 8.0, 4.0, 0.0])
        + pwl(avpk, [0.12, 0.25, 0.40, 0.60], [22.0, 16.0, 6.0, -10.0])
        + pwl(rturn, [3.0, 8.0, 16.0, 30.0], [16.0, 10.0, 0.0, -14.0])
        + pwl(abps, [1.5, 4.0, 9.0, 20.0], [14.0, 8.0, 0.0, -12.0])
        + pwl(dm10, [-0.08, -0.02, 0.04, 0.14], [14.0, 10.0, 2.0, -12.0])
        + pwl(dhi, [2.0, 4.0, 8.0, 12.0], [2.0, 10.0, 10.0, 4.0])
        + pwl(-dd20, [0.06, 0.12, 0.22, 0.28], [2.0, 10.0, 12.0, 4.0])
        + pwl(mr20, [0.35, 0.55, 0.90, 1.50], [8.0, 12.0, 6.0, -6.0])
        + pwl(mkt_r, [0.75, 0.95, 1.15], [-6.0, 2.0, 8.0])
        + pwl(sw4, [0.4, 0.7, 0.9], [0.0, 4.0, 8.0])
    )
    if mode == "REBOUND":
        sc = sc + pwl(r1, [0.01, 0.03, 0.06, 0.10], [-6.0, 8.0, 12.0, 2.0])
        m = (r1 >= 0.02) & (avpk <= 0.55) & (gap >= -2.5) & (gap <= 3.5)
    elif mode == "SHRINK_DIP":
        sc = sc + pwl(r1, [-0.05, -0.01, 0.02, 0.06], [10.0, 12.0, 4.0, -10.0])
        m = (r1 <= 0.02) & (avpk <= 0.40) & (dm20 >= -0.02) & (gap >= -2.0) & (gap <= 2.5)
    else:
        sc = sc + pwl(r1, [-0.05, 0.0, 0.04, 0.09], [8.0, 10.0, 2.0, -10.0])
        m = (avpk <= 0.50) & (dm20 >= -0.02) & (gap >= -2.0) & (gap <= 3.0)
    tie = -0.01 * abps - 0.005 * rturn + 0.05 * sw4 + 0.1 * df["brk_180d"].to_numpy()
    return m, sc, tie


def score_track_c(df: pd.DataFrame, mode: str = "20CM_1ST") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rfm, fc, brk180 = df["rfm"].to_numpy(), df["fc_rk"].to_numpy(), df["brk_180d"].to_numpy()
    rturn, abps, dm60 = df["real_turn"].to_numpy(), df["abps"].to_numpy(), df["dm60"].to_numpy()
    avm, pavm, is20 = df["avm20"].to_numpy(), df["prev_avm20"].to_numpy(), df["is_20cm"].to_numpy()
    mzt, r1, sw4, mkt_r = df["max_zt20"].to_numpy(), df["ret1"].to_numpy(), df["sw2_t4_pct"].to_numpy(), df["mkt_amt_r"].to_numpy()
    gap = df["t1_open_gap_pct"].to_numpy()
    sc = (
        pwl(rfm, [8.0, 16.0, 25.0, 35.0], [18.0, 14.0, 8.0, 0.0])
        + pwl(fc, [0.15, 0.40, 0.65], [6.0, 8.0, 4.0])
        + pwl(brk180, [0.90, 0.96, 1.00], [0.0, 10.0, 16.0])
        + pwl(rturn, [3.0, 8.0, 15.0, 28.0], [18.0, 12.0, 0.0, -16.0])
        + pwl(abps, [1.5, 4.5, 10.0, 22.0], [18.0, 10.0, 0.0, -16.0])
        + pwl(dm60, [0.05, 0.18, 0.32, 0.50], [16.0, 10.0, 0.0, -14.0])
        + pwl(mzt, [0.0, 1.0, 3.0, 6.0], [14.0, 8.0, -4.0, -16.0])
        + pwl(pavm, [0.8, 1.4, 2.0, 3.0], [14.0, 8.0, -6.0, -14.0])
        + pwl(r1, [0.04, 0.07, 0.11, 0.18], [12.0, 8.0, 0.0, -10.0])
        + pwl(mkt_r, [0.75, 0.95, 1.15], [-6.0, 2.0, 10.0])
        + pwl(sw4, [0.3, 0.6, 0.85], [4.0, 6.0, 4.0])
        + is20 * 8.0
    )
    if mode == "20CM_1ST":
        m = (is20 == 1) & (pavm < 1.5) & (gap >= -2.0) & (gap <= 4.5)
    elif mode == "20CM_SUST":
        m = (is20 == 1) & (pavm >= 1.5) & (gap >= -2.0) & (gap <= 4.5)
    elif mode == "ALL_1ST":
        m = (pavm < 1.5) & (gap >= -2.0) & (gap <= 4.5)
    else:
        m = (gap >= -2.0) & (gap <= 4.5)
    tie = 0.1 * brk180 - 0.01 * abps - 0.005 * rturn + 0.02 * mkt_r
    return m, sc, tie


def _eval_and_print(label: str, df: pd.DataFrame, m: np.ndarray, sc: np.ndarray, tie: np.ndarray, thr: float, exit_m: str, px: dict, i_end: int) -> dict[str, Any]:
    m_use = m & (sc >= thr)
    pool = build_pool_by_ent(df, m_use, sc, tie, i_end - 1)
    rows, vecs = eval_full_d15(label, df, pool, exit_m, px, i_end - 1, include_oos=False)
    rdf = pd.DataFrame(rows)
    sub = rdf[(rdf["bps"] == 80) & (rdf["Port"].isin(["EW_Top1", "2Slot", "Act_1S"]))]
    def _g(w: str, p: str, col: str = "mult") -> float:
        r = sub[(sub["Window"] == w) & (sub["Port"] == p)]
        return float(r[col].iloc[0]) if len(r) else 1.0
    r120 = rdf[(rdf["bps"] == 120) & (rdf["Window"] == "DEV_21_25_EX924") & (rdf["Port"] == "EW_Top1")]
    ew120 = float(r120["mult"].iloc[0]) if len(r120) else 1.0
    print(f"  {label:28s} {exit_m:15s} nD={len(pool):4d} | EW_IS={_g('IS_21_23','EW_Top1'):6.3f}x EW_VAL={_g('VAL_24_25_EX924','EW_Top1'):6.3f}x EW_DEV={_g('DEV_21_25_EX924','EW_Top1'):6.3f}x(120:{ew120:.3f}x) WR={_g('DEV_21_25_EX924','EW_Top1','wr_pct'):4.1f}% | 2S_IS={_g('IS_21_23','2Slot'):6.3f}x 2S_VAL={_g('VAL_24_25_EX924','2Slot'):6.3f}x | 1S_IS={_g('IS_21_23','Act_1S'):6.3f}x 1S_VAL={_g('VAL_24_25_EX924','Act_1S'):6.3f}x")
    return {"pool": pool, "rdf": rdf, "vecs": vecs}


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dates = px["dates"]
    i_end = int(np.searchsorted(dates, "2025-12-31", side="right"))  # strictly <= 2025-12-31!
    tech = px["tech"]
    safe = pit["safe_hyg"][:i_end]
    ld = pit["listed_days"][:i_end]
    rfm = pit["rfm_yi"][:i_end]
    fc_rk = pit["fc_rk"][:i_end]
    st_px = pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    # Build IS+VAL candidate dfs
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 40.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    df_a = build_df_from_mask(px, pit, m_a, i_end, "2025-12-31")
    print(f"=== TRACK A IS+VAL CALIBRATION (N={len(df_a):,}) ===")
    for md in ("ALL", "EARLY", "20CM"):
        m, sc, tie = score_track_a(df_a, md)
        q70 = float(np.nanpercentile(sc[m], 70)) if m.any() else 0.0
        for thr_lbl, tv in [("all", -1e9), (f"p70({q70:.0f})", q70)]:
            for ex in ("NON_ZT", "MA5_BRK", "THICK_20_10_H20"):
                _eval_and_print(f"A_{md}_{thr_lbl}", df_a, m, sc, tie, tv, ex, px, i_end)
    # Paired exit mirror on A_ALL_p70
    ma, sca, tiea = score_track_a(df_a, "ALL")
    pa = build_pool_by_ent(df_a, ma & (sca >= np.nanpercentile(sca[ma], 70)), sca, tiea, i_end - 1)
    print(eval_paired_exits("A_ALL_p70", df_a, pa, px, i_end - 1, ["FIX_5D", "FIX_10D", "NON_ZT", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20"], "FIX_5D", True, [("IS_21_23","2021-01-04","2023-12-31"),("VAL_24_25","2024-01-01","2025-12-31")]).query("bps==80")[["Exit","Win","N","Mean_r%","Delta_Mean_pp","Delta_ExTop1_pp","Chg_WR%"]].to_string(index=False))

    # Track B
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03)
    df_b = build_df_from_mask(px, pit, m_b, i_end, "2025-12-31")
    print(f"\n=== TRACK B IS+VAL CALIBRATION (N={len(df_b):,}) ===")
    for md in ("REBOUND", "SHRINK_DIP", "HYBRID"):
        m, sc, tie = score_track_b(df_b, md)
        q80 = float(np.nanpercentile(sc[m], 80)) if m.any() else 0.0
        q90 = float(np.nanpercentile(sc[m], 90)) if m.any() else 0.0
        for thr_lbl, tv in [("all", -1e9), (f"p80({q80:.0f})", q80), (f"p90({q90:.0f})", q90)]:
            ex_use = "MA10_BRK" if thr_lbl != "all" else "THICK_20_10_H20"
            _eval_and_print(f"B_{md}_{thr_lbl}", df_b, m, sc, tie, tv, ex_use, px, i_end)
            if thr_lbl.startswith("p80"):
                _eval_and_print(f"B_{md}_{thr_lbl}", df_b, m, sc, tie, tv, "THICK_20_10_H20", px, i_end)
    mb, scb, tieb = score_track_b(df_b, "HYBRID")
    pb = build_pool_by_ent(df_b, mb & (scb >= np.nanpercentile(scb[mb], 85)), scb, tieb, i_end - 1)
    print(eval_paired_exits("B_HYBRID_p85", df_b, pb, px, i_end - 1, ["FIX_5D", "FIX_10D", "FIX_15D", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20", "WAVE_MA10_H25"], "FIX_10D", True, [("IS_21_23","2021-01-04","2023-12-31"),("VAL_24_25","2024-01-01","2025-12-31")]).query("bps==80")[["Exit","Win","N","Mean_r%","Delta_Mean_pp","Delta_ExTop1_pp","Chg_WR%"]].to_string(index=False))

    # Track C
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    df_c = build_df_from_mask(px, pit, m_c, i_end, "2025-12-31")
    print(f"\n=== TRACK C IS+VAL CALIBRATION (N={len(df_c):,}) ===")
    for md in ("20CM_1ST", "20CM_SUST", "ALL_1ST", "ALL"):
        m, sc, tie = score_track_c(df_c, md)
        q75 = float(np.nanpercentile(sc[m], 75)) if m.any() else 0.0
        for thr_lbl, tv in [("all", -1e9), (f"p75({q75:.0f})", q75)]:
            _eval_and_print(f"C_{md}_{thr_lbl}", df_c, m, sc, tie, tv, "THICK_20_10_H20", px, i_end)
            if thr_lbl.startswith("p75"):
                _eval_and_print(f"C_{md}_{thr_lbl}", df_c, m, sc, tie, tv, "L41_E0_15D", px, i_end)
    mc, scc, tiec = score_track_c(df_c, "ALL_1ST")
    pc = build_pool_by_ent(df_c, mc & (scc >= np.nanpercentile(scc[mc], 75)), scc, tiec, i_end - 1)
    print(eval_paired_exits("C_ALL1ST_p75", df_c, pc, px, i_end - 1, ["FIX_10D", "FIX_15D", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20", "L41_E0_15D"], "FIX_15D", True, [("IS_21_23","2021-01-04","2023-12-31"),("VAL_24_25","2024-01-01","2025-12-31")]).query("bps==80")[["Exit","Win","N","Mean_r%","Delta_Mean_pp","Delta_ExTop1_pp","Chg_WR%"]].to_string(index=False))
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
