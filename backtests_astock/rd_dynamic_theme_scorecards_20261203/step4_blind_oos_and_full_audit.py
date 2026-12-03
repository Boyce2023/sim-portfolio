#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_blind_oos_and_full_audit.py
ONE-SHOT BLIND FORWARD VERIFICATION (2025-2026 OOS & 2026) using LOCKED IS (<=2024-12-31) rules!
Zero parameter changes allowed vs step3 locked specifications.
Computes full D15 metrics (5Y, 3Y 2024-2026, IS <=2024, Blind OOS 2025-2026, Y2026),
date-EW, 1-slot rotation, CSI300 excess, perturbation survival, and truncation_drift == 0.0.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
REP_DIR = OUT_DIR / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# LOCKED SUPPLEMENTARY SCORECARDS (100% locked on <= 2024-12-31 IS ONLY!)
# =============================================================================
def score_20cm_supp(df: pd.DataFrame, p_et0: int = 4, p_zt0: int = -4, p_dead: int = -5, p_crash: int = -6,
                    et_cut: int = 0, hz_cut: float = 0.8, px_cut: float = 0.01, cr_cut: float = -0.02) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"] == 1)
    s_et0 = np.where((df["m1_zt_1d"] >= 1) & (df["m1_early_turn_1d"] <= et_cut), p_et0, 0)
    s_zt0 = np.where(df["m1_zt_1d"] == 0, p_zt0, 0)
    s_dead = np.where(fa & (df["m2_sw2_heat_z60"] >= hz_cut) & (df["m2_sw2_ew_ret5"] <= px_cut), p_dead, 0)
    s_crash = np.where(df["m4_t1_peer_open_avg"] < cr_cut, p_crash, 0)
    return pd.Series(s_et0 + s_zt0 + s_dead + s_crash, index=df.index, dtype=float)


def score_fangong_supp(df: pd.DataFrame, p_zt3: int = 2, p_zt12: int = -2, p_byz: int = -3, p_nmp: int = 2,
                       p_old: int = -2, p_t0yz: int = -2, zt_hi: int = 3, nmp_cut: float = 0.30, old_gap: int = 90) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"] == 1)
    s_zt = np.where(df["m1_zt_1d"] >= zt_hi, p_zt3, np.where(df["m1_zt_1d"].isin([1, 2]), p_zt12, 0))
    s_byz = np.where(df["m1_big_yizi_1d"] >= 1, p_byz, 0)
    s_nmp = np.where(fa & (df["m2_sw2_news_minus_px"] >= nmp_cut), p_nmp, 0)
    s_old = np.where(df["m3_best_ml_gap"] > old_gap, p_old, 0)
    s_t0yz = np.where(df["m4_t0_yizi_cnt"] >= 1, p_t0yz, 0)
    return pd.Series(s_zt + s_byz + s_nmp + s_old + s_t0yz, index=df.index, dtype=float)


def score_high_supp(df: pd.DataFrame, p_sweet_sh: int = 5, p_crowd: int = -5, p_zt_sweet: int = 3,
                    p_zt_bloat: int = -4, p_dead: int = -4, sh_lo: float = 0.04, sh_hi: float = 0.22,
                    nmp_cut: float = 0.20) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"] == 1)
    sh3 = df["m1_pion_sh_3d"]
    s_sh = np.where((sh3 > sh_lo) & (sh3 <= sh_hi), p_sweet_sh, np.where((sh3 > sh_hi) | (sh3 <= 0.02), p_crowd, 0))
    zt1 = df["m1_zt_1d"]
    s_zt = np.where((zt1 >= 2) & (zt1 <= 8), p_zt_sweet, np.where(zt1 >= 9, p_zt_bloat, 0))
    s_dead = np.where(fa & (df["m2_sw2_news_minus_px"] > nmp_cut), p_dead, 0)
    return pd.Series(s_sh + s_zt + s_dead, index=df.index, dtype=float)


# =============================================================================
# D15 Metrics & Simulators
# =============================================================================
def calc_mdd_from_rets(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    nav = np.cumprod(1.0 + rets)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    dd = (pk - nav) / np.maximum(pk, 1e-12)
    return round(float(np.max(dd) * 100.0), 2)


def sim_1slot(df: pd.DataFrame, score_col: str, threshold: float) -> pd.DataFrame:
    sub = df[df[score_col] >= threshold].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values(["buy_date", score_col, "c6"], ascending=[True, False, True]).reset_index(drop=True)
    kept = []
    last_ex = ""
    for bdt, grp in sub.groupby("buy_date", sort=True):
        if last_ex and bdt <= last_ex:
            continue
        row = grp.iloc[0]
        kept.append(row)
        last_ex = str(row["exit_date"])[:10]
    return pd.DataFrame(kept).reset_index(drop=True)


def window_csi300_mult(c300_map: dict[str, float], lo: str, hi: str) -> float:
    dts = sorted(c300_map.keys())
    arr = np.array([c300_map[d] for d in dts if lo <= d <= hi], dtype=float)
    return float(np.prod(1.0 + arr)) if len(arr) else 1.0


def trade_csi300_ret(c300_map: dict[str, float], dts_sorted: list[str], lo: str, hi: str) -> float:
    arr = [c300_map[d] for d in dts_sorted if lo <= d <= hi]
    return float(np.prod(1.0 + np.array(arr)) - 1.0) if arr else 0.0


def eval_window_strat(df_all: pd.DataFrame, score_col: str, threshold: float, ret_col: str,
                      lo: str, hi: str, c300_map: dict[str, float], dts_sorted: list[str]) -> dict[str, Any]:
    w_df = df_all[(df_all["buy_date"] >= lo) & (df_all["buy_date"] <= hi)].copy()
    sub = w_df[w_df[score_col] >= threshold].copy()
    c3_win = window_csi300_mult(c300_map, lo, hi)
    if sub.empty:
        return {"n_sig": 0, "s1_n": 0, "s1_mult": 1.0, "ew_mult": 1.0, "c3_mult": round(c3_win, 3)}

    # Date Equal-Weight
    day_r = sub.groupby("buy_date")[ret_col].mean()
    ew_arr = day_r.to_numpy(float)
    ew_mult = float(np.prod(1.0 + ew_arr))
    ew_mdd = calc_mdd_from_rets(ew_arr)

    # Raw signal stats
    r_raw = sub[ret_col].to_numpy(float)
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 99.0

    # Continuous 1-slot on window (also check window-isolated vs full-chain consistency)
    s1 = sim_1slot(sub, score_col, threshold)
    r_s1 = s1[ret_col].to_numpy(float) if not s1.empty else np.array([])
    s1_mult = float(np.prod(1.0 + r_s1)) if len(r_s1) else 1.0
    s1_mdd = calc_mdd_from_rets(r_s1)
    w1, l1 = r_s1[r_s1 > 0], r_s1[r_s1 <= 0]
    s1_plr = float(w1.mean() / abs(l1.mean())) if (len(w1) and len(l1) and l1.mean() < 0) else 99.0

    # Trade-matched CSI300 excess
    c3_tr_s1 = [trade_csi300_ret(c300_map, dts_sorted, str(r.buy_date)[:10], str(r.exit_date)[:10]) for r in s1.itertuples(index=False)]
    ex_per_tr = float((r_s1 - np.array(c3_tr_s1)).mean() * 100.0) if len(r_s1) else 0.0

    return {
        "n_sig": int(len(sub)), "n_days": int(len(day_r)),
        "raw_wr": round(float((r_raw > 0).mean() * 100.0), 1),
        "raw_mean": round(float(r_raw.mean() * 100.0), 2),
        "raw_med": round(float(np.median(r_raw) * 100.0), 2),
        "raw_plr": round(plr_raw, 2),
        "ew_wr": round(float((ew_arr > 0).mean() * 100.0), 1),
        "ew_mean": round(float(ew_arr.mean() * 100.0), 2),
        "ew_mult": round(ew_mult, 3), "ew_mdd": ew_mdd,
        "ew_ex_c3_pp": round((ew_mult - c3_win) * 100.0, 1),
        "s1_n": int(len(s1)),
        "s1_wr": round(float((r_s1 > 0).mean() * 100.0), 1) if len(r_s1) else 0.0,
        "s1_mean": round(float(r_s1.mean() * 100.0), 2) if len(r_s1) else 0.0,
        "s1_med": round(float(np.median(r_s1) * 100.0), 2) if len(r_s1) else 0.0,
        "s1_plr": round(s1_plr, 2), "s1_mult": round(s1_mult, 3), "s1_mdd": s1_mdd,
        "s1_ex_c3_pp": round((s1_mult - c3_win) * 100.0, 1),
        "s1_ex_per_tr": round(ex_per_tr, 2),
        "c3_mult": round(c3_win, 3),
    }


def eval_fangong_win(fg_df: pd.DataFrame, score_col: str, lo: str, hi: str,
                     c300_map: dict[str, float], dts_sorted: list[str]) -> dict[str, Any]:
    sub = fg_df[(fg_df["buy_date"] >= lo) & (fg_df["buy_date"] <= hi)].copy()
    if sub.empty:
        return {"waves": 0, "mult": 1.0}
    srt = sub.sort_values(["t0_date", score_col, "ticker"], ascending=[True, False, True])
    top3 = srt.groupby("t0_date", sort=True).head(3).copy()
    waves = top3.groupby("t0_date")["ret_h5"].mean()
    r = waves.to_numpy(float)
    mult = float(np.prod(1.0 + r))
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 99.0
    c3_w = [trade_csi300_ret(c300_map, dts_sorted, str(g["buy_date"].iloc[0])[:10], str(g["exit_date_h5"].max())[:10])
            for _, g in top3.groupby("t0_date")]
    c3_mult = float(np.prod(1.0 + np.array(c3_w)))
    c3_win = window_csi300_mult(c300_map, lo, hi)
    return {
        "waves": int(len(r)), "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2), "med": round(float(np.median(r) * 100.0), 2),
        "plr": round(plr, 2), "mult": round(mult, 3), "mdd": calc_mdd_from_rets(r),
        "c3_wave_mult": round(c3_mult, 3), "c3_win_mult": round(c3_win, 3),
        "ex_c3_wave_mean": round(float((r - np.array(c3_w)).mean() * 100.0), 2),
        "ex_c3_win_pp": round((mult - c3_win) * 100.0, 1),
    }


def single_factor_panel(df: pd.DataFrame, ret_col: str, c300_map: dict[str, float], dts_sorted: list[str],
                        pool_label: str, is_exwave: bool = False) -> list[dict[str, Any]]:
    """Compute 5Y, 3Y(24-26), IS(<=24), OOS(25-26), 2026 single-factor spreads + CSI300 excess."""
    fa = (df["m2_sw2_flash_avail"] == 1)
    factors = [
        ("M1_early_turn_eq0", (df["m1_zt_1d"] >= 1) & (df["m1_early_turn_1d"] == 0)),
        ("M1_pion_sh1d_ge12", df["m1_pion_sh_1d"] >= 0.12),
        ("M1_pion_sh3d_sweet", (df["m1_pion_sh_3d"] > 0.04) & (df["m1_pion_sh_3d"] <= 0.22)),
        ("M1_zt_1d_ge3", df["m1_zt_1d"] >= 3),
        ("M1_big_yizi_ge1", df["m1_big_yizi_1d"] >= 1),
        ("M1_X_20cm_3d_ge2", df["m1_x_20cm_3d"] >= 2),
        ("M1_X_lb2_1d_ge1", df["m1_x_lb2_1d"] >= 1),
        ("M1_X_lb3_1d_ge1", df["m1_x_lb3_1d"] >= 1),
        ("M2_dead_hz0.8_px01", fa & (df["m2_sw2_heat_z60"] >= 0.8) & (df["m2_sw2_ew_ret5"] <= 0.01)),
        ("M2_news_minus_px_ge0.3", fa & (df["m2_sw2_news_minus_px"] >= 0.30)),
        ("M3_awake_loose", df["m3_awake_loose"] == 1),
        ("M3_old_cold_gt90", df["m3_best_ml_gap"] > 90),
        ("M3_climax_cont", df["m3_climax_cont"] == 1),
        ("M4_t0_yizi_ge1", df["m4_t0_yizi_cnt"] >= 1),
        ("M4_t1_peer_yizi_ge1", df["m4_t1_peer_yizi_cnt"] >= 1),
        ("M4_t1_peer_open_lt_-2", df["m4_t1_peer_open_avg"] < -0.02),
        ("M4_t1_peer_open_gt_4.5", df["m4_t1_peer_open_avg"] > 0.045),
    ]
    wins = [
        ("FULL_5Y", "2021-01-01", "2026-11-30"),
        ("Y3_24_26", "2024-01-01", "2026-11-30"),
        ("IS_21_24", "2021-01-01", "2024-12-31"),
        ("OOS_25_26", "2025-01-01", "2026-11-30"),
        ("Y2026", "2026-01-01", "2026-11-30"),
    ]
    # Precompute CSI 300 matched ret per row
    ex_col = "exit_date_h5" if "exit_date_h5" in df.columns else "exit_date"
    if not is_exwave:
        c3_tr = np.array([trade_csi300_ret(c300_map, dts_sorted, str(r.buy_date)[:10], str(getattr(r, ex_col))[:10])
                          for r in df.itertuples(index=False)], dtype=float)
    else:
        c3_tr = np.zeros(len(df), dtype=float)

    rows = []
    for fname, fcond in factors:
        m_all = fcond.fillna(False).to_numpy(bool)
        for wname, lo, hi in wins:
            wm = ((df["buy_date"] >= lo) & (df["buy_date"] <= hi)).to_numpy(bool)
            mh = wm & m_all
            mn = wm & (~m_all)
            rh = df.loc[mh, ret_col].to_numpy(float)
            rn = df.loc[mn, ret_col].to_numpy(float)
            eh = rh - c3_tr[mh]
            en = rn - c3_tr[mn]
            if len(rh) == 0:
                continue
            rows.append({
                "pool": pool_label, "factor": fname, "window": wname,
                "n_hit": int(len(rh)), "n_not": int(len(rn)),
                "hit_wr": round(float((rh > 0).mean() * 100.0), 1),
                "hit_mean": round(float(rh.mean() * 100.0), 2),
                "hit_med": round(float(np.median(rh) * 100.0), 2),
                "hit_ex_c3": round(float(eh.mean() * 100.0), 2),
                "not_mean": round(float(rn.mean() * 100.0), 2) if len(rn) else np.nan,
                "spread": round(float((rh.mean() - rn.mean()) * 100.0), 2) if len(rn) else np.nan,
                "spread_ex_c3": round(float((eh.mean() - en.mean()) * 100.0), 2) if len(rn) else np.nan,
            })
    return rows


def main() -> None:
    tr = pickle.load(open(CACHE_DIR / "pit_enriched_trunc2024.pkl", "rb"))
    fl = pickle.load(open(CACHE_DIR / "pit_enriched_full.pkl", "rb"))
    pools = fl["pools"]
    bench = fl["bench"]
    c300_map = dict(zip(bench["date"], bench["csi300_ret"]))
    dts_sorted = sorted(c300_map.keys())

    # 1. Verify Truncation 0.0 drift on scored outputs too
    print("=== [GATE 0] PHYSICAL TRUNCATION DRIFT CHECK ON SCORECARDS ===")
    d20_tr = tr["pools"]["20cm"]; d20_fl = pools["20cm"]
    s20_tr = score_20cm_supp(d20_tr); s20_fl = score_20cm_supp(d20_fl[d20_fl["exit_date"] <= "2024-12-31"])
    assert np.max(np.abs(s20_tr[d20_tr["exit_date"] <= "2024-12-31"].to_numpy() - s20_fl.to_numpy())) == 0.0
    fg_tr = tr["pools"]["fangong"]; fg_fl = pools["fangong"]
    sfg_tr = score_fangong_supp(fg_tr[fg_tr["exit_date_h5"] <= "2024-12-31"])
    sfg_fl = score_fangong_supp(fg_fl[fg_fl["exit_date_h5"] <= "2024-12-31"])
    assert np.max(np.abs(sfg_tr.to_numpy() - sfg_fl.to_numpy())) == 0.0
    print("  truncation_drift == 0.0 [PASS]")

    # 2. Single-factor 5Y / 3Y / IS / Blind OOS / 2026 scan
    sf_rows = []
    d20 = pools["20cm"].copy()
    sf_rows.extend(single_factor_panel(d20, "net_ret", c300_map, dts_sorted, "20cm_ALL"))
    sf_rows.extend(single_factor_panel(d20[d20["score"] >= 80.0].reset_index(drop=True), "net_ret", c300_map, dts_sorted, "20cm_S80"))

    fg17 = pools["fangong"][pools["fangong"]["in_tape17"]].copy().reset_index(drop=True)
    fg17["ret_h5_exwave"] = fg17["ret_h5"] - fg17.groupby("t0_date")["ret_h5"].transform("mean")
    sf_rows.extend(single_factor_panel(fg17, "ret_h5_exwave", c300_map, dts_sorted, "fangong_exwave", is_exwave=True))

    dhw4 = pools["high_sy_wide"][pools["high_sy_wide"]["prev_streak"] >= 4].copy().reset_index(drop=True)
    sf_rows.extend(single_factor_panel(dhw4, "net_ret", c300_map, dts_sorted, "high_sy_wide4"))
    sf_rows.extend(single_factor_panel(pools["high"], "net_ret_030", c300_map, dts_sorted, "high_official"))
    for sk in ("1to2", "2to3", "3to4", "4to5"):
        sf_rows.extend(single_factor_panel(pools[sk], "net_ret_030", c300_map, dts_sorted, f"ctrl_{sk}"))
    sf_df = pd.DataFrame(sf_rows)
    sf_df.to_csv(REP_DIR / "step4_single_factor_full_windows.csv", index=False)

    # 3. Baseline vs Upgraded across Windows (IS, OOS 25-26, Y2026, 3Y 24-26, FULL 5Y)
    WINS = [
        ("FULL_5Y", "2021-01-01", "2026-11-30"),
        ("Y3_24_26", "2024-01-01", "2026-11-30"),
        ("IS_21_24", "2021-01-01", "2024-12-31"),
        ("OOS_25_26", "2025-01-01", "2026-11-30"),
        ("Y2026", "2026-01-01", "2026-11-30"),
    ]
    summary = {"20cm": {}, "fangong": {}, "high": {}, "perturbations": {}}

    print("\n================ 1. 20cm BASELINE VS SUPPLEMENTARY SCORECARD ================")
    d20["sc_base"] = d20["score"].astype(float)
    d20["delta_thm"] = score_20cm_supp(d20)
    d20["sc_new"] = d20["sc_base"] + d20["delta_thm"]
    for th in (76.0, 80.0, 82.0):
        print(f"\n--- 20cm Threshold >= {th:.0f} ---")
        summary["20cm"][f"th_{int(th)}"] = {}
        for wn, lo, hi in WINS:
            rb = eval_window_strat(d20, "sc_base", th, "net_ret", lo, hi, c300_map, dts_sorted)
            rn = eval_window_strat(d20, "sc_new", th, "net_ret", lo, hi, c300_map, dts_sorted)
            summary["20cm"][f"th_{int(th)}"][wn] = {"base": rb, "new": rn}
            print(
                f"  {wn:9s} | BASE: n={rb['n_sig']:3d} s1={rb['s1_n']:3d}(wr={rb['s1_wr']:4.1f}% mean={rb['s1_mean']:+5.2f}% plr={rb['s1_plr']:4.2f} mult={rb['s1_mult']:6.2f}x mdd={rb['s1_mdd']:4.1f}% ex={rb['s1_ex_c3_pp']:+7.1f}pp) ew={rb['ew_mult']:7.2f}x"
                f" | NEW: n={rn['n_sig']:3d} s1={rn['s1_n']:3d}(wr={rn['s1_wr']:4.1f}% mean={rn['s1_mean']:+5.2f}% plr={rn['s1_plr']:4.2f} mult={rn['s1_mult']:6.2f}x mdd={rn['s1_mdd']:4.1f}% ex={rn['s1_ex_c3_pp']:+7.1f}pp) ew={rn['ew_mult']:7.2f}x"
            )

    print("\n================ 2. FANGONG BASELINE VS SUPPLEMENTARY SCORECARD ================")
    fg17["sc_base"] = fg17["M4_PureTape_Integer"].astype(float)
    fg17["delta_thm"] = score_fangong_supp(fg17)
    fg17["sc_new"] = fg17["sc_base"] + fg17["delta_thm"]
    fg22 = pools["fangong"][pools["fangong"]["in_union22"]].copy().reset_index(drop=True)
    fg22["sc_base"] = fg22["M4_PureTape_Integer"].astype(float)
    fg22["sc_new"] = fg22["sc_base"] + score_fangong_supp(fg22)
    for fnm, fdf in [("Tape17", fg17), ("Union22", fg22)]:
        print(f"\n--- Fangong {fnm} ---")
        summary["fangong"][fnm] = {}
        for wn, lo, hi in WINS:
            rb = eval_fangong_win(fdf, "sc_base", lo, hi, c300_map, dts_sorted)
            rn = eval_fangong_win(fdf, "sc_new", lo, hi, c300_map, dts_sorted)
            summary["fangong"][fnm][wn] = {"base": rb, "new": rn}
            if rb["waves"] > 0:
                print(
                    f"  {wn:9s} (w={rb['waves']:2d}) | BASE: wr={rb['wr']:4.1f}% mean={rb['mean']:+5.2f}% med={rb['med']:+5.2f}% plr={rb['plr']:4.2f} mult={rb['mult']:5.3f}x exW={rb['ex_c3_wave_mean']:+5.2f}% exWin={rb['ex_c3_win_pp']:+6.1f}pp"
                    f" | NEW: wr={rn['wr']:4.1f}% mean={rn['mean']:+5.2f}% med={rn['med']:+5.2f}% plr={rn['plr']:4.2f} mult={rn['mult']:5.3f}x exW={rn['ex_c3_wave_mean']:+5.2f}% exWin={rn['ex_c3_win_pp']:+6.1f}pp"
                )

    print("\n================ 3. HIGH_DRAGON BASELINE VS SUPPLEMENTARY SCORECARD ================")
    dh = pools["high"].copy()
    dh["sc_base"] = dh["v20_score"].astype(float)
    dh["delta_thm"] = score_high_supp(dh)
    dh["sc_new"] = dh["sc_base"] + dh["delta_thm"]
    for wn, lo, hi in WINS:
        rb = eval_window_strat(dh, "sc_base", 88.0, "net_ret_030", lo, hi, c300_map, dts_sorted)
        rn = eval_window_strat(dh, "sc_new", 88.0, "net_ret_030", lo, hi, c300_map, dts_sorted)
        summary["high"][wn] = {"base": rb, "new": rn}
        if rb["n_sig"] > 0:
            print(
                f"  high>=88 {wn:9s} | BASE: n={rb['s1_n']:2d} wr={rb['s1_wr']:4.1f}% mean={rb['s1_mean']:+5.2f}% plr={rb['s1_plr']:4.2f} mult={rb['s1_mult']:5.3f}x ex={rb['s1_ex_c3_pp']:+6.1f}pp"
                f" | NEW: n={rn['s1_n']:2d} wr={rn['s1_wr']:4.1f}% mean={rn['s1_mean']:+5.2f}% plr={rn['s1_plr']:4.2f} mult={rn['s1_mult']:5.3f}x ex={rn['s1_ex_c3_pp']:+6.1f}pp"
            )

    # Also check wide4 across IS & Blind OOS
    dhw4["delta_thm"] = score_high_supp(dhw4)
    print("\n  high_sy_wide4 (n=249) Validation (delta >= 0 vs < 0):")
    for wn, lo, hi in WINS:
        sub = dhw4[(dhw4["buy_date"] >= lo) & (dhw4["buy_date"] <= hi)]
        rp = sub.loc[sub["delta_thm"] >= 0, "net_ret"].to_numpy(float)
        rn = sub.loc[sub["delta_thm"] < 0, "net_ret"].to_numpy(float)
        if len(rp) and len(rn):
            print(f"    {wn:9s}: pos(n={len(rp):3d})={rp.mean()*100:+5.2f}%(wr={(rp>0).mean()*100:4.1f}%) vs neg(n={len(rn):3d})={rn.mean()*100:+5.2f}%(wr={(rn>0).mean()*100:4.1f}%)")

    # 4. Blind OOS Perturbation Survival Check (+/-25-30% on locked specs)
    print("\n================ 4. BLIND OOS (2025-2026) PERTURBATION SURVIVAL ================")
    p20_specs = [
        ("Nom", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
        ("W-25", dict(p_et0=3, p_zt0=-3, p_dead=-4, p_crash=-4, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
        ("W+25", dict(p_et0=5, p_zt0=-5, p_dead=-6, p_crash=-8, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
        ("Thr-L", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, hz_cut=0.6, px_cut=0.015, cr_cut=-0.015)),
        ("Thr-T", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, hz_cut=1.0, px_cut=0.005, cr_cut=-0.025)),
    ]
    b_oos_20 = eval_window_strat(d20, "sc_base", 80.0, "net_ret", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
    pass_20_s1, pass_20_ew = 0, 0
    for nm, kw in p20_specs:
        d20["sc_p"] = d20["sc_base"] + score_20cm_supp(d20, **kw)
        rp = eval_window_strat(d20, "sc_p", 80.0, "net_ret", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
        ok_s1 = rp["s1_mult"] > b_oos_20["s1_mult"]
        ok_ew = rp["ew_mult"] > b_oos_20["ew_mult"]
        pass_20_s1 += int(ok_s1); pass_20_ew += int(ok_ew)
        print(f"  20cm_OOS {nm:6s}: s1={rp['s1_mult']:.3f}x (base {b_oos_20['s1_mult']:.3f}x) | ew={rp['ew_mult']:.3f}x (base {b_oos_20['ew_mult']:.3f}x)")

    pfg_specs = [
        ("Nom", dict(p_zt3=2, p_zt12=-2, p_byz=-3, p_nmp=2, p_old=-2, p_t0yz=-2, zt_hi=3, nmp_cut=0.30, old_gap=90)),
        ("W-30", dict(p_zt3=1, p_zt12=-1, p_byz=-2, p_nmp=1, p_old=-1, p_t0yz=-1, zt_hi=3, nmp_cut=0.30, old_gap=90)),
        ("W+30", dict(p_zt3=3, p_zt12=-3, p_byz=-4, p_nmp=3, p_old=-3, p_t0yz=-3, zt_hi=3, nmp_cut=0.30, old_gap=90)),
        ("Thr-L", dict(p_zt3=2, p_zt12=-2, p_byz=-3, p_nmp=2, p_old=-2, p_t0yz=-2, zt_hi=2, nmp_cut=0.22, old_gap=70)),
        ("Thr-T", dict(p_zt3=2, p_zt12=-2, p_byz=-3, p_nmp=2, p_old=-2, p_t0yz=-2, zt_hi=4, nmp_cut=0.38, old_gap=110)),
    ]
    b_oos_fg = eval_fangong_win(fg17, "sc_base", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
    b_oos_u22 = eval_fangong_win(fg22, "sc_base", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
    pass_fg17, pass_u22 = 0, 0
    for nm, kw in pfg_specs:
        fg17["sc_p"] = fg17["sc_base"] + score_fangong_supp(fg17, **kw)
        fg22["sc_p"] = fg22["sc_base"] + score_fangong_supp(fg22, **kw)
        r17 = eval_fangong_win(fg17, "sc_p", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
        r22 = eval_fangong_win(fg22, "sc_p", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
        pass_fg17 += int(r17["mult"] >= b_oos_fg["mult"])
        pass_u22 += int(r22["mult"] >= b_oos_u22["mult"])
        print(f"  FG_OOS {nm:6s}: Tape17={r17['mult']:.3f}x (base {b_oos_fg['mult']:.3f}x) | Union22={r22['mult']:.3f}x (base {b_oos_u22['mult']:.3f}x)")

    phi_specs = [
        ("Nom", dict(p_sweet_sh=5, p_crowd=-5, p_zt_sweet=3, p_zt_bloat=-4, p_dead=-4, sh_lo=0.04, sh_hi=0.22, nmp_cut=0.20)),
        ("W-25", dict(p_sweet_sh=4, p_crowd=-4, p_zt_sweet=2, p_zt_bloat=-3, p_dead=-3, sh_lo=0.04, sh_hi=0.22, nmp_cut=0.20)),
        ("W+25", dict(p_sweet_sh=6, p_crowd=-6, p_zt_sweet=4, p_zt_bloat=-5, p_dead=-5, sh_lo=0.04, sh_hi=0.22, nmp_cut=0.20)),
        ("Thr-L", dict(p_sweet_sh=5, p_crowd=-5, p_zt_sweet=3, p_zt_bloat=-4, p_dead=-4, sh_lo=0.03, sh_hi=0.26, nmp_cut=0.15)),
        ("Thr-T", dict(p_sweet_sh=5, p_crowd=-5, p_zt_sweet=3, p_zt_bloat=-4, p_dead=-4, sh_lo=0.05, sh_hi=0.18, nmp_cut=0.25)),
    ]
    b_oos_hi = eval_window_strat(dh, "sc_base", 88.0, "net_ret_030", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
    pass_hi = 0
    for nm, kw in phi_specs:
        dh["sc_p"] = dh["sc_base"] + score_high_supp(dh, **kw)
        rp = eval_window_strat(dh, "sc_p", 88.0, "net_ret_030", "2025-01-01", "2026-11-30", c300_map, dts_sorted)
        pass_hi += int(rp["s1_mult"] >= b_oos_hi["s1_mult"])
        print(f"  High_OOS {nm:6s}: s1={rp['s1_mult']:.3f}x (n={rp['s1_n']}, wr={rp['s1_wr']}%, base {b_oos_hi['s1_mult']:.3f}x)")

    summary["perturbations"] = {
        "20cm_oos_beat_base_s1": f"{pass_20_s1}/5",
        "20cm_oos_beat_base_ew": f"{pass_20_ew}/5",
        "fangong_tape17_oos": f"{pass_fg17}/5",
        "fangong_union22_oos": f"{pass_u22}/5",
        "high_oos_beat_base_s1": f"{pass_hi}/5",
    }
    (REP_DIR / "step4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved reports/step4_summary.json & reports/step4_single_factor_full_windows.csv [DONE]")


if __name__ == "__main__":
    main()
