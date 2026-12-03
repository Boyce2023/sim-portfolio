#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_is_scorecard_design.py
Strictly IN-SAMPLE (<= 2024-12-31 ONLY, reads ONLY pit_enriched_trunc2024.pkl)
scorecard construction, orthogonality check vs base scores, and +/-20%-30% perturbation tests.
Locks exact integer supplementary scorecards BEFORE touching 2025-2026 OOS data.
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


def sim_1slot(df: pd.DataFrame, score_col: str, threshold: float, ret_col: str = "net_ret") -> pd.DataFrame:
    """Strictly causal 1-slot simulation: buy_date > prev_exit_date, pick top score_col."""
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


def eval_date_ew_and_slot(df: pd.DataFrame, score_col: str, threshold: float, ret_col: str, c300_map: dict[str, float]) -> dict[str, Any]:
    sub = df[df[score_col] >= threshold].copy()
    if sub.empty:
        return {"n": 0}
    # Date equal-weight
    day_r = sub.groupby("buy_date")[ret_col].mean()
    n_days = len(day_r)
    ew_mult = float(np.prod(1.0 + day_r.to_numpy(float)))
    ew_mean = float(day_r.mean() * 100.0)
    ew_wr = float((day_r > 0).mean() * 100.0)

    # All-signal raw
    r_raw = sub[ret_col].to_numpy(float)
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 99.0

    # 1-slot
    s1 = sim_1slot(sub, score_col, threshold, ret_col)
    r_s1 = s1[ret_col].to_numpy(float) if not s1.empty else np.array([])
    s1_mult = float(np.prod(1.0 + r_s1)) if len(r_s1) else 1.0
    s1_wr = float((r_s1 > 0).mean() * 100.0) if len(r_s1) else 0.0
    s1_mean = float(r_s1.mean() * 100.0) if len(r_s1) else 0.0
    w1, l1 = r_s1[r_s1 > 0], r_s1[r_s1 <= 0]
    s1_plr = float(w1.mean() / abs(l1.mean())) if (len(w1) and len(l1) and l1.mean() < 0) else 99.0

    # CSI 300 excess over same calendar range
    dts = sorted(c300_map.keys())
    lo, hi = str(sub["buy_date"].min()), str(sub["exit_date"].max())
    c3_r = [c300_map[d] for d in dts if lo <= d <= hi]
    c3_mult = float(np.prod(1.0 + np.array(c3_r))) if c3_r else 1.0

    return {
        "n_sig": int(len(sub)), "n_days": int(n_days),
        "raw_wr": round(float((r_raw > 0).mean() * 100.0), 1),
        "raw_mean": round(float(r_raw.mean() * 100.0), 2),
        "raw_med": round(float(np.median(r_raw) * 100.0), 2),
        "raw_plr": round(plr, 2),
        "ew_wr": round(ew_wr, 1), "ew_mean": round(ew_mean, 2), "ew_mult": round(ew_mult, 2),
        "s1_n": int(len(s1)), "s1_wr": round(s1_wr, 1), "s1_mean": round(s1_mean, 2),
        "s1_plr": round(s1_plr, 2), "s1_mult": round(s1_mult, 2),
        "c3_mult": round(c3_mult, 2), "s1_ex_c3_pp": round((s1_mult - c3_mult) * 100.0, 1),
    }


def eval_fangong_top3(df: pd.DataFrame, score_col: str, c300_map: dict[str, float]) -> dict[str, Any]:
    srt = df.sort_values(["t0_date", score_col, "ticker"], ascending=[True, False, True])
    top3 = srt.groupby("t0_date", sort=True).head(3).copy()
    waves = top3.groupby("t0_date")["ret_h5"].mean()
    r = waves.to_numpy(float)
    mult = float(np.prod(1.0 + r))
    wr = float((r > 0).mean() * 100.0)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 99.0
    # CSI300 matched over each wave's [buy_date .. exit_date_h5]
    dts = sorted(c300_map.keys())
    c3_waves = []
    for t0, grp in top3.groupby("t0_date"):
        bdt = str(grp["buy_date"].iloc[0])[:10]
        edt = str(grp["exit_date_h5"].max())[:10]
        cr = np.prod([1.0 + c300_map[d] for d in dts if bdt <= d <= edt]) - 1.0
        c3_waves.append(cr)
    c3_mult = float(np.prod(1.0 + np.array(c3_waves)))
    ex_mean = float((r - np.array(c3_waves)).mean() * 100.0)
    return {
        "waves": int(len(r)), "wr": round(wr, 1), "mean": round(float(r.mean() * 100.0), 2),
        "med": round(float(np.median(r) * 100.0), 2), "plr": round(plr, 2),
        "mult": round(mult, 3), "c3_mult": round(c3_mult, 3), "ex_c3_wave_mean": round(ex_mean, 2),
    }


# =============================================================================
# Candidate Supplementary Scorecards (to test & perturb strictly inside IS)
# =============================================================================
def add_score_20cm(df: pd.DataFrame, p_et0: int = 4, p_zt0: int = -4, p_dead: int = -5, p_crash: int = -6, p_yizi: int = -4,
                   et_cut: int = 0, hz_cut: float = 0.8, px_cut: float = 0.01, cr_cut: float = -0.02, yz_cut: int = 1) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"] == 1)
    # 1. M1: Early turnover siphon (09:30-09:45 turnover seals == 0 -> +4) & zero peer orphan (zt_1d <= 0 -> -4)
    s_et0 = np.where((df["m1_zt_1d"] >= 1) & (df["m1_early_turn_1d"] <= et_cut), p_et0, 0)
    s_zt0 = np.where(df["m1_zt_1d"] == 0, p_zt0, 0)
    # 2. M2: Dead Narrative penalty (heat_z60 >= hz_cut & sw2_ew_ret5 <= px_cut -> -5)
    s_dead = np.where(fa & (df["m2_sw2_heat_z60"] >= hz_cut) & (df["m2_sw2_ew_ret5"] <= px_cut), p_dead, 0)
    # 3. M4: Peer auction crash (< -2% -> -6) or Peer 09:25 yizi siphon (>=1 -> -4)
    s_crash = np.where(df["m4_t1_peer_open_avg"] < cr_cut, p_crash, 0)
    s_yizi = np.where(df["m4_t1_peer_yizi_cnt"] >= yz_cut, p_yizi, 0)
    return pd.Series(s_et0 + s_zt0 + s_dead + s_crash + s_yizi, index=df.index, dtype=float)


def add_score_fangong(df: pd.DataFrame, p_zt3: int = 2, p_zt12: int = -2, p_byz: int = -3, p_nmp: int = 2,
                      p_old: int = -2, p_t0yz: int = -2,
                      zt_hi: int = 3, nmp_cut: float = 0.30, old_gap: int = 90) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"] == 1)
    # 1. M1: Broad active theme (zt_1d >= 3 -> +2), thin 1-2 ZT trap (-2), big yizi >= 1 (-3)
    s_zt = np.where(df["m1_zt_1d"] >= zt_hi, p_zt3, np.where(df["m1_zt_1d"].isin([1, 2]), p_zt12, 0))
    s_byz = np.where(df["m1_big_yizi_1d"] >= 1, p_byz, 0)
    # 2. M2: Oversold-with-narrative coiled spring (news_minus_px >= 0.30 -> +2)
    s_nmp = np.where(fa & (df["m2_sw2_news_minus_px"] >= nmp_cut), p_nmp, 0)
    # 3. M3: Penalize stale >90d dead concepts (-2)
    s_old = np.where(df["m3_best_ml_gap"] > old_gap, p_old, 0)
    # 4. M4: T0 yizi exhaustion in theme (-2)
    s_t0yz = np.where(df["m4_t0_yizi_cnt"] >= 1, p_t0yz, 0)
    return pd.Series(s_zt + s_byz + s_nmp + s_old + s_t0yz, index=df.index, dtype=float)


def add_score_high(df: pd.DataFrame, p_sweet_sh: int = 5, p_crowd: int = -5, p_zt_sweet: int = 3,
                   p_zt_bloat: int = -4, p_dead: int = -4, p_yz_exh: int = -4,
                   sh_lo: float = 0.04, sh_hi: float = 0.22, nmp_cut: float = 0.20) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"] == 1)
    # 1. M1: Pioneer 3d share sweet zone (0.04, 0.22] (+5) vs extreme crowding >0.22 or lonely <=0.04 (-5)
    sh3 = df["m1_pion_sh_3d"]
    s_sh = np.where((sh3 > sh_lo) & (sh3 <= sh_hi), p_sweet_sh, np.where((sh3 > sh_hi) | (sh3 <= 0.02), p_crowd, 0))
    # Healthy 1d ZT breadth [2..8] (+3) vs bloated >=9 (-4)
    zt1 = df["m1_zt_1d"]
    s_zt = np.where((zt1 >= 2) & (zt1 <= 8), p_zt_sweet, np.where(zt1 >= 9, p_zt_bloat, 0))
    # 2. M2: Dead narrative (news_minus_px > 0.20 -> -4)
    s_dead = np.where(fa & (df["m2_sw2_news_minus_px"] > nmp_cut), p_dead, 0)
    # 3. M4: Peer 09:25 >=2 yizi exhaustion (-4) or peer crash <-1% (-3)
    s_yz = np.where(df["m4_t1_peer_yizi_cnt"] >= 2, p_yz_exh, 0)
    return pd.Series(s_sh + s_zt + s_dead + s_yz, index=df.index, dtype=float)


def main() -> None:
    tr = pickle.load(open(CACHE_DIR / "pit_enriched_trunc2024.pkl", "rb"))
    pools = tr["pools"]
    bench = tr["bench"]
    c300_map = dict(zip(bench["date"], bench["csi300_ret"]))

    # ======================== 1. 20cm IS DESIGN & PERTURBATION ========================
    print("=== 1. 20cm IS (<=2024-12-31) BASELINE VS THEME SCORECARD & PERTURBATIONS ===")
    d20 = pools["20cm"].copy()
    d20["sc_base"] = d20["score"].astype(float)
    d20["delta_thm"] = add_score_20cm(d20)
    d20["sc_new"] = d20["sc_base"] + d20["delta_thm"]
    print(f"  corr(sc_base, delta_thm) = {d20['sc_base'].corr(d20['delta_thm']):.3f}")

    for th in (76.0, 80.0, 82.0):
        b = eval_date_ew_and_slot(d20, "sc_base", th, "net_ret", c300_map)
        u = eval_date_ew_and_slot(d20, "sc_new", th, "net_ret", c300_map)
        print(f"  20cm th>={th:2.0f} BASE: {b}")
        print(f"  20cm th>={th:2.0f} NEW : {u}")

    # Perturbations (+/-20%-30% on weights and thresholds) on 20cm th>=80
    base80 = eval_date_ew_and_slot(d20, "sc_base", 80.0, "net_ret", c300_map)
    pert_20 = [
        ("Nominal", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, p_yizi=-4, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
        ("W_Minus25pct", dict(p_et0=3, p_zt0=-3, p_dead=-4, p_crash=-4, p_yizi=-3, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
        ("W_Plus25pct", dict(p_et0=5, p_zt0=-5, p_dead=-6, p_crash=-8, p_yizi=-5, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
        ("Thr_Loose", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, p_yizi=-4, hz_cut=0.6, px_cut=0.015, cr_cut=-0.015)),
        ("Thr_Tight", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, p_yizi=-4, hz_cut=1.0, px_cut=0.005, cr_cut=-0.025)),
        ("No_Yizi_Pen", dict(p_et0=4, p_zt0=-4, p_dead=-5, p_crash=-6, p_yizi=0, hz_cut=0.8, px_cut=0.01, cr_cut=-0.02)),
    ]
    print("  20cm Perturbation Plateau (th>=80 vs Base s1_mult=", base80["s1_mult"], "ew_mult=", base80["ew_mult"], "):")
    for pnm, kw in pert_20:
        d20["sc_p"] = d20["sc_base"] + add_score_20cm(d20, **kw)
        rp = eval_date_ew_and_slot(d20, "sc_p", 80.0, "net_ret", c300_map)
        print(f"    {pnm:14s}: n={rp['n_sig']} s1_n={rp['s1_n']} s1_wr={rp['s1_wr']}% s1_mult={rp['s1_mult']}x ew_mult={rp['ew_mult']}x raw_mean={rp['raw_mean']}%")

    # ======================== 2. FANGONG IS DESIGN & PERTURBATION ========================
    print("\n=== 2. FANGONG IS (<=2024-12-31) BASELINE VS THEME SCORECARD & PERTURBATIONS ===")
    dfg = pools["fangong"]
    fg17 = dfg[dfg["in_tape17"]].copy().reset_index(drop=True)
    fg17["sc_base"] = fg17["M4_PureTape_Integer"].astype(float)
    fg17["delta_thm"] = add_score_fangong(fg17)
    fg17["sc_new"] = fg17["sc_base"] + fg17["delta_thm"]
    print(f"  corr(M4_PureTape_Integer, delta_thm) = {fg17['sc_base'].corr(fg17['delta_thm']):.3f}")

    fg_b = eval_fangong_top3(fg17, "sc_base", c300_map)
    fg_u = eval_fangong_top3(fg17, "sc_new", c300_map)
    print(f"  Fangong14_IS BASE: {fg_b}")
    print(f"  Fangong14_IS NEW : {fg_u}")

    fg22 = dfg[dfg["in_union22"]].copy().reset_index(drop=True)
    fg22["sc_base"] = fg22["M4_PureTape_Integer"].astype(float)
    fg22["sc_new"] = fg22["sc_base"] + add_score_fangong(fg22)
    print(f"  Union22_IS BASE  : {eval_fangong_top3(fg22, 'sc_base', c300_map)}")
    print(f"  Union22_IS NEW   : {eval_fangong_top3(fg22, 'sc_new', c300_map)}")

    pert_fg = [
        ("Nominal", dict(p_zt3=2, p_zt12=-2, p_byz=-3, p_nmp=2, p_old=-2, p_t0yz=-2, zt_hi=3, nmp_cut=0.30, old_gap=90)),
        ("W_Minus30pct", dict(p_zt3=1, p_zt12=-1, p_byz=-2, p_nmp=1, p_old=-1, p_t0yz=-1, zt_hi=3, nmp_cut=0.30, old_gap=90)),
        ("W_Plus30pct", dict(p_zt3=3, p_zt12=-3, p_byz=-4, p_nmp=3, p_old=-3, p_t0yz=-3, zt_hi=3, nmp_cut=0.30, old_gap=90)),
        ("Thr_Loose", dict(p_zt3=2, p_zt12=-2, p_byz=-3, p_nmp=2, p_old=-2, p_t0yz=-2, zt_hi=2, nmp_cut=0.22, old_gap=70)),
        ("Thr_Tight", dict(p_zt3=2, p_zt12=-2, p_byz=-3, p_nmp=2, p_old=-2, p_t0yz=-2, zt_hi=4, nmp_cut=0.38, old_gap=110)),
    ]
    print("  Fangong Perturbation Plateau (Tape17 IS 14 waves):")
    for pnm, kw in pert_fg:
        fg17["sc_p"] = fg17["sc_base"] + add_score_fangong(fg17, **kw)
        rp = eval_fangong_top3(fg17, "sc_p", c300_map)
        print(f"    {pnm:14s}: wr={rp['wr']}% mean={rp['mean']}% med={rp['med']}% mult={rp['mult']}x ex_c3={rp['ex_c3_wave_mean']}%")

    # ======================== 3. HIGH_DRAGON IS DESIGN & PERTURBATION ========================
    print("\n=== 3. HIGH_DRAGON IS (<=2024-12-31) BASELINE VS THEME SCORECARD & PERTURBATIONS ===")
    dhw = pools["high_sy_wide"].copy()
    dhw4 = dhw[dhw["prev_streak"] >= 4].copy().reset_index(drop=True)
    dhw4["sc_base"] = 60.0 + 10.0 * dhw4["sole_max"]
    dhw4["delta_thm"] = add_score_high(dhw4)
    dhw4["sc_new"] = dhw4["sc_base"] + dhw4["delta_thm"]
    print("  high_sy_wide4 (n=115) by delta_thm bins:")
    for nm, mk in [("Pos(>=+2)", dhw4["delta_thm"] >= 2), ("Neu(-1..+1)", dhw4["delta_thm"].between(-1, 1)), ("Neg(<=-2)", dhw4["delta_thm"] <= -2)]:
        r = dhw4.loc[mk, "net_ret"].to_numpy(float)
        print(f"    {nm:12s}: n={len(r):3d} WR={(r>0).mean()*100:4.1f}% mean={r.mean()*100:+6.2f}% med={np.median(r)*100:+6.2f}%")

    dh = pools["high"].copy()
    dh["sc_base"] = dh["v20_score"].astype(float)
    dh["delta_thm"] = add_score_high(dh)
    dh["sc_new"] = dh["sc_base"] + dh["delta_thm"]
    print(f"  high_official (n=24) corr(v20_score, delta_thm) = {dh['sc_base'].corr(dh['delta_thm']):.3f}")
    print("  high_official BASE >=88:", eval_date_ew_and_slot(dh, "sc_base", 88.0, "net_ret_030", c300_map))
    print("  high_official NEW  >=88:", eval_date_ew_and_slot(dh, "sc_new", 88.0, "net_ret_030", c300_map))
    print("  high_official NEW  >=92:", eval_date_ew_and_slot(dh, "sc_new", 92.0, "net_ret_030", c300_map))
    print("  high_official ALL  delta>=0:", eval_date_ew_and_slot(dh[dh["delta_thm"] >= 0], "sc_base", 0.0, "net_ret_030", c300_map))

    pert_hi = [
        ("Nominal", dict(p_sweet_sh=5, p_crowd=-5, p_zt_sweet=3, p_zt_bloat=-4, p_dead=-4, p_yz_exh=-4, sh_lo=0.04, sh_hi=0.22, nmp_cut=0.20)),
        ("W_Minus25pct", dict(p_sweet_sh=4, p_crowd=-4, p_zt_sweet=2, p_zt_bloat=-3, p_dead=-3, p_yz_exh=-3, sh_lo=0.04, sh_hi=0.22, nmp_cut=0.20)),
        ("W_Plus25pct", dict(p_sweet_sh=6, p_crowd=-6, p_zt_sweet=4, p_zt_bloat=-5, p_dead=-5, p_yz_exh=-5, sh_lo=0.04, sh_hi=0.22, nmp_cut=0.20)),
        ("Thr_Loose", dict(p_sweet_sh=5, p_crowd=-5, p_zt_sweet=3, p_zt_bloat=-4, p_dead=-4, p_yz_exh=-4, sh_lo=0.03, sh_hi=0.26, nmp_cut=0.15)),
        ("Thr_Tight", dict(p_sweet_sh=5, p_crowd=-5, p_zt_sweet=3, p_zt_bloat=-4, p_dead=-4, p_yz_exh=-4, sh_lo=0.05, sh_hi=0.18, nmp_cut=0.25)),
    ]
    print("  high_sy_wide4 Perturbation Plateau (delta >= 0 vs all):")
    for pnm, kw in pert_hi:
        dt_s = add_score_high(dhw4, **kw)
        r_pos = dhw4.loc[dt_s >= 0, "net_ret"].to_numpy(float)
        r_neg = dhw4.loc[dt_s < 0, "net_ret"].to_numpy(float)
        print(f"    {pnm:14s}: pos(n={len(r_pos):2d})={r_pos.mean()*100:+5.2f}%({(r_pos>0).mean()*100:.1f}%) vs neg(n={len(r_neg):2d})={r_neg.mean()*100:+5.2f}%({(r_neg>0).mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
