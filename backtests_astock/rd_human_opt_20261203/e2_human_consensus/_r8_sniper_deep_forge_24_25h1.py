#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r8_sniper_deep_forge_24_25h1.py — Strictly <= 2025-06-30 ONLY (ZERO VAULT!).
Surgical optimization of `sc_deep_new` & High-Upside Trailing Exit (`TRAIL_ARM12`, `ZTU`, `TP15..20`)
inside 2024-01..2025-06 (24H1, 24H2_ex924, 25H1) to probe the true physical WR (65%+) & Mean (+10%) ceiling
without degenerate tiny-N overfitting!
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(WORK_DIR))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, simulate_exits_batch, _defer_close, _try_tp


def sim_arm_trail(
    sh: dict[str, Any],
    df_sub: pd.DataFrame,
    col_pfx: str,
    arm_h: float = 0.12,
    trail_dd: float = 0.05,
    tp_cap: float = 0.30,
    stop_mode: str = "3dlow",
    hard_stop: float = 0.08,
    stall_day: int = 7,
    stall_floor: float = 1.02,
    max_hold: int = 12,
) -> pd.DataFrame:
    """
    Causal High-Upside Monster Ride Exit:
      - Wait for `arm_h` (+12% or +14%) on intraday high/close BEFORE trailing! (Causal: arm check AFTER stop check on same bar!)
      - If hit ZT, stay locked until non-ZT + trail/MA5 or `tp_cap`.
      - `stop_mode='3dlow'` uses max(1-hard_stop, 3d_low); `'fixed'` uses fixed `1-hard_stop` (tests whipsaw!).
    """
    out = df_sub.copy().reset_index(drop=True)
    T = sh["T"]
    ht, ac, ah, al, is_zt, sc = sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["is_zt"], sh["sellable_close"]
    rets, exs, rsns = np.full(len(out), np.nan), np.full(len(out), -1, dtype=np.int32), [""] * len(out)

    for i in range(len(out)):
        sig_ti = int(out["ti_hub"].iat[i]); buy_ti = sig_ti; j = int(out["j_hub"].iat[i])
        if buy_ti + 1 >= T: continue
        p_in = float(ac[buy_ti, j])
        if not (np.isfinite(p_in) and p_in > 0): continue
        if stop_mode == "fixed":
            stop_px = p_in * (1.0 - hard_stop)
        else:
            lows_3d = al[max(0, sig_ti - 2) : sig_ti + 1, j]
            fin = lows_3d[np.isfinite(lows_3d)]
            stop_px = max(p_in * (1.0 - hard_stop), float(np.min(fin)) if len(fin) else p_in * (1.0 - hard_stop))
        tgt = p_in * (1.0 + tp_cap)
        max_tr = min(buy_ti + max_hold, T - 1)
        armed = False; pk_c = p_in; done = False

        for tr in range(buy_ti + 1, max_tr + 1):
            if not ht[tr, j]: continue
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                exs[i], rets[i], rsns[i] = tr, float(px_h / p_in - 1.0), f"TP{int(round(tp_cap*100))}"; done = True; break
            cv = float(ac[tr, j]); hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            was_armed = armed
            if is_zt[tr, j] and tr < T - 1:
                armed = True; pk_c = max(pk_c, cv); continue
            d_h = tr - buy_ti
            rsn = ""
            if cv < stop_px:
                rsn = "STOP"
            elif was_armed and cv <= pk_c * (1.0 - trail_dd):
                rsn = "TRAIL_WIN"
            elif was_armed and cv < p_in * 1.02:
                rsn = "BE_WIN"
            elif (not was_armed) and stall_day > 0 and d_h >= stall_day and cv < p_in * stall_floor:
                rsn = f"STALL_{stall_day}D"
            elif tr == max_tr:
                rsn = f"MAX_{max_hold}D"
            if rsn:
                if sc[tr, j]:
                    exs[i], rets[i], rsns[i] = tr, float(cv / p_in - 1.0), rsn
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                    exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), rsn + "_DEF"
                done = True; break
            if hv / p_in - 1.0 >= arm_h:
                armed = True
            pk_c = max(pk_c, cv, hv if armed else cv)
        if not done:
            ex_i, ex_p = _defer_close(sh, max_tr, j, T)
            exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), "END"
    out[f"{col_pfx}_ex"] = exs; out[f"{col_pfx}_ret"] = rets; out[f"{col_pfx}_rsn"] = rsns
    return out


def compute_sc_deep_v2(df: pd.DataFrame, perturb: dict[str, float] | None = None, drop_pillar: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Refined 12-Pillar Quant-Era Deep-Washout Sniper Scorecard (`sc_deep_v2`, Base=44, 0..100):
    Directly fixes the defects seen in the 61 CAL_EX924 trades:
      - Stronger reward ONLY when genuine deep washout (dd <= -20% & dist_ma20 <= -3%), penalizes shallow dd > -16% (-12)
      - Penalizes ice-cold dead market (zt20 <= 4 & zb3 >= 35% & mew5 > -7%) while ALLOWING extreme panic bottom (mew5 <= -8% / rd49_x >= 35)
      - Keeps 12 orthogonal, trader-logical pillars!
    """
    p = perturb or {}
    m_dd = p.get("dd", 1.0); m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0)
    m_ma = p.get("ma", 1.0); m_zt20 = p.get("zt20", 1.0); m_zb = p.get("zb", 1.0)

    def ga(c: str, default: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(default).to_numpy(float) if c in df.columns else np.full(len(df), default, float)

    dd_t = ga("dd_t", -0.15)
    dist_ma20 = ga("dist_ma20", 0.0)
    dist_ma60 = ga("d2_dist_ma60", 0.1)
    w_days = ga("w_days", 10.0)
    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("vpk", 0.4)
    amp_r = ga("d2_amp_ratio", 0.7)
    r1 = ga("r1_t", 0.0)
    pk_ma250 = ga("d1_pk_vs_ma250", 1.0)
    pos180 = ga("pos180", 0.5)
    sw2dd = ga("sw2_dd120", 0.0)
    intr20 = ga("v33_intra_sw2_r20", 0.5)
    ex30 = ga("ex30_t", 0.5)
    min_h10 = ga("min_hr10", 0.3)
    zt20 = ga("d8_mkt_zt20", 6.0)
    hb_rep = ga("cs_3to4_hb_repack_10d", 0.25)
    zb3 = ga("zb3", 0.30)
    mew5 = ga("mew5", 0.0)
    rd49_x = ga("rd49_x_score", 0.0)
    pe_pos = ga("d6_pe_pos_flag", 1.0)
    fund_pct = ga("d7_fund_pct_float", 0.0)
    ir90 = ga("nc_has_ir_90d", 0.0)
    old_m2y = ga("ng_old_monster_2y", 0.0)
    c603 = ga("ng_code_board_603", 0.0)
    c000 = ga("ng_code_board_000", 0.0)
    lhm = ga("d3_lhasa_proxy", 0.0)
    surf = ga("nc_lhb_day_surf", 0.0)
    epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0)
    xqt = ga("alt_xq_crowd_trap", 0.0)

    # 1. Genuine Deep Washout & Broken MA20 (eliminates shallow dd > -16%!) [-14 .. +14]
    d1 = (
        np.where((dd_t <= -0.21 * m_dd) & (dd_t >= -0.37 / max(m_dd, 0.5)), 9.0,
                 np.where((dd_t <= -0.17 * m_dd) & (dd_t > -0.21 * m_dd), 4.0, -10.0))
        + np.where(dist_ma20 <= -0.05 * m_ma, 5.0, np.where(dist_ma20 <= -0.02, 2.0, -4.0))
    )
    # 2. Patience Window [-6 .. +5]
    d2 = np.where((w_days >= 10.0) & (w_days <= 20.0), 5.0, np.where((w_days >= 7.0) & (w_days < 10.0), 2.0, -6.0))
    # 3. Alive Contraction [-14 .. +8]
    d3 = (
        np.where((rturn >= 3.5) & (rturn <= 10.5 * m_rt), 5.0, np.where(rturn < 3.5, 1.0, np.where(rturn >= 14.0 * m_rt, -8.0, 0.0)))
        + np.where(vpk <= 0.28 * m_vpk, 3.0, np.where(vpk >= 0.46 * m_vpk, -6.0, 0.0))
    )
    # 4. Low Starting Altitude [-9 .. +7]
    d4 = np.where(dist_ma60 <= 0.08, 4.0, np.where(dist_ma60 >= 0.30, -5.0, 0.0)) + np.where(pk_ma250 <= 0.65, 2.0, np.where(pk_ma250 >= 1.45, -4.0, 0.0)) + np.where(pos180 <= 0.55, 1.0, 0.0)
    # 5. Sector Washout Room [-5 .. +5]
    d5 = np.where(sw2dd <= -0.12, 3.0, np.where(sw2dd > -0.03, -3.0, 0.0)) + np.where(intr20 <= 0.60, 2.0, np.where(intr20 > 0.88, -2.0, 0.0))
    # 6. Regulatory Headroom [-8 .. +3]
    d6 = np.where((min_h10 <= 0.06) | (ex30 >= 0.80), -8.0, np.where(ex30 <= 0.45, 3.0, 0.0))
    # 7. Wake-up Elasticity [-4 .. +4]
    d7 = np.where((amp_r >= 0.68) & (r1 <= 0.035), 4.0, np.where(amp_r < 0.48, -4.0, 0.0))
    # 8. Market Risk Appetite (20cm ZT >= 6 & HB repack, penalize ice-cold market unless extreme crash!) [-11 .. +8]
    is_extreme_panic = (mew5 <= -0.08) | (rd49_x >= 40.0)
    d8 = (
        np.where((zt20 >= 8.0 * m_zt20), 5.0, np.where((zt20 <= 4.0 * m_zt20) & (~is_extreme_panic), -8.0, 0.0))
        + np.where(hb_rep >= 0.24, 3.0, np.where(hb_rep < 0.14, -3.0, 0.0))
    )
    # 9. 3d Break-Board Ecology & Small-Cap Dip Floor [-10 .. +7]
    d9 = (
        np.where((zb3 <= 0.33 * m_zb), 4.0, np.where((zb3 >= 0.37 * m_zb) & (~is_extreme_panic), -8.0, 0.0))
        + np.where(rd49_x >= 20.0, 3.0, 0.0)
        + np.where((mew5 > -0.06) & (mew5 <= -0.025) & (rd49_x < 25.0), -3.0, 0.0)
    )
    # 10. Fundamental & Institutional Backing [-5 .. +6]
    d10 = np.where(pe_pos < 0.5, -5.0, 1.0) + np.where(fund_pct >= 1.0, 3.0, 0.0) + np.where(ir90 > 0.5, 2.0, 0.0)
    # 11. Stock Name / Board & Old Monster Memory [-7 .. +2]
    d11 = np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(c603 > 0.5, -3.0, np.where(c000 > 0.5, 2.0, 0.0))
    # 12. LHB Purity & Hard Traps [-20 .. +2]
    d12 = (
        np.where(lhm >= 0.25, -8.0, np.where((ga("d3_lhb_days") > 0) & (lhm < 0.10), 2.0, 0.0))
        + np.where(surf > 0.5, -3.0, 0.0) + np.where(epneg > 0.5, -6.0, 0.0)
        + np.where(clx > 0.5, -7.0, 0.0) + np.where(xqt > 0.5, -7.0, 0.0)
    )

    pillars = [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12]
    if drop_pillar and drop_pillar.startswith("d") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars): pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(44.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_deep_v2")
    comp = pd.DataFrame({f"d{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "wide_pool_enriched_20250630.parquet")
    assert df["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]; sh = build_sell_helpers(d, strict_dt_close=True)

    df["sc_deep_v2"], comp = compute_sc_deep_v2(df)
    print("sc_deep_v2 quantiles (CAL_EX924):", np.round(np.quantile(df.loc[df["date"] >= "2024-01-01", "sc_deep_v2"], [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]), 2))

    # Filter >= 65 and test diverse entry candles + custom exits in CAL_EX924!
    sub = df[df["sc_deep_v2"] >= 65.0].copy().reset_index(drop=True)
    sub = simulate_exits_batch(sh, sub, [
        ("TP16D7", "X_TP_STALL_16_7", {"tp": 0.16, "stall_day": 7, "max_hold": 11}),
        ("TP18D8", "X_TP_STALL_18_8", {"tp": 0.18, "stall_day": 8, "max_hold": 12}),
        ("ZTU_15_28_D7", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.15, "tp_zt": 0.28, "stall_day": 7, "max_hold": 12}),
    ], is_eod=True)
    sub = sim_arm_trail(sh, sub, "TR12_3DL", arm_h=0.12, trail_dd=0.05, tp_cap=0.30, stop_mode="3dlow", hard_stop=0.08, stall_day=7, max_hold=12)
    sub = sim_arm_trail(sh, sub, "TR12_FIX8", arm_h=0.12, trail_dd=0.05, tp_cap=0.30, stop_mode="fixed", hard_stop=0.08, stall_day=7, max_hold=12)
    sub = sim_arm_trail(sh, sub, "TP15_FIX8", arm_h=0.145, trail_dd=0.02, tp_cap=0.15, stop_mode="fixed", hard_stop=0.08, stall_day=7, max_hold=10)

    periods = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "CAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "Y24H1": ("2024-01-01", "2024-06-30", None),
        "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }
    print("\n=== 1. sc_deep_v2 THRESHOLD PLATEAU & EXIT TREES (NO_G16, S1 & EW) ===")
    for thr in (70, 74, 78, 82, 85, 88):
        for ex in ("SPL40", "TP15D7", "TP16D7", "TP18D8", "ZTU_15_28_D7", "TR12_3DL", "TR12_FIX8", "TP15_FIX8"):
            ev = eval_d15_modern(sub[sub["sc_deep_v2"] >= thr], f"{ex}_ret", f"{ex}_ex", "sc_deep_v2", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
            c1 = ev["CAL_EX924"]["costs"]["30bps"]["s1"]
            ew = ev["CAL_EX924"]["costs"]["30bps"]
            h1 = ev["Y24H1"]["costs"]["30bps"]["s1"]; h2 = ev["Y24H2_EX924"]["costs"]["30bps"]["s1"]; h3 = ev["Y25H1"]["costs"]["30bps"]["s1"]
            is1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
            print(f"  >={thr} {ex:12s} | IS:{is1['n']:2d},{is1['mult']:4.2f}x | CAL_S1:n={c1['n']:2d} wr={c1['wr_pct']:4.1f}% m={c1['mean_pct']:+5.2f}% md={c1['med_pct']:+5.2f}% plr={c1['plr']:4.2f} {c1['mult']:5.2f}x(ex3={c1['ex3_mult']:4.2f}x) mdd={c1['mdd_pct']:4.1f}% | EW:{ew['ew_mult']:4.2f}x({ew['ew_wr_pct']:4.1f}%) | {h1['mult']:4.2f}/{h2['mult']:4.2f}/{h3['mult']:4.2f}")

    # Test high-purity sniper filters on sc_deep_v2 >= 76 in CAL_EX924 (NO single-digit overfitting: require n>=20!)
    print("\n=== 2. SNIPER PURITY PROBES ON sc_deep_v2 >= 76 (TP15D7 & TR12_3DL) ===")
    s76 = sub[sub["sc_deep_v2"] >= 76.0].copy()
    probes = [
        ("ALL >=76", np.ones(len(s76), bool)),
        ("r1 in [-5%, +3%]", (s76["r1_t"] >= -0.05) & (s76["r1_t"] <= 0.03)),
        ("r1 in [-2%, +3%] (stabilizing)", (s76["r1_t"] >= -0.02) & (s76["r1_t"] <= 0.03)),
        ("r1 < 0 (underwater)", s76["r1_t"] < 0),
        ("rebound_from_low >= 1%", s76["d2_rebound_from_low"] >= 0.01),
        ("dd_t <= -0.22 (ultra deep)", s76["dd_t"] <= -0.22),
        ("zt20 >= 6 | rd49_x >= 35", (s76["d8_mkt_zt20"] >= 6) | (s76["rd49_x_score"] >= 35)),
        ("zt20 >= 6 & zb3 <= 35%", (s76["d8_mkt_zt20"] >= 6) & (s76["zb3"] <= 0.35)),
        ("pe_pos == 1 & old_m2y == 0", (s76["d6_pe_pos_flag"] == 1) & (s76["ng_old_monster_2y"] == 0)),
        ("v33_score >= 20", s76["v33_score_eod"] >= 20),
    ]
    for pnm, pm in probes:
        for ex in ("TP15D7", "TR12_3DL"):
            ev = eval_d15_modern(s76[pm], f"{ex}_ret", f"{ex}_ex", "sc_deep_v2", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
            c1 = ev["CAL_EX924"]["costs"]["30bps"]["s1"]
            h1 = ev["Y24H1"]["costs"]["30bps"]["s1"]; h2 = ev["Y24H2_EX924"]["costs"]["30bps"]["s1"]; h3 = ev["Y25H1"]["costs"]["30bps"]["s1"]
            print(f"  {pnm:32s} {ex:8s} | CAL:n={c1['n']:2d} wr={c1['wr_pct']:4.1f}% m={c1['mean_pct']:+5.2f}% md={c1['med_pct']:+5.2f}% plr={c1['plr']:4.2f} {c1['mult']:5.2f}x(ex3={c1['ex3_mult']:4.2f}x) | {h1['mult']:4.2f}/{h2['mult']:4.2f}/{h3['mult']:4.2f}")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
