#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b2_is_explorer.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) exploration of:
  1. Market regime conditioning on 274 IS V23 C_STRICT empty days (spell length & EW/Top-1 returns)
  2. Candidate 1-5d archetype pools (Momentum Breakout, Short-Term Reversal, Capital/Low-Crowd Quality,
     and US-Mapping/Sector-Lead) across open-gap & liquidity bands
  3. High-selectivity IS composite scorecards evaluated against 120 bps QMT switch cost!
ZERO OOS data is touched in this script.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
sys.path.insert(0, str(OUT_DIR))
import _adapter_sim_core as core  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    nf_dir = env["nf_dir"]
    cal = env["cal"]
    T = env["T"]

    is_c_days = [t for t in range(1, T - 1) if env["c_strict_mask"][t]]
    K = len(is_c_days)
    t_arr = np.array(is_c_days, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts_idx = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)
    yr_idx = np.array([int(cal[t][:4]) for t in is_c_days], dtype=np.int32)

    # Next V23 trigger & spell length
    next_v23_t = np.zeros(K, dtype=np.int32)
    spell_len = np.zeros(K, dtype=np.int32)
    for k, t in enumerate(is_c_days):
        nxt = t + 1
        while nxt < T - 1 and (not env["st_busy"][nxt]):
            nxt += 1
        next_v23_t[k] = min(nxt, T - 1)
        spell_len[k] = next_v23_t[k] - t

    # Load regime_panel strictly <= 2024-12-31
    rp = pd.read_parquet(nf_dir / "regime_panel.parquet")
    rp["date"] = rp["date"].astype(str).str[:10]
    rp = rp[rp["date"] <= "2024-12-31"].set_index("date")
    ts_dates = [cal[t - 1] for t in is_c_days]
    rp_ts = rp.reindex(ts_dates)

    # W1B macro strictly <= 2024-12-31
    w1b = pd.read_parquet(SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet")
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["d"] <= "2024-12-31"].sort_values("d").drop_duplicates("d").set_index("d")
    c3_c = w1b["dmp_csi300_close"].to_numpy(float)
    c3_m60 = pd.Series(c3_c).rolling(60).mean().to_numpy(float)
    cyb_c = w1b["dmp_chinext_close"].to_numpy(float)
    cyb_m60 = pd.Series(cyb_c).rolling(60).mean().to_numpy(float)
    w1b["c3_ab60"] = c3_c > c3_m60
    w1b["cyb_ab60"] = cyb_c > cyb_m60
    w1b["c3_r1"] = pd.Series(c3_c).pct_change().to_numpy(float)
    w1b["cyb_r1"] = pd.Series(cyb_c).pct_change().to_numpy(float)
    w1b_ts = w1b.reindex(ts_dates)

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts_idx], dtype=dt)
    ht_ts = _ts("has_trade", bool)
    trad_ts = _ts("tradable_T", bool)
    isst_ts = _ts("is_st", bool)
    gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed", np.float32)
    cr_ts = _ts("close_raw", np.float32)
    a20_ts = _ts("amt20_yi", np.float32)
    r1 = _ts("r1")
    r3 = _ts("r3")
    r5 = _ts("r5")
    r20 = _ts("r20")
    r60 = _ts("r60")
    dd60 = _ts("dd60")
    pos120 = _ts("pos120")
    amt_r20 = _ts("amt_ratio20")
    amt5v20 = _ts("amt5v20")
    amt20v60 = _ts("amt20v60")
    turn60 = _ts("turn60")
    upsh1 = _ts("upsh_1d")
    upsh5 = _ts("upsh_5d")
    fmv = _ts("float_mv_yi")
    tmv = _ts("total_mv_yi")
    zt_ts = _ts("zt_flag", bool)
    ac_ts = _ts("adj_close")
    ao_ts = _ts("adj_open")
    ah_ts = _ts("adj_high")
    al_ts = _ts("adj_low")
    m10_ts = _ts("ma10")
    m20_ts = _ts("ma20")
    m60_ts = _ts("ma60")
    m20s = _ts("ma20_slope5")
    hi60 = _ts("hi60")
    amty = _ts("amount_yuan")
    pm_hold = _ts("pm_hold")
    pm_p4 = _ts("pm_prev4q_max")
    fh_cnt = _ts("fh_cnt")
    f_lchip = _ts("f_light_chip_anti_crowd")
    f_fmv_b = _ts("f_fmv_compact_bell")
    f_clean = _ts("f_clean_lockup")
    f_inst = _ts("f_heat_inst_lead")
    f_main = _ts("f_heat_mainline_z120")
    f_sw2_d5 = _ts("f_sw2_desoe_5d")
    f_sw2_d20 = _ts("f_sw2_desoe_20d")
    f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    f_sw2_zt5 = _ts("f_sw2_zt_pct_5d")
    f_us_sc = _ts("f_us_scis_20d")
    f_us_bk = _ts("f_us_bkt_r20")
    f_brk = _ts("f_fresh_brk_nochase")
    f_wash = _ts("f_washout_ignition")
    xq5 = _ts("xq_surge_5v60")
    ret_lag = _ts("retail_lag_pct")

    op_t = env["op_ret"][t_arr]
    elig = (
        env["non_bj"][None, :]
        & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 2.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= -0.05) & (op_t <= 0.05)
    )

    # Precompute ret1 & ret_sp & ret2
    M = len(env["tickers"])
    ret1 = np.full((K, M), np.nan, dtype=np.float32)
    ret_sp = np.full((K, M), np.nan, dtype=np.float32)
    ld1 = np.zeros((K, M), dtype=bool)
    ao, sell_d, ht = env["ao"], env["sell_d"], env["ht"]
    for k, t in enumerate(is_c_days):
        ok1 = elig[k] & np.isfinite(ao[t + 1]) & (ao[t + 1] > 0)
        ret1[k, ok1] = ao[t + 1, ok1] / ao[t, ok1] - 1.0
        ld1[k] = elig[k] & (~(ht[t + 1] & sell_d[t + 1]))
        te = int(next_v23_t[k])
        for j in np.flatnonzero(elig[k]):
            tx = te
            while tx < T and not (ht[tx, j] and sell_d[tx, j] and ao[tx, j] > 0):
                tx += 1
            if tx < T and ao[t, j] > 0:
                ret_sp[k, j] = float(ao[tx, j]) / float(ao[t, j]) - 1.0

    # Market daily breadth stats on ts
    mkt_zt = np.sum(ht_ts & zt_ts, axis=1)
    mkt_up = np.sum(ht_ts & (r1 > 0), axis=1) / np.maximum(np.sum(ht_ts, axis=1), 1)
    mkt_dn3 = np.sum(ht_ts & (r1 <= -0.03), axis=1)
    c3_ab60 = w1b_ts["c3_ab60"].fillna(False).to_numpy(bool)
    cyb_ab60 = w1b_ts["cyb_ab60"].fillna(False).to_numpy(bool)
    c3_r1 = w1b_ts["c3_r1"].fillna(0.0).to_numpy(float)
    sw2_ab20 = rp_ts["sw2_ab20_ratio"].fillna(0.0).to_numpy(float)
    all_ab60 = rp_ts["all_a_ab60_ratio"].fillna(0.0).to_numpy(float)
    c3_r60 = rp_ts["csi300_r60_eod"].fillna(0.0).to_numpy(float)
    pol_w20 = rp_ts["pol_win20"].fillna(0).to_numpy(int)

    # 1) Inspect regime breakdown on EW_1d, EW_spell, spell_len
    print("[Regime IS Analysis on 274 C_STRICT empty days]")
    reg_tests = [
        ("ALL_IS", np.ones(K, dtype=bool)),
        ("BULL_C3_OR_CYB_AB60", c3_ab60 | cyb_ab60),
        ("BEAR_BOTH_BELOW60", ~(c3_ab60 | cyb_ab60)),
        ("C3_AB60", c3_ab60),
        ("SW2_AB20_GE0.4", sw2_ab20 >= 0.40),
        ("SW2_AB20_LT0.25", sw2_ab20 < 0.25),
        ("ALL_AB60_GE0.5", all_ab60 >= 0.50),
        ("ALL_AB60_LT0.25", all_ab60 < 0.25),
        ("MKT_UP_LT0.25 (PANIC)", mkt_up < 0.25),
        ("MKT_UP_GT0.60 (WARM)", mkt_up > 0.60),
        ("MKT_ZT_GE50", mkt_zt >= 50),
        ("MKT_ZT_LT25", mkt_zt < 25),
        ("POL_WIN20", pol_w20 > 0),
        ("C3_R1_LT_M1", c3_r1 <= -0.01),
        ("SPELL_GE2_ACTUAL(oracle_ref)", spell_len >= 2),
    ]
    for rnm, rmask in reg_tests:
        if rmask.sum() < 5:
            continue
        ew1 = np.nanmean(ret1[rmask]) * 1e4
        ewsp = np.nanmean(ret_sp[rmask]) * 1e4
        mlen = spell_len[rmask].mean()
        print(f"  {rnm:28s}: n={rmask.sum():3d}, avg_spell={mlen:.2f}d, EW_1d={ew1:+6.1f}bps, EW_sp={ewsp:+6.1f}bps")

    # 2) Test focused Archetype Filters + Top-1 Ranking on IS (with open gap bands & liquidity)
    with np.errstate(divide="ignore", invalid="ignore"):
        prev_oc = ac_ts / np.maximum(ao_ts, 1e-4) - 1.0
        bias10 = ac_ts / np.maximum(m10_ts, 1e-4) - 1.0
        bias20 = ac_ts / np.maximum(m20_ts, 1e-4) - 1.0
        close_pos = (ac_ts - al_ts) / np.maximum(ah_ts - al_ts, 1e-4)
        lshad = (np.minimum(ao_ts, ac_ts) - al_ts) / np.maximum(ac_ts, 1e-4)
        is_20cm = np.array([str(tk).startswith(("300", "301", "688", "689")) for tk in env["tickers"]], dtype=bool)[None, :]

    def _test_archetype(label: str, pool_mask: np.ndarray, score_mat: np.ndarray, day_mask: np.ndarray | None = None):
        dm = day_mask if day_mask is not None else np.ones(K, dtype=bool)
        r_sp, r_1d, yrs, lds = [], [], [], []
        for k in np.flatnonzero(dm):
            mk = elig[k] & pool_mask[k] & np.isfinite(score_mat[k]) & np.isfinite(ret_sp[k])
            if not mk.any():
                continue
            js = np.flatnonzero(mk)
            best_j = js[int(np.argmax(score_mat[k, js]))]
            r_sp.append(float(ret_sp[k, best_j]))
            r_1d.append(float(ret1[k, best_j]))
            yrs.append(int(yr_idx[k]))
            lds.append(bool(ld1[k, best_j]))
        if len(r_sp) < 10:
            print(f"  {label:42s}: n={len(r_sp):3d} (too few)")
            return
        a = np.array(r_sp)
        a1 = np.array(r_1d)
        ya = np.array(yrs)
        net120 = a - 0.0120
        m30 = float(np.prod(1.0 + a - 0.0030))
        m120 = float(np.prod(1.0 + net120))
        y_str = "/".join(f"{y%100}:{(a[ya==y].mean()*100):+.2f}%" if (ya==y).any() else f"{y%100}:NA" for y in (2022,2023,2024))
        print(f"  {label:42s}: n={len(a):3d}, 1d={a1.mean()*1e4:+5.1f}bp, sp={a.mean()*1e4:+6.1f}bp, net120={net120.mean()*1e4:+6.1f}bp, m30={m30:.3f}x, m120={m120:.3f}x, wr120={(net120>0).mean()*100:.1f}%, ld={np.mean(lds)*100:.1f}% | {y_str}")

    print("\n[Archetype Scan on 274 IS C_STRICT empty days]")
    # A. Big-cap / Low-turnover / Institutional Quality (inspired by Step B1 top spread!)
    _test_archetype("A1_MegaCap_tmv_rank_all", np.ones_like(elig), tmv)
    _test_archetype("A2_BigCap_tmv>=300_lowturn_rank", (tmv >= 300), -turn60)
    _test_archetype("A3_BigCap_a20>=5_pm_hold_rank", (a20_ts >= 5.0), pm_hold)
    _test_archetype("A4_LowTurn60_BigCap_flatgap", (tmv >= 200) & (op_t >= -0.02) & (op_t <= 0.015), -turn60)
    _test_archetype("A5_BigCap_AntiCrowd_Oversold", (tmv >= 150) & (r5 <= -0.03) & (op_t <= 0.01), -r5 - turn60 * 0.1)
    _test_archetype("A6_MegaCap_DipReversal_gap<=1", (tmv >= 200) & (r1 <= -0.02) & (op_t <= 0.01) & (op_t >= -0.03), tmv / 1000.0 - r1 * 10.0)

    # B. Oversold Bounce / Mean-Reversion (pure price-volume)
    _test_archetype("B1_DeepDip_r5<=-10_flatgap", (r5 <= -0.10) & (op_t >= -0.02) & (op_t <= 0.015), -r5)
    _test_archetype("B2_SharpDrop_r1<=-5_lshad_flatgap", (r1 <= -0.05) & (lshad >= 0.02) & (op_t >= -0.02) & (op_t <= 0.015), -r1 + lshad)
    _test_archetype("B3_PanicDay_Oversold_All", (r3 <= -0.08) & (op_t >= -0.03) & (op_t <= 0.01), -r3, day_mask=(mkt_up < 0.30))
    _test_archetype("B4_20cm_Oversold_r3<=-8_vol", is_20cm & (r3 <= -0.08) & (amt_r20 >= 1.2) & (op_t <= 0.02), -r3)
    _test_archetype("B5_20cm_Flush_Rebound_r1>=3_dd60<=-15", is_20cm & (dd60 <= -0.15) & (r1 >= 0.03) & (upsh1 < 0.03) & (op_t <= 0.03), r1)

    # C. Fast Momentum / Thrust / Sector Leadership (short-burst S3 style!)
    _test_archetype("C1_20cm_Strong_r1>=5_amtr>=1.5_gap<=2", is_20cm & (r1 >= 0.05) & (amt_r20 >= 1.5) & (op_t >= -0.02) & (op_t <= 0.02), r1 + f_inst * 0.05)
    _test_archetype("C2_All_Strong_r1>=5_abMA20_sw2pos", (r1 >= 0.05) & (ac_ts > m20_ts) & (f_sw2_d5 > 0) & (op_t <= 0.02) & (upsh1 <= 0.02), r1 + f_sw2_d5)
    _test_archetype("C3_FreshBrk_InstLead_gap<=2", (f_brk > 0) & (f_inst > 0) & (op_t <= 0.02), f_brk + f_inst)
    _test_archetype("C4_S3_Core_Relaxed_NoMacroGate", (r1 >= 0.03) & (ac_ts > m20_ts) & (f_inst >= 0.3) & (pm_p4 <= 3) & (op_t <= 0.03), r1 + f_sw2_d20)
    _test_archetype("C5_CleanLockup_LowGap", (f_clean > 0) & (a20_ts >= 3.0) & (op_t <= 0.015), f_clean + tmv * 1e-4)

    # D. Regime-gated BigCap/LowTurn vs Momentum
    _test_archetype("D1_Bull_MegaCap_LowTurn", (tmv >= 300) & (op_t <= 0.015), -turn60, day_mask=(c3_ab60 | cyb_ab60))
    _test_archetype("D2_Bear_MegaCap_LowTurn", (tmv >= 300) & (op_t <= 0.015), -turn60, day_mask=~(c3_ab60 | cyb_ab60))
    _test_archetype("D3_WarmBreadth_BigCap", (tmv >= 200) & (op_t <= 0.02), tmv - turn60 * 10, day_mask=(sw2_ab20 >= 0.35))
    _test_archetype("D4_ColdBreadth_MegaCap", (tmv >= 300) & (op_t <= 0.015), tmv - turn60 * 10, day_mask=(sw2_ab20 < 0.35))
    _test_archetype("D5_ColdBreadth_20cm_PanicBounce", is_20cm & (dd60 <= -0.15) & (r1 >= 0.03) & (op_t <= 0.03), r1, day_mask=(mkt_up < 0.35))

    print(f"[StepB2] Done in {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
