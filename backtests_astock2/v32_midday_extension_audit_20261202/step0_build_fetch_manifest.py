#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_build_fetch_manifest.py
Construct exact zero-false-negative Module 1 (11:30 UB superset), Module 2 (D1 entry),
and Module 3 (holding days) intraday 30m fetch manifest, reconcile against local 5m caches,
and assert 100.0% recall on all EOD S1/S2/S3/S4 signals.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sqlite3
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
BD_FULL = Path("/tmp/v3_refine_bundle_full")

for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock/astock_beta_v2/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/common"),
    str(SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part5_s2_softscore_funnel_overhaul"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part2_ranking_instgap_opt"),
    str(SIM / "backtests_astock/astock_beta_v2/s2_rotation_card_v21"),
    str(SIM / "backtests_astock/astock_beta_v2/s2_rotation_card"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part4_s3_gate_top50_overhaul"),
    str(SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card_v21"),
    str(SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _v32_sim_engine as vs
import run_s4_s5_rescue as r0
import _p6_common as p6
import s1_card_data as scd
import run_s1_scorecard_v2 as s1v2
import _part5_common as p5
import s2_v21_cache as c21
import _part4_common as p4


def _hyst_prefix_flags(cond: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    st = False
    oc = fc = 0
    prev_st = np.zeros(len(cond), dtype=bool)
    can_flip = np.zeros(len(cond), dtype=bool)
    for i, c in enumerate(cond):
        prev_st[i] = st
        can_flip[i] = ((not st) and oc >= 2) or (st and fc >= 2)
        if c:
            oc += 1
            fc = 0
            if not st and oc >= 3:
                st = True
        else:
            fc += 1
            oc = 0
            if st and fc >= 3:
                st = False
    return prev_st, can_flip


def compute_macro_bounds(dates_w: list[str]) -> pd.DataFrame:
    lg = bs.login()
    assert lg.error_code == "0", f"baostock login failed: {lg.error_msg}"

    def _get(code: str, pfx: str) -> pd.DataFrame:
        rs = bs.query_history_k_data_plus(
            code, "date,open,high,low,close",
            start_date="2020-06-01", end_date=dates_w[-1], frequency="d",
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        d = pd.DataFrame(rows, columns=["date", f"{pfx}_o", f"{pfx}_h", f"{pfx}_l", f"{pfx}_c"])
        for col in (f"{pfx}_o", f"{pfx}_h", f"{pfx}_l", f"{pfx}_c"):
            d[col] = d[col].astype(float)
        return d

    d3 = _get("sh.000300", "c3")
    dcx = _get("sz.399006", "cx")
    d1k = _get("sh.000852", "c1k")
    bs.logout()

    df = d3.merge(dcx, on="date").merge(d1k, on="date").sort_values("date").reset_index(drop=True)
    for p in ("c3", "cx", "c1k"):
        df[f"{p}_thr60"] = df[f"{p}_c"].shift(1).rolling(59).sum() / 59.0
        df[f"{p}_thr10"] = df[f"{p}_c"].shift(1).rolling(9).sum() / 9.0
        df[f"{p}_lag5"] = df[f"{p}_c"].shift(5)
        df[f"{p}_lag1"] = df[f"{p}_c"].shift(1)

    cond_b = ((df["cx_c"] > df["cx_thr60"]) | (df["c3_c"] > df["c3_thr60"])).to_numpy()
    cond_c = cond_b | (df["c1k_c"] > df["c1k_thr60"]).to_numpy()
    prev_b, fb = _hyst_prefix_flags(cond_b)
    pc, fc = _hyst_prefix_flags(cond_c)

    cond_b_lo = (df["cx_l"] > df["cx_thr60"]) | (df["c3_l"] > df["c3_thr60"])
    cond_b_hi = (df["cx_h"] > df["cx_thr60"]) | (df["c3_h"] > df["c3_thr60"])
    cond_c_lo = cond_b_lo | (df["c1k_l"] > df["c1k_thr60"])
    cond_c_hi = cond_b_hi | (df["c1k_h"] > df["c1k_thr60"])

    df["g1b_prev"] = prev_b
    df["g1b_can_flip"] = fb
    df["g1b_hi"] = np.where(fb, np.where(prev_b, True, cond_b_hi), prev_b)
    df["g1b_lo"] = np.where(fb, np.where(prev_b, cond_b_lo, False), prev_b)

    df["g1c_prev"] = pc
    df["g1c_can_flip"] = fc
    df["g1c_hi"] = np.where(fc, np.where(pc, True, cond_c_hi), pc)
    df["g1c_lo"] = np.where(fc, np.where(pc, cond_c_lo, False), pc)

    df["reb_hi"] = (
        (df["c3_h"] > df["c3_thr10"])
        | (df["c1k_h"] > df["c1k_thr10"])
        | (df["c3_h"] > df["c3_lag5"])
        | (df["c1k_h"] > df["c1k_lag5"])
    )
    df["reb_lo"] = (
        (df["c3_l"] > df["c3_thr10"])
        | (df["c1k_l"] > df["c1k_thr10"])
        | (df["c3_l"] > df["c3_lag5"])
        | (df["c1k_l"] > df["c1k_lag5"])
    )
    sub = df[df["date"].isin(dates_w)].sort_values("date").reset_index(drop=True)
    assert list(sub["date"]) == dates_w
    return sub


def build_local_5m_index() -> set[tuple[str, str]]:
    """Index existing (code6, date) pairs already stored in local 5m datasets."""
    have: set[tuple[str, str]] = set()
    parqs = [
        (SIM / "data/all_strategies_5m_complete_pit.parquet", "c6", "date"),
        (SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet", "c6", "date"),
        (SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet", "c6", "date"),
        (SIM / "backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet", "c6", "dt"),
        (SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet", "c6", "dt"),
        (SIM / "backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet", "c6", "date"),
    ]
    for fp, c_col, d_col in parqs:
        if fp.exists():
            df = pd.read_parquet(fp, columns=[c_col, d_col])
            for c, d in zip(df[c_col].astype(str).str.zfill(6), df[d_col].astype(str).str[:10]):
                have.add((c, d))
    bf = SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet"
    if bf.exists():
        df = pd.read_parquet(bf, columns=["code", "date"] if "code" in pd.read_parquet(bf).columns else ["date"])
        if "code" in df.columns:
            for c, d in zip(df["code"].astype(str).str.slice(-6).str.zfill(6), df["date"].astype(str).str[:10]):
                have.add((c, d))
    db_fb = SIM / "backtests_astock2/data_5y/firstboard_5m_5y_pit.db"
    if db_fb.exists():
        con = sqlite3.connect(f"file:{db_fb}?mode=ro", uri=True)
        for c, d in con.execute("SELECT DISTINCT sec_code, trade_date FROM firstboard_5m_kline").fetchall():
            have.add((str(c).zfill(6), str(d)[:10]))
        con.close()
    return have


def main() -> None:
    t0 = time.time()
    ctx = vs.load_v32_context(r0.NF_FULL, BD_FULL, cutoff_str=None)
    dates = [str(d) for d in ctx["dates"]]
    T_w = len(dates)

    mac = compute_macro_bounds(dates)
    mac.to_parquet(OUT_DIR / "macro_daily_bounds.parquet", index=False)

    # Module 2: all EOD signal D1 pairs
    m2_pairs: set[tuple[str, str]] = set()
    for fam, sd in ctx["sigs"].items():
        for ts, lst in sd.items():
            if ts + 1 < T_w:
                d1 = dates[ts + 1]
                for c in lst:
                    m2_pairs.add((str(ctx["env"].codes[c["m"]]), d1))

    # Module 3: all holding days of V3.2 merged + standalone S1..S4 (Mode A + Mode B)
    m3_pairs: set[tuple[str, str]] = set()
    for spec, am, yr, s5t, s5m in [
        (vs.V32_SPEC, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3"), "skip"),
        ({"S1": vs.V32_SPEC["S1"]}, "IDLE_FILLER", "R0", ("S1",), "skip"),
        ({"S2": vs.V32_SPEC["S2"]}, "IDLE_FILLER", "R0", ("S2",), "skip"),
        ({"S3": vs.V32_SPEC["S3"]}, "IDLE_FILLER", "R0", ("S3",), "skip"),
        ({"S4": vs.V32_SPEC["S4"]}, "IDLE_FILLER", "R0", (), None),
    ]:
        for md in ("PURE_TIME_NO_SL", "PEAK_IN_WINDOW"):
            res, _ = vs.sim_v32(ctx, strat_spec=spec, mode=md, arbiter_mode=am, yield_rule=yr, s5a_target_fams=s5t, s5a_mode=s5m)
            for r in res["trades"].itertuples(index=False):
                for ti in range(int(r.ent_t), int(r.ex_t) + 1):
                    m3_pairs.add((str(r.code), dates[ti]))

    # S1 UB
    pos_p = s1v2.ensure_pos180_cache(
        s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR,
        SIM / "backtests_astock/astock_beta_v2/s1_policy_card_v21/_cache_v21_extra",
    )
    env1 = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos180_mm = np.load(pos_p, mmap_mode="r")
    t0_1 = int(np.searchsorted(env1.dates_ev, "2021-01-04", side="left"))
    s1_ub: set[tuple[str, str]] = set()
    for tc in range(t0_1, env1.T - 1):
        if env1.macro["sched_novalve"][tc] == 0:
            continue
        ah = np.asarray(env1.mm["adj_high"][tc], dtype=np.float64)
        al = np.asarray(env1.mm["adj_low"][tc], dtype=np.float64)
        ac = np.asarray(env1.mm["adj_c_ff"][tc], dtype=np.float64)
        r1_e = np.asarray(env1.mm["ret_1d"][tc], dtype=np.float64)
        r1_hi = np.where(np.isfinite(r1_e) & (ac > 0), ah / (ac / (1.0 + r1_e)) - 1.0, 0.20)
        st = np.asarray(env1.mm["is_st"][tc], bool)
        dl = np.asarray(env1.mm["days_listed"][tc], np.int32)
        amt20 = np.asarray(env1.mm["amt20_yi"][tc], np.float64)
        rcl = np.asarray(env1.mm["raw_close"][tc], np.float64)
        ah_r = np.where(ac > 0, rcl * (ah / ac), rcl)
        trap150 = np.asarray(env1.mm["zt_150yi_trap_5d"][tc], np.int8)
        elig = (~st) & env1.non_bj & (dl >= 120) & (amt20 >= 1.8) & (ah_r >= 1.2) & (r1_hi >= 0.04) & (trap150 == 0)
        cjs = np.array([int(j) for j in np.flatnonzero(elig) if not env1.is_gov_blocked(tc, int(j), 20)], dtype=np.int32)
        if len(cjs) == 0:
            continue
        s1_id = np.asarray(env1.mm["sw_l1"][tc], np.int32)
        s2_id = np.asarray(env1.mm["sw_l2"][tc], np.int32)
        dd60 = np.asarray(env1.mm["dd60"][tc], np.float64)
        dd120 = np.asarray(env1.mm["dd120"][tc], np.float64)
        r20 = np.asarray(env1.mm["ret_20d"][tc], np.float64)
        p180 = np.asarray(pos180_mm[tc], np.float64)
        mr40 = np.asarray(env1.mm["mr40"][tc], np.float64)
        bc3 = np.asarray(env1.mm["beta_c300_120"][tc], np.float64)
        bdn = np.asarray(env1.mm["beta_dn_star50_120"][tc], np.float64)
        us_r20 = env1.get_us_r20_row(tc, s1_id, s2_id)
        pol_sc, _ = env1.get_pol_match_row(tc, s1_id, s2_id)
        inst_l3 = np.asarray(env1.mm["sw2_inst_lead3_t1"][tc], np.float64)[s2_id]
        gold20 = np.asarray(env1.mm["sw2_gold_20d_t1"][tc], np.float64)[s2_id]
        br_z60 = np.asarray(env1.mm["sw2_br_z60_t1"][tc], np.float64)[s2_id]
        ret_pct = np.asarray(env1.mm["sw2_ret_pct_t1"][tc], np.float64)[s2_id]
        pm_m4 = np.asarray(env1.mm["pm_max4q"][tc], np.float64)
        fh = np.asarray(env1.mm["fund_cnt"][tc], np.float64)
        xq_sg = np.asarray(env1.mm["xq_surge_5v60"][tc], np.float64)
        fmv = np.asarray(env1.mm["float_mv_yi"][tc], np.float64)
        for j in cjs:
            r20_lo = ((1.0 + r20[j]) * (al[j] / ac[j]) - 1.0) if (np.isfinite(r20[j]) and ac[j] > 0) else r20[j]
            us_scis_hi = us_r20[j] - r20_lo
            r1_us = (22 if us_scis_hi >= 0.30 else (16 if us_scis_hi >= 0.20 else (9 if us_scis_hi >= 0.10 else (-14 if us_scis_hi >= 0.0 else -30)))) if np.isfinite(us_scis_hi) else 0
            dd120_lo = ((1.0 + dd120[j]) * (al[j] / ac[j]) - 1.0) if (np.isfinite(dd120[j]) and ac[j] > 0) else dd120[j]
            r2_lc = (16 if dd120_lo <= -0.45 else (11 if dd120_lo <= -0.30 else 0)) if (fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120_lo)) else ((5 if (fh[j] <= 80 and np.isfinite(dd120_lo) and dd120_lo <= -0.30) else (-6 if fh[j] > 120 else 0)))
            p_lo = p180[j] - (ac[j] - al[j]) / max(ac[j], 1e-6) if (np.isfinite(p180[j]) and ac[j] > 0) else 0.0
            low_mid_max = (not np.isfinite(p180[j])) or (p_lo < 0.65)
            r3_in = 0
            if np.isfinite(inst_l3[j]):
                if inst_l3[j] >= 0.50 or (np.isfinite(gold20[j]) and gold20[j] >= 1):
                    r3_in = 14 if low_mid_max else 7
                elif inst_l3[j] > 0.0:
                    r3_in = 6
                elif inst_l3[j] < -0.30:
                    r3_in = -8
            elif np.isfinite(br_z60[j]) and br_z60[j] >= 0.5:
                r3_in = 4
            r4_pol = 12 if pol_sc[j] >= 4.0 else (8 if pol_sc[j] >= 2.0 else (4 if pol_sc[j] > 0.0 else 0))
            dd60_lo = ((1.0 + dd60[j]) * (al[j] / ac[j]) - 1.0) if (np.isfinite(dd60[j]) and ac[j] > 0) else dd60[j]
            r5_pos = (12 if p_lo < 0.25 else (6 if p_lo < 0.55 else 0)) + (10 if (np.isfinite(dd60_lo) and dd60_lo <= -0.35) else (5 if (np.isfinite(dd60_lo) and dd60_lo <= -0.25) else (-6 if (np.isfinite(dd60[j]) and (1.0 + dd60[j]) * (ah[j] / max(ac[j], 1e-6)) - 1.0 > -0.15) else 0)))
            r6_ig = (10 + ((8 if r1_hi[j] >= 0.14 else (4 if r1_hi[j] >= 0.08 else 0)) if low_mid_max else 0)) if env1.is_20cm[j] else 0
            r7_bt = max(9 if ((np.isfinite(bc3[j]) and bc3[j] >= 1.8) or (np.isfinite(bdn[j]) and bdn[j] >= 1.5)) else (5 if ((np.isfinite(bc3[j]) and bc3[j] >= 1.3) or (np.isfinite(bdn[j]) and bdn[j] >= 1.2)) else (-8 if (np.isfinite(bc3[j]) and bc3[j] < 0.9) else 0)), 5)
            r8_sc = 0
            if np.isfinite(mr40[j]):
                r8_sc += 8 if mr40[j] >= 0.80 else (4 if mr40[j] >= 0.50 else 0)
                if mr40[j] >= 0.60 and amt20[j] >= 7.5:
                    r8_sc += 6
            if fh[j] <= 50 and np.isfinite(dd120_lo) and dd120_lo <= -0.30 and np.isfinite(inst_l3[j]) and inst_l3[j] > 0:
                r8_sc += 6
            r10_pen = (-18 if (np.isfinite(xq_sg[j]) and xq_sg[j] >= 2.5) else 0) + (-10 if (np.isfinite(ret_pct[j]) and ret_pct[j] >= 0.85) else 0) + (-12 if (np.isfinite(fmv[j]) and fmv[j] < 25.0) else 0)
            if 50 + r1_us + r2_lc + r3_in + r4_pol + r5_pos + r6_ig + r7_bt + r8_sc + 10 + r10_pen >= 133:
                s1_ub.add((str(env1.codes[j]), str(env1.dates_ev[tc])))
    env1.close()
    s1_df = pd.read_parquet(BD_FULL / "s1_v21_sigs.parquet")
    assert all((str(r.code), str(r.signal_date)) in s1_ub for r in s1_df.itertuples()), "S1 UB miss!"

    # S2 UB (using g1c_hi & reb_hi + w_ub + sc_ub>=91)
    env2 = p5.load_s2_part5_env(p6.CACHE_NF_FULL, p5.S2_EXTRA_FULL, cutoff_date=dates[-1])
    i0, i1 = env2["i0"], env2["i_end"]
    ah2 = np.asarray(env2["ah"])
    ac2 = np.asarray(env2["ac"])
    pac2 = np.load(p6.CACHE_NF_FULL / "prev_adj_close.npy", mmap_mode="r")[i0:i1]
    a20_2 = np.load(p6.CACHE_NF_FULL / "amt20_yi.npy", mmap_mode="r")[i0:i1]
    a20v60_2 = np.load(p6.CACHE_NF_FULL / "amt20v60.npy", mmap_mode="r")[i0:i1]
    fh_sq2 = np.load(p6.CACHE_NF_FULL / "f_fh_sweet_qoq.npy", mmap_mode="r")[i0:i1]
    pm_nf2 = np.load(p6.CACHE_NF_FULL / "f_pm_newface_anti_old.npy", mmap_mode="r")[i0:i1]
    fh_c2 = np.load(p6.CACHE_NF_FULL / "fh_cnt.npy", mmap_mode="r")[i0:i1]
    pm_p42 = np.load(p6.CACHE_NF_FULL / "pm_prev4q_max.npy", mmap_mode="r")[i0:i1]
    cr2 = np.load(p6.CACHE_NF_FULL / "close_raw.npy", mmap_mode="r")[i0:i1]
    brk2 = np.load(p5.S2_EXTRA_FULL / "brk180_raw.npy", mmap_mode="r")
    rk_w2 = np.load(p5.S2_EXTRA_FULL / "rk_wave_tier_w25.npy", mmap_mode="r")
    rk_e2 = np.load(p5.S2_EXTRA_FULL / "rk_20cm_elastic.npy", mmap_mode="r")
    bt2 = np.load(p6.CACHE_NF_FULL / "board_type.npy")
    codes2 = np.asarray(env2["codes"], dtype=str)
    dates2 = np.asarray(env2["dates"], dtype=str)
    is20_2 = np.asarray(env2["is_20cm"], dtype=bool)
    ht2 = np.asarray(env2["ht"], dtype=bool)
    tr2 = np.load(p6.CACHE_NF_FULL / "tradable_T.npy", mmap_mode="r")[i0:i1]
    st2 = np.load(p6.CACHE_NF_FULL / "is_st.npy", mmap_mode="r")[i0:i1]
    gv2 = np.asarray(env2["gov"], dtype=bool)
    dl2 = np.load(p6.CACHE_NF_FULL / "days_listed.npy", mmap_mode="r")[i0:i1]
    non_bj2 = (~np.char.startswith(codes2, "8")) & (~np.char.startswith(codes2, "4")) & (~np.char.startswith(codes2, "920")) & (bt2 != 2)
    ar20_2 = np.load(p6.CACHE_NF_FULL / "amt_ratio20.npy", mmap_mode="r")[i0:i1]
    g1c_hi = mac["g1c_hi"].to_numpy(bool) | env2["g1c"]
    reb_hi = mac["reb_hi"].to_numpy(bool) | env2["rebound_ok"]
    s2_ub: set[tuple[str, str]] = set()
    for t in range(env2["T"] - 1):
        if not (g1c_hi[t] and reb_hi[t]):
            continue
        ok = ht2[t] & tr2[t] & (~st2[t]) & (~gv2[t]) & non_bj2 & (dl2[t] >= 60) & (a20_2[t] >= 1.7) & ((cr2[t] * (ah2[t] / np.maximum(ac2[t], 1e-6))) >= 1.2)
        if not ok.any():
            continue
        r1_hi = ah2[t] / np.maximum(pac2[t], 1e-6) - 1.0
        b18_hi = np.where(ac2[t] > 0, np.minimum(1.0, brk2[t] * (ah2[t] / np.maximum(ac2[t], 1e-6))), brk2[t])
        r2_ub = np.zeros(len(codes2), np.int32)
        r2_ub[b18_hi >= 0.86] = 3
        r2_ub[b18_hi >= 0.92] = 6
        r2_ub[a20v60_2[t] >= 1.35] += 4
        ar_hi = ar20_2[t] * 2.1
        r3_ub = np.where(
            is20_2 & (r1_hi >= 0.06) & (ar_hi >= 1.3), 10,
            np.where((r1_hi >= 0.04) & (ar_hi >= 1.2), 6, np.where((r1_hi >= 0.02) & (ar_hi >= 1.1), 3, 0)),
        )
        r5_ex = np.zeros(len(codes2), np.int32)
        r5_ex[fh_sq2[t] >= 0.50] = 2
        r5_ex[fh_sq2[t] >= 0.78] = 6
        r5_ex[fh_sq2[t] >= 0.95] = 10
        r5_ex[pm_nf2[t] >= 1.0] += 4
        crd_ex = np.where((pm_p42[t] >= 3) | (fh_c2[t] >= 220), -10, np.where((pm_p42[t] >= 2) | (fh_c2[t] >= 120), -5, 0))
        w_ub = np.where((rk_w2[t] >= 0.78) | np.isnan(rk_w2[t]), 10, np.where((rk_w2[t] >= 0.62) | (is20_2 & (rk_e2[t] >= 0.78)), 5, 0))
        sc_ub = 60 + w_ub + r2_ub + r3_ub + r5_ex + crd_ex
        for j in np.flatnonzero(ok & (sc_ub >= 91)):
            s2_ub.add((codes2[j], dates2[t]))
    c21.close_s2_v21_env(env2)
    s2_df = pd.read_parquet(BD_FULL / "s2_rot1_sigs.parquet")
    assert all((str(r.code), str(r.signal_date)) in s2_ub for r in s2_df.itertuples()), "S2 UB miss!"

    # S3 UB (exact tightened mathematical UB)
    env3, aux3 = p4.load_env_and_arrays(
        p6.CACHE_NF_FULL,
        SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card/_cache_s3_v2",
        dates[-1],
    )
    dates_all = np.load(p6.CACHE_NF_FULL / "dates.npy").astype("<U10")
    i0_3 = int(np.searchsorted(dates_all, str(env3.dates[0]), side="left"))
    i1_3 = i0_3 + env3.T
    ah3 = np.asarray(aux3["ah"])
    al3 = np.load(p6.CACHE_NF_FULL / "adj_low.npy", mmap_mode="r")[i0_3:i1_3]
    ac3 = np.load(p6.CACHE_NF_FULL / "adj_close.npy", mmap_mode="r")[i0_3:i1_3]
    m20_3 = np.load(p6.CACHE_NF_FULL / "ma20.npy", mmap_mode="r")[i0_3:i1_3]
    m60_3 = np.load(p6.CACHE_NF_FULL / "ma60.npy", mmap_mode="r")[i0_3:i1_3]
    g1b_hi = mac["g1b_hi"].to_numpy(bool) | env3.g1b
    s3_ub: set[tuple[str, str]] = set()
    for t in range(env3.T - 1):
        if not g1b_hi[t]:
            continue
        df3 = p4.extract_broad_day_df(env3, aux3, t)
        if df3.empty:
            continue
        cjs = df3["j"].to_numpy(np.int32)
        il = df3["sw2_inst_lead3_t1"].to_numpy()
        il_pos = np.isfinite(il) & (il >= 0.0)
        r4_s = np.where(np.isfinite(il), np.where(il >= 0.50, 12, np.where(il > 0.0, 6, -12)), -6)
        r7_s = df3["R7_chip_dual"].to_numpy(np.int32)
        r8_s = df3["R8_20cm_washout"].to_numpy(np.int32)
        r9_s = df3["R9_crowd_inst"].to_numpy(np.int32)
        fc = df3["fh_cnt"].to_numpy()
        pm = df3["pm_prev4q"].to_numpy()
        dist = np.isfinite(il) & (il < 0.0)
        r9_u = np.where((fc >= 200.0) & (pm >= 2.0), np.where(dist, -10, -6), r9_s)
        m20_min = m20_3[t, cjs] - np.maximum(0.0, ac3[t, cjs] - al3[t, cjs]) / 20.0
        m20_max = m20_3[t, cjs] + np.maximum(0.0, ah3[t, cjs] - ac3[t, cjs]) / 20.0
        ab20_pos = np.isfinite(m20_min) & (ah3[t, cjs] > m20_min)
        m60_min = m60_3[t, cjs] - np.maximum(0.0, ac3[t, cjs] - al3[t, cjs]) / 60.0
        bull_pos = ab20_pos & np.isfinite(m60_min) & (m20_max > m60_min)
        r3_ub = np.where(bull_pos, 8, np.where(ab20_pos, 3, -14))
        b18_hi = np.where(ac3[t, cjs] > 0, np.minimum(1.0, df3["brk180"].to_numpy() * (ah3[t, cjs] / np.maximum(ac3[t, cjs], 1e-6))), df3["brk180"].to_numpy())
        p18 = df3["pos180"].to_numpy()
        r1_ub = np.where(b18_hi >= 0.88, 10, np.where((p18 + np.maximum(0.0, ah3[t, cjs] - ac3[t, cjs]) / np.maximum(ac3[t, cjs], 1e-6)) >= 0.45, 7, 4))
        i20 = df3["i20"].to_numpy()
        r2_ub = np.where(~np.isfinite(i20), 4, np.where(i20 >= 0.72, 12, np.where(i20 >= 0.52, 9, np.where(i20 >= 0.35, 4, 0))))
        t5_rk = df3["sw2_t5_rk"].to_numpy()
        g5_ub = np.where(t5_rk <= 11, np.where(il_pos, 12, 0), np.where(t5_rk <= 18, np.where(il_pos, 6, 0), np.where(t5_rk <= 31, 0, -10)))
        r7_ub = np.where((fc <= 60) & (pm <= 2), np.minimum(12, r7_s + 4), np.where(i20 >= 0.55, np.minimum(12, r7_s + 4), r7_s))
        is20_c = env3.is_20cm[cjs]
        r8_ub = np.where(is20_c, np.minimum(16, r8_s + 4), np.minimum(4, r8_s + 4))
        sc_ub = 50 + r1_ub + r2_ub + r3_ub + r4_s + r7_ub + r8_ub + r9_u + g5_ub
        for r in df3.loc[sc_ub >= 118].itertuples(index=False):
            s3_ub.add((str(env3.codes[int(r.j)]), str(env3.dates[t])))
    env3.close()
    s3_df = pd.read_parquet(BD_FULL / "s3_c_sigs.parquet")
    assert all((str(r.code), str(r.signal_date)) in s3_ub for r in s3_df.itertuples()), "S3 UB miss!"

    # S4 exact mathematical UB (sc_v2_ub >= 118)
    nf = r0.NF_FULL
    i0_4 = int(np.searchsorted(dates_all, dates[0], side="left"))
    sl = slice(i0_4, i0_4 + T_w)
    codes_all = np.load(nf / "codes.npy").astype(str)
    tickers_all = np.load(nf / "tickers.npy").astype(str)
    bt_all = np.load(nf / "board_type.npy")
    non_bj = ~((bt_all == 2) | (bt_all == 3) | np.char.endswith(tickers_all, ".BJ") | np.char.startswith(codes_all, "8") | np.char.startswith(codes_all, "4") | np.char.startswith(codes_all, "920"))
    is20_all = np.array([str(t).startswith(("300", "301", "688", "689")) for t in tickers_all], dtype=bool)
    with open(r0.SW_VOCAB_P, encoding="utf-8") as f:
        sw_v = json.load(f)
    sw1_names, sw2_names = list(sw_v["sw1"]), list(sw_v["sw2"])
    K2, unk2 = len(sw2_names), int(sw_v["unk2"])
    s2i = {nm: idx for idx, nm in enumerate(sw2_names)}
    d2i = {d: i for i, d in enumerate(dates)}
    sw2_us_cid = np.array([r0.map_sw_to_us_chain("", nm2) for nm2 in sw2_names], dtype=np.int8)
    sw1_us_cid = np.array([r0.map_sw_to_us_chain(nm1, "") for nm1 in sw1_names], dtype=np.int8)
    us_info, comm_info = r0.load_us_and_comm_aligned(ctx["dates"], dates[-1])
    ih = pd.read_parquet(r0.IR_HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"])
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= dates[0]) & (ih["d"] <= dates[-1])]
    k2_inst3 = np.full((T_w, K2), np.nan, dtype=np.float32)
    for row in ih.itertuples(index=False):
        ti, ki = d2i.get(str(row.d), -1), s2i.get(str(row.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(row.inst_lead_minus_retail_lag_3layer_t1):
            k2_inst3[ti, ki] = float(row.inst_lead_minus_retail_lag_3layer_t1)

    ht4 = np.load(nf / "has_trade.npy", mmap_mode="r")[sl]
    tr4 = np.load(nf / "tradable_T.npy", mmap_mode="r")[sl]
    st4 = np.load(nf / "is_st.npy", mmap_mode="r")[sl]
    gv4 = np.load(nf / "gov_block.npy", mmap_mode="r")[sl]
    dl4 = np.load(nf / "days_listed.npy", mmap_mode="r")[sl]
    cr4 = np.load(nf / "close_raw.npy", mmap_mode="r")[sl]
    a20_4 = np.load(nf / "amt20_yi.npy", mmap_mode="r")[sl]
    ao4 = np.load(nf / "adj_open.npy", mmap_mode="r")[sl]
    ah4 = np.load(nf / "adj_high.npy", mmap_mode="r")[sl]
    al4 = np.load(nf / "adj_low.npy", mmap_mode="r")[sl]
    ac4 = np.load(nf / "adj_close.npy", mmap_mode="r")[sl]
    pac4 = np.load(nf / "prev_adj_close.npy", mmap_mode="r")[sl]
    m20_4 = np.load(nf / "ma20.npy", mmap_mode="r")[sl]
    r20_4 = np.load(nf / "r20.npy", mmap_mode="r")[sl]
    r60_4 = np.load(nf / "r60.npy", mmap_mode="r")[sl]
    fh_4 = np.load(nf / "fh_cnt.npy", mmap_mode="r")[sl]
    pm_4 = np.load(nf / "pm_prev4q_max.npy", mmap_mode="r")[sl]
    fh_sq4 = np.load(nf / "f_fh_sweet_qoq.npy", mmap_mode="r")[sl]
    pm_nf4 = np.load(nf / "f_pm_newface_anti_old.npy", mmap_mode="r")[sl]
    a20v60_4 = np.load(nf / "amt20v60.npy", mmap_mode="r")[sl]
    p120_4 = np.load(nf / "pos120.npy", mmap_mode="r")[sl]
    sw1_4 = np.load(nf / "sw1.npy", mmap_mode="r")[sl]
    sw2_4 = np.load(nf / "sw2.npy", mmap_mode="r")[sl]
    zt_mm = np.load(nf / "zt_flag.npy", mmap_mode="r")
    s2d20 = np.load(nf / "f_sw2_desoe_20d.npy", mmap_mode="r")[sl]
    in2_20 = np.load(nf / "f_intra_sw2_r20.npy", mmap_mode="r")[sl]
    s2sh5 = np.load(nf / "f_sw2_amt_share_5d.npy", mmap_mode="r")[sl]
    xq5 = np.load(nf / "xq_surge_5v60.npy", mmap_mode="r")[sl]
    ip95 = np.load(nf / "ind_rep_p95.npy", mmap_mode="r")[sl]
    s4_ub: set[tuple[str, str]] = set()
    g1c_lo = mac["g1c_lo"].to_numpy(bool) & ctx["env"].g1c

    for t in range(T_w - 1):
        if g1c_lo[t]:
            continue
        g_t = i0_4 + t
        zt_5d = np.sum(zt_mm[g_t - 4 : g_t + 1], axis=0, dtype=np.float32) if g_t >= 4 else np.zeros(len(codes_all), dtype=np.float32)
        elig = ht4[t] & tr4[t] & (~st4[t]) & (~gv4[t]) & non_bj & (dl4[t] >= 120) & (a20_4[t] >= 2.2) & (zt_5d <= 2)
        if not elig.any():
            continue
        s1_t, s2_t = sw1_4[t], sw2_4[t]
        ok2 = (s2_t >= 0) & (s2_t < K2) & (s2_t != unk2)
        cid_t = np.where(ok2 & (sw2_us_cid[np.clip(s2_t, 0, K2 - 1)] >= 0), sw2_us_cid[np.clip(s2_t, 0, K2 - 1)],
                         np.where((s1_t >= 0) & (s1_t < len(sw1_names)), sw1_us_cid[np.clip(s1_t, 0, len(sw1_names) - 1)], -1))
        has_us = cid_t >= 0
        us_r20 = np.where(has_us, us_info["r20"][t, np.clip(cid_t, 0, 6)], np.nan)
        us_r60 = np.where(has_us, us_info["r60"][t, np.clip(cid_t, 0, 6)], np.nan)
        us_ex20 = np.where(has_us, us_info["ex20"][t, np.clip(cid_t, 0, 6)], np.nan)
        r20_lo = np.where(ac4[t] > 0, (1.0 + np.nan_to_num(r20_4[t], nan=0.0)) * (al4[t] / np.maximum(ac4[t], 1e-6)) - 1.0, 0.0)
        scis20_hi = us_r20 - r20_lo
        m20_min = m20_4[t] - np.maximum(0.0, ac4[t] - al4[t]) / 20.0
        r1_hi = ah4[t] / np.maximum(pac4[t], 1e-6) - 1.0
        ah_raw = cr4[t] * (ah4[t] / np.maximum(ac4[t], 1e-6))
        e4 = elig & (ah_raw >= 1.2) & has_us & np.isfinite(us_r20) & (us_r20 >= 0.04) & (us_ex20 >= 0.01) & (scis20_hi >= 0.05) & np.isfinite(m20_min) & (ah4[t] >= m20_min * 0.99) & (r1_hi >= 0.015) & (ah4[t] > ao4[t])
        if not e4.any():
            continue
        inst3 = np.full(len(codes_all), np.nan, dtype=np.float32)
        inst3[ok2] = k2_inst3[t, s2_t[ok2]]
        for j in np.flatnonzero(e4):
            s20 = float(scis20_hi[j])
            r60_lo = ((1.0 + float(r60_4[t, j])) * (float(al4[t, j]) / max(float(ac4[t, j]), 1e-6)) - 1.0) if np.isfinite(r60_4[t, j]) else 0.0
            s60 = float(us_r60[j]) - r60_lo
            ux20 = float(us_ex20[j])
            ur60 = float(us_r60[j])
            i3v = float(inst3[j])
            s2dv, in20v = float(s2d20[t, j]), float(in2_20[t, j])
            fhv, pmv = float(fh_4[t, j]), float(pm_4[t, j])
            b_sc20 = 16 if s20 >= 0.22 else (10 if s20 >= 0.12 else 4)
            b_ux20 = 8 if (np.isfinite(ux20) and ux20 >= 0.06) else (4 if (np.isfinite(ux20) and ux20 >= 0.02) else 0)
            b_us60 = 6 if (np.isfinite(ur60) and ur60 >= 0.15 and np.isfinite(s60) and s60 >= 0.10) else 0
            b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
            b_s2d = ((8 if s2dv >= 0.70 else (4 if s2dv >= 0.55 else -6)) if np.isfinite(s2dv) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
            b_crw = (12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))) + (5 if (pm_nf4[t, j] >= 1.0 or fh_sq4[t, j] >= 0.78) else 0)
            r1v = float(r1_hi[j])
            b_ign = (10 if (is20_all[j] and r1v >= 0.05) else (7 if r1v >= 0.03 else 3)) + (4 if (np.isfinite(a20v60_4[t, j]) and a20v60_4[t, j] >= 1.05) else 0)
            b_trd = 6
            pv_lo = float(p120_4[t, j]) - max(0.0, float(ac4[t, j] - al4[t, j])) / max(float(ac4[t, j]), 1e-6) if np.isfinite(p120_4[t, j]) else 0.5
            b_pos = 4 if pv_lo <= 0.72 else (-10 if pv_lo > 0.85 else -6)
            b_clm = (-8 if (np.isfinite(s2sh5[t, j]) and s2sh5[t, j] >= 0.055) else 0) + (-10 if (xq5[t, j] >= 2.5 or ip95[t, j]) else 0)
            b_br = 4
            if 50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_crw + b_ign + b_trd + b_pos + b_clm + b_br >= 118:
                s4_ub.add((codes_all[j], dates[t]))

    s4_ref = set()
    for ts, lst in ctx["sigs"]["S4_BEAR_V2"].items():
        for c in lst:
            if int(c["score"]) >= 118:
                s4_ref.add((str(ctx["env"].codes[c["m"]]), dates[ts]))
    assert s4_ref <= s4_ub, f"S4 UB miss: {len(s4_ref - s4_ub)}"

    union_all = s1_ub | s2_ub | s3_ub | s4_ub | m2_pairs | m3_pairs
    have_5m = build_local_5m_index()
    covered_local = union_all & have_5m
    missing = union_all - have_5m

    rows = []
    for c, d in sorted(union_all):
        rows.append({
            "code": c, "date": d,
            "s1": (c, d) in s1_ub, "s2": (c, d) in s2_ub, "s3": (c, d) in s3_ub, "s4": (c, d) in s4_ub,
            "m2": (c, d) in m2_pairs, "m3": (c, d) in m3_pairs,
            "in_local_5m": (c, d) in have_5m,
        })
    mf = pd.DataFrame(rows)
    mf.to_parquet(OUT_DIR / "fetch_manifest.parquet", index=False)

    stats = {
        "S1_ub": len(s1_ub), "S2_ub": len(s2_ub), "S3_ub": len(s3_ub), "S4_ub": len(s4_ub),
        "M2_pairs": len(m2_pairs), "M3_pairs": len(m3_pairs),
        "union_total": len(union_all), "unique_codes": int(mf["code"].nunique()),
        "covered_local_5m": len(covered_local), "missing_to_fetch": len(missing),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "fetch_manifest_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
