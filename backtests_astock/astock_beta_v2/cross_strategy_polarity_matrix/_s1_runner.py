#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
S1 Policy Bottom V2.1 single-lever polarity sweep worker.
Reuses S1CardEnv + s1_v21_exits + unified MFE calculation. Peak RSS < 1.0 GB.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as cm  # noqa: E402

S1_V21_DIR = cm.SIM / "backtests_astock/astock_beta_v2/s1_policy_card_v21"
S1_V2_DIR = cm.SIM / "backtests_astock/astock_beta_v2/s1_policy_card"
S1_V1_DIR = cm.SIM / "backtests_astock/astock_beta_v1/s1_policy_card"
COMMON_DIR = cm.SIM / "backtests_astock/astock_beta_v1/common"
S1_NOFIN_DIR = cm.SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"

for _p in (str(S1_V21_DIR), str(S1_V2_DIR), str(S1_V1_DIR), str(COMMON_DIR), str(S1_NOFIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nofin_cache_builder as ncb  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402
import s1_v21_exits as s1x  # noqa: E402


def _make_s1_exit_fn(be_trig: float | None):
    base_fn = s1x.make_exit_fn("X0_V2_BASE", scale=1.0)
    if be_trig is None:
        return base_fn

    def fn(**k) -> str | None:
        if k["hd"] >= 1 and k["peak_gh"] >= be_trig and k["g_ret"] <= 0.0:
            return "EXIT_BREAKEVEN_GUARD"
        return base_fn(**k)

    return fn


def _score_s1_day(
    env: scd.S1CardEnv,
    pos180_mm: np.ndarray,
    r60_mm: np.ndarray,
    a520_mm: np.ndarray,
    clv20: np.ndarray,
    kpl20: np.ndarray,
    kpl60: np.ndarray,
    sw2_fast_ok: np.ndarray,
    t: int,
    cfg: dict,
) -> list[dict]:
    r1 = np.asarray(env.mm["ret_1d"][t], dtype=np.float64)
    st = np.asarray(env.mm["is_st"][t], dtype=bool)
    dl = np.asarray(env.mm["days_listed"][t], dtype=np.int32)
    amt20 = np.asarray(env.mm["amt20_yi"][t], dtype=np.float64)
    rcl = np.asarray(env.mm["raw_close"][t], dtype=np.float64)
    fmv = np.asarray(env.mm["float_mv_yi"][t], dtype=np.float64)
    trap150 = np.asarray(env.mm["zt_150yi_trap_5d"][t], dtype=np.int8)

    min_dl = int(cfg.get("min_dl", 120))
    elig = (~st) & (dl >= min_dl) & (amt20 >= 2.0) & (rcl >= 1.2) & np.isfinite(r1) & (r1 >= 0.04) & (trap150 == 0)
    elig &= env.non_bj

    s2_id = np.asarray(env.mm["sw_l2"][t], dtype=np.int32)
    inst_l3 = np.asarray(env.mm["sw2_inst_lead3_t1"][t], dtype=np.float64)[s2_id]

    inst_mode = cfg.get("inst_mode", "POS_SOFT")
    if inst_mode == "POS_HARD_FLOOR":
        elig &= np.isfinite(inst_l3) & (inst_l3 >= 0.0)

    if cfg.get("sector_mode", "NO_SECTOR_LOCK") == "SW2_FAST":
        in_s2 = np.zeros(env.N, dtype=bool)
        ok2 = (s2_id >= 0) & (s2_id < len(env.sw2_names))
        in_s2[ok2] = sw2_fast_ok[t, s2_id[ok2]]
        elig &= in_s2

    cjs = np.array([int(j) for j in np.flatnonzero(elig) if not env.is_gov_blocked(t, int(j), 20)], dtype=np.int32)
    if not len(cjs):
        return []

    s1_id = np.asarray(env.mm["sw_l1"][t], dtype=np.int32)
    sw1_sh = np.asarray(env.mm["sw1_amt_sh"][t], dtype=np.float64)[s1_id]
    sw2_sh = np.asarray(env.mm["sw2_amt_sh"][t], dtype=np.float64)[s2_id]
    sw2_nl = np.asarray(env.mm["sw2_n_liq"][t], dtype=np.int32)[s2_id]

    dd60 = np.asarray(env.mm["dd60"][t], dtype=np.float64)
    dd120 = np.asarray(env.mm["dd120"][t], dtype=np.float64)
    r20 = np.asarray(env.mm["ret_20d"][t], dtype=np.float64)
    r5 = np.asarray(env.mm["ret_5d"][t], dtype=np.float64)
    r60 = np.asarray(r60_mm[t], dtype=np.float64)
    a520 = np.asarray(a520_mm[t], dtype=np.float64)
    clv_day = np.asarray(env.mm["clv"][t], dtype=np.float64)
    clv_s20 = clv20[t]
    p180 = np.asarray(pos180_mm[t], dtype=np.float64)
    aspk = np.asarray(env.mm["amt_spk"][t], dtype=np.float64)
    mr40 = np.asarray(env.mm["mr40"][t], dtype=np.float64)
    bc3 = np.asarray(env.mm["beta_c300_120"][t], dtype=np.float64)
    bdn = np.asarray(env.mm["beta_dn_star50_120"][t], dtype=np.float64)
    us_r20 = env.get_us_r20_row(t, s1_id, s2_id)
    us_scis = us_r20 - r20
    pol_sc, _ = env.get_pol_match_row(t, s1_id, s2_id)

    gold20 = np.asarray(env.mm["sw2_gold_20d_t1"][t], dtype=np.float64)[s2_id]
    br_z60 = np.asarray(env.mm["sw2_br_z60_t1"][t], dtype=np.float64)[s2_id]
    ret_pct = np.asarray(env.mm["sw2_ret_pct_t1"][t], dtype=np.float64)[s2_id]
    pm_m4 = np.asarray(env.mm["pm_max4q"][t], dtype=np.float64)
    fh = np.asarray(env.mm["fund_cnt"][t], dtype=np.float64)
    xq_sg = np.asarray(env.mm["xq_surge_5v60"][t], dtype=np.float64)
    gb_sg = np.asarray(env.mm["gb_surge_1v60"][t], dtype=np.float64)

    s1_sh_all = np.asarray(env.mm["sw1_amt_sh"][t], dtype=np.float64)
    s1_r5_all = np.asarray(env.mm["sw1_r5"][t], dtype=np.float64)
    top_s1 = set(np.argsort(np.where(s1_sh_all >= 0.05, s1_r5_all, -1e9))[::-1][:3].tolist())
    s2_sh_all = np.asarray(env.mm["sw2_amt_sh"][t], dtype=np.float64)
    s2_nl_all = np.asarray(env.mm["sw2_n_liq"][t], dtype=np.int32)
    s2_r5_all = np.asarray(env.mm["sw2_r5"][t], dtype=np.float64)
    top_s2 = set(np.argsort(np.where((s2_sh_all >= 0.015) & (s2_nl_all >= 8), s2_r5_all, -1e9))[::-1][:5].tolist())

    pm_mode = cfg.get("pm_mode", "BASE_V21")
    r11_mode = cfg.get("r11_mode", "ZERO")
    sent_mode = cfg.get("sent_mode", "BASE_V21")
    kpl_mode = cfg.get("kpl_mode", "ZERO")
    kpl_win = int(cfg.get("kpl_win", 20))

    cands: list[dict] = []
    for j_np in cjs:
        j = int(j_np)
        r1_us = 0
        if np.isfinite(us_scis[j]):
            if us_scis[j] >= 0.30: r1_us = 22
            elif us_scis[j] >= 0.20: r1_us = 16
            elif us_scis[j] >= 0.10: r1_us = 9
            elif us_scis[j] >= 0.0: r1_us = -14
            else: r1_us = -30

        # R2: Light chip wash (unchanged <=80) + Lever 1 PM crowding polarity
        r2_lc = 0
        if fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]):
            if dd120[j] <= -0.45: r2_lc = 16
            elif dd120[j] <= -0.30: r2_lc = 11
        elif fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30:
            r2_lc = 5

        if pm_mode == "BASE_V21":
            if not ((fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]) and dd120[j] <= -0.30) or (fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30)):
                if fh[j] > 120:
                    r2_lc = -6
        else:
            tier_hi = (fh[j] >= 200.0) and (pm_m4[j] >= 3.0)
            tier_lo = (fh[j] > 120.0) and (not tier_hi)
            if pm_mode == "NEG_HEAVY":
                r2_crowd = -24 if tier_hi else (-10 if tier_lo else 0)
            elif pm_mode == "NEG_MILD":
                r2_crowd = -10 if tier_hi else (-4 if tier_lo else 0)
            elif pm_mode == "DYN_INST_NEG":
                dist = np.isfinite(inst_l3[j]) and (inst_l3[j] < 0.0)
                r2_crowd = (-8 if tier_hi else (-4 if tier_lo else 0)) if dist else 0
            elif pm_mode == "ZERO":
                r2_crowd = 0
            elif pm_mode == "POS_MILD":
                r2_crowd = 6 if tier_hi else (3 if tier_lo else 0)
            elif pm_mode == "POS_MED":
                r2_crowd = 12 if tier_hi else (6 if tier_lo else 0)
            else:
                raise ValueError(pm_mode)
            r2_lc += r2_crowd

        # R3: 3-Layer SW2 Institutional Lead (Lever 5)
        low_mid = np.isfinite(p180[j]) and p180[j] < 0.65
        r3_in = 0
        il_val = inst_l3[j]
        if inst_mode == "ZERO":
            r3_in = 0
        else:
            il_eff = (-il_val) if (inst_mode == "NEG_REVERSE" and np.isfinite(il_val)) else il_val
            if np.isfinite(il_eff):
                if il_eff >= 0.50 or (inst_mode != "NEG_REVERSE" and np.isfinite(gold20[j]) and gold20[j] >= 1):
                    r3_in = 14 if low_mid else 7
                elif il_eff > 0.0:
                    r3_in = 6
                elif il_eff < -0.30:
                    r3_in = -8
            elif np.isfinite(br_z60[j]) and br_z60[j] >= 0.5 and inst_mode != "NEG_REVERSE":
                r3_in = 4

        r4_pol = 12 if pol_sc[j] >= 4.0 else (8 if pol_sc[j] >= 2.0 else (4 if pol_sc[j] > 0.0 else 0))

        r5_pos = 0
        if np.isfinite(p180[j]):
            if p180[j] < 0.25: r5_pos += 12
            elif p180[j] < 0.55: r5_pos += 6
        if np.isfinite(dd60[j]):
            if dd60[j] <= -0.35: r5_pos += 10
            elif dd60[j] <= -0.25: r5_pos += 5
            elif dd60[j] > -0.15: r5_pos -= 6

        r6_ig = 0
        if env.is_20cm[j]:
            r6_ig += 10
            if low_mid:
                if r1[j] >= 0.14: r6_ig += 8
                elif r1[j] >= 0.08: r6_ig += 4

        r7_bt = 0
        if (np.isfinite(bc3[j]) and bc3[j] >= 1.8) or (np.isfinite(bdn[j]) and bdn[j] >= 1.5): r7_bt = 9
        elif (np.isfinite(bc3[j]) and bc3[j] >= 1.3) or (np.isfinite(bdn[j]) and bdn[j] >= 1.2): r7_bt = 5
        elif np.isfinite(bc3[j]) and bc3[j] < 0.9: r7_bt = -8

        r8_sc = 0
        if np.isfinite(mr40[j]):
            if mr40[j] >= 0.80: r8_sc += 8
            elif mr40[j] >= 0.50: r8_sc += 4
            if mr40[j] >= 0.60 and amt20[j] >= 8.0: r8_sc += 6
        if fh[j] <= 50 and np.isfinite(dd120[j]) and dd120[j] <= -0.30 and np.isfinite(il_val) and il_val > 0:
            r8_sc += 6

        r9_cap = 0
        if sw1_sh[j] >= 0.05 and sw2_sh[j] >= 0.015 and sw2_nl[j] >= 8:
            r9_cap += 5
            if int(s1_id[j]) in top_s1 or int(s2_id[j]) in top_s2:
                r9_cap += 5

        # R10 structural penalties + Lever 3 sentiment polarity
        r10_pen = 0
        if np.isfinite(p180[j]):
            if p180[j] > 0.90: r10_pen -= 16
            elif p180[j] > 0.80: r10_pen -= 8
        hi_pos = (np.isfinite(p180[j]) and p180[j] >= 0.65) or (np.isfinite(dd60[j]) and dd60[j] > -0.20)
        if hi_pos and np.isfinite(aspk[j]) and aspk[j] >= 3.5:
            r10_pen -= 14
        if np.isfinite(fmv[j]) and fmv[j] < 25.0:
            r10_pen -= 12

        xq_v = float(xq_sg[j]) if np.isfinite(xq_sg[j]) else 0.0
        gb_v = float(gb_sg[j]) if np.isfinite(gb_sg[j]) else 0.0
        rp_v = float(ret_pct[j]) if np.isfinite(ret_pct[j]) else 0.0
        if sent_mode in ("BASE_V21", "NEG_UNCAP"):
            sent_raw = (-18 if xq_v >= 2.5 else 0) + (-10 if rp_v >= 0.85 else 0)
            r10_pen += sent_raw
        elif sent_mode == "NEG_CAP16":
            sent_raw = (-18 if xq_v >= 2.5 else 0) + (-10 if rp_v >= 0.85 else 0)
            r10_pen += max(sent_raw, -16)
        elif sent_mode == "NEG_CAP8":
            sent_raw = (-18 if xq_v >= 2.5 else 0) + (-10 if rp_v >= 0.85 else 0)
            r10_pen += max(sent_raw, -8)
        elif sent_mode == "ZERO":
            pass
        elif sent_mode == "POS_HEAT_MOMENTUM":
            if (xq_v >= 2.5) or (gb_v >= 6.0) or (rp_v >= 0.85):
                r10_pen += 6

        # Lever 2: R11 short-term surge & high close
        r11_pt = 0
        r5v = float(r5[j]) if np.isfinite(r5[j]) else 0.0
        r60v = float(r60[j]) if np.isfinite(r60[j]) else 0.0
        av = float(a520[j]) if np.isfinite(a520[j]) else 0.0
        clv20v = float(clv_s20[j]) if np.isfinite(clv_s20[j]) else 0.0
        clvdv = float(clv_day[j]) if np.isfinite(clv_day[j]) else 0.0
        if r11_mode == "NEG_ANTI_BREAKOUT":
            r11_pt += -16 if r5v >= 0.113 else (-6 if r5v >= 0.08 else 0)
            if r60v >= 0.55: r11_pt -= 8
            if av >= 1.55: r11_pt -= 12
            if clv20v >= 0.90: r11_pt -= 10
        elif r11_mode == "POS_REWARD_BREAKOUT":
            r11_pt += 8 if r5v >= 0.12 else (4 if r5v >= 0.08 else 0)
            if clvdv >= 0.85:
                r11_pt += 4

        # Lever 4: KPL first add PIT
        kpl_pt = 0
        if kpl_mode != "ZERO":
            hit_kpl = bool(kpl20[t, j]) if kpl_win == 20 else bool(kpl60[t, j])
            if hit_kpl:
                kpl_pt = -8 if kpl_mode == "NEG_AVOID" else 6

        tot = 50 + r1_us + r2_lc + r3_in + r4_pol + r5_pos + r6_ig + r7_bt + r8_sc + r9_cap + r10_pen + r11_pt + kpl_pt
        champ_pts = int(r1_us + r2_lc + r3_in)
        us_v = float(us_scis[j]) if np.isfinite(us_scis[j]) else -9.0
        il3_v = float(il_val) if np.isfinite(il_val) else -9.0
        tie_key = (int(tot), champ_pts, round(us_v + 0.1 * il3_v, 6), round(float(amt20[j]), 4), -j)
        cands.append({
            "j": j,
            "score": int(tot),
            "champ_pts": champ_pts,
            "tie_key": tie_key,
            "r20": float(r20[j]) if np.isfinite(r20[j]) else 0.0,
            "amt20": float(amt20[j]),
            "breakdown": {
                "R1_us_scissors": int(r1_us), "R2_light_chip_wash": int(r2_lc),
                "R3_inst_lead3": int(r3_in), "R4_policy_llm": int(r4_pol),
                "R5_pos180_dd60": int(r5_pos), "R6_20cm_ign": int(r6_ig),
                "R7_beta": int(r7_bt), "R8_dual_scenario": int(r8_sc),
                "R9_cap_funnel": int(r9_cap), "R10_anti_chase_dist": int(r10_pen),
            },
        })

    cands.sort(key=lambda x: x["tie_key"], reverse=True)
    return cands


def _sim_s1_from_cands(env: scd.S1CardEnv, day_cands: dict[int, list[dict]], t_start: int, t_end: int, be_trig: float | None) -> tuple[pd.DataFrame, np.ndarray]:
    dates = env.dates_ev
    cost_buy, cost_sell = s1v2.cost_pair(30)
    exit_fn = _make_s1_exit_fn(be_trig)
    nav_ret = np.zeros(env.T, dtype=np.float64)
    trades = []
    t_cur = t_start
    last_sig = -999

    while t_cur < t_end:
        if t_cur not in day_cands or (t_cur - last_sig < 8):
            t_cur += 1
            continue
        passing = [c for c in day_cands[t_cur] if c["score"] >= s1v2.ENTRY_THRESHOLD]
        if not passing:
            t_cur += 1
            continue
        ent_t = t_cur + 1
        picked = None
        for rk_i, cand in enumerate(passing[:3], 1):
            j = cand["j"]
            if not bool(env.mm["buyable_open"][t_cur, j]):
                continue
            ao_e = float(env.mm["adj_open"][ent_t, j])
            ac_t = float(env.mm["adj_c_ff"][t_cur, j])
            if not (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ac_t) and ac_t > 0):
                continue
            gap = ao_e / ac_t - 1.0
            if gap > 0.08 or (cand["r20"] > 0.0 and gap > 0.05):
                continue
            picked = (cand, ao_e)
            break
        if picked is None:
            t_cur += 1
            continue

        cand, ent_px = picked
        best_j = cand["j"]
        ex_t, ex_px, net_r, reason, pk_gc, pk_gh, daily_rets = s1x.run_single_trade(
            env, t_cur, cand, ent_px, t_end, cost_buy, cost_sell, exit_fn
        )
        for ti, dr in daily_rets:
            nav_ret[ti] = dr
        trades.append({
            "j": best_j,
            "ticker": str(env.tickers[best_j]),
            "signal_date": str(dates[t_cur]),
            "entry_date": str(dates[ent_t]),
            "exit_date": str(dates[ex_t]),
            "ret": float(net_r),
            "reason": reason,
            "entry_adj_px": float(ent_px),
            "exit_adj_px": float(ex_px),
        })
        last_sig = t_cur
        t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (t_cur + 1)

    tr_df = pd.DataFrame(trades)
    if not tr_df.empty:
        ht_s1 = np.isfinite(env.mm["adj_c_ff"]) & (env.mm["adj_c_ff"] > 0)
        amt_yuan = env.mm["amount_yi"] * 1e8
        tr_df = cm.compute_unified_mfe(tr_df, dates, ht_s1, env.mm["adj_high"], env.mm["adj_c_ff"], amt_yuan, env.mm["amt20_yi"])
    return tr_df, nav_ret


def run_s1_worker(out_json_path: Path) -> None:
    t0 = time.time()
    pos180_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, S1_V21_DIR / "_cache_v21_extra")
    env = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos180_mm = np.load(pos180_p, mmap_mode="r")
    r60_mm = np.load(s1v2.BASE_CACHE_DIR / "ret_60d.npy", mmap_mode="r")
    a520_mm = np.load(s1v2.BASE_CACHE_DIR / "amt_surge_5v20.npy", mmap_mode="r")

    clv20 = cm.load_v6_aligned("f_macro_clv_s20", env.dates_ev, env.tickers, env.cutoff_date)
    kpl20, kpl60 = cm.load_kpl_pit_masks(env.dates_ev, env.codes, env.cutoff_date)

    sec_fast = cm.build_fast_sector_masks_by_name(env.cutoff_date)
    d2i_sf = {str(d): i for i, d in enumerate(sec_fast["dates"])}
    s2n_sf = {str(nm): i for i, nm in enumerate(sec_fast["sw2_names"])}
    sw2_fast_ok = np.zeros((env.T, len(env.sw2_names)), dtype=bool)
    s2_map = [s2n_sf.get(str(nm), -1) for nm in env.sw2_names]
    for ti, ds in enumerate(env.dates_ev):
        si = d2i_sf.get(str(ds), -1)
        if si >= 0:
            for k_loc, k_sf in enumerate(s2_map):
                if k_sf >= 0:
                    sw2_fast_ok[ti, k_loc] = bool(sec_fast["sw2_v21_ok"][si, k_sf])

    dates = env.dates_ev
    t_start = int(np.searchsorted(dates, cm.TUNE_START, side="left"))
    t_end = int(np.searchsorted(dates, cm.CUTOFF_DATE, side="right")) - 1
    sched = env.macro["sched_valve"]
    active_tcs = [tc for tc in range(t_start, t_end) if sched[tc] != 0 and env.macro["w1_exempt"][tc] > 0]

    def _run_cfg(cfg: dict) -> tuple[pd.DataFrame, np.ndarray]:
        dc = {}
        for tc in active_tcs:
            cs = _score_s1_day(env, pos180_mm, r60_mm, a520_mm, clv20, kpl20, kpl60, sw2_fast_ok, tc, cfg)
            pass_cands = [c for c in cs if c["score"] >= s1v2.ENTRY_THRESHOLD]
            if pass_cands:
                dc[tc] = pass_cands
        return _sim_s1_from_cands(env, dc, t_start, t_end, cfg.get("be_trig", None))

    # Parity verification against locked S1 V2.1 baseline
    tr_base, nav_base = _run_cfg({})
    m_is = cm.window_metrics(tr_base, nav_base, dates, cm.TUNE_START, cm.TUNE_END)
    m_oos = cm.window_metrics(tr_base, nav_base, dates, cm.BLIND_START, cm.CUTOFF_DATE)
    assert m_is["n_trades"] == 9 and abs(m_is["ret_30bps_pct"] - 294.72) < 0.05, f"S1 IS baseline mismatch: {m_is}"
    assert m_oos["n_trades"] == 3 and abs(m_oos["ret_30bps_pct"] - 27.69) < 0.05, f"S1 OOS baseline mismatch: {m_oos}"

    rows = [cm.make_matrix_row("S1_政策", "L0_BASE", "V2.1锁定基准", "BASELINE", "0", True, tr_base, nav_base, dates)]

    # 9 Levers specification for S1
    specs = [
        # L1: PM crowding
        ("L1_PM_CROWD", "公募持股拥挤度", "NEG_HEAVY", "-", False, {"pm_mode": "NEG_HEAVY"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "NEG_MILD", "-", False, {"pm_mode": "NEG_MILD"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "DYN_INST_NEG", "-", False, {"pm_mode": "DYN_INST_NEG"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "ZERO", "0", False, {"pm_mode": "ZERO"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "POS_MILD", "+", False, {"pm_mode": "POS_MILD"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "POS_MED", "+", False, {"pm_mode": "POS_MED"}),
        # L2: R11 short-term surge & high close
        ("L2_R11_BREAKOUT", "短期涨速与高收盘", "NEG_ANTI_BREAKOUT", "-", False, {"r11_mode": "NEG_ANTI_BREAKOUT"}),
        ("L2_R11_BREAKOUT", "短期涨速与高收盘", "ZERO", "0", True, {"r11_mode": "ZERO"}),
        ("L2_R11_BREAKOUT", "短期涨速与高收盘", "POS_REWARD_BREAKOUT", "+", False, {"r11_mode": "POS_REWARD_BREAKOUT"}),
        # L3: Xueqiu / Guba / Heat sentiment
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "NEG_UNCAP", "-", True, {"sent_mode": "NEG_UNCAP"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "NEG_CAP16", "-", False, {"sent_mode": "NEG_CAP16"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "NEG_CAP8", "-", False, {"sent_mode": "NEG_CAP8"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "ZERO", "0", False, {"sent_mode": "ZERO"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "POS_HEAT_MOMENTUM", "+", False, {"sent_mode": "POS_HEAT_MOMENTUM"}),
        # L4: KPL first add PIT (20d primary + 60d check)
        ("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "NEG_AVOID", "-", False, {"kpl_mode": "NEG_AVOID", "kpl_win": 20}),
        ("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "ZERO", "0", True, {"kpl_mode": "ZERO", "kpl_win": 20}),
        ("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "POS_CHASE", "+", False, {"kpl_mode": "POS_CHASE", "kpl_win": 20}),
        ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "NEG_AVOID", "-", False, {"kpl_mode": "NEG_AVOID", "kpl_win": 60}),
        ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "ZERO", "0", True, {"kpl_mode": "ZERO", "kpl_win": 60}),
        ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "POS_CHASE", "+", False, {"kpl_mode": "POS_CHASE", "kpl_win": 60}),
        # L5: 3-layer institutional lead
        ("L5_INST_LEAD3", "三层机构先导t1", "NEG_REVERSE", "-", False, {"inst_mode": "NEG_REVERSE"}),
        ("L5_INST_LEAD3", "三层机构先导t1", "ZERO", "0", False, {"inst_mode": "ZERO"}),
        ("L5_INST_LEAD3", "三层机构先导t1", "POS_SOFT", "+", True, {"inst_mode": "POS_SOFT"}),
        ("L5_INST_LEAD3", "三层机构先导t1", "POS_HARD_FLOOR", "+", False, {"inst_mode": "POS_HARD_FLOOR"}),
        # L6: Days listed gate
        ("L6_DAYS_LISTED", "上市天数硬门槛", "DL_120", "120", True, {"min_dl": 120}),
        ("L6_DAYS_LISTED", "上市天数硬门槛", "DL_60", "60", False, {"min_dl": 60}),
        ("L6_DAYS_LISTED", "上市天数硬门槛", "DL_20", "20", False, {"min_dl": 20}),
        # L7: Sector gate (NO_SECTOR_LOCK vs SW2_FAST)
        ("L7_SECTOR_GATE", "板块准入门槛", "SW2_FAST", "+", False, {"sector_mode": "SW2_FAST"}),
        ("L7_SECTOR_GATE", "板块准入门槛", "NO_SECTOR_LOCK", "0", True, {"sector_mode": "NO_SECTOR_LOCK"}),
        # L9: Breakeven guard
        ("L9_BREAKEVEN", "大涨后成本保本防线", "OFF", "0", True, {"be_trig": None}),
        ("L9_BREAKEVEN", "大涨后成本保本防线", "BE_15", "+", False, {"be_trig": 0.15}),
        ("L9_BREAKEVEN", "大涨后成本保本防线", "BE_17", "+", False, {"be_trig": 0.17}),
    ]

    for lid, lnm, pol, pdir, is_b, cfg in specs:
        if cfg in ({"r11_mode": "ZERO"}, {"sent_mode": "NEG_UNCAP"}, {"kpl_mode": "ZERO", "kpl_win": 20},
                   {"kpl_mode": "ZERO", "kpl_win": 60}, {"inst_mode": "POS_SOFT"}, {"min_dl": 120},
                   {"sector_mode": "NO_SECTOR_LOCK"}, {"be_trig": None}):
            tr_r, nav_r = tr_base, nav_base
        else:
            tr_r, nav_r = _run_cfg(cfg)
        rows.append(cm.make_matrix_row("S1_政策", lid, lnm, pol, pdir, is_b, tr_r, nav_r, dates))

    # L8: N/A cleanly for S1 counter-cyclical policy bottom
    for pol in ("ENTRY_ONLY", "FORCE_EXIT"):
        rows.append(cm.make_matrix_row("S1_政策", "L8_BEAR_GATE", "熊市开关退场模式", pol, "NA", False, pd.DataFrame(), np.zeros(env.T), dates, is_na=True))

    for m in (pos180_mm, r60_mm, a520_mm):
        ncb._close_mm(m)
    env.close()

    out_obj = {"strategy": "S1_政策", "rows": rows, "peak_rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}
    assert out_obj["peak_rss_mb"] < 1800.0, f"S1 RSS exceeded 1.8 GB: {out_obj['peak_rss_mb']}"
    out_json_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[S1 Worker] Done {len(rows)} rows in {out_obj['elapsed_sec']}s RSS={out_obj['peak_rss_mb']} MB")


if __name__ == "__main__":
    run_s1_worker(Path(sys.argv[1]))
