#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1 Worker: Optimal Holding Period (Part 1A Horizon Curve & Part 1B Single-Slot MAX_HOLD Sweep)
for S1 (政策), S2 (轮动), and S3 (主升浪). Runs each strategy in an isolated process (RSS < 1.7 GB).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common_v3p1 as cm  # noqa: E402

SIM = cm.SIM
V2_ROOT = cm.V2_ROOT
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"


def _add_paths(*dirs: Path) -> None:
    for d in dirs:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)


def run_part1a(out_json: Path) -> None:
    """Compute fixed-window buy-point efficiency curves H in [10,15,20,25,30,40,50,60,80] for S1/S2/S3."""
    t0 = time.time()
    dates_all = np.load(cm.CACHE_NF_FULL / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, cm.TUNE_START, side="left"))
    i1 = int(np.searchsorted(dates_all, cm.CUTOFF_DATE, side="right"))
    dates = dates_all[i0:i1]

    strat_dirs = [
        ("S1_政策", V2_ROOT / "s1_policy_card_v21"),
        ("S2_轮动", V2_ROOT / "s2_rotation_card_v21"),
        ("S3_主升浪", V2_ROOT / "s3_maintrend_card_v21"),
    ]
    rows = []
    for s_lbl, s_dir in strat_dirs:
        tr = pd.read_csv(s_dir / "trades_2021_2026.csv")
        tr = cm.attach_mfe_from_cache(tr)
        for win_tag, d_lo, d_hi in (
            ("is_21_24", cm.TUNE_START, cm.TUNE_END),
            ("oos_25_26", cm.BLIND_START, cm.CUTOFF_DATE),
            ("five_y_22_26", cm.DISPLAY_5Y_START, cm.CUTOFF_DATE),
        ):
            sub = tr[(tr["signal_date"] >= d_lo) & (tr["signal_date"] <= d_hi)]
            prev_h, prev_mfe, prev_cl = None, None, None
            for h in cm.HORIZONS_1A:
                m_col, c_col = f"mfe_h_{h}", f"cl_ret_h_{h}"
                m_arr = sub[m_col].to_numpy(dtype=np.float64)
                c_arr = sub[c_col].to_numpy(dtype=np.float64)
                mean_mfe = float(np.mean(m_arr))
                mean_cl = float(np.mean(c_arr))
                marg_mfe = mean_mfe / h if prev_h is None else (mean_mfe - prev_mfe) / (h - prev_h)
                marg_cl = mean_cl / h if prev_h is None else (mean_cl - prev_cl) / (h - prev_h)
                rows.append({
                    "part": "1A_CURVE",
                    "strategy": s_lbl,
                    "window": win_tag,
                    "horizon_h": int(h),
                    "variant_id": f"{s_lbl}_H{h}",
                    "n_trades": int(len(sub)),
                    "n_full_window": int((sub["avail_days"] >= h).sum()),
                    "mfeH_ge20_pct": round(float(np.mean(m_arr >= 20.0) * 100.0), 2),
                    "mfeH_ge30_pct": round(float(np.mean(m_arr >= 30.0) * 100.0), 2),
                    "mfeH_ge40_pct": round(float(np.mean(m_arr >= 40.0) * 100.0), 2),
                    "med_mfe_pct": round(float(np.median(m_arr)), 2),
                    "mean_mfe_pct": round(mean_mfe, 2),
                    "daily_mfe_vel_pct": round(mean_mfe / h, 3),
                    "med_close_ret_pct": round(float(np.median(c_arr)), 2),
                    "mean_close_ret_pct": round(mean_cl, 2),
                    "daily_close_vel_pct": round(mean_cl / h, 3),
                    "marginal_mfe_per_day_pct": round(marg_mfe, 3),
                    "marginal_close_per_day_pct": round(marg_cl, 3),
                })
                prev_h, prev_mfe, prev_cl = h, mean_mfe, mean_cl

    out_json.write_text(json.dumps({"rows": rows, "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")


def _sim_s1_maxhold(env, day_cands: dict, t_start: int, t_end: int, max_hold: int, s1v2, s1x) -> pd.DataFrame:
    dates = env.dates_ev
    cost_buy, cost_sell = s1v2.cost_pair(30)
    exit_fn = s1x.make_exit_fn("X0_V2_BASE", scale=1.0)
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
        for cand in passing[:3]:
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
        ex_t, ex_px, net_r, reason, _, pk_gh, _ = s1x.run_single_trade(
            env, t_cur, cand, ent_px, t_end, cost_buy, cost_sell, exit_fn, max_hold=max_hold
        )
        trades.append({
            "ticker": str(env.tickers[cand["j"]]),
            "signal_date": str(dates[t_cur]),
            "entry_date": str(dates[ent_t]),
            "exit_date": str(dates[ex_t]),
            "hold_days": int(ex_t - ent_t),
            "entry_adj_px": float(ent_px),
            "exit_adj_px": float(ex_px),
            "ret_pct": round(float(net_r) * 100.0, 2),
            "peak_held_pct": round(float(pk_gh) * 100.0, 2),
            "exit_reason": reason,
        })
        last_sig = t_cur
        t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (t_cur + 1)
    return pd.DataFrame(trades)


def run_part1b_s1(out_json: Path) -> None:
    t0 = time.time()
    _add_paths(
        V2_ROOT / "s1_policy_card_v21", V2_ROOT / "s1_policy_card",
        SIM / "backtests_astock/astock_beta_v1/s1_policy_card", COMMON_DIR,
        SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin",
    )
    import nofin_cache_builder as ncb  # noqa: E402
    import s1_card_data as scd  # noqa: E402
    import run_s1_scorecard_v2 as s1v2  # noqa: E402
    import run_s1_scorecard_v21 as s1v21  # noqa: E402
    import s1_v21_exits as s1x  # noqa: E402

    pos_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
    env = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos_mm = np.load(pos_p, mmap_mode="r")
    dc, t_start, t_end = s1v21._collect_day_cands(env, pos_mm, cm.TUNE_START, cm.CUTOFF_DATE, s1v2.ENTRY_THRESHOLD)
    dates_ev = env.dates_ev.copy()
    ncb._close_mm(pos_mm)
    rows = []
    for mh in cm.MAX_HOLDS_1B:
        tr = _sim_s1_maxhold(env, dc, t_start, t_end, mh, s1v2, s1x)
        tr = cm.attach_mfe_from_cache(tr)
        if mh == 20:
            st_is = cm.north_star_metrics(tr, dates_ev, cm.TUNE_START, cm.TUNE_END)
            assert st_is["n_trades"] == 9 and st_is["mfe60_ge40_pct"] == 44.44, f"S1 1B parity fail: {st_is}"
        rows.append(cm.make_comparison_row({
            "part": "1B_SIM",
            "strategy": "S1_政策",
            "max_hold_cfg": f"MAX_HOLD_{mh}",
            "is_v21_baseline": bool(mh == 20),
        }, tr, dates_ev))
    env.close()
    out_json.write_text(json.dumps({"rows": rows, "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")


def _sim_s2_custom(env: dict, sc: np.ndarray, sA: np.ndarray, sB: np.ndarray, funnel: np.ndarray, max_h: int, dyn_30d_split: bool = False) -> pd.DataFrame:
    _add_paths(V2_ROOT / "s2_rotation_card", V2_ROOT / "s2_rotation_card_v21")
    import s2_v2_engine as s2e  # noqa: E402
    import s2_v21_engine as e21  # noqa: E402

    dates, T = env["dates"], env["T"]
    i_lo = max(0, int(np.searchsorted(dates, cm.TUNE_START, side="left")))
    i_hi = T - 1
    env_allow = env[e21.BEAR_GATE_NAME] & env["rebound_ok"]
    ao, ac, ah, pac, ht = env["ao"], env["ac"], env["ah"], env["pac"], env["ht"]
    ma20, ma20_sl5 = env["ma20"], env["ma20_sl5"]
    buy_d, sell_d, gov = env["buy_d"], env["sell_d"], env["gov"]
    r1, r20 = env["r1"], env["r20"]
    tie = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)
    c_buy, c_sell = s2e.cost_pair(30)

    cash, pos, last_exit = 1.0, None, -99
    trades = []

    def _rec(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        trades.append({
            "ticker": str(env["tickers"][p["j"]]),
            "signal_date": str(dates[p["sig_t"]]),
            "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]),
            "hold_days": int(ex_t - p["ent_t"]),
            "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px),
            "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "exit_reason": rsn,
        })

    for t in range(max(1, i_lo + 1), i_hi + 1):
        if pos is not None and pos["pending"]:
            j = pos["j"]
            if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                ex_px = float(ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit = t

        if pos is None and (t - last_exit >= 1):
            ts = t - 1
            if bool(env_allow[ts]):
                c_idx = np.flatnonzero(funnel[ts] & buy_d[t] & np.isfinite(ao[t]) & (ao[t] > 0))
                if len(c_idx) > 0:
                    sv, tv = sc[ts, c_idx], tie[ts, c_idx]
                    ord_i = np.lexsort((-tv, -sv))
                    for rk_i, ii in enumerate(ord_i[:min(len(ord_i), e21.DEFER_TOP_N)], start=1):
                        if int(sv[ii]) < e21.ENTRY_THRESHOLD:
                            break
                        jc = int(c_idx[ii])
                        if ht[t, jc] and pac[t, jc] > 0:
                            gap = float(ao[t, jc] / pac[t, jc] - 1.0)
                            r20v = float(r20[ts, jc]) if np.isfinite(r20[ts, jc]) else 0.0
                            if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
                                continue
                            px = float(ao[t, jc]); cb = cash; sh = (cb / (1.0 + c_buy)) / px; cash = 0.0
                            ent_b = bool(np.isfinite(ma20[ts, jc]) and ac[ts, jc] < ma20[ts, jc])
                            pos = {
                                "j": jc, "sig_t": ts, "ent_t": t, "px_in": px, "cb": cb, "sh": sh,
                                "last_ac": px, "peak_ret": 0.0, "peak_h": 0.0, "pending": False, "reason": "",
                                "recl": not ent_b, "just_entered": True,
                            }
                            break

        if pos is not None:
            j = pos["j"]
            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, j]) if (ht[t, j] and np.isfinite(ah[t, j]) and ah[t, j] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            cur_ret = cur_ac / pos["px_in"] - 1.0
            pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            if pos["just_entered"]:
                pos["peak_h"] = max(pos["peak_h"], cur_ret)
            pos["just_entered"] = False
            if np.isfinite(ma20[t, j]) and cur_ac >= float(ma20[t, j]):
                pos["recl"] = True
            if not pos["pending"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif pos["peak_ret"] >= e21.BREAKEVEN_PEAK_RET and cur_ret <= e21.BREAKEVEN_BUF_RET:
                    trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
                elif pos["peak_ret"] >= e21.CLIMAX_PEAK_RET:
                    rl_v, xq_v = float(env["ret_lag"][t, j]), float(env["xq_5v60"][t, j])
                    r20_v, ar_v, up1_v, r1_v = float(r20[t, j]), float(env["amtr20"][t, j]), float(env["upsh1"][t, j]), float(r1[t, j])
                    if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                        trig, rsn = True, "EXIT_CLIMAX_CROWD"
                if not trig:
                    m20_v, m20s_v = float(ma20[t, j]), float(ma20_sl5[t, j])
                    if held >= e21.MIN_HOLD_DAYS and pos["recl"] and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                        trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                    elif (not pos["recl"]) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                        trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                    elif dyn_30d_split and held == 30 and pos["peak_h"] < 0.40:
                        trig, rsn = True, "EXIT_DYN30_SPLIT_LT40"
                    elif held >= max_h:
                        trig, rsn = True, f"EXIT_MAX_{max_h}D"
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn

    if pos is not None:
        ex_px = pos["last_ac"]
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, i_hi, ex_px, proc, "HOLDING_OPEN_EOD")
    return pd.DataFrame(trades)


def run_part1b_s2(out_json: Path) -> None:
    t0 = time.time()
    _add_paths(V2_ROOT / "s2_rotation_card_v21", V2_ROOT / "s2_rotation_card", COMMON_DIR)
    import s2_v2_engine as s2e  # noqa: E402
    import s2_v21_cache as c21  # noqa: E402
    import s2_v21_engine as e21  # noqa: E402

    env = c21.load_s2_v21_env(cm.CACHE_NF_FULL, V2_ROOT / "s2_rotation_card/_cache_v2_extra", cutoff_date=cm.CUTOFF_DATE)
    sc, sA, sB = e21.compute_scorecard_v21(env)
    fnl, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    dates = env["dates"].copy()

    rows = []
    for mh, dyn, cfg_name in [(h, False, f"MAX_HOLD_{h}") for h in cm.MAX_HOLDS_1B] + [(60, True, "DYN_30D_SPLIT_TO_60")]:
        tr = _sim_s2_custom(env, sc, sA, sB, fnl, max_h=mh, dyn_30d_split=dyn)
        tr = cm.attach_mfe_from_cache(tr)
        if mh == 60 and not dyn:
            st_is = cm.north_star_metrics(tr, dates, cm.TUNE_START, cm.TUNE_END)
            assert st_is["n_trades"] == 22 and st_is["mfe60_ge40_pct"] == 45.45, f"S2 1B parity fail: {st_is}"
        rows.append(cm.make_comparison_row({
            "part": "1B_SIM",
            "strategy": "S2_轮动",
            "max_hold_cfg": cfg_name,
            "is_v21_baseline": bool(mh == 60 and not dyn),
        }, tr, dates))

    del sc, sA, sB, fnl
    c21.close_s2_v21_env(env)
    gc.collect()
    out_json.write_text(json.dumps({"rows": rows, "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")


def run_part1b_s3(out_json: Path) -> None:
    t0 = time.time()
    _add_paths(V2_ROOT / "s3_maintrend_card_v21", V2_ROOT / "s3_maintrend_card", COMMON_DIR)
    import s3_v21_data as d21  # noqa: E402
    import s3_v21_engine as e3  # noqa: E402

    env = d21.S3V21Env(cm.CACHE_NF_FULL, cm.S3_EXTRA_FULL, cm.CUTOFF_DATE)
    dates = env.dates.copy()
    # Precompute daily passing candidates once (scoring independent of exit max_hold)
    day_cands: dict[int, list[dict]] = {}
    for t in range(env.T):
        if not bool(env.g1b[t]):
            continue
        cands, _ = e3.score_day_candidates_v21(env, t, require_sector=True)
        pass_cands = [c for c in cands if c["score"] >= e3.ENTRY_THRESHOLD]
        if pass_cands:
            day_cands[t] = pass_cands

    c_buy, c_sell = e3.cost_pair(30)
    t_start = int(np.searchsorted(dates, cm.TUNE_START, side="left"))
    t_end = env.T - 1
    bear_on = env.g1b

    rows = []
    for mh in cm.MAX_HOLDS_1B:
        trades = []
        pos_cur = None
        cooldown_until = -1
        for t in range(t_start, t_end + 1):
            ds_t = str(dates[t])
            ht_t = env.nf["has_trade"][t]
            ao_t = env.nf["adj_open"][t]
            ac_t = env.nf["adj_close"][t]
            ah_t = env.nf["adj_high"][t]

            if pos_cur is not None and pos_cur["exit_rsn"]:
                j = pos_cur["j"]
                if bool(ht_t[j]) and bool(env.nf["sellable_day"][t, j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0:
                    px_x = float(ao_t[j])
                    net_r = (px_x * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                    trades.append({
                        **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                        "exit_adj_px": float(px_x), "ret_pct": round(float(net_r) * 100.0, 2),
                        "peak_held_pct": round(float(pos_cur["peak_h"]) * 100.0, 2), "exit_reason": pos_cur["exit_rsn"],
                    })
                    pos_cur = None; cooldown_until = t + 1
                elif bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                    cx = float(ac_t[j])
                    hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                    pos_cur["prev_val"] = cx
                    pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                    if t == t_end:
                        net_r = (cx * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                        trades.append({
                            **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                            "exit_adj_px": float(cx), "ret_pct": round(float(net_r) * 100.0, 2),
                            "peak_held_pct": round(float(pos_cur["peak_h"]) * 100.0, 2), "exit_reason": pos_cur["exit_rsn"],
                        })
                        pos_cur = None
                    continue

            if pos_cur is None and t >= cooldown_until and t > t_start and t < t_end and bool(bear_on[t - 1]):
                ts = t - 1
                passing = day_cands.get(ts)
                if passing:
                    buy_t = env.nf["buyable_day"][t]
                    ac_ts = env.nf["adj_close"][ts]
                    r20_ts = env.nf["r20"][ts]
                    for cand in passing[:3]:
                        j = cand["j"]
                        if not (bool(ht_t[j]) and bool(buy_t[j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0):
                            continue
                        px_e = float(ao_t[j])
                        gap = (px_e / float(ac_ts[j]) - 1.0) if (np.isfinite(ac_ts[j]) and ac_ts[j] > 0) else 0.0
                        if gap > 0.08 or (np.isfinite(r20_ts[j]) and float(r20_ts[j]) > 0.0 and gap > 0.05):
                            continue
                        cx = float(ac_t[j]) if (bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0) else px_e
                        hx = float(ah_t[j]) if (bool(ht_t[j]) and np.isfinite(ah_t[j]) and ah_t[j] > 0) else cx
                        pos_cur = {
                            "j": j, "ent_t": t, "px_e": px_e, "prev_val": cx,
                            "peak_g": cx / px_e - 1.0, "peak_h": hx / px_e - 1.0, "exit_rsn": "",
                            "meta": {"ticker": str(env.tickers[j]), "signal_date": str(dates[ts]), "entry_date": ds_t, "entry_adj_px": float(px_e)},
                        }
                        break
                continue

            if pos_cur is not None and not pos_cur["exit_rsn"]:
                j = pos_cur["j"]
                gv_flag = bool(env.nf["gov_block"][t, j])
                if bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                    cx = float(ac_t[j])
                    hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                    pos_cur["prev_val"] = cx
                    pos_cur["peak_g"] = max(pos_cur["peak_g"], cx / pos_cur["px_e"] - 1.0)
                    pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                    hd = t - pos_cur["ent_t"]
                    m_v = float(env.nf["ma20"][t, j])
                    sl_v = float(env.nf["ma20_slope5"][t, j])
                    cur_ret = cx / pos_cur["px_e"] - 1.0
                    if gv_flag:
                        pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
                    elif not bool(bear_on[t]):
                        pos_cur["exit_rsn"] = "BEAR_GATE_OFF"
                    elif hd >= 1 and pos_cur["peak_h"] >= e3.LOCKED_BE_TRIG and cur_ret <= 0.0:
                        pos_cur["exit_rsn"] = "BREAKEVEN_GUARD"
                    elif hd >= e3.LOCKED_MIN_HOLD and np.isfinite(m_v) and np.isfinite(sl_v) and cx < m_v and sl_v < 0.0:
                        pos_cur["exit_rsn"] = "MA20_SLOPE_NEG"
                    elif pos_cur["peak_g"] >= 0.40 and hd >= 5:
                        rl_v = e3._fin(env.nf["retail_lag_pct"][t, j], 0.0)
                        xq_v = e3._fin(env.ex["xq_surge"][t, j], 0.0)
                        x5_v = e3._fin(env.ex["xq_cnt5"][t, j], 0.0)
                        am_v = e3._fin(env.nf["amt_ratio20"][t, j], 0.0)
                        up_v = e3._fin(env.nf["upsh_1d"][t, j], 0.0)
                        r1_v = e3._fin(env.nf["r1"][t, j], 0.0)
                        if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                            pos_cur["exit_rsn"] = "CLIMAX_CIRCUIT"
                    elif hd >= mh:
                        pos_cur["exit_rsn"] = f"MAX_HOLD_{mh}"
                elif gv_flag:
                    pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
                if t == t_end and pos_cur is not None:
                    px_eod = float(pos_cur["prev_val"])
                    net_r = (px_eod * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                    trades.append({
                        **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                        "exit_adj_px": float(px_eod), "ret_pct": round(float(net_r) * 100.0, 2),
                        "peak_held_pct": round(float(pos_cur["peak_h"]) * 100.0, 2), "exit_reason": pos_cur["exit_rsn"] or "EOD_OPEN",
                    })
                    pos_cur = None

        tr = cm.attach_mfe_from_cache(pd.DataFrame(trades))
        if mh == 150:
            st_is = cm.north_star_metrics(tr, dates, cm.TUNE_START, cm.TUNE_END)
            assert st_is["n_trades"] == 19 and st_is["mfe60_ge40_pct"] == 36.84, f"S3 1B parity fail: {st_is}"
        rows.append(cm.make_comparison_row({
            "part": "1B_SIM",
            "strategy": "S3_主升浪",
            "max_hold_cfg": f"MAX_HOLD_{mh}",
            "is_v21_baseline": bool(mh == 150),
        }, tr, dates))

    env.close()
    out_json.write_text(json.dumps({"rows": rows, "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    mode = sys.argv[1]
    out_p = Path(sys.argv[2])
    if mode == "1a":
        run_part1a(out_p)
    elif mode == "s1":
        run_part1b_s1(out_p)
    elif mode == "s2":
        run_part1b_s2(out_p)
    elif mode == "s3":
        run_part1b_s3(out_p)
    else:
        raise ValueError(mode)
