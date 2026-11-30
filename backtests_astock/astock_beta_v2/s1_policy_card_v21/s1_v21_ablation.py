#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""2021-2024 ONLY exit tree ablation across core and broad >=115 pools."""
from __future__ import annotations

import numpy as np
import pandas as pd

import run_s1_scorecard_v2 as v2
from s1_v21_exits import EXIT_NAMES, make_exit_fn, run_single_trade


def simulate_with_cache(
    env, day_cands: dict[int, list[dict]], pit_names: dict, t_start: int, t_end: int,
    rt_bps: int, thr: int, exit_name: str, scale: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    dates = env.dates_ev
    cost_buy, cost_sell = v2.cost_pair(rt_bps)
    exit_fn = make_exit_fn(exit_name, scale=scale)
    nav_ret = np.zeros(env.T, dtype=np.float64)
    trades = []
    t_cur = t_start
    last_sig = -999

    while t_cur < t_end:
        if t_cur not in day_cands or (t_cur - last_sig < 8):
            t_cur += 1
            continue
        passing = [c for c in day_cands[t_cur] if c["score"] >= thr]
        if not passing:
            t_cur += 1
            continue
        ent_t = t_cur + 1
        picked = None
        picked_rank = 0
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
            picked = (cand, ao_e, gap)
            picked_rank = rk_i
            break
        if picked is None:
            t_cur += 1
            continue

        cand, ent_px, open_gap = picked
        best_j = cand["j"]
        ex_t, ex_px, net_r, reason, pk_gc, pk_gh, daily_rets = run_single_trade(
            env, t_cur, cand, ent_px, t_end, cost_buy, cost_sell, exit_fn
        )
        for ti, dr in daily_rets:
            nav_ret[ti] = dr
        sig_ds = str(dates[t_cur])
        c6 = str(env.codes[best_j])
        bd = cand["breakdown"]
        c3_tr = (env.macro["csi300_open"][ex_t] / max(env.macro["csi300_open"][ent_t], 1e-6)) - 1.0
        trades.append({
            "j": best_j, "code": c6, "ticker": str(env.tickers[best_j]),
            "name": v2.lookup_pit_name(c6, sig_ds, pit_names, str(env.names[best_j])),
            "sw1": env.sw1_names[int(env.mm["sw_l1"][t_cur, best_j])],
            "sw2": env.sw2_names[int(env.mm["sw_l2"][t_cur, best_j])],
            "signal_date": sig_ds, "entry_date": str(dates[ent_t]), "exit_date": str(dates[ex_t]),
            "year": int(sig_ds[:4]), "hold_days": int(ex_t - ent_t), "pick_rank": int(picked_rank),
            "open_gap_pct": round(float(open_gap) * 100.0, 2), "score": int(cand["score"]),
            "champ_pts": int(cand["champ_pts"]), "ret": float(net_r), "ret_pct": round(float(net_r) * 100.0, 2),
            "peak_close_pct": round(float(pk_gc) * 100.0, 2), "peak_high_pct": round(float(pk_gh) * 100.0, 2),
            "csi300_ret_pct": round(float(c3_tr) * 100.0, 2), "reason": reason,
            "entry_adj_px": float(ent_px), "exit_adj_px": float(ex_px), **bd,
        })
        last_sig = t_cur
        t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (t_cur + 1)

    return pd.DataFrame(trades), nav_ret


def eval_event_pool(env, events: list[tuple[int, dict, float]], t_end: int, exit_name: str, scale: float = 1.0) -> dict:
    cost_buy, cost_sell = v2.cost_pair(30)
    exit_fn = make_exit_fn(exit_name, scale=scale)
    rets = []
    for t_cur, cand, ent_px in events:
        _, _, net_r, _, _, _, _ = run_single_trade(env, t_cur, cand, ent_px, t_end, cost_buy, cost_sell, exit_fn)
        rets.append(net_r * 100.0)
    arr = np.asarray(rets, dtype=np.float64)
    wins = arr[arr > 0.0]
    losses = arr[arr <= 0.0]
    plr = round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else 999.0
    return {
        "n_events": int(len(arr)),
        "wr_pct": round(float(np.mean(arr > 0.0) * 100.0), 2),
        "plr": plr,
        "mean_ret_pct": round(float(np.mean(arr)), 2),
        "median_ret_pct": round(float(np.median(arr)), 2),
    }


def run_2021_2024_ablation(env, pos180_mm: np.ndarray, pit_names: dict) -> tuple[pd.DataFrame, dict]:
    """Strictly evaluate exit trees on 2021-2024 tuning period only (zero 2025-2026 access)."""
    dates = env.dates_ev
    c3 = env.macro["csi300_cc_ret"]
    sched = env.macro["sched_valve"]
    t_start = int(np.searchsorted(dates, v2.TUNE_START, side="left"))
    t_end = int(np.searchsorted(dates, v2.TUNE_END, side="right")) - 1

    day_cands: dict[int, list[dict]] = {}
    for tc in range(t_start, t_end):
        if sched[tc] == 0 or env.macro["w1_exempt"][tc] <= 0:
            continue
        cands, _ = v2.score_day_candidates_v2(env, pos180_mm, tc, allow_bj=False)
        p115 = [c for c in cands if c["score"] >= 115]
        if p115:
            day_cands[tc] = p115

    broad_top3, broad_125 = [], []
    last_j3, last_j125 = {}, {}
    for tc in sorted(day_cands):
        p3 = 0
        for c in day_cands[tc]:
            j = c["j"]
            if not bool(env.mm["buyable_open"][tc, j]):
                continue
            ao_e = float(env.mm["adj_open"][tc + 1, j])
            ac_t = float(env.mm["adj_c_ff"][tc, j])
            if not (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ac_t) and ac_t > 0):
                continue
            gap = ao_e / ac_t - 1.0
            if gap > 0.08 or (c["r20"] > 0.0 and gap > 0.05):
                continue
            if p3 < 3 and tc - last_j3.get(j, -999) >= 20:
                broad_top3.append((tc, c, ao_e))
                last_j3[j] = tc
                p3 += 1
            if c["score"] >= 125 and tc - last_j125.get(j, -999) >= 20:
                broad_125.append((tc, c, ao_e))
                last_j125[j] = tc

    specs = [(nm, 1.0) for nm in EXIT_NAMES] + [("X0_TIGHT_0.8X", 0.8), ("X0_LOOSE_1.2X", 1.2)]
    rows = []
    for label, scale in specs:
        base_nm = "X0_V2_BASE" if label.startswith("X0_") else label
        tr_c, nav_c = simulate_with_cache(env, day_cands, pit_names, t_start, t_end, 30, 133, base_nm, scale)
        st_c = v2.window_stats(tr_c, nav_c, c3, dates, v2.TUNE_START, v2.TUNE_END, 30)
        tr_s, nav_s = simulate_with_cache(env, day_cands, pit_names, t_start, t_end, 30, 115, base_nm, scale)
        st_s = v2.window_stats(tr_s, nav_s, c3, dates, v2.TUNE_START, v2.TUNE_END, 30)
        ev_78 = eval_event_pool(env, broad_top3, t_end, base_nm, scale)
        ev_252 = eval_event_pool(env, broad_125, t_end, base_nm, scale)
        rows.append({
            "exit_tree": label,
            "core133_n": st_c["n_trades"], "core133_wr_pct": st_c["win_rate_pct"],
            "core133_plr": st_c["profit_loss_ratio"], "core133_ret_pct": st_c["ret_pct"],
            "core133_mdd_pct": st_c["mdd_pct"], "core133_td_pct": st_c["true_dragon_hit_rate_pct"],
            "broad115_seq_n": st_s["n_trades"], "broad115_seq_wr_pct": st_s["win_rate_pct"],
            "broad115_seq_plr": st_s["profit_loss_ratio"], "broad115_seq_ret_pct": st_s["ret_pct"],
            "broad115_seq_mdd_pct": st_s["mdd_pct"],
            "broad115_ev_n": ev_78["n_events"], "broad115_ev_wr_pct": ev_78["wr_pct"],
            "broad115_ev_plr": ev_78["plr"], "broad115_ev_mean_pct": ev_78["mean_ret_pct"],
            "broad115_ev_med_pct": ev_78["median_ret_pct"],
            "broad125_ev_n": ev_252["n_events"], "broad125_ev_wr_pct": ev_252["wr_pct"],
            "broad125_ev_plr": ev_252["plr"], "broad125_ev_mean_pct": ev_252["mean_ret_pct"],
            "broad125_ev_med_pct": ev_252["median_ret_pct"],
        })
    df_abl = pd.DataFrame(rows)
    return df_abl, {"locked_exit_tree": "X0_V2_BASE", "ablation_rows": rows}
