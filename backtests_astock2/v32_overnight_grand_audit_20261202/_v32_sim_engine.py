#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Extended causal single-slot simulator & context loader for V3.2 Grand Overnight Audit.
Reuses _core_sim.py (full 5Y + delisted + *ST sellable_day fix, zero accounting).
Supports arbiters, 1-8d intra-strategy swaps, cross-strategy yield, per-strategy s5a_strict,
yearly breakdown + cash-day benchmark protection, and dynamic exit hooks.
"""
from __future__ import annotations

import gc
import resource
import sys
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
REF_DIR = SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"
RESC_DIR = SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"
TURN_DIR = SIM / "backtests_astock2/v3_single_slot_turnover_20261201"
NOSTOP_DIR = SIM / "backtests_astock2/v3_nostop_peak_window_20261201"
P6_DIR = SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"

for _p in (str(REF_DIR), str(RESC_DIR), str(TURN_DIR), str(NOSTOP_DIR), str(P6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _core_sim as cs  # noqa: E402
import _metrics as mt  # noqa: E402
import _p6_common as p6  # noqa: E402
import run_nostop_peak_study as ns  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402

V32_SPEC: dict[str, tuple[str, int, int]] = {
    "S1": ("S1", 133, 40),
    "S2": ("S2", 91, 10),
    "S3": ("S3", 118, 10),
    "S4": ("S4_BEAR_V2", 118, 20),
}


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_v32_context(nf_dir: Path, bundle_dir: Path, cutoff_str: str | None = None) -> dict:
    """Load base context via _core_sim, extend v3_tags to S4_BEAR_V2, and attach ChiNext index."""
    ctx = cs.load_context(nf_dir, bundle_dir, cutoff_str=cutoff_str)
    env = ctx["env"]
    dates, T = env.dates, env.T

    # Attach ChiNext close for cash-day protection metrics
    w1b = pd.read_parquet(r0.W1B_PARQ, columns=["date", "dmp_chinext_close"])
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b.sort_values("d").drop_duplicates("d").set_index("d").reindex([str(d) for d in dates])
    env.chinext_c = w1b["dmp_chinext_close"].to_numpy(dtype=np.float64)
    del w1b

    # Compute s5a_strict tags for S4_BEAR_V2 candidates (missing in original _core_sim)
    s4_need: dict[int, set[int]] = {}
    for ts_i, lst in ctx["sigs"]["S4_BEAR_V2"].items():
        for c in lst:
            if (ts_i, c["m"]) not in ctx["v3_tags"]:
                s4_need.setdefault(ts_i, set()).add(c["m"])
    if s4_need:
        dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
        i0 = int(np.searchsorted(dates_all, str(dates[0]), side="left"))
        sl = slice(i0, i0 + T)
        tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
        codes_all = np.load(nf_dir / "codes.npy").astype(str)
        bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
        non_bj_all = ~(
            (bt_all == 2) | (bt_all == 3) | np.char.endswith(tickers_all, ".BJ")
            | np.char.startswith(codes_all, "8") | np.char.startswith(codes_all, "4")
            | np.char.startswith(codes_all, "920")
        )
        t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
        _mm = lambda nm: np.load(nf_dir / f"{nm}.npy", mmap_mode="r")
        zt_mm, ht_mm, amt_mm, ah_mm, r20_mm = (
            _mm("zt_flag"), _mm("has_trade"), _mm("amount_yuan"), _mm("adj_high"), _mm("r20")
        )
        ht = _mm("has_trade")[sl]; trad = _mm("tradable_T")[sl]; is_st = _mm("is_st")[sl]
        gov = _mm("gov_block")[sl]; dl = _mm("days_listed")[sl]; cr = _mm("close_raw")[sl]
        a20 = _mm("amt20_yi")[sl]; amt_y = _mm("amount_yuan")[sl]; r1 = _mm("r1")[sl]
        ac = _mm("adj_close")[sl]; ao = _mm("adj_open")[sl]; m20 = _mm("ma20")[sl]
        m60 = _mm("ma60")[sl]; m20s = _mm("ma20_slope5")[sl]; dd60 = _mm("dd60")[sl]
        s2d20 = _mm("f_sw2_desoe_20d")[sl]

        for t, ms_set in s4_need.items():
            if t < 75 or t >= T - 1:
                continue
            g_t = i0 + t
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                a3_raw = np.where(
                    np.asarray(ht_mm[g_t - 3:g_t], bool) & (np.asarray(amt_mm[g_t - 3:g_t], np.float32) > 0),
                    np.asarray(amt_mm[g_t - 3:g_t], np.float32), np.nan
                )
                amt_3d_lag1 = np.where(np.sum(np.isfinite(a3_raw), axis=0) >= 2, np.nanmean(a3_raw, axis=0), np.nan)
            for m_idx in ms_set:
                j = t2j_all[str(env.tickers[m_idx])]
                zt5 = float(np.sum(zt_mm[g_t - 4:g_t + 1, j])) if g_t >= 4 else 0.0
                el = bool(ht[t, j] and trad[t, j] and (not is_st[t, j]) and (not gov[t, j])
                          and non_bj_all[j] and dl[t, j] >= 120 and cr[t, j] >= 1.2
                          and a20[t, j] >= 2.5 and zt5 <= 2)
                if not el:
                    ctx["v3_tags"][(t, m_idx)] = {"s5a_strict": False}
                    continue
                prev_ah = float(ah_mm[g_t - 1, j])
                reig_j = float(amt_y[t, j]) / max(float(amt_3d_lag1[j]), 1.0) if np.isfinite(amt_3d_lag1[j]) else 0.0
                m20_up = bool(np.isfinite(m20[t, j]) and np.isfinite(m60[t, j]) and m20[t, j] > m60[t, j] and m20s[t, j] > 0)
                with np.errstate(all="ignore"):
                    r20_s = np.asarray(r20_mm[g_t - 75:g_t - 7, j], dtype=np.float32)
                    mr_j = float(np.nanmax(r20_s)) if np.sum(np.isfinite(r20_s)) >= 10 else 0.0
                is_s5a = bool(
                    np.isfinite(dd60[t, j]) and (-0.16 <= dd60[t, j] <= -0.03)
                    and m20_up and (ac[t, j] >= m20[t, j])
                    and np.isfinite(prev_ah) and (ac[t, j] > prev_ah) and (ac[t, j] > ao[t, j])
                    and (r1[t, j] >= 0.03) and (reig_j >= 1.40) and (s2d20[t, j] >= 0.65) and (mr_j >= 0.20)
                )
                ctx["v3_tags"][(t, m_idx)] = {"s5a_strict": is_s5a}

        del ht, trad, is_st, gov, dl, cr, a20, amt_y, r1, ac, ao, m20, m60, m20s, dd60, s2d20
        del zt_mm, ht_mm, amt_mm, ah_mm, r20_mm
        gc.collect()

    return ctx


def _eval_with_desc(env, res: dict, base_res: dict | None = None) -> dict:
    if str(env.dates[-1]) <= "2024-12-31":
        return {}
    ev = r0.eval_rescue_metrics(env, res, base_res=base_res)
    T = env.T
    dates = env.dates
    c1k_ret_arr = np.zeros(T, dtype=np.float64)
    c1k_ret_arr[1:] = env.c1000c[1:] / env.c1000c[:-1] - 1.0
    for wname, lo, hi in mt.WINDOWS:
        mask = (dates >= lo) & (dates <= hi)
        c1 = c1k_ret_arr[mask].copy()
        if lo == r0.IS_START and len(c1) > 0:
            c1[0] = 0.0
        c1k_pct = (float(np.cumprod(1.0 + c1)[-1]) - 1.0) * 100.0 if len(c1) else 0.0
        ev[wname]["csi1000_ret_pct"] = round(c1k_pct, 2)
        ev[wname]["excess_csi1000_pct"] = round(ev[wname]["ret_pct"] - c1k_pct, 2)
    return ev


def sim_v32(
    ctx: dict,
    strat_spec: dict[str, tuple[str, int, int]] | None = None,
    mode: str = "PURE_TIME_NO_SL",
    arbiter_mode: str = "IDLE_FILLER",
    rt_bps: int = 30,
    yield_rule: str = "R2",
    s2_yield_rule: str | None = None,
    s2_yield_thr: float = 0.0,
    s2_yield_min_days: int = 1,
    swap_fams: tuple[str, ...] = (),
    swap_min_gap: float | None = -3.0,
    swap_max_days: int = 8,
    s5a_target_fams: tuple[str, ...] = ("S1", "S2", "S3"),
    s5a_mode: str | None = "skip",
    s5a_pen: int = 15,
    mkt_rule_fn: Callable | None = None,
    mkt_target_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    cand_filter_fn: Callable | None = None,
    cand_target_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    dyn_exit_fn: Callable | None = None,
    sigs_override: dict | None = None,
    base_res: dict | None = None,
    max_entry_t: int | None = None,
) -> tuple[dict, dict]:
    """
    Full causal single-slot V3.2 simulator supporting all Module 1-4 variations.
    arbiter_mode:
      'IDLE_FILLER': V3 (S1/S2/S3) max(score-thr) tie S1>S3>S2; S4 fills only if V3 empty
      'A3b_EQUAL': All families (S1..S4) compete equally by max(score-thr) tie S1>S3>S2>S4
      'P_S1_S3_S2_S4': strict priority S1 > S3 > S2 > S4
      'P_S3_S1_S2_S4': strict priority S3 > S1 > S2 > S4
      'P_S1_S2_S3_S4': strict priority S1 > S2 > S3 > S4
    """
    if strat_spec is None:
        strat_spec = V32_SPEC
    env = ctx["env"]
    dates, T = env.dates, env.T
    sigs = sigs_override if sigs_override is not None else ctx["sigs"]
    v3_tags = ctx["v3_tags"]
    c_buy = 0.00125 if rt_bps == 30 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if rt_bps == 30 else (rt_bps / 20000.0 + 0.00025)

    cash, pos, last_exit, last_s1_sig = 1.0, None, -99, -999
    held_vec = np.zeros(T, dtype=np.float64)
    pret = np.zeros(T, dtype=np.float64)
    ret_owner = np.zeros(T, dtype=np.int8)
    trades: list[dict] = []

    if arbiter_mode == "P_S3_S1_S2_S4":
        eff_pri = ("S3", "S1", "S2", "S4")
    elif arbiter_mode == "P_S1_S2_S3_S4":
        eff_pri = ("S1", "S2", "S3", "S4")
    else:
        eff_pri = ("S1", "S3", "S2", "S4")
    pri_rk = {st: -i for i, st in enumerate(eff_pri)}

    def _get_filtered_cands(t: int, ts: int, fam: str, eff_thr: int) -> list[dict]:
        sig_key = strat_spec[fam][0]
        raw_cands = sigs[sig_key].get(ts, [])
        if not raw_cands:
            return []
        use_s5a = (s5a_mode is not None) and (fam in s5a_target_fams)
        if (not use_s5a) and (cand_filter_fn is None or fam not in cand_target_fams):
            return [c for c in raw_cands if int(c["score"]) >= eff_thr]

        adj = []
        for c in raw_cands:
            cf_res = cand_filter_fn(ts, t, fam, c) if (cand_filter_fn is not None and fam in cand_target_fams) else True
            if cf_res == "skip" or cf_res is False:
                continue
            eff_sc = int(c["score"])
            if use_s5a:
                hit = v3_tags.get((ts, c["m"]), {}).get("s5a_strict", False)
                if s5a_mode == "skip" and hit:
                    continue
                if s5a_mode == "pen" and hit:
                    eff_sc -= int(s5a_pen)
            if isinstance(cf_res, tuple) and cf_res[0] == "bonus":
                eff_sc += int(cf_res[1])
            if eff_sc >= eff_thr:
                c2 = dict(c)
                c2["score"] = eff_sc
                adj.append(c2)
        if use_s5a and s5a_mode == "pen":
            adj.sort(key=lambda x: (x["score"], -x["rank"]), reverse=True)
        elif cand_filter_fn is not None and fam in cand_target_fams:
            adj.sort(key=lambda x: (x["score"], -x["rank"]), reverse=True)
        return adj

    def try_pick(t: int, fam: str, ignore_s1_cd: bool = False):
        if fam not in strat_spec:
            return None
        _, thr_v, _ = strat_spec[fam]
        ts = t - 1
        if ts < 0:
            return None
        if fam == "S1" and (not ignore_s1_cd) and (ts - last_s1_sig < 8):
            return None
        eff_thr = int(thr_v)
        if mkt_rule_fn is not None and fam in mkt_target_fams:
            act = mkt_rule_fn(ts, t, fam)
            if act == "pause":
                return None
            if isinstance(act, tuple) and act[0] == "boost":
                eff_thr += int(act[1])
        cands = _get_filtered_cands(t, ts, fam, eff_thr)
        if not cands:
            return None
        if fam == "S2":
            buy_cands = [
                c for c in cands
                if bool(env.ht[t, c["m"]] and env.buy_d[t, c["m"]] and np.isfinite(env.ao[t, c["m"]]) and env.ao[t, c["m"]] > 0)
            ]
            for rk_i, c in enumerate(buy_cands[:3], 1):
                if c["buyable_next"]:
                    return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts, eff_thr
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts, eff_thr
        return None

    def pick_winner(picks: dict) -> str:
        if arbiter_mode == "IDLE_FILLER":
            v3_keys = [k for k in picks if k in ("S1", "S2", "S3")]
            pool = v3_keys if v3_keys else list(picks.keys())
            return max(pool, key=lambda st: (picks[st][0]["score"] - picks[st][5], pri_rk.get(st, -9)))
        if arbiter_mode == "A3b_EQUAL":
            pool = list(picks.keys())
            return max(pool, key=lambda st: (picks[st][0]["score"] - picks[st][5], pri_rk.get(st, -9)))
        return next(st for st in eff_pri if st in picks)

    def rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str, inc_ex: bool = False) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_low, mae_cls = ns._compute_mae(env, p["ent_t"], ex_t, p["m"], p["px_in"], include_ex=inc_ex)
        trades.append({
            "orig_strat": p["orig_strat"], "sig_key": p["sig_key"],
            "ticker": str(env.tickers[p["m"]]), "code": str(env.codes[p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t),
            "hold_days": int(ex_t - p["ent_t"]),
            "score": int(p["sc"]), "thr": int(p["thr"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px), "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_low, "mae_cls_pct": mae_cls, "exit_reason": rsn,
        })

    def open_pos(win_st: str, pk: tuple, cb_amt: float, t_ent: int, swaps_done: int = 0) -> dict:
        nonlocal last_s1_sig
        c, px_e, gap_v, rk_i, ts, eff_thr = pk
        m = int(c["m"])
        sig_key, _, H = strat_spec[win_st]
        sh = (cb_amt / (1.0 + c_buy)) / px_e
        if win_st == "S1":
            last_s1_sig = ts
        j_last = int(env.last_idx[m]) if env.last_idx[m] >= 0 else (T - 1)
        t_peak = -1
        w_hi = min(t_ent + H - 1, j_last, T - 1)
        if mode == "PEAK_IN_WINDOW" and (t_ent + 1) <= w_hi:
            best_ah = -1.0
            for k in range(t_ent + 1, w_hi + 1):
                if env.ht[k, m] and env.sell_d[k, m]:
                    ah_k = float(env.ah[k, m])
                    if np.isfinite(ah_k) and ah_k > 0.0 and ah_k > best_ah:
                        best_ah = ah_k
                        t_peak = k
        return {
            "orig_strat": win_st, "sig_key": sig_key, "m": m, "sig_t": ts, "ent_t": t_ent,
            "px_in": px_e, "cb": cb_amt, "sh": sh, "last_ac": px_e, "peak_h": 0.0,
            "pending": False, "reason": "", "sc": int(c["score"]), "thr": int(eff_thr),
            "gap": gap_v, "rank": rk_i, "name": c["name"], "sw2": c["sw2"], "H": int(H),
            "t_peak": t_peak, "w_hi": w_hi, "swaps_done": swaps_done,
        }

    ent_lim = (T - 1) if max_entry_t is None else min(T - 1, int(max_entry_t))

    for t in range(1, T):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        day_owner = r0.STRAT_IDS[pos["orig_strat"]] if pos is not None else 0
        preempt_pick = None
        next_swaps_done = 0

        # 1) Cross-strategy R2 yield (S4 -> V3)
        if pos is not None and pos["orig_strat"] == "S4" and t > pos["ent_t"] and not pos["pending"] and yield_rule == "R2":
            v3_picks = {}
            for fam in ("S1", "S2", "S3"):
                pk = try_pick(t, fam)
                if pk is not None:
                    v3_picks[fam] = pk
            if v3_picks and t < ent_lim:
                wst = pick_winner(v3_picks)
                pos["pending"] = True
                pos["reason"] = f"YIELD_R2_TO_{wst}"
                preempt_pick = (wst, v3_picks[wst])

        # 2) Optional S2 weak yield (S2 -> S1/S3)
        if (pos is not None and pos["orig_strat"] == "S2" and t > pos["ent_t"]
                and not pos["pending"] and s2_yield_rule is not None and preempt_pick is None):
            held_d = t - pos["ent_t"]
            cur_r = pos["last_ac"] / pos["px_in"] - 1.0
            if held_d >= s2_yield_min_days and cur_r < s2_yield_thr:
                tgt_fams = ("S1",) if s2_yield_rule == "S1" else (("S3",) if s2_yield_rule == "S3" else ("S1", "S3"))
                t_picks = {}
                for fam in tgt_fams:
                    pk = try_pick(t, fam)
                    if pk is not None:
                        t_picks[fam] = pk
                if t_picks and t < ent_lim:
                    wst = pick_winner(t_picks)
                    pos["pending"] = True
                    pos["reason"] = f"S2_WEAK_YIELD_{wst}"
                    preempt_pick = (wst, t_picks[wst])

        # 3) Optional 1-8d same-strategy higher-score swap (max 1 per wave)
        if (pos is not None and pos["orig_strat"] in swap_fams and pos["swaps_done"] == 0
                and not pos["pending"] and preempt_pick is None and t < ent_lim):
            hd_open = t - pos["ent_t"]
            if 1 <= hd_open <= swap_max_days:
                fam = pos["orig_strat"]
                pk_s = try_pick(t, fam, ignore_s1_cd=(fam == "S1"))
                if pk_s is not None:
                    c_new, _, gap_new, _, _, _ = pk_s
                    if int(c_new["m"]) != pos["m"] and int(c_new["score"]) > pos["sc"]:
                        if swap_min_gap is None or gap_new >= swap_min_gap:
                            pos["pending"] = True
                            pos["reason"] = f"SWAP_{fam}_1_8D"
                            preempt_pick = (fam, pk_s)
                            next_swaps_done = 1

        # 4) Execute pending exit at t open
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if bool(env.ht[t, m]) and bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                ex_px = float(env.ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, pos["reason"], inc_ex=False)
                cash = proc
                pos = None
                last_exit = t
                if preempt_pick is not None:
                    wst, pk = preempt_pick
                    pos = open_pos(wst, pk, cash, t, swaps_done=next_swaps_done)
                    cash = 0.0
                    day_owner = r0.STRAT_IDS[wst]
            elif preempt_pick is not None:
                # Could not sell old stock at open (limit-down / suspended), cancel pending preemption
                if pos["reason"].startswith(("YIELD_", "S2_WEAK_", "SWAP_")):
                    pos["pending"] = False
                    pos["reason"] = ""

        # 5) Open new trade if flat
        if t < ent_lim and pos is None and (t - last_exit >= 1):
            picks = {}
            for fam in strat_spec:
                pk = try_pick(t, fam)
                if pk is not None:
                    picks[fam] = pk
            if picks:
                wst = pick_winner(picks)
                pos = open_pos(wst, picks[wst], cash, t, swaps_done=0)
                cash = 0.0
                day_owner = r0.STRAT_IDS[wst]

        # 6) Mark-to-market & exit checks at close t
        if pos is not None:
            m = pos["m"]
            held_vec[t] = 1.0
            ret_owner[t] = day_owner
            if mode == "PEAK_IN_WINDOW" and t == pos["t_peak"]:
                ex_px = float(env.ah[t, m])
                pos["peak_h"] = max(pos["peak_h"], ex_px / pos["px_in"] - 1.0)
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, f"PEAK_IN_{pos['H']}D", inc_ex=False)
                cash = proc
                pos = None
                last_exit = t
                end_eq = cash
            else:
                ht_t = bool(env.ht[t, m])
                cur_ac = float(env.ac_ff[t, m]) if (ht_t and np.isfinite(env.ac_ff[t, m]) and env.ac_ff[t, m] > 0) else pos["last_ac"]
                cur_ah = float(env.ah[t, m]) if (ht_t and np.isfinite(env.ah[t, m]) and env.ah[t, m] > 0) else cur_ac
                pos["last_ac"] = cur_ac
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
                if not pos["pending"]:
                    if dyn_exit_fn is not None:
                        d_rsn = dyn_exit_fn(t, pos)
                        if d_rsn:
                            pos["pending"] = True
                            pos["reason"] = str(d_rsn)
                    if not pos["pending"]:
                        if mode == "PURE_TIME_NO_SL" and (t - pos["ent_t"] + 1) >= pos["H"]:
                            pos["pending"] = True
                            pos["reason"] = f"TIME_EXIT_{pos['H']}D"
                        elif mode == "PEAK_IN_WINDOW" and pos["t_peak"] == -1 and t >= pos["w_hi"]:
                            pos["pending"] = True
                            pos["reason"] = f"PEAK_FALLBACK_{pos['H']}D"
        else:
            ret_owner[t] = day_owner
            end_eq = cash

        pret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        rec_trade(pos, T - 1, ex_px, proc, "HOLDING_OPEN_EOD", inc_ex=True)

    res = {
        "trades": pd.DataFrame(trades),
        "daily_ret": pret,
        "held_frac": held_vec,
        "ret_owner": ret_owner,
        "util_pct": round(float(held_vec[1:].sum()) / max(T - 1, 1) * 100.0, 1),
    }
    ev = _eval_with_desc(env, res, base_res=base_res)
    return res, ev


def flatten_metrics_row(group: str, name: str, mode_lbl: str, ev: dict, extra: dict | None = None) -> dict:
    row = {"group": group, "config": name, "mode": mode_lbl}
    if extra:
        row.update(extra)
    for w in ("IS", "OOS", "5Y"):
        d = ev[w]
        for fld in (
            "n_trades", "win_rate_pct", "mean_ret_pct", "med_ret_pct",
            "mult", "ex_top3_mult", "mdd_pct",
            "port_bps_per_active_day", "trade_bps_per_day", "avg_hold_days",
            "avg_mae_low_pct", "worst_mae_low_pct",
            "excess_csi300_pct", "excess_csi1000_pct",
            "cash_days", "cash_days_reduced", "v3_trades_delta",
            "n_S1", "n_S2", "n_S3", "n_S4",
        ):
            row[f"{w}_{fld}"] = d.get(fld)
    return row
