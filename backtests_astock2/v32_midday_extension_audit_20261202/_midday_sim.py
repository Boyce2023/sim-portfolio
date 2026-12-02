#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_midday_sim.py
Exact unified portfolio simulator supporting baseline D1 09:25, D0 13:00, D1 13:00
(unconditional and conditional), and Module 3 midday 13:00 exits/triggers.
Strictly matches _v32_sim_engine.sim_v32 bit-for-bit in baseline mode.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _v32_sim_engine as vs  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402
import run_nostop_peak_study as ns  # noqa: E402


def build_intraday_lookup(
    ctx: dict,
    bars_df: pd.DataFrame,
    nf_dir: Path = r0.NF_FULL,
) -> dict[tuple[int, int], dict]:
    """Build fast (t_win, m_env) -> adjusted intraday metrics dict from cache_30m_bars.parquet."""
    dates = [str(d) for d in ctx["dates"]]
    d2t = {d: t for t, d in enumerate(dates)}
    c2m = {str(c): m for m, c in enumerate(ctx["env"].codes)}

    dates_nf = np.load(nf_dir / "dates.npy").astype("<U10")
    codes_nf = np.load(nf_dir / "codes.npy").astype(str)
    i0 = int(np.searchsorted(dates_nf, dates[0], side="left"))
    i1 = i0 + len(dates)
    qf_mm = np.load(nf_dir / "qfq_factor.npy", mmap_mode="r")[i0:i1]
    cr_mm = np.load(nf_dir / "close_raw.npy", mmap_mode="r")[i0:i1]
    nf_c2j = {c: j for j, c in enumerate(codes_nf)}
    env = ctx["env"]

    out: dict[tuple[int, int], dict] = {}
    for r in bars_df.itertuples(index=False):
        t = d2t.get(str(r.date), -1)
        m = c2m.get(str(r.code), -1)
        jn = nf_c2j.get(str(r.code), -1)
        if t < 0 or m < 0 or jn < 0:
            continue
        qf = float(qf_mm[t, jn])
        if not np.isfinite(qf) or qf <= 0.0:
            continue
        c6 = str(r.code)
        is_20 = c6.startswith(("300", "301", "688", "689"))
        lim = 0.20 if (is_20 and (not c6.startswith("30") or str(r.date) >= "2020-08-24")) else 0.10
        is_st_t = False
        pac_v = float(env.pac[t, m])
        if not np.isfinite(pac_v) or pac_v <= 0.0:
            pac_v = float(env.ac_ff[t - 1, m]) if t >= 1 else np.nan
        prev_raw = pac_v * qf if np.isfinite(pac_v) else np.nan
        zt_px_raw = round(prev_raw * (1.0 + lim), 2) if np.isfinite(prev_raw) else np.nan
        dt_px_raw = round(prev_raw * (1.0 - lim), 2) if np.isfinite(prev_raw) else np.nan

        o_1300 = float(r.o_1300) if pd.notna(r.o_1300) else np.nan
        l_1330 = float(r.l_1330) if pd.notna(r.l_1330) else np.nan
        h_1330 = float(r.h_1330) if pd.notna(r.h_1330) else np.nan
        c_1130 = float(r.c_1130) if pd.notna(r.c_1130) else np.nan
        h_am = float(r.h_am) if pd.notna(r.h_am) else np.nan
        l_am = float(r.l_am) if pd.notna(r.l_am) else np.nan
        o_0930 = float(r.o_0930) if pd.notna(r.o_0930) else np.nan
        c_1500 = float(r.c_1500) if pd.notna(r.c_1500) else np.nan
        amt_am = float(r.amt_am) if pd.notna(r.amt_am) else 0.0
        amt_day = float(r.amt_day) if pd.notna(r.amt_day) else 0.0

        # Sealed limit-up at 13:00 => o_1300 >= zt_px and 13:00-13:30 bar never opened below zt_px
        sealed_zt_1300 = bool(
            np.isfinite(o_1300) and np.isfinite(zt_px_raw) and (o_1300 >= zt_px_raw - 0.015)
            and (not np.isfinite(l_1330) or l_1330 >= zt_px_raw - 0.015)
        )
        # Sealed limit-down at 13:00 => o_1300 <= dt_px and 13:00-13:30 bar never bounced above dt_px
        sealed_dt_1300 = bool(
            np.isfinite(o_1300) and np.isfinite(dt_px_raw) and (o_1300 <= dt_px_raw + 0.015)
            and (not np.isfinite(h_1330) or h_1330 <= dt_px_raw + 0.015)
        )
        buyable_1300 = bool(np.isfinite(o_1300) and o_1300 > 0.0 and not sealed_zt_1300 and not sealed_dt_1300)
        sellable_1300 = bool(np.isfinite(o_1300) and o_1300 > 0.0 and not sealed_dt_1300)

        out[(t, m)] = {
            "qf": qf,
            "raw_close_nf": float(cr_mm[t, jn]),
            "o_0930": o_0930,
            "h_am": h_am,
            "l_am": l_am,
            "c_1130": c_1130,
            "amt_am": amt_am,
            "o_1300": o_1300,
            "c_1500": c_1500,
            "amt_day": amt_day,
            "adj_o_0930": o_0930 / qf if np.isfinite(o_0930) else np.nan,
            "adj_h_am": h_am / qf if np.isfinite(h_am) else np.nan,
            "adj_l_am": l_am / qf if np.isfinite(l_am) else np.nan,
            "adj_c_1130": c_1130 / qf if np.isfinite(c_1130) else np.nan,
            "adj_o_1300": o_1300 / qf if np.isfinite(o_1300) else np.nan,
            "adj_c_1500": c_1500 / qf if np.isfinite(c_1500) else np.nan,
            "buyable_1300": buyable_1300,
            "sellable_1300": sellable_1300,
            "sealed_zt_1300": sealed_zt_1300,
            "sealed_dt_1300": sealed_dt_1300,
            "zt_px_raw": zt_px_raw,
            "dt_px_raw": dt_px_raw,
        }
    return out


def _empty_eval_from_res(env, res: dict, base_res: dict | None = None) -> dict:
    if len(env.dates) == 0 or str(env.dates[-1]) <= "2024-12-31":
        return {}
    return vs._eval_with_desc(env, res, base_res=base_res)


def sim_midday_v32(
    ctx: dict,
    intraday: dict[tuple[int, int], dict] | None = None,
    strat_spec: dict[str, tuple[str, int, int]] | None = None,
    mode: str = "PURE_TIME_NO_SL",
    arbiter_mode: str = "P_S1_S3_S2_S4",
    rt_bps: int = 30,
    yield_rule: str = "R2",
    s5a_target_fams: tuple[str, ...] = ("S1", "S2", "S3"),
    s5a_mode: str | None = "skip",
    sigs_override: dict | None = None,
    v3_tags_override: dict | None = None,
    entry_mode: str = "D1_0925",
    d0_apply_gap_cap: bool = True,
    d1_apply_gap_cap: bool = True,
    noon_exit_mode: str = "BASE",
    midday_exit_fn: Callable[[int, dict, dict | None], str | None] | None = None,
    base_res: dict | None = None,
    max_entry_t: int | None = None,
) -> tuple[dict, dict]:
    """
    Unified V3.2 midday & baseline simulator.
    entry_mode:
      - 'D1_0925': baseline next-day 09:25 open entry
      - 'D0_1300': same-day 13:00 entry from 11:30 signals (T+1 exit from D1 onward)
      - 'D1_1300': delayed next-day 13:00 entry from D0 EOD signals
      - 'D1_COND_GAP2': if 09:25 open gap > +2% wait for 13:00, else buy 09:25
      - 'D1_COND_GAP0': if 09:25 open gap > 0% wait for 13:00, else buy 09:25
      - 'D1_COND_PB3': defer to 13:00, buy only if 11:30 ret vs prev_close < +3% and c_1130 < o_0930
    noon_exit_mode:
      - 'BASE': baseline pending -> next-day 09:25 exit
      - 'EXPIRY_NOON_SAME': on H-th day (t - ent_t + 1 == H), sell at 13:00 on same day t (for Mode B / fallback)
      - 'EXPIRY_NOON_NEXT': on (H+1)-th day (t - ent_t == H), sell at 13:00 instead of 09:25
    """
    env = ctx["env"]
    sigs = sigs_override if sigs_override is not None else ctx["sigs"]
    v3_tags = v3_tags_override if v3_tags_override is not None else ctx["v3_tags"]
    dates = env.dates
    T = env.T
    if strat_spec is None:
        strat_spec = vs.V32_SPEC

    c_buy = 0.00125 if rt_bps == 30 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if rt_bps == 30 else (rt_bps / 20000.0 + 0.00025)

    cash = 1.0
    pos = None
    last_exit = -999
    last_s1_sig = -999
    held_vec = np.zeros(T, dtype=np.float64)
    pret = np.zeros(T, dtype=np.float64)
    ret_owner = np.zeros(T, dtype=np.int8)
    trades: list[dict] = []
    skipped_unbuyable = 0
    skipped_unsellable_noon = 0

    eff_pri = ("S1", "S3", "S2", "S4")
    pri_rk = {st: -i for i, st in enumerate(eff_pri)}

    def _get_cands(ts: int, fam: str, eff_thr: int) -> list[dict]:
        sig_key = strat_spec[fam][0]
        raw_cands = sigs.get(sig_key, {}).get(ts, [])
        if not raw_cands:
            return []
        use_s5a = (s5a_mode is not None) and (fam in s5a_target_fams)
        if not use_s5a:
            return [c for c in raw_cands if int(c["score"]) >= eff_thr]
        adj = []
        for c in raw_cands:
            if v3_tags.get((ts, c["m"]), {}).get("s5a_strict", False):
                if s5a_mode == "skip":
                    continue
            if int(c["score"]) >= eff_thr:
                adj.append(c)
        return adj

    def _resolve_entry_exec(ts: int, t_ent: int, fam: str, c: dict) -> tuple[bool, float, float, str]:
        """Return (ok, adj_px, gap_pct, timing_tag)."""
        nonlocal skipped_unbuyable
        m = int(c["m"])
        if entry_mode == "D1_0925":
            if bool(c.get("buyable_next", False)):
                return True, float(env.ao[t_ent, m]), float(c.get("gap_pct", 0.0)), "0925"
            return False, 0.0, 0.0, "SKIP"

        # Reference prev adj close before t_ent
        pac_v = float(env.pac[t_ent, m])
        ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[t_ent - 1, m])
        r20v = float(c.get("r20", 0.0)) if ("r20" in c and c["r20"] is not None) else (
            float(env.r20[ts, m]) if np.isfinite(env.r20[ts, m]) else 0.0
        )
        bar = intraday.get((t_ent, m)) if intraday is not None else None

        if entry_mode == "D0_1300":
            # Signal generated at t_ent 11:30 (ts == t_ent)
            if bar is None or not bar["buyable_1300"]:
                skipped_unbuyable += 1
                return False, 0.0, 0.0, "UNBUYABLE_1300"
            if not bool(env.ht[t_ent, m]) or not np.isfinite(ref_px) or ref_px <= 0:
                return False, 0.0, 0.0, "NO_HT"
            px_e = float(bar["adj_o_1300"])
            gap = px_e / ref_px - 1.0
            if d0_apply_gap_cap and (gap > 0.08 or (r20v > 0.0 and gap > 0.05)):
                return False, 0.0, 0.0, "GAP_CAP"
            return True, px_e, round(gap * 100.0, 2), "D0_1300"

        # D1 13:00 / D1 conditional rules (ts == t_ent - 1)
        if not bool(env.ht[t_ent, m] and env.buy_d[t_ent, m] and np.isfinite(env.ao[t_ent, m]) and env.ao[t_ent, m] > 0):
            return False, 0.0, 0.0, "UNBUYABLE_D1"
        if not np.isfinite(ref_px) or ref_px <= 0:
            return False, 0.0, 0.0, "BAD_REF"
        ao_px = float(env.ao[t_ent, m])
        ao_gap = ao_px / ref_px - 1.0

        use_1300 = True
        if entry_mode == "D1_COND_GAP2":
            if ao_gap <= 0.02:
                use_1300 = False
        elif entry_mode == "D1_COND_GAP0":
            if ao_gap <= 0.0:
                use_1300 = False
        elif entry_mode == "D1_COND_PB3":
            use_1300 = True

        if not use_1300:
            if d1_apply_gap_cap and (ao_gap > 0.08 or (r20v > 0.0 and ao_gap > 0.05)):
                return False, 0.0, 0.0, "GAP_CAP_0925"
            return True, ao_px, round(ao_gap * 100.0, 2), "D1_0925"

        if bar is None or not bar["buyable_1300"]:
            skipped_unbuyable += 1
            return False, 0.0, 0.0, "UNBUYABLE_1300"
        if entry_mode == "D1_COND_PB3":
            if not (np.isfinite(bar["adj_c_1130"]) and np.isfinite(bar["adj_o_0930"])):
                return False, 0.0, 0.0, "NO_AM"
            r_1130 = bar["adj_c_1130"] / ref_px - 1.0
            if not (r_1130 < 0.03 and bar["adj_c_1130"] < bar["adj_o_0930"]):
                return False, 0.0, 0.0, "COND_PB3_FAIL"
        px_e = float(bar["adj_o_1300"])
        gap_13 = px_e / ref_px - 1.0
        if d1_apply_gap_cap and (gap_13 > 0.08 or (r20v > 0.0 and gap_13 > 0.05)):
            return False, 0.0, 0.0, "GAP_CAP_1300"
        return True, px_e, round(gap_13 * 100.0, 2), "D1_1300"

    def try_pick(t: int, fam: str, ignore_s1_cd: bool = False):
        if fam not in strat_spec:
            return None
        _, thr_v, _ = strat_spec[fam]
        ts = t if entry_mode == "D0_1300" else (t - 1)
        if ts < 0:
            return None
        if fam == "S1" and (not ignore_s1_cd) and (ts - last_s1_sig < 8):
            return None
        eff_thr = int(thr_v)
        cands = _get_cands(ts, fam, eff_thr)
        if not cands:
            return None
        if fam == "S2":
            # In baseline D1_0925, S2 restricts buy_cands[:3] among ht & buy_d & ao>0
            if entry_mode == "D1_0925":
                pool_c = [
                    c for c in cands
                    if bool(env.ht[t, c["m"]] and env.buy_d[t, c["m"]] and np.isfinite(env.ao[t, c["m"]]) and env.ao[t, c["m"]] > 0)
                ]
            else:
                pool_c = [c for c in cands if bool(env.ht[t, c["m"]])]
            for rk_i, c in enumerate(pool_c[:3], 1):
                ok, px_e, gap_v, tag = _resolve_entry_exec(ts, t, fam, c)
                if ok:
                    return c, px_e, gap_v, rk_i, ts, eff_thr, tag
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            ok, px_e, gap_v, tag = _resolve_entry_exec(ts, t, fam, c)
            if ok:
                return c, px_e, gap_v, rk_i, ts, eff_thr, tag
        return None

    def pick_winner(picks: dict) -> str:
        if arbiter_mode == "IDLE_FILLER":
            v3_keys = [k for k in picks if k in ("S1", "S2", "S3")]
            pool = v3_keys if v3_keys else list(picks.keys())
            return max(pool, key=lambda st: (picks[st][0]["score"] - picks[st][5], pri_rk.get(st, -9)))
        return next(st for st in eff_pri if st in picks)

    def rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str, inc_ex: bool = False) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_low, mae_cls = ns._compute_mae(env, p["ent_t"], ex_t, p["m"], p["px_in"], include_ex=inc_ex)
        trades.append({
            "orig_strat": p["orig_strat"], "sig_key": p["sig_key"], "ticker": str(env.tickers[p["m"]]),
            "code": str(env.codes[p["m"]]), "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "exit_date": str(dates[ex_t]),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t), "hold_days": int(ex_t - p["ent_t"]),
            "score": int(p["sc"]), "thr": int(p["thr"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px), "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_low, "mae_cls_pct": mae_cls, "exit_reason": rsn,
            "entry_timing": p["entry_tag"],
        })

    def open_pos(win_st: str, pk: tuple, cb_amt: float, t_ent: int) -> dict:
        nonlocal last_s1_sig
        c, px_e, gap_v, rk_i, ts, eff_thr, etag = pk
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
            "t_peak": t_peak, "w_hi": w_hi, "entry_tag": etag,
        }

    ent_lim = (T - 1) if max_entry_t is None else min(T - 1, int(max_entry_t))

    for t in range(1, T):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        day_owner = r0.STRAT_IDS[pos["orig_strat"]] if pos is not None else 0
        preempt_pick = None

        # 1) Cross-strategy R2 yield (S4 -> V3)
        if pos is not None and pos["orig_strat"] == "S4" and t > pos["ent_t"] and not pos["pending"] and yield_rule == "R2":
            v3_picks = {}
            for fam in ("S1", "S2", "S3"):
                pk = try_pick(t, fam)
                if pk is not None:
                    v3_picks[fam] = pk
            if v3_picks and t < ent_lim:
                wst = pick_winner(v3_picks)
                if entry_mode == "D0_1300":
                    bar_s4 = intraday.get((t, pos["m"])) if intraday is not None else None
                    if bar_s4 is not None and bar_s4["sellable_1300"] and np.isfinite(bar_s4["adj_o_1300"]):
                        ex_px = float(bar_s4["adj_o_1300"])
                        proc = pos["sh"] * ex_px * (1.0 - c_sell)
                        rec_trade(pos, t, ex_px, proc, f"YIELD_R2_TO_{wst}_1300", inc_ex=False)
                        cash = proc
                        pos = open_pos(wst, v3_picks[wst], cash, t)
                        cash = 0.0
                        day_owner = r0.STRAT_IDS[wst]
                else:
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_R2_TO_{wst}"
                    preempt_pick = (wst, v3_picks[wst])

        # 2) Execute pending exit at t open (BASE or EXPIRY_NOON_NEXT)
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if noon_exit_mode == "EXPIRY_NOON_NEXT" and pos["reason"].startswith(("TIME_EXIT_", "PEAK_FALLBACK_")):
                bar_ex = intraday.get((t, m)) if intraday is not None else None
                if bar_ex is not None and bar_ex["sellable_1300"] and np.isfinite(bar_ex["adj_o_1300"]):
                    ex_px = float(bar_ex["adj_o_1300"])
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    rec_trade(pos, t, ex_px, proc, pos["reason"] + "_1300", inc_ex=False)
                    cash = proc
                    pos = None
                    last_exit = t
                else:
                    skipped_unsellable_noon += 1
            elif bool(env.ht[t, m]) and bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                ex_px = float(env.ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, pos["reason"], inc_ex=False)
                cash = proc
                pos = None
                last_exit = t
                if preempt_pick is not None:
                    wst, pk = preempt_pick
                    pos = open_pos(wst, pk, cash, t)
                    cash = 0.0
                    day_owner = r0.STRAT_IDS[wst]
            elif preempt_pick is not None:
                if pos["reason"].startswith("YIELD_"):
                    pos["pending"] = False
                    pos["reason"] = ""

        # 3) Open new trade if flat
        if t < ent_lim and pos is None and (t - last_exit >= 1):
            picks = {}
            for fam in strat_spec:
                pk = try_pick(t, fam)
                if pk is not None:
                    picks[fam] = pk
            if picks:
                wst = pick_winner(picks)
                pos = open_pos(wst, picks[wst], cash, t)
                cash = 0.0
                day_owner = r0.STRAT_IDS[wst]

        # 4) Intraday holding exits at 13:00 (respecting T+1: t > ent_t)
        sold_intraday_1300 = False
        if pos is not None and t > pos["ent_t"] and not pos["pending"]:
            m = pos["m"]
            bar_h = intraday.get((t, m)) if intraday is not None else None
            trig_rsn = None
            if noon_exit_mode == "EXPIRY_NOON_SAME":
                if mode == "PURE_TIME_NO_SL" and (t - pos["ent_t"] + 1) >= pos["H"]:
                    trig_rsn = f"TIME_EXIT_{pos['H']}D_SAME1300"
                elif mode == "PEAK_IN_WINDOW" and pos["t_peak"] == -1 and t >= pos["w_hi"]:
                    trig_rsn = f"PEAK_FALLBACK_{pos['H']}D_SAME1300"
            if trig_rsn is None and midday_exit_fn is not None:
                trig_rsn = midday_exit_fn(t, pos, bar_h)

            if trig_rsn is not None and not (mode == "PEAK_IN_WINDOW" and t == pos["t_peak"]):
                if bar_h is not None and bar_h["sellable_1300"] and np.isfinite(bar_h["adj_o_1300"]):
                    ex_px = float(bar_h["adj_o_1300"])
                    held_vec[t] = 1.0
                    ret_owner[t] = day_owner
                    pos["peak_h"] = max(pos["peak_h"], (float(bar_h["adj_h_am"]) if np.isfinite(bar_h["adj_h_am"]) else ex_px) / pos["px_in"] - 1.0)
                    proc = pos["sh"] * ex_px * (1.0 - c_sell)
                    rec_trade(pos, t, ex_px, proc, trig_rsn, inc_ex=False)
                    cash = proc
                    pos = None
                    last_exit = t
                    end_eq = cash
                    sold_intraday_1300 = True
                else:
                    skipped_unsellable_noon += 1

        # 5) Close & Mode A peak checks (if still holding)
        if not sold_intraday_1300:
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
        "skipped_unbuyable_1300": int(skipped_unbuyable),
        "skipped_unsellable_1300": int(skipped_unsellable_noon),
    }
    ev = _empty_eval_from_res(env, res, base_res=base_res)
    return res, ev
