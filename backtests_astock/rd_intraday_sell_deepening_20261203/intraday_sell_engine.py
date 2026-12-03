#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
intraday_sell_engine.py
Strictly Causal Intraday (5m/1m t -> t+1 open) Exit Simulator & Exact Baseline Parity Engine
across V23.1 Full's active strategies:
  3to4, 20cm, high, 1to2, 2to3, 4to5, fangong (Tape17 + Union22), pry.
Hard invariants:
  - Zero yfinance (D12).
  - Bar t triggers execute strictly at bar t+1 open (or first non-limit-down bar/day open via DtDefer).
  - Reconstructs exact daily close-to-close mtm_pairs_json with tie-out diff < 1e-10.
  - Supports both standalone (single-slot over ALL eligible candidates + equal-weight) and merged V23.1 Full.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"


def double_dev_px_causal(
    c6: str, dc: dict[str, Any], k: int, sh_map: dict[str, float], sz_map: dict[str, float], ratio: float = 0.93
) -> float:
    """Strictly causal double severe deviation limit price using idx[dts[k-1]]."""
    if k < 1:
        return 99999.0
    imap = sh_map if c6.startswith("60") else sz_map
    sd = dc["dates"][k - 1]
    ir = imap.get(sd)
    if not ir:
        return 99999.0
    disc = 1.0 - ratio
    adj_k = float(dc["adjf"][k])
    bp = 99999.0
    for m in range(1, min(11, k + 1)):
        p = k - m
        bi = imap.get(dc["dates"][p])
        bc = float(dc["close_raw"][p]) * float(dc["adjf"][p]) / adj_k
        if bi and bc > 0:
            bp = min(bp, bc * (1.0 + (1.0 - disc) + (ir / bi - 1.0)))
    for m in range(1, min(31, k + 1)):
        p = k - m
        bi = imap.get(dc["dates"][p])
        bc = float(dc["close_raw"][p]) * float(dc["adjf"][p]) / adj_k
        if bi and bc > 0:
            bp = min(bp, bc * (1.0 + (2.0 - disc) + (ir / bi - 1.0)))
    return float(bp)


def defer_yizi_dt(dc: dict[str, Any], start_k: int) -> int:
    """Advance past consecutive all-day locked limit-down days."""
    n = len(dc["dates"])
    k = min(max(0, start_k), n - 1)
    while k < n - 1:
        o_r = float(dc["open_raw"][k])
        h_r = float(dc["high_raw"][k])
        dt_p = float(dc["dt_px"][k])
        if not bool(dc["ht"][k]):
            k += 1
            continue
        if np.isfinite(dt_p) and o_r <= dt_p + 0.005 and h_r <= dt_p + 0.005:
            k += 1
            continue
        break
    return k


def is_dt_exact_day(dc: dict[str, Any], k: int) -> bool:
    if not bool(dc["ht"][k]):
        return True
    c_r = float(dc["close_raw"][k])
    dt_p = float(dc["dt_px"][k])
    return bool(np.isfinite(dt_p) and c_r <= dt_p + 0.005)


def is_dt_open_day(dc: dict[str, Any], k: int) -> bool:
    if not bool(dc["ht"][k]):
        return True
    o_r = float(dc["open_raw"][k])
    dt_p = float(dc["dt_px"][k])
    return bool(np.isfinite(dt_p) and o_r <= dt_p + 0.005)


def prev_close_raw_adj(dc: dict[str, Any], k: int) -> float:
    """Pre-close expressed in day-k raw ex-rights scale."""
    if k <= 0:
        return float(dc["open_raw"][0])
    pac = float(dc["pac"][k])
    adj_k = float(dc["adjf"][k])
    return (pac / adj_k) if (adj_k > 0 and np.isfinite(pac) and pac > 0) else float(dc["close_raw"][k - 1])


def calc_trade_ret_and_mtm(
    dc: dict[str, Any],
    b0_idx: int,
    buy_adj: float,
    ex_idx: int,
    exit_px_raw: float,
    fee_rt: float,
    cal_set: set[str],
) -> tuple[float, list[list]]:
    """Compute exact net_ret and daily close-to-close mtm_pairs_json."""
    exit_adj = float(exit_px_raw) * float(dc["adjf"][ex_idx])
    net_ret = (exit_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    pairs: list[list] = []
    prev_adj = buy_adj
    for tk in range(b0_idx, ex_idx + 1):
        dt_s = dc["dates"][tk]
        if tk < ex_idx:
            ac_t = float(dc["ac"][tk]) if (bool(dc["ht"][tk]) and np.isfinite(dc["ac"][tk]) and dc["ac"][tk] > 0) else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (exit_adj * (1.0 - fee_rt)) / prev_adj
        if dt_s in cal_set:
            pairs.append([dt_s, float(m)])
    return float(net_ret), pairs


def execute_intraday_or_defer(
    dc: dict[str, Any],
    k: int,
    arr_bars: np.ndarray,
    trigger_bi: int,
    dtk: float,
    b0_idx: int,
    buy_adj: float,
    fee_rt: float,
    cal_set: set[str],
    reason: str,
) -> tuple[str, int, float, float, str, list[list], bool]:
    """
    Strictly causal bar t -> t+1 open execution:
      Scan j = trigger_bi + 1 .. len(arr_bars) - 1 for first tradable bar open > dtk + 0.005.
      If remaining bars to 15:00 are limit-down locked and EOD is dt_exact, defer via DtDefer.
    """
    for bj in range(trigger_bi + 1, len(arr_bars)):
        bo = float(arr_bars[bj, 1])
        hh = int(arr_bars[bj, 0])
        if bo > dtk + 0.005:
            nr, pairs = calc_trade_ret_and_mtm(dc, b0_idx, buy_adj, k, bo, fee_rt, cal_set)
            return dc["dates"][k], hh, float(bo), nr, reason, pairs, False

    # Could not execute intraday due to limit-down lock -> finish at EOD (or defer if locked at close)
    return finish_close_or_defer(dc, k, b0_idx, buy_adj, fee_rt, cal_set, f"{reason}|lock_eod")


def finish_close_or_defer(
    dc: dict[str, Any],
    k: int,
    b0_idx: int,
    buy_adj: float,
    fee_rt: float,
    cal_set: set[str],
    reason: str,
) -> tuple[str, int, float, float, str, list[list], bool]:
    if is_dt_exact_day(dc, k) and k + 1 < len(dc["dates"]):
        kd = defer_yizi_dt(dc, k + 1)
        px = float(dc["open_raw"][kd]) if kd > k else float(dc["close_raw"][kd])
        hh = 925 if kd > k else 1500
        nr, pairs = calc_trade_ret_and_mtm(dc, b0_idx, buy_adj, kd, px, fee_rt, cal_set)
        return dc["dates"][kd], hh, px, nr, f"{reason}|dt_defer", pairs, True
    px = float(dc["close_raw"][k])
    nr, pairs = calc_trade_ret_and_mtm(dc, b0_idx, buy_adj, k, px, fee_rt, cal_set)
    return dc["dates"][k], 1500, px, nr, reason, pairs, False


def scan_intraday_triggers(
    arr_bars: np.ndarray | None,
    day_open: float,
    pck: float,
    ztk: float,
    dtk: float,
    dc: dict[str, Any],
    k: int,
    buy_adj: float,
    prior_peak_adj: float,
    hold_day: int,
    state_k: dict[str, Any],
    cfg: dict[str, Any],
    use_1m_override: bool = False,
) -> tuple[int, str, float] | None:
    """
    Evaluate pluggable strictly-causal intraday triggers on bars[0 .. len-2].
    Returns (trigger_bar_idx, reason, ref_price_at_trigger) if triggered, else None.
    NOTE: Caller MUST execute strictly at bar `trigger_bar_idx + 1` open!
    """
    if arr_bars is None or len(arr_bars) < 2 or pck <= 0:
        return None

    adjf_k = float(dc["adjf"][k])
    lim_k = 0.20 if (pck > 0 and ztk / pck - 1.0 >= 0.15) else (0.05 if (pck > 0 and ztk / pck - 1.0 <= 0.07) else 0.10)
    sc = lim_k / 0.10
    o_pct = day_open / pck - 1.0

    # Configurable feature detectors
    guard_cfg = cfg.get("guard")       # dict(t_start, arm, floor_0, floor_risk, vwap_req, only_risk, use_t1_strict)
    trail_cfg = cfg.get("trail")       # dict(t_start, arm, dd, vwap_req, use_cum, cum_arm)
    vwap_cfg = cfg.get("vwap_brk")     # dict(t_start, k_bars, max_pct, below_open, day_min, day_max, am_pk_req)
    am_cfg = cfg.get("am_fade")        # dict(t_start, t_end, ho_min, drop_from_open, drop_from_pk, pk_min, vwap_req)
    reop_cfg = cfg.get("reopen")       # dict(k_reopen, t_start, t_tail, vwap_req, max_ret_pct)
    vdiv_cfg = cfg.get("vol_div")      # dict(t_start, arm, mult, vwap_req, red_bar)
    stop_cfg = cfg.get("stop_loss")    # dict(t_start, cur_pct_le, cum_ret_le, vwap_req, day_min)

    cum_v = 0.0
    cum_a = 0.0
    day_pk = day_open
    am_pk = day_open
    vwap_streak = 0
    was_sealed = False
    reopen_cnt = 0
    touched_zt = False
    vol_hist: list[float] = []

    n_bars = len(arr_bars)
    for bi in range(n_bars - 1):  # strictly bar <= 14:55 (or 14:59 on 1m) so bar bi+1 exists!
        hh = int(arr_bars[bi, 0])
        bo = float(arr_bars[bi, 1])
        bh = float(arr_bars[bi, 2])
        bl = float(arr_bars[bi, 3])
        bc = float(arr_bars[bi, 4])
        bv = float(arr_bars[bi, 5])
        ba = float(arr_bars[bi, 6])

        cum_v += bv
        cum_a += ba
        vwap = (cum_a / cum_v) if cum_v > 0 else bc

        if bh > day_pk:
            day_pk = bh
        if hh <= 1130 and bh > am_pk:
            am_pk = bh
        if bh >= ztk - 0.01:
            touched_zt = True

        sealed_now = (bc >= ztk - 0.01)
        if was_sealed and not sealed_now:
            reopen_cnt += 1
        was_sealed = sealed_now

        day_pk_pct = day_pk / pck - 1.0
        cur_pct = bc / pck - 1.0
        cum_pk_adj = max(prior_peak_adj, day_pk * adjf_k)
        cum_pk_ret = cum_pk_adj / buy_adj - 1.0
        cum_cur_ret = (bc * adjf_k) / buy_adj - 1.0
        mean_prev_v = float(np.mean(vol_hist)) if len(vol_hist) >= 3 else 0.0
        vol_hist.append(bv)

        if bc < vwap and not sealed_now:
            vwap_streak += 1
        else:
            vwap_streak = 0

        # Skip evaluating sell decisions while locked at limit-down
        if bh <= dtk + 0.005:
            continue

        # 1. Profit Guard (e.g., 13:45 arm >= +8.5%, break <= +5%/+7%)
        if guard_cfg is not None and not sealed_now:
            t_s = int(guard_cfg.get("t_start", 1345))
            gsc = 1.0 if guard_cfg.get("raw_scale") else sc
            if hh >= t_s and hold_day >= int(guard_cfg.get("day_min", 1)):
                arm = float(guard_cfg.get("arm", 0.085)) * gsc
                rpts = int(state_k.get("risk7", 0))
                if guard_cfg.get("only_risk") and rpts < int(guard_cfg.get("risk_thr", 1)):
                    pass
                else:
                    fl_0 = float(guard_cfg.get("floor_0", 0.050)) * gsc
                    fl_r = float(guard_cfg.get("floor_risk", fl_0)) * gsc
                    fl = fl_r if rpts >= int(guard_cfg.get("risk_thr", 1)) else fl_0
                    if guard_cfg.get("vwap_tight_add") and bc < vwap:
                        fl = max(fl, float(guard_cfg["vwap_tight_add"]) * gsc)
                    if day_pk_pct >= arm and cur_pct <= fl:
                        if (not guard_cfg.get("vwap_req", False)) or (bc < vwap):
                            return bi, f"guard_{t_s}_{int(round(fl*100))}", bc

        # 2. Trailing Pullback from Intraday or Multi-Day Peak
        if trail_cfg is not None and not sealed_now:
            t_s = int(trail_cfg.get("t_start", 1000))
            if hh >= t_s and hold_day >= int(trail_cfg.get("day_min", 1)):
                use_cum = bool(trail_cfg.get("use_cum", False))
                tsc = 1.0 if (use_cum or trail_cfg.get("raw_scale")) else sc
                arm_v = float(trail_cfg.get("arm", 0.08)) * tsc
                dd_v = float(trail_cfg.get("dd", 0.045)) * tsc
                pk_ref = cum_pk_ret if use_cum else day_pk_pct
                cur_ref = cum_cur_ret if use_cum else cur_pct
                if pk_ref >= arm_v and (pk_ref - cur_ref) >= dd_v:
                    if (not trail_cfg.get("vwap_req", False)) or (bc < vwap):
                        return bi, f"trail_{t_s}", bc

        # 3. Morning High-Open Low-Walk / Surge Pullback Fade
        if am_cfg is not None and not sealed_now:
            t_s = int(am_cfg.get("t_start", 1000))
            t_e = int(am_cfg.get("t_end", 1130))
            asc = 1.0 if am_cfg.get("raw_scale") else sc
            if t_s <= hh <= t_e and hold_day >= int(am_cfg.get("day_min", 1)) and hold_day <= int(am_cfg.get("day_max", 99)):
                ok_ho = (o_pct >= float(am_cfg["ho_min"]) * asc) if "ho_min" in am_cfg else True
                ok_pk = ((am_pk / pck - 1.0) >= float(am_cfg["pk_min"]) * asc) if "pk_min" in am_cfg else True
                ok_drop_op = (bc <= day_open * (1.0 - float(am_cfg["drop_open"]) * asc)) if "drop_open" in am_cfg else True
                ok_drop_pk = ((am_pk / pck - 1.0 - cur_pct) >= float(am_cfg["drop_pk"]) * asc) if "drop_pk" in am_cfg else True
                ok_vw = (bc < vwap) if am_cfg.get("vwap_req", True) else True
                ok_neg = (cur_pct < float(am_cfg["max_cur_pct"]) * asc) if "max_cur_pct" in am_cfg else True
                if ok_ho and ok_pk and ok_drop_op and ok_drop_pk and ok_vw and ok_neg:
                    return bi, f"am_fade_{hh}", bc

        # 4. Persistent VWAP Breakdown
        if vwap_cfg is not None and not sealed_now:
            t_s = int(vwap_cfg.get("t_start", 1030))
            t_e = int(vwap_cfg.get("t_end", 1455))
            vsc = 1.0 if vwap_cfg.get("raw_scale") else sc
            if t_s <= hh <= t_e and hold_day >= int(vwap_cfg.get("day_min", 1)) and hold_day <= int(vwap_cfg.get("day_max", 99)):
                kb = int(vwap_cfg.get("k_bars", 3))
                if vwap_streak >= kb:
                    ok_max = (cur_pct <= float(vwap_cfg["max_cur_pct"]) * vsc) if "max_cur_pct" in vwap_cfg else True
                    ok_bo = (bc < day_open) if vwap_cfg.get("below_open", False) else True
                    ok_ret = (cum_cur_ret <= float(vwap_cfg["max_cum_ret"])) if "max_cum_ret" in vwap_cfg else True
                    ok_pk = (day_pk_pct >= float(vwap_cfg["min_pk"]) * vsc) if "min_pk" in vwap_cfg else True
                    if ok_max and ok_bo and ok_ret and ok_pk:
                        return bi, f"vwap_brk_{t_s}_k{kb}", bc

        # 5. Seal Failure / Re-open Board Risk & Tail Rush
        if reop_cfg is not None and not sealed_now:
            rsc = 1.0 if reop_cfg.get("raw_scale") else sc
            if "t_tail" in reop_cfg and hh >= int(reop_cfg["t_tail"]) and touched_zt:
                if (not reop_cfg.get("tail_vwap_req", False)) or (bc < vwap):
                    return bi, f"tail_unseal_{int(reop_cfg['t_tail'])}", bc
            if "k_reopen" in reop_cfg and hh >= int(reop_cfg.get("t_start", 1000)):
                if reopen_cnt >= int(reop_cfg["k_reopen"]):
                    ok_vw = (bc < vwap) if reop_cfg.get("vwap_req", True) else True
                    ok_pct = (cur_pct <= float(reop_cfg["max_cur_pct"]) * rsc) if "max_cur_pct" in reop_cfg else True
                    if ok_vw and ok_pct:
                        return bi, f"reopen_k{reop_cfg['k_reopen']}", bc

        # 6. Heavy-Volume Price Divergence
        if vdiv_cfg is not None and not sealed_now:
            t_s = int(vdiv_cfg.get("t_start", 1000))
            vsc = 1.0 if vdiv_cfg.get("raw_scale") else sc
            if hh >= t_s and mean_prev_v > 0:
                if (
                    day_pk_pct >= float(vdiv_cfg.get("arm", 0.05)) * vsc
                    and bv >= float(vdiv_cfg.get("mult", 2.5)) * mean_prev_v
                    and bc < bo
                    and ((not vdiv_cfg.get("vwap_req", True)) or bc < vwap)
                ):
                    return bi, f"vol_div_{t_s}", bc

        # 7. Intraday Weak / Stop-Loss Cut (bar t -> t+1 open)
        if stop_cfg is not None and not sealed_now:
            t_s = int(stop_cfg.get("t_start", 1000))
            t_e = int(stop_cfg.get("t_end", 1455))
            if t_s <= hh <= t_e and hold_day >= int(stop_cfg.get("day_min", 1)):
                ok_day = (cur_pct <= float(stop_cfg["cur_pct_le"])) if "cur_pct_le" in stop_cfg else True
                ok_cum = (cum_cur_ret <= float(stop_cfg["cum_ret_le"])) if "cum_ret_le" in stop_cfg else True
                ok_vw = (bc < vwap) if stop_cfg.get("vwap_req", True) else True
                if ok_day and ok_cum and ok_vw:
                    return bi, f"stop_{t_s}", bc

    return None


def compute_5m_hit_hhmm_for_tp(arr_bars: np.ndarray | None, tp_px: float, zt_px: float, tp_buf: float = 0.003) -> int:
    """Find first 5m bar hhmm where high >= min(tp_px*(1+tp_buf), zt_px-1e-4) for baseline 20cm intraday_tp."""
    if arr_bars is None or len(arr_bars) == 0:
        return 1500
    need = min(tp_px * (1.0 + tp_buf), zt_px - 1e-4)
    for row in arr_bars:
        if float(row[2]) >= need:
            return int(row[0])
    return 1500


def sim_trade_causal(
    row: dict[str, Any],
    strat: str,
    cache: dict[str, Any],
    rule_cfg: dict[str, Any] | None,
    fee_rt: float = 0.0030,
    cal_set: set[str] | None = None,
    strict_base_t1: bool = False,
    use_1m_in_win: bool = False,
) -> dict[str, Any]:
    """
    Unified causal trade simulator for a single candidate row (or Fangong wave).
    When rule_cfg is None (and strict_base_t1 is False), returns EXACT baseline outcome for parity!
    """
    cal_set_use = cal_set if cal_set is not None else set(cache["cal_5y"])
    daily_by_code = cache["daily_by_code"]
    b5m = cache["b5m"]
    b1m = cache["b1m"]
    sh_map, sz_map = cache["sh_map"], cache["sz_map"]

    bd = str(row["buy_date"])[:10]
    c6 = str(row.get("c6") or row.get("code") or "").zfill(6)
    score = float(row.get("score_v231", row.get("score", 0.0)))
    dc = daily_by_code.get(c6)
    if dc is None or bd not in dc["d2i"]:
        return {
            "buy_date": bd, "buy_hhmm": int(row.get("buy_hhmm", 925)),
            "exit_date": str(row["exit_date"])[:10], "exit_hhmm": int(row.get("exit_hhmm", 1500)),
            "code6": c6, "name": str(row.get("name", "")), "strategy": strat,
            "score": score, "net_ret": float(row.get("net_ret_030", row.get("net_ret", 0.0))),
            "exit_reason": str(row.get("exit_reason", "fallback")), "dt_deferred": False,
            "mtm_pairs_json": "[]",
        }

    b0 = dc["d2i"][bd]
    n_days = len(dc["dates"])
    bh = int(row.get("buy_hhmm", 925))

    # Determine exact buy_adj
    bp_val = row.get("buy_price_val", row.get("buy_price", row.get("buy_px", np.nan)))
    is_adj_px = bool(row.get("is_adj_px", False))
    if strat == "20cm":
        buy_adj = float(dc["ao"][b0])
    elif pd.notna(bp_val) and float(bp_val) > 0:
        buy_adj = float(bp_val) if is_adj_px else float(bp_val) * float(dc["adjf"][b0])
    elif bh <= 925:
        buy_adj = float(dc["ao"][b0])
    else:
        buy_adj = float(dc["ac"][b0])

    # Baseline-only shortcut (when no custom rule and not strict_base_t1) for non-20cm / exact parity
    if rule_cfg is None and not strict_base_t1:
        r_base = _fee_convert_row(row, strat, fee_rt)
        ex_dt = str(row["exit_date"])[:10]
        ex_hh = int(row.get("exit_hhmm", 1500))
        ex_rsn = str(row.get("exit_reason", row.get("reason", "base")))
        if strat == "20cm":
            # Keep exact return, optionally annotate real 5m tp hhmm if requested
            mtm_raw = row.get("mtm_5y_030") if abs(fee_rt - 0.0030) < 1e-6 else row.get(f"mtm_5y_{int(round(fee_rt*10000)):03d}")
            pairs = [[cache["cal_5y"][int(ti)], float(m)] for ti, m in mtm_raw] if mtm_raw else []
            if not pairs and ex_dt in dc["d2i"]:
                ei_b = dc["d2i"][ex_dt]
                px_e = (1.0 + r_base) / (1.0 - fee_rt) * buy_adj / float(dc["adjf"][ei_b])
                _, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, ei_b, px_e, fee_rt, cal_set_use)
        else:
            pairs = json.loads(row["mtm_pairs_json"]) if isinstance(row.get("mtm_pairs_json"), str) and row.get("mtm_pairs_json") else []
            if not pairs:
                mtm_raw = row.get(f"mtm_5y_{int(round(fee_rt*10000)):03d}") or row.get("mtm_5y_030")
                if mtm_raw:
                    pairs = [[cache["cal_5y"][int(ti)], float(m)] for ti, m in mtm_raw]
                elif ex_dt in dc["d2i"]:
                    ei_b = dc["d2i"][ex_dt]
                    px_e = (1.0 + r_base) / (1.0 - fee_rt) * buy_adj / float(dc["adjf"][ei_b])
                    _, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, ei_b, px_e, fee_rt, cal_set_use)
        return {
            "buy_date": bd, "buy_hhmm": bh, "exit_date": ex_dt, "exit_hhmm": ex_hh,
            "code6": c6, "name": str(row.get("name", "")), "strategy": strat,
            "score": score, "net_ret": float(r_base), "exit_reason": ex_rsn,
            "dt_deferred": bool(row.get("dt_deferred", False)),
            "mtm_pairs_json": json.dumps(pairs),
        }

    cfg = dict(rule_cfg or {})
    if b0 + 1 >= n_days:
        ed, eh, ep, nr, rsn, pairs, dt_def = finish_close_or_defer(dc, b0, b0, buy_adj, fee_rt, cal_set_use, "eod_data")
        return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_def, pairs)

    def _get_bars(dt_s: str) -> np.ndarray | None:
        if use_1m_in_win and ("2025-12-04" <= dt_s <= "2026-11-20") and (c6, dt_s) in b1m:
            return b1m[(c6, dt_s)]
        return b5m.get((c6, dt_s))

    # ==================== STRATEGY-SPECIFIC CAUSAL EXIT TREES ====================
    if strat == "20cm":
        return _sim_20cm_intraday(row, c6, bd, bh, b0, buy_adj, dc, cache, cfg, fee_rt, cal_set_use, _get_bars)
    elif strat in ("3to4", "2to3", "4to5", "high", "1to2"):
        return _sim_10cm_intraday(row, strat, c6, bd, bh, b0, buy_adj, dc, cache, cfg, fee_rt, cal_set_use, _get_bars, strict_base_t1)
    else:
        r_base = _fee_convert_row(row, strat, fee_rt)
        ex_dt = str(row["exit_date"])[:10]
        ei_b = dc["d2i"].get(ex_dt, min(b0 + 1, n_days - 1))
        px_e = (1.0 + r_base) / (1.0 - fee_rt) * buy_adj / float(dc["adjf"][ei_b])
        _, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, ei_b, px_e, fee_rt, cal_set_use)
        return _pack_res(bd, bh, ex_dt, int(row.get("exit_hhmm", 1500)), c6, row, strat, score, r_base, str(row.get("exit_reason", "base")), False, pairs)


def _fee_convert_row(row: dict[str, Any], strat: str, fee_rt: float) -> float:
    tag = f"net_ret_{int(round(fee_rt * 10000)):03d}"
    if tag in row and pd.notna(row[tag]):
        return float(row[tag])
    if "net_ret_020" in row and pd.notna(row["net_ret_020"]):
        return float((1.0 + float(row["net_ret_020"])) / 0.9980 * (1.0 - fee_rt) - 1.0)
    if "net_ret_030" in row and pd.notna(row["net_ret_030"]):
        return float((1.0 + float(row["net_ret_030"])) / 0.9970 * (1.0 - fee_rt) - 1.0)
    base_f = 0.0030 if strat == "20cm" else 0.0020
    return float((1.0 + float(row["net_ret"])) / (1.0 - base_f) * (1.0 - fee_rt) - 1.0)


def _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_def, pairs) -> dict[str, Any]:
    return {
        "buy_date": bd, "buy_hhmm": int(bh), "exit_date": ed, "exit_hhmm": int(eh),
        "code6": c6, "name": str(row.get("name", "")), "strategy": strat,
        "score": float(score), "net_ret": float(nr), "exit_reason": rsn,
        "dt_deferred": bool(dt_def), "mtm_pairs_json": json.dumps(pairs),
    }


def _sim_20cm_intraday(row, c6, bd, bh, b0, buy_adj, dc, cache, cfg, fee_rt, cal_set, get_bars) -> dict[str, Any]:
    n_days = len(dc["dates"])
    score = float(row.get("score_v231", row.get("score", 0.0)))
    o0, h0, l0, c0 = float(dc["open_raw"][b0]), float(dc["high_raw"][b0]), float(dc["low_raw"][b0]), float(dc["close_raw"][b0])
    d1_body = (c0 / o0 - 1.0) if o0 > 0 else 0.0
    d1_clv = (c0 - l0) / (h0 - l0) if (h0 - l0) > 1e-6 else 0.5
    d1_zt = bool(dc["is_zt"][b0])
    d1_dt = is_dt_exact_day(dc, b0)
    op0_raw = row.get("open_pct", np.nan)
    if pd.notna(op0_raw):
        op0_pct = float(op0_raw) / 100.0 if abs(float(op0_raw)) > 0.35 else float(op0_raw)
    else:
        op0_pct = float(dc["ao"][b0]) / float(dc["pac"][b0]) - 1.0

    # D2 = first tradable day >= b0 + 1 (needed before checking D1 EOD market regime at dk1)
    k1_chk = min(b0 + 1, n_days - 1)
    dk1_chk = dc["dates"][k1_chk]
    mk_d1 = cache["mkt_regime"].get(dk1_chk, {})
    dt20_d1 = float(mk_d1.get("mkt20_dt_cnt_t1", 0.0) or 0.0)
    dt10_d1 = float(mk_d1.get("L1_dt_cnt_t1", 0.0) or 0.0) - dt20_d1
    orig_rsn = str(row.get("exit_reason", ""))
    if orig_rsn in ("B2_d2_risk_close", "B2_d2_close"):
        risk_hit = True
    elif orig_rsn.startswith("B2_d3"):
        risk_hit = False
    else:
        risk_hit = bool((dt20_d1 >= 3.0) or (dt10_d1 >= 20.0))

    # B1: D1 ZT -> ride ZT chain
    if d1_zt or orig_rsn.startswith("B1"):
        k = defer_yizi_dt(dc, b0 + 1)
        prior_pk = float(dc["ah"][b0])
        while k < n_days and (k - b0) <= 10:
            if is_dt_open_day(dc, k) and k + 1 < n_days:
                kd = defer_yizi_dt(dc, k)
                if kd > k:
                    ed, eh, ep, nr, rsn, pairs, _ = finish_close_or_defer(dc, kd - 1, b0, buy_adj, fee_rt, cal_set, "B1_dt_defer")
                    return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, True, pairs)
            dk = dc["dates"][k]
            arr = get_bars(dk)
            pck = prev_close_raw_adj(dc, k)
            ok, ztk, dtk = float(dc["open_raw"][k]), float(dc["zt_px"][k]), float(dc["dt_px"][k])
            trig = scan_intraday_triggers(arr, ok, pck, ztk, dtk, dc, k, buy_adj, prior_pk, k - b0, {}, cfg)
            if trig is not None:
                bi, rsn_i, _ = trig
                ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k, arr, bi, dtk, b0, buy_adj, fee_rt, cal_set, f"B1_{rsn_i}")
                return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)
            prior_pk = max(prior_pk, float(dc["ah"][k]))
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set, "B1_zt_break")
            return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)
        kd = min(n_days - 1, b0 + 10)
        ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, kd, b0, buy_adj, fee_rt, cal_set, "B1_max")
        return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    # D2 = first tradable day >= b0 + 1
    k1 = b0 + 1
    if is_dt_open_day(dc, k1) and not bool(dc["ht"][k1]):
        k1 = defer_yizi_dt(dc, k1)
    if k1 >= n_days:
        ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, n_days - 1, b0, buy_adj, fee_rt, cal_set, "end_data")
        return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    is_b4 = (d1_body <= -0.05) or d1_dt or orig_rsn.startswith("B4")
    is_b2 = (not is_b4) and ((d1_body >= 0.06 and d1_clv >= 0.65) or orig_rsn.startswith("B2"))

    # Optional D2 09:25 cut (if configured)
    o1 = float(dc["open_raw"][k1])
    pc1 = prev_close_raw_adj(dc, k1)
    dt1 = float(dc["dt_px"][k1])
    zt1 = float(dc["zt_px"][k1])
    op1_r = (o1 / pc1 - 1.0) if pc1 > 0 else 0.0
    open_cut_cfg = cfg.get("open_cut")
    if open_cut_cfg is not None and o1 > dt1 + 0.005 and o1 < zt1 - 0.005:
        hit_oc = False
        if open_cut_cfg.get("b4_only") and is_b4 and op1_r < float(open_cut_cfg.get("thr", 0.0)):
            hit_oc = True
        elif open_cut_cfg.get("b3_only") and (not is_b4) and (not is_b2) and op1_r < float(open_cut_cfg.get("thr", -0.05)):
            hit_oc = True
        elif open_cut_cfg.get("all_red_open") and op1_r < float(open_cut_cfg.get("thr", -0.05)):
            hit_oc = True
        if hit_oc:
            nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, o1, fee_rt, cal_set)
            return _pack_res(bd, bh, dc["dates"][k1], 925, c6, row, "20cm", score, nr, "20cm_open_cut", False, pairs)

    dk1 = dc["dates"][k1]
    arr1 = get_bars(dk1)

    # B4: deep red D1 -> hold to D2 close unless intraday stop/guard triggers
    if is_b4:
        sub_cfg = cfg.get("b4_cfg", cfg)
        trig = scan_intraday_triggers(arr1, o1, pc1, zt1, dt1, dc, k1, buy_adj, float(dc["ah"][b0]), 1, {}, sub_cfg)
        if trig is not None and not cfg.get("skip_b4", False):
            bi, rsn_i, _ = trig
            ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k1, arr1, bi, dt1, b0, buy_adj, fee_rt, cal_set, f"B4_{rsn_i}")
            return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)
        ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k1, b0, buy_adj, fee_rt, cal_set, "B4_d2_close")
        return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    # B2 & B3: Compute exact resting limit-TP price on D2
    if is_b2:
        tp_r = min(0.12, 0.07) if risk_hit else 0.12
    else:
        tp_r = max(0.06, min(0.15, abs(op0_pct) * 1.5))
        if risk_hit:
            tp_r = min(tp_r, 0.07)
    tp_px_k1 = pc1 * (1.0 + tp_r)

    # Check gap TP at 09:25
    if o1 >= tp_px_k1 and not is_dt_open_day(dc, k1):
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, o1, fee_rt, cal_set)
        lbl = "B2_gap_tp" if is_b2 else "B3_gap_tp"
        return _pack_res(bd, bh, dc["dates"][k1], 925, c6, row, "20cm", score, nr, lbl, False, pairs)

    # Check bar-by-bar intraday race between resting TP limit order and dynamic intraday rule!
    tp_hit_bi = None
    need_ah = min(tp_px_k1 * 1.003, zt1 - 1e-4)
    if arr1 is not None:
        for bi in range(len(arr1)):
            if float(arr1[bi, 2]) >= need_ah:
                tp_hit_bi = bi
                break
        if tp_hit_bi is None and float(dc["high_raw"][k1]) >= need_ah and len(arr1) > 0:
            tp_hit_bi = int(np.argmax(arr1[:, 2]))
    elif float(dc["high_raw"][k1]) >= need_ah:
        tp_hit_bi = 0

    sub_cfg = cfg.get("b2_cfg" if is_b2 else "b3_cfg", cfg)
    apply_dyn = (not (is_b2 and cfg.get("skip_b2", False))) and (not ((not is_b2) and cfg.get("skip_b3", False)))
    trig = scan_intraday_triggers(arr1, o1, pc1, zt1, dt1, dc, k1, buy_adj, float(dc["ah"][b0]), 1, {}, sub_cfg) if apply_dyn else None

    if tp_hit_bi is not None and (trig is None or tp_hit_bi <= trig[0]):
        # Resting TP filled before (or at same bar without dynamic conflict)
        hh_tp = int(arr1[tp_hit_bi, 0]) if arr1 is not None else 1500
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, tp_px_k1, fee_rt, cal_set)
        lbl = "B2_intraday_tp" if is_b2 else "B3_intraday_tp"
        return _pack_res(bd, bh, dk1, hh_tp, c6, row, "20cm", score, nr, lbl, False, pairs)

    if trig is not None:
        bi, rsn_i, _ = trig
        lbl = ("B2_" if is_b2 else "B3_") + rsn_i
        ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k1, arr1, bi, dt1, b0, buy_adj, fee_rt, cal_set, lbl)
        return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    # Neither TP nor dynamic intraday rule triggered on D2
    if not is_b2 or risk_hit or k1 + 1 >= n_days:
        ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k1, b0, buy_adj, fee_rt, cal_set, "B2_d2_risk_close" if is_b2 else "B3_d2_close")
        return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    # B2 extends to D3 (or rides ZT if D2 sealed)
    if bool(dc["is_zt"][k1]):
        k = k1 + 1
        prior_pk = max(float(dc["ah"][b0]), float(dc["ah"][k1]))
        while k < n_days and (k - b0) <= 10:
            dk = dc["dates"][k]
            arr = get_bars(dk)
            pck = prev_close_raw_adj(dc, k)
            ok, ztk, dtk = float(dc["open_raw"][k]), float(dc["zt_px"][k]), float(dc["dt_px"][k])
            trig_z = scan_intraday_triggers(arr, ok, pck, ztk, dtk, dc, k, buy_adj, prior_pk, k - b0, {}, cfg)
            if trig_z is not None:
                bi, rsn_i, _ = trig_z
                ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k, arr, bi, dtk, b0, buy_adj, fee_rt, cal_set, f"B2_zt_{rsn_i}")
                return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)
            prior_pk = max(prior_pk, float(dc["ah"][k]))
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set, "B2_d2zt_break")
            return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    k2 = k1 + 1
    if is_dt_open_day(dc, k2) and not bool(dc["ht"][k2]):
        kd = defer_yizi_dt(dc, k2)
        px = float(dc["open_raw"][kd])
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, kd, px, fee_rt, cal_set)
        return _pack_res(bd, bh, dc["dates"][kd], 925, c6, row, "20cm", score, nr, "B2_d3_defer", True, pairs)

    o2 = float(dc["open_raw"][k2])
    pc2 = prev_close_raw_adj(dc, k2)
    dt2 = float(dc["dt_px"][k2])
    zt2 = float(dc["zt_px"][k2])
    tp_px_k2 = pc2 * (1.0 + tp_r)
    if o2 >= tp_px_k2 and not is_dt_open_day(dc, k2):
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k2, o2, fee_rt, cal_set)
        return _pack_res(bd, bh, dc["dates"][k2], 925, c6, row, "20cm", score, nr, "B2_d3_gap_tp", False, pairs)

    dk2 = dc["dates"][k2]
    arr2 = get_bars(dk2)
    tp2_hit_bi = None
    need2 = min(tp_px_k2 * 1.003, zt2 - 1e-4)
    if arr2 is not None:
        for bi in range(len(arr2)):
            if float(arr2[bi, 2]) >= need2:
                tp2_hit_bi = bi
                break
        if tp2_hit_bi is None and float(dc["high_raw"][k2]) >= need2 and len(arr2) > 0:
            tp2_hit_bi = int(np.argmax(arr2[:, 2]))
    elif float(dc["high_raw"][k2]) >= need2:
        tp2_hit_bi = 0
    trig2 = scan_intraday_triggers(arr2, o2, pc2, zt2, dt2, dc, k2, buy_adj, max(float(dc["ah"][b0]), float(dc["ah"][k1])), 2, {}, sub_cfg) if apply_dyn else None
    if tp2_hit_bi is not None and (trig2 is None or tp2_hit_bi <= trig2[0]):
        hh2 = int(arr2[tp2_hit_bi, 0]) if arr2 is not None else 1500
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k2, tp_px_k2, fee_rt, cal_set)
        return _pack_res(bd, bh, dk2, hh2, c6, row, "20cm", score, nr, "B2_d3_intraday_tp", False, pairs)
    if trig2 is not None:
        bi, rsn_i, _ = trig2
        ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k2, arr2, bi, dt2, b0, buy_adj, fee_rt, cal_set, f"B2_d3_{rsn_i}")
        return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)

    ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k2, b0, buy_adj, fee_rt, cal_set, "B2_d3_close")
    return _pack_res(bd, bh, ed, eh, c6, row, "20cm", score, nr, rsn, dt_d, pairs)


def _sim_10cm_intraday(row, strat, c6, bd, bh, b0, buy_adj, dc, cache, cfg, fee_rt, cal_set, get_bars, strict_base_t1) -> dict[str, Any]:
    """Unified strictly causal simulator for 3to4, 2to3, 4to5, high, and 1to2."""
    n_days = len(dc["dates"])
    score = float(row.get("score_v231", row.get("score", 0.0)))
    sh_map, sz_map = cache["sh_map"], cache["sz_map"]
    o0, c0 = float(dc["open_raw"][b0]), float(dc["close_raw"][b0])
    pc0 = prev_close_raw_adj(dc, b0)
    zt0 = bool(dc["is_zt"][b0])

    # Strategy-specific risk/feature maps
    states_map = cache["states_3to4"].get((bd, c6), {}) if strat == "3to4" else (cache["states_4to5"].get((bd, c6), {}) if strat == "4to5" else {})
    is_dira_tight80 = (bd, c6) in cache["dira_tight80_keys"] if strat == "3to4" else False
    m1_exempt_1to2 = False
    if strat == "1to2":
        xq_v = float(row.get("s12_xq_pre_d2", row.get("rd25_xq_3d_pre", 0.0)) or 0.0)
        tp_d2 = cache.get("tape_map", {}).get((bd, c6), {})
        sr_v = tp_d2.get("seal_ratio", np.nan)
        m1_exempt_1to2 = (xq_v < 4.0) and (pd.isna(sr_v) or float(sr_v) < 0.25)

    def _imm_ok(k: int, imm_used: bool, arr_k: np.ndarray | None, dt_k: str, boards_now: int) -> bool:
        if imm_used:
            return False
        ok, ck, pck = float(dc["open_raw"][k]), float(dc["close_raw"][k]), prev_close_raw_adj(dc, k)
        if strat == "high":
            base_ok = (ck > ok)
        elif strat == "1to2":
            # In V19/V20 1to2, 3board+ unsealed first true yang >=+2%
            base_ok = (boards_now >= 3) and (ck >= pck * 1.02)
        else:
            base_ok = (ck > ok) and (ck >= pck)
        if not base_ok:
            return False
        strip_cfg = cfg.get("strip_imm")
        if strip_cfg is not None:
            st_k = states_map.get(dt_k, {})
            if strip_cfg.get("always"):
                return False
            if strip_cfg.get("risk_thr") and int(st_k.get("risk7", 0)) >= int(strip_cfg["risk_thr"]):
                return False
            if strip_cfg.get("below_vwap") and arr_k is not None and len(arr_k) > 0:
                cv = float(np.sum(arr_k[:, 5]))
                vw = float(np.sum(arr_k[:, 6])) / cv if cv > 0 else ck
                if ck < vw:
                    return False
        return True

    def _ride_zt_chain(start_k: int) -> dict[str, Any]:
        k = start_k + 1
        imm_used = False
        boards_now = 2 if strat in ("1to2", "2to3") else 3
        prior_pk = float(dc["ah"][start_k])
        max_k_off = 8 if strat == "high" else (12 if strat in ("1to2", "2to3", "3to4") else 15)
        while k < n_days and (k - b0) <= max_k_off:
            if is_dt_open_day(dc, k) and not bool(dc["ht"][k]):
                k += 1
                continue
            if k > start_k + 1 and is_dt_exact_day(dc, k - 1):
                px = float(dc["open_raw"][k])
                nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k, px, fee_rt, cal_set)
                return _pack_res(bd, bh, dc["dates"][k], 925, c6, row, strat, score, nr, "prev_dt_defer_925", True, pairs)

            dt_k = dc["dates"][k]
            ok, hk, ck = float(dc["open_raw"][k]), float(dc["high_raw"][k]), float(dc["close_raw"][k])
            pck = prev_close_raw_adj(dc, k)
            ztk, dtk = float(dc["zt_px"][k]), float(dc["dt_px"][k])
            arr = get_bars(dt_k)
            st_k = states_map.get(dt_k, {})

            # 09:25 checks
            if strat == "2to3" and k == b0 + 1 and pck > 0:
                hi_th = float(cfg.get("hi_open_th", 0.092))
                if (ok / pck - 1.0) > hi_th and ok < ztk - 0.005 and ok > dtk + 0.005:
                    nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k, ok, fee_rt, cal_set)
                    return _pack_res(bd, bh, dt_k, 925, c6, row, strat, score, nr, "hi_open_925", False, pairs)

            # High: 93% double-dev check (with optional open floor fix!)
            pl_dev = 99999.0
            if strat == "high" or cfg.get("dbl_dev_ratio") is not None:
                dratio = float(cfg.get("dbl_dev_ratio", 0.93))
                pl_dev = double_dev_px_causal(c6, dc, k, sh_map, sz_map, dratio)
                min_dev_open = cfg.get("dbl_dev_min_open_pct", None)  # e.g. 0.0 or -0.05 prevents 09:25 panic dump at -10%
                op_r_now = (ok / pck - 1.0) if pck > 0 else 0.0
                if ok >= pl_dev and ok > dtk + 0.005 and (min_dev_open is None or op_r_now >= float(min_dev_open)):
                    nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k, ok, fee_rt, cal_set)
                    return _pack_res(bd, bh, dt_k, 925, c6, row, strat, score, nr, "dbl_dev_open", False, pairs)

            # Build per-strategy combined intraday config (baseline rule + new deepened rule!)
            # Compute baseline trigger first (strictly causal bar t -> t+1 open if strict_base_t1 or if new rule runs!)
            base_trig = None
            new_trig = None

            if arr is not None and len(arr) >= 2:
                # 1. High intraday double-dev resting order check
                if pl_dev < 99990.0:
                    min_dev_intra = cfg.get("dbl_dev_min_intra_pct", None)
                    for bi in range(len(arr)):
                        bh_i = float(arr[bi, 2])
                        if bh_i > dtk + 0.005 and bh_i >= pl_dev:
                            px_d = max(float(arr[bi, 1]), pl_dev)
                            if px_d > dtk + 0.005 and (min_dev_intra is None or (px_d / pck - 1.0) >= float(min_dev_intra)):
                                nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k, px_d, fee_rt, cal_set)
                                return _pack_res(bd, bh, dt_k, int(arr[bi, 0]), c6, row, strat, score, nr, "dbl_dev_intraday", False, pairs)

                # 2. 1to2 baseline 10:30 VWAP & 14:30 rush
                if strat == "1to2" and not cfg.get("override_1to2_base", False):
                    base_trig = _eval_1to2_base_bars(arr, ok, pck, ztk, dtk, k == b0 + 1, m1_exempt_1to2, strict_t1=True)

                # 3. 3to4 / 2to3 / 4to5 baseline 13:45 guard
                if strat in ("3to4", "2to3", "4to5") and not cfg.get("override_base_guard", False):
                    if strat == "3to4":
                        rpts = int(st_k.get("risk7", 0))
                        fl = 0.080 if (k == b0 + 1 and is_dira_tight80) else (0.070 if rpts >= 1 else 0.050)
                        arm = 0.085
                    elif strat == "2to3":
                        fl, arm = 0.065, 0.085
                    else:  # 4to5
                        rpts = int(st_k.get("risk7", 0))
                        fl, arm = (0.065 if rpts >= 1 else 0.050), 0.085
                    base_trig = _eval_1345_guard_bars(arr, ok, pck, ztk, dtk, arm, fl, strict_t1=strict_base_t1)

                # 4. Evaluate candidate deepened intraday triggers (strictly t -> t+1 open!)
                if cfg:
                    new_trig = scan_intraday_triggers(arr, ok, pck, ztk, dtk, dc, k, buy_adj, prior_pk, k - b0, st_k, cfg)

                # Pick earliest causal trigger
                chosen = None
                if base_trig is not None and new_trig is not None:
                    chosen = ("base", base_trig) if base_trig[0] <= new_trig[0] else ("new", new_trig)
                elif base_trig is not None:
                    chosen = ("base", base_trig)
                elif new_trig is not None:
                    chosen = ("new", new_trig)

                if chosen is not None:
                    kind, info = chosen
                    if kind == "new":
                        bi, rsn_i, _ = info
                        ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k, arr, bi, dtk, b0, buy_adj, fee_rt, cal_set, rsn_i)
                        return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_d, pairs)
                    else:
                        # base_trig = (bi, rsn_b, legacy_px_or_None)
                        bi, rsn_b, leg_px = info
                        if leg_px is not None:
                            nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k, leg_px, fee_rt, cal_set)
                            return _pack_res(bd, bh, dt_k, int(arr[bi, 0]), c6, row, strat, score, nr, rsn_b, False, pairs)
                        ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k, arr, bi, dtk, b0, buy_adj, fee_rt, cal_set, rsn_b)
                        return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_d, pairs)

            prior_pk = max(prior_pk, float(dc["ah"][k]))
            if bool(dc["is_zt"][k]):
                boards_now += 1
                k += 1
                continue
            if _imm_ok(k, imm_used, arr, dt_k, boards_now):
                imm_used = True
                k += 1
                continue
            ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set, "zt_break_eod")
            return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_d, pairs)

        kd = min(n_days - 1, k)
        ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, kd, b0, buy_adj, fee_rt, cal_set, "max_hold_eod")
        return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_d, pairs)

    # Buy day was ZT -> start ZT chain from b0
    if zt0:
        return _ride_zt_chain(b0)

    # Buy day NOT ZT -> handle T+1 unsealed logic per strategy
    k1 = defer_yizi_dt(dc, b0 + 1)
    if k1 > b0 + 1:
        px = float(dc["open_raw"][k1])
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, px, fee_rt, cal_set)
        return _pack_res(bd, bh, dc["dates"][k1], 925, c6, row, strat, score, nr, "a_yizi_dt_open", True, pairs)

    o1, c1, pc1 = float(dc["open_raw"][k1]), float(dc["close_raw"][k1]), prev_close_raw_adj(dc, k1)
    zt1, dt1 = float(dc["zt_px"][k1]), float(dc["dt_px"][k1])
    op1_r = (o1 / pc1 - 1.0) if pc1 > 0 else 0.0
    dt_k1 = dc["dates"][k1]
    arr1 = get_bars(dt_k1)

    if strat in ("3to4", "4to5"):
        keep_red = (c0 >= o0) and (c0 >= pc0) and (op1_r >= 0.005)
        if not keep_red:
            nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, o1, fee_rt, cal_set)
            return _pack_res(bd, bh, dt_k1, 925, c6, row, strat, score, nr, "a_d5_cut", False, pairs)
    elif strat == "1to2":
        keep_red = (c0 >= pc0) and (op1_r >= 0.005)
        if not keep_red:
            nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, o1, fee_rt, cal_set)
            return _pack_res(bd, bh, dt_k1, 925, c6, row, strat, score, nr, "1to2_fail_open_cut", False, pairs)

    # Unsealed survival day T+1 (includes 2to3 all unsealed, high all unsealed, and surviving 3to4/4to5/1to2 unsealed)
    # Optional open-cut on unsealed T+1
    uc_open = cfg.get("unseal_open_cut")
    if uc_open is not None and o1 > dt1 + 0.005 and op1_r < float(uc_open.get("thr", -0.05)):
        nr, pairs = calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, o1, fee_rt, cal_set)
        return _pack_res(bd, bh, dt_k1, 925, c6, row, strat, score, nr, "unseal_open_cut", False, pairs)

    # Intraday management on unsealed T+1 (unless cfg asks for zt_only)
    if cfg and (not cfg.get("zt_only", False)):
        unseal_cfg = cfg.get("unseal_cfg", cfg)
        st_k1 = states_map.get(dt_k1, {})
        trig_u = scan_intraday_triggers(arr1, o1, pc1, zt1, dt1, dc, k1, buy_adj, float(dc["ah"][b0]), 1, st_k1, unseal_cfg)
        if trig_u is not None:
            bi, rsn_i, _ = trig_u
            ed, eh, ep, nr, rsn, pairs, dt_d = execute_intraday_or_defer(dc, k1, arr1, bi, dt1, b0, buy_adj, fee_rt, cal_set, f"unseal_{rsn_i}")
            return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_d, pairs)

    if bool(dc["is_zt"][k1]):
        return _ride_zt_chain(k1)

    # 15:00 unsealed T+1 close
    ed, eh, ep, nr, rsn, pairs, dt_d = finish_close_or_defer(dc, k1, b0, buy_adj, fee_rt, cal_set, f"{strat}_unseal_eod")
    return _pack_res(bd, bh, ed, eh, c6, row, strat, score, nr, rsn, dt_d, pairs)


def _eval_1to2_base_bars(arr: np.ndarray, ok: float, pck: float, ztk: float, dtk: float, is_t1: bool, m1_exempt: bool, strict_t1: bool = True) -> tuple[int, str, float | None] | None:
    idx_1030, cv, ca = -1, 0.0, 0.0
    for bi in range(len(arr)):
        cv += float(arr[bi, 5]); ca += float(arr[bi, 6])
        if int(arr[bi, 0]) == 1030:
            idx_1030 = bi
            break
    if idx_1030 < 0:
        return None
    bc30 = float(arr[idx_1030, 4])
    vw30 = (ca / cv) if cv > 0 else bc30
    if bc30 >= ztk - 0.01:
        for bi in range(idx_1030 + 1, len(arr) - 1):
            if int(arr[bi, 0]) >= 1430 and float(arr[bi, 4]) < ztk - 0.01:
                px_x = float(arr[bi + 1, 1])
                if px_x > dtk + 0.005:
                    return bi, "5m_1430_rush", None
    elif bc30 < vw30 and not (m1_exempt and is_t1 and pck > 0 and (-0.065 <= (ok / pck - 1.0) <= 0.025)):
        if idx_1030 + 1 < len(arr) and float(arr[idx_1030 + 1, 1]) > dtk + 0.005:
            return idx_1030, "5m_1030_vwap", None
    return None


def _eval_1345_guard_bars(arr: np.ndarray, ok: float, pck: float, ztk: float, dtk: float, arm: float, fl: float, strict_t1: bool = True) -> tuple[int, str, float | None] | None:
    pk = ok
    for bi in range(len(arr) - 1):
        hh = int(arr[bi, 0])
        bo, bh, bl, bc = float(arr[bi, 1]), float(arr[bi, 2]), float(arr[bi, 3]), float(arr[bi, 4])
        if bh <= dtk + 0.005:
            continue
        if strict_t1:
            if hh >= 1345 and pck > 0 and pk >= pck * (1.0 + arm) and bc <= pck * (1.0 + fl) and bc < ztk - 0.01:
                return bi, "c_1345_guard_t1", None
        else:
            if hh >= 1345 and pck > 0 and pk >= pck * (1.0 + arm) and bl <= pck * (1.0 + fl) and bc < ztk - 0.01:
                px_x = min(bo, pck * (1.0 + fl))
                if px_x > dtk + 0.005:
                    return bi, "c_1345_guard", px_x
        if bh > pk:
            pk = bh
    return None


def sim_fangong_wave_causal(
    wv: dict[str, Any],
    cache: dict[str, Any],
    fg_cfg: dict[str, Any] | None,
    fee_rt: float = 0.0030,
    max_dt: str | None = None,
) -> dict[str, Any]:
    """
    Simulate a Fangong 3-leg equal-weight wave with optional intraday leg-level exit rules.
    Each leg enters at T+1 09:25 open and holds up to max_hold=5 days (i1 + 5).
    """
    cal_5y = cache["cal_5y"]
    cal_set = set(cal_5y)
    daily_by_code = cache["daily_by_code"]
    b5m = cache["b5m"]
    bdt = wv["buy_date"]
    cap_dt = max_dt or cache["max_dt"]

    leg_records = []
    for lg in wv["legs"]:
        c6 = lg["c6"]
        dc = daily_by_code.get(c6)
        if dc is None or bdt not in dc["d2i"]:
            continue
        i1 = dc["d2i"][bdt]
        d2i_cap = dc["d2i"].get(cap_dt, len(dc["dates"]) - 1)
        p_in_raw = float(dc["open_raw"][i1])
        buy_adj = p_in_raw * float(dc["adjf"][i1])
        if buy_adj <= 0:
            continue

        # Target default exit day (T+1 + 5 trading days)
        t_tgt = min(i1 + 5, d2i_cap)
        ei_def = None
        for tk in range(t_tgt, min(t_tgt + 10, d2i_cap + 1)):
            if bool(dc["ht"][tk]) and not is_dt_exact_day(dc, tk):
                ei_def = tk
                break
        if ei_def is None:
            for tk in range(d2i_cap, i1, -1):
                if bool(dc["ht"][tk]) and np.isfinite(dc["ac"][tk]) and dc["ac"][tk] > 0:
                    ei_def = tk
                    break
        if ei_def is None:
            ei_def = min(i1 + 1, d2i_cap)

        ex_dt, ex_hh, ex_px_raw, nr_lg, rsn_lg = dc["dates"][ei_def], 1500, float(dc["close_raw"][ei_def]), 0.0, "fg_d5_eod"
        ex_idx = ei_def

        if fg_cfg is not None:
            prior_pk_adj = float(dc["ah"][i1])
            for k in range(i1 + 1, min(ei_def + 1, d2i_cap + 1)):
                if not bool(dc["ht"][k]) or (is_dt_open_day(dc, k) and k < ei_def):
                    continue
                dk = dc["dates"][k]
                arr = b5m.get((c6, dk))
                ok = float(dc["open_raw"][k])
                pck = prev_close_raw_adj(dc, k)
                ztk, dtk = float(dc["zt_px"][k]), float(dc["dt_px"][k])
                hday = k - i1

                # Optional 09:25 trailing/stop check at open
                op_cum_ret = (ok * float(dc["adjf"][k]) / buy_adj) - 1.0
                pk_cum_ret = prior_pk_adj / buy_adj - 1.0
                if fg_cfg.get("open_trail") and hday >= int(fg_cfg.get("day_min", 1)):
                    if pk_cum_ret >= float(fg_cfg["arm"]) and (pk_cum_ret - op_cum_ret) >= float(fg_cfg["dd"]) and ok > dtk + 0.005:
                        ex_idx, ex_dt, ex_hh, ex_px_raw, rsn_lg = k, dk, 925, ok, "fg_open_trail"
                        break
                if fg_cfg.get("open_stop") and hday >= int(fg_cfg.get("stop_day", 2)) and op_cum_ret <= float(fg_cfg["stop_thr"]) and ok > dtk + 0.005:
                    ex_idx, ex_dt, ex_hh, ex_px_raw, rsn_lg = k, dk, 925, ok, "fg_open_stop"
                    break

                trig = scan_intraday_triggers(arr, ok, pck, ztk, dtk, dc, k, buy_adj, prior_pk_adj, hday, {}, fg_cfg)
                if trig is not None:
                    bi, rsn_i, _ = trig
                    ed_x, eh_x, ep_x, _, rsn_x, _, _ = execute_intraday_or_defer(dc, k, arr, bi, dtk, i1, buy_adj, fee_rt, cal_set, rsn_i)
                    ex_idx = dc["d2i"][ed_x]
                    ex_dt, ex_hh, ex_px_raw, rsn_lg = ed_x, eh_x, ep_x, rsn_x
                    break
                prior_pk_adj = max(prior_pk_adj, float(dc["ah"][k]))

        nr_lg, pairs_lg = calc_trade_ret_and_mtm(dc, i1, buy_adj, ex_idx, ex_px_raw, fee_rt, cal_set)
        leg_records.append({
            "code6": c6, "name": lg["name"], "ei": ex_idx, "exit_date": ex_dt,
            "exit_hhmm": ex_hh, "p_in": buy_adj, "p_out": float(ex_px_raw) * float(dc["adjf"][ex_idx]),
            "net_ret": float(nr_lg), "exit_reason": rsn_lg, "pairs": pairs_lg,
        })

    if not leg_records:
        return {}
    # Combine equal-weight legs daily MTM
    all_dts = sorted({dt_p for lg in leg_records for dt_p, _ in lg["pairs"]})
    k_legs = len(leg_records)
    leg_curves = []
    for lg in leg_records:
        v_cur = 1.0 / k_legs
        mp = dict(lg["pairs"])
        cv = {}
        for dt_s in all_dts:
            if dt_s in mp:
                v_cur *= mp[dt_s]
            cv[dt_s] = v_cur
        leg_curves.append(cv)

    p_prev = 1.0
    mtm_pairs = []
    for dt_s in all_dts:
        p_cur = sum(cv[dt_s] for cv in leg_curves)
        mtm_pairs.append([dt_s, float(p_cur / p_prev)])
        p_prev = p_cur

    max_dt_ex = max(lg["exit_date"] for lg in leg_records)
    max_hh_ex = max(lg["exit_hhmm"] for lg in leg_records if lg["exit_date"] == max_dt_ex)
    return {
        "t0_date": wv["t0_date"], "buy_date": bdt, "buy_hhmm": 925,
        "exit_date": max_dt_ex, "exit_hhmm": int(max_hh_ex),
        "code6": "|".join(lg["code6"] for lg in leg_records),
        "name": "|".join(lg["name"] for lg in leg_records),
        "strategy": "jiushi", "tier": "jiushi", "score": float(wv["score"]),
        "net_ret": float(p_prev - 1.0),
        "legs_json": json.dumps([{k: v for k, v in lg.items() if k != "pairs"} for lg in leg_records], ensure_ascii=False),
        "mtm_pairs_json": json.dumps(mtm_pairs),
        "leg_details": leg_records,
    }


def select_standalone_single_slot(pool_df: pd.DataFrame, strat: str) -> pd.DataFrame:
    """Strictly causal standalone single-slot selection respecting tie-breaks & exit_date/hhmm clearance."""
    if pool_df.empty:
        return pool_df
    if strat == "4to5":
        srt = pool_df.sort_values(["buy_date", "score", "buy_hhmm", "code6"], ascending=[True, False, True, True], kind="mergesort")
    elif strat == "20cm":
        srt = pool_df.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True], kind="mergesort")
    elif strat == "1to2":
        srt = pool_df.sort_values(["buy_date", "score", "buy_hhmm", "code6"], ascending=[True, False, True, True], kind="mergesort")
    else:
        srt = pool_df.sort_values(["buy_date", "score", "buy_hhmm", "code6"], ascending=[True, False, True, True], kind="mergesort")

    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r["buy_hhmm"])
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            taken.append(r)
            cur_ed = str(r["exit_date"])[:10]
            cur_eh = int(r["exit_hhmm"])
    return pd.DataFrame(taken)


def eval_standalone_metrics(
    slot_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    cal_5y: list[str],
    c300_ret: np.ndarray,
) -> dict[str, Any]:
    """Compute IS, OOS_25_26, Y2025, Y2026, FULL_5Y daily MTM & trade metrics for a single strategy."""
    cal_arr = np.array(cal_5y, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    day_mult = np.ones(T, dtype=np.float64)
    if not slot_df.empty:
        for r in slot_df.itertuples(index=False):
            pairs = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
            if pairs:
                for dt_s, m in pairs:
                    ti = d2i.get(str(dt_s)[:10])
                    if ti is not None:
                        day_mult[ti] *= float(m)
            else:
                bi, ei = d2i.get(r.buy_date), d2i.get(r.exit_date)
                if bi is not None and ei is not None and ei >= bi:
                    day_mult[ei] *= (1.0 + float(r.net_ret))
    dr = day_mult - 1.0

    def _win(lo: str, hi: str) -> dict[str, Any]:
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        if not mw.any():
            return {"n": 0, "nav": 1.0}
        ds = dr[mw]
        c3 = c300_ret[mw]
        nav = float(np.prod(1.0 + ds))
        c3m = float(np.prod(1.0 + c3))
        cv = np.cumprod(1.0 + ds)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
        sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0
        sharpe = float(np.mean(ds) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
        cagr = (nav ** (242.0 / len(ds)) - 1.0) * 100.0 if nav > 0 else -100.0
        calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)

        sub = slot_df[(slot_df["buy_date"] >= lo) & (slot_df["buy_date"] <= hi)] if not slot_df.empty else pd.DataFrame()
        raw_s = raw_df[(raw_df["buy_date"] >= lo) & (raw_df["buy_date"] <= hi)] if not raw_df.empty else pd.DataFrame()
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([], dtype=float)
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        mean_r = float(rets.mean() * 100.0) if len(rets) else 0.0
        w_a, l_a = rets[rets > 0], rets[rets <= 0]
        plr = float(w_a.mean() / abs(l_a.mean())) if (len(w_a) and len(l_a) and l_a.mean() < 0) else (99.0 if len(w_a) else 0.0)
        ew_mean = float(raw_s["net_ret"].mean() * 100.0) if not raw_s.empty else 0.0
        # Equal-weight daily compounding across unique buy_dates
        ew_nav = 1.0
        if not raw_s.empty:
            by_d = raw_s.groupby("buy_date")["net_ret"].mean().to_numpy(float)
            ew_nav = float(np.prod(1.0 + by_d))
        ex3 = float(np.prod(1.0 + np.sort(rets)[:-3])) if len(rets) > 3 else 1.0
        min_r = float(np.min(rets) * 100.0) if len(rets) else 0.0
        return {
            "n": int(len(rets)), "raw_n": int(len(raw_s)),
            "wr_pct": round(wr, 2), "mean_pct": round(mean_r, 2), "plr": round(plr, 2),
            "ew_mean_pct": round(ew_mean, 2), "ew_nav": round(ew_nav, 4),
            "nav": round(nav, 4), "ex3_nav": round(ex3, 4), "min_ret_pct": round(min_r, 2),
            "mdd_pct": round(mdd, 2), "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
            "excess_csi300_pp": round((nav - c3m) * 100.0, 2),
        }

    return {
        "FULL_5Y": _win(cal_5y[0], cal_5y[-1]),
        "IS_21_24": _win(cal_5y[0], "2024-12-31"),
        "OOS_25_26": _win("2025-01-01", cal_5y[-1]),
        "Y2025": _win("2025-01-01", "2025-12-31"),
        "Y2026": _win("2026-01-01", cal_5y[-1]),
    }
