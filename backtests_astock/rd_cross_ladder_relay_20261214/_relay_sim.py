#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_relay_sim.py — Strictly causal 5m T+1 relay sell-tree simulator with Wave2A parity."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
for _p in (DEEP_DIR, W2A):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
import _w2a_common as wc  # noqa: E402


def sim_10cm_with_relay(
    row: dict[str, Any], strat: str, pkg: dict[str, Any], relay_cfg: dict[str, Any] | None = None, fee_rt: float = 0.0080,
) -> dict[str, Any]:
    """Simulate a single 10cm trade with optional T+1 dynamic relay exit modifications."""
    rcfg = relay_cfg or {}
    c6 = str(row["c6"]).zfill(6)
    bd = str(row["dt"])[:10]
    dc = pkg["daily_by_code"].get(c6)
    if dc is None or bd not in dc["d2i"]:
        return {"net_ret": float(row["net_ret_080" if fee_rt > 0.005 else "net_ret_030"]), "exit_dt": str(row["exit_dt"]), "exit_hhmm": int(row["exit_hhmm"]), "mtm_pairs": row["mtm_pairs_030"], "exit_at_open": bool(row.get("exit_at_open", False)), "exit_reason": "fallback"}
    b0 = dc["d2i"][bd]
    n_days = len(dc["dates"])
    cal_set = set(pkg["cal"])
    b5m = pkg["b5m"]
    bpx = float(row.get("buy_px") or dc["open_raw"][b0])
    buy_adj = bpx * float(dc["adjf"][b0])
    zt0 = bool(dc["is_zt"][b0])
    if not zt0 or b0 + 1 >= n_days:
        # Unsealed T0: keep exact Wave2A baseline outcome
        return {"net_ret": float(row["net_ret_080" if fee_rt > 0.005 else "net_ret_030"]), "exit_dt": str(row["exit_dt"]), "exit_hhmm": int(row["exit_hhmm"]), "mtm_pairs": row["mtm_pairs_030"], "exit_at_open": bool(row.get("exit_at_open", False)), "exit_reason": "base_unsealed"}

    states_map = pkg["states_3to4"].get((bd, c6), {}) if strat == "3to4" else {}
    is_dira = (bd, c6) in pkg["dira_tight80_keys"] if strat == "3to4" else False
    xq_v = float(row.get("s12_xq_pre_d2") or 0.0)
    sr_v = row.get("d2_seal_ratio", np.nan)
    m1_base = (xq_v < 4.0) and (pd.isna(sr_v) or float(sr_v) < 0.25)

    # Check if relay_cfg applies to this sealed T0 holding
    cond_fn = rcfg.get("cond_fn")
    active = bool(cond_fn(row)) if cond_fn is not None else False
    act_mode = rcfg.get("mode", "") if active else ""

    k = b0 + 1
    imm_used = False
    boards_now = 2 if strat in ("1to2", "2to3") else 3
    max_off = 12
    while k < n_days and (k - b0) <= max_off:
        if ise.is_dt_open_day(dc, k) and not bool(dc["ht"][k]):
            k += 1
            continue
        if k > b0 + 1 and ise.is_dt_exact_day(dc, k - 1):
            px = float(dc["open_raw"][k])
            nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, k, px, fee_rt, cal_set)
            return {"net_ret": nr, "exit_dt": dc["dates"][k], "exit_hhmm": 925, "mtm_pairs": pairs, "exit_at_open": True, "exit_reason": "prev_dt_defer_925"}
        dt_k = dc["dates"][k]
        ok, ck, pck = float(dc["open_raw"][k]), float(dc["close_raw"][k]), ise.prev_close_raw_adj(dc, k)
        ztk, dtk = float(dc["zt_px"][k]), float(dc["dt_px"][k])
        arr = b5m.get((c6, dt_k))
        st_k = states_map.get(dt_k, {})
        is_t1 = (k == b0 + 1)

        if strat == "2to3" and is_t1 and pck > 0 and (ok / pck - 1.0) > 0.092 and ok < ztk - 0.005 and ok > dtk + 0.005:
            nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, k, ok, fee_rt, cal_set)
            return {"net_ret": nr, "exit_dt": dt_k, "exit_hhmm": 925, "mtm_pairs": pairs, "exit_at_open": True, "exit_reason": "hi_open_925"}

        if is_t1 and act_mode == "open_0925" and ok < ztk - 0.005:
            if ok > dtk + 0.005:
                nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, k, ok, fee_rt, cal_set)
                return {"net_ret": nr, "exit_dt": dt_k, "exit_hhmm": 925, "mtm_pairs": pairs, "exit_at_open": True, "exit_reason": "relay_open_0925"}
            kd = ise.defer_yizi_dt(dc, k)
            px_d = float(dc["open_raw"][kd]) if kd > k else float(dc["close_raw"][kd])
            nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, kd, px_d, fee_rt, cal_set)
            return {"net_ret": nr, "exit_dt": dc["dates"][kd], "exit_hhmm": 925 if kd > k else 1500, "mtm_pairs": pairs, "exit_at_open": kd > k, "exit_reason": "relay_0925_defer"}
        trig = _eval_intraday_triggers_relay(strat, arr, ok, pck, ztk, dtk, is_t1, m1_base, st_k, is_dira, act_mode, rcfg)
        if trig is not None:
            bi, rsn_i = trig
            ed, eh, _, nr, rsn, pairs, _ = ise.execute_intraday_or_defer(dc, k, arr, bi, dtk, b0, buy_adj, fee_rt, cal_set, rsn_i)
            return {"net_ret": nr, "exit_dt": ed, "exit_hhmm": eh, "mtm_pairs": pairs, "exit_at_open": eh == 925, "exit_reason": rsn}
        if bool(dc["is_zt"][k]):
            boards_now += 1
            k += 1
            continue
        if _check_eod_imm(strat, dc, k, ok, ck, pck, imm_used, boards_now, st_k, is_t1, act_mode):
            imm_used = True
            k += 1
            continue
        ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set, "zt_break_eod")
        return {"net_ret": nr, "exit_dt": ed, "exit_hhmm": eh, "mtm_pairs": pairs, "exit_at_open": eh == 925, "exit_reason": rsn}
    kd = min(n_days - 1, k)
    ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, kd, b0, buy_adj, fee_rt, cal_set, "max_hold_eod")
    return {"net_ret": nr, "exit_dt": ed, "exit_hhmm": eh, "mtm_pairs": pairs, "exit_at_open": eh == 925, "exit_reason": rsn}


def _eval_intraday_triggers_relay(
    strat: str, arr: np.ndarray | None, ok: float, pck: float, ztk: float, dtk: float,
    is_t1: bool, m1_base: bool, st_k: dict, is_dira: bool, act_mode: str, rcfg: dict,
) -> tuple[int, str] | None:
    if arr is None or len(arr) < 2 or pck <= 0:
        return None
    n = len(arr)
    cv = ca = 0.0
    pk = ok
    vwap_streak = 0
    was_sealed = False
    reopen_cnt = 0
    t1030_passed = False
    was_sealed_1030 = False

    for bi in range(n - 1):
        hh = int(arr[bi, 0])
        bh, bc = float(arr[bi, 2]), float(arr[bi, 4])
        cv += float(arr[bi, 5]); ca += float(arr[bi, 6])
        vw = (ca / cv) if cv > 0 else bc
        if bh > pk:
            pk = bh
        sealed = (bc >= ztk - 0.01)
        if was_sealed and not sealed:
            reopen_cnt += 1
        was_sealed = sealed
        vwap_streak = (vwap_streak + 1) if (bc < vw and not sealed) else 0
        if bh <= dtk + 0.005:
            continue

        # 1. Relay T+1 09:35 early cuts
        if is_t1 and hh == 935 and not sealed:
            if act_mode == "cut_0935_unseal":
                return bi, "relay_0935_unseal"
            if act_mode == "cut_0935_weak" and (bc < ok or (bc / pck - 1.0) < 0.05):
                return bi, "relay_0935_weak"

        # 2. 1to2 10:30 / 14:30 logic + relay mods
        if strat == "1to2":
            if hh == 1030:
                t1030_passed = True
                was_sealed_1030 = sealed
                if not sealed:
                    if is_t1 and act_mode == "tight_1030_unseal":
                        return bi, "relay_1030_unseal"
                    ex_m1 = m1_base and is_t1 and (-0.065 <= (ok / pck - 1.0) <= 0.025)
                    if is_t1 and act_mode in ("drop_m1", "tight_1030_vwap"):
                        ex_m1 = False
                    if is_t1 and act_mode == "cancel_1030":
                        ex_m1 = True
                    if bc < vw and not ex_m1:
                        return bi, "5m_1030_vwap"
            if t1030_passed and was_sealed_1030 and hh >= 1430 and not sealed:
                return bi, "5m_1430_rush"

        # 3. 2to3 / 3to4 optional 10:30 relay cut on T+1
        if strat in ("2to3", "3to4") and is_t1 and hh == 1030 and not sealed:
            if act_mode == "tight_1030_unseal":
                return bi, "relay_1030_unseal"
            if act_mode == "tight_1030_vwap" and bc < vw:
                return bi, "relay_1030_vwap"

        # 4. 2to3 baseline 13:30 breakdown
        if strat == "2to3" and hh >= 1330 and not sealed and vwap_streak >= 3 and (bc / pck - 1.0) <= -0.02:
            return bi, "vwap_brk_1330"

        # 5. 3to4 baseline 10:00 reopen k>=2
        if strat == "3to4" and hh >= 1000 and not sealed and reopen_cnt >= 2 and bc < vw:
            return bi, "reopen_k2"

        # 6. 2to3 / 3to4 13:45 profit guard (with T+1 relaxation option)
        if strat in ("2to3", "3to4") and hh >= 1345 and not sealed:
            if not (is_t1 and act_mode == "relax_1345_off"):
                if strat == "2to3":
                    fl = 0.040 if (is_t1 and act_mode == "relax_1345_floor4") else 0.065
                else:
                    rpts = int(st_k.get("risk7", 0))
                    fl = 0.030 if (is_t1 and act_mode == "relax_1345_floor4") else (0.080 if (rpts >= 1 or (is_t1 and is_dira)) else 0.065)
                if pk >= pck * 1.085 and bc <= pck * (1.0 + fl):
                    return bi, f"guard_1345_{int(round(fl*100))}"
    return None


def _check_eod_imm(
    strat: str, dc: dict, k: int, ok: float, ck: float, pck: float,
    imm_used: bool, boards_now: int, st_k: dict, is_t1: bool, act_mode: str,
) -> bool:
    if imm_used:
        return False
    if strat == "1to2":
        if is_t1 and act_mode == "exempt_eod_yang" and ck >= ok and ck >= pck:
            return True
        return (boards_now >= 3) and (ck >= pck * 1.02)
    if strat == "2to3":
        if is_t1 and act_mode == "exempt_eod_yang" and ck >= pck * 0.99:
            return True
        return (ck > ok) and (ck >= pck)
    if strat == "3to4":
        if not ((ck > ok) and (ck >= pck)):
            return False
        if is_t1 and act_mode == "exempt_eod_yang":
            return True
        return int(st_k.get("risk7", 0)) < 1
    return False
