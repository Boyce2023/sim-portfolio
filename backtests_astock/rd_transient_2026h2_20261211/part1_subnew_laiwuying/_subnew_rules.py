#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_subnew_rules.py — Intraday 5m entry rules & pool specs for Track 1 Subnew."""
from __future__ import annotations

import sys
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True


def _dip_open25(st, t, pc):
    h = st["hhmm"][t]
    return (935 <= h <= 1125) and st["day_open"] > 0 and (st["close"][t] / st["day_open"] - 1.0 <= -0.025)


def _dip_deep_rebound(st, t, pc):
    h = st["hhmm"][t]
    if not (1000 <= h <= 1435) or t < 2 or st["prev4_vol"][t] <= 0 or st["vol"][t - 1] <= 0:
        return False
    dd_pk = st["day_low"][t] / max(st["day_high"][t], 1e-9) - 1.0
    if dd_pk > -0.08:
        return False
    return (
        st["close"][t - 1] > st["open"][t - 1]
        and st["close"][t] > st["open"][t]
        and st["close"][t] > st["high"][t - 1]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _dip_reclaim_vwap_am(st, t, pc):
    h = st["hhmm"][t]
    if not (945 <= h <= 1125) or t < 1 or st["prev4_vol"][t] <= 0:
        return False
    return (
        st["day_low"][t] < st["day_open"] * 0.97
        and st["close"][t] > st["cum_vwap"][t]
        and st["close"][t] > st["day_open"]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _break_am_1030_1115(st, t, pc):
    h = st["hhmm"][t]
    return (
        (1030 <= h <= 1115)
        and st["prev4_vol"][t] > 0
        and st["close"][t] > st["first55_high"]
        and st["close"][t] > st["cum_vwap"][t]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _break_30m_high(st, t, pc):
    h = st["hhmm"][t]
    return (
        (1000 <= h <= 1125)
        and st["prev4_vol"][t] > 0
        and st["close"][t] > st["first30_high"]
        and st["close"][t] > st["cum_vwap"][t]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _pm_confirm_1330_1435(st, t, pc):
    h = st["hhmm"][t]
    return (
        (1330 <= h <= 1435)
        and st["prev4_vol"][t] > 0
        and st["close"][t] > st["am_high"]
        and st["close"][t] > st["cum_vwap"][t]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _pm_turn_1345(st, t, pc):
    h = st["hhmm"][t]
    ref = pc if pc > 0 else st["day_open"]
    return (1335 <= h <= 1415) and st["close"][t] > ref and st["close"][t] > st["am_high"] and st["close"][t] > st["cum_vwap"][t]


def _tail_strong_1430_1445(st, t, pc):
    h = st["hhmm"][t]
    ref = pc if pc > 0 else st["day_open"]
    return (1430 <= h <= 1445) and ref > 0 and st["close"][t] >= st["day_high"][t] * 0.992 and st["close"][t] > st["cum_vwap"][t] and (st["close"][t] / ref - 1.0 >= 0.02)


def _tail_weakdip_1430_1445(st, t, pc):
    h = st["hhmm"][t]
    ref = pc if pc > 0 else st["day_open"]
    if not (1430 <= h <= 1445) or ref <= 0:
        return False
    r = st["close"][t] / ref - 1.0
    return -0.08 <= r <= -0.03


SUBNEW_5M_RULES = [
    ("Dip_AM_DropOpen25", _dip_open25),
    ("Dip_DeepRebound_8", _dip_deep_rebound),
    ("Dip_ReclaimVWAP_AM", _dip_reclaim_vwap_am),
    ("BreakAMHigh_1030_1115", _break_am_1030_1115),
    ("Break30mHigh_1000_1125", _break_30m_high),
    ("PM_Confirm_1330_1435", _pm_confirm_1330_1435),
    ("PM_TurnRed_1345", _pm_turn_1345),
    ("Tail_Strong_1430_1445", _tail_strong_1430_1445),
    ("Tail_WeakDip_1430_1445", _tail_weakdip_1430_1445),
]
