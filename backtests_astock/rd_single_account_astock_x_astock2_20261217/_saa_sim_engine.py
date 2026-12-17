#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_saa_sim_engine.py — Single-Account S6.1 x astock2 Joint Forward Simulator (M0..M4 & Scenarios 1..4)."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import _saa_data_lib as lib

# Empirical W1/W2/W3 3s/1m execution slippage parameters (250k RMB baseline, in bps)
SLIP_V252_OPEN_SELL_BPS = 45.0     # W1: 09:26 pre-bury -1.2% (-39.87bps) + 12.6% reject->cage (-47.53bps)
SLIP_V252_OPEN_BUY_DELAY_BPS = 5.6 # W3: 09:30:00->09:30:02 cage buy delay
SLIP_V252_INTRADAY_SELL_BPS = 16.5 # W1: -1.8% cage floor (-12.2 to -18.3bps)

SLIP_V253_URGENT_SELL_BPS = 29.12  # W1: 09:30:03 bid2 + 6s chase
SLIP_V253_URGENT_BUY_DELAY_BPS = 13.5 # W3: 4..5s weighted BUY_SWAP_INCREMENTAL=True delay + slice fee
SLIP_V253_INTRADAY_SELL_BPS = 8.5  # W1: bid1/bid2 + 6s intraday (-7.0 to -10.2bps)
SLIP_V253_TAIL_SELL_BPS = 8.76     # W1: 14:55 bid2 + 6s
SLIP_V253_TAIL_BUY_BPS = 10.0      # W3: 14:55 3s 5-level avg (+0.0 to +21.9bps)
SLIP_V253_BO_LINKED_SELL_BPS = 10.2
SLIP_V253_BO_SAMEBAR_CHASE_BPS = 30.0


def build_csi300_vec(cal: list[str], prev_all: dict[str, str], hs300_map: dict[str, float]) -> np.ndarray:
    c3 = np.zeros(len(cal), dtype=np.float64)
    for i, dt in enumerate(cal):
        p_dt = prev_all.get(dt, cal[i - 1] if i > 0 else "")
        if p_dt in hs300_map and dt in hs300_map and hs300_map[p_dt] > 0:
            c3[i] = hs300_map[dt] / hs300_map[p_dt] - 1.0
    return c3


def _5m_bar_px(
    m5_map: dict[tuple[str, str], dict[int, dict[str, float]]],
    sfc_map: dict[tuple[str, str], dict[str, Any]],
    c6: str,
    dt: str,
    hhmm: int,
) -> float | None:
    """Get raw bar close price at or right after hhmm, returned in adjusted (qfq-normalized) units."""
    sr = sfc_map.get((c6, dt))
    if not sr:
        return None
    qf = float(sr["qfq_factor"]) if sr["qfq_factor"] > 0 else 1.0
    bars = m5_map.get((c6, dt))
    if bars:
        keys = sorted(bars.keys())
        # match exact bar or next bar
        pick_h = None
        for h in keys:
            if h >= hhmm:
                pick_h = h
                break
        if pick_h is None:
            pick_h = keys[-1]
        px_raw = float(bars[pick_h]["close"])
        if px_raw > 0:
            return px_raw / qf
    # Fallback: linear interpolation between open and close if no 5m bar
    if hhmm <= 930:
        return float(sr["ao"]) if sr["ao"] > 0 else None
    if hhmm >= 1455:
        return float(sr["adj_close"]) if sr["adj_close"] > 0 else None
    return float(0.5 * (sr["ao"] + sr["adj_close"])) if (sr["ao"] > 0 and sr["adj_close"] > 0) else None


class Astock2Provider:
    """Causal day-by-day astock2 position & valuation provider."""

    def __init__(self, kind: str, ctx: dict[str, Any], cal: list[str], fee_bps: float = 80.0):
        self.kind = kind
        self.ctx = ctx
        self.cal = cal
        self.d2i = {d: i for i, d in enumerate(cal)}
        self.fee_rt = float(fee_bps) / 10000.0
        self.half_fee = self.fee_rt / 2.0
        self.sfc_map = ctx["sfc_map"]
        self.m5_map = ctx["m5_map"]
        self.tid_to_codes = ctx["tid_to_codes"]
        self.rd076_by_dt = ctx["rd076_by_dt"]
        self.prev_all = ctx["prev_all"]

        # Precompute signal index for RD068 / Core30
        self.rd068_entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.rd068_all_waves: list[dict[str, Any]] = []
        if kind in ("RD068_L54_Strict", "RD068_L54_Combo", "RD068_L53_Strict"):
            sch = "M0_L53_BASE" if kind == "RD068_L53_Strict" else "M1_15D_0935"
            wdf = ctx["w5a"][ctx["w5a"]["Scheme"] == sch].sort_values("EntryDate")
            for r in wdf.itertuples(index=False):
                ed = str(r.EntryDate)[:10]
                xd = str(r.ExitDate)[:10]
                if xd < cal[0] or ed > cal[-1]:
                    continue
                rec = {"code6": str(r.Code6).zfill(6), "name": str(r.Name), "entry_date": ed, "exit_date": xd, "branch": str(r.Branch)}
                self.rd068_entries[ed].append(rec)
                self.rd068_all_waves.append(rec)

        self.c30_entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if kind in ("Core30_MA5_Full", "Core30_MA5_2611"):
            c30 = ctx["c30_df"].sort_values(["buy_date", "score"], ascending=[True, False])
            if kind == "Core30_MA5_2611":
                c30 = c30[c30["buy_date"].astype(str).str[:10] >= "2026-11-01"]
            for r in c30.itertuples(index=False):
                bd = str(r.buy_date)[:10]
                if cal[0] <= bd <= cal[-1]:
                    self.c30_entries[bd].append({
                        "code6": str(r.code6).zfill(6), "name": str(r.name),
                        "buy_date": bd, "buy_hhmm": int(r.buy_hhmm),
                        "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
                        "score": float(r.score), "net_ret_080": float(r.net_ret_080),
                    })

    def _buyable_rd076_stocks(self, tid: str, dt: str, prev_d: str, hhmm: int) -> dict[str, dict[str, float]]:
        codes = self.tid_to_codes.get(tid, [])
        cands = []
        for c in codes:
            rb = self.sfc_map.get((c, dt))
            rs = self.sfc_map.get((c, prev_d))
            if not rb or not rs or rb["is_st"] or rb["ao"] <= 0 or rb["adj_close"] <= 0:
                continue
            if rb["is_yizi"] and rb["is_zt"]:
                continue
            if hhmm <= 925:
                if rb["open"] >= rb["zt_px"] - 0.005:
                    continue
                px_ent = float(rb["ao"])
            else:
                px_b = _5m_bar_px(self.m5_map, self.sfc_map, c, dt, hhmm)
                if px_b is None or px_b <= 0:
                    continue
                px_raw = px_b * rb["qfq_factor"]
                if px_raw >= rb["zt_px"] - 0.005 or px_raw <= rb["dt_px"] + 0.005:
                    continue
                px_ent = float(px_b)
            cands.append((float(rs["ret_20d"]), c, px_ent, float(rb["adj_close"])))
        if not cands:
            return {}
        if self.kind == "RD076_LeaderStock":
            cands.sort(key=lambda x: x[0], reverse=True)
            cands = cands[:1]
        w = 1.0 / len(cands)
        return {c: {"ent_px": px_e, "prev_px": ac, "weight": w} for _, c, px_e, ac in cands}

    def try_enter(self, dt: str, hhmm: int = 925, extra_buy_slip_bps: float = 0.0) -> tuple[dict[str, Any] | None, float]:
        prev_d = self.prev_all.get(dt, "")
        stocks: dict[str, dict[str, float]] = {}
        tid = ""
        planned_ed = ""

        if self.kind in ("RD076_TrackPool", "RD076_LeaderStock"):
            row76 = self.rd076_by_dt.get(prev_d)
            if not row76 or not row76.get("bullish"):
                return None, 1.0
            tid = str(row76["bullish"][0]["tid"])
            stocks = self._buyable_rd076_stocks(tid, dt, prev_d, hhmm)

        elif self.kind in ("RD068_L54_Strict", "RD068_L54_Combo", "RD068_L53_Strict"):
            picked = None
            if hhmm <= 925 and dt in self.rd068_entries:
                picked = self.rd068_entries[dt][0]
            elif self.kind == "RD068_L54_Combo":
                for w in self.rd068_all_waves:
                    if w["entry_date"] <= dt < w["exit_date"]:
                        picked = w
                        break
            if picked is not None:
                c = picked["code6"]
                rb = self.sfc_map.get((c, dt))
                if rb and (not rb["is_st"]) and rb["ao"] > 0 and rb["adj_close"] > 0 and not (rb["is_yizi"] and rb["is_zt"]):
                    if hhmm <= 925:
                        if rb["open"] < rb["zt_px"] - 0.005:
                            stocks = {c: {"ent_px": float(rb["ao"]), "prev_px": float(rb["adj_close"]), "weight": 1.0}}
                    else:
                        px_b = _5m_bar_px(self.m5_map, self.sfc_map, c, dt, hhmm)
                        if px_b is not None and px_b > 0:
                            px_raw = px_b * rb["qfq_factor"]
                            if rb["dt_px"] + 0.005 < px_raw < rb["zt_px"] - 0.005:
                                stocks = {c: {"ent_px": float(px_b), "prev_px": float(rb["adj_close"]), "weight": 1.0}}
                tid = picked["branch"]
                planned_ed = picked["exit_date"]

        elif self.kind in ("Core30_MA5_Full", "Core30_MA5_2611"):
            cands = [x for x in self.c30_entries.get(dt, []) if x["buy_hhmm"] >= hhmm]
            if cands:
                picked = cands[0]
                c = picked["code6"]
                rb = self.sfc_map.get((c, dt))
                px_b = _5m_bar_px(self.m5_map, self.sfc_map, c, dt, picked["buy_hhmm"])
                if rb and px_b and px_b > 0 and rb["adj_close"] > 0:
                    stocks = {c: {"ent_px": float(px_b), "prev_px": float(rb["adj_close"]), "weight": 1.0}}
                    tid = "Core30_MA5"
                    planned_ed = picked["exit_date"]

        if not stocks:
            return None, 1.0

        slip_m = 1.0 + extra_buy_slip_bps / 10000.0
        day_r = sum(v["weight"] * (v["prev_px"] / (v["ent_px"] * slip_m) - 1.0) for v in stocks.values())
        day_mult = (1.0 + day_r) * (1.0 - self.half_fee)
        pos = {
            "kind": self.kind, "tid": tid, "stocks": stocks,
            "entry_date": dt, "entry_hhmm": hhmm, "planned_exit_date": planned_ed,
            "hold_days": 1, "cum_net": day_mult, "peak_net": day_mult,
            "rep_code": next(iter(stocks.keys())),
        }
        return pos, float(day_mult)

    def check_natural_exit(self, pos: dict[str, Any], dt: str) -> bool:
        if self.kind in ("RD076_TrackPool", "RD076_LeaderStock"):
            prev_d = self.prev_all.get(dt, "")
            row76 = self.rd076_by_dt.get(prev_d) or {}
            avoid_tids = {a["tid"] for a in (row76.get("avoid") or [])}
            return (pos["tid"] in avoid_tids) or (pos["hold_days"] + 1 > 15)
        if pos["planned_exit_date"]:
            return dt >= pos["planned_exit_date"]
        return False

    def is_sellable_morning(self, pos: dict[str, Any], dt: str) -> tuple[bool, str]:
        if dt <= pos["entry_date"]:
            return False, "T0_CAN_USE_0"
        stocks = pos["stocks"]
        if len(stocks) == 1:
            c = pos["rep_code"]
            sr = self.sfc_map.get((c, dt))
            if not sr or sr["open"] <= 0 or (sr["is_yizi"] and sr["is_dt"]) or sr["open"] <= sr["dt_px"] + 1e-6:
                return False, "DT_LOCKED"
            return True, "OK"
        ok_cnt = 0
        for c in stocks:
            sr = self.sfc_map.get((c, dt))
            if sr and sr["open"] > 0 and not (sr["is_yizi"] and sr["is_dt"]) and sr["open"] > sr["dt_px"] + 1e-6:
                ok_cnt += 1
        return (ok_cnt > 0), ("OK" if ok_cnt > 0 else "DT_LOCKED")

    def get_morning_state(self, pos: dict[str, Any], dt: str) -> dict[str, Any]:
        prev_d = self.prev_all.get(dt, "")
        hd = int(pos["hold_days"])
        unr = float(pos["cum_net"]) - 1.0
        zt_hits = 0
        for c in pos["stocks"]:
            rs = self.sfc_map.get((c, prev_d))
            if rs and rs["is_zt"]:
                zt_hits += 1
        prev_zt = zt_hits >= max(1, int(math.ceil(len(pos["stocks"]) * 0.3)))
        strong_fresh = bool(prev_zt or (hd <= 2 and unr > -0.01))
        if prev_zt:
            sub = "Strong_PrevZT"
        elif hd <= 2 and unr > -0.01:
            sub = "Strong_D1_D2"
        elif unr <= 0.0:
            sub = "Mature_Loss"
        elif unr < 0.03:
            sub = "Mature_Flat"
        else:
            sub = "Mature_Gain"
        return {"hold_days": hd, "prev_is_zt": prev_zt, "unrealized_ret": unr, "strong_fresh": strong_fresh, "sub_tier": sub}

    def execute_sell(self, pos: dict[str, Any], dt: str, hhmm: int, slip_bps: float) -> tuple[bool, float, float]:
        if dt <= pos["entry_date"]:
            return False, 1.0, 0.0
        ex_ratios = []
        for c, info in pos["stocks"].items():
            sr = self.sfc_map.get((c, dt))
            if not sr or sr["ao"] <= 0:
                ex_ratios.append(info["weight"] * 1.0)
                continue
            if hhmm <= 925:
                if sr["is_yizi"] and sr["is_dt"] and len(pos["stocks"]) == 1:
                    return False, 1.0, 0.0
                px_base = float(sr["ao"])
            else:
                px_b = _5m_bar_px(self.m5_map, self.sfc_map, c, dt, hhmm)
                px_base = float(px_b) if (px_b and px_b > 0) else float(sr["ao"])
            dt_adj = float(sr["dt_px"]) / float(sr["qfq_factor"]) if sr["qfq_factor"] > 0 else float(sr["dt_px"])
            px_exec = max(dt_adj, px_base * (1.0 - slip_bps / 10000.0))
            ex_ratios.append(info["weight"] * (px_exec / info["prev_px"]))
        day_mult = float(sum(ex_ratios)) * (1.0 - self.half_fee)
        tot_net = float(pos["cum_net"]) * day_mult - 1.0
        return True, day_mult, tot_net

    def mark_to_market_day(self, pos: dict[str, Any], dt: str) -> float:
        r_sum = 0.0
        for c, info in pos["stocks"].items():
            sr = self.sfc_map.get((c, dt))
            if sr and sr["adj_close"] > 0:
                r_sum += info["weight"] * (sr["adj_close"] / info["prev_px"])
                info["prev_px"] = float(sr["adj_close"])
            else:
                r_sum += info["weight"]
        pos["hold_days"] += 1
        pos["cum_net"] *= float(r_sum)
        pos["peak_net"] = max(pos["peak_net"], pos["cum_net"])
        return float(r_sum)

    def measure_remaining_wave_ret(self, pos: dict[str, Any], start_dt: str, start_hhmm: int, slip_bps_exit_today: float) -> float:
        """Counterfactual: what remaining net return would `pos` earn from (start_dt, start_hhmm) to natural exit?"""
        idx0 = self.d2i.get(start_dt)
        if idx0 is None:
            return 0.0
        # Today's value at interruption time (gross before half_fee)
        sim_pos = {
            "kind": pos["kind"], "tid": pos["tid"], "planned_exit_date": pos["planned_exit_date"],
            "hold_days": pos["hold_days"], "cum_net": 1.0, "peak_net": 1.0,
            "stocks": {c: dict(v) for c, v in pos["stocks"].items()},
            "entry_date": pos["entry_date"], "rep_code": pos["rep_code"],
        }
        # Baseline notional at start_hhmm
        base_mults = []
        for c, info in sim_pos["stocks"].items():
            sr = self.sfc_map.get((c, start_dt))
            if not sr or sr["ao"] <= 0:
                base_mults.append((c, info["prev_px"]))
                continue
            if start_hhmm <= 925:
                px_b = float(sr["ao"])
            else:
                px_5 = _5m_bar_px(self.m5_map, self.sfc_map, c, start_dt, start_hhmm)
                px_b = float(px_5) if (px_5 and px_5 > 0) else float(sr["ao"])
            dt_adj = float(sr["dt_px"]) / float(sr["qfq_factor"]) if sr["qfq_factor"] > 0 else float(sr["dt_px"])
            px_sell_today = max(dt_adj, px_b * (1.0 - slip_bps_exit_today / 10000.0))
            base_mults.append((c, px_sell_today))

        # Re-normalize prev_px to today's counterfactual sell price (without paying today's sell fee since we compare keeping vs selling)
        # Specifically: if we KEEP pos from start_dt until natural exit, we grow from px_b_today (or close) to natural exit open minus half_fee,
        # whereas if we SELL today at px_sell_today, we get px_sell_today * (1 - half_fee).
        # Ratio = (natural_exit_proceeds_net / sell_today_proceeds_net) - 1.0
        for c, px_st in base_mults:
            sim_pos["stocks"][c]["prev_px"] = px_st
        # On start_dt, compound to close
        nav_keep = self.mark_to_market_day(sim_pos, start_dt)
        for k in range(idx0 + 1, len(self.cal)):
            dk = self.cal[k]
            if self.check_natural_exit(sim_pos, dk):
                ok_s, dm, _ = self.execute_sell(sim_pos, dk, 925, 0.0)
                if ok_s:
                    nav_keep *= dm
                break
            nav_keep *= self.mark_to_market_day(sim_pos, dk)
        else:
            # end of window MTM
            pass
        # Normalize against today's sell proceeds net of half_fee
        return float(nav_keep / (1.0 - self.half_fee) - 1.0)


def _eval_s61_bo_linked(
    bo_c: dict[str, Any],
    buy_d: str,
    warn_dist: float,
    req_above_open: bool,
    sfc_map: dict[tuple[str, str], dict[str, Any]],
    m5_map: dict[tuple[str, str], dict[int, dict[str, float]]],
) -> dict[str, Any]:
    """Exact 5m bar check for BREAKOUT linked swap."""
    bo_c6 = str(bo_c["code6"]).zfill(6)
    sid = str(bo_c["sid"])
    sr = sfc_map.get((bo_c6, buy_d))
    bars = m5_map.get((bo_c6, buy_d), {})
    bo_trig = not bool(bo_c.get("is_untrig", False))
    if not sr:
        return {"do_sell": bo_trig, "sell_hhmm": 935 if bo_trig else 0, "do_buy": bo_trig, "same_bar": True, "wasted": False}
    op, pc, zt = sr["open"], sr["pre_close"], sr["zt_px"]
    if sid == "s_1to2":
        trig_px, cancel_h = min(zt, max(lib.round2_half_up(op * 1.012), lib.round2_half_up(pc * 1.065))), 1130
    elif sid == "s_3to4":
        trig_px, cancel_h = min(zt, max(op, lib.round2_half_up(pc * 1.065))), 1030
    else:
        trig_px, cancel_h = min(zt, lib.round2_half_up(op * 1.015)), 1130

    warn_px = trig_px * (1.0 - warn_dist)
    t_warn, t_trig = None, None
    if bars and trig_px > 0:
        for h in sorted(bars.keys()):
            if h > cancel_h:
                break
            b = bars[h]
            if t_warn is None and b["high"] >= warn_px - 1e-6:
                if (not req_above_open) or (b["high"] >= op * 1.003 - 1e-6):
                    t_warn = h
            if t_trig is None and b["high"] >= trig_px - 1e-6:
                t_trig = h
    else:
        if bo_trig:
            t_warn = int(bo_c.get("buy_hhmm", 940))
            t_trig = t_warn

    if t_warn is None:
        return {"do_sell": False, "sell_hhmm": 0, "do_buy": False, "same_bar": False, "wasted": False}
    if not bo_trig:
        return {"do_sell": True, "sell_hhmm": int(t_warn), "do_buy": False, "same_bar": False, "wasted": True}
    same_bar = (t_trig is None) or (t_warn >= t_trig)
    return {"do_sell": True, "sell_hhmm": int(t_warn), "do_buy": True, "same_bar": same_bar, "wasted": False}


def canon_sid(r: dict[str, Any]) -> str:
    """Normalize Tier-2 synthetic sid ('tier2_fill') to canonical strategy ID ('s_abn12' / 's_duli_4b')."""
    s = str(r.get("sid", ""))
    st = str(r.get("strategy", ""))
    if s in ("tier2_fill", "Abn_1s", "Duli4b") or st in ("Abn_1s", "s_abn12", "Duli4b", "s_duli_4b"):
        if st in ("Duli4b", "s_duli_4b") or s == "Duli4b":
            return "s_duli_4b"
        if st in ("Abn_1s", "s_abn12") or s == "Abn_1s":
            return "s_abn12"
    return s


def _apply_slip_to_s61_entry(rec: dict[str, Any], extra_buy_bps: float) -> None:
    if abs(extra_buy_bps) < 1e-9 or not rec.get("mtm_segs"):
        return
    sc = 1.0 / (1.0 + extra_buy_bps / 10000.0)
    i0, m0 = rec["mtm_segs"][0]
    rec["mtm_segs"][0] = (i0, float(m0 * sc))
    rec["net_ret"] = float((1.0 + rec["net_ret"]) * sc - 1.0)


def _apply_slip_to_s61_exit(rec: dict[str, Any], extra_sell_bps: float) -> None:
    if abs(extra_sell_bps) < 1e-9 or not rec.get("mtm_segs"):
        return
    sc = 1.0 - extra_sell_bps / 10000.0
    il, ml = rec["mtm_segs"][-1]
    rec["mtm_segs"][-1] = (il, float(ml * sc))
    rec["net_ret"] = float((1.0 + rec["net_ret"]) * sc - 1.0)


def _is_d4b_precand_alive(
    d4b_list: list[dict[str, Any]],
    dt: str,
    hhmm: int,
    m5_map: dict[tuple[str, str], dict[int, dict[str, float]]],
    sfc_map: dict[tuple[str, str], dict[str, Any]],
) -> bool:
    """Strictly causal check at hhmm whether any duli_4b pre-candidate is still alive."""
    for pc in d4b_list:
        if not (pc["macro_ok"] and pc["a24_ok"]):
            continue
        if pc["open_pct"] >= 5.0:
            continue
        c6 = pc["code6"]
        sr = sfc_map.get((c6, dt))
        bars = m5_map.get((c6, dt), {})
        if sr and bars:
            pre_c = float(sr["pre_close"] or 0.0)
            hi_so_far = max((float(b["high"]) for h, b in bars.items() if h <= hhmm), default=float(sr["open"]))
            hi_pct = (hi_so_far / pre_c - 1.0) * 100.0 if pre_c > 0 else 0.0
            if hi_pct >= 9.5:
                continue
        return True
    return False


def run_joint_simulation(
    ctx: dict[str, Any],
    mode: str,
    a2_kind: str | None = None,
    cal: list[str] | None = None,
    use_perm_only: bool = False,
    fee_bps: float = 80.0,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run unified single-account forward simulation for M0/M1/M2/M3/M4.

    mode:
      - 'M0': pure S6.1 (cash when idle)
      - 'M1': pure astock2 (0 S6.1)
      - 'M2': blind interrupt (V25.2 09:26 pre-bury -1.2%, blind BO sell, -1.8% intraday cage, no d4b wait)
      - 'M3': blind interrupt + V25.3 mild execution + BO linked swap (<=1.0%)
      - 'M4': smart layered yield (policy-driven allowlist, strong protection, per-strat BO, d4b traffic light + 14:54 swap)
    """
    from _t2_yield_data import is_sellable_0925_universal, recompute_tier2_yield_0925, rescale_native_mtm
    from s5_tier2_uncond_yield_engine import make_tier2_aware_rank_fn
    from _gate5_engine_helper import (
        is_20cm_sellable_sfc, recompute_20cm_yield_0925_sfc,
        recompute_fangong_preempt_sfc, should_keep_strong_20cm_sfc,
    )

    pol = dict(policy or {})
    cal_use = list(cal) if cal is not None else list(ctx["cal_2y"])
    lo_dt, hi_dt = cal_use[0], cal_use[-1]
    T = len(cal_use)
    d2i_cal = {d: i for i, d in enumerate(cal_use)}
    prev_all = ctx["prev_all"]
    mkt_amt_t = ctx["mkt_amt_t"]
    zdjk_fn = ctx["zdjk_fn"]
    stk_map = ctx["stk_map"]
    sfc_map = ctx["sfc_map"]
    m5_map = ctx["m5_map"]
    d4b_precand = ctx["d4b_precand"]
    fee_rt = float(fee_bps) / 10000.0
    rank_fn = make_tier2_aware_rank_fn(ctx["rank_fn"])

    # Prepare S6.1 candidates
    if use_perm_only:
        s5_raw = pd.concat([ctx["v2_perm"], ctx["v3_perm"]], ignore_index=True)
        t2_raw = ctx["t2_abn_all"].copy()
    else:
        s5_raw = ctx["s5_2y"].copy()
        t2_raw = ctx["t2_2y"].copy()

    s5_sub = s5_raw[(s5_raw["buy_date"].astype(str).str[:10] >= lo_dt) & (s5_raw["buy_date"].astype(str).str[:10] <= hi_dt)].copy()
    s5_sub["is_tier2"] = False
    t2_sub = t2_raw[(t2_raw["buy_date"].astype(str).str[:10] >= lo_dt) & (t2_raw["buy_date"].astype(str).str[:10] <= hi_dt)].copy()
    t2_sub["is_tier2"] = True
    comb = pd.concat([s5_sub, t2_sub], ignore_index=True) if mode != "M1" else pd.DataFrame()

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not comb.empty:
        for r in comb.to_dict("records"):
            by_dt[str(r["buy_date"])[:10]].append(r)

    a2_prov = Astock2Provider(a2_kind, ctx, cal_use, fee_bps=fee_bps) if (mode != "M0" and a2_kind) else None
    c300 = build_csi300_vec(cal_use, prev_all, ctx["hs300_map"])

    day_mult = np.ones(T, dtype=np.float64)
    s6_taken: list[dict[str, Any]] = []
    a2_trades: list[dict[str, Any]] = []
    collision_logs: list[dict[str, Any]] = []
    d4b_wait_logs: list[dict[str, Any]] = []

    cur_s6: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0
    cur_a2: dict[str, Any] | None = None

    # Policy flags
    allow_open_sids: set[str] | None = pol.get("allow_open_sids")
    protect_strong_a2: bool = bool(pol.get("protect_strong_a2", False))
    protect_mode: str = str(pol.get("protect_mode") or ("strong_fresh" if protect_strong_a2 else "none"))
    strong_override_sids: set[str] = set(pol.get("strong_override_sids") or set())
    bo_rule_by_sid: dict[str, str] = dict(pol.get("bo_rule_by_sid") or {})
    use_d4b_traffic_light: bool = bool(pol.get("use_d4b_traffic_light", mode == "M4"))
    use_d4b_morning_gate: bool = bool(pol.get("use_d4b_morning_gate", False))
    use_d4b_1454_swap: bool = bool(pol.get("use_d4b_1454_swap", mode == "M4"))
    allow_intraday_a2: bool = bool(pol.get("allow_intraday_a2", True))

    def _s61_intraday_exit_extra_bps(rec: dict[str, Any]) -> float:
        eh = int(rec.get("exit_hhmm", 1500))
        if eh <= 925:
            # Forced 09:25 exit (weak open cut or yield): M2 pays -45bps vs open, M3/M4 pays -29.12 (urgent) or -19.2 (mild)
            return 15.0 if mode == "M2" else 0.0
        if 930 < eh < 1500:
            # Intraday 10:30 / 13:45 / 14:30 / 14:55 sell: M2 cage (-16.5bps) vs M3/M4 bid1/bid2 (-8.5bps) -> +8.0bps saving in M3/M4
            return (SLIP_V252_INTRADAY_SELL_BPS - SLIP_V253_INTRADAY_SELL_BPS) if mode == "M2" else 0.0
        return 0.0

    for i_t, dt in enumerate(cal_use):
        prev_td = prev_all.get(dt, cal_use[i_t - 1] if i_t > 0 else "")
        cands_raw: list[dict[str, Any]] = []
        for r in by_dt.get(dt, []):
            bh = int(r["buy_hhmm"])
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            zd_sig = sd if bh < 1450 else (prev_td if prev_td else sd)
            if dt >= "2025-01-01" and zdjk_fn(zd_sig, dt, str(r["code6"])):
                continue
            if str(r["sid"]) == "s_5ban" and float(mkt_amt_t.get(sd, 0.0)) >= 2.2:
                continue
            cands_raw.append(r)

        if cur_s6 is not None and cur_ed < dt:
            cur_s6 = None

        # --- Step A: M1 pure astock2 mode ---
        if mode == "M1":
            if cur_a2 is not None and a2_prov.check_natural_exit(cur_a2, dt):
                ok_s, dm, tot_r = a2_prov.execute_sell(cur_a2, dt, 925, 0.0)
                if ok_s:
                    day_mult[i_t] *= dm
                    a2_trades.append({
                        "engine": "astock2", "strategy": a2_kind, "code6": cur_a2["rep_code"],
                        "entry_date": cur_a2["entry_date"], "exit_date": dt, "entry_hhmm": cur_a2["entry_hhmm"],
                        "exit_hhmm": 925, "net_ret": tot_r, "was_yielded": False,
                    })
                    cur_a2 = None
            if cur_a2 is None:
                pos_new, dm_ent = a2_prov.try_enter(dt, 925)
                if pos_new is not None:
                    cur_a2 = pos_new
                    day_mult[i_t] *= dm_ent
            else:
                day_mult[i_t] *= a2_prov.mark_to_market_day(cur_a2, dt)
            continue

        # --- Step B: Check S6.1 internal yield if cur_s6 is held ---
        forced_no_buy_bo = False
        bo_chase_bps = 0.0
        force_bo_cand = None
        s6_exited_today_hhmm = 0

        if cur_s6 is not None and dt > cur_s6["buy_date"]:
            held_c6 = str(cur_s6["code6"]).zfill(6)
            held_sid = str(cur_s6["sid"])
            is_t2 = bool(cur_s6.get("is_tier2", False))
            is_fg = held_sid == "s_fangong"
            is_20 = (not is_t2) and (held_sid in lib.RANGLU_SIDS)

            if is_t2 or is_fg or is_20:
                if cur_ed < dt or (cur_ed == dt and cur_eh <= 925):
                    cur_s6 = None
                else:
                    if is_t2:
                        high_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and str(c["code6"]).zfill(6) != held_c6]
                    elif is_fg:
                        held_codes = set(str(cur_s6["code6"]).split("|"))
                        high_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and c["sid"] not in ({"s_fangong"} | lib.RANGLU_SIDS) and str(c["code6"]) not in held_codes]
                    else:
                        rk_cur = ctx["rank_fn"](cur_s6, dt, None)
                        high_cands = [c for c in cands_raw if (not bool(c.get("is_tier2", False))) and c["sid"] not in lib.RANGLU_SIDS and str(c["code6"]).zfill(6) != held_c6 and ctx["rank_fn"](c, dt, None)[:3] < rk_cur[:3]]

                    if high_cands:
                        high_cands.sort(key=lambda r: rank_fn(r, dt, None))
                        top_c = high_cands[0]
                        is_bo = (int(top_c.get("buy_hhmm", 925)) > 925 or bool(top_c.get("is_untrig", False))) and (str(top_c["sid"]) in lib.BREAKOUT_SIDS)
                        keep_zt = is_20 and ((not is_20cm_sellable_sfc(stk_map.get(held_c6), dt)) or should_keep_strong_20cm_sfc(stk_map.get(held_c6), dt))
                        if not keep_zt:
                            if is_bo and mode in ("M3", "M4"):
                                # Linked BO swap inside S6.1
                                ev = _eval_s61_bo_linked(top_c, dt, 0.010, True, sfc_map, m5_map)
                                if not ev["do_sell"]:
                                    forced_no_buy_bo = True
                                else:
                                    # Recompute held exit at ev["sell_hhmm"]
                                    shh = int(ev["sell_hhmm"])
                                    ok_y = False
                                    if is_fg:
                                        ok_y, nr, nsegs = recompute_fangong_preempt_sfc(stk_map, cur_s6, dt, max(925, shh), fee_rt, 15.0, cal_use)
                                    elif is_t2:
                                        ok_s, _ = is_sellable_0925_universal(stk_map.get(held_c6), dt)
                                        if ok_s:
                                            nr, nsegs = recompute_tier2_yield_0925(stk_map[held_c6], cur_s6, dt, fee_bps, 0.0, d2i_cal)
                                            ok_y = True
                                    else:
                                        nr, nsegs = recompute_20cm_yield_0925_sfc(stk_map[held_c6], cur_s6, dt, fee_rt, 0.0, d2i_cal)
                                        ok_y = True
                                    if ok_y and nsegs:
                                        px_b = _5m_bar_px(m5_map, sfc_map, held_c6, dt, shh) if ("|" not in held_c6) else None
                                        sr_h = sfc_map.get((held_c6, dt))
                                        ratio = (px_b * (1.0 - SLIP_V253_BO_LINKED_SELL_BPS / 10000.0) / sr_h["ao"]) if (px_b and sr_h and sr_h["ao"] > 0) else (1.0 - SLIP_V253_BO_LINKED_SELL_BPS / 10000.0)
                                        li, lm = nsegs[-1]
                                        nsegs[-1] = (li, float(lm * ratio))
                                        cur_s6["net_ret"] = float((1.0 + nr) * ratio - 1.0)
                                        cur_s6["mtm_segs"] = nsegs
                                        cur_s6["exit_date"], cur_s6["exit_hhmm"], cur_s6["was_yielded"] = dt, shh, True
                                        cur_s6, cur_ed, cur_eh = None, dt, shh - 1
                                        if not ev["do_buy"]:
                                            forced_no_buy_bo = True
                                        else:
                                            force_bo_cand = top_c
                                            bo_chase_bps = SLIP_V253_BO_SAMEBAR_CHASE_BPS if ev["same_bar"] else 0.0
                            else:
                                # Standard 09:25 yield
                                if is_fg:
                                    bh_new = int(top_c["buy_hhmm"])
                                    is_0925_k = (bh_new <= 925) or (str(top_c.get("tier", "")) in lib.T1_S_TIERS)
                                    eh_ex = 925 if is_0925_k else bh_new
                                    ok_s, nr, nsegs = recompute_fangong_preempt_sfc(stk_map, cur_s6, dt, eh_ex, fee_rt, 30.0, cal_use)
                                    if ok_s:
                                        cur_s6["net_ret"], cur_s6["mtm_segs"] = float(nr), nsegs
                                        cur_s6["exit_date"], cur_s6["exit_hhmm"] = dt, int(eh_ex)
                                        cur_s6, cur_ed, cur_eh = None, dt, (924 if is_0925_k else bh_new - 1)
                                elif is_t2:
                                    ok_s, _ = is_sellable_0925_universal(stk_map.get(held_c6), dt)
                                    if ok_s:
                                        preempt_s = 30.0 if mode == "M2" else 29.12
                                        nr, nsegs = recompute_tier2_yield_0925(stk_map[held_c6], cur_s6, dt, fee_bps, preempt_s, d2i_cal)
                                        cur_s6["net_ret"], cur_s6["mtm_segs"] = float(nr), nsegs
                                        cur_s6["exit_date"], cur_s6["exit_hhmm"], cur_s6["was_yielded"] = dt, 925, True
                                        cur_s6, cur_ed, cur_eh = None, dt, 924
                                else:
                                    if is_20cm_sellable_sfc(stk_map.get(held_c6), dt):
                                        preempt_s = 30.0 if mode == "M2" else 29.12
                                        nr, nsegs = recompute_20cm_yield_0925_sfc(stk_map[held_c6], cur_s6, dt, fee_rt, preempt_s, d2i_cal)
                                        cur_s6["net_ret"], cur_s6["mtm_segs"] = float(nr), nsegs
                                        cur_s6["exit_date"], cur_s6["exit_hhmm"], cur_s6["was_yielded"] = dt, 925, True
                                        cur_s6, cur_ed, cur_eh = None, dt, 924

        if cur_s6 is not None and cur_ed == dt and cur_eh <= 925:
            cur_s6 = None
        elif cur_s6 is not None and cur_ed == dt and cur_eh > 925:
            s6_exited_today_hhmm = int(cur_eh)

        # --- Step C: Handle held astock2 position (if any) ---
        a2_blocked_today = False
        a2_held_through_morning = False
        if cur_a2 is not None:
            if a2_prov.check_natural_exit(cur_a2, dt):
                ok_s, dm, tot_r = a2_prov.execute_sell(cur_a2, dt, 925, 0.0)
                if ok_s:
                    day_mult[i_t] *= dm
                    a2_trades.append({
                        "engine": "astock2", "strategy": a2_kind, "code6": cur_a2["rep_code"],
                        "entry_date": cur_a2["entry_date"], "exit_date": dt, "entry_hhmm": cur_a2["entry_hhmm"],
                        "exit_hhmm": 925, "net_ret": tot_r, "was_yielded": False,
                    })
                    cur_a2 = None
            if cur_a2 is not None:
                # Still mid-wave in astock2! Check T+0 can_use=0 rule
                if dt <= cur_a2["entry_date"]:
                    a2_blocked_today = True
                else:
                    a2_held_through_morning = True
                    # Morning S6.1 candidates (<1450) competing with cur_a2
                    morn_cands = [r for r in cands_raw if int(r["buy_hhmm"]) < 1450]
                    morn_cands.sort(key=lambda r: rank_fn(r, dt, None))
                    if morn_cands:
                        top_c = morn_cands[0]
                        sid_new = canon_sid(top_c)
                        is_bo = (int(top_c["buy_hhmm"]) > 925 or bool(top_c.get("is_untrig", False))) and (sid_new in lib.BREAKOUT_SIDS)
                        ok_sell_morn, _ = a2_prov.is_sellable_morning(cur_a2, dt)
                        a2_st = a2_prov.get_morning_state(cur_a2, dt)
                        should_yield = False
                        bo_mode_use = "blind"

                        if not ok_sell_morn:
                            should_yield = False
                        elif mode == "M2":
                            should_yield = True
                            bo_mode_use = "blind"
                        elif mode == "M3":
                            should_yield = True
                            bo_mode_use = "linked_10"
                        elif mode == "M4":
                            is_a2_prot = (
                                (protect_mode == "prev_zt" and bool(a2_st["prev_is_zt"]))
                                or (protect_mode == "strong_fresh" and bool(a2_st["strong_fresh"]))
                            )
                            if is_bo:
                                rule_bo = bo_rule_by_sid.get(sid_new, "linked_10")
                                if rule_bo != "no_yield":
                                    if (not is_a2_prot) or (sid_new in strong_override_sids):
                                        should_yield = True
                                        bo_mode_use = rule_bo
                            else:
                                # OPEN_DIRECT or BASKET
                                ok_allow = (allow_open_sids is None) or (sid_new in allow_open_sids)
                                if ok_allow:
                                    if (not is_a2_prot) or (sid_new in strong_override_sids):
                                        should_yield = True

                        if should_yield:
                            if is_bo and bo_mode_use != "blind":
                                wdist = 0.005 if bo_mode_use == "linked_05" else (0.0 if bo_mode_use == "linked_00" else 0.010)
                                ev = _eval_s61_bo_linked(top_c, dt, wdist, True, sfc_map, m5_map)
                                if ev["do_sell"]:
                                    ok_s, dm, tot_r = a2_prov.execute_sell(cur_a2, dt, ev["sell_hhmm"], SLIP_V253_BO_LINKED_SELL_BPS)
                                    if ok_s:
                                        day_mult[i_t] *= dm
                                        a2_trades.append({
                                            "engine": "astock2", "strategy": a2_kind, "code6": cur_a2["rep_code"],
                                            "entry_date": cur_a2["entry_date"], "exit_date": dt, "entry_hhmm": cur_a2["entry_hhmm"],
                                            "exit_hhmm": ev["sell_hhmm"], "net_ret": tot_r, "was_yielded": True,
                                        })
                                        cur_a2 = None
                                        a2_held_through_morning = False
                                        cur_ed, cur_eh = dt, int(ev["sell_hhmm"]) - 1
                                        if not ev["do_buy"]:
                                            forced_no_buy_bo = True
                                        else:
                                            force_bo_cand = top_c
                                            bo_chase_bps = SLIP_V253_BO_SAMEBAR_CHASE_BPS if ev["same_bar"] else 0.0
                                        collision_logs.append({"dt": dt, "type": "BO", "sid": sid_new, "mode": bo_mode_use, "wasted": int(ev["wasted"]), "a2_state": a2_st["sub_tier"]})
                                else:
                                    a2_blocked_today = True
                                    a2_held_through_morning = True
                            else:
                                # Blind BO (M2) or OPEN_DIRECT / BASKET
                                sell_bps = SLIP_V252_OPEN_SELL_BPS if mode == "M2" else SLIP_V253_URGENT_SELL_BPS
                                buy_delay_bps = SLIP_V252_OPEN_BUY_DELAY_BPS if mode == "M2" else SLIP_V253_URGENT_BUY_DELAY_BPS
                                ok_s, dm, tot_r = a2_prov.execute_sell(cur_a2, dt, 925, sell_bps)
                                if ok_s:
                                    day_mult[i_t] *= dm
                                    a2_trades.append({
                                        "engine": "astock2", "strategy": a2_kind, "code6": cur_a2["rep_code"],
                                        "entry_date": cur_a2["entry_date"], "exit_date": dt, "entry_hhmm": cur_a2["entry_hhmm"],
                                        "exit_hhmm": 925, "net_ret": tot_r, "was_yielded": True,
                                    })
                                    cur_a2 = None
                                    a2_held_through_morning = False
                                    cur_ed, cur_eh = dt, 924
                                    bo_chase_bps = buy_delay_bps
                                    if is_bo and bool(top_c.get("is_untrig", False)):
                                        forced_no_buy_bo = True
                                        collision_logs.append({"dt": dt, "type": "BO_BLIND_WASTED", "sid": sid_new, "wasted": 1, "a2_state": a2_st["sub_tier"]})
                                    else:
                                        collision_logs.append({"dt": dt, "type": "OPEN_SWAP", "sid": sid_new, "wasted": 0, "a2_state": a2_st["sub_tier"]})
                        else:
                            a2_blocked_today = True
                            a2_held_through_morning = True

        # --- Step D: S6.1 entry selection (if cur_a2 is None and slot free) ---
        d4b_cands_today = [r for r in cands_raw if canon_sid(r) == "s_duli_4b"]
        non_d4b_cands = [r for r in cands_raw if canon_sid(r) != "s_duli_4b"]

        if (cur_a2 is None) and (not a2_blocked_today) and (not forced_no_buy_bo) and (mode != "M1"):
            cands_sorted = sorted(non_d4b_cands, key=lambda r: rank_fn(r, dt, None))
            elig = [r for r in cands_sorted if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if force_bo_cand is not None and force_bo_cand in elig:
                ch = force_bo_cand
            elif elig:
                ch = elig[0]
            else:
                ch = None
            if ch is not None:
                if bool(ch.get("is_untrig", False)):
                    cur_s6, cur_ed, cur_eh = None, str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                else:
                    rec = dict(ch)
                    rec["was_yielded"] = False
                    nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                    rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                    if bo_chase_bps > 0:
                        _apply_slip_to_s61_entry(rec, bo_chase_bps)
                    ex_bps = _s61_intraday_exit_extra_bps(rec)
                    if ex_bps > 0:
                        _apply_slip_to_s61_exit(rec, ex_bps)
                    s6_taken.append(rec)
                    cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])
                    if ed_use == dt and cur_eh > 925:
                        s6_exited_today_hhmm = cur_eh

        # --- Step E: Intraday cash release / Empty morning / 14:55 Tail handling ---
        # Case E1: Holding cur_a2 untouched through morning -> Scenario 4 (14:54 swap into s_duli_4b) or MTM
        if cur_a2 is not None:
            can_tail_swap_a2 = (
                mode == "M4" and use_d4b_1454_swap and dt >= "2026-10-01"
                and dt > cur_a2["entry_date"] and d4b_cands_today
                and a2_held_through_morning
            )
            if can_tail_swap_a2:
                ok_s, dm, tot_r = a2_prov.execute_sell(cur_a2, dt, 1455, SLIP_V253_TAIL_SELL_BPS)
                if ok_s:
                    day_mult[i_t] *= dm
                    a2_trades.append({
                        "engine": "astock2", "strategy": a2_kind, "code6": cur_a2["rep_code"],
                        "entry_date": cur_a2["entry_date"], "exit_date": dt, "entry_hhmm": cur_a2["entry_hhmm"],
                        "exit_hhmm": 1455, "net_ret": tot_r, "was_yielded": True,
                    })
                    cur_a2 = None
                    ch4 = d4b_cands_today[0]
                    rec = dict(ch4)
                    rec["sid"] = "s_duli_4b"
                    rec["was_yielded"] = False
                    nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                    rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                    _apply_slip_to_s61_entry(rec, SLIP_V253_TAIL_BUY_BPS)
                    s6_taken.append(rec)
                    cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])
                else:
                    day_mult[i_t] *= a2_prov.mark_to_market_day(cur_a2, dt)
            else:
                day_mult[i_t] *= a2_prov.mark_to_market_day(cur_a2, dt)

        # Case E2: Account is empty after morning/intraday S6.1 resolution
        elif cur_s6 is None or (cur_ed == dt and cur_eh < 1500):
            # Determine earliest free time today
            free_hhmm = s6_exited_today_hhmm if s6_exited_today_hhmm > 0 else 925
            if cur_s6 is not None and cur_ed == dt and cur_eh < 1500:
                cur_s6 = None

            # Check if intraday exit or morning idle faces s_duli_4b pre-candidate (Scenario 3)
            has_d4b_pre = False
            if (not use_perm_only) and dt >= "2026-10-01" and free_hhmm < 1455:
                d4_list = d4b_precand.get(dt, [])
                has_d4b_pre = _is_d4b_precand_alive(d4_list, dt, free_hhmm, m5_map, sfc_map)

            if free_hhmm > 925 and free_hhmm < 1455:
                # Intraday S6.1 exit!
                if use_d4b_traffic_light and has_d4b_pre:
                    # Wait until 14:54 for s_duli_4b
                    if d4b_cands_today:
                        ch4 = d4b_cands_today[0]
                        rec = dict(ch4)
                        rec["sid"] = "s_duli_4b"
                        rec["was_yielded"] = False
                        nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                        rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                        s6_taken.append(rec)
                        cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])
                        d4b_wait_logs.append({"dt": dt, "free_hhmm": free_hhmm, "action": "WAIT_HIT_D4B", "code6": rec["code6"]})
                    elif a2_prov is not None and allow_intraday_a2:
                        pos_new, dm_ent = a2_prov.try_enter(dt, 1455)
                        if pos_new is not None:
                            cur_a2 = pos_new
                            day_mult[i_t] *= dm_ent
                        d4b_wait_logs.append({"dt": dt, "free_hhmm": free_hhmm, "action": "WAIT_MISS_BUY_A2_1455"})
                else:
                    # No pre-candidate OR M2/M3 immediate astock2 entry
                    pos_new = None
                    if a2_prov is not None and allow_intraday_a2:
                        pos_new, dm_ent = a2_prov.try_enter(dt, free_hhmm)
                        if pos_new is not None:
                            cur_a2 = pos_new
                            day_mult[i_t] *= dm_ent
                    if (pos_new is None) and d4b_cands_today:
                        ch4 = d4b_cands_today[0]
                        rec = dict(ch4)
                        rec["sid"] = "s_duli_4b"
                        rec["was_yielded"] = False
                        nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                        rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                        s6_taken.append(rec)
                        cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])
            else:
                # Morning empty (free_hhmm == 925) or 14:55 exit
                if free_hhmm == 925 and a2_prov is not None:
                    if use_d4b_morning_gate and has_d4b_pre:
                        if d4b_cands_today:
                            ch4 = d4b_cands_today[0]
                            rec = dict(ch4)
                            rec["sid"] = "s_duli_4b"
                            rec["was_yielded"] = False
                            nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                            rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                            s6_taken.append(rec)
                            cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])
                            d4b_wait_logs.append({"dt": dt, "free_hhmm": 925, "action": "MORN_WAIT_HIT_D4B", "code6": rec["code6"]})
                        else:
                            pos_new, dm_ent = a2_prov.try_enter(dt, 1455)
                            if pos_new is not None:
                                cur_a2 = pos_new
                                day_mult[i_t] *= dm_ent
                            d4b_wait_logs.append({"dt": dt, "free_hhmm": 925, "action": "MORN_WAIT_MISS_BUY_A2_1455"})
                    else:
                        pos_new, dm_ent = a2_prov.try_enter(dt, 925)
                        if pos_new is not None:
                            cur_a2 = pos_new
                            day_mult[i_t] *= dm_ent
                        elif d4b_cands_today and (not cur_ed or dt > cur_ed or (dt == cur_ed and 1455 > cur_eh)):
                            ch4 = d4b_cands_today[0]
                            rec = dict(ch4)
                            rec["sid"] = "s_duli_4b"
                            rec["was_yielded"] = False
                            nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                            rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                            s6_taken.append(rec)
                            cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])
                elif mode == "M0" and d4b_cands_today and (not cur_ed or dt > cur_ed or (dt == cur_ed and 1455 > cur_eh)):
                    ch4 = d4b_cands_today[0]
                    rec = dict(ch4)
                    rec["sid"] = "s_duli_4b"
                    rec["was_yielded"] = False
                    nr, segs, ed_use = rescale_native_mtm(rec, d2i_cal, fee_bps, hi_dt)
                    rec["net_ret"], rec["mtm_segs"], rec["exit_date"] = float(nr), segs, ed_use
                    s6_taken.append(rec)
                    cur_s6, cur_ed, cur_eh = rec, ed_use, int(rec["exit_hhmm"])

    # Fold S6.1 MTM segments into day_mult
    all_trades_log: list[dict[str, Any]] = list(a2_trades)
    for rec in s6_taken:
        for idx_s, m in rec["mtm_segs"]:
            if 0 <= idx_s < T:
                day_mult[idx_s] *= float(m)
        all_trades_log.append({
            "engine": "S6.1", "strategy": canon_sid(rec), "code6": str(rec["code6"]).zfill(6),
            "name": str(rec.get("name", "")), "entry_date": str(rec["buy_date"])[:10],
            "exit_date": str(rec["exit_date"])[:10], "entry_hhmm": int(rec["buy_hhmm"]),
            "exit_hhmm": int(rec["exit_hhmm"]), "net_ret": float(rec["net_ret"]),
            "was_yielded": bool(rec.get("was_yielded", False)),
        })
    # Also close out open cur_a2 at hi_dt if still held
    if cur_a2 is not None:
        a2_trades.append({
            "engine": "astock2", "strategy": a2_kind, "code6": cur_a2["rep_code"],
            "entry_date": cur_a2["entry_date"], "exit_date": hi_dt, "entry_hhmm": cur_a2["entry_hhmm"],
            "exit_hhmm": 1500, "net_ret": float(cur_a2["cum_net"] - 1.0), "was_yielded": False,
        })
        all_trades_log.append(a2_trades[-1])

    dr = day_mult - 1.0
    trade_rets = [t["net_ret"] for t in all_trades_log]
    stats = lib.compute_d15_stats(cal_use, dr, c300, trade_rets, lo_dt, hi_dt)
    return {
        "cal": cal_use, "dr": dr, "c300": c300, "stats": stats,
        "s6_taken": s6_taken, "a2_trades": a2_trades, "all_trades": all_trades_log,
        "collision_logs": collision_logs, "d4b_wait_logs": d4b_wait_logs,
    }
