#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: 5-level limit-order-book sell simulator across 2,839 stock-days."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_sell_slippage_tick_20261217"


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def calc_cage_min(bench: float, dt_px: float) -> float:
    if bench <= 0.0:
        return max(0.01, round2(dt_px))
    c_raw = min(bench * 0.98, bench - 0.10)
    return max(0.01, max(round2(dt_px), round2(c_raw)))


def calc_qmt_cage_sell_px(bench: float, dt_px: float) -> float:
    if bench <= 0.0:
        return max(0.01, round2(dt_px))
    px = round2(min(bench * 0.982, bench - 0.08))
    return max(0.01, max(round2(dt_px), px))


def _bench_from_tick(bid1: float, ask1: float, last: float, open_px: float) -> float:
    if bid1 > 0.0:
        return bid1
    if ask1 > 0.0:
        return ask1
    if last > 0.0:
        return last
    return open_px


def _is_sealed_dt(bid1: float, bidv1: float, last: float, dt_px: float) -> bool:
    if dt_px <= 0.0 or last <= 0.0:
        return False
    return (last <= dt_px + 0.005) and (bid1 <= 0.0 or bidv1 <= 0.0)


class StockDayBook:
    __slots__ = (
        "c6", "trade_date", "is_20cm", "is_star", "pre_close", "open_px", "dt_px", "zt_px",
        "open_pct", "open_bucket", "strat_group", "prev_amt_yi", "prev_streak",
        "is_open_zt", "is_open_dt", "bid1_wan_925",
        "pre_bid", "pre_bidv", "pre_open",
        "sec", "last", "high", "low", "vol", "bid", "bidv", "ask", "askv",
        "tail_dt_locked", "tail_last",
    )

    def __init__(self, meta_row, pre_row, am_df: pd.DataFrame, tail_dt_locked: bool, tail_last: float):
        self.c6 = str(meta_row.c6)
        self.trade_date = str(meta_row.trade_date)
        self.is_20cm = bool(meta_row.is_20cm)
        self.is_star = self.c6.startswith(("688", "689"))
        self.pre_close = float(meta_row.pre_close)
        self.open_px = float(meta_row.open)
        self.dt_px = float(meta_row.dt_px)
        self.zt_px = float(meta_row.zt_px)
        self.open_pct = float(meta_row.open_pct)
        self.open_bucket = str(meta_row.open_bucket)
        self.strat_group = str(meta_row.strat_group)
        self.prev_amt_yi = float(meta_row.prev_amt_yi) if np.isfinite(meta_row.prev_amt_yi) else 0.0
        self.prev_streak = int(meta_row.prev_streak) if np.isfinite(meta_row.prev_streak) else 0
        self.is_open_zt = bool(meta_row.is_open_zt)
        self.is_open_dt = bool(meta_row.is_open_dt)
        self.tail_dt_locked = tail_dt_locked
        self.tail_last = tail_last

        if pre_row is not None:
            self.pre_bid = np.array([pre_row[f"bid{k}"] for k in range(1, 6)], dtype=float)
            self.pre_bidv = np.array([pre_row[f"bidv{k}"] for k in range(1, 6)], dtype=float)
            self.pre_open = float(pre_row["open"])
            self.bid1_wan_925 = float(pre_row["bid1"] * pre_row["bidv1"] * 100.0 / 10000.0)
        else:
            self.pre_bid = np.zeros(5, dtype=float)
            self.pre_bidv = np.zeros(5, dtype=float)
            self.pre_open = self.open_px
            self.bid1_wan_925 = 0.0

        self.sec = am_df["sec"].to_numpy(dtype=int)
        self.last = am_df["last"].to_numpy(dtype=float)
        self.high = am_df["high"].to_numpy(dtype=float)
        self.low = am_df["low"].to_numpy(dtype=float)
        self.vol = am_df["volume"].to_numpy(dtype=float)
        self.bid = am_df[[f"bid{k}" for k in range(1, 6)]].to_numpy(dtype=float)
        self.bidv = am_df[[f"bidv{k}" for k in range(1, 6)]].to_numpy(dtype=float)
        self.ask = am_df[[f"ask{k}" for k in range(1, 6)]].to_numpy(dtype=float)
        self.askv = am_df[[f"askv{k}" for k in range(1, 6)]].to_numpy(dtype=float)


def _match_marketable(rem_lots: float, lim_px: float, bid_row: np.ndarray, bidv_row: np.ndarray) -> tuple[float, float, float]:
    """Consume bid1..bid5 >= lim_px. Returns (filled_lots, filled_amt_yuan, rem_lots)."""
    filled_lots = 0.0
    filled_amt = 0.0
    for m in range(5):
        bp = bid_row[m]
        bv = bidv_row[m]
        if bp <= 0.0 or bv <= 0.0 or bp < lim_px - 1e-9:
            break
        take = min(rem_lots, bv)
        filled_lots += take
        filled_amt += take * 100.0 * bp
        rem_lots -= take
        if rem_lots <= 1e-9:
            rem_lots = 0.0
            break
    return filled_lots, filled_amt, rem_lots


def _price_for_mode(mode: str, book: StockDayBook, idx: int) -> float:
    b_row = book.bid[idx]
    a_row = book.ask[idx]
    last = book.last[idx]
    b1 = b_row[0]
    a1 = a_row[0]
    bench = _bench_from_tick(b1, a1, last, book.open_px)
    dt_px = book.dt_px
    cage = calc_qmt_cage_sell_px(bench, dt_px)

    if mode == "cage":
        return cage
    if mode == "bid1":
        px = b1 if b1 > 0.0 else cage
    elif mode == "bid2":
        px = b_row[1] if b_row[1] > 0.0 else (b1 if b1 > 0.0 else cage)
    elif mode == "bid3":
        px = b_row[2] if b_row[2] > 0.0 else (b_row[1] if b_row[1] > 0.0 else (b1 if b1 > 0.0 else cage))
    elif mode == "bid5":
        # deepest non-zero bid up to level 5
        px = 0.0
        for m in range(4, -1, -1):
            if b_row[m] > 0.0:
                px = b_row[m]
                break
        if px <= 0.0:
            px = cage
    elif mode == "ask1":
        px = a1 if a1 > 0.0 else (b1 if b1 > 0.0 else last)
    elif mode == "last":
        px = last if last > 0.0 else (b1 if b1 > 0.0 else cage)
    elif mode == "max_b1_o996":
        p_b1 = b1 if b1 > 0.0 else cage
        px = max(p_b1, round2(book.open_px * 0.996))
    elif mode == "max_b1_o998":
        p_b1 = b1 if b1 > 0.0 else cage
        px = max(p_b1, round2(book.open_px * 0.998))
    elif mode.startswith("open_"):
        mult = float(mode.split("_")[1])
        px = round2(book.open_px * mult)
    else:
        px = cage
    # Never price below dt_px or above zt_px
    px = max(round2(dt_px), round2(px))
    if book.zt_px > 0.0:
        px = min(round2(book.zt_px), px)
    return px


def simulate_slice(
    book: StockDayBook,
    target_lots: float,
    start_sec: int,
    steps: list[tuple[str, int]],
    is_prebury: bool = False,
    pre_mult: float = 0.988,
    pre_use_925_book: bool = False,
    latency_ticks: int = 0,
) -> dict:
    """
    Simulate selling target_lots for one slice.
    steps: list of (price_mode, hold_sec_before_next). Last step holds until end (or chases cage every 12s).
    """
    n_ticks = len(book.sec)
    if n_ticks == 0 or target_lots <= 0.0:
        return {"filled_lots": 0.0, "filled_amt": 0.0, "fill_sec": np.nan, "cage57": 0, "dt_locked": False}

    rem_lots = float(target_lots)
    tot_amt = 0.0
    tot_filled = 0.0
    cage57 = 0
    last_fill_sec = np.nan

    # Find start index
    if is_prebury:
        idx = 0
        # Open reference for prebury: if 09:25 open == 0 fallback to t0 open
        ref_open = book.pre_open if book.pre_open > 0.0 else book.open_px
        lim_px = max(round2(book.dt_px), round2(ref_open * pre_mult))
        if book.zt_px > 0.0:
            lim_px = min(round2(book.zt_px), lim_px)

        # Check 09:30:00 cage against t0 benchmark
        bench0 = _bench_from_tick(book.bid[0, 0], book.ask[0, 0], book.last[0], book.open_px)
        cage_min0 = calc_cage_min(bench0, book.dt_px)
        if _is_sealed_dt(book.bid[0, 0], book.bidv[0, 0], book.last[0], book.dt_px):
            # DtDefer: wait until opens
            active = False
            step_idx = 0
            order_start_sec = book.sec[0]
            q_ahead = 0.0
            thaw_wait = False
        elif lim_px < cage_min0 - 1e-9:
            # 57 cage reject on 09:30:00 release -> retry at next tick using live cage/next step
            cage57 += 1
            active = False
            thaw_wait = True
            step_idx = 1 if len(steps) > 1 else 0
            order_start_sec = book.sec[0]
            q_ahead = 0.0
        else:
            # Optionally match 09:25 leftover book first (sensitivity mode)
            if pre_use_925_book and np.any(book.pre_bid > 0):
                fl, fa, rem_lots = _match_marketable(rem_lots, lim_px, book.pre_bid, book.pre_bidv)
                if fl > 0.0:
                    tot_filled += fl
                    tot_amt += fa
                    last_fill_sec = float(book.sec[0])
            # Match against t0 continuous book
            if rem_lots > 0.0:
                fl, fa, rem_lots = _match_marketable(rem_lots, lim_px, book.bid[0], book.bidv[0])
                if fl > 0.0:
                    tot_filled += fl
                    tot_amt += fa
                    last_fill_sec = float(book.sec[0])
            if rem_lots <= 0.0:
                return {"filled_lots": tot_filled, "filled_amt": tot_amt, "fill_sec": last_fill_sec, "cage57": cage57, "dt_locked": False}
            active = True
            thaw_wait = False
            step_idx = 0
            order_start_sec = book.sec[0]
            q_ahead = book.askv[0, 0] if abs(lim_px - book.ask[0, 0]) < 1e-9 else 0.0
        cur_idx = 1
    else:
        pos_arr = np.searchsorted(book.sec, start_sec, side="left")
        if pos_arr >= n_ticks:
            pos_arr = n_ticks - 1
        cur_idx = int(pos_arr)
        active = False
        thaw_wait = False
        step_idx = 0
        lim_px = 0.0
        order_start_sec = book.sec[cur_idx]
        q_ahead = 0.0

    pending_submit_px = None  # used when latency_ticks == 1

    while cur_idx < n_ticks and rem_lots > 0.0:
        t_sec = int(book.sec[cur_idx])
        b_row = book.bid[cur_idx]
        bv_row = book.bidv[cur_idx]
        a_row = book.ask[cur_idx]
        av_row = book.askv[cur_idx]
        last = book.last[cur_idx]
        sealed_dt = _is_sealed_dt(b_row[0], bv_row[0], last, book.dt_px)

        if thaw_wait:
            # 1-tick cancel/reject thaw finished; ready to place at next step
            thaw_wait = False
            active = False

        # If latency_ticks==1 and an order was decided at prev tick, execute it now on cur_idx book
        if pending_submit_px is not None:
            cand_px = pending_submit_px
            pending_submit_px = None
            if sealed_dt:
                cur_idx += 1
                continue
            bench = _bench_from_tick(b_row[0], a_row[0], last, book.open_px)
            cmin = calc_cage_min(bench, book.dt_px)
            if cand_px < cmin - 1e-9:
                cage57 += 1
                thaw_wait = True
                if step_idx < len(steps) - 1:
                    step_idx += 1
                cur_idx += 1
                continue
            lim_px = cand_px
            fl, fa, rem_lots = _match_marketable(rem_lots, lim_px, b_row, bv_row)
            if fl > 0.0:
                tot_filled += fl
                tot_amt += fa
                last_fill_sec = float(t_sec)
            if rem_lots <= 0.0:
                break
            active = True
            order_start_sec = t_sec
            q_ahead = av_row[0] if abs(lim_px - a_row[0]) < 1e-9 else 0.0
            cur_idx += 1
            continue

        if not active:
            if sealed_dt:
                cur_idx += 1
                continue
            mode, _ = steps[min(step_idx, len(steps) - 1)]
            if cage57 > 0 and mode.startswith("open_"):
                mode = "cage"
            cand_px = _price_for_mode(mode, book, cur_idx)
            if latency_ticks > 0:
                pending_submit_px = cand_px
                cur_idx += 1
                continue
            bench = _bench_from_tick(b_row[0], a_row[0], last, book.open_px)
            cmin = calc_cage_min(bench, book.dt_px)
            if cand_px < cmin - 1e-9:
                cage57 += 1
                thaw_wait = True
                if step_idx < len(steps) - 1:
                    step_idx += 1
                cur_idx += 1
                continue
            lim_px = cand_px
            fl, fa, rem_lots = _match_marketable(rem_lots, lim_px, b_row, bv_row)
            if fl > 0.0:
                tot_filled += fl
                tot_amt += fa
                last_fill_sec = float(t_sec)
            if rem_lots <= 0.0:
                break
            active = True
            order_start_sec = t_sec
            q_ahead = av_row[0] if abs(lim_px - a_row[0]) < 1e-9 else 0.0
            cur_idx += 1
            continue

        # Order is active and resting at lim_px: evaluate passive fill on tick cur_idx
        if not sealed_dt:
            dvol = max(0.0, book.vol[cur_idx] - book.vol[cur_idx - 1]) if cur_idx > 0 else 0.0
            new_high = (book.high[cur_idx] > book.high[cur_idx - 1]) if cur_idx > 0 else False

            if b_row[0] >= lim_px + 0.01 - 1e-9:
                # Book crossed above lim_px -> full fill at lim_px
                tot_filled += rem_lots
                tot_amt += rem_lots * 100.0 * lim_px
                rem_lots = 0.0
                last_fill_sec = float(t_sec)
                break
            elif b_row[0] >= lim_px - 1e-9:
                # Marketable against standing bid levels >= lim_px
                fl, fa, rem_lots = _match_marketable(rem_lots, lim_px, b_row, bv_row)
                if fl > 0.0:
                    tot_filled += fl
                    tot_amt += fa
                    last_fill_sec = float(t_sec)
                if rem_lots <= 0.0:
                    break
            elif (new_high and book.high[cur_idx] >= lim_px + 0.01 - 1e-9) or (last >= lim_px + 0.01 - 1e-9 and dvol > 0.0):
                tot_filled += rem_lots
                tot_amt += rem_lots * 100.0 * lim_px
                rem_lots = 0.0
                last_fill_sec = float(t_sec)
                break
            elif last >= lim_px - 1e-9 and dvol > 0.0:
                if dvol > q_ahead:
                    avail_dvol = 0.5 * (dvol - q_ahead)
                    take = min(rem_lots, avail_dvol)
                    if take > 0.0:
                        tot_filled += take
                        tot_amt += take * 100.0 * lim_px
                        rem_lots -= take
                        last_fill_sec = float(t_sec)
                    q_ahead = 0.0
                    if rem_lots <= 1e-9:
                        rem_lots = 0.0
                        break
                else:
                    q_ahead = max(0.0, q_ahead - 0.5 * dvol)

        # Check chase timeout
        _, hold_sec = steps[min(step_idx, len(steps) - 1)]
        if hold_sec > 0 and (t_sec - order_start_sec) >= hold_sec:
            # Cancel current order (takes 1 tick thaw), advance step
            if step_idx < len(steps) - 1:
                step_idx += 1
            active = False
            thaw_wait = True
        cur_idx += 1

    dt_locked = False
    if rem_lots > 1e-9:
        last_b1 = book.bid[-1, 0]
        last_bv1 = book.bidv[-1, 0]
        last_px = book.last[-1]
        if _is_sealed_dt(last_b1, last_bv1, last_px, book.dt_px) and book.tail_dt_locked:
            dt_locked = True
            # Mark-to-market at dt_px for downside accounting
            tot_amt += rem_lots * 100.0 * book.dt_px
            tot_filled += rem_lots
            rem_lots = 0.0
        else:
            # Fallback exit at end of 09:45 window at bid1/last/dt_px
            fb_px = last_b1 if last_b1 > 0.0 else (last_px if last_px > 0.0 else book.dt_px)
            tot_amt += rem_lots * 100.0 * fb_px
            tot_filled += rem_lots
            rem_lots = 0.0
            last_fill_sec = float(book.sec[-1])

    return {
        "filled_lots": tot_filled,
        "filled_amt": tot_amt,
        "fill_sec": last_fill_sec,
        "cage57": cage57,
        "dt_locked": dt_locked,
    }


def simulate_strategy(book: StockDayBook, capital_yuan: float, strat_cfg: dict, latency_ticks: int = 0) -> dict:
    min_sh = 200 if book.is_star else 100
    shares = max(min_sh, int(capital_yuan / book.open_px / 100.0) * 100)
    tot_lots = shares / 100.0

    # Adaptive router if configured
    cfg = strat_cfg
    if cfg.get("kind") == "adaptive":
        op = book.open_pct
        if op < -4.0:
            cfg = cfg["deep"]
        elif op < -1.0:
            cfg = cfg["weak"]
        else:
            cfg = cfg["flat_red"]
    elif cfg.get("kind") == "adaptive_obs925":
        op = book.open_pct
        if op < -4.0:
            cfg = cfg["deep"]
        elif op < -1.0:
            cfg = cfg["weak"]
        elif book.bid1_wan_925 < 10.0:
            cfg = cfg["thin_flat_red"]
        else:
            cfg = cfg["thick_flat_red"]

    slices = cfg.get("slices")
    if not slices:
        res = simulate_slice(
            book, tot_lots,
            start_sec=cfg.get("start_sec", 0),
            steps=cfg["steps"],
            is_prebury=cfg.get("is_prebury", False),
            pre_mult=cfg.get("pre_mult", 0.988),
            pre_use_925_book=cfg.get("pre_use_925_book", False),
            latency_ticks=latency_ticks,
        )
        avg_px = res["filled_amt"] / (res["filled_lots"] * 100.0)
        slip_bps = (avg_px / book.open_px - 1.0) * 10000.0
        fill_sec = res["fill_sec"] if np.isfinite(res["fill_sec"]) else 900.0
        return {
            "slip_bps": slip_bps,
            "fill_sec": fill_sec,
            "submit_to_fill_sec": max(0.0, fill_sec - cfg.get("start_sec", 0)),
            "cage57": int(res["cage57"] > 0),
            "dt_locked": bool(res["dt_locked"]),
            "full_in_window": (not res["dt_locked"]) and (fill_sec < 890.0),
        }
    else:
        n_sl = len(slices)
        base_lots = math.floor(tot_lots / n_sl)
        rem = tot_lots - base_lots * n_sl
        tot_amt = 0.0
        tot_f = 0.0
        max_sec = 0.0
        any_57 = 0
        any_dt = False
        for i, sl_sec in enumerate(slices):
            l_i = base_lots + (rem if i == n_sl - 1 else 0.0)
            if l_i <= 0.0:
                continue
            r = simulate_slice(
                book, l_i, start_sec=sl_sec, steps=cfg["steps"],
                is_prebury=False, latency_ticks=latency_ticks,
            )
            tot_amt += r["filled_amt"]
            tot_f += r["filled_lots"]
            if np.isfinite(r["fill_sec"]):
                max_sec = max(max_sec, float(r["fill_sec"]))
            any_57 += r["cage57"]
            any_dt = any_dt or r["dt_locked"]
        avg_px = tot_amt / (tot_f * 100.0)
        slip_bps = (avg_px / book.open_px - 1.0) * 10000.0
        return {
            "slip_bps": slip_bps,
            "fill_sec": max_sec,
            "submit_to_fill_sec": max(0.0, max_sec - slices[0]),
            "cage57": int(any_57 > 0),
            "dt_locked": any_dt,
            "full_in_window": (not any_dt) and (max_sec < 890.0),
        }


def build_strategy_catalog() -> dict[str, dict]:
    cat = {
        # 1. V25.2 Baselines
        "B0_pre988": {"is_prebury": True, "pre_mult": 0.988, "start_sec": 0, "steps": [("open_0.988", 12), ("cage", 12)]},
        "B0_pre988_925bk": {"is_prebury": True, "pre_mult": 0.988, "pre_use_925_book": True, "start_sec": 0, "steps": [("open_0.988", 12), ("cage", 12)]},
        "B1_pre982": {"is_prebury": True, "pre_mult": 0.982, "start_sec": 0, "steps": [("open_0.982", 12), ("cage", 12)]},
        "B2_093000_cage": {"start_sec": 0, "steps": [("cage", 12)]},

        # 2. Pure Timing Scan (using cage vs bid1->bid2->bid5->cage)
        "T0_093000_b1step": {"start_sec": 0, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},
        "T1_093003_b1step": {"start_sec": 3, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},
        "T2_093006_b1step": {"start_sec": 6, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},
        "T3_093009_b1step": {"start_sec": 9, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},
        "T4_093015_b1step": {"start_sec": 15, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},
        "T5_093030_b1step": {"start_sec": 30, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},
        "T6_093100_b1step": {"start_sec": 60, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]},

        "T1_093003_cage": {"start_sec": 3, "steps": [("cage", 12)]},
        "T2_093006_cage": {"start_sec": 6, "steps": [("cage", 12)]},
        "T4_093015_cage": {"start_sec": 15, "steps": [("cage", 12)]},
        "T6_093100_cage": {"start_sec": 60, "steps": [("cage", 12)]},

        # 3. Pre-bury Tight Price + Fast Chase
        "P_pre1000_c3": {"is_prebury": True, "pre_mult": 1.000, "start_sec": 0, "steps": [("open_1.000", 3), ("bid1", 3), ("bid2", 3), ("cage", 12)]},
        "P_pre997_c3": {"is_prebury": True, "pre_mult": 0.997, "start_sec": 0, "steps": [("open_0.997", 3), ("bid1", 3), ("bid2", 3), ("cage", 12)]},
        "P_pre997_c6": {"is_prebury": True, "pre_mult": 0.997, "start_sec": 0, "steps": [("open_0.997", 6), ("bid1", 3), ("bid2", 3), ("cage", 12)]},
        "P_pre995_c3": {"is_prebury": True, "pre_mult": 0.995, "start_sec": 0, "steps": [("open_0.995", 3), ("bid1", 3), ("bid2", 3), ("cage", 12)]},
        "P_pre995_c6": {"is_prebury": True, "pre_mult": 0.995, "start_sec": 0, "steps": [("open_0.995", 6), ("bid1", 3), ("bid2", 3), ("cage", 12)]},

        # 4. Price & Chase Ladder Matrix
        "L_00_b1_3s_b2_c": {"start_sec": 0, "steps": [("bid1", 3), ("bid2", 3), ("cage", 12)]},
        "L_00_b2_3s_c": {"start_sec": 0, "steps": [("bid2", 3), ("cage", 12)]},
        "L_00_a1_3s_b1_b3_c": {"start_sec": 0, "steps": [("ask1", 3), ("bid1", 3), ("bid3", 3), ("cage", 12)]},

        "L_03_b1_6s_b2_c": {"start_sec": 3, "steps": [("bid1", 6), ("bid2", 3), ("cage", 12)]},
        "L_03_a1_3s_b1_b3_c": {"start_sec": 3, "steps": [("ask1", 3), ("bid1", 3), ("bid3", 3), ("cage", 12)]},
        "L_03_a1_6s_b1_b5_c": {"start_sec": 3, "steps": [("ask1", 6), ("bid1", 6), ("bid5", 3), ("cage", 12)]},

        "L_06_b1_6s_b5_c": {"start_sec": 6, "steps": [("bid1", 6), ("bid5", 3), ("cage", 12)]},
        "L_06_a1_3s_b1_b3_c": {"start_sec": 6, "steps": [("ask1", 3), ("bid1", 3), ("bid3", 3), ("cage", 12)]},
        "L_06_a1_6s_b1_b5_c": {"start_sec": 6, "steps": [("ask1", 6), ("bid1", 6), ("bid5", 3), ("cage", 12)]},
        "L_06_maxB1O996_6s_b2_c": {"start_sec": 6, "steps": [("max_b1_o996", 6), ("bid2", 3), ("cage", 12)]},

        "L_09_a1_6s_b1_b5_c": {"start_sec": 9, "steps": [("ask1", 6), ("bid1", 6), ("bid5", 3), ("cage", 12)]},
        "L_15_a1_6s_b1_b5_c": {"start_sec": 15, "steps": [("ask1", 6), ("bid1", 6), ("bid5", 3), ("cage", 12)]},
        "L_15_b1_6s_b5_c": {"start_sec": 15, "steps": [("bid1", 6), ("bid5", 3), ("cage", 12)]},

        # 5. Slow Swap TWAP (for BREAKOUT)
        "TWAP_06_36_3x": {"slices": [6, 21, 36], "start_sec": 6, "steps": [("ask1", 6), ("bid1", 6), ("bid3", 3), ("cage", 12)]},
        "TWAP_10_60_3x": {"slices": [10, 35, 60], "start_sec": 10, "steps": [("ask1", 6), ("bid1", 6), ("bid3", 3), ("cage", 12)]},
    }

    # 6. Adaptive Hybrids
    cat["ADAPTIVE_OPEN_V1"] = {
        "kind": "adaptive",
        "deep": cat["L_00_b2_3s_c"],
        "weak": cat["T1_093003_b1step"],
        "flat_red": cat["L_06_a1_6s_b1_b5_c"],
    }
    cat["ADAPTIVE_OPEN_URGENT"] = {
        "kind": "adaptive",
        "deep": cat["L_00_b2_3s_c"],
        "weak": cat["T0_093000_b1step"],
        "flat_red": cat["L_03_b1_6s_b2_c"],
    }
    cat["ADAPTIVE_OBS925_V2"] = {
        "kind": "adaptive_obs925",
        "deep": cat["L_00_b2_3s_c"],
        "weak": cat["T1_093003_b1step"],
        "thin_flat_red": cat["L_09_a1_6s_b1_b5_c"],
        "thick_flat_red": cat["L_03_a1_3s_b1_b3_c"],
    }
    return cat


def load_books() -> tuple[list[StockDayBook], list[StockDayBook]]:
    meta = pd.read_parquet(OUT / "stock_day_meta.parquet")
    clean = meta[(meta["is_st"] == 0) & meta["pre_close"].notna()].copy()
    clean_keys = set(zip(clean["c6"], clean["trade_date"]))

    cols = [
        "c6", "trade_date", "last", "open", "high", "low", "volume",
        "ask1", "ask2", "ask3", "ask4", "ask5", "bid1", "bid2", "bid3", "bid4", "bid5",
        "askv1", "askv2", "askv3", "askv4", "askv5", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5",
        "hhmmss_ms",
    ]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols)
    df3["hh"] = df3["hhmmss_ms"].str[:6].astype(int)

    # Filter cleanly via multi-index / merge
    clean_idx = pd.MultiIndex.from_frame(clean[["c6", "trade_date"]])
    keep_mask = pd.MultiIndex.from_frame(df3[["c6", "trade_date"]]).isin(clean_idx)
    df3 = df3[keep_mask].copy()

    # Tail DT-lock status (>= 14:55)
    tail = df3[df3["hh"] >= 145500].sort_values("hhmmss_ms").groupby(["c6", "trade_date"]).last().reset_index()
    tail_map = {}
    for r in tail.itertuples(index=False):
        tail_map[(r.c6, r.trade_date)] = (float(r.bid1), float(r.bidv1), float(r.last))

    # Open window <= 09:45:05
    am = df3[df3["hh"] <= 94505].copy()
    am["sec"] = np.where(
        am["hh"] < 93000,
        -1,
        (am["hh"] // 10000 - 9) * 3600 + ((am["hh"] // 100) % 100 - 30) * 60 + (am["hh"] % 100),
    )
    pre_df = am[am["sec"] < 0].sort_values("hhmmss_ms").groupby(["c6", "trade_date"]).first()
    pre_dict = {k: row for k, row in pre_df.iterrows()}

    cont_df = am[am["sec"] >= 0].sort_values("hhmmss_ms")
    grouped = {k: grp for k, grp in cont_df.groupby(["c6", "trade_date"], sort=False)}

    non_locked_books = []
    all_books = []
    for row in clean.itertuples(index=False):
        key = (row.c6, row.trade_date)
        am_g = grouped.get(key)
        if am_g is None or len(am_g) == 0:
            continue
        t_b1, t_bv1, t_last = tail_map.get(key, (0.0, 0.0, float(row.close)))
        dt_px = float(row.dt_px)
        tail_locked = _is_sealed_dt(t_b1, t_bv1, t_last, dt_px)
        bk = StockDayBook(row, pre_dict.get(key), am_g, tail_locked, t_last)
        all_books.append(bk)
        if (not row.is_open_zt) and (not row.is_open_dt):
            non_locked_books.append(bk)
    return non_locked_books, all_books


def summarize_results(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    def _agg(g):
        s = g["slip_bps"].to_numpy()
        fs = g["fill_sec"].to_numpy()
        sf = g["submit_to_fill_sec"].to_numpy()
        return pd.Series({
            "n": int(len(g)),
            "mean_bps": round(float(np.mean(s)), 1),
            "med_bps": round(float(np.median(s)), 1),
            "p25_bps": round(float(np.percentile(s, 25)), 1),
            "p10_bps": round(float(np.percentile(s, 10)), 1),
            "p5_bps": round(float(np.percentile(s, 5)), 1),
            "p1_bps": round(float(np.percentile(s, 1)), 1),
            "full_fill_pct": round(float(g["full_in_window"].mean() * 100.0), 2),
            "dt_lock_pct": round(float(g["dt_locked"].mean() * 100.0), 2),
            "cage57_pct": round(float(g["cage57"].mean() * 100.0), 2),
            "fill_t930_med_s": round(float(np.median(fs)), 1),
            "fill_t930_p90_s": round(float(np.percentile(fs, 90)), 1),
            "exec_dur_med_s": round(float(np.median(sf)), 1),
            "exec_dur_p90_s": round(float(np.percentile(sf, 90)), 1),
        })
    return df.groupby(group_cols, sort=False).apply(_agg, include_groups=False).reset_index()


def main() -> None:
    t0 = time.time()
    books_nonlock, books_all = load_books()
    print(f"Loaded books: non_locked={len(books_nonlock)}, all_clean={len(books_all)} in {time.time()-t0:.1f}s", flush=True)

    cat = build_strategy_catalog()

    # 1. Primary 25w run (latency_ticks=0) across ALL strategies on non_locked_books
    records = []
    for s_name, cfg in cat.items():
        for bk in books_nonlock:
            r = simulate_strategy(bk, 250_000.0, cfg, latency_ticks=0)
            records.append({
                "strategy": s_name,
                "capital_w": 25,
                "latency": 0,
                "c6": bk.c6,
                "trade_date": bk.trade_date,
                "open_bucket": bk.open_bucket,
                "strat_group": bk.strat_group,
                "liq_bucket": "high_>=10yi" if bk.prev_amt_yi >= 10.0 else ("mid_5_10yi" if bk.prev_amt_yi >= 5.0 else "small_<5yi"),
                **r,
            })
    df_25w = pd.DataFrame(records)
    df_25w.to_parquet(OUT / "step2_open_25w_trades.parquet", index=False)

    sum_all = summarize_results(df_25w, ["strategy"]).sort_values("mean_bps", ascending=False)
    sum_all.to_csv(OUT / "step2_open_25w_overall.csv", index=False)

    sum_open = summarize_results(df_25w, ["open_bucket", "strategy"])
    sum_open.to_csv(OUT / "step2_open_25w_by_open_bucket.csv", index=False)

    sum_strat = summarize_results(df_25w, ["strat_group", "strategy"])
    sum_strat.to_csv(OUT / "step2_open_25w_by_strat_group.csv", index=False)

    sum_liq = summarize_results(df_25w, ["liq_bucket", "strategy"])
    sum_liq.to_csv(OUT / "step2_open_25w_by_liq.csv", index=False)

    # 2. Sensitivity: 50w / 100w + latency=1 (3s staleness) + all_clean (incl open DT) on core strategies
    core_names = [
        "B0_pre988", "B1_pre982", "B2_093000_cage",
        "P_pre997_c3", "P_pre995_c3",
        "T0_093000_b1step", "T1_093003_b1step", "T2_093006_b1step", "T4_093015_b1step",
        "L_03_b1_6s_b2_c", "L_06_a1_6s_b1_b5_c", "L_09_a1_6s_b1_b5_c",
        "TWAP_06_36_3x", "TWAP_10_60_3x", "ADAPTIVE_OPEN_V1", "ADAPTIVE_OPEN_URGENT", "ADAPTIVE_OBS925_V2",
    ]
    sens_recs = []
    for cap_w in [25, 50, 100]:
        lat_list = [1] if cap_w == 25 else [0]
        for lat in lat_list:
            for s_name in core_names:
                cfg = cat[s_name]
                for bk in books_nonlock:
                    r = simulate_strategy(bk, cap_w * 10_000.0, cfg, latency_ticks=lat)
                    sens_recs.append({"strategy": s_name, "capital_w": cap_w, "latency": lat, "open_bucket": bk.open_bucket, **r})
    df_sens = pd.DataFrame(sens_recs)
    sum_sens = summarize_results(df_sens, ["capital_w", "latency", "strategy"])
    sum_sens.to_csv(OUT / "step2_open_sensitivity_cap_lat.csv", index=False)

    # 3. Include 7 open-DT + 96 open-ZT stock-days for true DT-lock audit on all 2,839 clean stock-days
    dt_recs = []
    for s_name in ["B0_pre988", "B1_pre982", "T0_093000_b1step", "T1_093003_b1step", "T2_093006_b1step",
                   "L_06_a1_6s_b1_b5_c", "TWAP_10_60_3x", "ADAPTIVE_OPEN_V1", "ADAPTIVE_OPEN_URGENT"]:
        cfg = cat[s_name]
        for bk in books_all:
            r = simulate_strategy(bk, 250_000.0, cfg, latency_ticks=0)
            dt_recs.append({"strategy": s_name, "is_open_dt": bk.is_open_dt, "is_open_zt": bk.is_open_zt, **r})
    df_dt = pd.DataFrame(dt_recs)
    sum_dt = summarize_results(df_dt, ["strategy"])
    sum_dt.to_csv(OUT / "step2_open_all2839_incl_ztdt.csv", index=False)

    print("=== OVERALL 25W (LAT=0, N=2736 NON-ZT/DT) ===")
    print(sum_all.to_string(index=False))
    print("\n=== SENSITIVITY (50W, 100W, AND 25W LAT=3s) ===")
    print(sum_sens.to_string(index=False))
    print(f"\nDone Step 2 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
