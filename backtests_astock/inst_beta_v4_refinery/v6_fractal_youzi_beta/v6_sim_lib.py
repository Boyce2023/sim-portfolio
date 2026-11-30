#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v6_sim_lib.py
100% pure non-financial single-slot simulator, scaled Youzi exit tree, MTM NAV engine,
raw K-line auditor, and Market Top-1/5/20 gap benchmarker for V6 Fractal Youzi Beta.
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
CNDB_DIR = DATA_DIR / "cn_hk_price_db"


def cost_pair(bps: float) -> tuple[float, float]:
    bi = int(round(bps))
    if bi == 30:
        return 0.00125, 0.00175
    if bi == 50:
        return 0.00225, 0.00275
    if bi == 80:
        return 0.00375, 0.00425
    return (bps - 5.0) / 20000.0, (bps + 5.0) / 20000.0


def calc_leg_ret(entry_px: float, exit_px: float, one_way_bps: float) -> float:
    if entry_px <= 0 or not np.isfinite(entry_px) or not np.isfinite(exit_px):
        return 0.0
    bc, sc = cost_pair(one_way_bps)
    return float((exit_px * (1.0 - sc)) / (entry_px * (1.0 + bc)) - 1.0)


@dataclass
class SimConfig:
    config_id: str = "V6_FRACTAL_BASE"
    one_way_bps: float = 30.0
    score_min: float = 0.70
    cooldown_days: int = 2
    max_hold_days: int = 90
    gap_lo: float = -0.05
    gap_hi_10cm: float = 0.06
    gap_hi_20cm: float = 0.09
    exit_mode: str = "HYBRID_YOUZI"  # MA20_EXEMPT1 | MA20_SLOPE | MA30_SLOPE | ROTTEN_CLIMAX | TRAIL_LOCK | HYBRID_YOUZI
    min_hold_days: int = 5
    trail_unlock_gain: float = 0.35
    trail_dd_pct: float = 0.16
    enable_rotten_exit: bool = True
    enable_climax_exit: bool = True
    enable_sector_collapse: bool = True
    enable_reg_exit: bool = True
    sector_pma20_cut: float = 0.25
    pry_max_hold: int = 10


def build_sim_env(cache_dir: Path) -> dict[str, Any]:
    dates = np.load(cache_dir / "dates.npy", allow_pickle=False)
    tickers = np.load(cache_dir / "tickers.npy", allow_pickle=False)
    ao = np.load(cache_dir / "adj_open.npy", mmap_mode="r")
    ah = np.load(cache_dir / "adj_high.npy", mmap_mode="r")
    al = np.load(cache_dir / "adj_low.npy", mmap_mode="r")
    ac = np.load(cache_dir / "adj_close.npy", mmap_mode="r")
    ht = np.load(cache_dir / "has_trade.npy", mmap_mode="r")
    amt = np.load(cache_dir / "amount_yuan.npy", mmap_mode="r")
    unbuy = np.load(cache_dir / "unbuyable_open.npy", mmap_mode="r")
    unsell = np.load(cache_dir / "unsellable_open.npy", mmap_mode="r")
    is_st = np.load(cache_dir / "isST.npy", mmap_mode="r")
    reg_r = np.load(cache_dir / "reg_risk.npy", mmap_mode="r")
    is_20 = np.load(cache_dir / "is_20cm.npy", mmap_mode="r")
    sw2_id = np.load(cache_dir / "sw2_id.npy", mmap_mode="r")
    sw1_id = np.load(cache_dir / "sw1_id.npy", mmap_mode="r")
    sw2_pab20 = np.load(cache_dir / "sw2_pct_ab20.npy", mmap_mode="r")
    sw2_rlag = np.load(cache_dir / "sw2_retail_lag.npy", mmap_mode="r")
    xq1 = np.load(cache_dir / "xq_1d.npy", mmap_mode="r")
    gbe1 = np.load(cache_dir / "gb_euph_1d.npy", mmap_mode="r")
    macro_df = pd.read_parquet(cache_dir / "macro_daily.parquet")
    vocab = json.loads((cache_dir / "sw_vocab.json").read_text(encoding="utf-8"))
    T, N = ac.shape

    def _roll_mean_t(m: np.ndarray, w: int, mp: int) -> np.ndarray:
        out = np.full((T, N), np.nan, dtype=np.float32)
        lo = np.maximum(0, np.arange(1, T + 1) - w)
        hi = np.arange(1, T + 1)
        for c0 in range(0, N, 700):
            c1 = min(N, c0 + 700)
            sub = np.where(ht[:, c0:c1] & np.isfinite(m[:, c0:c1]), m[:, c0:c1], np.nan)
            fin = np.isfinite(sub)
            val = np.where(fin, sub.astype(np.float64), 0.0)
            csv = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
            csc = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
            c_w = csc[hi] - csc[lo]
            out[:, c0:c1] = np.where(c_w >= mp, (csv[hi] - csv[lo]) / np.maximum(c_w, 1), np.nan).astype(np.float32)
        return out

    ma10 = _roll_mean_t(ac, 10, 7)
    ma20 = _roll_mean_t(ac, 20, 14)
    ma30 = _roll_mean_t(ac, 30, 20)
    ma60 = _roll_mean_t(ac, 60, 40)
    amt20 = _roll_mean_t(amt, 20, 10)
    amt5 = _roll_mean_t(amt, 5, 3)

    hi20 = np.full((T, N), np.nan, dtype=np.float32)
    lo20 = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 700):
        c1 = min(N, c0 + 700)
        hi20[:, c0:c1] = pd.DataFrame(np.where(ht[:, c0:c1], ah[:, c0:c1], np.nan)).rolling(20, min_periods=10).max().to_numpy(np.float32)
        lo20[:, c0:c1] = pd.DataFrame(np.where(ht[:, c0:c1], al[:, c0:c1], np.nan)).rolling(20, min_periods=10).min().to_numpy(np.float32)

    cs_xq = np.vstack([np.zeros((1, N), np.int32), np.cumsum(xq1.astype(np.int32), axis=0)])
    cs_gbe = np.vstack([np.zeros((1, N), np.int32), np.cumsum(gbe1.astype(np.int32), axis=0)])

    return {
        "dates": dates, "tickers": tickers, "ao": ao, "ah": ah, "al": al, "ac": ac, "ht": ht, "amt": amt,
        "unbuy": unbuy, "unsell": unsell, "is_st": is_st, "reg_r": reg_r, "is_20": is_20,
        "sw2_id": sw2_id, "sw1_id": sw1_id, "sw2_pab20": sw2_pab20, "sw2_rlag": sw2_rlag,
        "macro_df": macro_df, "sw2_vocab": vocab["sw2"], "sw1_vocab": vocab["sw1"],
        "ma10": ma10, "ma20": ma20, "ma30": ma30, "ma60": ma60, "amt20": amt20, "amt5": amt5,
        "ma5": _roll_mean_t(ac, 5, 3),
        "hi20": hi20, "lo20": lo20, "cs_xq": cs_xq, "cs_gbe": cs_gbe,
    }


def simulate_single_slot(
    cache_dir: Path,
    score_mat: np.ndarray,
    cand_mask: np.ndarray,
    cfg: SimConfig,
    macro_gate: np.ndarray | None = None,
    start_date: str = "2016-01-04",
    env: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strictly causal 100% single-slot (max_slots=1, alloc=1.0) simulator.
    Signal at EOD t -> Entry at t+1 adj_open (skip if unbuyable_open[t+1]).
    Exit trigger at EOD t -> Exit at t+1 adj_open (defer if unsellable_open[t+1]).
    """
    e = env if env is not None else build_sim_env(cache_dir)
    dates, tickers = e["dates"], e["tickers"]
    ao, ah, al, ac, ht, amt = e["ao"], e["ah"], e["al"], e["ac"], e["ht"], e["amt"]
    unbuy, unsell, is_st, reg_r, is_20 = e["unbuy"], e["unsell"], e["is_st"], e["reg_r"], e["is_20"]
    sw2_id, sw1_id, sw2_pab20, sw2_rlag = e["sw2_id"], e["sw1_id"], e["sw2_pab20"], e["sw2_rlag"]
    macro_df, sw2_vocab, sw1_vocab = e["macro_df"], e["sw2_vocab"], e["sw1_vocab"]
    ma10, ma20, ma30, ma60, amt20, amt5 = e["ma10"], e["ma20"], e["ma30"], e["ma60"], e["amt20"], e["amt5"]
    ma5 = e["ma5"]
    hi20, lo20, cs_xq, cs_gbe = e["hi20"], e["lo20"], e["cs_xq"], e["cs_gbe"]

    T, N = ac.shape
    start_t = int(np.searchsorted(dates, start_date))

    pos: dict[str, Any] | None = None
    pending_entry: dict[str, Any] | None = None
    last_exit_t = -10_000
    trades: list[dict] = []
    tid_seq = 0

    for t in range(start_t, T):
        d_str = str(dates[t])

        # 1. Execute pending exit at day t open
        if pos is not None and ht[t, pos["j"]]:
            j = pos["j"]
            if pos["pending_exit"]:
                if bool(unsell[t, j]):
                    pos["dt_defer_days"] += 1
                else:
                    ex_px = float(ao[t, j])
                    r_val = calc_leg_ret(pos["entry_px"], ex_px, cfg.one_way_bps)
                    trades.append({
                        "config_id": cfg.config_id,
                        "trade_id": pos["trade_id"],
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": d_str,
                        "ticker": pos["ticker"],
                        "sw1": pos["sw1"],
                        "sw2": pos["sw2"],
                        "reason": pos["pending_exit"],
                        "ret": float(r_val),
                        "hold_days": int(t - pos["entry_t"]),
                        "entry_px": float(pos["entry_px"]),
                        "exit_px": float(ex_px),
                        "score": float(pos["score"]),
                        "peak_gain": float(pos["peak_gain"]),
                        "min_gain": float(pos["min_gain"]),
                        "dt_defer_days": int(pos["dt_defer_days"]),
                    })
                    pos = None
                    last_exit_t = t

        # 2. Execute pending entry at day t open
        if pos is None and pending_entry is not None:
            j = pending_entry["j"]
            if ht[t, j] and not bool(unbuy[t, j]):
                ao_v = float(ao[t, j])
                gap_v = ao_v / max(pending_entry["sig_ac"], 1e-6) - 1.0
                g_hi = cfg.gap_hi_20cm if bool(is_20[t, j]) else cfg.gap_hi_10cm
                if np.isfinite(ao_v) and ao_v > 0 and (cfg.gap_lo <= gap_v <= g_hi):
                    tid_seq += 1
                    s1i = int(sw1_id[t, j])
                    s2i = int(sw2_id[t, j])
                    pos = {
                        "trade_id": tid_seq,
                        "j": j,
                        "ticker": str(tickers[j]),
                        "sw1": sw1_vocab[s1i] if 0 <= s1i < len(sw1_vocab) else "UNK",
                        "sw2": sw2_vocab[s2i] if 0 <= s2i < len(sw2_vocab) else "UNK",
                        "signal_date": pending_entry["signal_date"],
                        "entry_date": d_str,
                        "entry_t": t,
                        "entry_px": ao_v,
                        "score": pending_entry["score"],
                        "peak_ac": ao_v,
                        "peak_gain": 0.0,
                        "min_gain": 0.0,
                        "exempt_used": False,
                        "reclaimed_ma20": bool(t > 0 and np.isfinite(ma20[t - 1, j]) and float(ac[t - 1, j]) >= float(ma20[t - 1, j])),
                        "pending_exit": "",
                        "dt_defer_days": 0,
                    }
            pending_entry = None

        # 3. EOD evaluation for open position
        is_last = (t == T - 1)
        if pos is not None and not is_last:
            j = pos["j"]
            if ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0:
                ac_v = float(ac[t, j])
                ah_v = float(ah[t, j]) if np.isfinite(ah[t, j]) else ac_v
                pos["peak_ac"] = max(pos["peak_ac"], ac_v)
                cur_g = ac_v / pos["entry_px"] - 1.0
                hi_g = ah_v / pos["entry_px"] - 1.0
                pos["peak_gain"] = max(pos["peak_gain"], hi_g, cur_g)
                pos["min_gain"] = min(pos["min_gain"], cur_g)
                hold_d = t - pos["entry_t"]

                if not pos["pending_exit"]:
                    rsn = ""
                    m10 = float(ma10[t, j])
                    m20 = float(ma20[t, j])
                    m30 = float(ma30[t, j])
                    m60 = float(ma60[t, j])
                    m20_prev5 = float(ma20[max(0, t - 5), j])
                    m30_prev5 = float(ma30[max(0, t - 5), j])
                    m10_prev5 = float(ma10[max(0, t - 5), j])
                    m20_sl = (m20 / m20_prev5 - 1.0) if (np.isfinite(m20) and np.isfinite(m20_prev5) and m20_prev5 > 0) else 0.0
                    m30_sl = (m30 / m30_prev5 - 1.0) if (np.isfinite(m30) and np.isfinite(m30_prev5) and m30_prev5 > 0) else 0.0
                    m10_sl = (m10 / m10_prev5 - 1.0) if (np.isfinite(m10) and np.isfinite(m10_prev5) and m10_prev5 > 0) else 0.0
                    if (not pos["reclaimed_ma20"]) and np.isfinite(m20) and ac_v >= m20:
                        pos["reclaimed_ma20"] = True
                    prev_c = float(ac[t - 1, j]) if (t > 0 and np.isfinite(ac[t - 1, j])) else ac_v
                    r1 = ac_v / prev_c - 1.0 if prev_c > 0 else 0.0
                    amtr20 = float(amt[t, j] / max(amt20[t, j], 1.0)) if np.isfinite(amt20[t, j]) else 1.0

                    # (a) Non-fin compliance exit
                    if bool(is_st[t, j]) or (cfg.enable_reg_exit and bool(reg_r[t, j])):
                        rsn = "EXIT_NONFIN_REG_ST"

                    # (b) Scaled Rotten Month Bar (climax upper-wick giant volume stall)
                    if not rsn and cfg.enable_rotten_exit and pos["peak_gain"] >= 0.20 and hold_d >= 5:
                        h20_v, l20_v = float(hi20[t, j]), float(lo20[t, j])
                        uwick20 = (h20_v - ac_v) / max(h20_v - l20_v, 1e-6) if (np.isfinite(h20_v) and np.isfinite(l20_v)) else 0.0
                        a5_v, a20_v = float(amt5[t, j]), float(amt20[t, j])
                        if uwick20 >= 0.45 and np.isfinite(a5_v) and np.isfinite(a20_v) and a5_v >= 2.0 * a20_v and r1 < -0.01:
                            rsn = "EXIT_ROTTEN_MONTH_BAR"

                    # (c) Scaled Euphoria Climax (Xueqiu/Guba burst + retail lag + stall)
                    if not rsn and cfg.enable_climax_exit and pos["peak_gain"] >= 0.35:
                        xq5 = int(cs_xq[t + 1, j] - cs_xq[max(0, t + 1 - 5), j])
                        xq60 = int(cs_xq[t + 1, j] - cs_xq[max(0, t + 1 - 60), j])
                        gbe5 = int(cs_gbe[t + 1, j] - cs_gbe[max(0, t + 1 - 5), j])
                        xq_sg = xq5 / max(xq60 / 12.0, 0.5)
                        s2i = int(sw2_id[t, j])
                        rlag = float(sw2_rlag[t, s2i]) if (0 <= s2i < sw2_rlag.shape[1] and np.isfinite(sw2_rlag[t, s2i])) else 0.5
                        euph = (xq_sg >= 2.5 and xq5 >= 3) or (gbe5 >= 3) or (rlag >= 0.85 and xq5 >= 2)
                        exhaust = ((r1 <= -0.025) and (amtr20 >= 1.5)) or (np.isfinite(m10) and ac_v < m10)
                        if euph and exhaust:
                            rsn = "EXIT_CLIMAX_EUPH"

                    # (d) Trailing profit lock after big wave (NO tight -12% hard stop!)
                    if not rsn and pos["peak_gain"] >= cfg.trail_unlock_gain:
                        if ac_v <= pos["peak_ac"] * (1.0 - cfg.trail_dd_pct):
                            rsn = "EXIT_TRAIL_PEAK"

                    # (e) Structural MA exits (with scaled first-break exemption, PRY_HORIZON, PURE_MA20_SLOPE, DUAL_FRACTAL, DUAL_YOUZI_EX5)
                    m5_v = float(ma5[t, j])
                    is_dual_pry = (cfg.exit_mode in ("DUAL_FRACTAL", "DUAL_YOUZI_EX5") and pos["score"] >= 2.0)
                    if not rsn and (cfg.exit_mode == "PRY_HORIZON" or is_dual_pry):
                        if hold_d >= cfg.min_hold_days and np.isfinite(m5_v) and ac_v < m5_v and r1 < -0.02:
                            rsn = "EXIT_PRY_MA5_TURN"
                        elif hold_d >= 7 and np.isfinite(m20) and ac_v >= m20 and r1 < 0.0:
                            rsn = "EXIT_PRY_MA20_SNAP"
                        elif hold_d >= cfg.pry_max_hold:
                            rsn = "EXIT_PRY_HORIZON"
                    elif not rsn and (cfg.exit_mode == "PURE_MA20_SLOPE" or (cfg.exit_mode == "DUAL_FRACTAL" and pos["score"] < 2.0)):
                        if hold_d >= cfg.min_hold_days and np.isfinite(m20) and ac_v < m20 and m20_sl < 0.0:
                            rsn = "EXIT_MA20_SLOPE_NEG"
                    elif not rsn and cfg.exit_mode == "PRY_ADAPT":
                        if not pos["reclaimed_ma20"]:
                            if hold_d >= max(cfg.min_hold_days, 8) and np.isfinite(m10) and ac_v < m10 and m10_sl < 0.0:
                                rsn = "EXIT_PRY_MA10_FAIL"
                            elif hold_d >= 20:
                                rsn = "EXIT_PRY_NO_RECLAIM_20D"
                        else:
                            if hold_d >= cfg.min_hold_days and np.isfinite(m20) and ac_v < m20:
                                if (m20_sl > 0.0) and (not pos["exempt_used"]):
                                    pos["exempt_used"] = True
                                else:
                                    rsn = "EXIT_MA20_EXEMPT_BREAK" if m20_sl > 0 else "EXIT_MA20_SLOPE_NEG"
                            elif hold_d >= 15 and np.isfinite(m60) and ac_v < m60:
                                rsn = "EXIT_MA60_BREAK"
                    elif not rsn and hold_d >= cfg.min_hold_days:
                        if cfg.exit_mode in ("MA20_EXEMPT1", "HYBRID_YOUZI", "DUAL_YOUZI_EX5"):
                            if np.isfinite(m20) and ac_v < m20:
                                if (m20_sl > 0.0) and (not pos["exempt_used"]):
                                    pos["exempt_used"] = True
                                else:
                                    rsn = "EXIT_MA20_EXEMPT_BREAK" if m20_sl > 0 else "EXIT_MA20_SLOPE_NEG"
                            elif np.isfinite(m60) and ac_v < m60 and hold_d >= 15:
                                rsn = "EXIT_MA60_BREAK"
                        elif cfg.exit_mode == "MA20_SLOPE":
                            if np.isfinite(m20) and ac_v < m20 and m20_sl < 0.0:
                                rsn = "EXIT_MA20_SLOPE_NEG"
                            elif np.isfinite(m60) and ac_v < m60 and hold_d >= 15:
                                rsn = "EXIT_MA60_BREAK"
                        elif cfg.exit_mode == "MA30_SLOPE":
                            if np.isfinite(m30) and ac_v < m30 and m30_sl < 0.0:
                                rsn = "EXIT_MA30_SLOPE_NEG"
                            elif np.isfinite(m60) and ac_v < m60 and hold_d >= 15:
                                rsn = "EXIT_MA60_BREAK"
                        elif cfg.exit_mode == "TRAIL_LOCK":
                            if np.isfinite(m60) and ac_v < m60 and hold_d >= 15:
                                rsn = "EXIT_MA60_BREAK"

                    # (f) Sector collapse while below MA20
                    if not rsn and cfg.enable_sector_collapse and hold_d >= 10:
                        s2i = int(sw2_id[t, j])
                        if 0 <= s2i < sw2_pab20.shape[1]:
                            pab = float(sw2_pab20[t, s2i])
                            if np.isfinite(pab) and pab < cfg.sector_pma20_cut and np.isfinite(m20) and ac_v < m20:
                                rsn = "EXIT_SECTOR_COLLAPSE"

                    # (g) Horizon cap
                    if not rsn and hold_d >= cfg.max_hold_days:
                        rsn = "EXIT_HORIZON_CAP"

                    if rsn:
                        pos["pending_exit"] = rsn

        # 4. EOD scan if slot empty
        if pos is None and pending_entry is None and not is_last and (t - last_exit_t) >= cfg.cooldown_days:
            gate_ok = True if macro_gate is None else bool(macro_gate[t])
            if gate_ok:
                m_t = cand_mask[t] & np.isfinite(score_mat[t])
                js = np.flatnonzero(m_t)
                if len(js) > 0:
                    scs = score_mat[t, js]
                    # Deterministic tie-break by ticker code
                    best_idx = max(range(len(js)), key=lambda k: (round(float(scs[k]), 6), -int(js[k])))
                    top_j = int(js[best_idx])
                    top_sc = float(scs[best_idx])
                    if top_sc >= cfg.score_min and np.isfinite(ac[t, top_j]) and ac[t, top_j] > 0:
                        pending_entry = {
                            "j": top_j,
                            "sig_ac": float(ac[t, top_j]),
                            "signal_date": d_str,
                            "score": top_sc,
                        }

    # Final EOD mark if still holding
    if pos is not None:
        j = pos["j"]
        # Find last valid bar
        last_t = T - 1
        while last_t > pos["entry_t"] and not (ht[last_t, j] and np.isfinite(ac[last_t, j])):
            last_t -= 1
        ex_px = float(ac[last_t, j])
        r_val = calc_leg_ret(pos["entry_px"], ex_px, cfg.one_way_bps)
        trades.append({
            "config_id": cfg.config_id,
            "trade_id": pos["trade_id"],
            "signal_date": pos["signal_date"],
            "entry_date": pos["entry_date"],
            "exit_date": str(dates[last_t]),
            "ticker": pos["ticker"],
            "sw1": pos["sw1"],
            "sw2": pos["sw2"],
            "reason": "EOD_OPEN",
            "ret": float(r_val),
            "hold_days": int(last_t - pos["entry_t"]),
            "entry_px": float(pos["entry_px"]),
            "exit_px": float(ex_px),
            "score": float(pos["score"]),
            "peak_gain": float(pos["peak_gain"]),
            "min_gain": float(pos["min_gain"]),
            "dt_defer_days": int(pos["dt_defer_days"]),
        })

    tr_df = pd.DataFrame(trades)
    nav_df = build_daily_nav(dates, tickers, ao, ac, macro_df, tr_df, cfg.one_way_bps, start_t)
    return tr_df, nav_df


def build_daily_nav(
    dates: np.ndarray,
    tickers: np.ndarray,
    ao: np.ndarray,
    ac: np.ndarray,
    macro_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    one_way_bps: float,
    start_t: int,
) -> pd.DataFrame:
    T = len(dates)
    dates_sub = dates[start_t:]
    n_d = len(dates_sub)
    d_to_i = {str(d): i for i, d in enumerate(dates_sub)}
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}

    m_sub = macro_df.iloc[start_t:].reset_index(drop=True)
    c3_o = m_sub["csi300_open"].to_numpy(np.float64)
    c3_c = m_sub["csi300_close"].to_numpy(np.float64)
    c3_ret = np.zeros(n_d, dtype=np.float64)
    c3_ret[0] = c3_c[0] / max(c3_o[0], 1e-9) - 1.0
    c3_ret[1:] = c3_c[1:] / np.maximum(c3_c[:-1], 1e-9) - 1.0

    bc, sc = cost_pair(one_way_bps)
    port_ret = np.zeros(n_d, dtype=np.float64)
    alloc_vec = np.zeros(n_d, dtype=np.float64)

    if not tr_df.empty:
        for tr in tr_df.itertuples(index=False):
            j = tk_to_j.get(str(tr.ticker))
            ie = d_to_i.get(str(tr.entry_date))
            ix = d_to_i.get(str(tr.exit_date))
            if j is None or ie is None or ix is None:
                continue
            is_eod_open = (str(tr.reason) == "EOD_OPEN")
            prev_val = float(ao[start_t + ie, j]) * (1.0 + bc)
            if prev_val <= 0 or not np.isfinite(prev_val):
                continue
            for di in range(ie, ix + 1):
                abs_t = start_t + di
                if di == ix and not is_eod_open:
                    px_now = float(ao[abs_t, j]) * (1.0 - sc)
                    if np.isfinite(px_now) and px_now > 0:
                        port_ret[di] += px_now / max(prev_val, 1e-12) - 1.0
                        alloc_vec[di] += 1.0
                    break
                px_c = float(ac[abs_t, j])
                if np.isfinite(px_c) and px_c > 0:
                    if di == ix and is_eod_open:
                        px_c *= (1.0 - sc)
                    port_ret[di] += px_c / max(prev_val, 1e-12) - 1.0
                    alloc_vec[di] += 1.0
                    prev_val = px_c
                else:
                    alloc_vec[di] += 1.0

    return pd.DataFrame({
        "date": dates_sub,
        "port_ret": port_ret,
        "nav": np.cumprod(1.0 + port_ret),
        "alloc": np.minimum(alloc_vec, 1.0),
        "csi300_ret": c3_ret,
        "csi300_nav": np.cumprod(1.0 + c3_ret),
    })


def summarize_window(nav_df: pd.DataFrame, tr_df: pd.DataFrame, d_start: str, d_end: str) -> dict:
    sub_n = nav_df[(nav_df["date"] >= d_start) & (nav_df["date"] <= d_end)]
    if len(sub_n) == 0:
        return {}
    pr = sub_n["port_ret"].to_numpy(np.float64)
    cr = sub_n["csi300_ret"].to_numpy(np.float64)
    nav_w = np.cumprod(1.0 + pr)
    c_nav_w = np.cumprod(1.0 + cr)
    ret_pct = (float(nav_w[-1]) - 1.0) * 100.0
    c_pct = (float(c_nav_w[-1]) - 1.0) * 100.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], nav_w)))
    mdd = float(np.min(np.concatenate(([1.0], nav_w)) / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    yrs = max(len(pr) / 243.0, 0.20)
    cagr = (float(nav_w[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav_w[-1] > 0 else -100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else (99.0 if cagr > 0 else 0.0)
    sd = float(np.std(pr))
    sharpe = round(float(np.mean(pr)) / sd * np.sqrt(243.0), 2) if sd > 1e-9 else 0.0

    sub_t = tr_df[(tr_df["entry_date"] >= d_start) & (tr_df["entry_date"] <= d_end)] if not tr_df.empty else pd.DataFrame()
    nt = int(len(sub_t))
    if nt > 0:
        ra = sub_t["ret"].to_numpy(np.float64)
        wins, losses = ra[ra > 0], ra[ra <= 0]
        wr = round(float(np.mean(ra > 0) * 100.0), 1)
        mean_t = round(float(np.mean(ra) * 100.0), 2)
        pl = round(float(np.mean(wins)) / abs(float(np.mean(losses))), 2) if (len(wins) and len(losses) and abs(float(np.mean(losses))) > 1e-9) else (99.0 if not len(losses) else 0.0)
        ex2_ret = (float(np.prod(1.0 + np.sort(ra)[:-2])) - 1.0) * 100.0 if nt > 2 else 0.0
    else:
        wr, mean_t, pl, ex2_ret = None, None, None, 0.0
    return {
        "n_trades": nt,
        "wr_pct": wr,
        "mean_trade_pct": mean_t,
        "pl_ratio": pl,
        "ret_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "csi300_pct": round(c_pct, 2),
        "excess_pct": round(ret_pct - c_pct, 2),
        "ex_top2_pct": round(ex2_ret, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": calmar,
        "sharpe": sharpe,
        "exposure_pct": round(float(sub_n["alloc"].mean() * 100.0), 1),
    }


def verify_kline_trades(tr_df: pd.DataFrame, one_way_bps: float = 30.0) -> dict:
    if tr_df.empty:
        return {"n_trades": 0, "max_diff_pp": 0.0, "pass": True}
    tks = sorted(tr_df["ticker"].astype(str).unique().tolist())
    tks_pa = pa.array(tks)
    frames = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(CNDB_DIR / fn)
        for batch in pf.iter_batches(batch_size=120_000, columns=["date", "ticker", "open", "close", "volume", "amount", "qfq_factor"]):
            b = batch.filter(pc.is_in(batch["ticker"], value_set=tks_pa))
            if b.num_rows == 0:
                continue
            df = b.to_pandas()
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            frames.append(df[["d", "ticker", "open", "close", "volume", "amount", "qfq_factor"]])
    kdf = pd.concat(frames, ignore_index=True).sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first")
    del frames
    gc.collect()

    by_t: dict[str, dict] = {}
    for tk, g in kdf.groupby("ticker", sort=False):
        g = g.sort_values("d").reset_index(drop=True)
        qf = g["qfq_factor"].to_numpy(np.float64)
        ao = g["open"].to_numpy(np.float64) / qf
        ac = g["close"].to_numpy(np.float64) / qf
        amt20 = pd.Series(g["amount"].to_numpy(np.float64) / 1e8).rolling(20, min_periods=10).mean().to_numpy(np.float64)
        by_t[str(tk)] = {"d_to_i": {str(x): i for i, x in enumerate(g["d"])}, "ao": ao, "ac": ac, "amt20": amt20}

    max_diff_pp = 0.0
    min_amt20 = 1e9
    for r in tr_df.itertuples(index=False):
        gd = by_t.get(str(r.ticker))
        assert gd is not None, f"Missing raw K-line for {r.ticker}"
        ie = gd["d_to_i"][str(r.entry_date)]
        ix = gd["d_to_i"][str(r.exit_date)]
        is_sig = gd["d_to_i"].get(str(r.signal_date), max(0, ie - 1))
        amt_sig = float(gd["amt20"][is_sig])
        if np.isfinite(amt_sig):
            min_amt20 = min(min_amt20, amt_sig)
        epx = float(gd["ao"][ie])
        xpx = float(gd["ac"][ix]) if str(r.reason) == "EOD_OPEN" else float(gd["ao"][ix])
        re_ret = calc_leg_ret(epx, xpx, one_way_bps)
        max_diff_pp = max(max_diff_pp, abs(re_ret - float(r.ret)) * 100.0)

    return {
        "n_trades": int(len(tr_df)),
        "max_diff_pp": round(max_diff_pp, 6),
        "min_signal_amt20_yi": round(min_amt20, 2) if min_amt20 < 1e8 else None,
        "pass": bool(max_diff_pp <= 0.01 and (min_amt20 >= 2.0 or min_amt20 > 1e8)),
    }


def compute_gap_benchmark(tr_5y: pd.DataFrame, one_way_bps: float = 30.0, cache_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    if tr_5y.empty:
        return tr_5y.copy(), {"n_trades": 0}
    cdir = cache_dir if cache_dir is not None else (Path(__file__).resolve().parent / "_cache_v6")
    dates = np.load(cdir / "dates.npy", allow_pickle=False)
    tickers = np.load(cdir / "tickers.npy", allow_pickle=False)
    d_to_i = {str(d): i for i, d in enumerate(dates)}
    ao = np.load(cdir / "adj_open.npy", mmap_mode="r")
    ac = np.load(cdir / "adj_close.npy", mmap_mode="r")
    ht = np.load(cdir / "has_trade.npy", mmap_mode="r")
    amt20 = np.load(cdir / "amt20_yi.npy", mmap_mode="r")
    is_st = np.load(cdir / "isST.npy", mmap_mode="r")
    dlst = np.load(cdir / "days_listed.npy", mmap_mode="r")
    unbuy = np.load(cdir / "unbuyable_open.npy", mmap_mode="r")

    bc_m, sc_m = cost_pair(one_way_bps)
    enriched = tr_5y.copy()
    t1_tks, t1_rets, t5_meds, t20_meds, rks, n_eligs, pcts = [], [], [], [], [], [], []
    for r in enriched.itertuples(index=False):
        ie = d_to_i.get(str(r.entry_date))
        ix = d_to_i.get(str(r.exit_date))
        if ie is None or ix is None or ie < 1:
            t1_tks.append(""); t1_rets.append(np.nan); t5_meds.append(np.nan); t20_meds.append(np.nan)
            rks.append(np.nan); n_eligs.append(0); pcts.append(np.nan)
            continue
        x_arr = ac[ix] if str(r.reason) == "EOD_OPEN" else ao[ix]
        e_ok = (
            ht[ie] & ht[ix]
            & np.isfinite(ao[ie]) & (ao[ie] > 0)
            & np.isfinite(x_arr) & (x_arr > 0)
            & np.isfinite(amt20[ie - 1]) & (amt20[ie - 1] >= 2.0)
            & (~is_st[ie]) & (dlst[ie] >= 60) & (~unbuy[ie])
        )
        js = np.flatnonzero(e_ok)
        if len(js) == 0:
            t1_tks.append(""); t1_rets.append(np.nan); t5_meds.append(np.nan); t20_meds.append(np.nan)
            rks.append(np.nan); n_eligs.append(0); pcts.append(np.nan)
            continue
        net_ret = (x_arr[js].astype(np.float64) * (1.0 - sc_m)) / (ao[ie, js].astype(np.float64) * (1.0 + bc_m)) - 1.0
        ord_idx = np.argsort(-net_ret, kind="mergesort")
        s_ret = net_ret[ord_idx]
        s_js = js[ord_idx]
        t1_tks.append(str(tickers[s_js[0]]))
        t1_rets.append(round(float(s_ret[0] * 100.0), 2))
        t5_meds.append(round(float(np.median(s_ret[:5]) * 100.0), 2))
        t20_meds.append(round(float(np.median(s_ret[:20]) * 100.0), 2))
        n_el = int(len(s_js))
        tk_hit = np.flatnonzero(tickers[s_js] == str(r.ticker))
        rk = int(tk_hit[0]) + 1 if len(tk_hit) else int((s_ret > float(r.ret)).sum()) + 1
        rks.append(rk); n_eligs.append(n_el); pcts.append(round(rk / max(n_el, 1) * 100.0, 2))

    enriched["mkt_top1_ticker"] = t1_tks
    enriched["mkt_top1_ret_pct"] = t1_rets
    enriched["mkt_top5_med_ret_pct"] = t5_meds
    enriched["mkt_top20_med_ret_pct"] = t20_meds
    enriched["our_ret_pct"] = (enriched["ret"] * 100.0).round(2)
    enriched["our_mkt_rank"] = rks
    enriched["mkt_eligible_n"] = n_eligs
    enriched["our_top_pct"] = pcts
    enriched["gap_vs_top1_pp"] = (enriched["mkt_top1_ret_pct"] - enriched["our_ret_pct"]).round(2)
    enriched["gap_vs_top5_med_pp"] = (enriched["mkt_top5_med_ret_pct"] - enriched["our_ret_pct"]).round(2)
    enriched["gap_vs_top20_med_pp"] = (enriched["mkt_top20_med_ret_pct"] - enriched["our_ret_pct"]).round(2)

    summary = {
        "n_trades": int(len(enriched)),
        "our_mean_ret_pct": round(float(enriched["our_ret_pct"].mean()), 2),
        "our_median_ret_pct": round(float(enriched["our_ret_pct"].median()), 2),
        "mkt_top1_mean_ret_pct": round(float(np.nanmean(t1_rets)), 2),
        "mkt_top5_med_mean_ret_pct": round(float(np.nanmean(t5_meds)), 2),
        "mkt_top20_med_mean_ret_pct": round(float(np.nanmean(t20_meds)), 2),
        "mean_gap_vs_top1_pp": round(float(enriched["gap_vs_top1_pp"].mean()), 2),
        "mean_gap_vs_top5_med_pp": round(float(enriched["gap_vs_top5_med_pp"].mean()), 2),
        "mean_gap_vs_top20_med_pp": round(float(enriched["gap_vs_top20_med_pp"].mean()), 2),
        "median_top_pct": round(float(np.nanmedian(pcts)), 2),
        "mean_top_pct": round(float(np.nanmean(pcts)), 2),
        "top_10pct_hit_rate_pct": round(float(np.mean(np.array(pcts) <= 10.0) * 100.0), 1),
        "top_5pct_hit_rate_pct": round(float(np.mean(np.array(pcts) <= 5.0) * 100.0), 1),
        "top_1pct_hit_rate_pct": round(float(np.mean(np.array(pcts) <= 1.0) * 100.0), 1),
    }
    return enriched, summary
