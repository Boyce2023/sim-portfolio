#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v51_s3_engine.py
V5.1-S3 Pure Non-Financial Single-Slot Main-Trend Leader Engine.

Strict Redlines:
  - 100% ZERO financial, valuation, cashflow, or low-volatility factors.
  - max_slots = 1, alloc_frac = 1.0 (100% single-slot conviction).
  - ZERO tight mechanical price stop-loss (-10%/-12%/-15%) and ZERO short-cycle 18/20d timer cuts.
  - Pure T signal -> T+1 adj_open execution, 30bps main / 80bps stress, unbuyable/unsellable deferrals.
  - Peak RSS < 1.8 GB, ZERO akshare/yfinance, ?mode=ro SQLite.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from dataclasses import dataclass, asdict
import gc
import json
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from nofin_sources import assert_hygiene_and_rss, load_exchange_dates  # noqa: E402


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


def rank01_slice(vals: np.ndarray, direction: int = 1) -> np.ndarray:
    out = np.full(len(vals), 0.5, dtype=np.float32)
    fin = np.isfinite(vals)
    k = int(fin.sum())
    if k < 5:
        return out
    sub = vals[fin].astype(np.float64)
    if np.std(sub) <= 1e-10:
        return out
    rk = ((rankdata(sub, method="average") - 0.5) / float(k)).astype(np.float32)
    if direction < 0:
        rk = np.float32(1.0) - rk
    out[fin] = rk
    return out


class NofinStore:
    """Compact contiguous per-ticker store (<900 MB RSS) for pure non-financial simulation."""

    def __init__(
        self,
        dates_trade: np.ndarray,
        d_idx: np.ndarray,
        t_id: np.ndarray,
        ticker_vocab: list[str],
        name_vocab: list[str],
        sw1_id: np.ndarray,
        sw1_vocab: list[str],
        sw2_id: np.ndarray,
        sw2_vocab: list[str],
        sw3_id: np.ndarray,
        sw3_vocab: list[str],
        cols: dict[str, np.ndarray],
        macro_df: pd.DataFrame,
    ):
        self.dates_trade = np.asarray(dates_trade, dtype=object)
        self.n_dates = len(self.dates_trade)
        self.date_to_idx = {str(d): i for i, d in enumerate(self.dates_trade)}
        self.n_rows = len(d_idx)
        self.d_idx = d_idx
        self.t_id = t_id
        self.ticker_vocab = ticker_vocab
        self.name_vocab = name_vocab
        self.sw1_id = sw1_id
        self.sw1_vocab = sw1_vocab
        self.sw2_id = sw2_id
        self.sw2_vocab = sw2_vocab
        self.sw3_id = sw3_id
        self.sw3_vocab = sw3_vocab
        self.cols = cols
        self.macro_df = macro_df

        self.ticker_slices: dict[str, tuple[int, int]] = {}
        if self.n_rows > 0:
            chg = np.flatnonzero(t_id[1:] != t_id[:-1]) + 1
            starts = np.concatenate([[0], chg])
            ends = np.concatenate([chg, [self.n_rows]])
            for s, e in zip(starts, ends):
                self.ticker_slices[self.ticker_vocab[int(t_id[s])]] = (int(s), int(e))

    def sw1_at(self, row: int) -> str:
        return self.sw1_vocab[int(self.sw1_id[row])]

    def sw2_at(self, row: int) -> str:
        return self.sw2_vocab[int(self.sw2_id[row])]

    def sw3_at(self, row: int) -> str:
        return self.sw3_vocab[int(self.sw3_id[row])]

    @classmethod
    def from_parquet(
        cls,
        panel_path: Path,
        macro_path: Path,
        cutoff_date: str | None = None,
        extra_cols: list[str] | None = None,
        cols_needed: list[str] | None = None,
    ) -> "NofinStore":
        base_cols = [
            "date", "ticker", "name", "sw1", "sw2", "sw3",
            "is_liq_2yi", "is_non_st", "is_listed_60d", "days_listed",
            "has_trade", "unbuyable_open", "unsellable_open", "isST", "reg_risk_60d",
            "raw_open", "raw_close", "prev_close",
            "adj_open", "adj_high", "adj_low", "adj_close",
            "ma5", "ma10", "ma20", "ma30", "ma60", "ma120",
            "ma20_slope5", "ma10_slope5", "ma30_slope5", "ma60_slope10",
            "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d", "ret_250d",
            "dist_hi60", "dist_hi120", "dist_hi250", "is_new_hi250",
            "pos_60d", "pos_120d", "max_washout_120", "amp_20d", "float_cap_yi", "is_20cm",
            "amt_yi", "amt5_yi", "amt20_yi", "amt60_yi", "amt_ratio_20d", "amt_5v20", "amt_20v60",
            "turn", "turn_20d", "turn_5v20", "turn_20v120",
            "up_dn_amt_20", "upside_asym_20", "trend_eff_20", "trend_eff_60", "up_day_frac_20",
            "zt_cnt_5d", "zt_cnt_20d", "zt_board_cnt",
            "pm_cnt", "pm_wt_sum", "pm_wt_chg_pp", "pm_net_reduce_cnt",
            "pm_new_cnt", "pm_heavy_add_cnt", "pm_cnt_qoq", "pm_prev4q_max", "pm_is_fresh_face",
            "broker_cov_30d", "broker_cov_180d", "broker_first_cov_30d", "broker_accel",
            "kpl_add_20d", "kpl_add_60d", "ir_mention_30d",
            "xq_cnt_5d", "xq_cnt_60d", "xq_1d_p95_pit", "gb_cnt_5d", "gb_cnt_60d", "gb_euph_5d",
            "indrep_30d_p95", "sw2_heat_z60", "sw2_mainline_z120", "sw2_flash_ir_res",
            "sw2_inst_lead_z3", "sw2_inst_minus_retail3", "sw2_early_golden", "sw2_retail_lag_rk", "sw2_br_first_cov",
            "us_sw1_r20", "us_sw1_ab20",
            "sw1_n_liq", "sw1_ew_r20", "sw1_ew_r60", "sw1_ew_amp20", "sw1_top5_r20", "sw1_pct_ab20", "sw1_pct_ab60",
            "sw1_pct_ab20_chg5d", "sw1_amt_share_5v60", "sw1_zt_pct_5d", "sw1_newhi60_pct", "sw1_mainline_sc", "sw1_elast_sc",
            "sw2_n_liq", "sw2_ew_r20", "sw2_ew_r60", "sw2_ew_amp20", "sw2_top5_r20", "sw2_pct_ab20", "sw2_pct_ab60",
            "sw2_pct_ab20_chg5d", "sw2_amt_share_5v60", "sw2_zt_pct_5d", "sw2_newhi60_pct", "sw2_mainline_sc", "sw2_elast_sc",
            "sw3_n_liq", "sw3_ew_r20", "sw3_ew_r60", "sw3_ew_amp20", "sw3_top5_r20", "sw3_pct_ab20", "sw3_mainline_sc", "sw3_elast_sc",
            "in_sw1_rk_r20", "in_sw1_rk_r60", "in_sw1_rk_dh250", "in_sw1_rk_amt20",
            "in_sw2_rk_r20", "in_sw2_rk_r60", "in_sw2_rk_dh250", "in_sw2_rk_amt20",
            "in_sw3_rk_r20", "in_sw3_rk_r60", "in_sw3_rk_dh250", "in_sw3_rk_amt20",
        ]
        if extra_cols:
            for c in extra_cols:
                if c not in base_cols:
                    base_cols.append(c)

        if cols_needed is not None:
            base_cols = list(dict.fromkeys(["date", "ticker", "name", "sw1", "sw2", "sw3"] + list(cols_needed)))
        pf = pq.ParquetFile(panel_path)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in base_cols if c in avail]
        macro_df = pd.read_parquet(macro_path).sort_values("date").reset_index(drop=True)
        if cutoff_date:
            macro_df = macro_df[macro_df["date"] <= cutoff_date].reset_index(drop=True)
        dates_trade = macro_df["date"].to_numpy(dtype=object)
        date_to_idx = {str(d): i for i, d in enumerate(dates_trade)}

        n_tot = 0
        for rg in range(pf.num_row_groups):
            d_s = pf.read_row_group(rg, columns=["date"])["date"].to_pandas()
            if cutoff_date:
                d_s = d_s[d_s <= cutoff_date]
            n_tot += len(d_s)
            del d_s

        str_cols = {"date", "ticker", "name", "sw1", "sw2", "sw3"}
        num_cols = [c for c in cols if c not in str_cols]
        schema = pf.schema_arrow

        def _dtype(nm: str) -> np.dtype:
            ft = schema.field(nm).type
            if pa.types.is_boolean(ft):
                return np.dtype(bool)
            if pa.types.is_int8(ft) or pa.types.is_int16(ft) or pa.types.is_int32(ft):
                return np.dtype(np.int32)
            return np.dtype(np.float32)

        d_idx_arr = np.empty(n_tot, dtype=np.int32)
        t_id_arr = np.empty(n_tot, dtype=np.int32)
        sw1_id_arr = np.empty(n_tot, dtype=np.int16)
        sw2_id_arr = np.empty(n_tot, dtype=np.int16)
        sw3_id_arr = np.empty(n_tot, dtype=np.int16)
        num_arrays = {c: np.empty(n_tot, dtype=_dtype(c)) for c in num_cols}

        ticker_vocab: list[str] = []
        name_vocab: list[str] = []
        tkr_to_id: dict[str, int] = {}
        sw1_vocab, sw1_to_id = [], {}
        sw2_vocab, sw2_to_id = [], {}
        sw3_vocab, sw3_to_id = [], {}

        pos = 0
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            if cutoff_date:
                df = df[df["date"] <= cutoff_date]
            m = len(df)
            if m == 0:
                continue
            d_idx_arr[pos : pos + m] = df["date"].map(date_to_idx).to_numpy(dtype=np.int32)
            # Encode ticker + name cleanly
            t_codes = df["ticker"].astype(str).tolist()
            nm_vals = df["name"].astype(str).tolist() if "name" in df.columns else t_codes
            t_out = np.empty(m, dtype=np.int32)
            for k_i, (ts, ns) in enumerate(zip(t_codes, nm_vals)):
                tid = tkr_to_id.get(ts)
                if tid is None:
                    tid = len(ticker_vocab)
                    ticker_vocab.append(ts)
                    name_vocab.append(ns)
                    tkr_to_id[ts] = tid
                t_out[k_i] = tid
            t_id_arr[pos : pos + m] = t_out

            for col_name, vocab, vmap, dst in [
                ("sw1", sw1_vocab, sw1_to_id, sw1_id_arr),
                ("sw2", sw2_vocab, sw2_to_id, sw2_id_arr),
                ("sw3", sw3_vocab, sw3_to_id, sw3_id_arr),
            ]:
                cats = pd.Categorical(df[col_name])
                lmap = np.empty(len(cats.categories), dtype=dst.dtype)
                for k_i, cv in enumerate(cats.categories):
                    sv = str(cv)
                    idx_v = vmap.get(sv)
                    if idx_v is None:
                        idx_v = len(vocab)
                        vocab.append(sv)
                        vmap[sv] = idx_v
                    lmap[k_i] = idx_v
                dst[pos : pos + m] = lmap[cats.codes]

            for c in num_cols:
                num_arrays[c][pos : pos + m] = df[c].to_numpy(dtype=num_arrays[c].dtype, copy=False)
            pos += m
            del df
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

        # Sort globally by (t_id, d_idx) if not already strictly ordered
        if n_tot > 1 and not np.all((t_id_arr[:-1] < t_id_arr[1:]) | ((t_id_arr[:-1] == t_id_arr[1:]) & (d_idx_arr[:-1] <= d_idx_arr[1:]))):
            order = np.lexsort((d_idx_arr, t_id_arr))
            d_idx_arr = d_idx_arr[order]
            t_id_arr = t_id_arr[order]
            sw1_id_arr = sw1_id_arr[order]
            sw2_id_arr = sw2_id_arr[order]
            sw3_id_arr = sw3_id_arr[order]
            for c in num_cols:
                num_arrays[c] = num_arrays[c][order]
            del order
            gc.collect()

        return cls(
            dates_trade=dates_trade,
            d_idx=d_idx_arr,
            t_id=t_id_arr,
            ticker_vocab=ticker_vocab,
            name_vocab=name_vocab,
            sw1_id=sw1_id_arr,
            sw1_vocab=sw1_vocab,
            sw2_id=sw2_id_arr,
            sw2_vocab=sw2_vocab,
            sw3_id=sw3_id_arr,
            sw3_vocab=sw3_vocab,
            cols=num_arrays,
            macro_df=macro_df,
        )


def find_next_bar(store: NofinStore, cur_row: int, end_row: int, target_di: int) -> int:
    lo, hi = cur_row, end_row - 1
    d_col = store.d_idx
    if lo > hi:
        return -1
    if int(d_col[lo]) == target_di:
        return lo
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = int(d_col[mid])
        if v == target_di:
            return mid
        if v < target_di:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@dataclass
class V51Config:
    config_id: str = "V51_S3_NOFIN"
    one_way_bps: float = 30.0
    score_min: float = 0.72
    cooldown_days: int = 3
    max_hold_days: int = 120
    # Entry gap bounds (avoid opening chasing > +5% on 10cm / > +7% on 20cm)
    gap_lo: float = -0.04
    gap_hi_10cm: float = 0.05
    gap_hi_20cm: float = 0.07
    # Pure trend & climax exit settings (ZERO tight mechanical price stop-loss!)
    exit_ma_mode: str = "MA20_SLOPE_NEG"  # "MA20_SLOPE_NEG", "MA30_SLOPE_NEG", "MA60", "MA20_OR_MA30"
    min_hold_trend_days: int = 5          # prevent 1-2 day false shakeout before trend breathes
    consec_below_ma20_days: int = 0       # 0=off; N>0 exits after N consecutive closes < MA20
    enable_pm_crowd_exit: bool = True
    pm_crowd_cnt: int = 11
    enable_euphoria_exit: bool = True
    euphoria_gain_min: float = 0.35
    trail_unlock_gain: float = 0.40
    trail_dd_pct: float = 0.18
    enable_sector_collapse_exit: bool = True
    sector_collapse_pma20: float = 0.30
    enable_rotation_swap: bool = False
    swap_min_hold: int = 30
    swap_barrier: float = 0.10


def simulate_v51_nofin(
    store: NofinStore,
    by_day: dict[int, tuple[np.ndarray, np.ndarray]],
    cfg: V51Config,
    macro_gate_vec: np.ndarray | None = None,
    max_t: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal 100% single-slot (max_slots=1, alloc=1.0) non-financial simulator."""
    cols = store.cols
    n_dates = min(store.n_dates, max_t) if max_t is not None else store.n_dates

    d_idx_c = store.d_idx
    ao_c = cols["adj_open"]
    ah_c = cols["adj_high"]
    ac_c = cols["adj_close"]
    unbuy_c = cols["unbuyable_open"]
    unsell_c = cols["unsellable_open"]
    is_st_c = cols["isST"]
    reg_risk_c = cols["reg_risk_60d"]
    is_20_c = cols["is_20cm"]
    ma10_c = cols["ma10"]
    ma20_c = cols["ma20"]
    ma30_c = cols["ma30"]
    ma60_c = cols["ma60"]
    ma20_sl_c = cols["ma20_slope5"]
    ma30_sl_c = cols["ma30_slope5"]
    ret1_c = cols["ret_1d"]
    ret20_c = cols["ret_20d"]
    amtr_c = cols["amt_ratio_20d"]
    pm_cnt_c = cols["pm_cnt"]
    pm_nred_c = cols["pm_net_reduce_cnt"]
    xq5_c = cols["xq_cnt_5d"]
    xq60_c = cols["xq_cnt_60d"]
    xq_p95_c = cols["xq_1d_p95_pit"]
    gb_e_c = cols["gb_euph_5d"]
    irp_c = cols["indrep_30d_p95"]
    sw2_pma20_c = cols["sw2_pct_ab20"]
    sw2_sc_c = cols["sw2_mainline_sc"]
    sw2_rlag_c = cols["sw2_retail_lag_rk"]

    pos: dict[str, Any] | None = None
    pending_entry: dict[str, Any] | None = None
    last_exit_di: int = -10_000
    trades: list[dict] = []
    tid_seq = 0

    for di in range(n_dates):
        d_str = str(store.dates_trade[di])

        # 1. Execute pending exit at day di open
        if pos is not None:
            row = find_next_bar(store, pos["ent_row"], pos["e_row"], di)
            if row >= 0 and int(d_idx_c[row]) == di:
                pos["cur_row"] = row
                if pos["pending_exit"]:
                    if bool(unsell_c[row]):
                        pos["dt_defer_days"] += 1
                    else:
                        ex_px = float(ao_c[row])
                        r_val = calc_leg_ret(pos["entry_px"], ex_px, cfg.one_way_bps)
                        trades.append({
                            "config_id": cfg.config_id,
                            "trade_id": pos["trade_id"],
                            "signal_date": pos["signal_date"],
                            "entry_date": pos["entry_date"],
                            "exit_date": d_str,
                            "ticker": pos["ticker"],
                            "name": pos["name"],
                            "sw1": pos["sw1"],
                            "sw2": pos["sw2"],
                            "sw3": pos["sw3"],
                            "reason": pos["pending_exit"],
                            "alloc_frac": 1.0,
                            "ret": float(r_val),
                            "hold_days": int(di - pos["entry_di"]),
                            "entry_px": float(pos["entry_px"]),
                            "exit_px": float(ex_px),
                            "score": float(pos["score"]),
                            "peak_gain": float(pos["peak_gain"]),
                            "min_gain": float(pos["min_gain"]),
                            "dt_defer_days": int(pos["dt_defer_days"]),
                        })
                        pos = None
                        last_exit_di = di

        # 2. Execute pending entry at day di open if slot empty
        if pos is None and pending_entry is not None:
            tkr = pending_entry["ticker"]
            s_row, e_row = store.ticker_slices[tkr]
            ent_row = find_next_bar(store, pending_entry["sig_row"], e_row, di)
            if ent_row >= 0 and int(d_idx_c[ent_row]) == di:
                if not bool(unbuy_c[ent_row]):
                    ao_v = float(ao_c[ent_row])
                    gap_v = ao_v / max(pending_entry["sig_ac"], 1e-6) - 1.0
                    is20 = bool(is_20_c[ent_row])
                    g_hi = cfg.gap_hi_20cm if is20 else cfg.gap_hi_10cm
                    if np.isfinite(ao_v) and ao_v > 0 and (cfg.gap_lo <= gap_v <= g_hi):
                        tid_seq += 1
                        pos = {
                            "trade_id": tid_seq,
                            "ticker": tkr,
                            "name": store.name_vocab[int(store.t_id[ent_row])],
                            "sw1": store.sw1_at(ent_row),
                            "sw2": store.sw2_at(ent_row),
                            "sw3": store.sw3_at(ent_row),
                            "signal_date": pending_entry["signal_date"],
                            "entry_date": d_str,
                            "entry_di": di,
                            "ent_row": ent_row,
                            "cur_row": ent_row,
                            "e_row": e_row,
                            "entry_px": ao_v,
                            "score": pending_entry["score"],
                            "peak_ac": ao_v,
                            "peak_gain": 0.0,
                            "min_gain": 0.0,
                            "pending_exit": "",
                            "dt_defer_days": 0,
                            "seen_ab_ma60": bool(np.isfinite(ma60_c[ent_row]) and ao_v > float(ma60_c[ent_row])),
                            "below_ma20_streak": 0,
                        }
            pending_entry = None

        # 3. EOD di signal evaluation for T+1 open
        is_last_bar = (di == n_dates - 1)
        if pos is not None:
            row = pos["cur_row"]
            if int(d_idx_c[row]) == di:
                ac_v = float(ac_c[row])
                ah_v = float(ah_c[row])
                if np.isfinite(ac_v) and ac_v > 0:
                    pos["peak_ac"] = max(pos["peak_ac"], ac_v)
                    cur_g = ac_v / pos["entry_px"] - 1.0
                    hi_g = (ah_v / pos["entry_px"] - 1.0) if np.isfinite(ah_v) else cur_g
                    pos["peak_gain"] = max(pos["peak_gain"], hi_g, cur_g)
                    pos["min_gain"] = min(pos["min_gain"], cur_g)
                    hold_d = di - pos["entry_di"]
                    if np.isfinite(ma60_c[row]) and ac_v > float(ma60_c[row]):
                        pos["seen_ab_ma60"] = True
                    if np.isfinite(ma20_c[row]) and ac_v < float(ma20_c[row]):
                        pos["below_ma20_streak"] += 1
                    else:
                        pos["below_ma20_streak"] = 0

                    if not pos["pending_exit"]:
                        rsn = ""
                        ma10 = float(ma10_c[row])
                        ma20 = float(ma20_c[row])
                        ma30 = float(ma30_c[row])
                        ma60 = float(ma60_c[row])
                        m20_sl = float(ma20_sl_c[row])
                        m30_sl = float(ma30_sl_c[row])
                        r1 = float(ret1_c[row]) if np.isfinite(ret1_c[row]) else 0.0
                        amtr = float(amtr_c[row]) if np.isfinite(amtr_c[row]) else 1.0

                        # (a) Non-financial compliance/risk hygiene exit
                        if int(is_st_c[row]) > 0 or bool(reg_risk_c[row]):
                            rsn = "EXIT_NONFIN_REG_OR_ST"
                        # (b) High-gain euphoria / climax top exit
                        elif cfg.enable_euphoria_exit and pos["peak_gain"] >= cfg.euphoria_gain_min:
                            xq5 = float(xq5_c[row]) if np.isfinite(xq5_c[row]) else 0.0
                            xq60 = float(xq60_c[row]) if np.isfinite(xq60_c[row]) else 0.0
                            xq_surge = (xq5 / max(xq60 / 12.0, 0.5)) if np.isfinite(xq60_c[row]) else 0.0
                            xq_p95 = float(xq_p95_c[row]) if np.isfinite(xq_p95_c[row]) else 0.0
                            gbe = float(gb_e_c[row]) if np.isfinite(gb_e_c[row]) else 0.0
                            irp = float(irp_c[row]) if np.isfinite(irp_c[row]) else 0.0
                            rlag = float(sw2_rlag_c[row]) if np.isfinite(sw2_rlag_c[row]) else 0.5
                            euph_hit = (xq_surge >= 2.5 and xq5 >= 3) or (xq_p95 > 0.5) or (gbe >= 2.0) or (rlag >= 0.85 and irp > 0.5)
                            exhaust = ((r1 <= -0.025) and (amtr >= 1.5)) or (np.isfinite(ma10) and ac_v < ma10) or (ac_v <= pos["peak_ac"] * 0.90)
                            if euph_hit and exhaust:
                                rsn = "EXIT_EUPHORIA_CLIMAX"
                        # (c) Trailing profit lock after large main wave
                        if not rsn and pos["peak_gain"] >= cfg.trail_unlock_gain:
                            if ac_v <= pos["peak_ac"] * (1.0 - cfg.trail_dd_pct):
                                rsn = "EXIT_TRAIL_PEAK_LOCK"
                        # (d) Top-50 PM >= 11 crowded net reduction
                        if not rsn and cfg.enable_pm_crowd_exit:
                            pmc = float(pm_cnt_c[row]) if np.isfinite(pm_cnt_c[row]) else 0.0
                            pmr = float(pm_nred_c[row]) if np.isfinite(pm_nred_c[row]) else 0.0
                            if pmc >= cfg.pm_crowd_cnt and pmr > 0.0 and (not np.isfinite(ma20) or ac_v < ma20):
                                rsn = "EXIT_PM_CROWD_REDUCE"
                        # (e) Structural trend breakdown (zero tight -12% hard stop!)
                        if not rsn and hold_d >= cfg.min_hold_trend_days:
                            if cfg.exit_ma_mode == "MA20_SLOPE_NEG":
                                if np.isfinite(ma20) and np.isfinite(m20_sl) and ac_v < ma20 and m20_sl < 0.0:
                                    rsn = "EXIT_MA20_SLOPE_BREAK"
                                elif cfg.consec_below_ma20_days > 0 and pos["below_ma20_streak"] >= cfg.consec_below_ma20_days:
                                    rsn = "EXIT_MA20_CONSEC_BREAK"
                                elif np.isfinite(ma60) and ac_v < ma60 and hold_d >= 15 and (pos["seen_ab_ma60"] or (np.isfinite(m20_sl) and m20_sl < 0.0)):
                                    rsn = "EXIT_MA60_BREAK"
                            elif cfg.exit_ma_mode == "MA30_SLOPE_NEG":
                                if np.isfinite(ma30) and np.isfinite(m30_sl) and ac_v < ma30 and m30_sl < 0.0:
                                    rsn = "EXIT_MA30_SLOPE_BREAK"
                                elif np.isfinite(ma60) and ac_v < ma60 and hold_d >= 15 and (pos["seen_ab_ma60"] or (np.isfinite(m20_sl) and m20_sl < 0.0)):
                                    rsn = "EXIT_MA60_BREAK"
                            elif cfg.exit_ma_mode == "MA60":
                                if np.isfinite(ma60) and ac_v < ma60:
                                    rsn = "EXIT_MA60_BREAK"
                            elif cfg.exit_ma_mode == "MA20_OR_MA30":
                                if (np.isfinite(ma30) and ac_v < ma30 and amtr >= 1.2) or (np.isfinite(ma20) and np.isfinite(m20_sl) and ac_v < ma20 and m20_sl < -0.005):
                                    rsn = "EXIT_TREND_BREAK"
                        # (f) Sector mainline collapse while holding below MA20
                        if not rsn and cfg.enable_sector_collapse_exit and hold_d >= 10:
                            pma20 = float(sw2_pma20_c[row]) if np.isfinite(sw2_pma20_c[row]) else 0.5
                            sw2sc = float(sw2_sc_c[row]) if np.isfinite(sw2_sc_c[row]) else 0.5
                            if pma20 < cfg.sector_collapse_pma20 and sw2sc < 0.40 and np.isfinite(ma20) and ac_v < ma20:
                                rsn = "EXIT_SECTOR_COLLAPSE"
                        # (g) Horizon cap
                        if not rsn and hold_d >= cfg.max_hold_days:
                            rsn = "EXIT_HORIZON_CAP"
                        # (h) Natural rotation swap when current stock stalls & better leader scores higher
                        if not rsn and cfg.enable_rotation_swap and hold_d >= cfg.swap_min_hold and not is_last_bar:
                            r20 = float(ret20_c[row]) if np.isfinite(ret20_c[row]) else 0.0
                            if r20 < 0.05 and np.isfinite(ma10) and ac_v < ma10:
                                gate_ok = True if macro_gate_vec is None else (float(macro_gate_vec[di]) > 0.5)
                                if gate_ok and di in by_day:
                                    rows_d, sc_d = by_day[di]
                                    if len(rows_d) > 0 and float(sc_d[0]) >= max(cfg.score_min, pos["score"] + cfg.swap_barrier):
                                        rsn = "EXIT_ROTATE_LEADER"
                        if rsn:
                            pos["pending_exit"] = rsn

        # 4. EOD di candidate scan if slot empty and not last bar
        if pos is None and pending_entry is None and not is_last_bar and (di - last_exit_di) >= cfg.cooldown_days:
            gate_ok = True if macro_gate_vec is None else (float(macro_gate_vec[di]) > 0.5)
            if gate_ok and di in by_day:
                rows_d, sc_d = by_day[di]
                if len(rows_d) > 0:
                    # Pick highest-scoring eligible candidate (skip if unbuyable won't be known until open, so take rank 1!)
                    top_r = int(rows_d[0])
                    top_sc = float(sc_d[0])
                    if top_sc >= cfg.score_min:
                        pending_entry = {
                            "ticker": store.ticker_vocab[int(store.t_id[top_r])],
                            "sig_row": top_r,
                            "sig_ac": float(ac_c[top_r]),
                            "signal_date": d_str,
                            "score": top_sc,
                        }

    # Final EOD mark if position still open
    if pos is not None:
        last_di = n_dates - 1
        row_f = pos["cur_row"]
        ex_px = float(ac_c[row_f])
        r_val = calc_leg_ret(pos["entry_px"], ex_px, cfg.one_way_bps)
        trades.append({
            "config_id": cfg.config_id,
            "trade_id": pos["trade_id"],
            "signal_date": pos["signal_date"],
            "entry_date": pos["entry_date"],
            "exit_date": str(store.dates_trade[last_di]),
            "ticker": pos["ticker"],
            "name": pos["name"],
            "sw1": pos["sw1"],
            "sw2": pos["sw2"],
            "sw3": pos["sw3"],
            "reason": "EOD_OPEN",
            "alloc_frac": 1.0,
            "ret": float(r_val),
            "hold_days": int(last_di - pos["entry_di"]),
            "entry_px": float(pos["entry_px"]),
            "exit_px": float(ex_px),
            "score": float(pos["score"]),
            "peak_gain": float(pos["peak_gain"]),
            "min_gain": float(pos["min_gain"]),
            "dt_defer_days": int(pos["dt_defer_days"]),
        })

    tr_df = pd.DataFrame(trades)
    nav_df = build_daily_nav(store, tr_df, cfg.one_way_bps, max_t=n_dates)
    return tr_df, nav_df


def build_daily_nav(
    store: NofinStore,
    tr_df: pd.DataFrame,
    one_way_bps: float,
    max_t: int | None = None,
) -> pd.DataFrame:
    """Exact daily MTM NAV series matching universal audit methodology."""
    n_dates = min(store.n_dates, max_t) if max_t is not None else store.n_dates
    dates_sub = store.dates_trade[:n_dates]
    m_df = store.macro_df.iloc[:n_dates].reset_index(drop=True)
    c3_o = m_df["csi300_open"].to_numpy(np.float64)
    c3_c = m_df["csi300_close"].to_numpy(np.float64)
    c3_ret = np.zeros(n_dates, dtype=np.float64)
    c3_ret[0] = c3_c[0] / max(c3_o[0], 1e-9) - 1.0
    c3_ret[1:] = c3_c[1:] / np.maximum(c3_c[:-1], 1e-9) - 1.0

    bc, sc = cost_pair(one_way_bps)
    port_ret = np.zeros(n_dates, dtype=np.float64)
    alloc_vec = np.zeros(n_dates, dtype=np.float64)
    last_cal = str(dates_sub[-1])

    if not tr_df.empty:
        ao_c, ac_c, d_idx_c = store.cols["adj_open"], store.cols["adj_close"], store.d_idx
        for tr in tr_df.itertuples(index=False):
            tkr = str(tr.ticker)
            sl = store.ticker_slices.get(tkr)
            if sl is None:
                continue
            s_row, e_row = sl
            e_di = store.date_to_idx.get(str(tr.entry_date))
            x_di = store.date_to_idx.get(min(str(tr.exit_date), last_cal))
            if e_di is None or x_di is None:
                continue
            is_eod_open = str(tr.reason) == "EOD_OPEN"
            r_ent = find_next_bar(store, s_row, e_row, e_di)
            if r_ent < 0:
                continue
            prev_val = float(ao_c[r_ent]) * (1.0 + bc)
            if prev_val <= 0 or not np.isfinite(prev_val):
                continue
            for rr in range(r_ent, e_row):
                di = int(d_idx_c[rr])
                if di > x_di or di >= n_dates:
                    break
                if di == x_di and not is_eod_open:
                    px_now = float(ao_c[rr]) * (1.0 - sc)
                    port_ret[di] += px_now / max(prev_val, 1e-12) - 1.0
                    alloc_vec[di] += 1.0
                    break
                px_c = float(ac_c[rr])
                if di == x_di and is_eod_open:
                    px_c *= (1.0 - sc)
                port_ret[di] += px_c / max(prev_val, 1e-12) - 1.0
                alloc_vec[di] += 1.0
                prev_val = px_c

    return pd.DataFrame({
        "date": dates_sub,
        "port_ret": port_ret,
        "nav": np.cumprod(1.0 + port_ret),
        "alloc": np.minimum(alloc_vec, 1.0),
        "csi300_ret": c3_ret,
        "csi300_nav": np.cumprod(1.0 + c3_ret),
    })


def summarize_window(nav_df: pd.DataFrame, tr_df: pd.DataFrame, d_start: str, d_end: str) -> dict:
    """Compute MTM window metrics + trade WR/PL + CSI300 net excess."""
    m = (nav_df["date"] >= d_start) & (nav_df["date"] <= d_end)
    sub_n = nav_df[m]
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
    yrs = max(len(pr) / 243.0, 0.25)
    cagr = (float(nav_w[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav_w[-1] > 0 else -100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else (99.0 if cagr > 0 else 0.0)
    sd = float(np.std(pr))
    sharpe = round(float(np.mean(pr) / sd * np.sqrt(243.0)), 2) if sd > 1e-9 else 0.0

    sub_t = tr_df[(tr_df["entry_date"] >= d_start) & (tr_df["entry_date"] <= d_end)] if not tr_df.empty else pd.DataFrame()
    nt = int(len(sub_t))
    if nt > 0:
        ra = sub_t["ret"].to_numpy(np.float64)
        wins, losses = ra[ra > 0], ra[ra <= 0]
        wr = round(float(np.mean(ra > 0) * 100.0), 1)
        mean_t = round(float(np.mean(ra) * 100.0), 2)
        pl = round(float(np.mean(wins)) / abs(float(np.mean(losses))), 2) if (len(wins) and len(losses) and abs(float(np.mean(losses))) > 1e-9) else (99.0 if not len(losses) else 0.0)
    else:
        wr, mean_t, pl = None, None, None
    return {
        "n_trades": nt,
        "wr_pct": wr,
        "mean_trade_pct": mean_t,
        "pl_ratio": pl,
        "ret_pct": round(ret_pct, 2),
        "csi300_pct": round(c_pct, 2),
        "excess_pct": round(ret_pct - c_pct, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": calmar,
        "sharpe": sharpe,
        "exposure_pct": round(float(sub_n["alloc"].mean() * 100.0), 1),
    }
