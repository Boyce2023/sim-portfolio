"""S3_MainTrendLeader E6 Staged Anti-Premature-Sell Exit Engine (V4 Production).

Faithfully implements research_track/wave11_s3_exit_and_relay/s3_exit_rules_v4.json:
- Strictly EOD T signal -> T+1 adj_open execution (no hi==lo lookahead)
- Limit-down / suspension deferral (DtDefer) tracking exact defer days
- Priority state machine: EARLY_STOP > TERMINAL_100_EXIT > STAGED_TRIM_50 > WASHOUT_HOLD_SHIELD > TRAIL_MA60_FLOOR > HORIZON_CAP
- Supports both E0_FIXED_HOLD baseline vs E6_STAGED_V4 + per-leg ablation switches
- Zero parameter optimization: built-in zero-tuning baseline breakout smoke test only
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from s3_pit_hygiene import W1_OUT_DIR, assert_no_forbidden_imports, assert_rss_budget
from s3_macro_builder import load_exchange_dates

E6_PANEL_COLS = [
    "date", "ticker", "sw1_name", "sw2_name", "is_tmt",
    "is_liq_2yi", "is_non_st", "is_listed_60d", "is_s3_trend_pool",
    "has_trade", "unbuyable_open", "unsellable_open",
    "raw_open", "raw_close", "prev_close", "adj_open", "adj_close",
    "ma20", "ma30", "ma60", "ma120", "is_new_high_250d",
    "is_bull_align_20_60_120", "amt20_yi", "amt_ratio_20d", "turn",
    "float_mv_yi", "total_mv_yi",
    "inv_minus_rev_yoy", "gm_q_qoq", "stmt_notice_int",
    "preann_bad_exit_flag", "preann_notice_int",
    "top50_pm_cnt", "top50_pm_wt_chg_pp", "top50_pm_reduce_cnt", "top50_pm_net_reduce_cnt", "pm_pit_avail_int",
    "xq_cnt_5d", "xq_1d_p95_pit", "gb_cnt_5d", "gb_euph_5d", "indrep_30d_p95",
]


@dataclass
class E6Config:
    mode: str = "E6_STAGED_V4"  # "E6_STAGED_V4" or "E0_FIXED_HOLD"
    max_hold_days: int = 180    # E6 horizon cap (or fixed hold days for E0)
    early_stop_pct: float = 0.12
    early_stop_gain_cap: float = 0.15
    trim_gain_thresh: float = 0.40
    enable_early_stop: bool = True
    enable_terminal_exits: bool = True
    enable_pm_cut: bool = True
    enable_fund_cracks: bool = True
    enable_heavy_ma30: bool = True
    enable_staged_trim: bool = True
    enable_xq_p95_trim: bool = False  # Option to trigger TRIM_01 on rolling xq_1d_p95_pit too
    enable_washout_shield: bool = True
    enable_ma60_floor: bool = True
    one_way_bps: float = 30.0   # Round-trip execution cost in bps (matches v4_universal_double_audit base_bps=30)


class S3PanelStore:
    """Compact contiguous per-ticker store streamed with zero Python-string bloat (<1.1 GB RSS)."""

    def __init__(
        self,
        dates_ev: np.ndarray,
        d_idx: np.ndarray,
        t_id: np.ndarray,
        ticker_vocab: list[str],
        sw1_id: np.ndarray,
        sw1_vocab: list[str],
        sw2_id: np.ndarray,
        sw2_vocab: list[str],
        cols: dict[str, np.ndarray],
    ):
        self.dates_ev = np.asarray(dates_ev, dtype=object)
        self.n_dates = len(self.dates_ev)
        self.date_to_idx = {str(d): i for i, d in enumerate(self.dates_ev)}
        self.date_ints = np.array([int(str(d).replace("-", "")) for d in self.dates_ev], dtype=np.int32)
        self.n_rows = len(d_idx)
        self.d_idx = d_idx
        self.t_id = t_id
        self.ticker_vocab = ticker_vocab
        self.sw1_id = sw1_id
        self.sw1_vocab = sw1_vocab
        self.sw2_id = sw2_id
        self.sw2_vocab = sw2_vocab
        self.cols = cols

        self.ticker_slices: dict[str, tuple[int, int]] = {}
        if self.n_rows > 0:
            chg = np.flatnonzero(t_id[1:] != t_id[:-1]) + 1
            starts = np.concatenate([[0], chg])
            ends = np.concatenate([chg, [self.n_rows]])
            for s, e in zip(starts, ends):
                t_name = self.ticker_vocab[int(t_id[s])]
                self.ticker_slices[t_name] = (int(s), int(e))

    def sw1_at(self, row: int) -> str:
        return self.sw1_vocab[int(self.sw1_id[row])]

    def sw2_at(self, row: int) -> str:
        return self.sw2_vocab[int(self.sw2_id[row])]

    @classmethod
    def from_parquet(
        cls,
        panel_path: Path = W1_OUT_DIR / "s3_base_panel_2016_2026_pit.parquet",
        cutoff_date: str | None = None,
        extra_cols: list[str] | None = None,
        cols_override: list[str] | None = None,
    ) -> "S3PanelStore":
        pf = pq.ParquetFile(panel_path)
        avail = set(pf.schema_arrow.names)
        base_cols = cols_override if cols_override is not None else E6_PANEL_COLS
        cols = [c for c in base_cols if c in avail]
        if extra_cols:
            for c in extra_cols:
                if c in avail and c not in cols:
                    cols.append(c)

        _, dates_ev_full = load_exchange_dates(cutoff_date)
        date_to_idx_full = {str(d): i for i, d in enumerate(dates_ev_full)}

        # Pass 1 (cheap date scan only): exact kept row count & max date
        n_tot = 0
        max_d_str = ""
        for rg in range(pf.num_row_groups):
            d_s = pf.read_row_group(rg, columns=["date"])["date"].to_pandas()
            if cutoff_date:
                d_s = d_s[d_s <= cutoff_date]
            if len(d_s) > 0:
                n_tot += len(d_s)
                m = str(d_s.max())
                if m > max_d_str:
                    max_d_str = m
            del d_s
        pa.default_memory_pool().release_unused()

        dates_ev = dates_ev_full[dates_ev_full <= max_d_str] if max_d_str else dates_ev_full
        date_to_idx = {str(d): i for i, d in enumerate(dates_ev)}
        num_cols = [c for c in cols if c not in {"date", "ticker", "sw1_name", "sw2_name"}]
        arrow_schema = pf.schema_arrow

        def _np_dtype_for(name: str) -> np.dtype:
            ft = arrow_schema.field(name).type
            if pa.types.is_boolean(ft):
                return np.dtype(bool)
            if pa.types.is_int32(ft) or pa.types.is_int16(ft) or pa.types.is_int8(ft):
                return np.dtype(np.int32)
            return np.dtype(np.float32)

        d_idx_arr = np.empty(n_tot, dtype=np.int32)
        t_id_arr = np.empty(n_tot, dtype=np.int32)
        sw1_id_arr = np.empty(n_tot, dtype=np.int16)
        sw2_id_arr = np.empty(n_tot, dtype=np.int16)
        num_arrays = {c: np.empty(n_tot, dtype=_np_dtype_for(c)) for c in num_cols}

        ticker_vocab: list[str] = []
        tkr_to_id: dict[str, int] = {}
        sw1_vocab: list[str] = []
        sw1_to_id: dict[str, int] = {}
        sw2_vocab: list[str] = []
        sw2_to_id: dict[str, int] = {}

        # Pass 2: stream row-groups directly into preallocated typed arrays (zero DataFrame bloat!)
        pos = 0
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            df = tbl.to_pandas()
            del tbl
            if cutoff_date:
                df = df[df["date"] <= cutoff_date]
            m = len(df)
            if m == 0:
                del df
                continue

            d_idx_arr[pos : pos + m] = df["date"].map(date_to_idx).to_numpy(dtype=np.int32)
            # Encode ticker / sw1 / sw2 via unique per-RG lookup (fast!)
            for col_name, vocab, vmap, dst in [
                ("ticker", ticker_vocab, tkr_to_id, t_id_arr),
                ("sw1_name", sw1_vocab, sw1_to_id, sw1_id_arr),
                ("sw2_name", sw2_vocab, sw2_to_id, sw2_id_arr),
            ]:
                cats = pd.Categorical(df[col_name])
                local_map = np.empty(len(cats.categories), dtype=dst.dtype)
                for k_i, cat_val in enumerate(cats.categories):
                    s_val = str(cat_val)
                    idx_v = vmap.get(s_val)
                    if idx_v is None:
                        idx_v = len(vocab)
                        vocab.append(s_val)
                        vmap[s_val] = idx_v
                    local_map[k_i] = idx_v
                dst[pos : pos + m] = local_map[cats.codes]

            for c in num_cols:
                num_arrays[c][pos : pos + m] = df[c].to_numpy(dtype=num_arrays[c].dtype, copy=False)

            pos += m
            del df
            pa.default_memory_pool().release_unused()

        assert pos == n_tot, f"Row count mismatch: {pos} vs {n_tot}"
        # Verify ticker contiguous grouping; reorder ONLY if parquet wasn't ticker-grouped
        if n_tot > 1:
            is_grouped = np.all(t_id_arr[1:] >= t_id_arr[:-1])
            if not is_grouped:
                order = np.lexsort((d_idx_arr, t_id_arr))
                d_idx_arr = d_idx_arr[order]
                t_id_arr = t_id_arr[order]
                sw1_id_arr = sw1_id_arr[order]
                sw2_id_arr = sw2_id_arr[order]
                for c in num_cols:
                    num_arrays[c] = num_arrays[c][order]
                del order
        gc.collect()
        return cls(
            dates_ev=dates_ev,
            d_idx=d_idx_arr,
            t_id=t_id_arr,
            ticker_vocab=ticker_vocab,
            sw1_id=sw1_id_arr,
            sw1_vocab=sw1_vocab,
            sw2_id=sw2_id_arr,
            sw2_vocab=sw2_vocab,
            cols=num_arrays,
        )


def _find_next_bar(store: S3PanelStore, s_row: int, e_row: int, min_d_idx: int) -> int:
    """Binary search first traded row index in [s_row, e_row) with d_idx >= min_d_idx; -1 if none."""
    sub_d = store.d_idx[s_row:e_row]
    pos = int(np.searchsorted(sub_d, min_d_idx, side="left"))
    if pos >= len(sub_d):
        return -1
    return s_row + pos


def _calc_leg_ret(entry_px: float, exit_px: float, round_trip_bps: float) -> float:
    c = round_trip_bps / 10000.0
    if entry_px <= 0 or not np.isfinite(entry_px) or not np.isfinite(exit_px):
        return 0.0
    return float((exit_px / entry_px) * (1.0 - c) - 1.0)


def simulate_e6_trade(
    store: S3PanelStore,
    ticker: str,
    signal_d_idx: int,
    slot_alloc: float = 1.0,
    cfg: E6Config | None = None,
    parent_trade_id: int = 0,
    config_id: str = "S3_E6",
    score: float = 0.0,
    use_open_gap_guard: bool = False,
) -> tuple[list[dict], dict]:
    """Simulate a single signal -> T+1 open entry -> E6 (or E0) staged exit trade.

    Returns (leg_rows_list, parent_diag_dict). Empty list if entry unbuyable / gap-blocked / no T+1 bar.
    """
    if cfg is None:
        cfg = E6Config()
    sl = store.ticker_slices.get(ticker)
    if sl is None:
        return [], {"status": "NO_TICKER"}
    s_row, e_row = sl
    sig_row = _find_next_bar(store, s_row, e_row, signal_d_idx)
    if sig_row < 0 or store.d_idx[sig_row] != signal_d_idx:
        return [], {"status": "NO_SIGNAL_ROW"}

    # Entry at T+1 open (defer only if missing/suspended? No: entry signals require next exchange day T+1 to be tradable & buyable!)
    ent_row = _find_next_bar(store, sig_row + 1, e_row, signal_d_idx + 1)
    if ent_row < 0 or store.d_idx[ent_row] != signal_d_idx + 1:
        return [], {"status": "NO_T1_BAR"}
    if bool(store.cols["unbuyable_open"][ent_row]):
        return [], {"status": "UNBUYABLE_T1"}

    if use_open_gap_guard:
        prev_c = float(store.cols["prev_close"][ent_row])
        raw_o = float(store.cols["raw_open"][ent_row])
        if prev_c > 0 and np.isfinite(raw_o):
            gap = raw_o / prev_c - 1.0
            max_gap = 0.04 if (ticker.startswith(("30", "688")) or ticker.endswith(".BJ")) else 0.03
            if gap < -0.02 or gap > max_gap:
                return [], {"status": "GAP_GUARD_SKIP"}

    entry_px = float(store.cols["adj_open"][ent_row])
    entry_d_idx = int(store.d_idx[ent_row])
    entry_d_str = str(store.dates_ev[entry_d_idx])
    sig_d_str = str(store.dates_ev[signal_d_idx])
    entry_d_int = int(store.date_ints[entry_d_idx])
    sw2 = store.sw2_at(sig_row)
    sw1 = store.sw1_at(sig_row)
    is_tmt = bool(store.cols["is_tmt"][ent_row])

    # Snapshot fundamental & PM state at signal/entry for post-entry deterioration tracking
    entry_stmt_notice = int(store.cols["stmt_notice_int"][sig_row])
    entry_pre_notice = int(store.cols["preann_notice_int"][sig_row])
    entry_pm_avail = int(store.cols["pm_pit_avail_int"][sig_row])
    entry_had_inv_crack = bool(np.isfinite(store.cols["inv_minus_rev_yoy"][sig_row]) and store.cols["inv_minus_rev_yoy"][sig_row] > 0.20)
    entry_had_gm_crack = bool(np.isfinite(store.cols["gm_q_qoq"][sig_row]) and store.cols["gm_q_qoq"][sig_row] < -0.02)

    trimmed = False
    trim_leg: dict | None = None
    pending_trim = False
    pending_trim_reason = ""
    pending_exit_reason = ""
    dt_defer_days = 0
    washout_shield_days = 0
    legs: list[dict] = []

    cols = store.cols
    last_row = e_row - 1
    row = ent_row
    while row <= last_row:
        d_i = int(store.d_idx[row])
        hold_days = d_i - entry_d_idx + 1  # inclusive exchange days held so far

        # Step 1: Execute any queued pending exit/trim from prior EOD at TODAY's adj_open (or defer if unsellable)
        if pending_exit_reason or pending_trim:
            unsell = bool(cols["unsellable_open"][row])
            if unsell:
                dt_defer_days += 1
            else:
                ex_px = float(cols["adj_open"][row])
                ex_date = str(store.dates_ev[d_i])
                if pending_exit_reason:
                    frac = 0.5 * slot_alloc if trimmed else slot_alloc
                    r_val = _calc_leg_ret(entry_px, ex_px, cfg.one_way_bps)
                    legs.append({
                        "config_id": config_id,
                        "parent_trade_id": parent_trade_id,
                        "leg_type": "REM_50" if trimmed else "FULL",
                        "signal_date": sig_d_str,
                        "entry_date": entry_d_str,
                        "exit_date": ex_date,
                        "ticker": ticker,
                        "sw1": sw1,
                        "sw2": sw2,
                        "reason": pending_exit_reason,
                        "alloc_frac": float(frac),
                        "ret": float(r_val),
                        "hold_days": int(d_i - entry_d_idx),
                        "entry_px": float(entry_px),
                        "exit_px": float(ex_px),
                        "score": float(score),
                        "dt_defer_days": int(dt_defer_days),
                        "washout_shield_days": int(washout_shield_days),
                    })
                    break
                elif pending_trim and not trimmed:
                    r_trim = _calc_leg_ret(entry_px, ex_px, cfg.one_way_bps)
                    trim_leg = {
                        "config_id": config_id,
                        "parent_trade_id": parent_trade_id,
                        "leg_type": "TRIM_50",
                        "signal_date": sig_d_str,
                        "entry_date": entry_d_str,
                        "exit_date": ex_date,
                        "ticker": ticker,
                        "sw1": sw1,
                        "sw2": sw2,
                        "reason": pending_trim_reason,
                        "alloc_frac": float(0.5 * slot_alloc),
                        "ret": float(r_trim),
                        "hold_days": int(d_i - entry_d_idx),
                        "entry_px": float(entry_px),
                        "exit_px": float(ex_px),
                        "score": float(score),
                        "dt_defer_days": int(dt_defer_days),
                        "washout_shield_days": int(washout_shield_days),
                    }
                    legs.append(trim_leg)
                    trimmed = True
                    pending_trim = False
                    pending_trim_reason = ""

        # Step 2: Check if this is the final bar in panel / ticker history (EOD_OPEN or DELIST_END)
        if row == last_row:
            rem_frac = 0.5 * slot_alloc if trimmed else slot_alloc
            ex_px = float(cols["adj_close"][row])
            ex_date = str(store.dates_ev[d_i])
            reason_end = "EOD_OPEN" if d_i >= store.n_dates - 2 else "DELIST_END"
            if pending_exit_reason:
                reason_end = "DELIST_END" if d_i < store.n_dates - 2 else "EOD_OPEN"
            r_end = _calc_leg_ret(entry_px, ex_px, cfg.one_way_bps)
            legs.append({
                "config_id": config_id,
                "parent_trade_id": parent_trade_id,
                "leg_type": "REM_50" if trimmed else "FULL",
                "signal_date": sig_d_str,
                "entry_date": entry_d_str,
                "exit_date": ex_date,
                "ticker": ticker,
                "sw1": sw1,
                "sw2": sw2,
                "reason": reason_end,
                "alloc_frac": float(rem_frac),
                "ret": float(r_end),
                "hold_days": int(d_i - entry_d_idx),
                "entry_px": float(entry_px),
                "exit_px": float(ex_px),
                "score": float(score),
                "dt_defer_days": int(dt_defer_days),
                "washout_shield_days": int(washout_shield_days),
            })
            break

        # Step 3: Evaluate EOD exit rules at row -> schedules T+1 open execution
        close_px = float(cols["adj_close"][row])
        gain_unr = close_px / entry_px - 1.0 if entry_px > 0 else 0.0

        if cfg.mode == "E0_FIXED_HOLD":
            if hold_days >= cfg.max_hold_days:
                pending_exit_reason = f"E0_HOLD_{cfg.max_hold_days}D"
            row += 1
            continue

        ma20 = float(cols["ma20"][row])
        ma30 = float(cols["ma30"][row])
        ma60 = float(cols["ma60"][row])
        amt_ratio = float(cols["amt_ratio_20d"][row])
        turn_v = float(cols["turn"][row])
        below_ma20 = np.isfinite(ma20) and (close_px < ma20)
        below_ma30 = np.isfinite(ma30) and (close_px < ma30)
        below_ma60 = np.isfinite(ma60) and (close_px < ma60)
        heavy_vol = (np.isfinite(amt_ratio) and amt_ratio >= 2.0) or (np.isfinite(turn_v) and turn_v >= 0.12)
        mod_vol = (np.isfinite(amt_ratio) and amt_ratio >= 1.5) or (np.isfinite(turn_v) and turn_v >= 0.10)

        new_reason = ""
        # Priority 1: Early Stop (< +15% gain & <= -12%)
        if cfg.enable_early_stop and gain_unr < cfg.early_stop_gain_cap and gain_unr <= -cfg.early_stop_pct:
            new_reason = "E6_EARLY_STOP_12PCT"

        # Priority 2: Terminal 100% Exits
        if not new_reason and cfg.enable_terminal_exits:
            if cfg.enable_pm_cut:
                pm_cnt = float(cols["top50_pm_cnt"][row])
                pm_wchg = float(cols["top50_pm_wt_chg_pp"][row])
                pm_nred = float(cols["top50_pm_net_reduce_cnt"][row])
                pm_av = int(cols["pm_pit_avail_int"][row])
                if pm_cnt >= 11.0 and (pm_wchg < -1.0 or pm_nred >= 11.0) and pm_av > entry_pm_avail:
                    new_reason = "E6_EXIT01_PM_11PLUS_CUT"
                elif pm_cnt >= 11.0 and pm_wchg < -1.0 and entry_pm_avail == pm_av and hold_days >= 1:
                    # Also enforce rule if entered after filing or already crowded-cut unless fresh-only desired
                    if pm_av >= entry_d_int:
                        new_reason = "E6_EXIT01_PM_11PLUS_CUT"

            if not new_reason and cfg.enable_fund_cracks:
                st_not = int(cols["stmt_notice_int"][row])
                pr_not = int(cols["preann_notice_int"][row])
                inv_sc = float(cols["inv_minus_rev_yoy"][row])
                gm_qoq = float(cols["gm_q_qoq"][row])
                pre_bad = float(cols["preann_bad_exit_flag"][row])
                gate_gp = (gain_unr >= 0.25) or below_ma20

                if np.isfinite(inv_sc) and inv_sc > 0.20 and gate_gp and ((st_not > entry_stmt_notice) or (not entry_had_inv_crack)):
                    new_reason = "E6_EXIT02_INV_SCISSORS"
                elif np.isfinite(pre_bad) and pre_bad > 0.5 and (pr_not > entry_pre_notice) and gate_gp:
                    new_reason = "E6_EXIT03_PREANN_DECEL"
                elif np.isfinite(gm_qoq) and gm_qoq < -0.02 and (mod_vol or below_ma20) and gate_gp and ((st_not > entry_stmt_notice) or (not entry_had_gm_crack)):
                    new_reason = "E6_EXIT04_GM_CRACK"

            if not new_reason and cfg.enable_heavy_ma30 and below_ma30 and heavy_vol:
                new_reason = "E6_EXIT05_HV_BREAK_MA30"

        if new_reason:
            pending_exit_reason = new_reason
            pending_trim = False
        else:
            # Priority 3: Staged Trim 50%
            if cfg.enable_staged_trim and (not trimmed) and (not pending_trim) and (gain_unr >= cfg.trim_gain_thresh):
                xq5 = float(cols["xq_cnt_5d"][row])
                xqp = float(cols["xq_1d_p95_pit"][row])
                gb5 = float(cols["gb_cnt_5d"][row])
                gbe = float(cols["gb_euph_5d"][row])
                irp = float(cols["indrep_30d_p95"][row])
                t1 = (np.isfinite(xq5) and xq5 >= 2.0) or (cfg.enable_xq_p95_trim and np.isfinite(xqp) and xqp >= 1.0)
                t2 = np.isfinite(gb5) and gb5 >= 3.0 and np.isfinite(gbe) and gbe >= 0.25
                t3 = np.isfinite(irp) and irp >= 1.0 and ((not is_tmt) or (np.isfinite(turn_v) and turn_v >= 0.10) or below_ma20)
                if t1:
                    pending_trim = True
                    pending_trim_reason = "E6_TRIM01_XQ_CROWD"
                elif t2:
                    pending_trim = True
                    pending_trim_reason = "E6_TRIM02_GUBA_EUPH"
                elif t3:
                    pending_trim = True
                    pending_trim_reason = "E6_TRIM03_INDREP_P95"

            # Priority 4 & 5: Washout Hold Shield vs MA60 Trail Floor
            if not pending_exit_reason:
                if below_ma60 and cfg.enable_ma60_floor:
                    pending_exit_reason = "E6_TRAIL_MA60_FLOOR"
                elif cfg.enable_washout_shield and (not below_ma60) and (not heavy_vol) and (below_ma20 or below_ma30):
                    washout_shield_days += 1
                elif hold_days >= cfg.max_hold_days:
                    pending_exit_reason = f"E6_HORIZON_{cfg.max_hold_days}D"

        row += 1

    # Annotate parent-level trim metadata cleanly onto all emitted legs
    trim_dt = trim_leg["exit_date"] if trim_leg is not None else ""
    trim_r = float(trim_leg["ret"]) if trim_leg is not None else np.nan
    for lg in legs:
        lg["is_trimmed"] = int(trimmed)
        lg["trim_date"] = trim_dt
        lg["trim_ret"] = trim_r

    final_leg = legs[-1] if legs else {}
    blended_ret = sum(lg["alloc_frac"] * lg["ret"] for lg in legs) / slot_alloc if (legs and slot_alloc > 0) else 0.0
    diag = {
        "status": "OK" if legs else "EMPTY",
        "parent_trade_id": parent_trade_id,
        "ticker": ticker,
        "signal_date": sig_d_str,
        "entry_date": entry_d_str,
        "final_exit_date": final_leg.get("exit_date", ""),
        "final_reason": final_leg.get("reason", ""),
        "is_trimmed": int(trimmed),
        "trim_date": trim_dt,
        "trim_reason": trim_leg["reason"] if trim_leg else "",
        "trim_ret": trim_r,
        "blended_ret": float(blended_ret),
        "hold_days": int(final_leg.get("hold_days", 0)),
        "dt_defer_days": int(dt_defer_days),
        "washout_shield_days": int(washout_shield_days),
        "n_legs": len(legs),
    }
    return legs, diag


def build_daily_nav_from_legs(
    store: S3PanelStore,
    legs_df: pd.DataFrame,
    one_way_bps: float = 30.0,
) -> pd.DataFrame:
    """Build exact daily mark-to-market NAV from leg ledger (entry_date, exit_date, alloc_frac)."""
    dates = store.dates_ev
    n_t = store.n_dates
    daily_ret = np.zeros(n_t, dtype=np.float64)
    daily_gross_exp = np.zeros(n_t, dtype=np.float64)

    if legs_df.empty:
        return pd.DataFrame({"date": dates, "ret": daily_ret, "nav": np.ones(n_t), "exposure": daily_gross_exp})

    d_to_i = store.date_to_idx
    c_cost = one_way_bps / 10000.0
    adj_open_col = store.cols["adj_open"]
    adj_close_col = store.cols["adj_close"]

    for row in legs_df.itertuples(index=False):
        tkr = str(row.ticker)
        sl = store.ticker_slices.get(tkr)
        if sl is None:
            continue
        s_r, e_r = sl
        di_e = d_to_i.get(str(row.entry_date), -1)
        di_x = d_to_i.get(str(row.exit_date), -1)
        if di_e < 0 or di_x < di_e:
            continue
        r0 = _find_next_bar(store, s_r, e_r, di_e)
        r1 = _find_next_bar(store, s_r, e_r, di_x)
        if r0 < 0 or r1 < 0:
            continue
        alloc = float(row.alloc_frac)
        if alloc <= 0:
            continue

        px_e = float(adj_open_col[r0])
        is_eod = str(row.reason) in ("EOD_OPEN", "DELIST_END")
        if r0 == r1:
            # Same-day entry and EOD_OPEN/DELIST_END mark
            px_end = float(adj_close_col[r1]) * (1.0 - c_cost)
            daily_ret[di_e] += alloc * (px_end / px_e - 1.0)
            daily_gross_exp[di_e] += alloc
            continue

        # Entry day: open -> close[r0] (round-trip c_cost applied at exit bar to match v4_universal_double_audit)
        c0 = float(adj_close_col[r0])
        daily_ret[di_e] += alloc * (c0 / px_e - 1.0)
        daily_gross_exp[di_e] += alloc
        prev_c = c0

        # Intermediate bars
        for rr in range(r0 + 1, r1):
            di = int(store.d_idx[rr])
            cc = float(adj_close_col[rr])
            daily_ret[di] += alloc * (cc / prev_c - 1.0)
            daily_gross_exp[di] += alloc
            prev_c = cc

        # Exit bar r1
        di_end = int(store.d_idx[r1])
        ex_base = float(adj_close_col[r1]) if is_eod else float(adj_open_col[r1])
        ex_px = ex_base * (1.0 - c_cost)
        daily_ret[di_end] += alloc * (ex_px / prev_c - 1.0)
        if is_eod:
            daily_gross_exp[di_end] += alloc

    nav = np.cumprod(1.0 + daily_ret)
    return pd.DataFrame({
        "date": dates,
        "ret": daily_ret,
        "nav": nav,
        "exposure": daily_gross_exp,
    })


def run_s3_portfolio_with_e6(
    store: S3PanelStore,
    signals_df: pd.DataFrame,
    cfg: E6Config | None = None,
    max_slots: int = 5,
    max_sw2_cap: int = 2,
    use_open_gap_guard: bool = False,
    config_id: str = "S3_E6",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fast multi-slot portfolio simulator driving E6 (or E0) staged exit engine.

    signals_df must have ['date', 'ticker', 'score'] sorted or ranked by score descending per date.
    Supports active slot tracking (50% trim frees 0.5 slot weight or keeps parent slot occupied until final exit:
    here Wave 10/11 standard slot accounting treats each active parent name as 1 slot up to max_slots while cash
    exposure drops to 0.5*slot_alloc after TRIM_50!).
    """
    if cfg is None:
        cfg = E6Config()
    if signals_df.empty:
        empty_nav = build_daily_nav_from_legs(store, pd.DataFrame(), cfg.one_way_bps)
        return pd.DataFrame(), empty_nav, {"n_parent_trades": 0}

    sig = signals_df.copy()
    sig["d_idx"] = sig["date"].map(store.date_to_idx)
    sig = sig.dropna(subset=["d_idx"]).copy()
    sig["d_idx"] = sig["d_idx"].astype(np.int32)
    sig = sig.sort_values(["d_idx", "score", "ticker"], ascending=[True, False, True])

    by_day: dict[int, list[tuple[str, float]]] = {}
    for di, g in sig.groupby("d_idx", sort=True):
        by_day[int(di)] = list(zip(g["ticker"].astype(str), g["score"].astype(float)))

    slot_alloc = 1.0 / float(max_slots)
    # Active positions mapped by ticker -> exit_d_idx (inclusive of exit day so ticker cannot double-enter on same day)
    active_until: dict[str, int] = {}
    active_sw2: dict[str, str] = {}
    all_legs: list[dict] = []
    all_diags: list[dict] = []
    skipped_reasons: dict[str, int] = {}
    parent_id = 0

    for di in range(store.n_dates - 1):
        # Release slots whose final exit already happened BEFORE today's T+1 entry (entry at di+1 open)
        # Entry executes at di+1 open, so any trade with final_exit_d_idx <= di + 1? No, if final_exit_date == di+1, slot exits at open of di+1, so release if exit_d_idx < di+1 (strictly no intraday reuse ambiguity)
        to_del = [t for t, ex_di in active_until.items() if ex_di <= di]
        for t in to_del:
            active_until.pop(t, None)
            active_sw2.pop(t, None)

        if len(active_until) >= max_slots:
            continue
        cands = by_day.get(di)
        if not cands:
            continue

        sw2_counts: dict[str, int] = {}
        for s2 in active_sw2.values():
            sw2_counts[s2] = sw2_counts.get(s2, 0) + 1

        for tkr, sc in cands:
            if len(active_until) >= max_slots:
                break
            if tkr in active_until:
                skipped_reasons["ALREADY_HELD"] = skipped_reasons.get("ALREADY_HELD", 0) + 1
                continue
            sl = store.ticker_slices.get(tkr)
            if sl is None:
                continue
            sig_r = _find_next_bar(store, sl[0], sl[1], di)
            sw2 = store.sw2_at(sig_r) if sig_r >= 0 else "未知"
            if max_sw2_cap > 0 and sw2 != "未知" and sw2_counts.get(sw2, 0) >= max_sw2_cap:
                skipped_reasons["SW2_CAP"] = skipped_reasons.get("SW2_CAP", 0) + 1
                continue

            parent_id += 1
            legs, diag = simulate_e6_trade(
                store=store,
                ticker=tkr,
                signal_d_idx=di,
                slot_alloc=slot_alloc,
                cfg=cfg,
                parent_trade_id=parent_id,
                config_id=config_id,
                score=sc,
                use_open_gap_guard=use_open_gap_guard,
            )
            if not legs:
                parent_id -= 1
                st_s = diag.get("status", "SKIP")
                skipped_reasons[st_s] = skipped_reasons.get(st_s, 0) + 1
                continue

            final_ex_di = store.date_to_idx[legs[-1]["exit_date"]]
            active_until[tkr] = final_ex_di
            active_sw2[tkr] = sw2
            sw2_counts[sw2] = sw2_counts.get(sw2, 0) + 1
            all_legs.extend(legs)
            all_diags.append(diag)

    legs_df = pd.DataFrame(all_legs)
    diags_df = pd.DataFrame(all_diags)
    nav_df = build_daily_nav_from_legs(store, legs_df, one_way_bps=cfg.one_way_bps)

    # Compute concise portfolio & exit summary
    nav_arr = nav_df["nav"].to_numpy(dtype=np.float64)
    ret_arr = nav_df["ret"].to_numpy(dtype=np.float64)
    yrs = len(nav_arr) / 252.0 if len(nav_arr) > 0 else 1.0
    cagr = float(nav_arr[-1] ** (1.0 / yrs) - 1.0) if len(nav_arr) > 0 else 0.0
    ann_vol = float(np.std(ret_arr, ddof=1) * np.sqrt(252.0)) if len(ret_arr) > 1 else 0.0
    sharpe = float((np.mean(ret_arr) * 252.0) / ann_vol) if ann_vol > 1e-12 else 0.0
    peak = np.maximum.accumulate(nav_arr)
    mdd = float(np.min(nav_arr / peak - 1.0)) if len(nav_arr) > 0 else 0.0

    reason_counts = diags_df["final_reason"].value_counts().to_dict() if not diags_df.empty else {}
    trim_counts = (
        diags_df[diags_df["is_trimmed"] == 1]["trim_reason"].value_counts().to_dict()
        if not diags_df.empty else {}
    )
    summary = {
        "config_id": config_id,
        "mode": cfg.mode,
        "one_way_bps": cfg.one_way_bps,
        "n_parent_trades": int(len(diags_df)),
        "n_trade_legs": int(len(legs_df)),
        "trimmed_trades": int(diags_df["is_trimmed"].sum()) if not diags_df.empty else 0,
        "trim_rate": round(float(diags_df["is_trimmed"].mean()), 4) if not diags_df.empty else 0.0,
        "parent_win_rate": round(float((diags_df["blended_ret"] > 0).mean()), 4) if not diags_df.empty else 0.0,
        "parent_mean_ret": round(float(diags_df["blended_ret"].mean()), 4) if not diags_df.empty else 0.0,
        "hold_days_median": float(diags_df["hold_days"].median()) if not diags_df.empty else 0.0,
        "hold_days_mean": round(float(diags_df["hold_days"].mean()), 2) if not diags_df.empty else 0.0,
        "dt_defer_total_days": int(diags_df["dt_defer_days"].sum()) if not diags_df.empty else 0,
        "washout_shield_total_days": int(diags_df["washout_shield_days"].sum()) if not diags_df.empty else 0,
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 3),
        "max_dd": round(mdd, 4),
        "final_nav": round(float(nav_arr[-1]), 4) if len(nav_arr) > 0 else 1.0,
        "final_reason_counts": reason_counts,
        "trim_reason_counts": trim_counts,
        "skipped_counts": skipped_reasons,
    }
    return legs_df, nav_df, summary


def build_zero_tuning_baseline_signals(store: S3PanelStore) -> pd.DataFrame:
    """Zero-parameter-tuning baseline breakout signal (strictly smoke test only, NO optimization):
    amt20 >= 2.0yi, non-ST, days_listed >= 60, is_new_high_250d, is_bull_align_20_60_120,
    ranked simply by amt20_yi (no tuned weights or factor mining).
    """
    c = store.cols
    mask = (
        c["is_liq_2yi"].astype(bool)
        & c["is_non_st"].astype(bool)
        & c["is_listed_60d"].astype(bool)
        & c["is_new_high_250d"].astype(bool)
        & c["is_bull_align_20_60_120"].astype(bool)
        & c["has_trade"].astype(bool)
    )
    idx = np.flatnonzero(mask)
    t_arr = np.array(store.ticker_vocab, dtype=object)[store.t_id[idx]]
    return pd.DataFrame({
        "date": store.dates_ev[store.d_idx[idx]],
        "ticker": t_arr,
        "score": c["amt20_yi"][idx].astype(np.float64),
    })


def run_smoke_test(
    panel_path: Path = W1_OUT_DIR / "s3_base_panel_2016_2026_pit.parquet",
    out_dir: Path = W1_OUT_DIR,
    cutoff_date: str | None = None,
) -> dict:
    """Run zero-tuning baseline breakout comparing E0_FIXED_HOLD_60D vs E6_STAGED_V4."""
    assert_no_forbidden_imports()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = S3PanelStore.from_parquet(panel_path, cutoff_date=cutoff_date)
    signals = build_zero_tuning_baseline_signals(store)

    cfg_e6 = E6Config(mode="E6_STAGED_V4", one_way_bps=30.0)
    legs_e6, nav_e6, sum_e6 = run_s3_portfolio_with_e6(store, signals, cfg=cfg_e6, config_id="S3_BASE_SMOKE_E6")

    cfg_e0 = E6Config(mode="E0_FIXED_HOLD", max_hold_days=60, one_way_bps=30.0)
    legs_e0, nav_e0, sum_e0 = run_s3_portfolio_with_e6(store, signals, cfg=cfg_e0, config_id="S3_BASE_SMOKE_E0_60D")

    legs_e6.to_csv(out_dir / "s3_baseline_trades_e6.csv", index=False)
    nav_e6.to_csv(out_dir / "s3_baseline_nav_e6.csv", index=False)
    legs_e0.to_csv(out_dir / "s3_baseline_trades_e0.csv", index=False)
    nav_e0.to_csv(out_dir / "s3_baseline_nav_e0.csv", index=False)

    rss = assert_rss_budget(tag="exit_smoke")
    res = {
        "cutoff_date": cutoff_date,
        "signal_rows": int(len(signals)),
        "peak_rss_mb": round(rss, 1),
        "E6_STAGED_V4": sum_e6,
        "E0_FIXED_60D": sum_e0,
    }
    (out_dir / "s3_exit_smoke_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ExitSmoke] signals={len(signals)} | E6: trades={sum_e6['n_parent_trades']} trims={sum_e6['trimmed_trades']} CAGR={sum_e6['cagr']*100:.2f}% | E0_60D: CAGR={sum_e0['cagr']*100:.2f}% | RSS={rss:.1f} MB")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="S3 E6 exit engine & zero-tuning baseline smoke test.")
    ap.add_argument("--panel-path", type=Path, default=W1_OUT_DIR / "s3_base_panel_2016_2026_pit.parquet")
    ap.add_argument("--out-dir", type=Path, default=W1_OUT_DIR)
    ap.add_argument("--cutoff-date", type=str, default=None)
    args = ap.parse_args()
    run_smoke_test(panel_path=args.panel_path, out_dir=args.out_dir, cutoff_date=args.cutoff_date)


if __name__ == "__main__":
    main()
