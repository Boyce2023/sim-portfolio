#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
instbeta_v4_shadow_ledger.py
InstBeta V4 Physically Isolated Shadow Simulation Ledger (S1 / S2 / S3).

ZERO V22.0 touch, ZERO auto-execution, ZERO akshare/yfinance, SQLite ?mode=ro,
qfq division close/qfq_factor, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import sqlite3
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ISOLATION_GUARD = "INSTBETA_V4_ONLY_NO_V22"
SCHEMA_VERSION = "instbeta_v4_shadow_ledger_v1"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LIVE_DIR = Path(__file__).resolve().parent
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
AUCTION_DB = DATA_DIR / "auction/auction.db"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
DEFAULT_LEDGER_PATH = LIVE_DIR / "instbeta_v4_shadow_ledger.json"

FORBIDDEN_V22_PATTERNS = (
    "real_broker_trades_cn.json",
    "portfolio_state.json",
    "strategy_astock.md",
    "sim-portfolio/scripts/",
    "sim-portfolio/backtests_astock/v22",
)


def assert_isolated_path(path: str | Path, write: bool = False) -> Path:
    """Enforce strict physical isolation from V22.0 and upstream refinery files."""
    p = Path(path).resolve()
    s = str(p)
    for pat in FORBIDDEN_V22_PATTERNS:
        assert pat not in s, f"ISOLATION VIOLATION: forbidden V22.0 path touched: {s}"
    if write:
        in_live = str(p).startswith(str(LIVE_DIR.resolve()))
        in_tmp = str(p).startswith("/tmp/") or str(p).startswith("/private/tmp/")
        assert in_live or in_tmp, f"ISOLATION VIOLATION: write outside instbeta_v4_live or /tmp forbidden: {s}"
    return p


def norm_ticker(tk: str) -> str:
    s = str(tk).strip().upper()
    if "." in s:
        return s
    c = s.zfill(6)
    if c.startswith(("6", "900")):
        return f"{c}.SH"
    if c.startswith(("0", "3", "200")):
        return f"{c}.SZ"
    if c.startswith(("4", "8", "92")):
        return f"{c}.BJ"
    return f"{c}.SZ"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def build_empty_ledger(initial_capital_rmb: float = 1_000_000.0, max_slots: int = 5) -> dict[str, Any]:
    """Create a pristine, isolated empty shadow ledger dict."""
    assert max_slots > 0 and initial_capital_rmb > 0
    return {
        "schema_version": SCHEMA_VERSION,
        "isolation_guard": ISOLATION_GUARD,
        "read_only_warning": "SHADOW_LEDGER_ONLY_NO_AUTO_EXECUTION",
        "created_at_cst": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "initial_capital_rmb": float(initial_capital_rmb),
        "cash_rmb": float(initial_capital_rmb),
        "max_slots": int(max_slots),
        "slot_weight_pct": round(100.0 / max_slots, 2),
        "positions": [],
        "closed_trades": [],
        "events": [],
        "daily_nav": [],
        "slippage_audits": [],
        "latest_mtm": None,
    }


def _load_readonly_quotes(tickers: list[str], as_of_date: str) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Stream strictly read-only prices up to as_of_date using close / qfq_factor assertion."""
    if not tickers:
        return {}, {}
    tk_set = sorted({norm_ticker(t) for t in tickers})
    tks_pa = pa.array(tk_set)
    latest_px: dict[str, dict[str, float]] = {}
    max_diff = 0.0
    delist_bad = 0

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        cols = ["date", "ticker", "open", "close", "adj_close", "volume", "qfq_factor"]
        for batch in pf.iter_batches(batch_size=120_000, columns=cols):
            sub = batch.filter(pc.is_in(batch["ticker"], value_set=tks_pa))
            del batch
            if sub.num_rows == 0:
                del sub
                continue
            df = sub.to_pandas()
            del sub
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[(df["d"] <= as_of_date) & (df["volume"] > 0) & (df["close"] > 0) & (df["qfq_factor"] > 0)]
            if not df.empty:
                if fn == "a_delisted_daily.parquet":
                    delist_bad += int((np.abs(df["qfq_factor"].fillna(1.0) - 1.0) > 1e-6).sum())
                chk = np.isfinite(df["adj_close"])
                if np.any(chk):
                    max_diff = max(max_diff, float(np.max(np.abs(df.loc[chk, "adj_close"] - df.loc[chk, "close"] / df.loc[chk, "qfq_factor"]))))
                df = df.sort_values("d")
                for tk, grp in df.groupby("ticker", sort=False):
                    row = grp.iloc[-1]
                    prev = latest_px.get(str(tk))
                    if prev is None or str(row["d"]) >= str(prev["date"]):
                        rc = float(row["close"])
                        ro = float(row["open"])
                        qf = float(row["qfq_factor"])
                        latest_px[str(tk)] = {
                            "date": str(row["d"]),
                            "open": ro,
                            "close": rc,
                            "qfq_factor": qf,
                            "adj_open": ro / qf,
                            "adj_close": rc / qf,
                        }
            del df
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    assert max_diff < 1e-4, f"qfq division mismatch: {max_diff}"
    assert delist_bad == 0, f"a_delisted_daily qfq_factor != 1.0 count={delist_bad}"

    pb = pd.read_parquet(PB_PARQ, columns=["date", "csi300_close"]).sort_values("date")
    pb = pb[pb["date"] <= as_of_date]
    csi_map = {str(d): float(c) for d, c in zip(pb["date"], pb["csi300_close"]) if pd.notna(c)}
    del pb
    gc.collect()
    return latest_px, csi_map


class ShadowLedger:
    """Physically isolated InstBeta V4 shadow portfolio ledger (no auto-trading)."""

    def __init__(self, data: dict[str, Any] | None = None, path: str | Path | None = None):
        self.path = assert_isolated_path(path, write=False) if path else None
        if data is not None:
            self.data = deepcopy(data)
        elif self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = build_empty_ledger()
        assert self.data.get("isolation_guard") == ISOLATION_GUARD, "Invalid or unisolated ledger!"

    @classmethod
    def load(cls, path: str | Path = DEFAULT_LEDGER_PATH) -> "ShadowLedger":
        p = assert_isolated_path(path, write=False)
        return cls(data=json.loads(p.read_text(encoding="utf-8")), path=p)

    @classmethod
    def init_empty(
        cls,
        path: str | Path | None = None,
        initial_capital_rmb: float = 1_000_000.0,
        max_slots: int = 5,
        save: bool = True,
    ) -> "ShadowLedger":
        ledger = cls(data=build_empty_ledger(initial_capital_rmb, max_slots), path=path)
        if save and path is not None:
            ledger.save(path)
        return ledger

    def save(self, path: str | Path | None = None) -> Path:
        target = assert_isolated_path(path or self.path or DEFAULT_LEDGER_PATH, write=True)
        target.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def _find_pos_idx(self, ticker_or_pos_id: str) -> int:
        key = str(ticker_or_pos_id).strip()
        tk_key = norm_ticker(key) if "." in key or key.isdigit() else key
        for idx, p in enumerate(self.data["positions"]):
            if p["pos_id"] == key or p["ticker"] == tk_key or p["code"] == key.zfill(6):
                return idx
        raise KeyError(f"Active position not found: {ticker_or_pos_id}")

    def _check_slot_and_sector_caps(self, sw2: str, super_sector: str, allow_override: bool = False) -> None:
        if allow_override:
            return
        max_slots = int(self.data["max_slots"])
        assert len(self.data["positions"]) < max_slots, f"Slot cap reached ({len(self.data['positions'])}/{max_slots})"
        if sw2 and sw2 != "未知":
            same_sw2 = sum(1 for p in self.data["positions"] if p.get("sw2") == sw2)
            assert same_sw2 < 1, f"SW2 cap violated for {sw2} (already {same_sw2})"
        if super_sector and super_sector != "OTHER":
            same_sup = sum(1 for p in self.data["positions"] if p.get("super_sector") == super_sector)
            assert same_sup < 2, f"Super-Sector cap violated for {super_sector} (already {same_sup})"

    def record_open(
        self,
        trade_date: str,
        ticker: str,
        name: str,
        strategy_id: str,
        shares: int,
        entry_price: float,
        theoretical_open_px: float | None = None,
        target_slot_weight: float | None = None,
        sw1: str = "",
        sw2: str = "",
        super_sector: str = "",
        fee_bps: float = 12.5,
        signal_date: str = "",
        qfq_factor: float = 1.0,
        notes: str = "",
        allow_cap_override: bool = False,
    ) -> dict[str, Any]:
        assert shares > 0 and entry_price > 0
        tk = norm_ticker(ticker)
        c6 = tk[:6]
        sid = str(strategy_id).upper()
        self._check_slot_and_sector_caps(sw2, super_sector, allow_override=allow_cap_override)

        gross_amt = float(shares) * float(entry_price)
        fee = round(gross_amt * (fee_bps / 10000.0), 2)
        total_outflow = round(gross_amt + fee, 2)
        assert self.data["cash_rmb"] + 1e-6 >= total_outflow, f"Insufficient cash: need {total_outflow}, have {self.data['cash_rmb']}"
        self.data["cash_rmb"] = round(self.data["cash_rmb"] - total_outflow, 2)

        slot_w = float(target_slot_weight) if target_slot_weight is not None else (1.0 / int(self.data["max_slots"]))
        pos_id = f"{sid}_{c6}_{trade_date.replace('-', '')}_{len(self.data['events']) + 1}"
        theo_px = float(theoretical_open_px) if (theoretical_open_px and theoretical_open_px > 0) else float(entry_price)
        slip_bps = round((float(entry_price) / theo_px - 1.0) * 10000.0, 2)

        pos = {
            "pos_id": pos_id,
            "ticker": tk,
            "code": c6,
            "name": str(name),
            "strategy_id": sid,
            "origin_strategy": sid,
            "upgraded_from_s1": False,
            "signal_date": signal_date or trade_date,
            "entry_date": trade_date,
            "orig_shares": int(shares),
            "remaining_shares": int(shares),
            "entry_price": float(entry_price),
            "theoretical_open_px": theo_px,
            "entry_slippage_bps": slip_bps,
            "entry_qfq_factor": float(qfq_factor),
            "entry_fee_rmb": fee,
            "cost_basis_rmb": total_outflow,
            "target_slot_weight": slot_w,
            "remaining_weight": slot_w,
            "sw1": sw1,
            "sw2": sw2,
            "super_sector": super_sector,
            "last_mark_date": trade_date,
            "last_mark_price": float(entry_price),
            "unrealized_pnl_rmb": round(-fee, 2),
            "unrealized_ret_pct": round(-fee_bps / 100.0, 3),
            "realized_pnl_rmb": 0.0,
            "partial_exits": [],
            "notes": notes,
        }
        self.data["positions"].append(pos)
        self.data["events"].append({
            "event_type": "OPEN",
            "date": trade_date,
            "pos_id": pos_id,
            "ticker": tk,
            "strategy_id": sid,
            "shares": int(shares),
            "price": float(entry_price),
            "theoretical_open_px": theo_px,
            "slippage_bps": slip_bps,
            "fee_rmb": fee,
            "cash_after_rmb": self.data["cash_rmb"],
        })
        return pos

    def record_partial_exit(
        self,
        trade_date: str,
        ticker_or_pos_id: str,
        exit_price: float,
        exit_ratio: float = 0.50,
        shares: int | None = None,
        reason: str = "E6_50PCT_LOCK",
        fee_bps: float = 17.5,
    ) -> dict[str, Any]:
        """Record partial exit (e.g. E6 50% profit lock) while keeping remaining position active."""
        assert exit_price > 0 and 0.0 < exit_ratio < 1.0
        idx = self._find_pos_idx(ticker_or_pos_id)
        pos = self.data["positions"][idx]
        rem = int(pos["remaining_shares"])
        if shares is None:
            raw_sh = int(round(rem * exit_ratio))
            sh_sell = (raw_sh // 100) * 100 if rem >= 200 else raw_sh
            sh_sell = max(100 if rem >= 200 else 1, min(rem - 1, sh_sell))
        else:
            sh_sell = int(shares)
        assert 0 < sh_sell < rem, f"Invalid partial exit shares={sh_sell} for remaining={rem}"

        gross_in = round(sh_sell * float(exit_price), 2)
        fee = round(gross_in * (fee_bps / 10000.0), 2)
        net_in = round(gross_in - fee, 2)
        self.data["cash_rmb"] = round(self.data["cash_rmb"] + net_in, 2)

        frac_of_orig = sh_sell / float(pos["orig_shares"])
        entry_cost_alloc = round(pos["cost_basis_rmb"] * frac_of_orig, 2)
        realized_pnl = round(net_in - entry_cost_alloc, 2)
        ret_pct = round((net_in / max(entry_cost_alloc, 1e-6) - 1.0) * 100.0, 3)

        pos["remaining_shares"] -= sh_sell
        pos["remaining_weight"] = round(pos["target_slot_weight"] * (pos["remaining_shares"] / float(pos["orig_shares"])), 4)
        pos["realized_pnl_rmb"] = round(pos["realized_pnl_rmb"] + realized_pnl, 2)
        pos["partial_exits"].append({"date": trade_date, "shares": sh_sell, "price": float(exit_price), "reason": reason, "pnl_rmb": realized_pnl})

        tr = {
            "pos_id": pos["pos_id"],
            "leg_type": "PARTIAL_EXIT",
            "ticker": pos["ticker"],
            "name": pos["name"],
            "strategy_id": pos["strategy_id"],
            "origin_strategy": pos["origin_strategy"],
            "entry_date": pos["entry_date"],
            "exit_date": trade_date,
            "shares": sh_sell,
            "entry_price": pos["entry_price"],
            "exit_price": float(exit_price),
            "exit_fee_rmb": fee,
            "realized_pnl_rmb": realized_pnl,
            "ret_pct": ret_pct,
            "reason": reason,
        }
        self.data["closed_trades"].append(tr)
        self.data["events"].append({
            "event_type": "PARTIAL_EXIT",
            "date": trade_date,
            "pos_id": pos["pos_id"],
            "ticker": pos["ticker"],
            "shares": sh_sell,
            "remaining_shares": pos["remaining_shares"],
            "price": float(exit_price),
            "realized_pnl_rmb": realized_pnl,
            "cash_after_rmb": self.data["cash_rmb"],
            "reason": reason,
        })
        return tr

    def record_close(
        self,
        trade_date: str,
        ticker_or_pos_id: str,
        exit_price: float,
        reason: str = "EXIT",
        fee_bps: float = 17.5,
    ) -> dict[str, Any]:
        assert exit_price > 0
        idx = self._find_pos_idx(ticker_or_pos_id)
        pos = self.data["positions"].pop(idx)
        sh_sell = int(pos["remaining_shares"])
        gross_in = round(sh_sell * float(exit_price), 2)
        fee = round(gross_in * (fee_bps / 10000.0), 2)
        net_in = round(gross_in - fee, 2)
        self.data["cash_rmb"] = round(self.data["cash_rmb"] + net_in, 2)

        frac_of_orig = sh_sell / float(pos["orig_shares"])
        entry_cost_alloc = round(pos["cost_basis_rmb"] * frac_of_orig, 2)
        realized_pnl = round(net_in - entry_cost_alloc, 2)
        ret_pct = round((net_in / max(entry_cost_alloc, 1e-6) - 1.0) * 100.0, 3)

        tr = {
            "pos_id": pos["pos_id"],
            "leg_type": "FINAL_CLOSE",
            "ticker": pos["ticker"],
            "name": pos["name"],
            "strategy_id": pos["strategy_id"],
            "origin_strategy": pos["origin_strategy"],
            "upgraded_from_s1": pos["upgraded_from_s1"],
            "entry_date": pos["entry_date"],
            "exit_date": trade_date,
            "shares": sh_sell,
            "entry_price": pos["entry_price"],
            "exit_price": float(exit_price),
            "exit_fee_rmb": fee,
            "realized_pnl_rmb": realized_pnl,
            "ret_pct": ret_pct,
            "reason": reason,
        }
        self.data["closed_trades"].append(tr)
        self.data["events"].append({
            "event_type": "CLOSE",
            "date": trade_date,
            "pos_id": pos["pos_id"],
            "ticker": pos["ticker"],
            "shares": sh_sell,
            "price": float(exit_price),
            "realized_pnl_rmb": realized_pnl,
            "cash_after_rmb": self.data["cash_rmb"],
            "reason": reason,
        })
        return tr

    def record_substitute(
        self,
        trade_date: str,
        out_ticker_or_pos_id: str,
        out_price: float,
        in_ticker: str,
        in_name: str,
        in_strategy_id: str,
        in_shares: int,
        in_price: float,
        out_reason: str = "WATERFALL_SUBSTITUTE",
        in_theoretical_open_px: float | None = None,
        sw1: str = "",
        sw2: str = "",
        super_sector: str = "",
    ) -> dict[str, Any]:
        """Sequential substitution: close outgoing position, then open incoming replacement."""
        closed_rec = self.record_close(trade_date, out_ticker_or_pos_id, out_price, reason=out_reason)
        opened_rec = self.record_open(
            trade_date=trade_date, ticker=in_ticker, name=in_name, strategy_id=in_strategy_id,
            shares=in_shares, entry_price=in_price, theoretical_open_px=in_theoretical_open_px,
            sw1=sw1, sw2=sw2, super_sector=super_sector, notes=f"Substituted for {closed_rec['pos_id']}",
        )
        self.data["events"].append({
            "event_type": "SUBSTITUTE_LINK",
            "date": trade_date,
            "out_pos_id": closed_rec["pos_id"],
            "in_pos_id": opened_rec["pos_id"],
            "out_ticker": closed_rec["ticker"],
            "in_ticker": opened_rec["ticker"],
        })
        return {"closed": closed_rec, "opened": opened_rec}

    def upgrade_s1_to_s3(self, trade_date: str, ticker_or_pos_id: str, reason: str = "S1_TO_S3_UPGRADE") -> dict[str, Any]:
        """In-place upgrade of active S1 holding to S3 owner with zero sell/rebuy churn."""
        idx = self._find_pos_idx(ticker_or_pos_id)
        pos = self.data["positions"][idx]
        assert pos["strategy_id"] == "S1", f"Only S1 position can upgrade to S3, got {pos['strategy_id']}"
        pos["strategy_id"] = "S3"
        pos["upgraded_from_s1"] = True
        pos["upgrade_date"] = trade_date
        self.data["events"].append({
            "event_type": "UPGRADE_S1_TO_S3",
            "date": trade_date,
            "pos_id": pos["pos_id"],
            "ticker": pos["ticker"],
            "reason": reason,
        })
        return pos

    def mark_to_market(self, as_of_date: str, price_override_map: dict[str, float] | None = None) -> dict[str, Any]:
        """Daily mark-to-market using read-only daily price DB (close/qfq_factor split-safe) & CSI300 excess."""
        tks = [p["ticker"] for p in self.data["positions"]]
        quotes, csi_map = _load_readonly_quotes(tks, as_of_date)

        pos_val = 0.0
        for pos in self.data["positions"]:
            tk = pos["ticker"]
            if price_override_map and tk in price_override_map:
                px_eff = float(price_override_map[tk])
                q_date = as_of_date
            elif tk in quotes:
                q = quotes[tk]
                qf_e = float(pos.get("entry_qfq_factor") or 1.0)
                px_eff = float(q["close"]) * (qf_e / max(float(q["qfq_factor"]), 1e-9))
                q_date = q["date"]
            else:
                px_eff = float(pos["last_mark_price"])
                q_date = pos["last_mark_date"]
            mv = round(float(pos["remaining_shares"]) * px_eff, 2)
            cost_rem = pos["cost_basis_rmb"] * (pos["remaining_shares"] / float(pos["orig_shares"]))
            pos["last_mark_date"] = q_date
            pos["last_mark_price"] = round(px_eff, 4)
            pos["market_value_rmb"] = mv
            pos["unrealized_pnl_rmb"] = round(mv - cost_rem, 2)
            pos["unrealized_ret_pct"] = round((mv / max(cost_rem, 1e-6) - 1.0) * 100.0, 2)
            pos_val += mv

        equity = round(float(self.data["cash_rmb"]) + pos_val, 2)
        init_cap = float(self.data["initial_capital_rmb"])
        nav = round(equity / init_cap, 6)
        cum_ret_pct = round((nav - 1.0) * 100.0, 3)

        # CSI300 cumulative return anchored on first event/nav date
        anchor_date = (
            self.data["daily_nav"][0]["date"] if self.data["daily_nav"]
            else (self.data["events"][0]["date"] if self.data["events"] else as_of_date)
        )
        c_dates = sorted(d for d in csi_map if d <= as_of_date)
        c0_dates = sorted(d for d in csi_map if d <= anchor_date)
        csi_ret_pct = 0.0
        if c_dates and c0_dates:
            c0 = csi_map[c0_dates[-1]]
            c1 = csi_map[c_dates[-1]]
            if c0 > 0:
                csi_ret_pct = round((c1 / c0 - 1.0) * 100.0, 3)

        # Update or append daily_nav row
        hist = [r for r in self.data["daily_nav"] if r["date"] != as_of_date]
        peak_nav = max([1.0] + [float(r["nav"]) for r in hist] + [nav])
        dd_pct = round((nav / peak_nav - 1.0) * 100.0, 3)
        prev_mdd = min([0.0] + [float(r.get("max_drawdown_pct", 0.0)) for r in hist])
        mdd_pct = round(min(prev_mdd, dd_pct), 3)

        snap = {
            "date": as_of_date,
            "cash_rmb": float(self.data["cash_rmb"]),
            "positions_mv_rmb": round(pos_val, 2),
            "equity_rmb": equity,
            "nav": nav,
            "cum_ret_pct": cum_ret_pct,
            "csi300_cum_ret_pct": csi_ret_pct,
            "excess_vs_csi300_pp": round(cum_ret_pct - csi_ret_pct, 3),
            "drawdown_pct": dd_pct,
            "max_drawdown_pct": mdd_pct,
            "active_slots": len(self.data["positions"]),
            "exposure_pct": round(pos_val / max(equity, 1e-6) * 100.0, 1),
        }
        hist.append(snap)
        hist.sort(key=lambda x: x["date"])
        self.data["daily_nav"] = hist
        self.data["latest_mtm"] = snap
        return snap

    def audit_execution_slippage(
        self,
        trade_date: str | None = None,
        fills: list[dict[str, Any]] | None = None,
        lookup_auction_db: bool = True,
    ) -> dict[str, Any]:
        """
        Compare 09:25 theoretical open price against 09:30-09:45 actual split-order avg fill price.
        Quantifies slippage drift in bps & RMB vs < 15 bps institutional target.
        """
        records: list[dict[str, Any]] = []
        con_au = None
        if lookup_auction_db and AUCTION_DB.exists():
            con_au = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)

        try:
            if fills:
                for item in fills:
                    tk = norm_ticker(item["ticker"])
                    dt = str(item.get("date") or trade_date or "")
                    theo = item.get("theoretical_0925_px")
                    if theo is None and con_au is not None and dt:
                        row = con_au.execute(
                            "SELECT price FROM snapf WHERE date=? AND code=? AND ts>='09:25:00' AND ts<='09:30:05' AND amount>0 ORDER BY ts LIMIT 1",
                            (dt, tk[:6]),
                        ).fetchone()
                        if row:
                            theo = float(row[0])
                    act = float(item["actual_avg_px"])
                    theo_f = float(theo) if theo and float(theo) > 0 else act
                    sh = int(item.get("shares", 0))
                    sbps = round((act / theo_f - 1.0) * 10000.0, 2)
                    records.append({
                        "date": dt, "ticker": tk, "shares": sh,
                        "theoretical_0925_px": theo_f, "actual_0930_0945_avg_px": act,
                        "slippage_bps": sbps, "slippage_rmb": round((act - theo_f) * sh, 2),
                    })
            else:
                for ev in self.data["events"]:
                    if ev.get("event_type") != "OPEN":
                        continue
                    if trade_date and ev.get("date") != trade_date:
                        continue
                    theo = float(ev.get("theoretical_open_px") or ev["price"])
                    act = float(ev["price"])
                    sh = int(ev["shares"])
                    sbps = round((act / max(theo, 1e-9) - 1.0) * 10000.0, 2)
                    records.append({
                        "date": ev["date"], "ticker": ev["ticker"], "shares": sh,
                        "theoretical_0925_px": theo, "actual_0930_0945_avg_px": act,
                        "slippage_bps": sbps, "slippage_rmb": round((act - theo) * sh, 2),
                    })
        finally:
            if con_au is not None:
                con_au.close()

        tot_notional = sum(r["theoretical_0925_px"] * max(r["shares"], 1) for r in records)
        tot_slip_rmb = sum(r["slippage_rmb"] for r in records)
        vw_bps = round(tot_slip_rmb / tot_notional * 10000.0, 2) if tot_notional > 0 else 0.0
        med_bps = round(float(np.median([r["slippage_bps"] for r in records])), 2) if records else 0.0
        audit = {
            "audited_at_cst": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filter_date": trade_date,
            "n_executions": len(records),
            "vw_slippage_bps": vw_bps,
            "median_slippage_bps": med_bps,
            "total_slippage_rmb": round(tot_slip_rmb, 2),
            "within_15bps_budget": bool(abs(vw_bps) <= 15.0),
            "details": records,
        }
        self.data["slippage_audits"].append(audit)
        return audit


def run_shadow_ledger_unit_test() -> dict[str, Any]:
    """Run an isolated in-memory + /tmp lifecycle test without touching the clean on-disk JSON."""
    tmp_path = Path("/tmp/instbeta_v4_shadow_ledger_ut.json")
    try:
        led = ShadowLedger.init_empty(path=tmp_path, initial_capital_rmb=1_000_000.0, max_slots=5, save=True)
        # 1. Open 2 positions on 2026-11-24 (real read-only dates in DB!)
        p1 = led.record_open("2026-11-24", "688048.SH", "长光华芯", "S1", 2000, 100.00, theoretical_open_px=99.90, sw1="电子", sw2="半导体", super_sector="TMT")
        p2 = led.record_open("2026-11-24", "601012.SH", "隆基绿能", "S2", 10000, 20.00, theoretical_open_px=19.98, sw1="电力设备", sw2="光伏设备", super_sector="INDUSTRY_MFG")
        # 2. E6 50% partial profit lock on p1
        part = led.record_partial_exit("2026-11-25", p1["pos_id"], exit_price=112.00, exit_ratio=0.50, reason="E6_50PCT_LOCK")
        # 3. Substitute p2 -> S3 leader on 2026-11-26
        sub = led.record_substitute("2026-11-26", p2["pos_id"], 20.80, "300750.SZ", "宁德时代", "S3", 800, 240.00, out_reason="WATERFALL_S2_TO_S3", in_theoretical_open_px=239.80, sw1="电力设备", sw2="电池", super_sector="INDUSTRY_MFG")
        # 4. Real MTM against local read-only parquet DB as of 2026-11-27
        mtm = led.mark_to_market("2026-11-27")
        # 5. Close remaining positions
        c1 = led.record_close("2026-11-27", p1["pos_id"], exit_price=115.00, reason="S1_MAX_EXIT")
        c2 = led.record_close("2026-11-27", sub["opened"]["pos_id"], exit_price=245.00, reason="TEST_END")
        slip = led.audit_execution_slippage(lookup_auction_db=False)
        led.save(tmp_path)
        reloaded = ShadowLedger.load(tmp_path)
        assert len(reloaded.data["positions"]) == 0
        assert len(reloaded.data["closed_trades"]) == 4  # partial + sub_out + c1 + c2
        assert reloaded.data["isolation_guard"] == ISOLATION_GUARD
        return {
            "status": "PASS",
            "isolation_guard": reloaded.data["isolation_guard"],
            "mtm_20261127": mtm,
            "slippage_audit": {"n": slip["n_executions"], "vw_bps": slip["vw_slippage_bps"], "within_15bps": slip["within_15bps_budget"]},
            "closed_trades_cnt": len(reloaded.data["closed_trades"]),
            "final_cash_rmb": reloaded.data["cash_rmb"],
            "realized_net_pnl_rmb": round(reloaded.data["cash_rmb"] - 1_000_000.0, 2),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V4 Physically Isolated Shadow Ledger")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Ledger JSON path")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="Initialize clean empty ledger").add_argument("--capital", type=float, default=1_000_000.0)
    sub.add_parser("test", help="Run isolated in-memory /tmp lifecycle unit test")
    p_mtm = sub.add_parser("mtm", help="Run mark-to-market")
    p_mtm.add_argument("--date", required=True)
    p_slp = sub.add_parser("slippage", help="Audit execution slippage")
    p_slp.add_argument("--date", default="")
    args = ap.parse_args()

    if args.cmd == "test":
        print(json.dumps(run_shadow_ledger_unit_test(), ensure_ascii=False, indent=2))
    elif args.cmd == "init":
        led = ShadowLedger.init_empty(path=args.ledger, initial_capital_rmb=args.capital, save=True)
        print(f"Initialized clean isolated ledger at {args.ledger} (guard={led.data['isolation_guard']})")
    elif args.cmd == "mtm":
        led = ShadowLedger.load(args.ledger)
        snap = led.mark_to_market(args.date)
        led.save()
        print(json.dumps(snap, ensure_ascii=False, indent=2))
    elif args.cmd == "slippage":
        led = ShadowLedger.load(args.ledger)
        res = led.audit_execution_slippage(trade_date=(args.date or None))
        led.save()
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
