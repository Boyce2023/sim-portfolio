#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_relay_exit_builder.py — Build ceteris-paribus exit override maps & buy-side hooks for Gate 5."""
from __future__ import annotations

import datetime, pickle, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RELAY = SIM / "backtests_astock/rd_cross_ladder_relay_20261214"
for _p in (RELAY, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _relay_sim as rsim  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_4to5_today as f45  # noqa: E402


def load_strict_tox_lookup() -> dict[str, list[str]]:
    """Build strictly PIT toxic/reg notice timestamps (including 立案告知书/减持预披露, excluding benign filings)."""
    df = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet")
    pat = f"(?:{f23.TOX_RE.pattern})|(?:{f45.TOX_STRICT_RE.pattern})|(?:{f23.REG_RE.pattern})|立案告知书|减持.*预披露|预披露.*减持"
    ttl = df["title"].astype(str)
    m = ttl.str.contains(pat, regex=True) & (~ttl.str.contains(f23.REG_BENIGN_EXC.pattern, regex=True))
    m &= ~ttl.str.contains(r"风险评估报告|事前认可函", regex=True)
    sub = df.loc[m, ["sec_code", "pub_datetime_cst"]].copy()
    sub["c6"] = sub["sec_code"].astype(str).str.zfill(6)
    sub["pdt"] = sub["pub_datetime_cst"].astype(str)
    lu: dict[str, list[str]] = {}
    for c6, g in sub.groupby("c6"):
        lu[c6] = sorted(g["pdt"].tolist())
    return lu


def _extract_exit_px_raw(pkg: dict, c6: str, ed: str, eh: int) -> float:
    dc = pkg["daily_by_code"][c6]
    ei = dc["d2i"][ed]
    if eh <= 925:
        return float(dc["open_raw"][ei])
    if eh >= 1500:
        return float(dc["close_raw"][ei])
    arr = pkg["b5m"].get((c6, ed))
    if arr is not None:
        m = arr[arr[:, 0] == eh]
        if len(m) > 0:
            return float(m[0, 1])  # bar open (strict t -> t+1 open execution!)
    return float(dc["close_raw"][ei])


def build_exit_override_map(pkg: dict, strat: str, rcfg: dict) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Return {(sid, buy_date, code6): {exit_date, exit_hhmm, exit_px_raw}} ONLY for trades changed vs 00_BASE."""
    df_key = {"1to2": "df12", "2to3": "df23", "3to4": "df34"}[strat]
    sid = f"s_{strat}"
    ov: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in pkg[df_key].to_dict("records"):
        if not bool(r.get("t0_is_zt", False)):
            continue
        rb = rsim.sim_10cm_with_relay(r, strat, pkg, None, fee_rt=0.0080)
        rv = rsim.sim_10cm_with_relay(r, strat, pkg, rcfg, fee_rt=0.0080)
        if abs(rv["net_ret"] - rb["net_ret"]) > 1e-6 or rv["exit_dt"] != rb["exit_dt"] or rv["exit_hhmm"] != rb["exit_hhmm"]:
            c6, bd = str(r["c6"]).zfill(6), str(r["dt"])[:10]
            px = _extract_exit_px_raw(pkg, c6, str(rv["exit_dt"])[:10], int(rv["exit_hhmm"]))
            ov[(sid, bd, c6)] = {
                "exit_date": str(rv["exit_dt"])[:10],
                "exit_hhmm": int(rv["exit_hhmm"]),
                "exit_px_raw": float(px),
                "reason": str(rv["exit_reason"]),
                "base_ret80": float(rb["net_ret"]),
                "var_ret80": float(rv["net_ret"]),
            }
    return ov


def make_strict_truedef_fn(tox_lu: dict[str, list[str]]):
    """Strict production-regex true defect condition (zero benign 风险评估/事前认可函 false positives)."""
    def _cond(r: dict) -> bool:
        if not bool(r.get("t0_is_zt", False)):
            return False
        t1, c6 = str(r["t1_dt"])[:10], str(r["c6"]).zfill(6)
        lo = f"{(datetime.date.fromisoformat(t1) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
        hi = f"{t1} 09:25:00"
        has_strict_tox = any(lo <= p < hi for p in tox_lu.get(c6, []))
        return bool(
            has_strict_tox or r.get("nxt_reg_10d") or r.get("nxt_a1_a4")
            or float(r.get("nxt_sv_org_60d") or 0) >= 20 or float(r.get("nxt_xq_cnt_next") or 0) >= 4
        )
    return _cond
