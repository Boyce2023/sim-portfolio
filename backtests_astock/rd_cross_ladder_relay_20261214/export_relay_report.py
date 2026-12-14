#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""export_relay_report.py — Export relay_buy_sell_results.json & relay_analysis.md."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR))
import backtest_sell_relay as bsr  # noqa: E402


def _clean(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def main() -> None:
    anat = pd.read_csv(CUR / "sell_relay_anatomy.csv")
    s5m = pd.read_csv(CUR / "sell_relay_5m_backtest.csv")
    b234 = pd.read_csv(CUR / "buy_relay_gate234.csv")
    b4o = pd.read_csv(CUR / "buy_relay_gate4_ortho.csv")
    pkg = pickle.load(open(CUR / "_cache/relay_master.pkl", "rb"))

    # Extract exact trade diffs for top sell candidates so Gate 5 critic can audit every trade
    df12 = pkg["df12"]
    true_df = lambda r: bool(r.get("t0_is_zt")) and bool(
        r.get("nxt_tox_90d") or r.get("nxt_reg_10d") or r.get("nxt_a1_a4")
        or float(r.get("nxt_sv_org_60d") or 0) >= 20 or float(r.get("nxt_xq_cnt_next") or 0) >= 4
    )
    ev12_b, sub12_b = bsr._run_variant(df12, "1to2", pkg, "00_BASE", None)
    ev12_l2b, sub12_l2b = bsr._run_variant(df12, "1to2", pkg, "L2b_TRUEDEF_0935_WK", {"mode": "cut_0935_weak", "cond_fn": true_df})
    diffs_1to2_l2b = []
    for rb, rv in zip(sub12_b.to_dict("records"), sub12_l2b.to_dict("records")):
        if abs(rb["net_ret_080"] - rv["net_ret_080"]) > 1e-5:
            diffs_1to2_l2b.append({
                "dt": rb["dt"], "t1_dt": rb["t1_dt"], "c6": rb["c6"], "name": rb["name"],
                "is_picked": bool(rb["is_picked"]),
                "tox_90d": bool(rb.get("nxt_tox_90d")), "sv_org_60d": _clean(rb.get("nxt_sv_org_60d")),
                "xq_cnt": _clean(rb.get("nxt_xq_cnt_next")),
                "base_ret80": round(float(rb["net_ret_080"]), 4), "base_reason": rb["exit_reason"],
                "var_ret80": round(float(rv["net_ret_080"]), 4), "var_reason": rv["exit_reason"],
                "var_exit_dt": rv["exit_dt"], "var_exit_hhmm": int(rv["exit_hhmm"]),
            })

    df34 = pkg["df34"]
    v_fd34 = lambda r: bool(r.get("t0_is_zt")) and bool(r.get("nxt_veto_fund"))
    ev34_b, sub34_b = bsr._run_variant(df34, "3to4", pkg, "00_BASE", None)
    ev34_l3, sub34_l3 = bsr._run_variant(df34, "3to4", pkg, "L3_DEFECT_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": v_fd34})
    diffs_3to4_l3 = []
    for rb, rv in zip(sub34_b.to_dict("records"), sub34_l3.to_dict("records")):
        if abs(rb["net_ret_080"] - rv["net_ret_080"]) > 1e-5:
            diffs_3to4_l3.append({
                "dt": rb["dt"], "t1_dt": rb["t1_dt"], "c6": rb["c6"], "name": rb["name"],
                "is_picked": bool(rb["is_picked"]), "gate_status": rb.get("nxt_gate_status"),
                "base_ret80": round(float(rb["net_ret_080"]), 4), "base_reason": rb["exit_reason"],
                "var_ret80": round(float(rv["net_ret_080"]), 4), "var_reason": rv["exit_reason"],
            })

    out_json = {
        "meta": {
            "date_window": "2021-11-16..2026-12-03",
            "epochs": {"IS1": "2021-11-16..2024-12-31", "IS2": "2025-01-01..2025-12-31", "OOS": "2026-01-01..2026-12-03"},
            "fee_primary": "80bps round-trip",
            "sealed_counts": {
                "1to2_all": int(df12["t0_is_zt"].sum()), "1to2_picked": int((df12["t0_is_zt"] & df12["is_picked"]).sum()),
                "2to3_all": int(pkg["df23"]["t0_is_zt"].sum()), "2to3_picked": int((pkg["df23"]["t0_is_zt"] & pkg["df23"]["is_picked"]).sum()),
                "3to4_all": int(df34["t0_is_zt"].sum()), "3to4_picked": int((df34["t0_is_zt"] & df34["is_picked"]).sum()),
            },
        },
        "sell_relay_anatomy": _df_records(anat),
        "sell_relay_5m_backtest": _df_records(s5m),
        "buy_relay_gate234": _df_records(b234),
        "buy_relay_gate4_ortho": _df_records(b4o),
        "candidate_trade_diffs": {
            "1to2_L2b_TRUEDEF_0935_WK": diffs_1to2_l2b,
            "3to4_L3_DEFECT_1030_VWAP": diffs_3to4_l3,
        },
    }
    (CUR / "relay_buy_sell_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] Wrote relay_buy_sell_results.json")


if __name__ == "__main__":
    main()
