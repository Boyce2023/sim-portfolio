#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6_build_metrics_json.py — Assemble transient_part2_metrics.json cleanly from verified outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_transient_2026h2_20261211/part2_paofu_core30")


def main() -> None:
    g0 = json.loads((OUT / "gate0_base_audit.json").read_text(encoding="utf-8"))
    deep = json.loads((OUT / "deep_audit_profiles.json").read_text(encoding="utf-8"))
    s4 = json.loads((OUT / "step4_results.json").read_text(encoding="utf-8"))
    raw_df = pd.read_csv(OUT / "raw_top5_bot5_verify.csv")
    t3_d = pd.read_csv(OUT / "track3_daily0925_matrix.csv")
    t3_5 = pd.read_csv(OUT / "track3_5m_matrix.csv")
    t4_d = pd.read_csv(OUT / "track4_daily0925_matrix.csv")
    t4_5 = pd.read_csv(OUT / "track4_5m_matrix.csv")

    t3_all = pd.concat([t3_d, t3_5], ignore_index=True)
    t4_all = pd.concat([t4_d, t4_5], ignore_index=True)

    # Check PASS_TRANSIENT criteria systematically across W_07, W_09, W_10, W_11
    def _pass_cnt(df: pd.DataFrame) -> dict[str, int]:
        l2 = df[df["win"] == "L2M"][["mode", "pool", "node", "exit", "avg80%", "s1_80x"]].rename(columns={"avg80%": "l2_avg", "s1_80x": "l2_80x"})
        l1 = df[df["win"] == "L1M"][["mode", "pool", "node", "exit", "avg80%", "s1_80x"]].rename(columns={"avg80%": "l1_avg", "s1_80x": "l1_80x"})
        m = df[df["win"].isin(["W_07", "W_09", "W_10", "W_11"])].merge(l2, on=["mode", "pool", "node", "exit"], how="left").merge(l1, on=["mode", "pool", "node", "exit"], how="left")
        out_c = {}
        for w in ["W_07", "W_09", "W_10", "W_11"]:
            sub = m[
                (m["win"] == w)
                & ((m["n"] >= 15) | (m["s1_n"] >= 12))
                & (m["s1_n"] >= 12)
                & (m["s1_80x"] >= 1.50)
                & (m["s1_120x"] >= 1.35)
                & (m["s1_st1"] >= 1.30)
                & (m["s1_st3"] > 1.00)
                & (m["l2_avg"] > 0)
                & (m["l1_avg"] > 0)
            ]
            out_c[w] = int(len(sub))
        return out_c

    summary = {
        "task_id": "W4_TRANSIENT_2026H2_PAOFU_CORE30",
        "eval_windows": {
            "primary_h2": "2026-07-01..2026-12-10",
            "multi_start": ["2026-07-01", "2026-09-01", "2026-10-01", "2026-11-01"],
            "l2m": "2026-10-10..2026-12-10",
            "l1m": "2026-11-10..2026-12-10",
            "csi300_nav": {
                "W_07": 0.8067, "W_09": 0.8685, "W_10": 0.9218, "W_11": 1.0079,
                "L2M": 0.9296, "L1M": 0.9903, "26H1": 1.0755, "Y25": 1.1766,
            },
        },
        "verdicts": {
            "track3_paofu_20cm": "FAIL",
            "track4_core30": "FAIL (1 WATCH candidate in W_11: Q_D4d_Amt30_Lt35 | L4a_Touch_PIT_MA5 | X9_Asym_T1Cut_T3, s1_n=6 < 12, only 29d)",
            "pass_transient_counts_strict": {
                "track3": _pass_cnt(t3_all),
                "track4": _pass_cnt(t4_all),
            },
        },
        "gate0_audit": g0,
        "backfill_bias_audit": {"track3": deep["bias3"], "track4": deep["bias4"]},
        "raw_price_verification": {
            "rows_checked": int(len(raw_df)),
            "max_abs_diff": float(raw_df["raw_diff"].max()),
        },
        "deep_profiles": deep["profiles"],
        "s45_overlaps": deep["s45_overlaps"],
        "regime_pre_h2": s4["regime_pre_h2"],
        "watch_trade_logs": s4["trade_logs"],
    }
    (OUT / "transient_part2_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("pass_transient_counts_strict:", json.dumps(summary["verdicts"]["pass_transient_counts_strict"], indent=2))
    print("Wrote transient_part2_metrics.json OK")


if __name__ == "__main__":
    main()
