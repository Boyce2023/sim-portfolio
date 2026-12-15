#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_dir2_weak_to_strong.py — Direction 2 ('该弱不弱则为强') & 2025-2026 Ecology Audit."""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from common_lib import CACHE_DIR, OUT_DIR, d15_eval_slice, load_indices_and_csi300  # noqa: E402

PERIODS = [
    ("21-24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("26_OOS", "2026-01-01", "2026-12-11"),
    ("26_H2", "2026-07-01", "2026-12-11"),
    ("25-26", "2025-01-01", "2026-12-11"),
    ("5Y", "2021-01-04", "2026-12-11"),
]

OPEN_BUCKETS_D2 = [
    ("ALL_BUYABLE", -1.0, 0.095),
    ("<-5%", -1.0, -0.05),
    ("[-5%,-2%)", -0.05, -0.02),
    ("[-2%,0%)", -0.02, 0.0),
    ("[0%,+2%)", 0.0, 0.02),
    ("[+2%,+5%)", 0.02, 0.05),
    ("[+5%,+9.5%)", 0.05, 0.095),
    ("W2S_[+2%,+9.5%)", 0.02, 0.095),
]


def get_dir2_pools(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    in_a = df["in_a"].fillna(False)
    in_b = df["in_b"].fillna(False)
    in_c = df["in_c"].fillna(False)
    in_d = df["in_d"].fillna(False)
    return [
        ("A_Lanban_Main", in_a),
        ("A1_Lanban_1B", in_a & (df["t1_streak"] == 1)),
        ("A2_Lanban_2BPlus", in_a & (df["t1_streak"] >= 2)),
        ("A3_Lanban_Late1400", df["t1_is_zt"] & (df["t1_first_seal_hhmm"] >= 1400) & (df["t1_reopen_cnt"] >= 1)),
        ("A4_Lanban_HiTurn15", df["t1_is_zt"] & (df["t1_reopen_cnt"] >= 1) & (df["t1_turn_pct"] >= 15.0)),
        ("B_Zhaban_Damian", in_b & ((df["t1_ret"] < 0.0) | (df["t1_intra_ret"] <= -0.05))),
        ("B2_Zhaban_Red", in_b & (df["t1_ret"] < 0.0)),
        ("B3_Zhaban_Vol2xRed", in_b & (df["t1_ret"] < 0.0) & (df["t1_amt_ratio20"].fillna(0.0) >= 2.0)),
        ("B4_Zhaban_Big10Y", in_b & (df["t1_ret"] < 0.0) & (df["t1_amt_yi"] >= 10.0)),
        ("B0_Zhaban_All", in_b),
        ("C_Duan3_LeM3", in_c & (df["t1_ret"] <= -0.03)),
        ("C2_Duan3_LeM5", in_c & (df["t1_ret"] <= -0.05)),
        ("C3_Duan3_DT", in_c & df["t1_is_dt"].fillna(False)),
        ("C4_Duan4Plus_LeM3", in_c & (df["t2_streak"] >= 4) & (df["t1_ret"] <= -0.03)),
        ("D_Abn10_0_10", in_d & (df["t1_sp10"] > 0.0) & (df["t1_sp10"] <= 10.0)),
        ("D2_Abn10_0_105", in_d & (df["t1_sp10"] > 0.0) & (df["t1_sp10"] <= 10.5)),
        ("D3_Abn10_Trig0", in_d & (df["t1_sp10"] <= 0.0)),
        ("D4_Abn10_Clean_NoA124", in_d & (df["t1_sp10"] > 0.0) & (df["t1_sp10"] <= 10.5) & (~df["t1_zdjk"]) & (df["t1_reg_letter_10d"] == 0) & (df["t1_sp30"].fillna(999.0) > 18.0)),
        ("D5_Abn10_Stk3Plus", in_d & (df["t1_sp10"] > 0.0) & (df["t1_sp10"] <= 10.5) & (df["t1_streak"] >= 3)),
    ]


def run_dir2_matrix(df: pd.DataFrame, c300: dict[str, float], d2prev: dict[str, str], regime_tag: str = "ALL_AMT") -> pd.DataFrame:
    buy_df = df[df["t0_buyable"]].copy()
    if regime_tag == "GE13T":
        buy_df = buy_df[buy_df["mkt_amt_t1_t"] >= 1.3]
    elif regime_tag == "LT13T":
        buy_df = buy_df[buy_df["mkt_amt_t1_t"] < 1.3]

    pools = get_dir2_pools(buy_df)
    rows: list[dict[str, Any]] = []
    for p_id, p_mask in pools:
        if regime_tag != "ALL_AMT" and p_id not in ("A_Lanban_Main", "B_Zhaban_Damian", "B4_Zhaban_Big10Y", "C_Duan3_LeM3", "D_Abn10_0_10", "D4_Abn10_Clean_NoA124"):
            continue
        pdf_pool = buy_df[p_mask]
        for bname, lo_o, hi_o in OPEN_BUCKETS_D2:
            bdf = pdf_pool[(pdf_pool["t0_open_ret"] >= lo_o) & (pdf_pool["t0_open_ret"] < hi_o)]
            for pname, lo_d, hi_d in PERIODS:
                sdf = bdf[(bdf["buy_date"] >= lo_d) & (bdf["buy_date"] <= hi_d)]
                st = d15_eval_slice(sdf, c300, d2prev, lo_d, hi_d)
                st.update({"pool": p_id, "regime": regime_tag, "open_bucket": bname, "period": pname})
                rows.append(st)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    bms, d2prev, _ = load_indices_and_csi300()
    c300 = bms["sh000300"]
    df = pd.read_parquet(CACHE_DIR / "dir2_10cm.parquet")
    m_all = run_dir2_matrix(df, c300, d2prev, "ALL_AMT")
    m_ge = run_dir2_matrix(df, c300, d2prev, "GE13T")
    m_lt = run_dir2_matrix(df, c300, d2prev, "LT13T")
    out = pd.concat([m_all, m_ge, m_lt], ignore_index=True)
    out.to_csv(OUT_DIR / "dir2_weak_to_strong_matrix.csv", index=False)

    # Also check 20cm (d) abnormal space & zhaban
    df20 = pd.read_parquet(CACHE_DIR / "dir2_20cm.parquet")
    b20 = df20[df20["t0_buyable"]].copy()
    rows20 = []
    for p_id, p_mask in [
        ("20CM_B_Zhaban_Damian", b20["in_b"].fillna(False) & ((b20["t1_ret"] < 0.0) | (b20["t1_intra_ret"] <= -0.05))),
        ("20CM_D_Abn10_0_20", b20["in_d"].fillna(False) & (b20["t1_sp10"] > 0.0) & (b20["t1_sp10"] <= 20.5)),
    ]:
        sub = b20[p_mask]
        for bname, lo_o, hi_o in [("ALL_BUYABLE", -1.0, 0.195), ("[-5%,0%)", -0.05, 0.0), ("[0%,+5%)", 0.0, 0.05), ("[+5%,+19.5%)", 0.05, 0.195)]:
            bdf = sub[(sub["t0_open_ret"] >= lo_o) & (sub["t0_open_ret"] < hi_o)]
            for pname, lo_d, hi_d in PERIODS:
                sdf = bdf[(bdf["buy_date"] >= lo_d) & (bdf["buy_date"] <= hi_d)]
                st = d15_eval_slice(sdf, c300, d2prev, lo_d, hi_d)
                st.update({"pool": p_id, "open_bucket": bname, "period": pname})
                rows20.append(st)
    pd.DataFrame(rows20).to_csv(OUT_DIR / "dir2_20cm_supp.csv", index=False)
    del df, df20, b20
    gc.collect()
    print(f"[STEP2 DONE in {time.time()-t0:.1f}s] dir2_rows={len(out)} dir2_20cm={len(rows20)}")


if __name__ == "__main__":
    main()
