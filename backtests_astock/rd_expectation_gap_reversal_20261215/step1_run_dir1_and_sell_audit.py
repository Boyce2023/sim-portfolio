#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_dir1_and_sell_audit.py — Direction 1 ('该强不强则为弱') & Held-Strong-Board 09:25 Cut Audit."""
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

OPEN_BUCKETS_D1 = [
    ("ALL_BUYABLE", -1.0, 0.095),
    ("<0%", -1.0, 0.0),
    ("[0%,+2%)", 0.0, 0.02),
    ("[+2%,+4%)", 0.02, 0.04),
    ("[+4%,+7%)", 0.04, 0.07),
    ("[+7%,+9.5%)", 0.07, 0.095),
]

LADDERS = [
    ("ALL", lambda s: pd.Series(True, index=s.index)),
    ("1进2", lambda s: s["t1_streak"] == 1),
    ("2进3", lambda s: s["t1_streak"] == 2),
    ("3进4", lambda s: s["t1_streak"] == 3),
    ("4板+", lambda s: s["t1_streak"] >= 4),
]


def add_tier_flags(df: pd.DataFrame) -> pd.DataFrame:
    c_yz = df["t1_is_yizi"].fillna(False)
    c_op95 = df["t1_open_ret"].fillna(0.0) >= 0.095
    c_t3 = df["t1_turn_pct"].fillna(99.0) <= 3.0
    t1_tight = c_yz | (c_op95 & c_t3)
    t1_wide = c_yz | c_op95 | c_t3
    t2_early = (~t1_tight) & (df["t1_first_seal_hhmm"] > 0) & (df["t1_first_seal_hhmm"] <= 1000) & (df["t1_seal_ratio"].fillna(0.0) >= 0.20) & (df["t1_reopen_cnt"] == 0)
    t2_early_w = (~t1_wide) & (df["t1_first_seal_hhmm"] > 0) & (df["t1_first_seal_hhmm"] <= 1000) & (df["t1_seal_ratio"].fillna(0.0) >= 0.20)
    df["tier1_tight"] = t1_tight
    df["tier1_wide"] = t1_wide
    df["tier2_early"] = t2_early
    df["tier2_early_wide"] = t2_early_w
    return df


def run_entry_matrix(df: pd.DataFrame, c300: dict[str, float], d2prev: dict[str, str]) -> pd.DataFrame:
    buy_df = df[df["t0_buyable"]].copy()
    tiers = [
        ("T1_YiziShrink", buy_df["tier1_tight"]),
        ("T1_Wide_OrTurn3", buy_df["tier1_wide"]),
        ("T2_EarlySeal_Clean", buy_df["tier2_early"]),
        ("T2_EarlySeal_Wide", buy_df["tier2_early_wide"]),
        ("ALL_ZT_BASE", pd.Series(True, index=buy_df.index)),
    ]
    rows: list[dict[str, Any]] = []
    for tname, tmask in tiers:
        tdf = buy_df[tmask]
        for lname, lfn in LADDERS:
            if tname in ("T1_Wide_OrTurn3", "T2_EarlySeal_Wide") and lname != "ALL":
                continue
            ldf = tdf[lfn(tdf)]
            for bname, lo_o, hi_o in OPEN_BUCKETS_D1:
                bdf = ldf[(ldf["t0_open_ret"] >= lo_o) & (ldf["t0_open_ret"] < hi_o)]
                for pname, lo_d, hi_d in PERIODS:
                    pdf = bdf[(bdf["buy_date"] >= lo_d) & (bdf["buy_date"] <= hi_d)]
                    st = d15_eval_slice(pdf, c300, d2prev, lo_d, hi_d)
                    st.update({"tier": tname, "ladder": lname, "open_bucket": bname, "period": pname})
                    rows.append(st)
    return pd.DataFrame(rows)


def run_sell_point_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Compare 09:25 cut vs T0 close vs Simple2-ride for held yesterday strong boards."""
    tiers = [
        ("T1_YiziShrink", df["tier1_tight"]),
        ("T1_Wide_OrTurn3", df["tier1_wide"]),
        ("T2_EarlySeal_Clean", df["tier2_early"]),
        ("ALL_ZT_BASE", pd.Series(True, index=df.index)),
    ]
    cut_conds = [
        ("cut_<0%", lambda s: s["t0_open_ret"] < 0.0),
        ("cut_<+1%", lambda s: s["t0_open_ret"] < 0.01),
        ("cut_<+2%", lambda s: s["t0_open_ret"] < 0.02),
        ("cut_<+3%", lambda s: s["t0_open_ret"] < 0.03),
        ("cut_<+4%", lambda s: s["t0_open_ret"] < 0.04),
        ("bin_[0%,+1%)", lambda s: (s["t0_open_ret"] >= 0.0) & (s["t0_open_ret"] < 0.01)),
        ("bin_[+1%,+2%)", lambda s: (s["t0_open_ret"] >= 0.01) & (s["t0_open_ret"] < 0.02)),
        ("bin_[+2%,+3%)", lambda s: (s["t0_open_ret"] >= 0.02) & (s["t0_open_ret"] < 0.03)),
        ("bin_[+3%,+5%)", lambda s: (s["t0_open_ret"] >= 0.03) & (s["t0_open_ret"] < 0.05)),
    ]
    rows: list[dict[str, Any]] = []
    for tname, tmask in tiers:
        tdf = df[tmask]
        for lname, lfn in LADDERS:
            if tname in ("T1_Wide_OrTurn3", "ALL_ZT_BASE") and lname != "ALL":
                continue
            ldf = tdf[lfn(tdf)]
            for cname, cfn in cut_conds:
                cdf = ldf[cfn(ldf)]
                for pname, lo_d, hi_d in PERIODS:
                    pdf = cdf[(cdf["buy_date"] >= lo_d) & (cdf["buy_date"] <= hi_d)]
                    if pdf.empty:
                        continue
                    c_r = pdf["held_cut0925_ret"].to_numpy(float) * 100.0
                    t0_r = pdf["held_t0c_ret"].to_numpy(float) * 100.0
                    rd_r = pdf["held_ride_ret"].to_numpy(float) * 100.0
                    can_sell = pdf["t0_can_sell_0925"].to_numpy(bool)
                    rows.append({
                        "tier": tname, "ladder": lname, "cut_rule": cname, "period": pname,
                        "n": int(len(pdf)), "can_sell_0925%": round(float(can_sell.mean() * 100.0), 1),
                        "cut0925_avg%": round(float(c_r.mean()), 2),
                        "hold_t0c_avg%": round(float(t0_r.mean()), 2),
                        "hold_ride_avg%": round(float(rd_r.mean()), 2),
                        "edge_cut_vs_t0c_pp": round(float((c_r - t0_r).mean()), 2),
                        "edge_cut_vs_ride_pp": round(float((c_r - rd_r).mean()), 2),
                        "win_cut_vs_t0c%": round(float((c_r > t0_r).mean() * 100.0), 1),
                        "win_cut_vs_ride%": round(float((c_r > rd_r).mean() * 100.0), 1),
                        "t0_seal%": round(float(pdf["t0_is_zt"].mean() * 100.0), 1),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    bms, d2prev, _ = load_indices_and_csi300()
    c300 = bms["sh000300"]
    df = pd.read_parquet(CACHE_DIR / "dir1_10cm.parquet")
    df = add_tier_flags(df)
    m_entry = run_entry_matrix(df, c300, d2prev)
    m_sell = run_sell_point_audit(df)
    m_entry.to_csv(OUT_DIR / "dir1_entry_matrix.csv", index=False)
    m_sell.to_csv(OUT_DIR / "dir1_sell_audit.csv", index=False)
    # Also run 20cm Tier1/Tier2 supplementary check
    df20 = pd.read_parquet(CACHE_DIR / "dir1_20cm.parquet")
    df20 = add_tier_flags(df20)
    m_sell20 = run_sell_point_audit(df20)
    m_sell20.to_csv(OUT_DIR / "dir1_20cm_sell_audit.csv", index=False)
    del df, df20
    gc.collect()
    print(f"[STEP1 DONE in {time.time()-t0:.1f}s] entry_rows={len(m_entry)} sell_rows={len(m_sell)}")


if __name__ == "__main__":
    main()
