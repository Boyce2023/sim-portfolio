#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_probe_is_val.py — Strictly IS (21-23) & VAL (24) physical feature probe (ZERO VAULT touch!)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

PB_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_sector_playbooks_20261204")
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(PB_DIR) not in sys.path:
    sys.path.insert(0, str(PB_DIR))
import _sim_eval_lib as sel  # noqa: E402


def attach_returns_iv(df_iv: pd.DataFrame, daily_idx: dict, hm: str = "simple2") -> pd.DataFrame:
    res = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type="open")
           for c6, dt_s in zip(df_iv["c6"], df_iv["dt"])]
    out = df_iv.copy()
    out["ret_030"] = [x["net_ret"] for x in res]
    out["exit_date"] = [x["exit_date"] for x in res]
    out["exit_hhmm"] = [x["exit_hhmm"] for x in res]
    return out


def main() -> None:
    cols = [
        "dt", "c6", "hygiene_std", "kpl180_hit", "prev_streak", "prev_is_zt", "prev_is_yizi",
        "open_ret", "prev_ret", "prev_ret_5d", "prev_ret_20d", "prev_low_ret", "prev_seal_ratio",
        "prev_zt_cnt_60d", "prev_zt_cnt_120d", "prev_big10_cnt_120d", "prev_mkt20_zt", "mkt20_yz0925",
        "d10_max_streak", "d10_open_ret", "d10_yizi_open", "d10_ret5_rk", "d10_seal_yi",
        "d10_seal_mkt_bps", "d10_seal_rfmv_pct", "d10_open_board_cnt", "d10_lead_lag_5d",
        "plate_mem_cnt", "plate_0925_strong_cnt_ex", "plate_0925_strong_frac_ex",
        "plate_0925_yz_cnt_ex", "plate_0925_mean_open_ex", "plate_prev_zt_cnt",
        "stk_amt_mkt_bps", "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "prev_real_turn",
    ]
    df = pd.read_parquet(CACHE_DIR / "panel20_enriched.parquet", columns=cols)
    df_iv = df[(df["dt"] <= "2024-12-31") & df["hygiene_std"]].copy().reset_index(drop=True)
    del df
    with open(PB_DIR / "_cache/daily_idx20_full.pkl", "rb") as f:
        daily_idx = pickle.load(f)

    # Probe 1: Branch B (follow-effect) candidate universe in IS/VAL: kpl180 & d10_max_streak >= 2 & (~prev_is_zt) & (prev_ret >= 0.04 or d10_ret5_rk <= 3)
    m_b_base = (
        (df_iv["kpl180_hit"] == 1)
        & (df_iv["d10_max_streak"].fillna(0) >= 2)
        & (~df_iv["prev_is_zt"].fillna(False))
        & ((df_iv["prev_ret"].fillna(0) >= 0.05) | (df_iv["d10_ret5_rk"].fillna(999) <= 2))
    )
    b_sub = attach_returns_iv(df_iv[m_b_base], daily_idx, "simple2")
    b_is = b_sub[b_sub["dt"] <= "2023-12-31"]
    b_val = b_sub[b_sub["dt"] >= "2024-01-01"]
    print(f"=== Branch B Probe Base (IS={len(b_is)}, VAL={len(b_val)}) | IS mean={b_is['ret_030'].mean()*100:+.2f}%, VAL mean={b_val['ret_030'].mean()*100:+.2f}% ===")

    probe_feats = [
        ("d10_max_streak", [0, 2, 3, 4, 10]),
        ("d10_yizi_open", [-0.5, 0.5, 1.5]),
        ("d10_open_ret", [-0.15, -0.01, 0.02, 0.06, 0.15]),
        ("d10_seal_mkt_bps", [-1, 0.01, 1.0, 3.0, 100]),
        ("d10_seal_rfmv_pct", [-1, 0.01, 2.0, 6.0, 100]),
        ("plate_0925_strong_cnt_ex", [-0.5, 0.5, 2.5, 5.5, 100]),
        ("plate_0925_strong_frac_ex", [-0.01, 0.05, 0.12, 0.25, 1.01]),
        ("plate_0925_yz_cnt_ex", [-0.5, 0.5, 1.5, 100]),
        ("plate_0925_mean_open_ex", [-0.10, 0.0, 0.01, 0.025, 0.20]),
        ("prev_ret", [-0.30, 0.05, 0.09, 0.14, 0.25]),
        ("d10_ret5_rk", [0, 1.5, 2.5, 4.5, 999]),
        ("open_ret", [-0.20, -0.03, 0.00, 0.04, 0.08, 0.21]),
        ("stk_amt20_mkt_bps", [0, 1.0, 2.5, 6.0, 999]),
        ("stk_amt_vs_ma20", [0, 1.2, 2.0, 3.5, 999]),
        ("prev_real_turn", [0, 8, 18, 35, 200]),
    ]
    for col, bins in probe_feats:
        print(f"\n  [{col}]")
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            mi = (b_is[col].fillna(-99) >= lo) & (b_is[col].fillna(-99) < hi)
            mv = (b_val[col].fillna(-99) >= lo) & (b_val[col].fillna(-99) < hi)
            si = b_is.loc[mi, "ret_030"]
            sv = b_val.loc[mv, "ret_030"]
            print(f"    [{lo:6.2f},{hi:6.2f}): IS(n={len(si):4d})={si.mean()*100 if len(si) else 0:+5.2f}% | VAL(n={len(sv):4d})={sv.mean()*100 if len(sv) else 0:+5.2f}%")

    # Probe 2: Branch C (Old Monster catch-up) candidate universe in IS/VAL
    m_c_base = (
        (df_iv["kpl180_hit"] == 1)
        & (df_iv["d10_max_streak"].fillna(0) >= 2)
        & (df_iv["prev_zt_cnt_120d"].fillna(0) >= 1)
        & (df_iv["d10_lead_lag_5d"].fillna(0) >= 0.05)
    )
    c_sub = attach_returns_iv(df_iv[m_c_base], daily_idx, "simple2")
    c_is = c_sub[c_sub["dt"] <= "2023-12-31"]
    c_val = c_sub[c_sub["dt"] >= "2024-01-01"]
    print(f"\n=== Branch C Probe Base (IS={len(c_is)}, VAL={len(c_val)}) | IS mean={c_is['ret_030'].mean()*100:+.2f}%, VAL mean={c_val['ret_030'].mean()*100:+.2f}% ===")
    for col, bins in [
        ("prev_zt_cnt_120d", [1, 2, 3, 5, 50]),
        ("d10_max_streak", [2, 3, 4, 15]),
        ("plate_0925_strong_frac_ex", [-0.01, 0.08, 0.18, 1.01]),
        ("prev_ret", [-0.20, 0.02, 0.06, 0.12, 0.25]),
        ("stk_amt_vs_ma20", [0, 1.2, 2.0, 3.5, 999]),
        ("d10_lead_lag_5d", [0.05, 0.12, 0.22, 2.0]),
        ("open_ret", [-0.20, -0.03, 0.00, 0.04, 0.21]),
    ]:
        print(f"\n  [{col}]")
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            mi = (c_is[col].fillna(-99) >= lo) & (c_is[col].fillna(-99) < hi)
            mv = (c_val[col].fillna(-99) >= lo) & (c_val[col].fillna(-99) < hi)
            si = c_is.loc[mi, "ret_030"]
            sv = c_val.loc[mv, "ret_030"]
            print(f"    [{lo:6.2f},{hi:6.2f}): IS(n={len(si):4d})={si.mean()*100 if len(si) else 0:+5.2f}% | VAL(n={len(sv):4d})={sv.mean()*100 if len(sv) else 0:+5.2f}%")


if __name__ == "__main__":
    main()
