#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_test_c1_ice_and_5m.py — Test C1 panic-contagion filter (t1_dt_cnt + consec_yin) across 5 regimes & 5m exits."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TRACK3 = Path(__file__).resolve().parent.parent
if str(TRACK3) not in sys.path:
    sys.path.insert(0, str(TRACK3))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret, nxt = ctx["cal"], ctx["c3_ret"], ctx["next_map"]
    u = pd.read_parquet(lc.RD1_W2 / "_cache/univ_full_pit.parquet")
    u["buy_date"] = u["date"].astype(str).str[:10]
    u["sig_date"] = u["t1_date"].astype(str).str[:10]
    u["code6"] = u["code6"].astype(str).str.zfill(6)

    c1 = u[
        u["is_species1"] & (~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"]
        & (u["mkt"] == "20cm") & u["t1_ds_zt"].between(1, 5)
        & (u["t1_ret"] <= -0.07) & u["open_ret"].between(-0.08, -0.02)
    ].copy()
    c1["net_ret_080"] = c1["g_zt93"].astype(float) - 0.0080
    c1["exit_date"] = c1["ed_zt93"].astype(str).str[:10]
    c1["exit_hhmm"] = c1["eh_zt93"].astype(int)
    c1["score"] = -c1["t1_ret"] * 100.0

    codes = sorted(c1["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "open", "high", "close", "pre_close", "adj_close", "qfq_factor",
                 "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    c1 = c1.merge(sfc[["date", "code6", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct"]].rename(
        columns={"date": "sig_date", "lhb_inst_net_1d_yi": "sig_i1d", "lhb_lasa_buy_pct": "sig_lasa"}
    ), on=["sig_date", "code6"], how="left")
    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    c1 = c1.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    print("=== 1. PLATEAU ON t1_dt_cnt & consec_yin & open_ret (>=1.3T in E25_26, 2-slot) ===")
    variants = [
        ("BASE_GE13T", (c1["t1_mkt_t"] >= 1.3)),
        ("CY1_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_consec_yin"] <= 1)),
        ("DT6_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 6)),
        ("DT8_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 8)),
        ("DT10_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 10)),
        ("DT12_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 12)),
        ("DT15_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 15)),
        ("DT8_CY1_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 8) & (c1["t1_consec_yin"] <= 1)),
        ("DT10_CY1_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 10) & (c1["t1_consec_yin"] <= 1)),
        ("DT10_CY1_LASA20_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 10) & (c1["t1_consec_yin"] <= 1) & (c1["sig_lasa"].fillna(0) < 20)),
        ("DT8_CY1_I1D0_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 8) & (c1["t1_consec_yin"] <= 1) & (c1["sig_i1d"].fillna(0) >= 0)),
        ("CY1_I1D0_LASA20_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_consec_yin"] <= 1) & (c1["sig_i1d"].fillna(0) >= 0) & (c1["sig_lasa"].fillna(0) < 20)),
        ("OPEN_DEEP4_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["open_ret"] <= -0.04)),
        ("CY1_OPEN_DEEP3_GE13T", (c1["t1_mkt_t"] >= 1.3) & (c1["t1_consec_yin"] <= 1) & (c1["open_ret"] <= -0.03)),
    ]
    for nm, mask in variants:
        sub = c1[mask].copy()
        m_p2 = le.eval_window(sub, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
        m_h1 = le.eval_window(sub, cal, c3_ret, "2026-01-01", "2026-06-30", 2)
        m_h2 = le.eval_window(sub, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
        m_e = le.eval_window(sub, cal, c3_ret, "2025-01-01", "2026-12-14", 2)
        print(f"  {nm:22s} | n={m_e['exec_n']:2d} wr={m_e['wr%']:4.1f}% med={m_e['med80%']:+5.2f}% avg={m_e['avg80%']:+5.2f}% | 120x={m_e['nav_120x']:.3f}x st3={m_e['exTop3_80x']:.3f}x mdd={m_e['mdd_120%']:5.1f}% | 25:{m_p2['nav_120x']:.2f}x H1:{m_h1['nav_120x']:.2f}x H2:{m_h2['nav_120x']:.2f}x")
    print(f"[04_test_c1_ice_and_5m DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
