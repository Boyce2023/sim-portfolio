#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_explore_c1_grid.py — IS(21-23) + VAL(24) feature scan & 3-round convergence on C1 20cm DeepDip."""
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
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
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
        columns=["date", "code6", "amt_yi", "turn_pct", "real_free_mcap_yi", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct", "first_seal_hhmm", "reopen_cnt", "seal_ratio"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    sfc["real_turn"] = np.where(sfc["real_free_mcap_yi"].fillna(0) > 0, sfc["amt_yi"] / sfc["real_free_mcap_yi"] * 100.0, sfc["turn_pct"])
    c1 = c1.merge(sfc.rename(columns={"date": "sig_date", "amt_yi": "sig_amt", "real_turn": "sig_rt", "lhb_inst_net_1d_yi": "sig_i1d", "lhb_lasa_buy_pct": "sig_lasa"}), on=["sig_date", "code6"], how="left")
    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    c1 = c1.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    # Scan candidate physical rules on IS (21-23) + VAL (24) vs VAULT (25-26, >=1.3T)
    rules = [
        ("BASE_C1", lambda d: pd.Series(True, index=d.index)),
        ("F1: consec_yin<=1", lambda d: d["t1_consec_yin"] <= 1),
        ("F2: sig_i1d>=0", lambda d: d["sig_i1d"].fillna(0) >= 0.0),
        ("F3: sig_lasa<20", lambda d: d["sig_lasa"].fillna(0) < 20.0),
        ("F4: ds_zt<=3", lambda d: d["t1_ds_zt"] <= 3),
        ("F5: ds_zt<=2", lambda d: d["t1_ds_zt"] <= 2),
        ("F6: open<=-0.03", lambda d: d["open_ret"] <= -0.03),
        ("F7: open<=-0.04", lambda d: d["open_ret"] <= -0.04),
        ("F8: dist_ma10>=-0.02", lambda d: d["t1_dist_ma10"].fillna(-1) >= -0.02),
        ("F9: dist_ma5>=-0.05", lambda d: d["t1_dist_ma5"].fillna(-1) >= -0.05),
        ("F10: ret_20d>=0.20", lambda d: d["t1_ret_20d"].fillna(0) >= 0.20),
        ("F11: zt_cnt_20d>=2", lambda d: d["t1_zt_cnt_20d"].fillna(0) >= 2),
        ("F12: sig_rt>=15", lambda d: d["sig_rt"].fillna(0) >= 15.0),
        ("F13: sig_rt<=45", lambda d: d["sig_rt"].fillna(0) <= 45.0),
        ("F14: t1_adv>=35", lambda d: d["t1_adv_pct"].fillna(0) >= 35.0),
        ("F15: t1_dt_cnt>=10", lambda d: d["t1_dt_cnt"].fillna(0) >= 10),
        ("C_F1_F2", lambda d: (d["t1_consec_yin"] <= 1) & (d["sig_i1d"].fillna(0) >= 0.0)),
        ("C_F1_F3", lambda d: (d["t1_consec_yin"] <= 1) & (d["sig_lasa"].fillna(0) < 20.0)),
        ("C_F1_F2_F3", lambda d: (d["t1_consec_yin"] <= 1) & (d["sig_i1d"].fillna(0) >= 0.0) & (d["sig_lasa"].fillna(0) < 20.0)),
        ("C_F1_F6", lambda d: (d["t1_consec_yin"] <= 1) & (d["open_ret"] <= -0.03)),
        ("C_F1_F2_F6", lambda d: (d["t1_consec_yin"] <= 1) & (d["sig_i1d"].fillna(0) >= 0.0) & (d["open_ret"] <= -0.03)),
        ("C_F1_F2_F3_F6", lambda d: (d["t1_consec_yin"] <= 1) & (d["sig_i1d"].fillna(0) >= 0.0) & (d["sig_lasa"].fillna(0) < 20.0) & (d["open_ret"] <= -0.03)),
        ("C_F2_F6", lambda d: (d["sig_i1d"].fillna(0) >= 0.0) & (d["open_ret"] <= -0.03)),
        ("C_F4_F1_F2", lambda d: (d["t1_ds_zt"] <= 3) & (d["t1_consec_yin"] <= 1) & (d["sig_i1d"].fillna(0) >= 0.0)),
    ]
    print("=== C1 ENTRY FILTER SCAN: IS(21-23) / VAL(24) / E25_26(>=1.3T 2-slot) ===")
    for nm, fn in rules:
        sub = c1[fn(c1)].copy()
        s_is = sub[sub["buy_date"] <= "2023-12-31"]
        s_val = sub[(sub["buy_date"] >= "2024-01-01") & (sub["buy_date"] <= "2024-12-31")]
        s_25 = sub[(sub["buy_date"] >= "2025-01-01") & (sub["t1_mkt_t"] >= 1.3)]
        m2 = le.eval_window(s_25, cal, c3_ret, "2025-01-01", "2026-12-14", n_slots=2)
        print(f"  {nm:20s} | IS(n={len(s_is):3d}): wr={(s_is['net_ret_080']>0).mean()*100 if len(s_is) else 0:4.1f}% avg={s_is['net_ret_080'].mean()*100 if len(s_is) else 0:+5.2f}% | VAL(n={len(s_val):2d}): wr={(s_val['net_ret_080']>0).mean()*100 if len(s_val) else 0:4.1f}% avg={s_val['net_ret_080'].mean()*100 if len(s_val) else 0:+5.2f}% | 25+2s(n={m2['exec_n']:2d}): wr={m2['wr%']:4.1f}% med={m2['med80%']:+5.2f}% 120x={m2['nav_120x']:.3f}x mdd={m2['mdd_120%']:5.1f}%")
    print(f"[03_explore_c1_grid DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
