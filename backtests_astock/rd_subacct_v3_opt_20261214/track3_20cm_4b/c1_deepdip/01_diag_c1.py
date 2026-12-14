#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_diag_c1.py — Dissect C1 20cm DeepDip losers (53%) & 5m exit coverage/bias (2021-2026)."""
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

OUT_DIR = TRACK3 / "c1_deepdip"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    u = pd.read_parquet(lc.RD1_W2 / "_cache/univ_full_pit.parquet")
    u["buy_date"] = u["date"].astype(str).str[:10]
    u["sig_date"] = u["t1_date"].astype(str).str[:10]
    u["code6"] = u["code6"].astype(str).str.zfill(6)

    # Broad 20cm species1 deep-dip base pool & C1 exact pool
    raw_pool = u[
        u["is_species1"] & (~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"]
        & (u["mkt"] == "20cm") & u["t1_ds_zt"].between(1, 5) & (u["t1_ret"] <= -0.05) & u["open_ret"].between(-0.09, -0.01)
    ].copy()
    c1 = raw_pool[(raw_pool["t1_ret"] <= -0.07) & raw_pool["open_ret"].between(-0.08, -0.02)].copy()
    c1["net_ret_080"] = c1["g_zt93"].astype(float) - 0.0080
    c1["exit_date"] = c1["ed_zt93"].astype(str).str[:10]
    c1["exit_hhmm"] = c1["eh_zt93"].astype(int)
    c1["score"] = -c1["t1_ret"] * 100.0

    # Merge SFC extra cols (lhb_inst_net_1d_yi, amt_yi, real_turn, zdjk) & breadth
    codes = sorted(raw_pool["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
                 "ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "dist_ma20", "dist_ma5", "dd_from_20d_high",
                 "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    sfc["real_turn"] = np.where(sfc["real_free_mcap_yi"].fillna(0) > 0, sfc["amt_yi"] / sfc["real_free_mcap_yi"] * 100.0, sfc["turn_pct"])
    sig_cols = sfc[["date", "code6", "amt_yi", "real_turn", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct"]].rename(
        columns={"date": "sig_date", "amt_yi": "sig_amt_yi", "real_turn": "sig_real_turn",
                 "lhb_inst_net_1d_yi": "sig_inst_1d", "lhb_youzi_net_1d_yi": "sig_youzi_net", "lhb_lasa_buy_pct": "sig_lasa_pct"}
    )
    c1 = c1.merge(sig_cols, on=["sig_date", "code6"], how="left")
    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    c1 = c1.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    # Check 5m availability (union bars) on D0 and D1
    op_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["close"].astype(float)))
    bars = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)
    c1["has_5m_d0"] = [(r.buy_date, r.code6) in bars for r in c1.itertuples(index=False)]
    nxt = ctx["next_map"]
    c1["d1_date"] = c1["buy_date"].map(nxt)
    c1["has_5m_d1"] = [(str(r.d1_date), r.code6) in bars for r in c1.itertuples(index=False)]

    c1_ge13 = c1[(c1["buy_date"] >= "2025-01-01") & (c1["t1_mkt_t"] >= 1.3)].copy()
    print(f"C1 total={len(c1)} | 2025+ GE13T n={len(c1_ge13)} | WR={(c1_ge13['net_ret_080']>0).mean()*100:.1f}% | med={c1_ge13['net_ret_080'].median()*100:+.2f}% | avg={c1_ge13['net_ret_080'].mean()*100:+.2f}%")
    print("Backfill bias check (2025+ GE13T):")
    for col in ("has_5m_d0", "has_5m_d1"):
        for val in (True, False):
            s = c1_ge13[c1_ge13[col] == val]
            print(f"  {col}={str(val):5s}: n={len(s):2d}, wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:5.1f}%, avg={s['net_ret_080'].mean()*100 if len(s) else 0:+6.2f}%, med={s['net_ret_080'].median()*100 if len(s) else 0:+6.2f}%")

    print("\n=== DISSECTING C1 (2025+ GE13T, n=75) & ALL 5Y (n=392) ===")
    checks = [
        ("t1_amt_vs_ma5 <= 1.0 (shrink)", lambda d: d["t1_amt_vs_ma5"] <= 1.0),
        ("t1_amt_vs_ma5 > 1.0 (vol expand)", lambda d: d["t1_amt_vs_ma5"] > 1.0),
        ("t1_amt_vs_ma5 <= 1.2", lambda d: d["t1_amt_vs_ma5"] <= 1.2),
        ("t1_dist_ma20 >= 0.0 (above MA20)", lambda d: d["t1_dist_ma20"] >= 0.0),
        ("t1_dist_ma20 < 0.0 (below MA20)", lambda d: d["t1_dist_ma20"] < 0.0),
        ("t1_dist_ma20 >= -0.05", lambda d: d["t1_dist_ma20"] >= -0.05),
        ("t1_ds_zt == 1", lambda d: d["t1_ds_zt"] == 1),
        ("t1_ds_zt in [1,2]", lambda d: d["t1_ds_zt"].between(1, 2)),
        ("t1_ds_zt in [3,5]", lambda d: d["t1_ds_zt"].between(3, 5)),
        ("t1_consec_yin == 1", lambda d: d["t1_consec_yin"] == 1),
        ("t1_consec_yin >= 2", lambda d: d["t1_consec_yin"] >= 2),
        ("open_ret in [-8%,-5%]", lambda d: d["open_ret"].between(-0.08, -0.05)),
        ("open_ret in (-5%,-2%]", lambda d: d["open_ret"].between(-0.04999, -0.02)),
        ("sig_lasa_pct < 20", lambda d: d["sig_lasa_pct"].fillna(0) < 20.0),
        ("sig_lasa_pct >= 20", lambda d: d["sig_lasa_pct"].fillna(0) >= 20.0),
        ("sig_inst_1d < 0", lambda d: d["sig_inst_1d"].fillna(0) < 0.0),
        ("sig_amt_yi >= 8", lambda d: d["sig_amt_yi"].fillna(0) >= 8.0),
        ("t1_adv_pct >= 40", lambda d: d["t1_adv_pct"].fillna(0) >= 40.0),
        ("t1_adv_pct < 40", lambda d: d["t1_adv_pct"].fillna(0) < 40.0),
        ("t1_dt_cnt < 15", lambda d: d["t1_dt_cnt"].fillna(0) < 15),
        ("t1_mkt_amt_ratio_20d <= 1.15", lambda d: d["t1_mkt_amt_ratio_20d"].fillna(1) <= 1.15),
        ("t1_dd_from_peak25 >= -0.25", lambda d: d["t1_dd_from_peak25"] >= -0.25),
    ]
    c1_p1 = c1[(c1["buy_date"] <= "2024-12-31") & (c1["t1_mkt_t"] >= 1.3)]
    c1_p1_all = c1[c1["buy_date"] <= "2024-12-31"]
    for nm, fn in checks:
        s25 = c1_ge13[fn(c1_ge13)]
        s21 = c1_p1_all[fn(c1_p1_all)]
        print(f"  {nm:34s} | 25+GE13T: n={len(s25):2d} wr={(s25['net_ret_080']>0).mean()*100 if len(s25) else 0:5.1f}% avg={s25['net_ret_080'].mean()*100 if len(s25) else 0:+6.2f}% med={s25['net_ret_080'].median()*100 if len(s25) else 0:+6.2f}% | 21-24all: n={len(s21):3d} wr={(s21['net_ret_080']>0).mean()*100 if len(s21) else 0:5.1f}% avg={s21['net_ret_080'].mean()*100 if len(s21) else 0:+6.2f}%")
    print(f"[01_diag_c1 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
