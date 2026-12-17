#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_qa_audit_and_kline.py — Causal, collinearity, pos20_hl vs cc, and raw K-line spot-check audit."""
from __future__ import annotations

import os, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217")
OUT = BASE / "w4_portfolio_ablation_and_qa"
SFC_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")


def check_causal_and_3to4_pos20(df: pd.DataFrame) -> None:
    bad_ws = df[df["ws_date"] >= df["sig_date"]]
    bad_sig = df[df["sig_date"] >= df["buy_date"]]
    core = ["dd20_hl", "dd60_hl", "pos20_hl", "pos20_cc", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "days_since_peak_60d"]
    nan_cnt = int(df[core].isna().sum().sum())
    print(f"[CAUSAL] rows={len(df)} | ws>=sig={len(bad_ws)} | sig>=buy={len(bad_sig)} | core_nans={nan_cnt}")
    if not bad_sig.empty:
        print(bad_sig[["strategy_id", "code6", "name", "ws_date", "sig_date", "buy_date"]].to_string(index=False))

    s34 = df[df["strategy_id"] == "s_3to4"].copy()
    s34["epoch"] = np.where(s34["buy_date"] < "2025-01-01", "IS", "OOS")
    s34["in_dd"] = s34["dd20_hl"].between(-0.25, -0.10, inclusive="both")
    for pcol in ("pos20_cc", "pos20_hl"):
        m = s34["in_dd"] & (s34[pcol] <= 0.50)
        sub_is = s34[m & (s34["epoch"] == "IS")]
        sub_oos = s34[m & (s34["epoch"] == "OOS")]
        sub_26 = s34[m & (s34["buy_date"] >= "2026-01-01")]
        print(
            f"[3to4 {pcol}<=0.50 & dd20 in [-25,-10]] "
            f"ALL N={m.sum()} WR={(s34.loc[m,'net_ret_120']>0).mean()*100:.1f}% avg={s34.loc[m,'net_ret_120'].mean()*100:+.2f}% | "
            f"IS N={len(sub_is)} WR={(sub_is['net_ret_120']>0).mean()*100:.1f}% avg={sub_is['net_ret_120'].mean()*100:+.2f}% | "
            f"OOS N={len(sub_oos)} WR={(sub_oos['net_ret_120']>0).mean()*100:.1f}% avg={sub_oos['net_ret_120'].mean()*100:+.2f}% | "
            f"26 N={len(sub_26)} avg={sub_26['net_ret_120'].mean()*100:+.2f}%"
        )
    diff_rows = s34[s34["in_dd"] & ((s34["pos20_cc"] <= 0.50) != (s34["pos20_hl"] <= 0.50))]
    print(f"[3to4 pos20_cc vs pos20_hl diff count] = {len(diff_rows)}")
    if not diff_rows.empty:
        print(diff_rows[["buy_date", "code6", "name", "orig_score", "dd20_hl", "pos20_cc", "pos20_hl", "net_ret_120"]].to_string(index=False))


def raw_kline_verify(df: pd.DataFrame) -> None:
    targets = [
        ("s_1to2", "dd20<-25%"),
        ("s_3to4", "dd20 in [-25,-10]&pos20<=0.5"),
        ("s_20cm_l1_lowopen", "days60>20"),
        ("s_duli_20cm", "2607+ dd20>-15%"),
    ]
    picks = []
    p1 = df[(df["strategy_id"] == "s_1to2") & (df["dd20_hl"] < -0.25)].nsmallest(4, "net_ret_120").assign(tag="1to2_dd20_lt25")
    p2 = df[(df["strategy_id"] == "s_3to4") & (df["dd20_hl"].between(-0.25, -0.10)) & (df["pos20_cc"] <= 0.50)].nsmallest(4, "net_ret_120").assign(tag="3to4_mid_trap")
    p3 = df[(df["strategy_id"] == "s_20cm_l1_lowopen") & (df["days_since_peak_60d"] > 20)].nsmallest(3, "net_ret_120").assign(tag="L1_days60_gt20")
    p4 = df[(df["strategy_id"] == "s_duli_20cm") & (df["buy_date"] >= "2026-07-01") & (df["dd20_hl"] > -0.15)].assign(tag="duli20cm_high")
    samp = pd.concat([p1, p2, p3, p4], ignore_index=True)

    codes = sorted(set(samp["code6"].astype(str).str.zfill(6)) | {"600103"})
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "amt_yi", "qfq_factor"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        sfc["q_" + c] = sfc[c].astype(float) / sfc["qfq_factor"].astype(float)

    rows = []
    for r in samp.itertuples(index=False):
        c6, ws = str(r.code6).zfill(6), str(r.ws_date)[:10]
        sub = sfc[(sfc["code6"] == c6) & (sfc["date"] <= ws)]
        w20, w60 = sub.tail(20), sub.tail(60)
        wc = float(w20.iloc[-1]["q_close"])
        dd20 = wc / float(w20["q_high"].max()) - 1.0
        dd60 = wc / float(w60["q_high"].max()) - 1.0
        oh20 = float(w20.loc[((w20["q_open"] + w20["q_high"] + w20["q_low"] + w20["q_close"]) / 4.0) > wc, "amt_yi"].sum()) / max(float(w20["amt_yi"].sum()), 1e-9)
        pk60_idx = int(np.argmax(w60["q_high"].to_numpy()))
        dsp60 = len(w60) - 1 - pk60_idx
        rows.append({
            "tag": r.tag, "code6": c6, "name": r.name, "buy_date": r.buy_date, "ws_date": ws,
            "feat_dd20": round(float(r.dd20_hl), 6), "raw_dd20": round(dd20, 6), "err_dd20": abs(dd20 - float(r.dd20_hl)),
            "feat_dd60": round(float(r.dd60_hl), 6), "raw_dd60": round(dd60, 6), "err_dd60": abs(dd60 - float(r.dd60_hl)),
            "feat_oh20": round(float(r.overhead_amt_ratio_20d), 6), "raw_oh20": round(oh20, 6), "err_oh20": abs(oh20 - float(r.overhead_amt_ratio_20d)),
            "feat_dsp60": int(r.days_since_peak_60d), "raw_dsp60": int(dsp60),
        })
    # Also compute 600103 青山纸业 on 2026-12-15 (sig 2026-12-16, buy 2026-12-17)
    qs = sfc[(sfc["code6"] == "600103") & (sfc["date"] <= "2026-12-15")]
    w20, w60 = qs.tail(20), qs.tail(60)
    wc = float(w20.iloc[-1]["q_close"])
    q_dd20 = wc / float(w20["q_high"].max()) - 1.0
    q_dd60 = wc / float(w60["q_high"].max()) - 1.0
    q_oh20 = float(w20.loc[((w20["q_open"] + w20["q_high"] + w20["q_low"] + w20["q_close"]) / 4.0) > wc, "amt_yi"].sum()) / max(float(w20["amt_yi"].sum()), 1e-9)
    # peak-after runup or low-to-high runup in w20
    q_low_before_pk = float(w20.iloc[:int(np.argmax(w20["q_high"].to_numpy())) + 1]["q_low"].min())
    q_runup20 = float(w20["q_high"].max()) / q_low_before_pk - 1.0
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "qa_kline_spotcheck.csv", index=False)
    print(f"[KLINE] n={len(out)} | max_err_dd20={out['err_dd20'].max():.2e} | max_err_dd60={out['err_dd60'].max():.2e} | max_err_oh20={out['err_oh20'].max():.2e} | max_err_dsp60={(out['feat_dsp60']-out['raw_dsp60']).abs().max()}")
    print(f"[600103 @ ws=2026-12-15] close={wc:.4f} dd20_hl={q_dd20*100:.2f}% dd60_hl={q_dd60*100:.2f}% runup20_hl={q_runup20*100:.2f}% oh20={q_oh20*100:.2f}% (sfc_max_date={sfc[sfc['code6']=='600103']['date'].max()})")


if __name__ == "__main__":
    df = pd.read_parquet(BASE / "s61_overhead_features_all.parquet")
    check_causal_and_3to4_pos20(df)
    raw_kline_verify(df)
