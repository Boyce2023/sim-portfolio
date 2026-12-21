#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_perturb_and_verify.py — Parameter perturbation (2025 DEV vs 2026 OOS) & raw a_daily K-line spotcheck."""
from __future__ import annotations

import os, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from _w2_data_loader import SIM, load_market_ctx
from _w2_step2_helpers import build_signal_rows, run_selector
from _w2_step3_rankers import _rk
from _w2_summary_lib import summarize_strategy


def main() -> None:
    ctx = load_market_ctx()
    tape_2y = ctx["df"][ctx["df"]["trade_date"] >= "2025-01-01"].copy()
    d2i, c2j, bm = ctx["d2i"], ctx["c2j"], ctx["buyable_m"]
    tape_by_dt = {}
    for sd, g in tape_2y.groupby("trade_date"):
        if sd not in d2i or d2i[sd] + 1 >= bm.shape[0]:
            continue
        ti = d2i[sd]
        sub = g.loc[[c in c2j and bm[ti + 1, c2j[c]] for c in g["code6"]]].copy()
        if not sub.empty:
            tape_by_dt[sd] = sub
    l3_sets = {k: set(v) for k, v in ctx["l3_codes"].items()}
    sigs = build_signal_rows(ctx, "ZSXQ_FULL15", "Top1")
    yr_cnt = {"2Y": 437, "2025": 219, "2026": 218}

    # Parameter perturbation grid around C05 & C02 (no overfitting check)
    grid = [
        ("P_C05_BASE_25_300", 25.0, 300.0, "zt_cnt_120d", 0.4, 0.3, 0.3),
        ("P_C05_CAP_20_250", 20.0, 250.0, "zt_cnt_120d", 0.4, 0.3, 0.3),
        ("P_C05_CAP_35_500", 35.0, 500.0, "zt_cnt_120d", 0.4, 0.3, 0.3),
        ("P_C05_ZT60", 25.0, 300.0, "zt_cnt_60d", 0.4, 0.3, 0.3),
        ("P_C05_ZT250", 25.0, 300.0, "zt_cnt_250d", 0.4, 0.3, 0.3),
        ("P_C05_W_50_25_25", 25.0, 300.0, "zt_cnt_120d", 0.5, 0.25, 0.25),
        ("P_C05_W_20_40_40", 25.0, 300.0, "zt_cnt_120d", 0.2, 0.4, 0.4),
        ("P_C02_MID_25_300", 25.0, 300.0, "zt_cnt_120d", 0.4, 0.0, 0.6),  # zt120 + vr5/rush
    ]
    p_rows = []
    for pname, lo, hi, zcol, wz, wr, wv in grid:
        def fn(sr, _lo=lo, _hi=hi, _zc=zcol, _wz=wz, _wr=wr, _wv=wv):
            g = tape_by_dt.get(sr["trade_date"])
            if g is None: return None
            sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
            if sub.empty: return None
            d2 = sub[(sub["float_mv_yi"] >= _lo) & (sub["float_mv_yi"] <= _hi)]
            if not d2.empty: sub = d2
            sc = _wz * _rk(sub[_zc]) + _wr * _rk(sub["ret"]) + _wv * _rk(sub["vr_5d"])
            return [sub["code6"].iloc[int(np.argmax(sc))]]
        recs, _ = run_selector(ctx, sigs, fn)
        for row in summarize_strategy(pname, recs, yr_cnt, horizons=("max15", "d5", "d10", "live")):
            p_rows.append(row)
        if pname == "P_C05_BASE_25_300":
            # Spot-check 10 trades directly against raw a_daily.parquet
            chk = recs[::43][:10]
            chk_codes = sorted({r["picked_codes"] for r in chk})
            ad = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(
                columns=["ticker", "date", "open", "close", "qfq_factor"],
                filter=ds.field("ticker").isin([f"{c}.{'SH' if c.startswith('6') else 'SZ'}" for c in chk_codes])
            ).to_table().to_pandas()
            ad["code6"] = ad["ticker"].str.slice(0, 6)
            ad["dt"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
            ad_map = {(r.dt, r.code6): (float(r.open) / float(r.qfq_factor), float(r.close) / float(r.qfq_factor)) for r in ad.itertuples()}
            cal = ctx["dates"]
            max_err = 0.0
            for r in chk:
                c6 = r["picked_codes"]
                ti = r["ti_sig"]
                op1, _ = ad_map[(cal[ti + 1], c6)]
                _, cl5 = ad_map[(cal[ti + 5], c6)]
                raw_d5 = (cl5 / op1 - 1.0) * 100.0
                max_err = max(max_err, abs(raw_d5 - r["d5_r0"]))
            print(f"[SpotCheck] 10 trades vs qfq-adjusted a_daily max_err={max_err:.4f}pp")
    pd.DataFrame(p_rows).to_csv(CUR / "w2_perturbation_and_2025_2026.csv", index=False)
    p_df = pd.DataFrame(p_rows)
    s = p_df[(p_df["bps"]==120) & (p_df["horizon"].isin(["max15","d5","d10"]))]
    piv = s.pivot(index=["strategy","horizon"], columns="year", values="ex_trk")[["2Y","2025","2026"]].reset_index()
    print(piv.to_string(index=False))


if __name__ == "__main__":
    main()
