#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_kline_audit.py — Independent raw K-line verification of Top 3 & Worst 3 prior-surge trades."""
from __future__ import annotations

import os, sys
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
SFC_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")

GROUPS = [
    ("20cm_Main_50+", lambda d: d["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & (d["prior_max_runup_20d"] >= 0.50)),
    ("Duli20cm_30+", lambda d: (d["strategy_id"] == "s_duli_20cm") & (d["prior_max_runup_20d"] >= 0.30)),
    ("3to4_Streak1Trap", lambda d: (d["strategy_id"] == "s_3to4") & (d["prior_max_streak_20d"] == 1)),
    ("3to4_Surge30+_or_2B+", lambda d: (d["strategy_id"] == "s_3to4") & ((d["prior_max_runup_20d"] >= 0.30) | (d["prior_max_streak_20d"] >= 2))),
    ("2to3_Surge30+", lambda d: (d["strategy_id"] == "s_2to3") & (d["prior_max_runup_20d"] >= 0.30)),
    ("1to2_Streak2+_or_30+", lambda d: (d["strategy_id"] == "s_1to2") & ((d["prior_max_streak_20d"] >= 2) | (d["prior_max_runup_20d"] >= 0.30))),
    ("Abn12_ge13T_Streak2+", lambda d: (d["strategy_id"] == "s_abn12_ge13T") & (d["prior_max_streak_20d"] >= 2)),
    ("Fangong_Legs_50+", lambda d: (d["strategy_id"] == "s_fangong_legs") & (d["prior_max_runup_20d"] >= 0.50)),
]


def main() -> None:
    df = pd.read_parquet(CUR / "unified_trades_with_prior_surge.parquet")
    picks = []
    for gname, fn in GROUPS:
        sub = df[fn(df)].copy()
        if sub.empty:
            continue
        top3 = sub.nlargest(min(3, len(sub)), "net_ret_120").assign(audit_side="TOP3")
        bot3 = sub.nsmallest(min(3, len(sub)), "net_ret_120").assign(audit_side="WORST3")
        picks.append(pd.concat([top3, bot3]).assign(audit_group=gname))
    samp = pd.concat(picks, ignore_index=True)
    codes = sorted(samp["code6"].astype(str).str.zfill(6).unique().tolist())

    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "adj_close", "qfq_factor", "ret", "is_zt", "is_yizi", "streak"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    bar_map = {(r.code6, r.date): r for r in sfc.itertuples(index=False)}

    rows = []
    for r in samp.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        b_sig = bar_map.get((c6, str(r.sig_date)[:10]))
        b_buy = bar_map.get((c6, str(r.buy_date)[:10]))
        b_tr = bar_map.get((c6, str(r.prior_trough_date_20d)[:10]))
        b_pk = bar_map.get((c6, str(r.prior_peak_date_20d)[:10]))
        b_ws = bar_map.get((c6, str(r.ws_date)[:10]))
        raw_runup = (float(b_pk.adj_close) / float(b_tr.adj_close) - 1.0) if (b_pk and b_tr and b_tr.adj_close > 0) else np.nan
        diff = abs(raw_runup - float(r.prior_max_runup_20d)) if np.isfinite(raw_runup) else np.nan
        qf_chg = bool(b_pk and b_tr and abs(float(b_pk.qfq_factor) - float(b_tr.qfq_factor)) > 1e-6)
        buy_yizi = bool(b_buy.is_yizi) if b_buy else False
        rows.append({
            "audit_group": r.audit_group, "side": r.audit_side, "strategy_id": r.strategy_id,
            "code6": c6, "name": r.name, "sig_date": r.sig_date, "buy_date": r.buy_date, "exit_date": r.exit_date,
            "net_ret_120%": round(float(r.net_ret_120) * 100.0, 2),
            "ws_date": r.ws_date, "sig_streak": int(r.sig_streak_actual),
            "trough_dt": r.prior_trough_date_20d, "peak_dt": r.prior_peak_date_20d,
            "feat_runup20%": round(float(r.prior_max_runup_20d) * 100.0, 2),
            "raw_kline_runup20%": round(raw_runup * 100.0, 2) if np.isfinite(raw_runup) else np.nan,
            "abs_diff": round(diff, 7) if np.isfinite(diff) else np.nan,
            "qfq_changed": qf_chg,
            "prior_stk20": int(r.prior_max_streak_20d), "prior_dd20%": round(float(r.prior_peak_dd_20d) * 100.0, 2),
            "buy_yizi": buy_yizi, "sig_ret%": round(float(b_sig.ret) * 100.0, 2) if b_sig else np.nan,
            "buy_ret%": round(float(b_buy.ret) * 100.0, 2) if b_buy else np.nan,
        })
    out = pd.DataFrame(rows)
    out.to_csv(CUR / "kline_spotcheck_audit.csv", index=False)
    print(f"Audited rows={len(out)} | max_abs_diff={out['abs_diff'].max():.7f} | buy_yizi_cnt={int(out['buy_yizi'].sum())} | qfq_changed_cnt={int(out['qfq_changed'].sum())}")
    print(out[["audit_group", "side", "strategy_id", "code6", "name", "buy_date", "net_ret_120%", "trough_dt", "peak_dt", "feat_runup20%", "raw_kline_runup20%", "prior_stk20", "prior_dd20%", "qfq_changed", "buy_yizi"]].to_string(index=False))


if __name__ == "__main__":
    main()
