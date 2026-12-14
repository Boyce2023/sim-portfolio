#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_explore_duli4b.py — Full 2021-2026 duli4b hygiene breakdown, macro liquidity switches & 5m T+1 exit tree."""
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
    d4b = le.norm_ledger(pd.read_parquet(lc.TRANS_DIR / "duli4b_trades.parquet"))
    d4b["zdjk_ext"] = [lc.is_zdjk_pit(r.sig_date, r.buy_date, r.code6) for r in d4b.itertuples(index=False)]

    codes = sorted(d4b["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "mkt", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
                 "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt", "is_yizi",
                 "reg_letter_10d", "tox_90d", "zdjk_active", "halt_10d", "streak"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    sp_map, _ = lc.c26.compute_abn_series_for_codes(sfc, cal, ctx["idx_maps"])

    # Market zdjk/max_streak from full SFC
    mkt_sfc = pq.read_table(lc.SFC_PQ, columns=["date", "streak", "zdjk_active"], filters=[("date", ">=", "2021-01-01")]).to_pandas()
    mkt_sfc["date"] = mkt_sfc["date"].astype(str).str[:10]
    m_agg = mkt_sfc.groupby("date").agg(max_stk=("streak", "max"), zdjk_cnt=("zdjk_active", "sum")).sort_index().shift(1).add_prefix("t1_").reset_index()

    sig_f = sfc[["date", "code6", "reg_letter_10d", "tox_90d", "ret", "open_ret", "amt_yi"]].rename(columns={"date": "buy_date"})
    d4b = d4b.merge(sig_f, on=["buy_date", "code6"], how="left")
    d4b["sp10"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[0] for r in d4b.itertuples(index=False)]
    d4b["sp30"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[1] for r in d4b.itertuples(index=False)]
    d4b["a14_ok"] = (~d4b["zdjk_ext"]) & (d4b["reg_letter_10d"].fillna(0) == 0) & (~d4b["tox_90d"].fillna(False)) & (d4b["sp10"] > 0.0) & (d4b["sp30"] > 18.0)
    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    d4b = d4b.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
    d4b = d4b.merge(m_agg, left_on="buy_date", right_on="date", how="left", suffixes=("", "_ma"))
    d4b["t1_amt"] = d4b["buy_date"].map(ctx["t1_mkt_map"]).fillna(d4b["t1_mkt_t"])

    print(f"Total={len(d4b)} | zdjk_ext={int(d4b['zdjk_ext'].sum())} | reg_letter={int((d4b['reg_letter_10d'].fillna(0)>0).sum())} | tox={int(d4b['tox_90d'].fillna(False).sum())} | sp10<=0={int((d4b['sp10']<=0).sum())} | sp30<=18={int((d4b['sp30']<=18).sum())} | a14_ok={int(d4b['a14_ok'].sum())}")
    # Also check legacy-clean (no zdjk, no reg_letter, no tox; ignore sp10/sp30) vs a14_ok
    d4b["leg_clean"] = (~d4b["zdjk_ext"]) & (d4b["reg_letter_10d"].fillna(0) == 0) & (~d4b["tox_90d"].fillna(False))
    print(f"leg_clean={int(d4b['leg_clean'].sum())} (2025+: {(d4b['leg_clean'] & (d4b['buy_date']>='2025-01-01')).sum()}, 26H2: {(d4b['leg_clean'] & (d4b['buy_date']>='2026-07-01')).sum()})")
    print(f"a14_ok   ={int(d4b['a14_ok'].sum())} (2025+: {(d4b['a14_ok'] & (d4b['buy_date']>='2025-01-01')).sum()}, 26H2: {(d4b['a14_ok'] & (d4b['buy_date']>='2026-07-01')).sum()})")

    # Inspect 2025-2026 rows dropped by sp10/sp30
    drp = d4b[d4b["leg_clean"] & (~d4b["a14_ok"]) & (d4b["buy_date"] >= "2025-01-01")]
    if not drp.empty:
        print("\n2025-2026 rows dropped by sp10<=0 or sp30<=18:")
        print(drp[["buy_date", "code6", "name", "sp10", "sp30", "t1_amt", "net_ret_080"]].to_string(index=False))

    # Breakdown by year & macro regimes on BOTH leg_clean and a14_ok
    for tag, sub in [("leg_clean", d4b[d4b["leg_clean"]]), ("a14_ok", d4b[d4b["a14_ok"]])]:
        print(f"\n=== {tag} BY YEAR & LIQUIDITY BUCKET ===")
        for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
            s = sub[sub["buy_date"].str.startswith(yr)]
            print(f"  {yr}: n={len(s):2d} wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:5.1f}% avg={s['net_ret_080'].mean()*100 if len(s) else 0:+6.2f}%")
        for bnm, cond in [
            ("<1.3T", sub["t1_amt"] < 1.3),
            ("[1.3, 1.7)", (sub["t1_amt"] >= 1.3) & (sub["t1_amt"] < 1.7)),
            ("[1.7, 1.85]", (sub["t1_amt"] >= 1.7) & (sub["t1_amt"] <= 1.85)),
            ("(1.85, 2.0)", (sub["t1_amt"] > 1.85) & (sub["t1_amt"] < 2.0)),
            (">=2.0T", sub["t1_amt"] >= 2.0),
            ("1.3-1.85 & rat<=1.15 (ALL)", sub["t1_amt"].between(1.3, 1.85) & (sub["t1_mkt_amt_ratio_20d"].fillna(1) <= 1.15)),
            ("1.3-1.85 & rat<=1.15 (21-24)", (sub["buy_date"] < "2025-01-01") & sub["t1_amt"].between(1.3, 1.85) & (sub["t1_mkt_amt_ratio_20d"].fillna(1) <= 1.15)),
            ("1.3-1.85 & rat<=1.15 (25-26)", (sub["buy_date"] >= "2025-01-01") & sub["t1_amt"].between(1.3, 1.85) & (sub["t1_mkt_amt_ratio_20d"].fillna(1) <= 1.15)),
            ("t1_zdjk_cnt >= 1 (25-26)", (sub["buy_date"] >= "2025-01-01") & (sub["t1_zdjk_cnt"].fillna(0) >= 1)),
            ("t1_max_stk <= 5 (25-26)", (sub["buy_date"] >= "2025-01-01") & (sub["t1_max_stk"].fillna(99) <= 5)),
        ]:
            s = sub[cond]
            print(f"  {bnm:30s}: n={len(s):2d} wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:5.1f}% avg={s['net_ret_080'].mean()*100 if len(s) else 0:+6.2f}%")
    print(f"[02_explore_duli4b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
