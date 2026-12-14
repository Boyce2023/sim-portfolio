#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_duli4b_audit.py — Empirical audit of s_duli_4b >=2.0T overheat cap & <1.3T floor."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402

sys.path.insert(0, str(rpc.TRANS))
import _common_26h2 as c26  # noqa: E402


def main() -> None:
    t0 = time.time()
    st, cache = rpe.load_fast_state()
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]

    # Compute exact BND2_TIERED_HYBRID busy dates (eod + T+1 morning)
    v2_b2, v3_b2 = cache["pools"]["BND2_TIERED_HYBRID"]["v2"], cache["pools"]["BND2_TIERED_HYBRID"]["v3"]
    r3_b2 = rpc.fe.run_daybyday_forward_mirror(
        base["assets"], v3_b2, st["rk3"], base["cal_l"], prev_all, rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
    )
    cal_l = list(base["cal_l"])
    busy_eod, busy_0925 = set(), set()
    for r in r3_b2["tdf"].itertuples(index=False):
        bd, ed, eh = str(r.buy_date)[:10], str(r.exit_date)[:10], int(r.exit_hhmm)
        for d in cal_l:
            if bd <= d < ed or (d == ed and eh >= 1500):
                busy_eod.add(d)
            if bd <= d < ed or (d == ed and eh > 925):
                busy_0925.add(d)

    t4 = pd.read_parquet(rpc.TRANS / "duli4b_trades.parquet")
    codes = sorted(t4["code6"].astype(str).str.zfill(6).unique())
    sfc = pq.read_table(c26.SFC_PQ, columns=["date", "code6", "listed_days", "adj_close", "reg_letter_10d", "zdjk_active"], filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"], sfc["code6"] = sfc["date"].astype(str).str[:10], sfc["code6"].astype(str).str.zfill(6)
    ctx_m = c26.load_market_context()
    sp_map, _ = c26.compute_abn_series_for_codes(sfc, ctx_m["cal"], ctx_m["idx_maps"])
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}

    a14_ok = []
    for r in t4.itertuples(index=False):
        sd, bd, c6 = str(r.sig_date)[:10], str(r.buy_date)[:10], str(r.code6).zfill(6)
        sp10, sp30 = sp_map.get((sd, c6), (100.0, 200.0))
        sr = sfc_lu.get((sd, c6))
        ok = (sp10 > 0.0) and (sp30 > 18.0) and (not (sr and (bool(sr.zdjk_active) or int(sr.reg_letter_10d or 0) > 0)))
        a14_ok.append(ok)
    t4["a14_ok"] = a14_ok
    t4["amt_T"] = [mkt_amt_t.get(prev_all.get(str(d)[:10], ""), float(t4.loc[i, "t1_mkt_t"])) for i, d in enumerate(t4["buy_date"])]
    t4["t1_next"] = t4["buy_date"].map(ctx_m["next_map"])
    t4["bnd2_idle_eod"] = ~t4["buy_date"].isin(busy_eod)
    t4["bnd2_no_blk_t1"] = t4["bnd2_idle_eod"] & (~t4["t1_next"].isin(busy_0925))

    periods = [
        ("Y21_24", "2021-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("IS_21_25", "2021-01-01", "2025-12-31"),
        ("2026_OOS", "2026-01-01", "2026-12-10"),
        ("2026H1", "2026-01-01", "2026-06-30"),
        ("2026H2", "2026-07-01", "2026-12-10"),
        ("26H2_1015", "2026-10-15", "2026-12-10"),
        ("M3_25_26", "2025-01-01", "2026-12-10"),
        ("ALL_21_26", "2021-01-01", "2026-12-10"),
    ]
    gates = [
        ("RAW_ALL", lambda d: pd.Series(True, index=d.index)),
        ("A14_ALL", lambda d: d["a14_ok"]),
        ("A14_ge1.3T", lambda d: d["a14_ok"] & (d["amt_T"] >= 1.3)),
        ("A14_lt2.0T", lambda d: d["a14_ok"] & (d["amt_T"] < 2.0)),
        ("A14_1.3_2.0T", lambda d: d["a14_ok"] & (d["amt_T"] >= 1.3) & (d["amt_T"] < 2.0)),
        ("A14_1.3_1.9T", lambda d: d["a14_ok"] & (d["amt_T"] >= 1.3) & (d["amt_T"] < 1.9)),
        ("A14_1.3_2.1T", lambda d: d["a14_ok"] & (d["amt_T"] >= 1.3) & (d["amt_T"] < 2.1)),
        ("A14_1.3_1.7T", lambda d: d["a14_ok"] & (d["amt_T"] >= 1.3) & (d["amt_T"] < 1.7)),
        ("A14_ge2.0T", lambda d: d["a14_ok"] & (d["amt_T"] >= 2.0)),
        ("A14_BND2_NoBlkT1_ALL", lambda d: d["a14_ok"] & d["bnd2_no_blk_t1"]),
        ("A14_BND2_NoBlkT1_1.3_2.0", lambda d: d["a14_ok"] & d["bnd2_no_blk_t1"] & (d["amt_T"] >= 1.3) & (d["amt_T"] < 2.0)),
    ]
    rows = []
    cal_all = ctx_m["cal"]
    for gnm, gfn in gates:
        df_g = t4[gfn(t4)].copy()
        for pnm, lo, hi in periods:
            cal_p = [d for d in cal_all if lo <= d <= hi]
            sub = df_g[(df_g["buy_date"] >= lo) & (df_g["buy_date"] <= hi)].copy()
            st_b = c26.summarize_bucket(sub, cal_p, ctx_m["c3_ret"])
            rows.append({"gate": gnm, "period": pnm, **st_b})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(rpc.OUT_DIR / "step4_duli4b_audit.csv", index=False)
    t4[t4["buy_date"] >= "2025-01-01"][["buy_date", "exit_date", "code6", "name", "amt_T", "a14_ok", "bnd2_idle_eod", "bnd2_no_blk_t1", "net_ret_080"]].to_csv(
        rpc.OUT_DIR / "step4_duli4b_25_26_trades.csv", index=False
    )
    print(f"[STEP4 DONE in {time.time()-t0:.1f}s]")
    show = out_df[out_df["period"].isin(["IS_21_25", "2026_OOS", "2026H2", "26H2_1015", "M3_25_26", "ALL_21_26"])]
    print(show[["gate", "period", "n", "wr%", "dew_avg80%", "med80%", "plr", "s1_nav80x", "s1_st1_nav80x", "s1_mdd80%", "ex300_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
