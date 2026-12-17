#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_verify_parity.py — Verify exact parity of rebuilt 5Y 20cm pools vs S6.1 pools."""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

from _w8_common import CACHE_DIR, POOLS_PKL, apply_l4_s5_e02


def main() -> None:
    pools = pickle.load(open(POOLS_PKL, "rb"))
    v2 = pools["v2_plus_a"]
    v3 = pools["v3_plus_a"]

    for sid, nm in [("s_20cm_l4_v11", "l4_5y_pool.parquet"), ("s_20cm_l2_inst", "l2_5y_pool.parquet"), ("s_20cm_l1_lowopen", "l1_5y_pool.parquet")]:
        df = pd.read_parquet(CACHE_DIR / nm)
        if sid == "s_20cm_l4_v11":
            act = apply_l4_s5_e02(df, apply_e02=True)
        else:
            act = df[df["gates_active"] & (df["score"] >= 70.0)].copy()
        act = act.sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
        if sid == "s_20cm_l2_inst":
            act["_s"] = act["score"] + act["l2_tiebreak_bonus"]
            act = act.sort_values(["buy_date", "_s", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort").drop(columns=["_s"])
        for ep, ref_df, lo, hi in [("M2_21_24", v2, "2021-01-04", "2024-12-31"), ("M3_25_26", v3, "2025-02-13", "2026-12-03")]:
            ref = ref_df[ref_df["sid"] == sid].copy()
            sub = act[(act["buy_date"] >= lo) & (act["buy_date"] <= hi)].drop_duplicates(["buy_date"], keep="first")
            rk = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): (float(r.score), float(r.net_ret)) for r in ref.itertuples(index=False)}
            sk = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): (float(r.score), float(r.net_ret)) for r in sub.itertuples(index=False)}
            miss = sorted(set(rk) - set(sk))
            extra = sorted(set(sk) - set(rk))
            common = sorted(set(rk) & set(sk))
            sc_d = max((abs(rk[k][0] - sk[k][0]) for k in common), default=0.0)
            rt_d = max((abs(rk[k][1] - sk[k][1]) for k in common), default=0.0)
            print(f"[{sid:18s} | {ep}] ref={len(rk)} rebuilt={len(sk)} match={len(common)} miss={len(miss)} extra={len(extra)} max_sc_d={sc_d:.4f} max_ret_d={rt_d:.4f}")
            if miss[:5]:
                print("   miss sample:", miss[:5])
            if extra[:5]:
                print("   extra sample:", extra[:5])


if __name__ == "__main__":
    main()
