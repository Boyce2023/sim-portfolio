#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_diag_c1_5m_exits.py — Same-sample 5m exit tree comparison for C1 20cm DeepDip (anti-backfill-bias)."""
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

OUT_DIR = TRACK3 / "c1_deepdip"


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, nxt = ctx["cal"], ctx["next_map"]
    u = pd.read_parquet(lc.RD1_W2 / "_cache/univ_full_pit.parquet")
    u["buy_date"] = u["date"].astype(str).str[:10]
    u["sig_date"] = u["t1_date"].astype(str).str[:10]
    u["code6"] = u["code6"].astype(str).str.zfill(6)

    c1 = u[
        u["is_species1"] & (~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"]
        & (u["mkt"] == "20cm") & u["t1_ds_zt"].between(1, 5)
        & (u["t1_ret"] <= -0.07) & u["open_ret"].between(-0.08, -0.02)
    ].copy()
    c1["d1_date"] = c1["buy_date"].map(nxt)
    c1["d2_date"] = c1["d1_date"].map(nxt)

    codes = sorted(c1["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    op_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["close"].astype(float)))
    bars = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)

    stk = {}
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        stk[c6] = {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    # Filter same-sample subset having BOTH D0 and D1 5m bars
    c1["has_5m_01"] = [((r.buy_date, r.code6) in bars and (str(r.d1_date), r.code6) in bars) for r in c1.itertuples(index=False)]
    sub_all = c1[c1["has_5m_01"]].copy()
    sub_25 = sub_all[(sub_all["buy_date"] >= "2025-01-01") & (sub_all["t1_mkt_t"] >= 1.3)].copy()

    def sim_5m_exit(r, mode: str) -> float:
        s = stk.get(r.code6)
        if not s: return np.nan
        b0 = s["d2i"].get(r.buy_date)
        if b0 is None or b0 + 2 >= len(s["dates"]): return np.nan
        n = len(s["dates"])
        q0 = s["qfs"][b0] if s["qfs"][b0] > 0 else 1.0
        buy_adj = s["open"][b0] / q0
        k1, k2 = b0 + 1, b0 + 2
        qk1 = s["qfs"][k1] if s["qfs"][k1] > 0 else 1.0
        qk2 = s["qfs"][k2] if s["qfs"][k2] > 0 else 1.0

        def defer_open(ks: int) -> float:
            for kd in range(ks, n):
                if not (s["is_dt"][kd] and s["is_yz"][kd]):
                    qd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return (s["open"][kd] / qd) / buy_adj * 0.992 - 1.0
            return s["adj_c"][-1] / buy_adj * 0.992 - 1.0

        def close_or_defer(k: int) -> float:
            if s["is_dt"][k]: return defer_open(k + 1)
            return s["adj_c"][k] / buy_adj * 0.992 - 1.0

        if mode == "BASE_ZT93":
            return float(r.g_zt93) - 0.0080
        if mode == "T1_CLOSE":
            return close_or_defer(k1)
        if mode == "T2_CLOSE":
            return close_or_defer(k2)
        if mode == "D0ZT_KEEP_ELSE_T1C":
            k = b0
            if s["is_zt"][k]:
                k += 1
                while k < n - 1 and (k - b0) < 7 and s["is_zt"][k]: k += 1
                return close_or_defer(k)
            return close_or_defer(k1)

        arr1 = bars.get((s["dates"][k1], r.code6))
        if arr1 is None or (s["is_dt"][k1] and s["is_yz"][k1]):
            return defer_open(k1)

        # D0 ZT KeepZT first if requested
        if "D0ZT" in mode and s["is_zt"][b0]:
            k = k1
            while k < n - 1 and (k - b0) < 7 and s["is_zt"][k]: k += 1
            return close_or_defer(k)

        hh1, cl1, hi1 = arr1[:, 0], arr1[:, 4], arr1[:, 2]
        pc1 = float(s["pre_close"][k1])
        dp1 = lc.dt_px(pc1, "20cm")
        zp1 = lc.zt_px(pc1, "20cm")

        if mode in ("5M_T1_1030_WEAKCUT", "D0ZT_5M_1030_WEAKCUT"):
            # If at 10:30 on T+1 still losing vs buy_px (adj), cut at 10:30 bar close; else hold T+1 close (or KeepZT)
            idx = min(np.searchsorted(hh1, 1030), len(hh1) - 1)
            px = float(cl1[idx])
            if px > dp1 + 0.005 and ((px / qk1) / buy_adj - 1.0 < 0.0):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            if s["is_zt"][k1]:
                k = k1
                while k < n - 1 and (k - b0) < 7 and s["is_zt"][k]: k += 1
                return close_or_defer(k)
            return close_or_defer(k1)

        if mode in ("5M_T1_1030_RED", "D0ZT_5M_1030_RED"):
            # Sell at 10:30 if green (>+1%) or weak? Wait: test 10:30 bar unconditional & peak trail!
            idx = min(np.searchsorted(hh1, 1030), len(hh1) - 1)
            px = float(cl1[idx])
            if px > dp1 + 0.005 and (px / pc1 - 1.0 < 0.0):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            return close_or_defer(k1)

        if mode == "5M_T1_TRAIL_5_3":
            # Causal 5m bar-by-bar on T+1: if D0 high or T+1 peak >= +5% (vs buy), and bar close draws down >=3% from peak, sell next bar open (or bar close)
            pk = max(0.0, (s["high"][b0] / q0) / buy_adj - 1.0)
            for j in range(len(hh1)):
                pk = max(pk, (float(hi1[j]) / qk1) / buy_adj - 1.0)
                cur = (float(cl1[j]) / qk1) / buy_adj - 1.0
                if pk >= 0.05 and cur <= pk - 0.03 and float(cl1[j]) < zp1 - 0.005 and float(cl1[j]) > dp1 + 0.005:
                    return (cur + 1.0) * 0.992 - 1.0
            return close_or_defer(k1)

        if mode == "5M_T1_SPIKE_TP6":
            for j in range(len(hh1)):
                cur_hi = (float(hi1[j]) / qk1) / buy_adj - 1.0
                if cur_hi >= 0.06:
                    px = max(float(arr1[j, 1]), min(zp1, buy_adj * 1.06 * qk1))
                    return (px / qk1) / buy_adj * 0.992 - 1.0
            return close_or_defer(k1)

        if mode == "5M_T1_1030_UNCOND":
            idx = min(np.searchsorted(hh1, 1030), len(hh1) - 1)
            px = float(cl1[idx])
            return defer_open(k1 + 1) if px <= dp1 + 0.005 else ((px / qk1) / buy_adj * 0.992 - 1.0)

        if mode == "5M_T1_1345_UNCOND":
            idx = min(np.searchsorted(hh1, 1345), len(hh1) - 1)
            px = float(cl1[idx])
            return defer_open(k1 + 1) if px <= dp1 + 0.005 else ((px / qk1) / buy_adj * 0.992 - 1.0)

        return np.nan

    modes = ["BASE_ZT93", "T1_CLOSE", "T2_CLOSE", "D0ZT_KEEP_ELSE_T1C", "5M_T1_1030_WEAKCUT", "D0ZT_5M_1030_WEAKCUT", "5M_T1_1030_RED", "5M_T1_TRAIL_5_3", "5M_T1_SPIKE_TP6", "5M_T1_1030_UNCOND", "5M_T1_1345_UNCOND"]
    for lbl, df_s in [("ALL_5Y_HAS5M", sub_all), ("25+_GE13T_HAS5M", sub_25)]:
        print(f"\n=== {lbl} (n={len(df_s)}) ===")
        for md in modes:
            r = np.array([sim_5m_exit(row, md) for row in df_s.itertuples(index=False)], dtype=float)
            r = r[np.isfinite(r)]
            print(f"  {md:22s}: n={len(r):3d} wr={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% med={np.median(r)*100:+6.2f}%")
    print(f"[02_diag_c1_5m_exits DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
