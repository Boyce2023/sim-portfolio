#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_test_c1_5m_on_filtered.py — Compare C1 exit trees (ZT93 vs T1C vs 5m exits) on filtered pools & full 2021-2026."""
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
    c1["d1_date"] = c1["buy_date"].map(nxt)
    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    c1 = c1.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt"]], left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    codes = sorted(c1["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "open", "high", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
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

    def sim_c1_exit(r, mode: str) -> float:
        s = stk[r.code6]
        b0 = s["d2i"].get(r.buy_date)
        if b0 is None or b0 + 1 >= len(s["dates"]): return np.nan
        n = len(s["dates"])
        q0 = s["qfs"][b0] if s["qfs"][b0] > 0 else 1.0
        buy_adj = s["open"][b0] / q0
        k1 = b0 + 1
        qk1 = s["qfs"][k1] if s["qfs"][k1] > 0 else 1.0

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
        if mode == "D0_ZT_KEEP_T1C":
            if s["is_zt"][b0]:
                k = b0 + 1
                while k < n - 1 and (k - b0) < 7 and s["is_zt"][k]: k += 1
                return close_or_defer(k)
            return close_or_defer(k1)
        if mode == "T1_CLOSE":
            return close_or_defer(k1)
        if mode == "T1_TRAIL_10_6":
            pk = max(0.0, (s["high"][b0] / q0) / buy_adj - 1.0, (s["high"][k1] / qk1) / buy_adj - 1.0)
            rk1 = s["adj_c"][k1] / buy_adj - 1.0
            if s["is_zt"][k1]:
                k = k1 + 1
                while k < n - 1 and (k - b0) < 7 and s["is_zt"][k]: k += 1
                return close_or_defer(k)
            return close_or_defer(k1)
        arr1 = bars.get((s["dates"][k1], r.code6))
        if arr1 is None or (s["is_dt"][k1] and s["is_yz"][k1]):
            return defer_open(k1) if (s["is_dt"][k1] and s["is_yz"][k1]) else close_or_defer(k1)
        hh1, cl1, hi1 = arr1[:, 0], arr1[:, 4], arr1[:, 2]
        pc1 = float(s["pre_close"][k1])
        dp1, zp1 = lc.dt_px(pc1, "20cm"), lc.zt_px(pc1, "20cm")
        if mode == "5M_T1_SPIKE_TP8":
            for j in range(len(hh1)):
                if (float(hi1[j]) / qk1) / buy_adj - 1.0 >= 0.08:
                    px = max(float(arr1[j, 1]), min(zp1, buy_adj * 1.08 * qk1))
                    return (px / qk1) / buy_adj * 0.992 - 1.0
            return close_or_defer(k1)
        if mode == "5M_T1_SPIKE_TP10":
            for j in range(len(hh1)):
                if (float(hi1[j]) / qk1) / buy_adj - 1.0 >= 0.10:
                    px = max(float(arr1[j, 1]), min(zp1, buy_adj * 1.10 * qk1))
                    return (px / qk1) / buy_adj * 0.992 - 1.0
            return close_or_defer(k1)
        if mode == "5M_T1_1345_WEAKCUT":
            idx = min(np.searchsorted(hh1, 1345), len(hh1) - 1)
            px = float(cl1[idx])
            if px > dp1 + 0.005 and ((px / qk1) / buy_adj - 1.0 < -0.03):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            return float(r.g_zt93) - 0.0080
        return np.nan

    c1["has_5m"] = [(str(r.d1_date), r.code6) in bars for r in c1.itertuples(index=False)]
    for ptag, sub in [
        ("DT10_GE13T_has5m", c1[(c1["buy_date"] >= "2025-01-01") & (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 10) & c1["has_5m"]]),
        ("DT8_GE13T_has5m", c1[(c1["buy_date"] >= "2025-01-01") & (c1["t1_mkt_t"] >= 1.3) & (c1["t1_dt_cnt"] >= 8) & c1["has_5m"]]),
        ("CY1_GE13T_has5m", c1[(c1["buy_date"] >= "2025-01-01") & (c1["t1_mkt_t"] >= 1.3) & (c1["t1_consec_yin"] <= 1) & c1["has_5m"]]),
        ("DT10_ALL5Y_has5m", c1[(c1["t1_dt_cnt"] >= 10) & c1["has_5m"]]),
    ]:
        print(f"\n=== {ptag} (n={len(sub)}) ===")
        for md in ("BASE_ZT93", "T1_CLOSE", "D0_ZT_KEEP_T1C", "5M_T1_SPIKE_TP8", "5M_T1_SPIKE_TP10", "5M_T1_1345_WEAKCUT"):
            r = np.array([sim_c1_exit(row, md) for row in sub.itertuples(index=False)], dtype=float)
            print(f"  {md:20s}: wr={(r>0).mean()*100 if len(r) else 0:5.1f}% avg={r.mean()*100 if len(r) else 0:+6.2f}% med={np.median(r)*100 if len(r) else 0:+6.2f}%")
    print(f"[05_test_c1_5m_on_filtered DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
