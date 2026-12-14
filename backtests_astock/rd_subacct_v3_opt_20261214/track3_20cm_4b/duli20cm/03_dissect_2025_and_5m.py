#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_dissect_2025_and_5m.py — Dissect 2025 loss vs 2026 win on cached duli20cm pool & test 5m 13:45 vs 14:55."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
exp2 = importlib.import_module("02_explore_norm_and_exits")

OUT_DIR = TRACK3 / "duli20cm"
CACHE_DIR = OUT_DIR / "_cache"


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret, nxt = ctx["cal"], ctx["c3_ret"], ctx["next_map"]
    df_c = pd.read_parquet(CACHE_DIR / "duli20_norm020_cands.parquet")

    codes = sorted(df_c["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret_5d", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    stk_px = {}
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        ac = g["adj_close"].to_numpy(float)
        stk_px[c6] = {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_c": ac,
            "ma5": pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    # Evaluate base exit (D1W4_D4C) & Cap2_TR8_D3C on df_c
    tr_d4 = exp2.sim_exits(df_c, stk_px, cal, d1w_thr=-0.04, cap_off=3, trail_trig=99.0, cooldown_days=4)
    tr_d4 = tr_d4.merge(sfc[["date", "code6", "ret_5d"]].rename(columns={"date": "sig_date"}), on=["sig_date", "code6"], how="left")

    print("=== 1. FULL FEATURE SCAN ON norm>=0.25 (NO L6b, D1W4_D4C) ACROSS IS(21-23) / 24 / 25 / 26H1 / 26H2 ===")
    sub25 = tr_d4[tr_d4["inst_1d_mkt1t_norm"] >= 0.25].copy()
    feat_tests = [
        ("ALL_n025", lambda d: pd.Series(True, index=d.index)),
        ("norm >= 0.50", lambda d: d["inst_1d_mkt1t_norm"] >= 0.50),
        ("n_inst_neg == 0", lambda d: d["n_inst_neg"] == 0),
        ("n_inst_neg >= 1", lambda d: d["n_inst_neg"] >= 1),
        ("dist_ma20 <= 0.30", lambda d: d["dist_ma20"].fillna(0) <= 0.30),
        ("dist_ma20 <= 0.40", lambda d: d["dist_ma20"].fillna(0) <= 0.40),
        ("ret_5d <= 0.35", lambda d: d["ret_5d"].fillna(0) <= 0.35),
        ("ret_20d <= 0.40", lambda d: d["ret_20d"].fillna(0) <= 0.40),
        ("entry_gap >= -2%", lambda d: d["entry_gap_pct"] >= -2.0),
        ("entry_gap in [-2,8]", lambda d: d["entry_gap_pct"].between(-2.0, 8.0)),
        ("entry_gap <= 8%", lambda d: d["entry_gap_pct"] <= 8.0),
        ("sc_6pt >= 4", lambda d: d["sc_6pt"] >= 4),
        ("sc_6pt >= 5", lambda d: d["sc_6pt"] >= 5),
        ("amt_yi >= 10", lambda d: d["amt_yi"] >= 10.0),
        ("amt_yi >= 12", lambda d: d["amt_yi"] >= 12.0),
        ("t1_mkt_t >= 1.7", lambda d: d["t1_mkt_t"] >= 1.7),
        ("t1_zt20_cnt >= 8", lambda d: d["t1_zt20_cnt"].fillna(0) >= 8),
        ("t1_zt20_cnt >= 10", lambda d: d["t1_zt20_cnt"].fillna(0) >= 10),
        ("t1_zt20_cnt >= 12", lambda d: d["t1_zt20_cnt"].fillna(0) >= 12),
        ("t1_avg20_ret >= 0.0", lambda d: d["t1_avg20_ret"].fillna(0) >= 0.0),
        ("t1_avg20_ret >= 0.005", lambda d: d["t1_avg20_ret"].fillna(0) >= 0.005),
        ("t1_adv_pct >= 50", lambda d: d["t1_adv_pct"].fillna(0) >= 50.0),
        ("t1_mkt_amt_rat >= 0.95", lambda d: d["t1_mkt_amt_ratio_20d"].fillna(1) >= 0.95),
        ("dual_t4 >= 50", lambda d: d["dual_t4"] >= 50.0),
        ("sub_ext_zt <= 0.06", lambda d: d["sub_ext_zt_amt_share"] <= 0.06),
        ("lhb_lasa < 15", lambda d: d["lhb_lasa_buy_pct"].fillna(0) < 15.0),
    ]
    for nm, fn in feat_tests:
        s = sub25[fn(sub25)]
        ps = []
        for pnm, lo, hi in [("IS", "2021-01-01", "2023-12-31"), ("24", "2024-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("H1", "2026-01-01", "2026-06-30"), ("H2", "2026-07-01", "2026-12-14")]:
            sp = s[(s["buy_date"] >= lo) & (s["buy_date"] <= hi)]
            ps.append(f"{pnm}:{len(sp):2d}/{(sp['net_ret_080']>0).mean()*100 if len(sp) else 0:2.0f}%/{sp['net_ret_080'].mean()*100 if len(sp) else 0:+5.2f}%")
        print(f"  {nm:23s} | " + " | ".join(ps))

    # 2. Same-sample 5m test on D2 (next day after buy_date) for 13:45 profit lock vs 14:55 EOD
    op_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["close"].astype(float)))
    bars = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)

    sub_5m = tr_d4.copy()
    sub_5m["d1_date"] = sub_5m["buy_date"].map(nxt)
    sub_5m["has_5m_d1"] = [(str(r.d1_date), r.code6) in bars for r in sub_5m.itertuples(index=False)]
    print("\n=== 2. DULI20CM 5m BACKFILL BIAS & 13:45 vs 14:55 (on D2=T+1) ===")
    for val in (True, False):
        s = sub_5m[sub_5m["has_5m_d1"] == val]
        print(f"  has_5m_d1={str(val):5s}: n={len(s):3d} wr={(s['net_ret_080']>0).mean()*100:5.1f}% avg80={s['net_ret_080'].mean()*100:+6.2f}%")

    s5 = sub_5m[sub_5m["has_5m_d1"]].copy()
    def sim_d2_5m(r, mode: str) -> float:
        s = stk_px[r.code6]
        ei = s["d2i"][r.buy_date]
        n = len(s["dates"])
        q0 = s["qfs"][ei] if s["qfs"][ei] > 0 else 1.0
        e_adj = s["open"][ei] / q0
        if s["adj_c"][ei] / e_adj - 1.0 <= -0.04:
            for kd in range(ei + 1, n):
                if not (s["is_dt"][kd] and s["is_yz"][kd]):
                    qk = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return (s["open"][kd] / qk) / e_adj * 0.992 - 1.0
        k1 = ei + 1
        if k1 >= n: return np.nan
        arr = bars[(s["dates"][k1], r.code6)]
        hh, hi_b, cl_b = arr[:, 0], arr[:, 2], arr[:, 4]
        qk1 = s["qfs"][k1] if s["qfs"][k1] > 0 else 1.0
        zp1, dp1 = lc.zt_px(float(s["pre_close"][k1]), "20cm"), lc.dt_px(float(s["pre_close"][k1]), "20cm")
        if mode == "BASE_D4C":
            return float(r.net_ret_080)
        if mode == "EOD_1455_TR8_6_D3C":
            pk = max(0.0, (s["high"][ei] / q0) / e_adj - 1.0, (s["high"][k1] / qk1) / e_adj - 1.0)
            rk1 = s["adj_c"][k1] / e_adj - 1.0
            if pk >= 0.08 and rk1 <= pk - 0.06 and not s["is_zt"][k1] and not s["is_dt"][k1]:
                return (rk1 + 1.0) * 0.992 - 1.0
            k = min(n - 1, ei + 2)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]: k += 1
            return s["adj_c"][k] / e_adj * 0.992 - 1.0
        if mode == "5M_1345_TR8_6_D3C":
            # Causal 5m up to 13:45 on D2 (k1): check intraday peak up to 13:45 & price at 13:45
            idx = min(np.searchsorted(hh, 1345), len(hh) - 1)
            pk_1345 = max(0.0, (s["high"][ei] / q0) / e_adj - 1.0, float(np.max(hi_b[:idx + 1]) / qk1) / e_adj - 1.0)
            px_1345 = float(cl_b[idx])
            r_1345 = (px_1345 / qk1) / e_adj - 1.0
            if pk_1345 >= 0.08 and r_1345 <= pk_1345 - 0.06 and px_1345 < zp1 - 0.005 and px_1345 > dp1 + 0.005:
                return (r_1345 + 1.0) * 0.992 - 1.0
            k = min(n - 1, ei + 2)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]: k += 1
            return s["adj_c"][k] / e_adj * 0.992 - 1.0
        if mode == "5M_1345_UNCOND_LOCK5":
            idx = min(np.searchsorted(hh, 1345), len(hh) - 1)
            px_1345 = float(cl_b[idx])
            r_1345 = (px_1345 / qk1) / e_adj - 1.0
            if r_1345 >= 0.05 and px_1345 < zp1 - 0.005:
                return (r_1345 + 1.0) * 0.992 - 1.0
            k = min(n - 1, ei + 2)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]: k += 1
            return s["adj_c"][k] / e_adj * 0.992 - 1.0
        return np.nan

    for md in ("BASE_D4C", "EOD_1455_TR8_6_D3C", "5M_1345_TR8_6_D3C", "5M_1345_UNCOND_LOCK5"):
        r = np.array([sim_d2_5m(row, md) for row in s5.itertuples(index=False)], dtype=float)
        r = r[np.isfinite(r)]
        print(f"  {md:22s}: n={len(r):3d} wr={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% med={np.median(r)*100:+6.2f}%")
    print(f"[03_dissect_2025_and_5m DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
