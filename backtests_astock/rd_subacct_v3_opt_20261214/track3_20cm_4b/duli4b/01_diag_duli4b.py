#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_diag_duli4b.py — Full 2021-2026 s_duli_4b 5m T+1 exit tree & macro liquidity diagnostics."""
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

OUT_DIR = TRACK3 / "duli4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret, nxt = ctx["cal"], ctx["c3_ret"], ctx["next_map"]
    d4b = le.norm_ledger(pd.read_parquet(lc.TRANS_DIR / "duli4b_trades.parquet"))
    d4b["zdjk_ext"] = [lc.is_zdjk_pit(r.sig_date, r.buy_date, r.code6) for r in d4b.itertuples(index=False)]

    # Load SFC for all duli4b codes + compute A1..A4 & breadth
    codes = sorted(d4b["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "mkt", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
                 "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt", "is_yizi",
                 "reg_letter_10d", "tox_90d", "zdjk_active", "halt_10d"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")

    sp_map, _ = lc.c26.compute_abn_series_for_codes(sfc, cal, ctx["idx_maps"])
    stk_px = {}
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        rc, qf = g["close"].to_numpy(float), g["qfq_factor"].to_numpy(float)
        stk_px[c6] = {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "low": g["low"].to_numpy(float),
            "close": rc, "pre_close": g["pre_close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float),
            "qfs": qf, "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    sig_f = sfc[["date", "code6", "reg_letter_10d", "tox_90d", "ret", "open_ret", "amt_yi"]].rename(columns={"date": "buy_date"})
    d4b = d4b.merge(sig_f, on=["buy_date", "code6"], how="left")
    d4b["sp10"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[0] for r in d4b.itertuples(index=False)]
    d4b["sp30"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[1] for r in d4b.itertuples(index=False)]
    d4b["a14_ok"] = (~d4b["zdjk_ext"]) & (d4b["reg_letter_10d"].fillna(0) == 0) & (~d4b["tox_90d"].fillna(False)) & (d4b["sp10"] > 0.0) & (d4b["sp30"] > 18.0)

    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    d4b = d4b.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
    d4b["t1_amt"] = d4b["buy_date"].map(ctx["t1_mkt_map"]).fillna(d4b["t1_mkt_t"])

    clean = d4b[d4b["a14_ok"]].copy()
    print(f"duli4b total={len(d4b)} | a14_ok={len(clean)} | dropped={len(d4b)-len(clean)}")

    # Load 5m from ONLY all_strategies_5m_complete_pit.parquet AND UNION
    op_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["close"].astype(float)))
    bars_s5 = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=True)
    bars_un = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)

    clean["d1_date"] = clean["buy_date"].map(nxt)
    clean["has_5m_s5_d1"] = [(str(r.d1_date), r.code6) in bars_s5 for r in clean.itertuples(index=False)]
    clean["has_5m_un_d1"] = [(str(r.d1_date), r.code6) in bars_un for r in clean.itertuples(index=False)]

    print("Backfill bias check (clean duli4b 2021-2026):")
    for tag, col in [("all_strat_5m_D1", "has_5m_s5_d1"), ("union_5m_D1", "has_5m_un_d1")]:
        for val in (True, False):
            s = clean[clean[col] == val]
            print(f"  {tag:16s}={str(val):5s}: n={len(s):3d}, wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:5.1f}%, avg80={s['net_ret_080'].mean()*100 if len(s) else 0:+6.2f}%")

    # Test T+1 Exit Tree on FULL (daily 09:25 vs 15:00 vs ZT_RIDE) AND on has_5m_un_d1 (09:25/10:30/13:45/15:00)
    def sim_d4b_exit(r, bars_dict, mode: str) -> float:
        s = stk_px.get(r.code6)
        if not s: return np.nan
        bi = s["d2i"].get(r.buy_date)
        if bi is None or bi + 1 >= len(s["dates"]): return np.nan
        n = len(s["dates"])
        q0 = s["qfs"][bi] if s["qfs"][bi] > 0 else 1.0
        buy_adj = s["close"][bi] / q0
        k1 = bi + 1
        qk1 = s["qfs"][k1] if s["qfs"][k1] > 0 else 1.0
        dt1_yz = s["is_dt"][k1] and s["is_yz"][k1]

        def defer_open(ks: int) -> float:
            for kd in range(ks, n):
                if not (s["is_dt"][kd] and s["is_yz"][kd]):
                    qd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return (s["open"][kd] / qd) / buy_adj * 0.992 - 1.0
            return s["adj_c"][-1] / buy_adj * 0.992 - 1.0

        # If mode locks ZT on T+1 until break:
        if "ZT_LOCK" in mode and s["is_zt"][k1] and (not s["is_dt"][k1]):
            k = k1
            while k < n - 1 and (k - bi) < 8 and s["is_zt"][k] and (not s["is_dt"][k]):
                k += 1
            if s["is_dt"][k]:
                return defer_open(k + 1)
            qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
            return (s["close"][k] / qk) / buy_adj * 0.992 - 1.0

        if mode in ("T1_0925", "ZT_LOCK_0925"):
            return defer_open(k1)
        if mode in ("T1_1500", "ZT_LOCK_1500"):
            if s["is_dt"][k1]:
                return defer_open(k1 + 1)
            return (s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0

        # Intraday 5m exits on T+1 when not ZT (or even if T+1 later ZT: causal check at hhmm!)
        arr = bars_dict.get((s["dates"][k1], r.code6))
        if arr is None or dt1_yz:
            return defer_open(k1) if dt1_yz else ((s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
        # Check if sealed ZT at hhmm? Approximate via bar close >= zt_px - 0.005
        zp1 = lc.zt_px(float(s["pre_close"][k1]), "10cm")
        dp1 = lc.dt_px(float(s["pre_close"][k1]), "10cm")
        hh = arr[:, 0]
        b_cl = arr[:, 4]
        def px_at(target_hhmm: int) -> tuple[float, bool, bool]:
            idx = np.searchsorted(hh, target_hhmm)
            if idx >= len(hh): idx = len(hh) - 1
            px = float(b_cl[idx])
            return px, (px >= zp1 - 0.005), (px <= dp1 + 0.005)

        if mode == "5M_1030_UNCOND":
            px, _, is_d = px_at(1030)
            return defer_open(k1 + 1) if is_d else ((px / qk1) / buy_adj * 0.992 - 1.0)
        if mode == "5M_1345_UNCOND":
            px, _, is_d = px_at(1345)
            return defer_open(k1 + 1) if is_d else ((px / qk1) / buy_adj * 0.992 - 1.0)
        if mode == "5M_1030_NOTZT":
            px, is_z, is_d = px_at(1030)
            if not is_z and not is_d:
                return (px / qk1) / buy_adj * 0.992 - 1.0
            # Hold to ZT break or close
            return sim_d4b_exit(r, bars_dict, "ZT_LOCK_1500")
        if mode == "5M_1030_WEAKCUT":
            px, is_z, is_d = px_at(1030)
            if (not is_d) and (px / float(s["close"][bi]) - 1.0 < 0.0):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            return sim_d4b_exit(r, bars_dict, "ZT_LOCK_1500")
        if mode == "5M_1345_WEAKCUT":
            px, is_z, is_d = px_at(1345)
            if (not is_d) and (px / float(s["close"][bi]) - 1.0 < 0.0):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            return sim_d4b_exit(r, bars_dict, "ZT_LOCK_1500")
        return np.nan

    sub5 = clean[clean["has_5m_un_d1"]].copy()
    print(f"\n=== T+1 EXIT TREE ON SAME-SAMPLE has_5m_un_d1 (n={len(sub5)}) ===")
    for md in ["ZT_LOCK_0925", "ZT_LOCK_1500", "5M_1030_UNCOND", "5M_1345_UNCOND", "5M_1030_NOTZT", "5M_1030_WEAKCUT", "5M_1345_WEAKCUT"]:
        r = np.array([sim_d4b_exit(row, bars_un, md) for row in sub5.itertuples(index=False)], dtype=float)
        r = r[np.isfinite(r)]
        print(f"  {md:16s}: n={len(r):2d} wr={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% med={np.median(r)*100:+6.2f}%")

    print(f"\n=== FULL 2021-2026 (n={len(clean)}) MACRO LIQUIDITY & DAILY EXIT ===")
    for md in ["ZT_LOCK_0925", "ZT_LOCK_1500", "T1_0925", "T1_1500"]:
        clean[f"r_{md}"] = [sim_d4b_exit(row, bars_un, md) for row in clean.itertuples(index=False)]
        r_all = clean[f"r_{md}"].dropna().to_numpy(float)
        r_25 = clean.loc[clean["buy_date"] >= "2025-01-01", f"r_{md}"].dropna().to_numpy(float)
        r_opt = clean.loc[(clean["buy_date"] >= "2025-01-01") & clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15), f"r_{md}"].dropna().to_numpy(float)
        print(f"  {md:14s} | ALL(n={len(r_all):3d}): wr={(r_all>0).mean()*100:4.1f}% avg={r_all.mean()*100:+5.2f}% | 25+(n={len(r_25):2d}): wr={(r_25>0).mean()*100:4.1f}% avg={r_25.mean()*100:+5.2f}% | Opt13_185(n={len(r_opt):2d}): wr={(r_opt>0).mean()*100 if len(r_opt) else 0:4.1f}% avg={r_opt.mean()*100 if len(r_opt) else 0:+5.2f}%")
    print(f"[01_diag_duli4b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
