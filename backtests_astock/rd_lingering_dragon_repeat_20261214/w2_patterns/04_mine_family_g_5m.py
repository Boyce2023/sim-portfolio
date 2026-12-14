#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_mine_family_g_5m.py — Family G: 5m intraday microstructure, coverage audit, and multi-exit tree comparison."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(OUT_DIR))
import _common_26h2 as c26  # noqa: E402
import eval_lib as ev  # noqa: E402


def load_5m_bars_for_univ(univ: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Load deduplicated 48-bar 5m data for universe (code6, date) pairs, verifying open/close alignment."""
    t0 = time.time()
    sub = univ[univ["has_5m"] & univ["buyable_open"] & (~univ["is_shigh_d1"]) & univ["a14_pass"]].copy()
    need_codes = set(sub["code6"].unique())
    need_pairs = set(zip(sub["code6"], sub["date"]))
    op_map = dict(zip(zip(sub["code6"], sub["date"]), sub["open"].astype(float)))
    cl_map = dict(zip(zip(sub["code6"], sub["date"]), sub["close"].astype(float)))

    bars: dict[tuple[str, str], np.ndarray] = {}
    files = [
        SIM / "data/all_strategies_5m_complete_pit.parquet",
        SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
        SIM / "data/wave2_laiwuying_5m_pit.parquet",
        SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
        SIM / "data/wave2_core30_dip_5m_pit.parquet",
        SIM / "data/wave2_intraday_5m_pit.parquet",
        SIM / "data/wave2_astock2_5m_pit.parquet",
        SIM / "data/cand_5m_bars_v15_complete.parquet",
    ]
    for fp in files:
        if not fp.exists():
            continue
        p5 = pq.read_table(fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]).to_pandas()
        p5["date"] = p5["date"].astype(str).str[:10]
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5 = p5[p5["c6"].isin(need_codes)].sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
        if p5.empty:
            continue
        c6v, dtv = p5["c6"].to_numpy(), p5["date"].to_numpy()
        mat = p5[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float)
        chg = np.flatnonzero((c6v[1:] != c6v[:-1]) | (dtv[1:] != dtv[:-1])) + 1
        for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c6v)]))):
            k = (str(c6v[s]), str(dtv[s]))
            if k in need_pairs and k not in bars and (e - s == 48):
                so, sc = op_map.get(k, 0.0), cl_map.get(k, 0.0)
                if so > 0 and abs(mat[s, 1] - so) / so <= 0.02 and sc > 0 and abs(mat[e - 1, 4] - sc) / sc <= 0.02:
                    bars[k] = mat[s:e]
    print(f"[04] Loaded {len(bars):,}/{len(need_pairs):,} verified 5m bar days in {time.time()-t0:.1f}s")
    return bars


def scan_family_g(univ: pd.DataFrame, bars: dict[tuple[str, str], np.ndarray], ctx: dict) -> pd.DataFrame:
    """Scan Family G 5m intraday microstructure patterns + multi-exit tree comparison."""
    # Coverage report across P1..P4
    cov_rows = []
    for wn, ds, de in ev.WINDOWS:
        u = univ[(univ["date"] >= ds) & (univ["date"] <= de)]
        s1 = u[u["is_species1"]]
        s2 = u[u["is_species2"]]
        cov_rows.append({
            "window": wn,
            "all_n": len(u), "all_5m%": round(float(u["has_5m"].mean() * 100), 1) if len(u) else 0.0,
            "sp1_n": len(s1), "sp1_5m%": round(float(s1["has_5m"].mean() * 100), 1) if len(s1) else 0.0,
            "sp2_n": len(s2), "sp2_5m%": round(float(s2["has_5m"].mean() * 100), 1) if len(s2) else 0.0,
        })
    pd.DataFrame(cov_rows).to_csv(CACHE_DIR / "famG_5m_coverage.csv", index=False)
    print("[04] 5m Coverage:\n", pd.DataFrame(cov_rows).to_string(index=False))

    sub = univ[univ["has_5m"] & univ["buyable_open"] & (~univ["is_shigh_d1"]) & univ["a14_pass"]].copy()
    sub = sub.reset_index(drop=True)

    # Scan 4 intraday triggers (strictly causal bar <= t, buy at bar[t+1].open if < zt_px - 0.005)
    triggers: dict[str, list[dict[str, Any]]] = {
        "FamG_G1_MorningDip_ReclaimVWAP": [],
        "FamG_G2_GreenOpen_ReclaimOpenVWAP": [],
        "FamG_G3_DeepWash_2ndLegRebound": [],
        "FamG_G4_ActiveElo_AfternoonVWAP": [],
    }
    for r in sub.itertuples(index=False):
        k = (str(r.code6), str(r.date))
        mat = bars.get(k)
        if mat is None:
            continue
        pc = float(r.pre_close)
        op_day = float(r.open)
        zt_px = float(r.zt_px)
        dt_px = float(r.dt_px)
        if pc <= 0 or op_day <= 0:
            continue

        hh = mat[:, 0].astype(int)
        hi = mat[:, 2]
        lo = mat[:, 3]
        cl = mat[:, 4]
        vol = mat[:, 5]
        amt = mat[:, 6]
        cum_vol = np.cumsum(vol)
        cum_amt = np.cumsum(amt)
        # Fallback VWAP using typical price weighted by vol if amount scale differs
        vwap = np.where(cum_vol > 0, np.cumsum(((hi + lo + cl) / 3.0) * vol) / np.maximum(cum_vol, 1e-9), cl)
        run_lo = np.minimum.accumulate(lo)

        got_g1 = got_g2 = got_g3 = got_g4 = False
        for t in range(1, 46):
            ht = int(hh[t])
            px_next = float(mat[t + 1, 1])
            if px_next <= 0 or px_next >= zt_px - 0.005 or px_next <= dt_px + 0.005:
                continue
            dip_so_far = run_lo[t] / pc - 1.0
            c_t = float(cl[t])
            v_t = float(vwap[t])

            def _rec(pid: str):
                mult = op_day / px_next
                return {
                    "date": r.date, "code6": r.code6, "name": r.name, "mkt": r.mkt,
                    "t1_date": r.t1_date, "t1_amt_yi": r.t1_amt_yi,
                    "buy_hhmm": int(hh[t + 1]), "buy_px": px_next, "_rank_score": float(r.t1_amt_yi or 0.0),
                    "is_shigh_d1": r.is_shigh_d1, "is_abn12_pool": r.is_abn12_pool,
                    "is_duli4b_pool": r.is_duli4b_pool, "is_core30_pool": r.is_core30_pool, "is_f064_pool": r.is_f064_pool,
                    "g_t1o": (1.0 + float(r.g_t1o)) * mult - 1.0 if pd.notna(r.g_t1o) else np.nan, "ed_t1o": r.ed_t1o,
                    "g_t1c": (1.0 + float(r.g_t1c)) * mult - 1.0 if pd.notna(r.g_t1c) else np.nan, "ed_t1c": r.ed_t1c,
                    "g_ma5": (1.0 + float(r.g_ma5)) * mult - 1.0 if pd.notna(r.g_ma5) else np.nan, "ed_ma5": r.ed_ma5,
                    "g_zt93": (1.0 + float(r.g_zt93)) * mult - 1.0 if pd.notna(r.g_zt93) else np.nan, "ed_zt93": r.ed_zt93,
                    "g_trail": (1.0 + float(r.g_trail)) * mult - 1.0 if pd.notna(r.g_trail) else np.nan, "ed_trail": r.ed_trail,
                    "hs_t1c": r.hs_t1c, "hs_t3c": r.hs_t3c, "hs_zt93": r.hs_zt93,
                }

            # G1: Lingering dragon morning dip <= -2.5%, reclaim VWAP in 09:40..11:00
            if (not got_g1) and bool(r.is_species1) and (940 <= ht <= 1100) and (dip_so_far <= -0.025) and (c_t >= v_t * 1.002) and (c_t < zt_px - 0.005):
                triggers["FamG_G1_MorningDip_ReclaimVWAP"].append(_rec("FamG_G1_MorningDip_ReclaimVWAP"))
                got_g1 = True

            # G2: Green open [-5%, -0.5%], reclaim both open & VWAP in 09:40..11:15 (exclude F064 Core)
            if (not got_g2) and (940 <= ht <= 1115) and (-0.05 <= float(r.open_ret) <= -0.005) and (c_t >= max(op_day, v_t) * 1.002) and (c_t < zt_px - 0.005):
                triggers["FamG_G2_GreenOpen_ReclaimOpenVWAP"].append(_rec("FamG_G2_GreenOpen_ReclaimOpenVWAP"))
                got_g2 = True

            # G3: Deep washout <= -4.5%, bounce >= +1.5% off day low & above VWAP before 14:00
            if (not got_g3) and bool(r.is_species1) and (1000 <= ht <= 1400) and (dip_so_far <= -0.045) and (c_t >= run_lo[t] * 1.015) and (c_t >= v_t):
                triggers["FamG_G3_DeepWash_2ndLegRebound"].append(_rec("FamG_G3_DeepWash_2ndLegRebound"))
                got_g3 = True

            # G4: Active Elo (miss==0) afternoon VWAP support 13:30..14:45
            if (not got_g4) and (getattr(r, "we_miss_streak", 99) == 0) and (1330 <= ht <= 1445) and (float(r.t1_ret) < 0.0) and (c_t >= v_t) and (c_t / pc - 1.0 >= -0.03):
                triggers["FamG_G4_ActiveElo_AfternoonVWAP"].append(_rec("FamG_G4_ActiveElo_AfternoonVWAP"))
                got_g4 = True

    out_rows = []
    for pid, recs in triggers.items():
        if not recs:
            continue
        df_p = pd.DataFrame(recs)
        df_p.to_parquet(CACHE_DIR / f"{pid}_trades.parquet", index=False)
        for em, (gc, ec, hc) in [("t1o", ("g_t1o", "ed_t1o", "hs_t1c")), ("t1c", ("g_t1c", "ed_t1c", "hs_t1c")),
                                 ("ma5", ("g_ma5", "ed_ma5", "hs_t3c")), ("zt93", ("g_zt93", "ed_zt93", "hs_zt93")),
                                 ("trail", ("g_trail", "ed_trail", "hs_t3c"))]:
            res = ev.eval_all_windows(df_p, ctx["cal"], ctx["c3_ret"], gc, ec, hc, "_rank_score")
            row = {"pid": pid, "exit_mode": em, "ov_f064%": round(float(df_p["is_f064_pool"].mean() * 100), 1)}
            for wn, md in res.items():
                for mk, mv in md.items():
                    row[f"{wn}__{mk}"] = mv
            out_rows.append(row)
    res_df = pd.DataFrame(out_rows)
    res_df.to_csv(CACHE_DIR / "famG_5m_matrix.csv", index=False)
    return res_df


if __name__ == "__main__":
    ctx = c26.load_market_context()
    univ = pd.read_parquet(CACHE_DIR / "univ_full_pit.parquet")
    bars = load_5m_bars_for_univ(univ)
    res = scan_family_g(univ, bars, ctx)
    print(res[["pid", "exit_mode", "P1_21_24__n", "P1_21_24__s1_nav80x", "P2_2025__n", "P2_2025__s1_nav80x", "P3_2026__n", "P3_2026__s1_nav80x", "P4_26H2__s1_nav80x"]].to_string(index=False))
