#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_dragon_lifecycle_audit.py — 6-Month (2026.06-2026.12) Hot-Money Dragon Lifecycle Scoring & Miss Anatomy."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache"
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl"
W5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
OUT = SIM / "backtests_astock/rd_dragon_lifecycle_6m_20261210"
OUT.mkdir(parents=True, exist_ok=True)

LO_DT, HI_DT = "2026-06-01", "2026-12-03"


def identify_6m_dragons(sfc: pd.DataFrame) -> pd.DataFrame:
    """Objectively identify ALL true 6-month hot-money dragons from Table 1 (zero cherry-picking)."""
    s = sfc[(sfc["date"] >= "2026-05-01") & (sfc["date"] <= HI_DT) & sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & (~sfc["is_st"].fillna(False))].copy()
    s = s.sort_values(["code6", "date"], kind="mergesort")
    recs = []
    for c6, g in s.groupby("code6", sort=False):
        g6 = g[g["date"] >= LO_DT]
        if g6.empty or g6["listed_days"].max() <= 20:
            continue
        zt_cnt = int(g6["is_zt"].fillna(False).sum())
        max_stk = int(g6["streak"].fillna(0).max())
        if zt_cnt < 3 and max_stk < 2:
            continue
        # Peak rolling 20d & 30d gain inside 2026-06-01..2026-12-03
        ac = g["adj_close"].to_numpy(float)
        dts = g["date"].tolist()
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        mkt = g["mkt"].iloc[-1]
        name = str(g6["name"].iloc[-1])
        best_r20, best_r30, pk_d, st_d = -1.0, -1.0, "", ""
        for i in range(len(dts)):
            if dts[i] < LO_DT or ac[i] <= 0:
                continue
            lo20 = max(0, i - 20)
            mn20 = np.min(ac[lo20:i + 1])
            if mn20 > 0:
                r20 = ac[i] / mn20 - 1.0
                if r20 > best_r20:
                    best_r20 = r20
                    pk_d = dts[i]
                    st_d = dts[lo20 + int(np.argmin(ac[lo20:i + 1]))]
            lo30 = max(0, i - 30)
            mn30 = np.min(ac[lo30:i + 1])
            if mn30 > 0:
                r30 = ac[i] / mn30 - 1.0
                if r30 > best_r30:
                    best_r30 = r30
        # Classify archetype
        is_20 = (mkt == "20cm")
        # Check if had break-board rebound / wave2 (non-consecutive ZTs with >=1 gap day and total ZT >= 4)
        zt_idx = [j for j in range(len(dts)) if dts[j] >= LO_DT and is_zt[j]]
        gaps = [zt_idx[m] - zt_idx[m - 1] for m in range(1, len(zt_idx))]
        has_rebound = any(2 <= gp <= 4 for gp in gaps)
        has_wave2 = any(5 <= gp <= 25 for gp in gaps)
        if is_20:
            if zt_cnt >= 2 and best_r20 >= 0.70:
                arch = "C_20cm超级牛股"
            else:
                continue
        else:
            if max_stk >= 5:
                arch = "A_10cm连板高标(>=5板)"
            elif best_r30 >= 0.85 and zt_cnt >= 4 and (has_rebound or has_wave2):
                arch = "B_10cm反包/强二波大牛"
            elif max_stk >= 4 and best_r20 >= 0.65:
                arch = "A2_10cm四板强龙"
            else:
                continue
        recs.append({
            "code6": c6, "name": name, "mkt": mkt, "arch": arch,
            "max_stk": max_stk, "zt_cnt": zt_cnt,
            "max_r20%": round(best_r20 * 100, 1), "max_r30%": round(best_r30 * 100, 1),
            "start_d": st_d, "peak_d": pk_d,
            "has_rebound": has_rebound, "has_wave2": has_wave2,
        })
    df = pd.DataFrame(recs).sort_values(["arch", "max_r30%"], ascending=[True, False]).reset_index(drop=True)
    return df


def main():
    t0 = time.time()
    cols = ["date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "streak"]
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)

    dragons = identify_6m_dragons(sfc)
    dragons.to_csv(OUT / "dragons_6m_universe.csv", index=False)
    print(f"Identified {len(dragons)} 6-month dragons ({LO_DT}..{HI_DT}) in {time.time()-t0:.1f}s:")
    print(dragons["arch"].value_counts().to_dict())
    print("\nTop dragons by archetype:")
    for arch, g in dragons.groupby("arch"):
        print(f"\n--- {arch} (n={len(g)}) ---")
        print(g.head(12)[["code6", "name", "max_stk", "zt_cnt", "max_r20%", "max_r30%", "start_d", "peak_d", "has_rebound", "has_wave2"]].to_string(index=False))


if __name__ == "__main__":
    main()
