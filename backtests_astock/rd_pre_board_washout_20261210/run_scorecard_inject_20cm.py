#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_scorecard_inject_20cm.py — Standard New-Factor Injection Audit: Pre-Board-1 Washout in 20cm L4/L2/L1."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
OUT = SIM / "backtests_astock/rd_pre_board_washout_20261210"
OUT.mkdir(parents=True, exist_ok=True)
if str(W2B) not in sys.path:
    sys.path.insert(0, str(W2B))

import step2_wave1_4clues_audit as s2


def build_20cm_d0_lu() -> dict[tuple[str, str], tuple[float, float, bool]]:
    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "mkt", "pre_close", "low", "ret", "is_zt", "streak"],
    )
    sfc = sfc[sfc["mkt"] == "20cm"].copy()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")
    lu = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        pc, lo = g["pre_close"].to_numpy(float), g["low"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        is_zt, stk = g["is_zt"].fillna(False).to_numpy(bool), g["streak"].fillna(0).to_numpy(int)
        low_r = np.where(pc > 0, lo / pc - 1.0, 0.0)
        for i in range(2, len(dts)):
            if dts[i] < "2021-01-01":
                continue
            s = i - 1
            k = int(stk[s]) if (is_zt[s] and stk[s] >= 1) else 1
            d0 = s - k
            if d0 >= 0:
                lu[(dts[i], c6)] = (float(ret[d0]), float(low_r[d0]), bool(d0 > 0 and is_zt[d0 - 1]))
    return lu


def _attach(df: pd.DataFrame, lu: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bds = df["dt"].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    vals = [lu.get((d, c), (np.nan, np.nan, False)) for d, c in zip(bds, c6s)]
    return (
        np.array([v[0] for v in vals], dtype=float),
        np.array([v[1] for v in vals], dtype=float),
        np.array([v[2] for v in vals], dtype=bool),
    )


def main():
    t0 = time.time()
    lu = build_20cm_d0_lu()
    pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    rows = []

    # --- 1. L4 (s_20cm_l4_v11) ---
    l4 = pack["l4"].copy().reset_index(drop=True)
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    sc4 = l4["old_score_uni"].to_numpy(float)
    r4, l4_lo, _ = _attach(l4, lu)
    rows.append(s2._eval_5y_leg("L4", "00_BASE", l4, sc4, km4, pack))
    for nm, dlt in [
        ("POS_RET7_+3", np.where(r4 <= -0.07, 3.0, 0.0)),
        ("POS_RET7_+5", np.where(r4 <= -0.07, 5.0, 0.0)),
        ("POS_RET7_+8", np.where(r4 <= -0.07, 8.0, 0.0)),
        ("POS_RET10_+5", np.where(r4 <= -0.10, 5.0, 0.0)),
        ("POS_RET10_+8", np.where(r4 <= -0.10, 8.0, 0.0)),
        ("POS_LOW7_+3", np.where(l4_lo <= -0.07, 3.0, 0.0)),
        ("POS_LOW7_+5", np.where(l4_lo <= -0.07, 5.0, 0.0)),
        ("REV_LOW7_VETO", np.where(l4_lo <= -0.07, -999.0, 0.0)),
    ]:
        rows.append(s2._eval_5y_leg("L4", nm, l4, sc4 + dlt, km4, pack))

    # --- 2. L2 with exact Live C2 (s_20cm_l2_inst) ---
    l2 = pack["l2"].copy().reset_index(drop=True)
    f_same = l2["fund_same_chg"].fillna(0.0).to_numpy(float)
    hn = l2["hn_chg_pct"].fillna(0.0).to_numpy(float)
    br = l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    km2 = f_same < 8.0
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    sc2 = np.where((hn >= 10.0) | (br >= 2.0), np.where(sc2_0 >= 70.0, np.maximum(70.01, sc2_0 - 5.0), sc2_0 - 5.0), sc2_0)
    r2, l2_lo, _ = _attach(l2, lu)
    rows.append(s2._eval_5y_leg("L2_C2", "00_BASE", l2, sc2, km2, pack))
    for nm, dlt in [
        ("REV_RET7_-5", np.where(r2 <= -0.07, -5.0, 0.0)),
        ("REV_RET7_-10", np.where(r2 <= -0.07, -10.0, 0.0)),
        ("REV_RET7_VETO", np.where(r2 <= -0.07, -999.0, 0.0)),
        ("REV_LOW7_-5", np.where(l2_lo <= -0.07, -5.0, 0.0)),
        ("REV_LOW7_-10", np.where(l2_lo <= -0.07, -10.0, 0.0)),
        ("REV_LOW7_VETO", np.where(l2_lo <= -0.07, -999.0, 0.0)),
        ("REV_LOW5_-5", np.where(l2_lo <= -0.05, -5.0, 0.0)),
        ("REV_LOW5_VETO", np.where(l2_lo <= -0.05, -999.0, 0.0)),
        ("POS_LOW7_+5", np.where(l2_lo <= -0.07, 5.0, 0.0)),
    ]:
        rows.append(s2._eval_5y_leg("L2_C2", nm, l2, sc2 + dlt, km2, pack))

    # --- 3. L1 (s_20cm_l1_lowopen) ---
    l1 = pack["l1"].copy().reset_index(drop=True)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    sc1 = l1["old_score_uni"].to_numpy(float)
    r1, l1_lo, _ = _attach(l1, lu)
    rows.append(s2._eval_5y_leg("L1", "00_BASE", l1, sc1, km1, pack))
    for nm, dlt in [
        ("POS_LOW7_+3", np.where(l1_lo <= -0.07, 3.0, 0.0)),
        ("POS_LOW7_+5", np.where(l1_lo <= -0.07, 5.0, 0.0)),
        ("POS_LOW7_+8", np.where(l1_lo <= -0.07, 8.0, 0.0)),
        ("POS_LOW7_+12", np.where(l1_lo <= -0.07, 12.0, 0.0)),
        ("POS_RET7_+5", np.where(r1 <= -0.07, 5.0, 0.0)),
        ("POS_RET7_+10", np.where(r1 <= -0.07, 10.0, 0.0)),
        ("POS_RET10_+8", np.where(r1 <= -0.10, 8.0, 0.0)),
        ("POS_RET10_+12", np.where(r1 <= -0.10, 12.0, 0.0)),
        ("REV_LOW7_VETO", np.where(l1_lo <= -0.07, -999.0, 0.0)),
    ]:
        rows.append(s2._eval_5y_leg("L1", nm, l1, sc1 + dlt, km1, pack))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "scorecard_inject_20cm.csv", index=False)
    # Inspect available metric suffixes dynamically
    show = ["scope", "scheme"]
    for pref in ("Y21_24", "Y2025", "OOS_2026", "FULL_5Y"):
        for suf in ("n", "wr80", "nav80", "mdd80", "ex300_80", "wr_80", "nav_80", "mdd_80"):
            c = f"{pref}_{suf}"
            if c in res.columns and c not in show:
                show.append(c)
    print(f"\n=== [20cm SCORECARD INJECTION] ({time.time()-t0:.1f}s) ===")
    print("Cols sample:", [c for c in res.columns if c.startswith("FULL_5Y_")][:15])
    print(res[show].to_string(index=False))


if __name__ == "__main__":
    main()
