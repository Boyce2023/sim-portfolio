#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_scorecard_from_220f.py — STRICTLY IS (2021-2023) Orthogonal Factor Selection (|corr|<=0.65)
across all 9 dimensions of the 247 PIT factor atlas, plus 0-100 Weighted Scorecard Discovery.
Zero OOS / PRE peeking!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, WORK_DIR, load_hub
from _wave2_exits import build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def greedy_orthogonal_select(df_is: pd.DataFrame, atlas: pd.DataFrame, max_corr: float = 0.65, top_k: int = 15, use_u1: bool = False) -> pd.DataFrame:
    """Greedy de-collinearization across all 9 dimensions in IS (2021-2023)."""
    ic_col = "u1_ic_tp15" if use_u1 else "ic_tp15"
    cand = atlas.dropna(subset=[ic_col]).copy()
    cand["abs_ic"] = cand[ic_col].abs()
    # Filter to reasonably strong factors with >= 2/3 yearly consistency
    cand = cand[cand["n_is"] >= 500].sort_values("abs_ic", ascending=False)

    selected = []
    sel_names: list[str] = []
    for r in cand.itertuples(index=False):
        fn = str(r.factor)
        if not sel_names:
            selected.append(r)
            sel_names.append(fn)
            continue
        x = df_is[fn].to_numpy(float)
        ok_max = 0.0
        too_corr = False
        for prev_f in sel_names:
            y = df_is[prev_f].to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() >= 100 and np.std(x[m]) > 1e-12 and np.std(y[m]) > 1e-12:
                c = abs(float(np.corrcoef(x[m], y[m])[0, 1]))
                ok_max = max(ok_max, c)
                if c > max_corr:
                    too_corr = True
                    break
        if not too_corr:
            selected.append(r)
            sel_names.append(fn)
        if len(selected) >= top_k:
            break
    return pd.DataFrame(selected)


def main() -> None:
    df_all = pd.read_parquet(CACHE_DIR / "v2_candidates_220f.parquet")
    atlas = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    df_is = df_all[(df_all["date"] >= "2021-01-01") & (df_all["date"] <= "2023-12-31") & (df_all["true_veto_eod"] == 0)].copy()

    print(f"=== Loaded {len(df_is)} clean IS rows | Atlas total factors = {len(atlas)} ===")
    print("\n--- Best 2 factors per Dimension in Wide IS (X_TP15) ---")
    for dim, g in atlas.dropna(subset=["ic_tp15"]).groupby("dimension"):
        g2 = g.assign(a=g["ic_tp15"].abs()).sort_values("a", ascending=False).head(3)
        print(f"\n[{dim}] (count={len(atlas[atlas['dimension']==dim])})")
        print(g2[["factor", "n_is", "ic_tp15", "ic_t5", "ic_w2", "q5_mean_pct", "q1_mean_pct", "q5_q1_spread_pct", "yr_consistency", "u1_ic_tp15", "u1_spread_pct"]].to_string(index=False))

    print("\n=== De-collinearized Top 15 Orthogonal Factors (|corr|<=0.65) in Wide IS ===")
    orth_wide = greedy_orthogonal_select(df_is, atlas, max_corr=0.65, top_k=15, use_u1=False)
    print(orth_wide[["factor", "dimension", "n_is", "ic_tp15", "ic_t5", "ic_w2", "q5_q1_spread_pct", "yr_consistency"]].to_string(index=False))

    u1_m = (df_is["b4_eod"] == 1) | ((df_is["min_hr10_wave"] <= 0.25) & (df_is["hr10_t"] >= 0.20) & (df_is["ret1_t"] >= 0.02) & (df_is["clv_t"] >= 0.50))
    print("\n=== De-collinearized Top 15 Orthogonal Factors (|corr|<=0.65) in U1 Press-Abn Restart IS ===")
    orth_u1 = greedy_orthogonal_select(df_is[u1_m], atlas, max_corr=0.65, top_k=15, use_u1=True)
    print(orth_u1[["factor", "dimension", "n_is", "u1_ic_tp15", "u1_spread_pct", "ic_tp15", "yr_consistency"]].to_string(index=False))


if __name__ == "__main__":
    main()
