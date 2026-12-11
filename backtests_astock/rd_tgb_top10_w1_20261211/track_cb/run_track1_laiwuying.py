#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track1_laiwuying.py — W1_C_LAIWUYING plateau, ablations & paired exit mirror."""
from __future__ import annotations

import json, pickle, sys, time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _cb_common import CACHE_DIR, OUT_DIR, load_csi300
from _cb_metrics import eval_all_splits, eval_d15_split, paired_exit_delta


def _prep_df(df: pd.DataFrame, exit_k: str, fee_k: str) -> pd.DataFrame:
    out = df.copy()
    out["net_ret"] = out[f"{exit_k}_{fee_k}_r"].astype(float)
    out["exit_date"] = out[f"{exit_k}_{fee_k}_ed"].astype(str)
    out["exit_hhmm"] = out[f"{exit_k}_{fee_k}_eh"].astype(int)
    out["mtm"] = out[f"{exit_k}_80_mtm"]
    return out


def _spec_masks(d: pd.DataFrame) -> list[tuple[str, pd.Series, str]]:
    hyg = (~d["t1_zdjk_any"]) & (d["t1_reg_letter_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False))
    no_tox = (~d["t1_zdjk_any"]) & (d["t1_reg_letter_10d"].fillna(0) == 0)
    a34 = (d["space_10d100_t1"] > 0.0) & (d["space_30d200_t1"] > 18.0)
    base_core = (d["t1_dist_ma20"] > 0) & (d["t1_lhb_5d_cnt"] >= 1)
    op315 = d["open_ret"].between(-0.03, 0.015)
    c0 = hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315
    specs = [
        ("C00_BASE_P99_ar18_12_amt8_op315", c0, "t1_ret20_pct_rk"),
        ("C01_rk_P98", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.98) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C02_rk_P985", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.985) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C03_rk_P995", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.995) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C04_inc_t1zt", hyg & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C05_only_t1zt1", hyg & (d["t1_is_zt"] == 1) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C06_zt20_ge1", c0 & (d["t1_zt_cnt_20d"] >= 1), "t1_ret20_pct_rk"),
        ("C07_ar15_t2_12", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.5) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C08_ar20_t2_12", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 2.0) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C09_no_t2_filter", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C10_first_spike_only", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] < 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C11_amt5", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 5.0) & op315, "t1_ret20_pct_rk"),
        ("C12_amt10", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 10.0) & op315, "t1_ret20_pct_rk"),
        ("C13_amtP90", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_pct_rk"] >= 0.90) & op315, "t1_ret20_pct_rk"),
        ("C14_amtP93", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_pct_rk"] >= 0.93) & op315, "t1_ret20_pct_rk"),
        ("C15_no_lhb", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & (d["t1_dist_ma20"] > 0) & (d["t1_lhb_5d_cnt"] == 0) & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C16_op_m4_p2", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & d["open_ret"].between(-0.04, 0.02), "t1_ret20_pct_rk"),
        ("C17_op_m2_p1", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & d["open_ret"].between(-0.02, 0.01), "t1_ret20_pct_rk"),
        ("C18_rank_amt", c0, "t1_amt_yi"),
        ("C19_allow_tox90", no_tox & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C20_with_A3A4", c0 & a34, "t1_ret20_pct_rk"),
        ("C21_raw_no_hyg", (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.99) & base_core & (d["t1_amt_ratio_20d"] >= 1.8) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 8.0) & op315, "t1_ret20_pct_rk"),
        ("C22_P985_ar15_amt5_op42_zt1", hyg & (d["t1_is_zt"] == 0) & (d["t1_ret20_pct_rk"] >= 0.985) & base_core & (d["t1_zt_cnt_20d"] >= 1) & (d["t1_amt_ratio_20d"] >= 1.5) & (d["t2_amt_ratio_20d"] >= 1.2) & (d["t1_amt_yi"] >= 5.0) & d["open_ret"].between(-0.04, 0.02), "t1_ret20_pct_rk"),
    ]
    return specs


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(CACHE_DIR / "_enriched_pools.pkl", "rb"))
    cal, d = pkg["cal"], pkg["sup_c"]
    c300, prev_m, _ = load_csi300()
    rows, paired_rows = [], []
    specs = _spec_masks(d)
    for name, mask, rk in specs:
        sub = d.loc[mask].copy()
        for ex in ("E1", "E3"):
            for fk in ("80", "120"):
                sp = eval_all_splits(_prep_df(sub, ex, fk), cal, c300, prev_m, rk)
                for sp_nm, met in sp.items():
                    rows.append({"variant": name, "exit": ex, "fee_bps": int(fk), "split": sp_nm, **met})
        if name in ("C00_BASE_P99_ar18_12_amt8_op315", "C02_rk_P985", "C07_ar15_t2_12", "C11_amt5", "C22_P985_ar15_amt5_op42_zt1"):
            r_e1 = sub["E1_80_r"].to_numpy(float)
            for ex in ("E1", "E2", "E2b", "E3", "E3b"):
                for fk in ("80", "120"):
                    sp = eval_all_splits(_prep_df(sub, ex, fk), cal, c300, prev_m, rk)
                    dl = paired_exit_delta(sub[f"E1_{fk}_r"].to_numpy(float), sub[f"{ex}_{fk}_r"].to_numpy(float)) if ex != "E1" else {"n": len(sub), "mean_bps": 0.0, "med_bps": 0.0, "imp%": 0.0, "hurt%": 0.0, "t_stat": 0.0}
                    for sp_nm, met in sp.items():
                        paired_rows.append({"variant": name, "exit": ex, "fee_bps": int(fk), "split": sp_nm, **{f"d_{k}": v for k, v in dl.items()}, **met})
    pd.DataFrame(rows).to_csv(OUT_DIR / "track1_laiwuying_grid.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "track1_laiwuying_paired_exits.csv", index=False)
    print(f"[Track1 DONE in {time.time()-t0:.1f}s] grid={len(rows)}, paired={len(paired_rows)}")


if __name__ == "__main__":
    main()
