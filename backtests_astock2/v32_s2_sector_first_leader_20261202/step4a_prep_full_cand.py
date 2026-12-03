#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4a_prep_full_cand.py
Phase 1 memory-bounded extraction: computes causal S2 family scores on s2_elig_full_kpl.parquet
and saves compact candidate parquet (_cand_full_compact.parquet) so Phase 2 OOS & 6-gate audit
keeps Peak RSS << 1500 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s2_lib as s2l  # noqa: E402

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def main() -> None:
    print(f"[Step4a] Start RSS={rss_mb()} MB")
    need_cols = [
        "ts", "j", "date", "ticker", "name", "sw2", "sw2_id", "sw2_lcnt",
        "sc_orig", "tie_orig", "rk_wave", "buyable_next", "gap_pct", "s5a_strict",
        "sw2_el", "sw2_rk_el", "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_r20",
        "sw2_d5", "sw2_d20", "sw2_zt5", "sw2_zt1_cnt", "sw2_inst_l3",
        "sw2_streak", "sw2_sh_ratio", "sw2_r5", "sw2_r20", "sw2_dd40_min10", "sw2_pab20",
        "r1", "r5", "r20", "pos180", "brk180", "amt20v60", "amtr20", "ac_gt_ma20",
        "intra_r1_rk", "intra_r5_rk", "intra_r20_rk", "intra_brk180_rk", "fh_sq", "fh_cnt",
        "kpl_best_5d_rk", "kpl_best_1d_rk", "kpl_best_rot_rk", "kpl_best_1d_cnt",
        "kpl_best_5d_cnt", "kpl_best_20d_cnt", "kpl_best_5d_days", "kpl_best_accel",
        "kpl_in_5d", "kpl_intra_r5_rk", "kpl_intra_brk_rk",
    ]
    df_raw = pd.read_parquet(OUT_DIR / "s2_elig_full_kpl.parquet", columns=need_cols)
    df_feat = s2l.compute_s2_families(df_raw)
    del df_raw
    gc.collect()

    sc_cols = [c for c in df_feat.columns if c.startswith("sc_")]
    keep_mask = df_feat["sc_orig"].to_numpy(np.int64) >= 75
    for c in sc_cols:
        keep_mask |= (df_feat[c].to_numpy(np.int64) >= 83)

    # Keep columns needed for locked families + Gate 4 neighborhood perturbations
    keep_cols = [
        "ts", "j", "date", "ticker", "name", "sw2", "sw2_lcnt",
        "buyable_next", "gap_pct", "s5a_strict",
        "tie_orig", "tie_sec", "rk_wave", "sw2_el", "sw2_rk_el", "sw2_rk_r20",
        "sw2_streak", "sw2_sh_ratio", "sw2_r20", "B_sec_rk", "C_sec_rk",
        "brk180", "pos180", "r20", "ac_gt_ma20", "intra_r5_rk",
        "kpl_best_5d_rk", "kpl_best_rot_rk", "kpl_best_1d_cnt", "kpl_best_accel",
    ] + sc_cols
    cand = df_feat.loc[keep_mask, keep_cols].copy().reset_index(drop=True)
    del df_feat, keep_mask
    gc.collect()

    cand.to_parquet(OUT_DIR / "_cand_full_compact.parquet", index=False)
    print(f"[Step4a] Saved _cand_full_compact.parquet rows={len(cand)}, cols={len(cand.columns)}, Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
