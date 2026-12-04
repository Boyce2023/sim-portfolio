#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3f_w6b_macro_gate_isval_check.py — Test whether adding a 1-DOF IS-discovered
market breadth / amt-surge hard regime gate (`mkt_up_ratio` / `mkt_amt_surge_20d`) fixes W6B's
2024/choppy negative base drag strictly on IS + VAL_EX924 (VAULT SEALED).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import compute_cscv_pbo, slice_metrics_and_sel_alpha  # noqa: E402
from step3b_w6b_vault_and_audits import KEYS, build_w6b_parts, score_w6b  # noqa: E402
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


def main() -> None:
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)

    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net"])].groupby("sig_date")["raw_net"].mean().to_dict()

    parts = build_w6b_parts(pool, 1.0)
    pool["_sc"] = score_w6b(parts, KEYS, 1.0)
    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)
    parts_is = build_w6b_parts(pool_is, 1.0)

    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    mkt_u = pool["mkt_up_ratio"].fillna(0.5).to_numpy(float)
    amt_s = pool["mkt_amt_surge_20d"].fillna(1.0).to_numpy(float)

    gates = [
        ("NO_MACRO", gm_hyg, 13),
        ("MKT_UP>=0.42", gm_hyg & (mkt_u >= 0.42), 14),
        ("MKT_UP>=0.48", gm_hyg & (mkt_u >= 0.48), 14),
        ("MKT_AMT>=1.00", gm_hyg & (amt_s >= 1.00), 14),
        ("MKT_UP>=0.45&AMT>=0.95", gm_hyg & (mkt_u >= 0.45) & (amt_s >= 0.95), 15),
    ]
    for gname, gm, dof in gates:
        for thr in (72.0, 73.0, 74.0):
            sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, "_sc", gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
            mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
            mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
            my24 = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2024-12-31", exclude_924=True)["mult"]
            yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

            gm_i = gm[is_m]
            dr, p_pos = [], 0
            for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
                pool["_sc_p"] = score_w6b(parts, KEYS, mb)
                pool_is["_sc_p"] = score_w6b(parts_is, KEYS, mb)
                for to in (-2.0, 0.0, 2.0):
                    sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", thr + to, "_sc_p", gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
                    pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                    pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                    if pis > 1.0 and pvx > 1.0:
                        p_pos += 1
                    if mb in (0.925, 1.00, 1.075):
                        rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_p", thr + to, "_sc_p", gm_i, "2021-03-01", "2023-12-31", rt_bps=30.0)
                        dr.append(rg["daily_ret"])
            pbo = compute_cscv_pbo(np.column_stack(dr), S=8)
            print(f"  {gname:24s} t{int(thr)} DOF={dof} | IS={mis['mult']:5.2f}x(n={mis['n']:2d}) yrs={yrs} | VALex={mvx['mult']:5.2f}x(y24={my24:.2f},n={mvx['n']:2d}) | PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)", flush=True)


if __name__ == "__main__":
    main()
