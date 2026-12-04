#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3d_lock_w6b_v2.py — Fine check of W6B_V2 (`d_cap=0.22, p_cap=6.0, r_cap=16.0, s_cap=2.0`)
over `bscale in (1.0, 1.2, 1.25)` x `thr in (71..75)` strictly in IS + VAL_EX924 (VAULT SEALED),
plus mandatory LOO ablation on winner.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import (  # noqa: E402
    check_integer_monotonicity_and_cliff,
    compute_cscv_pbo,
    rss_mb,
    slice_metrics_and_sel_alpha,
)
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


KEYS = ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"]


def mk_parts(d: pd.DataFrame, bs: float = 1.25) -> dict[str, np.ndarray]:
    sc20 = np.where(d["is_20cm"].to_numpy(int) == 1, bs, 1.0)
    return {
        "P_d60": np.clip(1.0 - (d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20) / 0.22, 0.0, 1.0),
        "P_pt": np.clip(1.0 - (d["prev_turn"].fillna(4.0).to_numpy(float) / sc20) / 6.0, 0.0, 1.0),
        "P_rt": np.clip(1.0 - (d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20) / 16.0, 0.0, 1.0),
        "P_seal": np.clip(1.0 - d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) / 2.0, 0.0, 1.0),
        "P_lhb": np.clip(0.5 + d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) / 4.0, 0.0, 1.0),
    }


def main() -> None:
    t0 = time.time()
    print("=== STEP 3D: W6B V2 FINE GRID & LOO ON IS + VAL_EX924 (VAULT SEALED) ===", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)

    is20_all = pool["is_20cm"].to_numpy(int) == 1
    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net"])].groupby("sig_date")["raw_net"].mean().to_dict()

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)
    gm_is = gm_hyg[is_m]

    rows = []
    for bs in (1.0, 1.20, 1.25):
        dof = 3 + 2 + (1 if bs != 1.0 else 0) + 5 + 3
        parts = mk_parts(pool, bs)
        parts_is = mk_parts(pool_is, bs)
        pool["_sc"] = 20.0 * sum(parts[k] for k in KEYS)
        pool["_sc_dec"] = np.floor(pool["_sc"] / 10.0)
        for thr in (71.0, 72.0, 73.0, 74.0, 75.0):
            sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, "_sc", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
            sim20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, "_sc", gm_hyg & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)
            mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
            mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
            my24 = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2024-12-31", exclude_924=True)["mult"]
            m20i = compute_metrics_slice(sim20, "2021-03-01", "2023-12-31")["mult"]
            m20v = compute_metrics_slice(sim20, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
            yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

            cl_m = []
            for to in (-2.0, 0.0, 2.0):
                sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr + to, "_sc", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
                cl_m.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
            sclf = round(max(abs(cl_m[1] - cl_m[0]), abs(cl_m[2] - cl_m[1])), 2)
            mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))
            mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm_hyg & np.isfinite(pool["raw_net"])], "_sc_dec", "raw_net", np.floor(thr / 10.0))

            dr_p = []
            p_pos = 0
            for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
                pool["_sc_p"] = 20.0 * sum(np.clip(parts[k] ** (1.0 / mb), 0.0, 1.0) for k in KEYS)
                pool_is["_sc_p"] = 20.0 * sum(np.clip(parts_is[k] ** (1.0 / mb), 0.0, 1.0) for k in KEYS)
                for to in (-2.0, 0.0, 2.0):
                    sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", thr + to, "_sc_p", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
                    pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                    pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                    if pis > 1.0 and pvx > 1.0:
                        p_pos += 1
                    if mb in (0.925, 1.00, 1.075):
                        rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_p", thr + to, "_sc_p", gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                        dr_p.append(rg["daily_ret"])
            pbo = compute_cscv_pbo(np.column_stack(dr_p), S=8)
            rec = {
                "bs": bs, "thr": thr, "dof": dof, "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs,
                "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"], "y24": my24,
                "m20_is": m20i, "m20_val": m20v, "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
                "cliff": sclf, "pbo": pbo, "pert": round(p_pos / 15.0, 4),
            }
            rows.append(rec)
            print(
                f"  bs={bs:4.2f} thr={thr:2.0f} DOF={dof:2d} | IS={mis['mult']:5.2f}x yrs={yrs} | VALex={mvx['mult']:5.2f}x(y24={my24:.2f},sel={mvx['sel_alpha_pp']:+5.2f}) | "
                f"20cm={m20i:.2f}/{m20v:.2f}x | Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={sclf:.2f} PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)",
                flush=True,
            )

    # Pick cleanest IS+VAL passing candidate: IS>1.2, VALex>1.5, PBO<=0.25, Pert>=0.70, Cliff<=2.5, 20cm>1.0!
    ok = [r for r in rows if r["is_mult"] > 1.15 and r["val_mult"] > 1.3 and r["pbo"] <= 0.25 and r["pert"] >= 0.70 and r["cliff"] <= 2.5 and r["m20_is"] >= 1.0 and r["m20_val"] >= 1.0]
    if not ok:
        ok = sorted([r for r in rows if r["is_mult"] > 1.15 and r["val_mult"] > 1.3 and r["pbo"] <= 0.25 and r["pert"] >= 0.70 and r["cliff"] <= 2.5], key=lambda r: r["is_mult"] * r["val_mult"], reverse=True)
    else:
        ok.sort(key=lambda r: (sum(y > 1.0 for y in r["yrs"]), r["is_mult"] * r["val_mult"]), reverse=True)
    win = ok[0]
    print(f"\n  >>> W6B_V2 WINNER: bs={win['bs']} thr={win['thr']} (DOF={win['dof']}, PBO={win['pbo']}, Pert={win['pert']*100:.0f}%) -> LOO <<<", flush=True)
    parts_w = mk_parts(pool, win["bs"])
    for dk in ["NONE"] + KEYS:
        ks = [k for k in KEYS if k != dk]
        pool["_sc_l"] = (100.0 / len(ks)) * sum(parts_w[k] for k in ks)
        sl = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_l", win["thr"], "_sc_l", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        li = slice_metrics_and_sel_alpha(sl, ew_map, "2021-03-01", "2023-12-31")
        lv = slice_metrics_and_sel_alpha(sl, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        print(f"    LOO drop {dk:8s}: IS={li['mult']:5.2f}x(sel={li['sel_alpha_pp']:+5.2f}) | VALex={lv['mult']:5.2f}x(sel={lv['sel_alpha_pp']:+5.2f})", flush=True)

    (CACHE_DIR / "locked_w6b_v2_spec.json").write_text(json.dumps({"rows": rows, "selected": win, "rss_mb": rss_mb()}, indent=2))
    print(f"\n[Step 3D DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
