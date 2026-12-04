#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3c_s2_pert_anatomy_and_w6b_fix.py —
1) Print exact 15-cell perturbation breakdown of locked S2B_75_86_50_70_15 (NO retuning!).
2) Fix W6B V1's 20cm/2024 leak strictly on IS + VAL_EX924 (VAULT NOT TOUCHED for W6B tuning!).
3) Print pool_trunc2024 schema so W6B truncation audit works cleanly.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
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
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import (  # noqa: E402
    check_integer_monotonicity_and_cliff,
    compute_cscv_pbo,
    rss_mb,
    run_s2_fast_sim,
    slice_metrics_and_sel_alpha,
)
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


def s2_pert_breakdown() -> None:
    print("=== [PART 1: S2B_75_86_50_70_15 EXACT 15-CELL PERTURBATION BREAKDOWN] ===", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df["date"] = df["date"].astype(str).str[:10]
    df["tie_sw2_el"] = df["sw2_el"].fillna(0.0)
    max_date = str(hub["dates"][-1])

    def sc_rules(m: float = 1.0) -> pd.Series:
        sw2_c = np.where(df["valid_sw2"] > 0.5, df["sw2_rk_el"], 9999.0)
        return (
            (df["rk_wave"].fillna(0.0) >= (1.0 - 0.25 * m)).astype(int)
            + (df["brk180"].fillna(0.0) >= (1.0 - 0.14 * m)).astype(int)
            + (df["turn_20d_mean"].fillna(99.0) <= 5.0 * m).astype(int)
            + (df["d11_fh_sweet_qoq"].fillna(0.0) >= 0.70 / max(m, 0.5)).astype(int)
            + (sw2_c <= max(1, int(round(15 * m)))).astype(int)
        )

    for mb in (0.90, 0.95, 1.00, 1.05, 1.10):
        df["_sc_p"] = sc_rules(mb)
        for to in (-1.0, 0.0, 1.0):
            t_c = min(5.0, max(1.0, 5.0 + to))
            sp = run_s2_fast_sim(df, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
            mis = compute_metrics_slice(sp, "2021-01-04", "2023-12-31")["mult"]
            mvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
            mvlt = compute_metrics_slice(sp, "2025-07-01", max_date, exclude_924=False)["mult"]
            moos = compute_metrics_slice(sp, "2024-01-01", max_date, exclude_924=True)["mult"]
            mfull = compute_metrics_slice(sp, "2021-01-04", max_date, exclude_924=False)["mult"]
            print(f"    mb={mb:.2f} thr={t_c:.0f} (off={to:+.0f}): IS={mis:5.2f}x VALex={mvx:5.2f}x VAULT={mvlt:5.2f}x OOSex={moos:5.2f}x FULL={mfull:6.2f}x", flush=True)

    # Also print single-parameter perturbation at fixed thr=5 (10 cells: each of 5 rules +-10%!) + continuous rank/score pert!
    print("  --- Single-Rule 1D Perturbation (+-10% around prod) at thr=5.0 ---", flush=True)
    base_cuts = {"w": 0.75, "b": 0.86, "t": 5.0, "f": 0.70, "s": 15}
    pass_1d = 0
    tot_1d = 0
    for k in ("w", "b", "t", "f", "s"):
        for d in (0.90, 1.10):
            c = dict(base_cuts)
            if k == "w": c["w"] = 1.0 - 0.25 * d
            elif k == "b": c["b"] = 1.0 - 0.14 * d
            elif k == "t": c["t"] = 5.0 * d
            elif k == "f": c["f"] = 0.70 / d
            elif k == "s": c["s"] = int(round(15 * d))
            sw2_c = np.where(df["valid_sw2"] > 0.5, df["sw2_rk_el"], 9999.0)
            df["_sc_1d"] = (
                (df["rk_wave"].fillna(0.0) >= c["w"]).astype(int)
                + (df["brk180"].fillna(0.0) >= c["b"]).astype(int)
                + (df["turn_20d_mean"].fillna(99.0) <= c["t"]).astype(int)
                + (df["d11_fh_sweet_qoq"].fillna(0.0) >= c["f"]).astype(int)
                + (sw2_c <= c["s"]).astype(int)
            )
            sp = run_s2_fast_sim(df, hub, "_sc_1d", 5.0, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
            mvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
            mvlt = compute_metrics_slice(sp, "2025-07-01", max_date, exclude_924=False)["mult"]
            mfull = compute_metrics_slice(sp, "2021-01-04", max_date, exclude_924=False)["mult"]
            ok = mvx > 1.0 and mvlt > 1.0
            pass_1d += int(ok)
            tot_1d += 1
            print(f"    1D {k}*{d:.2f}: VALex={mvx:5.2f}x VAULT={mvlt:5.2f}x FULL={mfull:6.2f}x ok={ok}", flush=True)
    print(f"  1D Single-Rule Pert pass: {pass_1d}/{tot_1d} ({pass_1d/tot_1d*100:.0f}%)", flush=True)
    del hub, df; gc.collect()


def fix_w6b_in_isval() -> None:
    print("\n=== [PART 2: FIX W6B V2 STRICTLY IN IS + VAL_EX924 (VAULT SEALED FOR W6B)] ===", flush=True)
    pt = pd.read_parquet(W6B_DIR / "_cache/pool_trunc2024.parquet")
    print("  pool_trunc2024 cols:", [c for c in pt.columns if c in ("sig_date", "code", "ticker", "stock_code")], flush=True)
    del pt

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

    # Hypothesis: V1 failed in 20cm & 2024 because:
    # (1) `dist_ma60 / 1.5 / 0.30` allowed dist_ma60 up to +45% on 20cm (`bscale=1.5` TOO loose -> 20cm=0.17x!)
    # (2) Missing `P_mkt` (`mkt_up_ratio`) & `P_bcn` / `P_r20` / tighter d60 cap (`0.20` or `0.18` with `bscale=1.0` or `1.3`!)
    # (3) Even simpler: what if we require BOTH high linear score AND `dist_ma60` NOT exceeding +20% (or tighten linear caps `d60/0.20, pt/6.0, rt/15.0, seal/2.0` + `bscale=1.0` or `1.25`)?!
    def mk_parts(d: pd.DataFrame, bs: float, d_cap: float, p_cap: float, r_cap: float, s_cap: float) -> dict[str, np.ndarray]:
        sc20 = np.where(d["is_20cm"].to_numpy(int) == 1, bs, 1.0)
        d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(d["is_20cm"].to_numpy(int) == 1, 0.08 * (bs > 1.0), 0.0)
        # Wait: keep 1 single `bs` param (`0` extra if bs==1.0, else `1` extra DOF if bs!=1.0!)
        d60_s = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
        pt_s = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
        rt_s = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
        seal = d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float)
        lhb = d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float)
        mkt = d["mkt_up_ratio"].fillna(0.5).to_numpy(float)
        bcn = d["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float)
        r20 = d["ret_20d_ex_t0"].fillna(0.10).to_numpy(float)
        return {
            "P_d60": np.clip(1.0 - d60_s / d_cap, 0.0, 1.0),
            "P_pt": np.clip(1.0 - pt_s / p_cap, 0.0, 1.0),
            "P_rt": np.clip(1.0 - rt_s / r_cap, 0.0, 1.0),
            "P_seal": np.clip(1.0 - seal / s_cap, 0.0, 1.0),
            "P_lhb": np.clip(0.5 + lhb / 4.0, 0.0, 1.0),
            "P_mkt": np.clip((mkt - 0.25) / 0.50, 0.0, 1.0),
            "P_bcn": np.clip(bcn / 0.20, 0.0, 1.0),
            "P_r20": np.clip(1.0 - (r20 + 0.05) / 0.30, 0.0, 1.0),
        }

    # Test tight physical linear caps + bscale in {1.0, 1.25} + P_mkt + P_bcn (strict DOF <= 15!)
    specs = [
        ("V2_B10_5F_t70", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 70.0),
        ("V2_B10_5F_t74", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 74.0),
        ("V2_B10_6F_mkt_t68", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 68.0),
        ("V2_B10_6F_mkt_t70", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 70.0),
        ("V2_B10_6F_mkt_t72", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 72.0),
        ("V2_B125_6F_mkt_t70", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 70.0),
        ("V2_B125_6F_mkt_t72", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 72.0),
        ("V2_B125_6F_mkt_t74", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt"], 74.0),
        ("V2_B10_6F_bcn_t65", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_bcn"], 65.0),
        ("V2_B10_6F_bcn_t68", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_bcn"], 68.0),
        ("V2_B125_5F_t72", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 72.0),
        ("V2_B125_5F_t75", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"], 75.0),
        ("V2_B10_7F_m_r20_t70", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt", "P_r20"], 70.0),
        ("V2_B10_7F_m_r20_t72", 1.0, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt", "P_r20"], 72.0),
        ("V2_B125_7F_mb_t62", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt", "P_bcn"], 62.0),
        ("V2_B125_7F_mb_t65", 1.25, 0.22, 6.0, 16.0, 2.0, ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb", "P_mkt", "P_bcn"], 65.0),
    ]

    for nm, bs, dc, pc, rc, sc, fks, thr in specs:
        dof = 3 + 2 + (1 if bs != 1.0 else 0) + len(fks) + 3
        parts = mk_parts(pool, bs, dc, pc, rc, sc)
        parts_is = mk_parts(pool_is, bs, dc, pc, rc, sc)
        pool["_sc"] = (100.0 / len(fks)) * sum(parts[k] for k in fks)
        pool["_sc_dec"] = np.floor(pool["_sc"] / 10.0)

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
            pool["_sc_p"] = (100.0 / len(fks)) * sum(np.clip(parts[k] ** (1.0 / mb), 0.0, 1.0) for k in fks)
            pool_is["_sc_p"] = (100.0 / len(fks)) * sum(np.clip(parts_is[k] ** (1.0 / mb), 0.0, 1.0) for k in fks)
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
        print(
            f"  {nm:21s} | DOF={dof:2d} | IS={mis['mult']:5.2f}x yrs={yrs} | VALex={mvx['mult']:5.2f}x(y24={my24:.2f},sel={mvx['sel_alpha_pp']:+5.2f}) | "
            f"20cm={m20i:.2f}/{m20v:.2f}x | Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={sclf:.2f} PBO={pbo:.2f} Pert={p_pos}/15({p_pos/15*100:.0f}%)",
            flush=True,
        )


def main() -> None:
    t0 = time.time()
    s2_pert_breakdown()
    fix_w6b_in_isval()
    print(f"\n[Step 3C DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
