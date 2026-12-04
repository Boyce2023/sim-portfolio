#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task2_20f_ensemble_dev.py — Task 2 DEV (STRICTLY IS 21-23 + VAL 24 ONLY, ZERO VAULT PEEK).
Builds 20 prior-signed physical/behavioral clues grouped into 5 pillars (4 clues each, equal weight).
Freezes the exact 20F ensemble & cutoff strictly on universe_trunc2024.pkl before VAULT unlock.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _lib_rerun as rr  # noqa: E402
import _lib_20cm_metrics as met  # noqa: E402
import _lib_20cm_audit as aud  # noqa: E402


def pwl(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-9)
    return np.clip((np.asarray(x, dtype=np.float64) - lo) / span, 0.0, 1.0)


def pwl_bell(x: np.ndarray, lo: float, hi: float, pad: float = 0.015) -> np.ndarray:
    xv = np.asarray(x, dtype=np.float64)
    up = np.clip((xv - (lo - pad)) / max(pad, 1e-9), 0.0, 1.0)
    dn = np.clip(((hi + pad) - xv) / max(pad, 1e-9), 0.0, 1.0)
    return np.minimum(up, dn)


DEFAULT_20F_PARAMS: dict[str, float] = {
    "seal_lo": 0.04, "seal_hi": 0.16,
    "low_ret_cap": 0.02,
    "rturn_lo": 12.0, "rturn_hi": 32.0,
    "lock_lo": 25.0, "lock_hi": 60.0,
    "zt60_lo": 1.0, "zt60_hi": 3.0,
    "amt_lo": 1.8, "amt_hi": 7.0,
    "rfm_lo": 15.0, "rfm_hi": 45.0,
    "ret20_lo": 0.15, "ret20_hi": 0.50,
    "open_sweet_lo": -0.068, "open_sweet_hi": -0.030, "open_pad": 0.015,
    "yz20_cap": 1.5,
    "d1_body_lo": 0.05, "d1_body_hi": 0.18,
    "mkt10_lo": 40.0, "mkt10_hi": 75.0,
    "mkt20_lo": 10.0, "mkt20_hi": 17.0,
    "sw2_hi": 3.0,
    "kpl_sz_hi": 4.0,
    "dist3d_lo": 0.05, "dist3d_hi": 0.15,
    "mkt10_dt_lo": 8.0, "mkt10_dt_hi": 28.0,
    "lasa_lo": 10.0, "lasa_hi": 25.0,
    "fseal_lo": 1330.0, "fseal_hi": 1455.0,
}


PILLAR_MAP: dict[str, list[str]] = {
    "P1_chip_seal": ["c01_seal_nonfake", "c02_shake_low", "c03_rturn_active", "c04_lock_top10"],
    "P2_liq_gene": ["c05_zt60_gene", "c06_amt_active", "c07_rfm_moderate", "c08_ret20_calm"],
    "P3_open_div": ["c09_open_sweet", "c10_no_yz20_0925", "c11_d1_body", "c12_not_monday"],
    "P4_mkt_ecology": ["c13_mkt10_warm", "c14_mkt20_calm", "c15_sw2_mainline", "c16_kpl_plate"],
    "P5_risk_demine": ["c17_dist3d30_safe", "c18_mkt10_dt_calm", "c19_lhb_balance", "c20_no_tail_seal"],
}


def compute_20f_clues(df: pd.DataFrame, params: dict[str, float] | None = None, mode: str = "pwl") -> pd.DataFrame:
    """Compute 20 prior-signed physical/behavioral clues (each in [0,1], equal weight)."""
    p = dict(DEFAULT_20F_PARAMS)
    if params:
        p.update(params)

    seal = df["prev_seal_ratio"].to_numpy(float)
    low_r = df["prev_low_ret"].fillna(0.0).to_numpy(float)
    lock = df["prev_lock_top10_pct"].fillna(40.0).to_numpy(float)
    rturn = df["prev_turn_pct"].fillna(15.0).to_numpy(float) / np.clip(1.0 - lock / 100.0, 0.05, 1.0)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    amt = df["prev_amt_yi"].fillna(0.0).to_numpy(float)
    rfm = df["prev_real_free_mcap_yi"].to_numpy(float)
    ret20 = df["prev_ret_20d"].fillna(0.25).to_numpy(float)
    op = df["open_ret"].to_numpy(float)
    yz20 = df["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    d1_body = (df["prev_close"].to_numpy(float) / np.maximum(df["prev_open"].to_numpy(float), 1e-6)) - 1.0
    is_mon = df["is_monday"].fillna(0.0).to_numpy(float)
    mkt10 = df["prev_mkt10_zt"].fillna(50.0).to_numpy(float)
    mkt20 = df["prev_mkt20_zt"].fillna(8.0).to_numpy(float)
    sw2_zt = df["sw2_zt_1d"].fillna(0.0).to_numpy(float)
    kpl_sz = df["kpl_plate_sz"].fillna(0.0).to_numpy(float)
    dist3d = df["prev_dist_3d30"].fillna(0.15).to_numpy(float)
    mkt10_dt = df["prev_mkt10_dt"].fillna(10.0).to_numpy(float)
    inst_1d = df["prev_lhb_inst_net_1d_yi"].fillna(0.0).to_numpy(float)
    lasa = df["prev_lhb_lasa_buy_pct"].fillna(0.0).to_numpy(float)
    fseal = df["prev_first_seal_hhmm"].to_numpy(float)

    out = pd.DataFrame(index=df.index)
    if mode == "pwl":
        out["c01_seal_nonfake"] = np.where(np.isfinite(seal), 1.0 - pwl(seal, p["seal_lo"], p["seal_hi"]), 0.5)
        out["c02_shake_low"] = 1.0 - pwl(low_r, -0.05, p["low_ret_cap"])
        out["c03_rturn_active"] = pwl(rturn, p["rturn_lo"], p["rturn_hi"])
        out["c04_lock_top10"] = pwl(lock, p["lock_lo"], p["lock_hi"])

        out["c05_zt60_gene"] = pwl(zt60, p["zt60_lo"], p["zt60_hi"])
        out["c06_amt_active"] = pwl(amt, p["amt_lo"], p["amt_hi"])
        out["c07_rfm_moderate"] = np.where(np.isfinite(rfm), 1.0 - pwl(rfm, p["rfm_lo"], p["rfm_hi"]), 0.5)
        out["c08_ret20_calm"] = 1.0 - pwl(ret20, p["ret20_lo"], p["ret20_hi"])

        out["c09_open_sweet"] = pwl_bell(op, p["open_sweet_lo"], p["open_sweet_hi"], pad=p["open_pad"])
        out["c10_no_yz20_0925"] = 1.0 - pwl(yz20, 0.0, p["yz20_cap"])
        out["c11_d1_body"] = pwl(d1_body, p["d1_body_lo"], p["d1_body_hi"])
        out["c12_not_monday"] = 1.0 - is_mon

        out["c13_mkt10_warm"] = pwl(mkt10, p["mkt10_lo"], p["mkt10_hi"])
        out["c14_mkt20_calm"] = 1.0 - pwl(mkt20, p["mkt20_lo"], p["mkt20_hi"])
        out["c15_sw2_mainline"] = pwl(sw2_zt, 0.0, p["sw2_hi"])
        out["c16_kpl_plate"] = pwl(kpl_sz, 1.0, p["kpl_sz_hi"])

        out["c17_dist3d30_safe"] = pwl(dist3d, p["dist3d_lo"], p["dist3d_hi"])
        out["c18_mkt10_dt_calm"] = 1.0 - pwl(mkt10_dt, p["mkt10_dt_lo"], p["mkt10_dt_hi"])
        out["c19_lhb_balance"] = np.clip(0.5 + 0.5 * (inst_1d > 0.0).astype(float) - 0.5 * pwl(lasa, p["lasa_lo"], p["lasa_hi"]), 0.0, 1.0)
        out["c20_no_tail_seal"] = np.where(np.isfinite(fseal), 1.0 - pwl(fseal, p["fseal_lo"], p["fseal_hi"]), 0.5)
    else:
        # Pure binary +1 equal-weight version
        out["c01_seal_nonfake"] = np.where(np.isfinite(seal), (seal < 0.10).astype(float), 0.0)
        out["c02_shake_low"] = (low_r <= 0.0).astype(float)
        out["c03_rturn_active"] = (rturn >= 20.0).astype(float)
        out["c04_lock_top10"] = (lock >= 40.0).astype(float)

        out["c05_zt60_gene"] = (zt60 >= 2.0).astype(float)
        out["c06_amt_active"] = (amt >= 3.0).astype(float)
        out["c07_rfm_moderate"] = np.where(np.isfinite(rfm), (rfm <= 30.0).astype(float), 0.0)
        out["c08_ret20_calm"] = (ret20 <= 0.35).astype(float)

        out["c09_open_sweet"] = ((op >= -0.070) & (op < -0.030)).astype(float)
        out["c10_no_yz20_0925"] = (yz20 == 0).astype(float)
        out["c11_d1_body"] = (d1_body >= 0.10).astype(float)
        out["c12_not_monday"] = (is_mon == 0).astype(float)

        out["c13_mkt10_warm"] = (mkt10 > 55.0).astype(float)
        out["c14_mkt20_calm"] = (mkt20 < 16.0).astype(float)
        out["c15_sw2_mainline"] = (sw2_zt >= 2.0).astype(float)
        out["c16_kpl_plate"] = (kpl_sz >= 2.0).astype(float)

        out["c17_dist3d30_safe"] = (dist3d >= 0.10).astype(float)
        out["c18_mkt10_dt_calm"] = (mkt10_dt <= 15.0).astype(float)
        out["c19_lhb_balance"] = ((inst_1d > 0.0) & (lasa < 15.0)).astype(float)
        out["c20_no_tail_seal"] = np.where(np.isfinite(fseal), (fseal < 1430.0).astype(float), 0.0)

    for pil, cols in PILLAR_MAP.items():
        out[pil] = out[cols].sum(axis=1)
    out["score_20f"] = out[[c for cols in PILLAR_MAP.values() for c in cols]].sum(axis=1)
    return out


def main() -> None:
    t0 = time.time()
    u_tr = pickle.load(open(rr.D20_DIR / "_cache/universe_trunc2024.pkl", "rb"))
    cal, c300 = u_tr["cal_dates"], u_tr["csi300_ret"]
    el = u_tr["elig"]
    cl = el[el["non_yizi_prev"]].copy().reset_index(drop=True)
    assert cl["dt"].max() <= "2024-12-31", "VAULT LEAK!"
    raw12 = cl[cl["prev_streak"] == 1].copy()

    print("[Task 2 DEV] Screening 20 prior-signed clues strictly on IS (21-23) & VAL (24)...", flush=True)
    # Diagnostic on [-8%, -2%) pool
    pool_m8_m2 = (cl["prev_streak"] == 1) & (cl["open_ret"] >= -0.080) & (cl["open_ret"] < -0.020)
    sub_dev = cl[pool_m8_m2].copy().reset_index(drop=True)
    clues_pwl = compute_20f_clues(sub_dev, mode="pwl")
    clues_bin = compute_20f_clues(sub_dev, mode="bin")

    m_is = (sub_dev["dt"] <= "2023-12-31").to_numpy()
    m_val = (sub_dev["dt"] >= "2024-01-01").to_numpy()
    y = sub_dev["simp_ret_030"].to_numpy(float)

    clue_diag = []
    for pil, cols in PILLAR_MAP.items():
        for col in cols:
            v_b = clues_bin[col].to_numpy(float)
            v_p = clues_pwl[col].to_numpy(float)
            sp_is = float((y[m_is & (v_b > 0.5)].mean() - y[m_is & (v_b <= 0.5)].mean()) * 100.0) if ((m_is & (v_b > 0.5)).sum() >= 10 and (m_is & (v_b <= 0.5)).sum() >= 10) else None
            sp_val = float((y[m_val & (v_b > 0.5)].mean() - y[m_val & (v_b <= 0.5)].mean()) * 100.0) if ((m_val & (v_b > 0.5)).sum() >= 5 and (m_val & (v_b <= 0.5)).sum() >= 5) else None
            r_is = float(pd.Series(v_p[m_is]).corr(pd.Series(y[m_is]), method="spearman"))
            r_val = float(pd.Series(v_p[m_val]).corr(pd.Series(y[m_val]), method="spearman"))
            clue_diag.append({"pillar": pil, "clue": col, "is_sp_pp": round(sp_is, 2) if sp_is is not None else None, "val_sp_pp": round(sp_val, 2) if sp_val is not None else None, "is_rho": round(r_is, 3), "val_rho": round(r_val, 3)})
            print(f"  {pil:15s} {col:18s} | IS_sp={str(clue_diag[-1]['is_sp_pp']):>6s}pp rho={r_is:+.3f} | VAL_sp={str(clue_diag[-1]['val_sp_pp']):>6s}pp rho={r_val:+.3f}", flush=True)

    # Evaluate candidate thresholds on DEV (IS_21_23 + VAL_2024) for BOTH pwl & binary and BOTH [-8,-2) & [-7,-3)
    print("\n[Task 2 DEV] Grid on IS (21-23) & VAL (24) — Equal-Weight 20F Ensemble:", flush=True)
    all_pwl = compute_20f_clues(cl, mode="pwl")
    all_bin = compute_20f_clues(cl, mode="bin")
    dev_grid = []
    for pool_lbl, op_lo, op_hi in [("[-8,-2)", -0.080, -0.020), ("[-7,-3)", -0.070, -0.030)]:
        pm = (cl["prev_streak"] == 1).to_numpy() & (cl["open_ret"].to_numpy() >= op_lo) & (cl["open_ret"].to_numpy() < op_hi)
        for m_lbl, df_sc, thrs in [
            ("PWL20", all_pwl, [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0]),
            ("BIN20", all_bin, [9.0, 10.0, 11.0, 12.0, 13.0]),
        ]:
            sc_v = df_sc["score_20f"].to_numpy(float)
            for thr in thrs:
                msk = pm & (sc_v >= thr)
                if msk.sum() < 20:
                    continue
                r = aud.eval_frozen_model(f"{m_lbl}_{pool_lbl}>={thr}", cl, msk, sc_v, raw12, cal, c300, 20, exit_prefix="simp")
                s_is = r["r30"]["slot"]["IS_21_23"]
                s_va = r["r30"]["slot"]["VAL_2024"]
                s_24 = r["r30"]["slot"]["IS_21_24"]
                e_24 = r["r30"]["daily_ew"]["IS_21_24"]
                s_80 = r["r80"]["slot"]["IS_21_24"]
                rec = {
                    "name": f"{m_lbl}_{pool_lbl}_ge{thr}",
                    "mode": m_lbl.lower()[:3], "pool": pool_lbl, "op_lo": op_lo, "op_hi": op_hi, "thr": thr,
                    "n_pool": r["n_pool"], "n_slot": r["n_slot"],
                    "is_m": s_is["mean_pct"], "is_ex3": s_is["ex3_mean_pct"],
                    "val_m": s_va["mean_pct"], "val_ex3": s_va["ex3_mean_pct"],
                    "is24_m": s_24["mean_pct"], "is24_ex3": s_24["ex3_mean_pct"], "is24_nav": s_24["nav"], "is24_mdd": s_24["mdd_pct"],
                    "ew24_m": e_24["mean_pct"], "s80_24": s_80["mean_pct"],
                }
                dev_grid.append(rec)
                print(
                    f"  {rec['name']:24s} | pool={rec['n_pool']:3d} sl={rec['n_slot']:3d} | "
                    f"IS21-23={rec['is_m']:+5.2f}%(ex3={rec['is_ex3']:+5.2f}) | VAL24={rec['val_m']:+5.2f}%(ex3={rec['val_ex3']:+5.2f}) | "
                    f"21-24={rec['is24_m']:+5.2f}%(nav={rec['is24_nav']:6.2f}x,mdd={rec['is24_mdd']:4.1f}%) ew={rec['ew24_m']:+5.2f}% 80b={rec['s80_24']:+5.2f}%",
                    flush=True,
                )

    # Check IS+VAL monotonicity across score bins
    for pool_lbl, op_lo, op_hi in [("[-8,-2)", -0.080, -0.020), ("[-7,-3)", -0.070, -0.030)]:
        pm = (cl["prev_streak"] == 1) & (cl["open_ret"] >= op_lo) & (cl["open_ret"] < op_hi)
        sub_m = cl[pm].copy()
        sub_m["sc_pwl"] = all_pwl.loc[pm, "score_20f"]
        sub_m["sc_bin"] = all_bin.loc[pm, "score_20f"]
        cl_pwl = met.eval_threshold_cliff(sub_m, "sc_pwl", [9.0, 10.0, 11.0, 12.0, 13.0], 11.5)
        cl_bin = met.eval_threshold_cliff(sub_m, "sc_bin", [8.0, 9.0, 10.0, 11.0, 12.0, 13.0], 11.0)
        print(f"\n  [DEV Monotonicity {pool_lbl}] PWL20 Sp={cl_pwl['spearman']} max_cliff={cl_pwl['max_cum_step_pp']}pp | BIN20 Sp={cl_bin['spearman']} max_cliff={cl_bin['max_cum_step_pp']}pp", flush=True)

    # Freeze selection strictly from DEV (IS+VAL): choose primary PWL20 on [-8,-2) >= 11.5 AND runner-up BIN20 on [-8,-2) >= 11, plus [-7,-3) >= 11.5 check
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "clue_diagnostics_dev": clue_diag,
        "dev_grid": dev_grid,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "task2_dev_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Task 2 DEV DONE in {time.time() - t0:.1f}s] Saved task2_dev_results.json", flush=True)


if __name__ == "__main__":
    main()
