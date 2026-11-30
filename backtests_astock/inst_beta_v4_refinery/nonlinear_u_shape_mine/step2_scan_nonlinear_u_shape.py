#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_scan_nonlinear_u_shape.py
Scans all 400+ continuous PIT factors (cached steel `.npy` + raw PV/Val/Margin/Fund/3Stmt/Sector/Heat_t1/Alt)
across 3 scenarios (`ALL_MKT`, `POLICY_BOTTOM`, `MAINLINE_ROTATION`) and 2 horizons (`H=10d`, `H=20d`).
Strictly determines `shape_class`, `mu_IS*`, `q_lo_IS`, `q_hi_IS`, `best_lin_sign`, and `best_transform`
ONLY from `IS` (`<= 2023-12-31`), then double-blind evaluates on `OOS (2024-2026)` and `OOS (2025-2026)`
plus `mu_IS* +- 0.10` sensitivity checks.
Outputs `u_shape_nonlinear_gems.csv` and `scan_summary.json`.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from u_common import (
    CACHE_BANK_DIR,
    MINE_DIR,
    S1_CACHES,
    S2_CACHES,
    apply_transform,
    check_mem,
    cs_rank_pct,
    eval_oos_decile_profile,
    eval_signal_metrics,
    fit_is_nonlinear,
)


def _discover_factors(eval_ev_indices: np.ndarray, union_dates: np.ndarray, eval_pool: np.ndarray) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()

    # 1. Local raw continuous feature banks
    for man_name in ("_manifest_bank_a1.json", "_manifest_bank_a2.json", "_manifest_bank_b.json"):
        mp = CACHE_BANK_DIR / man_name
        if not mp.exists():
            continue
        man = json.loads(mp.read_text(encoding="utf-8"))
        for fn, info in man.items():
            fp = CACHE_BANK_DIR / f"{fn}.npy"
            if fn not in seen and fp.exists():
                seen.add(fn)
                items.append({
                    "name": fn,
                    "path": str(fp),
                    "kind": "slice",
                    "source": info.get("source", man_name),
                    "group": info.get("group", "Raw"),
                    "era_scope": info.get("era_scope", "10y_full"),
                })

    # 2. Cached S1 / S2 Steel `.npy` matrices (mmap_mode="r" sliced on demand)
    pre21_u = union_dates < "2021-01-01"
    for src_tag, cdir in S1_CACHES + S2_CACHES:
        mp = cdir / "_meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        for fn in meta.get("factors", []):
            if fn in seen:
                continue
            fp = cdir / f"{fn}.npy"
            if not fp.exists():
                continue
            mm = np.load(fp, mmap_mode="r")
            sl_pre21 = mm[eval_ev_indices[pre21_u]]
            pre_fin = float(np.isfinite(sl_pre21).sum()) / max(1, int(eval_pool[pre21_u].sum()))
            era = "2021_plus_only" if pre_fin < 0.05 else "10y_full"
            del mm, sl_pre21
            seen.add(fn)
            items.append({
                "name": fn,
                "path": str(fp),
                "kind": "full_mmap",
                "source": src_tag,
                "group": f"Steel_{src_tag}",
                "era_scope": era,
            })

    return items


def main() -> None:
    t0 = time.time()
    base = np.load(MINE_DIR / "eval_base.npz")
    union_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_ev_indices = base["eval_ev_indices"]
    trad_amt20_slice = base["trad_amt20_slice"]
    eval_pool = base["eval_pool"]

    scenarios = {
        "ALL_MKT": base["mask_all_mkt"],
        "POLICY_BOTTOM": base["mask_policy_bottom"],
        "MAINLINE_ROTATION": base["mask_mainline_rot"],
    }
    ret_mats = {
        10: (base["ex_cs_10"], base["fwd_net_10"]),
        20: (base["ex_cs_20"], base["fwd_net_20"]),
    }

    factors = _discover_factors(eval_ev_indices, union_dates, eval_pool)
    print(f"[Step2] Discovered {len(factors)} unique candidate factors to scan across 3 scenes x 2 horizons...", flush=True)

    rows: list[dict] = []
    for idx, item in enumerate(factors):
        fn = item["name"]
        era = item["era_scope"]
        if item["kind"] == "slice":
            raw_mat = np.load(item["path"])
        else:
            mm = np.load(item["path"], mmap_mode="r")
            raw_mat = np.array(mm[eval_ev_indices], dtype=np.float32, copy=True)
            del mm

        # Pure <= T causal rank
        r_mat = cs_rank_pct(raw_mat, trad_amt20_slice, min_n=30)

        for sc_name, sc_mask in scenarios.items():
            if era == "2021_plus_only":
                is_mask = sc_mask & (union_dates >= "2021-01-01") & (union_dates <= "2023-12-31")
            else:
                is_mask = sc_mask & (union_dates <= "2023-12-31")
            oos24_mask = sc_mask & (union_dates >= "2024-01-01")
            oos25_mask = sc_mask & (union_dates >= "2025-01-01")

            for H in (10, 20):
                ex_mat, raw_net_mat = ret_mats[H]
                nw_lag = 3 if sc_name != "ALL_MKT" else (2 if H == 10 else 4)
                fit = fit_is_nonlinear(raw_mat, r_mat, ex_mat, eval_pool, is_mask, nw_lag=nw_lag, min_n=50)
                if not fit.get("valid", False):
                    rows.append({
                        "factor": fn, "source": item["source"], "group": item["group"], "era_scope": era,
                        "scene": sc_name, "horizon": H, "shape_class": "INVALID",
                        "verdict": "INVALID", "reason": fit.get("reason", "na"),
                    })
                    continue

                sc_cls = fit["shape_class"]
                mu_is = fit["mu_IS"]
                q_lo = fit["q_lo_IS"]
                q_hi = fit["q_hi_IS"]
                lin_sign = fit["best_lin_sign"]

                # Evaluate Linear Baseline (best IS orientation)
                sig_lin = apply_transform(r_mat, "linear", mu_is, q_lo, q_hi, lin_sign=lin_sign)
                m_is_lin = eval_signal_metrics(sig_lin, ex_mat, raw_net_mat, eval_pool, is_mask)
                m_24_lin = eval_signal_metrics(sig_lin, ex_mat, raw_net_mat, eval_pool, oos24_mask)
                m_25_lin = eval_signal_metrics(sig_lin, ex_mat, raw_net_mat, eval_pool, oos25_mask)
                del sig_lin

                rec = {
                    "factor": fn,
                    "source": item["source"],
                    "group": item["group"],
                    "era_scope": era,
                    "scene": sc_name,
                    "horizon": H,
                    "shape_class": sc_cls,
                    "n_is_dates": fit["n_is_dates"],
                    "n_pop_deciles": fit["n_pop_deciles"],
                    "avg_n_uniq": round(fit.get("avg_n_uniq", 0.0), 1),
                    "is_beta1": round(fit["beta1"], 5) if np.isfinite(fit["beta1"]) else np.nan,
                    "is_t_beta1": round(fit["t_beta1"], 2) if np.isfinite(fit["t_beta1"]) else np.nan,
                    "is_beta2": round(fit["beta2"], 5) if np.isfinite(fit["beta2"]) else np.nan,
                    "is_t_beta2": round(fit["t_beta2"], 2) if np.isfinite(fit["t_beta2"]) else np.nan,
                    "mu_IS": mu_is,
                    "q_lo_IS": q_lo,
                    "q_hi_IS": q_hi,
                    "best_lin_sign": lin_sign,
                    "is_lin_ic": m_is_lin["rank_ic"],
                    "is_lin_icir": m_is_lin["icir"],
                    "is_lin_t10_ex": m_is_lin["top10_ex_pct"],
                    "oos24_lin_ic": m_24_lin["rank_ic"],
                    "oos24_lin_icir": m_24_lin["icir"],
                    "oos24_lin_t10_ex": m_24_lin["top10_ex_pct"],
                    "oos24_lin_t10_wr": m_24_lin["top10_wr_ex_pct"],
                    "oos25_lin_ic": m_25_lin["rank_ic"],
                    "oos25_lin_t10_ex": m_25_lin["top10_ex_pct"],
                    "oos25_lin_t10_wr": m_25_lin["top10_wr_ex_pct"],
                }

                # Record IS D1..D10 in compact %
                prof_is = fit["prof_is"]
                for dk in range(10):
                    rec[f"is_D{dk+1}_pct"] = round(float(prof_is[dk]) * 100.0, 3) if np.isfinite(prof_is[dk]) else np.nan

                if sc_cls in ("INVERTED_U", "POSITIVE_U"):
                    sym_kind = "bell" if sc_cls == "INVERTED_U" else "u"
                    sz_kind = "sweet_zone_inv" if sc_cls == "INVERTED_U" else "sweet_zone_u"

                    sig_sym = apply_transform(r_mat, sym_kind, mu_is, q_lo, q_hi)
                    m_is_sym = eval_signal_metrics(sig_sym, ex_mat, raw_net_mat, eval_pool, is_mask)
                    m_24_sym = eval_signal_metrics(sig_sym, ex_mat, raw_net_mat, eval_pool, oos24_mask)
                    m_25_sym = eval_signal_metrics(sig_sym, ex_mat, raw_net_mat, eval_pool, oos25_mask)
                    del sig_sym

                    sig_sz = apply_transform(r_mat, sz_kind, mu_is, q_lo, q_hi)
                    m_is_sz = eval_signal_metrics(sig_sz, ex_mat, raw_net_mat, eval_pool, is_mask)
                    m_24_sz = eval_signal_metrics(sig_sz, ex_mat, raw_net_mat, eval_pool, oos24_mask)
                    m_25_sz = eval_signal_metrics(sig_sz, ex_mat, raw_net_mat, eval_pool, oos25_mask)
                    del sig_sz

                    # Transform selection strictly by IS Rank IC (zero OOS peeking!)
                    if (m_is_sz["rank_ic"] or -9) > (m_is_sym["rank_ic"] or -9):
                        best_tf = sz_kind
                        m_is_f, m_24_f, m_25_f = m_is_sz, m_24_sz, m_25_sz
                    else:
                        best_tf = sym_kind
                        m_is_f, m_24_f, m_25_f = m_is_sym, m_24_sym, m_25_sym

                    # Sensitivity +- 0.10 around mu_IS* on OOS 2024-2026
                    mu_lo = round(max(0.15, mu_is - 0.10), 2)
                    mu_hi = round(min(0.85, mu_is + 0.10), 2)
                    sig_sm = apply_transform(r_mat, sym_kind, mu_lo, q_lo, q_hi)
                    m_24_sm = eval_signal_metrics(sig_sm, ex_mat, raw_net_mat, eval_pool, oos24_mask)
                    del sig_sm
                    sig_sp = apply_transform(r_mat, sym_kind, mu_hi, q_lo, q_hi)
                    m_24_sp = eval_signal_metrics(sig_sp, ex_mat, raw_net_mat, eval_pool, oos24_mask)
                    del sig_sp

                    # OOS decile & quadratic diagnostic
                    prof_24, b2_24, tb2_24 = eval_oos_decile_profile(r_mat, ex_mat, eval_pool, oos24_mask)

                    oos24_ic_lift = round(float(m_24_f["rank_ic"] - m_24_lin["rank_ic"]), 5) if np.isfinite(m_24_f["rank_ic"]) and np.isfinite(m_24_lin["rank_ic"]) else np.nan
                    oos24_t10_lift = round(float(m_24_f["top10_ex_pct"] - m_24_lin["top10_ex_pct"]), 3) if np.isfinite(m_24_f["top10_ex_pct"]) and np.isfinite(m_24_lin["top10_ex_pct"]) else np.nan
                    oos25_ic_lift = round(float(m_25_f["rank_ic"] - m_25_lin["rank_ic"]), 5) if np.isfinite(m_25_f["rank_ic"]) and np.isfinite(m_25_lin["rank_ic"]) else np.nan
                    oos25_t10_lift = round(float(m_25_f["top10_ex_pct"] - m_25_lin["top10_ex_pct"]), 3) if np.isfinite(m_25_f["top10_ex_pct"]) and np.isfinite(m_25_lin["top10_ex_pct"]) else np.nan

                    sens_ok = (
                        np.isfinite(m_24_sm["rank_ic"]) and m_24_sm["rank_ic"] > 0.0
                        and np.isfinite(m_24_sm["top10_ex_pct"]) and m_24_sm["top10_ex_pct"] > 0.0
                        and np.isfinite(m_24_sp["rank_ic"]) and m_24_sp["rank_ic"] > 0.0
                        and np.isfinite(m_24_sp["top10_ex_pct"]) and m_24_sp["top10_ex_pct"] > 0.0
                    )
                    b2_sign_ok = (np.isfinite(b2_24) and ((sc_cls == "INVERTED_U" and b2_24 < 0.0) or (sc_cls == "POSITIVE_U" and b2_24 > 0.0)))
                    oos_pos_ok = (
                        np.isfinite(m_24_f["rank_ic"]) and m_24_f["rank_ic"] > 0.0
                        and np.isfinite(m_24_f["top10_ex_pct"]) and m_24_f["top10_ex_pct"] > 0.0
                        and np.isfinite(m_25_f["rank_ic"]) and m_25_f["rank_ic"] > 0.0
                        and np.isfinite(m_25_f["top10_ex_pct"]) and m_25_f["top10_ex_pct"] > 0.0
                    )
                    lift_ok = (
                        np.isfinite(oos24_ic_lift) and oos24_ic_lift >= 0.005
                        and np.isfinite(oos24_t10_lift) and oos24_t10_lift > 0.0
                        and np.isfinite(oos25_ic_lift) and oos25_ic_lift > 0.0
                        and np.isfinite(oos25_t10_lift) and oos25_t10_lift > 0.0
                    )

                    if oos_pos_ok and lift_ok and sens_ok and b2_sign_ok and (m_is_f["rank_ic"] > 0) and (m_is_f["top10_ex_pct"] > 0):
                        verdict = f"TRUE_{sc_cls}_GEM"
                    else:
                        verdict = "FALSIFIED_NONLINEAR"

                    lin_killed = bool(
                        np.isfinite(m_is_lin["rank_ic"]) and abs(m_is_lin["rank_ic"]) < 0.015
                        and np.isfinite(m_24_lin["rank_ic"]) and abs(m_24_lin["rank_ic"]) < 0.015
                    )

                    rec.update({
                        "best_transform": best_tf,
                        "verdict": verdict,
                        "is_linear_killed_rescue": lin_killed and verdict.startswith("TRUE_"),
                        "is_fold_ic": m_is_f["rank_ic"],
                        "is_fold_icir": m_is_f["icir"],
                        "is_fold_t10_ex": m_is_f["top10_ex_pct"],
                        "oos24_fold_ic": m_24_f["rank_ic"],
                        "oos24_fold_icir": m_24_f["icir"],
                        "oos24_fold_t10_ex": m_24_f["top10_ex_pct"],
                        "oos24_fold_t10_raw": m_24_f["top10_raw_pct"],
                        "oos24_fold_t10_wr": m_24_f["top10_wr_ex_pct"],
                        "oos25_fold_ic": m_25_f["rank_ic"],
                        "oos25_fold_icir": m_25_f["icir"],
                        "oos25_fold_t10_ex": m_25_f["top10_ex_pct"],
                        "oos25_fold_t10_wr": m_25_f["top10_wr_ex_pct"],
                        "oos24_sym_ic": m_24_sym["rank_ic"],
                        "oos24_sym_t10_ex": m_24_sym["top10_ex_pct"],
                        "oos24_sz_ic": m_24_sz["rank_ic"],
                        "oos24_sz_t10_ex": m_24_sz["top10_ex_pct"],
                        "oos24_ic_lift": oos24_ic_lift,
                        "oos24_t10_lift": oos24_t10_lift,
                        "oos25_ic_lift": oos25_ic_lift,
                        "oos25_t10_lift": oos25_t10_lift,
                        "oos24_sens_minus_ic": m_24_sm["rank_ic"],
                        "oos24_sens_minus_t10": m_24_sm["top10_ex_pct"],
                        "oos24_sens_plus_ic": m_24_sp["rank_ic"],
                        "oos24_sens_plus_t10": m_24_sp["top10_ex_pct"],
                        "sens_pm10_pass": sens_ok,
                        "oos24_beta2": round(b2_24, 5) if np.isfinite(b2_24) else np.nan,
                        "oos24_t_beta2": round(tb2_24, 2) if np.isfinite(tb2_24) else np.nan,
                        "oos24_beta2_same_sign": b2_sign_ok,
                    })
                    for dk in range(10):
                        rec[f"oos24_D{dk+1}_pct"] = round(float(prof_24[dk]) * 100.0, 3) if np.isfinite(prof_24[dk]) else np.nan
                else:
                    # Also probe centered bell at 0.55 on IS/OOS just for diagnostic comparison
                    rec.update({
                        "best_transform": "none",
                        "verdict": sc_cls,
                        "is_linear_killed_rescue": False,
                        "oos24_ic_lift": 0.0,
                        "oos24_t10_lift": 0.0,
                        "oos25_ic_lift": 0.0,
                        "oos25_t10_lift": 0.0,
                    })

                rows.append(rec)

        del raw_mat, r_mat
        if (idx + 1) % 25 == 0:
            gc.collect()
            print(f"[Step2] Progress {idx+1}/{len(factors)} factors | elapsed={time.time()-t0:.1f}s | RSS={check_mem(f'scan_{idx+1}'):.1f} MB", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(MINE_DIR / "u_shape_nonlinear_gems.csv", index=False)

    gems = df_out[df_out["verdict"].isin(["TRUE_INVERTED_U_GEM", "TRUE_POSITIVE_U_GEM"])]
    summary = {
        "total_unique_factors_scanned": len(factors),
        "total_factor_scene_horizon_evals": len(df_out),
        "by_verdict": df_out["verdict"].value_counts().to_dict(),
        "true_gems_rows": int(len(gems)),
        "true_gems_unique_factors": int(gems["factor"].nunique()) if len(gems) else 0,
        "true_gems_by_scene": gems["scene"].value_counts().to_dict() if len(gems) else {},
        "linear_killed_rescued_rows": int(gems["is_linear_killed_rescue"].sum()) if len(gems) else 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (MINE_DIR / "scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("step2_complete")
    print("[Step2 DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
