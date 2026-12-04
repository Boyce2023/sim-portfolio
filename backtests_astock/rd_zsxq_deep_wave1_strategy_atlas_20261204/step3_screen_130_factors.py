#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_screen_130_factors.py — Bidirectional 2025 DEV vs 2026 BLIND OOS screening of 130 ZSXQ factors across all S4 strategies."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _zsxq_factor_lib import FACTOR_META, FACTOR_NAMES  # noqa: E402
import _atlas_eval_lib as ev  # noqa: E402

FAM_MAP = {n: fam for n, fam, _ in FACTOR_META}
DESC_MAP = {n: desc for n, _, desc in FACTOR_META}


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 12 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return 0.0, 1.0
    r, p = stats.spearmanr(x[ok], y[ok])
    return (float(r) if np.isfinite(r) else 0.0), (float(p) if np.isfinite(p) else 1.0)


def _daily_ew_spread_and_t(
    df_ep: pd.DataFrame, mask_hi: np.ndarray, ret_col: str = "ret_030", min_paired_days: int = 8
) -> tuple[float, float, float, int, int, float, float]:
    """Return (spread_pp, t_stat, p_val, n_hi, n_lo, hi_ew_pct, lo_ew_pct)."""
    n_hi = int(mask_hi.sum())
    n_lo = int((~mask_hi).sum())
    if n_hi < 5 or n_lo < 5:
        return 0.0, 0.0, 1.0, n_hi, n_lo, 0.0, 0.0
    hi_day = df_ep.loc[mask_hi].groupby("dt")[ret_col].mean()
    lo_day = df_ep.loc[~mask_hi].groupby("dt")[ret_col].mean()
    hi_m = float(hi_day.mean() * 100.0) if len(hi_day) else 0.0
    lo_m = float(lo_day.mean() * 100.0) if len(lo_day) else 0.0
    common = hi_day.index.intersection(lo_day.index)
    if len(common) >= min_paired_days:
        diff = (hi_day.loc[common] - lo_day.loc[common]).to_numpy(np.float64) * 100.0
        sp = float(diff.mean())
        sd = float(diff.std(ddof=1))
        if sd > 1e-9:
            t_v, p_v = stats.ttest_1samp(diff, 0.0)
            return sp, float(t_v), float(p_v), n_hi, n_lo, hi_m, lo_m
        return sp, 0.0, 1.0, n_hi, n_lo, hi_m, lo_m
    # Unpaired fallback (for sparse wave datasets like fangong or small S4 ledgers)
    sp = hi_m - lo_m
    if len(hi_day) >= 3 and len(lo_day) >= 3:
        t_v, p_v = stats.ttest_ind(hi_day.to_numpy() * 100.0, lo_day.to_numpy() * 100.0, equal_var=False)
        return sp, (float(t_v) if np.isfinite(t_v) else 0.0), (float(p_v) if np.isfinite(p_v) else 1.0), n_hi, n_lo, hi_m, lo_m
    # Trade-level fallback if few days (e.g., fangong 2 waves in 2025)
    rh = df_ep.loc[mask_hi, ret_col].to_numpy(np.float64) * 100.0
    rl = df_ep.loc[~mask_hi, ret_col].to_numpy(np.float64) * 100.0
    t_v, p_v = stats.ttest_ind(rh, rl, equal_var=False)
    return float(rh.mean() - rl.mean()), (float(t_v) if np.isfinite(t_v) else 0.0), (float(p_v) if np.isfinite(p_v) else 1.0), n_hi, n_lo, float(rh.mean()), float(rl.mean())


def screen_dataset(
    sname: str,
    ds_obj: dict[str, Any],
    cal_dates: list[str],
    c300_ret: np.ndarray,
) -> pd.DataFrame:
    df = ds_obj["df"].copy()
    raw_day_030 = ds_obj["raw_day_030"]
    df = df.sort_values(["dt", "c6"], kind="mergesort").reset_index(drop=True)
    dev = df[df["dt"] <= "2025-12-31"].reset_index(drop=True)
    oos = df[df["dt"] >= "2026-01-01"].reset_index(drop=True)
    if len(dev) < 15 or len(oos) < 15:
        return pd.DataFrame()

    rows = []
    # Precompute daily ew returns for macro f7 factors
    dev_day_ew = dev.groupby("dt")["ret_030"].mean()
    oos_day_ew = oos.groupby("dt")["ret_030"].mean()
    dev_day_ew80 = dev.groupby("dt")["ret_080"].mean()
    oos_day_ew80 = oos.groupby("dt")["ret_080"].mean()

    for f in FACTOR_NAMES:
        is_macro = f.startswith("f7_")
        v_dev = dev[f].to_numpy(np.float64)
        v_oos = oos[f].to_numpy(np.float64)

        if is_macro:
            # Date-level evaluation using frozen DEV median cutoff
            f_dev_d = dev.groupby("dt")[f].first()
            f_oos_d = oos.groupby("dt")[f].first()
            cut = float(np.median(f_dev_d.to_numpy(np.float64)))
            mode_cut = "dev_med"
            ic_dev, p_ic_dev = _safe_spearman(f_dev_d.to_numpy(), dev_day_ew.reindex(f_dev_d.index).to_numpy())
            ic_oos, p_ic_oos = _safe_spearman(f_oos_d.to_numpy(), oos_day_ew.reindex(f_oos_d.index).to_numpy())

            m_hi_dev = dev[f].to_numpy(np.float64) >= cut
            m_hi_oos = oos[f].to_numpy(np.float64) >= cut
            # Strict fallback if equal
            if m_hi_dev.all() or (~m_hi_dev).all():
                m_hi_dev = dev[f].to_numpy(np.float64) > cut
                m_hi_oos = oos[f].to_numpy(np.float64) > cut
            sp_dev, t_dev, p_dev, nhi_d, nlo_d, hi_d, lo_d = _daily_ew_spread_and_t(dev, m_hi_dev, "ret_030", min_paired_days=9999)
            sp_oos, t_oos, p_oos, nhi_o, nlo_o, hi_o, lo_o = _daily_ew_spread_and_t(oos, m_hi_oos, "ret_030", min_paired_days=9999)
            sp_oos80, _, _, _, _, _, _ = _daily_ew_spread_and_t(oos, m_hi_oos, "ret_080", min_paired_days=9999)
            slot_oos_30 = None
            slot_oos_80 = None
            slot_oos_ex3 = None
            slot_oos_csi_ex = None
            slot_dev_30 = None
        else:
            # Determine frozen threshold in DEV_2025 ONLY (zero OOS leakage)
            nz_frac_pos = float((v_dev > 0).mean())
            if nz_frac_pos < 0.02:
                cut = float(np.quantile(v_dev, 0.70))
                mode_cut = "dev_q70_rare"
                m_hi_dev = v_dev > cut
                m_hi_oos = v_oos > cut
            elif nz_frac_pos <= 0.32:
                cut = 0.0
                mode_cut = "gt_0"
                m_hi_dev = v_dev > 0.0
                m_hi_oos = v_oos > 0.0
            else:
                cut = float(np.quantile(v_dev, 0.70))
                mode_cut = "dev_q70"
                m_hi_dev = v_dev >= cut
                m_hi_oos = v_oos >= cut

            ic_dev, p_ic_dev = _safe_spearman(v_dev, dev["ret_030"].to_numpy(np.float64))
            ic_oos, p_ic_oos = _safe_spearman(v_oos, oos["ret_030"].to_numpy(np.float64))

            sp_dev, t_dev, p_dev, nhi_d, nlo_d, hi_d, lo_d = _daily_ew_spread_and_t(dev, m_hi_dev, "ret_030")
            sp_oos, t_oos, p_oos, nhi_o, nlo_o, hi_o, lo_o = _daily_ew_spread_and_t(oos, m_hi_oos, "ret_030")
            sp_oos80, _, _, _, _, _, _ = _daily_ew_spread_and_t(oos, m_hi_oos, "ret_080")

            # Also evaluate Top-1 daily slot using DEV sign (only on pools with >= 2 candidates/day often & mtm_030 present)
            slot_dev_30 = None
            slot_oos_30 = None
            slot_oos_80 = None
            slot_oos_ex3 = None
            slot_oos_csi_ex = None
            if ("mtm_030" in df.columns) and (len(df) >= 200) and (sname.startswith("raw_") or sname == "pwl20_elig_ab"):
                dev_dir = 1.0 if (sp_dev if abs(sp_dev) > 1e-6 else ic_dev) >= 0 else -1.0
                df_tmp = df[["dt", "c6", "exit_date", "exit_hhmm", "ret_030", "ret_080", "mtm_030", "mtm_080", "prev_stk_amt_mkt_bps"]].copy()
                df_tmp["_s"] = df[f].to_numpy(np.float64) * dev_dir
                sl = ev.select_single_slot(df_tmp, "_s", "prev_stk_amt_mkt_bps", ascending=False)
                res30 = ev.eval_dual_epochs(df_tmp, sl, raw_day_030, cal_dates, c300_ret, "ret_030", "mtm_030")
                res80 = ev.eval_dual_epochs(df_tmp, sl, ds_obj["raw_day_080"], cal_dates, c300_ret, "ret_080", "mtm_080")
                slot_dev_30 = res30["slot"]["DEV_2025"]["mean_pct"]
                slot_oos_30 = res30["slot"]["OOS_2026"]["mean_pct"]
                slot_oos_80 = res80["slot"]["OOS_2026"]["mean_pct"]
                slot_oos_ex3 = res30["slot"]["OOS_2026"]["ex3_pct"]
                slot_oos_csi_ex = res30["slot"]["OOS_2026"]["excess_pp"]

        same_sign_ew = (sp_dev * sp_oos > 0) and (abs(sp_dev) >= 0.05) and (abs(sp_oos) >= 0.05)
        same_sign_ic = (ic_dev * ic_oos > 0) and (abs(ic_dev) > 1e-4) and (abs(ic_oos) > 1e-4)
        survive_sign = bool(same_sign_ew and (abs(sp_dev) >= 0.25) and (abs(sp_oos) >= 0.25) and (nhi_d >= 10) and (nhi_o >= 10))
        survive_strict = bool(same_sign_ew and (abs(sp_dev) >= 0.30) and (abs(sp_oos) >= 0.30) and (abs(t_dev) >= 1.5) and (abs(t_oos) >= 1.5) and (nhi_d >= 15) and (nhi_o >= 15))

        rows.append({
            "strategy": sname,
            "factor": f,
            "family": FAM_MAP[f],
            "desc": DESC_MAP[f],
            "cut_mode": mode_cut,
            "cut_val_dev": round(cut, 4),
            "n_dev_hi": nhi_d, "n_dev_lo": nlo_d,
            "n_oos_hi": nhi_o, "n_oos_lo": nlo_o,
            "dev_hi_ew_pct": round(hi_d, 3), "dev_lo_ew_pct": round(lo_d, 3),
            "oos_hi_ew_pct": round(hi_o, 3), "oos_lo_ew_pct": round(lo_o, 3),
            "spread_dev_ew_pp": round(sp_dev, 3),
            "spread_oos_ew_pp": round(sp_oos, 3),
            "spread_oos_ew80_pp": round(sp_oos80, 3),
            "t_dev": round(t_dev, 3), "p_dev": float(p_dev),
            "t_oos": round(t_oos, 3), "p_oos": float(p_oos),
            "ic_dev": round(ic_dev, 4), "p_ic_dev": float(p_ic_dev),
            "ic_oos": round(ic_oos, 4), "p_ic_oos": float(p_ic_oos),
            "same_sign_ew": same_sign_ew,
            "same_sign_ic": same_sign_ic,
            "survive_sign": survive_sign,
            "survive_strict": survive_strict,
            "slot_dev_30_pct": slot_dev_30,
            "slot_oos_30_pct": slot_oos_30,
            "slot_oos_80_pct": slot_oos_80,
            "slot_oos_ex3_pct": slot_oos_ex3,
            "slot_oos_csi300_ex_pp": slot_oos_csi_ex,
        })

    res_df = pd.DataFrame(rows)
    res_df["q_dev"] = ev.bh_fdr(res_df["p_dev"].to_numpy())
    res_df["q_oos"] = ev.bh_fdr(res_df["p_oos"].to_numpy())
    res_df["q_ic_dev"] = ev.bh_fdr(res_df["p_ic_dev"].to_numpy())
    res_df["q_ic_oos"] = ev.bh_fdr(res_df["p_ic_oos"].to_numpy())
    res_df["survive_fdr10"] = (
        res_df["same_sign_ew"] & (res_df["q_dev"] <= 0.10) & (res_df["q_oos"] <= 0.10)
    ) | (
        res_df["same_sign_ic"] & (res_df["q_ic_dev"] <= 0.10) & (res_df["q_ic_oos"] <= 0.10)
    )
    return res_df


def main() -> None:
    t0 = time.time()
    print("[Step3] Loading eval_datasets.pkl...", flush=True)
    with open(CACHE_DIR / "eval_datasets.pkl", "rb") as f:
        pack = pickle.load(f)
    cal_dates = pack["cal_dates"]
    c300_ret = pack["c300_ret"]
    datasets = pack["datasets"]

    all_long = []
    summary_rows = []
    for sname, ds_obj in datasets.items():
        t1 = time.time()
        rdf = screen_dataset(sname, ds_obj, cal_dates, c300_ret)
        if rdf.empty:
            print(f"  [SKIP] {sname}: insufficient DEV/OOS rows", flush=True)
            continue
        all_long.append(rdf)
        n_dev_sig = int((rdf["p_dev"] < 0.05).sum())
        n_dev_fdr = int((rdf["q_dev"] <= 0.10).sum())
        n_surv_sign = int(rdf["survive_sign"].sum())
        n_surv_strict = int(rdf["survive_strict"].sum())
        n_surv_fdr = int(rdf["survive_fdr10"].sum())
        # How many DEV p<0.05 actually survive OOS same-sign & p_oos<0.05?
        dev_p05 = rdf[rdf["p_dev"] < 0.05]
        dev_p05_oos_ok = int((dev_p05["same_sign_ew"] & (dev_p05["p_oos"] < 0.05)).sum())
        fdr_empiric = 1.0 - (dev_p05_oos_ok / max(1, len(dev_p05)))
        summary_rows.append({
            "strategy": sname,
            "n_dev_obs": int((ds_obj["df"]["dt"] <= "2025-12-31").sum()),
            "n_oos_obs": int((ds_obj["df"]["dt"] >= "2026-01-01").sum()),
            "dev_p05": n_dev_sig,
            "dev_fdr10": n_dev_fdr,
            "dev_p05_also_oos_p05": dev_p05_oos_ok,
            "empirical_false_discovery_rate": round(fdr_empiric, 3),
            "survive_sign_both": n_surv_sign,
            "survive_strict_both": n_surv_strict,
            "survive_bh_fdr10_both": n_surv_fdr,
        })
        print(
            f"  [{sname:18s}] dev_p<0.05={n_dev_sig:2d} -> OOS_ok={dev_p05_oos_ok:2d} (emp_FDR={fdr_empiric:.1%}) | "
            f"sign_both={n_surv_sign:2d}, strict={n_surv_strict:2d}, BH_FDR10={n_surv_fdr:2d} ({time.time()-t1:.1f}s)",
            flush=True,
        )

    long_df = pd.concat(all_long, ignore_index=True)
    long_df.to_csv(CACHE_DIR / "factor_atlas_long.csv", index=False)

    # Build wide 130-factor atlas table (1 row per factor, key strategies + cross-strategy survival count)
    key_strats = ["raw_1to2", "raw_2to3", "raw_3to4", "raw_4to5", "raw_20cm_div", "raw_high_dragon", "raw_fangong_pg0", "pwl20_elig_ab", "trib_s4_pass_all", "s4_v22_champ"]
    meta_df = pd.DataFrame([{"factor": n, "family": fam, "desc": desc} for n, fam, desc in FACTOR_META])
    raw7 = long_df[long_df["strategy"].isin(["raw_1to2", "raw_2to3", "raw_3to4", "raw_4to5", "raw_20cm_div", "raw_high_dragon", "raw_fangong_pg0"])]
    agg_raw = raw7.groupby("factor", as_index=False).agg(
        n_raw_survive_sign=("survive_sign", "sum"),
        n_raw_survive_strict=("survive_strict", "sum"),
        n_raw_survive_fdr10=("survive_fdr10", "sum"),
        mean_spread_dev_pp=("spread_dev_ew_pp", "mean"),
        mean_spread_oos_pp=("spread_oos_ew_pp", "mean"),
    )
    atlas = meta_df.merge(agg_raw, on="factor", how="left")
    for ks in key_strats:
        sub = long_df[long_df["strategy"] == ks][
            ["factor", "spread_dev_ew_pp", "spread_oos_ew_pp", "t_dev", "t_oos", "ic_dev", "ic_oos", "q_dev", "q_oos", "survive_strict", "survive_fdr10"]
        ].rename(columns={
            "spread_dev_ew_pp": f"{ks}_sp_dev",
            "spread_oos_ew_pp": f"{ks}_sp_oos",
            "t_dev": f"{ks}_t_dev",
            "t_oos": f"{ks}_t_oos",
            "ic_dev": f"{ks}_ic_dev",
            "ic_oos": f"{ks}_ic_oos",
            "q_dev": f"{ks}_q_dev",
            "q_oos": f"{ks}_q_oos",
            "survive_strict": f"{ks}_strict",
            "survive_fdr10": f"{ks}_fdr10",
        })
        atlas = atlas.merge(sub, on="factor", how="left")

    atlas.to_csv(OUT_DIR / "factor_atlas_100plus.csv", index=False)
    (CACHE_DIR / "screening_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"[Step3] Saved factor_atlas_100plus.csv ({len(atlas)} rows, {len(atlas.columns)} cols) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
