#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from step1a_building_blocks_isval import load_isval_data  # noqa: E402
from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates, trace_swing_trade  # noqa: E402
from w1b_eval_lib import build_pool_by_ent, eval_ew_pool, eval_k_slot_swing, slice_metrics  # noqa: E402


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def score_variants(df: pd.DataFrame, params: dict[str, float] | None = None) -> dict[str, dict[str, Any]]:
    """Compute 3 clean continuous-score pwl() variants + canonical Class B mask (strictly causal <= S)."""
    p = {
        "liq_lo": 0.85, "liq_hi": 0.95, "sw2_rk_cap": 15.0,
        "dm_mid": 0.02, "dd_mid": 0.12, "avm_lo": 0.90, "avm_hi": 1.60,
        "thr_v1": 72.0, "thr_v2": 65.0, "thr_v3": 62.0,
    }
    if params:
        p.update(params)

    rk_amt = df["amt_pct_rk"].to_numpy(np.float64)
    fc_rk = df["fc_strict_pct_rk"].to_numpy(np.float64)
    pm1 = df["top50_pm_cnt"].to_numpy(np.float64)
    f_yoy = df["fund_yoy_log"].to_numpy(np.float64)
    mrg = df["margin_elig"].fillna(0).to_numpy(np.float64)
    dm20 = df["dist_ma20"].fillna(-99).to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].fillna(-99).to_numpy(np.float64)
    avm = df["avm20"].fillna(0).to_numpy(np.float64)
    fvs = df["first_vol_surge"].to_numpy(np.int8) == 1
    sw2_rk4 = df["sw2_rk_t4"].fillna(999).to_numpy(np.float64)
    sw2_rk2 = df["sw2_rk_t2"].fillna(999).to_numpy(np.float64)
    sw2_t4 = df["sw2_t4"].fillna(30).to_numpy(np.float64)
    sub_rk4 = df["kpl_sub_rk_t4"].fillna(99).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)

    # Continuous orthogonal tie-breaker (zero code6!)
    tie = sw2_t4 * 1e-2 + rk_amt * 1e-3 + np.clip(avm, 0.0, 5.0) * 1e-4 - np.abs(dm20) * 1e-5

    # V1: Faithful Class B Continuous PWL (liquidity + inst + near-MA20 + mainline, zero 5-AND cliff)
    sc_v1 = (
        pwl(rk_amt, [p["liq_lo"], 0.90, p["liq_hi"], 0.99], [4, 14, 20, 23])
        + pwl(fc_rk, [0.20, 0.50, 0.80], [0, 9, 15])
        + pwl(pm1, [0.0, 1.0, 3.0], [0, 7, 10])
        + 4.0 * mrg
        + pwl(dm20, [-0.06, -0.03, p["dm_mid"], 0.08, 0.14], [0, 11, 16, 10, 0])
        + pwl(-dd20, [0.02, 0.04, p["dd_mid"], 0.18, 0.25], [2, 10, 15, 10, 0])
        + pwl(avm, [0.50, p["avm_lo"], 1.25, p["avm_hi"], 2.40], [0, 10, 14, 7, 0])
        + pwl(p["sw2_rk_cap"] - np.minimum(sw2_rk4, p["sw2_rk_cap"]), [0, 5, 10, 14], [0, 12, 20, 24])
        + pwl(p["sw2_rk_cap"] - np.minimum(sw2_rk2, p["sw2_rk_cap"]), [0, 5, 10], [0, 5, 8])
        + np.where(sub_rk4 <= 10.0, 4.0, 0.0)
    )
    elig_v1 = (~fvs) & (rk_amt >= p["liq_lo"]) & ((sw2_rk4 <= p["sw2_rk_cap"]) | (sw2_rk2 <= p["sw2_rk_cap"])) & (sc_v1 >= p["thr_v1"])

    # V2: Mainline-Resonance Weighted PWL (Table 2 mainline + KPL SUB_THEME + softer inst & wider avm)
    sc_v2 = (
        pwl(sw2_t4, [40.0, 55.0, 70.0, 85.0], [0, 15, 28, 36])
        + pwl(12.0 - np.minimum(sw2_rk4, 12.0), [0, 2, 7, 11], [0, 10, 18, 24])
        + pwl(12.0 - np.minimum(sw2_rk2, 12.0), [0, 2, 7], [0, 6, 10])
        + np.where(sub_rk4 <= 10.0, 8.0, 0.0)
        + pwl(rk_amt, [0.80, 0.88, 0.94], [4, 12, 15])
        + pwl(avm, [0.60, p["avm_lo"], 1.40, 2.00, 3.00], [0, 8, 16, 14, 4])
        + pwl(dm20, [-0.06, -0.02, p["dm_mid"], 0.08, 0.14], [0, 10, 14, 9, 0])
        + pwl(-dd20, [0.02, 0.05, p["dd_mid"], 0.20, 0.30], [0, 9, 13, 8, 0])
        + pwl(f_yoy, [-0.5, 0.0, 0.5], [0, 4, 7])
    )
    elig_v2 = (~fvs) & (rk_amt >= 0.80) & ((sw2_rk4 <= 12.0) | (sw2_rk2 <= 12.0) | (sub_rk4 <= 10.0)) & (sc_v2 >= p["thr_v2"])

    # V3: De-crowded Mainline Pullback PWL (avoids crowded Top-10% Q5 & heavy fund crowding, rewards mainline + volume expansion + mild dip)
    sc_v3 = (
        pwl(sw2_t4, [40.0, 55.0, 70.0, 85.0], [0, 16, 28, 36])
        + pwl(12.0 - np.minimum(sw2_rk4, 12.0), [0, 2, 7, 11], [0, 10, 18, 22])
        + np.where(sub_rk4 <= 10.0, 6.0, 0.0)
        + pwl(rk_amt, [0.60, 0.78, 0.90, 0.98], [4, 14, 10, 0])
        + pwl(fc_rk, [0.0, 0.30, 0.65, 0.95], [10, 8, 2, -8])
        + np.where(pm1 >= 2.0, -6.0, 0.0)
        + pwl(avm, [0.60, 1.00, 1.60, 2.40], [0, 8, 16, 18])
        + pwl(-dd20, [0.03, 0.08, 0.16, 0.28], [0, 8, 14, 18])
        + pwl(dm20, [-0.10, -0.03, 0.02, 0.09], [10, 14, 10, 0])
    )
    elig_v3 = (~fvs) & (rk_amt >= 0.60) & ((sw2_rk4 <= 12.0) | (sw2_rk2 <= 12.0)) & (sc_v3 >= p["thr_v3"])

    # Canonical Class B hard-AND pool for paired exit mirror benchmark
    canon_m = (
        (rk_amt >= 0.90) & (fc_rk >= 0.50) & (pm1 >= 1.0) & (mrg >= 1.0)
        & (dm20 >= -0.03) & (dm20 <= 0.08) & (dd20 >= -0.18) & (dd20 <= -0.04)
        & (avm >= 0.85) & (avm <= 1.60) & (~fvs) & ((sw2_rk4 <= 10.0) | (sw2_rk2 <= 10.0))
    )

    return {
        "V1_PWL_STRICT": {"mask": elig_v1, "sc": sc_v1, "tie": tie, "gap": (-2.0, 3.0)},
        "V1_PWL_GAP125": {"mask": elig_v1, "sc": sc_v1, "tie": tie, "gap": (-1.0, 2.5)},
        "V1_PWL_NOGAP": {"mask": elig_v1, "sc": sc_v1, "tie": tie, "gap": (-20.0, 19.5)},
        "V2_PWL_MAINLINE": {"mask": elig_v2, "sc": sc_v2, "tie": tie, "gap": (-2.0, 3.0)},
        "V3_PWL_DECROWD": {"mask": elig_v3, "sc": sc_v3, "tie": tie, "gap": (-3.0, 2.0)},
        "CANON_CLASS_B": {"mask": canon_m, "sc": sc_v1, "tie": tie, "gap": (-2.0, 3.0)},
    }


def eval_variant_isval(
    nm: str, spec: dict[str, Any], df: pd.DataFrame, px: dict[str, Any], i1_cut: int,
    exit_mode: str = "D3", cut_thr: float = -0.01, adv_min: float = -1.0,
) -> dict[str, Any]:
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50.0).to_numpy(np.float64)
    glo, ghi = spec["gap"]
    m = spec["mask"] & (gap >= glo) & (gap <= ghi)
    if adv_min >= 0:
        m = m & (adv >= adv_min)
    pool = build_pool_by_ent(df, m, spec["sc"], spec["tie"], i1_cut)
    # Check tie-break rate on Top1
    n_ties = sum(1 for rids in pool.values() if len(rids) >= 2 and abs(spec["sc"][rids[0]] - spec["sc"][rids[1]]) < 1e-9 and abs(spec["tie"][rids[0]] - spec["tie"][rids[1]]) < 1e-12)

    out: dict[str, Any] = {"Spec": nm, "Exit": exit_mode, "AdvMin": adv_min, "nDays": len(pool), "TieRate%": round(n_ties / max(len(pool), 1) * 100.0, 2)}
    for bps in (30, 80, 120):
        # EW_Pool (all passing stocks)
        dr_p, hf_p, tr_p = eval_ew_pool(px, df, pool, exit_mode, cut_thr, float(bps), i1_cut, max_per_day=999, excl_924=True)
        # EW_Top1
        dr_1, hf_1, tr_1 = eval_ew_pool(px, df, pool, exit_mode, cut_thr, float(bps), i1_cut, max_per_day=1, excl_924=True)
        # 2Slot & 1Slot
        dr_2s, hf_2s, tr_2s = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), 2, 0, i1_cut, excl_924=True)
        dr_1s, hf_1s, tr_1s = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), 1, 0, i1_cut, excl_924=True)
        for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31")]:
            mp = slice_metrics(dates, dr_p, hf_p, c300, tr_p, lo, hi, excl_924=True)
            m1 = slice_metrics(dates, dr_1, hf_1, c300, tr_1, lo, hi, excl_924=True)
            m2s = slice_metrics(dates, dr_2s, hf_2s, c300, tr_2s, lo, hi, excl_924=True)
            m1s = slice_metrics(dates, dr_1s, hf_1s, c300, tr_1s, lo, hi, excl_924=True)
            out[f"EWP_{wnm}_{bps}"] = mp["mult"]
            out[f"EWP_{wnm}_{bps}_xs"] = mp["ex300_pct"]
            out[f"EW1_{wnm}_{bps}"] = m1["mult"]
            out[f"EW1_{wnm}_{bps}_xs"] = m1["ex300_pct"]
            out[f"2S_{wnm}_{bps}"] = m2s["mult"]
            out[f"1S_{wnm}_{bps}"] = m1s["mult"]
            if bps == 80:
                out[f"EWP_{wnm}_n"] = mp["n"]
                out[f"EWP_{wnm}_WR"] = mp["wr_pct"]
                out[f"EW1_{wnm}_WR"] = m1["wr_pct"]
                out[f"1S_{wnm}_Ex3"] = m1s["ex3_mult"]
    return out


def paired_exit_mirror(
    nm: str, spec: dict[str, Any], df: pd.DataFrame, px: dict[str, Any], i1_cut: int, top1_only: bool = True,
) -> pd.DataFrame:
    """Fixed-Buy Paired Exit Difference Mirror (Δr_i) across D1/D2/D3/D5 and ASYM_D3/D5 plateaus."""
    dates = px["dates"][: i1_cut + 1]
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    glo, ghi = spec["gap"]
    m = spec["mask"] & (gap >= glo) & (gap <= ghi)
    pool = build_pool_by_ent(df, m, spec["sc"], spec["tie"], i1_cut)
    jj = df["j"].to_numpy(np.int32)

    entries: list[tuple[int, int, str]] = []
    for et, rids in sorted(pool.items()):
        ds_e = str(dates[et])
        if CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
            continue
        if et >= i1_cut - 6:
            continue
        use = rids[:1] if top1_only else rids
        for r in use:
            entries.append((et, int(jj[r]), ds_e))

    configs = [
        ("E_D1", "D1", -0.01),
        ("E_D2", "D2", -0.01),
        ("E_D3", "D3", -0.01),
        ("E_D5", "D5", -0.01),
        ("E_ASYM_D3_05", "ASYM_D3", -0.005),
        ("E_ASYM_D3_10", "ASYM_D3", -0.010),
        ("E_ASYM_D3_15", "ASYM_D3", -0.015),
        ("E_ASYM_D3_20", "ASYM_D3", -0.020),
        ("E_ASYM_D5_10", "ASYM_D5", -0.010),
    ]

    rows = []
    for bps in (30, 80, 120):
        cb, cs = calc_fee_rates(float(bps))
        rets_by_cfg: dict[str, np.ndarray] = {}
        trig_rates: dict[str, float] = {}
        for cnm, mode, thr in configs:
            arr = np.empty(len(entries), dtype=np.float64)
            n_trig = 0
            for i, (et, m_j, _) in enumerate(entries):
                _, _, nr, rsn = trace_swing_trade(px, m_j, et, i1_cut, mode, thr, cb, cs)
                arr[i] = nr
                if rsn == "ASYM_N1_CUT":
                    n_trig += 1
            rets_by_cfg[cnm] = arr
            trig_rates[cnm] = n_trig / max(len(entries), 1) * 100.0

        ed_arr = np.array([e[2] for e in entries])
        w_is = (ed_arr >= "2021-01-04") & (ed_arr <= "2023-12-31")
        w_vl = (ed_arr >= "2024-01-01") & (ed_arr <= "2025-12-31")

        # Paired diffs vs E_D3 (and ASYM_D5 vs E_D5)
        for cnm, mode, thr in configs:
            base_k = "E_D5" if mode == "ASYM_D5" else "E_D3"
            diff = (rets_by_cfg[cnm] - rets_by_cfg[base_k]) * 100.0
            for wnm, wm in [("IS", w_is), ("VAL", w_vl)]:
                dv = diff[wm]
                rv = rets_by_cfg[cnm][wm] * 100.0
                nz = dv[np.abs(dv) > 1e-9]
                ex1_dv = np.delete(dv, int(np.argmax(dv))) if len(dv) > 1 else dv
                rows.append({
                    "Pool": nm, "bps": bps, "Exit": cnm, "vs_Base": base_k, "Win": wnm,
                    "N": int(wm.sum()), "Mean_r%": round(float(rv.mean()), 3),
                    "WR%": round(float((rv > 0).mean() * 100.0), 1),
                    "Delta_Mean_pp": round(float(dv.mean()), 3),
                    "Delta_Med_pp": round(float(np.median(dv)), 3),
                    "Delta_ExTop1_pp": round(float(ex1_dv.mean()), 3),
                    "Chg_N": int(len(nz)), "Chg_WR%": round(float((nz > 0).mean() * 100.0), 1) if len(nz) else 0.0,
                    "N1Cut%": round(trig_rates[cnm], 1) if mode.startswith("ASYM") else 0.0,
                })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    px, df, i1_cut = load_isval_data()
    specs = score_variants(df)

    # 1. Evaluate all continuous pwl() variants + breadth gates on IS & VAL
    eval_rows = []
    for nm, sp in specs.items():
        eval_rows.append(eval_variant_isval(nm, sp, df, px, i1_cut, "D3", -0.01, -1.0))
        if nm in ("V1_PWL_STRICT", "V2_PWL_MAINLINE", "V3_PWL_DECROWD"):
            for adv_m in (30.0, 35.0, 40.0):
                eval_rows.append(eval_variant_isval(nm, sp, df, px, i1_cut, "D3", -0.01, adv_m))
            eval_rows.append(eval_variant_isval(nm, sp, df, px, i1_cut, "ASYM_D3", -0.01, -1.0))

    edf = pd.DataFrame(eval_rows)
    edf.to_csv(OUT_DIR / "isval_pwl_variants.csv", index=False)
    print("\n=== IS+VAL Continuous PWL Variants & Breadth Gate ===")
    cols_s = ["Spec", "Exit", "AdvMin", "nDays", "TieRate%", "EWP_IS_80", "EWP_VAL_80", "EW1_IS_80", "EW1_VAL_80", "EW1_IS_120", "EW1_VAL_120", "2S_IS_80", "2S_VAL_80", "1S_IS_80", "1S_VAL_80", "EWP_IS_WR", "EWP_VAL_WR"]
    print(edf[cols_s].to_string(index=False))

    # 2. Fixed-Buy Paired Exit Difference Mirror on V1_PWL_STRICT (Top1), V2_PWL_MAINLINE (Top1), V3_PWL_DECROWD (Top1), and CANON_CLASS_B (Pool)
    pair_dfs = [
        paired_exit_mirror("V1_PWL_STRICT_TOP1", specs["V1_PWL_STRICT"], df, px, i1_cut, top1_only=True),
        paired_exit_mirror("V2_PWL_MAINLINE_TOP1", specs["V2_PWL_MAINLINE"], df, px, i1_cut, top1_only=True),
        paired_exit_mirror("V3_PWL_DECROWD_TOP1", specs["V3_PWL_DECROWD"], df, px, i1_cut, top1_only=True),
        paired_exit_mirror("CANON_CLASS_B_POOL", specs["CANON_CLASS_B"], df, px, i1_cut, top1_only=False),
    ]
    pdf = pd.concat(pair_dfs, ignore_index=True)
    pdf.to_csv(OUT_DIR / "isval_paired_exit_mirror.csv", index=False)
    print("\n=== IS+VAL Fixed-Buy Paired Exit Difference Mirror (80bps slice) ===")
    print(pdf[pdf["bps"] == 80].to_string(index=False))
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
