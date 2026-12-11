#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import w1c_data_hub as hub  # noqa: E402
import w1c_exec_eval as ev  # noqa: E402


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


DEFAULT_PARAMS: dict[str, float] = {
    "v1_amt_lo": 0.85, "v1_r20_lo": 0.90, "v1_dm_mid": 0.06, "v1_dm_hi": 0.25,
    "v1_dd_lo": 0.01, "v1_dd_mid": 0.06, "v1_dd_hi": 0.16, "v1_pavm_min": 1.20, "v1_avm_min": 1.50,
    "v1_thr": 85.0, "v1_gap_lo": -3.5, "v1_gap_hi": 0.5,
    "v2_thr": 80.0, "v2_gap_lo": -3.5, "v2_gap_hi": 1.0,
    "v3_r20_lo": 0.85, "v3_dm_mid": 0.04, "v3_fc_mid": 40.0, "v3_thr": 92.0, "v3_gap_lo": -2.5, "v3_gap_hi": 1.0,
    "asym_cut": -0.01,
}


def compute_variants(df: pd.DataFrame, params: dict[str, float] | None = None) -> dict[str, dict[str, Any]]:
    """Compute frozen Class C continuous pwl() variants strictly from <= signal-day S features + 09:25 gap."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    is_zt = df["is_zt"].fillna(0).to_numpy() == 1
    amt_rk = df["amt_pct_rk"].fillna(0).to_numpy(np.float64)
    r20_rk = df["ret20_pct_rk"].fillna(0).to_numpy(np.float64)
    dm20 = df["dist_ma20"].fillna(-99).to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].fillna(-99).to_numpy(np.float64)
    zt20 = df["zt_cnt_20d"].fillna(0).to_numpy(np.float64)
    avm = df["avm20"].fillna(0).to_numpy(np.float64)
    pavm = df["prev_avm20"].fillna(0).to_numpy(np.float64)
    rfm_rk = df["rfm_pct_rk"].fillna(0.5).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50).to_numpy(np.float64)
    sw2_t4 = df["sw2_t4"].fillna(50).to_numpy(np.float64)
    lasa = df["lhb_lasa_buy_pct"].fillna(0).to_numpy(np.float64)
    fc = df["fund_cnt_strict_pit"].fillna(0).to_numpy(np.float64)
    pm = df["top50_pm_curr_yr_cnt"].fillna(0).to_numpy(np.float64)

    # Zero-code6 orthogonal continuous tie-breaker
    tie = amt_rk * 1e-2 + r20_rk * 1e-3 + np.clip(avm, 0.0, 5.0) * 1e-4 + rfm_rk * 1e-5 - np.abs(dm20) * 1e-6

    # V1: Faithful #3 来无影 PWL (Non-ZT momentum pullback, rewards cont-vol & mainline, penalizes 1st-day surge & lasa)
    sc_v1 = (
        pwl(amt_rk, [p["v1_amt_lo"], 0.92, 0.98], [0, 14, 22])
        + pwl(r20_rk, [p["v1_r20_lo"], 0.95, 0.99], [0, 14, 20])
        + pwl(dm20, [0.0, p["v1_dm_mid"], 0.14, p["v1_dm_hi"]], [4, 16, 10, -8])
        + pwl(-dd20, [p["v1_dd_lo"], p["v1_dd_mid"], 0.10, p["v1_dd_hi"]], [0, 14, 14, 2])
        + np.where((pavm >= p["v1_pavm_min"]) & (avm >= p["v1_avm_min"]), 8.0,
                   np.where((pavm < 1.5) & (avm >= 1.8), -10.0, 3.0))
        + pwl(rfm_rk, [0.35, 0.65, 0.90], [-4, 8, 16])
        + pwl(sw2_t4, [45.0, 60.0, 75.0], [0, 10, 16])
        + np.where(zt20 >= 1, 5.0, 0.0)
        + pwl(lasa, [0.0, 12.0, 25.0], [3, 0, -10])
    )
    elig_v1 = (
        (~is_zt) & (amt_rk >= p["v1_amt_lo"]) & (r20_rk >= p["v1_r20_lo"])
        & (dm20 >= 0.0) & (dd20 >= -p["v1_dd_hi"]) & (dd20 <= -p["v1_dd_lo"])
        & (zt20 >= 1) & (sc_v1 >= p["v1_thr"])
    )

    # V2: Strict Continuous Volume #3 来无影 PWL (prev_avm >= 1.2 & avm >= 1.5 hard core)
    sc_v2 = (
        pwl(amt_rk, [p["v1_amt_lo"], 0.92, 0.98], [4, 16, 22])
        + pwl(r20_rk, [p["v1_r20_lo"], 0.95, 0.99], [4, 16, 20])
        + pwl(dm20, [0.0, p["v1_dm_mid"], 0.15, p["v1_dm_hi"]], [4, 16, 10, -6])
        + pwl(-dd20, [p["v1_dd_lo"], p["v1_dd_mid"], 0.10, p["v1_dd_hi"]], [2, 14, 12, 2])
        + pwl(avm, [1.5, 2.2, 3.5, 5.0], [8, 14, 10, 4])
        + pwl(rfm_rk, [0.35, 0.65, 0.90], [-2, 8, 14])
        + pwl(sw2_t4, [45.0, 60.0, 75.0], [0, 8, 14])
    )
    elig_v2 = (
        (~is_zt) & (amt_rk >= p["v1_amt_lo"]) & (r20_rk >= p["v1_r20_lo"])
        & (dm20 >= 0.0) & (dd20 >= -p["v1_dd_hi"]) & (dd20 <= -p["v1_dd_lo"])
        & (zt20 >= 1) & (pavm >= p["v1_pavm_min"]) & (avm >= p["v1_avm_min"])
        & (sc_v2 >= p["v2_thr"])
    )

    # V3: Moderate-Momentum Institutional/Mainline Pullback 5D PWL
    sc_v3 = (
        pwl(amt_rk, [0.85, 0.93, 0.98], [0, 14, 22])
        + pwl(r20_rk, [p["v3_r20_lo"], 0.90, 0.96, 0.99], [4, 16, 12, 2])
        + pwl(dm20, [-0.02, p["v3_dm_mid"], 0.12, 0.22], [6, 18, 10, -8])
        + pwl(-dd20, [0.01, 0.05, 0.11, 0.18], [4, 14, 14, 2])
        + pwl(fc, [0.0, 15.0, p["v3_fc_mid"], 150.0], [-4, 8, 16, 22])
        + pwl(pm, [0.0, 1.0, 4.0], [0, 6, 10])
        + pwl(sw2_t4, [45.0, 60.0, 75.0], [0, 8, 14])
        + np.where((pavm >= p["v1_pavm_min"]) & (avm >= p["v1_avm_min"]), 6.0,
                   np.where((pavm < 1.5) & (avm >= 1.8), -8.0, 2.0))
    )
    elig_v3 = (
        (~is_zt) & (amt_rk >= 0.85) & (r20_rk >= p["v3_r20_lo"])
        & (dm20 >= -0.02) & (dm20 <= 0.22) & (sc_v3 >= p["v3_thr"])
    )

    g1 = (gap >= p["v1_gap_lo"]) & (gap <= p["v1_gap_hi"])
    g2 = (gap >= p["v2_gap_lo"]) & (gap <= p["v2_gap_hi"])
    g3 = (gap >= p["v3_gap_lo"]) & (gap <= p["v3_gap_hi"])
    return {
        "W1C_V1_L3_PWL_D3": {"mask": elig_v1 & g1, "sc": sc_v1, "tie": tie, "exit": "D3", "gap": (p["v1_gap_lo"], p["v1_gap_hi"])},
        "W1C_V1_L3_PWL_D5": {"mask": elig_v1 & g1, "sc": sc_v1, "tie": tie, "exit": "D5", "gap": (p["v1_gap_lo"], p["v1_gap_hi"])},
        "W1C_V1_NOGAP_D3": {"mask": elig_v1, "sc": sc_v1, "tie": tie, "exit": "D3", "gap": (-20.0, 20.0)},
        "W1C_V1_W1D_ADV30": {"mask": elig_v1 & g1 & (adv >= 30.0), "sc": sc_v1, "tie": tie, "exit": "D3", "gap": (p["v1_gap_lo"], p["v1_gap_hi"])},
        "W1C_V1_W1D_ADV35": {"mask": elig_v1 & g1 & (adv >= 35.0), "sc": sc_v1, "tie": tie, "exit": "D3", "gap": (p["v1_gap_lo"], p["v1_gap_hi"])},
        "W1C_V1_W1D_ADV40": {"mask": elig_v1 & g1 & (adv >= 40.0), "sc": sc_v1, "tie": tie, "exit": "D3", "gap": (p["v1_gap_lo"], p["v1_gap_hi"])},
        "W1C_V2_CONTVOL_D3": {"mask": elig_v2 & g2, "sc": sc_v2, "tie": tie, "exit": "D3", "gap": (p["v2_gap_lo"], p["v2_gap_hi"])},
        "W1C_V3_INST_D5": {"mask": elig_v3 & g3, "sc": sc_v3, "tie": tie, "exit": "D5", "gap": (p["v3_gap_lo"], p["v3_gap_hi"])},
        "W1C_V3_W1D_ADV35": {"mask": elig_v3 & g3 & (adv >= 35.0), "sc": sc_v3, "tie": tie, "exit": "D5", "gap": (p["v3_gap_lo"], p["v3_gap_hi"])},
    }


def eval_paired_exits(
    nm: str, spec: dict[str, Any], df: pd.DataFrame, px: dict[str, Any], i1_cut: int,
    windows: list[tuple[str, str, str, bool]],
) -> pd.DataFrame:
    """Fixed-Buy Paired Exit Difference Mirror (Δr_i) vs D3 (and ASYM_D5 vs D5)."""
    dates = px["dates"][: i1_cut + 1]
    pool = ev.build_pool_by_ent(df, spec["mask"], spec["sc"], spec["tie"], i1_cut)
    jj = df["j"].to_numpy(np.int32)
    entries = [(et, int(jj[rids[0]]), str(dates[et])) for et, rids in sorted(pool.items())
               if not (ev.CUTOFF_924_LO <= str(dates[et]) <= ev.CUTOFF_924_HI) and et < i1_cut - 1]
    configs = [
        ("E_D1", "D1", -0.01), ("E_D2", "D2", -0.01), ("E_D3", "D3", -0.01), ("E_D5", "D5", -0.01),
        ("E_ASYM_D3", "ASYM_D3", -0.01), ("E_ASYM_D5", "ASYM_D5", -0.01),
    ]
    rows = []
    ed_arr = np.array([e[2] for e in entries])
    for bps in (30, 80, 120):
        cb, cs = ev.calc_fee_rates(float(bps))
        rets: dict[str, np.ndarray] = {}
        trig_n: dict[str, int] = {}
        for cnm, mode, thr in configs:
            arr = np.empty(len(entries), dtype=np.float64)
            nt = 0
            for i, (et, mj, _) in enumerate(entries):
                _, _, nr, rsn = ev.trace_swing_trade(px, mj, et, i1_cut, mode, thr, cb, cs)
                arr[i] = nr
                if rsn == "ASYM_N1_CUT":
                    nt += 1
            rets[cnm] = arr
            trig_n[cnm] = nt
        for cnm, mode, _ in configs:
            base_k = "E_D5" if mode == "ASYM_D5" else "E_D3"
            diff = (rets[cnm] - rets[base_k]) * 100.0
            for wnm, lo, hi, ex924 in windows:
                wm = (ed_arr >= lo) & (ed_arr <= hi)
                if ex924:
                    wm &= ~((ed_arr >= ev.CUTOFF_924_LO) & (ed_arr <= ev.CUTOFF_924_HI))
                if not wm.any():
                    continue
                dv = diff[wm]
                rv = rets[cnm][wm] * 100.0
                nz = dv[np.abs(dv) > 1e-9]
                ex1 = np.delete(dv, int(np.argmax(dv))) if len(dv) > 1 else dv
                rows.append({
                    "Pool": nm, "bps": bps, "Exit": cnm, "vs_Base": base_k, "Win": wnm,
                    "N": int(wm.sum()), "Mean_r%": round(float(rv.mean()), 3),
                    "WR%": round(float((rv > 0).mean() * 100.0), 1),
                    "Delta_Mean_pp": round(float(dv.mean()), 3),
                    "Delta_Med_pp": round(float(np.median(nz)) if len(nz) else 0.0, 3),
                    "Delta_ExTop1_pp": round(float(ex1.mean()), 3),
                    "Chg_WR%": round(float((nz > 0).mean() * 100.0) if len(nz) else 0.0, 1),
                    "N_Chg": int(len(nz)),
                })
    return pd.DataFrame(rows)


def run_50x_perturbation(
    df: pd.DataFrame, px: dict[str, Any], i1_cut: int, variant_key: str,
    windows: list[tuple[str, str, str, bool]], n_iter: int = 50, seed: int = 42,
) -> dict[str, Any]:
    """50x +-10% simultaneous perturbation on all continuous parameters."""
    rng = np.random.default_rng(seed)
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    perturb_keys = [
        "v1_amt_lo", "v1_r20_lo", "v1_dm_mid", "v1_dm_hi", "v1_dd_lo", "v1_dd_mid", "v1_dd_hi",
        "v1_pavm_min", "v1_avm_min", "v1_thr", "v1_gap_lo", "v1_gap_hi",
        "v2_thr", "v2_gap_lo", "v2_gap_hi", "v3_r20_lo", "v3_dm_mid", "v3_fc_mid", "v3_thr", "v3_gap_lo", "v3_gap_hi",
    ]
    sp0 = compute_variants(df, DEFAULT_PARAMS)[variant_key]
    p0 = ev.build_pool_by_ent(df, sp0["mask"], sp0["sc"], sp0["tie"], i1_cut)
    dr0, hf0, tr0 = ev.eval_ew_pool(px, df, p0, sp0["exit"], -0.01, 80.0, i1_cut, max_per_day=1, excl_924=True)
    base_m = {w[0]: ev.slice_metrics(dates, dr0, hf0, c300, tr0, w[1], w[2], w[3]) for w in windows}

    res_runs: dict[str, list[dict[str, float]]] = {w[0]: [] for w in windows}
    for _ in range(n_iter):
        par = dict(DEFAULT_PARAMS)
        for k in perturb_keys:
            f = 1.0 + rng.uniform(-0.10, 0.10)
            if k in ("v1_amt_lo", "v1_r20_lo", "v3_r20_lo"):
                par[k] = float(np.clip(DEFAULT_PARAMS[k] * f, 0.70, 0.96))
            else:
                par[k] = float(DEFAULT_PARAMS[k] * f)
        sp = compute_variants(df, par)[variant_key]
        pool = ev.build_pool_by_ent(df, sp["mask"], sp["sc"], sp["tie"], i1_cut)
        dr, hf, tr = ev.eval_ew_pool(px, df, pool, sp["exit"], -0.01, 80.0, i1_cut, max_per_day=1, excl_924=True)
        for wnm, lo, hi, ex924 in windows:
            m = ev.slice_metrics(dates, dr, hf, c300, tr, lo, hi, ex924)
            res_runs[wnm].append({"mult": m["mult"], "ex300": m["ex300_pct"]})

    summary: dict[str, Any] = {}
    for wnm, _, _, _ in windows:
        mults = np.array([x["mult"] for x in res_runs[wnm]])
        ex300 = np.array([x["ex300"] for x in res_runs[wnm]])
        bm = max(base_m[wnm]["mult"], 1e-9)
        summary[wnm] = {
            "base_mult": base_m[wnm]["mult"],
            "med_mult": round(float(np.median(mults)), 4),
            "p10_mult": round(float(np.percentile(mults, 10)), 4),
            "p90_mult": round(float(np.percentile(mults, 90)), 4),
            "retention_med_pct": round(float(np.median(mults) / bm * 100.0), 1),
            "beat_csi300_pct": round(float((ex300 > 0).mean() * 100.0), 1),
        }
    return summary


def main() -> None:
    t0 = time.time()
    px = hub.load_exec_px("2026-12-10")
    df_all = hub.build_mother_pool(px, "2026-12-10", use_cache=True)
    cut_val = "2025-12-31"
    i1_cut = int(np.searchsorted(px["dates"], cut_val, side="right")) - 1
    df = df_all[df_all["date"] <= cut_val].reset_index(drop=True)
    del df_all

    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    specs = compute_variants(df, DEFAULT_PARAMS)

    rows = []
    for nm, sp in specs.items():
        pool = ev.build_pool_by_ent(df, sp["mask"], sp["sc"], sp["tie"], i1_cut)
        n_ties = sum(1 for rids in pool.values()
                     if len(rids) >= 2 and abs(sp["sc"][rids[0]] - sp["sc"][rids[1]]) < 1e-9
                     and abs(sp["tie"][rids[0]] - sp["tie"][rids[1]]) < 1e-12)
        rec: dict[str, Any] = {"Variant": nm, "Exit": sp["exit"], "nDays": len(pool), "TieRate%": round(n_ties / max(len(pool), 1) * 100.0, 3)}
        for bps in (30, 80, 120):
            dr1, hf1, tr1 = ev.eval_ew_pool(px, df, pool, sp["exit"], -0.01, float(bps), i1_cut, max_per_day=1, excl_924=True)
            dr2s, hf2s, tr2s = ev.eval_k_slot_swing(px, df, pool, sp["exit"], -0.01, float(bps), 2, 0, i1_cut, excl_924=True)
            dr1s, hf1s, tr1s = ev.eval_k_slot_swing(px, df, pool, sp["exit"], -0.01, float(bps), 1, 0, i1_cut, excl_924=True)
            for wnm, lo, hi, ex924 in [
                ("IS", "2021-01-04", "2023-12-31", True),
                ("VAL", "2024-01-01", "2025-12-31", True),
                ("VAL_FULL", "2024-01-01", "2025-12-31", False),
            ]:
                m1 = ev.slice_metrics(dates, dr1, hf1, c300, tr1, lo, hi, ex924)
                m2s = ev.slice_metrics(dates, dr2s, hf2s, c300, tr2s, lo, hi, ex924)
                m1s = ev.slice_metrics(dates, dr1s, hf1s, c300, tr1s, lo, hi, ex924)
                rec[f"EW_{wnm}_{bps}"] = m1["mult"]
                rec[f"EW_{wnm}_{bps}_xs"] = m1["ex300_pct"]
                rec[f"2S_{wnm}_{bps}"] = m2s["mult"]
                rec[f"1S_{wnm}_{bps}"] = m1s["mult"]
                if bps == 80:
                    rec[f"EW_{wnm}_wr"] = m1["wr_pct"]
                    rec[f"EW_{wnm}_ex3"] = m1["ex3_mult"]
                    rec[f"1S_{wnm}_ex3"] = m1s["ex3_mult"]
        rows.append(rec)

    vdf = pd.DataFrame(rows)
    vdf.to_csv(OUT_DIR / "step2_frozen_variants_isval.csv", index=False)
    print(f"=== STEP 2 FROZEN CLASS C VARIANTS (IS & VAL ONLY, elapsed={time.time()-t0:.1f}s) ===")
    show = ["Variant", "Exit", "nDays", "TieRate%", "EW_IS_30", "EW_IS_80", "EW_IS_120", "EW_VAL_30", "EW_VAL_80", "EW_VAL_120",
            "2S_IS_80", "2S_VAL_80", "1S_IS_80", "1S_VAL_80", "EW_IS_80_xs", "EW_VAL_80_xs"]
    print(vdf[show].to_string(index=False))

    # Paired Exit Mirror on IS & VAL
    wins_iv = [("IS", "2021-01-04", "2023-12-31", True), ("VAL", "2024-01-01", "2025-12-31", True)]
    pe_frames = [
        eval_paired_exits("W1C_V1_L3_PWL_D3", specs["W1C_V1_L3_PWL_D3"], df, px, i1_cut, wins_iv),
        eval_paired_exits("W1C_V2_CONTVOL_D3", specs["W1C_V2_CONTVOL_D3"], df, px, i1_cut, wins_iv),
        eval_paired_exits("W1C_V3_INST_D5", specs["W1C_V3_INST_D5"], df, px, i1_cut, wins_iv),
    ]
    pe_df = pd.concat(pe_frames, ignore_index=True)
    pe_df.to_csv(OUT_DIR / "step2_paired_exits_isval.csv", index=False)
    print("\n=== PAIRED EXIT MIRROR (IS & VAL, 80bps) ===")
    print(pe_df[pe_df["bps"] == 80].to_string(index=False))

    # 50x joint perturbation on IS & VAL
    p50_v1 = run_50x_perturbation(df, px, i1_cut, "W1C_V1_L3_PWL_D3", wins_iv, n_iter=50, seed=42)
    p50_v3 = run_50x_perturbation(df, px, i1_cut, "W1C_V3_INST_D5", wins_iv, n_iter=50, seed=42)
    (OUT_DIR / "frozen_w1c_spec.json").write_text(json.dumps({
        "params": DEFAULT_PARAMS,
        "perturbation_isval_v1": p50_v1,
        "perturbation_isval_v3": p50_v3,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[50x +-10% Joint Perturbation IS+VAL V1]:", p50_v1)
    print("[50x +-10% Joint Perturbation IS+VAL V3]:", p50_v3)


if __name__ == "__main__":
    main()
