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

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_b2_paofu_5m")
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from w2b2_data_lib import load_w1b_assets  # noqa: E402
from w2b2_exec_eval_lib import (  # noqa: E402
    apply_causal_fill_and_seal_check,
    eval_fills_ew_and_slots,
    eval_l51_fill_yield_5m,
    slice_metrics,
    trace_swing_pxin,
)
from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates  # noqa: E402


def load_full_cache() -> dict[str, Any]:
    px, _, l51_data = load_w1b_assets("2026-12-10")
    cands = pd.read_parquet(CACHE_DIR / "w2b2_cands_1422.parquet")
    z = np.load(CACHE_DIR / "w2b2_bars_1422.npz", allow_pickle=False)
    hhmm = z["hhmm"]
    h2b = {int(h): b for b, h in enumerate(hhmm)}
    d = {
        "px": px, "l51_data": l51_data, "cands": cands, "hhmm": hhmm, "h2b": h2b, "frac_is": z["frac_is"],
        "op": z["op"], "hi": z["hi"], "lo": z["lo"], "cl": z["cl"],
        "vwap": z["vwap"], "ret_cl": z["ret_cl"], "ret_op": z["ret_op"],
        "cum_amt": z["cum_amt"], "proj_vol_ratio": z["proj_vol_ratio"],
    }
    z.close()
    return d


def eval_variant_trigger(d: dict[str, Any], cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute trigger bar index and causal t+1 open fill for a frozen config."""
    cands, h2b = d["cands"], d["h2b"]
    N = len(cands)
    if cfg["node"] == "Baseline":
        fb = np.zeros(N, dtype=np.int32)
        pf_qfq = d["op"][:, 0] * cands["qr_raw"].to_numpy(np.float64)
        return fb, pf_qfq, 0

    open_r = d["ret_op"][:, 0]
    adv = cands["adv_pct_s"].to_numpy(np.float64)
    om = (open_r >= cfg["open_lo"]) & (open_r <= cfg["open_hi"])
    if cfg["adv_min"] >= 0:
        om = om & (adv >= cfg["adv_min"])

    cond = (
        om[:, None]
        & (d["ret_cl"] >= cfg["ret_lo"]) & (d["ret_cl"] <= cfg["ret_hi"])
        & (d["cl"] > d["vwap"])
        & (d["proj_vol_ratio"] >= cfg["vr_thr"])
    )
    if cfg.get("req_cl_gt_op", False):
        cond = cond & (d["cl"] > d["op"])

    b0, b1 = h2b[int(cfg["b_lo_h"])], h2b[int(cfg["b_hi_h"])]
    sub = cond[:, b0 : b1 + 1]
    trig = np.where(np.any(sub, axis=1), b0 + np.argmax(sub, axis=1), -1).astype(np.int32)
    finfo = apply_causal_fill_and_seal_check(d, trig)
    return finfo["fill_bar"], finfo["p_fill_qfq"], finfo["n_sealed_skip"]


def run_d15_and_decomp(d: dict[str, Any], frozen: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    px, cands = d["px"], d["cands"]
    dates, c300 = px["dates"], px["c300_c"]
    i1_full = int(px["T"]) - 1
    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    ed = cands["entry_date"].to_numpy()
    ent_a, j_a = cands["ent_t"].to_numpy(np.int32), cands["j"].to_numpy(np.int32)
    p0_qfq = d["op"][:, 0] * cands["qr_raw"].to_numpy(np.float64)
    c0_qfq = px["ac_ff"][ent_a, j_a].astype(np.float64)

    windows = [
        ("IS_21_23", "2021-01-04", "2023-12-31"),
        ("VAL_24_25_EX924", "2024-01-01", "2025-12-31"),
        ("OOS_26_1202", "2026-01-01", "2026-12-02"),
        ("OOS_26_FULL", "2026-01-01", "2026-12-10"),
        ("FULL_21_26_EX924", "2021-01-04", "2026-12-10"),
    ]
    win_masks = {
        "IS_21_23": ed <= "2023-12-31",
        "VAL_24_25_EX924": (ed >= "2024-01-01") & (ed <= "2025-12-31"),
        "OOS_26_FULL": ed >= "2026-01-01",
        "FULL_21_26_EX924": np.ones(len(cands), dtype=bool),
    }

    # Precompute 09:25 D3 & D1 baseline trade arrays
    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)
    base_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ex_m in ("D1", "D3"):
        rg_a, r80_a, r120_a, rc0_a = np.zeros(len(cands)), np.zeros(len(cands)), np.zeros(len(cands)), np.zeros(len(cands))
        for i in range(len(cands)):
            et, m = int(ent_a[i]), int(j_a[i])
            _, _, rg_a[i], _ = trace_swing_pxin(px, m, et, i1_full, float(p0_qfq[i]), ex_m, -0.01, 0.0, 0.0)
            _, _, r80_a[i], _ = trace_swing_pxin(px, m, et, i1_full, float(p0_qfq[i]), ex_m, -0.01, cb80, cs80)
            _, _, r120_a[i], _ = trace_swing_pxin(px, m, et, i1_full, float(p0_qfq[i]), ex_m, -0.01, cb120, cs120)
            _, _, rc0_a[i], _ = trace_swing_pxin(px, m, et, i1_full, float(c0_qfq[i]), ex_m, -0.01, 0.0, 0.0)
        base_cache[ex_m] = (rg_a, r80_a, r120_a, rc0_a)

    d15_rows: list[dict[str, Any]] = []
    decomp_rows: list[dict[str, Any]] = []
    fill_cache: dict[str, Any] = {}

    for vnm, cfg in frozen["variants"].items():
        fb, pf_qfq, seal_skip = eval_variant_trigger(d, cfg)
        ex_m, cut_t = cfg["exit_mode"], float(cfg["cut_thr"])
        fill_cache[vnm] = {"fb": fb, "pf_qfq": pf_qfq, "cfg": cfg, "seal_skip": seal_skip}

        # D15 across 30/80/120 bps
        for bps in (30, 80, 120):
            r_full = eval_fills_ew_and_slots(px, cands, fb, pf_qfq, ex_m, cut_t, float(bps), 0, i1_full, excl_924=True)
            r_26 = eval_fills_ew_and_slots(px, cands, fb, pf_qfq, ex_m, cut_t, float(bps), i0_26, i1_full, excl_924=True)
            if bps == 80:
                fill_cache[vnm]["ew1_dr_80"] = r_full["EW_Top1"][0]
                fill_cache[vnm]["ew1_tr_80"] = r_full["EW_Top1"][2]

            for wnm, lo, hi in windows:
                for pk in ("EW_Top1", "2Slot", "Act_1S"):
                    if wnm.startswith("OOS_26") and pk in ("2Slot", "Act_1S"):
                        dr, hf, tr = r_26[pk]
                        mt = slice_metrics(dates[i0_26:], dr, hf, c300[i0_26:], tr, lo, hi, excl_924=True)
                    else:
                        dr, hf, tr = r_full[pk]
                        mt = slice_metrics(dates, dr, hf, c300, tr, lo, hi, excl_924=True)
                    d15_rows.append({"Variant": vnm, "Exit": ex_m, "bps": bps, "Window": wnm, "Port": pk, **mt})

        # Head-to-head paired decomposition vs 09:25 open
        trig_m = fb >= 0
        r5_g, r5_80, r5_120 = np.full(len(cands), np.nan), np.full(len(cands), np.nan), np.full(len(cands), np.nan)
        for i in np.flatnonzero(trig_m):
            et, m, pf = int(ent_a[i]), int(j_a[i]), float(pf_qfq[i])
            _, _, r5_g[i], _ = trace_swing_pxin(px, m, et, i1_full, pf, ex_m, cut_t, 0.0, 0.0)
            _, _, r5_80[i], _ = trace_swing_pxin(px, m, et, i1_full, pf, ex_m, cut_t, cb80, cs80)
            _, _, r5_120[i], _ = trace_swing_pxin(px, m, et, i1_full, pf, ex_m, cut_t, cb120, cs120)
        r0_g, r0_80, r0_120, rc0_g = base_cache[ex_m]
        slip = np.where(trig_m, pf_qfq / p0_qfq - 1.0, np.nan)

        for wnm, wm in win_masks.items():
            tm, sm = trig_m & wm, (~trig_m) & wm
            nt, ns = int(tm.sum()), int(sm.sum())
            if nt == 0:
                continue
            decomp_rows.append({
                "Variant": vnm, "Exit": ex_m, "Window": wnm, "N_tot": int(wm.sum()), "N_trig": nt, "N_skip": ns,
                "Trig%": round(nt / max(int(wm.sum()), 1) * 100.0, 1), "SealedSkip": seal_skip if wnm == "FULL_21_26_EX924" else np.nan,
                "5m_G%": round(float(r5_g[tm].mean() * 100.0), 3),
                "5m_80%": round(float(r5_80[tm].mean() * 100.0), 3),
                "5m_120%": round(float(r5_120[tm].mean() * 100.0), 3),
                "0925_Trig_G%": round(float(r0_g[tm].mean() * 100.0), 3),
                "0925_Trig_80%": round(float(r0_80[tm].mean() * 100.0), 3),
                "Delta_5vs0_G_pp": round(float((r5_g[tm] - r0_g[tm]).mean() * 100.0), 3),
                "Delta_5vs0_80_pp": round(float((r5_80[tm] - r0_80[tm]).mean() * 100.0), 3),
                "Delta_5vs0_WR%": round(float(((r5_g[tm] - r0_g[tm]) > 0).mean() * 100.0), 1),
                "EntrySlip%": round(float(slip[tm].mean() * 100.0), 3),
                "FwdC0_Trig_G%": round(float(rc0_g[tm].mean() * 100.0), 3),
                "0925_Skip_G%": round(float(r0_g[sm].mean() * 100.0), 3) if ns > 0 else np.nan,
                "0925_Skip_80%": round(float(r0_80[sm].mean() * 100.0), 3) if ns > 0 else np.nan,
                "FwdC0_Skip_G%": round(float(rc0_g[sm].mean() * 100.0), 3) if ns > 0 else np.nan,
            })

    return pd.DataFrame(d15_rows), pd.DataFrame(decomp_rows), fill_cache


def run_paired_exit_all_windows(d: dict[str, Any], fill_cache: dict[str, Any]) -> pd.DataFrame:
    px, cands = d["px"], d["cands"]
    i1_full = int(px["T"]) - 1
    ed = cands["entry_date"].to_numpy()
    ent_a, j_a = cands["ent_t"].to_numpy(np.int32), cands["j"].to_numpy(np.int32)
    ex_cfgs = [
        ("E_D1", "D1", -0.01), ("E_D2", "D2", -0.01), ("E_D3", "D3", -0.01), ("E_D5", "D5", -0.01),
        ("E_ASYM_D3_10", "ASYM_D3", -0.010), ("E_ASYM_D5_10", "ASYM_D5", -0.010),
    ]
    rows = []
    for vnm in ("V1_N1_EARLY_940", "V2_N2A_PAOFU_BREAK", "V3_N2B_1040_NODE", "V4_N3B_1345_NODE"):
        fb, pf_qfq = fill_cache[vnm]["fb"], fill_cache[vnm]["pf_qfq"]
        idxs = np.flatnonzero(fb >= 0)
        for bps in (30, 80, 120):
            cb, cs = calc_fee_rates(float(bps))
            rmap, tmap = {}, {}
            for cnm, mode, thr in ex_cfgs:
                arr = np.empty(len(idxs), dtype=np.float64)
                trf = np.zeros(len(idxs), dtype=bool)
                for k, ii in enumerate(idxs):
                    _, _, nr, rsn = trace_swing_pxin(px, int(j_a[ii]), int(ent_a[ii]), i1_full, float(pf_qfq[ii]), mode, thr, cb, cs)
                    arr[k], trf[k] = nr, (rsn == "ASYM_N1_CUT")
                rmap[cnm], tmap[cnm] = arr, trf
            ed_s = ed[idxs]
            wins = [("IS_21_23", ed_s <= "2023-12-31"), ("VAL_24_25", (ed_s >= "2024-01-01") & (ed_s <= "2025-12-31")), ("OOS_26", ed_s >= "2026-01-01")]
            for cnm, mode, _ in ex_cfgs:
                bk = "E_D5" if mode == "ASYM_D5" else "E_D3"
                diff = (rmap[cnm] - rmap[bk]) * 100.0
                for wnm, wm in wins:
                    if not wm.any():
                        continue
                    dv, rv = diff[wm], rmap[cnm][wm] * 100.0
                    nz = dv[np.abs(dv) > 1e-9]
                    ex1 = np.delete(dv, int(np.argmax(dv))) if len(dv) > 1 else dv
                    rows.append({
                        "EntryRule": vnm, "bps": bps, "Exit": cnm, "vs_Base": bk, "Win": wnm,
                        "N": int(wm.sum()), "Mean_r%": round(float(rv.mean()), 3), "WR%": round(float((rv > 0).mean() * 100.0), 1),
                        "Delta_Mean_pp": round(float(dv.mean()), 3), "Delta_ExTop1_pp": round(float(ex1.mean()), 3),
                        "Chg_WR%": round(float((nz > 0).mean() * 100.0), 1) if len(nz) else 0.0,
                        "N1Cut%": round(float(tmap[cnm][wm].mean() * 100.0), 1) if mode.startswith("ASYM") else 0.0,
                    })
    return pd.DataFrame(rows)


def run_l51_integration(d: dict[str, Any], fill_cache: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    px, cands, l51_data = d["px"], d["cands"], d["l51_data"]
    dates, c300 = px["dates"], px["c300_c"]
    i1_1202 = int(l51_data["i1_cut_1202"])
    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))

    l51_rows = []
    corrs: dict[str, Any] = {}
    targets = ["V1_N1_EARLY_940", "V1_N1_EARLY_940_D1", "V2_N2A_PAOFU_BREAK", "V2_N2A_PAOFU_D1", "V4_N3B_1345_NODE_D1"]

    for bps in (30, 80, 120):
        l51_tr = l51_data["traces_by_bps"][str(bps)]
        for vnm in targets:
            fc = fill_cache[vnm]
            fb, pf_qfq, cfg = fc["fb"], fc["pf_qfq"], fc["cfg"]
            res_y = eval_l51_fill_yield_5m(px, cands, fb, pf_qfq, l51_tr, cfg["exit_mode"], cfg["cut_thr"], float(bps), 0, i1_1202, True, True)
            res_n = eval_l51_fill_yield_5m(px, cands, fb, pf_qfq, l51_tr, cfg["exit_mode"], cfg["cut_thr"], float(bps), 0, i1_1202, False, True)

            if bps == 80:
                m_ex924 = ~((dates[: i1_1202 + 1] >= CUTOFF_924_LO) & (dates[: i1_1202 + 1] <= CUTOFF_924_HI))
                ldr = res_y["l51_dr"][m_ex924]
                wdr = fc["ew1_dr_80"][: i1_1202 + 1][m_ex924]
                mact = (res_y["l51_hf"][m_ex924] > 0) | (np.abs(wdr) > 0)
                corrs[vnm] = {
                    "corr_all_days_80bps": round(float(np.corrcoef(ldr, wdr)[0, 1]), 4),
                    "corr_active_days_80bps": round(float(np.corrcoef(ldr[mact], wdr[mact])[0, 1]), 4),
                }

            for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"), ("OOS26_1202", "2026-01-01", "2026-12-02"), ("FULL_1202", "2021-01-04", "2026-12-02")]:
                if wnm == "OOS26_1202":
                    ryw = eval_l51_fill_yield_5m(px, cands, fb, pf_qfq, l51_tr, cfg["exit_mode"], cfg["cut_thr"], float(bps), i0_26, i1_1202, True, True)
                    rnw = eval_l51_fill_yield_5m(px, cands, fb, pf_qfq, l51_tr, cfg["exit_mode"], cfg["cut_thr"], float(bps), i0_26, i1_1202, False, True)
                    ds, cs = dates[i0_26 : i1_1202 + 1], c300[i0_26 : i1_1202 + 1]
                    mb = slice_metrics(ds, ryw["l51_dr"], ryw["l51_hf"], cs, pd.DataFrame(), lo, hi, True)
                    my = slice_metrics(ds, ryw["comb_dr"], ryw["comb_hf"], cs, pd.DataFrame(), lo, hi, True)
                    mn = slice_metrics(ds, rnw["comb_dr"], rnw["comb_hf"], cs, pd.DataFrame(), lo, hi, True)
                    disp, ny, nf = ryw["n_l51_displaced"], ryw["n_yields"], len(ryw["w2_fill_trades"])
                else:
                    ds, cs = dates[: i1_1202 + 1], c300[: i1_1202 + 1]
                    mb = slice_metrics(ds, res_y["l51_dr"], res_y["l51_hf"], cs, pd.DataFrame(), lo, hi, True)
                    my = slice_metrics(ds, res_y["comb_dr"], res_y["comb_hf"], cs, pd.DataFrame(), lo, hi, True)
                    mn = slice_metrics(ds, res_n["comb_dr"], res_n["comb_hf"], cs, pd.DataFrame(), lo, hi, True)
                    disp, ny, nf = res_y["n_l51_displaced"], res_y["n_yields"], len(res_y["w2_fill_trades"])
                l51_rows.append({
                    "Variant": vnm, "bps": bps, "Window": wnm,
                    "L51_Base_mult": mb["mult"], "L51_Base_MDD": mb["mdd_pct"], "L51_Base_InMkt": mb["in_mkt_pct"],
                    "Fill_Yield_mult": my["mult"], "Fill_Yield_MDD": my["mdd_pct"], "Fill_Yield_InMkt": my["in_mkt_pct"],
                    "Fill_NoYield_mult": mn["mult"], "Fill_NoYield_MDD": mn["mdd_pct"],
                    "n_l51_disp": disp, "n_yields": ny, "n_w2_fills": nf,
                })
    return pd.DataFrame(l51_rows), corrs


def main() -> None:
    t0 = time.time()
    frozen = json.loads((OUT_DIR / "frozen_w2b2_isval.json").read_text(encoding="utf-8"))
    d = load_full_cache()
    print(f"[Step2a] Opening blind 2026 OOS ONCE: {len(d['cands'])} pairs ({d['cands']['entry_date'].min()}..{d['cands']['entry_date'].max()})")

    d15_df, decomp_df, fill_cache = run_d15_and_decomp(d, frozen)
    d15_df.to_csv(OUT_DIR / "w2_b2_full_d15.csv", index=False)
    decomp_df.to_csv(OUT_DIR / "w2_b2_head2head_decomp.csv", index=False)

    print("\n=== FULL D15 RESULTS (80bps & 120bps: IS / VAL / BLIND 2026 OOS / FULL) ===")
    v1 = d15_df[d15_df["bps"].isin([80, 120]) & d15_df["Window"].isin(["IS_21_23", "VAL_24_25_EX924", "OOS_26_FULL", "FULL_21_26_EX924"])]
    print(v1[["Variant", "bps", "Window", "Port", "mult", "mdd_pct", "calmar", "wr_pct", "pnl_ratio", "ex3_mult", "ex300_pct", "n"]].to_string(index=False))

    print("\n=== HEAD-TO-HEAD DECOMPOSITION VS 09:25 OPEN ===")
    print(decomp_df[["Variant", "Exit", "Window", "N_trig", "Trig%", "5m_G%", "5m_80%", "0925_Trig_G%", "Delta_5vs0_G_pp", "EntrySlip%", "FwdC0_Trig_G%", "0925_Skip_G%", "FwdC0_Skip_G%"]].to_string(index=False))

    pair_df = run_paired_exit_all_windows(d, fill_cache)
    pair_df.to_csv(OUT_DIR / "w2_b2_paired_exit_full.csv", index=False)
    print("\n=== PART B FULL WINDOWS PAIRED EXIT MIRROR (80bps) ===")
    print(pair_df[(pair_df["bps"] == 80) & (pair_df["Exit"].isin(["E_D1", "E_D3", "E_D5", "E_ASYM_D3_10"]))][["EntryRule", "Exit", "Win", "N", "Mean_r%", "Delta_Mean_pp", "Delta_ExTop1_pp", "Chg_WR%", "N1Cut%"]].to_string(index=False))

    l51_df, corrs = run_l51_integration(d, fill_cache)
    l51_df.to_csv(OUT_DIR / "w2_b2_l51_integration.csv", index=False)
    print("\n=== L5.1 CORRELATION & EMPTY-DAY FILL + 09:25 YIELD ===")
    print("Correlations (80bps):", json.dumps(corrs))
    print(l51_df[l51_df["bps"].isin([80, 120])][["Variant", "bps", "Window", "L51_Base_mult", "Fill_Yield_mult", "Fill_Yield_MDD", "Fill_NoYield_mult", "n_l51_disp", "n_yields", "n_w2_fills"]].to_string(index=False))

    # Save trade ledgers (Node2A Paofu & Node1 Early at 80bps)
    fill_cache["V2_N2A_PAOFU_BREAK"]["ew1_tr_80"].to_csv(OUT_DIR / "trades_best.csv", index=False)
    fill_cache["V1_N1_EARLY_940"]["ew1_tr_80"].to_csv(OUT_DIR / "trades_n1_early_80bps.csv", index=False)
    (OUT_DIR / "_cache/l51_corrs.json").write_text(json.dumps(corrs, indent=2), encoding="utf-8")
    print(f"\n[Step2a Complete] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
