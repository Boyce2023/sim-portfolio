#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from step1c_pwl_and_paired_exit_isval import score_variants  # noqa: E402
from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, build_exec_px, calc_fee_rates, trace_swing_trade  # noqa: E402
from w1b_pit_builder import build_clean_20cm_mother_pool  # noqa: E402
from w1b_eval_lib import build_pool_by_ent, eval_ew_pool, eval_k_slot_swing, eval_l51_fill_and_yield, slice_metrics  # noqa: E402


def load_full_data() -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    z = np.load(CACHE_DIR / "w1b_px_20261210.npz", allow_pickle=False)
    px = {k: z[k] for k in z.files}
    px["T"] = len(px["dates"])
    px["N"] = len(px["codes"])
    px["d2i"] = {str(d): i for i, d in enumerate(px["dates"])}
    px["c2m"] = {str(c): j for j, c in enumerate(px["codes"])}
    z.close()
    df = pd.read_parquet(CACHE_DIR / "w1b_panel_20261210.parquet").sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    with open(CACHE_DIR / "l51_traces_20261202.pkl", "rb") as f:
        l51_data = pickle.load(f)
    return px, df, l51_data


def eval_full_d15(
    nm: str, spec: dict[str, Any], exit_mode: str, cut_thr: float, adv_min: float,
    df: pd.DataFrame, px: dict[str, Any], i1_cut: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50.0).to_numpy(np.float64)
    glo, ghi = spec["gap"]
    m = spec["mask"] & (gap >= glo) & (gap <= ghi)
    if adv_min >= 0:
        m = m & (adv >= adv_min)
    pool = build_pool_by_ent(df, m, spec["sc"], spec["tie"], i1_cut)

    windows = [
        ("IS_21_23", "2021-01-04", "2023-12-31", True),
        ("VAL_24_25_EX924", "2024-01-01", "2025-12-31", True),
        ("VAL_24_25_FULL", "2024-01-01", "2025-12-31", False),
        ("OOS_26_1202", "2026-01-01", "2026-12-02", True),
        ("OOS_26_FULL", "2026-01-01", "2026-12-10", True),
        ("FULL_21_26_EX924", "2021-01-04", "2026-12-10", True),
        ("FULL_21_26_ALL", "2021-01-04", "2026-12-10", False),
    ]

    rows: list[dict[str, Any]] = []
    vecs_30_80: dict[str, Any] = {"pool": pool}
    for bps in (30, 80, 120):
        dr_p, hf_p, tr_p = eval_ew_pool(px, df, pool, exit_mode, cut_thr, float(bps), i1_cut, max_per_day=999, excl_924=False)
        dr_1, hf_1, tr_1 = eval_ew_pool(px, df, pool, exit_mode, cut_thr, float(bps), i1_cut, max_per_day=1, excl_924=False)
        dr_p_ex, hf_p_ex, tr_p_ex = eval_ew_pool(px, df, pool, exit_mode, cut_thr, float(bps), i1_cut, max_per_day=999, excl_924=True)
        dr_1_ex, hf_1_ex, tr_1_ex = eval_ew_pool(px, df, pool, exit_mode, cut_thr, float(bps), i1_cut, max_per_day=1, excl_924=True)
        dr_2s, hf_2s, tr_2s = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), 2, 0, i1_cut, excl_924=True)
        dr_1s, hf_1s, tr_1s = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), 1, 0, i1_cut, excl_924=True)
        dr_2s_all, hf_2s_all, tr_2s_all = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), 2, 0, i1_cut, excl_924=False)
        dr_1s_all, hf_1s_all, tr_1s_all = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), 1, 0, i1_cut, excl_924=False)
        if bps in (30, 80):
            vecs_30_80[f"ew1_dr_{bps}"] = dr_1_ex
            vecs_30_80[f"1s_dr_{bps}"] = dr_1s
            vecs_30_80[f"tr_1s_{bps}"] = tr_1s
            vecs_30_80[f"tr_2s_{bps}"] = tr_2s

        for wnm, lo, hi, ex924 in windows:
            if ex924:
                dr_px, hf_px, tr_px = dr_p_ex, hf_p_ex, tr_p_ex
                dr_1x, hf_1x, tr_1x = dr_1_ex, hf_1_ex, tr_1_ex
                dr_2x, hf_2x, tr_2x = dr_2s, hf_2s, tr_2s
                dr_1sx, hf_1sx, tr_1sx = dr_1s, hf_1s, tr_1s
            else:
                dr_px, hf_px, tr_px = dr_p, hf_p, tr_p
                dr_1x, hf_1x, tr_1x = dr_1, hf_1, tr_1
                dr_2x, hf_2x, tr_2x = dr_2s_all, hf_2s_all, tr_2s_all
                dr_1sx, hf_1sx, tr_1sx = dr_1s_all, hf_1s_all, tr_1s_all

            for port_nm, dr_v, hf_v, tr_v in [
                ("EW_Pool", dr_px, hf_px, tr_px),
                ("EW_Top1", dr_1x, hf_1x, tr_1x),
                ("2Slot", dr_2x, hf_2x, tr_2x),
                ("Act_1S", dr_1sx, hf_1sx, tr_1sx),
            ]:
                # Note: for OOS_26_*, Act_1S should start fresh at 2026-01-01 as well (avoid holding prior 2025 carry)
                if wnm.startswith("OOS_26") and port_nm in ("2Slot", "Act_1S"):
                    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
                    k_s = 2 if port_nm == "2Slot" else 1
                    dr_o, hf_o, tr_o = eval_k_slot_swing(px, df, pool, exit_mode, cut_thr, float(bps), k_s, i0_26, i1_cut, excl_924=ex924)
                    met = slice_metrics(dates[i0_26 : i1_cut + 1], dr_o, hf_o, c300[i0_26 : i1_cut + 1], tr_o, lo, hi, excl_924=ex924)
                else:
                    met = slice_metrics(dates, dr_v, hf_v, c300, tr_v, lo, hi, excl_924=ex924)
                rows.append({"Spec": nm, "Exit": exit_mode, "AdvMin": adv_min, "bps": bps, "Window": wnm, "Port": port_nm, **met})
    return rows, vecs_30_80


def paired_exit_mirror_all_windows(
    nm: str, spec: dict[str, Any], df: pd.DataFrame, px: dict[str, Any], i1_cut: int, top1_only: bool = True,
) -> pd.DataFrame:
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
        if et >= i1_cut - 1:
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
    ed_arr = np.array([e[2] for e in entries])
    wins = [
        ("IS_21_23", (ed_arr >= "2021-01-04") & (ed_arr <= "2023-12-31")),
        ("VAL_24_25", (ed_arr >= "2024-01-01") & (ed_arr <= "2025-12-31")),
        ("OOS_26", (ed_arr >= "2026-01-01") & (ed_arr <= "2026-12-10")),
    ]
    rows = []
    for bps in (30, 80, 120):
        cb, cs = calc_fee_rates(float(bps))
        rets_by_cfg: dict[str, np.ndarray] = {}
        trig_rates: dict[str, dict[str, float]] = {}
        for cnm, mode, thr in configs:
            arr = np.empty(len(entries), dtype=np.float64)
            trigs = np.zeros(len(entries), dtype=bool)
            for i, (et, m_j, _) in enumerate(entries):
                _, _, nr, rsn = trace_swing_trade(px, m_j, et, i1_cut, mode, thr, cb, cs)
                arr[i] = nr
                trigs[i] = (rsn == "ASYM_N1_CUT")
            rets_by_cfg[cnm] = arr
            trig_rates[cnm] = {wnm: float(trigs[wm].mean() * 100.0) if wm.any() else 0.0 for wnm, wm in wins}

        for cnm, mode, thr in configs:
            base_k = "E_D5" if mode == "ASYM_D5" else "E_D3"
            diff = (rets_by_cfg[cnm] - rets_by_cfg[base_k]) * 100.0
            for wnm, wm in wins:
                if not wm.any():
                    continue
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
                    "N1Cut%": round(trig_rates[cnm][wnm], 1) if mode.startswith("ASYM") else 0.0,
                })
    return pd.DataFrame(rows)


def run_mc50_param_perturbation(
    frozen: dict[str, Any], df: pd.DataFrame, px: dict[str, Any], i1_cut: int,
) -> dict[str, Any]:
    """Run 50x +-10% joint Monte Carlo perturbation of ALL core parameters & thresholds."""
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    rng = np.random.default_rng(42)
    base_p = frozen["core_params"]
    gap_all = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)

    out: dict[str, Any] = {}
    for vnm in ("V1_PWL_STRICT", "V2_PWL_MAINLINE", "V3_PWL_DECROWD"):
        vcfg = frozen["variants"][vnm]
        sp0 = score_variants(df, base_p)[vnm]
        m0 = sp0["mask"] & (gap_all >= vcfg["gap_lo"]) & (gap_all <= vcfg["gap_hi"])
        pool0 = build_pool_by_ent(df, m0, sp0["sc"], sp0["tie"], i1_cut)
        dr0, hf0, tr0 = eval_ew_pool(px, df, pool0, vcfg["exit_mode"], vcfg["cut_thr"], 80.0, i1_cut, max_per_day=1, excl_924=True)
        b_full = slice_metrics(dates, dr0, hf0, c300, tr0, "2021-01-04", "2026-12-10", True)
        b_oos = slice_metrics(dates, dr0, hf0, c300, tr0, "2026-01-01", "2026-12-10", True)

        full_m, oos_m, full_xs, oos_xs = [], [], [], []
        for _ in range(50):
            pp = {k: float(v) * (1.0 + rng.uniform(-0.10, 0.10)) for k, v in base_p.items()}
            pp["sw2_rk_cap"] = max(5.0, round(pp["sw2_rk_cap"]))
            glo = float(vcfg["gap_lo"]) * (1.0 + rng.uniform(-0.10, 0.10))
            ghi = float(vcfg["gap_hi"]) * (1.0 + rng.uniform(-0.10, 0.10))
            cthr = float(vcfg["cut_thr"]) * (1.0 + rng.uniform(-0.10, 0.10))
            sp_i = score_variants(df, pp)[vnm]
            mi = sp_i["mask"] & (gap_all >= glo) & (gap_all <= ghi)
            pi = build_pool_by_ent(df, mi, sp_i["sc"], sp_i["tie"], i1_cut)
            dri, hfi, tri = eval_ew_pool(px, df, pi, vcfg["exit_mode"], cthr, 80.0, i1_cut, max_per_day=1, excl_924=True)
            mf = slice_metrics(dates, dri, hfi, c300, tri, "2021-01-04", "2026-12-10", True)
            mo = slice_metrics(dates, dri, hfi, c300, tri, "2026-01-01", "2026-12-10", True)
            full_m.append(mf["mult"])
            oos_m.append(mo["mult"])
            full_xs.append(mf["ex300_pct"])
            oos_xs.append(mo["ex300_pct"])

        med_f = float(np.median(full_m))
        med_o = float(np.median(oos_m))
        ret_f = med_f / max(float(b_full["mult"]), 1e-9)
        ret_o = med_o / max(float(b_oos["mult"]), 1e-9)
        out[vnm] = {
            "base_full_ew1_80": b_full["mult"], "med_full_ew1_80": round(med_f, 4),
            "p10_full": round(float(np.percentile(full_m, 10)), 4), "p90_full": round(float(np.percentile(full_m, 90)), 4),
            "full_retention": round(ret_f, 3),
            "pct_beat_c300_full": round(float(np.mean(np.array(full_xs) > 0) * 100.0), 1),
            "base_oos_ew1_80": b_oos["mult"], "med_oos_ew1_80": round(med_o, 4),
            "p10_oos": round(float(np.percentile(oos_m, 10)), 4), "p90_oos": round(float(np.percentile(oos_m, 90)), 4),
            "oos_retention": round(ret_o, 3),
            "pct_beat_c300_oos": round(float(np.mean(np.array(oos_xs) > 0) * 100.0), 1),
        }
    return out


def run_physical_truncation_2024(df_full: pd.DataFrame, frozen: dict[str, Any]) -> dict[str, Any]:
    """Delete all rows > 2024-12-31 from ALL raw sources, rebuild features & scores, verify diff == 0.0."""
    cut = "2024-12-31"
    px_24 = build_exec_px(cut)
    df_24 = build_clean_20cm_mother_pool(px_24, cut)
    df_f24 = df_full[df_full["date"] <= cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    assert len(df_24) == len(df_f24), f"Row count mismatch: {len(df_24)} vs {len(df_f24)}"
    assert (df_24["date"].to_numpy() == df_f24["date"].to_numpy()).all()
    assert (df_24["code6"].to_numpy() == df_f24["code6"].to_numpy()).all()

    sp_24 = score_variants(df_24, frozen["core_params"])
    sp_f24 = score_variants(df_f24, frozen["core_params"])

    # Note: on 2024-12-31 itself, T+1 is unknown in truncated run, so compare buyable dates <= 2024-12-30 for T+1 picks,
    # and ALL dates <= 2024-12-31 for T-close signal scores!
    out: dict[str, Any] = {}
    for vnm in ("V1_PWL_STRICT", "V2_PWL_MAINLINE", "V3_PWL_DECROWD"):
        sc_diff = float(np.max(np.abs(sp_24[vnm]["sc"] - sp_f24[vnm]["sc"])))
        tie_diff = float(np.max(np.abs(sp_24[vnm]["tie"] - sp_f24[vnm]["tie"])))
        # T+1 buyable picks up to 2024-12-30 (where S+1 <= 2024-12-31)
        m_pre30 = df_24["date"].to_numpy() <= "2024-12-30"
        glo, ghi = sp_24[vnm]["gap"]
        g24 = df_24["t1_open_gap_pct"].fillna(99).to_numpy()
        gf = df_f24["t1_open_gap_pct"].fillna(99).to_numpy()
        k24 = sp_24[vnm]["mask"] & m_pre30 & (df_24["buyable_t1o"].to_numpy() == 1) & (g24 >= glo) & (g24 <= ghi)
        kf = sp_f24[vnm]["mask"] & m_pre30 & (df_f24["buyable_t1o"].to_numpy() == 1) & (gf >= glo) & (gf <= ghi)
        p24 = pd.DataFrame({"d": df_24.loc[k24, "date"], "c": df_24.loc[k24, "code6"], "sc": sp_24[vnm]["sc"][k24]}).sort_values(["d", "sc", "c"], ascending=[True, False, True]).drop_duplicates("d")
        pf = pd.DataFrame({"d": df_f24.loc[kf, "date"], "c": df_f24.loc[kf, "code6"], "sc": sp_f24[vnm]["sc"][kf]}).sort_values(["d", "sc", "c"], ascending=[True, False, True]).drop_duplicates("d")
        picks_ok = bool(p24.reset_index(drop=True).equals(pf.reset_index(drop=True)))
        out[vnm] = {
            "max_score_diff": sc_diff, "max_tie_diff": tie_diff,
            "picks_ok": picks_ok, "pass": bool(sc_diff == 0.0 and tie_diff == 0.0 and picks_ok),
        }
    del px_24, df_24, df_f24
    gc.collect()
    return out


def spot_check_5_extreme_trades(px: dict[str, Any], tr_df: pd.DataFrame, exit_mode: str, cut_thr: float, bps: float = 80.0) -> list[dict[str, Any]]:
    """Verify 5 extreme trades (top 3 winners + worst 2 losers) against raw a_daily + a_delisted_daily."""
    ad = pd.read_parquet(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close"])
    adl = pd.read_parquet(ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close"])
    raw = pd.concat([ad, adl], ignore_index=True)
    raw["ds"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.drop_duplicates(["ticker", "ds"], keep="first")
    cb, cs = calc_fee_rates(bps)

    s_df = tr_df.sort_values("ret", ascending=False)
    extremes = pd.concat([s_df.head(3), s_df.tail(2)], ignore_index=True)
    out = []
    for _, r in extremes.iterrows():
        c6 = str(r["code6"]).zfill(6)
        tk = f"{c6}.{'SH' if c6.startswith(('6', '9')) else 'SZ'}"
        d_in, d_out = str(r["entry_date"]), str(r["exit_date"])
        g_in = raw[(raw["ticker"] == tk) & (raw["ds"] == d_in)].iloc[0]
        g_out = raw[(raw["ticker"] == tk) & (raw["ds"] == d_out)].iloc[0]
        qr_in = (g_in["adj_close"] if pd.notna(g_in["adj_close"]) and g_in["adj_close"] > 0 else g_in["close"]) / g_in["close"]
        ao_raw = float(g_in["open"]) * float(qr_in)
        if r["reason"] in ("ASYM_N1_CUT", "DEFER_OPEN"):
            qr_out = (g_out["adj_close"] if pd.notna(g_out["adj_close"]) and g_out["adj_close"] > 0 else g_out["close"]) / g_out["close"]
            ex_raw = float(g_out["open"]) * float(qr_out)
        else:
            ex_raw = float(g_out["adj_close"] if pd.notna(g_out["adj_close"]) and g_out["adj_close"] > 0 else g_out["close"])
        nr_raw = (ex_raw * (1.0 - cs)) / (ao_raw * (1.0 + cb)) - 1.0
        diff = abs(float(r["ret"]) - nr_raw)
        out.append({
            "code6": c6, "name": str(r["name"]), "entry": d_in, "exit": d_out, "reason": str(r["reason"]),
            "bt_ret_pct": round(float(r["ret"]) * 100.0, 4),
            "raw_ret_pct": round(float(nr_raw) * 100.0, 4),
            "diff": float(f"{diff:.2e}"), "pass": bool(diff < 1e-6),
        })
    return out


def main() -> None:
    t0 = time.time()
    frozen = json.loads((OUT_DIR / "frozen_spec_isval.json").read_text(encoding="utf-8"))
    px, df, l51_data = load_full_data()
    i1_full = int(px["T"]) - 1
    i1_1202 = int(l51_data["i1_cut_1202"])
    dates = px["dates"]
    c300 = px["c300_c"]
    print(f"[Step2] Full data loaded: {len(df):,} rows ({df['date'].min()}..{df['date'].max()}), px T={px['T']} ({time.time()-t0:.1f}s)")

    # 1. Full D15 Blind Evaluation across IS / VAL / 2026 OOS / FULL
    specs = score_variants(df, frozen["core_params"])
    all_d15_rows: list[dict[str, Any]] = []
    vecs_cache: dict[str, dict[str, Any]] = {}

    for vnm, vcfg in frozen["variants"].items():
        rows, vcache = eval_full_d15(vnm, specs[vnm], vcfg["exit_mode"], vcfg["cut_thr"], vcfg["adv_min"], df, px, i1_full)
        all_d15_rows.extend(rows)
        vecs_cache[vnm] = vcache
        # Breadth gates on primary V1_PWL_STRICT & V2_PWL_MAINLINE
        if vnm in ("V1_PWL_STRICT", "V2_PWL_MAINLINE"):
            for adv_m in (30.0, 35.0, 40.0):
                b_rows, _ = eval_full_d15(f"{vnm}_ADV{int(adv_m)}", specs[vnm], vcfg["exit_mode"], vcfg["cut_thr"], adv_m, df, px, i1_full)
                all_d15_rows.extend(b_rows)

    d15_df = pd.DataFrame(all_d15_rows)
    d15_df.to_csv(OUT_DIR / "w1_b_full_d15_metrics.csv", index=False)

    # Print crisp D15 slice for 80bps & 120bps across key windows
    print("\n=== FULL BLIND D15 RESULTS (80bps & 120bps) ===")
    view = d15_df[(d15_df["bps"].isin([80, 120])) & (d15_df["Window"].isin(["IS_21_23", "VAL_24_25_EX924", "VAL_24_25_FULL", "OOS_26_1202", "OOS_26_FULL", "FULL_21_26_EX924"])) & (d15_df["Port"].isin(["EW_Pool", "EW_Top1", "2Slot", "Act_1S"]))]
    print(view[view["Spec"].isin(["V1_PWL_STRICT", "V1_PWL_STRICT_ADV35", "V2_PWL_MAINLINE", "V3_PWL_DECROWD"])][["Spec", "bps", "Window", "Port", "mult", "mdd_pct", "calmar", "wr_pct", "pnl_ratio", "ex3_mult", "ex300_pct", "n"]].to_string(index=False))

    # 2. Blind Paired Exit Difference Mirror across IS / VAL / 2026 OOS
    p_dfs = [
        paired_exit_mirror_all_windows("V1_PWL_STRICT_TOP1", specs["V1_PWL_STRICT"], df, px, i1_full, top1_only=True),
        paired_exit_mirror_all_windows("V2_PWL_MAINLINE_TOP1", specs["V2_PWL_MAINLINE"], df, px, i1_full, top1_only=True),
        paired_exit_mirror_all_windows("V3_PWL_DECROWD_TOP1", specs["V3_PWL_DECROWD"], df, px, i1_full, top1_only=True),
        paired_exit_mirror_all_windows("CANON_CLASS_B_POOL", specs["CANON_CLASS_B"], df, px, i1_full, top1_only=False),
    ]
    pair_all = pd.concat(p_dfs, ignore_index=True)
    pair_all.to_csv(OUT_DIR / "w1_b_paired_exit_full.csv", index=False)
    print("\n=== PAIRED EXIT MIRROR (80bps, IS vs VAL vs OOS_26) ===")
    print(pair_all[(pair_all["bps"] == 80) & (pair_all["Exit"].isin(["E_D1", "E_D3", "E_D5", "E_ASYM_D3_10", "E_ASYM_D5_10"]))][["Pool", "Exit", "Win", "N", "Mean_r%", "Delta_Mean_pp", "Delta_ExTop1_pp", "Chg_WR%", "N1Cut%"]].to_string(index=False))

    # 3. L5.1 Correlation + Empty-Day Fill & Unconditional Next-Day 09:25 Yield (2021-01-04..2026-12-02)
    l51_rows = []
    corr_summary: dict[str, Any] = {}
    for bps in (30, 80, 120):
        l51_tr = l51_data["traces_by_bps"][str(bps)]
        for vnm in ("V1_PWL_STRICT", "V2_PWL_MAINLINE", "V3_PWL_DECROWD"):
            vcfg = frozen["variants"][vnm]
            pool_1202 = build_pool_by_ent(
                df, specs[vnm]["mask"] & (df["t1_open_gap_pct"].fillna(99).to_numpy() >= vcfg["gap_lo"]) & (df["t1_open_gap_pct"].fillna(99).to_numpy() <= vcfg["gap_hi"]),
                specs[vnm]["sc"], specs[vnm]["tie"], i1_1202,
            )
            # Standalone W1B daily returns up to 2026-12-02 for correlation
            dr_w_ew1, _, _ = eval_ew_pool(px, df, pool_1202, vcfg["exit_mode"], vcfg["cut_thr"], float(bps), i1_1202, max_per_day=1, excl_924=True)
            res_y = eval_l51_fill_and_yield(px, df, pool_1202, l51_tr, vcfg["exit_mode"], vcfg["cut_thr"], float(bps), 0, i1_1202, yield_at_0925=True, excl_924=True)
            res_n = eval_l51_fill_and_yield(px, df, pool_1202, l51_tr, vcfg["exit_mode"], vcfg["cut_thr"], float(bps), 0, i1_1202, yield_at_0925=False, excl_924=True)

            if bps == 80:
                m_ex924 = ~((dates[: i1_1202 + 1] >= CUTOFF_924_LO) & (dates[: i1_1202 + 1] <= CUTOFF_924_HI))
                l_dr = res_y["l51_dr"][m_ex924]
                w_dr = dr_w_ew1[m_ex924]
                m_act = (res_y["l51_hf"][m_ex924] > 0) | (np.abs(w_dr) > 0)
                corr_summary[vnm] = {
                    "corr_all_days_80bps": round(float(np.corrcoef(l_dr, w_dr)[0, 1]), 4),
                    "corr_active_days_80bps": round(float(np.corrcoef(l_dr[m_act], w_dr[m_act])[0, 1]), 4),
                }

            for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"), ("OOS26_1202", "2026-01-01", "2026-12-02"), ("FULL_1202", "2021-01-04", "2026-12-02")]:
                # Note: for OOS26_1202, evaluate fresh 1-slot starting 2026-01-01
                if wnm == "OOS26_1202":
                    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
                    ry_w = eval_l51_fill_and_yield(px, df, pool_1202, l51_tr, vcfg["exit_mode"], vcfg["cut_thr"], float(bps), i0_26, i1_1202, yield_at_0925=True, excl_924=True)
                    rn_w = eval_l51_fill_and_yield(px, df, pool_1202, l51_tr, vcfg["exit_mode"], vcfg["cut_thr"], float(bps), i0_26, i1_1202, yield_at_0925=False, excl_924=True)
                    d_s, c_s = dates[i0_26 : i1_1202 + 1], c300[i0_26 : i1_1202 + 1]
                    m_base = slice_metrics(d_s, ry_w["l51_dr"], ry_w["l51_hf"], c_s, pd.DataFrame(), lo, hi, True)
                    m_y = slice_metrics(d_s, ry_w["comb_dr"], ry_w["comb_hf"], c_s, pd.DataFrame(), lo, hi, True)
                    m_n = slice_metrics(d_s, rn_w["comb_dr"], rn_w["comb_hf"], c_s, pd.DataFrame(), lo, hi, True)
                    disp_y, yld_cnt, fill_cnt = ry_w["n_l51_displaced"], ry_w["n_yields"], len(ry_w["w1b_fill_trades"])
                else:
                    d_s, c_s = dates[: i1_1202 + 1], c300[: i1_1202 + 1]
                    m_base = slice_metrics(d_s, res_y["l51_dr"], res_y["l51_hf"], c_s, pd.DataFrame(), lo, hi, True)
                    m_y = slice_metrics(d_s, res_y["comb_dr"], res_y["comb_hf"], c_s, pd.DataFrame(), lo, hi, True)
                    m_n = slice_metrics(d_s, res_n["comb_dr"], res_n["comb_hf"], c_s, pd.DataFrame(), lo, hi, True)
                    disp_y, yld_cnt, fill_cnt = res_y["n_l51_displaced"], res_y["n_yields"], len(res_y["w1b_fill_trades"])

                l51_rows.append({
                    "Variant": vnm, "bps": bps, "Window": wnm,
                    "L51_Base_mult": m_base["mult"], "L51_Base_MDD": m_base["mdd_pct"], "L51_Base_InMkt": m_base["in_mkt_pct"],
                    "Fill_Yield_mult": m_y["mult"], "Fill_Yield_MDD": m_y["mdd_pct"], "Fill_Yield_InMkt": m_y["in_mkt_pct"],
                    "Fill_NoYield_mult": m_n["mult"], "Fill_NoYield_MDD": m_n["mdd_pct"],
                    "n_l51_disp": disp_y, "n_yields": yld_cnt, "n_w1b_fills": fill_cnt,
                })

    l51_df = pd.DataFrame(l51_rows)
    l51_df.to_csv(OUT_DIR / "w1_b_l51_integration.csv", index=False)
    print("\n=== L5.1 CORRELATION & EMPTY-DAY FILL + 09:25 YIELD ===")
    print("Correlations (80bps):", corr_summary)
    print(l51_df[l51_df["bps"].isin([30, 80, 120]) & l51_df["Window"].isin(["IS", "VAL", "OOS26_1202", "FULL_1202"])].to_string(index=False))

    # 4. 50x +-10% Joint MC Parameter Perturbation
    mc50 = run_mc50_param_perturbation(frozen, df, px, i1_full)
    print("\n=== 50x +-10% JOINT PARAMETER PERTURBATION ===")
    print(json.dumps(mc50, indent=2))

    # 5. 2024-12-31 Physical Truncation Test
    trunc = run_physical_truncation_2024(df, frozen)
    print("\n=== 2024-12-31 PHYSICAL TRUNCATION TEST ===")
    print(json.dumps(trunc, indent=2))

    # 6. Spot check 5 extreme trades & save trades_best.csv (primary V1_PWL_STRICT EW_Top1 + 2Slot @ 80bps)
    tr_v1_80 = vecs_cache["V1_PWL_STRICT"]["tr_2s_80"]
    tr_v1_ew1 = vecs_cache["V1_PWL_STRICT"]["tr_1s_80"]
    spot5 = spot_check_5_extreme_trades(px, tr_v1_80 if not tr_v1_80.empty else tr_v1_ew1, "D3", -0.01, 80.0)
    print("\n=== SPOT CHECK 5 EXTREME TRADES VS RAW A_DAILY ===")
    print(pd.DataFrame(spot5).to_string(index=False))

    # Save canonical trades_best.csv (V1_PWL_STRICT 2Slot + Act_1S ledger at 80bps)
    _, _, tr_ew1_80 = eval_ew_pool(px, df, vecs_cache["V1_PWL_STRICT"]["pool"], "D3", -0.01, 80.0, i1_full, max_per_day=1, excl_924=True)
    tr_ew1_80.to_csv(OUT_DIR / "trades_best.csv", index=False)

    summary = {
        "frozen_spec": frozen,
        "corr_vs_l51": corr_summary,
        "mc50_perturbation": mc50,
        "truncation_2024_12_31": trunc,
        "spot_check_5_extreme": spot5,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "w1_b_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step2 Complete] Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
