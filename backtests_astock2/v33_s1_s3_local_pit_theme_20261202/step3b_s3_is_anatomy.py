#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_s3_is_anatomy.py
Strictly IS-only (2021-2024) PIT theme enrichment & anatomy/calibration for S3 (Main-Trend V3).
Uses s3_elig_trunc.parquet + NF_TRUNC + BD_TRUNC ONLY (zero OOS / zero 2025-2026 access).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import resource
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S1_LIB_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (
    str(DIR), str(S1_LIB_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_theme_panel as ptp  # noqa: E402
import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def enrich_s3_with_themes(df_s3: pd.DataFrame, nf_dir: Path, cutoff_date: str, include_ir: bool = False) -> pd.DataFrame:
    dates_need = set(df_s3["date"].astype(str).unique())
    panels = ptp.compute_pit_theme_day_panels(nf_dir, cutoff_date, dates_need, include_ir=include_ir)

    n = len(df_s3)
    thm_best_nm = np.full(n, "", dtype=object)
    thm_t5_r20 = np.full(n, np.nan, dtype=np.float32)
    thm_inst_aw = np.full(n, np.nan, dtype=np.float32)
    thm_inst_ew = np.full(n, np.nan, dtype=np.float32)
    thm_pab20 = np.full(n, np.nan, dtype=np.float32)
    thm_intra_r20 = np.full(n, np.nan, dtype=np.float32)
    thm_intra_r60 = np.full(n, np.nan, dtype=np.float32)
    thm_kpl_5d = np.zeros(n, dtype=np.int16)
    thm_kpl_1d = np.zeros(n, dtype=np.int16)
    thm_n_liq = np.zeros(n, dtype=np.int16)
    stk_kpl_1d = np.zeros(n, dtype=np.int8)
    stk_kpl_5d = np.zeros(n, dtype=np.int8)

    # Also compute daily theme t5_r20 rank among all valid themes on day ts
    day_thm_rk: dict[str, dict[str, int]] = {}
    for ds, pan in panels.items():
        ts_m = pan["theme_stats"]
        valid = [(pn, st["t5_r20"]) for pn, st in ts_m.items() if np.isfinite(st["t5_r20"]) and st["n_liq"] >= 5]
        valid.sort(key=lambda x: x[1], reverse=True)
        day_thm_rk[ds] = {pn: rk for rk, (pn, _) in enumerate(valid, 1)}

    thm_t5_rk = np.full(n, 999, dtype=np.int16)

    for ds, idxs in df_s3.groupby("date", sort=False).groups.items():
        pan = panels[str(ds)]
        tstats = pan["theme_stats"]
        stk_ent = pan["stk_entries"]
        k1_m = pan["kpl_1d_stk"]
        k5_m = pan["kpl_5d_stk"]
        rk_m = day_thm_rk[str(ds)]
        cut5 = float(df_s3.loc[idxs[0], "sw2_t5_cut5"])
        cut12 = float(df_s3.loc[idxs[0], "sw2_t5_cut12"])

        j_col = df_s3.loc[idxs, "j"].to_numpy(np.int32)
        for pos_i, r_idx in enumerate(idxs):
            j = int(j_col[pos_i])
            stk_kpl_1d[r_idx] = min(int(k1_m.get(j, 0)), 10)
            stk_kpl_5d[r_idx] = min(int(k5_m.get(j, 0)), 5)
            ents = stk_ent.get(j)
            if not ents:
                continue
            # Pick best theme maximizing S3 dual track utility: (t5_r20 rank / inst / intra_r20)
            best_key = None
            best_tpl = None
            for pn, rk1, rk5, rk20, rk60, in1, c1 in ents:
                st = tstats.get(pn)
                if st is None or not np.isfinite(st["t5_r20"]):
                    continue
                if (not include_ir) and st["src"] == "PIT_IR":
                    continue
                t5v = float(st["t5_r20"])
                ins = float(st["inst_aw"]) if np.isfinite(st["inst_aw"]) else -1.0
                trk = rk_m.get(pn, 999)
                # Rank by whether it beats cut5/cut12 + inst >= 0 + t5v + rk20
                tier = 2 if (t5v >= cut5 and ins >= 0.0) else (1 if (t5v >= cut12 and ins >= 0.0) else 0)
                k = (tier, 1 if ins >= 0.0 else 0, t5v, rk20)
                if best_key is None or k > best_key:
                    best_key = k
                    best_tpl = (pn, st, rk20, rk60, trk)
            if best_tpl is not None:
                pn, st, rk20, rk60, trk = best_tpl
                thm_best_nm[r_idx] = pn
                thm_t5_r20[r_idx] = st["t5_r20"]
                thm_inst_aw[r_idx] = st["inst_aw"]
                thm_inst_ew[r_idx] = st["inst_ew"]
                thm_pab20[r_idx] = st["pab20"]
                thm_intra_r20[r_idx] = rk20
                thm_intra_r60[r_idx] = rk60
                thm_kpl_5d[r_idx] = st["kpl_5d"]
                thm_kpl_1d[r_idx] = st["kpl_1d"]
                thm_n_liq[r_idx] = st["n_liq"]
                thm_t5_rk[r_idx] = trk

    out = df_s3.copy()
    out["thm_best_name"] = thm_best_nm
    out["thm_t5_r20"] = thm_t5_r20
    out["thm_t5_rk"] = thm_t5_rk
    out["thm_inst_aw"] = thm_inst_aw
    out["thm_inst_ew"] = thm_inst_ew
    out["thm_pab20"] = thm_pab20
    out["thm_intra_r20"] = thm_intra_r20
    out["thm_intra_r60"] = thm_intra_r60
    out["thm_kpl_5d"] = thm_kpl_5d
    out["thm_kpl_1d"] = thm_kpl_1d
    out["thm_n_liq"] = thm_n_liq
    out["stk_kpl_1d"] = stk_kpl_1d
    out["stk_kpl_5d"] = stk_kpl_5d
    return out


def score_s3_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Compute S3 Dual-Track variants cleanly (only coarse structural levers)."""
    out = df.copy()
    # Original components
    r1 = out["R1_cycle_180d"].to_numpy(np.int32)
    r2_orig = out["r2_noamt"].to_numpy(np.int32)
    r3 = out["r3_trim"].to_numpy(np.int32)
    r4_orig = out["R4_inst_lead3_t1"].to_numpy(np.int32)
    r7 = out["R7_chip_dual"].to_numpy(np.int32)
    r8 = out["R8_20cm_washout"].to_numpy(np.int32)
    r9_orig = out["R9_crowd_inst"].to_numpy(np.int32)

    il_sw2 = out["sw2_inst_lead3_t1"].to_numpy(np.float64)
    t5_rk_sw2 = out["sw2_t5_rk"].to_numpy(np.int32)
    il_sw2_pos = np.isfinite(il_sw2) & (il_sw2 >= 0.0)
    sec_orig = np.where((t5_rk_sw2 <= 5) & il_sw2_pos, 12, np.where((t5_rk_sw2 <= 12) & il_sw2_pos, 6, np.where(t5_rk_sw2 <= 25, 0, -10)))
    base_core = 50 + r1 + r3 + r7 + r8  # independent of sector/theme!

    # Theme track stats
    t5_thm = out["thm_t5_r20"].to_numpy(np.float64)
    cut5 = out["sw2_t5_cut5"].to_numpy(np.float64)
    cut12 = out["sw2_t5_cut12"].to_numpy(np.float64)
    cut25 = out["sw2_t5_cut25"].to_numpy(np.float64)
    il_thm = out["thm_inst_aw"].to_numpy(np.float64)
    il_thm_pos = np.isfinite(il_thm) & (il_thm >= 0.0)
    has_thm = out["thm_n_liq"].to_numpy(np.int32) >= 5
    thm_pab = out["thm_pab20"].fillna(0.0).to_numpy(np.float64)
    thm_k5 = out["thm_kpl_5d"].to_numpy(np.int32)

    # Theme Sec_G5 equivalent
    thm_sec_bonus = np.where(
        has_thm & np.isfinite(t5_thm),
        np.where((t5_thm >= cut5) & il_thm_pos, 12, np.where((t5_thm >= cut12) & il_thm_pos, 6, np.where(t5_thm >= cut25, 0, -10))),
        -10,
    )
    # T3A_SecOnly: take max(SW2 sec_bonus, THM sec_bonus)
    sec_dual = np.maximum(sec_orig, thm_sec_bonus)
    out["sc_T3A_sec"] = base_core + r2_orig + r4_orig + r9_orig + sec_dual

    # T3A_Sec_Intra: also upgrade R2 (intra_r20 / intra_r60) via max(sw2, thm) when theme qualified
    i20_sw = out["i20"].to_numpy(np.float64)
    i60_sw = out["i60"].to_numpy(np.float64)
    i20_th = out["thm_intra_r20"].to_numpy(np.float64)
    i60_th = out["thm_intra_r60"].to_numpy(np.float64)
    thm_qual = has_thm & np.isfinite(t5_thm) & (t5_thm >= cut12) & il_thm_pos
    i20_best = np.where(thm_qual & np.isfinite(i20_th), np.maximum(np.nan_to_num(i20_sw, nan=-1.0), i20_th), i20_sw)
    i60_best = np.where(thm_qual & np.isfinite(i60_th), np.maximum(np.nan_to_num(i60_sw, nan=-1.0), i60_th), i60_sw)
    fi20 = np.isfinite(i20_best)
    r2_dual = np.where(fi20 & (i20_best >= 0.85), 8, np.where(fi20 & (i20_best >= 0.65), 5, np.where(fi20 & (i20_best < 0.45), -4, 0))) + np.where(np.isfinite(i60_best) & (i60_best >= 0.75), 4, 0)
    out["sc_T3A_sec_intra"] = base_core + r2_dual + r4_orig + r9_orig + sec_dual

    # T3A_FullDual: also take max(il_sw2, il_thm) for R4_lead & R9_crowd_inst when theme active & t5 >= cut12
    il_best = np.where(has_thm & np.isfinite(il_thm) & np.isfinite(t5_thm) & (t5_thm >= cut12), np.fmax(il_sw2, il_thm), il_sw2)
    r4_dual = np.where(np.isfinite(il_best), np.where(il_best >= 0.50, 12, np.where(il_best > 0.0, 6, -12)), -6)
    fc = out["fh_cnt"].to_numpy(np.float64)
    pm = out["pm_prev4q"].to_numpy(np.float64)
    dist_b = np.isfinite(il_best) & (il_best < 0.0)
    tier_hi = (fc >= 200.0) & (pm >= 3.0)
    tier_lo = (fc >= 120.0) & (pm >= 2.0) & (~tier_hi)
    r9_base = np.where(dist_b & tier_hi, -8, np.where(dist_b & tier_lo, -4, 0))
    r9_dual = np.where((fc >= 200.0) & (pm >= 2.0), np.where(dist_b, -10, -6), r9_base)
    out["sc_T3A_full"] = base_core + r2_dual + r4_dual + r9_dual + sec_dual

    # T3B_KPL_Resonance: KPL mainline pulse (thm_kpl_5d >= 3 & thm_pab >= 0.50) or stk_kpl_5d >= 1
    kpl_res = np.where((thm_k5 >= 5) & (thm_pab >= 0.55), 6, np.where((thm_k5 >= 2) | (out["stk_kpl_5d"].to_numpy() > 0), 3, 0))
    out["sc_T3B_full_kpl"] = out["sc_T3A_full"] + kpl_res
    out["sc_T3B_sec_kpl"] = out["sc_T3A_sec"] + kpl_res
    return out


def build_s3_sigs_from_df(ctx: dict, df_sub: pd.DataFrame, score_col: str, thr: int, top_k: int = 5) -> dict[int, list[dict]]:
    env = ctx["env"]
    d2ts = ctx["_d2ts"]
    tk2m = ctx["_tk2m"]
    sub = df_sub[df_sub[score_col] >= thr].copy()
    if sub.empty:
        return {}
    sub = sub.sort_values(["date", score_col, "brk180", "amt20_yi", "j"], ascending=[True, False, False, False, True])
    sigs: dict[int, list[dict]] = {}
    for ds, g in sub.groupby("date", sort=False):
        ts = d2ts.get(str(ds))
        if ts is None or ts >= env.T - 1:
            continue
        lst = []
        for rk, row in enumerate(g.head(top_k).itertuples(index=False), 1):
            m = tk2m.get(str(row.ticker))
            if m is None:
                continue
            lst.append({
                "m": int(m),
                "score": int(getattr(row, score_col)),
                "rank": rk,
                "buyable_next": bool(row.buyable_next),
                "gap_pct": float(row.gap_pct) if np.isfinite(row.gap_pct) else 0.0,
                "name": str(row.name),
                "sw2": str(row.sw2),
            })
        if lst:
            sigs[int(ts)] = lst
    return sigs


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(DIR / "s3_elig_trunc.parquet")
    df_is = enrich_s3_with_themes(df_is, lib.NF_TRUNC, "2024-12-31", include_ir=False)
    df_is = score_s3_variants(df_is)
    print(f"[Enriched S3 IS] rows={len(df_is)} dates={df_is['date'].nunique()} RSS={rss_mb()} MB sec={round(time.time()-t0, 1)}")

    # 1. IS cross-sectional / top-pick anatomy
    is_buy = df_is[df_is["buyable_next"] & df_is["fwd_10d_net"].notna()].copy()
    print("\n=== S3 IS (2021-2024) Anatomy (buyable_next) ===")
    for col in ["score", "sc_T3A_sec", "sc_T3A_sec_intra", "sc_T3A_full", "sc_T3B_sec_kpl", "sc_T3B_full_kpl"]:
        for thr in [114, 118, 122]:
            sub = is_buy[is_buy[col] >= thr]
            top1 = sub.sort_values(["date", col, "brk180", "amt20_yi", "j"], ascending=[True, False, False, False, True]).groupby("date").first()
            if len(top1):
                print(f"  {col:18s} >= {thr} | all_pass n={len(sub):5d} m10={sub['fwd_10d_net'].mean():+5.2f}% | daily_top1 n={len(top1):3d} wr10={(top1['fwd_10d_net']>0).mean()*100:5.1f}% m10={top1['fwd_10d_net'].mean():+5.2f}%")

    # 2. Full sim_v32 IS backtest (Standalone S3 H=10 + Merged V3.3)
    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, df_is, cutoff_str="2024-12-31")
    # Also attach S1 C_sec_lead_125 in IS
    df_s1 = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_s1_is = lib.compute_candidate_scores(df_s1[df_s1["date"] <= "2024-12-31"].copy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, df_s1_is, cutoff_str="2024-12-31")
    s1_ovr = lib.build_s1_sigs_from_df(ctx_t, df_s1_is, "sc_C_sector_leader", 125, 5)
    env = ctx_t["env"]

    print("\n=== S3 IS Simulation (Standalone S3 H=10 & Merged V3.3, Mode_B 30 bps) ===")
    for nm, col, thrs in [
        ("ORIG_S3_C", "score", [118]),
        ("T3A_sec", "sc_T3A_sec", [116, 118, 120, 122]),
        ("T3A_sec_intra", "sc_T3A_sec_intra", [116, 118, 120, 122]),
        ("T3A_full", "sc_T3A_full", [118, 120, 122, 124]),
        ("T3B_sec_kpl", "sc_T3B_sec_kpl", [118, 120, 122, 124]),
        ("T3B_full_kpl", "sc_T3B_full_kpl", [120, 122, 124, 126]),
    ]:
        for thr in thrs:
            ovr = dict(ctx_t["sigs"])
            ovr["S1"] = s1_ovr
            ovr["S3"] = build_s3_sigs_from_df(ctx_t, df_is, col, thr, top_k=5)
            sp_s3 = {"S3": ("S3", thr, 10)}
            sp_v = dict(vs.V32_SPEC); sp_v["S1"] = ("S1", 125, 40); sp_v["S3"] = ("S3", thr, 10)
            rs3, _ = vs.sim_v32(ctx_t, strat_spec=sp_s3, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S3",), s5a_mode="skip", sigs_override=ovr)
            rv, _ = vs.sim_v32(ctx_t, strat_spec=sp_v, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            e3 = lib.eval_windows(env, rs3, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            ev = lib.eval_windows(env, rv, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            print(f"  {nm:15s} thr={thr:3d} | S3: n={e3['n_trades']:2d} wr={e3['win_rate_pct']:5.1f}% mean={e3['mean_ret_pct']:+5.2f}% mult={e3['mult']:6.3f}x ex3={e3['ex_top3_mult']:5.3f}x mdd={e3['mdd_pct']:6.2f}% | V33: n={ev['n_trades']:2d}(S3={ev['n_S3']:2d}) mult={ev['mult']:6.3f}x ex3={ev['ex_top3_mult']:5.3f}x mdd={ev['mdd_pct']:6.2f}% cal={ev['calmar']:.2f}")

    print(f"\nElapsed: {round(time.time()-t0, 1)}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
