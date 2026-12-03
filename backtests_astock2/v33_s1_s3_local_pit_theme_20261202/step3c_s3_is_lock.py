#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3c_s3_is_lock.py
Strictly IS-only (2021-01-04 .. 2024-12-31) calibration & lock of S3 (Main-Trend V3)
Dual-Track (SW2 + KPL PIT Theme, NOISE_RE filtered, in_20d & kpl_20d_stk gated)
using s3_elig_trunc.parquet + NF_TRUNC + BD_TRUNC ONLY (zero OOS leakage).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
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


def enrich_s3_with_themes_v2(df_s3: pd.DataFrame, nf_dir: Path, cutoff_date: str, include_ir: bool = False) -> pd.DataFrame:
    """Enrich S3 dataframe with KPL/PIT theme metrics including in_20d per-theme recency & kpl_20d_stk."""
    dates_need = set(df_s3["date"].astype(str).unique())
    panels = ptp.compute_pit_theme_day_panels(nf_dir, cutoff_date, dates_need, include_ir=include_ir)

    n = len(df_s3)
    thm_best_nm = np.full(n, "", dtype=object)
    thm_t5_r20 = np.full(n, np.nan, dtype=np.float32)
    thm_inst_aw = np.full(n, np.nan, dtype=np.float32)
    thm_pab20 = np.full(n, np.nan, dtype=np.float32)
    thm_intra_r20 = np.full(n, np.nan, dtype=np.float32)
    thm_intra_r60 = np.full(n, np.nan, dtype=np.float32)
    thm_kpl_5d = np.zeros(n, dtype=np.int16)
    thm_kpl_1d = np.zeros(n, dtype=np.int16)
    thm_n_liq = np.zeros(n, dtype=np.int16)
    thm_best_in20 = np.zeros(n, dtype=np.int8)

    # Also best theme specifically among themes where the stock itself pulsed in last 20d (in20 == 1)
    act_nm = np.full(n, "", dtype=object)
    act_t5_r20 = np.full(n, np.nan, dtype=np.float32)
    act_inst_aw = np.full(n, np.nan, dtype=np.float32)
    act_intra_r20 = np.full(n, np.nan, dtype=np.float32)
    act_intra_r60 = np.full(n, np.nan, dtype=np.float32)
    act_n_liq = np.zeros(n, dtype=np.int16)

    stk_kpl_1d = np.zeros(n, dtype=np.int8)
    stk_kpl_5d = np.zeros(n, dtype=np.int8)
    stk_kpl_20d = np.zeros(n, dtype=np.int8)

    j_arr = df_s3["j"].to_numpy(np.int32)
    cut5_arr = df_s3["sw2_t5_cut5"].to_numpy(np.float64)
    cut12_arr = df_s3["sw2_t5_cut12"].to_numpy(np.float64)

    for ds, idxs in df_s3.groupby("date", sort=False).groups.items():
        pan = panels[str(ds)]
        tstats = pan["theme_stats"]
        stk_ent = pan["stk_entries"]
        k1_m = pan["kpl_1d_stk"]
        k5_m = pan["kpl_5d_stk"]
        k20_m = pan["kpl_20d_stk"]
        cut5 = float(cut5_arr[idxs[0]])
        cut12 = float(cut12_arr[idxs[0]])

        for r_idx in idxs:
            j = int(j_arr[r_idx])
            stk_kpl_1d[r_idx] = min(int(k1_m.get(j, 0)), 10)
            stk_kpl_5d[r_idx] = min(int(k5_m.get(j, 0)), 5)
            stk_kpl_20d[r_idx] = min(int(k20_m.get(j, 0)), 20)
            ents = stk_ent.get(j)
            if not ents:
                continue

            best_key = None
            best_tpl = None
            act_key = None
            act_tpl = None
            for pn, rk1, rk5, rk20, rk60, in1, in20, c1 in ents:
                st = tstats.get(pn)
                if st is None or not np.isfinite(st["t5_r20"]):
                    continue
                if (not include_ir) and st["src"] == "PIT_IR":
                    continue
                t5v = float(st["t5_r20"])
                ins = float(st["inst_aw"]) if np.isfinite(st["inst_aw"]) else -1.0
                tier = 2 if (t5v >= cut5 and ins >= 0.0) else (1 if (t5v >= cut12 and ins >= 0.0) else 0)
                k = (tier, 1 if ins >= 0.0 else 0, t5v, rk20, pn)
                if best_key is None or k > best_key:
                    best_key = k
                    best_tpl = (pn, st, rk20, rk60, in20)
                if in20 > 0:
                    if act_key is None or k > act_key:
                        act_key = k
                        act_tpl = (pn, st, rk20, rk60)

            if best_tpl is not None:
                pn, st, rk20, rk60, in20 = best_tpl
                thm_best_nm[r_idx] = pn
                thm_t5_r20[r_idx] = st["t5_r20"]
                thm_inst_aw[r_idx] = st["inst_aw"]
                thm_pab20[r_idx] = st["pab20"]
                thm_intra_r20[r_idx] = rk20
                thm_intra_r60[r_idx] = rk60
                thm_kpl_5d[r_idx] = st["kpl_5d"]
                thm_kpl_1d[r_idx] = st["kpl_1d"]
                thm_n_liq[r_idx] = st["n_liq"]
                thm_best_in20[r_idx] = in20

            if act_tpl is not None:
                pn, st, rk20, rk60 = act_tpl
                act_nm[r_idx] = pn
                act_t5_r20[r_idx] = st["t5_r20"]
                act_inst_aw[r_idx] = st["inst_aw"]
                act_intra_r20[r_idx] = rk20
                act_intra_r60[r_idx] = rk60
                act_n_liq[r_idx] = st["n_liq"]

    del panels
    gc.collect()

    out = df_s3.copy()
    out["thm_best_name"] = thm_best_nm
    out["thm_t5_r20"] = thm_t5_r20
    out["thm_inst_aw"] = thm_inst_aw
    out["thm_pab20"] = thm_pab20
    out["thm_intra_r20"] = thm_intra_r20
    out["thm_intra_r60"] = thm_intra_r60
    out["thm_kpl_5d"] = thm_kpl_5d
    out["thm_kpl_1d"] = thm_kpl_1d
    out["thm_n_liq"] = thm_n_liq
    out["thm_best_in20"] = thm_best_in20
    out["act_nm"] = act_nm
    out["act_t5_r20"] = act_t5_r20
    out["act_inst_aw"] = act_inst_aw
    out["act_intra_r20"] = act_intra_r20
    out["act_intra_r60"] = act_intra_r60
    out["act_n_liq"] = act_n_liq
    out["stk_kpl_1d"] = stk_kpl_1d
    out["stk_kpl_5d"] = stk_kpl_5d
    out["stk_kpl_20d"] = stk_kpl_20d
    return out


def score_s3_locked_candidates(out: pd.DataFrame) -> pd.DataFrame:
    df = out.copy()
    r1 = df["R1_cycle_180d"].to_numpy(np.int32)
    r2_orig = df["r2_noamt"].to_numpy(np.int32)
    r3 = df["r3_trim"].to_numpy(np.int32)
    r4_orig = df["R4_inst_lead3_t1"].to_numpy(np.int32)
    r7 = df["R7_chip_dual"].to_numpy(np.int32)
    r8 = df["R8_20cm_washout"].to_numpy(np.int32)
    r9_orig = df["R9_crowd_inst"].to_numpy(np.int32)

    il_sw2 = df["sw2_inst_lead3_t1"].to_numpy(np.float64)
    t5_rk_sw2 = df["sw2_t5_rk"].to_numpy(np.int32)
    il_sw2_pos = np.isfinite(il_sw2) & (il_sw2 >= 0.0)
    sec_orig = np.where((t5_rk_sw2 <= 5) & il_sw2_pos, 12, np.where((t5_rk_sw2 <= 12) & il_sw2_pos, 6, np.where(t5_rk_sw2 <= 25, 0, -10)))
    base_core = 50 + r1 + r3 + r7 + r8

    has_thm = df["thm_n_liq"].to_numpy(np.int32) >= 5
    has_act = df["act_n_liq"].to_numpy(np.int32) >= 5
    k5 = df["stk_kpl_5d"].to_numpy(np.int32)
    k20 = df["stk_kpl_20d"].to_numpy(np.int32)

    # Pure in20-gated theme sec_bonus (prevents 250d stale concept inflation)
    cut5 = df["sw2_t5_cut5"].to_numpy(np.float64)
    cut12 = df["sw2_t5_cut12"].to_numpy(np.float64)
    cut25 = df["sw2_t5_cut25"].to_numpy(np.float64)
    act_t5 = df["act_t5_r20"].to_numpy(np.float64)
    act_ins = df["act_inst_aw"].to_numpy(np.float64)
    act_ins_pos = np.isfinite(act_ins) & (act_ins >= 0.0)
    act_sec = np.where(
        has_act & np.isfinite(act_t5),
        np.where((act_t5 >= cut5) & act_ins_pos, 12, np.where((act_t5 >= cut12) & act_ins_pos, 6, np.where(act_t5 >= cut25, 0, -10))),
        -10,
    )
    sec_dual_in20 = np.maximum(sec_orig, act_sec)

    i20_sw = df["i20"].to_numpy(np.float64)
    i60_sw = df["i60"].to_numpy(np.float64)
    i20_act = df["act_intra_r20"].to_numpy(np.float64)
    i60_act = df["act_intra_r60"].to_numpy(np.float64)
    act_qual = has_act & np.isfinite(act_t5) & (act_t5 >= cut12) & act_ins_pos
    i20_best = np.where(act_qual & np.isfinite(i20_act), np.maximum(np.nan_to_num(i20_sw, nan=-1.0), i20_act), i20_sw)
    i60_best = np.where(act_qual & np.isfinite(i60_act), np.maximum(np.nan_to_num(i60_sw, nan=-1.0), i60_act), i60_sw)
    fi20 = np.isfinite(i20_best)
    r2_dual_in20 = np.where(fi20 & (i20_best >= 0.85), 8, np.where(fi20 & (i20_best >= 0.65), 5, np.where(fi20 & (i20_best < 0.45), -4, 0))) + np.where(np.isfinite(i60_best) & (i60_best >= 0.75), 4, 0)

    # 1. T3_NoOrphan: penalize no-KPL-theme orphan (-6) on top of ORIG
    orig_sc = df["score"].to_numpy(np.int32)
    df["sc_T3_no_orphan"] = orig_sc + np.where(~has_thm, -6, 0)

    # 2. T3_KPL5d_Guard: +4 if stk_kpl_5d > 0, -6 if ~has_thm (on top of ORIG)
    df["sc_T3_kpl5_guard"] = orig_sc + np.where(k5 > 0, 4, np.where(~has_thm, -6, 0))

    # 3. T3_KPL5d_Strong: +6 if stk_kpl_5d > 0, -6 if ~has_thm (on top of ORIG)
    df["sc_T3_kpl5_strong"] = orig_sc + np.where(k5 > 0, 6, np.where(~has_thm, -6, 0))

    # 4. T3_Dual_in20_Pure: in20-gated Sec_G5 + R2 Dual-Track (zero bonus/penalty)
    df["sc_T3_dual_in20"] = base_core + r2_dual_in20 + r4_orig + r9_orig + sec_dual_in20

    # 5. T3_Dual_in20_Guard: in20-gated Dual-Track + +4 kpl_5d / -6 ~has_thm
    df["sc_T3_dual_in20_guard"] = df["sc_T3_dual_in20"] + np.where(k5 > 0, 4, np.where(~has_thm, -6, 0))

    # 6. T3_Dual_in20_Strict: in20-gated Dual-Track + -6 ~has_thm (cleanest rescue + orphan filter)
    df["sc_T3_dual_in20_no_orp"] = df["sc_T3_dual_in20"] + np.where(~has_thm, -6, 0)

    # 7. T3_KPL20d_Guard: +4 if k20 > 0, -6 if ~has_thm (check 20d vs 5d recency sensitivity)
    df["sc_T3_kpl20_guard"] = orig_sc + np.where(k20 > 0, 4, np.where(~has_thm, -6, 0))
    return df


def build_s3_sigs_from_df(ctx: dict, df: pd.DataFrame, score_col: str, thr: int, top_k: int = 5) -> dict:
    env = ctx["env"]
    d2t = {str(d): int(i) for i, d in enumerate(env.dates)}
    t2m = {str(tk): int(m) for m, tk in enumerate(env.tickers)}
    sub = df[df[score_col] >= thr].copy()
    if len(sub) == 0:
        return {}
    sub["t_idx"] = sub["date"].astype(str).map(d2t)
    sub["m_idx"] = sub["ticker"].astype(str).map(t2m)
    sub = sub[sub["t_idx"].notna() & sub["m_idx"].notna()].copy()
    sub["t_idx"] = sub["t_idx"].astype(int)
    sub["m_idx"] = sub["m_idx"].astype(int)
    sub = sub.sort_values(by=["t_idx", score_col], ascending=[True, False], kind="mergesort")
    sigs: dict[int, list[dict]] = {}
    for t_val, grp in sub.groupby("t_idx", sort=True):
        lst = []
        for rk, r in enumerate(grp.head(top_k).itertuples(index=False), 1):
            lst.append({
                "m": int(r.m_idx),
                "score": int(getattr(r, score_col)),
                "rank": rk,
                "buyable_next": bool(r.buyable_next),
                "gap_pct": float(r.gap_pct),
                "name": str(r.name),
                "sw2": str(r.sw2),
            })
        if lst:
            sigs[int(t_val)] = lst
    return sigs


def main() -> None:
    t0 = time.time()
    df_t = pd.read_parquet(DIR / "s3_elig_trunc.parquet")
    df_e = enrich_s3_with_themes_v2(df_t, lib.NF_TRUNC, "2024-12-31", include_ir=False)
    del df_t
    gc.collect()
    df_e = score_s3_locked_candidates(df_e)

    # Print updated IS Anatomy (with NOISE_RE + in_20d + kpl_20d)
    is_b = df_e[df_e["buyable_next"] & df_e["fwd_10d_net"].notna()].copy()
    print("=== IS S3 Anatomy (KPL_ONLY + NOISE_RE + in_20d) ===")
    orig = is_b[is_b["score"] >= 118]
    for lbl, sub in [
        ("ORIG S3 >= 118 (all)", orig),
        ("  has_thm (n_liq>=5)", orig[orig["thm_n_liq"] >= 5]),
        ("  ~has_thm (orphan)", orig[orig["thm_n_liq"] < 5]),
        ("  stk_kpl_5d > 0", orig[orig["stk_kpl_5d"] > 0]),
        ("  stk_kpl_20d > 0", orig[orig["stk_kpl_20d"] > 0]),
        ("  stk_kpl_20d == 0", orig[orig["stk_kpl_20d"] == 0]),
        ("RESCUED dual_in20>=118 & orig<118", is_b[(is_b["score"] < 118) & (is_b["sc_T3_dual_in20"] >= 118)]),
        ("RESCUED dual_in20_no_orp>=118 & orig<118", is_b[(is_b["score"] < 118) & (is_b["sc_T3_dual_in20_no_orp"] >= 118)]),
    ]:
        n = len(sub)
        wr = (sub["fwd_10d_net"] > 0).mean() * 100.0 if n else 0.0
        m10 = sub["fwd_10d_net"].mean() if n else 0.0
        med = sub["fwd_10d_net"].median() if n else 0.0
        print(f"  {lbl:42s}: n={n:4d} wr10={wr:5.1f}% m10={m10:+6.2f}% med10={med:+6.2f}%")

    # Keep only rows scoring >= 112 in ANY tested column before loading ctx (prevents RAM bloat!)
    cols_sc = [
        "score", "sc_T3_no_orphan", "sc_T3_kpl5_guard", "sc_T3_kpl5_strong",
        "sc_T3_dual_in20", "sc_T3_dual_in20_guard", "sc_T3_dual_in20_no_orp", "sc_T3_kpl20_guard",
    ]
    cols_keep = ["date", "ticker", "j", "name", "sw2", "r20", "buyable_next", "gap_pct", "thm_best_name", "act_nm", "stk_kpl_5d", "thm_n_liq"] + cols_sc
    df_slim = df_e.loc[df_e[cols_sc].max(axis=1) >= 112, cols_keep].copy().reset_index(drop=True)
    del df_e, is_b, orig
    gc.collect()

    # Load V3.3 S1 C_sec_lead_125 IS signals + ctx_t
    df_s1_is = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_s1_is = lib.compute_candidate_scores(df_s1_is[df_s1_is["date"] <= "2024-12-31"].copy().reset_index(drop=True))
    s1_keep = df_s1_is[df_s1_is["sc_C_sector_leader"] >= 125][["date", "ticker"]].copy()

    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    cand_u = pd.concat([df_slim[["date", "ticker"]], s1_keep]).drop_duplicates().reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, cand_u, cutoff_str="2024-12-31")
    del cand_u, s1_keep
    gc.collect()
    env = ctx_t["env"]

    s1_c125_sigs = lib.build_s1_sigs_from_df(ctx_t, df_s1_is, "sc_C_sector_leader", 125, top_k=5)
    del df_s1_is
    gc.collect()

    v33_base_spec = {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}

    # Parity check on BD_TRUNC S3
    s3_built_118 = build_s3_sigs_from_df(ctx_t, df_slim, "score", 118, top_k=5)
    s3_ctx_118 = {t: [x for x in v if x["score"] >= 118] for t, v in ctx_t["sigs"]["S3"].items() if any(x["score"] >= 118 for x in v)}
    assert set(s3_built_118.keys()) == set(s3_ctx_118.keys())
    print(f"[Parity S3>=118] exact match days={len(s3_ctx_118)} (0 diffs)")

    runs = [
        ("BASE_S3_C", "score", [116, 118, 120, 122]),
        ("T3_NO_ORPHAN", "sc_T3_no_orphan", [116, 118, 120, 122]),
        ("T3_KPL5_GUARD", "sc_T3_kpl5_guard", [116, 118, 120, 122]),
        ("T3_KPL5_STRONG", "sc_T3_kpl5_strong", [116, 118, 120, 122]),
        ("T3_DUAL_IN20", "sc_T3_dual_in20", [116, 118, 120, 122]),
        ("T3_DUAL_IN20_GRD", "sc_T3_dual_in20_guard", [116, 118, 120, 122]),
        ("T3_DUAL_IN20_ORP", "sc_T3_dual_in20_no_orp", [116, 118, 120, 122]),
        ("T3_KPL20_GUARD", "sc_T3_kpl20_guard", [116, 118, 120, 122]),
    ]

    print(f"\n=== IS (2021-2024) S3 Calibration (30 bps, Mode_B & Mode_A, V3.3 Base=5.342x) | RSS={rss_mb()} MB ===")
    for nm, col, thrs in runs:
        for thr in thrs:
            ovr = dict(ctx_t["sigs"])
            ovr["S1"] = s1_c125_sigs
            ovr["S3"] = build_s3_sigs_from_df(ctx_t, df_slim, col, thr, top_k=5)
            sp_s3 = {"S3": ("S3", thr, 10)}
            sp_v33 = dict(v33_base_spec); sp_v33["S3"] = ("S3", thr, 10)
            rs3_b, _ = vs.sim_v32(ctx_t, strat_spec=sp_s3, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S3",), s5a_mode="skip", sigs_override=ovr)
            rs3_a, _ = vs.sim_v32(ctx_t, strat_spec=sp_s3, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S3",), s5a_mode="skip", sigs_override=ovr)
            rv_b, _ = vs.sim_v32(ctx_t, strat_spec=sp_v33, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            es3 = lib.eval_windows(env, rs3_b, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            es3_a = lib.eval_windows(env, rs3_a, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            ev = lib.eval_windows(env, rv_b, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            print(f"  {nm:18s} thr={thr:3d} | S3_B: n={es3['n_trades']:2d} wr={es3['win_rate_pct']:5.1f}% mult={es3['mult']:6.3f}x ex3={es3['ex_top3_mult']:5.3f}x mdd={es3['mdd_pct']:6.2f}% cal={es3['calmar']:.2f} | S3_A={es3_a['mult']:7.2f}x | V33_B: mult={ev['mult']:6.3f}x (S3={ev['n_S3']:2d}) mdd={ev['mdd_pct']:6.2f}% cal={ev['calmar']:.2f}")

    print(f"\nDone in {round(time.time()-t0, 1)}s | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
