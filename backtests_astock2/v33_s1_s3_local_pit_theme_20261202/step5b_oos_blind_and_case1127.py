#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5b_oos_blind_and_case1127.py
Zero-tuning blind OOS (2025-01-01 .. 2026-11-27), 5Y, 6Y, and IS full evaluation
in a fresh low-RSS process:
  - Part 1: Standalone 7-metric tables (S1, S3, S4: Base SW2 vs PIT Theme Dual-Track, Mode B & Mode A)
  - Part 2: Merged 4-strategy single-slot V3.3 (100% single-slot, S2=S2_ROT1 baseline, R2 + s5a_strict)
  - 2026/11/27 Blind Case Study table print
Saves step5_results.json for Gate audit & report generation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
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

import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import step3c_s3_is_lock as s3l  # noqa: E402
import step4b_s4_is_anatomy as s4b  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def run_eval_pair(ctx: dict, strat_spec: dict, sigs_ovr: dict, arbiter_mode: str, yield_rule: str, s5a_fams: tuple[str, ...]) -> dict:
    env = ctx["env"]
    out = {}
    for m_key, m_str in [("Mode_B", "PURE_TIME_NO_SL"), ("Mode_A", "PEAK_IN_WINDOW")]:
        res, _ = vs.sim_v32(
            ctx,
            strat_spec=strat_spec,
            mode=m_str,
            arbiter_mode=arbiter_mode,
            yield_rule=yield_rule,
            s5a_target_fams=s5a_fams,
            s5a_mode="skip",
            sigs_override=sigs_ovr,
        )
        ev = lib.eval_windows(env, res, windows=lib.WINDOWS_4)
        tr = res["trades"].copy()
        out[m_key] = {
            "windows": ev,
            "trades": tr.to_dict("records") if len(tr) else [],
        }
    return out


def fmt_row(lbl: str, d: dict, m_key: str = "Mode_B") -> str:
    ev = d[m_key]["windows"]
    parts = [f"{lbl:22s} [{m_key}]"]
    for wk in ("IS", "OOS", "5Y", "6Y"):
        w = ev[wk]
        parts.append(
            f"{wk}: mult={w['mult']:7.3f}x ex3={w['ex_top3_mult']:6.3f}x n={w['n_trades']:2d} wr={w['win_rate_pct']:5.1f}% pr={w['payoff_ratio']:4.2f} mdd={w['mdd_pct']:6.2f}% cal={w['calmar']:5.2f} xcs={w['excess_csi300_pct']:+6.1f}%"
        )
    return " | ".join(parts)


def main() -> None:
    t0 = time.time()
    df_s1 = pd.read_parquet(DIR / "s1_theme_candidates_full.parquet")
    df_s3 = pd.read_parquet(DIR / "s3_theme_candidates_full.parquet")
    df_s4 = pd.read_parquet(DIR / "s4_theme_candidates_full.parquet")

    # Extend full context ONLY with candidates relevant to thresholds tested
    c_u = pd.concat([
        df_s1.loc[df_s1[["sc_C_sector_leader", "sc_T1B_k5", "sc_T1A_bnd_k1str", "sc_T1A_bnd_in20"]].max(axis=1) >= 115, ["date", "ticker"]],
        df_s3[["date", "ticker"]],
        df_s4[["date", "ticker"]],
    ]).drop_duplicates().reset_index(drop=True)

    ctx = vs.load_v32_context(lib.NF_FULL, lib.BD_FULL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx, lib.NF_FULL, c_u)
    del c_u
    gc.collect()
    env = ctx["env"]
    print(f"[Context extended] T={env.T} M={len(env.tickers)} RSS={rss_mb()} MB")

    # Build signal dicts for Base & Theme Locked (+ pre-registered IS ablations)
    s1_base_sig = lib.build_s1_sigs_from_df(ctx, df_s1, "sc_C_sector_leader", 125, top_k=5)
    s1_thm_sig = lib.build_s1_sigs_from_df(ctx, df_s1, "sc_T1B_k5", 125, top_k=5)
    s1_t1a_sig = lib.build_s1_sigs_from_df(ctx, df_s1, "sc_T1A_bnd_k1str", 125, top_k=5)
    s1_in20_sig = lib.build_s1_sigs_from_df(ctx, df_s1, "sc_T1A_bnd_in20", 125, top_k=5)

    s3_base_sig = s3l.build_s3_sigs_from_df(ctx, df_s3, "score", 118, top_k=5)
    s3_thm_sig = s3l.build_s3_sigs_from_df(ctx, df_s3, "sc_T3_sec_in20", 118, top_k=5)
    s3_dual_sig = s3l.build_s3_sigs_from_df(ctx, df_s3, "sc_T3_dual_in20", 118, top_k=5)

    df_s4_orig = df_s4[df_s4["orig_pass_gate"] & (df_s4["orig_sc"] >= 110)].copy()
    s4_base_sig = s4b.build_s4_sigs_from_df(ctx, df_s4_orig, "orig_sc", 110, top_k=5)
    s4_thm_sig = s4b.build_s4_sigs_from_df(ctx, df_s4, "sc_unmap_k20_0", 118, top_k=5)

    # Full 2021-2026 Parity Assertions vs BD_FULL
    for name, built, orig, min_sc in [
        ("S3>=118", s3_base_sig, {t: [x for x in v if x["score"] >= 118] for t, v in ctx["sigs"]["S3"].items() if any(x["score"] >= 118 for x in v)}, 118),
        ("S4>=110", s4_base_sig, ctx["sigs"]["S4_BEAR_V2"], 110),
    ]:
        assert set(built.keys()) == set(orig.keys()), f"Parity day mismatch on {name}: {len(built)} vs {len(orig)}"
        diff_n = 0
        for tk in sorted(orig.keys()):
            if sorted((x["m"], x["score"]) for x in built[tk]) != sorted((x["m"], x["score"]) for x in orig[tk]):
                diff_n += 1
        assert diff_n == 0, f"Parity diff on {name}: {diff_n}"
        print(f"[Full Parity OK] {name}: days={len(orig)}, mismatches=0")

    results: dict[str, dict] = {"standalone": {}, "merged": {}}

    # ==================== PART 1: STANDALONE LEGS ====================
    standalone_specs = [
        ("S1_Base_C125", {"S1": ("S1", 125, 40)}, {"S1": s1_base_sig}, ("S1",)),
        ("S1_Theme_T1AB", {"S1": ("S1", 125, 40)}, {"S1": s1_thm_sig}, ("S1",)),
        ("S1_Abl_T1A_k1", {"S1": ("S1", 125, 40)}, {"S1": s1_t1a_sig}, ("S1",)),
        ("S1_Abl_T1A_in20", {"S1": ("S1", 125, 40)}, {"S1": s1_in20_sig}, ("S1",)),
        ("S3_Base_118", {"S3": ("S3", 118, 10)}, {"S3": s3_base_sig}, ("S3",)),
        ("S3_Theme_SecIn20", {"S3": ("S3", 118, 10)}, {"S3": s3_thm_sig}, ("S3",)),
        ("S3_Abl_DualIn20", {"S3": ("S3", 118, 10)}, {"S3": s3_dual_sig}, ("S3",)),
        ("S4_Base_118", {"S4": ("S4_BEAR_V2", 118, 20)}, {"S4_BEAR_V2": s4_base_sig}, ("S1", "S2", "S3")),
        ("S4_Theme_UnmapK20", {"S4": ("S4_BEAR_V2", 118, 20)}, {"S4_BEAR_V2": s4_thm_sig}, ("S1", "S2", "S3")),
    ]
    print("\n================ PART 1: STANDALONE LEGS (30 bps, 100% SINGLE-SLOT) ================")
    for nm, sp, sig_rep, fams in standalone_specs:
        ovr = dict(ctx["sigs"]); ovr.update(sig_rep)
        res_p = run_eval_pair(ctx, sp, ovr, "IDLE_FILLER", "R0", fams)
        results["standalone"][nm] = res_p
        print(fmt_row(nm, res_p, "Mode_B"))
        print(fmt_row(nm, res_p, "Mode_A"))

    # ==================== PART 2: MERGED 4-STRATEGY V3.3 ====================
    v33_spec = {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}
    merged_specs = [
        ("V33_Base_SW2", {"S1": s1_base_sig, "S3": s3_base_sig, "S4_BEAR_V2": s4_base_sig}),
        ("V33_Plus_S1_Theme", {"S1": s1_thm_sig, "S3": s3_base_sig, "S4_BEAR_V2": s4_base_sig}),
        ("V33_Plus_S3_Theme", {"S1": s1_base_sig, "S3": s3_thm_sig, "S4_BEAR_V2": s4_base_sig}),
        ("V33_Plus_S4_Theme", {"S1": s1_base_sig, "S3": s3_base_sig, "S4_BEAR_V2": s4_thm_sig}),
        ("V33_S1_S3_Theme", {"S1": s1_thm_sig, "S3": s3_thm_sig, "S4_BEAR_V2": s4_base_sig}),
        ("V33_All3_Theme", {"S1": s1_thm_sig, "S3": s3_thm_sig, "S4_BEAR_V2": s4_thm_sig}),
        ("V33_Abl_S1in20", {"S1": s1_in20_sig, "S3": s3_thm_sig, "S4_BEAR_V2": s4_thm_sig}),
    ]
    print("\n================ PART 2: MERGED V3.3 (P_S1_S3_S2_S4 + R2 + s5a_strict + S2_ROT1 Base) ================")
    for nm, sig_rep in merged_specs:
        ovr = dict(ctx["sigs"]); ovr.update(sig_rep)
        res_p = run_eval_pair(ctx, v33_spec, ovr, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3"))
        results["merged"][nm] = res_p
        print(fmt_row(nm, res_p, "Mode_B"))
        print(fmt_row(nm, res_p, "Mode_A"))

    # Print OOS Trade Diffs where Base vs Theme differed
    for leg_base, leg_thm in [("S1_Base_C125", "S1_Theme_T1AB"), ("S3_Base_118", "S3_Theme_SecIn20"), ("S4_Base_118", "S4_Theme_UnmapK20")]:
        tb = [t for t in results["standalone"][leg_base]["Mode_B"]["trades"] if t["signal_date"] >= "2025-01-01"]
        tt = [t for t in results["standalone"][leg_thm]["Mode_B"]["trades"] if t["signal_date"] >= "2025-01-01"]
        print(f"\n--- OOS Trades Diff: {leg_base} (n={len(tb)}) vs {leg_thm} (n={len(tt)}) ---")
        sb = {(t["signal_date"], t["ticker"]): t for t in tb}
        st = {(t["signal_date"], t["ticker"]): t for t in tt}
        for k in sorted(set(sb) | set(st)):
            tag = "BOTH" if (k in sb and k in st) else ("BASE_ONLY" if k in sb else "THEME_ONLY")
            t = st.get(k, sb.get(k))
            print(f"  [{tag:10s}] {t['signal_date']}->{t['exit_date']} {t['ticker']} {t['name']:6s} {t['sw2']:8s} sc={t['score']} ret={t['ret_pct']:+6.2f}%")

    # Print 2026-11-27 Case Study Summary
    c27 = pd.read_csv(DIR / "case_20261127_theme.csv")
    print("\n================ 2026/11/27 BLIND CASE STUDY ================")
    cols_show = ["name", "ticker", "sw2", "C_sec_rank", "C_sec_score", "thm_best_name", "thm_best_rk", "thm_best_sc", "stk_kpl_1d", "stk_kpl_5d", "sc_C_sector_leader", "rank_BASE_C", "sc_T1B_k5", "rank_T1B_k5", "sc_T1A_bnd_in20"]
    print(c27[cols_show].to_string(index=False))

    with open(DIR / "step5_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved step5_results.json | Done in {round(time.time()-t0, 1)}s | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
