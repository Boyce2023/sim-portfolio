#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_explore_2124.py
Phase 1 STRICTLY 2021-2024 exploration (CACHE_NF_TRUNC <= 2024-12-31 ONLY!)
Deep factor & sector-direction study + F0..F7 soft-score grid search on 2021-2024.
Zero peeking at 2025-2026!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _part5_common as p5  # noqa: E402
import _part2_common as cm  # noqa: E402
import s2_v21_cache as c21  # noqa: E402


def eval_all_elig_correlations(env: dict, day_dfs: dict[int, pd.DataFrame], ck_ts: list[int]) -> None:
    """Measure UNBIASED feature correlations across ALL elig stocks on 30 20d checkpoints (21-24)."""
    T = env["T"]
    rows = []
    for ts in ck_ts:
        ent_t = ts + 1
        if ent_t >= T or ts not in day_dfs or day_dfs[ts].empty:
            continue
        df = day_dfs[ts]
        js = df["j"].to_numpy(dtype=np.int32)
        buy_ok = np.asarray(env["buy_d"][ent_t, js], bool) & np.isfinite(env["ao"][ent_t, js]) & (np.asarray(env["ao"][ent_t, js]) > 0)
        df = df[buy_ok].reset_index(drop=True)
        js = df["j"].to_numpy(dtype=np.int32)
        mfe_d = cm.compute_forward_mfe_vx(
            ent_t, ts, js, env["ht"], env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], T, horizons=(20, 30, 60)
        )
        sub = df[[
            "j", "score_v21", "ac_gt_ma20", "pos180", "brk180", "amt20v60", "r1", "r3", "r20", "amtr20",
            "amt20_yi", "fh_cnt", "pm_prev4q", "fh_sq", "pm_nf", "br_fc", "br_acc", "rk_wave", "rk_20cm",
            "h_lead", "xq_rk", "gb_rk", "lh_rk", "hmz", "sw2_streak", "sw2_sh5", "sw2_zt5", "sw2_d5", "sw2_el",
            "k2_el_adj", "k2_t5_r20", "k2_ew_r3", "k2_ew_r5", "k2_ew_r20", "k2_dd40", "k2_dd40_min10", "k2_sh_ratio", "k2_pab20", "k2_d20",
        ] + p5.S2_RULE_COLS].copy()
        sub["signal_date"] = str(env["dates"][ts])
        sub["mfe20"] = mfe_d["mfe20"]
        sub["mfe30"] = mfe_d["mfe30"]
        sub["mfe60"] = mfe_d["mfe60"]
        sub["td60"] = ((mfe_d["mfe60"] >= 40.0) & (mfe_d["vx60"] >= 2.0)).astype(int)
        rows.append(sub)
    all_df = pd.concat(rows, ignore_index=True)
    print(f"\n[UNBIASED FULL-ELIG CORRELATIONS (21-24, 30 CKPTs, N={len(all_df)})]")
    cols_check = p5.S2_RULE_COLS + [
        "score_v21", "ac_gt_ma20", "pos180", "brk180", "amt20v60", "r1", "r3", "r20", "amtr20",
        "amt20_yi", "fh_cnt", "pm_prev4q", "fh_sq", "pm_nf", "br_fc", "br_acc", "rk_wave", "rk_20cm",
        "h_lead", "xq_rk", "gb_rk", "lh_rk", "hmz",
        "k2_t5_r20", "k2_el_adj", "k2_ew_r20", "k2_ew_r5", "k2_ew_r3", "k2_dd40", "k2_sh_ratio", "k2_pab20", "k2_d20", "sw2_d5", "sw2_zt5", "sw2_streak", "sw2_sh5",
    ]
    for fc in cols_check:
        x = all_df[fc].to_numpy(float)
        y6 = all_df["mfe60"].to_numpy(float)
        y3 = all_df["mfe30"].to_numpy(float)
        pr6 = cm.safe_spearman(x, y6)
        pr3 = cm.safe_spearman(x, y3)
        dr6 = [cm.safe_spearman(g[fc].to_numpy(float), g["mfe60"].to_numpy(float)) for _, g in all_df.groupby("signal_date")]
        dr6 = [v for v in dr6 if np.isfinite(v)]
        dr3 = [cm.safe_spearman(g[fc].to_numpy(float), g["mfe30"].to_numpy(float)) for _, g in all_df.groupby("signal_date")]
        dr3 = [v for v in dr3 if np.isfinite(v)]
        print(f"  {fc:18s}: day_r60={np.mean(dr6) if dr6 else 0:+.4f} pool_r60={pr6:+.4f} | day_r30={np.mean(dr3) if dr3 else 0:+.4f} pool_r30={pr3:+.4f}")


def test_builder(env: dict, day_dfs: dict[int, pd.DataFrame], pit_names: dict, name: str, builder_fn, params: dict | None = None,
                 be_peak: float | None = 0.17, thr_lo: int = 75, thr_hi: int = 125) -> None:
    p = dict(params or {})
    p["builder"] = builder_fn
    pre_sorted = {
        ts: p5.score_and_filter_day(df_d, bool(env["rebound_ok"][ts]), "F7_CUSTOM", p)
        for ts, df_d in day_dfs.items() if not df_d.empty
    }
    best_k, best_th, best_ns = None, -1, {}
    for th in range(thr_lo, thr_hi + 1):
        res_t = p5.simulate_s2_fast(env, day_dfs, pit_names, cm.TUNE_START, cm.TUNE_END, th, "F7_CUSTOM", p, be_peak, None, pre_sorted)
        ns_t = cm.summarize_north_star(res_t["trades"], cm.TUNE_START, cm.TUNE_END)
        nt = ns_t["n_trades"]
        if 18 <= nt <= 28:
            key = (ns_t["mfe60_ge40_vol2x_pct"], -ns_t["flop20_lt5_pct"], ns_t["mfe40_ge20_pct"], ns_t["med_mfe60_pct"], -abs(nt - 22))
            if best_k is None or key > best_k:
                best_k, best_th, best_ns = key, th, ns_t
    if best_th > 0:
        print(
            f"  {name:34s} | T{best_th:3d} n={best_ns['n_trades']:2d} | td2x={best_ns['mfe60_ge40_vol2x_pct']:5.2f}% td={best_ns['mfe60_ge40_pct']:5.2f}% m40_20={best_ns['mfe40_ge20_pct']:5.2f}% m30_30={best_ns['mfe30_ge30_pct']:5.2f}% med60={best_ns['med_mfe60_pct']:5.2f}% mean60={best_ns['mean_mfe60_pct']:5.2f}% flp20={best_ns['flop20_lt5_pct']:5.2f}%",
            flush=True,
        )


def main() -> None:
    t0 = time.time()
    tmp_ex = Path("/tmp/s2_p5_trunc_ex")
    if tmp_ex.exists():
        shutil.rmtree(tmp_ex)
    c21.build_v21_trunc_caches(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    env = p5.load_s2_part5_env(p5.CACHE_NF_TRUNC, tmp_ex, cutoff_date=cm.TUNE_END)
    pit_names = cm.load_pit_names(cm.TUNE_END)
    masks = p5.build_hard_masks(env)
    day_dfs = p5.extract_elig_day_dfs(env, masks, include_all_g1c=True)
    print(f"[Loaded 21-24 trunc env & day_dfs] {round(time.time() - t0, 1)}s RSS={cm.rss_mb()} MB")

    last_t, ck_ts = -999, []
    for ts in range(env["T"] - 1):
        if bool(env["g1c"][ts] & env["rebound_ok"][ts]) and (ts - last_t >= 20):
            ck_ts.append(ts); last_t = ts
    eval_all_elig_correlations(env, day_dfs, ck_ts)

    # Now test clean, radical minimalist soft-score combinations strictly on 2021-2024!
    def _clean_stock_base(df: pd.DataFrame, mode: str) -> tuple[np.ndarray, np.ndarray]:
        n = len(df)
        sc = np.full(n, 60, dtype=np.int32)
        ab20 = df["ac_gt_ma20"].to_numpy(bool)
        p180 = df["pos180"].to_numpy(np.float32)
        hl = df["h_lead"].to_numpy(np.float32)
        fh_cnt = df["fh_cnt"].to_numpy(np.float32)
        pm4 = df["pm_prev4q"].to_numpy(np.float32)
        rkw = df["rk_wave"].to_numpy(np.float32)
        rk20 = df["rk_20cm"].to_numpy(np.float32)

        # Clean core stock rules based on 21-24 unbiased correlations:
        # 1) R2 brk180 + amt20v60 (day_r60 +0.076)
        r2 = df["R2_brk_vol"].to_numpy(np.int32)
        # 2) R3 ignite (day_r60 +0.043, pool_r30 +0.123)
        r3 = df["R3_ignite"].to_numpy(np.int32)
        # 3) R5 fund (fh_sq + pm_nf, day_r60 +0.057)
        r5 = df["R5_fund"].to_numpy(np.int32)
        # 4) R7 inst_theme (wave + 20cm + h_lead)
        r7 = df["R7_inst_theme"].to_numpy(np.int32)
        # 5) R12 pm_crowd (day_r60 +0.071)
        r12 = df["R12_pm_crowd"].to_numpy(np.int32)

        # Notice what we REMOVE vs V2.1:
        # - Remove R9_xq_gb (-14 on xq_rk>=0.4929 zero-post tie-rank trap! Replace with extreme euphoria >=0.92 or drop completely)
        # - Remove R10 Lhasa penalty (only keep extreme climax)
        # - Remove R4_broker (negative rho -0.009 / -0.052)
        # - Remove R6_sw2_cap_turn (negative rho -0.038 / -0.059)
        # - Remove R11_sec_heat (-0.022 / -0.068)
        # - Remove R1/R8 rigid scenario gate or make soft trend bonus

        xq_ext = np.where((df["xq_rk"].to_numpy(np.float32) >= 0.90) | (df["gb_rk"].to_numpy(np.float32) >= 0.90), -10, 0).astype(np.int32)
        climax = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0).astype(np.int32)
        trend_soft = np.where(ab20 & (p180 >= 0.45) & (p180 <= 0.90), 4, np.where(~ab20, -4, 0)).astype(np.int32)

        if mode == "CLEAN_V1_CORE":
            sc = sc + r2 + r3 + r5 + r7 + r12 + climax
        elif mode == "CLEAN_V2_CORE_TREND":
            sc = sc + r2 + r3 + r5 + r7 + r12 + climax + trend_soft
        elif mode == "CLEAN_V3_CORE_XQEXT":
            sc = sc + r2 + r3 + r5 + r7 + r12 + climax + xq_ext
        elif mode == "CLEAN_V4_MINIMAL5":
            # Ultra-minimalist 5-rule stock core: R2 + R3 + R5 + wave/20cm + R12 + climax (zero h_lead, zero R1/R4/R6/R8/R9/R11)
            mw = rkw >= 0.90
            r7_min = np.where(mw, 6, np.where(rk20 >= 0.90, 5, 0)).astype(np.int32)
            sc = sc + r2 + r3 + r5 + r7_min + r12 + climax
        elif mode == "CLEAN_V5_NO_R5":
            sc = sc + r2 + r3 + r7 + r12 + climax
        tie = df["tie_v21"].to_numpy(np.float32)
        return sc, tie

    def _make_builder(stk_mode: str, sec_mode: str, rot_mode: str = "hard"):
        def _b(df: pd.DataFrame, rebound_on: bool, p: dict):
            sc, tie = _clean_stock_base(df, stk_mode)
            rk_nat = df["k2_rk_native"].to_numpy(np.int16)
            rk_t5 = df["k2_rk_t5_r20"].to_numpy(np.int16)
            rk_t5n5 = df["k2_rk_t5_r20_n5"].to_numpy(np.int16)
            hl = df["h_lead"].to_numpy(np.float32)
            hl_pos = np.isfinite(hl) & (hl >= 0.0)
            stk = df["sw2_streak"].to_numpy(np.float32)
            k_r20 = df["k2_ew_r20"].to_numpy(np.float32)
            k_r5 = df["k2_ew_r5"].to_numpy(np.float32)
            k_r3 = df["k2_ew_r3"].to_numpy(np.float32)
            k_dd40 = df["k2_dd40_min10"].to_numpy(np.float32)
            k_shr = df["k2_sh_ratio"].to_numpy(np.float32)
            k_d5 = df["sw2_d5"].to_numpy(np.float32)

            if sec_mode == "NONE":
                pass
            elif sec_mode == "F3_NATIVE":
                sc = sc + np.where(rk_nat <= 8, 10, np.where(rk_nat <= 20, 4, np.where(rk_nat > 40, -8, 0))).astype(np.int32)
            elif sec_mode == "F4_S3_TOP5":
                sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
                tie = (np.nan_to_num(df["k2_t5_r20"].to_numpy(np.float32), nan=0.0) + 0.01 * np.clip(np.nan_to_num(hl, nan=0.0), -1.0, 2.0)).astype(np.float32)
            elif sec_mode == "F4_S3_TOP5_INST":
                sc = sc + np.where((rk_t5 <= 8) & hl_pos, 12, np.where((rk_t5 <= 20) & hl_pos, 6, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
                tie = (np.nan_to_num(df["k2_t5_r20"].to_numpy(np.float32), nan=0.0) + 0.01 * np.clip(np.nan_to_num(hl, nan=0.0), -1.0, 2.0)).astype(np.float32)
            elif sec_mode == "F4_S3_TOP5_PLUS_SHR":
                # S3 Top-5 big-cap leadership + fresh sector volume ratio (sh5 / sh_ma20 >= 1.1)
                shr_b = np.where(np.isfinite(k_shr) & (k_shr >= 1.10), 4, 0).astype(np.int32)
                sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32) + shr_b
            elif sec_mode == "F4_S3_TOP5_ANTI_STREAK":
                # S3 Top-5 big-cap leadership MINUS streak>=3 penalty (tests if S3 + anti-streak improves!)
                sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32) - np.where(stk >= 3, 6, 0).astype(np.int32)
            elif sec_mode == "F5_REVERSE":
                low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
                fresh_up = (np.isfinite(k_r5) & (k_r5 >= 0.015)) | (np.isfinite(k_r3) & (k_r3 >= 0.008)) | (np.isfinite(k_d5) & (k_d5 >= 0.65))
                vol_surge = np.isfinite(k_shr) & (k_shr >= 1.05)
                not_hot = (stk < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
                rot_sweet = low_pb & fresh_up & hl_pos & not_hot
                overhot = (stk >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
                sc = sc + np.where(rot_sweet & vol_surge, 12, np.where(rot_sweet, 8, np.where(overhot, -10, 0))).astype(np.int32)
            elif sec_mode == "F4_N5_TOP5":
                sc = sc + np.where(rk_t5n5 <= 8, 10, np.where(rk_t5n5 <= 20, 4, np.where(rk_t5n5 > 40, -8, 0))).astype(np.int32)

            if rot_mode == "soft_m6" and not rebound_on:
                sc = sc - 6
            elif rot_mode == "soft_m10" and not rebound_on:
                sc = sc - 10
            keep = np.ones(len(df), dtype=bool)
            return sc, tie, keep
        return _b

    print("\n=== CLEAN SOFT-SCORE ARCHITECTURES ON 2021-2024 (ZERO HARD GATE!) ===")
    for stk_m in ["CLEAN_V1_CORE", "CLEAN_V2_CORE_TREND", "CLEAN_V3_CORE_XQEXT", "CLEAN_V4_MINIMAL5"]:
        for sec_m in ["NONE", "F3_NATIVE", "F4_S3_TOP5", "F4_S3_TOP5_INST", "F4_S3_TOP5_PLUS_SHR", "F4_S3_TOP5_ANTI_STREAK", "F5_REVERSE"]:
            test_builder(env, day_dfs, pit_names, f"{stk_m} + {sec_m}", _make_builder(stk_m, sec_m), {"use_rot_gate": True}, be_peak=0.17)

    print("\n=== TEST BE=None AND SOFT ROT_GATE ON TOP CANDIDATES (2021-2024) ===")
    for stk_m, sec_m in [("CLEAN_V1_CORE", "F4_S3_TOP5"), ("CLEAN_V1_CORE", "F4_S3_TOP5_INST"), ("CLEAN_V4_MINIMAL5", "F4_S3_TOP5"), ("CLEAN_V1_CORE", "F3_NATIVE"), ("CLEAN_V1_CORE", "F4_S3_TOP5_PLUS_SHR")]:
        test_builder(env, day_dfs, pit_names, f"{stk_m}+{sec_m} BE=None", _make_builder(stk_m, sec_m, "hard"), {"use_rot_gate": True}, be_peak=None)
        test_builder(env, day_dfs, pit_names, f"{stk_m}+{sec_m} rotSoft-6", _make_builder(stk_m, sec_m, "soft_m6"), {"use_rot_gate": False}, be_peak=0.17)
        test_builder(env, day_dfs, pit_names, f"{stk_m}+{sec_m} rotOff", _make_builder(stk_m, sec_m, "none"), {"use_rot_gate": False}, be_peak=0.17)
        test_builder(env, day_dfs, pit_names, f"{stk_m}+{sec_m} BE=None+rotSoft6", _make_builder(stk_m, sec_m, "soft_m6"), {"use_rot_gate": False}, be_peak=None)

    c21.close_s2_v21_env(env)
    shutil.rmtree(tmp_ex, ignore_errors=True)
    print(f"\n[Done Explore 21-24] {round(time.time() - t0, 1)}s RSS={cm.rss_mb()} MB")


if __name__ == "__main__":
    main()
