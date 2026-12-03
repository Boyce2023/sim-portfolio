#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5a_build_theme_signals.py
One-shot strictly causal (PIT <= T, kpl_only, zero financial fields, zero live_snapshot)
full-history (2021-01-04 .. 2026-11-27) candidate generation for LOCKED IS specs:
  - S1: T1AB_KPL_Locked (sc_T1B_k5, plus pre-registered ablations sc_T1A_bnd_k1str / sc_T1A_bnd_in20)
  - S3: T3_SEC_IN20 (sc_T3_sec_in20, plus ablation sc_T3_dual_in20)
  - S4: T4_KPL_UnmapK20 (sc_unmap_k20_0, plus ablation sc_dual_unmap_only)
Also outputs blind 2026-11-27 Huawei case study CSV (case_20261127_theme.csv).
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
import step2c_s1_is_lock as s1l  # noqa: E402
import step3c_s3_is_lock as s3l  # noqa: E402
import step4b_s4_is_anatomy as s4b  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def enrich_s3_from_panels(df_s3: pd.DataFrame, panels: dict) -> pd.DataFrame:
    n = len(df_s3)
    thm_best_nm = np.full(n, "", dtype=object)
    thm_t5_r20 = np.full(n, np.nan, dtype=np.float32)
    thm_inst_aw = np.full(n, np.nan, dtype=np.float32)
    thm_n_liq = np.zeros(n, dtype=np.int16)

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
                if st is None or not np.isfinite(st["t5_r20"]) or st["src"] == "PIT_IR":
                    continue
                t5v = float(st["t5_r20"])
                ins = float(st["inst_aw"]) if np.isfinite(st["inst_aw"]) else -1.0
                tier = 2 if (t5v >= cut5 and ins >= 0.0) else (1 if (t5v >= cut12 and ins >= 0.0) else 0)
                k = (tier, 1 if ins >= 0.0 else 0, t5v, rk20, pn)
                if best_key is None or k > best_key:
                    best_key = k
                    best_tpl = (pn, st)
                if in20 > 0:
                    if act_key is None or k > act_key:
                        act_key = k
                        act_tpl = (pn, st, rk20, rk60)
            if best_tpl is not None:
                pn, st = best_tpl
                thm_best_nm[r_idx] = pn
                thm_t5_r20[r_idx] = st["t5_r20"]
                thm_inst_aw[r_idx] = st["inst_aw"]
                thm_n_liq[r_idx] = st["n_liq"]
            if act_tpl is not None:
                pn, st, rk20, rk60 = act_tpl
                act_nm[r_idx] = pn
                act_t5_r20[r_idx] = st["t5_r20"]
                act_inst_aw[r_idx] = st["inst_aw"]
                act_intra_r20[r_idx] = rk20
                act_intra_r60[r_idx] = rk60
                act_n_liq[r_idx] = st["n_liq"]

    out = df_s3.copy()
    out["thm_best_name"] = thm_best_nm
    out["thm_t5_r20"] = thm_t5_r20
    out["thm_inst_aw"] = thm_inst_aw
    out["thm_n_liq"] = thm_n_liq
    out["thm_kpl_5d"] = 0
    out["thm_kpl_1d"] = 0
    out["thm_pab20"] = np.nan
    out["thm_intra_r20"] = np.nan
    out["thm_intra_r60"] = np.nan
    out["act_nm"] = act_nm
    out["act_t5_r20"] = act_t5_r20
    out["act_inst_aw"] = act_inst_aw
    out["act_intra_r20"] = act_intra_r20
    out["act_intra_r60"] = act_intra_r60
    out["act_n_liq"] = act_n_liq
    out["stk_kpl_1d"] = stk_kpl_1d
    out["stk_kpl_5d"] = stk_kpl_5d
    out["stk_kpl_20d"] = stk_kpl_20d
    out = s3l.score_s3_locked_candidates(out)

    # Also compute locked T3_SEC_IN20 (sec_dual_in20 + r2_orig)
    il_sw2 = out["sw2_inst_lead3_t1"].to_numpy(np.float64)
    t5_rk = out["sw2_t5_rk"].to_numpy(np.int32)
    sec_o = np.where((t5_rk <= 5) & np.isfinite(il_sw2) & (il_sw2 >= 0), 12,
            np.where((t5_rk <= 12) & np.isfinite(il_sw2) & (il_sw2 >= 0), 6,
            np.where(t5_rk <= 25, 0, -10)))
    has_act = out["act_n_liq"].to_numpy(np.int32) >= 5
    act_t5 = out["act_t5_r20"].to_numpy(np.float64)
    act_ins = out["act_inst_aw"].to_numpy(np.float64)
    act_pos = np.isfinite(act_ins) & (act_ins >= 0)
    act_sec = np.where(has_act & np.isfinite(act_t5),
              np.where((act_t5 >= out["sw2_t5_cut5"]) & act_pos, 12,
              np.where((act_t5 >= out["sw2_t5_cut12"]) & act_pos, 6,
              np.where(act_t5 >= out["sw2_t5_cut25"], 0, -10))), -10)
    sec_di = np.maximum(sec_o, act_sec)
    out["sc_T3_sec_in20"] = (
        50 + out["R1_cycle_180d"] + out["r2_noamt"] + out["r3_trim"]
        + out["R4_inst_lead3_t1"] + out["R7_chip_dual"] + out["R8_20cm_washout"]
        + out["R9_crowd_inst"] + sec_di
    )
    return out


def main() -> None:
    t0 = time.time()
    # Collect exact union of dates needed across S1, S3 (safe upper bound filtered), and S4
    df_s1 = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_s1 = lib.compute_candidate_scores(df_s1)
    d_s1 = set(df_s1["date"].astype(str).unique())

    df_s4 = pd.read_parquet(DIR / "s4_elig_full.parquet")
    d_s4 = set(df_s4["date"].astype(str).unique())

    df_s3_raw = pd.read_parquet(DIR / "s3_elig_full.parquet")
    il_sw2 = df_s3_raw["sw2_inst_lead3_t1"].to_numpy(np.float64)
    t5_rk = df_s3_raw["sw2_t5_rk"].to_numpy(np.int32)
    sec_o = np.where((t5_rk <= 5) & np.isfinite(il_sw2) & (il_sw2 >= 0), 12,
            np.where((t5_rk <= 12) & np.isfinite(il_sw2) & (il_sw2 >= 0), 6,
            np.where(t5_rk <= 25, 0, -10)))
    max_r2_gain = np.maximum(0, 12 - df_s3_raw["r2_noamt"].to_numpy(np.int32))
    max_poss = df_s3_raw["score"].to_numpy(np.int32) + (12 - sec_o) + max_r2_gain
    df_s3_sub = df_s3_raw.loc[max_poss >= 114].copy().reset_index(drop=True)
    print(f"[S3 prefilter] raw={len(df_s3_raw):,} -> poss>=114={len(df_s3_sub):,} rows")
    del df_s3_raw, il_sw2, t5_rk, sec_o, max_r2_gain, max_poss
    gc.collect()
    d_s3 = set(df_s3_sub["date"].astype(str).unique())

    from collections import defaultdict
    f_js_by_d: dict[str, set[int]] = defaultdict(set)
    for d_col, j_col in [(df_s1["date"], df_s1["j"]), (df_s3_sub["date"], df_s3_sub["j"]), (df_s4["date"], df_s4["j"])]:
        for ds_v, j_v in zip(d_col.astype(str).tolist(), j_col.astype(int).tolist()):
            f_js_by_d[ds_v].add(j_v)
    union_dates = d_s1 | d_s3 | d_s4
    print(f"[Panels] building kpl_only PIT panels up to 2026-11-27 over {len(union_dates)} dates (filtered js)...")
    panels = ptp.compute_pit_theme_day_panels(lib.NF_FULL, "2026-11-27", union_dates, include_ir=False, filter_js_by_date=dict(f_js_by_d))
    print(f"[Panels OK] built in {round(time.time()-t0, 1)}s | RSS={rss_mb()} MB")

    # 1. S1 full theme scoring + 2026-11-27 Huawei Case Study
    df_s1 = s1l.compute_s1_candidates_with_themes(df_s1, panels, use_ir=False)
    df_s1["sc_T1B_k5"] = (
        df_s1["sc_T1A_bnd_k1str"]
        + np.where((df_s1["stk_kpl_1d"] > 0) | (df_s1["thm_best_kpl5"] >= 3), 5,
          np.where((df_s1["thm_best_kpl5"] == 0) & (df_s1["stk_kpl_5d"] == 0), -4, 0))
    )
    # 2026-11-27 Case Study (blind inspection, zero tuning)
    d27 = df_s1[df_s1["date"] == "2026-11-27"].copy()
    d27 = d27.sort_values(by=["sc_T1B_k5", "sc_C_sector_leader", "pol_sc", "r1"], ascending=[False, False, False, False]).reset_index(drop=True)
    d27["rank_T1B_k5"] = np.arange(1, len(d27) + 1)
    d27_orig = d27.sort_values(by=["sc_C_sector_leader", "pol_sc", "r1"], ascending=[False, False, False]).reset_index(drop=True)
    orig_rk_map = {str(r.ticker): i + 1 for i, r in enumerate(d27_orig.itertuples(index=False))}
    d27["rank_BASE_C"] = d27["ticker"].astype(str).map(orig_rk_map)

    case_names = ["华丰科技", "德科立", "光库科技", "锐捷网络", "杰华特", "西测测试"]
    sel = d27["name"].isin(case_names) | (d27["rank_T1B_k5"] <= 10) | (d27["rank_BASE_C"] <= 10)
    cols_case = [
        "date", "ticker", "name", "sw2", "pol_sc", "C_sec_rank", "C_sec_score",
        "thm_best_name", "thm_best_rk", "thm_best_sc", "thm_best_intra_r20", "thm_best_kpl1", "thm_best_kpl5",
        "stk_kpl_1d", "stk_kpl_5d", "stk_kpl_20d", "dual_track_id",
        "sc_C_sector_leader", "rank_BASE_C", "sc_T1A_bnd_k1str", "sc_T1A_bnd_in20", "sc_T1B_k5", "rank_T1B_k5",
        "r1", "r20", "buyable_next", "gap_pct", "s5a_strict",
    ]
    case_df = d27.loc[sel, cols_case].copy()
    case_df.to_csv(DIR / "case_20261127_theme.csv", index=False, encoding="utf-8-sig")
    print(f"[Saved case_20261127_theme.csv] rows={len(case_df)}")

    s1_cols_save = [
        "date", "ticker", "j", "name", "sw2", "pol_sc", "r1", "amt20_yi", "buyable_next", "gap_pct",
        "s5a_strict", "fwd_40d_net", "sc_C_sector_leader", "sc_T1B_k5", "sc_T1A_bnd_k1str", "sc_T1A_bnd_in20",
        "thm_best_name", "dual_track_id", "stk_kpl_1d", "stk_kpl_5d",
    ]
    df_s1[s1_cols_save].to_parquet(DIR / "s1_theme_candidates_full.parquet", index=False)
    print(f"[Saved s1_theme_candidates_full.parquet] shape={df_s1[s1_cols_save].shape}")
    del df_s1, d27, d27_orig, case_df
    gc.collect()

    # 2. S3 full theme scoring
    df_s3 = enrich_s3_from_panels(df_s3_sub, panels)
    s3_cols_save = [
        "date", "ticker", "j", "name", "sw2", "r20", "buyable_next", "gap_pct",
        "fwd_10d_net", "score", "sc_T3_sec_in20", "sc_T3_dual_in20", "act_nm", "thm_best_name", "stk_kpl_5d",
    ]
    df_s3 = df_s3.loc[df_s3[["score", "sc_T3_sec_in20", "sc_T3_dual_in20"]].max(axis=1) >= 114, s3_cols_save].copy().reset_index(drop=True)
    df_s3.to_parquet(DIR / "s3_theme_candidates_full.parquet", index=False)
    print(f"[Saved s3_theme_candidates_full.parquet] shape={df_s3.shape}")
    del df_s3, df_s3_sub
    gc.collect()

    # 3. S4 full theme scoring
    df_s4 = s4b.enrich_s4_with_pit_themes(df_s4, panels, include_ir=False)
    df_s4["sc_unmap_k20_0"] = np.where((df_s4["cid_sw"] < 0) & (df_s4["k20_stk"] > 0), -999, df_s4["sc_dual_unmap_only"])
    s4_cols_save = [
        "date", "ticker", "j", "name", "sw2", "r20", "buyable_next", "gap_pct", "orig_pass_gate",
        "fwd_20d_net", "orig_sc", "sc_unmap_k20_0", "sc_dual_unmap_only", "cid_sw", "thm_best_cid", "thm_best_name", "k20_stk",
    ]
    df_s4 = df_s4.loc[df_s4[["orig_sc", "sc_unmap_k20_0", "sc_dual_unmap_only"]].max(axis=1) >= 110, s4_cols_save].copy().reset_index(drop=True)
    df_s4.to_parquet(DIR / "s4_theme_candidates_full.parquet", index=False)
    print(f"[Saved s4_theme_candidates_full.parquet] shape={df_s4.shape}")

    print(f"Done in {round(time.time()-t0, 1)}s | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
