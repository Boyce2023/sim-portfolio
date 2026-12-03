#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step6_gate3_trunc_worker.py
Isolated fresh subprocess for Gate 3 (Hard Truncation at 2024-12-31).
Loads ONLY truncated price caches (NF_TRUNC, BD_TRUNC) and enforces cutoff_date='2024-12-31'
on kpl_plates_2018_2026_merged.jsonl, a_concept_business_pit.parquet, and k2_inst.
Outputs /tmp/gate3_trunc_out.pkl for bit-parity comparison against full-history 2026-11-27.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from collections import defaultdict
import gc
import pickle
import resource
import sys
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
import step2c_s1_is_lock as s1l  # noqa: E402
import step3c_s3_is_lock as s3l  # noqa: E402
import step4b_s4_is_anatomy as s4b  # noqa: E402
import step5a_build_theme_signals as s5a  # noqa: E402


def main() -> None:
    cutoff = "2024-12-31"
    df_s1 = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_s1 = lib.compute_candidate_scores(df_s1[df_s1["date"] <= cutoff].copy().reset_index(drop=True))

    df_s4 = pd.read_parquet(DIR / "s4_elig_trunc.parquet")

    df_s3_raw = pd.read_parquet(DIR / "s3_elig_trunc.parquet")
    il_sw2 = df_s3_raw["sw2_inst_lead3_t1"].to_numpy(np.float64)
    t5_rk = df_s3_raw["sw2_t5_rk"].to_numpy(np.int32)
    sec_o = np.where((t5_rk <= 5) & np.isfinite(il_sw2) & (il_sw2 >= 0), 12,
            np.where((t5_rk <= 12) & np.isfinite(il_sw2) & (il_sw2 >= 0), 6,
            np.where(t5_rk <= 25, 0, -10)))
    max_r2_gain = np.maximum(0, 12 - df_s3_raw["r2_noamt"].to_numpy(np.int32))
    max_poss = df_s3_raw["score"].to_numpy(np.int32) + (12 - sec_o) + max_r2_gain
    df_s3_sub = df_s3_raw.loc[max_poss >= 114].copy().reset_index(drop=True)
    del df_s3_raw, il_sw2, t5_rk, sec_o, max_r2_gain, max_poss
    gc.collect()

    f_js_by_d: dict[str, set[int]] = defaultdict(set)
    for d_col, j_col in [(df_s1["date"], df_s1["j"]), (df_s3_sub["date"], df_s3_sub["j"]), (df_s4["date"], df_s4["j"])]:
        for ds_v, j_v in zip(d_col.astype(str).tolist(), j_col.astype(int).tolist()):
            f_js_by_d[ds_v].add(j_v)
    union_dates = set(f_js_by_d.keys())

    panels = ptp.compute_pit_theme_day_panels(lib.NF_TRUNC, cutoff, union_dates, include_ir=False, filter_js_by_date=dict(f_js_by_d))

    df_s1 = s1l.compute_s1_candidates_with_themes(df_s1, panels, use_ir=False)
    df_s1["sc_T1B_k5"] = (
        df_s1["sc_T1A_bnd_k1str"]
        + np.where((df_s1["stk_kpl_1d"] > 0) | (df_s1["thm_best_kpl5"] >= 3), 5,
          np.where((df_s1["thm_best_kpl5"] == 0) & (df_s1["stk_kpl_5d"] == 0), -4, 0))
    )

    df_s3 = s5a.enrich_s3_from_panels(df_s3_sub, panels)
    df_s3 = df_s3.loc[df_s3[["score", "sc_T3_sec_in20", "sc_T3_dual_in20"]].max(axis=1) >= 114].copy().reset_index(drop=True)
    del df_s3_sub

    df_s4 = s4b.enrich_s4_with_pit_themes(df_s4, panels, include_ir=False)
    df_s4["sc_unmap_k20_0"] = np.where((df_s4["cid_sw"] < 0) & (df_s4["k20_stk"] > 0), -999, df_s4["sc_dual_unmap_only"])
    df_s4 = df_s4.loc[df_s4[["orig_sc", "sc_unmap_k20_0", "sc_dual_unmap_only"]].max(axis=1) >= 110].copy().reset_index(drop=True)
    del panels
    gc.collect()

    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str=cutoff)
    cand_u = pd.concat([
        df_s1.loc[df_s1[["sc_C_sector_leader", "sc_T1B_k5"]].max(axis=1) >= 120, ["date", "ticker"]],
        df_s3[["date", "ticker"]],
        df_s4[["date", "ticker"]],
    ]).drop_duplicates().reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, cand_u, cutoff_str=cutoff)
    del cand_u
    gc.collect()

    s1_b = lib.build_s1_sigs_from_df(ctx_t, df_s1, "sc_C_sector_leader", 125, top_k=5)
    s1_t = lib.build_s1_sigs_from_df(ctx_t, df_s1, "sc_T1B_k5", 125, top_k=5)
    s3_t = s3l.build_s3_sigs_from_df(ctx_t, df_s3, "sc_T3_sec_in20", 118, top_k=5)
    df_s4_o = df_s4[df_s4["orig_pass_gate"] & (df_s4["orig_sc"] >= 110)].copy()
    s4_b = s4b.build_s4_sigs_from_df(ctx_t, df_s4_o, "orig_sc", 110, top_k=5)
    s4_t = s4b.build_s4_sigs_from_df(ctx_t, df_s4, "sc_unmap_k20_0", 118, top_k=5)

    sims = {}
    for nm, spec, rep, arb, yr, fams in [
        ("S1_Theme_T1AB", {"S1": ("S1", 125, 40)}, {"S1": s1_t}, "IDLE_FILLER", "R0", ("S1",)),
        ("S3_Theme_SecIn20", {"S3": ("S3", 118, 10)}, {"S3": s3_t}, "IDLE_FILLER", "R0", ("S3",)),
        ("S4_Theme_UnmapK20", {"S4": ("S4_BEAR_V2", 118, 20)}, {"S4_BEAR_V2": s4_t}, "IDLE_FILLER", "R0", ("S1", "S2", "S3")),
        ("V33_Plus_S3_Theme", {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}, {"S1": s1_b, "S3": s3_t, "S4_BEAR_V2": s4_b}, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3")),
        ("V33_All3_Theme", {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}, {"S1": s1_t, "S3": s3_t, "S4_BEAR_V2": s4_t}, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3")),
    ]:
        ovr = dict(ctx_t["sigs"]); ovr.update(rep)
        res, _ = vs.sim_v32(ctx_t, strat_spec=spec, mode="PURE_TIME_NO_SL", arbiter_mode=arb, yield_rule=yr, s5a_target_fams=fams, s5a_mode="skip", sigs_override=ovr)
        sims[nm] = {
            "daily_ret": np.asarray(res["daily_ret"], np.float64),
            "dates": ctx_t["env"].dates.astype(str),
            "trades": res["trades"][["signal_date", "exit_date", "ticker", "score", "ret_pct"]].to_dict("records") if len(res["trades"]) else [],
        }

    out = {
        "s1_scores": df_s1[["date", "ticker", "sc_C_sector_leader", "sc_T1B_k5", "thm_best_name", "stk_kpl_1d"]].copy(),
        "s3_scores": df_s3[["date", "ticker", "score", "sc_T3_sec_in20", "sc_T3_dual_in20", "act_nm", "thm_best_name"]].copy(),
        "s4_scores": df_s4[["date", "ticker", "orig_sc", "sc_unmap_k20_0", "thm_best_name", "thm_best_cid"]].copy(),
        "sims": sims,
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1),
    }
    with open("/tmp/gate3_trunc_out.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"[Gate3 Worker OK] RSS={out['rss_mb']} MB")


if __name__ == "__main__":
    main()
