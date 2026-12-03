#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_oos_and_6gates.py
Phase 2: One-shot strictly blind OOS evaluation & Playbook 6-Gate Red-Team Audit
on IS-locked S2 candidates across Families D, A, B, C, E_KPL, E_DUAL.

Evaluates:
  1) Standalone S2 (Mode B primary + Mode A reference, 30 bps)
  2) Merged V3.2 Bundle (ctx['sigs']['S1'] + S3/S4 + S2) & Merged V3.2 ProdS1 (score_v3 >= 133)
  3) Merged V3.3 (S1 C_sec_lead_125 + S3/S4 + S2)
  4) S3 Sector Collision & Incremental Complementarity Audit (IS & OOS)
  5) Playbook Gates 1-6 (0/30/60/120 bps, IS/OOS dual check & ex1/ex3, Gate 3 fresh child 2024/12/31
     truncation diff==0.0, Gate 4 parameter plateau, Gate 5 2,000x permutation/bootstrap,
     Gate 6 a_daily/a_delisted_daily <0.01pp + static audit 0 hits + RSS < 1800 MB).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
S1_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (str(OUT_DIR), str(S1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _s2_lib as s2l  # noqa: E402
import _core_sim as cs  # noqa: E402
import _s1_strat_lib as s1l  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import _p6_common as p6  # noqa: E402

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def extend_ctx_s1_lightweight(ctx: dict, nf_dir: Path, s1_need: pd.DataFrame, cutoff_str: str | None = None) -> None:
    """Lightweight S1 extension: appends missing S1 tickers and syncs precomputed s5a_strict without 20-array mmap."""
    env = ctx["env"]
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, "2021-01-04", side="left"))
    i1 = (int(np.searchsorted(dates_all, cutoff_str, side="right")) - 1) if cutoff_str else (len(dates_all) - 1)
    sl = slice(i0, i1 + 1)
    dates = dates_all[sl]
    tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    d2ts = {str(d): i for i, d in enumerate(env.dates)}

    extra = sorted({str(tk) for tk in s1_need["ticker"].unique() if str(tk) in t2j_all and str(tk) not in tk2m})
    if extra:
        cs._extend_env_tickers(env, nf_dir, sl, dates, tickers_all, codes_all, bt_all, t2j_all, tk2m, extra)

    v3_tags = ctx["v3_tags"]
    for r in s1_need[["date", "ticker", "s5a_strict"]].itertuples(index=False):
        ts = d2ts.get(str(r.date))
        m = tk2m.get(str(r.ticker))
        if ts is None or m is None:
            continue
        key = (ts, m)
        if key not in v3_tags:
            v3_tags[key] = {"s5a_strict": bool(r.s5a_strict)}


# IS-LOCKED SLATE (ZERO OOS PEEKING BEFORE LOCKING)
LOCKED_SLATE = [
    ("ORIG", "S2_ORIG", "sc_orig", "tie_orig", 91),
    # Family D: Cold-sector isolation gate
    ("D", "D1_cold30_89", "sc_D1_cold30", "tie_orig", 89),
    ("D", "D1_cold30_91", "sc_D1_cold30", "tie_orig", 91),
    ("D", "D4_cold35_89", "sc_D4_cold35", "tie_orig", 89),
    # Family A: sw2_el into total score sc
    ("A", "A1_sw2el_95", "sc_A1_sw2el", "tie_orig", 95),
    ("A", "A2_sub_99", "sc_A2_sub", "tie_orig", 99),
    # Family B: Two-stage fresh rotation SW2 Top K -> intra-sector leader
    ("B", "B_top10_antiS3_95", "sc_B_top10_antiS3", "tie_orig", 95),
    ("B", "B_top10_97", "sc_B_top10", "tie_orig", 97),
    # Family C: Two-stage broad mainline SW2 Top K -> intra-sector leader
    ("C", "C_top14_97", "sc_C_top14", "tie_orig", 97),
    ("C", "C_pure_top15_89", "sc_C_pure_top15", "tie_orig", 89),
    # Family E_KPL: Pure KPL PIT concept control (without SW2 check)
    ("E_KPL", "E1_pure_top8_91", "sc_E1_pure_top8", "tie_sec", 91),
    ("E_KPL", "E1_kpl_top8_103", "sc_E1_kpl_top8", "tie_sec", 103),
    # Family E_DUAL: Local SW2 + KPL PIT concept dual-track
    ("E_DUAL", "E2_dual_soft_95", "sc_E2_dual_soft", "tie_sec", 95),   # IS Primary Champion
    ("E_DUAL", "E2_dual_soft_97", "sc_E2_dual_soft", "tie_sec", 97),   # IS Champion neighbor
    ("E_DUAL", "E3_dual_rot_101", "sc_E3_dual_rot", "tie_sec", 101),   # IS Two-Stage Dual-Track Co-Runner
    ("E_DUAL", "E3_dual_rot_99", "sc_E3_dual_rot", "tie_sec", 99),     # IS Co-Runner neighbor
]

CORE_DEEP_KEYS = {
    "S2_ORIG", "D1_cold30_89", "A1_sw2el_95",
    "B_top10_antiS3_95", "C_top14_97", "E1_pure_top8_91",
    "E2_dual_soft_95", "E2_dual_soft_97", "E3_dual_rot_101", "E3_dual_rot_99",
}


def _run_gate3_worker() -> None:
    """Fresh isolated child process strictly on <= 2024-12-31 truncated caches."""
    print(f"[Gate3-Worker] Start RSS={rss_mb()} MB")
    need_cols = [
        "ts", "j", "date", "ticker", "name", "sw2", "sw2_id", "sw2_lcnt",
        "sc_orig", "tie_orig", "rk_wave", "buyable_next", "gap_pct", "s5a_strict",
        "sw2_el", "sw2_rk_el", "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_r20",
        "sw2_d5", "sw2_d20", "sw2_zt5", "sw2_zt1_cnt", "sw2_inst_l3",
        "sw2_streak", "sw2_sh_ratio", "sw2_r5", "sw2_r20", "sw2_dd40_min10", "sw2_pab20",
        "r1", "r5", "r20", "pos180", "brk180", "amt20v60", "amtr20", "ac_gt_ma20",
        "intra_r1_rk", "intra_r5_rk", "intra_r20_rk", "intra_brk180_rk", "fh_sq", "fh_cnt",
        "kpl_best_5d_rk", "kpl_best_1d_rk", "kpl_best_rot_rk", "kpl_best_1d_cnt",
        "kpl_best_5d_cnt", "kpl_best_20d_cnt", "kpl_best_5d_days", "kpl_best_accel",
        "kpl_in_5d", "kpl_intra_r5_rk", "kpl_intra_brk_rk",
    ]
    df_t = s2l.compute_s2_families(pd.read_parquet(OUT_DIR / "s2_elig_trunc_kpl.parquet", columns=need_cols))
    assert str(df_t["date"].max()) <= "2024-12-31"
    df_t[["date", "ticker", "sc_orig", "sc_E2_dual_soft", "sc_E3_dual_rot", "sc_B_top10_antiS3", "tie_sec"]].to_parquet(
        OUT_DIR / "_gate3_scores_trunc.parquet", index=False
    )

    m = (
        (df_t["sc_E2_dual_soft"] >= 93)
        | (df_t["sc_E3_dual_rot"] >= 97)
        | (df_t["sc_B_top10_antiS3"] >= 93)
        | (df_t["sc_orig"] >= 89)
    )
    cand_t = df_t.loc[
        m,
        ["ts", "j", "date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "s5a_strict",
         "tie_orig", "tie_sec", "sc_orig", "sc_E2_dual_soft", "sc_E3_dual_rot", "sc_B_top10_antiS3"],
    ].copy().reset_index(drop=True)
    del df_t, m
    gc.collect()

    s1_raw = pd.read_parquet(S1_DIR / "s1_policy_candidates.parquet")
    s1_is = s1l.compute_candidate_scores(s1_raw[s1_raw["date"] <= "2024-12-31"].copy())
    s1_need = s1_is[(s1_is["sc_C_sector_leader"] >= 125) | (s1_is["score_v3"] >= 133)].copy().reset_index(drop=True)
    del s1_raw, s1_is
    gc.collect()

    ctx_t = vs.load_v32_context(s2l.NF_TRUNC, s2l.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extend_ctx_s1_lightweight(ctx_t, s2l.NF_TRUNC, s1_need, cutoff_str="2024-12-31")
        s2l.extend_ctx_with_s2_candidates(ctx_t, s2l.NF_TRUNC, cand_t, cutoff_str="2024-12-31")
    s1_c125 = s1l.build_s1_sigs_from_df(ctx_t, s1_need, "sc_C_sector_leader", 125, 5)
    del s1_need
    gc.collect()

    for tag, col, tcol, thr in [
        ("E2", "sc_E2_dual_soft", "tie_sec", 95),
        ("E3", "sc_E3_dual_rot", "tie_sec", 101),
        ("B95", "sc_B_top10_antiS3", "tie_orig", 95),
    ]:
        sigs = s2l.build_s2_sigs_from_df(ctx_t, cand_t, col, tcol, thr, 12)
        ovr2 = dict(ctx_t["sigs"]); ovr2["S2"] = sigs
        ovr3 = dict(ovr2); ovr3["S1"] = s1_c125

        r_sa, _ = vs.sim_v32(ctx_t, strat_spec={"S2": ("S2", thr, 10)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip", sigs_override=ovr2)
        sp2 = dict(vs.V32_SPEC); sp2["S2"] = ("S2", thr, 10)
        r_v2, _ = vs.sim_v32(ctx_t, strat_spec=sp2, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr2)
        sp3 = dict(sp2); sp3["S1"] = ("S1", 125, 40)
        r_v3, _ = vs.sim_v32(ctx_t, strat_spec=sp3, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr3)

        np.save(OUT_DIR / f"_gate3_{tag}_sa_dret.npy", r_sa["daily_ret"])
        np.save(OUT_DIR / f"_gate3_{tag}_v32_dret.npy", r_v2["daily_ret"])
        np.save(OUT_DIR / f"_gate3_{tag}_v33_dret.npy", r_v3["daily_ret"])
        r_sa["trades"].to_csv(OUT_DIR / f"_gate3_{tag}_sa_trades.csv", index=False)
        r_v2["trades"].to_csv(OUT_DIR / f"_gate3_{tag}_v32_trades.csv", index=False)
        r_v3["trades"].to_csv(OUT_DIR / f"_gate3_{tag}_v33_trades.csv", index=False)

    print(f"GATE3_WORKER_OK RSS={rss_mb()} MB")


def _run_gate3_score_diff() -> None:
    """Isolated child process verifying full IS scores == trunc IS scores (0 leak)."""
    sc_t = pd.read_parquet(OUT_DIR / "_gate3_scores_trunc.parquet")
    df_f_is = pd.read_parquet(
        OUT_DIR / "s2_elig_full_kpl.parquet",
        columns=[
            "ts", "j", "date", "ticker", "name", "sw2", "sw2_id", "sw2_lcnt",
            "sc_orig", "tie_orig", "rk_wave", "buyable_next", "gap_pct", "s5a_strict",
            "sw2_el", "sw2_rk_el", "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_r20",
            "sw2_d5", "sw2_d20", "sw2_zt5", "sw2_zt1_cnt", "sw2_inst_l3",
            "sw2_streak", "sw2_sh_ratio", "sw2_r5", "sw2_r20", "sw2_dd40_min10", "sw2_pab20",
            "r1", "r5", "r20", "pos180", "brk180", "amt20v60", "amtr20", "ac_gt_ma20",
            "intra_r1_rk", "intra_r5_rk", "intra_r20_rk", "intra_brk180_rk", "fh_sq", "fh_cnt",
            "kpl_best_5d_rk", "kpl_best_1d_rk", "kpl_best_rot_rk", "kpl_best_1d_cnt",
            "kpl_best_5d_cnt", "kpl_best_20d_cnt", "kpl_best_5d_days", "kpl_best_accel",
            "kpl_in_5d", "kpl_intra_r5_rk", "kpl_intra_brk_rk",
        ],
        filters=[("date", "<=", "2024-12-31")],
    )
    df_f_is = s2l.compute_s2_families(df_f_is)
    m_sc = df_f_is[["date", "ticker", "sc_E2_dual_soft", "sc_E3_dual_rot", "sc_B_top10_antiS3", "tie_sec"]].merge(
        sc_t, on=["date", "ticker"], suffixes=("_full", "_trunc"), how="outer",
    )
    assert len(m_sc) == len(sc_t)
    out = {
        "score_diff_e2": int((m_sc["sc_E2_dual_soft_full"] - m_sc["sc_E2_dual_soft_trunc"]).abs().max()),
        "score_diff_e3": int((m_sc["sc_E3_dual_rot_full"] - m_sc["sc_E3_dual_rot_trunc"]).abs().max()),
        "tie_sec_diff": float((m_sc["tie_sec_full"] - m_sc["tie_sec_trunc"]).abs().max()),
        "score_diff_rss_mb": rss_mb(),
    }
    with open(OUT_DIR / "_gate3_score_diff.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"GATE3_SCORE_DIFF_OK E2={out['score_diff_e2']} E3={out['score_diff_e3']} tie={out['tie_sec_diff']} RSS={out['score_diff_rss_mb']} MB")


def _kline_exact_verify(trades_df: pd.DataFrame) -> dict:
    """Verify Mode B (PURE_TIME_NO_SL) trade entries/exits against raw a_daily/a_delisted_daily."""
    if trades_df.empty:
        return {"n_trades": 0, "max_ret_err_pp": 0.0, "max_px_rel_err_pct": 0.0, "passed": True}
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_px: dict[tuple[str, str], tuple[float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(p6.PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    raw_px[(str(ds_v), str(tk_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v))
    pa.default_memory_pool().release_unused()

    max_ret_pp = 0.0
    max_px_rel = 0.0
    c_buy, c_sell = 0.00125, 0.00175
    worst = None
    for r in trades_df.itertuples(index=False):
        tk = str(r.ticker)
        eo = raw_px.get((str(r.entry_date), tk), (np.nan, np.nan))[0]
        is_open = str(r.exit_reason) in ("HOLDING_OPEN_EOD", "EOD_OPEN")
        xp = raw_px.get((str(r.exit_date), tk), (np.nan, np.nan))
        xo = xp[1] if is_open else xp[0]
        if not (np.isfinite(eo) and eo > 0 and np.isfinite(xo) and xo > 0):
            max_ret_pp = 999.0
            continue
        raw_ret_pct = ((xo * (1.0 - c_sell)) / (eo * (1.0 + c_buy)) - 1.0) * 100.0
        err_pp = abs(float(r.ret_pct) - raw_ret_pct)
        re1 = abs(float(r.entry_adj_px) - eo) / max(abs(eo), 1e-8)
        re2 = abs(float(r.exit_adj_px) - xo) / max(abs(xo), 1e-8)
        if err_pp > max_ret_pp:
            max_ret_pp = err_pp
            worst = f"{r.signal_date} {tk} sim={r.ret_pct:.4f}% raw={raw_ret_pct:.4f}%"
        max_px_rel = max(max_px_rel, re1, re2)
    return {
        "n_trades": int(len(trades_df)),
        "max_ret_err_pp": round(max_ret_pp, 6),
        "max_px_rel_err_pct": round(max_px_rel * 100.0, 6),
        "worst": worst,
        "passed": bool(max_ret_pp < 0.01 and max_px_rel <= 1e-4),
    }


def _block_sign_flip_p(diff_arr: np.ndarray, block: int = 5, n_perm: int = 2000, seed: int = 42) -> dict:
    """5-day block sign-flip test on active daily log-return differences vs S2_ORIG."""
    nz = diff_arr[np.abs(diff_arr) > 1e-12]
    if len(nz) < 10:
        return {"n_active_days": int(len(nz)), "mean_bps": 0.0, "p_val": 1.0}
    n_blk = max(1, len(diff_arr) // block)
    trimmed = diff_arr[: n_blk * block].reshape(n_blk, block)
    blk_sums = trimmed.sum(axis=1)
    obs = float(blk_sums.sum())
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n_blk)
        if float(np.dot(blk_sums, signs)) >= obs:
            ge += 1
    return {
        "n_active_days": int(len(nz)),
        "mean_active_bps": round(float(np.mean(nz) * 10000.0), 2),
        "obs_log_diff": round(float(np.sum(diff_arr)), 4),
        "p_val_vs_orig": round((ge + 1) / (n_perm + 1), 4),
    }


def _trade_bootstrap(ra: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict:
    """2,000x trade bootstrap for mean return & compounding mult quantiles."""
    if len(ra) < 5:
        return {"n": int(len(ra)), "mean_pct": 0.0, "p05_mult": 1.0, "p50_mult": 1.0, "p95_mult": 1.0, "p_mean_le_0": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ra), size=(n_boot, len(ra)))
    samp = ra[idx]
    means = samp.mean(axis=1)
    mults = np.prod(1.0 + samp, axis=1)
    return {
        "n": int(len(ra)),
        "mean_pct": round(float(np.mean(ra) * 100.0), 3),
        "prob_mean_gt_0": round(float(np.mean(means > 0)), 4),
        "p05_mult": round(float(np.percentile(mults, 5)), 3),
        "p50_mult": round(float(np.percentile(mults, 50)), 3),
        "p95_mult": round(float(np.percentile(mults, 95)), 3),
    }


def _compute_parametric_E2(cand: pd.DataFrame, c_lim: int, k_lim: int, bonus: int, pen: int, shr_thr: float) -> pd.Series:
    valid_sw2 = (cand["sw2"].astype(str) != "未知").to_numpy(bool) & (cand["sw2_lcnt"].to_numpy(np.int32) >= 5)
    c_rk = cand["C_sec_rk"].to_numpy(np.int32)
    rk_el = cand["sw2_rk_el"].to_numpy(np.int32)
    kpl_5d = cand["kpl_best_5d_rk"].to_numpy(np.int32)
    shr = np.nan_to_num(cand["sw2_sh_ratio"].to_numpy(np.float64), nan=1.0)
    sc0 = cand["sc_orig"].to_numpy(np.int64)

    dual_both = valid_sw2 & (c_rk <= c_lim) & (kpl_5d <= k_lim)
    dual_cold = (~valid_sw2) | ((rk_el > 25) & (kpl_5d > 10))
    either = valid_sw2 & ((c_rk <= c_lim) | (kpl_5d <= k_lim))
    adj = np.where(dual_both, bonus, np.where(dual_cold, pen, np.where(either, 2, -4)))
    return pd.Series(sc0 + adj + np.where(shr >= shr_thr, 3, 0), index=cand.index, dtype=np.int64)


def _compute_parametric_E3(cand: pd.DataFrame, b_lim: int, k_lim: int, accel_min: float) -> pd.Series:
    valid_sw2 = (cand["sw2"].astype(str) != "未知").to_numpy(bool) & (cand["sw2_lcnt"].to_numpy(np.int32) >= 5)
    b_rk = cand["B_sec_rk"].to_numpy(np.int32)
    rk_r20 = cand["sw2_rk_r20"].to_numpy(np.int32)
    streak = np.nan_to_num(cand["sw2_streak"].to_numpy(np.float64), nan=0.0)
    kpl_rot = cand["kpl_best_rot_rk"].to_numpy(np.int32)
    kpl_1d = cand["kpl_best_1d_cnt"].to_numpy(np.int32)
    kpl_acc = cand["kpl_best_accel"].to_numpy(np.float64)
    brk180 = np.nan_to_num(cand["brk180"].to_numpy(np.float64), nan=0.5)
    pos180 = np.nan_to_num(cand["pos180"].to_numpy(np.float64), nan=0.5)
    r20 = np.nan_to_num(cand["r20"].to_numpy(np.float64), nan=0.0)
    ac_gt_ma20 = cand["ac_gt_ma20"].to_numpy(bool)
    intra_r5 = np.nan_to_num(cand["intra_r5_rk"].to_numpy(np.float64), nan=0.5)
    sc0 = cand["sc_orig"].to_numpy(np.int64)

    ldr = (
        np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0))
        + np.where(ac_gt_ma20 & (pos180 <= 0.88), 4, np.where(pos180 > 0.94, -4, 0))
        + np.where((intra_r5 >= 0.65) & (r20 <= 0.45), 4, np.where(r20 > 0.70, -4, 0))
    )
    anti_s3 = np.where((rk_r20 <= 5) & (streak >= 2), -12, 0)
    kpl_hot = (kpl_rot <= k_lim) & (kpl_1d >= 2) & (kpl_acc >= accel_min)
    b_half = max(4, b_lim // 2 + 1)
    gate = np.where(valid_sw2 & (b_rk <= b_lim) & kpl_hot, 8, np.where(valid_sw2 & ((b_rk <= b_half) | kpl_hot), 2, -40))
    return pd.Series(sc0 + gate + ldr + anti_s3, index=cand.index, dtype=np.int64)


def run_main() -> None:
    print(f"[Step4-OOS] Start RSS={rss_mb()} MB")
    # =========================================================================
    # PHASE A: Run Gate 3 isolated child workers BEFORE loading full ctx (keeps Peak RSS << 1800 MB)
    # =========================================================================
    proc = subprocess.run(
        ["/opt/homebrew/bin/python3.13", __file__, "--gate3-worker"],
        capture_output=True, text=True, check=True,
    )
    print("[Gate3-Parent] Worker stdout:", proc.stdout.strip())
    proc2 = subprocess.run(
        ["/opt/homebrew/bin/python3.13", __file__, "--gate3-score-diff"],
        capture_output=True, text=True, check=True,
    )
    print("[Gate3-Parent] ScoreDiff stdout:", proc2.stdout.strip())
    with open(OUT_DIR / "_gate3_score_diff.json", "r", encoding="utf-8") as f:
        g3_sd = json.load(f)
    g3_score_diff_e2 = int(g3_sd["score_diff_e2"])
    g3_score_diff_e3 = int(g3_sd["score_diff_e3"])
    g3_tie_diff = float(g3_sd["tie_sec_diff"])

    # =========================================================================
    # PHASE B: Load compact full candidates & full V3.2 context -> OOS Blind Tests & Gates 1/4
    # =========================================================================
    cand = pd.read_parquet(OUT_DIR / "_cand_full_compact.parquet")
    # Exact union mask of rows reachable by LOCKED_SLATE + Gate 4 parametric boxes (cuts env extension 70%)
    need_mask = cand["sc_orig"].to_numpy(np.int64) >= 89
    for _, _, col, _, thr in LOCKED_SLATE:
        need_mask |= (cand[col].to_numpy(np.int64) >= thr)
    for c_lim, k_lim in ((12, 6), (15, 8), (18, 10), (22, 12)):
        need_mask |= (_compute_parametric_E2(cand, c_lim, k_lim, 8, -12, 1.15).to_numpy(np.int64) >= 91)
    for b_lim, k_lim, acc in ((10, 6, 0.85), (14, 8, 0.90), (18, 10, 0.85)):
        need_mask |= (_compute_parametric_E3(cand, b_lim, k_lim, acc).to_numpy(np.int64) >= 97)
    cand = cand.loc[need_mask].copy().reset_index(drop=True)
    del need_mask
    gc.collect()
    print(f"[Step4-OOS] cand filtered to exact needed union rows={len(cand)} (unique tickers={cand['ticker'].nunique()}), RSS={rss_mb()} MB")

    s1_raw = pd.read_parquet(S1_DIR / "s1_policy_candidates.parquet")
    s1_full = s1l.compute_candidate_scores(s1_raw)
    del s1_raw
    s1_need = s1_full[(s1_full["sc_C_sector_leader"] >= 125) | (s1_full["score_v3"] >= 133)].copy().reset_index(drop=True)
    del s1_full
    gc.collect()

    ctx = vs.load_v32_context(s2l.NF_FULL, s2l.BD_FULL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extend_ctx_s1_lightweight(ctx, s2l.NF_FULL, s1_need)
        s2l.extend_ctx_with_s2_candidates(ctx, s2l.NF_FULL, cand)
    print(f"[Step4-OOS] ctx loaded & extended, RSS={rss_mb()} MB")

    s1_bundle_sigs = dict(ctx["sigs"]["S1"])
    s1_prod_sigs = s1l.build_s1_sigs_from_df(ctx, s1_need, "score_v3", 133, 5)
    s1_c125_sigs = s1l.build_s1_sigs_from_df(ctx, s1_need, "sc_C_sector_leader", 125, 5)
    del s1_need
    gc.collect()

    # Exact baseline parity checks
    r_b_orig, _ = vs.sim_v32(ctx, strat_spec={"S2": ("S2", 91, 10)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip")
    w_b_orig = s2l.eval_windows(ctx["env"], r_b_orig)
    assert w_b_orig["IS"]["n_trades"] == 49 and abs(w_b_orig["IS"]["mult"] - 3.433) < 0.002
    assert w_b_orig["OOS"]["n_trades"] == 28 and abs(w_b_orig["OOS"]["mult"] - 3.977) < 0.002

    r_v33_orig, _ = vs.sim_v32(
        ctx,
        strat_spec={**vs.V32_SPEC, "S1": ("S1", 125, 40)},
        mode="PURE_TIME_NO_SL",
        arbiter_mode="P_S1_S3_S2_S4",
        yield_rule="R2",
        s5a_target_fams=("S1", "S2", "S3"),
        s5a_mode="skip",
        sigs_override={**ctx["sigs"], "S1": s1_c125_sigs},
    )
    w_v33_orig = s2l.eval_windows(ctx["env"], r_v33_orig)
    assert w_v33_orig["OOS"]["n_trades"] == 33 and abs(w_v33_orig["OOS"]["mult"] - 6.479) < 0.002
    print(f"[Step4-OOS] Baseline full parity verified OK! S2_ORIG OOS={w_b_orig['OOS']['mult']}x | V33_C125 OOS={w_v33_orig['OOS']['mult']}x")

    # Helper to run one S2 dict across legs
    perf_rows = []
    collision_rows = []
    sigs_cache = {}
    res_cache = {}

    def _run_leg(fam: str, nm: str, thr: int, sigs_s2: dict, leg: str, mode_name: str, rt_bps: int = 30) -> tuple[dict, dict]:
        ovr = dict(ctx["sigs"])
        ovr["S2"] = sigs_s2
        if leg == "Standalone_S2":
            sp = {"S2": ("S2", thr, 10)}
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode=mode_name, arbiter_mode="IDLE_FILLER", yield_rule="R0", rt_bps=rt_bps, s5a_target_fams=("S2",), s5a_mode="skip", sigs_override=ovr)
        elif leg == "Merged_V32_Bundle":
            ovr["S1"] = s1_bundle_sigs
            sp = dict(vs.V32_SPEC); sp["S2"] = ("S2", thr, 10)
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode=mode_name, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", rt_bps=rt_bps, s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
        elif leg == "Merged_V32_ProdS1":
            ovr["S1"] = s1_prod_sigs
            sp = dict(vs.V32_SPEC); sp["S2"] = ("S2", thr, 10)
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode=mode_name, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", rt_bps=rt_bps, s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
        elif leg == "Merged_V33_C125":
            ovr["S1"] = s1_c125_sigs
            sp = dict(vs.V32_SPEC); sp["S1"] = ("S1", 125, 40); sp["S2"] = ("S2", thr, 10)
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode=mode_name, arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", rt_bps=rt_bps, s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
        else:
            raise ValueError(leg)
        wm = s2l.eval_windows(ctx["env"], r)
        for wname, d in wm.items():
            perf_rows.append({
                "family": fam, "variant": nm, "thr": thr, "leg": leg,
                "mode": "Mode_B" if mode_name == "PURE_TIME_NO_SL" else "Mode_A",
                "rt_bps": rt_bps, "window": wname, **d,
            })
        return r, wm

    for fam, nm, col, tcol, thr in LOCKED_SLATE:
        sigs = ctx["sigs"]["S2"] if nm == "S2_ORIG" else s2l.build_s2_sigs_from_df(ctx, cand, col, tcol, thr, 12)
        sigs_cache[nm] = (thr, sigs)

        # Always run Mode B: Standalone, V3.2 Bundle, V3.3 C125; plus Mode A Standalone
        for leg in ("Standalone_S2", "Merged_V32_Bundle", "Merged_V33_C125"):
            r, wm = _run_leg(fam, nm, thr, sigs, leg, "PURE_TIME_NO_SL", 30)
            res_cache[(nm, leg, "Mode_B", 30)] = (r, wm)
        r_ma, wm_ma = _run_leg(fam, nm, thr, sigs, "Standalone_S2", "PEAK_IN_WINDOW", 30)
        res_cache[(nm, "Standalone_S2", "Mode_A", 30)] = (r_ma, wm_ma)

        # For core contenders, also run Merged_V32_ProdS1 (Mode B & A) + Mode A on V3.2 Bundle & V3.3 C125
        if nm in CORE_DEEP_KEYS:
            r_ps1, wm_ps1 = _run_leg(fam, nm, thr, sigs, "Merged_V32_ProdS1", "PURE_TIME_NO_SL", 30)
            res_cache[(nm, "Merged_V32_ProdS1", "Mode_B", 30)] = (r_ps1, wm_ps1)
            for leg in ("Merged_V32_Bundle", "Merged_V32_ProdS1", "Merged_V33_C125"):
                r_a2, wm_a2 = _run_leg(fam, nm, thr, sigs, leg, "PEAK_IN_WINDOW", 30)
                res_cache[(nm, leg, "Mode_A", 30)] = (r_a2, wm_a2)

        # S3 Sector Overlap & Executed Complementarity Audit (IS & OOS)
        for wname, lo, hi in (("IS", "2021-01-04", "2024-12-31"), ("OOS", "2025-01-01", "2026-11-27")):
            cs_d = s2l.compute_s3_collision_stats(ctx, sigs, thr, lo, hi)
            tr_v33 = res_cache[(nm, "Merged_V33_C125", "Mode_B", 30)][0]["trades"]
            sub_v33 = tr_v33[(tr_v33["signal_date"] >= lo) & (tr_v33["signal_date"] <= hi)]
            s2_exec = sub_v33[sub_v33["orig_strat"] == "S2"]
            s3_sw2s = set(sub_v33[sub_v33["orig_strat"] == "S3"]["sw2"].astype(str))
            n_s2_ex = int(len(s2_exec))
            n_s2_non_s3 = int((~s2_exec["sw2"].astype(str).isin(s3_sw2s)).sum()) if n_s2_ex > 0 else 0
            s2_wr = round(float((s2_exec["ret"] > 0).mean() * 100.0), 1) if n_s2_ex > 0 else 0.0
            s2_avg = round(float(s2_exec["ret"].mean() * 100.0), 2) if n_s2_ex > 0 else 0.0
            collision_rows.append({
                "family": fam, "variant": nm, "window": wname, **cs_d,
                "v33_exec_S2_n": n_s2_ex, "v33_exec_S2_nonS3_sw2_n": n_s2_non_s3,
                "v33_exec_S2_wr": s2_wr, "v33_exec_S2_avg_pct": s2_avg,
            })

    # Print OOS summary table cleanly BEFORE Gates
    perf_df = pd.DataFrame(perf_rows)
    col_df = pd.DataFrame(collision_rows)
    print("\n=== OOS BLIND TEST SUMMARY (Mode B, 30 bps) ===")
    for leg in ("Standalone_S2", "Merged_V32_Bundle", "Merged_V32_ProdS1", "Merged_V33_C125"):
        sub = perf_df[(perf_df["leg"] == leg) & (perf_df["mode"] == "Mode_B") & (perf_df["rt_bps"] == 30) & (perf_df["window"] == "OOS")]
        if sub.empty:
            continue
        print(f"\n--- {leg} [OOS] ---")
        show = sub[["family", "variant", "thr", "n_trades", "mult", "cagr_pct", "mdd_pct", "sharpe", "win_rate_pct", "payoff_ratio", "ex_top3_mult", "n_S2"]]
        print(show.to_string(index=False))

    # =========================================================================
    # GATE 1: Slippage Stress (0 / 30 / 60 / 120 bps) across core contenders
    # =========================================================================
    gate1_variants = ["S2_ORIG", "D1_cold30_89", "B_top10_antiS3_95", "C_top14_97", "E2_dual_soft_95", "E3_dual_rot_101"]
    for nm in gate1_variants:
        fam = [x[0] for x in LOCKED_SLATE if x[1] == nm][0]
        thr, sigs = sigs_cache[nm]
        for bps in (0, 60, 120):
            for leg in ("Standalone_S2", "Merged_V32_Bundle", "Merged_V32_ProdS1", "Merged_V33_C125"):
                _run_leg(fam, nm, thr, sigs, leg, "PURE_TIME_NO_SL", bps)
                _run_leg(fam, nm, thr, sigs, leg, "PEAK_IN_WINDOW", bps)
        # Also include Mode_A 30 bps if not already added
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(OUT_DIR / "step4_full_performance.csv", index=False)
    col_df.to_csv(OUT_DIR / "step4_s3_collision.csv", index=False)

    # =========================================================================
    # GATE 3: Independent <= 2024/12/31 Truncation Trade & DailyRet Parity
    # =========================================================================
    t_end_is = int(np.searchsorted(ctx["env"].dates, "2024-12-31", side="right"))
    gate3_res = {
        "score_diff_e2": g3_score_diff_e2,
        "score_diff_e3": g3_score_diff_e3,
        "tie_sec_diff": g3_tie_diff,
        "legs": {},
    }
    for tag, nm in [("E2", "E2_dual_soft_95"), ("E3", "E3_dual_rot_101"), ("B95", "B_top10_antiS3_95")]:
        for leg_tag, leg_nm in [("sa", "Standalone_S2"), ("v32", "Merged_V32_Bundle"), ("v33", "Merged_V33_C125")]:
            dret_t = np.load(OUT_DIR / f"_gate3_{tag}_{leg_tag}_dret.npy")
            dret_f = res_cache[(nm, leg_nm, "Mode_B", 30)][0]["daily_ret"][:t_end_is]
            max_dret_diff = float(np.max(np.abs(dret_f - dret_t)))
            tr_t = pd.read_csv(OUT_DIR / f"_gate3_{tag}_{leg_tag}_trades.csv")
            tr_f = res_cache[(nm, leg_nm, "Mode_B", 30)][0]["trades"]
            tr_f_is = tr_f[tr_f["signal_date"] <= "2024-12-31"].reset_index(drop=True)
            seq_match = (tr_t["ticker"].tolist() == tr_f_is["ticker"].tolist()) and (tr_t["entry_date"].tolist() == tr_f_is["entry_date"].tolist())
            gate3_res["legs"][f"{tag}_{leg_tag}"] = {
                "max_dret_diff": max_dret_diff,
                "trade_seq_match": bool(seq_match),
                "n_trunc": int(len(tr_t)),
                "n_full_is": int(len(tr_f_is)),
                "passed": bool(max_dret_diff < 1e-12 and seq_match),
            }

    # =========================================================================
    # GATE 4: Neighbor Parameter Smoothness Plateau (IS & OOS, E2 & E3)
    # =========================================================================
    g4_rows = []
    # E2 plateau grid: thr x top_k x (c_lim, k_lim, bonus, pen, shr_thr)
    for thr_p in (91, 93, 95, 97, 99):
        sc_p = _compute_parametric_E2(cand, 15, 8, 8, -12, 1.15)
        cand["sc_param_tmp"] = sc_p
        sigs_p = s2l.build_s2_sigs_from_df(ctx, cand, "sc_param_tmp", "tie_sec", thr_p, 12)
        for leg, sp, ovr_extra in [
            ("Standalone_S2", {"S2": ("S2", thr_p, 10)}, {}),
            ("Merged_V33_C125", {**vs.V32_SPEC, "S1": ("S1", 125, 40), "S2": ("S2", thr_p, 10)}, {"S1": s1_c125_sigs}),
        ]:
            ovr = {**ctx["sigs"], **ovr_extra, "S2": sigs_p}
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER" if leg == "Standalone_S2" else "P_S1_S3_S2_S4", yield_rule="R0" if leg == "Standalone_S2" else "R2", s5a_target_fams=("S2",) if leg == "Standalone_S2" else ("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            wm = s2l.eval_windows(ctx["env"], r)
            g4_rows.append({"model": "E2_dual_soft", "axis": "thr", "val": f"thr={thr_p}", "leg": leg, "is_mult": wm["IS"]["mult"], "oos_mult": wm["OOS"]["mult"], "y6_mult": wm["6Y"]["mult"], "y6_mdd": wm["6Y"]["mdd_pct"]})

    for c_lim, k_lim, lbl in [(12, 6, "box_12_6"), (15, 8, "box_15_8"), (18, 10, "box_18_10"), (22, 12, "box_22_12")]:
        cand["sc_param_tmp"] = _compute_parametric_E2(cand, c_lim, k_lim, 8, -12, 1.15)
        sigs_p = s2l.build_s2_sigs_from_df(ctx, cand, "sc_param_tmp", "tie_sec", 95, 12)
        for leg, sp, ovr_extra in [
            ("Standalone_S2", {"S2": ("S2", 95, 10)}, {}),
            ("Merged_V33_C125", {**vs.V32_SPEC, "S1": ("S1", 125, 40), "S2": ("S2", 95, 10)}, {"S1": s1_c125_sigs}),
        ]:
            ovr = {**ctx["sigs"], **ovr_extra, "S2": sigs_p}
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER" if leg == "Standalone_S2" else "P_S1_S3_S2_S4", yield_rule="R0" if leg == "Standalone_S2" else "R2", s5a_target_fams=("S2",) if leg == "Standalone_S2" else ("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            wm = s2l.eval_windows(ctx["env"], r)
            g4_rows.append({"model": "E2_dual_soft", "axis": "box", "val": lbl, "leg": leg, "is_mult": wm["IS"]["mult"], "oos_mult": wm["OOS"]["mult"], "y6_mult": wm["6Y"]["mult"], "y6_mdd": wm["6Y"]["mdd_pct"]})

    for tk in (6, 9, 12, 16):
        sigs_p = s2l.build_s2_sigs_from_df(ctx, cand, "sc_E2_dual_soft", "tie_sec", 95, tk)
        for leg, sp, ovr_extra in [
            ("Standalone_S2", {"S2": ("S2", 95, 10)}, {}),
            ("Merged_V33_C125", {**vs.V32_SPEC, "S1": ("S1", 125, 40), "S2": ("S2", 95, 10)}, {"S1": s1_c125_sigs}),
        ]:
            ovr = {**ctx["sigs"], **ovr_extra, "S2": sigs_p}
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER" if leg == "Standalone_S2" else "P_S1_S3_S2_S4", yield_rule="R0" if leg == "Standalone_S2" else "R2", s5a_target_fams=("S2",) if leg == "Standalone_S2" else ("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            wm = s2l.eval_windows(ctx["env"], r)
            g4_rows.append({"model": "E2_dual_soft", "axis": "top_k", "val": f"top{tk}", "leg": leg, "is_mult": wm["IS"]["mult"], "oos_mult": wm["OOS"]["mult"], "y6_mult": wm["6Y"]["mult"], "y6_mdd": wm["6Y"]["mdd_pct"]})

    # E3 plateau grid
    for thr_p in (97, 99, 101, 103, 105):
        sigs_p = s2l.build_s2_sigs_from_df(ctx, cand, "sc_E3_dual_rot", "tie_sec", thr_p, 12)
        for leg, sp, ovr_extra in [
            ("Standalone_S2", {"S2": ("S2", thr_p, 10)}, {}),
            ("Merged_V33_C125", {**vs.V32_SPEC, "S1": ("S1", 125, 40), "S2": ("S2", thr_p, 10)}, {"S1": s1_c125_sigs}),
        ]:
            ovr = {**ctx["sigs"], **ovr_extra, "S2": sigs_p}
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER" if leg == "Standalone_S2" else "P_S1_S3_S2_S4", yield_rule="R0" if leg == "Standalone_S2" else "R2", s5a_target_fams=("S2",) if leg == "Standalone_S2" else ("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            wm = s2l.eval_windows(ctx["env"], r)
            g4_rows.append({"model": "E3_dual_rot", "axis": "thr", "val": f"thr={thr_p}", "leg": leg, "is_mult": wm["IS"]["mult"], "oos_mult": wm["OOS"]["mult"], "y6_mult": wm["6Y"]["mult"], "y6_mdd": wm["6Y"]["mdd_pct"]})

    for b_lim, k_lim, acc, lbl in [(10, 6, 0.85, "b10_k6"), (14, 8, 0.90, "b14_k8"), (18, 10, 0.85, "b18_k10")]:
        cand["sc_param_tmp"] = _compute_parametric_E3(cand, b_lim, k_lim, acc)
        sigs_p = s2l.build_s2_sigs_from_df(ctx, cand, "sc_param_tmp", "tie_sec", 101, 12)
        for leg, sp, ovr_extra in [
            ("Standalone_S2", {"S2": ("S2", 101, 10)}, {}),
            ("Merged_V33_C125", {**vs.V32_SPEC, "S1": ("S1", 125, 40), "S2": ("S2", 101, 10)}, {"S1": s1_c125_sigs}),
        ]:
            ovr = {**ctx["sigs"], **ovr_extra, "S2": sigs_p}
            r, _ = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER" if leg == "Standalone_S2" else "P_S1_S3_S2_S4", yield_rule="R0" if leg == "Standalone_S2" else "R2", s5a_target_fams=("S2",) if leg == "Standalone_S2" else ("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            wm = s2l.eval_windows(ctx["env"], r)
            g4_rows.append({"model": "E3_dual_rot", "axis": "box", "val": lbl, "leg": leg, "is_mult": wm["IS"]["mult"], "oos_mult": wm["OOS"]["mult"], "y6_mult": wm["6Y"]["mult"], "y6_mdd": wm["6Y"]["mdd_pct"]})

    cand.drop(columns=["sc_param_tmp"], inplace=True, errors="ignore")
    g4_df = pd.DataFrame(g4_rows)
    g4_df.to_csv(OUT_DIR / "step4_gate4_plateau.csv", index=False)

    # =========================================================================
    # GATE 5: 2,000x Permutation Sign-Flip & Trade Bootstrap
    # =========================================================================
    gate5_res = {}
    dates = ctx["env"].dates
    m_is = (dates >= "2021-01-04") & (dates <= "2024-12-31")
    m_oos = (dates >= "2025-01-01") & (dates <= "2026-11-27")
    m_6y = (dates >= "2021-01-04") & (dates <= "2026-11-27")
    for nm in ("E2_dual_soft_95", "E3_dual_rot_101", "B_top10_antiS3_95", "C_top14_97", "D1_cold30_89"):
        gate5_res[nm] = {}
        for leg in ("Standalone_S2", "Merged_V32_Bundle", "Merged_V33_C125"):
            r_cand = res_cache[(nm, leg, "Mode_B", 30)][0]
            r_orig = res_cache[("S2_ORIG", leg, "Mode_B", 30)][0]
            diff = np.log1p(r_cand["daily_ret"]) - np.log1p(r_orig["daily_ret"])
            tr_c = r_cand["trades"]
            gate5_res[nm][leg] = {
                "perm_IS": _block_sign_flip_p(diff[m_is], block=5, n_perm=2000, seed=101),
                "perm_OOS": _block_sign_flip_p(diff[m_oos], block=5, n_perm=2000, seed=102),
                "perm_6Y": _block_sign_flip_p(diff[m_6y], block=5, n_perm=2000, seed=103),
                "boot_IS": _trade_bootstrap(tr_c[tr_c["signal_date"] <= "2024-12-31"]["ret"].to_numpy(np.float64), 2000, 201),
                "boot_OOS": _trade_bootstrap(tr_c[tr_c["signal_date"] >= "2025-01-01"]["ret"].to_numpy(np.float64), 2000, 202),
                "boot_6Y": _trade_bootstrap(tr_c["ret"].to_numpy(np.float64), 2000, 203),
            }

    # =========================================================================
    # GATE 6: K-line Exact Reconciliation (< 0.01 pp) + Static Audit + RSS
    # =========================================================================
    gate6_kline = {}
    for nm in ("S2_ORIG", "E2_dual_soft_95", "E3_dual_rot_101", "B_top10_antiS3_95"):
        for leg in ("Standalone_S2", "Merged_V32_Bundle", "Merged_V33_C125"):
            tr_df = res_cache[(nm, leg, "Mode_B", 30)][0]["trades"]
            gate6_kline[f"{nm}__{leg}"] = _kline_exact_verify(tr_df)

    sa_hits = p6.run_static_audit(OUT_DIR)
    peak_rss = rss_mb()

    # Save key trade logs for post-hoc OOS mechanism autopsy (no re-sim needed)
    for nm in ("S2_ORIG", "D1_cold30_89", "B_top10_antiS3_95", "C_top14_97", "E1_pure_top8_91", "E2_dual_soft_95", "E3_dual_rot_101"):
        res_cache[(nm, "Standalone_S2", "Mode_B", 30)][0]["trades"].to_csv(OUT_DIR / f"_trades_sa_{nm}.csv", index=False)
        res_cache[(nm, "Merged_V33_C125", "Mode_B", 30)][0]["trades"].to_csv(OUT_DIR / f"_trades_v33_{nm}.csv", index=False)

    audit_summary = {
        "gate3": gate3_res,
        "gate5": gate5_res,
        "gate6": {
            "kline_reconcile": gate6_kline,
            "static_audit_hits": sa_hits,
            "peak_rss_mb": peak_rss,
            "rss_under_1800": bool(peak_rss < 1800.0),
        },
    }
    with open(OUT_DIR / "step4_gates_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, ensure_ascii=False, indent=2)

    print("\n=== GATE 3 TRUNCATION AUDIT ===")
    print(json.dumps(gate3_res, ensure_ascii=False, indent=2))
    print("\n=== GATE 4 PLATEAU SUMMARY (Standalone_S2 & Merged_V33_C125) ===")
    print(g4_df.to_string(index=False))
    print("\n=== GATE 5 KEY PERMUTATION / BOOTSTRAP ===")
    for nm in ("E2_dual_soft_95", "E3_dual_rot_101"):
        print(f"  {nm}:", json.dumps(gate5_res[nm], ensure_ascii=False))
    print(f"\n=== GATE 6 AUDIT === static_hits={len(sa_hits)}, peak_rss={peak_rss} MB")
    for k, v in gate6_kline.items():
        print(f"  {k}: n={v['n_trades']}, max_ret_err_pp={v['max_ret_err_pp']}, passed={v['passed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate3-worker", action="store_true")
    ap.add_argument("--gate3-score-diff", action="store_true")
    args = ap.parse_args()
    if args.gate3_worker:
        _run_gate3_worker()
    elif args.gate3_score_diff:
        _run_gate3_score_diff()
    else:
        run_main()
