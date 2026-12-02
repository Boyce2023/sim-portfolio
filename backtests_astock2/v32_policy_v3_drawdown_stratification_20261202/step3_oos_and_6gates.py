#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_oos_and_6gates.py
Step 3 (OOS Blind Test + V3.2 Head-to-Head + Full Wave Table + 2026/11/27 Case Study)
& Step 4 (Playbook 6-Gate Red-Team Audit) on the strictly IS-locked candidate:
  Primary Champion: C_sec_lead (sc_C_sector_leader >= 125)
  Pre-registered IS ablations: C_sec_lead (thr=120), D1_clip0 (140), A_dual (150), B_matrix (155)
  Baselines: ORIG_S1_V3_PROD (score_v3 >= 133 exact v3_daily_pipeline) & ORIG_V21_BUNDLE (BD_FULL)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_policy_v3_drawdown_stratification_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import _p6_common as p6  # noqa: E402

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _build_orig_v3_sigs(ctx: dict, df_sub: pd.DataFrame, thr: int = 133) -> dict[int, list[dict]]:
    """Exact S1_V3 production signal dict sorted by rk_v3."""
    env = ctx["env"]
    d2ts = ctx["_d2ts"]
    tk2m = ctx["_tk2m"]
    sub = df_sub[df_sub["score_v3"] >= thr].sort_values(["date", "rk_v3"])
    sigs: dict[int, list[dict]] = {}
    for ds, g in sub.groupby("date", sort=False):
        ts = d2ts.get(str(ds))
        if ts is None or ts >= env.T - 1:
            continue
        lst = []
        for rk, row in enumerate(g.head(5).itertuples(index=False), 1):
            m = tk2m.get(str(row.ticker))
            if m is None:
                continue
            lst.append({
                "m": int(m),
                "score": int(row.score_v3),
                "rank": rk,
                "buyable_next": bool(row.buyable_next),
                "gap_pct": float(row.gap_pct) if np.isfinite(row.gap_pct) else 0.0,
                "name": str(row.name),
                "sw2": str(row.sw2),
            })
        if lst:
            sigs[int(ts)] = lst
    return sigs


def _run_gate3_worker() -> None:
    """Isolated child-process check strictly using <= 2024-12-31 truncated caches."""
    import step1_data_and_anatomy as s1a

    df_trunc = s1a.extract_dataset(cutoff_date="2024-12-31", use_trunc=True)
    df_trunc = lib.compute_candidate_scores(df_trunc)
    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, df_trunc, cutoff_str="2024-12-31")

    ovr_t = dict(ctx_t["sigs"])
    ovr_t["S1"] = lib.build_s1_sigs_from_df(ctx_t, df_trunc, "sc_C_sector_leader", 125, 5)
    sp_s1 = {"S1": ("S1", 125, 40)}
    sp_v32 = dict(vs.V32_SPEC)
    sp_v32["S1"] = ("S1", 125, 40)

    r_s1, _ = vs.sim_v32(ctx_t, strat_spec=sp_s1, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr_t)
    r_v32, _ = vs.sim_v32(ctx_t, strat_spec=sp_v32, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr_t)

    df_trunc[["date", "ticker", "score_v3", "sc_C_sector_leader", "C_sec_score", "C_sec_rank"]].to_parquet(OUT_DIR / "_gate3_scores_trunc.parquet", index=False)
    r_s1["trades"].to_csv(OUT_DIR / "_gate3_s1_trades_trunc.csv", index=False)
    r_v32["trades"].to_csv(OUT_DIR / "_gate3_v32_trades_trunc.csv", index=False)
    np.save(OUT_DIR / "_gate3_s1_dret_trunc.npy", r_s1["daily_ret"])
    np.save(OUT_DIR / "_gate3_v32_dret_trunc.npy", r_v32["daily_ret"])
    print("GATE3_WORKER_OK", len(df_trunc), len(r_s1["trades"]), len(r_v32["trades"]), rss_mb())


def _kline_exact_verify(trades_df: pd.DataFrame) -> dict:
    """Verify entry/exit adjusted returns and prices against raw a_daily/a_delisted_daily."""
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


def _compute_C_parametric(
    df: pd.DataFrame,
    top_k_sec: int = 2,
    sw2_clr_cut: float = -0.22,
    r1_lead_cut: float = 0.065,
    dsh_guard: float = 75.0,
) -> pd.Series:
    """Parametric version of C_sec_lead for Gate 4 smooth plateau perturbation."""
    score_v3 = df["score_v3"].to_numpy(np.int64)
    r1_us = df["R1_us"].to_numpy(np.int64)
    r5_pos = df["R5_pos"].to_numpy(np.int64)
    base_core = score_v3 - r1_us - r5_pos

    c3_r5 = df["c3_r5"].fillna(0.0).to_numpy(np.float64)
    c3_r20 = df["c3_r20"].fillna(0.0).to_numpy(np.float64)
    c3_dd120 = df["c3_dd120"].fillna(0.0).to_numpy(np.float64)
    sw2_dd120 = df["sw2_dd120"].fillna(0.0).to_numpy(np.float64)
    sw2_r5 = df["sw2_r5"].fillna(0.0).to_numpy(np.float64)
    sw2_nliq = df["sw2_n_liq"].fillna(0).to_numpy(np.float64)
    dd120 = df["dd120"].fillna(0.0).to_numpy(np.float64)
    dsh120 = df["dsh120"].fillna(60.0).to_numpy(np.float64)
    r1 = df["r1"].fillna(0.0).to_numpy(np.float64)
    r20 = df["r20"].fillna(0.0).to_numpy(np.float64)
    r5_ex_sw2 = df["r5_ex_sw2"].fillna(0.0).to_numpy(np.float64)
    intra_r20_rk = df["intra_r20_rk"].fillna(0.5).to_numpy(np.float64)
    amtr20 = df["amtr20"].fillna(1.0).to_numpy(np.float64)

    slump_short = (c3_r20 <= -0.025) | (c3_r5 <= -0.020) | (sw2_r5 <= -0.050)
    fall_knife = (~slump_short) & (dd120 <= -0.30) & (r20 <= -0.15)

    valid_sec = (df["sw2"].astype(str) != "未知") & (sw2_nliq >= 3)
    sec_df = df[valid_sec].groupby(["tc", "sw2"], as_index=False).agg(
        sw2_dd120=("sw2_dd120", "first"),
        sw2_r5=("sw2_r5", "first"),
        sw2_inst=("sw2_inst_l3", "first"),
        c3_r20=("c3_r20", "first"),
        c3_r5=("c3_r5", "first"),
        c3_dd120=("c3_dd120", "first"),
        sw2_max_pol=("pol_sc", "max"),
        sw2_n_cands=("ticker", "count"),
    )
    sec_mac_dep = (sec_df["c3_r20"] <= -0.025) | (sec_df["c3_r5"] <= -0.020) | (sec_df["c3_dd120"] <= -0.080)
    sec_clr_pts = np.where(
        sec_df["sw2_dd120"] <= sw2_clr_cut,
        14,
        np.where(sec_df["sw2_dd120"] <= -0.15, 7, np.where((~sec_mac_dep) & (sec_df["sw2_dd120"] > -0.15), -10, 0)),
    )
    sec_slump_pts = np.where(sec_df["sw2_r5"] <= -0.05, 10, np.where(sec_mac_dep, 8, -4))
    sec_inst_pts = np.where(sec_df["sw2_inst"] >= 0.30, 8, np.where(sec_df["sw2_inst"] >= 0.0, 2, -6))
    sec_pol_pts = np.where((sec_df["sw2_max_pol"] >= 2) & (sec_df["sw2_n_cands"] >= 2), 6, np.where(sec_df["sw2_max_pol"] >= 2, 2, 0))
    sec_df["sec_sc"] = sec_clr_pts + sec_slump_pts + sec_inst_pts + sec_pol_pts
    sec_df["sec_tie"] = -sec_df["sw2_dd120"].fillna(0.0)
    sec_df = sec_df.sort_values(["tc", "sec_sc", "sec_tie", "sw2_inst"], ascending=[True, False, False, False])
    sec_df["sec_rk"] = sec_df.groupby("tc").cumcount() + 1

    merged = df[["tc", "sw2"]].merge(sec_df[["tc", "sw2", "sec_sc", "sec_rk"]], on=["tc", "sw2"], how="left")
    sec_sc = merged["sec_sc"].fillna(-20).to_numpy(np.int64)
    sec_rk = merged["sec_rk"].fillna(99).to_numpy(np.int64)

    c_sec_gate = np.where((sec_rk <= top_k_sec) & (sec_sc >= 14), 10, -40)
    c_stk_clr = np.where(dd120 <= -0.30, 12, np.where(dd120 <= -0.18, 6, 0))
    c_macro = np.where(fall_knife, -14, np.where(slump_short, 10, np.where(c3_dd120 <= -0.08, 4, -6)))
    c_intra_lead = (
        np.where(intra_r20_rk >= 0.65, 6, np.where(r5_ex_sw2 > 0.0, 3, 0))
        + np.where((r1 >= r1_lead_cut) & (amtr20 >= 1.20), 8, np.where(r1 < (r1_lead_cut - 0.01), -6, 2))
        + np.where((dsh120 >= dsh_guard) & (r1 < r1_lead_cut), -8, 0)
    )
    return pd.Series(base_core + c_sec_gate + c_stk_clr + c_macro + c_intra_lead, index=df.index)


def main() -> None:
    if "--gate3-worker" in sys.argv:
        _run_gate3_worker()
        return

    t0 = time.time()
    df_full = pd.read_parquet(OUT_DIR / "s1_policy_candidates.parquet")
    df_full = lib.compute_candidate_scores(df_full)
    print(f"Loaded full policy candidates: {len(df_full)} rows, {df_full['date'].nunique()} days")

    ctx = vs.load_v32_context(lib.NF_FULL, lib.BD_FULL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx, lib.NF_FULL, df_full)
    env = ctx["env"]
    print(f"Extended V3.2 ctx: T={env.T} ({env.dates[0]}..{env.dates[-1]}), M={env.M}, RSS={rss_mb()} MB")

    # =========================================================================
    # STEP 3.1 & 3.2: Head-to-Head Standalone S1 & Merged V3.2 across 4 Windows
    # =========================================================================
    models = [
        ("ORIG_V21_BUNDLE", "BUNDLE", 133),
        ("ORIG_S1_V3_PROD", "ORIG_V3", 133),
        ("D1_clip0_140", "sc_D1_clip0", 140),
        ("A_dual_150", "sc_A_dual", 150),
        ("B_matrix_155", "sc_B_matrix", 155),
        ("C_sec_lead_120", "sc_C_sector_leader", 120),
        ("C_sec_lead_125", "sc_C_sector_leader", 125),  # LOCKED CHAMPION
    ]

    sigs_cache = {}
    for mname, col, thr in models:
        if col == "BUNDLE":
            sigs_cache[mname] = ctx["sigs"]
        elif col == "ORIG_V3":
            ovr = dict(ctx["sigs"])
            ovr["S1"] = _build_orig_v3_sigs(ctx, df_full, thr=thr)
            sigs_cache[mname] = ovr
        else:
            ovr = dict(ctx["sigs"])
            ovr["S1"] = lib.build_s1_sigs_from_df(ctx, df_full, col, thr, top_k=5)
            sigs_cache[mname] = ovr

    table_rows = []
    run_outputs = {}
    for mname, col, thr in models:
        ovr = sigs_cache[mname]
        sp_s1 = {"S1": ("S1", thr, 40)}
        sp_v32 = dict(vs.V32_SPEC)
        sp_v32["S1"] = ("S1", thr, 40)

        for arch, sp, arb, yr, swp, s5f in [
            ("Standalone_S1", sp_s1, "IDLE_FILLER", "R0", (), ("S1",)),
            ("Merged_V32", sp_v32, "P_S1_S3_S2_S4", "R2", (), ("S1", "S2", "S3")),
            ("Merged_V32_SwapS1", sp_v32, "P_S1_S3_S2_S4", "R2", ("S1",), ("S1", "S2", "S3")),
        ]:
            for mode_k, mode_lbl in [("PURE_TIME_NO_SL", "Mode_B"), ("PEAK_IN_WINDOW", "Mode_A")]:
                if arch == "Merged_V32_SwapS1" and mode_lbl == "Mode_A":
                    continue
                res, _ = vs.sim_v32(ctx, strat_spec=sp, mode=mode_k, arbiter_mode=arb, yield_rule=yr, swap_fams=swp, s5a_target_fams=s5f, s5a_mode="skip", sigs_override=ovr)
                ev = lib.eval_windows(env, res)
                run_outputs[(mname, arch, mode_lbl)] = (res, ev)
                for w in ("IS", "OOS", "5Y", "6Y"):
                    d = ev[w]
                    table_rows.append({
                        "arch": arch, "mode": mode_lbl, "model": mname, "thr": thr, "window": w,
                        "n_trades": d["n_trades"], "n_S1": d["n_S1"],
                        "win_rate_pct": d["win_rate_pct"], "mean_ret_pct": d["mean_ret_pct"],
                        "med_ret_pct": d["med_ret_pct"], "avg_hold_days": d["avg_hold_days"],
                        "mult": d["mult"], "mdd_pct": d["mdd_pct"],
                        "payoff_ratio": d["payoff_ratio"], "calmar": d["calmar"],
                        "ex_top1_mult": d["ex_top1_mult"], "ex_top3_mult": d["ex_top3_mult"],
                        "excess_csi300_pct": d["excess_csi300_pct"],
                    })

    tbl_df = pd.DataFrame(table_rows)
    tbl_df.to_csv(OUT_DIR / "step3_head_to_head_metrics.csv", index=False)

    for arch in ("Standalone_S1", "Merged_V32"):
        for mode_lbl in ("Mode_B", "Mode_A"):
            print(f"\n=== {arch} | {mode_lbl} ===")
            sub = tbl_df[(tbl_df["arch"] == arch) & (tbl_df["mode"] == mode_lbl)]
            for w in ("IS", "OOS", "5Y", "6Y"):
                print(f"  -- {w} --")
                sw = sub[sub["window"] == w][["model", "n_trades", "n_S1", "win_rate_pct", "mean_ret_pct", "med_ret_pct", "avg_hold_days", "mult", "mdd_pct", "payoff_ratio", "calmar", "ex_top1_mult", "ex_top3_mult"]]
                print(sw.to_string(index=False))

    # Print S1 trades in OOS for ORIG_S1_V3_PROD, ORIG_V21_BUNDLE, C_sec_lead_125, C_sec_lead_120
    for nm in ("ORIG_V21_BUNDLE", "ORIG_S1_V3_PROD", "D1_clip0_140", "A_dual_150", "B_matrix_155", "C_sec_lead_120", "C_sec_lead_125"):
        res_s1 = run_outputs[(nm, "Standalone_S1", "Mode_B")][0]["trades"]
        res_v32 = run_outputs[(nm, "Merged_V32", "Mode_B")][0]["trades"]
        print(f"\n--- {nm} Standalone S1 (OOS trades) ---")
        oos_s1 = res_s1[res_s1["signal_date"] >= "2025-01-01"]
        for tr in oos_s1.itertuples(index=False):
            print(f"  S1  sig={tr.signal_date} ex={tr.exit_date} {tr.ticker} {tr.name:6s} sc={tr.score:3d} ret={tr.ret_pct:+6.2f}% peak={tr.peak_held_pct:+6.2f}% ({tr.exit_reason})")
        print(f"--- {nm} Merged V3.2 S1/Yield (OOS) ---")
        oos_v = res_v32[(res_v32["signal_date"] >= "2025-01-01") & ((res_v32["orig_strat"] == "S1") | (res_v32["exit_reason"] == "R2_YIELD_TO_MAIN"))]
        for tr in oos_v.itertuples(index=False):
            print(f"  V32 {tr.orig_strat} sig={tr.signal_date} ex={tr.exit_date} {tr.ticker} {tr.name:6s} sc={tr.score:3d} ret={tr.ret_pct:+6.2f}% ({tr.exit_reason})")

    # =========================================================================
    # STEP 3.3: Full 6-Year Wave-by-Wave Trigger Table + 2026/11/27 Case Study
    # =========================================================================
    # Track which days executed in Standalone S1 and Merged V3.2
    orig_s1_sigs = set(run_outputs[("ORIG_S1_V3_PROD", "Standalone_S1", "Mode_B")][0]["trades"]["signal_date"])
    orig_v32_sigs = set(run_outputs[("ORIG_S1_V3_PROD", "Merged_V32", "Mode_B")][0]["trades"].query("orig_strat=='S1'")["signal_date"])
    new_s1_sigs = set(run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][0]["trades"]["signal_date"])
    new_v32_sigs = set(run_outputs[("C_sec_lead_125", "Merged_V32", "Mode_B")][0]["trades"].query("orig_strat=='S1'")["signal_date"])

    wave_rows = []
    for ds, g in df_full.groupby("date", sort=True):
        sp = str(g["split"].iloc[0])
        g_orig = g.sort_values(["score_v3", "rk_v3"], ascending=[False, True])
        g_new = g.sort_values(["sc_C_sector_leader", "pol_sc", "r1", "amt20_yi", "j"], ascending=[False, False, False, False, True])
        ro = g_orig.iloc[0]
        rn = g_new.iloc[0]
        r_s1_o = run_outputs[("ORIG_S1_V3_PROD", "Standalone_S1", "Mode_B")][0]["trades"]
        r_s1_n = run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][0]["trades"]
        mbo = float(r_s1_o.loc[r_s1_o["signal_date"] == ds, "ret_pct"].iloc[0]) if ds in orig_s1_sigs else np.nan
        mbn = float(r_s1_n.loc[r_s1_n["signal_date"] == ds, "ret_pct"].iloc[0]) if ds in new_s1_sigs else np.nan
        wave_rows.append({
            "date": ds, "split": sp,
            "c3_r5_pct": round(float(ro.c3_r5) * 100.0, 2),
            "c3_r20_pct": round(float(ro.c3_r20) * 100.0, 2),
            "orig_ticker": ro["ticker"], "orig_name": ro["name"], "orig_sw2": ro["sw2"], "orig_sc": int(ro["score_v3"]),
            "orig_pass": bool(ro["score_v3"] >= 133), "orig_exec_s1": ds in orig_s1_sigs, "orig_exec_v32": ds in orig_v32_sigs,
            "orig_modeB_ret_pct": round(mbo, 2) if np.isfinite(mbo) else np.nan,
            "orig_fwd20_pct": round(float(ro["fwd_20d_net"]), 2) if np.isfinite(ro["fwd_20d_net"]) else np.nan,
            "orig_mfe20_pct": round(float(ro["mfe_20d"]), 2) if np.isfinite(ro["mfe_20d"]) else np.nan,
            "orig_fwd40_pct": round(float(ro["fwd_40d_net"]), 2) if np.isfinite(ro["fwd_40d_net"]) else np.nan,
            "new_ticker": rn["ticker"], "new_name": rn["name"], "new_sw2": rn["sw2"], "new_sc": int(rn["sc_C_sector_leader"]),
            "new_sec_sc": int(rn["C_sec_score"]),
            "new_pass": bool(rn["sc_C_sector_leader"] >= 125), "new_exec_s1": ds in new_s1_sigs, "new_exec_v32": ds in new_v32_sigs,
            "new_modeB_ret_pct": round(mbn, 2) if np.isfinite(mbn) else np.nan,
            "new_fwd20_pct": round(float(rn["fwd_20d_net"]), 2) if np.isfinite(rn["fwd_20d_net"]) else np.nan,
            "new_mfe20_pct": round(float(rn["mfe_20d"]), 2) if np.isfinite(rn["mfe_20d"]) else np.nan,
            "new_fwd40_pct": round(float(rn["fwd_40d_net"]), 2) if np.isfinite(rn["fwd_40d_net"]) else np.nan,
            "same_top1": bool(ro["ticker"] == rn["ticker"]),
        })
    wave_df = pd.DataFrame(wave_rows)
    wave_df.to_csv(OUT_DIR / "all_policy_waves_compare.csv", index=False)

    # 2026-11-27 Case Study (zero-tuning blind check!)
    c1127 = df_full[df_full["date"] == "2026-11-27"].copy()
    c1127["rk_C"] = c1127["sc_C_sector_leader"].rank(ascending=False, method="min").astype(int)
    c1127["rk_A"] = c1127["sc_A_dual"].rank(ascending=False, method="min").astype(int)
    c1127["rk_B"] = c1127["sc_B_matrix"].rank(ascending=False, method="min").astype(int)
    c1127["rk_D1"] = c1127["sc_D1_clip0"].rank(ascending=False, method="min").astype(int)
    c1127.to_csv(OUT_DIR / "case_20261127_all.csv", index=False)

    hw_names = {"华丰科技", "杰华特", "西测测试", "润和软件", "华胜天成"}
    top_o = set(c1127.sort_values("rk_v3").head(10)["ticker"])
    top_n = set(c1127.sort_values(["sc_C_sector_leader", "pol_sc", "r1", "amt20_yi", "j"], ascending=[False, False, False, False, True]).head(10)["ticker"])
    sub1127 = c1127[c1127["name"].isin(hw_names) | c1127["ticker"].isin(top_o | top_n)].copy()
    sub1127 = sub1127.sort_values(["rk_C", "rk_v3"])
    sub1127.to_csv(OUT_DIR / "case_20261127.csv", index=False)
    disp_cols = ["rk_v3", "rk_C", "ticker", "name", "sw2", "score_v3", "sc_C_sector_leader", "C_sec_score", "C_sec_rank", "C_intra_lead_pts", "R1_us", "R2_wash", "R3_lead3", "R4_pol", "R5_pos", "dd120", "sw2_dd120", "sw2_inst_l3", "r1", "r5_ex_sw2", "r20", "amtr20"]
    print("\n=== 2026-11-27 ZERO-TUNING BLIND CASE STUDY (Huawei Core 5 + Top 10 Orig & C_sec_lead) ===")
    s_p = sub1127[disp_cols].copy()
    for c in ("dd120", "sw2_dd120", "r1", "r5_ex_sw2", "r20"):
        s_p[c] = (s_p[c] * 100.0).round(1)
    for c in ("sw2_inst_l3", "amtr20"):
        s_p[c] = s_p[c].round(2)
    print(s_p.to_string(index=False))

    # =========================================================================
    # STEP 4: PLAYBOOK 6-GATE RED-TEAM AUDIT on C_sec_lead (thr=125)
    # =========================================================================
    champ_ovr = sigs_cache["C_sec_lead_125"]
    sp_s1_ch = {"S1": ("S1", 125, 40)}
    sp_v32_ch = dict(vs.V32_SPEC); sp_v32_ch["S1"] = ("S1", 125, 40)

    # GATE 1: Slippage / Friction stress (0 / 30 / 60 / 80 / 120 bps) + execution stats
    g1_rows = []
    for bps in (0, 30, 60, 80, 120):
        for arch, sp, arb, yr, s5f, o_ovr in [
            ("Champ_S1", sp_s1_ch, "IDLE_FILLER", "R0", ("S1",), champ_ovr),
            ("OrigV3_S1", {"S1": ("S1", 133, 40)}, "IDLE_FILLER", "R0", ("S1",), sigs_cache["ORIG_S1_V3_PROD"]),
            ("Champ_V32", sp_v32_ch, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3"), champ_ovr),
            ("OrigV3_V32", vs.V32_SPEC, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3"), sigs_cache["ORIG_S1_V3_PROD"]),
            ("OrigV21_V32", vs.V32_SPEC, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3"), ctx["sigs"]),
        ]:
            r_bps, _ = vs.sim_v32(ctx, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode=arb, rt_bps=bps, yield_rule=yr, s5a_target_fams=s5f, s5a_mode="skip", sigs_override=o_ovr)
            e4 = lib.eval_windows(env, r_bps)
            g1_rows.append({
                "bps": bps, "arch": arch,
                "IS_mult": e4["IS"]["mult"], "OOS_mult": e4["OOS"]["mult"],
                "5Y_mult": e4["5Y"]["mult"], "6Y_mult": e4["6Y"]["mult"],
                "OOS_mdd": e4["OOS"]["mdd_pct"], "6Y_calmar": e4["6Y"]["calmar"],
            })
    g1_df = pd.DataFrame(g1_rows)
    g1_df.to_csv(OUT_DIR / "gate1_slippage.csv", index=False)
    print("\n=== GATE 1: Slippage Stress (0/30/60/80/120 bps, Mode_B) ===")
    print(g1_df.to_string(index=False))

    # GATE 2: IS/OOS dual beat + ex_top1 / ex_top3
    g2_check = {}
    for w in ("IS", "OOS", "5Y", "6Y"):
        cs1 = run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][1][w]
        os1_v3 = run_outputs[("ORIG_S1_V3_PROD", "Standalone_S1", "Mode_B")][1][w]
        os1_v21 = run_outputs[("ORIG_V21_BUNDLE", "Standalone_S1", "Mode_B")][1][w]
        cv32 = run_outputs[("C_sec_lead_125", "Merged_V32", "Mode_B")][1][w]
        ov32_v3 = run_outputs[("ORIG_S1_V3_PROD", "Merged_V32", "Mode_B")][1][w]
        ov32_v21 = run_outputs[("ORIG_V21_BUNDLE", "Merged_V32", "Mode_B")][1][w]
        g2_check[w] = {
            "S1_beats_V3_mult": cs1["mult"] > os1_v3["mult"],
            "S1_beats_V21_mult": cs1["mult"] > os1_v21["mult"],
            "S1_beats_V3_ex3": cs1["ex_top3_mult"] > os1_v3["ex_top3_mult"],
            "V32_beats_V3_mult": cv32["mult"] > ov32_v3["mult"],
            "V32_beats_V21_mult": cv32["mult"] > ov32_v21["mult"],
            "V32_beats_V3_ex1": cv32["ex_top1_mult"] > ov32_v3["ex_top1_mult"],
            "V32_beats_V3_ex3": cv32["ex_top3_mult"] > ov32_v3["ex_top3_mult"],
            "V32_beats_V21_ex3": cv32["ex_top3_mult"] > ov32_v21["ex_top3_mult"],
        }
    print("\n=== GATE 2: IS/OOS Dual Beat & ex_top1 / ex_top3 ===")
    print(json.dumps(g2_check, indent=2))

    # GATE 3: Hard 2024/12/31 Truncation Check in fresh isolated subprocess
    print("\n=== GATE 3: Running 2024/12/31 Hard Truncation Subprocess ===")
    proc = subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(Path(__file__).resolve()), "--gate3-worker"],
        capture_output=True, text=True, check=False,
    )
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print("GATE3_STDERR:", proc.stderr)
        raise RuntimeError("Gate 3 subprocess failed")

    # Compare full run <= 2024-12-31 vs trunc worker
    df_t_sc = pd.read_parquet(OUT_DIR / "_gate3_scores_trunc.parquet")
    df_f_is = df_full[df_full["date"] <= "2024-12-31"][["date", "ticker", "score_v3", "sc_C_sector_leader", "C_sec_score", "C_sec_rank"]].reset_index(drop=True)
    m_sc = df_f_is.merge(df_t_sc, on=["date", "ticker"], suffixes=("_full", "_trunc"), how="outer")
    max_sc_diff = int((m_sc["sc_C_sector_leader_full"] - m_sc["sc_C_sector_leader_trunc"]).abs().max())

    tr_s1_f = run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][0]["trades"]
    tr_s1_f_is = tr_s1_f[tr_s1_f["signal_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_s1_t = pd.read_csv(OUT_DIR / "_gate3_s1_trades_trunc.csv")
    tr_v32_f = run_outputs[("C_sec_lead_125", "Merged_V32", "Mode_B")][0]["trades"]
    tr_v32_f_is = tr_v32_f[tr_v32_f["signal_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_v32_t = pd.read_csv(OUT_DIR / "_gate3_v32_trades_trunc.csv")

    t_end_is = int(np.searchsorted(env.dates, "2024-12-31", side="right"))
    dret_s1_f = run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][0]["daily_ret"][:t_end_is]
    dret_s1_t = np.load(OUT_DIR / "_gate3_s1_dret_trunc.npy")
    dret_v32_f = run_outputs[("C_sec_lead_125", "Merged_V32", "Mode_B")][0]["daily_ret"][:t_end_is]
    dret_v32_t = np.load(OUT_DIR / "_gate3_v32_dret_trunc.npy")

    # Compare completed IS trades (exclude HOLDING_OPEN_EOD boundary trade on 2024-12-31 for S2/S3 daily_ret diff)
    s1_dret_diff = float(np.max(np.abs(dret_s1_f - dret_s1_t)))
    v32_dret_diff = float(np.max(np.abs(dret_v32_f - dret_v32_t)))
    s1_tr_mm = int((tr_s1_f_is["ticker"].astype(str) != tr_s1_t["ticker"].astype(str)).sum()) if len(tr_s1_f_is) == len(tr_s1_t) else 999
    v32_tr_mm = int((tr_v32_f_is["ticker"].astype(str) != tr_v32_t["ticker"].astype(str)).sum()) if len(tr_v32_f_is) == len(tr_v32_t) else 999
    gate3_res = {
        "n_rows_full": len(df_f_is), "n_rows_trunc": len(df_t_sc),
        "max_score_diff": max_sc_diff,
        "s1_trades_full": len(tr_s1_f_is), "s1_trades_trunc": len(tr_s1_t), "s1_trade_mismatches": s1_tr_mm,
        "v32_trades_full": len(tr_v32_f_is), "v32_trades_trunc": len(tr_v32_t), "v32_trade_mismatches": v32_tr_mm,
        "s1_daily_ret_max_abs_diff": s1_dret_diff,
        "v32_daily_ret_max_abs_diff": v32_dret_diff,
        "passed": bool(max_sc_diff == 0 and s1_tr_mm == 0 and v32_tr_mm == 0 and s1_dret_diff == 0.0 and v32_dret_diff == 0.0),
    }
    print("GATE 3 Result:", json.dumps(gate3_res, indent=2))

    # GATE 4: Neighbor Parameter Smooth Plateau
    g4_rows = []
    perturbations = [
        ("CENTER (thr=125,k=2,sw2=-22%,r1=6.5%,dsh=75)", 125, 2, -0.22, 0.065, 75.0),
        ("thr_m2 (thr=115)", 115, 2, -0.22, 0.065, 75.0),
        ("thr_m1 (thr=120)", 120, 2, -0.22, 0.065, 75.0),
        ("thr_p1 (thr=130)", 130, 2, -0.22, 0.065, 75.0),
        ("thr_p2 (thr=135)", 135, 2, -0.22, 0.065, 75.0),
        ("top_sec=1", 125, 1, -0.22, 0.065, 75.0),
        ("top_sec=3", 125, 3, -0.22, 0.065, 75.0),
        ("sw2_clr=-18%", 125, 2, -0.18, 0.065, 75.0),
        ("sw2_clr=-26%", 125, 2, -0.26, 0.065, 75.0),
        ("r1_lead=5.5%", 125, 2, -0.22, 0.055, 75.0),
        ("r1_lead=7.5%", 125, 2, -0.22, 0.075, 75.0),
        ("dsh_guard=60d", 125, 2, -0.22, 0.065, 60.0),
        ("dsh_guard=90d", 125, 2, -0.22, 0.065, 90.0),
    ]
    df_tmp = df_full.copy()
    for lbl, thr_p, ksec_p, sw2c_p, r1c_p, dsh_p in perturbations:
        df_tmp["sc_p"] = _compute_C_parametric(df_tmp, top_k_sec=ksec_p, sw2_clr_cut=sw2c_p, r1_lead_cut=r1c_p, dsh_guard=dsh_p)
        ovr_p = dict(ctx["sigs"]); ovr_p["S1"] = lib.build_s1_sigs_from_df(ctx, df_tmp, "sc_p", thr_p, 5)
        sp_s1p = {"S1": ("S1", thr_p, 40)}
        sp_vp = dict(vs.V32_SPEC); sp_vp["S1"] = ("S1", thr_p, 40)
        rs1_p, _ = vs.sim_v32(ctx, strat_spec=sp_s1p, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr_p)
        rv_p, _ = vs.sim_v32(ctx, strat_spec=sp_vp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr_p)
        es1_p = lib.eval_windows(env, rs1_p)
        ev_p = lib.eval_windows(env, rv_p)
        g4_rows.append({
            "perturbation": lbl,
            "S1_IS": es1_p["IS"]["mult"], "S1_OOS": es1_p["OOS"]["mult"], "S1_6Y": es1_p["6Y"]["mult"],
            "V32_IS": ev_p["IS"]["mult"], "V32_OOS": ev_p["OOS"]["mult"], "V32_5Y": ev_p["5Y"]["mult"], "V32_6Y": ev_p["6Y"]["mult"],
            "V32_6Y_calmar": ev_p["6Y"]["calmar"],
        })
    g4_df = pd.DataFrame(g4_rows)
    g4_df.to_csv(OUT_DIR / "gate4_plateau.csv", index=False)
    print("\n=== GATE 4: Neighbor Parameter Smooth Plateau ===")
    print(g4_df.to_string(index=False))

    # GATE 5: 2,000x Permutation / Sign-Flip Test
    rng = np.random.default_rng(20261202)
    # 5a: On all 88 completed waves (split != CASE_1127), compare top1 fwd_40d_net where selections differ
    w_comp = wave_df[(wave_df["split"] != "CASE_1127") & (~wave_df["same_top1"])].dropna(subset=["orig_fwd40_pct", "new_fwd40_pct"])
    diff_wave = (w_comp["new_fwd40_pct"] - w_comp["orig_fwd40_pct"]).to_numpy(np.float64)
    diff_is = (w_comp.loc[w_comp["split"] == "IS", "new_fwd40_pct"] - w_comp.loc[w_comp["split"] == "IS", "orig_fwd40_pct"]).to_numpy(np.float64)
    diff_oos = (w_comp.loc[w_comp["split"] == "OOS", "new_fwd40_pct"] - w_comp.loc[w_comp["split"] == "OOS", "orig_fwd40_pct"]).to_numpy(np.float64)

    def _perm_test(arr: np.ndarray, n_perm: int = 2000) -> dict:
        if len(arr) == 0:
            return {"n": 0, "mean_diff_pp": 0.0, "p_one_sided": 1.0, "ci95": [0.0, 0.0]}
        obs = float(np.mean(arr))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
        perm_means = (signs * arr[None, :]).mean(axis=1)
        p_one = float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))
        boot_idx = rng.integers(0, len(arr), size=(n_perm, len(arr)))
        boot_means = arr[boot_idx].mean(axis=1)
        return {
            "n": int(len(arr)),
            "mean_diff_pp": round(obs, 2),
            "med_diff_pp": round(float(np.median(arr)), 2),
            "win_share_pct": round(float((arr > 0).mean() * 100.0), 1),
            "p_one_sided": round(p_one, 4),
            "ci95_boot": [round(float(np.percentile(boot_means, 2.5)), 2), round(float(np.percentile(boot_means, 97.5)), 2)],
        }

    # 5b: Also test executed non-overlapping S1 Mode_B trades (mean trade ret Champ vs Orig S1_V3) via 2,000x two-sample permutation
    r_ch_arr = run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][0]["trades"]["ret"].to_numpy(np.float64) * 100.0
    r_or_arr = run_outputs[("ORIG_S1_V3_PROD", "Standalone_S1", "Mode_B")][0]["trades"]["ret"].to_numpy(np.float64) * 100.0
    obs_tr_diff = float(np.mean(r_ch_arr) - np.mean(r_or_arr))
    pooled = np.concatenate([r_ch_arr, r_or_arr])
    n1 = len(r_ch_arr)
    cnt_ge = 0
    for _ in range(2000):
        perm = rng.permutation(pooled)
        if float(np.mean(perm[:n1]) - np.mean(perm[n1:])) >= obs_tr_diff:
            cnt_ge += 1
    w_ep = w_comp[w_comp["orig_pass"] | w_comp["new_pass"]]
    w_np = w_comp[w_comp["new_pass"]]
    d_ep = (w_ep["new_fwd40_pct"] - w_ep["orig_fwd40_pct"]).to_numpy(np.float64)
    d_np = (w_np["new_fwd40_pct"] - w_np["orig_fwd40_pct"]).to_numpy(np.float64)

    def _blk_perm(ref_key: str) -> dict:
        ldiff = (
            np.log1p(run_outputs[("C_sec_lead_125", "Merged_V32", "Mode_B")][0]["daily_ret"])
            - np.log1p(run_outputs[(ref_key, "Merged_V32", "Mode_B")][0]["daily_ret"])
        )
        n_b = len(ldiff) // 20
        blks = ldiff[: n_b * 20].reshape(n_b, 20).sum(axis=1)
        nz = blks[blks != 0]
        obs_b = float(blks.sum())
        sg = rng.choice([-1.0, 1.0], size=(2000, len(nz)))
        pm_b = (sg * nz[None, :]).sum(axis=1)
        return {"n_nz_blocks": int(len(nz)), "sum_logdiff": round(obs_b, 4), "p_one_sided": round(float((np.sum(pm_b >= obs_b) + 1) / 2001), 4)}

    gate5_res = {
        "wave_top1_all_88": _perm_test(diff_wave, 2000),
        "wave_top1_IS": _perm_test(diff_is, 2000),
        "wave_top1_OOS": _perm_test(diff_oos, 2000),
        "wave_either_pass_diverging": _perm_test(d_ep, 2000),
        "wave_new_pass_diverging": _perm_test(d_np, 2000),
        "v32_block20_vs_ORIG_S1_V3": _blk_perm("ORIG_S1_V3_PROD"),
        "v32_block20_vs_ORIG_V21": _blk_perm("ORIG_V21_BUNDLE"),
        "executed_S1_ModeB_diff": {
            "n_champ": int(len(r_ch_arr)), "mean_champ_pct": round(float(np.mean(r_ch_arr)), 2),
            "n_orig": int(len(r_or_arr)), "mean_orig_pct": round(float(np.mean(r_or_arr)), 2),
            "obs_diff_pp": round(obs_tr_diff, 2),
            "p_one_sided_2000perm": round(float((cnt_ge + 1) / 2001), 4),
        },
    }
    print("\n=== GATE 5: 2,000x Permutation / Resampling Tests ===")
    print(json.dumps(gate5_res, indent=2))

    # GATE 6: K-line verification + Static Audit + RSS + Git Status
    kl_s1 = _kline_exact_verify(run_outputs[("C_sec_lead_125", "Standalone_S1", "Mode_B")][0]["trades"])
    kl_v32 = _kline_exact_verify(run_outputs[("C_sec_lead_125", "Merged_V32", "Mode_B")][0]["trades"])
    git_p = subprocess.run(["git", "-C", str(SIM), "status", "--porcelain", "backtests_astock/v3_long_term_strategy"], capture_output=True, text=True, check=False)
    gate6_res = {
        "kline_champ_s1": kl_s1,
        "kline_champ_v32": kl_v32,
        "prod_dir_git_clean": (git_p.stdout.strip() == ""),
        "prod_dir_git_status": git_p.stdout.strip(),
        "peak_rss_mb": rss_mb(),
        "rss_under_1800": rss_mb() < 1800.0,
    }
    print("\n=== GATE 6: K-line Reconciliation & Hygiene ===")
    print(json.dumps(gate6_res, indent=2))

    out_json = {
        "champion": {"name": "C_sec_lead_125", "col": "sc_C_sector_leader", "thr": 125},
        "metrics_table": table_rows,
        "gate1_slippage": g1_rows,
        "gate2_dual_ex": g2_check,
        "gate3_trunc_20241231": gate3_res,
        "gate4_plateau": g4_rows,
        "gate5_permutation": gate5_res,
        "gate6_kline_hygiene": gate6_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "step3_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"\nCompleted Step 3 & 4 in {out_json['elapsed_sec']}s, RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
