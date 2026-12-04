#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part1_extract_pools_and_env.py — Extract 100% unfiltered raw base candidate pools & standalone trade parity
for V3.4 (P1) and S1 / S2 / S3 / S4 across 2021-01-04 .. 2026-12-02.

Zero yfinance (D12). OMP_NUM_THREADS=1. Peak RSS strictly <= 1600 MB per process.
Writes compact caches ONLY inside v34_overfitting_forensic_audit_20261203/_tmp_cache/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

AUDIT_DIR = Path(__file__).resolve().parent
TMP_CACHE = AUDIT_DIR / "_tmp_cache"
SIM_DIR = AUDIT_DIR.parent.parent
V3_DIR = SIM_DIR / "backtests_astock" / "v3_long_term_strategy"
W2B_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave2b_true_base_thermometer"
W3B_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave3b_cliff_hold_exit_opt"
W3_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave3_six_strategy_grand_showdown"
W5_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave5_single_relaxed_merged_strict"
V32_DIR = SIM_DIR / "backtests_astock2" / "v32_s2_sector_first_leader_20261202"
V33_DIR = SIM_DIR / "backtests_astock2" / "v33_s1_s3_local_pit_theme_20261202"

for _p in (str(V3_DIR), str(W2B_DIR), str(W3B_DIR), str(W3_DIR), str(W5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def run_worker_s34(cutoff: str, win_days: int, valid_from: str, valid_to: str, tag: str) -> None:
    import v3_data_feed as vdf
    import v3_daily_pipeline as vdp

    t0 = time.time()
    env = vdf.build_v3_env(cutoff, win_days=win_days)
    dates = env["dates"]
    m = env["macro"]

    s3_rows: list[tuple[str, str, float, bool]] = []
    s4_rows: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []

    for t in range(len(dates)):
        dt = str(dates[t])
        if dt < valid_from or dt > valid_to:
            continue
        g1b = bool(m["g1b"][t])
        g1c = bool(m["g1c"][t])
        reb = bool(m["rebound_ok"][t])
        sv = int(m["sched_valve"][t])
        w1e = float(m["w1_exempt"][t])
        macro_rows.append({
            "date": dt, "g1b": g1b, "g1c": g1c, "rebound_ok": reb,
            "s1_open": (sv != 0) and (w1e > 0.0),
            "s2_open": g1c and reb, "s3_open": g1b, "s4_open": not g1c,
            "c3_cc_ret": float(m["csi300_cc_ret"][t]),
            "c3_r20": float(m["c3_r20"][t]),
        })

        if g1b:
            s5a_ok, _ = vdp.compute_s5a_strict_mask(env, t)
            t2j = {str(tk): j for j, tk in enumerate(env["tickers"])}
            _, out3 = vdp.score_s3_c(env, t)
            for r in out3:
                j = t2j.get(r["ticker"], -1)
                s5a_flag = bool(s5a_ok[j]) if j >= 0 else False
                s3_rows.append((dt, str(r["ticker"]), float(r["score"]), s5a_flag))

        if not g1c:
            _, out4 = vdp.score_s4_v2(env, t)
            for r in out4:
                bd = r.get("breakdown", {}) or {}
                s4_rows.append({
                    "date": dt,
                    "ticker": str(r["ticker"]),
                    "name": str(r.get("name", "")),
                    "sw2": str(r.get("sw2", "")),
                    "orig_sc": float(bd.get("orig_sc", np.nan)),
                    "eod_score": float(bd.get("eod_score", np.nan)),
                    "score_s4": float(r["score"]),
                    "passed_2b": bool(r.get("passed", False)),
                    "s5a_strict": not bool(r.get("s5a_deadcat_filtered", False)),
                    "amt20_yi": float(bd.get("amt20_yi", r.get("amt_yi", np.nan))),
                    "r20_pct": float(r.get("r20_pct", np.nan)),
                    "us_1d_ret": float(bd.get("t1o_us_1d_ret", np.nan)),
                    "us_cid": int(bd.get("us_cid", -1)),
                    "d2_hr30_t": float(bd.get("d2_hr30_t", np.nan)),
                    "d4_sw2_r20": float(bd.get("d4_sw2_r20", np.nan)),
                    "thm_promo2": float(bd.get("thm_cs_same_theme_promo2", np.nan)),
                    "thm_nmp": float(bd.get("thm_m2_sw2_news_minus_px", np.nan)),
                    "t1o_yizi": float(bd.get("t1o_m4_mkt_yizi", np.nan)),
                    "t1o_udrp": float(bd.get("t1o_us_drop_x_low_open", np.nan)),
                })

    TMP_CACHE.mkdir(parents=True, exist_ok=True)
    df_m = pd.DataFrame(macro_rows)
    df_m.to_parquet(TMP_CACHE / f"_chunk_{tag}_macro.parquet", index=False)

    df_3 = pd.DataFrame(s3_rows, columns=["date", "ticker", "score_s3", "s5a_strict"])
    df_3["score_s3"] = df_3["score_s3"].astype(np.float32)
    df_3.to_parquet(TMP_CACHE / f"_chunk_{tag}_s3.parquet", index=False)

    df_4 = pd.DataFrame(s4_rows)
    if df_4.empty:
        df_4 = pd.DataFrame(columns=[
            "date", "ticker", "name", "sw2", "orig_sc", "eod_score", "score_s4",
            "passed_2b", "s5a_strict", "amt20_yi", "r20_pct", "us_1d_ret", "us_cid",
            "d2_hr30_t", "d4_sw2_r20", "thm_promo2", "thm_nmp", "t1o_yizi", "t1o_udrp",
        ])
    df_4.to_parquet(TMP_CACHE / f"_chunk_{tag}_s4.parquet", index=False)

    rss = rss_mb()
    print(
        f"[chunk {tag}] {valid_from}..{valid_to} (win={win_days}) | S3={len(df_3):,} S4={len(df_4):,} "
        f"| {time.time()-t0:.1f}s | RSS={rss:.1f} MB",
        flush=True,
    )
    assert rss <= 1600.0, f"RSS limit exceeded in chunk {tag}: {rss:.1f} MB"


def compute_causal_fwd_from_hub(
    hub: dict[str, Any],
    dates_s: np.ndarray,
    tickers_s: np.ndarray,
    hold_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact fusion 30bps RT causal T+1 09:25 -> T+1+H 09:25 (with LDT deferral & MTM cap at last day) returns."""
    d2i = hub["d2i"]
    t2m = hub["t2m"]
    T = hub["T"]
    ao = hub["ao"]
    ac = hub["ac_ff"]
    ht = hub["ht"]
    bv3 = hub["buyable_v3"]
    sv3 = hub["sellable_open_v3"]

    c_buy, c_sell = 0.00125, 0.00175
    n = len(dates_s)
    buy_ok = np.zeros(n, dtype=bool)
    ret_net = np.full(n, np.nan, dtype=np.float32)
    is_mtm = np.zeros(n, dtype=bool)
    ex_dates = np.full(n, "", dtype=object)

    for idx in range(n):
        sig_t = d2i.get(str(dates_s[idx]), -1)
        m = t2m.get(str(tickers_s[idx]), -1)
        if sig_t < 0 or m < 0 or sig_t + 1 >= T:
            continue
        ent_t = sig_t + 1
        if not (ht[ent_t, m] and bv3[ent_t, m] and np.isfinite(ao[ent_t, m]) and ao[ent_t, m] > 0):
            continue
        buy_ok[idx] = True
        p_in = float(ao[ent_t, m])
        tgt_ex = ent_t + hold_days
        if tgt_ex <= T - 1:
            ex_t = tgt_ex
            while ex_t < T - 1 and not (ht[ex_t, m] and sv3[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0):
                ex_t += 1
            if ht[ex_t, m] and sv3[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0:
                p_ex = float(ao[ex_t, m])
                ex_dates[idx] = str(hub["dates"][ex_t])
            else:
                # fallback MTM at last day close
                ex_t = T - 1
                p_ex = float(ac[ex_t, m])
                is_mtm[idx] = True
                ex_dates[idx] = str(hub["dates"][ex_t])
        else:
            ex_t = T - 1
            p_ex = float(ac[ex_t, m])
            if not (np.isfinite(p_ex) and p_ex > 0):
                p_ex = p_in
            is_mtm[idx] = True
            ex_dates[idx] = str(hub["dates"][ex_t])

        factor = (p_ex / p_in) / (1.0 + c_buy) * (1.0 - c_sell)
        ret_net[idx] = float(factor - 1.0)

    return buy_ok, ret_net, is_mtm, ex_dates


def eval_p1_and_standalone(hub: dict[str, Any], siphon: dict[str, Any]) -> dict[str, Any]:
    import w5_sim_engine as sim_e
    import wave2b_engine as w2be
    import wave3_unified_engine as w3e
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4

    # Exact Wave2B/Wave5 source parity pools
    s1_w2b = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s1_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s1_vault.parquet"),
    ], ignore_index=True)
    s1_w2b["date"] = s1_w2b["date"].astype(str).str[:10]
    s1_w2b = w2be.recompute_s1_buyable_post_1127(s1_w2b, hub)
    s1_w2b["sc_eval"] = s1_w2b["sc_C_sector_leader"].astype(float)

    s2_w2b = pd.read_parquet(TMP_CACHE / "pool_s2_stage2b_sub.parquet")
    s2_w2b["sc_eval"] = s2_w2b["sc_2b"].astype(float)

    s3_w2b = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s3_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s3_vault.parquet"),
    ], ignore_index=True)
    s3_w2b["date"] = s3_w2b["date"].astype(str).str[:10]
    s3_w2b["sc_eval"] = s3_w2b["score"].astype(float)

    s4_w2b = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s4_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s4_vault.parquet"),
    ], ignore_index=True)
    s4_w2b["date"] = s4_w2b["date"].astype(str).str[:10]
    s4_terms = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_w2b["sc_2b"] = harn.score_from_terms(s4_w2b, "orig_sc", s4_terms, w_mult=1.0)
    b4w, r4w, mtm4w, _ = compute_causal_fwd_from_hub(hub, s4_w2b["date"].to_numpy(), s4_w2b["ticker"].to_numpy(), 20)
    s4_w2b["buyable_v3"] = b4w
    s4_w2b["ret_20d_net"] = r4w
    s4_w2b["is_mtm"] = mtm4w
    keep_s4_cols = [
        "date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "orig_pass_gate",
        "orig_sc", "sc_2b", "buyable_v3", "ret_20d_net", "is_mtm",
    ] + [c for c in ("d2_hr30_t", "d4_sw2_r20", "thm_cs_same_theme_promo2", "thm_m2_sw2_news_minus_px",
                     "t1o_m4_mkt_yizi", "t1o_us_drop_x_low_open", "t1o_us_1d_ret", "d6_s5a_strict", "s5a_strict", "j") if c in s4_w2b.columns]
    s4_w2b[keep_s4_cols].to_parquet(TMP_CACHE / "pool_s4_w2b_exact.parquet", index=False)
    s4_w2b["sc_eval"] = s4_w2b["sc_2b"].astype(float)

    # Also save S3 W2B exact with fwd returns
    b3w, r3w, mtm3w, _ = compute_causal_fwd_from_hub(hub, s3_w2b["date"].to_numpy(), s3_w2b["ticker"].to_numpy(), 10)
    s3_w2b["buyable_v3"] = b3w
    s3_w2b["ret_10d_net"] = r3w
    s3_w2b["is_mtm"] = mtm3w
    keep_s3_cols = [c for c in ("date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "score", "s5a_strict", "d6_s5a_strict", "buyable_v3", "ret_10d_net", "is_mtm", "j") if c in s3_w2b.columns]
    s3_w2b[keep_s3_cols].to_parquet(TMP_CACHE / "pool_s3_w2b_exact.parquet", index=False)

    # Exact s5a_strict tags dictionary required by run_w5_sim
    _, _, base_tags = w2be.load_ro_hub_and_ref()
    dfs_map = {"S1": s1_w2b, "S2": s2_w2b, "S3": s3_w2b, "S4": s4_w2b}
    tags = w2be.extend_tags_from_dfs(base_tags, hub, dfs_map)

    q_p1 = {
        "S1": sim_e.build_fam_queue_w5(s1_w2b, "S1", hub, "sc_eval", 125.0),
        "S2": sim_e.build_fam_queue_w5(s2_w2b, "S2", hub, "sc_eval", 91.0),
        "S3": sim_e.build_fam_queue_w5(s3_w2b, "S3", hub, "sc_eval", 118.0),
        "S4": sim_e.build_fam_queue_w5(s4_w2b, "S4", hub, "sc_eval", 118.0),
    }

    thrs = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    h_p1 = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}
    h_s1_40 = {"mode": "FIXED", "holds": {"S1": 40, "S2": 10, "S3": 10, "S4": 20}}
    ecfg = {"mode": "FIXED"}

    runs = {
        "P1_V34_Merged": sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs, h_p1, ecfg, None),
        "S1_Orig_H15": sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S1",), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs, h_p1, ecfg, None),
        "S1_Orig_H40": sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S1",), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs, h_s1_40, ecfg, None),
        "S2_Stage2B": sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S2",), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs, h_p1, ecfg, None),
        "S3_Orig": sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S3",), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs, h_p1, ecfg, None),
        "S4_Stage2B": sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S4",), "2021-01-04", "2026-12-02", 30.0, "fusion", thrs, h_p1, ecfg, None),
    }

    parity_out = {}
    for nm, res in runs.items():
        tr = res["trades"]
        tr.to_csv(TMP_CACHE / f"trades_{nm}.csv", index=False)
        m_full = w3e.slice_7metrics(res, "2021-01-04", "2026-12-02")
        m_is = w3e.slice_7metrics(res, "2021-01-04", "2023-12-31")
        m_vx = w3e.slice_7metrics(res, "2024-01-01", "2025-06-30", exclude_924=True)
        m_vlt = w3e.slice_7metrics(res, "2025-07-01", "2026-12-02")
        parity_out[nm] = {
            "full_n": m_full["n"], "full_mult": m_full["mult"], "full_ex3": m_full["ex3_mult"], "full_mdd": m_full["mdd_pct"],
            "is_mult": m_is["mult"], "val_ex924_mult": m_vx["mult"], "vault_mult": m_vlt["mult"], "vault_n": m_vlt["n"],
            "vault_ex3": m_vlt["ex3_mult"],
        }
        print(f"  [Parity] {nm:15s}: N={m_full['n']:3d} FULL={m_full['mult']:7.4f}x ex3={m_full['ex3_mult']:6.4f}x IS={m_is['mult']:.4f}x VAL924={m_vx['mult']:.4f}x VLT={m_vlt['mult']:.4f}x (N_vlt={m_vlt['n']})")
    return parity_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-s34", action="store_true")
    parser.add_argument("--cutoff", default="")
    parser.add_argument("--win-days", type=int, default=400)
    parser.add_argument("--valid-from", default="")
    parser.add_argument("--valid-to", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    if args.worker_s34:
        run_worker_s34(args.cutoff, args.win_days, args.valid_from, args.valid_to, args.tag)
        return

    t0 = time.time()
    TMP_CACHE.mkdir(parents=True, exist_ok=True)
    import w3b_engine as eng
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2

    # 1. Load hub once to plan exact 8 date chunks covering 2021-01-04..2026-12-02
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    all_dates = [str(d) for d in hub["dates"]]
    d21 = [d for d in all_dates if d >= "2021-01-04"]

    chunk_size = 180
    chunks = []
    for k, i0 in enumerate(range(0, len(d21), chunk_size)):
        sub = d21[i0 : i0 + chunk_size]
        v_from, v_to = sub[0], sub[-1]
        idx_end = all_dates.index(v_to)
        win_d = min(idx_end + 1, len(sub) + 230)
        chunks.append((f"c{k}", v_to, win_d, v_from, v_to))

    print(f"Running {len(chunks)} chunks for full 2021-01-04..2026-12-02 S3 & S4 extraction (RSS={rss_mb()} MB)...", flush=True)
    # Free hub before running subprocesses? No, hub is only 539MB and parent waits; subproc gets own memory,
    # keeping system comfortable. Still verify sequentially!
    for tag, cutoff, win_d, v_from, v_to in chunks:
        c_macro = TMP_CACHE / f"_chunk_{tag}_macro.parquet"
        c_s3 = TMP_CACHE / f"_chunk_{tag}_s3.parquet"
        c_s4 = TMP_CACHE / f"_chunk_{tag}_s4.parquet"
        if c_macro.exists() and c_s3.exists() and c_s4.exists():
            print(f"[chunk {tag}] cached, skipping", flush=True)
            continue
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker-s34", "--cutoff", cutoff, "--win-days", str(win_d),
            "--valid-from", v_from, "--valid-to", v_to, "--tag", tag,
        ]
        subprocess.run(cmd, check=True)

    # 2. Merge macro, S3, S4 chunks & attach causal hub returns
    df_macro = pd.concat([pd.read_parquet(TMP_CACHE / f"_chunk_{t}_macro.parquet") for t, *_ in chunks], ignore_index=True)
    df_macro = df_macro.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df_macro.to_parquet(TMP_CACHE / "macro_regime_2021_2026.parquet", index=False)

    df_s3 = pd.concat([pd.read_parquet(TMP_CACHE / f"_chunk_{t}_s3.parquet") for t, *_ in chunks], ignore_index=True)
    df_s3 = df_s3.drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    b3, r3, mtm3, ex3_dt = compute_causal_fwd_from_hub(hub, df_s3["date"].to_numpy(), df_s3["ticker"].to_numpy(), 10)
    df_s3["buyable_v3"] = b3
    df_s3["ret_10d_net"] = r3
    df_s3["is_mtm"] = mtm3
    df_s3.to_parquet(TMP_CACHE / "pool_s3_full.parquet", index=False)

    # Pre-aggregate daily S3 raw pool EW return
    s3_buy = df_s3[df_s3["buyable_v3"] & np.isfinite(df_s3["ret_10d_net"])]
    s3_daily = s3_buy.groupby("date", as_index=False).agg(
        n_raw=("ret_10d_net", "size"),
        raw_ew_ret=("ret_10d_net", "mean"),
        n_s5a=("s5a_strict", "sum"),
    )
    s3_s5a_ew = s3_buy[s3_buy["s5a_strict"]].groupby("date", as_index=False)["ret_10d_net"].mean().rename(columns={"ret_10d_net": "s5a_ew_ret"})
    s3_daily = s3_daily.merge(s3_s5a_ew, on="date", how="left")
    s3_daily.to_parquet(TMP_CACHE / "s3_raw_daily_ew.parquet", index=False)
    del df_s3, s3_buy, s3_daily, s3_s5a_ew
    gc.collect()

    df_s4 = pd.concat([pd.read_parquet(TMP_CACHE / f"_chunk_{t}_s4.parquet") for t, *_ in chunks], ignore_index=True)
    df_s4 = df_s4.drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    b4, r4, mtm4, ex4_dt = compute_causal_fwd_from_hub(hub, df_s4["date"].to_numpy(), df_s4["ticker"].to_numpy(), 20)
    df_s4["buyable_v3"] = b4
    df_s4["ret_20d_net"] = r4
    df_s4["is_mtm"] = mtm4
    df_s4["ex_date"] = ex4_dt
    df_s4.to_parquet(TMP_CACHE / "pool_s4_full.parquet", index=False)
    del df_s4
    gc.collect()

    # 3. Build S1 full pool with both 15d & 40d causal net returns
    df_s1 = pd.read_parquet(V33_DIR / "s1_theme_candidates_full.parquet")
    df_s1["date"] = df_s1["date"].astype(str).str[:10]
    b1, r1_15, mtm15, ex15_dt = compute_causal_fwd_from_hub(hub, df_s1["date"].to_numpy(), df_s1["ticker"].to_numpy(), 15)
    _, r1_40, mtm40, ex40_dt = compute_causal_fwd_from_hub(hub, df_s1["date"].to_numpy(), df_s1["ticker"].to_numpy(), 40)
    df_s1["buyable_v3"] = b1
    df_s1["ret_15d_net"] = r1_15
    df_s1["ret_40d_net"] = r1_40
    df_s1["is_mtm_15d"] = mtm15
    df_s1["is_mtm_40d"] = mtm40
    df_s1.to_parquet(TMP_CACHE / "pool_s1_full.parquet", index=False)
    del df_s1
    gc.collect()

    # 4. Build S2 full raw pool + Stage2B sub-pool
    s2_raw = pd.read_parquet(V32_DIR / "_cand_full_compact.parquet", columns=[
        "date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "s5a_strict", "sc_orig", "tie_orig",
    ])
    s2_raw["date"] = s2_raw["date"].astype(str).str[:10]
    b2, r2, mtm2, _ = compute_causal_fwd_from_hub(hub, s2_raw["date"].to_numpy(), s2_raw["ticker"].to_numpy(), 10)
    s2_raw["buyable_v3"] = b2
    s2_raw["ret_10d_net"] = r2
    s2_raw["is_mtm"] = mtm2
    s2_raw.to_parquet(TMP_CACHE / "pool_s2_raw_full.parquet", index=False)
    del s2_raw
    gc.collect()

    s2_sub = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s2_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s2_vault.parquet"),
    ], ignore_index=True)
    s2_sub["date"] = s2_sub["date"].astype(str).str[:10]
    s2_terms = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    is_m_s2 = s2_sub["date"] <= "2023-12-31"
    s2_sub["sc_2b"] = harn.score_from_terms(s2_sub, "sc_orig", s2_terms, w_mult=1.0)
    b2s, r2s, mtm2s, _ = compute_causal_fwd_from_hub(hub, s2_sub["date"].to_numpy(), s2_sub["ticker"].to_numpy(), 10)
    s2_sub["buyable_v3"] = b2s
    s2_sub["ret_10d_net"] = r2s
    s2_sub["is_mtm"] = mtm2s
    keep_s2_cols = [
        "date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "s5a_strict", "d6_s5a_strict", "j",
        "sc_orig", "tie_orig", "d11_pm_hold", "t1o_m2_dead_any_sw2", "t1o_lhb_t0_lhasa",
        "sc_2b", "buyable_v3", "ret_10d_net", "is_mtm",
    ]
    keep_s2_cols = [c for c in keep_s2_cols if c in s2_sub.columns]
    s2_sub[keep_s2_cols].to_parquet(TMP_CACHE / "pool_s2_stage2b_sub.parquet", index=False)
    del s2_sub
    gc.collect()

    # 5. Standalone & P1 exact simulations + parity audit
    parity = eval_p1_and_standalone(hub, siphon)
    (TMP_CACHE / "part1_parity.json").write_text(json.dumps(parity, ensure_ascii=False, indent=2))

    # Clean up temporary chunk parquets to save disk space
    for tag, *_ in chunks:
        for suf in ("macro", "s3", "s4"):
            p = TMP_CACHE / f"_chunk_{tag}_{suf}.parquet"
            if p.exists():
                p.unlink()

    print(f"[part1 DONE] elapsed={time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"Peak RSS exceeded 1600 MB: {rss_mb()}"


if __name__ == "__main__":
    main()
