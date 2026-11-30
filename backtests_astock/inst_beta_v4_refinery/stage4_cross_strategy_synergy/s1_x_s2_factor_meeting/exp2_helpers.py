#!/usr/bin/env python3
"""Helper utilities & low-RSS (<1.6 GB) causal S1 feature cache for Exp 2 (S1 -> S2)."""
from __future__ import annotations

import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_common import (
    OUT_DIR,
    S1_W2A_CACHE,
    S1_W2B_CACHE,
    S2_FR_DIR,
    S2_SEAL_DIR,
    SHARED_AUDIT_DIR,
    W1B_POL_PQ,
    cs_rank01_row,
    rss_mb,
)

for _p in (S2_SEAL_DIR, S2_FR_DIR, SHARED_AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step2_ablation_ladder_and_seal as s2_l  # noqa: E402
import pit_kill_switch_v4 as ks4  # noqa: E402
from s2_frontier_engine import S2FrontierEnv  # noqa: E402
from s2_v4_seal_engine import FastKillSwitchCache  # noqa: E402


def setup_s2_sealed_env(cutoff_date: str | None = None):
    """Load S2FrontierEnv with V4 pillars, KS cache, and exact sealed dual-rail config."""
    env = s2_l.load_v4_env(cutoff_date=cutoff_date)
    bundle = json.loads((S2_SEAL_DIR / "_s2_v4_sealed_configs.json").read_text())
    sealed = bundle["S2_V4_FINAL_SEALED"]
    ks_full = FastKillSwitchCache(ks4.KillSwitchEngine(), mode="full_pit")
    return env, ks_full, sealed


def _rank_s1_file_to_f16(fname: str, cache_dir: Path, sig_liq: np.ndarray, T: int, N: int, unit01: bool = False) -> np.ndarray:
    """Load non-mmap S1 array, rank row-by-row into float16, and immediately free source buffer."""
    src = np.load(cache_dir / f"{fname}.npy")
    t_copy = min(T, src.shape[0])
    out = np.full((T, N), np.nan if unit01 else 0.0, dtype=np.float16)
    for t in range(t_copy):
        row = src[t, :N].astype(np.float32)
        c = cs_rank01_row(row, sig_liq[t])
        if unit01:
            fin = np.isfinite(row) & sig_liq[t]
            out[t, fin] = np.clip(c[fin] + 0.5, 1e-3, 1.0).astype(np.float16)
        else:
            out[t] = c.astype(np.float16)
    del src
    gc.collect()
    return out


def build_s1_on_s2_cache_standalone(cache_dir: Path, cutoff_date: str | None = None) -> None:
    """Build 4 float16 S1 feature arrays in clean process (no W1A/PM/V4-pillars) so peak RSS < 1.6 GB."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = S2FrontierEnv(cutoff_date=cutoff_date, load_w1a=False, load_pm=False, load_pillars=False)
    meta_w2a = json.loads((S1_W2A_CACHE / "_meta.json").read_text())
    assert list(meta_w2a["codes"]) == list(env.codes), "S1 vs S2 codes mismatch!"

    T, N = env.T, env.N
    sig_liq = env.sig_liq

    r_ovs40 = _rank_s1_file_to_f16("d1_oversold_ret_40d", S1_W2A_CACHE, sig_liq, T, N, unit01=True)
    r_pm120 = _rank_s1_file_to_f16("d2_ix_pm_w_x_dd120", S1_W2A_CACHE, sig_liq, T, N, unit01=True)
    r_bc300 = _rank_s1_file_to_f16("d8_beta_dn_c300_120d", S1_W2A_CACHE, sig_liq, T, N, unit01=True)

    s1_res_10y = np.zeros((T, N), dtype=np.float16)
    for t in range(T):
        prod = np.ones(N, dtype=np.float32)
        cnt = np.zeros(N, dtype=np.int8)
        for arr in (r_ovs40[t], r_pm120[t], r_bc300[t]):
            v = arr.astype(np.float32)
            f = np.isfinite(v)
            prod = np.where(f, prod * np.clip(v, 1e-4, 1.0), prod)
            cnt += f.astype(np.int8)
        raw = np.where(cnt > 0, np.power(prod, 1.0 / np.maximum(cnt, 1)), np.nan)
        s1_res_10y[t] = cs_rank01_row(raw, sig_liq[t]).astype(np.float16)
    np.save(cache_dir / "S1_RES_10Y.npy", s1_res_10y)
    del r_pm120, r_bc300
    gc.collect()

    r_lmr = _rank_s1_file_to_f16("d2_sw2_lmr_x_dd120", S1_W2B_CACHE, sig_liq, T, N, unit01=True)
    r_bstar = _rank_s1_file_to_f16("d8_beta_dn_star50_120d", S1_W2A_CACHE, sig_liq, T, N, unit01=True)
    s1_res_burst = np.zeros((T, N), dtype=np.float16)
    for t in range(T):
        prod = np.ones(N, dtype=np.float32)
        cnt = np.zeros(N, dtype=np.int8)
        for arr in (r_ovs40[t], r_lmr[t], r_bstar[t]):
            v = arr.astype(np.float32)
            f = np.isfinite(v)
            prod = np.where(f, prod * np.clip(v, 1e-4, 1.0), prod)
            cnt += f.astype(np.int8)
        raw = np.where(cnt > 0, prod, np.nan)
        s1_res_burst[t] = cs_rank01_row(raw, sig_liq[t]).astype(np.float16)
    np.save(cache_dir / "S1_RES_BURST.npy", s1_res_burst)
    del r_ovs40, r_lmr, r_bstar, s1_res_burst
    gc.collect()

    c_d307 = _rank_s1_file_to_f16("h_S1_D3_07_Beta_Amplified_Oversold_Score", S1_W2B_CACHE, sig_liq, T, N, unit01=False)
    c_scis = _rank_s1_file_to_f16("d6_scis_us_minus_stk_20d", S1_W2B_CACHE, sig_liq, T, N, unit01=False)
    s1_d307_scis = (0.55 * c_d307.astype(np.float32) + 0.45 * c_scis.astype(np.float32)).astype(np.float16)
    s1_core_mix = (0.60 * s1_res_10y.astype(np.float32) + 0.40 * s1_d307_scis.astype(np.float32)).astype(np.float16)
    np.save(cache_dir / "S1_D307_SCIS.npy", s1_d307_scis)
    np.save(cache_dir / "S1_CORE_MIX.npy", s1_core_mix)
    (cache_dir / "_meta.json").write_text(json.dumps({"T": T, "N": N, "cutoff": cutoff_date, "peak_rss_mb": rss_mb()}))
    print(f"[S1onS2Cache] Built {cache_dir.name} T={T} RSS={rss_mb()} MB", flush=True)


def ensure_s1_on_s2_cache(cache_dir: Path, cutoff_date: str | None = None) -> None:
    """Build cache in clean child subprocess if absent so parent S2 process never spikes RSS."""
    req = [cache_dir / f"{nm}.npy" for nm in ("S1_RES_10Y", "S1_RES_BURST", "S1_D307_SCIS", "S1_CORE_MIX")]
    if all(p.exists() for p in req) and (cache_dir / "_meta.json").exists():
        return
    cmd = [
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(OUT_DIR)!r}); "
        f"from pathlib import Path; from exp2_helpers import build_s1_on_s2_cache_standalone; "
        f"build_s1_on_s2_cache_standalone(Path({str(cache_dir)!r}), {cutoff_date!r})",
    ]
    subprocess.run(cmd, check=True)


def load_s1_features_on_s2(env, cutoff_date: str | None = None, cache_dir: Path | None = None) -> dict:
    """Memory-map prebuilt float16 S1 feature caches (<125 MB max footprint) + causal W1B pulse."""
    cdir = cache_dir or (OUT_DIR / "_cache_tmp_s1_f16")
    ensure_s1_on_s2_cache(cdir, cutoff_date=cutoff_date)

    w1b = pd.read_parquet(
        W1B_POL_PQ,
        columns=[
            "date", "v3_score_eod", "w1b_v3_max5_eod_or_live", "w1b_bench_dd60_min5d",
            "w1b_amt_ratio20", "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d",
        ],
    )
    w1b["d"] = w1b["date"].astype(str).str[:10]
    if cutoff_date:
        w1b = w1b[w1b["d"] <= str(cutoff_date)].copy()
    date_df = pd.DataFrame({"d": [str(d)[:10] for d in env.dates]})
    m = date_df.merge(w1b, on="d", how="left")
    v3e = m["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
    v3m5 = m["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
    dd60m5 = m["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
    amtr20 = m["w1b_amt_ratio20"].fillna(1.0).to_numpy(np.float64)
    cl10 = m["pos_cluster_causal_10d"].fillna(0.0).to_numpy(np.float64)
    hr5 = m["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy(np.float64)

    f6_16 = (dd60m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3m5 >= 65.0))
    pol_d0 = (v3e >= 60.0) | f6_16
    pol_win10 = pd.Series(pol_d0.astype(np.int8)).rolling(10, min_periods=1).max().to_numpy(bool)
    pol_win20 = pd.Series(pol_d0.astype(np.int8)).rolling(20, min_periods=1).max().to_numpy(bool)
    pol_intensity = np.clip((v3m5 - 40.0) / 40.0, 0.0, 1.0) * np.clip(-dd60m5 / 0.12, 0.2, 1.0)

    return {
        "S1_RES_10Y": np.load(cdir / "S1_RES_10Y.npy", mmap_mode="r"),
        "S1_RES_BURST": np.load(cdir / "S1_RES_BURST.npy", mmap_mode="r"),
        "S1_D307_SCIS": np.load(cdir / "S1_D307_SCIS.npy", mmap_mode="r"),
        "S1_CORE_MIX": np.load(cdir / "S1_CORE_MIX.npy", mmap_mode="r"),
        "pol_d0": pol_d0,
        "pol_win10": pol_win10,
        "pol_win20": pol_win20,
        "pol_intensity": pol_intensity.astype(np.float32),
    }
