#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_export_s3.py
Subprocess worker: exports S3_B (M3_4_G5SIMPLE1_R4S, T116), S3_A (M3_1_G5GRAD_MIN8, T114),
S3_C (M3_5_G5GRAD_NOR10, T118), and S3_V21 (M2_G0_V21_T100, T100) daily signal parquets
+ S3 exit arrays strictly <= cutoff_date. Peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _p6_common as p6  # noqa: E402

V2_ROOT = p6.V2_ROOT
for _p in (
    str(V2_ROOT / "v3_part4_s3_gate_top50_overhaul"),
    str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s3_maintrend_card_v21"),
    str(V2_ROOT / "s3_maintrend_card"),
    str(V2_ROOT.parent / "astock_beta_v1/common"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _part4_common as p4  # noqa: E402
import s3_v2_data as s3d  # noqa: E402


def export_s3(out_dir: Path, cutoff_date: str, use_trunc: bool) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ex = out_dir / "_tmp_s3_extra"
    if use_trunc:
        nf_dir = p6.CACHE_NF_TRUNC
        if tmp_ex.exists():
            shutil.rmtree(tmp_ex)
        s3_ex = s3d.ensure_s3_extra_cache(nf_dir, tmp_ex, cutoff_date, force=True)
    else:
        nf_dir = p6.CACHE_NF_FULL
        s3_ex = V2_ROOT / "s3_maintrend_card/_cache_s3_v2"
        s3d.ensure_s3_extra_cache(nf_dir, s3_ex, cutoff_date, force=False)

    env, aux = p4.load_env_and_arrays(nf_dir, s3_ex, cutoff_date)
    pit_names = p6.load_pit_names(cutoff_date)
    day_dfs = {
        int(ts): p4.extract_broad_day_df(env, aux, int(ts))
        for ts in np.flatnonzero(env.g1b)
        if int(ts) + 1 < env.T
    }

    specs = [
        ("S3_B", "G5_SOFT_SIMPLE1", "F_MINIMAL_KEEP_AMT_STRONG_R4", 116),
        ("S3_A", "G5_SOFT_GRAD", "C_DROP_R5R6_FIX10_R3_FH", 114),
        ("S3_C", "G5_SOFT_GRAD", "G_MINIMAL_NO_R10", 118),
        ("S3_V21", "G0_V21", "V21_BASE", 100),
    ]

    cand_js: set[int] = set()
    for vid, gate_m, score_m, thr in specs:
        rows = []
        for ts in sorted(day_dfs):
            df_d = day_dfs[ts]
            if df_d.empty:
                continue
            df_s = p4.apply_gate_and_score(df_d, gate_m, score_m, thr_ref=thr)
            if df_s.empty:
                continue
            sub = df_s[df_s["score"] >= thr].iloc[:5]
            if sub.empty:
                continue
            ds = str(env.dates[ts])
            r20_ts = env.nf["r20"][ts]
            for rk, r in enumerate(sub.itertuples(index=False), 1):
                jc = int(r.j)
                cand_js.add(jc)
                tk = str(env.tickers[jc])
                c6 = str(env.codes[jc])
                k2 = int(env.nf["sw2"][ts, jc])
                r20v = float(r20_ts[jc])
                rows.append({
                    "variant": vid, "ts": int(ts), "signal_date": ds,
                    "ticker": tk, "code": c6, "name": p6.lookup_pit_name(c6, ds, pit_names, tk),
                    "sw2": env.sw2_names[k2] if 0 <= k2 < env.K2 else "未知",
                    "score": int(r.score), "thr": int(thr), "rank": rk,
                    "r20": r20v if np.isfinite(r20v) else 0.0,
                })
        pd.DataFrame(rows).to_parquet(out_dir / f"{vid.lower()}_sigs.parquet", index=False)

    sel_j = sorted(cand_js)
    sel_tks = np.array([str(env.tickers[j]) for j in sel_j], dtype=str)
    s3_xq_surge = np.array(env.ex["xq_surge"][:, sel_j], dtype=np.float32) if sel_j else np.zeros((env.T, 0), dtype=np.float32)
    s3_xq_cnt5 = np.array(env.ex["xq_cnt5"][:, sel_j], dtype=np.float32) if sel_j else np.zeros((env.T, 0), dtype=np.float32)
    np.savez_compressed(
        out_dir / "s3_exit_arrays.npz",
        dates=env.dates, g1b=env.g1b, tk_list=sel_tks,
        s3_xq_surge=s3_xq_surge, s3_xq_cnt5=s3_xq_cnt5,
    )

    p6.close_mm(aux["ah"])
    del day_dfs, aux
    env.close()
    if use_trunc and tmp_ex.exists():
        shutil.rmtree(tmp_ex, ignore_errors=True)
    gc.collect()

    rss = p6.rss_mb()
    assert rss < 1800.0, f"S3 export RSS exceeded 1.8 GB: {rss}"
    meta = {"worker": "s3", "cutoff_date": cutoff_date, "n_tks": len(sel_tks), "rss_mb": rss, "sec": round(time.time() - t0, 1)}
    (out_dir / "s3_export_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"[Export S3] {meta}", flush=True)


if __name__ == "__main__":
    export_s3(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1")
