#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_trunc_worker.py
Isolated physical 2024-12-31 causal truncation verification for the winning F7a architecture.
Sub-step 1 builds trunc extra cache in its own subprocess; sub-step 2 runs F7a on CACHE_NF_TRUNC.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _part5_common as p5  # noqa: E402
import _part5_m23_worker as m23  # noqa: E402
import _part2_common as cm  # noqa: E402
import s2_v21_cache as c21  # noqa: E402


def step_build(trunc_dir: Path, cutoff_date: str) -> None:
    trunc_dir.mkdir(parents=True, exist_ok=True)
    c21.build_v21_trunc_caches(p5.CACHE_NF_TRUNC, trunc_dir, cutoff_date=cutoff_date)
    (trunc_dir / "build_rss.json").write_text(json.dumps({"rss_mb": cm.rss_mb()}), encoding="utf-8")


def step_sim(trunc_dir: Path, cutoff_date: str) -> None:
    env = p5.load_s2_part5_env(p5.CACHE_NF_TRUNC, trunc_dir, cutoff_date=cutoff_date)
    assert str(env["cutoff_date"]) == cutoff_date
    pit_names = cm.load_pit_names(cutoff_date)
    e_m = env["elig"]
    masks = {"elig": e_m, "stock_hard": e_m, "sec_cap": e_m, "rot_ok": e_m, "fnl_v21": e_m}
    day_dfs = p5.extract_elig_day_dfs(env, masks, include_all_g1c=True)
    del masks, e_m
    p5.trim_env_for_sim(env)
    gc.collect()

    builder_f7 = m23._make_minimal_builder("F4_S3TOP5_AS", 0)
    res_tr = p5.simulate_s2_fast(
        env, day_dfs, pit_names, cm.TUNE_START, cutoff_date, 106, "F7_CUSTOM",
        {"use_rot_gate": True, "builder": builder_f7}, 0.17, None
    )
    res_tr["trades"].to_csv(trunc_dir / "trunc_trades.csv", index=False)
    np.save(trunc_dir / "trunc_nav.npy", res_tr["daily_ret"])
    (trunc_dir / "trunc_dates.json").write_text(json.dumps(env["dates"].tolist()), encoding="utf-8")
    (trunc_dir / "sim_rss.json").write_text(json.dumps({"rss_mb": cm.rss_mb()}), encoding="utf-8")
    c21.close_s2_v21_env(env)
    assert cm.rss_mb() < 1800.0, f"Trunc sim RSS exceeded 1.8 GB: {cm.rss_mb()}"


if __name__ == "__main__":
    mode = sys.argv[1]
    tdir = Path(sys.argv[2])
    cut = sys.argv[3]
    if mode == "build":
        step_build(tdir, cut)
    elif mode == "sim":
        step_sim(tdir, cut)
    else:
        raise ValueError(mode)
