#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_store_builder.py
Builds the unified shared DiskArrayStore `deps_dir` ONCE per evaluation slice or time chunk
for Strategy 3 (`S3_MainTrendLeader`) W2A (`part1`, `part2`, `part3`).
Strictly PIT, ZERO akshare, ZERO yfinance, SQLite ?mode=ro, peak RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2a_common import DiskArrayStore, W2A_DIR, check_mem, load_grid_context
from s3_store_pv_val import build_pv_sw_store, build_val_dat12_store
from s3_store_fund_pm import build_3stmt_and_ind_store, build_pm_fh_cninfo_store


def _resolve_out_idx(ctx: dict, mode: str, t_start: int | None, t_end: int | None) -> np.ndarray:
    if mode == "slice":
        base = np.load(W2A_DIR / "s3_w2a_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        keep_u = u_dates[u_dates <= ctx["cutoff"]]
        return np.array([ctx["d_ev_to_i"][d] for d in keep_u], dtype=np.int32)
    ts = 0 if t_start is None else max(0, int(t_start))
    te = ctx["T_ev"] if t_end is None else min(ctx["T_ev"], int(t_end))
    return np.arange(ts, te, dtype=np.int32)


def run_stage(
    deps_dir: Path,
    stage: str,
    cutoff: str | None = None,
    mode: str = "slice",
    t_start: int | None = None,
    t_end: int | None = None,
) -> None:
    t0 = time.time()
    if stage == "all":
        here = Path(__file__).resolve()
        c_args = ["--cutoff", cutoff] if cutoff else []
        t_args = ([] if t_start is None else ["--t-start", str(t_start)]) + ([] if t_end is None else ["--t-end", str(t_end)])
        for stg in ("pv", "val", "stmt", "pm_fh"):
            subprocess.run([sys.executable, str(here), "--deps-dir", str(deps_dir), "--mode", mode, "--stage", stg, *c_args, *t_args], check=True)
        print(f"[SharedStore ALL DONE] {deps_dir} in {time.time()-t0:.1f}s", flush=True)
        return

    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _resolve_out_idx(ctx, mode, t_start, t_end)
    ds = DiskArrayStore(dir_path=deps_dir, max_ram_items=2)
    if stage == "pv":
        ds.put("out_idx", out_idx)
        build_pv_sw_store(ctx, ds, out_idx)
    elif stage == "val":
        build_val_dat12_store(ctx, ds, out_idx)
    elif stage == "stmt":
        build_3stmt_and_ind_store(
            ctx, ds, ds["_daily_trad_base"], ds["_daily_sw2"], ds["_daily_sw3"], ds["vocab"], out_idx
        )
        ds.pop("_daily_trad_base")
        ds.pop("_daily_sw2")
        ds.pop("_daily_sw3")
        gc.collect()
    elif stage in ("pm_fh", "fund_pm"):
        if stage == "fund_pm":
            build_3stmt_and_ind_store(
                ctx, ds, ds["_daily_trad_base"], ds["_daily_sw2"], ds["_daily_sw3"], ds["vocab"], out_idx
            )
            ds.pop("_daily_trad_base")
            ds.pop("_daily_sw2")
            ds.pop("_daily_sw3")
            gc.collect()
        build_pm_fh_cninfo_store(ctx, ds, ds["sw2_e"], ds["vocab"], out_idx)
        ds.put_meta("ctx_info", {
            "cutoff": ctx["cutoff"],
            "is_truncated": ctx["is_truncated"],
            "T_ev": ctx["T_ev"],
            "N": ctx["N"],
            "M_out": len(out_idx),
            "dates_out": ctx["dates_ev"][out_idx].tolist(),
        })
    else:
        raise ValueError(stage)
    rss = check_mem(f"StoreStage_{stage}")
    print(f"[StoreStage {stage} DONE] M={len(out_idx)} N={ctx['N']} elapsed={time.time()-t0:.1f}s RSS={rss:.1f}MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deps-dir", required=True)
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=("slice", "cache_selected"))
    ap.add_argument("--stage", default="all", choices=("all", "pv", "val", "stmt", "pm_fh", "fund_pm"))
    ap.add_argument("--t-start", type=int, default=None)
    ap.add_argument("--t-end", type=int, default=None)
    args = ap.parse_args()
    run_stage(
        Path(args.deps_dir),
        stage=args.stage,
        cutoff=(args.cutoff or None),
        mode=args.mode,
        t_start=args.t_start,
        t_end=args.t_end,
    )


if __name__ == "__main__":
    main()
