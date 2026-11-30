#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2b_factors_part1.py
Staged ultra-low-RSS (<1.5 GB) driver for W2B Part 1 (210 factors across Domains 1 & 2):
  - Domain 1 (115, `2021_plus_only`): 79-col 3-layer heat x inst_lead_minus_retail_lag x golden mid-army
  - Domain 2 (95, `10y_full`): 246-col de-SOE SW2/SW3 microstructure, Dragon-1->3 lag, anti-old-king
Supports `--mode slice|cache_selected`, `--cutoff 2024-12-31`, `--stage all|store|b1|b2`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2b_common import (
    DATA_DIR,
    TMP_SLICE_DIR,
    W2B_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    sel_rows,
    stream_pit_parquet,
    within_sw_rank_pct,
)
from p1_d1_heat import build_domain1_heat
from p1_d2_desoe import build_domain2_desoe


def _stage_store(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    N = ctx["N"]
    fl = compute_trad_and_flags(ctx, need_zt=False, start_ev=-260)
    off_ev = int(fl["off_ev"])
    trad_e = sel_rows(fl["trad_e"], out_idx).copy()
    ht_full = fl["ht_e"]
    ht_e = sel_rows(ht_full, out_idx).copy()
    ac_ff = fl["ac_ff"]
    ht_all = fl["ht_all"]
    is_20_e = sel_rows(fl["is_20_e"], out_idx).astype(np.float32)
    del fl
    ds.put("trad_e", trad_e)
    ds.put("ht_e", ht_e)
    ds.put("is_20_e", is_20_e)
    del is_20_e
    gc.collect()

    ac_full = ac_ff[off_ev:]
    for w in (5, 20):
        lg = lag_mat(ac_ff, w)[off_ev:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where((lg > 0) & ht_full, ac_full / lg - 1.0, np.nan).astype(np.float32)
        del lg
        rw_sl = sel_rows(rw, out_idx).copy()
        del rw
        ds.put(f"r{w}_e", rw_sl)
        ds.put(f"rk_r{w}", cs_rank_pct(rw_sl, trad_e))
        del rw_sl
        gc.collect()

    hi60_sl = sel_rows(rolling_max(ac_ff, 60, min_p=15)[off_ev:], out_idx)
    ac_sl = sel_rows(ac_full, out_idx)
    dd60_sl = (ac_sl / np.maximum(hi60_sl, 1e-6) - 1.0).astype(np.float32)
    ds.put("rk_dd60", cs_rank_pct(-dd60_sl, trad_e))
    del hi60_sl, dd60_sl

    hi120_sl = sel_rows(rolling_max(ac_ff, 120, min_p=30)[off_ev:], out_idx)
    dd120_sl = (ac_sl / np.maximum(hi120_sl, 1e-6) - 1.0).astype(np.float32)
    rk_dd120 = cs_rank_pct(-dd120_sl, trad_e)
    del hi120_sl, dd120_sl, ac_sl, ac_full

    lag40 = lag_mat(ac_ff, 40)
    with np.errstate(divide="ignore", invalid="ignore"):
        r40_all = np.where(lag40 > 0, ac_ff / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
    del lag40, ac_ff
    mr40_sl = sel_rows(rolling_max(lag_mat(r40_all, 15), 235, min_p=30)[off_ev:], out_idx)
    rk_mr40 = cs_rank_pct(mr40_sl, trad_e)
    del r40_all, mr40_sl
    gc.collect()

    amt = load_raw_slice(ctx, "amount", start_ev=-off_ev)
    amt_tr = np.where(ht_all & (amt > 0), amt, np.nan).astype(np.float32)
    amt_full = amt[off_ev:].astype(np.float32)
    del amt, ht_all
    amt5 = rolling_mean(amt_tr, 5, min_p=3)[off_ev:]
    amt20_pre = lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[off_ev:]
    del amt_tr
    spk1_sl = sel_rows(np.where(ht_full, amt_full / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32), out_idx)
    spk5_sl = sel_rows(np.where(ht_full, amt5 / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32), out_idx)
    ds.put("spk5_e", spk5_sl)
    ds.put("rk_spk1", cs_rank_pct(spk1_sl, trad_e))
    ds.put("rk_spk5", cs_rank_pct(spk5_sl, trad_e))
    del amt_full, amt5, amt20_pre, spk1_sl, spk5_sl

    ao = load_raw_slice(ctx, "adj_open", start_ev=-10)
    ah = load_raw_slice(ctx, "adj_high", start_ev=-10)
    al = load_raw_slice(ctx, "adj_low", start_ev=-10)
    ac = load_raw_slice(ctx, "adj_close", start_ev=-10)
    ht_10 = np.vstack([np.ones((min(10, ctx["i16"]), N), dtype=bool), ht_full])[: len(ac)]
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(ht_10 & (ah > al), (2.0 * ac - ah - al) / np.maximum(ah - al, 1e-6), np.nan).astype(np.float32)
    off10 = len(ac) - ctx["T_ev"]
    clv5_sl = sel_rows(rolling_mean(clv, 5, min_p=2)[off10:], out_idx).copy()
    ds.put("clv5_e", clv5_sl)
    del ao, ah, al, ac, ht_10, clv, clv5_sl

    ds.put("fmv_e", load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx))

    fh_d = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt"], max_stale=220, out_idx=out_idx)
    rk_fund = cs_rank_pct(np.log1p(np.nan_to_num(fh_d.pop("fund_cnt"), nan=0.0)), trad_e)
    del fh_d
    fn_d = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE"], max_stale=240, out_idx=out_idx)
    rk_roe = cs_rank_pct(fn_d.pop("WEIGHTAVG_ROE"), trad_e)
    del fn_d
    ds.put("prev_ldr", (0.35 * rk_mr40 + 0.30 * rk_dd120 + 0.20 * rk_fund + 0.15 * np.nan_to_num(rk_roe, nan=0.5)).astype(np.float32))
    del rk_mr40, rk_dd120, rk_fund, rk_roe

    sw1_full, sw2_full, sw3_full, vocab = build_sw123_pit(ctx)
    sw2_sl = sel_rows(sw2_full, out_idx).copy()
    ds.put("sw1_e", sel_rows(sw1_full, out_idx).copy())
    ds.put("sw2_e", sw2_sl)
    ds.put("sw3_e", sel_rows(sw3_full, out_idx).copy())
    ds.put_meta("vocab", vocab)
    ds.put("in_sw2_r5", within_sw_rank_pct(ds["r5_e"], sw2_sl, trad_e, vocab["unk2"], 4))
    ds.put("in_sw2_r20", within_sw_rank_pct(ds["r20_e"], sw2_sl, trad_e, vocab["unk2"], 4))
    del sw1_full, sw2_full, sw3_full, sw2_sl, ht_full
    gc.collect()
    check_mem("W2B_P1_Store")


def _build_out_idx(args, ctx: dict) -> np.ndarray | None:
    if args.mode == "slice":
        base = np.load(W2B_DIR / "s2_w2b_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        if args.cutoff:
            u_dates = u_dates[u_dates <= args.cutoff]
        return np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
    if args.t_start >= 0:
        t0_i = max(0, args.t_start)
        t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        return np.arange(t0_i, t1_i, dtype=np.int32)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", choices=("all", "store", "b1", "b2"), default="all")
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None

    if args.stage == "all":
        deps_dir = Path(args.deps_dir) if args.deps_dir else Path(tempfile.mkdtemp(prefix="_tmp_w2b_p1_", dir=str(W2B_DIR)))
        deps_dir.mkdir(parents=True, exist_ok=True)
        try:
            base_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", args.mode, "--out-dir", args.out_dir, "--deps-dir", str(deps_dir),
                "--t-start", str(args.t_start), "--t-end", str(args.t_end),
            ]
            if cutoff:
                base_cmd.extend(["--cutoff", cutoff])
            if args.keep_json:
                base_cmd.extend(["--keep-json", args.keep_json])
            keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
            need_b1 = (keep_names is None) or any(f.startswith("b1_") for f in keep_names)
            need_b2 = (keep_names is None) or any(f.startswith("b2_") for f in keep_names)

            subprocess.run([*base_cmd, "--stage", "store"], check=True)
            merged: list[dict] = []
            for st_nm, flag in [("b1", need_b1), ("b2", need_b2)]:
                if flag:
                    subprocess.run([*base_cmd, "--stage", st_nm], check=True)
                    rp = deps_dir / f"_reg_{st_nm}.json"
                    if rp.exists():
                        merged.extend(json.load(open(rp, encoding="utf-8")))
            if args.mode == "slice" and cutoff is None:
                with open(W2B_DIR / "_part1_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            print(f"[S2-W2B-Part1 DONE] {len(merged)} factors ({args.mode}, cutoff={cutoff or 'full'}) in {time.time()-t0:.1f}s", flush=True)
        finally:
            if not args.deps_dir:
                shutil.rmtree(deps_dir, ignore_errors=True)
        return

    assert args.deps_dir, "--deps-dir required"
    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _build_out_idx(args, ctx)
    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx if args.mode == "slice" else None,
        keep_names=keep_names,
        cutoff_tag=ctx["cutoff"],
        i21_ev=ctx["i21_ev"],
        t_start=max(0, args.t_start) if args.mode == "cache_selected" else 0,
    )
    with DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2) as ds:
        if args.stage == "store":
            _stage_store(ctx, ds, out_idx)
        elif args.stage == "b1":
            build_domain1_heat(ctx, collector, ds, out_idx)
        elif args.stage == "b2":
            build_domain2_desoe(ctx, collector, ds, out_idx)
        if args.stage in ("b1", "b2"):
            with open(Path(args.deps_dir) / f"_reg_{args.stage}.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
