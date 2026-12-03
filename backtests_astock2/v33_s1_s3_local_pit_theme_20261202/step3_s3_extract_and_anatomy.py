#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_s3_extract_and_anatomy.py
Extract ALL eligible S3 (Main-Trend V3) candidates across G1b days (2021-2026 & trunc 2024-12-31),
verify 100% parity with BD_FULL/s3_c_sigs.parquet, enrich with causal PIT theme panel,
and run IS-only (2021-2024) anatomy + calibration.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
P6_DIR = V2_ROOT / "v3_part6_grand_merge_shootout"
for _p in (
    str(DIR),
    str(P6_DIR),
    str(V2_ROOT / "v3_part4_s3_gate_top50_overhaul"),
    str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s3_maintrend_card_v21"),
    str(V2_ROOT / "s3_maintrend_card"),
    str(V2_ROOT.parent / "astock_beta_v1/common"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _p6_common as p6  # noqa: E402
import _part4_common as p4  # noqa: E402
import s3_v2_data as s3d  # noqa: E402
import pit_theme_panel as ptp  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def extract_s3(use_trunc: bool) -> None:
    t0 = time.time()
    cutoff = "2024-12-31" if use_trunc else "2026-11-27"
    tmp_ex = DIR / "_tmp_s3_ex_trunc"
    if use_trunc:
        nf_dir = p6.CACHE_NF_TRUNC
        if tmp_ex.exists():
            shutil.rmtree(tmp_ex)
        s3_ex = s3d.ensure_s3_extra_cache(nf_dir, tmp_ex, cutoff, force=True)
    else:
        nf_dir = p6.CACHE_NF_FULL
        s3_ex = V2_ROOT / "s3_maintrend_card/_cache_s3_v2"
        s3d.ensure_s3_extra_cache(nf_dir, s3_ex, cutoff, force=False)

    env, aux = p4.load_env_and_arrays(nf_dir, s3_ex, cutoff)
    pit_names = p6.load_pit_names(cutoff)

    frames = []
    c_buy, c_sell = 0.00125, 0.00175
    for ts in np.flatnonzero(env.g1b):
        ts = int(ts)
        if ts + 1 >= env.T:
            continue
        df_d = p4.extract_broad_day_df(env, aux, ts)
        if df_d.empty:
            continue
        df_s = p4.apply_gate_and_score(df_d, "G5_SOFT_GRAD", "G_MINIMAL_NO_R10", thr_ref=118)
        if df_s.empty:
            continue
        ds = str(env.dates[ts])
        js = df_s["j"].to_numpy(np.int32)
        sw2_ids = np.asarray(env.nf["sw2"][ts, js], np.int32)
        df_s["ts"] = ts
        df_s["date"] = ds
        df_s["ticker"] = [str(env.tickers[j]) for j in js]
        df_s["code"] = [str(env.codes[j]) for j in js]
        df_s["name"] = [p6.lookup_pit_name(str(env.codes[j]), ds, pit_names, str(env.tickers[j])) for j in js]
        df_s["sw2"] = [env.sw2_names[k] if 0 <= k < env.K2 else "未知" for k in sw2_ids]
        df_s["r1"] = np.asarray(env.nf["r1"][ts, js], np.float32)
        df_s["r5"] = np.asarray(env.nf["r5"][ts, js], np.float32)
        df_s["r20"] = np.asarray(env.nf["r20"][ts, js], np.float32)
        df_s["r60"] = np.asarray(env.nf["r60"][ts, js], np.float32)
        df_s["i60"] = np.asarray(env.nf["f_intra_sw2_r60"][ts, js], np.float32)
        df_s["dd120"] = np.asarray(env.ex["dd120"][ts, js], np.float32)
        t5_row = aux["sw2_t5_r20"][ts]
        ok_sw2_js = (sw2_ids >= 0) & (sw2_ids < env.K2)
        sw2_t5_v = np.full(len(js), np.nan, dtype=np.float32)
        sw2_t5_v[ok_sw2_js] = t5_row[sw2_ids[ok_sw2_js]]
        df_s["sw2_t5_r20"] = sw2_t5_v
        valid_t5 = np.sort(t5_row[aux["sw2_t5_nliq5_ok"][ts] & np.isfinite(t5_row)])[::-1]
        df_s["sw2_t5_cut5"] = float(valid_t5[min(4, len(valid_t5)-1)]) if len(valid_t5) else 9.0
        df_s["sw2_t5_cut12"] = float(valid_t5[min(11, len(valid_t5)-1)]) if len(valid_t5) else 9.0
        df_s["sw2_t5_cut25"] = float(valid_t5[min(24, len(valid_t5)-1)]) if len(valid_t5) else -9.0

        # Buyability & forward 10d / MFE60 evaluation fields (next-day open)
        ent_t = ts + 1
        ht_e = np.asarray(env.nf["has_trade"][ent_t, js], bool)
        bd_e = np.asarray(env.nf["buyable_day"][ent_t, js], bool)
        ao_e = np.asarray(env.nf["adj_open"][ent_t, js], np.float64)
        ac_s = np.asarray(env.nf["adj_close"][ts, js], np.float64)
        r20_s = np.asarray(env.nf["r20"][ts, js], np.float64)
        gap = np.where(np.isfinite(ao_e) & (ao_e > 0) & np.isfinite(ac_s) & (ac_s > 0), ao_e / ac_s - 1.0, np.nan)
        buyable = ht_e & bd_e & np.isfinite(ao_e) & (ao_e > 0) & (~((gap > 0.08) | ((np.nan_to_num(r20_s, nan=0.0) > 0.0) & (gap > 0.05))))
        df_s["buyable_next"] = buyable
        df_s["gap_pct"] = np.round(gap * 100.0, 2)

        fwd10 = np.full(len(js), np.nan, dtype=np.float32)
        ex10 = min(ent_t + 10, env.T - 1)
        if ex10 > ent_t:
            sell_x = np.asarray(env.nf["sellable_day"][ex10, js], bool)
            ao_x = np.asarray(env.nf["adj_open"][ex10, js], np.float64)
            ac_x = np.asarray(aux["ac_ff"][ex10, js], np.float64)
            px_x = np.where(sell_x & np.isfinite(ao_x) & (ao_x > 0), ao_x, ac_x)
            ok_f = np.isfinite(ao_e) & (ao_e > 0) & np.isfinite(px_x) & (px_x > 0)
            fwd10[ok_f] = np.round(((px_x[ok_f] * (1.0 - c_sell)) / (ao_e[ok_f] * (1.0 + c_buy)) - 1.0) * 100.0, 2)
        df_s["fwd_10d_net"] = fwd10

        # Keep clean compact columns
        keep_cols = [
            "ts", "date", "j", "ticker", "code", "name", "sw2", "score", "brk180", "pos180",
            "amt20_yi", "i20", "i60", "ab20", "fh_cnt", "pm_prev4q", "sw2_inst_lead3_t1",
            "sw2_t5_rk", "sw2_t5_r20", "sw2_t5_cut5", "sw2_t5_cut12", "sw2_t5_cut25", "sw2_r5_rk", "sw2_r10_rk", "sw2_pab", "dd120",
            "r1", "r5", "r20", "r60", "R1_cycle_180d", "r2_noamt", "r3_trim",
            "R4_inst_lead3_t1", "R7_chip_dual", "R8_20cm_washout", "R9_crowd_inst",
            "buyable_next", "gap_pct", "fwd_10d_net",
        ]
        frames.append(df_s[keep_cols])

    df_all = pd.concat(frames, ignore_index=True)
    out_pq = DIR / ("s3_elig_trunc.parquet" if use_trunc else "s3_elig_full.parquet")
    df_all.to_parquet(out_pq, index=False)

    # Parity check vs BD_FULL/s3_c_sigs.parquet when not trunc
    if not use_trunc:
        bd_s3 = pd.read_parquet(Path("/tmp/v3_refine_bundle_full/s3_c_sigs.parquet"))
        mine = df_all[df_all["score"] >= 118].copy()
        mine["rk"] = mine.groupby("date").cumcount() + 1
        mine = mine[mine["rk"] <= 5][["date", "ticker", "score"]].reset_index(drop=True)
        exp = bd_s3[["signal_date", "ticker", "score"]].rename(columns={"signal_date": "date"}).reset_index(drop=True)
        assert len(mine) == len(exp), f"S3 len mismatch: {len(mine)} vs {len(exp)}"
        mm = int(((mine["date"] != exp["date"]) | (mine["ticker"] != exp["ticker"]) | (mine["score"] != exp["score"])).sum())
        assert mm == 0, f"S3 parity mismatches={mm}"
        print(f"[S3 Parity OK] 0 mismatches across {len(exp)} S3_C signals!")

    p6.close_mm(aux["ah"])
    del aux, frames
    env.close()
    if use_trunc and tmp_ex.exists():
        shutil.rmtree(tmp_ex, ignore_errors=True)
    gc.collect()
    print(f"[Saved {out_pq.name}] shape={df_all.shape} RSS={rss_mb()} MB sec={round(time.time()-t0, 1)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "both"
    if cmd in ("full", "both"):
        if cmd == "both":
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "full"], check=True)
        else:
            extract_s3(use_trunc=False)
    if cmd in ("trunc", "both"):
        if cmd == "both":
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "trunc"], check=True)
        else:
            extract_s3(use_trunc=True)
    if cmd == "both":
        f_is = pd.read_parquet(DIR / "s3_elig_full.parquet")
        f_is = f_is[f_is["date"] <= "2024-12-31"].reset_index(drop=True)
        t_is = pd.read_parquet(DIR / "s3_elig_trunc.parquet").reset_index(drop=True)
        assert len(f_is) == len(t_is), f"Row mismatch: {len(f_is)} vs {len(t_is)}"
        mm_sc = int((f_is["score"] != t_is["score"]).sum())
        assert mm_sc == 0, f"Score mismatch: {mm_sc}"
        print(f"[S3 Truncation Parity OK] {len(t_is)} IS rows, 0 score mismatches!")
