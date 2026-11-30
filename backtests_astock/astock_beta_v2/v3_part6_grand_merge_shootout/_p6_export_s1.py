#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_export_s1.py
Subprocess worker: exports S1_V3 (no public-fund crowding -6 penalty, MAX_HOLD=20)
and S1_V21 (with penalty) daily signal parquets + exit flags strictly <= cutoff_date.
Peak RSS < 1.8 GB.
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

SIM = p6.SIM
V2_ROOT = p6.V2_ROOT
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
S1_NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"
for _p in (
    str(V2_ROOT / "s1_policy_card_v21"),
    str(V2_ROOT / "s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/s1_policy_card"),
    str(COMMON_DIR),
    str(S1_NOFIN_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nofin_cache_builder as ncb  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402
import run_s1_scorecard_v21 as s1v21  # noqa: E402


def export_s1(out_dir: Path, cutoff_date: str, use_trunc: bool) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_dir / "_tmp_s1_raw"
    if use_trunc:
        if tmp_raw.exists():
            shutil.rmtree(tmp_raw)
        b_dir = tmp_raw / "base"
        e_dir = tmp_raw / "extra"
        v_dir = tmp_raw / "v21"
        ncb.build_nofin_cache(b_dir, cutoff_date=cutoff_date)
        scd.build_extra_cache(b_dir, e_dir, cutoff_date=cutoff_date)
        pos_p = s1v2.ensure_pos180_cache(b_dir, e_dir, v_dir, force=True)
        nf_dir = p6.CACHE_NF_TRUNC
    else:
        b_dir = s1v2.BASE_CACHE_DIR
        e_dir = s1v2.EXTRA_CACHE_DIR
        pos_p = s1v2.ensure_pos180_cache(b_dir, e_dir, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
        nf_dir = p6.CACHE_NF_FULL

    env = scd.S1CardEnv(b_dir, e_dir)
    pos_mm = np.load(pos_p, mmap_mode="r")
    pit_names = p6.load_pit_names(cutoff_date)

    dates_nf_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_nf_all, p6.TUNE_START, side="left"))
    i1 = int(np.searchsorted(dates_nf_all, cutoff_date, side="right"))
    dates_ev = dates_nf_all[i0:i1]
    T = len(dates_ev)
    d2i_ev = {str(d): i for i, d in enumerate(dates_ev)}
    d2i_1 = {str(d): i for i, d in enumerate(env.dates_ev)}

    nf_tickers = np.load(nf_dir / "tickers.npy").astype(str)
    nf_t2j = {tk: j for j, tk in enumerate(nf_tickers)}
    s1_t2j = {str(tk): j for j, tk in enumerate(env.tickers)}

    t_start = int(np.searchsorted(env.dates_ev, p6.TUNE_START, side="left"))
    t_end = int(np.searchsorted(env.dates_ev, cutoff_date, side="right")) - 1
    sched = env.macro["sched_valve"]
    active_tcs = [tc for tc in range(t_start, t_end) if sched[tc] != 0 and env.macro["w1_exempt"][tc] > 0]

    rows_v21, rows_v3 = [], []
    cand_tks: set[str] = set()

    for tc in active_tcs:
        ds = str(env.dates_ev[tc])
        if ds not in d2i_ev:
            continue
        ts = d2i_ev[ds]
        cands, _ = s1v2.score_day_candidates_v2(env, pos_mm, tc, allow_bj=False)
        if not cands:
            continue

        # S1_V21: exact V2.1 scorecard (with -6 penalty for fh > 120)
        pass_v21 = [c for c in cands if int(c["score"]) >= s1v2.ENTRY_THRESHOLD]
        for rk, c in enumerate(pass_v21[:5], 1):
            tk = str(env.tickers[c["j"]])
            if tk not in nf_t2j:
                continue
            cand_tks.add(tk)
            c6 = str(env.codes[c["j"]])
            k2 = int(env.mm["sw_l2"][tc, c["j"]])
            rows_v21.append({
                "variant": "S1_V21", "ts": ts, "signal_date": ds,
                "ticker": tk, "code": c6, "name": p6.lookup_pit_name(c6, ds, pit_names, tk),
                "sw2": env.sw2_names[k2] if 0 <= k2 < len(env.sw2_names) else "未知",
                "score": int(c["score"]), "thr": int(s1v2.ENTRY_THRESHOLD), "rank": rk,
                "champ_pts": int(c["champ_pts"]), "r20": float(c["r20"]),
            })

        # S1_V3: remove -6 penalty when fh > 120 (non-washout branch)
        fh = np.asarray(env.mm["fund_cnt"][tc], dtype=np.float64)
        pm_m4 = np.asarray(env.mm["pm_max4q"][tc], dtype=np.float64)
        dd120 = np.asarray(env.mm["dd120"][tc], dtype=np.float64)
        v3_cands = []
        for c in cands:
            j = int(c["j"])
            is_wash_lo = (fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]) and dd120[j] <= -0.30) or (
                fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30
            )
            delta = 6 if ((not is_wash_lo) and fh[j] > 120) else 0
            nc = dict(c)
            if delta:
                nc["score"] = int(c["score"]) + delta
                tk_t = c["tie_key"]
                nc["tie_key"] = (nc["score"], tk_t[1], tk_t[2], tk_t[3], tk_t[4])
            if int(nc["score"]) >= s1v2.ENTRY_THRESHOLD:
                v3_cands.append(nc)
        v3_cands.sort(key=lambda x: x["tie_key"], reverse=True)
        for rk, c in enumerate(v3_cands[:5], 1):
            tk = str(env.tickers[c["j"]])
            if tk not in nf_t2j:
                continue
            cand_tks.add(tk)
            c6 = str(env.codes[c["j"]])
            k2 = int(env.mm["sw_l2"][tc, c["j"]])
            rows_v3.append({
                "variant": "S1_V3", "ts": ts, "signal_date": ds,
                "ticker": tk, "code": c6, "name": p6.lookup_pit_name(c6, ds, pit_names, tk),
                "sw2": env.sw2_names[k2] if 0 <= k2 < len(env.sw2_names) else "未知",
                "score": int(c["score"]), "thr": int(s1v2.ENTRY_THRESHOLD), "rank": rk,
                "champ_pts": int(c["champ_pts"]), "r20": float(c["r20"]),
            })

    tk_list = sorted(cand_tks)
    climax_cond = np.zeros((T, len(tk_list)), dtype=bool)
    gov_mat = np.zeros((T, len(tk_list)), dtype=bool)
    for col, tk in enumerate(tk_list):
        j1 = s1_t2j[tk]
        for t, ds in enumerate(dates_ev):
            ti1 = d2i_1[str(ds)]
            gov_mat[t, col] = bool(env.is_gov_blocked(ti1, j1, 0))
            xs = float(env.mm["xq_surge_5v60"][ti1, j1])
            x5 = int(env.mm["xq_cnt_5d"][ti1, j1])
            g1 = float(env.mm["gb_surge_1v60"][ti1, j1])
            ge = float(env.mm["gb_euph_ratio_5d"][ti1, j1])
            aspk_c = float(env.mm["amt_spk"][ti1, j1])
            ush_c = float(env.mm["upper_shadow_pct"][ti1, j1])
            r1_c = float(env.mm["ret_1d"][ti1, j1])
            s2_c = int(env.mm["sw_l2"][ti1, j1])
            rp_c = float(env.mm["sw2_ret_pct_t1"][ti1, s2_c])
            climax_cond[t, col] = bool(
                (xs >= 2.5 and x5 >= 3)
                or (np.isfinite(rp_c) and rp_c >= 0.85 and r1_c < 0.0)
                or (g1 >= 6.0 and ge >= 0.45 and r1_c <= -0.02)
                or (np.isfinite(aspk_c) and aspk_c >= 2.5 and np.isfinite(ush_c) and ush_c >= 0.04 and r1_c < 0.0)
            )

    ncb._close_mm(pos_mm)
    env.close()
    if use_trunc and tmp_raw.exists():
        shutil.rmtree(tmp_raw, ignore_errors=True)
    gc.collect()

    pd.DataFrame(rows_v3).to_parquet(out_dir / "s1_v3_sigs.parquet", index=False)
    pd.DataFrame(rows_v21).to_parquet(out_dir / "s1_v21_sigs.parquet", index=False)
    np.savez_compressed(out_dir / "s1_exit_flags.npz", tk_list=np.array(tk_list, dtype=str), climax_cond=climax_cond, gov_mat=gov_mat)
    rss = p6.rss_mb()
    assert rss < 1800.0, f"S1 export RSS exceeded 1.8 GB: {rss}"
    meta = {"worker": "s1", "cutoff_date": cutoff_date, "n_v3": len(rows_v3), "n_v21": len(rows_v21), "n_tks": len(tk_list), "rss_mb": rss, "sec": round(time.time() - t0, 1)}
    (out_dir / "s1_export_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"[Export S1] {meta}", flush=True)


if __name__ == "__main__":
    export_s1(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1")
