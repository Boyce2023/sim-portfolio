#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
grand_signals.py
Strictly causal PIT signal and exit-state extractor for A-Share Beta V2.1 Grand Finale.
Runs S1 (政策), S2 (轮动), and S3 (主升浪) in isolated child processes so Peak RSS
stays well below 1.8 GB, and supports strict cutoff truncation (e.g. 2024-12-31).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
S1_NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"
S2_NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin"

CACHE_NF_FULL = S2_NOFIN_DIR / "_cache_nofin_full"
CACHE_NF_TRUNC = S2_NOFIN_DIR / "_cache_nofin_trunc_20241231"
START_21 = "2021-01-04"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _add_paths(*dirs: Path) -> None:
    for d in dirs:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)


def extract_s1_bundle(cutoff_date: str, out_dir: Path, use_trunc_raw: bool = False) -> dict:
    """Extract strictly causal S1 signals, climax flags, and governance blocks <= cutoff_date."""
    _add_paths(
        V2_ROOT / "s1_policy_card_v21",
        V2_ROOT / "s1_policy_card",
        SIM / "backtests_astock/astock_beta_v1/s1_policy_card",
        COMMON_DIR,
        S1_NOFIN_DIR,
    )
    import nofin_cache_builder as ncb  # noqa: E402
    import s1_card_data as scd  # noqa: E402
    import run_s1_scorecard_v2 as s1_v2  # noqa: E402
    import run_s1_scorecard_v21 as s1_v21  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_dir / "_tmp_s1_raw"
    if use_trunc_raw:
        if tmp_raw.exists():
            shutil.rmtree(tmp_raw)
        b_dir = tmp_raw / "base"
        e_dir = tmp_raw / "extra"
        v_dir = tmp_raw / "v21"
        ncb.build_nofin_cache(b_dir, cutoff_date=cutoff_date)
        scd.build_extra_cache(b_dir, e_dir, cutoff_date=cutoff_date)
        pos_p = s1_v2.ensure_pos180_cache(b_dir, e_dir, v_dir, force=True)
        base_nf = CACHE_NF_TRUNC
    else:
        b_dir = s1_v2.BASE_CACHE_DIR
        e_dir = s1_v2.EXTRA_CACHE_DIR
        pos_p = s1_v2.ensure_pos180_cache(b_dir, e_dir, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
        base_nf = CACHE_NF_FULL

    env1 = scd.S1CardEnv(b_dir, e_dir)
    pos180_mm = np.load(pos_p, mmap_mode="r")
    dc1_raw, _, _ = s1_v21._collect_day_cands(env1, pos180_mm, START_21, cutoff_date, s1_v2.ENTRY_THRESHOLD)

    dates_all = np.load(base_nf / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, START_21, side="left"))
    i1 = int(np.searchsorted(dates_all, cutoff_date, side="right"))
    dates_ev = dates_all[i0:i1]
    T = len(dates_ev)
    d2i_ev = {str(d): i for i, d in enumerate(dates_ev)}
    d2i_1 = {str(d): i for i, d in enumerate(env1.dates_ev)}

    nf_tickers = np.load(base_nf / "tickers.npy").astype(str)
    nf_t2j = {tk: j for j, tk in enumerate(nf_tickers)}
    s1_t2j = {str(tk): j for j, tk in enumerate(env1.tickers)}

    s1_sigs: dict[str, list[dict]] = {}
    cand_tks: set[str] = set()
    for tc, clist in dc1_raw.items():
        ds = str(env1.dates_ev[tc])
        if ds not in d2i_ev:
            continue
        ts = d2i_ev[ds]
        rows = []
        for c in clist[:5]:
            tk = str(env1.tickers[c["j"]])
            cand_tks.add(tk)
            rows.append({
                "ticker": tk,
                "j": int(nf_t2j[tk]),
                "score": int(c["score"]),
                "champ_pts": int(c["champ_pts"]),
                "r20": float(c["r20"]),
            })
        s1_sigs[str(ts)] = rows

    tk_list = sorted(cand_tks)
    climax_cond = np.zeros((T, len(tk_list)), dtype=bool)
    gov_mat = np.zeros((T, len(tk_list)), dtype=bool)
    for col, tk in enumerate(tk_list):
        j1 = s1_t2j[tk]
        for t, ds in enumerate(dates_ev):
            ti1 = d2i_1[str(ds)]
            gov_mat[t, col] = bool(env1.is_gov_blocked(ti1, j1, 0))
            xs = float(env1.mm["xq_surge_5v60"][ti1, j1])
            x5 = int(env1.mm["xq_cnt_5d"][ti1, j1])
            g1 = float(env1.mm["gb_surge_1v60"][ti1, j1])
            ge = float(env1.mm["gb_euph_ratio_5d"][ti1, j1])
            aspk_c = float(env1.mm["amt_spk"][ti1, j1])
            ush_c = float(env1.mm["upper_shadow_pct"][ti1, j1])
            r1_c = float(env1.mm["ret_1d"][ti1, j1])
            s2_c = int(env1.mm["sw_l2"][ti1, j1])
            rp_c = float(env1.mm["sw2_ret_pct_t1"][ti1, s2_c])
            climax_cond[t, col] = bool(
                (xs >= 2.5 and x5 >= 3)
                or (np.isfinite(rp_c) and rp_c >= 0.85 and r1_c < 0.0)
                or (g1 >= 6.0 and ge >= 0.45 and r1_c <= -0.02)
                or (np.isfinite(aspk_c) and aspk_c >= 2.5 and np.isfinite(ush_c) and ush_c >= 0.04 and r1_c < 0.0)
            )

    ncb._close_mm(pos180_mm)
    env1.close()
    if use_trunc_raw and tmp_raw.exists():
        shutil.rmtree(tmp_raw, ignore_errors=True)
    gc.collect()

    (out_dir / "s1_sigs.json").write_text(json.dumps({"sigs": s1_sigs, "tk_list": tk_list}, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out_dir / "s1_exit_flags.npz", climax_cond=climax_cond, gov_mat=gov_mat)
    meta = {"strategy": "S1", "cutoff_date": cutoff_date, "n_days": len(s1_sigs), "rss_mb": rss_mb()}
    (out_dir / "s1_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def extract_s2_bundle(cutoff_date: str, out_dir: Path, use_trunc_raw: bool = False) -> dict:
    """Extract strictly causal S2 signals and macro series <= cutoff_date."""
    _add_paths(
        V2_ROOT / "s2_rotation_card_v21",
        V2_ROOT / "s2_rotation_card",
        COMMON_DIR,
    )
    import s2_v2_cache as s2c  # noqa: E402
    import s2_v2_engine as s2e  # noqa: E402
    import s2_v21_cache as c21  # noqa: E402
    import s2_v21_engine as e21  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    if use_trunc_raw:
        base_nf = CACHE_NF_TRUNC
        extra_dir = out_dir / "_tmp_s2_extra"
        if extra_dir.exists():
            shutil.rmtree(extra_dir)
        c21.build_v21_trunc_caches(base_nf, extra_dir, cutoff_date=cutoff_date)
    else:
        base_nf = CACHE_NF_FULL
        extra_dir = V2_ROOT / "s2_rotation_card/_cache_v2_extra"
        s2c.build_v2_extra_cache(base_nf, extra_dir, cutoff_date=cutoff_date, force=False)

    env2 = c21.load_s2_v21_env(base_nf, extra_dir, cutoff_date=cutoff_date)
    sc2, sA2, sB2 = e21.compute_scorecard_v21(env2)
    fnl2, _, _ = s2e.build_funnel(env2, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    tie2 = (env2["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env2["h_lead"], nan=0.0), -1, 2)).astype(np.float32)

    s2_sigs: dict[str, list[dict]] = {}
    for t in range(env2["T"]):
        if not bool(env2["g1c"][t] and env2["rebound_ok"][t]):
            continue
        c_idx = np.flatnonzero(fnl2[t] & (sc2[t] >= e21.ENTRY_THRESHOLD))
        if len(c_idx) > 0:
            sv, tv = sc2[t, c_idx], tie2[t, c_idx]
            ord_i = np.lexsort((-tv, -sv))
            s2_sigs[str(t)] = [{
                "ticker": str(env2["tickers"][int(c_idx[ii])]),
                "j": int(c_idx[ii]),
                "score": int(sv[ii]),
                "r20": float(env2["r20"][t, int(c_idx[ii])]) if np.isfinite(env2["r20"][t, int(c_idx[ii])]) else 0.0,
                "sA": bool(sA2[t, int(c_idx[ii])]),
                "sB": bool(sB2[t, int(c_idx[ii])]),
            } for ii in ord_i[:5]]

    np.savez_compressed(
        out_dir / "s2_macro.npz",
        dates=env2["dates"],
        g1c=env2["g1c"],
        g1b=env2["g1b"],
        rebound_ok=env2["rebound_ok"],
        c3_r=env2["c3_r"],
        c3o=env2["c3o"],
        c3c=env2["c3c"],
    )
    (out_dir / "s2_sigs.json").write_text(json.dumps({"sigs": s2_sigs}, ensure_ascii=False), encoding="utf-8")

    del sc2, sA2, sB2, fnl2, tie2
    c21.close_s2_v21_env(env2)
    del env2
    if use_trunc_raw and extra_dir.exists():
        shutil.rmtree(extra_dir, ignore_errors=True)
    gc.collect()

    meta = {"strategy": "S2", "cutoff_date": cutoff_date, "n_days": len(s2_sigs), "rss_mb": rss_mb()}
    (out_dir / "s2_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def extract_s3_bundle(cutoff_date: str, out_dir: Path, use_trunc_raw: bool = False) -> dict:
    """Extract strictly causal S3 signals, cross-handoff flags, and exit arrays <= cutoff_date."""
    _add_paths(
        V2_ROOT / "s3_maintrend_card_v21",
        V2_ROOT / "s3_maintrend_card",
        COMMON_DIR,
    )
    import s3_v2_data as s3d  # noqa: E402
    import s3_v21_data as d21  # noqa: E402
    import s3_v21_engine as e3  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    if use_trunc_raw:
        base_nf = CACHE_NF_TRUNC
        extra_dir = out_dir / "_tmp_s3_extra"
        if extra_dir.exists():
            shutil.rmtree(extra_dir)
        s3_ex = s3d.ensure_s3_extra_cache(base_nf, extra_dir, cutoff_date, force=True)
    else:
        base_nf = CACHE_NF_FULL
        extra_dir = V2_ROOT / "s3_maintrend_card/_cache_s3_v2"
        s3_ex = s3d.ensure_s3_extra_cache(base_nf, extra_dir, cutoff_date, force=False)

    env3 = d21.S3V21Env(base_nf, s3_ex, cutoff_date)
    s3_sigs: dict[str, list[dict]] = {}
    s3_qual_sec: dict[str, dict[str, int]] = {}
    s3_qual_nosec: dict[str, dict[str, int]] = {}

    for t in range(env3.T):
        c_all, _ = e3.score_day_candidates_v21(env3, t, require_sector=False)
        q_ns = {str(int(c["j"])): int(c["score"]) for c in c_all if c["score"] >= e3.ENTRY_THRESHOLD}
        if q_ns:
            s3_qual_nosec[str(t)] = q_ns
        c_sec, _ = e3.score_day_candidates_v21(env3, t, require_sector=True)
        q_sc = {str(int(c["j"])): int(c["score"]) for c in c_sec if c["score"] >= e3.ENTRY_THRESHOLD}
        if q_sc:
            s3_qual_sec[str(t)] = q_sc
        if bool(env3.g1b[t]):
            passing = [c for c in c_sec if c["score"] >= e3.ENTRY_THRESHOLD]
            if passing:
                s3_sigs[str(t)] = [{
                    "ticker": str(env3.tickers[c["j"]]),
                    "j": int(c["j"]),
                    "score": int(c["score"]),
                    "r20": float(c["r20"]),
                    "pos180": float(c["pos180"]),
                } for c in passing[:5]]

    # Save lightweight S3 exit arrays (only pos180, xq_surge, xq_cnt5, g1b, c3_ret)
    np.save(out_dir / "s3_pos180.npy", np.array(env3.ex["pos180"], dtype=np.float32))
    np.save(out_dir / "s3_xq_surge.npy", np.array(env3.ex["xq_surge"], dtype=np.float32))
    np.save(out_dir / "s3_xq_cnt5.npy", np.array(env3.ex["xq_cnt5"], dtype=np.float32))
    np.savez_compressed(out_dir / "s3_macro.npz", g1b=env3.g1b, c3_ret=env3.c3_ret, dates=env3.dates)
    (out_dir / "s3_sigs.json").write_text(
        json.dumps({"sigs": s3_sigs, "qual_sec": s3_qual_sec, "qual_nosec": s3_qual_nosec}, ensure_ascii=False),
        encoding="utf-8",
    )

    env3.close()
    del env3
    if use_trunc_raw and extra_dir.exists():
        shutil.rmtree(extra_dir, ignore_errors=True)
    gc.collect()

    meta = {"strategy": "S3", "cutoff_date": cutoff_date, "n_days": len(s3_sigs), "rss_mb": rss_mb()}
    (out_dir / "s3_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def extract_all_signals(cutoff_date: str, work_dir: Path, use_trunc_raw: bool = False) -> dict:
    """Run S1, S2, S3 extractors sequentially in isolated child subprocesses (RSS < 1.8 GB)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    this_file = str(Path(__file__).resolve())
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    metas = {}
    for st in ("S1", "S2", "S3"):
        cmd = [
            sys.executable, this_file,
            "--extract-one", st,
            "--cutoff", cutoff_date,
            "--out-dir", str(work_dir),
        ]
        if use_trunc_raw:
            cmd.append("--trunc-raw")
        subprocess.run(cmd, env=env_sub, check=True, capture_output=True, text=True)
        metas[st] = json.loads((work_dir / f"{st.lower()}_meta.json").read_text(encoding="utf-8"))
    return metas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-one", required=True, choices=["S1", "S2", "S3"])
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--trunc-raw", action="store_true")
    args = ap.parse_args()
    out_d = Path(args.out_dir)
    if args.extract_one == "S1":
        m = extract_s1_bundle(args.cutoff, out_d, use_trunc_raw=args.trunc_raw)
    elif args.extract_one == "S2":
        m = extract_s2_bundle(args.cutoff, out_d, use_trunc_raw=args.trunc_raw)
    else:
        m = extract_s3_bundle(args.cutoff, out_d, use_trunc_raw=args.trunc_raw)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
