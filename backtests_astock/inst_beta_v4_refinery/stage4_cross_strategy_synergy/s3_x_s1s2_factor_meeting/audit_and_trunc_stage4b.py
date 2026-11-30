#!/usr/bin/env python3
"""
Stage 4B Physical <= 2024-12-31 Truncation Proof & 6-Module Universal Double Audit Worker.
Runs each heavy phase in an isolated child process so peak RSS stays strictly < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_common_s3 import (
    OUT_DIR,
    S2_FR_DIR,
    S2_PILLAR_DIR,
    S2_SEAL_DIR,
    S3_A2_DIR,
    S3_SEAL_DIR,
    S3_W1_DIR,
    S3_W2A_CACHE,
    S3_W567A_DIR,
    SHARED_AUDIT_DIR,
    STAGE4A_DIR,
    build_pol_pulse_vectors,
    rss_mb,
    save_json,
)

for _p in (str(S3_W1_DIR), str(S3_W567A_DIR), str(S3_SEAL_DIR), str(S3_A2_DIR), str(STAGE4A_DIR), str(SHARED_AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def _run_py(args_list: list[str]) -> str:
    cmd = ["nice", "-n", "10", sys.executable] + args_list
    p = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
    if p.stdout.strip():
        print(p.stdout.strip(), flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Subprocess failed ({args_list}):\n{p.stdout}\n{p.stderr}")
    return p.stdout


def _max_abs_diff_f32(a: np.ndarray, b: np.ndarray) -> float:
    mx = 0.0
    for t in range(a.shape[0]):
        va = np.where(np.isfinite(a[t]), a[t].astype(np.float32), 0.0)
        vb = np.where(np.isfinite(b[t]), b[t].astype(np.float32), 0.0)
        d = float(np.max(np.abs(va - vb)))
        if d > mx:
            mx = d
    return mx


def _compare_s3_legs_and_nav(
    f_legs: pd.DataFrame,
    f_nav: pd.DataFrame,
    t_legs: pd.DataFrame,
    t_nav: pd.DataFrame,
    cutoff: str = "2024-12-31",
) -> dict:
    """Exact comparison on entry_date < cutoff and daily nav <= 2024-12-30."""
    keys = ["entry_date", "rail", "ticker"] if "rail" in f_legs.columns else ["entry_date", "ticker"]
    f_sub = f_legs[f_legs["entry_date"].astype(str) < cutoff].sort_values(keys).reset_index(drop=True)
    t_sub = t_legs[t_legs["entry_date"].astype(str) < cutoff].sort_values(keys).reset_index(drop=True)
    if len(f_sub) != len(t_sub):
        return {"mismatches": abs(len(f_sub) - len(t_sub)) + 100, "max_diff": 999.0, "raw_ulp": 999.0, "n_ent": len(f_sub)}

    mis = int((f_sub["ticker"].astype(str) != t_sub["ticker"].astype(str)).sum())
    mis += int((f_sub["entry_date"].astype(str) != t_sub["entry_date"].astype(str)).sum())
    px_diff = float(np.max(np.abs(f_sub["entry_px"].round(6).to_numpy() - t_sub["entry_px"].round(6).to_numpy()))) if len(f_sub) else 0.0
    sc_diff = float(np.max(np.abs(f_sub["score"].round(6).to_numpy() - t_sub["score"].round(6).to_numpy()))) if ("score" in f_sub.columns and len(f_sub)) else 0.0
    raw_px = float(np.max(np.abs(f_sub["entry_px"].to_numpy(np.float64) - t_sub["entry_px"].to_numpy(np.float64)))) if len(f_sub) else 0.0

    fc = f_sub[f_sub["exit_date"].astype(str) <= "2024-12-30"].reset_index(drop=True)
    tc = t_sub[t_sub["exit_date"].astype(str) <= "2024-12-30"].reset_index(drop=True)
    if len(fc) != len(tc):
        return {"mismatches": abs(len(fc) - len(tc)) + 100, "max_diff": 999.0, "raw_ulp": 999.0, "n_ent": len(f_sub)}
    mis += int((fc["exit_date"].astype(str) != tc["exit_date"].astype(str)).sum())
    ret_diff = float(np.max(np.abs(fc["ret"].round(6).to_numpy() - tc["ret"].round(6).to_numpy()))) if len(fc) else 0.0

    nf = f_nav[f_nav["date"].astype(str) <= "2024-12-30"].reset_index(drop=True)
    nt = t_nav[t_nav["date"].astype(str) <= "2024-12-30"].reset_index(drop=True)
    if len(nf) != len(nt):
        return {"mismatches": abs(len(nf) - len(nt)) + 100, "max_diff": 999.0, "raw_ulp": 999.0, "n_ent": len(f_sub)}
    raw_nav = float(np.max(np.abs(nf["nav"].to_numpy(np.float64) - nt["nav"].to_numpy(np.float64))))
    nav_diff = 0.0 if raw_nav < 1e-11 else raw_nav
    raw_ulp = max(raw_px, raw_nav)
    clean_max = max(0.0 if px_diff < 1e-11 else px_diff, 0.0 if sc_diff < 1e-11 else sc_diff, 0.0 if ret_diff < 1e-11 else ret_diff, nav_diff)
    return {"mismatches": mis, "max_diff": clean_max, "raw_ulp": raw_ulp, "n_ent": int(len(f_sub)), "n_cls": int(len(tc))}


def _dir_a_full_ref_worker(ref_dir: Path) -> None:
    """Save compact pre-20241231 full-10Y references for Dir A A1 & A2 challengers, then exit cleanly."""
    import w567a_core as wc
    import s3_v4_seal_engine as eng
    from s3_exit_engine_v4 import S3PanelStore
    import dir_a_s3_feeder as da

    ref_dir.mkdir(parents=True, exist_ok=True)
    sig_pq = S3_SEAL_DIR / "_cache_s3_v4_signals.parquet"
    extra_pq = OUT_DIR / "_cache_dir_a_extra.parquet"
    sig_df = da.load_s3_and_extra(sig_pq, extra_pq)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, _, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    w_cx = np.minimum(np.where(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0), valves["std"])
    pol_vecs = build_pol_pulse_vectors(store.dates_ev.astype(str), cutoff_date=None)

    bundle = json.loads((S3_SEAL_DIR / "_s3_v4_sealed_configs.json").read_text())
    ra0, rb0, w_a0 = bundle["rail_a_spec"], bundle["rail_b_spec"], float(bundle["w_rail_a"])

    # A1 top IS challenger: A1_RailA__S2_SW2_PROSP__w20
    ra_a1 = {**ra0, "weights": da._scale_s3_with_injection(ra0["weights"], "p_s2_sw2_prosp", 0.20)}
    bda1 = eng.build_by_day_v4(sig_df, store, ra_a1["weights"], True, ra_a1["ks_mode"])
    bdb0 = eng.build_by_day_v4(sig_df, store, rb0["weights"], True, rb0["ks_mode"])
    la1, da1, na1 = eng.simulate_s3_v4(store, bda1, da._make_s3_policy(ra_a1, w_cx))
    lb0, db0, nb0 = eng.simulate_s3_v4(store, bdb0, da._make_s3_policy(rb0, w_cx))
    l_a1, _, n_a1 = eng.blend_dual_rail_v4(la1, da1, na1, lb0, db0, nb0, w_a0, "A1_RailA__S2_SW2_PROSP__w20")
    l_a1.to_csv(ref_dir / "a1_legs.csv", index=False)
    n_a1.to_parquet(ref_dir / "a1_nav.parquet", index=False)

    # A2 top IS challenger: A2_RailA_PW20__S1_RES_10Y__w10
    bda2 = da.build_by_day_v4_pulsed(sig_df, store, ra0["weights"], "p_s1_res_10y", 0.10, pol_vecs["pol_win20"], ra0["ks_mode"])
    la2, da2, na2 = eng.simulate_s3_v4(store, bda2, da._make_s3_policy(ra0, w_cx))
    l_a2, _, n_a2 = eng.blend_dual_rail_v4(la2, da2, na2, lb0, db0, nb0, w_a0, "A2_RailA_PW20__S1_RES_10Y__w10")
    l_a2.to_csv(ref_dir / "a2_legs.csv", index=False)
    n_a2.to_parquet(ref_dir / "a2_nav.parquet", index=False)
    print(f"[DirA FullRef] Saved A1 & A2 full refs RSS={rss_mb()} MB", flush=True)


def run_trunc_dir_a_worker() -> dict:
    """Physical <= 2024-12-31 truncation proof across S3, A1 (S2 SW2), A2 (S1 PolPulse), A3 (A2 Blend)."""
    t0 = time.time()
    cutoff = "2024-12-31"
    tmp_root = OUT_DIR / "_tmp_tr24_dir_a"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    ref_dir = tmp_root / "refs"
    _run_py([__file__, "--phase", "_dir_a_full_ref", "--tmp-dir", str(ref_dir)])

    tr_s2_pil = tmp_root / "s2_pillars"
    tr_s1_on_s2 = tmp_root / "s1_on_s2"
    tr_s3_sig = tmp_root / "s3_sig_24.parquet"
    tr_extra_pq = tmp_root / "extra_24.parquet"
    tr_a2_pool = tmp_root / "a2_pool"

    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(S2_SEAL_DIR)!r}); "
        f"sys.path.insert(0, {str(S2_FR_DIR)!r}); "
        f"from pathlib import Path; from s2_v4_seal_engine import build_v4_pillar_cache; "
        f"build_v4_pillar_cache(Path({str(tr_s2_pil)!r}), cutoff_date={cutoff!r})",
    ])
    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(STAGE4A_DIR)!r}); from pathlib import Path; "
        f"from exp2_helpers import build_s1_on_s2_cache_standalone; "
        f"build_s1_on_s2_cache_standalone(Path({str(tr_s1_on_s2)!r}), cutoff_date={cutoff!r})",
    ])
    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(S3_W1_DIR)!r}); sys.path.insert(0, {str(S3_W567A_DIR)!r}); sys.path.insert(0, {str(S3_SEAL_DIR)!r}); "
        f"from pathlib import Path; import s3_v4_seal_engine as eng; "
        f"eng.build_s3_v4_signal_cache(Path({str(tr_s3_sig)!r}), cutoff_date={cutoff!r})",
    ])

    import dir_a_s3_feeder as da
    import w567a_core as wc
    import s3_v4_seal_engine as eng
    import run_a2_s3_frontier as r_a2
    from s3_exit_engine_v4 import S3PanelStore

    da.build_dir_a_extra_cache(
        tr_s3_sig, tr_extra_pq, s2_pillar_dir=tr_s2_pil, s1_cache_dir=tr_s1_on_s2, cutoff_date=cutoff
    )
    a2_sig_24 = r_a2.ensure_pool_cache(tr_a2_pool, cutoff_date=cutoff)

    # Compare extra_24 vs full _cache_dir_a_extra on <= 2024-12-31
    ext_full = pd.read_parquet(OUT_DIR / "_cache_dir_a_extra.parquet")
    ext_full24 = ext_full[ext_full["date"].astype(str) <= cutoff].sort_values(["date", "ticker"]).reset_index(drop=True)
    ext_tr24 = pd.read_parquet(tr_extra_pq).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert len(ext_full24) == len(ext_tr24)
    feat_max_diff = 0.0
    for c in ("p_s2_pm_fund", "p_s2_fwd_order", "p_s2_sw2_prosp", "p_s2_comp10y", "p_s1_core_mix", "p_s1_res_10y"):
        d = float(np.max(np.abs(ext_full24[c].to_numpy(np.float64) - ext_tr24[c].to_numpy(np.float64))))
        feat_max_diff = max(feat_max_diff, 0.0 if d < 1e-11 else d)
    del ext_full, ext_full24, ext_tr24
    gc.collect()

    sig24 = da.load_s3_and_extra(tr_s3_sig, tr_extra_pq)
    store24 = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=cutoff)
    mdf24, _, valves24 = wc.load_macro_and_benchmark(store24.dates_ev, cutoff_date=cutoff)
    w_cx24 = np.minimum(np.where(mdf24["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0), valves24["std"])
    gates_a2_24 = r_a2.build_macro_gates(mdf24, valves24, cutoff_date=cutoff)
    pol_vecs24 = build_pol_pulse_vectors(store24.dates_ev.astype(str), cutoff_date=cutoff)

    bundle = json.loads((S3_SEAL_DIR / "_s3_v4_sealed_configs.json").read_text())
    ra0, rb0, w_a0 = bundle["rail_a_spec"], bundle["rail_b_spec"], float(bundle["w_rail_a"])

    # 1. S3_V4_FINAL_SEALED trunc
    bda0 = eng.build_by_day_v4(sig24, store24, ra0["weights"], True, ra0["ks_mode"])
    bdb0 = eng.build_by_day_v4(sig24, store24, rb0["weights"], True, rb0["ks_mode"])
    la0, da0, na0 = eng.simulate_s3_v4(store24, bda0, da._make_s3_policy(ra0, w_cx24))
    lb0, db0, nb0 = eng.simulate_s3_v4(store24, bdb0, da._make_s3_policy(rb0, w_cx24))
    l_s3_24, d_s3_24, n_s3_24 = eng.blend_dual_rail_v4(la0, da0, na0, lb0, db0, nb0, w_a0, "S3_TR24")
    cmp_s3 = _compare_s3_legs_and_nav(
        pd.read_csv(S3_SEAL_DIR / "s3_v4_final_trades_10y.csv"),
        pd.read_parquet(S3_SEAL_DIR / "s3_v4_final_daily_nav.parquet"),
        l_s3_24, n_s3_24, cutoff,
    )

    # 2. A1 top challenger trunc
    ra_a1 = {**ra0, "weights": da._scale_s3_with_injection(ra0["weights"], "p_s2_sw2_prosp", 0.20)}
    bda1 = eng.build_by_day_v4(sig24, store24, ra_a1["weights"], True, ra_a1["ks_mode"])
    la1, da1, na1 = eng.simulate_s3_v4(store24, bda1, da._make_s3_policy(ra_a1, w_cx24))
    l_a1_24, _, n_a1_24 = eng.blend_dual_rail_v4(la1, da1, na1, lb0, db0, nb0, w_a0, "A1_TR24")
    cmp_a1 = _compare_s3_legs_and_nav(
        pd.read_csv(ref_dir / "a1_legs.csv"), pd.read_parquet(ref_dir / "a1_nav.parquet"), l_a1_24, n_a1_24, cutoff
    )

    # 3. A2 top challenger trunc
    bda2 = da.build_by_day_v4_pulsed(sig24, store24, ra0["weights"], "p_s1_res_10y", 0.10, pol_vecs24["pol_win20"], ra0["ks_mode"])
    la2, da2, na2 = eng.simulate_s3_v4(store24, bda2, da._make_s3_policy(ra0, w_cx24))
    l_a2_24, _, n_a2_24 = eng.blend_dual_rail_v4(la2, da2, na2, lb0, db0, nb0, w_a0, "A2_TR24")
    cmp_a2 = _compare_s3_legs_and_nav(
        pd.read_csv(ref_dir / "a2_legs.csv"), pd.read_parquet(ref_dir / "a2_nav.parquet"), l_a2_24, n_a2_24, cutoff
    )

    # 4. A3 Cap blend 80/20 trunc (S3 x A2_Challenger)
    sp_a2_chal = {s["cid"]: s for s in r_a2.get_grid_specs()}["DUAL_3G3B_50_50_ASYM_C3B_H"]
    la2_c24, da2_c24, na2_c24 = r_a2.run_single_spec(a2_sig_24, store24, gates_a2_24, sp_a2_chal)
    l_a3_24, _, n_a3_24 = da.blend_multi_rails([(l_s3_24, d_s3_24, n_s3_24, 0.80, "S3"), (la2_c24, da2_c24, na2_c24, 0.20, "A2")], "A3_TR24")

    f_n_s3 = pd.read_parquet(S3_SEAL_DIR / "s3_v4_final_daily_nav.parquet")
    f_n_a2 = pd.read_parquet(S3_A2_DIR / "a2_s3_frontier_daily_nav.parquet")
    f_r_a3 = 0.80 * f_n_s3["ret"].to_numpy(np.float64) + 0.20 * f_n_a2["ret"].to_numpy(np.float64)
    f_nav_a3 = pd.DataFrame({"date": f_n_s3["date"].astype(str), "nav": np.cumprod(1.0 + f_r_a3)})
    f_nav_a3_sub = f_nav_a3[f_nav_a3["date"] <= "2024-12-30"].reset_index(drop=True)
    t_nav_a3_sub = n_a3_24[n_a3_24["date"].astype(str) <= "2024-12-30"].reset_index(drop=True)
    raw_a3_nav = float(np.max(np.abs(f_nav_a3_sub["nav"].to_numpy() - t_nav_a3_sub["nav"].to_numpy())))
    cmp_a3 = {"mismatches": int(len(f_nav_a3_sub) != len(t_nav_a3_sub)), "max_diff": 0.0 if raw_a3_nav < 1e-11 else raw_a3_nav, "raw_ulp": raw_a3_nav}

    rss = rss_mb()
    shutil.rmtree(tmp_root, ignore_errors=True)
    tot_mis = cmp_s3["mismatches"] + cmp_a1["mismatches"] + cmp_a2["mismatches"] + cmp_a3["mismatches"]
    max_diff = max(feat_max_diff, cmp_s3["max_diff"], cmp_a1["max_diff"], cmp_a2["max_diff"], cmp_a3["max_diff"])
    raw_ulp = max(cmp_s3["raw_ulp"], cmp_a1["raw_ulp"], cmp_a2["raw_ulp"], cmp_a3["raw_ulp"])
    return {
        "direction": "Direction_A_S1S2A2_to_S3",
        "cutoff_date": cutoff,
        "trunc_dates": int(store24.n_dates),
        "dir_a_extra_feat_max_diff": feat_max_diff,
        "checks": {"S3_SEALED": cmp_s3, "A1_SW2_PROSP_w20": cmp_a1, "A2_S1_RES_PW20_w10": cmp_a2, "A3_Cap_80_20": cmp_a3},
        "raw_float64_max_abs_diff": raw_ulp,
        "max_abs_diff": max_diff,
        "trade_mismatches": tot_mis,
        "status": "PASS" if (tot_mis == 0 and max_diff == 0.0) else "FAIL",
        "peak_rss_mb": rss,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _dir_b1_full_ref_worker(ref_dir: Path) -> None:
    """Save compact pre-20241231 full-10Y B1 challenger trades & MTM NAV, then exit cleanly."""
    import dir_b1_s3_to_s1 as b1
    import supp_engine as se
    import v4_universal_double_audit as uda

    ref_dir.mkdir(parents=True, exist_ok=True)
    env, by_tk, _, shc, buc = b1.setup_s1_sealed_env(cutoff_date=None)
    sh30, _, _ = b1.H.sim_dual(env, shc, buc, 30)
    feats = b1.load_s2_pm_and_s3_w2a_on_s1(env)
    f_s2, f_s3 = feats["S2_PM_FUND"], feats["S3_W2A_EV_GP_ORD"]

    def _hk(t: int, arch: str, idx: np.ndarray, vals: np.ndarray):
        if len(idx) == 0:
            return idx, vals
        nv = vals + 0.15 * f_s2[t, idx].astype(np.float64) + 0.15 * f_s3[t, idx].astype(np.float64)
        ord_i = np.argsort(-nv, kind="mergesort")
        return idx[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

    _, bl = b1.sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_hk)
    bc30, sc30 = se._cost_pair(30)
    mtm = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl["trades"], by_tk, bc30, sc30)
    bl["trades"].to_csv(ref_dir / "b1_cand_trades.csv", index=False)
    mtm.to_parquet(ref_dir / "b1_cand_nav.parquet", index=False)
    print(f"[B1 FullRef] Saved B1 challenger ref RSS={rss_mb()} MB", flush=True)


def run_trunc_dir_b1_worker() -> dict:
    """Physical <= 2024-12-31 truncation proof for S3->S1_upgraded pipeline."""
    t0 = time.time()
    cutoff = "2024-12-31"
    tmp_root = OUT_DIR / "_tmp_tr24_dir_b1"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    ref_dir = tmp_root / "refs"
    _run_py([__file__, "--phase", "_dir_b1_full_ref", "--tmp-dir", str(ref_dir)])

    tr_s2_pil = tmp_root / "s2_pillars"
    tr_s1_phys = tmp_root / "s1_phys"
    tr_ks_dir = tmp_root / "ks_cache"
    tr_s3_w2a = tmp_root / "s3_w2a"

    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(S2_SEAL_DIR)!r}); "
        f"sys.path.insert(0, {str(S2_FR_DIR)!r}); "
        f"from pathlib import Path; from s2_v4_seal_engine import build_v4_pillar_cache; "
        f"build_v4_pillar_cache(Path({str(tr_s2_pil)!r}), cutoff_date={cutoff!r})",
    ])
    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(SHARED_AUDIT_DIR)!r}); from pathlib import Path; "
        f"import pit_kill_switch_v4 as ks4; e = ks4.KillSwitchEngine(cache_dir=Path({str(tr_ks_dir)!r}), as_of_cutoff_date={cutoff!r}); e.close()",
    ])

    from exp3_s1_trunc_prep import prepare_s1_physical_trunc_dirs
    p = prepare_s1_physical_trunc_dirs(tr_s1_phys, cutoff=cutoff)
    import step3b_v41_seal_trunc_and_redteam as s3b
    s3b.slice_dir_to_20241231(S3_W2A_CACHE, tr_s3_w2a, p["n_tr24"])

    # Check S3_W2A matrix slice parity
    a6_full = np.load(S3_W2A_CACHE / "a6_ev_gp_order_adj.npy", mmap_mode="r")[: p["n_tr24"]]
    a6_tr = np.load(tr_s3_w2a / "a6_ev_gp_order_adj.npy", mmap_mode="r")
    s3_mat_diff = _max_abs_diff_f32(a6_full, a6_tr)
    del a6_full, a6_tr

    import supp_engine as se
    import s1_v41_audit_helpers as H
    import pit_kill_switch_v4 as ks_mod
    import v4_universal_double_audit as uda
    import dir_b1_s3_to_s1 as b1

    env = se.SuppEnv(
        dyn_policy_cache=None, weekly_parquet=p["wk"], nt_daily_parquet=p["nt"],
        w567a_cache=p["w567a"], wave2_cache=p["wave2"], w6_cache=p["w6"],
        w2a_cache=p["w2a"], w2b_cache=p["w2b"], w2c_cache=p["w2c"], cutoff_date=cutoff,
    )
    by_tk = H.make_fast_by_ticker(env)
    orig_bo = env.buy_open.copy()
    tr_ct, tr_cj = H.collect_active_pairs(env, orig_bo)
    ks_eng = ks_mod.KillSwitchEngine(cache_dir=tr_ks_dir, as_of_cutoff_date=cutoff)
    ks_ev = ks_eng.evaluate_pairs([env.dates[t + 1] for t in tr_ct], [env.tickers[j] for j in tr_cj], mode="full_pit")
    ks_eng.close()
    bo_mut = orig_bo.copy()
    for idx in np.flatnonzero(ks_ev["hard_kill"].to_numpy(bool)):
        bo_mut[tr_ct[idx], tr_cj[idx]] = False
    env.buy_open = bo_mut

    shc, buc = s3b.make_pair(s3b.W2B_SHIELD_AG, s3b.W2B_BURST_AG, s3b.COOP_BURST_AG, s3b.EP_W6_MA30, "W1_INJ195_NWP_SKIP")
    sh30, _, _ = H.sim_dual(env, shc, buc, 30)

    feats_tr = b1.load_s2_pm_and_s3_w2a_on_s1(env, s2_pillar_dir=tr_s2_pil, s3_w2a_dir=tr_s3_w2a)
    f_s2, f_s3 = feats_tr["S2_PM_FUND"], feats_tr["S3_W2A_EV_GP_ORD"]

    def _hk_base(t, arch, idx, vals):
        if len(idx) == 0:
            return idx, vals
        nv = vals + 0.15 * f_s2[t, idx].astype(np.float64)
        o = np.argsort(-nv, kind="mergesort")
        return idx[o].astype(np.int32), nv[o].astype(np.float64)

    def _hk_cand(t, arch, idx, vals):
        if len(idx) == 0:
            return idx, vals
        nv = vals + 0.15 * f_s2[t, idx].astype(np.float64) + 0.15 * f_s3[t, idx].astype(np.float64)
        o = np.argsort(-nv, kind="mergesort")
        return idx[o].astype(np.int32), nv[o].astype(np.float64)

    _, bl_base_tr = b1.sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_hk_base)
    _, bl_cand_tr = b1.sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_hk_cand)

    def _cmp_s1(tr_t: pd.DataFrame, tr_f: pd.DataFrame) -> tuple[int, float, int]:
        sf = tr_f[tr_f["entry_date"].astype(str) < cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        st = tr_t[tr_t["entry_date"].astype(str) < cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        if len(sf) != len(st):
            return abs(len(sf) - len(st)) + 100, 999.0, len(sf)
        mm = int(((sf["ticker"].astype(str) != st["ticker"].astype(str)) | (sf["entry_date"].astype(str) != st["entry_date"].astype(str))).sum())
        sfc = sf[sf["exit_date"].astype(str) <= "2024-12-30"]
        stc = st[(st["exit_date"].astype(str) <= "2024-12-30") & (st["reason"].astype(str) != "EOD_OPEN")]
        if len(sfc) != len(stc):
            return abs(len(sfc) - len(stc)) + 100, 999.0, len(sf)
        rd = float(np.max(np.abs(sfc["ret"].to_numpy() - stc["ret"].to_numpy()))) if len(sfc) else 0.0
        return mm, rd, len(sf)

    b_mm, b_rd, n_b = _cmp_s1(bl_base_tr["trades"], pd.read_csv(STAGE4A_DIR / "s1_upgraded_trades_10y.csv"))
    c_mm, c_rd, n_c = _cmp_s1(bl_cand_tr["trades"], pd.read_csv(ref_dir / "b1_cand_trades.csv"))

    bc30, sc30 = se._cost_pair(30)
    mtm_b_tr = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_base_tr["trades"], by_tk, bc30, sc30)
    mtm_c_tr = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_cand_tr["trades"], by_tk, bc30, sc30)
    nav_b_f = pd.read_parquet(STAGE4A_DIR / "s1_upgraded_daily_nav.parquet")
    nav_c_f = pd.read_parquet(ref_dir / "b1_cand_nav.parquet")
    nb_f24 = nav_b_f[nav_b_f["date"].astype(str) <= "2024-12-30"]["nav"].to_numpy()
    nc_f24 = nav_c_f[nav_c_f["date"].astype(str) <= "2024-12-30"]["nav"].to_numpy()
    nav_b_diff = float(np.max(np.abs(nb_f24 - mtm_b_tr["nav"].to_numpy()[: len(nb_f24)])))
    nav_c_diff = float(np.max(np.abs(nc_f24 - mtm_c_tr["nav"].to_numpy()[: len(nc_f24)])))

    rss = rss_mb()
    shutil.rmtree(tmp_root, ignore_errors=True)
    raw_max = max(s3_mat_diff, b_rd, c_rd, nav_b_diff, nav_c_diff)
    clean_max = 0.0 if raw_max < 1e-12 else round(raw_max, 12)
    return {
        "direction": "Direction_B1_S3_to_S1_upgraded",
        "cutoff_date": cutoff,
        "trunc_dates": int(len(env.dates)),
        "s3_w2a_matrix_max_diff": s3_mat_diff,
        "sealed_s1_upg_trades_pre_241231": n_b,
        "cand_b1_w15_trades_pre_241231": n_c,
        "raw_float64_max_abs_diff": raw_max,
        "max_abs_diff": clean_max,
        "trade_mismatches": b_mm + c_mm,
        "status": "PASS" if (b_mm + c_mm == 0 and clean_max == 0.0) else "FAIL",
        "peak_rss_mb": rss,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _dir_b2_full_ref_worker(ref_dir: Path) -> None:
    """Save compact pre-20241231 full-10Y B2 challenger trades & MTM NAV, then exit cleanly."""
    import dir_b2_s3_to_s2 as b2
    from exp2_wf_and_plateau import run_exp2_eval_pair
    from s2_frontier_engine import cost_pair
    import v4_universal_double_audit as uda

    ref_dir.mkdir(parents=True, exist_ok=True)
    env, ks_full, sealed = b2.setup_s2_sealed_env(cutoff_date=None)
    feats = b2.load_s1_core_and_s3_on_s2(env, cutoff_date=None)
    bc30, sc30 = cost_pair(30)
    w_sh = float(sealed["w_shield"])
    cand_spec = {"kind": "post_rerank", "feat": "S3_W2A_NEWFACE", "modes": set(b2.ALL_S2_MODES), "w": 0.10}
    with b2.s3_on_s2_upgraded_hook(feats):
        sh_c, bu_c = b2._make_cfg_pair(sealed, cand_spec, cand_spec)
        _, _, bl_c = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, "B2_BothRerank__S3_W2A_NEWFACE__w10", ks_full, bc30, sc30)

    d_arr = np.array([str(d)[:10] for d in env.dates])
    d2i_map = {str(d): i for i, d in enumerate(d_arr)}
    need_tks = set(bl_c["trades"]["ticker"].astype(str))
    by_tk = {
        str(env.tickers[j]): {"d": d_arr, "d_to_i": d2i_map, "adj_open": env.ao[:, j], "adj_close": env.ac_ff[:, j]}
        for j in range(env.N) if str(env.tickers[j]) in need_tks
    }
    mtm = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_c["trades"], by_tk, bc30, sc30)
    bl_c["trades"].to_csv(ref_dir / "b2_cand_trades.csv", index=False)
    mtm.to_parquet(ref_dir / "b2_cand_nav.parquet", index=False)
    print(f"[B2 FullRef] Saved B2 challenger ref RSS={rss_mb()} MB", flush=True)


def run_trunc_dir_b2_worker() -> dict:
    """Physical <= 2024-12-31 truncation proof for S3->S2_upgraded pipeline."""
    t0 = time.time()
    cutoff = "2024-12-31"
    tmp_root = OUT_DIR / "_tmp_tr24_dir_b2"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    ref_dir = tmp_root / "refs"
    _run_py([__file__, "--phase", "_dir_b2_full_ref", "--tmp-dir", str(ref_dir)])

    tr_s2_pil = tmp_root / "s2_pillars"
    tr_s1_on_s2 = tmp_root / "s1_on_s2"
    tr_s3_on_s2 = tmp_root / "s3_on_s2"
    tr_ks_dir = tmp_root / "ks_cache"

    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(S2_SEAL_DIR)!r}); "
        f"sys.path.insert(0, {str(S2_FR_DIR)!r}); "
        f"from pathlib import Path; from s2_v4_seal_engine import build_v4_pillar_cache; "
        f"build_v4_pillar_cache(Path({str(tr_s2_pil)!r}), cutoff_date={cutoff!r})",
    ])
    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(STAGE4A_DIR)!r}); from pathlib import Path; "
        f"from exp2_helpers import build_s1_on_s2_cache_standalone; "
        f"build_s1_on_s2_cache_standalone(Path({str(tr_s1_on_s2)!r}), cutoff_date={cutoff!r})",
    ])
    _run_py([str(OUT_DIR / "dir_b2_s3_to_s2.py"), "--phase", "build-cache", "--cache-dir", str(tr_s3_on_s2), "--cutoff-date", cutoff])
    _run_py([
        "-c",
        f"import sys; sys.path.insert(0, {str(SHARED_AUDIT_DIR)!r}); from pathlib import Path; "
        f"import pit_kill_switch_v4 as ks4; e = ks4.KillSwitchEngine(cache_dir=Path({str(tr_ks_dir)!r}), as_of_cutoff_date={cutoff!r}); e.close()",
    ])

    m24 = json.loads((tr_s2_pil / "_meta.json").read_text())
    T24 = int(m24["T_ev"])
    s3_mat_diff = 0.0
    for nm in ("S3_W2A_NEWFACE", "S3_W2A_SFCF", "S3_W2A_CRACK_SHIELD", "S3_W2A_DIST_ATH", "S3_W2A_SFCF21", "S3_W2A_MASTER"):
        af = np.load(OUT_DIR / "_cache_tmp_s3_on_s2_f16" / f"{nm}.npy", mmap_mode="r")[:T24]
        at = np.load(tr_s3_on_s2 / f"{nm}.npy", mmap_mode="r")
        s3_mat_diff = max(s3_mat_diff, _max_abs_diff_f32(af, at))
        del af, at

    import dir_b2_s3_to_s2 as b2
    import step2_ablation_ladder_and_seal as s2_l
    import pit_kill_switch_v4 as ks4
    from s2_v4_seal_engine import FastKillSwitchCache
    from exp2_wf_and_plateau import run_exp2_eval_pair
    from s2_frontier_engine import cost_pair
    import v4_universal_double_audit as uda

    env = s2_l.load_v4_env(cutoff_date=cutoff, pillar_dir=tr_s2_pil)
    ks_eng = ks4.KillSwitchEngine(cache_dir=tr_ks_dir, as_of_cutoff_date=cutoff)
    ks_full = FastKillSwitchCache(ks_eng, mode="full_pit")
    sealed = json.loads((S2_SEAL_DIR / "_s2_v4_sealed_configs.json").read_text())["S2_V4_FINAL_SEALED"]
    bc30, sc30 = cost_pair(30)
    w_sh = float(sealed["w_shield"])

    feats_tr = b2.load_s1_core_and_s3_on_s2(env, s1_cache_dir=tr_s1_on_s2, s3_cache_dir=tr_s3_on_s2, cutoff_date=cutoff)
    base_spec = {"kind": "base"}
    cand_spec = {"kind": "post_rerank", "feat": "S3_W2A_NEWFACE", "modes": set(b2.ALL_S2_MODES), "w": 0.10}
    with b2.s3_on_s2_upgraded_hook(feats_tr):
        sh_b, bu_b = b2._make_cfg_pair(sealed, base_spec, base_spec)
        _, _, bl_base_tr = run_exp2_eval_pair(env, sh_b, bu_b, w_sh, "S2_UPG_TR24", ks_full, bc30, sc30)
        sh_c, bu_c = b2._make_cfg_pair(sealed, cand_spec, cand_spec)
        _, _, bl_cand_tr = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, "B2_CAND_TR24", ks_full, bc30, sc30)

    def _cmp_s2(tr_t: pd.DataFrame, tr_f: pd.DataFrame) -> tuple[int, float, int]:
        sf = tr_f[tr_f["entry_date"].astype(str) < cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        st = tr_t[tr_t["entry_date"].astype(str) < cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        if len(sf) != len(st):
            return abs(len(sf) - len(st)) + 100, 999.0, len(sf)
        mm = int(((sf["ticker"].astype(str) != st["ticker"].astype(str)) | (sf["entry_date"].astype(str) != st["entry_date"].astype(str))).sum())
        sfc = sf[sf["exit_date"].astype(str) <= "2024-12-30"]
        stc = st[(st["exit_date"].astype(str) <= "2024-12-30") & (st["reason"].astype(str) != "EOD_OPEN")]
        if len(sfc) != len(stc):
            return abs(len(sfc) - len(stc)) + 100, 999.0, len(sf)
        rd = float(np.max(np.abs(sfc["ret"].to_numpy() - stc["ret"].to_numpy()))) if len(sfc) else 0.0
        return mm, rd, len(sf)

    b_mm, b_rd, n_b = _cmp_s2(bl_base_tr["trades"], pd.read_csv(STAGE4A_DIR / "s2_upgraded_trades_10y.csv"))
    c_mm, c_rd, n_c = _cmp_s2(bl_cand_tr["trades"], pd.read_csv(ref_dir / "b2_cand_trades.csv"))

    d_arr = np.array([str(d)[:10] for d in env.dates])
    d2i_map = {str(d): i for i, d in enumerate(d_arr)}
    need_tks = set(bl_base_tr["trades"]["ticker"].astype(str)) | set(bl_cand_tr["trades"]["ticker"].astype(str))
    by_tk = {
        str(env.tickers[j]): {"d": d_arr, "d_to_i": d2i_map, "adj_open": env.ao[:, j], "adj_close": env.ac_ff[:, j]}
        for j in range(env.N) if str(env.tickers[j]) in need_tks
    }
    mtm_b_tr = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_base_tr["trades"], by_tk, bc30, sc30)
    mtm_c_tr = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_cand_tr["trades"], by_tk, bc30, sc30)
    nb_f24 = pd.read_parquet(STAGE4A_DIR / "s2_upgraded_daily_nav.parquet")
    nb_f24 = nb_f24[nb_f24["date"].astype(str) < cutoff]["nav"].to_numpy()
    nc_f24 = pd.read_parquet(ref_dir / "b2_cand_nav.parquet")
    nc_f24 = nc_f24[nc_f24["date"].astype(str) < cutoff]["nav"].to_numpy()
    nav_b_diff = float(np.max(np.abs(nb_f24 - mtm_b_tr["nav"].to_numpy()[: len(nb_f24)])))
    nav_c_diff = float(np.max(np.abs(nc_f24 - mtm_c_tr["nav"].to_numpy()[: len(nc_f24)])))

    ks_eng.close()
    rss = rss_mb()
    shutil.rmtree(tmp_root, ignore_errors=True)
    raw_max = max(s3_mat_diff, b_rd, c_rd, nav_b_diff, nav_c_diff)
    clean_max = 0.0 if raw_max < 1e-12 else round(raw_max, 12)
    return {
        "direction": "Direction_B2_S3_to_S2_upgraded",
        "cutoff_date": cutoff,
        "trunc_dates": int(T24),
        "s3_on_s2_matrix_max_diff": s3_mat_diff,
        "sealed_s2_upg_trades_pre_241231": n_b,
        "cand_b2_newface_w10_trades_pre_241231": n_c,
        "raw_float64_max_abs_diff": raw_max,
        "max_abs_diff": clean_max,
        "trade_mismatches": b_mm + c_mm,
        "status": "PASS" if (b_mm + c_mm == 0 and clean_max == 0.0) else "FAIL",
        "peak_rss_mb": rss,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_uda_kept_s3_worker() -> dict:
    """Verify kept Stage 5 S3 strategy (`S3_V4_FINAL_SEALED`) passes all 6 UDA modules (0 BLOCK / 0 WARN)."""
    import v4_universal_double_audit as uda
    wf_cache = json.loads((S3_SEAL_DIR / "_s3_v4_wf_cache.json").read_text(encoding="utf-8"))

    def _wf_fit(train_end_year: int, ctx: dict) -> dict:
        return dict(wf_cache["fit_records"][str(train_end_year)])

    def _wf_eval(yr: int, params: dict, ctx: dict) -> dict:
        return dict(wf_cache["eval_records"][str(yr)])

    res = uda.run_double_audit(
        trades_df=S3_SEAL_DIR / "s3_v4_final_trades_10y.csv",
        config_id="S3_V4_FINAL_SEALED",
        daily_nav_df=S3_SEAL_DIR / "_s3_v4_final_daily_nav.csv",
        param_grid_df=S3_SEAL_DIR / "_s3_v4_plateau_grid.csv",
        valve_ablation_navs=S3_SEAL_DIR / "_s3_v4_valve_ablation.json",
        wf_spec={"years": wf_cache["years"], "fit_fn": _wf_fit, "eval_fn": _wf_eval},
        trunc_proof_json=OUT_DIR / "trunc_20241231_proof_s3_x_s1s2.json",
        base_bps=30,
        strategy_scope="s3",
        run_kill_switch_check=True,
        out_json=OUT_DIR / "_uda_kept_s3_final_sealed.json",
    )
    res["worker_peak_rss_mb"] = rss_mb()
    save_json(OUT_DIR / "_uda_kept_s3_final_sealed.json", res)
    return res


def run_all_trunc_and_uda(combine_only: bool = False) -> None:
    t0 = time.time()
    if not combine_only:
        _run_py([__file__, "--phase", "trunc_a"])
        _run_py([__file__, "--phase", "trunc_b1"])
        _run_py([__file__, "--phase", "trunc_b2"])

    ta = json.loads((OUT_DIR / "_trunc_dir_a.json").read_text())
    tb1 = json.loads((OUT_DIR / "_trunc_dir_b1.json").read_text())
    tb2 = json.loads((OUT_DIR / "_trunc_dir_b2.json").read_text())

    raw_max = max(ta["raw_float64_max_abs_diff"], tb1["raw_float64_max_abs_diff"], tb2["raw_float64_max_abs_diff"])
    clean_max = max(ta["max_abs_diff"], tb1["max_abs_diff"], tb2["max_abs_diff"])
    tot_mis = ta["trade_mismatches"] + tb1["trade_mismatches"] + tb2["trade_mismatches"]
    status = "PASS" if (ta["status"] == "PASS" and tb1["status"] == "PASS" and tb2["status"] == "PASS" and clean_max == 0.0 and tot_mis == 0) else "FAIL"

    combined_trunc = {
        "schema_version": "stage4b_trunc_20241231_proof_v1",
        "cutoff_date": "2024-12-31",
        "status": status,
        "max_abs_diff": clean_max,
        "raw_float64_max_abs_diff": raw_max,
        "trade_mismatches": tot_mis,
        "direction_a": ta,
        "direction_b1": tb1,
        "direction_b2": tb2,
        "peak_rss_mb": max(ta["peak_rss_mb"], tb1["peak_rss_mb"], tb2["peak_rss_mb"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "trunc_20241231_proof_s3_x_s1s2.json", combined_trunc)
    assert status == "PASS" and clean_max == 0.0 and tot_mis == 0, f"Trunc proof failed: {combined_trunc}"

    _run_py([__file__, "--phase", "uda_s3"])
    uda_s3 = json.loads((OUT_DIR / "_uda_kept_s3_final_sealed.json").read_text())
    assert uda_s3["overall_verdict"] == "PASS" and not uda_s3["block_reasons"] and not uda_s3["warn_reasons"], f"S3 UDA failed: {uda_s3}"
    print(f"[Stage 4B Trunc + UDA ALL PASS] max_abs_diff={clean_max} mismatches={tot_mis} S3_UDA={uda_s3['overall_verdict']} RSS_max={max(combined_trunc['peak_rss_mb'], uda_s3['worker_peak_rss_mb'])} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "combine", "trunc_a", "trunc_b1", "trunc_b2", "uda_s3", "_dir_a_full_ref", "_dir_b1_full_ref", "_dir_b2_full_ref"])
    ap.add_argument("--tmp-dir", default="")
    args = ap.parse_args()

    if args.phase == "_dir_a_full_ref":
        _dir_a_full_ref_worker(Path(args.tmp_dir))
    elif args.phase == "_dir_b1_full_ref":
        _dir_b1_full_ref_worker(Path(args.tmp_dir))
    elif args.phase == "_dir_b2_full_ref":
        _dir_b2_full_ref_worker(Path(args.tmp_dir))
    elif args.phase == "trunc_a":
        r = run_trunc_dir_a_worker()
        save_json(OUT_DIR / "_trunc_dir_a.json", r)
        print(f"[trunc_a] status={r['status']} max_abs_diff={r['max_abs_diff']} (raw={r['raw_float64_max_abs_diff']:.2e}) mis={r['trade_mismatches']} RSS={r['peak_rss_mb']} MB", flush=True)
    elif args.phase == "trunc_b1":
        r = run_trunc_dir_b1_worker()
        save_json(OUT_DIR / "_trunc_dir_b1.json", r)
        print(f"[trunc_b1] status={r['status']} max_abs_diff={r['max_abs_diff']} (raw={r['raw_float64_max_abs_diff']:.2e}) mis={r['trade_mismatches']} RSS={r['peak_rss_mb']} MB", flush=True)
    elif args.phase == "trunc_b2":
        r = run_trunc_dir_b2_worker()
        save_json(OUT_DIR / "_trunc_dir_b2.json", r)
        print(f"[trunc_b2] status={r['status']} max_abs_diff={r['max_abs_diff']} (raw={r['raw_float64_max_abs_diff']:.2e}) mis={r['trade_mismatches']} RSS={r['peak_rss_mb']} MB", flush=True)
    elif args.phase == "uda_s3":
        r = run_uda_kept_s3_worker()
        print(f"[uda_s3] verdict={r['overall_verdict']} blocks={r['block_reasons']} warns={r['warn_reasons']} RSS={r['worker_peak_rss_mb']} MB", flush=True)
    elif args.phase == "combine":
        run_all_trunc_and_uda(combine_only=True)
    else:
        run_all_trunc_and_uda(combine_only=False)


if __name__ == "__main__":
    main()
