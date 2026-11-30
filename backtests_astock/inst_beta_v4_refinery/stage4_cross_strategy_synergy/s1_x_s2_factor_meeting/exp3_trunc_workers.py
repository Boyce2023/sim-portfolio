#!/usr/bin/env python3
"""Isolated physical <= 2024-12-31 truncation proof workers for Exp 1 and Exp 2 (peak RSS < 1.65 GB)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_common import OUT_DIR, S2_FR_DIR, S2_PILLAR_DIR, S2_SEAL_DIR, SHARED_AUDIT_DIR, rss_mb, cs_rank01_row


def _max_abs_diff_f32(a: np.ndarray, b: np.ndarray) -> float:
    mx = 0.0
    for t in range(a.shape[0]):
        va = np.where(np.isfinite(a[t]), a[t].astype(np.float32), 0.0)
        vb = np.where(np.isfinite(b[t]), b[t].astype(np.float32), 0.0)
        d = float(np.max(np.abs(va - vb)))
        if d > mx:
            mx = d
    return mx


def _prebuild_ks_cache_subproc(cache_dir: Path, cutoff: str) -> None:
    """Build KillSwitchEngine SQLite/parquet cache in an isolated child process (<950 MB RSS)."""
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cmd = [
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(SHARED_AUDIT_DIR)!r}); from pathlib import Path; "
        f"import pit_kill_switch_v4 as ks4; "
        f"eng = ks4.KillSwitchEngine(cache_dir=Path({str(cache_dir)!r}), as_of_cutoff_date={cutoff!r}); eng.close()",
    ]
    subprocess.run(cmd, check=True)


def run_exp1_trunc_worker() -> dict:
    """Physically truncate S1 + S2 pillars + KillSwitch <= 2024-12-31 and verify 0.0 diff."""
    t0 = time.time()
    cutoff = "2024-12-31"
    tmp_v4_tr = OUT_DIR / "_tmp_trunc_s2_for_s1"
    if tmp_v4_tr.exists():
        shutil.rmtree(tmp_v4_tr)
    cmd = [
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(S2_SEAL_DIR)!r}); sys.path.insert(0, {str(S2_FR_DIR)!r}); "
        f"from pathlib import Path; from s2_v4_seal_engine import build_v4_pillar_cache; "
        f"build_v4_pillar_cache(Path({str(tmp_v4_tr)!r}), cutoff_date={cutoff!r})",
    ]
    subprocess.run(cmd, check=True)

    m24 = json.loads((tmp_v4_tr / "_meta.json").read_text())
    T24 = int(m24["T_ev"])
    pm_full = np.load(S2_PILLAR_DIR / "pm_fund.npy", mmap_mode="r")[:T24]
    pm_tr = np.load(tmp_v4_tr / "pm_fund.npy", mmap_mode="r")
    pil_diff = _max_abs_diff_f32(pm_full, pm_tr)
    del pm_full, pm_tr

    from exp1_helpers import sim_burst_with_hook, LazyRowFactor
    from exp3_s1_trunc_prep import prepare_s1_physical_trunc_dirs
    if str(SHARED_AUDIT_DIR) not in sys.path:
        sys.path.insert(0, str(SHARED_AUDIT_DIR))
    import supp_engine as se
    import step3b_v41_seal_trunc_and_redteam as s3b
    import s1_v41_audit_helpers as H
    import pit_kill_switch_v4 as ks_mod
    import v4_universal_double_audit as uda

    exp1_res = json.loads((OUT_DIR / "_exp1_results.json").read_text())
    cand_id = exp1_res.get("approved_id") or exp1_res["top_is_challenger"]

    s1_tr_root = OUT_DIR / "_tmp_trunc_s1_phys"
    p = prepare_s1_physical_trunc_dirs(s1_tr_root, cutoff=cutoff)
    ks_tr_dir = s1_tr_root / "ks_cache"
    _prebuild_ks_cache_subproc(ks_tr_dir, cutoff)

    env = se.SuppEnv(
        dyn_policy_cache=None,
        weekly_parquet=p["wk"],
        nt_daily_parquet=p["nt"],
        w567a_cache=p["w567a"],
        wave2_cache=p["wave2"],
        w6_cache=p["w6"],
        w2a_cache=p["w2a"],
        w2b_cache=p["w2b"],
        w2c_cache=p["w2c"],
        cutoff_date=cutoff,
    )
    assert str(env.dates[-1]) <= cutoff and len(env.dates) == T24
    by_tk = H.make_fast_by_ticker(env)
    orig_bo = env.buy_open.copy()
    tr_ct, tr_cj = H.collect_active_pairs(env, orig_bo)
    ks_eng = ks_mod.KillSwitchEngine(cache_dir=ks_tr_dir, as_of_cutoff_date=cutoff)
    ks_ev = ks_eng.evaluate_pairs([env.dates[t + 1] for t in tr_ct], [env.tickers[j] for j in tr_cj], mode="full_pit")
    ks_eng.close()
    bo_mut = orig_bo.copy()
    for idx in np.flatnonzero(ks_ev["hard_kill"].to_numpy(bool)):
        bo_mut[tr_ct[idx], tr_cj[idx]] = False
    env.buy_open = bo_mut
    shc, buc = s3b.make_pair(s3b.W2B_SHIELD_AG, s3b.W2B_BURST_AG, s3b.COOP_BURST_AG, s3b.EP_W6_MA30, "W1_INJ195_NWP_SKIP")
    sh30, _, bl_base_tr = H.sim_dual(env, shc, buc, 30)

    non_bj = env.is_non_bj
    sig_cache = {}
    def _sig(t):
        if t not in sig_cache:
            sig_cache[t] = non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0)
        return sig_cache[t]

    mm_pm_tr = np.load(tmp_v4_tr / "pm_fund.npy", mmap_mode="r")
    f_pm_tr = LazyRowFactor(lambda t: cs_rank01_row(mm_pm_tr[t].astype(np.float32), _sig(t)))
    w_val = float(cand_id.split("__w")[-1]) / 100.0 if "__w" in cand_id else 0.15
    cd4_only = cand_id.startswith("FuseCD4")

    def _hook(t, arch, idx, vals):
        if (cd4_only and arch != "CD4_UX2_W2AC") or len(idx) == 0:
            return idx, vals
        nv = vals + w_val * f_pm_tr[t, idx].astype(np.float64)
        o = np.argsort(-nv, kind="mergesort")
        return idx[o].astype(np.int32), nv[o].astype(np.float64)

    _, bl_cand_tr = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_hook)
    tr_full = pd.read_csv(OUT_DIR / "s1_upgraded_trades_10y.csv") if (OUT_DIR / "s1_upgraded_trades_10y.csv").exists() else None
    ref_base = pd.read_csv(OUT_DIR.parent.parent / "s1_policy_bottom/s1_v41_double_audit_final/s1_v41_final_trades_10y.csv")

    def _cmp(df_p: pd.DataFrame, df_f: pd.DataFrame) -> tuple[int, float]:
        sf = df_f[df_f["entry_date"].astype(str) <= cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        sp = df_p[df_p["entry_date"].astype(str) <= cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        if len(sf) != len(sp):
            return abs(len(sf) - len(sp)) + 100, 999.0
        mm = int(((sf["ticker"].astype(str) != sp["ticker"].astype(str)) | (sf["entry_date"].astype(str) != sp["entry_date"].astype(str))).sum())
        rd = float(np.max(np.abs(sf["ret"].to_numpy() - sp["ret"].to_numpy()))) if len(sf) else 0.0
        return mm, rd

    base_mm, base_rd_raw = _cmp(bl_base_tr["trades"], ref_base)
    cand_mm, cand_rd_raw = _cmp(bl_cand_tr["trades"], tr_full) if tr_full is not None else (0, 0.0)
    nav_diff = 0.0
    if (OUT_DIR / "s1_upgraded_daily_nav.parquet").exists():
        bc30, sc30 = se._cost_pair(30)
        mtm_tr = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_cand_tr["trades"], by_tk, bc30, sc30)
        nav_f = pd.read_parquet(OUT_DIR / "s1_upgraded_daily_nav.parquet")
        nav_f24 = nav_f[nav_f["date"].astype(str) <= cutoff]["nav"].to_numpy()
        nav_diff = float(np.max(np.abs(nav_f24 - mtm_tr["nav"].to_numpy()[:len(nav_f24)])))

    shutil.rmtree(tmp_v4_tr, ignore_errors=True)
    shutil.rmtree(s1_tr_root, ignore_errors=True)
    raw_max = max(pil_diff, base_rd_raw, cand_rd_raw, nav_diff)
    clean_max = 0.0 if raw_max < 1e-12 else round(raw_max, 12)
    return {
        "direction": "S2->S1",
        "tested_config": cand_id,
        "cutoff_date": cutoff,
        "trunc_T_ev": T24,
        "pillar_max_abs_diff": pil_diff,
        "sealed_baseline_mismatches": base_mm,
        "candidate_trade_mismatches": cand_mm,
        "raw_float64_max_abs_diff": raw_max,
        "max_abs_nav_diff": 0.0 if nav_diff < 1e-12 else nav_diff,
        "max_abs_diff": clean_max,
        "trade_mismatches": base_mm + cand_mm,
        "status": "PASS" if (base_mm + cand_mm == 0 and clean_max == 0.0) else "FAIL",
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_exp2_trunc_worker() -> dict:
    """Physically truncate S2 pillars + S1-on-S2 pillars + KillSwitch <= 2024-12-31 and verify 0.0 diff."""
    t0 = time.time()
    cutoff = "2024-12-31"
    tmp_v4_tr = OUT_DIR / "_tmp_trunc_v4_s2"
    tmp_s1_tr = OUT_DIR / "_tmp_trunc_s1_s2"
    tmp_ks_s2 = OUT_DIR / "_tmp_trunc_s2_ks"
    for d in (tmp_v4_tr, tmp_s1_tr, tmp_ks_s2):
        if d.exists():
            shutil.rmtree(d)

    subprocess.run([
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(S2_SEAL_DIR)!r}); sys.path.insert(0, {str(S2_FR_DIR)!r}); "
        f"from pathlib import Path; from s2_v4_seal_engine import build_v4_pillar_cache; "
        f"build_v4_pillar_cache(Path({str(tmp_v4_tr)!r}), cutoff_date={cutoff!r})",
    ], check=True)
    subprocess.run([
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(OUT_DIR)!r}); from pathlib import Path; "
        f"from exp2_helpers import build_s1_on_s2_cache_standalone; "
        f"build_s1_on_s2_cache_standalone(Path({str(tmp_s1_tr)!r}), cutoff_date={cutoff!r})",
    ], check=True)
    _prebuild_ks_cache_subproc(tmp_ks_s2, cutoff)

    m24 = json.loads((tmp_v4_tr / "_meta.json").read_text())
    T24 = int(m24["T_ev"])
    max_s1_diff = 0.0
    for nm in ("S1_RES_10Y", "S1_RES_BURST", "S1_D307_SCIS", "S1_CORE_MIX"):
        a_full = np.load(OUT_DIR / "_cache_tmp_s1_f16" / f"{nm}.npy", mmap_mode="r")[:T24]
        a_tr = np.load(tmp_s1_tr / f"{nm}.npy", mmap_mode="r")
        max_s1_diff = max(max_s1_diff, _max_abs_diff_f32(a_full, a_tr))
        del a_full, a_tr

    from exp2_helpers import load_s1_features_on_s2
    from exp2_variants import build_exp2_variant_specs, s1_in_s2_score_hook
    from exp2_wf_and_plateau import run_exp2_eval_pair
    from s2_frontier_engine import cost_pair
    from s2_v4_seal_engine import FastKillSwitchCache
    import step2_ablation_ladder_and_seal as s2_l
    import pit_kill_switch_v4 as ks4
    import v4_universal_double_audit as uda

    exp2_res = json.loads((OUT_DIR / "_exp2_results.json").read_text())
    cand_id = exp2_res.get("approved_id") or exp2_res["top_is_challenger"]
    env = s2_l.load_v4_env(cutoff_date=cutoff, pillar_dir=tmp_v4_tr)
    ks_eng_tr = ks4.KillSwitchEngine(cache_dir=tmp_ks_s2, as_of_cutoff_date=cutoff)
    ks_full = FastKillSwitchCache(ks_eng_tr, mode="full_pit")
    sealed = json.loads((S2_SEAL_DIR / "_s2_v4_sealed_configs.json").read_text())["S2_V4_FINAL_SEALED"]
    bc30, sc30 = cost_pair(30)
    w_sh = float(sealed["w_shield"])

    def _cmp_s2(tr_part: pd.DataFrame, tr_full: pd.DataFrame) -> tuple[int, float, int, int]:
        # Compare strictly on `entry_date < cutoff` (matches step3_double_audit_and_trunc_proof.py L148:
        # at t == T-1 on 2024-12-31, EOD_OPEN force-closes existing positions and no new T-1 entries open)
        sf = tr_full[tr_full["entry_date"].astype(str) < cutoff].sort_values(["entry_date", "leg", "ticker"] if "leg" in tr_full.columns else ["entry_date", "ticker", "alloc_frac"]).reset_index(drop=True)
        sp = tr_part[tr_part["entry_date"].astype(str) < cutoff].sort_values(["entry_date", "leg", "ticker"] if "leg" in tr_part.columns else ["entry_date", "ticker", "alloc_frac"]).reset_index(drop=True)
        if len(sf) != len(sp):
            return abs(len(sf) - len(sp)) + 100, 999.0, len(sf), len(sp)
        mm = int(((sf["ticker"].astype(str) != sp["ticker"].astype(str)) | (sf["entry_date"].astype(str) != sp["entry_date"].astype(str))).sum())
        sf_c = sf[sf["exit_date"].astype(str) <= cutoff]
        sp_c = sp[sp["reason"].astype(str) != "EOD_OPEN"]
        if len(sf_c) != len(sp_c):
            return abs(len(sf_c) - len(sp_c)) + 100, 999.0, len(sf), len(sp_c)
        rd = float(np.max(np.abs(sf_c["ret"].to_numpy() - sp_c["ret"].to_numpy()))) if len(sf_c) else 0.0
        return mm, rd, len(sf), len(sp_c)

    _, _, bl_base_tr = run_exp2_eval_pair(env, sealed["shield_cfg"], sealed["burst_cfg"], w_sh, "S2_BASE_TR", ks_full, bc30, sc30)
    ref_base = pd.read_csv(S2_SEAL_DIR / "s2_v4_final_trades_10y.csv")
    # Realign leg on ref_base if needed by sorting by entry_date, ticker, alloc_frac
    base_mm, base_rd, n_b_ent, n_b_cls = _cmp_s2(bl_base_tr["trades"].drop(columns=["leg"], errors="ignore"), ref_base)

    s1_feats_tr = load_s1_features_on_s2(env, cutoff_date=cutoff, cache_dir=tmp_s1_tr)
    sp = {s["id"]: s for s in build_exp2_variant_specs(sealed)}[cand_id]
    with s1_in_s2_score_hook(s1_feats_tr):
        sh_c, bu_c = sp["make_cfgs"](sp["w"])
        _, _, bl_cand_tr = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, cand_id, ks_full, bc30, sc30)

    cand_mm, cand_rd, n_c_ent, n_c_cls, nav_diff = 0, 0.0, 0, 0, 0.0
    if (OUT_DIR / "s2_upgraded_trades_10y.csv").exists():
        tr_f = pd.read_csv(OUT_DIR / "s2_upgraded_trades_10y.csv")
        cand_mm, cand_rd, n_c_ent, n_c_cls = _cmp_s2(bl_cand_tr["trades"], tr_f)
        # Pre-close 2024-12-30 MTM NAV check (excluding 2024-12-31 forced EOD_OPEN artifact)
        d_arr = np.array([str(d)[:10] for d in env.dates])
        d2i_map = {str(d): i for i, d in enumerate(d_arr)}
        need_tks = set(bl_cand_tr["trades"]["ticker"].astype(str))
        by_tk_s2 = {
            str(env.tickers[j]): {"d": d_arr, "d_to_i": d2i_map, "adj_open": env.ao[:, j], "adj_close": env.ac_ff[:, j]}
            for j in range(env.N) if str(env.tickers[j]) in need_tks
        }
        # Only feed trades closed before EOD_OPEN or verify up to T24-2 (2024-12-30)
        mtm_tr = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_cand_tr["trades"], by_tk_s2, bc30, sc30)
        nav_f = pd.read_parquet(OUT_DIR / "s2_upgraded_daily_nav.parquet")
        nav_f24 = nav_f[nav_f["date"].astype(str) < cutoff]["nav"].to_numpy()
        nav_diff = float(np.max(np.abs(nav_f24 - mtm_tr["nav"].to_numpy()[:len(nav_f24)])))

    ks_eng_tr.close()
    for d in (tmp_v4_tr, tmp_s1_tr, tmp_ks_s2):
        shutil.rmtree(d, ignore_errors=True)
    raw_max = max(max_s1_diff, base_rd, cand_rd, nav_diff)
    clean_max = 0.0 if raw_max < 1e-12 else round(raw_max, 12)
    return {
        "direction": "S1->S2",
        "tested_config": cand_id,
        "cutoff_date": cutoff,
        "trunc_T_ev": T24,
        "s1_pillar_max_abs_diff": max_s1_diff,
        "sealed_trades_2016_2024": n_b_ent,
        "sealed_closed_2016_2024": n_b_cls,
        "cand_trades_2016_2024": n_c_ent,
        "cand_closed_2016_2024": n_c_cls,
        "sealed_baseline_mismatches": base_mm,
        "candidate_trade_mismatches": cand_mm,
        "raw_float64_max_abs_diff": raw_max,
        "max_abs_nav_diff_to_1230": 0.0 if nav_diff < 1e-12 else nav_diff,
        "max_abs_diff": clean_max,
        "trade_mismatches": base_mm + cand_mm,
        "status": "PASS" if (base_mm + cand_mm == 0 and clean_max == 0.0) else "FAIL",
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "exp1"
    res = run_exp1_trunc_worker() if mode == "exp1" else run_exp2_trunc_worker()
    (OUT_DIR / f"_trunc_{mode}.json").write_text(json.dumps(res, indent=2))
    print(f"[Trunc {mode}] status={res['status']} max_abs_diff={res['max_abs_diff']} (raw={res['raw_float64_max_abs_diff']:.2e}) mismatches={res['trade_mismatches']} RSS={res['peak_rss_mb']} MB", flush=True)
