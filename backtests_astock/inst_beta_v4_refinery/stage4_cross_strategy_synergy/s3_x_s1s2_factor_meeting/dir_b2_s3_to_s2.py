#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Direction B2 (S3_W2A_Neutral -> S2_upgraded = C4_GlobalPolPulse__w30) isolated experiment runner.
Precomputes float16 causal S3 features in clean subprocess (<1.3 GB), then mmaps in S2 process (<1.75 GB).
Strictly IS 2016-2023 locked selection (max_t=2023-12-31), +/-20% plateau, true expanding WF 2019->2026.
ZERO akshare/yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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
import copy
import gc
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_common_s3 import (
    OUT_DIR,
    S1_ON_S2_CACHE,
    S2_FR_DIR,
    S2_SEAL_DIR,
    S3_B1_B2_FACTOR_DEFS,
    S3_W2A_CACHE,
    SHARED_AUDIT_DIR,
    STAGE4A_DIR,
    W1B_POL_PQ,
    cs_rank01_row,
    rss_mb,
    save_json,
)

for _p in (str(S2_SEAL_DIR), str(S2_FR_DIR), str(STAGE4A_DIR), str(SHARED_AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s2_v4_seal_engine as se2  # noqa: E402
from s2_frontier_env import S2FrontierEnv  # noqa: E402
from s2_frontier_engine import cost_pair, summarize_is_only, summarize_window  # noqa: E402
from exp2_helpers import setup_s2_sealed_env  # noqa: E402
from exp2_wf_and_plateau import compute_non_tmt_pct, extract_s2_year_metrics, run_exp2_eval_pair  # noqa: E402
import v4_universal_double_audit as uda  # noqa: E402

WEIGHT_GRID_B2 = (0.10, 0.15, 0.20)
ALL_S2_MODES = ("MODE_1_UNIPOLAR", "MODE_2A_BULL", "MODE_3_PHARMA", "MODE_3_CONS", "MODE_3_DIV")


def build_s3_on_s2_cache_standalone(
    cache_dir: Path,
    s3_w2a_dir: Path = S3_W2A_CACHE,
    cutoff_date: str | None = None,
) -> None:
    """Build float16 S3 W2A factor caches in clean child process (<1.35 GB RSS), code-aligned."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = S2FrontierEnv(cutoff_date=cutoff_date, load_w1a=False, load_pm=False, load_pillars=False)
    T, N = env.T, env.N
    sig_liq = env.sig_liq

    s3_meta = json.loads((s3_w2a_dir / "_meta.json").read_text())
    s3_cmap = {str(c).zfill(6): j for j, c in enumerate(s3_meta["codes"])}
    cidx = np.array([s3_cmap.get(str(c).zfill(6), -1) for c in env.codes], dtype=np.int32)
    vmask = cidx >= 0

    del env.ao, env.ac_ff, env.fmv, env.pe, env.r5, env.r20, env.ab10, env.ab20, env.buy_ok, env.sell_ok, env.sw1, env.sw2, env.sw3, env
    gc.collect()

    needed_raw = sorted({fn for items in S3_B1_B2_FACTOR_DEFS.values() for fn, _ in items})
    raw_f16: dict[str, np.ndarray] = {}
    for fn in needed_raw:
        src = np.load(s3_w2a_dir / f"{fn}.npy")
        t_lim = min(T, src.shape[0])
        arr = np.zeros((T, N), dtype=np.float16)
        for t in range(t_lim):
            row = np.full(N, np.nan, dtype=np.float32)
            row[vmask] = src[t, cidx[vmask]].astype(np.float32)
            arr[t] = cs_rank01_row(row, sig_liq[t]).astype(np.float16)
        del src
        gc.collect()
        raw_f16[fn] = arr

    for comp_name, items in S3_B1_B2_FACTOR_DEFS.items():
        if len(items) == 1:
            np.save(cache_dir / f"{comp_name}.npy", raw_f16[items[0][0]])
        else:
            out = np.zeros((T, N), dtype=np.float16)
            for t in range(min(T, 2647)):
                acc = np.zeros(N, dtype=np.float32)
                for fn_i, wt_i in items:
                    acc += np.float32(wt_i) * raw_f16[fn_i][t].astype(np.float32)
                out[t] = cs_rank01_row(acc, sig_liq[t]).astype(np.float16)
            np.save(cache_dir / f"{comp_name}.npy", out)
            del out
            gc.collect()

    del raw_f16
    gc.collect()
    (cache_dir / "_meta.json").write_text(json.dumps({"T": T, "N": N, "cutoff": cutoff_date, "peak_rss_mb": rss_mb()}))
    print(f"[S3onS2Cache] Built {cache_dir.name} T={T} N={N} RSS={rss_mb()} MB", flush=True)


def ensure_s3_on_s2_cache(cache_dir: Path, cutoff_date: str | None = None) -> None:
    req = [cache_dir / f"{nm}.npy" for nm in S3_B1_B2_FACTOR_DEFS]
    if all(p.exists() for p in req) and (cache_dir / "_meta.json").exists():
        return
    cmd = [
        "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
        "--phase", "build-cache", "--cache-dir", str(cache_dir),
    ]
    if cutoff_date:
        cmd.extend(["--cutoff-date", cutoff_date])
    subprocess.run(cmd, check=True)


def load_s1_core_and_s3_on_s2(
    env,
    s1_cache_dir: Path = S1_ON_S2_CACHE,
    s3_cache_dir: Path | None = None,
    cutoff_date: str | None = None,
) -> dict:
    """Memory-map ONLY S1_CORE_MIX + W1B pol_win20 + S3 float16 arrays (minimizing RSS < 1.7 GB)."""
    cdir = s3_cache_dir or (OUT_DIR / "_cache_tmp_s3_on_s2_f16")
    ensure_s3_on_s2_cache(cdir, cutoff_date=cutoff_date)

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
    pol_win20 = pd.Series(pol_d0.astype(np.int8)).rolling(20, min_periods=1).max().to_numpy(bool)

    feats = {
        "S1_CORE_MIX": np.load(s1_cache_dir / "S1_CORE_MIX.npy", mmap_mode="r"),
        "pol_win20": pol_win20,
    }
    for nm in S3_B1_B2_FACTOR_DEFS:
        feats[nm] = np.load(cdir / f"{nm}.npy", mmap_mode="r")
    return feats


@contextmanager
def s3_on_s2_upgraded_hook(feats: dict):
    """
    Reproduce exact S2_upgraded (`C4_GlobalPolPulse__w30`), then optionally inject S3 W2A factor:
      - kind == 'base': pure C4_GlobalPolPulse__w30
      - kind == 'pre_gate': adds `w_s3 * s3_arr` before applying `score_min`
      - kind == 'post_rerank': applies `score_min` cleanly at S2_upgraded level, then reranks with `+ w_s3 * s3_arr`
    """
    orig_score = se2._score_v4_candidates
    s1_core = feats["S1_CORE_MIX"]
    pol_w20 = feats["pol_win20"]

    def _wrapped(env, t_sig: int, t_cur: int, mode: str, cands: np.ndarray, cfg: dict):
        spec = cfg.get("_s3_spec")
        if spec is None or mode not in ALL_S2_MODES or len(cands) == 0 or t_sig >= 2647:
            return orig_score(env, t_sig, t_cur, mode, cands, cfg)

        mode_key = {
            "MODE_1_UNIPOLAR": "m1",
            "MODE_2A_BULL": "m2a",
            "MODE_3_PHARMA": "m3",
            "MODE_3_CONS": "m3",
            "MODE_3_DIV": "m3",
        }[mode]
        orig_sc_min = float(cfg.get(mode_key, {}).get("score_min", 0.7))
        shadow = cfg.get("_shadow_cfg")
        if shadow is None:
            shadow = {k: (dict(v) if k in ("m1", "m2a", "m2b", "mtmt", "m3") and isinstance(v, dict) else v) for k, v in cfg.items() if k != "_s3_spec"}
            for mk in ("m1", "m2a", "m2b", "mtmt", "m3"):
                if mk in shadow and isinstance(shadow[mk], dict):
                    shadow[mk]["score_min"] = -999.0
            cfg["_shadow_cfg"] = shadow

        cand_j, raw_sc = orig_score(env, t_sig, t_cur, mode, cands, shadow)
        if len(cand_j) == 0:
            return cand_j, raw_sc

        w_s1 = 0.30 if bool(pol_w20[t_sig]) else 0.0
        sc_upg = raw_sc + w_s1 * s1_core[t_sig, cand_j].astype(np.float64)

        kind = spec["kind"]
        if kind == "base":
            keep = sc_upg >= orig_sc_min
            if not np.any(keep):
                return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
            kj, ks = cand_j[keep], sc_upg[keep]
            ord_i = np.argsort(-ks, kind="mergesort")
            return kj[ord_i].astype(np.int32), ks[ord_i].astype(np.float64)

        s3_arr = feats[spec["feat"]]
        w_s3 = float(spec["w"])
        if kind == "pre_gate" and mode in spec["modes"]:
            new_sc = sc_upg + w_s3 * s3_arr[t_sig, cand_j].astype(np.float64)
            keep = new_sc >= orig_sc_min
            if not np.any(keep):
                return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
            kj, ks = cand_j[keep], new_sc[keep]
            ord_i = np.argsort(-ks, kind="mergesort")
            return kj[ord_i].astype(np.int32), ks[ord_i].astype(np.float64)

        # post_rerank (or mode excluded)
        keep = sc_upg >= orig_sc_min
        if not np.any(keep):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        kj, ks = cand_j[keep], sc_upg[keep]
        if kind == "post_rerank" and mode in spec["modes"] and len(kj) > 1:
            ks = ks + w_s3 * s3_arr[t_sig, kj].astype(np.float64)
        ord_i = np.argsort(-ks, kind="mergesort")
        return kj[ord_i].astype(np.int32), ks[ord_i].astype(np.float64)

    se2._score_v4_candidates = _wrapped
    try:
        yield
    finally:
        se2._score_v4_candidates = orig_score


def _make_cfg_pair(sealed: dict, sh_spec: dict | None, bu_spec: dict | None):
    sh = copy.deepcopy(sealed["shield_cfg"])
    bu = copy.deepcopy(sealed["burst_cfg"])
    if sh_spec is not None:
        sh["_s3_spec"] = sh_spec
    if bu_spec is not None:
        bu["_s3_spec"] = bu_spec
    return sh, bu


def _extract_row(cid: str, family: str, st30: dict, st80: dict | None, tr_df: pd.DataFrame, env, status: str, note: str = "") -> dict:
    f10, is16, o24, o25 = st30["Full_10Y"], st30["IS_16_23"], st30["OOS_24_26"], st30["OOS_25_26"]
    y_pos, y_tot = extract_s2_year_metrics(st30)
    non_tmt = compute_non_tmt_pct(tr_df, env)
    return {
        "direction": "S3->S2_upgraded",
        "target": "S2_GlobalPolPulse_Upgraded",
        "config_id": cid,
        "family": family,
        "is_locked": True,
        "status": status,
        "n_trades": f10["n"],
        "ret_10y_pct": f10["ret"],
        "excess_10y_pct": f10["excess"],
        "wr_10y_pct": f10["wr"],
        "mdd_10y_pct": f10["mdd"],
        "ex_top2_10y_pct": f10["ex2"],
        "ret_80bps_10y_pct": st80["Full_10Y"]["ret"] if st80 else None,
        "is1623_ret_pct": is16["ret"],
        "is1623_wr_pct": is16["wr"],
        "oos2426_ret_pct": o24["ret"],
        "oos2426_excess_pct": o24["excess"],
        "oos2426_wr_pct": o24["wr"],
        "oos2526_ret_pct": o25["ret"],
        "oos2526_excess_pct": o25["excess"],
        "csi300_beat_yrs": f"{y_pos}/{y_tot}",
        "non_tmt_pct": non_tmt,
        "note": note,
    }


def run_b2_experiments() -> dict:
    t0 = time.time()
    # Build S3 float16 cache FIRST in clean subprocess BEFORE loading S2FrontierEnv
    cdir = OUT_DIR / "_cache_tmp_s3_on_s2_f16"
    ensure_s3_on_s2_cache(cdir, cutoff_date=None)

    env, ks_full, sealed = setup_s2_sealed_env(cutoff_date=None)
    feats = load_s1_core_and_s3_on_s2(env, s3_cache_dir=cdir, cutoff_date=None)
    print(f"[B2] S2 env + S1/S3 mmap ready RSS={rss_mb()} MB", flush=True)

    bc30, sc30 = cost_pair(30)
    bc80, sc80 = cost_pair(80)
    w_sh = float(sealed["w_shield"])

    # 1. Exact baseline reproduction of S2_upgraded (`C4_GlobalPolPulse__w30` = +4,122.7%)
    base_spec = {"kind": "base", "feat": "NONE", "w": 0.0, "modes": ALL_S2_MODES}
    with s3_on_s2_upgraded_hook(feats):
        sh_b, bu_b = _make_cfg_pair(sealed, base_spec, base_spec)
        st30_base, st80_base, bl30_base = run_exp2_eval_pair(env, sh_b, bu_b, w_sh, "C4_GlobalPolPulse__w30", ks_full, bc30, sc30, bc80, sc80)

    ref_s2_upg = pd.read_csv(STAGE4A_DIR / "s2_upgraded_trades_10y.csv")
    exact_match = (
        len(bl30_base["trades"]) == len(ref_s2_upg)
        and bl30_base["trades"]["ticker"].astype(str).tolist() == ref_s2_upg["ticker"].astype(str).tolist()
        and bl30_base["trades"]["entry_date"].astype(str).tolist() == ref_s2_upg["entry_date"].astype(str).tolist()
        and float(np.max(np.abs(bl30_base["trades"]["ret"].to_numpy() - ref_s2_upg["ret"].to_numpy()))) < 1e-12
    )
    print(
        f"[B2] S2_upgraded repro exact={exact_match} 10Y={st30_base['Full_10Y']['ret']}% "
        f"IS={st30_base['IS_16_23']['ret']}% OOS24={st30_base['OOS_24_26']['ret']}% "
        f"MDD={st30_base['Full_10Y']['mdd']}%",
        flush=True,
    )

    # 2. Strictly IS-locked sweep (max_t = t_is_end = 2023-12-31)
    dates_s = np.array([str(d)[:10] for d in env.dates])
    t_is_end = int(np.flatnonzero(dates_s <= "2023-12-31")[-1])

    specs = []
    for fn in ("S3_W2A_NEWFACE", "S3_W2A_SFCF", "S3_W2A_CRACK_SHIELD", "S3_W2A_DIST_ATH", "S3_W2A_SFCF21", "S3_W2A_MASTER"):
        for kind, scope_lbl, use_sh in (
            ("pre_gate", "BothPre", True),
            ("post_rerank", "BothRerank", True),
            ("pre_gate", "BurstPre", False),
        ):
            fam = f"B2_{scope_lbl}__{fn}"
            for w in WEIGHT_GRID_B2:
                sh_sp = {"kind": kind, "feat": fn, "w": w, "modes": ALL_S2_MODES} if use_sh else base_spec
                bu_sp = {"kind": kind, "feat": fn, "w": w, "modes": ALL_S2_MODES}
                specs.append({"id": f"{fam}__w{int(w*100)}", "family": fam, "feat": fn, "w": w, "sh_sp": sh_sp, "bu_sp": bu_sp})

    is_records = []
    with s3_on_s2_upgraded_hook(feats):
        sh_is_base = se2.simulate_s2_v4(env, sh_b, bc30, sc30, ks_cache=ks_full, max_t=t_is_end)
        for idx_sp, sp in enumerate(specs):
            sh_c, bu_c = _make_cfg_pair(sealed, sp["sh_sp"], sp["bu_sp"])
            sh_sim = sh_is_base if sp["sh_sp"] is base_spec else se2.simulate_s2_v4(env, sh_c, bc30, sc30, ks_cache=ks_full, max_t=t_is_end)
            bu_sim = se2.simulate_s2_v4(env, bu_c, bc30, sc30, ks_cache=ks_full, max_t=t_is_end)
            bl_is = se2.build_dual_rail_blend(sh_sim, bu_sim, w_sh, sp["id"])
            st_is = summarize_is_only(env, bl_is, bc30, sc30)
            mis = st_is["IS_16_23"]
            is_yrs = st_is.get("years", {})
            is_pos = sum(1 for v in is_yrs.values() if (v.get("excess") or 0.0) > 0.0)
            non_tmt_is = compute_non_tmt_pct(bl_is["trades"], env)
            is_records.append({
                "id": sp["id"], "family": sp["family"], "feat": sp["feat"], "w": sp["w"],
                "is_ret": mis["ret"], "is_excess": mis["excess"], "is_wr": mis["wr"],
                "is_mdd": mis["mdd"], "is_ex2": mis["ex2"], "is_yr_pos": is_pos, "non_tmt_is": non_tmt_is,
            })
            if idx_sp % 15 == 14:
                gc.collect()
        del sh_is_base
        gc.collect()

    df_is = pd.DataFrame(is_records)
    spec_map = {s["id"]: s for s in specs}
    fam_winners = []
    for fam, grp in df_is.groupby("family", sort=False):
        elig = grp[(grp["is_yr_pos"] == 8) & (grp["non_tmt_is"] >= 75.0) & (grp["is_wr"] >= 59.0)]
        if len(elig) == 0:
            elig = grp[(grp["is_yr_pos"] >= 7) & (grp["non_tmt_is"] >= 70.0)]
        if len(elig) == 0:
            elig = grp
        best_r = elig.sort_values(["is_ret", "is_ex2"], ascending=[False, False]).iloc[0]
        fam_winners.append(str(best_r["id"]))

    pool_top = df_is[(df_is["is_yr_pos"] == 8) & (df_is["non_tmt_is"] >= 75.0) & (df_is["is_wr"] >= 59.0)]
    if len(pool_top) == 0:
        pool_top = df_is
    top_is_overall = str(pool_top.sort_values(["is_ret", "is_ex2"], ascending=[False, False]).iloc[0]["id"])
    print(f"[B2] Strictly IS-locked top challenger: {top_is_overall} (base IS ret={st30_base['IS_16_23']['ret']}%)", flush=True)

    # 3. Unblind ONLY IS-locked family winners onto Full 10Y
    rows = [_extract_row("S2_UPGRADED_SEALED", "SEALED_BASELINE", st30_base, st80_base, bl30_base["trades"], env, "SEALED_BASELINE", "Exact Stage4A C4_GlobalPolPulse__w30 (291 trades)")]
    beat_ids = []
    base_y_pos, base_y_tot = extract_s2_year_metrics(st30_base)

    with s3_on_s2_upgraded_hook(feats):
        for cid in fam_winners:
            sp = spec_map[cid]
            sh_c, bu_c = _make_cfg_pair(sealed, sp["sh_sp"], sp["bu_sp"])
            st30, st80, bl30 = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, cid, ks_full, bc30, sc30, bc80, sc80)
            y_pos, y_tot = extract_s2_year_metrics(st30)
            non_tmt = compute_non_tmt_pct(bl30["trades"], env)
            beats_all = (
                st30["IS_16_23"]["ret"] > st30_base["IS_16_23"]["ret"]
                and st30["OOS_24_26"]["excess"] > st30_base["OOS_24_26"]["excess"]
                and st30["OOS_25_26"]["excess"] >= st30_base["OOS_25_26"]["excess"]
                and st30["Full_10Y"]["ret"] > st30_base["Full_10Y"]["ret"]
                and st30["Full_10Y"]["ex2"] > st30_base["Full_10Y"]["ex2"]
                and st80["Full_10Y"]["ret"] > st80_base["Full_10Y"]["ret"]
                and y_pos == base_y_tot
                and non_tmt >= 79.0
                and st30["Full_10Y"]["mdd"] >= st30_base["Full_10Y"]["mdd"] - 1.5
            )
            status = "CANDIDATE_BEAT" if beats_all else "FALSIFIED_PRUNE"
            if beats_all:
                beat_ids.append(cid)
            rows.append(_extract_row(cid, sp["family"], st30, st80, bl30["trades"], env, status, f"IS-locked w={sp['w']}"))
            print(
                f"  [B2] {cid:36s} | 10Y={st30['Full_10Y']['ret']:+7.1f}% MDD={st30['Full_10Y']['mdd']:+5.1f}% | "
                f"IS={st30['IS_16_23']['ret']:+6.1f}% OOS24={st30['OOS_24_26']['ret']:+5.1f}%(ex {st30['OOS_24_26']['excess']:+5.1f}) "
                f"OOS25={st30['OOS_25_26']['ret']:+5.1f}% | yrs={y_pos}/{y_tot} nTMT={non_tmt:.1f}% | 80b={st80['Full_10Y']['ret']:+7.1f}% | {status}",
                flush=True,
            )
            del st30, st80, bl30
        gc.collect()

        # 4. +/-20% Plateau & True Expanding WF 2019->2026 on top_is_overall + beat_ids
        eval_cands = list(dict.fromkeys([top_is_overall] + beat_ids))
        keep_feats = {"S1_CORE_MIX", "pol_win20"} | {spec_map[c]["feat"] for c in eval_cands}
        for fk in list(feats.keys()):
            if fk not in keep_feats:
                feats.pop(fk, None)
        gc.collect()

        plateau_res, wf_res = {}, {}
        for cid in eval_cands:
            sp = spec_map[cid]
            w0 = float(sp["w"])
            plat_pts = []
            for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
                wm = round(w0 * mult, 4)
                sh_sp_m = {**sp["sh_sp"], "w": wm} if sp["sh_sp"] is not base_spec else base_spec
                bu_sp_m = {**sp["bu_sp"], "w": wm}
                sh_m, bu_m = _make_cfg_pair(sealed, sh_sp_m, bu_sp_m)
                st_m, _, _ = run_exp2_eval_pair(env, sh_m, bu_m, w_sh, f"{cid}_m{mult}", ks_full, bc30, sc30)
                y_p, y_t = extract_s2_year_metrics(st_m)
                plat_pts.append({
                    "mult": mult, "w": wm,
                    "ret_10y": st_m["Full_10Y"]["ret"], "oos24": st_m["OOS_24_26"]["ret"],
                    "oos24_ex": st_m["OOS_24_26"]["excess"], "is16": st_m["IS_16_23"]["ret"],
                    "mdd": st_m["Full_10Y"]["mdd"], "yr_beat": f"{y_p}/{y_t}",
                    "beats_sealed_oos": bool(st_m["OOS_24_26"]["excess"] > st30_base["OOS_24_26"]["excess"]),
                    "beats_sealed_10y": bool(st_m["Full_10Y"]["ret"] > st30_base["Full_10Y"]["ret"]),
                })
            plateau_res[cid] = {
                "points": plat_pts,
                "all_beat_10y": all(p["beats_sealed_10y"] for p in plat_pts),
                "all_beat_oos": all(p["beats_sealed_oos"] for p in plat_pts),
            }

            fam_specs = [s for s in specs if s["family"] == sp["family"]]
            runs_by_w = {}
            for fs in fam_specs:
                sh_f, bu_f = _make_cfg_pair(sealed, fs["sh_sp"], fs["bu_sp"])
                st_f, _, bl_f = run_exp2_eval_pair(env, sh_f, bu_f, w_sh, fs["id"], ks_full, bc30, sc30)
                runs_by_w[fs["w"]] = (st_f, bl_f)

            last_d = str(env.dates[-1])
            chosen_w, wf_chunks = {}, []
            for yr in range(2019, 2027):
                best_w, best_sc = fam_specs[0]["w"], -1e12
                d_prev = f"{yr - 1}-12-31"
                for fs in fam_specs:
                    wm = summarize_window(env, runs_by_w[fs["w"]][1], "2016-01-04", d_prev, bc30, sc30)
                    if (wm.get("wr") or 0.0) >= 55.0 and (wm.get("ret") or -1e9) > best_sc:
                        best_sc, best_w = float(wm["ret"]), fs["w"]
                chosen_w[str(yr)] = best_w
                tr_y = runs_by_w[best_w][1]["trades"]
                wf_chunks.append(tr_y[(tr_y["entry_date"].astype(str) >= f"{yr}-01-01") & (tr_y["entry_date"].astype(str) <= f"{yr}-12-31")].copy())

            df_wf_oos = pd.concat(wf_chunks, ignore_index=True) if wf_chunks else pd.DataFrame()
            m_wf19 = summarize_window(env, {"trades": df_wf_oos}, "2019-01-01", last_d, bc30, sc30)
            m_b19 = summarize_window(env, bl30_base, "2019-01-01", last_d, bc30, sc30)
            m_wfoos = summarize_window(env, {"trades": df_wf_oos}, "2024-01-02", last_d, bc30, sc30)
            m_boos = summarize_window(env, bl30_base, "2024-01-02", last_d, bc30, sc30)
            wf_res[cid] = {
                "chosen_w_by_year": chosen_w,
                "wf_2019_2026_ret_pct": m_wf19.get("ret"),
                "wf_2019_2026_excess_pct": m_wf19.get("excess"),
                "base_2019_2026_ret_pct": m_b19.get("ret"),
                "base_2019_2026_excess_pct": m_b19.get("excess"),
                "wf_oos24_26_ret_pct": m_wfoos.get("ret"),
                "wf_oos24_26_excess_pct": m_wfoos.get("excess"),
                "base_oos24_26_ret_pct": m_boos.get("ret"),
                "base_oos24_26_excess_pct": m_boos.get("excess"),
                "wf_beats_sealed": bool((m_wf19.get("excess") or -1e9) > (m_b19.get("excess") or 0.0) and (m_wfoos.get("excess") or -1e9) > (m_boos.get("excess") or 0.0)),
            }

    approved_id = None
    for cid in beat_ids:
        if plateau_res[cid]["all_beat_oos"] and plateau_res[cid]["all_beat_10y"] and wf_res[cid]["wf_beats_sealed"]:
            approved_id = cid
            for r in rows:
                if r["config_id"] == cid:
                    r["status"] = "UPGRADE_APPROVED"
            break

    verdict = "UPGRADE_APPROVED" if approved_id else "FALSIFIED_PRUNE_KEEP_SEALED"
    if approved_id:
        with s3_on_s2_upgraded_hook(feats):
            sp_w = spec_map[approved_id]
            sh_w, bu_w = _make_cfg_pair(sealed, sp_w["sh_sp"], sp_w["bu_sp"])
            _, _, bl_win = run_exp2_eval_pair(env, sh_w, bu_w, w_sh, approved_id, ks_full, bc30, sc30)
        bl_win["trades"].to_csv(OUT_DIR / "s2_v42_trades_10y.csv", index=False)
        bl_win["trades"].to_csv(OUT_DIR / "s2_upgraded_trades_10y.csv", index=False)
        d_arr = np.array([str(d)[:10] for d in env.dates])
        d2i_map = {str(d): i for i, d in enumerate(d_arr)}
        need_tks = set(bl_win["trades"]["ticker"].astype(str))
        by_tk_s2 = {
            str(env.tickers[j]): {"d": d_arr, "d_to_i": d2i_map, "adj_open": env.ao[:, j], "adj_close": env.ac_ff[:, j]}
            for j in range(env.N) if str(env.tickers[j]) in need_tks
        }
        mtm_s2 = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_win["trades"], by_tk_s2, bc30, sc30)
        mtm_s2.to_parquet(OUT_DIR / "s2_upgraded_daily_nav.parquet", index=False)

    out_obj = {
        "verdict": verdict,
        "approved_id": approved_id,
        "top_is_challenger": top_is_overall,
        "baseline_exact_match": bool(exact_match),
        "baseline_st30": st30_base,
        "baseline_st80": st80_base,
        "plateau": plateau_res,
        "walk_forward": wf_res,
        "ablation_rows": rows,
        "all_is_grid_count": int(len(is_records)),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "_dir_b2_results.json", out_obj)
    pd.DataFrame(rows).to_csv(OUT_DIR / "_dir_b2_ablation.csv", index=False)
    print(f"[B2 DONE] verdict={verdict} approved={approved_id} peak_rss={rss_mb()} MB ({out_obj['elapsed_sec']}s)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="run", choices=["build-cache", "run"])
    ap.add_argument("--cache-dir", default=str(OUT_DIR / "_cache_tmp_s3_on_s2_f16"))
    ap.add_argument("--cutoff-date", default=None)
    args = ap.parse_args()

    if args.phase == "build-cache":
        build_s3_on_s2_cache_standalone(Path(args.cache_dir), cutoff_date=args.cutoff_date)
    else:
        run_b2_experiments()


if __name__ == "__main__":
    main()
