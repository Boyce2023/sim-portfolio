#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Direction B1 (S3_W2A_Neutral -> S1_upgraded = FuseBurst__S2_PM_FUND__w15) isolated experiment runner.
Uses LazyRowFactor with mmap_mode='r' and code-aligned col_idx (safe for 2024-12-31 truncation!).
Strictly IS 2016-2023 locked selection, +/-20% plateau, true rolling WF 2020->2026.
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

import gc
import json
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

from meeting_common_s3 import (
    OUT_DIR,
    S1_CD_DIR,
    S1_SEAL_DIR,
    S1_SUPP_DIR,
    S1_V4_DIR,
    S2_PILLAR_DIR,
    S2_W2A_CACHE,
    S3_B1_B2_FACTOR_DEFS,
    S3_W2A_CACHE,
    SHARED_AUDIT_DIR,
    STAGE4A_DIR,
    cs_rank01_row,
    rss_mb,
    save_json,
)

for _p in (str(S1_SEAL_DIR), str(S1_SUPP_DIR), str(S1_V4_DIR), str(S1_CD_DIR), str(STAGE4A_DIR), str(SHARED_AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_helpers import LazyRowFactor, setup_s1_sealed_env, sim_burst_with_hook  # noqa: E402
import supp_engine as se  # noqa: E402
import s1_v41_audit_helpers as H  # noqa: E402
import v4_universal_double_audit as uda  # noqa: E402

WEIGHT_GRID_B1 = (0.10, 0.15, 0.20)


def load_s2_pm_and_s3_w2a_on_s1(
    env: se.SuppEnv,
    s2_pillar_dir: object = S2_PILLAR_DIR,
    s3_w2a_dir: object = S3_W2A_CACHE,
) -> dict[str, LazyRowFactor]:
    """
    Build lazy row-wise views of S2_PM_FUND (for S1_upgraded base) and S3 10Y-full 100%-neutral W2A pillars
    aligned strictly by `code` (handles truncated N < 5828 cleanly!).
    """
    non_bj = env.is_non_bj
    sig_cache: dict[int, np.ndarray] = {}

    def _sig_row(t: int) -> np.ndarray:
        v = sig_cache.get(t)
        if v is None:
            v = non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0)
            sig_cache[t] = v
        return v

    # Map S2/S3 codes -> env.codes column indices
    s2_meta = json.loads((S2_W2A_CACHE / "_meta.json").read_text())
    s2_cmap = {str(c).zfill(6): j for j, c in enumerate(s2_meta["codes"])}
    s2_cidx = np.array([s2_cmap.get(str(c).zfill(6), -1) for c in env.codes], dtype=np.int32)
    s2_valid = s2_cidx >= 0

    s3_meta = json.loads((s3_w2a_dir / "_meta.json").read_text())
    s3_cmap = {str(c).zfill(6): j for j, c in enumerate(s3_meta["codes"])}
    s3_cidx = np.array([s3_cmap.get(str(c).zfill(6), -1) for c in env.codes], dtype=np.int32)
    s3_valid = s3_cidx >= 0

    def _aligned_row(mm: np.ndarray, t: int, cidx: np.ndarray, vmask: np.ndarray) -> np.ndarray:
        out = np.full(env.N, np.nan, dtype=np.float32)
        if t < mm.shape[0]:
            out[vmask] = np.asarray(mm[t, cidx[vmask]], dtype=np.float32)
        return out

    mm_pm = np.load(s2_pillar_dir / "pm_fund.npy", mmap_mode="r")
    f_pm = LazyRowFactor(lambda t: cs_rank01_row(_aligned_row(mm_pm, t, s2_cidx, s2_valid), _sig_row(t)))

    needed_raw = sorted({fn for items in S3_B1_B2_FACTOR_DEFS.values() for fn, _ in items})
    raw_mms = {fn: np.load(s3_w2a_dir / f"{fn}.npy", mmap_mode="r") for fn in needed_raw}
    raw_lazy = {
        fn: LazyRowFactor(lambda t, m=mm: cs_rank01_row(_aligned_row(m, t, s3_cidx, s3_valid), _sig_row(t)))
        for fn, mm in raw_mms.items()
    }

    feats: dict[str, LazyRowFactor] = {"S2_PM_FUND": f_pm}
    for comp_name, items in S3_B1_B2_FACTOR_DEFS.items():
        if len(items) == 1:
            feats[comp_name] = raw_lazy[items[0][0]]
        else:
            def _make_comp(its=items):
                def _row_fn(t: int) -> np.ndarray:
                    acc = np.zeros(env.N, dtype=np.float32)
                    for fn_i, wt_i in its:
                        acc += np.float32(wt_i) * raw_lazy[fn_i][t]
                    return cs_rank01_row(acc, _sig_row(t))
                return LazyRowFactor(_row_fn)
            feats[comp_name] = _make_comp()
    return feats


def _extract_row(cid: str, family: str, gk30: dict, gk80: dict | None, status: str, note: str = "") -> dict:
    m10, mis, mo24, mo25 = gk30["10Y"], gk30["IS1623"], gk30["OOS2426"], gk30["OOS2526"]
    return {
        "direction": "S3->S1_upgraded",
        "target": "S1_Burst_Upgraded",
        "config_id": cid,
        "family": family,
        "is_locked": True,
        "status": status,
        "n_trades": m10["n_trades"],
        "ret_10y_pct": m10["ret_pct"],
        "excess_10y_pct": m10["excess_pct"],
        "wr_10y_pct": m10["wr_pct"],
        "mdd_10y_pct": m10["mdd_pct"],
        "calmar_10y": m10["calmar"],
        "ex_top2_10y_pct": m10["ex_top2_pct"],
        "ret_80bps_10y_pct": gk80["10Y"]["ret_pct"] if gk80 else None,
        "is1623_ret_pct": mis["ret_pct"],
        "is1623_wr_pct": mis["wr_pct"],
        "is1623_calmar": mis["calmar"],
        "oos2426_ret_pct": mo24["ret_pct"],
        "oos2426_excess_pct": mo24["excess_pct"],
        "oos2426_wr_pct": mo24["wr_pct"],
        "oos2526_ret_pct": mo25["ret_pct"],
        "oos2526_wr_pct": mo25["wr_pct"],
        "note": note,
    }


def run_b1_experiments() -> dict:
    t0 = time.time()
    env, by_tk, _, shc, buc = setup_s1_sealed_env(cutoff_date=None)
    sh30, _, _ = H.sim_dual(env, shc, buc, 30)
    sh80, _, _ = H.sim_dual(env, shc, buc, 80)

    feats = load_s2_pm_and_s3_w2a_on_s1(env)
    f_s2_pm = feats["S2_PM_FUND"]

    # 1. Exact reproduction of S1_upgraded (FuseBurst__S2_PM_FUND__w15 = +3,027.4%)
    def _make_s1_upgraded_hook(s3_feat_name: str | None = None, w_s3: float = 0.0, cd4_only: bool = False):
        f_s3 = feats[s3_feat_name] if (s3_feat_name and w_s3 > 0.0) else None

        def _hook(t: int, arch: str, idx: np.ndarray, vals: np.ndarray):
            if len(idx) == 0:
                return idx, vals
            nv = vals + 0.15 * f_s2_pm[t, idx].astype(np.float64)
            if f_s3 is not None and ((not cd4_only) or arch == "CD4_UX2_W2AC"):
                nv = nv + float(w_s3) * f_s3[t, idx].astype(np.float64)
            ord_i = np.argsort(-nv, kind="mergesort")
            return idx[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

        return _hook

    _, bl30_base = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_make_s1_upgraded_hook())
    _, bl80_base = sim_burst_with_hook(env, sh80, buc, 80, hook_fn=_make_s1_upgraded_hook())
    gk30_base = H.gk_summary(env, by_tk, bl30_base["trades"], 30)
    gk80_base = H.gk_summary(env, by_tk, bl80_base["trades"], 80)

    ref_s1_upg = pd.read_csv(STAGE4A_DIR / "s1_upgraded_trades_10y.csv")
    exact_match = (
        len(bl30_base["trades"]) == len(ref_s1_upg)
        and bl30_base["trades"]["ticker"].astype(str).tolist() == ref_s1_upg["ticker"].astype(str).tolist()
        and bl30_base["trades"]["entry_date"].astype(str).tolist() == ref_s1_upg["entry_date"].astype(str).tolist()
    )
    print(
        f"[B1] S1_upgraded repro exact={exact_match} 10Y={gk30_base['10Y']['ret_pct']}% "
        f"IS={gk30_base['IS1623']['ret_pct']}% OOS24={gk30_base['OOS2426']['ret_pct']}% WR={gk30_base['10Y']['wr_pct']}%",
        flush=True,
    )

    # 2. Strictly IS-locked sweep (max_t = t_is_end = 2023-12-31!)
    dates_s = np.array([str(d)[:10] for d in env.dates])
    t_is_end = int(np.flatnonzero(dates_s <= "2023-12-31")[-1])
    sh30_is, _, _ = H.sim_dual(env, shc, buc, 30, max_t=t_is_end)

    specs = []
    for s3_fn in S3_B1_B2_FACTOR_DEFS:
        for cd4_only, tag in ((False, "AllBurst"), (True, "CD4Only")):
            fam = f"B1_{tag}__{s3_fn}"
            for w in WEIGHT_GRID_B1:
                specs.append({"id": f"{fam}__w{int(w*100)}", "family": fam, "feat": s3_fn, "cd4_only": cd4_only, "w": w})

    is_table = []
    for sp in specs:
        hk = _make_s1_upgraded_hook(sp["feat"], sp["w"], sp["cd4_only"])
        _, bl_is = sim_burst_with_hook(env, sh30_is, buc, 30, hook_fn=hk, max_t=t_is_end)
        gk_is = H.gk_summary(env, by_tk, bl_is["trades"], 30, d_end="2023-12-31")["IS1623"]
        is_table.append({
            "id": sp["id"], "family": sp["family"], "feat": sp["feat"], "cd4_only": sp["cd4_only"], "w": sp["w"],
            "is_n": gk_is["n_trades"], "is_ret": gk_is["ret_pct"], "is_wr": gk_is["wr_pct"],
            "is_mdd": gk_is["mdd_pct"], "is_calmar": gk_is["calmar"], "is_ex2": gk_is["ex_top2_pct"],
        })

    df_is = pd.DataFrame(is_table)
    base_is_ret = float(gk30_base["IS1623"]["ret_pct"])
    selected_ids = []
    for fam, grp in df_is.groupby("family", sort=False):
        elig = grp[grp["is_wr"] >= 88.0]
        if len(elig) == 0:
            elig = grp
        best_r = elig.sort_values(["is_ret", "is_calmar", "w"], ascending=[False, False, True]).iloc[0]
        selected_ids.append(str(best_r["id"]))

    strong_is = df_is[(df_is["is_wr"] >= 90.0) & (df_is["is_ret"] > base_is_ret)].sort_values(["is_ret", "is_calmar", "w"], ascending=[False, False, True])
    top_cand_id = str(strong_is.iloc[0]["id"]) if len(strong_is) > 0 else str(df_is.sort_values(["is_ret", "is_calmar", "w"], ascending=[False, False, True]).iloc[0]["id"])
    print(f"[B1] Strictly IS-locked top challenger: {top_cand_id} (base IS ret={base_is_ret}%)", flush=True)

    # 3. Unblind ONLY IS-locked family winners onto Full 10Y (30bps & 80bps)
    spec_map = {s["id"]: s for s in specs}
    rows = [_extract_row("S1_UPGRADED_SEALED", "SEALED_BASELINE", gk30_base, gk80_base, "SEALED_BASELINE", "Exact Stage4A FuseBurst__S2_PM_FUND__w15 (51 trades)")]
    beat_ids = []
    full_bl_cache = {}
    for cid in list(dict.fromkeys(selected_ids + [top_cand_id])):
        sp = spec_map[cid]
        hk = _make_s1_upgraded_hook(sp["feat"], sp["w"], sp["cd4_only"])
        _, bl30 = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=hk)
        _, bl80 = sim_burst_with_hook(env, sh80, buc, 80, hook_fn=hk)
        gk30 = H.gk_summary(env, by_tk, bl30["trades"], 30)
        gk80 = H.gk_summary(env, by_tk, bl80["trades"], 80)
        full_bl_cache[cid] = (bl30, gk30)

        beats_all = (
            gk30["IS1623"]["ret_pct"] > gk30_base["IS1623"]["ret_pct"]
            and gk30["OOS2426"]["ret_pct"] > gk30_base["OOS2426"]["ret_pct"]
            and gk30["OOS2526"]["ret_pct"] >= gk30_base["OOS2526"]["ret_pct"]
            and gk30["10Y"]["ret_pct"] > gk30_base["10Y"]["ret_pct"]
            and gk30["10Y"]["ex_top2_pct"] > gk30_base["10Y"]["ex_top2_pct"]
            and gk80["10Y"]["ret_pct"] > gk80_base["10Y"]["ret_pct"]
            and gk30["10Y"]["wr_pct"] >= gk30_base["10Y"]["wr_pct"] - 1.0
        )
        status = "CANDIDATE_BEAT" if beats_all else "FALSIFIED_PRUNE"
        if beats_all:
            beat_ids.append(cid)
        rows.append(_extract_row(cid, sp["family"], gk30, gk80, status, f"IS-locked w={sp['w']}"))
        print(
            f"  [B1] {cid:38s} | 10Y={gk30['10Y']['ret_pct']:+7.1f}% WR={gk30['10Y']['wr_pct']:.1f}% | "
            f"IS={gk30['IS1623']['ret_pct']:+6.1f}% OOS24={gk30['OOS2426']['ret_pct']:+6.1f}% OOS25={gk30['OOS2526']['ret_pct']:+5.1f}% | "
            f"ex2={gk30['10Y']['ex_top2_pct']:+6.1f}% 80b={gk80['10Y']['ret_pct']:+7.1f}% | {status}",
            flush=True,
        )

    # 4. +/-20% Plateau & True Rolling WF 2020->2026 on top_cand_id + beat_ids
    eval_cands = list(dict.fromkeys([top_cand_id] + beat_ids))
    plateau_res, wf_res = {}, {}
    for cid in eval_cands:
        sp = spec_map[cid]
        w0 = float(sp["w"])
        plat_pts = []
        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
            wm = round(w0 * mult, 4)
            _, bl_p = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_make_s1_upgraded_hook(sp["feat"], wm, sp["cd4_only"]))
            gk_p = H.gk_summary(env, by_tk, bl_p["trades"], 30)
            plat_pts.append({
                "mult": mult, "w": wm,
                "ret_10y": gk_p["10Y"]["ret_pct"], "oos24": gk_p["OOS2426"]["ret_pct"],
                "is16": gk_p["IS1623"]["ret_pct"], "wr": gk_p["10Y"]["wr_pct"],
                "beats_sealed_10y": bool(gk_p["10Y"]["ret_pct"] > gk30_base["10Y"]["ret_pct"]),
                "beats_sealed_oos": bool(gk_p["OOS2426"]["ret_pct"] > gk30_base["OOS2426"]["ret_pct"]),
            })
        plateau_res[cid] = {
            "points": plat_pts,
            "all_beat_10y": all(p["beats_sealed_10y"] for p in plat_pts),
            "all_beat_oos": all(p["beats_sealed_oos"] for p in plat_pts),
        }

        # True expanding WF 2020->2026
        runs_by_w = {}
        for w_g in WEIGHT_GRID_B1:
            _, bl_w = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=_make_s1_upgraded_hook(sp["feat"], w_g, sp["cd4_only"]))
            tw = bl_w["trades"].copy()
            tw["year_int"] = tw["year"].astype(int)
            runs_by_w[w_g] = tw

        wf_chunks, chosen_w = [], {}
        for yr in range(2020, 2027):
            best_w, best_sc = WEIGHT_GRID_B1[0], -1e9
            for w_g in WEIGHT_GRID_B1:
                tw = runs_by_w[w_g]
                gk_is = H.gk_summary(env, by_tk, tw[tw["year_int"] < yr], 30, d_end=f"{yr - 1}-12-31")["10Y"]
                if (gk_is.get("wr_pct") or 0.0) >= 88.0:
                    sc = float(gk_is.get("ret_pct") or 0.0) * 0.7 + float(gk_is.get("calmar") or 0.0) * 100.0
                    if sc > best_sc:
                        best_sc, best_w = sc, w_g
            chosen_w[str(yr)] = best_w
            tw_sel = runs_by_w[best_w]
            wf_chunks.append(tw_sel[tw_sel["year_int"] == yr].copy())

        df_wf = pd.concat(wf_chunks, ignore_index=True) if wf_chunks else pd.DataFrame()
        gk_wf = H.gk_summary(env, by_tk, df_wf, 30)
        tr_b = bl30_base["trades"].copy()
        tr_b["year_int"] = tr_b["year"].astype(int)
        gk_b20 = H.gk_summary(env, by_tk, tr_b[tr_b["year_int"] >= 2020], 30)
        wf_res[cid] = {
            "chosen_w_by_year": chosen_w,
            "wf_2020_2026_n": int(len(df_wf)),
            "wf_2020_2026_ret_pct": gk_wf["10Y"]["ret_pct"],
            "wf_2020_2026_wr_pct": gk_wf["10Y"]["wr_pct"],
            "wf_2020_2026_mdd_pct": gk_wf["10Y"]["mdd_pct"],
            "base_2020_2026_ret_pct": gk_b20["10Y"]["ret_pct"],
            "base_2020_2026_wr_pct": gk_b20["10Y"]["wr_pct"],
            "base_2020_2026_mdd_pct": gk_b20["10Y"]["mdd_pct"],
            "wf_beats_sealed": bool((gk_wf["10Y"]["ret_pct"] or 0.0) > (gk_b20["10Y"]["ret_pct"] or 0.0)),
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
        bl_win, _ = full_bl_cache[approved_id]
        tr_out = bl_win["trades"].copy()
        tr_out.insert(0, "config_id", approved_id)
        tr_out.insert(0, "role", tr_out["leg"])
        tr_out.to_csv(OUT_DIR / "s1_v42_trades_10y.csv", index=False)
        tr_out.to_csv(OUT_DIR / "s1_upgraded_trades_10y.csv", index=False)
        bc30, sc30 = se._cost_pair(30)
        mtm_df = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, tr_out, by_tk, bc30, sc30)
        mtm_df.to_parquet(OUT_DIR / "s1_upgraded_daily_nav.parquet", index=False)

    out_obj = {
        "verdict": verdict,
        "approved_id": approved_id,
        "top_is_challenger": top_cand_id,
        "baseline_exact_match": bool(exact_match),
        "baseline_gk30": gk30_base,
        "baseline_gk80": gk80_base,
        "plateau": plateau_res,
        "walk_forward": wf_res,
        "ablation_rows": rows,
        "all_is_grid_count": int(len(is_table)),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "_dir_b1_results.json", out_obj)
    pd.DataFrame(rows).to_csv(OUT_DIR / "_dir_b1_ablation.csv", index=False)
    print(f"[B1 DONE] verdict={verdict} approved={approved_id} peak_rss={rss_mb()} MB ({out_obj['elapsed_sec']}s)", flush=True)
    return out_obj


if __name__ == "__main__":
    run_b1_experiments()
