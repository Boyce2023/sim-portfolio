#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_evaluate_520_factors.py
Vectorized three-era (Guard 16-20 / IS 21-24 / OOS 25-26) single-factor blind evaluator
for all 520+ W2A factors across:
  - Track A (`S1_EOD_ge60`): Day0 (24 eps) & 5-day Entry Window (`TA_Win5`, ~120 days)
  - Track B (`Pure_PolicyBottom`): Day0 (16 eps) & 5-day Entry Window (`TB_Win5`, ~80 days)
  - Horizons: `5d`, `10d`, `15d`, `20d`, `30d`
  - Portfolios: exact tie-averaged `Top 3`, `Top 5`, `Top 10` equal-weight net of 30bps
Outputs:
  - `w2a_manifest.json`
  - `w2a_520_factors_leaderboard.csv`
  - `_top60_prelim.json` (preliminary Top 60 steel factor list + orthogonal clusters for step3)
Peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2a_common import TMP_SLICE_DIR, W2A_DIR, check_mem


HORIZONS = (5, 10, 15, 20, 30)
TOP_KS = (3, 5, 10)


def _exact_tied_topk_return(vals: np.ndarray, y: np.ndarray, k: int) -> tuple[float, int]:
    """
    Exact unbiased equal-weight return of picking `k` stocks descending by `vals` with tie averaging.
    Also returns tie group size at the k-th slot (`top_tie_size`).
    """
    n = len(vals)
    if n < k:
        return np.nan, n
    ord_i = np.argsort(-vals, kind="mergesort")
    sv = vals[ord_i]
    sy = y[ord_i]

    kth_val = sv[k - 1]
    # Strict above threshold vs tied at threshold
    above = sv > kth_val
    tied = sv == kth_val
    n_above = int(above.sum())
    n_tied = int(tied.sum())
    if n_tied <= 1:
        return float(np.mean(sy[:k])), 1
    rem = k - n_above
    sum_above = float(np.sum(sy[above])) if n_above > 0 else 0.0
    mean_tied = float(np.mean(sy[tied]))
    return (sum_above + rem * mean_tied) / float(k), n_tied


def _eval_single_factor_all_days(
    mat: np.ndarray,
    eval_pool: np.ndarray,
    fwd_net: dict[int, np.ndarray],
    csi_fwd: dict[int, np.ndarray],
) -> tuple[dict, float, float]:
    """
    Evaluate one factor (M x N) across all M union dates and all horizons (5,10,15,20,30).
    Returns per-day arrays dict + overall cov_pct + median_top5_tie.
    """
    M, N = mat.shape
    covs = []
    ties5 = []

    out = {}
    for H in HORIZONS:
        out[H] = {
            "ic": np.full(M, np.nan, dtype=np.float32),
            "r3": np.full(M, np.nan, dtype=np.float32),
            "r5": np.full(M, np.nan, dtype=np.float32),
            "r10": np.full(M, np.nan, dtype=np.float32),
            "ex5": np.full(M, np.nan, dtype=np.float32),
        }

    for t in range(M):
        pm = eval_pool[t]
        n_pool = int(pm.sum())
        if n_pool < 20:
            continue
        xt = mat[t]
        fin_x = pm & np.isfinite(xt)
        n_fx = int(fin_x.sum())
        covs.append(n_fx / float(n_pool))
        if n_fx < 20:
            continue

        # Check non-degenerate cross-section
        x_sub = xt[fin_x]
        if float(np.std(x_sub)) <= 1e-9:
            continue

        for H in HORIZONS:
            yt = fwd_net[H][t]
            valid = fin_x & np.isfinite(yt)
            kv = int(valid.sum())
            if kv < 20:
                continue
            xv = xt[valid].astype(np.float64)
            yv = yt[valid].astype(np.float64)
            if float(np.std(xv)) <= 1e-9 or float(np.std(yv)) <= 1e-9:
                continue

            rx = rankdata(xv, method="average")
            ry = rankdata(yv, method="average")
            rx -= rx.mean()
            ry -= ry.mean()
            denom = np.linalg.norm(rx) * np.linalg.norm(ry)
            if denom > 1e-12:
                out[H]["ic"][t] = np.float32(np.dot(rx, ry) / denom)

            r3, _ = _exact_tied_topk_return(xv, yv, 3)
            r5, tie5 = _exact_tied_topk_return(xv, yv, 5)
            r10, _ = _exact_tied_topk_return(xv, yv, 10)
            out[H]["r3"][t] = np.float32(r3)
            out[H]["r5"][t] = np.float32(r5)
            out[H]["r10"][t] = np.float32(r10)
            c3 = float(csi_fwd[H][t])
            if np.isfinite(c3):
                out[H]["ex5"][t] = np.float32(r5 - c3)
            if H == 20:
                ties5.append(tie5)

    cov_pct = float(np.mean(covs)) if covs else 0.0
    med_tie5 = float(np.median(ties5)) if ties5 else 9999.0
    return out, cov_pct, med_tie5


def _agg_stats(arr: np.ndarray, mask: np.ndarray) -> tuple[int, float, float, float]:
    """Return (n, mean_pct, wr_pct, payoff_ratio) for return array."""
    v = arr[mask]
    v = v[np.isfinite(v)].astype(np.float64)
    n = len(v)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    mu = float(np.mean(v)) * 100.0
    wr = float(np.mean(v > 0.0)) * 100.0
    wins = v[v > 0.0]
    losses = v[v <= 0.0]
    if len(wins) == 0:
        payoff = 0.0
    elif len(losses) == 0:
        payoff = 9.99
    else:
        al = abs(float(np.mean(losses)))
        payoff = min(9.99, float(np.mean(wins)) / max(al, 1e-6))
    return n, mu, wr, payoff


def _agg_ic(arr: np.ndarray, mask: np.ndarray) -> tuple[int, float, float]:
    v = arr[mask]
    v = v[np.isfinite(v)].astype(np.float64)
    n = len(v)
    if n < 3:
        return n, np.nan, np.nan
    mu = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else np.nan
    icir = (mu / sd) if (np.isfinite(sd) and sd > 1e-9) else np.nan
    return n, mu, icir


def run_clustering(base, df_lb: pd.DataFrame) -> None:
    df_hyg = df_lb[df_lb["hygiene_ok"]].copy()
    top60 = df_hyg.head(60)["factor"].tolist()
    if len(top60) < 60:
        extra = [f for f in df_lb["factor"].tolist() if f not in set(top60)]
        top60.extend(extra[: 60 - len(top60)])

    print("[Step2] Clustering Top 60 Steel Factors orthogonally...", flush=True)
    eval_pool = base["eval_pool"]
    m_ta_w5 = base["mask_ta_win5"]
    ev_rows = np.flatnonzero(m_ta_w5 | base["mask_tb_win5"])[::2]
    rk_vecs = {}
    for fn in top60:
        mat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        vec = []
        for t in ev_rows:
            pm = eval_pool[t]
            xt = mat[t]
            ok = pm & np.isfinite(xt)
            v_full = np.full(mat.shape[1], np.nan, dtype=np.float32)
            if ok.sum() >= 30:
                v_full[ok] = (rankdata(xt[ok], method="average") / float(ok.sum())) - 0.5
            vec.append(v_full)
        rk_vecs[fn] = np.concatenate(vec)

    corr_mat = np.eye(len(top60), dtype=np.float32)
    for i in range(len(top60)):
        vi = rk_vecs[top60[i]]
        for j in range(i + 1, len(top60)):
            vj = rk_vecs[top60[j]]
            ok = np.isfinite(vi) & np.isfinite(vj)
            if ok.sum() >= 100:
                a, b = vi[ok], vj[ok]
                sa, sb = a.std(), b.std()
                if sa > 1e-6 and sb > 1e-6:
                    c = float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))
                    corr_mat[i, j] = corr_mat[j, i] = c

    clusters = []
    assigned = {}
    for i, fn in enumerate(top60):
        placed = False
        for cid, members in enumerate(clusters):
            rep_idx = top60.index(members[0])
            if abs(corr_mat[i, rep_idx]) >= 0.70:
                members.append(fn)
                assigned[fn] = cid + 1
                placed = True
                break
        if not placed:
            clusters.append([fn])
            assigned[fn] = len(clusters)

    prelim = {
        "total_factors_evaluated": len(df_lb),
        "hygiene_pass_count": int(df_lb["hygiene_ok"].sum()),
        "hit_70_plus_count": int(df_lb["hit_70_plus"].sum()),
        "hit_80_plus_count": int(df_lb["hit_80_plus"].sum()),
        "top60_factors": top60,
        "top60_cluster_map": assigned,
        "num_orthogonal_clusters_top60": len(clusters),
        "clusters": [{"cluster_id": idx + 1, "representative": m[0], "size": len(m), "members": m} for idx, m in enumerate(clusters)],
    }
    with open(W2A_DIR / "_top60_prelim.json", "w", encoding="utf-8") as f:
        json.dump(prelim, f, ensure_ascii=False, indent=2)
    with open(W2A_DIR / "_top60_names.json", "w", encoding="utf-8") as f:
        json.dump(top60, f, ensure_ascii=False, indent=2)

    check_mem("step2_evaluate")
    print(
        f"[Step2 DONE] {len(df_lb)} factors | hygiene={prelim['hygiene_pass_count']} | "
        f"WR>=70%={prelim['hit_70_plus_count']} | WR>=80%={prelim['hit_80_plus_count']} | "
        f"Top60 clusters={len(clusters)}",
        flush=True,
    )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    base = np.load(W2A_DIR / "w2a_eval_base.npz")
    if args.cluster_only:
        df_lb = pd.read_csv(W2A_DIR / "w2a_520_factors_leaderboard.csv")
        run_clustering(base, df_lb)
        return
    p1 = json.load(open(W2A_DIR / "_part1_manifest.json", encoding="utf-8"))
    p2 = json.load(open(W2A_DIR / "_part2_manifest.json", encoding="utf-8"))
    manifest = p1 + p2
    with open(W2A_DIR / "w2a_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    base = np.load(W2A_DIR / "w2a_eval_base.npz")
    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    fwd_net = {H: base[f"fwd_net_{H}"] for H in HORIZONS}
    csi_fwd = {H: base[f"csi300_fwd_{H}"] for H in HORIZONS}

    tracks = {
        "TA_W5": base["mask_ta_win5"],
        "TB_W5": base["mask_tb_win5"],
        "TA_D0": base["mask_ta_day0"],
        "TB_D0": base["mask_tb_day0"],
    }
    eras = {
        "All": np.ones(len(u_dates), dtype=bool),
        "Guard": u_dates <= "2020-12-31",
        "IS": (u_dates >= "2021-01-01") & (u_dates <= "2024-12-31"),
        "OOS": u_dates >= "2025-01-01",
    }

    print(f"[Step2] Evaluating {len(manifest)} factors across 4 tracks x 5 horizons x 3 eras...", flush=True)
    rows = []
    for idx, item in enumerate(manifest):
        fn = item["factor"]
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        if not fp.exists():
            continue
        mat = np.load(fp)
        day_res, cov_pct, med_tie5 = _eval_single_factor_all_days(mat, eval_pool, fwd_net, csi_fwd)

        row = {
            "factor": fn,
            "domain": item["domain"],
            "granularity": item["granularity"],
            "cov_pct": round(cov_pct * 100.0, 2),
            "med_top5_tie": round(med_tie5, 1),
        }

        best_wr = 0.0
        best_wr_cell = ""
        best_wr_n = 0
        best_wr_ret = np.nan

        for tr_name, tr_m in tracks.items():
            for H in HORIZONS:
                dH = day_res[H]
                for era_name, era_m in eras.items():
                    m_te = tr_m & era_m
                    # Record full grid for All; for eras record 10d and 20d (key policy-bottom horizons) + 5d/15d/30d on TA_W5/TB_W5
                    if era_name == "All" or (tr_name in ("TA_W5", "TB_W5") and H in (5, 10, 15, 20, 30)) or (tr_name in ("TA_D0", "TB_D0") and H in (10, 20)):
                        n_ic, mu_ic, icir = _agg_ic(dH["ic"], m_te)
                        n5, mu5, wr5, pay5 = _agg_stats(dH["r5"], m_te)
                        _, mu_ex5, _, _ = _agg_stats(dH["ex5"], m_te)
                        row[f"{tr_name}_{H}d_{era_name}_n"] = n5
                        row[f"{tr_name}_{H}d_{era_name}_IC"] = round(mu_ic, 4) if np.isfinite(mu_ic) else np.nan
                        if era_name == "All":
                            row[f"{tr_name}_{H}d_{era_name}_ICIR"] = round(icir, 3) if np.isfinite(icir) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T5Ret"] = round(mu5, 2) if np.isfinite(mu5) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T5WR"] = round(wr5, 1) if np.isfinite(wr5) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T5Ex300"] = round(mu_ex5, 2) if np.isfinite(mu_ex5) else np.nan
                        if era_name == "All":
                            row[f"{tr_name}_{H}d_{era_name}_T5Pay"] = round(pay5, 2) if np.isfinite(pay5) else np.nan
                            n3, mu3, wr3, pay3 = _agg_stats(dH["r3"], m_te)
                            n10, mu10, wr10, pay10 = _agg_stats(dH["r10"], m_te)
                            row[f"{tr_name}_{H}d_{era_name}_T3Ret"] = round(mu3, 2) if np.isfinite(mu3) else np.nan
                            row[f"{tr_name}_{H}d_{era_name}_T3WR"] = round(wr3, 1) if np.isfinite(wr3) else np.nan
                            row[f"{tr_name}_{H}d_{era_name}_T3Pay"] = round(pay3, 2) if np.isfinite(pay3) else np.nan
                            row[f"{tr_name}_{H}d_{era_name}_T10Ret"] = round(mu10, 2) if np.isfinite(mu10) else np.nan
                            row[f"{tr_name}_{H}d_{era_name}_T10WR"] = round(wr10, 1) if np.isfinite(wr10) else np.nan

                            # Track best win rate cell (require meaningful sample & stock-level discrimination)
                            min_req = 10 if tr_name.endswith("D0") else 25
                            for tk_lbl, n_tk, wr_tk, mu_tk in [("T3", n3, wr3, mu3), ("T5", n5, wr5, mu5), ("T10", n10, wr10, mu10)]:
                                if n_tk >= min_req and np.isfinite(wr_tk) and wr_tk > best_wr:
                                    best_wr = wr_tk
                                    best_wr_cell = f"{tr_name}_{H}d_{tk_lbl}"
                                    best_wr_n = n_tk
                                    best_wr_ret = mu_tk

        # Composite Steel Score (rewarding 3-era IC consistency + Track A & B Top5 Excess/WR + non-degenerate selection)
        def _g(k, default=0.0):
            v = row.get(k, default)
            return float(v) if (v is not None and np.isfinite(v)) else default

        ic_g = 0.5 * (_g("TA_W5_10d_Guard_IC") + _g("TA_W5_20d_Guard_IC"))
        ic_i = 0.5 * (_g("TA_W5_10d_IS_IC") + _g("TA_W5_20d_IS_IC"))
        ic_o = 0.5 * (_g("TA_W5_10d_OOS_IC") + _g("TA_W5_20d_OOS_IC"))
        tb_ic_g = 0.5 * (_g("TB_W5_10d_Guard_IC") + _g("TB_W5_20d_Guard_IC"))
        tb_ic_i = 0.5 * (_g("TB_W5_10d_IS_IC") + _g("TB_W5_20d_IS_IC"))
        tb_ic_o = 0.5 * (_g("TB_W5_10d_OOS_IC") + _g("TB_W5_20d_OOS_IC"))

        min_era_ic_a = min(ic_g, ic_i, ic_o)
        min_era_ic_b = min(tb_ic_g, tb_ic_i, tb_ic_o)
        mean_ic_ab = 0.5 * (0.5 * (_g("TA_W5_10d_All_IC") + _g("TA_W5_20d_All_IC")) + 0.5 * (_g("TB_W5_10d_All_IC") + _g("TB_W5_20d_All_IC")))

        ex_a = 0.5 * (_g("TA_W5_10d_All_T5Ex300") + _g("TA_W5_20d_All_T5Ex300"))
        ex_b = 0.5 * (_g("TB_W5_10d_All_T5Ex300") + _g("TB_W5_20d_All_T5Ex300"))
        wr_a = 0.5 * (_g("TA_W5_10d_All_T5WR") + _g("TA_W5_20d_All_T5WR"))
        wr_b = 0.5 * (_g("TB_W5_10d_All_T5WR") + _g("TB_W5_20d_All_T5WR"))
        wr_d0_b = 0.5 * (_g("TB_D0_10d_All_T5WR") + _g("TB_D0_20d_All_T5WR"))
        ex_d0_b = 0.5 * (_g("TB_D0_10d_All_T5Ex300") + _g("TB_D0_20d_All_T5Ex300"))

        era_pos_cnt = sum(x > 0.0 for x in (ic_g, ic_i, ic_o, tb_ic_g, tb_ic_i, tb_ic_o))
        # Penalize if coverage < 15% or huge tie groups (binary flags > 25)
        hygiene_ok = (cov_pct >= 0.15) and (med_tie5 <= 25.0) and (_g("TA_W5_20d_All_n") >= 40)

        steel_score = (
            120.0 * mean_ic_ab
            + 60.0 * (min_era_ic_a + min_era_ic_b)
            + 0.8 * (ex_a + ex_b)
            + 0.4 * ex_d0_b
            + 0.15 * ((wr_a - 55.0) + (wr_b - 55.0))
            + 0.10 * (wr_d0_b - 60.0)
            + 0.5 * era_pos_cnt
        )
        if not hygiene_ok:
            steel_score -= 50.0

        row["era_pos_ic_cnt_of6"] = era_pos_cnt
        row["best_wr_pct"] = round(best_wr, 1)
        row["best_wr_cell"] = best_wr_cell
        row["best_wr_n"] = best_wr_n
        row["best_wr_mean_ret_pct"] = round(best_wr_ret, 2) if np.isfinite(best_wr_ret) else np.nan
        row["hit_70_plus"] = bool(best_wr >= 70.0)
        row["hit_80_plus"] = bool(best_wr >= 80.0)
        row["hygiene_ok"] = bool(hygiene_ok)
        row["steel_score"] = round(steel_score, 4)
        rows.append(row)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(manifest):
            print(f"  Evaluated {idx+1}/{len(manifest)} factors in {time.time()-t0:.1f}s", flush=True)

    df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
    df_lb["rank"] = np.arange(1, len(df_lb) + 1)
    df_lb.to_csv(W2A_DIR / "w2a_520_factors_leaderboard.csv", index=False, encoding="utf-8-sig")
    run_clustering(base, df_lb)
    print(f"[Step2 Total] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
