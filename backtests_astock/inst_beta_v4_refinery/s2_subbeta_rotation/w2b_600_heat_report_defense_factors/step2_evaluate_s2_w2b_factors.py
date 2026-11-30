#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_evaluate_s2_w2b_factors.py
Vectorized three-era (Guard 16-20 / IS 21-24 / OOS 25-26) & multi-regime
(All 530d / Uni 339d / Fast 191d / Def 30d / DefStrict 16d / TmtRev 74d)
blind evaluator for all 640 S2_SubBetaRotation W2B factors (`b1_..b7_`),
strictly verifying zero collision with W2A's 587 factors (`d1_..d8_`).
Outputs:
  - `s2_w2b_manifest.json`
  - `w2b_600_factors_leaderboard.csv`
  - `_top120_candidates.json`
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2b_common import TMP_SLICE_DIR, W2A_DIR, W2B_DIR, check_mem

HORIZONS = (10, 15, 20, 30)


def _exact_tied_topk_return(vals: np.ndarray, y: np.ndarray, k: int) -> tuple[float, int]:
    n = len(vals)
    if n < k:
        return np.nan, n
    ord_i = np.argsort(-vals, kind="mergesort")
    sv = vals[ord_i]
    sy = y[ord_i]
    kth_val = sv[k - 1]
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


def _eval_single_factor(
    mat: np.ndarray,
    eval_pool: np.ndarray,
    fwd_net: dict[int, np.ndarray],
    csi_fwd: dict[int, np.ndarray],
    ew_fwd: dict[int, np.ndarray],
) -> tuple[dict, float, float]:
    M, _ = mat.shape
    covs: list[float] = []
    ties5: list[int] = []
    out = {}
    for H in HORIZONS:
        out[H] = {
            "ic": np.full(M, np.nan, dtype=np.float32),
            "r3": np.full(M, np.nan, dtype=np.float32),
            "r5": np.full(M, np.nan, dtype=np.float32),
            "r10": np.full(M, np.nan, dtype=np.float32),
            "ex300_5": np.full(M, np.nan, dtype=np.float32),
            "exew_5": np.full(M, np.nan, dtype=np.float32),
        }

    for t in range(M):
        pm = eval_pool[t]
        n_pool = int(pm.sum())
        if n_pool < 20:
            continue
        xt = mat[t]
        fin_x = pm & np.isfinite(xt)
        n_fx = int(fin_x.sum())
        if n_fx == 0:
            continue
        covs.append(n_fx / float(n_pool))
        if n_fx < 20 or float(np.std(xt[fin_x])) <= 1e-9:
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
            ew = float(ew_fwd[H][t])
            if np.isfinite(c3):
                out[H]["ex300_5"][t] = np.float32(r5 - c3)
            if np.isfinite(ew):
                out[H]["exew_5"][t] = np.float32(r5 - ew)
            if H == 20:
                ties5.append(tie5)

    cov_pct = float(np.mean(covs)) if covs else 0.0
    med_tie5 = float(np.median(ties5)) if ties5 else 9999.0
    return out, cov_pct, med_tie5


def _agg_stats(arr: np.ndarray, mask: np.ndarray) -> tuple[int, float, float, float]:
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
        payoff = min(9.99, float(np.mean(wins)) / max(abs(float(np.mean(losses))), 1e-6))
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


def build_candidate_clusters(base, df_lb: pd.DataFrame) -> None:
    df_hyg = df_lb[df_lb["hygiene_ok"]].copy()
    cand_df = df_hyg.head(120)
    cands = cand_df["factor"].tolist()
    if len(cands) < 60:
        extra = [f for f in df_lb["factor"].tolist() if f not in set(cands)]
        cands.extend(extra[: 120 - len(cands)])

    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    ev_rows = np.flatnonzero(u_dates >= "2021-01-01")[::2]

    rk_vecs: dict[str, np.ndarray] = {}
    for fn in cands:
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

    k = len(cands)
    corr_mat = np.eye(k, dtype=np.float32)
    for i in range(k):
        vi = rk_vecs[cands[i]]
        for j in range(i + 1, k):
            vj = rk_vecs[cands[j]]
            ok = np.isfinite(vi) & np.isfinite(vj)
            if ok.sum() >= 100:
                a, b = vi[ok], vj[ok]
                sa, sb = a.std(), b.std()
                if sa > 1e-6 and sb > 1e-6:
                    c = float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))
                    corr_mat[i, j] = corr_mat[j, i] = c

    out = {
        "total_factors_evaluated": len(df_lb),
        "hygiene_pass_count": int(df_lb["hygiene_ok"].sum()),
        "hit_65_plus_count": int((df_lb["best_wr_pct"] >= 65.0).sum()),
        "hit_70_plus_count": int((df_lb["best_wr_pct"] >= 70.0).sum()),
        "hit_75_plus_count": int((df_lb["best_wr_pct"] >= 75.0).sum()),
        "candidates": cands,
        "corr_matrix": np.round(corr_mat, 4).tolist(),
    }
    with open(W2B_DIR / "_top120_candidates.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(
        f"[Step2 W2B DONE] {len(df_lb)} factors | hygiene={out['hygiene_pass_count']} | "
        f"WR>=65%={out['hit_65_plus_count']} | WR>=70%={out['hit_70_plus_count']} | WR>=75%={out['hit_75_plus_count']}",
        flush=True,
    )


def compute_buy_side_steel_score(row: dict) -> tuple[bool, float]:
    def _g(k, default=0.0):
        v = row.get(k, default)
        return float(v) if (v is not None and pd.notna(v) and np.isfinite(v)) else default

    def _gnan(k):
        v = row.get(k, np.nan)
        return float(v) if (v is not None and pd.notna(v) and np.isfinite(v)) else np.nan

    scope = row.get("era_scope", "10y_full")
    is_21 = scope in ("2021_plus_only", "2024_plus_eps")
    ic_g = 0.5 * (_gnan("All_10d_Guard_IC") + _gnan("All_20d_Guard_IC"))
    ic_i = 0.5 * (_gnan("All_10d_IS_IC") + _gnan("All_20d_IS_IC"))
    ic_o = 0.5 * (_gnan("All_10d_OOS_IC") + _gnan("All_20d_OOS_IC"))
    era_ics = [x for x in ([ic_i, ic_o] if is_21 else [ic_g, ic_i, ic_o]) if np.isfinite(x)]

    ic_uni = 0.5 * (_g("Uni_10d_All_IC") + _g("Uni_20d_All_IC"))
    ic_fast = 0.5 * (_g("Fast_10d_All_IC") + _g("Fast_20d_All_IC"))
    ic_all = 0.5 * (_g("All_10d_All_IC") + _g("All_20d_All_IC"))
    min_era_ic = min(era_ics) if era_ics else -0.10
    min_reg_ic = min(ic_uni, ic_fast)

    t5ret_all = 0.5 * (_g("All_10d_All_T5Ret") + _g("All_20d_All_T5Ret"))
    t5ret_20 = _g("All_20d_All_T5Ret")
    t5ret_uni = 0.5 * (_g("Uni_10d_All_T5Ret") + _g("Uni_20d_All_T5Ret"))
    t5ret_fast = 0.5 * (_g("Fast_10d_All_T5Ret") + _g("Fast_20d_All_T5Ret"))
    exew_all = 0.5 * (_g("All_10d_All_T5ExEW") + _g("All_20d_All_T5ExEW"))
    exew_20 = _g("All_20d_All_T5ExEW")
    exew_uni = 0.5 * (_g("Uni_10d_All_T5ExEW") + _g("Uni_20d_All_T5ExEW"))
    exew_fast = 0.5 * (_g("Fast_10d_All_T5ExEW") + _g("Fast_20d_All_T5ExEW"))

    def_ex = max(0.0, _g("Def_10d_All_T5ExEW"))
    rev_ex = max(0.0, _g("TmtRev_20d_All_T5ExEW"))

    wr_all = 0.5 * (_g("All_10d_All_T5WR") + _g("All_20d_All_T5WR"))
    wr_uni = 0.5 * (_g("Uni_10d_All_T5WR") + _g("Uni_20d_All_T5WR"))
    wr_fast = 0.5 * (_g("Fast_10d_All_T5WR") + _g("Fast_20d_All_T5WR"))
    best_wr = _g("best_wr_pct", 45.0)

    era_pos_cnt = sum(x > 0.0 for x in era_ics)
    era_avail = len(era_ics)
    reg_pos_cnt = sum(x > 0.0 for x in (ic_uni, ic_fast))

    cov_pct = _g("cov_pct") / 100.0
    med_tie5 = _g("med_top5_tie", 9999.0)
    min_n_req = 20 if scope == "2024_plus_eps" else (35 if is_21 else 40)
    oos_n = _g("All_20d_OOS_n")
    hygiene_ok = (cov_pct >= 0.15) and (med_tie5 <= 20.0) and (_g("All_20d_All_n") >= min_n_req) and (oos_n >= 45) and np.isfinite(ic_o)

    oos_ic_20 = _g("All_20d_OOS_IC")
    oos_exew_20 = _g("All_20d_OOS_T5ExEW")
    oos_ret_20 = _g("All_20d_OOS_T5Ret")
    steel_score = (
        65.0 * ic_all
        + 35.0 * min_era_ic
        + 25.0 * oos_ic_20
        + 30.0 * min_reg_ic
        + 2.5 * exew_all
        + 1.8 * t5ret_all
        + 1.2 * min(4.0, max(-3.0, oos_exew_20))
        + 0.8 * min(4.0, max(-3.0, oos_ret_20))
        + 1.0 * max(t5ret_uni, t5ret_fast)
        + 0.8 * min(exew_uni, exew_fast)
        + min(0.8, 0.12 * def_ex + 0.12 * rev_ex)
        + 0.25 * (wr_all - 46.0)
        + 0.15 * (max(wr_uni, wr_fast) - 46.0)
        + 0.08 * (best_wr - 50.0)
        + 1.0 * (era_pos_cnt / max(era_avail, 1))
        + 0.6 * (reg_pos_cnt / 2.0)
    )
    if t5ret_20 < -0.15 and max(_g("Uni_20d_All_T5Ret"), _g("Fast_20d_All_T5Ret")) < 0.0 and exew_20 < 0.10:
        steel_score -= 8.0
    if oos_ic_20 < 0.0 and oos_exew_20 < 0.0:
        steel_score -= 6.0
    if not hygiene_ok:
        steel_score -= 50.0

    row["era_pos_ic_cnt"] = era_pos_cnt
    row["era_avail_cnt"] = era_avail
    row["reg_pos_ic_cnt"] = reg_pos_cnt
    row["hygiene_ok"] = bool(hygiene_ok)
    row["steel_score"] = round(steel_score, 4)
    return hygiene_ok, steel_score


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    base = np.load(W2B_DIR / "s2_w2b_eval_base.npz")

    if args.rescore_only:
        df_old = pd.read_csv(W2B_DIR / "w2b_600_factors_leaderboard.csv")
        rows = df_old.to_dict(orient="records")
        for r in rows:
            compute_buy_side_steel_score(r)
        df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
        df_lb["rank"] = np.arange(1, len(df_lb) + 1)
        df_lb.to_csv(W2B_DIR / "w2b_600_factors_leaderboard.csv", index=False, encoding="utf-8-sig")
        build_candidate_clusters(base, df_lb)
        print(f"[Step2 Rescore DONE] {time.time()-t0:.1f}s", flush=True)
        return

    manifest = []
    for p_nm in ("_part1_manifest.json", "_part2_manifest.json", "_part3_manifest.json"):
        manifest.extend(json.load(open(W2B_DIR / p_nm, encoding="utf-8")))
    names_w2b = [m["factor"] for m in manifest]
    assert len(names_w2b) >= 600, f"Need >=600 W2B factors, got {len(names_w2b)}"
    assert len(names_w2b) == len(set(names_w2b)), "Duplicate factor names inside W2B!"
    w2a_names = {m["factor"] for m in json.load(open(W2A_DIR / "s2_w2a_manifest.json", encoding="utf-8"))}
    assert not (set(names_w2b) & w2a_names), f"Collision with W2A factors: {set(names_w2b) & w2a_names}"
    with open(W2B_DIR / "s2_w2b_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    fwd_net = {H: base[f"fwd_net_{H}"] for H in HORIZONS}
    csi_fwd = {H: base[f"csi300_fwd_{H}"] for H in HORIZONS}
    ew_fwd = {H: base[f"pool_ew_fwd_{H}"] for H in HORIZONS}

    regimes = {
        "All": base["mask_all"],
        "Uni": base["mask_unipolar"],
        "Fast": base["mask_fastrot"],
        "Def": base["mask_defense"],
        "DefStrict": base["mask_defense_strict"],
        "TmtRev": base["mask_tmt_rebound"],
    }
    eras = {
        "All": np.ones(len(u_dates), dtype=bool),
        "Guard": u_dates <= "2020-12-31",
        "IS": (u_dates >= "2021-01-01") & (u_dates <= "2024-12-31"),
        "OOS": u_dates >= "2025-01-01",
    }

    print(f"[Step2 W2B] Evaluating {len(manifest)} factors (combined W2A+W2B={len(w2a_names)+len(manifest)}) across 6 regimes x 4 horizons x 3 eras...", flush=True)
    rows = []
    for idx, item in enumerate(manifest):
        fn = item["factor"]
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        if not fp.exists():
            raise FileNotFoundError(f"Missing factor slice: {fp}")
        mat = np.load(fp)
        day_res, cov_pct, med_tie5 = _eval_single_factor(mat, eval_pool, fwd_net, csi_fwd, ew_fwd)

        row = {
            "factor": fn,
            "domain": item["domain"],
            "granularity": item["granularity"],
            "era_scope": item.get("era_scope", "10y_full"),
            "cov_pct": round(cov_pct * 100.0, 2),
            "med_top5_tie": round(med_tie5, 1),
        }

        best_wr = 0.0
        best_wr_cell = ""
        best_wr_n = 0
        best_wr_ret = np.nan

        for reg_nm, reg_m in regimes.items():
            is_diag = reg_nm in ("Def", "DefStrict", "TmtRev")
            for H in HORIZONS:
                if is_diag and H not in (10, 20):
                    continue
                dH = day_res[H]
                for era_nm, era_m in eras.items():
                    if is_diag and era_nm != "All":
                        continue
                    if reg_nm != "All" and era_nm != "All" and H not in (10, 20):
                        continue
                    if reg_nm == "All" and era_nm != "All" and H not in (10, 20):
                        continue
                    m_te = reg_m & era_m
                    _, mu_ic, icir = _agg_ic(dH["ic"], m_te)
                    n5, mu5, wr5, pay5 = _agg_stats(dH["r5"], m_te)
                    _, mu_ex300, _, _ = _agg_stats(dH["ex300_5"], m_te)
                    _, mu_exew, _, _ = _agg_stats(dH["exew_5"], m_te)

                    pfx = f"{reg_nm}_{H}d_{era_nm}"
                    row[f"{pfx}_n"] = n5
                    row[f"{pfx}_IC"] = round(mu_ic, 4) if np.isfinite(mu_ic) else np.nan
                    if era_nm == "All":
                        row[f"{pfx}_ICIR"] = round(icir, 3) if np.isfinite(icir) else np.nan
                    row[f"{pfx}_T5Ret"] = round(mu5, 2) if np.isfinite(mu5) else np.nan
                    row[f"{pfx}_T5WR"] = round(wr5, 1) if np.isfinite(wr5) else np.nan
                    row[f"{pfx}_T5Ex300"] = round(mu_ex300, 2) if np.isfinite(mu_ex300) else np.nan
                    row[f"{pfx}_T5ExEW"] = round(mu_exew, 2) if np.isfinite(mu_exew) else np.nan

                    if era_nm == "All":
                        row[f"{pfx}_T5Pay"] = round(pay5, 2) if np.isfinite(pay5) else np.nan
                        n3, mu3, wr3, pay3 = _agg_stats(dH["r3"], m_te)
                        n10, mu10, wr10, _ = _agg_stats(dH["r10"], m_te)
                        row[f"{pfx}_T3Ret"] = round(mu3, 2) if np.isfinite(mu3) else np.nan
                        row[f"{pfx}_T3WR"] = round(wr3, 1) if np.isfinite(wr3) else np.nan
                        row[f"{pfx}_T3Pay"] = round(pay3, 2) if np.isfinite(pay3) else np.nan
                        row[f"{pfx}_T10Ret"] = round(mu10, 2) if np.isfinite(mu10) else np.nan
                        row[f"{pfx}_T10WR"] = round(wr10, 1) if np.isfinite(wr10) else np.nan

                        min_req = 12 if reg_nm == "DefStrict" else (18 if reg_nm in ("Def", "TmtRev") else (25 if reg_nm == "All" else 20))
                        for tk_lbl, n_tk, wr_tk, mu_tk in [("T3", n3, wr3, mu3), ("T5", n5, wr5, mu5), ("T10", n10, wr10, mu10)]:
                            if n_tk >= min_req and np.isfinite(wr_tk) and wr_tk > best_wr:
                                best_wr = wr_tk
                                best_wr_cell = f"{reg_nm}_{H}d_{tk_lbl}"
                                best_wr_n = n_tk
                                best_wr_ret = mu_tk

        row["best_wr_pct"] = round(best_wr, 1)
        row["best_wr_cell"] = best_wr_cell
        row["best_wr_n"] = best_wr_n
        row["best_wr_mean_ret_pct"] = round(best_wr_ret, 2) if np.isfinite(best_wr_ret) else np.nan
        compute_buy_side_steel_score(row)
        rows.append(row)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(manifest):
            print(f"  Evaluated {idx+1}/{len(manifest)} factors in {time.time()-t0:.1f}s", flush=True)

    df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
    df_lb["rank"] = np.arange(1, len(df_lb) + 1)
    df_lb.to_csv(W2B_DIR / "w2b_600_factors_leaderboard.csv", index=False, encoding="utf-8-sig")
    build_candidate_clusters(base, df_lb)
    check_mem("step2_evaluate_s2_w2b")
    print(f"[Step2 W2B Total] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
