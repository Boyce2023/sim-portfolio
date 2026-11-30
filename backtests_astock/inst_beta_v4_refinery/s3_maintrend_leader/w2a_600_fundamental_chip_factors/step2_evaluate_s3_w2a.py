#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_evaluate_s3_w2a.py
Industry-neutral weekly cross-sectional evaluator (2016-2026, `REBAL_STEP = 5`)
for all 600+ Strategy 3 (`S3_MainTrendLeader`) W2A PIT factors across:
  - Horizons: 20d, 40d, 60d, 90d realizable [T+1 adj_open -> T+H adj_close] net of 30bps
  - Pools: `eval_pool` (amt20 >= 2.0yi, buyable_T1) & `s3_trend_pool` (primary-uptrend breakout pool)
  - Slices: Full (16-26), IS (16-23), OOS24 (24-26), OOS25 (25-26), and all 6 historical eras
  - Breakout Hit Rate: Hit40% (Top-10 fraction achieving >= +40% peak gain in [T+20..T+90])
Outputs:
  - `s3_w2a_manifest.json`
  - `w2a_600_factors_leaderboard.csv`
  - `_top180_candidates.json` (balanced 7-domain hygiene_ok_10y candidates + Spearman corr matrix)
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
from s3_w2a_common import ERA_DEFS, TMP_SLICE_DIR, W2A_DIR, check_mem


HORIZONS = (20, 40, 60, 90)
TREND_HORIZONS = (40, 60)
ERA_SHORT = [
    ("Era1", "mask_Era1_16_17_Consumer"),
    ("Era2", "mask_Era2_19_20_PharmaCons"),
    ("Era3", "mask_Era3_21_NewEnergyCyc"),
    ("Era4", "mask_Era4_22_CoalEnergy"),
    ("Era5", "mask_Era5_23_DividendSOE"),
    ("Era6", "mask_Era6_24_26_TechMfg"),
]
DOMAINS_ALL = [
    "A1_Tenbagger_Inflection",
    "A2_InvertedU_Fundamental_Sweet",
    "A3_NewFace_vs_Wave2_PM",
    "A4_Supply_FCF_Dividend_Ballast",
    "A5_Trend_Structure_Breakout",
    "A6_Valuation_PEG_G1G4",
    "A7_CrossDomain_PreInteraction",
]


def _exact_tied_topk_mean(vals: np.ndarray, y: np.ndarray, k: int) -> tuple[float, int]:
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


def _rank_corr(xv: np.ndarray, yv: np.ndarray) -> float:
    rx = rankdata(xv, method="average")
    ry = rankdata(yv, method="average")
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else np.nan


def _eval_single_factor(
    mat: np.ndarray,
    u_dates: np.ndarray,
    eval_pool: np.ndarray,
    trend_pool: np.ndarray,
    fwd_net: dict[int, np.ndarray],
    fwd_max: np.ndarray,
    csi_fwd: dict[int, np.ndarray],
    pew_fwd: dict[int, np.ndarray],
) -> tuple[dict, dict, dict]:
    M, _ = mat.shape
    covs: list[float] = []
    ties10: list[int] = []
    ties5: list[int] = []
    active_days = np.zeros(M, dtype=bool)

    all_d = {
        H: {
            "ic": np.full(M, np.nan, dtype=np.float32),
            "r10": np.full(M, np.nan, dtype=np.float32),
            "exew10": np.full(M, np.nan, dtype=np.float32),
            "ex300_10": np.full(M, np.nan, dtype=np.float32),
            "r5": np.full(M, np.nan, dtype=np.float32),
            "exew5": np.full(M, np.nan, dtype=np.float32),
        }
        for H in HORIZONS
    }
    all_hit40_10 = np.full(M, np.nan, dtype=np.float32)

    tr_d = {
        H: {
            "ic": np.full(M, np.nan, dtype=np.float32),
            "r10": np.full(M, np.nan, dtype=np.float32),
            "exew10": np.full(M, np.nan, dtype=np.float32),
        }
        for H in TREND_HORIZONS
    }
    tr_hit40_10 = np.full(M, np.nan, dtype=np.float32)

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
        active_days[t] = True

        for H in HORIZONS:
            yt = fwd_net[H][t]
            valid = fin_x & np.isfinite(yt)
            if int(valid.sum()) < 20:
                continue
            xv = xt[valid].astype(np.float64)
            yv = yt[valid].astype(np.float64)
            if float(np.std(xv)) <= 1e-9 or float(np.std(yv)) <= 1e-9:
                continue
            ic_v = _rank_corr(xv, yv)
            if np.isfinite(ic_v):
                all_d[H]["ic"][t] = np.float32(ic_v)
            r10, tie10 = _exact_tied_topk_mean(xv, yv, 10)
            r5, tie5 = _exact_tied_topk_mean(xv, yv, 5)
            all_d[H]["r10"][t] = np.float32(r10)
            all_d[H]["r5"][t] = np.float32(r5)
            ew = float(pew_fwd[H][t])
            c3 = float(csi_fwd[H][t])
            if np.isfinite(ew):
                all_d[H]["exew10"][t] = np.float32(r10 - ew)
                all_d[H]["exew5"][t] = np.float32(r5 - ew)
            if np.isfinite(c3):
                all_d[H]["ex300_10"][t] = np.float32(r10 - c3)
            if H == 60:
                ties10.append(tie10)
                ties5.append(tie5)

        ym = fwd_max[t]
        vm = fin_x & np.isfinite(ym)
        if int(vm.sum()) >= 20:
            xm = xt[vm].astype(np.float64)
            if float(np.std(xm)) > 1e-9:
                h_flag = (ym[vm] >= 0.40).astype(np.float64) * 100.0
                h10, _ = _exact_tied_topk_mean(xm, h_flag, 10)
                all_hit40_10[t] = np.float32(h10)

        # S3 trend breakout pool evaluation (40d / 60d + Hit40)
        tm = trend_pool[t] & np.isfinite(xt)
        if int(tm.sum()) >= 15 and float(np.std(xt[tm])) > 1e-9:
            for H in TREND_HORIZONS:
                yt = fwd_net[H][t]
                vt = tm & np.isfinite(yt)
                if int(vt.sum()) < 15:
                    continue
                xv = xt[vt].astype(np.float64)
                yv = yt[vt].astype(np.float64)
                if float(np.std(xv)) <= 1e-9 or float(np.std(yv)) <= 1e-9:
                    continue
                ic_t = _rank_corr(xv, yv)
                if np.isfinite(ic_t):
                    tr_d[H]["ic"][t] = np.float32(ic_t)
                r10_t, _ = _exact_tied_topk_mean(xv, yv, 10)
                tr_d[H]["r10"][t] = np.float32(r10_t)
                ew = float(pew_fwd[H][t])
                if np.isfinite(ew):
                    tr_d[H]["exew10"][t] = np.float32(r10_t - ew)
            vtm = tm & np.isfinite(ym)
            if int(vtm.sum()) >= 15 and float(np.std(xt[vtm])) > 1e-9:
                ht10, _ = _exact_tied_topk_mean(xt[vtm].astype(np.float64), (ym[vtm] >= 0.40).astype(np.float64) * 100.0, 10)
                tr_hit40_10[t] = np.float32(ht10)

    act_dates = u_dates[active_days]
    meta_cov = {
        "cov_pct": round(float(np.mean(covs)) * 100.0, 2) if covs else 0.0,
        "cov_start": str(act_dates[0]) if len(act_dates) > 0 else "",
        "cov_end": str(act_dates[-1]) if len(act_dates) > 0 else "",
        "active_weeks": int(active_days.sum()),
        "med_top10_tie": round(float(np.median(ties10)), 1) if ties10 else 9999.0,
        "med_top5_tie": round(float(np.median(ties5)), 1) if ties5 else 9999.0,
    }
    all_d["_hit40"] = all_hit40_10
    tr_d["_hit40"] = tr_hit40_10
    return all_d, tr_d, meta_cov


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


def _agg_ret(arr: np.ndarray, mask: np.ndarray) -> tuple[int, float, float, float]:
    v = arr[mask]
    v = v[np.isfinite(v)].astype(np.float64)
    n = len(v)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    mu = float(np.mean(v)) * 100.0
    wr = float(np.mean(v > 0.0)) * 100.0
    wins, losses = v[v > 0.0], v[v <= 0.0]
    if len(wins) == 0:
        pay = 0.0
    elif len(losses) == 0:
        pay = 9.99
    else:
        pay = min(9.99, float(np.mean(wins)) / max(abs(float(np.mean(losses))), 1e-6))
    return n, mu, wr, pay


def _agg_mean_pct(arr: np.ndarray, mask: np.ndarray) -> float:
    v = arr[mask]
    v = v[np.isfinite(v)].astype(np.float64)
    return float(np.mean(v)) if len(v) >= 3 else np.nan


def score_s3_factor(row: dict, hit40_base_all: float, hit40_base_tr: float) -> tuple[bool, bool, float]:
    def _g(k, default=0.0):
        v = row.get(k, default)
        return float(v) if (v is not None and pd.notna(v) and np.isfinite(v)) else default

    def _gn(k):
        v = row.get(k, np.nan)
        return float(v) if (v is not None and pd.notna(v) and np.isfinite(v)) else np.nan

    is_10y = (row.get("era_scope", "10y_full") == "10y_full")
    era_ics = []
    era_exs = []
    for e_nm, _ in ERA_SHORT:
        ic_e = 0.5 * (_gn(f"{e_nm}_40d_IC") + _gn(f"{e_nm}_60d_IC"))
        ex_e = 0.5 * (_gn(f"{e_nm}_40d_T10ExEW") + _gn(f"{e_nm}_60d_T10ExEW"))
        if np.isfinite(ic_e):
            era_ics.append(ic_e)
        if np.isfinite(ex_e):
            era_exs.append(ex_e)

    era_avail = len(era_ics)
    era_pos_ic = sum(x > 0.0 for x in era_ics)
    era_pos_ex = sum(x > 0.0 for x in era_exs)
    era_pos_cnt = era_pos_ic

    ic_full_40_60 = 0.5 * (_g("Full_40d_IC") + _g("Full_60d_IC"))
    ic_full_90 = _g("Full_90d_IC")
    ic_is = 0.5 * (_gn("IS_40d_IC") + _gn("IS_60d_IC"))
    ic_oos = 0.5 * (_gn("OOS24_40d_IC") + _gn("OOS24_60d_IC"))
    ic_tr = 0.5 * (_g("Trend_40d_IC") + _g("Trend_60d_IC"))

    ex_full = 0.5 * (_g("Full_40d_T10ExEW") + _g("Full_60d_T10ExEW"))
    ex_is = 0.5 * (_g("IS_40d_T10ExEW") + _g("IS_60d_T10ExEW"))
    ex_oos = 0.5 * (_g("OOS24_40d_T10ExEW") + _g("OOS24_60d_T10ExEW"))
    ex_tr = 0.5 * (_g("Trend_40d_T10ExEW") + _g("Trend_60d_T10ExEW"))

    wr_ex = 0.5 * (_g("Full_40d_T10ExWR") + _g("Full_60d_T10ExWR"))
    wr_abs = 0.5 * (_g("Full_40d_T10WR") + _g("Full_60d_T10WR"))

    hit40_all = _g("Full_Hit40_T10", hit40_base_all)
    hit40_tr = _g("Trend_Hit40_T10", hit40_base_tr)
    hit40_lift = 0.5 * ((hit40_all - hit40_base_all) + (hit40_tr - hit40_base_tr))

    min_era_ic = min(era_ics) if era_ics else -0.05
    min_era_ex = min(era_exs) if era_exs else -5.0
    is_oos_min_ic = min(x for x in (ic_is, ic_oos) if np.isfinite(x)) if (np.isfinite(ic_is) or np.isfinite(ic_oos)) else -0.05

    cov_pct = _g("cov_pct") / 100.0
    med_tie10 = _g("med_top10_tie", 9999.0)
    cov_start = str(row.get("cov_start", "") or "")
    cov_end = str(row.get("cov_end", "") or "")

    hygiene_ok = (cov_pct >= 0.10) and (med_tie10 <= 20.0) and (_g("Full_60d_n") >= 40)
    hygiene_ok_10y = (
        is_10y
        and (cov_start != "" and cov_start <= "2017-01-01")
        and (cov_end != "" and cov_end >= "2026-01-01")
        and (cov_pct >= 0.15)
        and (med_tie10 <= 20.0)
        and (_g("Full_60d_n") >= 400)
        and (_g("IS_60d_n") >= 250)
        and (_g("OOS24_60d_n") >= 80)
        and (era_avail == 6)
    )

    steel_score = (
        65.0 * ic_full_40_60
        + 25.0 * ic_full_90
        + 35.0 * is_oos_min_ic
        + 35.0 * min_era_ic
        + 25.0 * ic_tr
        + 0.70 * ex_full
        + 0.50 * min(ex_is, ex_oos)
        + 0.35 * ex_tr
        + 0.18 * max(-10.0, min_era_ex)
        + 0.15 * (wr_ex - 50.0)
        + 0.08 * (wr_abs - 50.0)
        + 0.25 * hit40_lift
        + 2.4 * (era_pos_ic / 6.0)
        + 1.6 * (era_pos_ex / 6.0)
    )

    if ex_full < 0.0 and ex_tr < 0.0:
        steel_score -= 6.0
    if not hygiene_ok:
        steel_score -= 40.0

    row["era_avail_cnt"] = era_avail
    row["era_pos_ic_cnt"] = era_pos_ic
    row["era_pos_ex_cnt"] = era_pos_ex
    row["era_pos_cnt"] = era_pos_cnt
    row["era_pos_str"] = f"{era_pos_cnt}/6"
    row["hit40_lift_pct"] = round(hit40_lift, 2)
    row["hygiene_ok"] = bool(hygiene_ok)
    row["hygiene_ok_10y"] = bool(hygiene_ok_10y)
    row["steel_score"] = round(steel_score, 4)
    return hygiene_ok, hygiene_ok_10y, steel_score


def build_candidate_pool(base, df_lb: pd.DataFrame) -> None:
    """Build balanced 7-domain Top 180+ `hygiene_ok_10y` candidates + pairwise Spearman correlation matrix."""
    df_10y = df_lb[df_lb["hygiene_ok_10y"]].copy()
    selected_cands: list[str] = []
    seen: set[str] = set()
    for dom in DOMAINS_ALL:
        sub = df_10y[df_10y["domain"] == dom].head(24)
        for fn in sub["factor"].tolist():
            if fn not in seen:
                selected_cands.append(fn)
                seen.add(fn)
    for fn in df_10y["factor"].tolist():
        if len(selected_cands) >= 180:
            break
        if fn not in seen:
            selected_cands.append(fn)
            seen.add(fn)
    # Sort candidate list strictly by leaderboard steel_score order
    rank_pos = {fn: i for i, fn in enumerate(df_10y["factor"].tolist())}
    selected_cands.sort(key=lambda f: rank_pos[f])

    eval_pool = base["eval_pool"]
    ev_rows = np.arange(0, eval_pool.shape[0], 4, dtype=np.int32)  # ~133 monthly dates across 10Y for low-RSS Spearman corr

    rk_vecs: dict[str, np.ndarray] = {}
    for fn in selected_cands:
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
        del mat
    gc.collect()

    k = len(selected_cands)
    corr_mat = np.eye(k, dtype=np.float32)
    for i in range(k):
        vi = rk_vecs[selected_cands[i]]
        for j in range(i + 1, k):
            vj = rk_vecs[selected_cands[j]]
            ok = np.isfinite(vi) & np.isfinite(vj)
            if ok.sum() >= 200:
                a, b = vi[ok], vj[ok]
                sa, sb = a.std(), b.std()
                if sa > 1e-6 and sb > 1e-6:
                    c = float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))
                    corr_mat[i, j] = corr_mat[j, i] = c

    dom_cnts = df_10y[df_10y["factor"].isin(selected_cands)]["domain"].value_counts().to_dict()
    out = {
        "total_factors_evaluated": len(df_lb),
        "hygiene_pass_count": int(df_lb["hygiene_ok"].sum()),
        "hygiene_10y_pass_count": int(df_lb["hygiene_ok_10y"].sum()),
        "era_5plus_ic_count": int((df_lb["era_pos_cnt"] >= 5).sum()),
        "era_6_of_6_ic_count": int((df_lb["era_pos_cnt"] == 6).sum()),
        "candidate_domain_counts": dom_cnts,
        "candidates": selected_cands,
        "corr_matrix": np.round(corr_mat, 4).tolist(),
    }
    with open(W2A_DIR / "_top180_candidates.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(
        f"[Step2 DONE] {len(df_lb)} factors | hygiene={out['hygiene_pass_count']} | "
        f"hygiene_10y={out['hygiene_10y_pass_count']} | era>=5/6={out['era_5plus_ic_count']} | cands={k}",
        flush=True,
    )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    base = np.load(W2A_DIR / "s3_w2a_eval_base.npz")
    summary_base = json.loads((W2A_DIR / "s3_w2a_eval_summary.json").read_text(encoding="utf-8"))
    hit40_base_all = float(summary_base["base_hit40_liq_pool_pct"])
    hit40_base_tr = float(summary_base["base_hit40_s3_trend_pool_pct"])

    if args.rescore_only:
        df_old = pd.read_csv(W2A_DIR / "w2a_600_factors_leaderboard.csv")
        rows = df_old.to_dict(orient="records")
        for r in rows:
            score_s3_factor(r, hit40_base_all, hit40_base_tr)
        df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
        df_lb["rank"] = np.arange(1, len(df_lb) + 1)
        df_lb.to_csv(W2A_DIR / "w2a_600_factors_leaderboard.csv", index=False, encoding="utf-8-sig")
        build_candidate_pool(base, df_lb)
        print(f"[Step2 Rescore DONE] {time.time()-t0:.1f}s", flush=True)
        return

    manifest = []
    for p_nm in ("_manifest_part1_full.json", "_manifest_part2_full.json", "_manifest_part3_full.json"):
        mp = TMP_SLICE_DIR / p_nm
        if not mp.exists():
            raise FileNotFoundError(f"Missing manifest: {mp}")
        manifest.extend(json.loads(mp.read_text(encoding="utf-8")))
    assert len(manifest) >= 600, f"Expected >=600 W2A factors, got {len(manifest)}"
    seen_f = {x["factor"] for x in manifest}
    assert len(seen_f) == len(manifest), "Duplicate factor names across parts!"
    with open(W2A_DIR / "s3_w2a_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    trend_pool = base["s3_trend_pool"]
    fwd_net = {H: base[f"fwd_net_{H}"] for H in HORIZONS}
    fwd_max = base["fwd_max_20_90"]
    csi_fwd = {H: base[f"csi300_fwd_{H}"] for H in HORIZONS}
    pew_fwd = {H: base[f"pool_ew_fwd_{H}"] for H in HORIZONS}

    slices_all = {
        "Full": base["mask_all"],
        "IS": base["mask_is_16_23"],
        "OOS24": base["mask_oos_24_26"],
        "OOS25": base["mask_oos_25_26"],
    }
    era_masks = {e_nm: base[m_key] for e_nm, m_key in ERA_SHORT}

    print(f"[Step2] Blind-evaluating {len(manifest)} W2A factors across 6 eras + S3 Trend Pool...", flush=True)
    rows = []
    for idx, item in enumerate(manifest):
        fn = item["factor"]
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        if not fp.exists():
            raise FileNotFoundError(f"Missing factor slice: {fp}")
        mat = np.load(fp)
        all_d, tr_d, meta_cov = _eval_single_factor(
            mat, u_dates, eval_pool, trend_pool, fwd_net, fwd_max, csi_fwd, pew_fwd
        )

        row = {
            "factor": fn,
            "domain": item["domain"],
            "granularity": item["granularity"],
            "era_scope": item.get("era_scope", "10y_full"),
            "cov_start": meta_cov["cov_start"],
            "cov_end": meta_cov["cov_end"],
            "cov_pct": meta_cov["cov_pct"],
            "active_weeks": meta_cov["active_weeks"],
            "med_top10_tie": meta_cov["med_top10_tie"],
            "med_top5_tie": meta_cov["med_top5_tie"],
            "desc": item.get("desc", ""),
        }

        for sl_nm, sl_m in slices_all.items():
            for H in HORIZONS:
                if sl_nm != "Full" and H not in (40, 60):
                    continue
                dH = all_d[H]
                _, mu_ic, icir = _agg_ic(dH["ic"], sl_m)
                n10, r10, wr10, pay10 = _agg_ret(dH["r10"], sl_m)
                _, exew10, wrew10, _ = _agg_ret(dH["exew10"], sl_m)
                _, ex300_10, _, _ = _agg_ret(dH["ex300_10"], sl_m)
                pfx = f"{sl_nm}_{H}d"
                row[f"{pfx}_n"] = n10
                row[f"{pfx}_IC"] = round(mu_ic, 4) if np.isfinite(mu_ic) else np.nan
                if sl_nm == "Full":
                    row[f"{pfx}_ICIR"] = round(icir, 3) if np.isfinite(icir) else np.nan
                    row[f"{pfx}_T10Pay"] = round(pay10, 2) if np.isfinite(pay10) else np.nan
                    _, exew5, wr5, _ = _agg_ret(dH["exew5"], sl_m)
                    row[f"{pfx}_T5ExEW"] = round(exew5, 2) if np.isfinite(exew5) else np.nan
                row[f"{pfx}_T10Ret"] = round(r10, 2) if np.isfinite(r10) else np.nan
                row[f"{pfx}_T10ExEW"] = round(exew10, 2) if np.isfinite(exew10) else np.nan
                row[f"{pfx}_T10Ex300"] = round(ex300_10, 2) if np.isfinite(ex300_10) else np.nan
                row[f"{pfx}_T10WR"] = round(wr10, 1) if np.isfinite(wr10) else np.nan
                row[f"{pfx}_T10ExWR"] = round(wrew10, 1) if np.isfinite(wrew10) else np.nan

            h40 = _agg_mean_pct(all_d["_hit40"], sl_m)
            row[f"{sl_nm}_Hit40_T10"] = round(h40, 2) if np.isfinite(h40) else np.nan

        # Trend breakout pool (40d / 60d + Hit40)
        for H in TREND_HORIZONS:
            dHt = tr_d[H]
            nt, mu_ic_t, icir_t = _agg_ic(dHt["ic"], slices_all["Full"])
            _, r10_t, wr10_t, _ = _agg_ret(dHt["r10"], slices_all["Full"])
            _, exew10_t, wrew10_t, _ = _agg_ret(dHt["exew10"], slices_all["Full"])
            row[f"Trend_{H}d_n"] = nt
            row[f"Trend_{H}d_IC"] = round(mu_ic_t, 4) if np.isfinite(mu_ic_t) else np.nan
            row[f"Trend_{H}d_ICIR"] = round(icir_t, 3) if np.isfinite(icir_t) else np.nan
            row[f"Trend_{H}d_T10Ret"] = round(r10_t, 2) if np.isfinite(r10_t) else np.nan
            row[f"Trend_{H}d_T10ExEW"] = round(exew10_t, 2) if np.isfinite(exew10_t) else np.nan
            row[f"Trend_{H}d_T10WR"] = round(wr10_t, 1) if np.isfinite(wr10_t) else np.nan
            row[f"Trend_{H}d_T10ExWR"] = round(wrew10_t, 1) if np.isfinite(wrew10_t) else np.nan
        h40_tr = _agg_mean_pct(tr_d["_hit40"], slices_all["Full"])
        row["Trend_Hit40_T10"] = round(h40_tr, 2) if np.isfinite(h40_tr) else np.nan

        # 6 Historical Eras (40d / 60d)
        for e_nm, e_m in era_masks.items():
            for H in (40, 60):
                dH = all_d[H]
                _, ic_e, _ = _agg_ic(dH["ic"], e_m)
                _, _, wr_e, _ = _agg_ret(dH["r10"], e_m)
                _, ex_e, _, _ = _agg_ret(dH["exew10"], e_m)
                row[f"{e_nm}_{H}d_IC"] = round(ic_e, 4) if np.isfinite(ic_e) else np.nan
                row[f"{e_nm}_{H}d_T10ExEW"] = round(ex_e, 2) if np.isfinite(ex_e) else np.nan
                row[f"{e_nm}_{H}d_T10WR"] = round(wr_e, 1) if np.isfinite(wr_e) else np.nan
            h40_e = _agg_mean_pct(all_d["_hit40"], e_m)
            row[f"{e_nm}_Hit40_T10"] = round(h40_e, 2) if np.isfinite(h40_e) else np.nan

        score_s3_factor(row, hit40_base_all, hit40_base_tr)
        rows.append(row)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(manifest):
            print(f"  Evaluated {idx+1}/{len(manifest)} factors in {time.time()-t0:.1f}s", flush=True)

    df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
    df_lb["rank"] = np.arange(1, len(df_lb) + 1)
    # Move rank & core columns first for clean readability
    lead_cols = [
        "rank", "factor", "domain", "steel_score", "hygiene_ok_10y", "hygiene_ok", "era_scope",
        "cov_start", "cov_end", "cov_pct", "med_top10_tie", "era_pos_str", "era_pos_cnt", "era_pos_ex_cnt",
        "Full_40d_IC", "Full_60d_IC", "Full_90d_IC", "IS_60d_IC", "OOS24_60d_IC",
        "Full_60d_T10ExEW", "IS_60d_T10ExEW", "OOS24_60d_T10ExEW", "Full_60d_T10WR", "Full_60d_T10ExWR",
        "Full_Hit40_T10", "Trend_60d_IC", "Trend_60d_T10ExEW", "Trend_Hit40_T10", "hit40_lift_pct",
    ]
    other_cols = [c for c in df_lb.columns if c not in set(lead_cols)]
    df_lb = df_lb[lead_cols + other_cols]
    df_lb.to_csv(W2A_DIR / "w2a_600_factors_leaderboard.csv", index=False, encoding="utf-8-sig")

    build_candidate_pool(base, df_lb)
    rss = check_mem("step2_evaluate_s3_w2a")
    print(f"[Step2 Total] {time.time()-t0:.1f}s | RSS={rss:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
