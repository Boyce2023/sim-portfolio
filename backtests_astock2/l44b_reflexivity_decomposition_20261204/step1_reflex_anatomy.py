#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_reflex_anatomy.py — Strictly IS+VAL (<=2025-06-30) 5-dim Reflexivity Decomposition Anatomy."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

L44B = Path(__file__).resolve().parent
if str(L44B) not in sys.path:
    sys.path.insert(0, str(L44B))

from l44b_common import (  # noqa: E402
    B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, IS_HI, IS_LO, L44B_CACHE,
    VAL_HI, VAL_LO, build_t2_theme_mats, load_l41_fwd, load_l41_mkt_ew,
    load_l41_pool, load_px_hub, prepare_l41_extras, prepare_w10_features,
    rss_mb, score_l41_scheme,
)
from l44b_project import build_d5_open0925, project_t2_atoms_to_df  # noqa: E402
from w10_sim_engine import eval_single_signal_exit  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _ret_stats(r: np.ndarray, a: np.ndarray | None = None) -> dict[str, Any]:
    ok = np.isfinite(r)
    r = r[ok]
    if len(r) == 0:
        return {"n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "payoff": 0.0, "alpha_pct": 0.0}
    pos, neg = r[r > 0], r[r < 0]
    payoff = float(np.mean(pos) / abs(np.mean(neg))) if (len(pos) and len(neg)) else (9.99 if len(pos) else 0.0)
    alp = float(np.nanmean(r - a[ok])) * 100.0 if a is not None else 0.0
    return {
        "n": int(len(r)),
        "mean_pct": round(float(np.mean(r) * 100.0), 3),
        "wr_pct": round(float((r > 0).mean() * 100.0), 2),
        "payoff": round(payoff, 3),
        "alpha_pct": round(alp, 3),
    }


def _eval_factor_bins(x: np.ndarray, y: np.ndarray, a: np.ndarray | None, msk: np.ndarray, n_q: int = 4) -> dict[str, Any]:
    ok = msk & np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok].astype(np.float64), y[ok].astype(np.float64)
    av = a[ok].astype(np.float64) if a is not None else None
    if len(xv) < 30 or np.std(xv) < 1e-12:
        return {"n": int(len(xv)), "sp": None, "mode": "empty", "spread_pct": 0.0, "bins": []}
    sp = float(spearmanr(xv, yv).statistic)
    uniq = np.unique(xv)
    if len(uniq) <= 4 or (xv == uniq[0]).mean() > 0.45:
        med = float(np.median(xv))
        if (xv > med).sum() < 15 or (xv <= med).sum() < 15:
            thr = float(uniq[0])
            m0, m1 = xv <= thr, xv > thr
            lbls = [f"<={thr:.3f}", f">{thr:.3f}"]
        else:
            m0, m1 = xv <= med, xv > med
            lbls = [f"<={med:.3f}", f">{med:.3f}"]
        s0 = _ret_stats(yv[m0], av[m0] if av is not None else None)
        s1 = _ret_stats(yv[m1], av[m1] if av is not None else None)
        return {
            "n": int(len(xv)), "sp": round(sp, 4) if np.isfinite(sp) else None, "mode": "binary",
            "spread_pct": round(s1["mean_pct"] - s0["mean_pct"], 3),
            "wr_diff_pp": round(s1["wr_pct"] - s0["wr_pct"], 2),
            "bins": [{"bin": lbls[0], **s0}, {"bin": lbls[1], **s1}],
        }
    q_idx = pd.qcut(pd.Series(xv).rank(method="first"), n_q, labels=False).to_numpy()
    bins = []
    for b in range(n_q):
        mb = q_idx == b
        sb = _ret_stats(yv[mb], av[mb] if av is not None else None)
        bins.append({"bin": f"Q{b+1}", "min": round(float(xv[mb].min()), 3), "max": round(float(xv[mb].max()), 3), **sb})
    return {
        "n": int(len(xv)), "sp": round(sp, 4) if np.isfinite(sp) else None, "mode": f"q{n_q}",
        "spread_pct": round(bins[-1]["mean_pct"] - bins[0]["mean_pct"], 3),
        "wr_diff_pp": round(bins[-1]["wr_pct"] - bins[0]["wr_pct"], 2),
        "bins": bins,
    }


def main() -> None:
    t0 = time.time()
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT LEAKAGE FORBIDDEN!"
    fwd = load_l41_fwd("iv")
    mkt_df = load_l41_mkt_ew("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, B1_SPEC)

    tctx = build_t2_theme_mats(px, VAL_HI)
    proj = project_t2_atoms_to_df(df, tctx)
    d5 = build_d5_open0925(px, tctx, df, proj)
    del tctx
    gc.collect()

    ds = feat["ds"]
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_iv = m_is | m_val
    gap = fwd["gap_pct"].to_numpy(np.float64)
    gap_ok = np.isfinite(gap) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])

    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(np.float64) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}
    y_mat = np.full(len(df), np.nan, dtype=np.float64)
    mk_mat = np.full(len(df), np.nan, dtype=np.float64)
    for hv in (8, 10, 15, 20):
        mh = hd == hv
        if mh.any():
            y_mat[mh] = fwd_cols[hv][mh]
            mp = mkt_maps[hv]
            mk_mat[mh] = np.array([mp.get(str(d), np.nan) for d in ds[mh]], dtype=np.float64)
    mk10 = np.array([mkt_maps[10].get(str(d), np.nan) for d in ds], dtype=np.float64)
    mk15 = np.array([mkt_maps[15].get(str(d), np.nan) for d in ds], dtype=np.float64)

    # Compute exact E0 single-signal return for candidate rows sc >= 86
    cand86 = m_iv & gap_ok & (sc >= 86.0)
    ret_e0 = np.full(len(df), np.nan, dtype=np.float64)
    ent_86 = df["sig_ti"].to_numpy(np.int32)[cand86] + 1
    jj_86 = df["j"].to_numpy(np.int32)[cand86]
    r_e0_sub, _ = eval_single_signal_exit(px, ent_86, jj_86, hd[cand86], EX_C6)
    ret_e0[cand86] = r_e0_sub

    # Assemble candidate factor dict (dual = 0.65*sub + 0.35*sw2; primary quad)
    facs = {
        "D1_inst": proj["d1_inst_dual"],
        "D2_breadth": proj["d2_breadth_dual"],
        "D3_waves": proj["d3_waves_dual"],
        "D3_is_q2": proj["is_q2_pri"].astype(np.float32),
        "D3_is_q1": proj["is_q1_pri"].astype(np.float32),
        "D3_is_q3": proj["is_q3_pri"].astype(np.float32),
        "D4_risk": proj["d4_risk_dual"],
        "D4_brk": proj["brk_f_max"],
        "D4_is_q4": proj["is_q4_pri"].astype(np.float32),
        "D4_ovh": proj["ovh_f_max"],
        "D4_drain": proj["drain_v_dual"],
        "D4_rot_vel": proj["rot_vel_dual"],
        "D5_confirm": d5["d5_confirm"],
        "D5_open_mean": d5["d5_open_mean"],
        "D5_open_zt": d5["d5_open_zt"],
        "D5_zt_prem": d5["d5_zt_prem"],
        "D5_drop5_r": d5["d5_drop5_r"],
        "T4_orig_dual": feat["t2_dual"],
        "T4_w_dual": proj["t4_reflex_dual"],
        "T2_money": proj["t2_money_dual"],
        "T1_info": proj["t1_info_dual"],
    }

    # 1. Orthogonality / Correlation Matrix on cand90 = sc >= 90 & m_iv & gap_ok
    cand90 = m_iv & gap_ok & (sc >= 90.0)
    cand95 = m_iv & gap_ok & (sc >= 95.0)
    corr_keys = ["D1_inst", "D2_breadth", "D3_waves", "D4_risk", "D4_rot_vel", "D5_confirm", "T4_orig_dual", "T2_money", "T1_info"]
    df_c = pd.DataFrame({k: facs[k][cand90].astype(float) for k in corr_keys})
    corr_pearson = df_c.corr(method="pearson").round(3).to_dict()
    corr_spearman = df_c.corr(method="spearman").round(3).to_dict()
    print(f"=== [Step 1 Anatomy IS+VAL] cand86={cand86.sum():,} | cand90={cand90.sum():,} | cand95={cand95.sum():,} ===")
    print("Pearson corr with T4_orig_dual (cand90):", corr_pearson["T4_orig_dual"])
    print("Inter-dim Spearman corr (D1..D5):")
    for k1 in ["D1_inst", "D2_breadth", "D3_waves", "D4_risk", "D5_confirm"]:
        row_s = {k2: corr_spearman[k1][k2] for k2 in ["D1_inst", "D2_breadth", "D3_waves", "D4_risk", "D5_confirm", "T4_orig_dual"]}
        print(f"  {k1:11s}: {row_s}")

    # 2. Overall single-dim power on cand90 & cand95
    overall_tbl: dict[str, Any] = {}
    for p_nm, pm in [("cand90", cand90), ("cand95", cand95)]:
        overall_tbl[p_nm] = {}
        for fnm, farr in facs.items():
            r10 = _eval_factor_bins(farr, fwd_cols[10], mk10, pm)
            r15 = _eval_factor_bins(farr, fwd_cols[15], mk15, pm)
            rmt = _eval_factor_bins(farr, y_mat, mk_mat, pm)
            re0 = _eval_factor_bins(farr, ret_e0, None, pm)
            overall_tbl[p_nm][fnm] = {"fwd10": r10, "fwd15": r15, "matched": rmt, "e0_exit": re0}
    print("\n=== [2. Single-Dim Spread (Q4-Q1 or Hi-Lo) on cand90] ===")
    for fnm in ["T4_orig_dual", "D1_inst", "D2_breadth", "D3_waves", "D3_is_q2", "D3_is_q1", "D3_is_q3", "D4_risk", "D4_brk", "D4_is_q4", "D4_ovh", "D4_rot_vel", "D5_confirm", "D5_zt_prem", "D5_drop5_r"]:
        o = overall_tbl["cand90"][fnm]
        print(f"  {fnm:14s}: 10d={o['fwd10']['spread_pct']:+6.2f}% (sp={str(o['fwd10']['sp']):>7s}) | 15d={o['fwd15']['spread_pct']:+6.2f}% | match={o['matched']['spread_pct']:+6.2f}% | e0={o['e0_exit']['spread_pct']:+6.2f}%")

    # 3. Critical Q2 (Stealth) vs Q1 (Resonance) vs Q0 vs Q3 vs Q4 across 8-20d & branches
    q_pri = np.full(len(df), "Q0_Neutral", dtype=object)
    q_pri = np.where(proj["is_q4_pri"], "Q4_BleedSource", q_pri)
    q_pri = np.where(proj["is_q3_pri"], "Q3_EmptyNoise", q_pri)
    q_pri = np.where(proj["is_q2_pri"], "Q2_StealthFlow", q_pri)
    q_pri = np.where(proj["is_q1_pri"], "Q1_Resonance", q_pri)
    quad_res: dict[str, Any] = {"overall_cand86": {}, "overall_cand90": {}, "by_branch_elig": {}}
    print("\n=== [3. Q2_StealthFlow vs Q1_Resonance across 8-20d & E0 (cand90 & cand86)] ===")
    for p_nm, pm in [("overall_cand86", cand86), ("overall_cand90", cand90)]:
        for qv in ("Q2_StealthFlow", "Q1_Resonance", "Q0_Neutral", "Q3_EmptyNoise", "Q4_BleedSource"):
            mq = pm & (q_pri == qv)
            quad_res[p_nm][qv] = {
                "n": int(mq.sum()),
                "h8": _ret_stats(fwd_cols[8][mq]),
                "h10": _ret_stats(fwd_cols[10][mq], mk10[mq]),
                "h15": _ret_stats(fwd_cols[15][mq], mk15[mq]),
                "h20": _ret_stats(fwd_cols[20][mq]),
                "matched": _ret_stats(y_mat[mq], mk_mat[mq]),
                "e0": _ret_stats(ret_e0[mq]),
            }
            if p_nm == "overall_cand90":
                d = quad_res[p_nm][qv]
                print(f"  {qv:15s} (n={d['n']:4d}): 8d={d['h8']['mean_pct']:+.2f}% 10d={d['h10']['mean_pct']:+.2f}%(wr={d['h10']['wr_pct']:.1f}%,po={d['h10']['payoff']:.2f}) 15d={d['h15']['mean_pct']:+.2f}% 20d={d['h20']['mean_pct']:+.2f}% | E0={d['e0']['mean_pct']:+.2f}%(wr={d['e0']['wr_pct']:.1f}%)")

    # 4. Per-branch pure eligibility & high-score (sc>=86 / win_sc>=90) factor anatomy
    c8, iw = feat["comp8"], feat["in_w8"]
    b_raw = {
        "POL": np.where(iw, c8["sc_pol"] - 22.0, -1e9),
        "US": np.where(iw, c8["sc_us"] - 10.0, -1e9),
        "SG": np.where(iw, c8["sc_sg"], -1e9),
        "PB": np.where(iw, c8["sc_pb"] - 12.0, -1e9),
        "ROT": np.where(feat["sc_rot_v10"] > -1e8, feat["sc_rot_v10"] - 3.0, -1e9),
    }
    b_hold = {"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8}
    br_rows: list[dict[str, Any]] = []
    print("\n=== [4. Branch-Level Anatomy (Elig & >=86 in IS+VAL)] ===")
    for bnm, bsc in b_raw.items():
        hv = b_hold[bnm]
        y_b = fwd_cols[hv]
        mk_b = np.array([mkt_maps[hv].get(str(d), np.nan) for d in ds], dtype=np.float64)
        m_elig = m_iv & gap_ok & (bsc > -1e8)
        m_hi = m_iv & gap_ok & ((bsc >= 86.0) if bnm in ("US", "SG", "PB") else (bsc >= 90.0))
        quad_res["by_branch_elig"][bnm] = {
            qv: _ret_stats(y_b[m_elig & (q_pri == qv)], mk_b[m_elig & (q_pri == qv)])
            for qv in ("Q2_StealthFlow", "Q1_Resonance", "Q0_Neutral", "Q3_EmptyNoise", "Q4_BleedSource")
        }
        print(f"\n  Branch {bnm} (H={hv}d): elig={m_elig.sum():,} | hi_pool={m_hi.sum():,}")
        for fnm in ["T4_orig_dual", "D1_inst", "D2_breadth", "D3_waves", "D3_is_q2", "D3_is_q1", "D3_is_q3", "D4_risk", "D4_brk", "D4_is_q4", "D4_ovh", "D4_drain", "D4_rot_vel", "D5_confirm", "D5_open_mean", "D5_open_zt", "D5_zt_prem", "D5_drop5_r"]:
            r_el = _eval_factor_bins(facs[fnm], y_b, mk_b, m_elig)
            r_hi = _eval_factor_bins(facs[fnm], y_b, mk_b, m_hi)
            r_e0 = _eval_factor_bins(facs[fnm], ret_e0, None, m_hi & cand86)
            br_rows.append({
                "branch": bnm, "hold_d": hv, "factor": fnm,
                "elig_n": r_el["n"], "elig_sp": r_el["sp"], "elig_spread_pct": r_el["spread_pct"], "elig_wr_diff": r_el.get("wr_diff_pp", 0.0),
                "hi_n": r_hi["n"], "hi_sp": r_hi["sp"], "hi_spread_pct": r_hi["spread_pct"], "hi_wr_diff": r_hi.get("wr_diff_pp", 0.0),
                "e0_n": r_e0["n"], "e0_sp": r_e0["sp"], "e0_spread_pct": r_e0["spread_pct"],
            })
            if fnm in ("T4_orig_dual", "D1_inst", "D2_breadth", "D3_waves", "D3_is_q2", "D3_is_q1", "D4_risk", "D4_rot_vel", "D5_confirm", "D5_zt_prem", "D5_drop5_r"):
                print(f"    {fnm:13s}: Elig(n={r_el['n']:5d},sp={str(r_el['sp']):>7s},d={r_el['spread_pct']:+6.2f}%) | Hi(n={r_hi['n']:4d},sp={str(r_hi['sp']):>7s},d={r_hi['spread_pct']:+6.2f}%) | E0(d={r_e0['spread_pct']:+6.2f}%)")

    pd.DataFrame(br_rows).to_csv(L44B / "anatomy_branch_table.csv", index=False)
    out = {
        "cutoff": VAL_HI, "n_cand86": int(cand86.sum()), "n_cand90": int(cand90.sum()), "n_cand95": int(cand95.sum()),
        "corr_pearson_cand90": corr_pearson, "corr_spearman_cand90": corr_spearman,
        "overall_tbl": overall_tbl, "quad_res": quad_res,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L44B / "anatomy_isval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 1 DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
