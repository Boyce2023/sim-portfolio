"""Wave 2B Co-Evolution Shared Harness: Smooth Continuous Scoring, 15-Cell Plateau Gate,
Uninterrupted 3-Split Slicing & Full D15 + Truncation + PIT Layer Audit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import wave2b_engine as eng

CACHE_DIR = eng.CACHE_DIR
WAVE2B_DIR = eng.WAVE2B_DIR


def eval_term(df: pd.DataFrame, term: dict[str, Any]) -> np.ndarray:
    """Evaluate a smooth continuous term in [0,1], [-1,0], or [-1,1] (zero sharp integer cliffs)."""
    kind = term["kind"]
    if kind == "inter_mul":
        a = eval_term(df, term["a"])
        b = eval_term(df, term["b"])
        return a * b
    col = term["col"]
    if col not in df.columns:
        return np.zeros(len(df), dtype=np.float64)
    x = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    fill = float(term.get("fill", 0.0))
    x = np.where(np.isfinite(x), x, fill)
    if kind == "ramp_pos":
        lo, hi = float(term["lo"]), float(term["hi"])
        v = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    elif kind == "ramp_neg":
        lo, hi = float(term["lo"]), float(term["hi"])
        # 0 below lo, smoothly reaches -1 at hi
        v = -np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    elif kind == "ramp_inv_pos":
        lo, hi = float(term["lo"]), float(term["hi"])
        # +1 below lo, smoothly drops to 0 at hi
        v = 1.0 - np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    elif kind == "ramp_inv_neg":
        lo, hi = float(term["lo"]), float(term["hi"])
        # -1 below lo, smoothly rises to 0 at hi
        v = -(1.0 - np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
    elif kind == "bell_pos":
        mu, sig = float(term["mu"]), float(term["sig"])
        v = np.exp(-((x - mu) / max(sig, 1e-9)) ** 2)
    elif kind == "pwl":
        kx = np.asarray(term["kx"], dtype=np.float64)
        ky = np.asarray(term["ky"], dtype=np.float64)
        v = np.interp(x, kx, ky)
    elif kind == "cs_ramp":
        # Continuous within-day cross-sectional percentile mapped smoothly to [lo_y, hi_y]
        lo_y = float(term.get("lo_y", -1.0))
        hi_y = float(term.get("hi_y", 1.0))
        ds = df["date"].astype(str)
        rk = pd.Series(x).groupby(ds).rank(pct=True, method="average").to_numpy(np.float64)
        rk = np.where(np.isfinite(rk), rk, 0.5)
        v = lo_y + (hi_y - lo_y) * rk
    elif kind == "tanh":
        mu, sc = float(term.get("mu", 0.0)), float(term.get("scale", 1.0))
        v = np.tanh((x - mu) / max(sc, 1e-9))
    elif kind == "bin_pos":
        v = np.clip(x, 0.0, 1.0)
    elif kind == "bin_neg":
        v = -np.clip(x, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return v


def decompose_cliff_blame(
    df_iv: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    terms: list[dict[str, Any]],
    thr0: float,
    base_col: str | None = None,
) -> list[dict[str, Any]]:
    """Identify which 1 term drives any ±2 pt / ±20% cliff via leave-one-term-out 15-cell check."""
    full_g = eval_15_neighborhood_isval(df_iv, fam, hub, tags, terms, thr0, base_col=base_col)
    out = []
    for idx, t in enumerate(terms):
        sub_terms = [x for j, x in enumerate(terms) if j != idx]
        sg = eval_15_neighborhood_isval(df_iv, fam, hub, tags, sub_terms, thr0, base_col=base_col)
        out.append({
            "dropped_term": f"{t['col']}({t['kind']},w={t['w']})",
            "val_ex_min15_without": sg["val_ex_min15"],
            "val_ex_min15_full": full_g["val_ex_min15"],
            "is_min15_without": sg["is_min15"],
            "is_min15_full": full_g["is_min15"],
            "cliff_relief_val": round(sg["val_ex_min15"] - full_g["val_ex_min15"], 4),
            "cliff_relief_is": round(sg["is_min15"] - full_g["is_min15"], 4),
        })
    out.sort(key=lambda z: -(z["cliff_relief_val"] + z["cliff_relief_is"]))
    return out


def score_from_terms(
    df: pd.DataFrame,
    base_col: str,
    terms: list[dict[str, Any]],
    w_mult: float = 1.0,
) -> np.ndarray:
    sc = df[base_col].to_numpy(np.float64).copy()
    if abs(w_mult) < 1e-12 or not terms:
        return sc
    delta = np.zeros(len(df), dtype=np.float64)
    for t in terms:
        delta += float(t["w"]) * eval_term(df, t)
    return sc + float(w_mult) * delta


def eval_isval_single_point(
    df_iv: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    terms: list[dict[str, Any]],
    thr: float,
    w_mult: float = 1.0,
    base_col: str | None = None,
) -> dict[str, Any]:
    bcol = base_col or eng.NATIVE_SC_COL[fam]
    need_bcols = [bcol] + (["tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"])
    keep_base = [c for c in dict.fromkeys(["date", "ticker"] + need_bcols) if c in df_iv.columns]
    tmp = df_iv[keep_base].copy()
    tmp["sc_eval"] = score_from_terms(df_iv, bcol, terms, w_mult=w_mult)
    q = {fam: eng.build_fam_queue(tmp, fam, hub, "sc_eval", thr, end_cutoff=eng.VAL_HI)}
    res = eng.run_continuous_sim(hub, q, tags, eng.VAL_HI, fams=(fam,), rt_bps=30.0)
    m_is = eng.slice_continuous_7metrics(res, eng.IS_LO, eng.IS_HI)
    m_vx = eng.slice_continuous_7metrics(res, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
    m_vr = eng.slice_continuous_7metrics(res, eng.VAL_LO, eng.VAL_HI, exclude_924=False)
    yrs = eng.yearly_is_check(res)
    return {"IS": m_is, "IS_yearly": yrs, "VAL_EX924": m_vx, "VAL_RAW": m_vr, "thr": thr, "w_mult": w_mult}


def eval_15_neighborhood_isval(
    df_iv: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    terms: list[dict[str, Any]],
    thr0: float,
    base_col: str | None = None,
) -> dict[str, Any]:
    """Mandatory 15-cell dual neighborhood check: thr ∈ [thr0-2..thr0+2] × w ∈ [0.8, 1.0, 1.2]."""
    bcol = base_col or eng.NATIVE_SC_COL[fam]
    grid = []
    need_bcols = [bcol, "tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"]
    keep_base = [c for c in dict.fromkeys(["date", "ticker"] + need_bcols) if c in df_iv.columns]
    for wm in (0.8, 1.0, 1.2):
        tmp = df_iv[keep_base].copy()
        tmp["sc_eval"] = score_from_terms(df_iv, bcol, terms, w_mult=wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = float(thr0 + off)
            q = {fam: eng.build_fam_queue(tmp, fam, hub, "sc_eval", th, end_cutoff=eng.VAL_HI)}
            res = eng.run_continuous_sim(hub, q, tags, eng.VAL_HI, fams=(fam,), rt_bps=30.0)
            mi = eng.slice_continuous_7metrics(res, eng.IS_LO, eng.IS_HI)
            mv = eng.slice_continuous_7metrics(res, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
            grid.append({
                "w_mult": wm, "thr": th,
                "is_mult": mi["mult"], "is_ex3": mi["ex3_mult"], "is_n": mi["n"], "is_mdd": mi["mdd_pct"],
                "val_ex_mult": mv["mult"], "val_ex_ex3": mv["ex3_mult"], "val_ex_n": mv["n"], "val_ex_mdd": mv["mdd_pct"],
                "comb_mult": round(mi["mult"] * mv["mult"], 4),
            })
    is_vals = [g["is_mult"] for g in grid]
    vx_vals = [g["val_ex_mult"] for g in grid]
    cb_vals = [g["comb_mult"] for g in grid]
    return {
        "grid": grid,
        "is_min15": round(float(min(is_vals)), 4),
        "is_med15": round(float(np.median(is_vals)), 4),
        "is_max15": round(float(max(is_vals)), 4),
        "val_ex_min15": round(float(min(vx_vals)), 4),
        "val_ex_med15": round(float(np.median(vx_vals)), 4),
        "val_ex_max15": round(float(max(vx_vals)), 4),
        "comb_min15": round(float(min(cb_vals)), 4),
        "comb_med15": round(float(np.median(cb_vals)), 4),
    }


def compute_6bin_monotonicity(
    df: pd.DataFrame,
    fam: str,
    scores: np.ndarray,
    hub: dict[str, Any],
    h_days: int,
) -> dict[str, Any]:
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    keep = np.isfinite(scores)
    if fam == "S4" and "orig_pass_gate" in df.columns:
        keep &= df["orig_pass_gate"].to_numpy(bool)
    sub = df.loc[keep].copy().reset_index(drop=True)
    sc_v = scores[keep]
    fwd = np.full(len(sub), np.nan, dtype=np.float64)
    for i, r in enumerate(sub[["date", "ticker"]].itertuples(index=False)):
        ts = d2i.get(str(r[0]), -1)
        m = t2m.get(str(r[1]), -1)
        if ts >= 0 and m >= 0 and ts + h_days < T:
            p0, p1 = float(ao[ts + 1, m]), float(ac[ts + h_days, m])
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                fwd[i] = p1 / p0 - 1.0 - 0.0030
    ok = np.isfinite(fwd)
    sc_v, fwd = sc_v[ok], fwd[ok]
    if len(sc_v) < 18:
        return {"n": int(len(sc_v)), "bins": [], "spearman_bin": 0.0, "top_minus_bot_bp": 0.0}
    rk = pd.Series(sc_v).rank(method="first").to_numpy()
    cats = pd.qcut(rk, 6, labels=False)
    bins = []
    for b in range(6):
        bm = cats == b
        bins.append({
            "bin": b + 1,
            "n": int(bm.sum()),
            "sc_min": round(float(sc_v[bm].min()), 2),
            "sc_max": round(float(sc_v[bm].max()), 2),
            "mean_ret_pct": round(float(fwd[bm].mean() * 100.0), 2),
            "wr_pct": round(float((fwd[bm] > 0).mean() * 100.0), 1),
        })
    means = [x["mean_ret_pct"] for x in bins]
    sp = spearmanr(list(range(1, 7)), means)
    return {
        "n": int(len(sc_v)),
        "bins": bins,
        "spearman_bin": round(float(sp.statistic) if np.isfinite(sp.statistic) else 0.0, 3),
        "top_minus_bot_bp": round((means[-1] - means[0]) * 100.0, 1),
    }


def full_round10_eval_stage(
    df_all: pd.DataFrame,
    df_trunc: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    terms: list[dict[str, Any]],
    thr0: float,
    h_days: int,
    base_col: str | None = None,
) -> dict[str, Any]:
    """Single VAULT unboxing evaluation at Round 10 using ONE uninterrupted curve [2021-01-04..2026-12-02]."""
    bcol = base_col or eng.NATIVE_SC_COL[fam]
    need_bcols = [bcol, "tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"]
    keep_base = [c for c in dict.fromkeys(["date", "ticker"] + need_bcols) if c in df_all.columns]
    tmp = df_all[keep_base].copy()
    tmp["sc_eval"] = score_from_terms(df_all, bcol, terms, w_mult=1.0)
    q = {fam: eng.build_fam_queue(tmp, fam, hub, "sc_eval", thr0)}

    res30 = eng.run_continuous_sim(hub, q, tags, eng.VAULT_HI, fams=(fam,), rt_bps=30.0)
    res50 = eng.run_continuous_sim(hub, q, tags, eng.VAULT_HI, fams=(fam,), rt_bps=50.0)
    res120 = eng.run_continuous_sim(hub, q, tags, eng.VAULT_HI, fams=(fam,), rt_bps=120.0)
    res_ma = eng.run_continuous_sim(hub, q, tags, eng.VAULT_HI, fams=(fam,), rt_bps=30.0, v3_mode="PEAK_IN_WINDOW")

    # Also parity check to 2026-11-27
    m1127 = eng.slice_continuous_7metrics(res30, eng.IS_LO, eng.PARITY_END)

    # Full 15-cell neighborhood on uninterrupted full curve (report IS, VAL_EX924, VAULT, FULL)
    grid15 = []
    for wm in (0.8, 1.0, 1.2):
        tw = df_all[keep_base].copy()
        tw["sc_eval"] = score_from_terms(df_all, bcol, terms, w_mult=wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = float(thr0 + off)
            qt = {fam: eng.build_fam_queue(tw, fam, hub, "sc_eval", th)}
            rt = eng.run_continuous_sim(hub, qt, tags, eng.VAULT_HI, fams=(fam,), rt_bps=30.0)
            mi = eng.slice_continuous_7metrics(rt, eng.IS_LO, eng.IS_HI)
            mv = eng.slice_continuous_7metrics(rt, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
            mvau = eng.slice_continuous_7metrics(rt, eng.VAULT_LO, eng.VAULT_HI)
            mf = eng.slice_continuous_7metrics(rt, eng.IS_LO, eng.VAULT_HI)
            grid15.append({
                "w_mult": wm, "thr": th,
                "is_mult": mi["mult"], "val_ex_mult": mv["mult"],
                "vault_mult": mvau["mult"], "full_mult": mf["mult"], "full_n": mf["n"],
            })

    # Truncation parity <= 2024-12-30 on uninterrupted 2024-12-31 sim using trunc_df
    keep_tr = [c for c in keep_base if c in df_trunc.columns]
    tmp_tr = df_trunc[keep_tr].copy()
    tmp_tr["sc_eval"] = score_from_terms(df_trunc, bcol, terms, w_mult=1.0)
    # Note: if terms contain Layer B (T+1 features except T 17:30 LHB), trunc_df on 2024-12-31 has T+1 NaN/0 -> check daily_ret <= 2024-12-30!
    has_layer_b = any(t["col"].startswith("t1o_") or t["col"].startswith("d3_margin_") for t in terms)
    cut_tr = "2024-12-30" if has_layer_b else "2024-12-31"
    q_tr = {fam: eng.build_fam_queue(tmp_tr, fam, hub, "sc_eval", thr0, end_cutoff=cut_tr)}
    res_tr = eng.run_continuous_sim(hub, q_tr, tags, cut_tr, fams=(fam,), rt_bps=30.0)
    m_d = (res30["dates"] >= eng.IS_LO) & (res30["dates"] <= ("2024-12-29" if has_layer_b else "2024-12-30"))
    trunc_dr_diff = float(np.max(np.abs(res30["daily_ret"][m_d] - res_tr["daily_ret"][: int(m_d.sum())])))

    mono = compute_6bin_monotonicity(tmp, fam, tmp["sc_eval"].to_numpy(np.float64), hub, h_days)

    return {
        "IS": eng.slice_continuous_7metrics(res30, eng.IS_LO, eng.IS_HI),
        "IS_yearly": eng.yearly_is_check(res30),
        "VAL_EX924": eng.slice_continuous_7metrics(res30, eng.VAL_LO, eng.VAL_HI, exclude_924=True),
        "VAL_RAW": eng.slice_continuous_7metrics(res30, eng.VAL_LO, eng.VAL_HI, exclude_924=False),
        "VAULT": eng.slice_continuous_7metrics(res30, eng.VAULT_LO, eng.VAULT_HI),
        "FULL_1202": eng.slice_continuous_7metrics(res30, eng.IS_LO, eng.VAULT_HI),
        "FULL_1127": m1127,
        "FULL_50bps": eng.slice_continuous_7metrics(res50, eng.IS_LO, eng.VAULT_HI),
        "FULL_120bps": eng.slice_continuous_7metrics(res120, eng.IS_LO, eng.VAULT_HI),
        "FULL_MODE_A": eng.slice_continuous_7metrics(res_ma, eng.IS_LO, eng.VAULT_HI),
        "grid15": grid15,
        "grid15_summary": {
            "is_min15": round(min(g["is_mult"] for g in grid15), 4),
            "val_ex_min15": round(min(g["val_ex_mult"] for g in grid15), 4),
            "vault_min15": round(min(g["vault_mult"] for g in grid15), 4),
            "full_min15": round(min(g["full_mult"] for g in grid15), 4),
            "full_med15": round(float(np.median([g["full_mult"] for g in grid15])), 4),
            "full_max15": round(max(g["full_mult"] for g in grid15), 4),
        },
        "trunc_diff": trunc_dr_diff,
        "monotonicity_6bin": mono,
        "trades_df": res30["trades"],
    }
