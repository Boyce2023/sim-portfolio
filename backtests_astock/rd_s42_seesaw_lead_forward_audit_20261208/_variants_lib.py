#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_variants_lib.py — Low-DOF Factor Group A/B variant deltas, DEV-only selection, and trade diff audit."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

VARIANTS_20CM = [
    "BASE",
    "A_MLHot_P2", "A_MLHot_P4", "A_MLHot_P6",
    "A_BigVol_P2", "A_BigVol_P4", "A_BigVol_P6",
    "A_Quad1_P2", "A_Quad1_P4", "A_Quad1_P6",
    "B_Lead1_P2", "B_Lead1_P4", "B_Lead1_P6",
    "B_NoLead_M2", "B_NoLead_M4", "B_NoLead_M6",
    "B_SecLag2_M2", "B_SecLag2_M4", "B_SecLag2_M6",
]

VARIANTS_10CM = [
    "BASE",
    "A_BigVol_M2", "A_BigVol_M4", "A_BigVol_M6",
    "A_MLHot_M2", "A_MLHot_M4", "A_MLHot_M6",
    "A_Quad1_M2", "A_Quad1_M4", "A_Quad1_M6",
    "B_SecLag2_M2", "B_SecLag2_M4", "B_SecLag2_M6",
    "B_Lead1_P2", "B_Lead1_P4", "B_Lead1_P6",
    "B_Lead1_M2", "B_Lead1_M4", "B_Lead1_M6",
]


def _single_delta(
    df: pd.DataFrame,
    tok: str,
    pts_override: float | None = None,
    q_mult: float = 1.0,
    ex4_thr: float = -0.02,
    use_ret_yang: bool = False,
) -> np.ndarray:
    n = len(df)
    if tok == "BASE":
        return np.zeros(n, dtype=np.float64)

    parts = tok.split("_")
    tag = "_".join(parts[:2])
    sign_p = parts[2]
    pts = float(sign_p[1:]) if pts_override is None else float(pts_override)
    sgn = 1.0 if sign_p[0] == "P" else -1.0

    if q_mult == 1.0:
        bvd = df["prev_big_vol_dom"].to_numpy(np.int8) == 1
        mlh = df["prev_ml_hot"].to_numpy(np.int8) == 1
        q1 = df["prev_quad1"].to_numpy(np.int8) == 1
    else:
        bvd = df["t1_top50_amt_sh"].to_numpy(float) >= (df["t1_q70_t50_sh"].to_numpy(float) * q_mult)
        mlh = df["t1_ml_p95"].to_numpy(float) >= (df["t1_q75_ml_p95"].to_numpy(float) * q_mult)
        q1 = (df["t1_c3_ret"].to_numpy(float) > 0.0) & bvd

    lead_col = "t1_sec_leaders_ret" if use_ret_yang else "t1_sec_leaders"
    leaders = df[lead_col].to_numpy(np.int32)
    ex4 = df["t1_sec_ex4"].to_numpy(float)

    if tag == "A_MLHot":
        hit = mlh
    elif tag == "A_BigVol":
        hit = bvd
    elif tag == "A_Quad1":
        hit = q1
    elif tag == "B_Lead1":
        hit = leaders >= 1
    elif tag == "B_NoLead":
        hit = leaders == 0
    elif tag == "B_SecLag2":
        hit = ex4 <= ex4_thr
    else:
        raise ValueError(f"Unknown variant token: {tok}")

    return np.where(hit, sgn * pts, 0.0)


def compute_delta(
    df: pd.DataFrame,
    expr: str,
    pert_pts: tuple[float, float] | None = None,
    q_mult: float = 1.0,
    ex4_thr: float = -0.02,
    use_ret_yang: bool = False,
) -> tuple[np.ndarray, int]:
    """Compute score delta array for a single or 2-factor (`A+B`) expression."""
    toks = [x.strip() for x in expr.split("+") if x.strip()]
    delta = np.zeros(len(df), dtype=np.float64)
    trig_any = np.zeros(len(df), dtype=bool)
    for i, tok in enumerate(toks):
        ov = pert_pts[i] if (pert_pts is not None and i < len(pert_pts)) else None
        d_i = _single_delta(df, tok, pts_override=ov, q_mult=q_mult, ex4_thr=ex4_thr, use_ret_yang=use_ret_yang)
        delta += d_i
        trig_any |= (d_i != 0.0)
    return delta, int(trig_any.sum())


def neighborhood_variants(expr: str) -> list[tuple[str, tuple[float, ...]]]:
    """Return exact +-2 integer neighborhood around frozen variant weights."""
    toks = [x.strip() for x in expr.split("+") if x.strip()]
    if not toks or toks == ["BASE"]:
        return []
    base_pts = [float(t.split("_")[2][1:]) for t in toks]
    out: list[tuple[str, tuple[float, ...]]] = []
    if len(toks) == 1:
        w = base_pts[0]
        cand_w = sorted({max(1.0, w - 2.0), w, w + 2.0})
        for cw in cand_w:
            out.append((f"{'_'.join(toks[0].split('_')[:2])}_{toks[0].split('_')[2][0]}{int(cw)}", (cw,)))
    else:
        w1, w2 = base_pts[0], base_pts[1]
        for dw1, dw2 in [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0), (0.0, 0.0), (-2.0, -2.0), (2.0, 2.0)]:
            nw1, nw2 = max(1.0, w1 + dw1), max(1.0, w2 + dw2)
            out.append((f"({int(nw1)},{int(nw2)})", (nw1, nw2)))
    return out


def compute_trade_diff(
    base_pk: pd.DataFrame,
    var_pk: pd.DataFrame,
    cal_ep: list[str],
    lo: str,
    hi: str,
    is_10cm: bool = False,
) -> dict[str, Any]:
    """Compute exact dropped/added trade counts, win rates, means, and empty-day delta."""
    def _slice(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["dt", "exit_dt", "c6", "r30", "r80"])
        s = df[(df["dt"] >= lo) & (df["dt"] <= hi)].copy()
        if s.empty:
            return pd.DataFrame(columns=["dt", "exit_dt", "c6", "r30", "r80"])
        if is_10cm:
            s["r30"] = s["net_ret_030"].astype(float) * 100.0
            s["r80"] = s["net_ret_080"].astype(float) * 100.0
        else:
            s["r30"] = s["net_ret"].astype(float) * 100.0
            s["r80"] = ((1.0 + s["net_ret"].astype(float)) / 0.997 * 0.992 - 1.0) * 100.0
        return s

    b_df = _slice(base_pk)
    v_df = _slice(var_pk)
    d2i = {d: i for i, d in enumerate(cal_ep)}

    def _held_cnt(df: pd.DataFrame) -> int:
        held: set[str] = set()
        for r in df.itertuples(index=False):
            i0, i1 = d2i.get(str(r.dt)[:10]), d2i.get(str(r.exit_dt)[:10])
            if i0 is not None and i1 is not None:
                for k in range(i0, i1 + 1):
                    held.add(cal_ep[k])
        return len(held)

    b_keys = set(zip(b_df["dt"], b_df["c6"]))
    v_keys = set(zip(v_df["dt"], v_df["c6"]))
    drop_rows = b_df[[(d, c) not in v_keys for d, c in zip(b_df["dt"], b_df["c6"])]]
    add_rows = v_df[[(d, c) not in b_keys for d, c in zip(v_df["dt"], v_df["c6"])]]

    def _st(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "wr_pct": 0.0, "mean30_pct": 0.0, "mean80_pct": 0.0}
        return {
            "n": int(len(sub)),
            "wr_pct": round(float((sub["r30"] > 0).mean() * 100.0), 1),
            "mean30_pct": round(float(sub["r30"].mean()), 2),
            "mean80_pct": round(float(sub["r80"].mean()), 2),
        }

    return {
        "base_n": int(len(b_df)),
        "var_n": int(len(v_df)),
        "net_n_delta": int(len(v_df) - len(b_df)),
        "empty_days_delta": int((len(cal_ep) - _held_cnt(v_df)) - (len(cal_ep) - _held_cnt(b_df))),
        "dropped": _st(drop_rows),
        "added": _st(add_rows),
    }
