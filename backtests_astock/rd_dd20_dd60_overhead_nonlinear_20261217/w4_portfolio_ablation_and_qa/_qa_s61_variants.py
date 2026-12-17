#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_qa_s61_variants.py — Candidate nonlinear penalty/veto rules & perturbations for W4 QA."""
from __future__ import annotations

from typing import Callable
import pandas as pd


def _adj(
    d: pd.DataFrame, sid: str, mask: pd.Series, delta: pd.Series | float,
    thr: float, s_thr: float | None = None, s_tier: str = "", a_tier: str = "",
) -> pd.DataFrame:
    out = d.copy()
    hit = (out["sid"] == sid) & mask.fillna(False)
    if not hit.any():
        return out
    dv = delta.loc[hit].astype(float) if isinstance(delta, pd.Series) else float(delta)
    out.loc[hit, "score"] = out.loc[hit, "score"].astype(float) + dv
    drop_m = hit & (out["score"].astype(float) < thr)
    out = out[~drop_m].copy().reset_index(drop=True)
    if s_thr is not None and s_tier and a_tier:
        dem = (out["sid"] == sid) & (out["score"].astype(float) < s_thr) & (out["tier"] == s_tier)
        out.loc[dem, "tier"] = a_tier
    return out


def _veto(d: pd.DataFrame, sid: str, mask: pd.Series) -> pd.DataFrame:
    return d[~((d["sid"] == sid) & mask.fillna(False))].copy().reset_index(drop=True)


def _r_1to2_c(d: pd.DataFrame, lo: float = -0.25, hi: float = -0.35, sc: float = 1.0) -> pd.DataFrame:
    p20 = d["dd20_hl"].map(lambda x: -45.0 * sc if x < hi else (-20.0 * sc if x < lo else 0.0))
    p60 = d["dd60_hl"].map(lambda x: -15.0 * sc if x < hi else (-8.0 * sc if x < lo else 0.0))
    return _adj(d, "s_1to2", (d["dd20_hl"] < lo) | (d["dd60_hl"] < lo), p20 + p60, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")


def _r_1to2_b(d: pd.DataFrame) -> pd.DataFrame:
    def _pen(r):
        if -0.25 <= r["dd20_hl"] <= -0.18 and r["dd60_hl"] >= -0.35:
            return 0.0
        p = -55.0 if r["dd20_hl"] < -0.35 else (-28.0 if r["dd20_hl"] < -0.25 else 0.0)
        if r["overhead_amt_ratio_60d"] >= 0.70:
            p += -18.0 if r["dd60_hl"] < -0.35 else (-10.0 if r["dd60_hl"] < -0.25 else 0.0)
        return p
    pen = d.apply(_pen, axis=1)
    return _adj(d, "s_1to2", pen < 0, pen, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")


def _r_3to4(d: pd.DataFrame, pcol: str, lo: float = -0.25, hi: float = -0.10, pts: float = -15.0) -> pd.DataFrame:
    m = d["dd20_hl"].between(lo, hi, inclusive="both") & (d[pcol] <= 0.50)
    return _adj(d, "s_3to4", m, pts, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")


def _r_2to3(d: pd.DataFrame) -> pd.DataFrame:
    p = d["dd20_hl"].map(lambda x: -10.0 if x < -0.35 else (-5.0 if x < -0.25 else 0.0))
    return _adj(d, "s_2to3", d["dd20_hl"] < -0.25, p, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")


def _r_l1(d: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "pen4":
        return _adj(d, "s_20cm_l1_lowopen", d["days_since_peak_60d"] > 20, -4.0, 70.0)
    if mode == "d60_dd60_pen10":
        return _adj(d, "s_20cm_l1_lowopen", (d["days_since_peak_60d"] > 20) & (d["dd60_hl"] > -0.25), -10.0, 70.0)
    return _veto(d, "s_20cm_l1_lowopen", (d["days_since_peak_60d"] > 20) & (d["dd60_hl"] > -0.25))


def get_variants() -> list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]]:
    return [
        ("P0_S61_Base", lambda d: d.copy()),
        ("W1_1to2_Hard_dd20_lt35", lambda d: _veto(d, "s_1to2", d["dd20_hl"] < -0.35)),
        ("W1_1to2_Nonlin_C_PureDD", lambda d: _r_1to2_c(d)),
        ("W1_1to2_C_Perturb_Lo", lambda d: _r_1to2_c(d, -0.28, -0.38, 0.7)),
        ("W1_1to2_C_Perturb_Hi", lambda d: _r_1to2_c(d, -0.22, -0.32, 1.3)),
        ("W1_1to2_Nonlin_B_Reclaim", lambda d: _r_1to2_b(d)),
        ("W1_2to3_Nonlin_A_Stepped", lambda d: _r_2to3(d)),
        ("W1_2to3_Hard_dd20_lt25", lambda d: _veto(d, "s_2to3", d["dd20_hl"] < -0.25)),
        ("W2_3to4_pos20cc_Net15", lambda d: _r_3to4(d, "pos20_cc", -0.25, -0.10, -15.0)),
        ("W2_3to4_pos20hl_Net15", lambda d: _r_3to4(d, "pos20_hl", -0.25, -0.10, -15.0)),
        ("W2_3to4_pos20cc_Tight12", lambda d: _r_3to4(d, "pos20_cc", -0.22, -0.12, -12.0)),
        ("W2_3to4_pos20cc_Wide18", lambda d: _r_3to4(d, "pos20_cc", -0.28, -0.08, -18.0)),
        ("W3_L1_Days60gt20_Pen4", lambda d: _r_l1(d, "pen4")),
        ("W3_L1_D60DD60_Pen10", lambda d: _r_l1(d, "d60_dd60_pen10")),
        ("W3_L1_D60DD60_Veto", lambda d: _r_l1(d, "d60_dd60_veto")),
        ("J1_3to4cc15_L1Pen4", lambda d: _r_l1(_r_3to4(d, "pos20_cc"), "pen4")),
        ("J2_3to4cc15_L1D60DD60_Pen10", lambda d: _r_l1(_r_3to4(d, "pos20_cc"), "d60_dd60_pen10")),
        ("J3_1to2C_3to4cc15_L1Pen4", lambda d: _r_l1(_r_3to4(_r_1to2_c(d), "pos20_cc"), "pen4")),
        ("J4_1to2Hard35_3to4cc15_L1Pen4", lambda d: _r_l1(_r_3to4(_veto(d, "s_1to2", d["dd20_hl"] < -0.35), "pos20_cc"), "pen4")),
        ("J5_1to2C_3to4hl15_L1Pen4", lambda d: _r_l1(_r_3to4(_r_1to2_c(d), "pos20_hl"), "pen4")),
        ("J6_1to2C_3to4cc15_L1D60DD60P10", lambda d: _r_l1(_r_3to4(_r_1to2_c(d), "pos20_cc"), "d60_dd60_pen10")),
    ]
