#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_jw_builders_t3.py — Parameterized L1/L2/L4 20cm builders, pre-dedup A3/A4 & k_wide tracking."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import _jw_builders_t2 as jb2  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402
import _t3_common as tc  # noqa: E402
import _t3_slope_specs_l4l2 as sp42  # noqa: E402

pwl = tc.pwl


def _eval_leg(df: pd.DataFrame, sid: str, is_live: bool, flags: set[str]) -> tuple[np.ndarray, np.ndarray]:
    if df.empty:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)
    if sid == "s_20cm_l1_lowopen":
        sc = df["score"].to_numpy(float)
        thr = 69.0 if "L1_thr690" in flags else (69.5 if "L1_thr695" in flags else 70.0)
        km = (sc >= thr) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
        if is_live or ("L1_ov_2124" in flags):
            km &= ~df["is_ov_veto"].to_numpy(bool)
        return km, sc

    if sid == "s_20cm_l4_v11":
        rep: dict[str, np.ndarray] = {}
        if "L4_F05_sr" in flags:
            rep["f_sr"] = pwl(df["sr"].to_numpy(float), [0.099, 0.10, 0.15], [0.0, -2.5, -5.0])
        if "L4_F08_yz20" in flags:
            yz = df["yz20"].to_numpy(float)
            rep["f_yz20"] = np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0))
        if "L4_dist3_slope" in flags:
            rep["f_dist3"] = pwl(df["dist3"].to_numpy(float), [0.05, 0.10, 0.15], [0.0, 2.5, 4.0])
        thr = 69.5 if "L4_thr695" in flags else 70.0
        if "L4_sw2_eq4_pen4" in flags:
            return sp42._l4_recalc(
                df, rep=rep or None, thr=thr, sw_thr=999.0,
                sw_pen_fn=lambda sw: np.where(sw == 4.0, 4.0, np.where(sw >= 5.0, 999.0, 0.0)),
            )
        return sp42._l4_recalc(df, rep=rep or None, thr=thr)

    if sid == "s_20cm_l2_inst":
        thr = 68.5 if "L2_thr685" in flags else (69.5 if "L2_thr695" in flags else 70.0)
        rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3)) if "L2_rk_slope" in flags else None
        q1_val = 4.0 if "L2_quad1_4" in flags else 6.0
        nl_val = -3.0 if "L2_nolead_3" in flags else -6.0
        return sp42._l2_recalc(df, thr=thr, rk_new=rk_new, q1_val=q1_val, nl_val=nl_val)

    raise ValueError(sid)


def _zone_hit_20(df: pd.DataFrame, sid: str, sc_u: np.ndarray, w: str) -> np.ndarray:
    if w in ("L1_thr690", "L1_thr695", "L4_thr695", "L2_thr695", "L2_thr685"):
        return sc_u < 70.0
    if w == "L1_ov_2124":
        return np.zeros(len(df), dtype=bool)
    if w == "L4_F05_sr":
        return df["sr"].to_numpy(float) >= 0.10
    if w == "L4_F08_yz20":
        return df["yz20"].to_numpy(float) >= 1.0
    if w == "L4_dist3_slope":
        return (df["dist3"].to_numpy(float) > 0.05) & (df["dist3"].to_numpy(float) < 0.10)
    if w == "L4_sw2_eq4_pen4":
        return df["sw2_max_stk"].fillna(0.0).to_numpy(float) == 4.0
    if w == "L2_rk_slope":
        return (df["amt_rk"].fillna(99).to_numpy(float) >= 2.0) & (df["p_zt_cnt"].fillna(0.0).to_numpy(float) > 1.0)
    if w == "L2_quad1_4":
        return df["d_quad1"].to_numpy(float) > 0.0
    if w == "L2_nolead_3":
        return df["d_nolead"].to_numpy(float) < 0.0
    return np.zeros(len(df), dtype=bool)


LEG_PREFIX = {"s_20cm_l1_lowopen": "L1_", "s_20cm_l2_inst": "L2_", "s_20cm_l4_v11": "L4_"}


def build_20cm_joint(
    base: dict[str, Any], is_live: bool,
    main_flags: set[str] | None = None, wide_flags: set[str] | None = None,
    a3_thr: float = 0.0, a4_thr: float = 15.0,
    k_cap: int | None = None, k_col: str = "k_wide",
) -> pd.DataFrame:
    """Build 20cm (L4/L2/L1) 80bps pool with pre-dedup A3/A4, narrow-beats-wide & exact k_wide."""
    df_all = base["d25_80"] if is_live else base["d21_80"]
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    parts = []
    for sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        sub = df_all[df_all["sid"] == sid].copy().reset_index(drop=True)
        if sub.empty:
            continue
        pfx = LEG_PREFIX[sid]
        m_leg = {f for f in mflags if f.startswith(pfx)}
        w_leg = {f for f in wflags if f.startswith(pfx)}
        u_leg = m_leg | w_leg
        w1_ok = tbl.w1_ok_mask(sub)
        sp10 = sub["space_10d100_t1"].fillna(100.0).to_numpy(float)
        sp30 = sub["space_30d200_t1"].fillna(200.0).to_numpy(float)
        a_ok = w1_ok & (sp10 > a3_thr) & (sp30 > a4_thr)

        km_m, sc_m = _eval_leg(sub, sid, is_live, m_leg)
        pass_m = km_m & a_ok
        km_u, sc_u = _eval_leg(sub, sid, is_live, u_leg) if w_leg else (km_m, sc_m)
        pass_u = km_u & a_ok
        pass_w = pass_u & (~pass_m)

        nar = sub.loc[pass_m].copy()
        if not nar.empty:
            nar["score"] = sc_m[pass_m]
            if sid == "s_20cm_l2_inst" and is_live and m_leg:
                nar["l2_tiebreak_bonus"] = np.where(nar["l2_tiebreak_hit"].fillna(False), 4.0, 0.0)
            nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""

        wide = sub.loc[pass_w].copy()
        if not wide.empty and w_leg:
            wide["score"] = sc_u[pass_w]
            if sid == "s_20cm_l2_inst" and is_live:
                wide["l2_tiebreak_bonus"] = np.where(wide["l2_tiebreak_hit"].fillna(False), 4.0, 0.0)
            loo = {w: (_eval_leg(sub, sid, is_live, u_leg - {w})[0] & a_ok) for w in sorted(w_leg)}
            zhits = {w: _zone_hit_20(sub, sid, sc_u, w) for w in sorted(w_leg)}
            tags, kh, kn = [], [], []
            for pos in np.flatnonzero(pass_w):
                necs = [w for w in sorted(w_leg) if not bool(loo[w][pos])]
                zs = [w for w in sorted(w_leg) if bool(zhits[w][pos])]
                all_h = sorted(set(necs) | set(zs))
                if not all_h:
                    all_h = sorted(w_leg)
                tags.append("|".join(all_h))
                kh.append(len(all_h))
                kn.append(max(1, len(necs)))
            wide["is_wide"], wide["k_wide"], wide["k_nec"], wide["wide_tags"] = True, kh, kn, tags
            if k_cap is not None:
                wide = wide[wide[k_col] <= k_cap].copy()
        else:
            wide = sub.iloc[0:0].copy()

        # On any (buy_date, sid) with a narrow survivor, keep narrow strictly ahead of wide
        if not nar.empty and not wide.empty:
            nar_dts = set(nar["buy_date"].astype(str).str[:10])
            wide = wide[~wide["buy_date"].astype(str).str[:10].isin(nar_dts)].copy()
        comb = pd.concat([nar, wide], ignore_index=True)
        if not comb.empty:
            parts.append(comb)

    if not parts:
        return df_all.iloc[0:0].copy()
    out = pd.concat(parts, ignore_index=True)
    if is_live:
        out["_ls"] = out["score"] + np.where(out["sid"] == "s_20cm_l2_inst", out["l2_tiebreak_bonus"].fillna(0.0), 0.0)
        out = out.sort_values(["buy_date", "sid", "is_wide", "_ls", "tie_amt_bps"], ascending=[True, True, True, False, False], kind="mergesort")
        out = out.drop_duplicates(["buy_date", "sid"], keep="first").drop(columns=["_ls"]).reset_index(drop=True)
    return out
