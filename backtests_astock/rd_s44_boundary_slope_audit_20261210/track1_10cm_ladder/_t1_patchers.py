#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_patchers.py — Exact S4.4 override (o30, o80) builders for s_2to3, s_1to2, s_3to4, s_4to5."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _t1_wave5b_eval as w5e  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402


def _from_ref_or_new(
    ref30: dict, ref80: dict, bps_lu: dict, sid: str, strat: str, bd: str, c6: str, name: str,
    sc: float, tier: str, r: Any, is_ut: bool = False, extra_abn: dict | None = None,
) -> tuple[dict, dict]:
    k = (sid, bd, c6, is_ut)
    if k in ref30:
        return (
            {**ref30[k], "score": float(sc), "tier": tier, "_has_abn": True},
            {**ref80[k], "score": float(sc), "tier": tier, "_has_abn": True},
        )
    if is_ut:
        _bh = r.get("buy_hhmm", np.nan) if isinstance(r, dict) else getattr(r, "buy_hhmm", np.nan)
        _eh = r.get("exit_hhmm", np.nan) if isinstance(r, dict) else getattr(r, "exit_hhmm", np.nan)
        _op = r.get("open_pct", 0.0) if isinstance(r, dict) else getattr(r, "open_pct", 0.0)
        _sv = r.get("sv_org_60d", 0) if isinstance(r, dict) else getattr(r, "sv_org_60d", 0)
        rec = {
            "buy_date": bd, "buy_hhmm": int(_bh) if pd.notna(_bh) else 935, "exit_date": bd,
            "exit_hhmm": int(_eh) if pd.notna(_eh) else (1030 if strat == "3to4" else 1130),
            "code6": c6, "name": str(name),
            "strategy": strat, "sid": sid, "tier": tier, "score": float(sc), "is_untrig": True,
            "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(_op) if pd.notna(_op) else 0.0,
            "net_ret": 0.0, "mtm_pairs_json": "[]", "sv_org_60d": int(_sv) if pd.notna(_sv) else 0,
            "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0,
            **({"_needs_abn": True} if extra_abn is None else {**extra_abn, "_has_abn": True}),
        }
        return rec, dict(rec)
    p30 = r["mtm_pairs_030"] if isinstance(r, dict) else r.mtm_pairs_030
    r30 = float(r["net_ret_030"] if isinstance(r, dict) else r.net_ret_030)
    r80 = float(r["net_ret_080"] if isinstance(r, dict) else r.net_ret_080)
    rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
    p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
    base = {
        "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"] if isinstance(r, dict) else r.buy_hhmm),
        "exit_date": str(r["exit_dt"] if isinstance(r, dict) else r.exit_dt)[:10],
        "exit_hhmm": int(r["exit_hhmm"] if isinstance(r, dict) else r.exit_hhmm),
        "code6": c6, "name": str(name), "strategy": strat, "sid": sid, "tier": tier, "score": float(sc),
        "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)),
        "open_pct": float((r.get("open_pct", 0.0) if isinstance(r, dict) else getattr(r, "open_pct", 0.0)) or 0.0),
        "sv_org_60d": int((r.get("sv_org_60d", 0) if isinstance(r, dict) else getattr(r, "sv_org_60d", 0)) or 0),
        "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0,
        **({"_needs_abn": True} if extra_abn is None else {**extra_abn, "_has_abn": True}),
    }
    return {**base, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)}, {**base, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)}


def _pick_2to3_table(
    p23: dict, sc_h: np.ndarray, sc_t: np.ndarray, open_lo: float, open_hi: float,
    psz_max: int, sv_max: int, thr: float, sv_all_years: bool, extra_h: np.ndarray | None, extra_t: np.ndarray | None,
) -> dict[str, dict]:
    parts = []
    for is_tf, df, sc_v, em in [(False, p23["df_h"], sc_h, extra_h), (True, p23["df_tf"], sc_t, extra_t)]:
        m = (
            df["open_pct"].between(open_lo, open_hi).to_numpy(bool)
            & (df["plate_sz"].to_numpy(int) < psz_max)
            & (sc_v >= thr) & (~df["w1_veto"].to_numpy(bool))
            & df["net_ret_080"].notna().to_numpy(bool)
        )
        if is_tf:
            m &= df["core_gate"].to_numpy(bool)
        if sv_all_years:
            m &= (df["sv_org_60d"].to_numpy(int) < sv_max)
        else:
            m &= ~((df["dt"].astype(str).to_numpy() >= "2025-01-01") & (df["sv_org_60d"].to_numpy(int) >= sv_max))
        if em is not None:
            m &= em
        if not m.any():
            continue
        sub = df.loc[m].copy()
        sub["_sc"] = sc_v[m]
        sub["_neg_op"] = -sub["open_pct"].to_numpy(float)
        sub["_neg_psz"] = -sub["plate_sz"].to_numpy(float)
        parts.append(sub)
    if not parts:
        return {}
    all_df = pd.concat(parts, ignore_index=True)
    rows = all_df.to_dict("records")
    rows.sort(key=lambda r: (str(r["dt"])[:10], -float(r["_sc"]), -float(r["open_pct"]), -float(r["plate_sz"]), str(r["c6"]).zfill(6)))
    taken, fdt, fhh = [], "", 0
    for r in rows:
        bd, bh = str(r["dt"])[:10], int(r["buy_hhmm"])
        if (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh):
            taken.append(r)
            fdt, fhh = str(r["exit_dt"])[:10], int(r["exit_hhmm"])
    return {str(r["dt"])[:10]: r for r in taken}


def build_2to3_override(
    ctx: w5e.Wave5BContext, p23: dict, open_lo: float = -0.065, open_hi: float = 0.025,
    psz_max: int = 15, sv_max: int = 20, thr: float = 90.0, sv_all_years: bool = False,
    sc_h: np.ndarray | None = None, sc_t: np.ndarray | None = None,
    extra_h: np.ndarray | None = None, extra_t: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_h, df_tf = p23["df_h"], p23["df_tf"]
    sc_h0, sc_t0 = df_h["base_sc"].to_numpy(float), df_tf["base_sc"].to_numpy(float)
    base_pk = _pick_2to3_table(p23, sc_h0, sc_t0, -0.065, 0.025, 15, 20, 90.0, False, None, None)
    var_pk = _pick_2to3_table(
        p23, sc_h0 if sc_h is None else sc_h, sc_t0 if sc_t is None else sc_t,
        open_lo, open_hi, psz_max, sv_max, thr, sv_all_years, extra_h, extra_t,
    )
    d30_23 = ctx.comp["pack"]["d30_9"][ctx.comp["pack"]["d30_9"]["sid"] == "s_2to3"]
    d80_23 = ctx.comp["pack"]["d80_9"][ctx.comp["pack"]["d80_9"]["sid"] == "s_2to3"]
    pack30_by_dt = {str(r["buy_date"])[:10]: r for r in d30_23.to_dict("records")}
    pack80_by_dt = {str(r["buy_date"])[:10]: r for r in d80_23.to_dict("records")}
    bps_lu = ctx.assets["bps_lu"]
    out30, out80 = [], []
    for dt in sorted(var_pk.keys()):
        vr = var_pk[dt]
        br = base_pk.get(dt)
        c6, sc_v = str(vr["c6"]).zfill(6), float(vr["_sc"])
        tier = sh2a.assign_tier("2to3", sc_v)
        if br is not None and str(br["c6"]).zfill(6) == c6 and dt in pack30_by_dt:
            out30.append({**pack30_by_dt[dt], "score": sc_v, "tier": tier})
            out80.append({**pack80_by_dt[dt], "score": sc_v, "tier": tier})
        else:
            abn = {
                "sig_date": str(vr["sig_date"])[:10], "space_10d100_t1": float(vr["space_10d100_t1"]),
                "space_30d200_t1": float(vr["space_30d200_t1"]), "reg_letter_10d": int(vr["reg_letter_10d"]),
                "reg_risk_10d": int(vr["reg_risk_10d"]), "halt_10d": 0, "zdjk_active": bool(vr["zdjk_active"]),
                "zdjk_json_same_dt": False, "mkt_ice_3d_max": int(vr["mkt_ice_3d_max"]),
            }
            r30, r80 = _from_ref_or_new(ctx.ref30, ctx.ref80, bps_lu, "s_2to3", "2to3", dt, c6, vr["name"], sc_v, tier, vr, False, abn)
            r30.pop("_has_abn", None); r80.pop("_has_abn", None)
            out30.append(r30); out80.append(r80)
    return pd.DataFrame(out30), pd.DataFrame(out80)


def build_3to4_override(
    ctx: w5e.Wave5BContext, df34: pd.DataFrame, pe34_fake_ut: set[tuple[str, str]],
    sc_vec: np.ndarray | None = None, thr: float = 90.0, extra_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = (df34["base_sc"] - df34["f_T17_to_out"]).to_numpy(float) if sc_vec is None else np.asarray(sc_vec, dtype=float)
    bm = df34["bmask"].to_numpy(bool).copy()
    if extra_mask is not None:
        bm &= extra_mask
    cb = df34["can_buy"].to_numpy(bool)
    m_buy = bm & cb & (sc >= thr)
    sub = df34.loc[m_buy].copy()
    sub["_sc_use"] = sc[m_buy]
    rows34 = sub.to_dict("records")
    rows34.sort(key=lambda r: (str(r["dt"])[:10], int(r["buy_hhmm"]), -(float(r["_sc_use"]) * 10.0 + float(r.get("prio_tie", 0.0) or 0.0) * 0.1), str(r["c6"]).zfill(6)))
    taken34, fdt34, fhh34 = [], "", 0
    for r in rows34:
        bd, bh = str(r["dt"])[:10], int(r["buy_hhmm"])
        if (not fdt34) or (bd > fdt34) or (bd == fdt34 and bh > fhh34):
            taken34.append(r)
            fdt34, fhh34 = str(r["exit_dt"])[:10], int(r["exit_hhmm"])
    bps_lu, out30, out80 = ctx.assets["bps_lu"], [], []
    pk_dts = set()
    for r in taken34:
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
        pk_dts.add(bd)
        r30, r80 = _from_ref_or_new(ctx.ref30, ctx.ref80, bps_lu, "s_3to4", "3to4", bd, c6, r["name"], sc_v, sh2a.assign_tier("3to4", sc_v), r, False)
        out30.append(r30); out80.append(r80)
    m_ut = bm & (~cb) & (sc >= thr)
    for idx in np.flatnonzero(m_ut):
        rr = df34.iloc[idx]
        bd, c6, sc_v = str(rr["dt"])[:10], str(rr["c6"]).zfill(6), float(sc[idx])
        if (bd, c6) in pe34_fake_ut:
            continue
        k = ("s_3to4", bd, c6, True)
        if (k in ctx.ref30) or (bd >= "2025-01-01" and bd not in pk_dts):
            r30, r80 = _from_ref_or_new(ctx.ref30, ctx.ref80, bps_lu, "s_3to4", "3to4", bd, c6, rr["name"], sc_v, sh2a.assign_tier("3to4", sc_v), rr, True)
            out30.append(r30); out80.append(r80)
    sh2a._enrich_new_rows(out30, ctx.prev_all, ctx.comp["dm"], ctx.abn_cache)
    sh2a._enrich_new_rows(out80, ctx.prev_all, ctx.comp["dm"], ctx.abn_cache)
    return pd.DataFrame(out30), pd.DataFrame(out80)


def build_4to5_override(
    ctx: w5e.Wave5BContext, df45: pd.DataFrame, sc_vec: np.ndarray | None = None,
    thr: float = 114.0, extra_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float) if sc_vec is None else np.asarray(sc_vec, dtype=float)
    m = df45["can_buy"].to_numpy(bool) & (sc >= thr)
    if extra_mask is not None:
        m &= extra_mask
    bps_lu, out30, out80 = ctx.assets["bps_lu"], [], []
    for idx in np.flatnonzero(m):
        r = df45.iloc[idx]
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(sc[idx])
        r30, r80 = _from_ref_or_new(ctx.ref30, ctx.ref80, bps_lu, "s_4to5", "4to5", bd, c6, r["name"], sc_v, "4to5_SJ114_7f_DtDefer", r, False)
        out30.append(r30); out80.append(r80)
    sh2a._enrich_new_rows(out30, ctx.prev_all, ctx.comp["dm"], ctx.abn_cache)
    sh2a._enrich_new_rows(out80, ctx.prev_all, ctx.comp["dm"], ctx.abn_cache)
    return pd.DataFrame(out30), pd.DataFrame(out80)
