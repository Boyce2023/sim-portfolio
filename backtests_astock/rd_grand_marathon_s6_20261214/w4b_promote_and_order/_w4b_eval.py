#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4b_eval.py — Full multi-fee (80/120/150/200bps), 6-window, stripCasc, and exTop1/exTop3 evaluator."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w4b_engine as eng  # noqa: E402


def compute_win(res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    """Compute MTM NAV, MDD%, HS300 excess, injected trade stats, and exTop1/exTop3."""
    cal = [str(d) for d in res["cal"]]
    dr = np.asarray(res["dr"], dtype=np.float64)
    c300 = np.asarray(res["c300"], dtype=np.float64)
    idx = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not idx:
        return {"nav": 1.0, "mdd%": 0.0, "ex300_x": 1.0, "n_tot": 0, "inj_n": 0, "inj_wr%": 0.0, "inj_y_n": 0, "inj_y_wr%": 0.0, "inj_hold_wr%": 0.0, "inj_ex1": 1.0, "inj_ex3": 1.0}
    dr_w, c3_w = dr[idx], c300[idx]
    eq = np.cumprod(1.0 + dr_w)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    c3x = float(np.prod(1.0 + c3_w))
    tdf = res["tdf"]
    tw = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
    inj = tw[tw["is_inj"].fillna(False)] if (not tw.empty and "is_inj" in tw.columns) else pd.DataFrame()
    inj_rets = np.sort(inj["net_ret"].to_numpy(float))[::-1] if not inj.empty else np.array([], dtype=float)
    nav_ex1 = nav / float(1.0 + inj_rets[0]) if len(inj_rets) >= 1 and inj_rets[0] > 0 else nav
    top3_pos = [r for r in inj_rets[:3] if r > 0]
    nav_ex3 = nav / float(np.prod([1.0 + r for r in top3_pos])) if top3_pos else nav
    inj_wr = float((inj["net_ret"] > 0).mean() * 100.0) if not inj.empty else 0.0
    inj_y = inj[inj["was_yielded"].fillna(False)] if (not inj.empty and "was_yielded" in inj.columns) else pd.DataFrame()
    inj_h = inj[~inj["was_yielded"].fillna(False)] if (not inj.empty and "was_yielded" in inj.columns) else pd.DataFrame()
    return {
        "nav": round(nav, 4), "mdd%": round(mdd, 2), "ex300_x": round(nav / max(c3x, 1e-9), 4),
        "n_tot": int(len(tw)), "inj_n": int(len(inj)), "inj_wr%": round(inj_wr, 1),
        "inj_y_n": int(len(inj_y)),
        "inj_y_wr%": round(float((inj_y["net_ret"] > 0).mean() * 100.0), 1) if not inj_y.empty else 0.0,
        "inj_hold_wr%": round(float((inj_h["net_ret"] > 0).mean() * 100.0), 1) if not inj_h.empty else 0.0,
        "inj_ex1": round(nav_ex1, 4), "inj_ex3": round(nav_ex3, 4),
    }


def _strip_luck(
    base_df_s5: pd.DataFrame,
    base_tdf: pd.DataFrame,
    var_df_s5: pd.DataFrame,
    var_df_inj: pd.DataFrame | None,
    var_tdf: pd.DataFrame,
    stk_map: dict[str, dict[str, Any]],
    assets: dict[str, Any],
    rank_fn: Callable,
    cal: list[str],
    prev_all: dict[str, str],
    hs300_map: dict[str, float],
    fee_bps: float,
    preempt_bps: float,
    yield_mode: str,
    zdjk_fn: Any,
    apply_u1: bool,
    mkt_amt_map: dict[str, float],
    ice_3d_map: dict[str, int],
) -> dict[str, Any]:
    """Identify S5 drops/cascades vs baseline and re-run without cascade S5 trades and without top-1 added trade."""
    def _kset(df: pd.DataFrame) -> dict[tuple[str, str, str], float]:
        if df.empty:
            return {}
        return {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): float(r.net_ret) for r in df.itertuples(index=False)}

    b_s5 = base_tdf[~base_tdf["is_inj"].fillna(False)] if (not base_tdf.empty and "is_inj" in base_tdf.columns) else base_tdf
    v_s5 = var_tdf[~var_tdf["is_inj"].fillna(False)] if (not var_tdf.empty and "is_inj" in var_tdf.columns) else var_tdf
    bk, vk = _kset(b_s5), _kset(v_s5)
    dr = set(bk) - set(vk)
    ad_s5 = set(vk) - set(bk)
    dr_dts = {k[0] for k in dr}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in base_df_s5[~base_df_s5["is_untrig"].fillna(False)].itertuples(index=False)}
    cascs = {k for k in ad_s5 if (k[0] not in dr_dts) and (k in b_pool)}

    if cascs:
        s5_keys = pd.Series(list(zip(var_df_s5["buy_date"].astype(str).str[:10], var_df_s5["sid"].astype(str), var_df_s5["code6"].astype(str).str.zfill(6))))
        r_sc = eng.run_w4b_forward_mirror(
            assets, var_df_s5[~s5_keys.isin(cascs)], var_df_inj, stk_map, rank_fn, cal, prev_all, hs300_map,
            fee_bps=fee_bps, preempt_bps=preempt_bps, yield_mode=yield_mode, zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_u1,
            mkt_amt_map=mkt_amt_map, ice_3d_map=ice_3d_map,
        )
    else:
        r_sc = None

    # Top-1 positive newly added trade (either inj or added S5)
    ad_all = []
    for r in var_tdf.itertuples(index=False):
        k = (str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
        if bool(getattr(r, "is_inj", False)) or (k in ad_s5):
            if float(r.net_ret) > 0:
                ad_all.append((float(r.net_ret), bool(getattr(r, "is_inj", False)), str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)))
    r_t1 = None
    if ad_all:
        _, is_ij, bd1, sid1, c1 = max(ad_all, key=lambda x: x[0])
        v_s5_use = var_df_s5
        v_ij_use = var_df_inj
        if is_ij and v_ij_use is not None and not v_ij_use.empty:
            m = (v_ij_use["buy_date"].astype(str).str[:10] == bd1) & (v_ij_use["code6"].astype(str).str.zfill(6) == c1)
            v_ij_use = v_ij_use[~m]
        elif not is_ij:
            m = (v_s5_use["buy_date"].astype(str).str[:10] == bd1) & (v_s5_use["sid"].astype(str) == sid1) & (v_s5_use["code6"].astype(str).str.zfill(6) == c1)
            v_s5_use = v_s5_use[~m]
        r_t1 = (v_s5_use, v_ij_use)
    return {"drop_n": len(dr), "add_s5_n": len(ad_s5), "casc_n": len(cascs), "r_sc": r_sc, "t1_pools": r_t1}


def build_base_res(env: dict[str, Any], fee_list: tuple[float, ...] = (80.0, 120.0, 150.0, 200.0)) -> dict[float, dict[str, Any]]:
    ctx = env["ctx"]
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    rk_def = eng.make_w4b_rank_fn()
    out: dict[float, dict[str, Any]] = {}
    for fb in fee_list:
        r2 = eng.run_w4b_forward_mirror(base["assets"], cache["v2_p13"], None, env["stk_map"], rk_def, cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", ice_3d_map=rp["ice_3d_max"])
        r3 = eng.run_w4b_forward_mirror(base["assets"], cache["v3_clean"], None, env["stk_map"], rk_def, cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        out[fb] = {"r2": r2, "r3": r3}
    return out


def eval_w4b_row(
    env: dict[str, Any],
    base_res: dict[float, dict[str, Any]],
    tag: str,
    df_inj: pd.DataFrame | None,
    *,
    yield_mode: str = "plan_A",
    rank_fn: Callable | None = None,
    fee_list: tuple[float, ...] = (80.0, 120.0, 150.0, 200.0),
    preempt_bps: float = 30.0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a Wave 4B configuration across M2/P1a/P2/P3/P4/M3, 80/120/150/200bps, stripCasc, and exTop1/3."""
    ctx, stk_map = env["ctx"], env["stk_map"]
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    rk = rank_fn or eng.make_w4b_rank_fn()
    hi_l = cache["cal_l"][-1]
    wins_m2 = [("M2", "2021-11-16", "2024-12-31"), ("P1a", "2021-11-16", "2024-09-23")]
    wins_m3 = [("P2", "2025-02-13", "2025-12-31"), ("P3", "2026-01-01", hi_l), ("P4", "2026-07-01", hi_l), ("M3", "2025-02-13", hi_l)]
    row: dict[str, Any] = {"tag": tag, "yield_mode": yield_mode, **(extra_meta or {})}
    res_by_fee: dict[float, tuple[dict[str, Any], dict[str, Any]]] = {}
    for fb in fee_list:
        r2 = eng.run_w4b_forward_mirror(base["assets"], cache["v2_p13"], df_inj, stk_map, rk, cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=preempt_bps, yield_mode=yield_mode, ice_3d_map=rp["ice_3d_max"])
        r3 = eng.run_w4b_forward_mirror(base["assets"], cache["v3_clean"], df_inj, stk_map, rk, cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=preempt_bps, yield_mode=yield_mode, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        res_by_fee[fb] = (r2, r3)
        fi = int(fb)
        for wn, lo, hi in wins_m2:
            m = compute_win(r2, lo, hi)
            row[f"{wn}_{fi}x"] = m["nav"]
            if fi == 120:
                row[f"{wn}_mdd120"] = m["mdd%"]
                row[f"{wn}_ex300_120"] = m["ex300_x"]
                row[f"{wn}_inj_n"] = m["inj_n"]
                row[f"{wn}_inj_wr"] = m["inj_wr%"]
                row[f"{wn}_inj_y_n"] = m["inj_y_n"]
                row[f"{wn}_inj_ex1"] = m["inj_ex1"]
                row[f"{wn}_inj_ex3"] = m["inj_ex3"]
            elif fi == 150:
                row[f"{wn}_mdd150"] = m["mdd%"]
        for wn, lo, hi in wins_m3:
            m = compute_win(r3, lo, hi)
            row[f"{wn}_{fi}x"] = m["nav"]
            if fi == 120:
                row[f"{wn}_mdd120"] = m["mdd%"]
                row[f"{wn}_ex300_120"] = m["ex300_x"]
                row[f"{wn}_inj_n"] = m["inj_n"]
                row[f"{wn}_inj_wr"] = m["inj_wr%"]
                row[f"{wn}_inj_y_n"] = m["inj_y_n"]
                row[f"{wn}_inj_y_wr"] = m["inj_y_wr%"]
                row[f"{wn}_inj_h_wr"] = m["inj_hold_wr%"]
                row[f"{wn}_inj_ex1"] = m["inj_ex1"]
                row[f"{wn}_inj_ex3"] = m["inj_ex3"]
            elif fi == 150:
                row[f"{wn}_mdd150"] = m["mdd%"]

    r2_120, r3_120 = res_by_fee[120.0]
    lk2 = _strip_luck(cache["v2_p13"], base_res[120.0]["r2"]["tdf"], cache["v2_p13"], df_inj, r2_120["tdf"], stk_map, base["assets"], rk, cache["cal_h"], prev_all, rp["hs300_map"], 120.0, preempt_bps, yield_mode, base["zdjk_fn"], False, rp["mkt_amt_t"], rp["ice_3d_max"])
    lk3 = _strip_luck(cache["v3_clean"], base_res[120.0]["r3"]["tdf"], cache["v3_clean"], df_inj, r3_120["tdf"], stk_map, base["assets"], rk, cache["cal_l"], prev_all, rp["hs300_map"], 120.0, preempt_bps, yield_mode, base["zdjk_fn"], True, rp["mkt_amt_t"], rp["ice_3d_max"])
    r2_sc = lk2["r_sc"] or r2_120
    r3_sc = lk3["r_sc"] or r3_120
    row["M2_drop"], row["M2_casc"] = lk2["drop_n"], lk2["casc_n"]
    row["M3_drop"], row["M3_casc"] = lk3["drop_n"], lk3["casc_n"]
    row["M2_blk"], row["M3_blk"] = len(r2_120["blocked_events"]), len(r3_120["blocked_events"])
    row["M3_untrig_y"] = r3_120["pit_checks"]["t2_yield_untrig"]
    row["M3_cond_kept"] = r3_120["pit_checks"]["t2_cond_kept"]
    for wn, lo, hi in wins_m2:
        row[f"{wn}_stCasc_120x"] = compute_win(r2_sc, lo, hi)["nav"]
    for wn, lo, hi in wins_m3:
        row[f"{wn}_stCasc_120x"] = compute_win(r3_sc, lo, hi)["nav"]
    if lk3["t1_pools"] is not None:
        vs5, vij = lk3["t1_pools"]
        rt1 = eng.run_w4b_forward_mirror(base["assets"], vs5, vij, stk_map, rk, cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=120.0, preempt_bps=preempt_bps, yield_mode=yield_mode, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        row["M3_stTop1_add_120x"] = compute_win(rt1, "2025-02-13", hi_l)["nav"]
        row["P3_stTop1_add_120x"] = compute_win(rt1, "2026-01-01", hi_l)["nav"]
    else:
        row["M3_stTop1_add_120x"] = row["M3_120x"]
        row["P3_stTop1_add_120x"] = row["P3_120x"]
    return row
