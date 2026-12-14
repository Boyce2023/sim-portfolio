#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t2_inject_engine.py — Fast per-strategy true score-table injection & D15/marginal/T9 evaluator."""
from __future__ import annotations

import sys
from typing import Any, Callable

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t2_common import DENSE_HI, DENSE_LO, LONG_HI, LONG_LO

import _fm_daybyday_engine as fe  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402

SD_L4 = 6.324420882616706
SD_L2 = 5.979453827899261


def build_single_leg_df(
    ctx: dict[str, Any], sid: str,
    delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    mask_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    thr_off: float = 0.0,
) -> pd.DataFrame:
    """Build exact S4.5+F061 candidate pool for one strategy with score/mask/threshold injection."""
    base, pit = ctx["base"], ctx["tgb_pit"]
    a4_thr = 18.0
    ctx_lite = type("CtxLite", (), {
        "ref30": base["ref30"], "ref80": base["ref80"], "assets": base["assets"],
        "prev_all": base["prev_all"], "comp": {"dm": base["dm"]}, "abn_cache": base["abn_cache"],
    })()

    if sid == "s_1to2":
        d12 = base["d12"]
        b_pk, b_ut = jb1._eval_s12_cached(base, set())
        kw: dict[str, Any] = {"thr_off": thr_off}
        if delta_fn is not None:
            kw["sc_h_delta"] = delta_fn(pit["12h"])
            kw["sc_t_delta"] = delta_fn(pit["12t"])
        if mask_fn is not None:
            kw["extra_h"] = mask_fn(pit["12h"])
            kw["extra_t"] = mask_fn(pit["12t"])
        m_pk, m_ut = pat12._eval_1to2_raw(d12, **kw)
        df = jb2.apply_custom_a34(jb1._s12_diff_patch(base, b_pk, b_ut, m_pk, m_ut), 0.0, a4_thr)
    elif sid == "s_2to3":
        p23 = base["p23"]
        sh = p23["df_h"]["base_sc"].to_numpy(float).copy()
        st = p23["df_tf"]["base_sc"].to_numpy(float).copy()
        if delta_fn is not None:
            sh = sh + delta_fn(pit["23h"])
            st = st + delta_fn(pit["23t"])
        eh = mask_fn(pit["23h"]) if mask_fn is not None else None
        et = mask_fn(pit["23t"]) if mask_fn is not None else None
        b23_pk = jb1._s23_eval(base, set())
        m23_pk = pat._pick_2to3_table(p23, sh, st, -0.065, 0.025, 15, 20, 90.0 + thr_off, False, eh, et)
        df = jb2.apply_custom_a34(jb1._s23_diff_patch(base, b23_pk, m23_pk), 0.0, a4_thr)
    elif sid == "s_3to4":
        df34 = base["p34"]["trig_cache"][0.065]
        sc = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        if delta_fn is not None:
            sc = sc + delta_fn(pit["34"])
        em = mask_fn(pit["34"]) if mask_fn is not None else None
        _, o80 = pat.build_3to4_override(ctx_lite, df34, base["p34"]["pe34_fake_ut"], sc_vec=sc, thr=90.0 + thr_off, extra_mask=em)
        df = jb2.apply_custom_a34(o80, 0.0, a4_thr)
    elif sid == "s_4to5":
        df45 = base["p45"]
        sc = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
        if delta_fn is not None:
            sc = sc + delta_fn(pit["45"])
        em = df45["in_base_pool"].to_numpy(bool)
        if mask_fn is not None:
            em = em & mask_fn(pit["45"])
        _, o80 = pat.build_4to5_override(ctx_lite, df45, sc_vec=sc, thr=114.0 + thr_off, extra_mask=em)
        df = jb2.apply_custom_a34(o80, 0.0, a4_thr)
    else:
        df = _build_sh_or_20cm(ctx, sid, delta_fn, mask_fn, thr_off)

    if df.empty:
        return pd.DataFrame(columns=["buy_date", "code6", "name", "sid", "score", "net_ret", "is_untrig", "buy_hhmm", "exit_date", "exit_hhmm", "mtm_pairs_json", "tie_amt_bps", "is_wide", "k_wide", "k_nec", "wide_tags"])
    df["is_wide"], df["k_wide"], df["k_nec"], df["wide_tags"] = False, 0, 0, ""
    return df[df["buy_date"].astype(str).str[:10].between(LONG_LO, LONG_HI)].reset_index(drop=True)


def _build_sh_or_20cm(
    ctx: dict[str, Any], sid: str,
    delta_fn: Callable[[pd.DataFrame], np.ndarray] | None,
    mask_fn: Callable[[pd.DataFrame], np.ndarray] | None,
    thr_off: float,
) -> pd.DataFrame:
    base, pit = ctx["base"], ctx["tgb_pit"]
    if sid == "s_high":
        orig_sh = jb2.eval_shigh_mask_and_score
        thr = 88.0 + thr_off
        def _sh_w(hv: pd.DataFrame, fl: set[str]) -> tuple[np.ndarray, np.ndarray]:
            _, sc = orig_sh(hv, fl)
            sc2 = sc + (0.0 if delta_fn is None else delta_fn(pit["sh"]))
            op2 = hv["op2"].to_numpy(float)
            non_sc = hv["sim_ok"].fillna(False).to_numpy(bool) & (~(
                (op2 > 0.045) | (op2 < -0.065) | hv["s_reg"].fillna(False).to_numpy(bool) | hv["tox"].fillna(False).to_numpy(bool)
                | (hv["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (hv["lh1"].fillna(0).to_numpy(float) >= 3)
                | hv["us_drop_veto"].fillna(False).to_numpy(bool) | hv["early_launch_veto"].fillna(False).to_numpy(bool)
                | (hv["d1_to"].to_numpy(float) > 35.0) | hv["zdjk_active"].fillna(False).to_numpy(bool)
                | (hv["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
            ))
            km2 = non_sc & (sc2 >= thr)
            if mask_fn is not None:
                km2 &= mask_fn(pit["sh"])
            return km2, sc2
        jb2.eval_shigh_mask_and_score = _sh_w
        try:
            return jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, 18.0)
        finally:
            jb2.eval_shigh_mask_and_score = orig_sh

    m20 = {"L4_F05_sr", "L4_F08_yz20", "L2_rk_slope"}
    orig_20 = jb3._eval_leg
    thr = 70.0 + thr_off
    def _20_w(df: pd.DataFrame, s_id: str, is_live: bool, fl: set[str]) -> tuple[np.ndarray, np.ndarray]:
        km, sc = orig_20(df, s_id, is_live, fl)
        if not is_live or s_id != sid:
            if is_live and s_id == "s_20cm_l4_v11":
                ps4 = pit["25"].loc[base["d25_80"]["sid"] == "s_20cm_l4_v11"].reset_index(drop=True)
                km = km & (ps4["t1_margin_elig"].to_numpy(float) > 0.5)
            return km, sc
        psub = pit["25"].loc[base["d25_80"]["sid"] == s_id].reset_index(drop=True)
        if s_id == "s_20cm_l4_v11":
            sc2 = sc + (0.0 if delta_fn is None else delta_fn(psub))
            km2 = (
                (sc2 >= thr) & (df["open_ret"].to_numpy(float) >= -0.10 - 1e-9) & (df["open_ret"].to_numpy(float) <= -0.03 + 1e-9)
                & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
                & (~df["is_ov_veto"].fillna(False).to_numpy(bool)) & (psub["t1_margin_elig"].to_numpy(float) > 0.5)
            )
        elif s_id == "s_20cm_l2_inst":
            sc_pre = df["score_pre_c2"].to_numpy(float).copy()
            rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3))
            d_core = 3.0 * np.interp(df["p_zt_cnt"].to_numpy(float), [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - df["rk_wt"].to_numpy(float))
            sc_pre += d_core / SD_L2 * 10.0 + (0.0 if delta_fn is None else delta_fn(psub))
            km2 = (sc_pre >= thr) & (df["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
            c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
            sc2 = np.where((sc_pre >= thr) & c2_el, np.maximum(thr + 0.01, sc_pre - 5.0), sc_pre)
        else:
            sc2 = sc + (0.0 if delta_fn is None else delta_fn(psub))
            km2 = np.isfinite(sc2) & (sc2 >= thr) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        return km2, sc2

    jb3._eval_leg = _20_w
    try:
        c25 = jb3.build_20cm_joint(base, True, m20, set(), 0.0, 18.0)
    finally:
        jb3._eval_leg = orig_20
    return c25[c25["sid"] == sid].copy().reset_index(drop=True)


def _trade_list_stats(rets: list[float]) -> tuple[int, float, float, float]:
    if not rets:
        return 0, np.nan, np.nan, np.nan
    arr = np.asarray(rets, dtype=float) * 100.0
    return int(len(arr)), round(float((arr > 0).mean() * 100.0), 1), round(float(arr.mean()), 2), round(float((arr < -7.0).mean() * 100.0), 1)


def _calc_pool_dew(df_leg: pd.DataFrame, lo: str, hi: str) -> float:
    if df_leg.empty:
        return np.nan
    sub = df_leg[df_leg["buy_date"].astype(str).str[:10].between(lo, hi) & (~df_leg["is_untrig"].fillna(False))].copy()
    if sub.empty:
        return np.nan
    return round(float(sub.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2)


def eval_single_leg_variant(
    ctx: dict[str, Any], sid: str, df_leg: pd.DataFrame,
    base_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run single-strategy Wave 5B 80bps forward mirror on Long & Dense + stripTop1 + marginal anatomy."""
    base = ctx["base"]
    rp = base["raw_pit"]
    rk = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    cal_long = [d for d in base["cal_l"] if LONG_LO <= d <= LONG_HI]

    res = fe.run_daybyday_forward_mirror(
        base["assets"], df_leg, rk, cal_long, base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    ml = fe.calc_full_d15_metrics(res["dr"], res["dr"], res["c300"], res["tdf"], res["cal"], LONG_LO, LONG_HI)
    md = fe.calc_full_d15_metrics(res["dr"], res["dr"], res["c300"], res["tdf"], res["cal"], DENSE_LO, DENSE_HI)
    tdf = res["tdf"]
    v_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): (str(r.name), float(r.net_ret)) for r in tdf.itertuples(index=False)} if not tdf.empty else {}
    pool_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in df_leg[~df_leg["is_untrig"].fillna(False)].itertuples(index=False)} if not df_leg.empty else set()

    st_top1_l, st_top1_d, st_casc_l = ml["nav_80x"], md["nav_80x"], ml["nav_80x"]
    add_ks, drop_ks, casc_ks = [], [], []
    if base_eval is not None:
        b_keys = base_eval["v_keys"]
        b_pool = base_eval["pool_keys"]
        drop_ks = sorted(set(b_keys) - set(v_keys))
        add_ks = sorted(set(v_keys) - set(b_keys))
        dr_dts = {k[0] for k in drop_ks}
        casc_ks = [k for k in add_ks if (k[0] not in dr_dts) and (k in b_pool)]
        pos_adds = [k for k in sorted(add_ks, key=lambda x: v_keys[x][1], reverse=True) if v_keys[k][1] > 0]
        for lbl, blk in [("top1", pos_adds[:1]), ("casc", casc_ks)]:
            if not blk:
                continue
            bset = set(blk)
            m_keep = ~pd.Series(list(zip(df_leg["buy_date"].astype(str).str[:10], df_leg["code6"].astype(str).str.zfill(6))), index=df_leg.index).isin(bset)
            rs_s = fe.run_daybyday_forward_mirror(
                base["assets"], df_leg.loc[m_keep], rk, cal_long, base["prev_all"], rp["hs300_map"], "080",
                zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
                mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
            )
            if lbl == "top1":
                st_top1_l = fe.calc_full_d15_metrics(rs_s["dr"], rs_s["dr"], rs_s["c300"], rs_s["tdf"], rs_s["cal"], LONG_LO, LONG_HI)["nav_80x"]
                st_top1_d = fe.calc_full_d15_metrics(rs_s["dr"], rs_s["dr"], rs_s["c300"], rs_s["tdf"], rs_s["cal"], DENSE_LO, DENSE_HI)["nav_80x"]
            else:
                st_casc_l = fe.calc_full_d15_metrics(rs_s["dr"], rs_s["dr"], rs_s["c300"], rs_s["tdf"], rs_s["cal"], LONG_LO, LONG_HI)["nav_80x"]

    add_rets = [v_keys[k][1] for k in add_ks]
    drop_rets = [base_eval["v_keys"][k][1] for k in drop_ks] if base_eval else []
    add_rets_d = [v_keys[k][1] for k in add_ks if DENSE_LO <= k[0] <= DENSE_HI]
    drop_rets_d = [base_eval["v_keys"][k][1] for k in drop_ks if DENSE_LO <= k[0] <= DENSE_HI] if base_eval else []
    an, awr, aavg, abl7 = _trade_list_stats(add_rets)
    dn, dwr, davg, dbl7 = _trade_list_stats(drop_rets)
    dan, dawr, daavg, dabl7 = _trade_list_stats(add_rets_d)
    ddn, ddwr, ddavg, ddbl7 = _trade_list_stats(drop_rets_d)
    p_add_n = len(pool_keys - base_eval["pool_keys"]) if base_eval else 0
    p_drop_n = len(base_eval["pool_keys"] - pool_keys) if base_eval else 0

    return {
        "res": res, "v_keys": v_keys, "pool_keys": pool_keys,
        "add_ks": add_ks, "drop_ks": drop_ks, "casc_ks": casc_ks,
        "metrics": {
            "long_n": ml["n"], "long_wr%": ml["wr%"], "long_avg%": ml["avg_ret%"],
            "long_pool_dew%": _calc_pool_dew(df_leg, LONG_LO, LONG_HI),
            "long_80x": ml["nav_80x"], "long_stTop1_80x": st_top1_l, "long_stCasc_80x": st_casc_l,
            "long_mdd%": ml["mdd%"], "long_c300_x": ml["c300_x"], "long_ex300_x": ml["geo_ex300_x"], "long_ex300_pp": ml["arith_ex300_pp"],
            "dense_n": md["n"], "dense_wr%": md["wr%"], "dense_avg%": md["avg_ret%"],
            "dense_pool_dew%": _calc_pool_dew(df_leg, DENSE_LO, DENSE_HI),
            "dense_80x": md["nav_80x"], "dense_stTop1_80x": st_top1_d,
            "dense_mdd%": md["mdd%"], "dense_c300_x": md["c300_x"], "dense_ex300_x": md["geo_ex300_x"], "dense_ex300_pp": md["arith_ex300_pp"],
            "add_n": an, "add_wr%": awr, "add_avg%": aavg, "add_bl7%": abl7,
            "drop_n": dn, "drop_wr%": dwr, "drop_avg%": davg, "drop_bl7%": dbl7,
            "dense_add_n": dan, "dense_add_wr%": dawr, "dense_add_avg%": daavg,
            "dense_drop_n": ddn, "dense_drop_wr%": ddwr, "dense_drop_avg%": ddavg,
            "casc_n": len(casc_ks), "pool_add_n": p_add_n, "pool_drop_n": p_drop_n,
        },
    }
