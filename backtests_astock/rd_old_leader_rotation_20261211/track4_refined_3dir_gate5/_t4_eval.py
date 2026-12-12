#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t4_eval.py — Exact S4.5+F061, ArchC_Full_k1+F061 & Standalone 1to2 Gate 5 evaluators."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LINE23_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
T3_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
for _p in (LINE23_DIR, T3_DIR, W2A_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import RULES_JSON, calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
from step4_anti_overfit_audit import _strict_code_luck  # noqa: E402

import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _w2a_common as wc  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def build_old_key_set(ctx: dict[str, Any], old_col: str) -> set[tuple[str, str]]:
    """Build (buy_date, code6) set where old_col is True in pit[12h] or pit[12t]."""
    out: set[tuple[str, str]] = set()
    for pk in ("12h", "12t"):
        p = ctx["pit"][pk]
        m = p[old_col].fillna(False).to_numpy(bool)
        for bd, c6 in zip(p.loc[m, "buy_date"].astype(str).str[:10], p.loc[m, "code6"].astype(str).str.zfill(6)):
            out.add((bd, c6))
    return out


def eval_1to2_raw_t4(
    d12: dict,
    fresh_first_old_keys: set[tuple[str, str]] | None = None,
    **kw: Any,
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], tuple]]:
    """Exact copy of _t1_patcher_1to2._eval_1to2_raw with optional within-day fresh-first tiebreak."""
    if fresh_first_old_keys is None:
        return pat12._eval_1to2_raw(d12, **kw)

    # Extract params matching pat12._eval_1to2_raw defaults
    thr_off = float(kw.get("thr_off", 0.0))
    sp_norm = float(kw.get("sp_norm", 45.0))
    sp_mon = float(kw.get("sp_mon", 38.0))
    fb_thr = float(kw.get("fb_thr", 295.0))
    mon_dir_thr = float(kw.get("mon_dir_thr", 310.0))
    mon_dir_lead = float(kw.get("mon_dir_lead", 0.025))
    tight_thr = float(kw.get("tight_thr", 37.0))
    open_lo = float(kw.get("open_lo", 0.022))
    open_hi = float(kw.get("open_hi", 0.078))
    mon_lo = float(kw.get("mon_lo", 0.020))
    mon_hi = float(kw.get("mon_hi", 0.088))
    mmon_lo = float(kw.get("mmon_lo", 0.015))
    mmon_hi = float(kw.get("mmon_hi", 0.090))
    sc_h_delta = kw.get("sc_h_delta")
    sc_t_delta = kw.get("sc_t_delta")
    sp_h_delta = kw.get("sp_h_delta")
    sp_t_delta = kw.get("sp_t_delta")
    recompute_tbrk = bool(kw.get("recompute_tbrk", False))
    extra_h = kw.get("extra_h")
    extra_t = kw.get("extra_t")

    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h = hf["score_active"].to_numpy(float) + (0.0 if sc_h_delta is None else sc_h_delta)
    sp_h = hf["sp_v"].to_numpy(float) + (0.0 if sp_h_delta is None else sp_h_delta)
    sc_t = tf["sc_kpl"].to_numpy(float) + (0.0 if sc_t_delta is None else sc_t_delta)
    sp_t = tf["sp_kpl"].to_numpy(float) + (0.0 if sp_t_delta is None else sp_t_delta)
    tbrk1_h = (hf["f_auc_rk_bon"].to_numpy(float) == 35.0)
    if recompute_tbrk:
        new_rk, d_bon = pat12._recompute_hist_tbrk_delta(hf, open_lo, open_hi, mon_lo, mon_hi)
        sc_h = sc_h + d_bon
        tbrk1_h = (new_rk == 1)
    nt3_h, nt3_t = sc_h - hf["f_v18_t3"].to_numpy(float), sc_t - tf["f_v18_t3"].to_numpy(float)

    wk = (hf["gap_days"] >= 3).to_numpy(bool)
    if (open_lo, open_hi, mon_lo, mon_hi) == (0.022, 0.078, 0.020, 0.088):
        o_win = hf["open_in_win"].to_numpy(bool)
    else:
        o_win = np.where(wk, hf["d2_o_pct"].between(mon_lo, mon_hi).to_numpy(bool), hf["d2_o_pct"].between(open_lo, open_hi).to_numpy(bool))
    c_ok = hf["common_ok"].to_numpy(bool)
    l1, l2, l3, nd, ac = hf["pass_l1"].to_numpy(bool), hf["pass_l2"].to_numpy(bool), hf["pass_l3"].to_numpy(bool), hf["pass_nd"].to_numpy(bool), hf["pass_ac"].to_numpy(bool)
    pt = (hf["d1_seal_tightness"].to_numpy(float) >= tight_thr)
    thr_h = hf["thr_vec"].to_numpy(float) + thr_off

    m_t1 = c_ok & o_win & (sp_h >= sp_norm) & (sc_h >= thr_h) & l1 & l2 & l3 & nd & ac & pt
    m_t2 = hf["m_t2_flag"].to_numpy(bool)
    m_mon = c_ok & wk & hf["d2_o_pct"].between(mmon_lo, mmon_hi).to_numpy(bool) & (sp_h >= sp_mon) & (sc_h >= thr_h) & l1 & l2 & l3 & nd & ac & pt
    cat_h = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy(bool)
    fb_h = (
        c_ok & o_win & l1 & l2 & l3 & nd & ac & pt
        & np.isin(hf["rk_theme"].fillna(99).to_numpy(), [2, 3]) & tbrk1_h
        & (hf["xq_pre_d2"].to_numpy() < 4) & (hf["f_pos20_d0"].fillna(0.5).to_numpy() <= 0.40) & cat_h
        & (hf["lhb_lh_cnt_d1"].to_numpy() == 0) & (hf["surf_yz_d1"].to_numpy() != 1) & (nt3_h >= fb_thr)
    )
    if extra_h is not None:
        m_t1 &= extra_h; m_t2 &= extra_h; m_mon &= extra_h; fb_h &= extra_h
    tot_v18 = m_t1 | m_t2 | (m_mon & (~(m_t1 | m_t2)))
    tot_v19 = tot_v18 | fb_h
    sv_h = np.where(m_t1 | m_t2, sc_h + 1000.0, np.where(m_mon, sc_h, sc_h + 500.0))

    if "_struct_static" not in d12:
        vp = hf[(hf["plate"] != "其他") & hf["pass_l1"]]
        pg = vp.groupby(["d2_dt", "plate"], as_index=False).agg(p_sz_max=("p_sz", "max"), p_theme_med=("s_prior_dual", "median"))
        pg_m = pg[pg["p_sz_max"] >= 2].copy()
        pg_m["rk_theme"] = pg_m.groupby("d2_dt")["p_theme_med"].rank(ascending=False, method="min")
        dt1 = pg_m[pg_m["rk_theme"] == 1].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
        dt2 = pg_m[pg_m["rk_theme"] == 2].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
        dt3 = pg_m[pg_m["rk_theme"] == 3].sort_values(["d2_dt", "p_theme_med"], ascending=[True, False]).drop_duplicates("d2_dt").set_index("d2_dt")
        dom_p, mel_d = {}, set()
        for dd in sorted(dt1.index):
            r1 = dt1.loc[dd]; r2 = dt2.loc[dd] if dd in dt2.index else None; r3 = dt3.loc[dd] if dd in dt3.index else None
            m1, m2 = float(r1["p_theme_med"]), float(r2["p_theme_med"]) if r2 is not None else 0.0
            s1, s2 = int(r1["p_sz_max"]), int(r2["p_sz_max"]) if r2 is not None else 1
            if ((m1 - m2) >= 20.0) or ((s1 >= 6) and (s1 / max(1, s2) >= 2.0)):
                dom_p[dd] = str(r1["plate"])
            if r1 is not None and r2 is not None and r3 is not None and (m1 - float(r3["p_theme_med"])) <= 15.0 and max(s1, s2, int(r3["p_sz_max"])) <= 5 and min(s1, s2, int(r3["p_sz_max"])) >= 2:
                mel_d.add(dd)
        d12["_struct_static"] = (dom_p, mel_d)
    dom_p, mel_d = d12["_struct_static"]
    v18_pl = hf.loc[tot_v18].groupby("d2_dt")["plate"].apply(set).to_dict() if tot_v18.any() else {}
    dom_nd = {dd for dd, dp in dom_p.items() if dp not in v18_pl.get(dd, ())}
    if tot_v19.any():
        tmp_h = hf.loc[tot_v19, ["d2_dt", "rk_theme"]].copy(); tmp_h["_sv"] = sv_h[tot_v19]
        bad_dts = {d for d, g in tmp_h.groupby("d2_dt") if (g["rk_theme"] == 1).any() and pd.notna(g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"]) and g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] >= 4}
        pass_h = tot_v19 & (~hf["d2_dt"].isin(bad_dts)).to_numpy() & (~(hf["d2_dt"].isin(dom_nd).to_numpy() & (hf["rk_theme"].to_numpy() == 3))) & (~(hf["d2_dt"].isin(mel_d).to_numpy() & (~((hf["buyable_mkt_open_rk"].to_numpy() <= 2) | hf["notice_hard"].to_numpy() | hf["is_ma"].to_numpy()))))
    else:
        pass_h = tot_v19

    # TF side
    is_mt = tf["is_monday"].to_numpy(bool)
    o_ok_t = tf["o_ok"].to_numpy(bool) if (open_lo, open_hi, mon_lo, mon_hi) == (0.022, 0.078, 0.020, 0.088) else np.where(is_mt, tf["open_pct"].between(mon_lo, mon_hi).to_numpy(bool), tf["open_pct"].between(open_lo, open_hi).to_numpy(bool))
    tbrk1_t = (tf["true_buy_rk"].to_numpy() == 1)
    if recompute_tbrk:
        in_wt = tf["common_ok"].to_numpy(bool) & o_ok_t
        tmp_t = pd.DataFrame({"dt": tf["dt"], "plate": tf["plate"], "r_short": tf["r_short"], "o": np.where(in_wt, tf["open_pct"], -9.99), "bo": np.where(tf["common_ok"].to_numpy(bool), tf["open_pct"], -9.99)})
        rk_t = tmp_t.groupby(["dt", "plate"])["o"].rank(ascending=False, method="min").to_numpy()
        srk_t = tmp_t.groupby(["dt", "plate", "r_short"])["bo"].rank(ascending=False, method="min").to_numpy()
        hsub_t = ((tf["p_sz"] >= 8) & (tf["r_short"] != tf["plate"]) & (tf["r_short"] != "其他") & (tf["r_short"] != "")).to_numpy(bool)
        bon_t = np.where(rk_t == 1, 35.0, np.where(hsub_t & (srk_t == 1), 24.0, np.where(rk_t == 2, 8.0, -25.0)))
        sc_t = sc_t + (bon_t - tf["f_auc_rk_bon"].to_numpy(float))
        nt3_t = sc_t - tf["f_v18_t3"].to_numpy(float)
        tbrk1_t = (rk_t == 1)
    pt_t = (tf["d1_seal_tightness"].fillna(0.0).to_numpy(float) >= tight_thr) if tight_thr != 37.0 else tf["p_tight"].to_numpy(bool)
    pur_t = tf["common_ok"].to_numpy(bool) & tf["pass_l1"].to_numpy(bool) & tf["pass_l2"].to_numpy(bool) & tf["pass_ac"].to_numpy(bool) & pt_t
    thr_t = tf["thr_vec"].to_numpy(float) + thr_off
    cat_t = (tf["notice_hard"] | tf["is_ma"] | tf["is_pioneer_word"] | tf["has_new_term"] | tf["own_new"]).to_numpy(bool)
    mt1_t = pur_t & o_ok_t & tf["pass_l3"].to_numpy(bool) & tf["pass_nd"].to_numpy(bool) & (sp_t >= sp_norm) & (sc_t >= thr_t)
    mt2_t = tf["common_ok"].to_numpy(bool) & (tf["p_sz"] == 1).to_numpy(bool) & cat_t & tf["open_pct"].between(0.035, 0.078).to_numpy(bool) & (tf["mkt_open_rk"] <= 3).to_numpy(bool) & tf["pass_l2"].to_numpy(bool) & pt_t & ((tf["dd20_d0"] <= 0.88) | tf["clean_brk60"]).to_numpy(bool)
    mm_t = mt1_t | mt2_t
    mmon_t = pur_t & is_mt & tf["open_pct"].between(mmon_lo, mmon_hi).to_numpy(bool) & tf["pass_l3"].to_numpy(bool) & tf["pass_nd"].to_numpy(bool) & (sp_t >= sp_mon) & (sc_t >= thr_t)
    v18_t = mm_t | mmon_t
    fb_t = (~v18_t) & pur_t & o_ok_t & tf["pass_l3"].to_numpy(bool) & tf["pass_nd"].to_numpy(bool) & tf["rk_theme"].isin([2, 3]).to_numpy(bool) & tbrk1_t & (tf["xq_pre"] < 4).to_numpy(bool) & (tf["pos20_d0"] <= 0.40).to_numpy(bool) & cat_t & (~tf["lhb_bad_seat"].to_numpy(bool)) & (nt3_t >= fb_thr)
    if extra_t is not None:
        mm_t &= extra_t; v18_t &= extra_t; fb_t &= extra_t
    tot_t = v18_t | fb_t
    sv_t = np.where(mm_t, sc_t + 1000.0, np.where(v18_t, sc_t, sc_t - 500.0))
    if tot_t.any():
        st_s = tf.loc[tot_t, ["dt", "rk_theme", "plate", "ts_dom_t1", "ts_dom_plate", "ts_melee", "mkt_open_rk", "notice_hard", "is_ma"]].copy()
        st_s["_sv"] = sv_t[tot_t]
        bad_td = {d for d, g in st_s.groupby("dt") if (g["rk_theme"] == 1).any() and 4 <= g.sort_values("_sv", ascending=False).iloc[0]["rk_theme"] < 99}
        tot_t &= (~tf["dt"].isin(bad_td)).to_numpy()
        for d_u, grp in tf[tot_t].groupby("dt"):
            if bool(grp["ts_dom_t1"].iloc[0]) and not (tf.loc[tot_t & (tf["dt"] == d_u) & v18_t, "plate"] == str(grp["ts_dom_plate"].iloc[0])).any():
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["rk_theme"] == 3).to_numpy())
            if bool(grp["ts_melee"].iloc[0]):
                tot_t &= ~((tf["dt"] == d_u).to_numpy() & (tf["mkt_open_rk"].to_numpy() > 2) & (~tf["notice_hard"].to_numpy()) & (~tf["is_ma"].to_numpy()))

    hc, tcm, tf30, tf80 = d12["h_cache"], d12["tf_cache"], d12["tf30_12"], d12["tf80_12"]
    cand_rows, ut_map = [], {}
    for idx in np.flatnonzero(pass_h):
        r = hf.iloc[idx]
        bd, c6, sc_v = str(r["d2_dt"])[:10], str(r["c6"]).zfill(6), float(sc_h[idx])
        do_dir = bool(int(r["gap_days"]) >= 3 and sc_v >= mon_dir_thr and float(r["buy_open_lead"]) >= mon_dir_lead)
        sm = hc.get((bd, c6, do_dir))
        sv_off = float(sv_h[idx] - sc_v)
        if sm is None:
            ut_map[(bd, c6)] = (bd, c6, str(r["name"]), sc_v, float(r["d2_o_pct"]), 935, 1130)
        else:
            cand_rows.append({"dt": bd, "c6": c6, "name": str(r["name"]), "_sc": sc_v, "_sv_off": sv_off, "open_pct": float(r["d2_o_pct"]), **sm})
    for idx in np.flatnonzero(tot_t):
        r = tf.iloc[idx]
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(sc_t[idx])
        do_dir = bool(bool(r["is_monday"]) and sc_v >= mon_dir_thr and float(r["open_lead"]) >= mon_dir_lead)
        sv_off = float(sv_t[idx] - sc_v)
        key = (bd, c6)
        if key in tf30 and do_dir == bool(r["is_direct_o"]):
            t3 = tf30[key]
            if bool(t3.get("is_untrig", False)):
                ut_map[key] = (bd, c6, str(r["name"]), sc_v, float(r["open_pct"]), int(t3.get("buy_hhmm", 935)), int(t3.get("exit_hhmm", 1130)))
            else:
                p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
                r30 = float(t3["net_ret"]); r80 = tf80.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
                cand_rows.append({"dt": bd, "c6": c6, "name": str(r["name"]), "_sc": sc_v, "_sv_off": sv_off, "open_pct": float(r["open_pct"]),
                                  "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]),
                                  "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30, "exit_at_open": False})
        else:
            sm = tcm.get((bd, c6, do_dir))
            if sm is None:
                ut_map[key] = (bd, c6, str(r["name"]), sc_v, float(r["open_pct"]), 935, 1130)
            else:
                cand_rows.append({"dt": bd, "c6": c6, "name": str(r["name"]), "_sc": sc_v, "_sv_off": sv_off, "open_pct": float(r["open_pct"]), **sm})

    cand_rows.sort(key=lambda r: (
        str(r["dt"])[:10],
        1 if (str(r["dt"])[:10], str(r["c6"]).zfill(6)) in fresh_first_old_keys else 0,
        -(float(r["_sc"]) + float(r["_sv_off"])),
        str(r["c6"]).zfill(6),
    ))
    pk_map, fdt12, fop12 = {}, "", False
    for r in cand_rows:
        bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        if (not fdt12) or (bd > fdt12) or (bd == fdt12 and fop12):
            pk_map[(bd, c6)] = r
            fdt12, fop12 = str(r["exit_dt"])[:10], bool(r.get("exit_at_open", False))
    ut_clean = {k: v for k, v in ut_map.items() if k not in pk_map}
    return pk_map, ut_clean


def _shigh_hook_pre_sweet(hv: pd.DataFrame, fl: set[str], pre_delta: np.ndarray | None, mask_v: np.ndarray | None, orig_sh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate s_high with score delta applied BEFORE the +6 sweet bonus (>=88 guard)."""
    km, sc = orig_sh(hv, fl)
    if pre_delta is None and mask_v is None:
        return km, sc
    pion = hv["m1_pion_sh_3d"].fillna(-1.0).to_numpy(float)
    p_hi = 0.25 if "SH_pion25" in fl else 0.22
    in_sw = (pion > 0.04) & (pion <= p_hi)
    # Recover sc_pre from sc (since orig_sh added +6 when sc_pre>=88 and in_sw)
    sc_pre0 = np.where((sc >= 94.0) & in_sw, sc - 6.0, sc)
    sc_pre = sc_pre0 + (0.0 if pre_delta is None else pre_delta)
    sc2 = np.where((sc_pre >= 88.0) & in_sw, sc_pre + 6.0, sc_pre)
    thr = 86.0 if "SH_thr86" in fl else 88.0
    op_min = -0.075 if "SH_op2_green75" in fl else -0.065
    op2 = hv["op2"].to_numpy(float)
    veto = (
        (op2 > 0.045) | (op2 < op_min)
        | hv["s_reg"].fillna(False).to_numpy(bool) | hv["tox"].fillna(False).to_numpy(bool)
        | (hv["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (hv["lh1"].fillna(0).to_numpy(float) >= 3)
        | hv["us_drop_veto"].fillna(False).to_numpy(bool) | hv["early_launch_veto"].fillna(False).to_numpy(bool)
        | (hv["d1_to"].to_numpy(float) > 35.0)
        | hv["zdjk_active"].fillna(False).to_numpy(bool) | (hv["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
    )
    km2 = hv["sim_ok"].fillna(False).to_numpy(bool) & (~veto) & (sc2 >= thr)
    if mask_v is not None:
        km2 &= mask_v
    return km2, sc2


def _assemble_s45_f061_t4(ctx: dict[str, Any], hooks: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble S4.5+F061 supporting fresh-first 1to2 and pre-sweet s_high deltas cleanly."""
    use_h = {k: v for k, v in hooks.items() if k not in ("s12_ff_old_col", "shigh_pre")}
    if "l4" not in use_h:
        use_h.update(_l4_f061_hook())

    ff_col = hooks.get("s12_ff_old_col")
    sh_pre = hooks.get("shigh_pre")
    orig_12 = pat12._eval_1to2_raw
    orig_sh = jb2.eval_shigh_mask_and_score
    base = ctx["base"]
    orig_s12_cache = base.pop("_s12_eval_cache", None)

    if ff_col is not None:
        old_keys = build_old_key_set(ctx, ff_col)
        # Ensure s12 branch in assemble_with_hooks runs (even if no score/mask hook)
        if "s12" not in use_h:
            use_h["s12"] = lambda df_h, p12h, df_tf, p12t: {}
        # Important: b_pk = unmodified baseline, m_pk = fresh-first variant!
        b_pk0, b_ut0 = orig_12(base["d12"])
        base.setdefault("_s12_eval_cache", {})[()] = (b_pk0, b_ut0)
        pat12._eval_1to2_raw = lambda d12, _ok=old_keys, **kw: eval_1to2_raw_t4(d12, fresh_first_old_keys=_ok, **kw)

    if sh_pre is not None:
        sd_fn, mk_fn = sh_pre
        psh = ctx["pit"]["sh"]
        jb2.eval_shigh_mask_and_score = lambda hv, fl: _shigh_hook_pre_sweet(
            hv, fl, sd_fn(hv, psh) if sd_fn else None, mk_fn(hv, psh) if mk_fn else None, orig_sh
        )

    try:
        v2, v3 = assemble_with_hooks(ctx, use_h)
    finally:
        pat12._eval_1to2_raw = orig_12
        jb2.eval_shigh_mask_and_score = orig_sh
        base.pop("_s12_eval_cache", None)
        if orig_s12_cache is not None:
            base["_s12_eval_cache"] = orig_s12_cache
    return v2, v3


def eval_s45_f061_t4(
    ctx: dict[str, Any],
    b2_f061: pd.DataFrame, rb2_f061: dict,
    b3_f061: pd.DataFrame, rb3_f061: dict,
    tag: str, grp: str, hooks: dict[str, Any], collect_diffs: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    base = ctx["base"]
    rp = base["raw_pit"]
    v2, v3 = _assemble_s45_f061_t4(ctx, hooks)
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    mis = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2023-12-31")
    m24 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2024-01-01", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")

    m2_120, _ = calc_120bps_daily_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2026-12-03")
    y25_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2025-12-31")
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", "2026-12-03")

    lk2 = jwe._strip_luck_joint(base["assets"], b2_f061, rb2_f061["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_f061, rb3_f061["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    sc = _strict_code_luck(ctx, v2, v3, {"lk2": lk2, "lk3": lk3, "r2_80x": m2["nav_80x"], "r3_80x": m3["nav_80x"], "oos26_80x": m26["nav_80x"]})

    # Identify exact Top1 positive added trade in M2 & M3
    pos2 = [k for k in sorted(lk2["ad_list"], key=lambda x: lk2["v_keys"][x][1], reverse=True) if lk2["v_keys"][k][1] > 0]
    pos3 = [k for k in sorted(lk3["ad_list"], key=lambda x: lk3["v_keys"][x][1], reverse=True) if lk3["v_keys"][k][1] > 0]
    t1_m2 = f"{pos2[0][0]} {pos2[0][2]} {lk2['v_keys'][pos2[0]][0]} (+{lk2['v_keys'][pos2[0]][1]*100:.2f}%)" if pos2 else "NONE"
    t1_m3 = f"{pos3[0][0]} {pos3[0][2]} {lk3['v_keys'][pos3[0]][0]} (+{lk3['v_keys'][pos3[0]][1]*100:.2f}%)" if pos3 else "NONE"

    row = {
        "group": grp, "tag": tag,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_plr": m2["plr"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120,
        "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"], "m2_cal": m2["calmar"],
        "m2_stCasc_code": sc["m2_stCasc_code"], "m2_stTop1_code": sc["m2_stTop1_code"], "m2_top1_add": t1_m2,
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_swap": lk2["swap_n"], "m2_casc": lk2["casc_n"],
        "is21_23_80x": mis["nav_80x"], "y24_80x": m24["nav_80x"], "y25_80x": m25["nav_80x"], "y25_120x": y25_120,
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120,
        "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"], "m3_cal": m3["calmar"],
        "m3_stCasc_code": sc["m3_stCasc_code"], "m3_stTop1_code": sc["m3_stTop1_code"], "m3_top1_add": t1_m3,
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
        "oos26_n": m26["n"], "oos26_wr%": m26["wr%"], "oos26_plr": m26["plr"],
        "oos26_80x": m26["nav_80x"], "oos26_120x": oos26_120, "oos26_ex300x": m26["geo_ex300_x"],
        "oos26_mdd%": m26["mdd%"], "oos26_stCasc_code": sc["oos26_stCasc_code"], "oos26_stTop1_code": sc["oos26_stTop1_code"],
    }
    diffs: list[dict[str, Any]] = []
    if collect_diffs:
        for ep, lk in [("M2", lk2), ("M3", lk3)]:
            for k in lk["dr_list"]:
                diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2)})
            for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
                for k in lst:
                    diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2)})
    return row, diffs, {"v2": v2, "v3": v3, "r2": r2, "r3": r3, "lk2": lk2, "lk3": lk3}


def eval_archc_f061_t4(
    ctx: dict[str, Any], tag: str, hooks: dict[str, Any],
    b2_k1: pd.DataFrame | None = None, rb2_k1: dict | None = None,
    b3_k1: pd.DataFrame | None = None, rb3_k1: dict | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict, pd.DataFrame, dict]:
    """Fixed ArchC_Full_k1 + F061 parity evaluator (properly handles s12/s23/s45/shigh even when mflags is empty)."""
    base, pit = ctx["base"], ctx["pit"]
    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    l2 = {x["id"] for x in rules["list2_wide_fallback_pool_k1"]}
    use_hooks = dict(hooks)
    if "l4" not in use_hooks:
        use_hooks.update(_l4_f061_hook())

    orig_20 = jb3._eval_leg
    orig_b12 = jb1.build_1to2_joint
    orig_b23 = jb1.build_2to3_joint
    orig_b45 = jb1.build_4to5_joint
    orig_s12_raw = pat12._eval_1to2_raw
    orig_s23_pk = pat._pick_2to3_table
    orig_s34_sc = jb1._s34_scores
    orig_sh = jb2.eval_shigh_mask_and_score
    orig_s12_cache = base.pop("_s12_eval_cache", None)

    # 1. 20cm hook
    def _20_wrap(df, sid, is_live, fl):
        km, sc = orig_20(df, sid, is_live, fl)
        da = base["d25_80"] if is_live else base["d21_80"]
        pa = pit["25"] if is_live else pit["21"]
        psub = pa.loc[da["sid"] == sid].reset_index(drop=True)
        k_map = {"s_20cm_l4_v11": "l4", "s_20cm_l2_inst": "l2", "s_20cm_l1_lowopen": "l1"}[sid]
        if k_map in use_hooks:
            return use_hooks[k_map](df, psub, is_live, km, sc)
        return km, sc
    jb3._eval_leg = _20_wrap

    # 2. s12 hook (handles both s12 score/mask and s12_ff_old_col properly even when mflags=set())
    ff_col = use_hooks.get("s12_ff_old_col")
    if ("s12" in use_hooks) or (ff_col is not None):
        b_pk0, b_ut0 = orig_s12_raw(base["d12"])
        h12 = use_hooks["s12"](base["d12"]["df_h"], pit["12h"], base["d12"]["df_tf"], pit["12t"]) if "s12" in use_hooks else {}
        old_keys = build_old_key_set(ctx, ff_col) if ff_col is not None else None

        def _s12_var_eval(d12_in, **kw):
            kw2 = dict(kw)
            for dk in ("sc_h_delta", "sc_t_delta"):
                if dk in h12:
                    kw2[dk] = h12[dk] if dk not in kw2 else (kw2[dk] + h12[dk])
            for mk in ("extra_h", "extra_t"):
                if mk in h12:
                    kw2[mk] = h12[mk] if mk not in kw2 else (kw2[mk] & h12[mk])
            return eval_1to2_raw_t4(d12_in, fresh_first_old_keys=old_keys, **kw2)

        def _b12_wrap(b_in, mf=None, wf=None, a3=0.0, a4=15.0):
            mflags, wflags = set(mf or ()), set(wf or ())
            m_pk, m_ut = _s12_var_eval(b_in["d12"], **jb1._s12_kwargs(b_in["d12"], mflags))
            nar = jb2.apply_custom_a34(jb1._s12_diff_patch(b_in, b_pk0, b_ut0, m_pk, m_ut), a3, a4)
            nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
            if not wflags:
                return nar
            uflags = mflags | wflags
            u_pk, u_ut = _s12_var_eval(b_in["d12"], **jb1._s12_kwargs(b_in["d12"], uflags))
            nar_keys = set(zip(nar["buy_date"].astype(str).str[:10], nar["code6"].astype(str).str.zfill(6))) if not nar.empty else set()
            nar_dts = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
            changed_u = {k for k in (set(m_pk) & set(u_pk)) if abs(u_pk[k]["net_ret_080"] - m_pk[k]["net_ret_080"]) > 1e-8 or u_pk[k]["buy_hhmm"] != m_pk[k]["buy_hhmm"]}
            w_pk = {k: v for k, v in u_pk.items() if ((k not in m_pk) or (k in changed_u)) and k not in nar_keys and k[0] not in nar_dts}
            w_ut = {k: v for k, v in u_ut.items() if k not in m_ut and k not in nar_keys and k[0] not in nar_dts}
            w_df = jb2.apply_custom_a34(jb1._s12_pk_to_df80(b_in, w_pk, w_ut), a3, a4)
            if w_df.empty:
                return nar
            loo = {w: _s12_var_eval(b_in["d12"], **jb1._s12_kwargs(b_in["d12"], uflags - {w})) for w in sorted(wflags)}
            tags, kh, kn = [], [], []
            for rec in w_df.itertuples(index=False):
                k = (str(rec.buy_date)[:10], str(rec.code6).zfill(6))
                is_ut = bool(rec.is_untrig)
                necs = [w for w in sorted(wflags) if (k not in loo[w][1] if is_ut else k not in loo[w][0])]
                zhits = [w for w in sorted(wflags) if jb1._s12_flag_hit(b_in["d12"], k[0], k[1], w)]
                hits = sorted(set(necs) | set(zhits)) or sorted(wflags)
                tags.append("|".join(hits)); kh.append(len(hits)); kn.append(max(1, len(necs)))
            w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, kh, kn, tags
            return pd.concat([nar, w_df], ignore_index=True)

        jb1.build_1to2_joint = _b12_wrap

    # 3. s23 hook (properly diff-patches against unmodified b23_pk0 even when mflags=set())
    if "s23" in use_hooks:
        sh23, st23, eh23, et23 = use_hooks["s23"](base["p23"]["df_h"], pit["23h"], base["p23"]["df_tf"], pit["23t"])
        dh23 = sh23 - base["p23"]["df_h"]["base_sc"].to_numpy(float)
        dt23 = st23 - base["p23"]["df_tf"]["base_sc"].to_numpy(float)
        b23_pk0 = jb1._s23_eval(base, set())

        def _p23(p23, s_h, s_t, op_lo, op_hi, psz, sv, thr, sv_all, ex_h, ex_t):
            nh = s_h + dh23
            nt = s_t + dt23
            eh = eh23 if ex_h is None else (ex_h & eh23 if eh23 is not None else ex_h)
            et = et23 if ex_t is None else (ex_t & et23 if et23 is not None else ex_t)
            return orig_s23_pk(p23, nh, nt, op_lo, op_hi, psz, sv, thr, sv_all, eh, et)

        def _b23_wrap(b_in, mf=None, wf=None, a3=0.0, a4=15.0):
            mflags, wflags = set(mf or ()), set(wf or ())
            pat._pick_2to3_table = _p23
            try:
                m_pk = jb1._s23_eval(b_in, mflags)
                nar = jb2.apply_custom_a34(jb1._s23_diff_patch(b_in, b23_pk0, m_pk), a3, a4)
                nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
                if not wflags:
                    return nar
                uflags = mflags | wflags
                u_pk = jb1._s23_eval(b_in, uflags)
                nar_dts = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
                w_pk = {dt: vr for dt, vr in u_pk.items() if (dt not in m_pk or str(vr["c6"]).zfill(6) != str(m_pk[dt]["c6"]).zfill(6)) and dt not in nar_dts}
                w_df = jb2.apply_custom_a34(jb1._s23_diff_patch(b_in, b23_pk0, w_pk), a3, a4)
                if w_df.empty:
                    return nar
                loo = {w: jb1._s23_eval(b_in, uflags - {w}) for w in sorted(wflags)}
                tags, kh, kn = [], [], []
                for rec in w_df.itertuples(index=False):
                    dt = str(rec.buy_date)[:10]
                    necs = [w for w in sorted(wflags) if dt not in loo[w]]
                    hits = necs if necs else sorted(wflags)
                    tags.append("|".join(hits)); kh.append(len(hits)); kn.append(max(1, len(necs)))
                w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, kh, kn, tags
                return pd.concat([nar, w_df], ignore_index=True)
            finally:
                pat._pick_2to3_table = orig_s23_pk

        jb1.build_2to3_joint = _b23_wrap

    # 4. s34 hook
    if "s34" in use_hooks:
        sc34_hook, em34_hook = use_hooks["s34"](base["p34"]["trig_cache"][0.065], pit["34"])
        d34_delta = sc34_hook - (base["p34"]["trig_cache"][0.065]["base_sc"] - base["p34"]["trig_cache"][0.065]["f_T17_to_out"] - base["p34"]["trig_cache"][0.065]["f_U01_pos20"] + np.where(base["p34"]["trig_cache"][0.065]["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        jb1._s34_scores = lambda df34, fl: orig_s34_sc(df34, fl) + d34_delta + (0.0 if em34_hook is None else np.where(em34_hook, 0.0, -9999.0))

    # 5. s45 hook (must force override even when mflags=set()!)
    if "s45" in use_hooks:
        sc45_h, em45_h = use_hooks["s45"](base["p45"], pit["45"])
        d45_delta = sc45_h - (base["p45"]["base_sc"] - (base["p45"]["f45_lhb_lh3"] + base["p45"]["f45_left_obc_turn"] + 0.5 * base["p45"]["f45_lhb_quant_sell"])).to_numpy(float)

        def _b45_wrap(b_in, mf=None, wf=None, a3=0.0, a4=15.0):
            mflags, wflags = set(mf or ()), set(wf or ())
            df45 = b_in["p45"]
            sc0 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float) + d45_delta
            em_use = df45["in_base_pool"].to_numpy(bool) if em45_h is None else (df45["in_base_pool"].to_numpy(bool) & em45_h)
            def _sc(fl):
                if "S45_px_d4_25" in fl:
                    return sc0 - df45["f45_env_px_gt20"].to_numpy(float) + np.where(df45["px_d4"].fillna(15.0).to_numpy(float) > 25.0, -6.0, 0.0)
                return sc0
            ctx_lite = type("CtxLite", (), {"ref30": b_in["ref30"], "ref80": b_in["ref80"], "assets": b_in["assets"], "prev_all": b_in["prev_all"], "comp": {"dm": b_in["dm"]}, "abn_cache": b_in["abn_cache"]})()
            _, o80 = pat.build_4to5_override(ctx_lite, df45, sc_vec=_sc(mflags), thr=114.0, extra_mask=em_use)
            nar = jb2.apply_custom_a34(o80, a3, a4)
            nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
            if not wflags:
                return nar
            uflags = mflags | wflags
            _, u80 = pat.build_4to5_override(ctx_lite, df45, sc_vec=_sc(uflags), thr=114.0, extra_mask=em_use)
            u80 = jb2.apply_custom_a34(u80, a3, a4)
            nar_keys = set(zip(nar["buy_date"].astype(str).str[:10], nar["code6"].astype(str).str.zfill(6))) if not nar.empty else set()
            w_df = u80[[((str(r.buy_date)[:10], str(r.code6).zfill(6)) not in nar_keys) for r in u80.itertuples(index=False)]].copy()
            if w_df.empty:
                return nar
            w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, 1, 1, "|".join(sorted(wflags))
            return pd.concat([nar, w_df], ignore_index=True)

        jb1.build_4to5_joint = _b45_wrap

    # 6. shigh hook
    if "shigh_pre" in use_hooks:
        sd_fn, mk_fn = use_hooks["shigh_pre"]
        jb2.eval_shigh_mask_and_score = lambda hv, fl: _shigh_hook_pre_sweet(
            hv, fl, sd_fn(hv, pit["sh"]) if sd_fn else None, mk_fn(hv, pit["sh"]) if mk_fn else None, orig_sh
        )
    elif "shigh" in use_hooks:
        def _sh_w(hv, fl):
            km, sc = orig_sh(hv, fl)
            sd, em = use_hooks["shigh"](hv, pit["sh"])
            sc2 = sc + (0.0 if sd is None else sd)
            thr = 86.0 if "SH_thr86" in fl else 88.0
            non_sc = hv["sim_ok"].fillna(False).to_numpy(bool)
            if em is not None:
                non_sc &= em
            km2 = (km | (sd is not None)) & non_sc & (sc2 >= thr) if sd is not None else (km & non_sc)
            return km2, sc2
        jb2.eval_shigh_mask_and_score = _sh_w

    try:
        v2, v3 = jwa.assemble_joint_dfs(base, l1, l2, sh_cb_mode="CB_thresh5_preW1", k_cap=1)
    finally:
        jb3._eval_leg = orig_20
        jb1.build_1to2_joint, jb1.build_2to3_joint, jb1.build_4to5_joint = orig_b12, orig_b23, orig_b45
        pat12._eval_1to2_raw, pat._pick_2to3_table, jb1._s34_scores, jb2.eval_shigh_mask_and_score = orig_s12_raw, orig_s23_pk, orig_s34_sc, orig_sh
        base.pop("_s12_eval_cache", None)
        if orig_s12_cache is not None:
            base["_s12_eval_cache"] = orig_s12_cache

    rp = base["raw_pit"]
    rk2, rk3 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a"), jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    m2_120, _ = calc_120bps_daily_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2026-12-03")
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", "2026-12-03")
    row = {
        "arch": "ArchC_k1_F061", "tag": tag,
        "m2_n": m2["n"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_mdd%": m2["mdd%"],
        "m3_n": m3["n"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"],
        "oos26_n": m26["n"], "oos26_80x": m26["nav_80x"], "oos26_120x": oos26_120,
    }
    if b2_k1 is not None and rb2_k1 is not None:
        lk2 = jwe._strip_luck_joint(base["assets"], b2_k1, rb2_k1["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
        lk3 = jwe._strip_luck_joint(base["assets"], b3_k1, rb3_k1["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
        sc = _strict_code_luck(ctx, v2, v3, {"lk2": lk2, "lk3": lk3, "r2_80x": m2["nav_80x"], "r3_80x": m3["nav_80x"], "oos26_80x": m26["nav_80x"]})
        row.update({
            "m2_stCasc_code": sc["m2_stCasc_code"], "m2_stTop1_code": sc["m2_stTop1_code"],
            "m3_stCasc_code": sc["m3_stCasc_code"], "m3_stTop1_code": sc["m3_stTop1_code"],
            "oos26_stCasc_code": sc["oos26_stCasc_code"], "oos26_stTop1_code": sc["oos26_stTop1_code"],
            "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"],
        })
    return row, v2, r2, v3, r3


def eval_1to2_standalone_t4(
    ctx: dict[str, Any], s42: dict[str, Any], tag: str,
    delta_fn: Any = None, mask_fn: Any = None, fresh_first_col: str | None = None,
) -> dict[str, Any]:
    """Evaluate standalone 1to2 (21-24, 25, 26OOS, 5Y, 120bps, MDD, ex300) using exact S4.5 1to2 engine."""
    base, pit = ctx["base"], ctx["pit"]
    kw: dict[str, Any] = {}
    if delta_fn is not None:
        kw["sc_h_delta"] = delta_fn(pit["12h"])
        kw["sc_t_delta"] = delta_fn(pit["12t"])
    if mask_fn is not None:
        kw["extra_h"] = mask_fn(pit["12h"])
        kw["extra_t"] = mask_fn(pit["12t"])
    old_keys = build_old_key_set(ctx, fresh_first_col) if fresh_first_col else None
    pk_map, _ = eval_1to2_raw_t4(base["d12"], fresh_first_old_keys=old_keys, **kw)
    rows = []
    for (bd, c6), r in sorted(pk_map.items()):
        rows.append({
            "dt": bd, "c6": c6, "name": r["name"], "exit_dt": str(r["exit_dt"])[:10],
            "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
            "net_ret_030": float(r["net_ret_030"]), "net_ret_080": float(r["net_ret_080"]),
            "mtm_pairs_030": r["mtm_pairs_030"], "exit_at_open": bool(r.get("exit_at_open", False)),
            "_sc_use": float(r["_sc"]), "sort_key_extra": (0.0, 0.0),
        })
    sub = pd.DataFrame(rows)
    ev = wc.eval_single_slot_d15(sub, "1to2", s42["cal"], s42["c300"])
    row: dict[str, Any] = {"tag": tag}
    for ep, _, _ in wc.EPOCHS:
        short = {"P1_21_24": "21_24", "P2_2025": "25", "P3_26_01_09": "26a", "P4_26_1015": "26b", "P5_26_ALL": "26", "P6_5Y": "5Y"}[ep]
        for k in ("n", "wr80", "avg80", "nav80", "nav30", "ex300_80", "ex300_pp", "mdd80", "cal80", "plr80", "top1_x80"):
            if short in ("26a", "26b") and k not in ("n", "wr80", "avg80", "nav80"):
                continue
            row[f"{short}_{k}"] = ev[ep][k]
    # Also compute exact 5Y 120bps nav
    pk_df = ev["_picked"]
    r80_p = pk_df["net_ret_080"].to_numpy(float) if not pk_df.empty else np.array([])
    r120_p = (1.0 + r80_p) / 0.992 * 0.988 - 1.0
    row["5Y_nav120"] = round(float(np.prod(1.0 + r120_p)), 2) if len(r120_p) else 1.0
    if len(r80_p) and (r80_p > 0).any():
        imax = int(np.argmax(r80_p))
        sub_st1 = sub[~((sub["dt"] == pk_df.iloc[imax]["dt"]) & (sub["c6"] == pk_df.iloc[imax]["c6"]))]
        row["5Y_stTop1"] = round(wc.eval_single_slot_d15(sub_st1, "1to2", s42["cal"], s42["c300"])["P6_5Y"]["nav80"], 2)
    else:
        row["5Y_stTop1"] = row["5Y_nav80"]
    return row
