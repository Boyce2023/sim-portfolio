#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_jw_builders_t2.py — Parameterized s_high, s_fangong & global A3/A4 builders with k_wide tracking."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _jw_common as jwc  # noqa: E402
import part1_shigh_boundary_slope as p1s  # noqa: E402
import part2_fangong_boundary_slope as p2f  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_shigh_ablation as s1  # noqa: E402

SH_FLAGS_ALL = (
    "SH_thr86", "SH_op2_green75", "SH_op2_red_slope", "SH_lock_slope",
    "SH_pion25", "SH_csi5_m35", "SH_brk18", "SH_px_hi40", "SH_nzt_hi100",
)


def eval_shigh_mask_and_score(hv: pd.DataFrame, flags: set[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (pass_mask, score) on hv for any subset of s_high boundary/slope flags."""
    d = hv
    sim_ok = d["sim_ok"].fillna(False).to_numpy(bool)
    brk = d["brk_r10"].to_numpy(float)
    nzt = d["n_zt"].to_numpy(float)
    csi = d["csi5"].to_numpy(float)
    op2 = d["op2"].to_numpy(float)
    px = d["close_d1"].to_numpy(float)
    tb = d["turn_boards_cnt"].to_numpy(float)
    lk, fm = d["lock"].to_numpy(float), d["fmcap"].to_numpy(float)
    pion = d["m1_pion_sh_3d"].fillna(-1.0).to_numpy(float)

    f_brk = np.where(brk >= (0.18 if "SH_brk18" in flags else 0.20), 12.0, -8.0)
    nz_hi = 100.0 if "SH_nzt_hi100" in flags else 95.0
    f_nzt = np.where(nzt < 70.0, 10.0, np.where(nzt >= nz_hi, -10.0, 0.0))
    c_lo = -0.035 if "SH_csi5_m35" in flags else -0.025
    f_csi = np.where(csi >= -0.005, 8.0, np.where(csi < c_lo, -10.0, 0.0))
    if "SH_op2_red_slope" in flags:
        f_op2_pos = np.where(op2 <= 0.025, 6.0, np.interp(op2, [0.025, 0.045], [6.0, 0.0]))
    else:
        f_op2_pos = np.where(op2 <= 0.025, 6.0, 0.0)
    f_op2 = np.where(op2 < 0.0, 8.0, f_op2_pos)
    px_hi = 40.0 if "SH_px_hi40" in flags else 35.0
    f_px = np.where(px <= 20.0, 5.0, np.where(px > px_hi, -10.0, 0.0))
    f_tb = np.where(tb >= 4.0, 5.0, np.where(tb <= 2.0, -5.0, 0.0))
    if "SH_lock_slope" in flags:
        f_lf = np.interp(np.maximum(lk, fm) / 45.0, [0.70, 1.00], [-6.0, 6.0])
    else:
        f_lf = np.where((lk >= 45.0) | (fm >= 45.0), 6.0, -6.0)

    sc_pre = d["base_minus_core"].to_numpy(float) + f_brk + f_nzt + f_csi + f_op2 + f_px + f_tb + f_lf
    p_hi = 0.25 if "SH_pion25" in flags else 0.22
    in_sw = (pion > 0.04) & (pion <= p_hi)
    # Sweet bonus always requires pre-sweet score >= 88.0 (verified red cliff in Track 2)
    sc = np.where((sc_pre >= 88.0) & in_sw, sc_pre + 6.0, sc_pre)

    thr = 86.0 if "SH_thr86" in flags else 88.0
    op_min = -0.075 if "SH_op2_green75" in flags else -0.065
    veto = (
        (op2 > 0.045) | (op2 < op_min)
        | d["s_reg"].fillna(False).to_numpy(bool) | d["tox"].fillna(False).to_numpy(bool)
        | (d["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (d["lh1"].fillna(0).to_numpy(float) >= 3)
        | d["us_drop_veto"].fillna(False).to_numpy(bool) | d["early_launch_veto"].fillna(False).to_numpy(bool)
        | (d["d1_to"].to_numpy(float) > 35.0)
        | d["zdjk_active"].fillna(False).to_numpy(bool) | (d["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
    )
    return sim_ok & (~veto) & (sc >= thr), sc


def _apply_cb_seq(df_in: pd.DataFrame, loss_thr: float = -0.02) -> pd.DataFrame:
    if df_in.empty:
        return df_in
    d = df_in.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    kept, cur_ed, cur_eh, cl, sk = [], "", 0, 0, False
    for idx, r in d.iterrows():
        bd, bh = str(r["buy_date"])[:10], int(r["buy_hhmm"])
        if cur_ed and ((bd < cur_ed) or (bd == cur_ed and bh <= cur_eh)):
            continue
        if bool(r.get("is_untrig", False)):
            kept.append(idx)
            cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
            continue
        nr = float(r["net_ret"])
        if sk:
            cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
            if nr > 0.0:
                sk, cl = False, 0
            continue
        kept.append(idx)
        cur_ed, cur_eh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
        if nr < loss_thr:
            cl += 1
            if cl >= 2:
                sk = True
        elif nr > 0.0:
            cl = 0
    return d.loc[kept].copy().reset_index(drop=True)


def build_shigh_joint(
    base: dict[str, Any],
    main_flags: set[str] | None = None,
    wide_flags: set[str] | None = None,
    cb_mode: str = "pack_BASE",  # pack_BASE | NoCB | CB_preW1 | CB_postW1 | CB_thresh5_preW1
    a3_thr: float = 0.0,
    a4_thr: float = 15.0,
) -> pd.DataFrame:
    """Build s_high 80bps DataFrame for joint pool with exact is_wide / k_wide / wide_tags & CB mode."""
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    if cb_mode == "pack_BASE":
        hv = base["sh_hv"]
        nar = apply_custom_a34(base["pack_sh80"].copy(), a3_thr, a4_thr)
        nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
        if not (mflags or wflags):
            return nar
        p0, _ = eval_shigh_mask_and_score(hv, set())
        pm, scm = eval_shigh_mask_and_score(hv, mflags) if mflags else (p0, None)
        uflags = mflags | wflags
        pu, scu = eval_shigh_mask_and_score(hv, uflags)
        p_keys = set(zip(base["pack_sh80"]["buy_date"].astype(str).str[:10], base["pack_sh80"]["code6"].astype(str).str.zfill(6)))
        parts = [nar]
        for is_w_blk, mask_blk, sc_blk in [
            (False, pm & (~p0), scm),
            (True, pu & (~pm), scu),
        ]:
            if not mask_blk.any():
                continue
            sub_b = hv.loc[mask_blk].copy()
            sub_b = sub_b[~pd.Series(list(zip(sub_b["buy_date"].astype(str).str[:10], sub_b["code6"].astype(str).str.zfill(6))), index=sub_b.index).isin(p_keys)].copy()
            if sub_b.empty:
                continue
            sub_b["score"] = pd.Series(sc_blk, index=hv.index).loc[sub_b.index].to_numpy(float)
            sub_b["sid"], sub_b["strategy"] = "s_high", "high"
            sub_b["tier"] = np.where(sub_b["score"] >= 96.0, "high_S(>=96)", "high_A(88-95)")
            b_rec = pa.enrich_missing_pit_features([s1.to_s43_records(sub_b, "080")], base["prev_all"], base["raw_pit"]["ice_3d_max"])[0]
            b_rec = apply_custom_a34(b_rec, a3_thr, a4_thr)
            if b_rec.empty:
                continue
            if is_w_blk:
                tags_map, kh_map, kn_map = _shigh_k_maps(hv, b_rec, mflags, wflags)
                keys = list(zip(b_rec["buy_date"].astype(str).str[:10], b_rec["code6"].astype(str).str.zfill(6)))
                b_rec["is_wide"] = True
                b_rec["k_wide"] = [kh_map[k] for k in keys]
                b_rec["k_nec"] = [kn_map[k] for k in keys]
                b_rec["wide_tags"] = [tags_map[k] for k in keys]
            else:
                b_rec["is_wide"], b_rec["k_wide"], b_rec["k_nec"], b_rec["wide_tags"] = False, 0, 0, ""
            parts.append(b_rec)
        return pd.concat(parts, ignore_index=True)

    hv = base["sh_hv"]
    uflags = mflags | wflags
    pm, scm = eval_shigh_mask_and_score(hv, mflags)
    pu, scu = eval_shigh_mask_and_score(hv, uflags)
    sel_m = hv.loc[pm].copy()
    sel_m["score"] = scm[pm]
    sel_m["sid"], sel_m["strategy"] = "s_high", "high"
    sel_m["tier"] = np.where(sel_m["score"] >= 96.0, "high_S(>=96)", "high_A(88-95)")
    m_rec = pa.enrich_missing_pit_features([s1.to_s43_records(sel_m, "080")], base["prev_all"], base["raw_pit"]["ice_3d_max"])[0]
    m_rec["is_wide"], m_rec["k_wide"], m_rec["k_nec"], m_rec["wide_tags"] = False, 0, 0, ""
    if cb_mode == "CB_preW1":
        m_rec = _apply_cb_seq(m_rec, -0.02)
        m_rec = apply_custom_a34(m_rec, a3_thr, a4_thr)
    elif cb_mode == "CB_thresh5_preW1":
        m_rec = _apply_cb_seq(m_rec, -0.05)
        m_rec = apply_custom_a34(m_rec, a3_thr, a4_thr)
    elif cb_mode == "CB_postW1":
        m_rec = apply_custom_a34(m_rec, a3_thr, a4_thr)
        m_rec = _apply_cb_seq(m_rec, -0.02)
    else:
        m_rec = apply_custom_a34(m_rec, a3_thr, a4_thr)
    mw = pu & (~pm)
    if not mw.any() or not wflags:
        return m_rec
    sel_w = hv.loc[mw].copy()
    sel_w["score"] = scu[mw]
    sel_w["sid"], sel_w["strategy"] = "s_high", "high"
    sel_w["tier"] = np.where(sel_w["score"] >= 96.0, "high_S(>=96)", "high_A(88-95)")
    w_rec = pa.enrich_missing_pit_features([s1.to_s43_records(sel_w, "080")], base["prev_all"], base["raw_pit"]["ice_3d_max"])[0]
    w_rec = apply_custom_a34(w_rec, a3_thr, a4_thr)
    if w_rec.empty:
        return m_rec
    tags_map, kh_map, kn_map = _shigh_k_maps(hv, w_rec, mflags, wflags)
    keys = list(zip(w_rec["buy_date"].astype(str).str[:10], w_rec["code6"].astype(str).str.zfill(6)))
    w_rec["is_wide"] = True
    w_rec["k_wide"] = [kh_map[k] for k in keys]
    w_rec["k_nec"] = [kn_map[k] for k in keys]
    w_rec["wide_tags"] = [tags_map[k] for k in keys]
    return pd.concat([m_rec, w_rec], ignore_index=True)


def _shigh_k_maps(
    hv: pd.DataFrame, w_rec: pd.DataFrame, mflags: set[str], wflags: set[str],
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    uflags = mflags | wflags
    _, scu = eval_shigh_mask_and_score(hv, uflags)
    loo_pass: dict[str, np.ndarray] = {w: eval_shigh_mask_and_score(hv, uflags - {w})[0] for w in sorted(wflags)}
    idx_map = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): i for i, r in enumerate(hv.itertuples(index=False))}
    sc_s = scu
    tags_map, kh_map, kn_map = {}, {}, {}
    for rec in w_rec.itertuples(index=False):
        k = (str(rec.buy_date)[:10], str(rec.code6).zfill(6))
        pos = idx_map[k]
        hr = hv.iloc[pos]
        op2 = float(hr["op2"])
        lk_fm = max(float(hr["lock"]), float(hr["fmcap"]))
        csi = float(hr["csi5"])
        brk = float(hr["brk_r10"])
        px = float(hr["close_d1"])
        nzt = float(hr["n_zt"])
        pion = float(hr["m1_pion_sh_3d"]) if pd.notna(hr["m1_pion_sh_3d"]) else -1.0

        hits = []
        for w in sorted(wflags):
            nec = not bool(loo_pass[w][pos])
            zone_hit = (
                (w == "SH_thr86" and float(sc_s[pos]) < 88.0)
                or (w == "SH_op2_green75" and op2 < -0.065)
                or (w == "SH_op2_red_slope" and 0.025 < op2 <= 0.045)
                or (w == "SH_lock_slope" and lk_fm < 45.0)
                or (w == "SH_pion25" and 0.22 < pion <= 0.25)
                or (w == "SH_csi5_m35" and -0.035 <= csi < -0.025)
                or (w == "SH_brk18" and 0.18 <= brk < 0.20)
                or (w == "SH_px_hi40" and 35.0 < px <= 40.0)
                or (w == "SH_nzt_hi100" and 95.0 <= nzt < 100.0)
            )
            if nec or zone_hit:
                hits.append(w)
        kn = sum(1 for w in sorted(wflags) if not bool(loo_pass[w][pos]))
        tags_map[k] = "|".join(hits) if hits else "SH_other"
        kh_map[k] = max(1, len(hits))
        kn_map[k] = max(1, kn)
    return tags_map, kh_map, kn_map


def apply_custom_a34(df: pd.DataFrame, a3_thr: float = 0.0, a4_thr: float = 15.0) -> pd.DataFrame:
    """Apply A1/A2 + parametric A3/A4 gates on any dataframe cleanly."""
    if df.empty:
        return df.copy()
    d = df[~h7.build_filter_mask(df, ["A1_zdjk", "A2_letter_all"], True)].copy()
    if d.empty:
        return d
    off = d["sid"].isin(jwc.OFFENSIVE_10)
    sp10 = d["space_10d100_t1"].fillna(100.0)
    sp30 = d["space_30d200_t1"].fillna(200.0)
    drop = off & ((sp10 <= a3_thr) | (sp30 <= a4_thr))
    return d[~drop].copy()


def build_fangong_joint(
    base: dict[str, Any],
    main_flags: set[str] | None = None,
    wide_flags: set[str] | None = None,
    use_pack_narrow: bool = True,
) -> pd.DataFrame:
    """Build s_fangong 80bps pool with pack baseline parity + wide wave fallback & k_wide."""
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    fg_cache = base["fg_variants"]

    def _get_var(fl: set[str]) -> pd.DataFrame:
        key = (
            "FG_dd60_m5" in fl,
            "FG_cy325" in fl,
            "FG_cool7" in fl,
        )
        return fg_cache[key].copy()

    if use_pack_narrow and not mflags:
        nar = base["pack_fg80"].copy()
    else:
        nar = _get_var(mflags)
    w1_rules = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"]
    nar = nar[~h7.build_filter_mask(nar, w1_rules, True)].copy() if not nar.empty else nar
    nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
    if not wflags:
        return nar

    uflags = mflags | wflags
    uf = _get_var(uflags)
    if uf.empty:
        return nar
    uf = uf[~h7.build_filter_mask(uf, w1_rules, True)].copy()
    nar_dts = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
    w_rows = uf[~uf["buy_date"].astype(str).str[:10].isin(nar_dts)].copy()
    if w_rows.empty:
        return nar

    loo_dts = {w: (set(_get_var(uflags - {w})["buy_date"].astype(str).str[:10]) if not _get_var(uflags - {w}).empty else set())
               for w in sorted(wflags)}
    tags, kh, kn = [], [], []
    for rec in w_rows.itertuples(index=False):
        bd = str(rec.buy_date)[:10]
        hits = [w for w in sorted(wflags) if bd not in loo_dts[w]]
        if not hits:
            hits = sorted(wflags)
        tags.append("|".join(hits))
        kh.append(len(hits))
        kn.append(len(hits))
    w_rows["is_wide"] = True
    w_rows["k_wide"] = kh
    w_rows["k_nec"] = kn
    w_rows["wide_tags"] = tags
    return pd.concat([nar, w_rows], ignore_index=True)


def install_safe_jiushi_hook(px20: dict[str, dict[str, tuple[float, float, bool]]]) -> Any:
    """Monkey-patch _recompute_jiushi_preempt with sfc fallback matching Track 2 part2."""
    orig = fe.yse.sim._recompute_jiushi_preempt

    def _safe(px, rec, preempt_dt, preempt_hhmm, fee_rt, preempt_extra_bps, cal_target, require_open_sellable=True):
        legs = json.loads(rec["legs_json"])
        if all(lg["code6"] in px["c2j"] for lg in legs):
            return orig(px, rec, preempt_dt, preempt_hhmm, fee_rt, preempt_extra_bps, cal_target, require_open_sellable)
        bd_r = str(rec["buy_date"])[:10]
        if preempt_dt not in px["d2i"] or bd_r not in px["d2i"]:
            return False, 0.0, []
        d2i_cal = {d: i for i, d in enumerate(cal_target)}
        cal_sub = [d for d in px["cal"] if bd_r <= d <= max(preempt_dt, max(lg["exit_date"] for lg in legs))]
        if preempt_dt not in cal_sub or bd_r not in cal_sub:
            return False, 0.0, []
        is_0925 = preempt_hhmm <= 925
        open_legs = [lg for lg in legs if (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)]
        if require_open_sellable:
            for lg in open_legs:
                c6_l = lg["code6"]
                if c6_l in px["c2j"]:
                    if not bool(px["sell_open"][px["d2i"][preempt_dt], px["c2j"][c6_l]]):
                        return False, 0.0, []
                else:
                    bar = px20.get(c6_l, {}).get(preempt_dt)
                    if (bar is None) or (not bar[2]):
                        return False, 0.0, []
        fr_m = 1.0 - preempt_extra_bps / 10000.0
        k_n, leg_curves, max_ed_s = len(legs), [], preempt_dt
        for lg in legs:
            c6_l = lg["code6"]
            is_open_leg = (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
            ex_d_l = preempt_dt if is_open_leg else lg["exit_date"]
            max_ed_s = max(max_ed_s, ex_d_l)
            def _bar(dt_s: str, _c: str = c6_l) -> tuple[float, float]:
                if _c in px["c2j"]:
                    t_i, j_i = px["d2i"][dt_s], px["c2j"][_c]
                    return float(px["ao"][t_i, j_i]), float(px["ac_ff"][t_i, j_i])
                bar = px20.get(_c, {}).get(dt_s)
                return (bar[0], bar[1]) if bar is not None else (np.nan, np.nan)
            b_px, _ = _bar(bd_r)
            v_cur, prev_p, curve = 1.0 / k_n, b_px, {}
            for dt_s in cal_sub:
                if dt_s > ex_d_l:
                    break
                ao_t, ac_t = _bar(dt_s)
                if dt_s < ex_d_l:
                    c_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else prev_p
                    v_cur *= (c_p / prev_p)
                    prev_p = c_p
                else:
                    cl_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else ao_t
                    e_p = ((ao_t if is_0925 else min(ao_t, cl_p)) * fr_m) if is_open_leg else ac_t
                    v_cur *= (e_p / prev_p) * (1.0 - fee_rt)
                curve[dt_s] = v_cur
            leg_curves.append((ex_d_l, curve, v_cur))
        p_prev, segs = 1.0, []
        for dt_s in cal_sub:
            if dt_s > max_ed_s:
                break
            p_cur = sum((cv[dt_s] if dt_s <= ex_d_l else v_end) for ex_d_l, cv, v_end in leg_curves)
            if dt_s in d2i_cal:
                segs.append((d2i_cal[dt_s], float(p_cur / p_prev)))
            p_prev = p_cur
        return True, float(p_prev - 1.0), segs

    fe.yse.sim._recompute_jiushi_preempt = _safe
    return orig
