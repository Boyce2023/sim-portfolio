#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_jw_builders_t1.py — Joint narrow/wide builders & k_wide trackers for 10cm strategies (1to2/2to3/3to4/4to5)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import _jw_builders_t2 as jb2  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402


def _s12_kwargs(d12: dict[str, Any], flags: set[str]) -> dict[str, Any]:
    hf, tf = d12["df_h"], d12["df_tf"]
    sh_d = np.zeros(len(hf), dtype=float)
    st_d = np.zeros(len(tf), dtype=float)
    kw: dict[str, Any] = {"recompute_tbrk": False}

    if "S12_open_hi85" in flags:
        kw["open_hi"] = 0.085
        sh_d += np.where((hf["gap_days"].to_numpy() < 3) & (hf["d2_o_pct"].to_numpy(float) > 0.078), -6.0, 0.0)
        st_d += np.where((~tf["is_monday"].to_numpy()) & (tf["open_pct"].to_numpy(float) > 0.078), -6.0, 0.0)
    if "S12_sp40" in flags:
        kw["sp_norm"] = 40.0
    if "S12_mon_lead15" in flags:
        kw["mon_dir_lead"] = 0.015
    if "S12_tight36" in flags:
        kw["tight_thr"] = 36.0
    if "S12_to_hi20" in flags:
        th = hf["to"].fillna(8.0).to_numpy(float)
        tt = tf["to"].fillna(8.0).to_numpy(float)
        sh_d += np.where(th <= 9.0, 15.0, np.where(th <= 15.0, 8.0, np.where(th > 20.0, -25.0, 0.0))) - hf["f_sq_to"].to_numpy(float)
        st_d += np.where(tt <= 9.0, 15.0, np.where(tt <= 15.0, 8.0, np.where(tt > 20.0, -25.0, 0.0))) - tf["f_sq_to"].to_numpy(float)
    if "S12_dd20_pen40" in flags:
        sh_d += np.where((hf["clean_brk60"].to_numpy() == 0) & hf["f_dd20_d0"].between(0.92, 0.95, inclusive="right").to_numpy(), -40.0, 0.0)
        st_d += np.where((~tf["clean_brk60"].to_numpy()) & tf["dd20_d0"].between(0.92, 0.95, inclusive="right").to_numpy(), -40.0, 0.0)
    if "S12_amt_15_20" in flags:
        ah = hf["t1_amt_yi"].fillna(2.0).to_numpy(float)
        at = tf["amount_yi"].fillna(2.0).to_numpy(float)
        sh_d += np.where((ah >= 2.2) & (ah <= 20.0), 18.0, np.where(ah < 1.5, -25.0, -10.0)) - hf["f_sq_amt"].to_numpy(float)
        st_d += np.where((at >= 2.2) & (at <= 20.0), 18.0, np.where(at < 1.5, -25.0, -10.0)) - tf["f_sq_amt"].to_numpy(float)
    if "S12_mcap_lo30_yz120" in flags:
        for df_x, d_vec in [(hf, sh_d), (tf, st_d)]:
            mc = df_x["mcap"].fillna(50.0).to_numpy(float)
            old_m = np.where((mc >= 60.0) & (mc <= 155.0), 28.0, np.where((mc >= 40.0) & (mc < 60.0), 10.0, np.where(mc < 35.0, -20.0, 0.0)))
            new_m = np.where((mc >= 60.0) & (mc <= 155.0), 28.0, np.where((mc >= 40.0) & (mc < 60.0), 10.0, np.where(mc < 30.0, -20.0, 0.0)))
            has_yz = (df_x["f_auc_plate_yz"].to_numpy(float) > 0.0)
            old_c = df_x["f_v18_cap"].to_numpy(float)
            new_c = np.where(has_yz & (mc > 120.0), -25.0, 0.0)
            d_vec += (new_m - old_m) + (new_c - old_c)
    if np.any(sh_d != 0.0) or np.any(st_d != 0.0):
        kw["sc_h_delta"], kw["sc_t_delta"] = sh_d, st_d
    return kw


def _s12_pk_to_df80(base: dict[str, Any], pk_map: dict, ut_map: dict) -> pd.DataFrame:
    ref30, ref80 = base["ref30"], base["ref80"]
    bps_lu = base["assets"]["bps_lu"]
    rows = []
    for k, r in sorted(pk_map.items()):
        sc_v = float(r["_sc"])
        rk = ("s_1to2", k[0], k[1], False)
        use_r30 = ref30 if (rk in ref80 and abs(float(r["net_ret_080"]) - float(ref80[rk]["net_ret"])) < 1e-6 and int(r["buy_hhmm"]) == int(ref80[rk]["buy_hhmm"])) else {}
        use_r80 = ref80 if use_r30 else {}
        _, r80 = pat._from_ref_or_new(use_r30, use_r80, bps_lu, "s_1to2", "1to2", k[0], k[1], r["name"], sc_v, sh2a.assign_tier("1to2", sc_v), r, False)
        rows.append(r80)
    for k, (bd, c6, nm, sc_v, op, bhh, ehh) in sorted(ut_map.items()):
        stub = type("Stub", (), {"buy_hhmm": bhh, "exit_hhmm": ehh, "open_pct": op, "sv_org_60d": 0})()
        _, r80 = pat._from_ref_or_new(ref30, ref80, bps_lu, "s_1to2", "1to2", bd, c6, nm, sc_v, sh2a.assign_tier("1to2", sc_v), stub, True)
        rows.append(r80)
    if not rows:
        return base["pack_1to2_80"].iloc[0:0].copy()
    sh2a._enrich_new_rows(rows, base["prev_all"], base["dm"], base["abn_cache"])
    return pd.DataFrame(rows)


def _eval_s12_cached(base: dict[str, Any], flags: set[str]) -> tuple[dict, dict]:
    key = tuple(sorted(flags))
    cache = base.setdefault("_s12_eval_cache", {})
    if key not in cache:
        cache[key] = pat12._eval_1to2_raw(base["d12"], **_s12_kwargs(base["d12"], flags))
    return cache[key]


def _s12_flag_hit(d12: dict[str, Any], bd: str, c6: str, w: str) -> bool:
    hf, tf = d12["df_h"], d12["df_tf"]
    if bd < "2025-01-01":
        sub = hf[(hf["d2_dt"] == bd) & (hf["c6"].astype(str).str.zfill(6) == c6)]
        if sub.empty:
            return False
        r = sub.iloc[0]
        is_mon, op, amt, sp = int(r["gap_days"]) >= 3, float(r["d2_o_pct"]), float(r["t1_amt_yi"]), float(r["sp_v"])
        lead = float(r["buy_open_lead"])
        has_yz = float(r["f_auc_plate_yz"]) > 0.0
        dd20, cl60 = float(r["f_dd20_d0"]), int(r["clean_brk60"]) == 1
    else:
        sub = tf[(tf["dt"] == bd) & (tf["c6"].astype(str).str.zfill(6) == c6)]
        if sub.empty:
            return False
        r = sub.iloc[0]
        is_mon, op, amt, sp = bool(r["is_monday"]), float(r["open_pct"]), float(r["amount_yi"]), float(r["sp_kpl"])
        lead = float(r["open_lead"])
        has_yz = float(r["f_auc_plate_yz"]) > 0.0
        dd20, cl60 = float(r["dd20_d0"]), bool(r["clean_brk60"])
    to_v, mc, tg = float(r["to"]), float(r["mcap"]), float(r.get("d1_seal_tightness", 40.0) or 40.0)
    return (
        (w == "S12_open_hi85" and (not is_mon) and 0.078 < op <= 0.085)
        or (w == "S12_to_hi20" and 18.0 < to_v <= 20.0)
        or (w == "S12_sp40" and 40.0 <= sp < 45.0)
        or (w == "S12_mon_lead15" and is_mon and 0.015 <= lead < 0.025)
        or (w == "S12_amt_15_20" and (1.5 <= amt < 1.8 or 15.0 < amt <= 20.0))
        or (w == "S12_mcap_lo30_yz120" and (30.0 <= mc < 35.0 or (has_yz and 90.0 < mc <= 120.0)))
        or (w == "S12_tight36" and 36.0 <= tg < 37.0)
        or (w == "S12_dd20_pen40" and (not cl60) and 0.92 < dd20 <= 0.95)
    )


def _s12_diff_patch(base: dict[str, Any], b_pk: dict, b_ut: dict, v_pk: dict, v_ut: dict) -> pd.DataFrame:
    changed_pk = {
        k for k in (set(b_pk) & set(v_pk))
        if abs(v_pk[k]["net_ret_080"] - b_pk[k]["net_ret_080"]) > 1e-8 or v_pk[k]["buy_hhmm"] != b_pk[k]["buy_hhmm"]
    }
    pk_drops = (set(b_pk) - set(v_pk)) | changed_pk
    pk_adds = {k: v_pk[k] for k in ((set(v_pk) - set(b_pk)) | changed_pk)}
    ut_drops = set(b_ut) - set(v_ut)
    ut_adds = {k: v_ut[k] for k in (set(v_ut) - set(b_ut))}
    kept, kept_pk_keys = [], set()
    for rec in base["pack_1to2_80"].to_dict("records"):
        k = (str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6))
        is_ut = bool(rec.get("is_untrig", False))
        if (not is_ut and k in pk_drops) or (is_ut and k in ut_drops):
            continue
        if not is_ut:
            kept_pk_keys.add(k)
            if k in v_pk:
                sc_v = float(v_pk[k]["_sc"])
                rec = {**rec, "score": sc_v, "tier": sh2a.assign_tier("1to2", sc_v)}
        elif k in v_ut:
            sc_v = float(v_ut[k][3])
            rec = {**rec, "score": sc_v, "tier": sh2a.assign_tier("1to2", sc_v)}
        kept.append(rec)
    pk_adds = {k: v for k, v in pk_adds.items() if k not in kept_pk_keys}
    ut_adds = {k: v for k, v in ut_adds.items() if k not in kept_pk_keys}
    add_df = _s12_pk_to_df80(base, pk_adds, ut_adds)
    kept_df = pd.DataFrame(kept) if kept else base["pack_1to2_80"].iloc[0:0].copy()
    return pd.concat([kept_df, add_df], ignore_index=True) if not add_df.empty else kept_df


def build_1to2_joint(
    base: dict[str, Any], main_flags: set[str] | None = None, wide_flags: set[str] | None = None,
    a3_thr: float = 0.0, a4_thr: float = 15.0,
) -> pd.DataFrame:
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    b_pk, b_ut = _eval_s12_cached(base, set())
    m_pk, m_ut = _eval_s12_cached(base, mflags)
    if not mflags:
        nar = jb2.apply_custom_a34(base["pack_1to2_80"].copy(), a3_thr, a4_thr)
    else:
        nar = jb2.apply_custom_a34(_s12_diff_patch(base, b_pk, b_ut, m_pk, m_ut), a3_thr, a4_thr)
    nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
    if not wflags:
        return nar

    uflags = mflags | wflags
    u_pk, u_ut = _eval_s12_cached(base, uflags)
    nar_keys = set(zip(nar["buy_date"].astype(str).str[:10], nar["code6"].astype(str).str.zfill(6))) if not nar.empty else set()
    nar_dts = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
    changed_u = {k for k in (set(m_pk) & set(u_pk)) if abs(u_pk[k]["net_ret_080"] - m_pk[k]["net_ret_080"]) > 1e-8 or u_pk[k]["buy_hhmm"] != m_pk[k]["buy_hhmm"]}
    w_pk = {k: v for k, v in u_pk.items() if ((k not in m_pk) or (k in changed_u)) and k not in nar_keys and k[0] not in nar_dts}
    w_ut = {k: v for k, v in u_ut.items() if k not in m_ut and k not in nar_keys and k[0] not in nar_dts}
    w_df = jb2.apply_custom_a34(_s12_pk_to_df80(base, w_pk, w_ut), a3_thr, a4_thr)
    if w_df.empty:
        return nar

    loo = {w: _eval_s12_cached(base, uflags - {w}) for w in sorted(wflags)}
    tags, kh, kn = [], [], []
    for rec in w_df.itertuples(index=False):
        k = (str(rec.buy_date)[:10], str(rec.code6).zfill(6))
        is_ut = bool(rec.is_untrig)
        necs = [w for w in sorted(wflags) if (k not in loo[w][1] if is_ut else k not in loo[w][0])]
        zhits = [w for w in sorted(wflags) if _s12_flag_hit(base["d12"], k[0], k[1], w)]
        hits = sorted(set(necs) | set(zhits))
        if not hits:
            hits = sorted(wflags)
        tags.append("|".join(hits))
        kh.append(len(hits))
        kn.append(max(1, len(necs)))
    w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, kh, kn, tags
    return pd.concat([nar, w_df], ignore_index=True)


def _s23_eval(base: dict[str, Any], flags: set[str]) -> dict[str, dict]:
    p23 = base["p23"]
    df_h, df_tf = p23["df_h"], p23["df_tf"]
    sh = df_h["base_sc"].to_numpy(float).copy()
    st = df_tf["base_sc"].to_numpy(float).copy()
    op_hi = 0.025
    if "S23_open_hi35_pen8" in flags:
        op_hi = 0.035
        sh -= np.where(df_h["open_pct"].to_numpy(float) > 0.025, 8.0, 0.0)
        st -= np.where(df_tf["open_pct"].to_numpy(float) > 0.025, 8.0, 0.0)
    if "S23_sar30" in flags:
        import step2_wave5b_2to3 as s23m  # noqa: E402
        sh += s23m._delta_sar(df_h, 0.30)
        st += s23m._delta_sar(df_tf, 0.30)
    return pat._pick_2to3_table(p23, sh, st, -0.065, op_hi, 15, 20, 90.0, False, None, None)


def _s23_diff_patch(base: dict[str, Any], b_pk: dict[str, dict], v_pk: dict[str, dict]) -> pd.DataFrame:
    if not v_pk:
        return base["pack_2to3_80"].iloc[0:0].copy()
    bps_lu, out80 = base["assets"]["bps_lu"], []
    p80_lu = {str(r["buy_date"])[:10]: r for r in base["pack_2to3_80"].to_dict("records")}
    for dt in sorted(v_pk):
        vr = v_pk[dt]
        br = b_pk.get(dt)
        c6, sc_v = str(vr["c6"]).zfill(6), float(vr["_sc"])
        tier = sh2a.assign_tier("2to3", sc_v)
        if br is not None and str(br["c6"]).zfill(6) == c6 and dt in p80_lu:
            out80.append({**p80_lu[dt], "score": sc_v, "tier": tier})
        else:
            abn = {
                "sig_date": str(vr["sig_date"])[:10], "space_10d100_t1": float(vr["space_10d100_t1"]),
                "space_30d200_t1": float(vr["space_30d200_t1"]), "reg_letter_10d": int(vr["reg_letter_10d"]),
                "reg_risk_10d": int(vr["reg_risk_10d"]), "halt_10d": 0, "zdjk_active": bool(vr["zdjk_active"]),
                "zdjk_json_same_dt": False, "mkt_ice_3d_max": int(vr["mkt_ice_3d_max"]),
            }
            _, r80 = pat._from_ref_or_new(base["ref30"], base["ref80"], bps_lu, "s_2to3", "2to3", dt, c6, vr["name"], sc_v, tier, vr, False, abn)
            r80.pop("_has_abn", None)
            out80.append(r80)
    return pd.DataFrame(out80)


def build_2to3_joint(
    base: dict[str, Any], main_flags: set[str] | None = None, wide_flags: set[str] | None = None,
    a3_thr: float = 0.0, a4_thr: float = 15.0,
) -> pd.DataFrame:
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    b_pk = _s23_eval(base, set())
    m_pk = _s23_eval(base, mflags)
    if not mflags:
        nar = jb2.apply_custom_a34(base["pack_2to3_80"].copy(), a3_thr, a4_thr)
    else:
        nar = jb2.apply_custom_a34(_s23_diff_patch(base, b_pk, m_pk), a3_thr, a4_thr)
    nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
    if not wflags:
        return nar
    uflags = mflags | wflags
    u_pk = _s23_eval(base, uflags)
    nar_dts = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
    w_pk = {dt: vr for dt, vr in u_pk.items() if (dt not in m_pk or str(vr["c6"]).zfill(6) != str(m_pk[dt]["c6"]).zfill(6)) and dt not in nar_dts}
    w_df = jb2.apply_custom_a34(_s23_diff_patch(base, b_pk, w_pk), a3_thr, a4_thr)
    if w_df.empty:
        return nar
    loo = {w: _s23_eval(base, uflags - {w}) for w in sorted(wflags)}
    tags, kh, kn = [], [], []
    for rec in w_df.itertuples(index=False):
        dt = str(rec.buy_date)[:10]
        necs = [w for w in sorted(wflags) if dt not in loo[w]]
        hits = necs if necs else sorted(wflags)
        tags.append("|".join(hits))
        kh.append(len(hits))
        kn.append(max(1, len(necs)))
    w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, kh, kn, tags
    return pd.concat([nar, w_df], ignore_index=True)


def _s34_scores(df34: pd.DataFrame, flags: set[str]) -> np.ndarray:
    sc = (df34["base_sc"] - df34["f_T17_to_out"]).to_numpy(float)
    if "S34_pos20_50" in flags:
        sc = sc - df34["f_U01_pos20"].to_numpy(float) + np.where(df34["pos20_d0"].to_numpy(float) <= 0.50, 5.0, 0.0)
    if "S34_prev_to_8_32" in flags:
        pto = df34["prev_to"].to_numpy(float)
        sc = sc - df34["f_T08_to_gold"].to_numpy(float) + np.where((pto >= 8.0) & (pto <= 32.0), 3.0, 0.0)
    if "S34_mkt_zt_30_90" in flags:
        mzt = df34["mkt_zt_prev"].to_numpy(float)
        sc = sc - df34["f_T03_zt35_85"].to_numpy(float) + np.where((mzt >= 30.0) & (mzt <= 90.0), 5.0, 0.0)
    if "S34_px25" in flags:
        sc = sc - df34["f_T01_px20"].to_numpy(float) + np.where(df34["px_d3"].to_numpy(float) <= 25.0, 8.0, 0.0)
    return sc


def _s34_pick_keys(df34: pd.DataFrame, sc: np.ndarray) -> set[tuple[str, str]]:
    m_buy = df34["bmask"].to_numpy(bool) & df34["can_buy"].to_numpy(bool) & (sc >= 90.0)
    sub = df34.loc[m_buy].copy()
    sub["_sc_use"] = sc[m_buy]
    rows = sub.to_dict("records")
    rows.sort(key=lambda r: (str(r["dt"])[:10], int(r["buy_hhmm"]), -(float(r["_sc_use"]) * 10.0 + float(r.get("prio_tie", 0.0) or 0.0) * 0.1), str(r["c6"]).zfill(6)))
    taken, fdt, fhh = set(), "", 0
    for r in rows:
        bd, bh = str(r["dt"])[:10], int(r["buy_hhmm"])
        if (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh):
            taken.add((bd, str(r["c6"]).zfill(6)))
            fdt, fhh = str(r["exit_dt"])[:10], int(r["exit_hhmm"])
    return taken


def build_3to4_joint(
    base: dict[str, Any], main_flags: set[str] | None = None, wide_flags: set[str] | None = None,
    a3_thr: float = 0.0, a4_thr: float = 15.0,
) -> pd.DataFrame:
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    p34 = base["p34"]
    df34 = p34["trig_cache"][0.065]
    ctx_lite = type("CtxLite", (), {"ref30": base["ref30"], "ref80": base["ref80"], "assets": base["assets"], "prev_all": base["prev_all"], "comp": {"dm": base["dm"]}, "abn_cache": base["abn_cache"]})()
    sc_m = _s34_scores(df34, mflags)
    if not mflags:
        nar = jb2.apply_custom_a34(base["pack_3to4_80"].copy(), a3_thr, a4_thr)
    else:
        _, o80 = pat.build_3to4_override(ctx_lite, df34, p34["pe34_fake_ut"], sc_vec=sc_m, thr=90.0)
        nar = jb2.apply_custom_a34(o80, a3_thr, a4_thr)
    nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
    if not wflags:
        return nar
    uflags = mflags | wflags
    sc_u = _s34_scores(df34, uflags)
    _, u80 = pat.build_3to4_override(ctx_lite, df34, p34["pe34_fake_ut"], sc_vec=sc_u, thr=90.0)
    u80 = jb2.apply_custom_a34(u80, a3_thr, a4_thr)
    nar_keys = set(zip(nar["buy_date"].astype(str).str[:10], nar["code6"].astype(str).str.zfill(6))) if not nar.empty else set()
    nar_dts = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
    # Keep wide-only candidates whose narrow score < 90 and whose date has no narrow s_3to4
    sc_m_lu = {(str(r.dt)[:10], str(r.c6).zfill(6)): float(sv) for r, sv in zip(df34.itertuples(index=False), sc_m)}
    u_keys = [(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in u80.itertuples(index=False)]
    keep_w = [(k not in nar_keys) and (k[0] not in nar_dts) and (sc_m_lu.get(k, 999.0) < 90.0) for k in u_keys]
    w_df = u80[keep_w].copy()
    if w_df.empty:
        return nar
    loo_pk = {w: _s34_pick_keys(df34, _s34_scores(df34, uflags - {w})) for w in sorted(wflags)}
    tags, kh, kn = [], [], []
    for rec in w_df.itertuples(index=False):
        k = (str(rec.buy_date)[:10], str(rec.code6).zfill(6))
        necs = [w for w in sorted(wflags) if k not in loo_pk[w]]
        hits = necs if necs else sorted(wflags)
        tags.append("|".join(hits))
        kh.append(len(hits))
        kn.append(max(1, len(necs)))
    w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, kh, kn, tags
    return pd.concat([nar, w_df], ignore_index=True)


def build_4to5_joint(
    base: dict[str, Any], main_flags: set[str] | None = None, wide_flags: set[str] | None = None,
    a3_thr: float = 0.0, a4_thr: float = 15.0,
) -> pd.DataFrame:
    mflags, wflags = set(main_flags or ()), set(wide_flags or ())
    df45 = base["p45"]
    sc0 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
    def _sc(fl: set[str]) -> np.ndarray:
        if "S45_px_d4_25" in fl:
            return sc0 - df45["f45_env_px_gt20"].to_numpy(float) + np.where(df45["px_d4"].fillna(15.0).to_numpy(float) > 25.0, -6.0, 0.0)
        return sc0
    ctx_lite = type("CtxLite", (), {"ref30": base["ref30"], "ref80": base["ref80"], "assets": base["assets"], "prev_all": base["prev_all"], "comp": {"dm": base["dm"]}, "abn_cache": base["abn_cache"]})()
    if not mflags:
        nar = jb2.apply_custom_a34(base["pack_4to5_80"].copy(), a3_thr, a4_thr)
    else:
        _, o80 = pat.build_4to5_override(ctx_lite, df45, sc_vec=_sc(mflags), thr=114.0, extra_mask=df45["in_base_pool"].to_numpy(bool))
        nar = jb2.apply_custom_a34(o80, a3_thr, a4_thr)
    nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
    if not wflags:
        return nar
    uflags = mflags | wflags
    _, u80 = pat.build_4to5_override(ctx_lite, df45, sc_vec=_sc(uflags), thr=114.0, extra_mask=df45["in_base_pool"].to_numpy(bool))
    u80 = jb2.apply_custom_a34(u80, a3_thr, a4_thr)
    nar_keys = set(zip(nar["buy_date"].astype(str).str[:10], nar["code6"].astype(str).str.zfill(6))) if not nar.empty else set()
    w_df = u80[[((str(r.buy_date)[:10], str(r.code6).zfill(6)) not in nar_keys) for r in u80.itertuples(index=False)]].copy()
    if w_df.empty:
        return nar
    w_df["is_wide"], w_df["k_wide"], w_df["k_nec"], w_df["wide_tags"] = True, 1, 1, "|".join(sorted(wflags))
    return pd.concat([nar, w_df], ignore_index=True)
