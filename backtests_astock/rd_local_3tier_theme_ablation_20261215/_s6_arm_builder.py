#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s6_arm_builder.py — Build exact 10-leg S6.0 pools per taxonomy arm cleanly."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SD_L1 = 6.102494720850167
SD_L2 = 5.979453827899261


def load_l4_margin_map(base: dict[str, Any]) -> dict[tuple[str, str], float]:
    """Load T-1 margin_elig directly from stock_flow_chip_pit for all L4 keys."""
    l4_all = pd.concat([
        base["d21_80"][base["d21_80"]["sid"] == "s_20cm_l4_v11"][["sig_date", "code6"]],
        base["d25_80"][base["d25_80"]["sid"] == "s_20cm_l4_v11"][["sig_date", "code6"]],
    ], ignore_index=True)
    sds = set(l4_all["sig_date"].astype(str).str[:10])
    c6s = set(l4_all["code6"].astype(str).str.zfill(6))
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "margin_elig"])
    sfc["sd"] = sfc["date"].astype(str).str[:10]
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sub = sfc[sfc["sd"].isin(sds) & sfc["c6"].isin(c6s)]
    return {(r.sd, r.c6): float(r.margin_elig or 0.0) for r in sub.itertuples(index=False)}


def _rescale_pairs_json(pairs_030: list, r30: float, r80: float) -> str:
    rat = (1.0 + float(r80)) / max(1e-8, 1.0 + float(r30))
    p80 = [[str(ds)[:10], float(mv) * rat if i == len(pairs_030) - 1 else float(mv)] for i, (ds, mv) in enumerate(pairs_030)]
    return json.dumps(p80)


def _build_20cm_arm(
    base: dict[str, Any], arm: str, s4d: dict[str, Any], spb_map: dict[str, Any],
    lu_l1: dict[tuple[str, str], float], l4_mgn: dict[tuple[str, str], float], is_live: bool,
) -> pd.DataFrame:
    import _jw_builders_t3 as jb3
    import _t3_common as tc

    s4_arm = s4d[arm]
    spb_b, spb_a = spb_map["0_Baseline_KPL"], spb_map[arm]
    orig_20 = jb3._eval_leg

    def _hook(df: pd.DataFrame, sid: str, live: bool, fl: set[str]) -> tuple[np.ndarray, np.ndarray]:
        km, sc = orig_20(df, sid, live, fl)
        if df.empty:
            return km, sc
        keys = [(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in df.itertuples(index=False)]
        if sid == "s_20cm_l4_v11":
            d4 = np.array([s4_arm["l4_delta"].get(k, (0.0,))[0] for k in keys], float)
            sc2 = sc + d4
            mgn = np.array([l4_mgn.get((str(r.sig_date)[:10], str(r.code6).zfill(6)), 0.0) for r in df.itertuples(index=False)], float)
            op = df["open_ret"].to_numpy(float)
            km2 = (
                (sc2 >= 70.0) & (op >= -0.10 - 1e-9) & (op <= -0.03 + 1e-9)
                & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
                & (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
                & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
                & (mgn > 0.5)
            )
            return km2, sc2
        if sid == "s_20cm_l2_inst":
            d2 = np.array([s4_arm["l2_delta"].get(k, (0.0,))[0] for k in keys], float)
            rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3))
            d_core = 3.0 * tc.pwl(df["p_zt_cnt"].to_numpy(float), [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - df["rk_wt"].to_numpy(float))
            sc_pre = df["score_pre_c2"].to_numpy(float) + d_core / SD_L2 * 10.0 + d2
            fs = df["fund_same_chg"].fillna(0.0).to_numpy(float)
            c2_ok = df["l2_c2_ok"].to_numpy(bool) if (not live) else (fs < 8.0)
            km2 = (sc_pre >= 70.0) & c2_ok
            c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
            sc_out = np.where((sc_pre >= 70.0) & c2_el, np.maximum(70.01, sc_pre - 5.0), sc_pre)
            return km2, sc_out
        if sid == "s_20cm_l1_lowopen":
            dl1 = np.array([
                s4_arm["l1_delta"].get(k, (0.0, True, True))[0]
                - (int(spb_a.get(k, 0)) - int(spb_b.get(k, 0))) * (4.0 / SD_L1 * 10.0)
                + lu_l1.get(k, 0.0)
                for k in keys
            ], float)
            sc2 = sc + dl1
            ea_orig, eb_orig = df["elig_a"].to_numpy(bool), df["elig_b"].to_numpy(bool)
            el_ok = np.array([
                (ea_orig[i] and bool(s4_arm["l1_delta"].get(k, (0.0, True, True))[1]))
                or (eb_orig[i] and bool(s4_arm["l1_delta"].get(k, (0.0, True, True))[2]))
                for i, k in enumerate(keys)
            ], bool)
            km2 = (sc2 >= 70.0) & el_ok & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            if live:
                km2 &= ~df["is_ov_veto"].fillna(False).to_numpy(bool)
            return km2, sc2
        return km, sc

    jb3._eval_leg = _hook
    try:
        return jb3.build_20cm_joint(base, is_live, {"L4_F05_sr", "L4_F08_yz20", "L2_rk_slope"}, set(), 0.0, 18.0)
    finally:
        jb3._eval_leg = orig_20


def _pick_1to2_from_s1(df: pd.DataFrame) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], dict]]:
    """Reproduce exact step1 single-slot triggered picks + all untriggered rows."""
    ut_map: dict[tuple[str, str], dict] = {}
    trig_rows: list[dict] = []
    for r in df.to_dict("records"):
        k = (str(r["dt"])[:10], str(r["c6"]).zfill(6))
        if bool(r.get("is_untrig", False)):
            ut_map[k] = r
        else:
            trig_rows.append(r)
    trig_rows.sort(key=lambda r: (str(r["dt"])[:10], -(float(r["_sc_use"]) + float(r["sort_key_extra"][0])), str(r["c6"]).zfill(6)))
    pk_map: dict[tuple[str, str], dict] = {}
    fdt, fhh, fop = "", 0, False
    for r in trig_rows:
        bd, bh = str(r["dt"])[:10], int(r["buy_hhmm"])
        if (not fdt) or (bd > fdt) or (bd == fdt and fop):
            pk_map[(bd, str(r["c6"]).zfill(6))] = r
            fdt, fhh, fop = str(r["exit_dt"])[:10], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))
    return pk_map, ut_map


def _pick_2to3_from_s2(df: pd.DataFrame) -> dict[str, dict]:
    """Reproduce exact _pick_2to3_table single-slot picks on step2 2to3 pool."""
    rows = df.to_dict("records")
    rows.sort(key=lambda r: (str(r["dt"])[:10], -float(r["_sc_use"]), float(r["sort_key_extra"][0]), float(r["sort_key_extra"][1]), str(r["c6"]).zfill(6)))
    taken: dict[str, dict] = {}
    fdt, fhh = "", 0
    for r in rows:
        bd, bh = str(r["dt"])[:10], int(r["buy_hhmm"])
        if (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh):
            taken[bd] = r
            fdt, fhh = str(r["exit_dt"])[:10], int(r["exit_hhmm"])
    return taken


def _make_10cm_added_row(base: dict[str, Any], sid: str, strat: str, r: dict[str, Any], is_ut: bool) -> dict[str, Any]:
    import _t1_patchers as pat
    import _w2a_s43_helper as sh2a
    bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
    sc_v = float(r.get("_sc_use", r.get("score_s6", r.get("score", 0.0))))
    tier = "4to5_SJ114_7f_DtDefer" if sid == "s_4to5" else sh2a.assign_tier(strat, sc_v)
    stub = dict(r)
    if "exit_dt" not in stub or pd.isna(stub["exit_dt"]):
        stub["exit_dt"] = bd
    abn = {"_needs_abn": True}
    if "space_10d100_t1" in stub and pd.notna(stub["space_10d100_t1"]):
        abn = {
            "sig_date": str(stub.get("sig_date", ""))[:10], "space_10d100_t1": float(stub["space_10d100_t1"]),
            "space_30d200_t1": float(stub.get("space_30d200_t1", 200.0)), "reg_letter_10d": int(stub.get("reg_letter_10d", 0)),
            "reg_risk_10d": int(stub.get("reg_risk_10d", 0)), "halt_10d": 0, "zdjk_active": bool(stub.get("zdjk_active", False)),
            "zdjk_json_same_dt": False, "mkt_ice_3d_max": int(stub.get("mkt_ice_3d_max", 0)),
        }
    _, r80 = pat._from_ref_or_new({}, {}, base["assets"]["bps_lu"], sid, strat, bd, c6, str(r["name"]), sc_v, tier, stub, is_ut, None if "_needs_abn" in abn else abn)
    r80["is_wide"], r80["k_wide"], r80["k_nec"], r80["wide_tags"] = False, 0, 0, ""
    if sid in ("s_1to2", "s_2to3", "s_3to4"):
        r80["prio"] = {"s_1to2": 5.0, "s_2to3": 4.0, "s_3to4": 1.0}[sid]
    return r80


def _build_1to2_arm(env: dict[str, Any], s1: dict[str, Any], arm: str) -> pd.DataFrame:
    import _jw_builders_t1 as jb1
    import _jw_builders_t2 as jb2
    import _w2a_s43_helper as sh2a

    base = env["base"]
    b_pk, b_ut = _pick_1to2_from_s1(s1["pools"]["0_Baseline_KPL"])
    a_pk, a_ut = _pick_1to2_from_s1(s1["pools"][arm])
    base12 = jb1.build_1to2_joint(base, set(), set(), 0.0, 18.0).drop_duplicates(["buy_date", "code6", "is_untrig"], keep="first")
    if arm == "0_Baseline_KPL":
        return base12.reset_index(drop=True)

    changed_pk = {
        k for k in (set(b_pk) & set(a_pk))
        if abs(float(a_pk[k]["net_ret_080"]) - float(b_pk[k]["net_ret_080"])) > 1e-8
        or int(a_pk[k]["buy_hhmm"]) != int(b_pk[k]["buy_hhmm"])
        or str(a_pk[k]["exit_dt"])[:10] != str(b_pk[k]["exit_dt"])[:10]
    }
    pk_drops = (set(b_pk) - set(a_pk)) | changed_pk
    ut_drops = set(b_ut) - set(a_ut)
    kept, kept_pk, kept_ut = [], set(), set()
    for rec in base12.to_dict("records"):
        k = (str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6))
        is_ut = bool(rec.get("is_untrig", False))
        if (not is_ut and k in pk_drops) or (is_ut and k in ut_drops):
            continue
        if not is_ut:
            kept_pk.add(k)
            if k in a_pk:
                sc_v = float(a_pk[k]["_sc_use"])
                rec = {**rec, "score": sc_v, "tier": sh2a.assign_tier("1to2", sc_v)}
        else:
            kept_ut.add(k)
            if k in a_ut:
                sc_v = float(a_ut[k]["_sc_use"])
                rec = {**rec, "score": sc_v, "tier": sh2a.assign_tier("1to2", sc_v)}
        kept.append(rec)

    add_rows = [_make_10cm_added_row(base, "s_1to2", "1to2", r, False) for k, r in sorted(a_pk.items()) if k not in kept_pk]
    add_rows += [_make_10cm_added_row(base, "s_1to2", "1to2", r, True) for k, r in sorted(a_ut.items()) if k not in kept_ut]
    if add_rows:
        sh2a._enrich_new_rows(add_rows, base["prev_all"], base["dm"], base["abn_cache"])
    out = pd.DataFrame(kept + add_rows) if (kept or add_rows) else base12.iloc[0:0].copy()
    return jb2.apply_custom_a34(out, 0.0, 18.0).reset_index(drop=True)


def _build_2to3_arm(env: dict[str, Any], s2: dict[str, Any], arm: str) -> pd.DataFrame:
    import _jw_builders_t1 as jb1
    import _jw_builders_t2 as jb2
    import _w2a_s43_helper as sh2a

    base = env["base"]
    b_pk = _pick_2to3_from_s2(s2["pools"]["2to3"]["0_Baseline_KPL"])
    a_pk = _pick_2to3_from_s2(s2["pools"]["2to3"][arm])
    base23 = jb1.build_2to3_joint(base, set(), set(), 0.0, 18.0).drop_duplicates(["buy_date", "code6", "is_untrig"], keep="first")
    if arm == "0_Baseline_KPL":
        return base23.reset_index(drop=True)

    p23_lu = {str(r["buy_date"])[:10]: r for r in base["pack_2to3_80"].drop_duplicates(["buy_date", "code6"], keep="first").to_dict("records")}
    kept, add_rows = [], []
    for dt in sorted(a_pk):
        vr = a_pk[dt]
        br = b_pk.get(dt)
        c6, sc_v = str(vr["c6"]).zfill(6), float(vr["_sc_use"])
        if br is not None and str(br["c6"]).zfill(6) == c6 and dt in p23_lu:
            kept.append({**p23_lu[dt], "score": sc_v, "tier": sh2a.assign_tier("2to3", sc_v)})
        else:
            add_rows.append(_make_10cm_added_row(base, "s_2to3", "2to3", vr, False))
    if add_rows:
        sh2a._enrich_new_rows(add_rows, base["prev_all"], base["dm"], base["abn_cache"])
    out = pd.DataFrame(kept + add_rows) if (kept or add_rows) else base23.iloc[0:0].copy()
    return jb2.apply_custom_a34(out, 0.0, 18.0).reset_index(drop=True)


def _pick_3to4_from_s2(df34: pd.DataFrame, fake_ut: set[tuple[str, str]], ref30: dict) -> dict[tuple[str, str, bool], dict]:
    bm, cb = df34["bmask"].to_numpy(bool), df34["can_buy"].to_numpy(bool)
    sc = df34["score_s6"].to_numpy(float)
    sub = df34.loc[bm & cb & (sc >= 90.0)].copy()
    sub["_sc_use"] = sc[bm & cb & (sc >= 90.0)]
    rows = sub.to_dict("records")
    rows.sort(key=lambda r: (str(r["dt"])[:10], int(r["buy_hhmm"]), -(float(r["_sc_use"]) * 10.0 + float(r.get("prio_tie", 0.0) or 0.0) * 0.1), str(r["c6"]).zfill(6)))
    out: dict[tuple[str, str, bool], dict] = {}
    pk_dts: set[str] = set()
    fdt, fhh = "", 0
    for r in rows:
        bd, bh, c6 = str(r["dt"])[:10], int(r["buy_hhmm"]), str(r["c6"]).zfill(6)
        if (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh):
            out[(bd, c6, False)] = r
            pk_dts.add(bd)
            fdt, fhh = str(r["exit_dt"])[:10], int(r["exit_hhmm"])
    for idx in np.flatnonzero(bm & (~cb) & (sc >= 90.0)):
        rr = df34.iloc[idx].to_dict()
        bd, c6 = str(rr["dt"])[:10], str(rr["c6"]).zfill(6)
        if (bd, c6) in fake_ut:
            continue
        if (("s_3to4", bd, c6, True) in ref30) or (bd >= "2025-01-01" and bd not in pk_dts):
            rr["_sc_use"] = float(sc[idx])
            out[(bd, c6, True)] = rr
    return out


def _patch_df_by_key_map(
    base_df: pd.DataFrame, a_map: dict[tuple[str, str, bool], dict], b_map: dict[tuple[str, str, bool], dict],
    sid: str, strat: str, base: dict[str, Any],
) -> pd.DataFrame:
    import _jw_builders_t2 as jb2
    import _w2a_s43_helper as sh2a
    base_lu = {(str(r["buy_date"])[:10], str(r["code6"]).zfill(6), bool(r.get("is_untrig", False))): r for r in base_df.to_dict("records")}
    kept, add_rows = [], []
    for k, vr in sorted(a_map.items()):
        sc_v = float(vr.get("_sc_use", vr.get("score_s6", 0.0)))
        if k in base_lu:
            rec = dict(base_lu[k])
            rec["score"] = sc_v
            rec["tier"] = "4to5_SJ114_7f_DtDefer" if sid == "s_4to5" else sh2a.assign_tier(strat, sc_v)
            if not k[2]:
                bvr = b_map.get(k)
                r80, edt, ehh = float(vr["net_ret_080"]), str(vr["exit_dt"])[:10], int(vr["exit_hhmm"])
                # Only patch exit when the counterfactual theme actually changed the step2 simulated exit vs 0_Baseline_KPL.
                ex_chg = (bvr is None) or (
                    abs(r80 - float(bvr["net_ret_080"])) > 1e-8
                    or edt != str(bvr["exit_dt"])[:10]
                    or ehh != int(bvr["exit_hhmm"])
                )
                if ex_chg:
                    rec["net_ret"], rec["exit_date"], rec["exit_hhmm"] = r80, edt, ehh
                    rec["mtm_pairs_json"] = _rescale_pairs_json(vr["mtm_pairs_030"], float(vr["net_ret_030"]), r80)
            kept.append(rec)
        else:
            add_rows.append(_make_10cm_added_row(base, sid, strat, vr, k[2]))
    if add_rows:
        sh2a._enrich_new_rows(add_rows, base["prev_all"], base["dm"], base["abn_cache"])
    out = pd.DataFrame(kept + add_rows) if (kept or add_rows) else base_df.iloc[0:0].copy()
    return jb2.apply_custom_a34(out, 0.0, 18.0).reset_index(drop=True)


def _build_3to4_arm(env: dict[str, Any], s2: dict[str, Any], arm: str) -> pd.DataFrame:
    import _jw_builders_t1 as jb1
    base = env["base"]
    base34 = jb1.build_3to4_joint(base, {"S34_pos20_50"}, set(), 0.0, 18.0)
    if arm == "0_Baseline_KPL":
        return base34.reset_index(drop=True)
    b_map = _pick_3to4_from_s2(s2["pools"]["3to4"]["0_Baseline_KPL"], base["p34"]["pe34_fake_ut"], base["ref30"])
    a_map = _pick_3to4_from_s2(s2["pools"]["3to4"][arm], base["p34"]["pe34_fake_ut"], base["ref30"])
    return _patch_df_by_key_map(base34, a_map, b_map, "s_3to4", "3to4", base)


def _build_4to5_arm(env: dict[str, Any], s2: dict[str, Any], arm: str) -> pd.DataFrame:
    import _jw_builders_t1 as jb1
    base = env["base"]
    base45 = jb1.build_4to5_joint(base, set(), set(), 0.0, 18.0)
    if arm == "0_Baseline_KPL":
        return base45.reset_index(drop=True)
    df45_b = s2["pools"]["4to5"]["0_Baseline_KPL"]
    sub_b = df45_b[df45_b["can_buy"].to_numpy(bool) & (df45_b["score_s6"].to_numpy(float) >= 114.0)]
    b_map = {(str(r["dt"])[:10], str(r["c6"]).zfill(6), False): r for r in sub_b.to_dict("records")}
    df45 = s2["pools"]["4to5"][arm]
    sub = df45[df45["can_buy"].to_numpy(bool) & (df45["score_s6"].to_numpy(float) >= 114.0)].copy()
    a_map = {(str(r["dt"])[:10], str(r["c6"]).zfill(6), False): r for r in sub.to_dict("records")}
    return _patch_df_by_key_map(base45, a_map, b_map, "s_4to5", "4to5", base)


def _build_shigh_arm(env: dict[str, Any], sh_pelo: dict[str, Any], arm: str) -> pd.DataFrame:
    import _jw_builders_t2 as jb2
    base = env["base"]
    if arm == "0_Baseline_KPL":
        return jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, 18.0) if False else None  # use hook below
    return None


def _build_shigh_with_t9a(env: dict[str, Any], sh_pelo: dict[str, Any], arm: str) -> pd.DataFrame:
    import _jw_builders_t2 as jb2
    base = env["base"]
    b_map, a_map = sh_pelo["0_Baseline_KPL"], sh_pelo[arm]
    orig_sh = jb2.eval_shigh_mask_and_score

    def _sh_hook(hv: pd.DataFrame, fl: set[str]) -> tuple[np.ndarray, np.ndarray]:
        _, sc = orig_sh(hv, fl)
        d_pelo = np.array([
            a_map.get((str(r.d1)[:10], str(r.code6).zfill(6)), (100.0, 0.0))[1]
            - b_map.get((str(r.d1)[:10], str(r.code6).zfill(6)), (100.0, 0.0))[1]
            for r in hv.itertuples(index=False)
        ], float)
        sc2 = sc - hv["f_kpl_theme"].to_numpy(float) - hv["f_top_locked"].to_numpy(float) + d_pelo
        op2 = hv["op2"].to_numpy(float)
        non_sc_ok = (
            hv["sim_ok"].fillna(False).to_numpy(bool)
            & (~((op2 > 0.045) | (op2 < -0.065) | hv["s_reg"].fillna(False).to_numpy(bool) | hv["tox"].fillna(False).to_numpy(bool)
                 | (hv["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (hv["lh1"].fillna(0).to_numpy(float) >= 3)
                 | hv["us_drop_veto"].fillna(False).to_numpy(bool) | hv["early_launch_veto"].fillna(False).to_numpy(bool)
                 | (hv["d1_to"].to_numpy(float) > 35.0) | hv["zdjk_active"].fillna(False).to_numpy(bool)
                 | (hv["reg_letter_10d"].fillna(0).to_numpy(float) > 0)))
        )
        return non_sc_ok & (sc2 >= 88.0), sc2

    jb2.eval_shigh_mask_and_score = _sh_hook
    try:
        return jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, 18.0)
    finally:
        jb2.eval_shigh_mask_and_score = orig_sh


def build_arm_s6_pools(
    env: dict[str, Any], caches: dict[str, Any], arm: str,
    l4_mgn: dict[tuple[str, str], float], b5m_extra: dict[tuple[str, str], np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Build exact 10-leg S6.0 (Arch2b_T9a_Gold_pA_BestW4) M2 & M3 pools for one arm."""
    import _s5_portfolio as s5p
    import step5_exit_gate5_and_dynprio as s5e
    import _jw_builders_t2 as jb2

    base = env["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    d12 = _build_1to2_arm(env, caches["s1"], arm)
    d23 = _build_2to3_arm(env, caches["s2"], arm)
    d34 = _build_3to4_arm(env, caches["s2"], arm)
    d45 = _build_4to5_arm(env, caches["s2"], arm)
    dsh = _build_shigh_with_t9a(env, caches["sh_pelo"], arm)
    dfg = jb2.build_fangong_joint(base, set(), set(), use_pack_narrow=True)
    ot2 = jb2.apply_custom_a34(base["pack_other_m2"], 0.0, 18.0)
    ot3 = jb2.apply_custom_a34(base["pack_other_m3"], 0.0, 18.0)
    for ot in (ot2, ot3):
        if not ot.empty:
            ot["is_wide"], ot["k_wide"], ot["k_nec"], ot["wide_tags"] = False, 0, 0, ""

    c21 = _build_20cm_arm(base, arm, caches["s4d"], caches["spb"], env["lu"]["lu_l1"], l4_mgn, False)
    c25 = _build_20cm_arm(base, arm, caches["s4d"], caches["spb"], env["lu"]["lu_l1"], l4_mgn, True)

    parts = [d12, d23, d34, d45, dsh, dfg]
    b2 = pd.concat([df[df["buy_date"] < "2025-01-01"] for df in parts if not df.empty] + [ot2, c21], ignore_index=True)
    b3 = pd.concat([df[df["buy_date"] >= "2025-01-01"] for df in parts if not df.empty] + [ot3, c25], ignore_index=True)

    b2_rk1 = s5p.keep_rk1_pool(b2, env["rk2_orig"])
    b3_rk1 = s5p.keep_rk1_pool(b3, env["rk3_orig"])
    v2 = s5p._filter_nopromote_pool(b2_rk1, env["specs_p13"], env["hub"], rp["mkt_amt_t"], prev_all, env["thr_1to2"], "TIERED_CUSTOM", env["tox_lu"], env["ov_maps"], env["sfc_map"])
    v3_g5 = s5p._filter_nopromote_pool(b3_rk1, env["specs_p13"], env["hub"], rp["mkt_amt_t"], prev_all, env["thr_1to2"], "TIERED_CUSTOM", env["tox_lu"], env["ov_maps"], env["sfc_map"])
    v3 = pd.concat([v3_g5[~v3_g5["sid"].isin(["s_5ban", "s_duli_20cm"])], env["t5_clean"]], ignore_index=True)

    def _l2m30(df_in: pd.DataFrame) -> pd.DataFrame:
        recs = []
        for r in df_in.to_dict("records"):
            if str(r.get("sid")) == "s_20cm_l2_inst" and not bool(r.get("is_untrig", False)):
                r = s5e._apply_l2_weak_open(r, env["px_map"].get(str(r["code6"]).zfill(6)), env["cal_set"], -0.03)
            recs.append(r)
        return pd.DataFrame(recs)

    v2, v3 = _l2m30(v2), _l2m30(v3)
    return v2, v3, {"b2_rk1": len(b2_rk1), "b3_rk1": len(b3_rk1), "v2": len(v2), "v3": len(v3)}
