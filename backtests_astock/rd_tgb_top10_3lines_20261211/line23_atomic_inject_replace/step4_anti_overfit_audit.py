#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_anti_overfit_audit.py — Stage 4: Neighborhood perturbation, stripTop3, ArchC_k1 & raw price check."""
from __future__ import annotations

import json
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _atomic_common import JW_DIR, OUT_DIR, RULES_JSON, SFC_PQ, calc_120bps_daily_nav
from _atomic_joint_engine import assemble_with_hooks, eval_s45_variant, init_s45_context
from step2_line2_injection import _l4_mod, _merge_hooks, _rerank_hook, _s34_mod
from step3_line3_replace import SD_L4, _rep_l4, _rep_s34

import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _strip_top_k(ctx: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame, res: dict[str, Any], k_top: int) -> tuple[float, float]:
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    out_nav = []
    for ep, vdf, lk, cal, az, u6 in [
        ("M2", v2, res["lk2"], base["cal_h"], False, False),
        ("M3", v3, res["lk3"], base["cal_l"], True, True),
    ]:
        pos_adds = [k for k in sorted(lk["ad_list"], key=lambda x: lk["v_keys"][x][1], reverse=True) if lk["v_keys"][k][1] > 0][:k_top]
        if not pos_adds:
            r_ep = res["r2" if ep == "M2" else "r3"]
            lo, hi = ("2021-11-16", "2024-12-31") if ep == "M2" else ("2025-02-13", "2026-12-03")
            m_ep = fe.calc_full_d15_metrics(r_ep["dr"], r_ep["dr"], r_ep["c300"], r_ep["tdf"], r_ep["cal"], lo, hi)
            out_nav.append(m_ep["nav_80x"])
            continue
        bset = set(pos_adds)
        m8 = pd.Series(list(zip(vdf["buy_date"].astype(str), vdf["sid"].astype(str), vdf["code6"].astype(str)))).isin(bset).to_numpy(bool)
        rk = rk2 if ep == "M2" else rk3
        rs = fe.run_daybyday_forward_mirror(base["assets"], vdf[~m8], rk, cal, base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=az, apply_u6_5ban_amt=u6, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        lo, hi = ("2021-11-16", "2024-12-31") if ep == "M2" else ("2025-02-13", "2026-12-03")
        met = fe.calc_full_d15_metrics(rs["dr"], rs["dr"], rs["c300"], rs["tdf"], rs["cal"], lo, hi)
        out_nav.append(met["nav_80x"])
    return out_nav[0], out_nav[1]


def _verify_raw_prices(trades_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Cross-check top extreme trades directly against stock_flow_chip_pit.parquet open/close."""
    if trades_df.empty:
        return []
    top = trades_df.assign(abs_r=trades_df["ret80%"].abs()).sort_values("abs_r", ascending=False).head(12)
    codes = sorted({str(c).zfill(6) for c in top["code6"] if "|" not in str(c)})
    if not codes:
        return []
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "close", "adj_close", "pre_close", "ret", "margin_elig", "listed_days"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    checks = []
    for r in top.to_dict("records"):
        c6 = str(r["code6"]).zfill(6)
        bd = str(r["buy_date"])[:10]
        rec = sfc_lu.get((bd, c6))
        checks.append({
            "tag": r["tag"], "epoch": r["epoch"], "kind": r["kind"], "buy_date": bd, "sid": r["sid"], "code6": c6, "name": r["name"],
            "ret80%": r["ret80%"], "sfc_open": round(float(rec.open), 2) if rec else np.nan,
            "sfc_close": round(float(rec.close), 2) if rec else np.nan,
            "sfc_ret%": round(float(rec.ret) * 100.0, 2) if rec else np.nan,
            "sfc_margin_d0": int(bool(rec.margin_elig)) if (rec and pd.notna(rec.margin_elig)) else -1,
            "sfc_listed_d0": int(rec.listed_days) if (rec and pd.notna(rec.listed_days)) else -1,
        })
    return checks


def _run_code_strip(base: dict[str, Any], vdf: pd.DataFrame, rk: Any, cal: list[str], az: bool, u6: bool, blk_dc: list[tuple[str, str]], lo: str, hi: str) -> float:
    if not blk_dc:
        return np.nan
    bset = set(blk_dc)
    rp = base["raw_pit"]
    m_dc = pd.Series(list(zip(vdf["buy_date"].astype(str).str[:10], vdf["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
    rs = fe.run_daybyday_forward_mirror(base["assets"], vdf[~m_dc], rk, cal, base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=az, apply_u6_5ban_amt=u6, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    return fe.calc_full_d15_metrics(rs["dr"], rs["dr"], rs["c300"], rs["tdf"], rs["cal"], lo, hi)["nav_80x"]


def _strict_code_luck(ctx: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame, res: dict[str, Any]) -> dict[str, float]:
    base = ctx["base"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    out: dict[str, float] = {}
    for ep, vdf, lk, cal, az, u6, lo, hi, raw_nav in [
        ("m2", v2, res["lk2"], base["cal_h"], False, False, "2021-11-16", "2024-12-31", res["r2_80x"]),
        ("m3", v3, res["lk3"], base["cal_l"], True, True, "2025-02-13", "2026-12-03", res["r3_80x"]),
    ]:
        pos_adds = [k for k in sorted(lk["ad_list"], key=lambda x: lk["v_keys"][x][1], reverse=True) if lk["v_keys"][k][1] > 0]
        casc_dc = [(k[0], k[2]) for k in lk["cascs"]]
        top1_dc = [(k[0], k[2]) for k in pos_adds[:1]]
        top3_dc = [(k[0], k[2]) for k in pos_adds[:3]]
        out[f"{ep}_stCasc_code"] = _run_code_strip(base, vdf, rk2 if ep == "m2" else rk3, cal, az, u6, casc_dc, lo, hi) if casc_dc else raw_nav
        out[f"{ep}_stTop1_code"] = _run_code_strip(base, vdf, rk2 if ep == "m2" else rk3, cal, az, u6, top1_dc, lo, hi) if top1_dc else raw_nav
        out[f"{ep}_stTop3_code"] = _run_code_strip(base, vdf, rk2 if ep == "m2" else rk3, cal, az, u6, top3_dc, lo, hi) if top3_dc else raw_nav
        if ep == "m3":
            c26 = [(k[0], k[2]) for k in lk["cascs"] if k[0] >= "2026-01-01"]
            t26 = [(k[0], k[2]) for k in pos_adds if k[0] >= "2026-01-01"][:1]
            out["oos26_stCasc_code"] = _run_code_strip(base, vdf, rk3, cal, az, u6, c26, "2026-01-01", "2026-12-03") if c26 else res["oos26_80x"]
            out["oos26_stTop1_code"] = _run_code_strip(base, vdf, rk3, cal, az, u6, t26, "2026-01-01", "2026-12-03") if t26 else res["oos26_80x"]
    return out


def _eval_full_splits(ctx: dict[str, Any], tag: str, hooks: dict[str, Any], collect_diffs: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    r, diffs, ext = eval_s45_variant(ctx, tag, hooks, collect_diffs=collect_diffs)
    r2, r3 = ext["r2"], ext["r3"]
    m_2124 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    ext_in = {"lk2": ext["lk2"], "lk3": ext["lk3"], "r2_80x": r["m2_80x"], "r3_80x": r["m3_80x"], "oos26_80x": r["oos26_80x"]}
    sc = _strict_code_luck(ctx, ext["v2"], ext["v3"], ext_in)
    top3_m2, top3_m3 = _strip_top_k(ctx, ext["v2"], ext["v3"], ext, 3)
    row = {**r, "spB_2124_80x": m_2124["nav_80x"], "m2_stTop3_sid": top3_m2, "m3_stTop3_sid": top3_m3, **sc}
    return row, diffs, ext


def _l4_k1_hook(delta_fn: Any = None, mask_fn: Any = None, drop_mon: bool = False):
    def _fn(df: pd.DataFrame, psub: pd.DataFrame, is_live: bool, fl: set[str], orig_fn: Any) -> tuple[np.ndarray, np.ndarray]:
        km, sc = orig_fn(df, "s_20cm_l4_v11", is_live, fl)
        sc2 = sc.copy()
        if drop_mon:
            sc2 -= df["f_mon"].to_numpy(float) / SD_L4 * 10.0
        if delta_fn is not None:
            sc2 += delta_fn(psub)
        thr = 69.5 if "L4_thr695" in fl else 70.0
        sw_lim = 5.0 if "L4_sw2_eq4_pen4" in fl else 4.0
        km2 = (
            (sc2 >= thr)
            & df["open_ret"].to_numpy(float).__ge__(-0.10 - 1e-9)
            & df["open_ret"].to_numpy(float).__le__(-0.03 + 1e-9)
            & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < sw_lim)
            & (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
            & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
        )
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        return km2, sc2
    return _fn


def _eval_archc_k1(ctx: dict[str, Any], tag: str, l4_fn: Any = None, s34_delta_fn: Any = None, post_fn: Any = None,
                   b2_ref: pd.DataFrame | None = None, b3_ref: pd.DataFrame | None = None,
                   rb2_ref: dict | None = None, rb3_ref: dict | None = None) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict, dict]:
    base, pit = ctx["base"], ctx["pit"]
    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    l2 = {x["id"] for x in rules["list2_wide_fallback_pool_k1"]}
    orig_20, orig_34 = jb3._eval_leg, jb1._s34_scores
    if l4_fn is not None:
        def _20(df, sid, is_live, fl):
            if sid == "s_20cm_l4_v11":
                pa = pit["25"] if is_live else pit["21"]
                da = base["d25_80"] if is_live else base["d21_80"]
                return l4_fn(df, pa.loc[da["sid"] == sid].reset_index(drop=True), is_live, fl, orig_20)
            return orig_20(df, sid, is_live, fl)
        jb3._eval_leg = _20
    if s34_delta_fn is not None:
        jb1._s34_scores = lambda df34, fl: orig_34(df34, fl) + s34_delta_fn(pit["34"])
    try:
        v2, v3 = jwa.assemble_joint_dfs(base, l1, l2, sh_cb_mode="CB_thresh5_preW1", k_cap=1)
    finally:
        jb3._eval_leg, jb1._s34_scores = orig_20, orig_34
    if post_fn is not None:
        v2, v3 = post_fn(v2, v3)
    rp = base["raw_pit"]
    rk2, rk3 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a"), jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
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
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", "2026-12-03")
    row = {"arch": "ArchC_Full_k1", "tag": tag, "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_mdd%": m2["mdd%"],
           "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"],
           "is21_23_80x": mis["nav_80x"], "val24_25_80x": round(m24["nav_80x"] * m25["nav_80x"], 2), "y25_80x": m25["nav_80x"],
           "oos26_n": m26["n"], "oos26_80x": m26["nav_80x"], "oos26_120x": oos26_120}
    if b2_ref is not None and rb2_ref is not None and b3_ref is not None and rb3_ref is not None:
        lk2 = jwe._strip_luck_joint(base["assets"], b2_ref, rb2_ref["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
        lk3 = jwe._strip_luck_joint(base["assets"], b3_ref, rb3_ref["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
        sc = _strict_code_luck(ctx, v2, v3, {"lk2": lk2, "lk3": lk3, "r2_80x": m2["nav_80x"], "r3_80x": m3["nav_80x"], "oos26_80x": m26["nav_80x"]})
        row.update({"m2_stCasc_sid": lk2["stripCasc_80x"], "m3_stCasc_sid": lk3["stripCasc_80x"], **sc})
    return row, v2, v3, r2, r3


def _build_stage4_cases(ctx: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    cases: list[tuple[str, str, dict[str, Any]]] = [("00_List1_Narrow_BASE", "BASE", {})]
    for p in (4, 5, 6, 8, 10, 12, 15, 20, 30):
        cases.append((f"S4_L4_margin_pen{p}", "MarginRamp", _l4_mod(lambda df, _p=float(p): np.where(df["t1_margin_elig"] < 0.5, -_p, 0.0))))
    cases.append(("S4_L4_margin_hard", "MarginRamp", _l4_mod(None, lambda df: (df["t1_margin_elig"] > 0.5).to_numpy(bool))))
    for b in (4, 6, 8):
        cases.append((f"S4_L4_margin_add{b}", "MarginRamp", _l4_mod(lambda df, _b=float(b): np.where(df["t1_margin_elig"] > 0.5, _b, 0.0))))
    for n_d in (750, 900, 1000, 1100, 1250):
        cases.append((f"S4_L4_listed_gt{n_d}_pen4", "ListedSweep", _l4_mod(lambda df, _n=float(n_d): np.where(df["t1_listed_days"] > _n, -4.0, 0.0))))
    for pv in (2, 3, 5, 6):
        cases.append((f"S4_L4_listed_gt1000_pen{pv}", "ListedSweep", _l4_mod(lambda df, _pv=float(pv): np.where(df["t1_listed_days"] > 1000.0, -_pv, 0.0))))
    cases.append(("S4_ABL_L4_drop_mon_only", "MonAblation", _rep_l4("f_mon", lambda p: np.zeros(len(p)))))
    for n_d in (800, 1000, 1200):
        cases.append((f"S4_L3_L4_mon_TO_listed{n_d}", "MonAblation", _rep_l4("f_mon", lambda p, _n=float(n_d): np.where(p["t1_listed_days"] > _n, -4.0, 0.0))))
    for th in (10, 12, 15, 18, 20):
        cases.append((f"S4_S34_lasa{th}_pen5", "LasaSweep", _s34_mod(lambda p, _t=float(th): np.where(p["t1_lhb_lasa_buy_pct"] >= _t, -5.0, 0.0))))
    for pv in (3, 4, 6, 8):
        cases.append((f"S4_S34_lasa15_pen{pv}", "LasaSweep", _s34_mod(lambda p, _pv=float(pv): np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -_pv, 0.0))))
    cases += [
        ("S4_L3_S34_lh3_TO_lasa15", "L3Lasa", _rep_s34("f_T21_lh3", lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0))),
        ("S4_S34_turn18_add5", "Stage1New", _s34_mod(lambda p: np.where(p["t1_turn_pct"] >= 18.0, 5.0, 0.0))),
        ("S4_RERANK_ALL_margin", "Rerank", _rerank_hook(ctx, "t1_margin_elig", ascending=False)),
        ("S4_RERANK_ALL_lock", "Rerank", _rerank_hook(ctx, "t1_lock_top10_pct", ascending=False)),
        ("S4_RERANK_L1_ret5d", "Rerank", _rerank_hook(ctx, "t1_ret_5d", ascending=False, leg_only="s_20cm_l1_lowopen")),
        ("S4_RERANK_ALL_ret5d", "Rerank", _rerank_hook(ctx, "t1_ret_5d", ascending=False)),
        ("S4_COMBO_margin_hard_listed1000", "Combo", _l4_mod(lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0), lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool))),
        ("S4_COMBO_margin_hard_lasa15", "Combo", _merge_hooks(_l4_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)), _s34_mod(lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0)))),
        ("S4_COMBO_margin_hard_rerank", "Combo", _merge_hooks(_l4_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)), _rerank_hook(ctx, "t1_margin_elig", ascending=False))),
        ("S4_COMBO_margin_hard_monTOlisted", "Combo", _merge_hooks(_rep_l4("f_mon", lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0)), _l4_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)))),
        ("S4_COMBO_FULL_4rules", "Combo", _merge_hooks(_l4_mod(lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0), lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)), _s34_mod(lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0)), _rerank_hook(ctx, "t1_margin_elig", ascending=False))),
    ]
    # Note: fix S4_COMBO_margin_hard_monTOlisted to not overwrite "l4" key; build combined l4 hook cleanly:
    cases[-2] = ("S4_COMBO_margin_hard_monTOlisted", "Combo", {"l4": lambda df, psub, il, km, sc: (lambda km_r, sc_r: (km_r & (psub["t1_margin_elig"] > 0.5).to_numpy(bool), sc_r))(*_rep_l4("f_mon", lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0))["l4"](df, psub, il, km, sc))})
    return cases


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    cases = _build_stage4_cases(ctx)
    rows, raw_checks = [], []
    key_tags = {"S4_L4_margin_hard", "S4_L4_listed_gt1000_pen4", "S4_L3_L4_mon_TO_listed1000", "S4_S34_lasa15_pen5", "S4_COMBO_margin_hard_listed1000", "S4_COMBO_margin_hard_lasa15", "S4_COMBO_FULL_4rules"}
    for tag, grp, hooks in cases:
        r, diffs, _ = _eval_full_splits(ctx, tag, hooks, collect_diffs=(tag in key_tags))
        rows.append({"group": grp, **r})
        if tag in key_tags and diffs:
            raw_checks.extend(_verify_raw_prices(pd.DataFrame(diffs)))
        print(f"[{tag:32s}] M2={r['m2_80x']:8.2f}(stC_c {r['m2_stCasc_code']:8.2f}|stT3 {r['m2_stTop3_code']:8.2f}) M3={r['m3_80x']:9.2f}(stC_c {r['m3_stCasc_code']:9.2f}) 26={r['oos26_80x']:6.2f}(stC_c {r['oos26_stCasc_code']:6.2f}) IS={r['is21_23_80x']:6.2f} VAL={r['val24_25_80x']:6.2f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "stage4_neighborhood_and_combos.csv", index=False)
    pd.DataFrame(raw_checks).to_csv(OUT_DIR / "stage4_top_trades_raw_verify.csv", index=False)

    # ArchC_Full_k1 cross-architecture parity
    k1_rows = []
    rb, b2, b3, r2b, r3b = _eval_archc_k1(ctx, "ArchC_Full_k1_BASE")
    k1_rows.append(rb)
    print(f"[K1:{'ArchC_Full_k1_BASE':30s}] M2={rb['m2_80x']:8.2f} M3={rb['m3_80x']:9.2f} 26={rb['oos26_80x']:6.2f}", flush=True)
    k1_specs = [
        ("ArchC_L4_margin_hard", _l4_k1_hook(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)), None, None),
        ("ArchC_L4_margin_pen15", _l4_k1_hook(lambda p: np.where(p["t1_margin_elig"] < 0.5, -15.0, 0.0)), None, None),
        ("ArchC_L4_listed1000_pen4", _l4_k1_hook(lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0)), None, None),
        ("ArchC_L3_mon_TO_listed1000", _l4_k1_hook(lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0), drop_mon=True), None, None),
        ("ArchC_S34_lasa15_pen5", None, lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0), None),
        ("ArchC_RERANK_margin", None, None, _rerank_hook(ctx, "t1_margin_elig", ascending=False)["post_pool"]),
        ("ArchC_COMBO_margin_listed1000", _l4_k1_hook(lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0), lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)), None, None),
        ("ArchC_COMBO_margin_lasa_rerank", _l4_k1_hook(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)), lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0), _rerank_hook(ctx, "t1_margin_elig", ascending=False)["post_pool"]),
    ]
    for nm, l4f, s34f, pf in k1_specs:
        rk1, *_ = _eval_archc_k1(ctx, nm, l4f, s34f, pf, b2, b3, r2b, r3b)
        k1_rows.append(rk1)
        print(f"[K1:{nm:30s}] M2={rk1['m2_80x']:8.2f}(stC_c {rk1.get('m2_stCasc_code', np.nan):8.2f}) M3={rk1['m3_80x']:9.2f}(stC_c {rk1.get('m3_stCasc_code', np.nan):9.2f}) 26={rk1['oos26_80x']:6.2f}", flush=True)
    pd.DataFrame(k1_rows).to_csv(OUT_DIR / "stage4_archc_k1_parity.csv", index=False)
    print(f"[Step 4 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
