#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
tribunal_merged.py — Step 3B: Merged 7-Strategy V25.0 Single-Slot Portfolio Showdown
(`Orig_V25_7Strat` vs `PostRedLight_7Strat` vs `Purged_NoToxic_V25` vs `Slim_EqualWt_V25` vs `Hybrid_BestOfEach_V25`)
+ `M0_Ref_8Strat_PreSurg` Parity Check + 30bps/80bps+swap30 + True-Future + CSI300 + Truncation Drift + 20k Monte Carlo.

Zero yfinance (D12). Read-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

TRIB_DIR = Path(__file__).resolve().parent
REBUILD_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v25_redlight_rebuild_20261203")
V25_MIRROR_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v25_score_priority_forward_mirror_20261203")
TEN_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk")
for _p in (TRIB_DIR, REBUILD_DIR, V25_MIRROR_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import stage2_sorting_experiments as s2_v25  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import tribunal_adapters_b as tb  # noqa: E402
import tribunal_engine as te  # noqa: E402
import tribunal_lib as tl  # noqa: E402


def _assign_s2c_tier(st: str, sc_series: pd.Series, is_slim: bool = False) -> list[str]:
    vals = sc_series.to_numpy(float)
    if st == "20cm":
        return ["20cm_S(>=82)"] * len(vals)
    if st == "3to4":
        cut = float(np.max(vals)) if (is_slim and len(vals) > 0) else 102.0
        return ["3to4_S(>=102)" if v >= cut else "3to4_A(90-101)" for v in vals]
    if st == "high":
        cut = float(np.max(vals)) if (is_slim and len(vals) > 0) else 96.0
        return ["high_S(>=96)" if v >= cut else "high_A(88-95)" for v in vals]
    if st == "2to3":
        return ["2to3_S(>=96)" if (not is_slim and v >= 96.0) else "2to3_A(90-95)" for v in vals]
    if st == "1to2":
        if is_slim:
            return ["1to2_A(304.8-339.9)"] * len(vals)
        return ["1to2_S(>=340)" if v >= 340.0 else ("1to2_A(304.8-339.9)" if v >= 304.8 else "1to2_FB(295-304.7)") for v in vals]
    return [st] * len(vals)


def _norm_mtm_json(val: Any, cal_ref: list[str]) -> str:
    if isinstance(val, str):
        segs = json.loads(val) if val.strip().startswith("[") else []
    else:
        segs = list(val or ())
    out = []
    n_c = len(cal_ref)
    for d_s, m in segs:
        if isinstance(d_s, (int, np.integer)) or (isinstance(d_s, str) and d_s.isdigit()):
            idx = int(d_s)
            if 0 <= idx < n_c:
                out.append([cal_ref[idx], float(m)])
        else:
            out.append([str(d_s)[:10], float(m)])
    return json.dumps(out)


def _prep_slot_override(df_sl: pd.DataFrame, st: str, fm: str, cal_ref: list[str], is_slim: bool = False) -> pd.DataFrame:
    bd_s = df_sl["buy_date"].astype(str).str[:10]
    df = df_sl[(bd_s >= cal_ref[0]) & (bd_s <= cal_ref[-1])].copy()
    if df.empty:
        return df
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["code6"] = df["c6"].astype(str).str.zfill(6) if "c6" in df.columns else df["code6"].astype(str).str.zfill(6)
    df["strategy"] = st
    df["is_untrig"] = False
    if "buy_hhmm" not in df.columns:
        df["buy_hhmm"] = 925
    if "exit_hhmm" not in df.columns:
        df["exit_hhmm"] = 1500
    if "name" not in df.columns:
        df["name"] = df["code6"]
    df["tier"] = _assign_s2c_tier(st, df["score"], is_slim=is_slim)
    rc = "net_ret_030" if fm == "030" else "net_ret_080"
    mc = "mtm_030" if fm == "030" else "mtm_080"
    if rc in df.columns:
        df["net_ret"] = df[rc].astype(float)
    if mc in df.columns:
        df["mtm_pairs_json"] = [_norm_mtm_json(v, cal_ref) for v in df[mc]]
    return df


def _build_custom_vp(
    ctx: dict[str, Any], vp_base: dict[str, Any], keep_strats: set[str],
    overrides: dict[str, dict[str, pd.DataFrame]], keep_ut_for: set[str],
    ep45_ov: dict[str, pd.DataFrame] | None = None,
    fg_ov: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    out = {"cal_5y": vp_base["cal_5y"], "pools_by_fee": {}}
    for fm in ("030", "080"):
        blk = vp_base["pools_by_fee"][fm]
        p6 = blk["pool6"][blk["pool6"]["strategy"].isin(keep_strats)].copy()
        ut = blk["ut_df"][blk["ut_df"]["strategy"].isin(keep_ut_for)].copy()
        ep = blk["ep45"].copy() if "4to5" in keep_strats else blk["ep45"].iloc[0:0].copy()
        fg = blk["fangong"].copy() if "jiushi" in keep_strats else blk["fangong"].iloc[0:0].copy()

        need_cols = list(p6.columns)
        for st, ov_d in overrides.items():
            if st not in keep_strats:
                continue
            p6 = p6[p6["strategy"] != st].copy()
            df_ov = ov_d[fm].copy()
            for c in need_cols:
                if c not in df_ov.columns:
                    df_ov[c] = ""
            if not df_ov.empty:
                p6 = pd.concat([p6, df_ov[need_cols]], ignore_index=True)

        if ep45_ov is not None and "4to5" in keep_strats:
            ep = ep45_ov[fm].copy()
        if fg_ov is not None and "jiushi" in keep_strats:
            fg = fg_ov[fm].copy()
        out["pools_by_fee"][fm] = {"pool6": p6, "ut_df": ut, "ep45": ep, "fangong": fg}
    return out


def _strat_ov_pair(show_res: dict[str, Any], sk: str, vkey: str, ctx: dict[str, Any], is_tr: bool = False) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame] | None]:
    """Return (pool_override_030_080, tf_records_override_or_None)."""
    vr = show_res[sk][vkey]
    is_sl = ("Slim" in vkey) or ("Lite" in vkey)
    cal_ref = ctx["ra_tr"]["cal_5y"] if is_tr else ctx["ra_full"]["cal_5y"]
    if is_tr:
        sl_tr = vr["_slot_tr"].copy()
        if "net_ret_080" not in sl_tr.columns:
            sl_tr["net_ret_080"] = sl_tr["net_ret_030"]
        if "mtm_080" not in sl_tr.columns:
            sl_tr["mtm_080"] = sl_tr["mtm_030"]
        df30 = _prep_slot_override(sl_tr, sk, "030", cal_ref, is_slim=is_sl)
        return {"030": df30, "080": df30}, None
    sl_f = vr["_slot_df"].copy()
    df30 = _prep_slot_override(sl_f, sk, "030", cal_ref, is_slim=is_sl)
    df80 = _prep_slot_override(sl_f, sk, "080", cal_ref, is_slim=is_sl)
    return {"030": df30, "080": df80}, None


def _ep45_ov_pair(show_res: dict[str, Any], vkey: str, ctx: dict[str, Any], is_tr: bool = False) -> dict[str, pd.DataFrame]:
    vr = show_res["4to5"][vkey]
    cal_ref = ctx["ra_tr"]["cal_5y"] if is_tr else ctx["ra_full"]["cal_5y"]
    df_p = (vr["_slot_tr"] if is_tr else vr["_pool_df"]).copy()
    bd_p = df_p["buy_date"].astype(str).str[:10]
    df_p = df_p[(bd_p >= cal_ref[0]) & (bd_p <= cal_ref[-1])].copy()
    out = {}
    for fm in ("030", "080"):
        rc = "net_ret_030" if fm == "030" else "net_ret_080"
        mc = "mtm_030" if fm == "030" else "mtm_080"
        d = df_p.copy()
        d["code6"] = d["c6"].astype(str).str.zfill(6)
        if "name" not in d.columns:
            d["name"] = d["code6"]
        d["strategy"] = "4to5"
        d["tier"] = "4to5"
        d["buy_hhmm"] = 925
        if "exit_hhmm" not in d.columns:
            d["exit_hhmm"] = 1500
        d["net_ret"] = d[rc].astype(float) if rc in d.columns else d["net_ret_030"].astype(float)
        src_m = d[mc] if mc in d.columns else d["mtm_030"]
        d["mtm_pairs_json"] = [_norm_mtm_json(v, cal_ref) for v in src_m]
        d["is_untrig"] = False
        cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strategy", "tier", "score", "net_ret", "is_untrig", "mtm_pairs_json"]
        out[fm] = d[[c for c in cols if c in d.columns]]
    return out


def _fg_ov_pair(ctx: dict[str, Any], show_res: dict[str, Any], vkey: str, df_trib: pd.DataFrame, is_tr: bool = False) -> dict[str, pd.DataFrame]:
    """Simulate exact Fangong Top-3 wave DataFrames with legs_json & mtm_pairs_json for V25.0."""
    b = ctx["bundles"]["fangong"]
    df_fg = (b["trunc"] if is_tr else b["full"]).copy()
    c_use = (ctx["ra_tr"] if is_tr else ctx["ra_full"])["c_assets_aug"]
    cat_map = {fid: (col, kind) for fid, col, kind, _, _ in tl.CATALOG_FANGONG}
    if vkey == "Orig":
        sc = df_fg["score_v25"].to_numpy(float)
    elif vkey == "Purged_NoToxic":
        c_fids = set(show_res["fangong"]["bucket_c_dropped"])
        c_cols = [cat_map[f][0] for f in c_fids if f in cat_map]
        sc = df_fg["score_v25"].to_numpy(float) - (df_fg[c_cols].sum(axis=1).to_numpy(float) if c_cols else 0.0)
    else:
        feats = show_res["fangong"]["Slim_EqualWt"]["slim_features"]
        cols_s = [tl._split_high_low_masks(df_fg[cat_map[f][0]].to_numpy(float), cat_map[f][1])[0].astype(float) for f in feats]
        sc = np.column_stack(cols_s).sum(axis=1)
    max_dt = "2024-12-31" if is_tr else "2026-11-16"
    return {
        "030": tb.sim_fangong_waves_from_scores(df_fg, sc, c_use, fee_rt=0.0030, max_dt=max_dt),
        "080": tb.sim_fangong_waves_from_scores(df_fg, sc, c_use, fee_rt=0.0080, max_dt=max_dt),
    }


def _tf_records_for_20_45(show_res: dict[str, Any], sk: str, vkey: str, fee_k: str) -> list[dict[str, Any]]:
    df = show_res[sk][vkey]["_slot_df"]
    sub = df[df["buy_date"].astype(str).str[:10] >= "2026-11-12"].copy()
    recs = []
    rc = "net_ret_030" if fee_k == "030" else "net_ret_080"
    mc = "mtm_030" if fee_k == "030" else "mtm_080"
    for r in sub.to_dict("records"):
        bd, ed = str(r["buy_date"])[:10], str(r["exit_date"])[:10]
        recs.append({
            "buy_date": bd, "buy_hhmm": 925, "exit_date": ed, "exit_hhmm": int(r.get("exit_hhmm", 1500)),
            "code6": str(r["c6"]).zfill(6), "name": str(r.get("name", r["c6"])), "strategy": sk,
            "tier": "20cm_S(>=82)" if sk == "20cm" else "4to5", "score": float(r["score"]),
            "net_ret": float(r[rc]), "mtm_pairs_json": r[mc],
            "is_untrig": False, "is_open_mtm": (ed == "2026-12-03"),
        })
    return recs


def _composite_mc_20k(tdf: pd.DataFrame, ctx: dict[str, Any], lo: str, hi: str, seed: int) -> dict[str, Any]:
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)].copy()
    if len(sub) < 2:
        return {"n": len(sub), "insufficient": True}
    mc_raw = ctx["P"]["mc_raw"]["mc_by_strat"]
    lu1, lu5 = ctx["P"]["mc_raw"]["o2t1c_lu"], ctx["P"]["mc_raw"]["o2t5c_lu"]
    rets = sub["net_ret"].to_numpy(float)
    dts = sub["buy_date"].astype(str).str[:10].tolist()
    sel_vals, by_dts, fallbacks = [], [], []
    for r in sub.itertuples(index=False):
        st = "fangong" if r.strategy == "jiushi" else str(r.strategy)
        if st not in mc_raw:
            st = "20cm"
        bd = str(r.buy_date)[:10]
        c6s = str(r.code6).split("|")
        if st == "fangong":
            sv = float(np.mean([lu5.get((bd, c), float(r.net_ret)) for c in c6s]))
        else:
            sv = float(lu1.get((bd, c6s[0]), float(r.net_ret)))
        sel_vals.append(sv)
        by_dts.append(mc_raw[st]["by_dt"])
        fallbacks.append(mc_raw[st]["all"])
    return tl.run_mc_20k_suite(rets, dts, np.array(sel_vals, float), by_dts, fallbacks, n_draws=20000, seed=seed)


def run_step3b_merged_v25(ctx: dict[str, Any], show_res: dict[str, Any], df_trib: pd.DataFrame) -> dict[str, Any]:
    """Build & compare M0_Ref + Orig_V25_7Strat + PostRedLight_7Strat + Purged_NoToxic_V25 + Slim_EqualWt_V25 + Hybrid_V25."""
    ra_f, ra_tr = ctx["ra_full"], ctx["ra_tr"]
    vp_f, vp_tr = ra_f["vp_v232"], ra_tr["vp_v232"]
    cal_5y, cal_tr = ra_f["cal_5y"], ra_tr["cal_5y"]
    cal_arr_5y = np.array(cal_5y, dtype="<U10")
    c300, c1k = ra_f["c300_ret"], ra_f["c1k_ret"]
    px_f, px_tr = ra_f["c_assets_aug"]["px"], ra_tr["c_assets_aug"]["px"]
    csi_map = ctx["P"]["csi300_map"]

    ALL8 = {"3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"}
    ACTIVE7 = {"3to4", "high", "2to3", "1to2", "20cm", "4to5", "jiushi"}
    STRAT7_KEYS = ("1to2", "2to3", "3to4", "4to5", "high", "20cm", "fangong")

    # Determine Hybrid choice strictly from IS/OOS verdicts (keep Orig unless Purged/Slim genuinely passed!)
    hyb_map = {}
    for sk in STRAT7_KEYS:
        v = show_res[sk]["verdict"]
        if sk == "20cm":
            hyb_map[sk] = "Lite_Pure5F_Simple2"
        elif v == "SLIM_PASS":
            hyb_map[sk] = "Slim_EqualWt"
        elif v == "PURGE_TOXIC":
            hyb_map[sk] = "Purged_NoToxic"
        else:
            hyb_map[sk] = "Orig"

    port_specs = [
        ("M0_Ref_8Strat_PreSurg", ALL8, None, "M0_PreSurg", 330, 43),
        ("Orig_V25_7Strat_20Orig", ACTIVE7, {sk: "Orig" for sk in STRAT7_KEYS}, "7S_Orig", 298, 38),
        ("PostRedLight_7Strat_20Lite", ACTIVE7, {**{sk: "Orig" for sk in STRAT7_KEYS}, "20cm": "Lite_Pure5F_Simple2"}, "7S_Lite", 249, 10),
        ("Hybrid_6Orig_20Purged", ACTIVE7, {**{sk: "Orig" for sk in STRAT7_KEYS}, "20cm": "Purged_NoToxic"}, "7S_20P", 296, 38),
        ("ZeroML_All7_Hybrid", ACTIVE7, {**{sk: "Orig" for sk in STRAT7_KEYS}, "2to3": "NoML_Base90", "20cm": "Lite_Pure5F_Simple2"}, "7S_0ML", 238, 0),
        ("Purged_NoToxic_V25", ACTIVE7, {sk: "Purged_NoToxic" for sk in STRAT7_KEYS}, "7S_Purged", 0, 38),
        ("Slim_EqualWt_V25", ACTIVE7, {sk: "Slim_EqualWt" for sk in STRAT7_KEYS}, "7S_Slim", 0, 0),
        ("Hybrid_BestOfEach_V25", ACTIVE7, hyb_map, "7S_Hybrid", 0, 0),
    ]

    merged_out = {}
    ref_dr_5y_030 = ref_dr_5y_080 = ref_dr_1203_030 = ref_dr_1203_080 = None
    print("\n================ MERGED V25.0 (ALL 7 STRATEGIES) SHOWDOWN ================", flush=True)

    for pname, keep_s, v_map, tag, dof_est, ml_est in port_specs:
        if v_map is None:
            vp_m, vp_m_tr = vp_f, vp_tr
            tot_dof, tot_ml = dof_est, ml_est
        else:
            ov_f, ov_tr, keep_ut = {}, {}, set()
            ep45_f = ep45_tr = fg_f = fg_tr = None
            tot_dof, tot_ml = 0, 0
            for sk_m in ("1to2", "2to3", "3to4", "high", "20cm"):
                vk = v_map[sk_m]
                vr = show_res[sk_m][vk]
                tot_dof += vr["dof"]; tot_ml += vr["ml_rules"]
                if vk == "Orig" and sk_m != "3to4":
                    if sk_m in ("1to2", "high"):
                        keep_ut.add(sk_m)
                else:
                    if sk_m == "3to4" and vk == "Orig":
                        keep_ut.add("3to4")
                    ov_f[sk_m], _ = _strat_ov_pair(show_res, sk_m, vk, ctx, is_tr=False)
                    ov_tr[sk_m], _ = _strat_ov_pair(show_res, sk_m, vk, ctx, is_tr=True)
            # 4to5
            vk45 = v_map["4to5"]
            tot_dof += show_res["4to5"][vk45]["dof"]; tot_ml += show_res["4to5"][vk45]["ml_rules"]
            if vk45 != "Orig":
                ep45_f = _ep45_ov_pair(show_res, vk45, ctx, is_tr=False)
                ep45_tr = _ep45_ov_pair(show_res, vk45, ctx, is_tr=True)
            # fangong (jiushi)
            vkfg = v_map["fangong"]
            tot_dof += show_res["fangong"][vkfg]["dof"]; tot_ml += show_res["fangong"][vkfg]["ml_rules"]
            if vkfg != "Orig":
                fg_f = _fg_ov_pair(ctx, show_res, vkfg, df_trib, is_tr=False)
                fg_tr = _fg_ov_pair(ctx, show_res, vkfg, df_trib, is_tr=True)

            vp_m = _build_custom_vp(ctx, vp_f, keep_s, ov_f, keep_ut, ep45_ov=ep45_f, fg_ov=fg_f)
            vp_m_tr = _build_custom_vp(ctx, vp_tr, keep_s, ov_tr, keep_ut, ep45_ov=ep45_tr, fg_ov=fg_tr)

        sr_030 = s2_v25.run_sorted_single_slot(cal_5y, px_f, vp_m, rank_fn=s2_v25.v232_native_key, fee_mode="030", preempt_extra_bps=0.0)
        sr_080 = s2_v25.run_sorted_single_slot(cal_5y, px_f, vp_m, rank_fn=s2_v25.v232_native_key, fee_mode="080", preempt_extra_bps=30.0)
        sr_tr = s2_v25.run_sorted_single_slot(cal_tr, px_tr, vp_m_tr, rank_fn=s2_v25.v232_native_key, fee_mode="030", preempt_extra_bps=0.0)

        if pname == "M0_Ref_8Strat_PreSurg":
            nav0 = float(np.prod(1.0 + sr_030["dr"]))
            assert abs(nav0 - 16931522189.2312) / 16931522189.2312 < 1e-8, f"M0 parity drift: {nav0}"
            ref_dr_5y_030, ref_dr_5y_080 = sr_030["dr"], sr_080["dr"]
            print(f"  [PARITY PASS] M0_Ref_8Strat_PreSurg NAV={nav0:,.4f} (n={len(sr_030['trades_df'])})", flush=True)

        safe_i = cal_tr.index("2024-12-16")
        drift = float(np.max(np.abs(sr_030["dr"][:safe_i + 1] - sr_tr["dr"][:safe_i + 1])))
        assert drift == 0.0, f"{pname} drift={drift}"

        # True-Future continuation
        def _mk_tf_list(fee_k: str) -> list[dict]:
            tb_d = ctx["tf_base_030"] if fee_k == "030" else ctx["tf_base_080"]
            recs = []
            for sk_t in keep_s:
                if sk_t == "20cm" and v_map is not None:
                    recs.extend(_tf_records_for_20_45(show_res, "20cm", v_map["20cm"], fee_k))
                elif sk_t == "4to5" and v_map is not None:
                    recs.extend(_tf_records_for_20_45(show_res, "4to5", v_map["4to5"], fee_k))
                else:
                    recs.extend(tb_d.get(sk_t, []))
            return recs

        tf_30 = s4.run_tf_continuation(sr_030, _mk_tf_list("030"), ctx["tf_data"], fee_rt=0.0030, preempt_extra_bps=0.0)
        tf_80 = s4.run_tf_continuation(sr_080, _mk_tf_list("080"), ctx["tf_data"], fee_rt=0.0080, preempt_extra_bps=30.0)
        u_30 = s4.eval_unified_to_1203(sr_030, tf_30, cal_5y, c300, c1k, csi_map, dr_ref_to_1203=ref_dr_1203_030)
        u_80 = s4.eval_unified_to_1203(sr_080, tf_80, cal_5y, c300, c1k, csi_map, dr_ref_to_1203=ref_dr_1203_080)
        if pname == "M0_Ref_8Strat_PreSurg":
            ref_dr_1203_030, ref_dr_1203_080 = u_30["dr"], u_80["dr"]

        # 5Y windows & 20,000-Draw Monte Carlo
        wins = [("FULL_5Y", "2021-11-16", "2026-11-16", False), ("IS_21_24", "2021-11-16", "2024-12-31", False),
                ("OOS_25_26", "2025-01-01", "2026-11-16", False), ("VAULT", "2025-07-01", "2026-11-16", False),
                ("Y2026", "2026-01-01", "2026-11-16", False), ("Q4_PRE", "2026-10-01", "2026-11-16", False)]
        w30, w80 = {}, {}
        for wn, lo, hi, ex9 in wins:
            w30[wn] = met.eval_window_metrics(sr_030["dr"], cal_arr_5y, c300, c1k, sr_030["trades_df"], lo, hi, ex924=ex9, dr_v23=ref_dr_5y_030, hold_mask=sr_030["hold_mask"], trade_segs=sr_030["trade_segs"])
            w80[wn] = met.eval_window_metrics(sr_080["dr"], cal_arr_5y, c300, c1k, sr_080["trades_df"], lo, hi, ex924=ex9, dr_v23=ref_dr_5y_080, hold_mask=sr_080["hold_mask"], trade_segs=sr_080["trade_segs"])

        mc_5y = _composite_mc_20k(sr_030["trades_df"], ctx, "2021-11-16", "2026-11-16", seed=20261203)
        mc_oo = _composite_mc_20k(sr_030["trades_df"], ctx, "2025-01-01", "2026-11-16", seed=20261204)

        f5, oo, va = w30["FULL_5Y"], w30["OOS_25_26"], w30["VAULT"]
        tfw = u_30["windows"]["E4_TRUE_FUT"]
        print(
            f"  {pname:27s} | DOF={tot_dof:3d}(ML={tot_ml:2d}) | 30bps: 5Y={f5['nav']:>14,.0f}x(ex3={f5['ex3_mult']:,.1f}x,Sh={f5['sharpe']},MDD={f5['mdd_pct']}%) | "
            f"OOS={oo['nav']:>8,.1f}x(n={oo['n']},c3x={oo['excess_csi300_pp']:+.0f}pp) | VLT={va['nav']:>6,.1f}x | TF={tfw['mean_pct']}(n={tfw['n']}) | "
            f"80+sw30 OOS={w80['OOS_25_26']['nav']:>7,.1f}x | MC_p={mc_oo.get('monkey_20k_sel_p')} p95CL={mc_oo.get('block3_20k_p95_consec_loss')} Dr=0.0",
            flush=True,
        )
        merged_out[pname] = {
            "total_dof": tot_dof, "ml_rules": tot_ml, "v_map": v_map or "M0",
            "truncation_drift": drift,
            "windows_030": w30, "windows_080_swap30": w80,
            "to_1203_030": u_30["windows"], "to_1203_080_swap30": u_80["windows"],
            "mc_20k_5y": mc_5y, "mc_20k_oos": mc_oo,
            "slot_counts": sr_030["trades_df"]["strategy"].value_counts().to_dict(),
        }
    return merged_out
