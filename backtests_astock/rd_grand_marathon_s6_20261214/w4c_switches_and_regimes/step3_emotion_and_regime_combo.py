#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_emotion_and_regime_combo.py — Task 2 (6 PIT emotion switches) & Task 3 (4-tier regime combo vs unified)."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _w4c_common as wc  # noqa: E402

S5_DIR = wc.SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
JW_DIR = wc.SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
WAVE5B = wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
LINE23 = wc.SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
for _p in (wc.W3_DIR, wc.TRACK4, S5_DIR / "tier3", S5_DIR / "regime_prio", JW_DIR, WAVE5B, LINE23):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
from s5_tier2_uncond_yield_engine import (  # noqa: E402
    compute_window_metrics,
    count_s5_drops,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)


def _strip_casc_tier2(
    assets: dict, full_main: pd.DataFrame, base_tdf: pd.DataFrame, aug_tdf: pd.DataFrame,
    t2_df: pd.DataFrame | None, stk_map: dict, rank_fn: Callable, cal: list[str],
    prev_all: dict[str, str], hs300_map: dict[str, float], zdjk_fn: Any,
    apply_u1: bool, mkt_amt_t: dict[str, float], ice_3d_max: dict[str, int],
    fee_bps: float = 120.0, preempt_bps: float = 30.0, yield_mode: str = "plan_A",
) -> float:
    """De-cascade luck: keep only common S5 trades + genuine Tier-2/added trades (replay without cascade-added S5 trades)."""
    if aug_tdf.empty:
        return 1.0
    b_keys = set(zip(base_tdf["buy_date"].astype(str), base_tdf["code6"].astype(str).str.zfill(6))) if not base_tdf.empty else set()
    a_s5 = aug_tdf[~aug_tdf["is_tier2"].fillna(False)] if "is_tier2" in aug_tdf.columns else aug_tdf
    a_keys = set(zip(a_s5["buy_date"].astype(str), a_s5["code6"].astype(str).str.zfill(6))) if not a_s5.empty else set()
    casc_keys = a_keys - b_keys
    if not casc_keys:
        return float(np.prod(1.0 + run_s5_tier2_forward_mirror(
            assets, full_main, t2_df, stk_map, rank_fn, cal, prev_all, hs300_map,
            fee_bps=fee_bps, preempt_bps=preempt_bps, yield_mode=yield_mode,
            zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_u1, apply_u6_5ban_amt=False,
            mkt_amt_map=mkt_amt_t, ice_3d_map=ice_3d_max,
        )["dr"]))
    m_keep = ~full_main.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in casc_keys, axis=1)
    r_sc = run_s5_tier2_forward_mirror(
        assets, full_main.loc[m_keep].copy(), t2_df, stk_map, rank_fn, cal, prev_all, hs300_map,
        fee_bps=fee_bps, preempt_bps=preempt_bps, yield_mode=yield_mode,
        zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_u1, apply_u6_5ban_amt=False,
        mkt_amt_map=mkt_amt_t, ice_3d_map=ice_3d_max,
    )
    return float(np.prod(1.0 + r_sc["dr"]))


def _eval_full_variant(
    ctx: dict[str, Any], base_ref: dict[float, dict[str, Any]], stk_map: dict[str, Any],
    v2_df: pd.DataFrame, v3_df: pd.DataFrame, t2_df: pd.DataFrame | None,
    rk2: Callable, rk3: Callable, group: str, tag: str, yield_mode: str = "plan_A",
    compute_stC: bool = False,
) -> dict[str, Any]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    hi_l = cache["cal_l"][-1]
    res_f = {}
    for fb in (120.0, 150.0):
        r2 = run_s5_tier2_forward_mirror(
            base["assets"], v2_df, t2_df, stk_map, rk2, cache["cal_h"], prev_all, rp["hs300_map"],
            fee_bps=fb, preempt_bps=30.0, yield_mode=yield_mode, ice_3d_map=rp["ice_3d_max"],
        )
        r3 = run_s5_tier2_forward_mirror(
            base["assets"], v3_df, t2_df, stk_map, rk3, cache["cal_l"], prev_all, rp["hs300_map"],
            fee_bps=fb, preempt_bps=30.0, yield_mode=yield_mode, zdjk_fn=base["zdjk_fn"],
            apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
        )
        res_f[fb] = (r2, r3)

    r2_120, r3_120 = res_f[120.0]
    r2_150, r3_150 = res_f[150.0]
    d2, c2 = count_s5_drops(base_ref[120.0]["r2"]["tdf"], r2_120["tdf"])
    d3, c3 = count_s5_drops(base_ref[120.0]["r3"]["tdf"], r3_120["tdf"])

    m_p1a = compute_window_metrics(r2_120, "2021-11-16", "2024-09-23")
    m_m2 = compute_window_metrics(r2_120, "2021-11-16", "2024-12-31")
    m_p2 = compute_window_metrics(r3_120, "2025-02-13", "2025-12-31")
    m_p3 = compute_window_metrics(r3_120, "2026-01-01", hi_l)
    m_26h2 = compute_window_metrics(r3_120, "2026-07-01", hi_l)
    m_m3 = compute_window_metrics(r3_120, "2025-02-13", hi_l)
    m_m3_150 = compute_window_metrics(r3_150, "2025-02-13", hi_l)

    stC_m2, stC_m3 = np.nan, np.nan
    if compute_stC:
        stC_m2 = round(_strip_casc_tier2(
            base["assets"], v2_df, base_ref[120.0]["r2"]["tdf"], r2_120["tdf"], t2_df, stk_map,
            rk2, cache["cal_h"], prev_all, rp["hs300_map"], base["zdjk_fn"], False, rp["mkt_amt_t"], rp["ice_3d_max"], 120.0, 30.0, yield_mode,
        ), 2)
        stC_m3 = round(_strip_casc_tier2(
            base["assets"], v3_df, base_ref[120.0]["r3"]["tdf"], r3_120["tdf"], t2_df, stk_map,
            rk3, cache["cal_l"], prev_all, rp["hs300_map"], base["zdjk_fn"], True, rp["mkt_amt_t"], rp["ice_3d_max"], 120.0, 30.0, yield_mode,
        ), 2)

    return {
        "group": group, "tag": tag, "yield_mode": yield_mode,
        "P1a_120x": m_p1a["nav"], "M2_n": m_m2["n_tot"], "M2_t2": m_m2["n_t2"], "M2_120x": m_m2["nav"],
        "M2_mdd120": m_m2["mdd%"], "M2_stC120": stC_m2, "M2_drop": d2, "M2_casc": c2,
        "P2_2025_120x": m_p2["nav"], "P3_2026_120x": m_p3["nav"], "P3_mdd120": m_p3["mdd%"],
        "H2_26_120x": m_26h2["nav"],
        "M3_n": m_m3["n_tot"], "M3_t2": m_m3["n_t2"], "M3_t2_wr%": m_m3["t2_wr%"], "M3_y_n": m_m3["t2_yield_n"],
        "M3_120x": m_m3["nav"], "M3_ex300_120x": m_m3["ex300_x"],
        "M3_mdd120": m_m3["mdd%"], "M3_ex1_120x": m_m3["nav_exTop1"], "M3_ex3_120x": m_m3["nav_exTop3"],
        "M3_stC120": stC_m3, "M3_drop": d3, "M3_casc": c3,
        "M3_150x": m_m3_150["nav"], "M3_mdd150": m_m3_150["mdd%"],
    }


def _build_emotion_predicates() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]]:
    # Returns (dim, label, DROP_MASK_FN) where True = VETO / DROP trade on buy_date (strict T-1)
    return [
        ("01_PROMO", "PROMO_LT15_VETO", lambda d: d["promo_rate_t1"] < 15.0),
        ("01_PROMO", "PROMO_LT20_VETO", lambda d: d["promo_rate_t1"] < 20.0),
        ("01_PROMO", "PROMO_LT25_VETO", lambda d: d["promo_rate_t1"] < 25.0),
        ("01_PROMO", "PROMOLB_LT20_VETO", lambda d: d["promo_lb_rate_t1"] < 20.0),
        ("01_PROMO", "PROMOLB_LT25_VETO", lambda d: d["promo_lb_rate_t1"] < 25.0),
        ("01_PROMO", "PROMO_GE35_VETO", lambda d: d["promo_rate_t1"] >= 35.0),
        ("02_DT_CNT", "DT_GE10_VETO", lambda d: d["dt_cnt_t1"] >= 10),
        ("02_DT_CNT", "DT_GE25_VETO", lambda d: d["dt_cnt_t1"] >= 25),
        ("02_DT_CNT", "DT_GE40_VETO", lambda d: d["dt_cnt_t1"] >= 40),
        ("02_DT_CNT", "DT_LT10_VETO", lambda d: d["dt_cnt_t1"] < 10),
        ("03_ZT_CNT", "ZT_LT35_VETO", lambda d: d["zt_cnt_t1"] < 35),
        ("03_ZT_CNT", "ZT_GE100_VETO", lambda d: d["zt_cnt_t1"] >= 100),
        ("03_ZT_CNT", "ZT_OUT_35_100_VETO", lambda d: (d["zt_cnt_t1"] < 35) | (d["zt_cnt_t1"] >= 100)),
        ("04_MAX_STK", "STK_LE3_VETO", lambda d: d["max_streak_10cm_t1"] <= 3),
        ("04_MAX_STK", "STK_GE6_VETO", lambda d: d["max_streak_10cm_t1"] >= 6),
        ("04_MAX_STK", "STK_OUT_4_5_VETO", lambda d: (d["max_streak_10cm_t1"] <= 3) | (d["max_streak_10cm_t1"] >= 6)),
        ("05_ICE_3D", "ICE3D_GE1_VETO", lambda d: d["ice_3d_max_t1"] >= 1),
        ("05_ICE_3D", "ICE3D_GE2_VETO", lambda d: d["ice_3d_max_t1"] >= 2),
        ("05_ICE_3D", "ICE3D_GE3_VETO", lambda d: d["ice_3d_max_t1"] >= 3),
        ("05_ICE_3D", "ICESTK_GE2_VETO", lambda d: d["ice_streak_t1"] >= 2),
        ("05_ICE_3D", "ICESTK_GE3_VETO", lambda d: d["ice_streak_t1"] >= 3),
        ("06_ADV_PCT", "ADV_LT25_VETO", lambda d: d["adv_pct_t1"] < 25.0),
        ("06_ADV_PCT", "ADV_GE75_VETO", lambda d: d["adv_pct_t1"] >= 75.0),
        ("06_ADV_PCT", "ADV_OUT_25_75_VETO", lambda d: (d["adv_pct_t1"] < 25.0) | (d["adv_pct_t1"] >= 75.0)),
    ]


def _filter_emo(df: pd.DataFrame, emo_map: dict[str, dict], pred: Callable[[pd.DataFrame], pd.Series]) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    d = df.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    ed = pd.DataFrame([emo_map.get(bd, {}) for bd in d["buy_date"]], index=d.index)
    for col in ed.columns:
        if col not in d.columns:
            d[col] = ed[col]
    drop_m = pred(d).fillna(False).to_numpy(bool)
    return df.loc[~drop_m].copy().reset_index(drop=True)


def _pm_ov(ov: dict[str, float]) -> dict[str, float]:
    d = dict(rpc.S45_PRIO_DEFAULT)
    d.update(ov)
    return d


def _sp_ov(a: float, b: float, c: float) -> dict[str, float]:
    return {"s_20cm_l4_v11": a, "s_20cm_l2_inst": b, "s_20cm_l1_lowopen": c}


def _drop_by_bucket_sid(df: pd.DataFrame, emo_map: dict[str, dict], rules: list[tuple[float, float, set[str]]]) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    keep = np.ones(len(df), dtype=bool)
    bds = df["buy_date"].astype(str).str[:10].to_numpy()
    sids = df["sid"].astype(str).to_numpy()
    for i in range(len(df)):
        amt = float(emo_map.get(bds[i], {}).get("mkt_amt_t1_T", np.nan))
        if not np.isfinite(amt):
            continue
        for lo, hi, ban_sids in rules:
            if lo <= amt < hi and sids[i] in ban_sids:
                keep[i] = False
                break
    return df.loc[keep].copy().reset_index(drop=True)


def _compute_all17_spearman(s5_pool: pd.DataFrame, v3_nosw_pool: pd.DataFrame, emo_map: dict[str, dict]) -> pd.DataFrame:
    comb = pd.concat([
        s5_pool[~s5_pool["is_untrig"].fillna(False)][["buy_date", "sid", "net_ret"]],
        v3_nosw_pool[["buy_date", "sid", "net_ret"]],
    ], ignore_index=True)
    comb["buy_date"] = comb["buy_date"].astype(str).str[:10]
    comb["amt"] = [float(emo_map.get(bd, {}).get("mkt_amt_t1_T", np.nan)) for bd in comb["buy_date"]]
    b4 = [("B1_lt1.3T", -1e9, 1.3), ("B2_1.3_1.7T", 1.3, 1.7), ("B3_1.7_2.0T", 1.7, 2.0), ("B4_ge2.0T", 2.0, 1e9)]
    rows = []
    for bnm, lo, hi in b4:
        sub = comb[(comb["amt"] >= lo) & (comb["amt"] < hi)]
        is_m = sub[sub["buy_date"] <= "2025-12-31"].groupby("sid")["net_ret"].agg(["count", "mean"]).rename(columns={"count": "is_n", "mean": "is_avg"})
        oos_m = sub[sub["buy_date"] >= "2026-01-01"].groupby("sid")["net_ret"].agg(["count", "mean"]).rename(columns={"count": "oos_n", "mean": "oos_avg"})
        j = is_m.join(oos_m, how="inner")
        j3 = j[(j["is_n"] >= 3) & (j["oos_n"] >= 3)]
        rho_all = float(j["is_avg"].corr(j["oos_avg"], method="spearman")) if len(j) >= 3 else np.nan
        rho_ge3 = float(j3["is_avg"].corr(j3["oos_avg"], method="spearman")) if len(j3) >= 3 else np.nan
        rows.append({
            "bucket": bnm, "n_both": int(len(j)), "n_ge3": int(len(j3)),
            "spearman_all17": round(rho_all, 3) if np.isfinite(rho_all) else np.nan,
            "spearman_ge3": round(rho_ge3, 3) if np.isfinite(rho_ge3) else np.nan,
        })
    df_sp = pd.DataFrame(rows)
    df_sp.to_csv(wc.CACHE_DIR / "w4c_4tier_is_vs_oos_spearman.csv", index=False)
    print("\n=== ALL 17 STRATEGIES IS(21-25) vs 2026 OOS RANK CORRELATION BY 4 TIERS ===")
    print(df_sp.to_string(index=False))
    return df_sp


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    mc = pickle.load(open(wc.CACHE_DIR / "w4c_master_cache.pkl", "rb"))
    stk_map = mc["stk_map"]
    emo = wc.load_emo_table()
    emo_map = emo.set_index("buy_date").to_dict("index")

    v2_plus, v3_plus = mc["v2_l2m30"], mc["v3_l2m30"]
    ctx_plus = {**ctx, "cache": {**cache, "v2_p13": v2_plus, "v3_clean": v3_plus}}
    all_dts = sorted(set(cache["cal_h"]) | set(cache["cal_l"]))
    amt_t1_by_dt = {d: float(rp["mkt_amt_t"].get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_def_h, rk_def_l = ctx["rk_h"], ctx["rk_l"]

    base_ref = {}
    for fb in (120.0, 150.0):
        base_ref[fb] = {
            "r2": run_s5_tier2_forward_mirror(base["assets"], v2_plus, None, stk_map, rk_def_h, cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", ice_3d_map=rp["ice_3d_max"]),
            "r3": run_s5_tier2_forward_mirror(base["assets"], v3_plus, None, stk_map, rk_def_l, cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"]),
        }

    # Build V3 Tier-2 pools
    abn_13 = prepare_tier2_candidates(mc["v3_canon"]["AbnCombo"], "AbnCombo_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], 1.3, 0.0)
    y5_13 = prepare_tier2_candidates(mc["v3_canon"]["Y5"], "Y5_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], 1.3, 0.1)
    y5_11 = prepare_tier2_candidates(mc["v3_canon"]["Y5"], "Y5_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], 1.1, 0.1)
    m5b_all = prepare_tier2_candidates(mc["v3_canon"]["D1_M5b"], "D1_M5b_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], None, 0.2)
    y4a_all = prepare_tier2_candidates(mc["v3_canon"]["Y4a"], "Y4a_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], None, 0.2)
    c1_13 = prepare_tier2_candidates(mc["v3_canon"]["C1_DeepDip"], "C1_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], 1.3, 0.3)
    dual_13 = pd.concat([abn_13, y5_13], ignore_index=True)

    # IS vs OOS Spearman across all 17 strategies
    v3_nosw_pool = pd.concat([
        mc["v3_canon"]["Y4a"], mc["v3_canon"]["Y5"], mc["v3_nosw"]["AbnCombo_V3_NoSw"],
        mc["v3_canon"]["D1_M5b"], mc["v3_canon"]["Duli20cm"], mc["v3_nosw"]["C1_V3_DT10_NoSw"],
        mc["v3_nosw"]["Duli4b_V3_NoSw"],
    ], ignore_index=True)
    _compute_all17_spearman(pd.concat([v2_plus, v3_plus], ignore_index=True), v3_nosw_pool, emo_map)

    rows = []
    # Baselines (Task 2 + Task 3)
    rows.append(_eval_full_variant(ctx, base_ref, stk_map, cache["v2_p13"], cache["v3_clean"], None, rk_def_h, rk_def_l, "UNIFIED", "U0_S5_Base", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, None, rk_def_h, rk_def_l, "UNIFIED", "U1_S5_Plus_L2M30", "plan_A", True))
    rows.append(_eval_full_variant(ctx, base_ref, stk_map, cache["v2_p13"], cache["v3_clean"], abn_13, rk_def_h, rk_def_l, "UNIFIED", "U1b_S5Base_Gold_Abn13_planA", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, abn_13, rk_def_h, rk_def_l, "UNIFIED", "U2_S5Plus_Gold_Abn13_planA", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, abn_13, rk_def_h, rk_def_l, "UNIFIED", "U2b_S5Plus_Gold_Abn13_planB", "plan_B", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, dual_13, rk_def_h, rk_def_l, "UNIFIED", "U3_S5Plus_Dual_AbnY5_planA", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, dual_13, rk_def_h, rk_def_l, "UNIFIED", "U3b_S5Plus_Dual_AbnY5_planB", "plan_B", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, pd.concat([abn_13, y5_13, c1_13], ignore_index=True), rk_def_h, rk_def_l, "UNIFIED", "U4_S5Plus_AbnY5C1_planA", "plan_A", True))

    # Task 2: 6 pure PIT emotion switches orthogonal to >=1.3T
    for dim, lbl, pred in _build_emotion_predicates():
        # 1) On Gold (S5_Plus + AbnCombo >=1.3T), Tier-2 ONLY gate
        t2_g = _filter_emo(abn_13, emo_map, pred)
        rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, t2_g, rk_def_h, rk_def_l, f"EMO_T2_GOLD_{dim}", f"T2GOLD_{lbl}", "plan_A", False))
        # 2) On Dual (S5_Plus + AbnCombo + Y5 >=1.3T), Tier-2 ONLY gate
        t2_d = _filter_emo(dual_13, emo_map, pred)
        rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, t2_d, rk_def_h, rk_def_l, f"EMO_T2_DUAL_{dim}", f"T2DUAL_{lbl}", "plan_A", False))
        # 3) On Gold, ALL portfolio (Tier-1 + Tier-2) gate
        v2_f, v3_f = _filter_emo(v2_plus, emo_map, pred), _filter_emo(v3_plus, emo_map, pred)
        rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_f, v3_f, t2_g, rk_def_h, rk_def_l, f"EMO_ALL_GOLD_{dim}", f"ALLGOLD_{lbl}", "plan_A", False))

    # Task 3: 4-tier regime-specific roster + priority vs unified priority (compute_stC=True)
    # 1) Disable weak legs per bucket
    v2_regA = _drop_by_bucket_sid(v2_plus, emo_map, [(-1e9, 1.3, {"s_20cm_l2_inst"}), (1.7, 2.0, {"s_20cm_l2_inst"})])
    v3_regA = _drop_by_bucket_sid(v3_plus, emo_map, [(-1e9, 1.3, {"s_20cm_l2_inst"}), (1.7, 2.0, {"s_20cm_l2_inst"})])
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_regA, v3_regA, abn_13, rk_def_h, rk_def_l, "REGIME_4TIER", "REG_A1_Gold_DropL2_in_LT13_1720", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_regA, v3_regA, dual_13, rk_def_h, rk_def_l, "REGIME_4TIER", "REG_A2_Dual_DropL2_in_LT13_1720", "plan_A", True))

    # 2) Drop s_20cm_l1_lowopen in <1.3T and >=2.0T (or everywhere)
    v2_noL1 = _drop_by_bucket_sid(v2_plus, emo_map, [(-1e9, 1.3, {"s_20cm_l1_lowopen", "s_20cm_l2_inst"}), (1.7, 2.0, {"s_20cm_l2_inst"})])
    v3_noL1 = _drop_by_bucket_sid(v3_plus, emo_map, [(-1e9, 1.3, {"s_20cm_l1_lowopen", "s_20cm_l2_inst"}), (1.7, 2.0, {"s_20cm_l2_inst"})])
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_noL1, v3_noL1, dual_13, rk_def_h, rk_def_l, "REGIME_4TIER", "REG_A3_Dual_DropL2_L1", "plan_A", True))

    # 3) IS-derived 4-tier main priority reordering (based strictly on IS 21-25 tier expectancy)
    rules_is_opt = [
        (-1e9, 1.3, _pm_ov({"s_3to4": 1.0, "s_fangong": 1.5, "s_2to3": 2.0, "s_high": 3.0, "s_1to2": 4.0, "s_4to5": 5.0}), _sp_ov(1, 3, 2), True),
        (1.3, 1.7, _pm_ov({"s_2to3": 1.0, "s_4to5": 1.5, "s_high": 2.0, "s_1to2": 2.5, "s_3to4": 3.0, "s_5ban": 4.0}), _sp_ov(2, 1, 3), True),
        (1.7, 2.0, _pm_ov({"s_3to4": 1.0, "s_1to2": 1.5, "s_4to5": 2.0, "s_2to3": 2.5, "s_high": 3.0, "s_5ban": 4.0}), _sp_ov(1, 2, 3), True),
        (2.0, 1e9, _pm_ov({"s_2to3": 1.0, "s_3to4": 1.5, "s_high": 2.0, "s_4to5": 2.5, "s_1to2": 3.0, "s_5ban": 4.0}), _sp_ov(1, 2, 3), True),
    ]
    rk_is_h = rpe.make_regime_rank_fn(amt_t1_by_dt, base["pm_h"], base["sp_h"], rules_is_opt, True)
    rk_is_l = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, rules_is_opt, True)
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, abn_13, rk_is_h, rk_is_l, "REGIME_4TIER", "REG_B1_Gold_IS_4Tier_Prio", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, dual_13, rk_is_h, rk_is_l, "REGIME_4TIER", "REG_B2_Dual_IS_4Tier_Prio", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_regA, v3_regA, dual_13, rk_is_h, rk_is_l, "REGIME_4TIER", "REG_B3_Dual_IS_4Tier_Prio_DropL2", "plan_A", True))

    # 4) Boost 20cm in >=2.0T + fangong in <1.3T
    rules_20cm_hv = [
        (-1e9, 1.3, _pm_ov({"s_fangong": 3.0}), _sp_ov(1, 3, 2), True),
        (2.0, 1e9, _pm_ov({"s_20cm_l4_v11": 3.5, "s_20cm_l2_inst": 3.6}), _sp_ov(1, 2, 3), True),
    ]
    rk_20h = rpe.make_regime_rank_fn(amt_t1_by_dt, base["pm_h"], base["sp_h"], rules_20cm_hv, True)
    rk_20l = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, rules_20cm_hv, True)
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_regA, v3_regA, dual_13, rk_20h, rk_20l, "REGIME_4TIER", "REG_C1_Dual_20cmBoostGE2T_FG_LT13", "plan_A", True))

    # 5) 5ban cutoff at >=2.0T + Tier-2 sub_prio swap in >=2.0T (Y5>Abn in >=2.0T vs Abn>Y5 in [1.3,2.0T))
    v3_5ban20 = _drop_by_bucket_sid(v3_plus, emo_map, [(2.0, 1e9, {"s_5ban"})])
    abn_swap = abn_13.copy()
    abn_swap["amt_t1"] = [float(emo_map.get(str(bd)[:10], {}).get("mkt_amt_t1_T", 0.0)) for bd in abn_swap["buy_date"]]
    abn_swap["t2_sub_prio"] = np.where(abn_swap["amt_t1"] >= 2.0, 0.2, 0.0)
    dual_swap = pd.concat([abn_swap.drop(columns=["amt_t1"]), y5_13], ignore_index=True)
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_5ban20, dual_swap, rk_def_h, rk_def_l, "REGIME_4TIER", "REG_D1_Dual_5banLT20_Y5FirstGE20", "plan_A", True))

    # 6) Regime-matched Tier-2 fillers: <1.3T fill with M5b or Y4a, >=1.3T fill with AbnCombo + Y5
    m5b_lt13 = _filter_emo(m5b_all, emo_map, lambda d: d["mkt_amt_t1_T"] >= 1.3)
    y4a_lt13 = _filter_emo(y4a_all, emo_map, lambda d: d["mkt_amt_t1_T"] >= 1.3)
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, pd.concat([dual_13, m5b_lt13], ignore_index=True), rk_def_h, rk_def_l, "REGIME_4TIER", "REG_E1_LT13_M5b_GE13_AbnY5", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, pd.concat([dual_13, y4a_lt13], ignore_index=True), rk_def_h, rk_def_l, "REGIME_4TIER", "REG_E2_LT13_Y4a_GE13_AbnY5", "plan_A", True))
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, pd.concat([abn_13, y5_11], ignore_index=True), rk_def_h, rk_def_l, "REGIME_4TIER", "REG_E3_Abn13_plus_Y5_11T", "plan_A", True))

    # 7) Also test best Tier-2 emotion combo with compute_stC=True (Y5 + AbnCombo with key emotion switches if any)
    t2_dual_dt40 = _filter_emo(dual_13, emo_map, lambda d: d["dt_cnt_t1"] >= 40)
    rows.append(_eval_full_variant(ctx_plus, base_ref, stk_map, v2_plus, v3_plus, t2_dual_dt40, rk_def_h, rk_def_l, "REGIME_4TIER", "REG_F1_Dual_T2_VetoDT40", "plan_A", True))

    out = pd.DataFrame(rows)
    out.to_csv(wc.OUT_DIR / "w4c_regime_combo_test.csv", index=False)
    print(f"[STEP3 DONE in {time.time()-t0:.1f}s] rows={len(out)}")
    for grp_pfx in ("UNIFIED", "REGIME_4TIER"):
        sub = out[out["group"] == grp_pfx]
        print(f"\n=== {grp_pfx} ===")
        cols = ["tag", "P1a_120x", "M2_120x", "M2_stC120", "P2_2025_120x", "P3_2026_120x", "H2_26_120x", "M3_120x", "M3_stC120", "M3_ex1_120x", "M3_mdd120", "M3_150x"]
        print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
