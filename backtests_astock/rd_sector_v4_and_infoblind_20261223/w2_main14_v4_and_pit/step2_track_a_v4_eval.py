#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_track_a_v4_eval.py — Track A: Exhaustive Sector V4 Snapshot (2026-12-23, 事后截面诊断 — 含前视偏差!)."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
TPOOL_PKL = SIM / "backtests_astock/rd_task1_mainwave_nearmiss_20261222/_cache/t1_tagged_pools.pkl"
W2_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system"
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(W2_DIR))
from _eval_helpers import WINDOWS, bh_fdr, build_s62_ctx, d15_stats, hs300_trade_excess, load_all_ssot_trades, load_s62_ssot, run_s62_5y, welch_p  # noqa: E402
from _w2_common import STRAT_SCALE  # noqa: E402
from _s62_ssot_lib import p3  # noqa: E402
from _nm_s62_sim import run_shadow_1slot  # noqa: E402


def _attach_v4(df: pd.DataFrame, v4: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    m = d.merge(v4, on="code6", how="left")
    m["v4_status"] = m["v4_status"].fillna("NOT_IN_V4")
    for c in ("v4_subsector_cnt", "v4_dual_cnt", "v4_excl_cnt", "v4_has_hk_anchor", "v4_in_blued_add", "v4_in_micro_handoff", "v4_in_st_delist", "v4_turnaround_26q3", "v4_txt_hi_y", "v4_txt_hi_b"):
        m[c] = m[c].fillna(0).astype(int)
    m["v4_quant_style"] = m["v4_quant_style"].fillna("NOT_IN_V4")
    m["v4_txt_style"] = m["v4_txt_style"].fillna("NOT_IN_V4")
    return m


def _win_table(df: pd.DataFrame, group_name: str, masks: list[tuple[str, pd.Series]], ref_mask: pd.Series | None = None) -> pd.DataFrame:
    rows, p_list = [], []
    for label, mk in masks:
        mk = mk.reindex(df.index).fillna(False).astype(bool)
        for wn, lo, hi in WINDOWS:
            sub_w = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)]
            mw = mk.reindex(sub_w.index).fillna(False)
            st = d15_stats(sub_w[mw], ret_col="net_ret_120")
            pv = np.nan
            if ref_mask is not None and wn == "ALL":
                rw = ref_mask.reindex(sub_w.index).fillna(False) & (~mw)
                pv = welch_p(sub_w.loc[mw, "net_ret_120"].to_numpy(float), sub_w.loc[rw, "net_ret_120"].to_numpy(float))
                p_list.append(pv)
            rows.append({"tag": "事后截面诊断_TrackA", "group": group_name, "bucket": label, "window": wn, **st, "welch_p_ALL": round(pv, 4) if np.isfinite(pv) else np.nan})
    out = pd.DataFrame(rows)
    if p_list:
        qs = bh_fdr(p_list)
        all_idx = out.index[out["window"] == "ALL"].tolist()
        out["fdr_q_ALL"] = np.nan
        for i, q in zip(all_idx, qs):
            out.at[i, "fdr_q_ALL"] = q
    return out


def _per_strategy_veto(trig: pd.DataFrame) -> pd.DataFrame:
    strats = sorted(trig["strategy"].unique())
    rows = []
    defs = [
        ("ALL_TRIG", pd.Series(True, index=trig.index)),
        ("CORE_DUAL", trig["v4_status"].isin(["CORE", "DUAL"])),
        ("EXCLUDED_ONLY", trig["v4_status"] == "EXCLUDED_ONLY"),
        ("MICROCAP", trig["v4_status"] == "MICROCAP"),
        ("UNCERTAIN", trig["v4_status"] == "UNCERTAIN"),
        ("BLUED_42_ADD", trig["v4_status"] == "BLUED_42_ADD"),
        ("NOT_IN_V4", trig["v4_status"] == "NOT_IN_V4"),
        ("VETO_EXCL_MICRO", trig["v4_status"].isin(["EXCLUDED_ONLY", "MICROCAP"])),
        ("VETO_NON_COREDUAL", ~trig["v4_status"].isin(["CORE", "DUAL"])),
    ]
    for s in strats:
        sd = trig[trig["strategy"] == s]
        for bname, bmk in defs:
            bm = bmk.reindex(sd.index).fillna(False)
            for wn, lo, hi in WINDOWS:
                sw = sd[(sd["buy_date"] >= lo) & (sd["buy_date"] <= hi)]
                sm = bm.reindex(sw.index).fillna(False)
                st = d15_stats(sw[sm], ret_col="net_ret_120")
                if wn != "ALL" and st["n"] == 0:
                    continue
                rows.append({"tag": "事后截面诊断_TrackA", "strategy": s, "bucket": bname, "window": wn, **st})
    return pd.DataFrame(rows)


def _s62_ablation(pkg: dict, ctx: dict, v4: pd.DataFrame, tpool_v4: pd.DataFrame) -> pd.DataFrame:
    v2_m = _attach_v4(pkg["v2_s62"], v4)
    v3_m = _attach_v4(pkg["v3_s62"], v4)
    t2_m = _attach_v4(pkg["t2_m3_s62"], v4)
    # Keep exact column compatibility by slicing original cols
    def _filt(orig: pd.DataFrame, att: pd.DataFrame, keep_mask: pd.Series) -> pd.DataFrame:
        return orig.loc[keep_mask.to_numpy(bool)].copy().reset_index(drop=True)

    specs = [
        ("00_S62_LIVE_BASE", lambda a: pd.Series(True, index=a.index)),
        ("A_Veto_EXCLUDED_ONLY", lambda a: a["v4_status"] != "EXCLUDED_ONLY"),
        ("A_Veto_MICROCAP", lambda a: a["v4_status"] != "MICROCAP"),
        ("A_Veto_UNCERTAIN", lambda a: a["v4_status"] != "UNCERTAIN"),
        ("A_Veto_NOT_IN_V4", lambda a: a["v4_status"] != "NOT_IN_V4"),
        ("A_Veto_EXCL_MICRO", lambda a: ~a["v4_status"].isin(["EXCLUDED_ONLY", "MICROCAP"])),
        ("A_Veto_EXCL_MICRO_UNC", lambda a: ~a["v4_status"].isin(["EXCLUDED_ONLY", "MICROCAP", "UNCERTAIN"])),
        ("A_Veto_NON_COREDUAL", lambda a: a["v4_status"].isin(["CORE", "DUAL"])),
        ("A_Veto_NON_COREDUAL_BLUED", lambda a: a["v4_status"].isin(["CORE", "DUAL", "BLUED_42_ADD"])),
        ("A_Veto_COREDUAL_EX60_lt03", lambda a: a["v4_status"].isin(["CORE", "DUAL"]) & (a["v4_ex_corr_60"].fillna(-1) >= 0.3)),
        ("A_Veto_STYLE_YOUZI_LIANBAN", lambda a: a["v4_quant_style"] != "游资连板"),
        ("A_Veto_STYLE_MICRO_LOWLIQ", lambda a: a["v4_quant_style"] != "微盘低流动"),
        ("A_Veto_STYLE_BAIMA", lambda a: a["v4_quant_style"] != "白马大中军"),
        ("A_Veto_TXT_CANGU", lambda a: a["v4_txt_style"] != "参股映射"),
    ]
    rows = []
    for name, fn in specs:
        res = run_s62_5y(_filt(pkg["v2_s62"], v2_m, fn(v2_m)), _filt(pkg["v3_s62"], v3_m, fn(v3_m)), _filt(pkg["t2_m3_s62"], t2_m, fn(t2_m)), pkg, ctx, fee_bps=120.0)
        rows.append({"tag": "事后截面诊断_TrackA", "variant": name, **res})

    # Priority tie-break tests (rerank score boost within same-day strategy tie) — test modest +1000 additive inside same tier
    def _boost_df(orig: pd.DataFrame, att: pd.DataFrame, mask_fn) -> pd.DataFrame:
        o = orig.copy()
        sc = o["score"].astype(float).to_numpy()
        bm = mask_fn(att).to_numpy(bool)
        o["score"] = np.where(bm, sc + 1000.0, sc)
        return o

    for pnm, pfn in [
        ("A_Prio_COREDUAL_FIRST", lambda a: a["v4_status"].isin(["CORE", "DUAL"])),
        ("A_Prio_EX60_ge05_FIRST", lambda a: a["v4_ex_corr_60"].fillna(-1) >= 0.5),
        ("A_Prio_YOUZI_FIRST", lambda a: a["v4_quant_style"] == "游资连板"),
        ("A_Prio_BAIMA_FIRST", lambda a: a["v4_quant_style"] == "白马大中军"),
        ("A_Prio_REV26_ge30_FIRST", lambda a: a["v4_rev_yoy_26q3"].fillna(-999) >= 30),
    ]:
        res = run_s62_5y(_boost_df(pkg["v2_s62"], v2_m, pfn), _boost_df(pkg["v3_s62"], v3_m, pfn), _boost_df(pkg["t2_m3_s62"], t2_m, pfn), pkg, ctx, fee_bps=120.0)
        rows.append({"tag": "事后截面诊断_TrackA", "variant": pnm, **res})

    # Near-miss Tier2 Expand on 2025-2026 (empty slots only!)
    scales = tpool_v4["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    near8 = (tpool_v4["score_fjoint"].to_numpy(float) < tpool_v4["thr"].to_numpy(float)) & (tpool_v4["score_fjoint"].to_numpy(float) + 0.08 * scales >= tpool_v4["thr"].to_numpy(float)) & (~tpool_v4["is_untrig"].fillna(False).to_numpy(bool)) & np.isfinite(tpool_v4["net_ret_080"].to_numpy(float))
    exist_v3 = set(zip(pkg["v3_s62"]["buy_date"].astype(str).str[:10], pkg["v3_s62"]["code6"].astype(str).str.zfill(6)))
    for tnm, tmk in [
        ("A_T2Exp_V4_COREDUAL_8pct", tpool_v4["v4_status"].isin(["CORE", "DUAL"])),
        ("A_T2Exp_V4_EX60_ge05_8pct", tpool_v4["v4_ex_corr_60"].fillna(-1) >= 0.5),
        ("A_T2Exp_V4_REV26_ge30_8pct", tpool_v4["v4_rev_yoy_26q3"].fillna(-999) >= 30),
        ("A_T2Exp_V4_YOUZI_8pct", tpool_v4["v4_quant_style"] == "游资连板"),
        ("A_T2Exp_V4_NON_COREDUAL_8pct", ~tpool_v4["v4_status"].isin(["CORE", "DUAL"])),
    ]:
        m = near8 & tmk.to_numpy(bool) & (tpool_v4["buy_date"] >= "2025-02-13").to_numpy(bool) & (tpool_v4["buy_date"] <= pkg["hi_dt"]).to_numpy(bool)
        cand = tpool_v4.loc[m].copy()
        cand["score"] = (tpool_v4["score_fjoint"].to_numpy(float) + 0.08 * scales)[m]
        cand["gross_ret"] = (1.0 + cand["net_ret_080"].astype(float)) / 0.992 - 1.0
        if not cand.empty:
            cand = cand[~cand.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in exist_v3, axis=1)]
        t2_add = p3.prepare_tier2_candidates(cand, "s_v4_nm_rescue", ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], min_amt_t=0.0, sub_prio=2.0) if not cand.empty else pd.DataFrame()
        t2_exp = pd.concat([pkg["t2_m3_s62"], t2_add], ignore_index=True).drop_duplicates(subset=["buy_date", "code6"]) if not t2_add.empty else pkg["t2_m3_s62"]
        res = run_s62_5y(pkg["v2_s62"], pkg["v3_s62"], t2_exp, pkg, ctx, fee_bps=120.0)
        res["cand_n"] = len(t2_add)
        rows.append({"tag": "事后截面诊断_TrackA", "variant": tnm, **res})
    return pd.DataFrame(rows)


def _nearmiss_eval(tpool_v4: pd.DataFrame, pkg: dict, ctx: dict) -> pd.DataFrame:
    # Determine S6.2 busy dates in M3 (2025-02-13..hi_dt)
    r3 = p3.run_s6_forward_mirror(pkg["v3_s62"], pkg["t2_m3_s62"], ctx["stk_map"], ctx["rk"], pkg["cal_m3"], ctx["prev_all"], ctx["hs300_map"], 120.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    busy = set()
    for rr in r3["tdf"].itertuples(index=False):
        bd, ed = str(rr.buy_date)[:10], str(rr.exit_date)[:10]
        for d in pkg["cal_m3"]:
            if bd <= d < ed:
                busy.add(d)
    tp = tpool_v4.copy()
    tp["is_empty_slot"] = ~tp["buy_date"].isin(busy)
    tp["hs300_tr_ret"] = hs300_trade_excess(tp, pkg["hs300_map"])
    scales = tp["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    near8 = (tp["score_fjoint"].to_numpy(float) < tp["thr"].to_numpy(float)) & (tp["score_fjoint"].to_numpy(float) + 0.08 * scales >= tp["thr"].to_numpy(float)) & (~tp["is_untrig"].fillna(False).to_numpy(bool)) & np.isfinite(tp["net_ret_120"].to_numpy(float))
    sub = tp.loc[near8].copy()
    rows = []
    defs = [
        ("ALL_NEAR8", pd.Series(True, index=sub.index)),
        ("CORE_DUAL", sub["v4_status"].isin(["CORE", "DUAL"])),
        ("EXCLUDED_ONLY", sub["v4_status"] == "EXCLUDED_ONLY"),
        ("MICROCAP", sub["v4_status"] == "MICROCAP"),
        ("NOT_IN_V4", sub["v4_status"] == "NOT_IN_V4"),
        ("COREDUAL_EX60_ge05", sub["v4_status"].isin(["CORE", "DUAL"]) & (sub["v4_ex_corr_60"] >= 0.5)),
        ("COREDUAL_EX60_lt03", sub["v4_status"].isin(["CORE", "DUAL"]) & (sub["v4_ex_corr_60"] < 0.3)),
        ("COREDUAL_YOUZI", sub["v4_status"].isin(["CORE", "DUAL"]) & (sub["v4_quant_style"] == "游资连板")),
        ("COREDUAL_BAIMA", sub["v4_status"].isin(["CORE", "DUAL"]) & (sub["v4_quant_style"] == "白马大中军")),
        ("COREDUAL_REV_ge30", sub["v4_status"].isin(["CORE", "DUAL"]) & (sub["v4_rev_yoy_26q3"] >= 30)),
        ("COREDUAL_TURNAROUND", sub["v4_status"].isin(["CORE", "DUAL"]) & (sub["v4_turnaround_26q3"] == 1)),
    ]
    for nm, mk in defs:
        for slot_lbl, smk in [("ALL", mk), ("EMPTY_SLOT_ONLY", mk & sub["is_empty_slot"])]:
            d = sub.loc[smk].copy()
            d25 = d[d["buy_date"] < "2026-01-01"]
            d26 = d[d["buy_date"] >= "2026-01-01"]
            sh = run_shadow_1slot(d, pkg["cal_m3"], ctx["hs300_map"]) if not d.empty else {}
            st_a = d15_stats(d, ret_col="net_ret_120")
            st_25 = d15_stats(d25, ret_col="net_ret_120")
            st_26 = d15_stats(d26, ret_col="net_ret_120")
            rows.append({
                "tag": "事后截面诊断_TrackA", "filter": nm, "slot_scope": slot_lbl,
                "n_all": st_a["n"], "wr_all%": st_a["wr%"], "mean_all%": st_a["mean%"], "ew_all%": st_a["ew_day%"], "ex_hs%": st_a["ex_hs_mean%"],
                "n_25": st_25["n"], "wr_25%": st_25["wr%"], "mean_25%": st_25["mean%"],
                "n_26": st_26["n"], "wr_26%": st_26["wr%"], "mean_26%": st_26["mean%"],
                "sh_n": sh.get("n", 0), "sh_nav120": sh.get("nav120", 1.0), "sh_nav25": sh.get("nav25", 1.0), "sh_nav26": sh.get("nav26", 1.0), "sh_mdd%": sh.get("mdd120", 0.0),
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    pkg = load_s62_ssot(verify_sha=True)
    ctx = build_s62_ctx(pkg)
    v4 = pd.read_csv(OUT / "v4_stock_features.csv", dtype={"code6": str})
    v4["code6"] = v4["code6"].str.zfill(6)

    trades = _attach_v4(load_all_ssot_trades(pkg), v4)
    trig = trades[~trades["is_untrig"].fillna(False).astype(bool)].copy().reset_index(drop=True)
    print(f"[TrackA] all={len(trades)} trig={len(trig)} | status={trig['v4_status'].value_counts().to_dict()}")

    # 1. Status coverage & D15 stats
    st_masks = [
        ("ALL_TRIG", pd.Series(True, index=trig.index)),
        ("CORE", trig["v4_status"] == "CORE"),
        ("DUAL", trig["v4_status"] == "DUAL"),
        ("CORE+DUAL", trig["v4_status"].isin(["CORE", "DUAL"])),
        ("EXCLUDED_ONLY", trig["v4_status"] == "EXCLUDED_ONLY"),
        ("MICROCAP", trig["v4_status"] == "MICROCAP"),
        ("UNCERTAIN", trig["v4_status"] == "UNCERTAIN"),
        ("BLUED_42_ADD", trig["v4_status"] == "BLUED_42_ADD"),
        ("NOT_IN_V4", trig["v4_status"] == "NOT_IN_V4"),
        ("EXCL+MICRO", trig["v4_status"].isin(["EXCLUDED_ONLY", "MICROCAP"])),
        ("NON_COREDUAL", ~trig["v4_status"].isin(["CORE", "DUAL"])),
    ]
    t_status = _win_table(trig, "v4_status", st_masks, ref_mask=(trig["v4_status"] == "CORE"))
    t_status.to_csv(OUT / "track_a_coverage_and_status.csv", index=False)

    # 2. Per-strategy breakdown (all 14!)
    t_ps = _per_strategy_veto(trig)
    t_ps.to_csv(OUT / "track_a_per_strategy_veto.csv", index=False)

    # 3. Within CORE+DUAL reference dimensions
    cd = trig[trig["v4_status"].isin(["CORE", "DUAL"])].copy().reset_index(drop=True)
    ref_dfs = []
    ref_specs = [
        ("subsector_cnt", [("single_1", cd["v4_subsector_cnt"] == 1), ("dual_ge2", cd["v4_subsector_cnt"] >= 2)]),
        ("quant_style", [(k, cd["v4_quant_style"] == k) for k in ("白马大中军", "趋势弹性", "中小活跃", "游资连板", "微盘低流动")]),
        ("txt_style", [(k, cd["v4_txt_style"] == k) for k in ("白马中军", "游资弹性", "龙头弹性混合", "机构趋势", "参股映射", "未标")]),
        ("txt_highlight", [("hi_y_1", cd["v4_txt_hi_y"] == 1), ("hi_y_0", cd["v4_txt_hi_y"] == 0), ("hi_b_1", cd["v4_txt_hi_b"] == 1)]),
        ("ex_corr_60", [("<0.30", cd["v4_ex_corr_60"] < 0.3), ("0.30-0.50", cd["v4_ex_corr_60"].between(0.3, 0.5, inclusive="left")), ("0.50-0.65", cd["v4_ex_corr_60"].between(0.5, 0.65, inclusive="left")), (">=0.65", cd["v4_ex_corr_60"] >= 0.65), ("missing", cd["v4_ex_corr_60"].isna())]),
        ("ex_corr_250", [("<0.30", cd["v4_ex_corr_250"] < 0.3), ("0.30-0.50", cd["v4_ex_corr_250"].between(0.3, 0.5, inclusive="left")), (">=0.50", cd["v4_ex_corr_250"] >= 0.5)]),
        ("retention_stay6m", [("<10%", cd["v4_retention_rate"] < 10), ("10-30%", cd["v4_retention_rate"].between(10, 30, inclusive="left")), (">=30%", cd["v4_retention_rate"] >= 30)]),
        ("rev_yoy_26q3", [("<0%", cd["v4_rev_yoy_26q3"] < 0), ("0-20%", cd["v4_rev_yoy_26q3"].between(0, 20, inclusive="left")), ("20-50%", cd["v4_rev_yoy_26q3"].between(20, 50, inclusive="left")), (">=50%", cd["v4_rev_yoy_26q3"] >= 50)]),
        ("loss_turnaround_diag", [("loss_1_diag", cd["v4_is_loss_26q3"] == 1), ("profit_0", cd["v4_is_loss_26q3"] == 0), ("turnaround_1", cd["v4_turnaround_26q3"] == 1)]),
        ("has_hk_anchor", [("hk_1", cd["v4_has_hk_anchor"] == 1), ("hk_0", cd["v4_has_hk_anchor"] == 0)]),
    ]
    for gnm, mks in ref_specs:
        ref_dfs.append(_win_table(cd, gnm, mks, ref_mask=pd.Series(True, index=cd.index)))
    t_ref = pd.concat(ref_dfs, ignore_index=True)
    t_ref.to_csv(OUT / "track_a_core_reference_dims.csv", index=False)

    # 4. Near-miss rescue + S6.2 portfolio ablation
    tp = pickle.load(open(TPOOL_PKL, "rb"))["tpool"].copy()
    tp["buy_date"] = tp["buy_date"].astype(str).str[:10]
    tp["sig_date"] = tp["sig_date"].astype(str).str[:10]
    tp["exit_date"] = tp["exit_date"].astype(str).str[:10]
    tp_v4 = _attach_v4(tp, v4)

    t_abl = _s62_ablation(pkg, ctx, v4, tp_v4)
    t_abl.to_csv(OUT / "track_a_s62_portfolio_ablation.csv", index=False)

    t_nm = _nearmiss_eval(tp_v4, pkg, ctx)
    t_nm.to_csv(OUT / "track_a_nearmiss_rescue.csv", index=False)

    # Quick print key lines
    print("=== TRACK A S6.2 BASELINE VERIFY ===")
    b = t_abl.iloc[0]
    print(f"M2: n={b['n_M2']} nav120={b['nav_M2']} mdd={b['mdd_M2%']}% ex300={b['ex300_M2_pp']} | M3: n={b['n_M3']} nav120={b['nav_M3']} mdd={b['mdd_M3%']}% (25:{b['nav_25']} / 26:{b['nav_26']})")
    print(f"[DONE Track A] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
