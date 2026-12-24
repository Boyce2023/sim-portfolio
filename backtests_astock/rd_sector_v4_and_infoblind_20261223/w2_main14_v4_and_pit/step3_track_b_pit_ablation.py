#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_track_b_pit_ablation.py — Track B: 100% Causal Strict-PIT Reconstruction (ZERO look-ahead — True Upgrade Gate)."""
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


def _attach_pit(df: pd.DataFrame, pit: pd.DataFrame, prev_all: dict) -> pd.DataFrame:
    d = df.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    bd = d["buy_date"].astype(str).str[:10]
    sd = d["sig_date"].astype(str).str[:10]
    p_prev = bd.map(lambda x: str(prev_all.get(x, x))[:10])
    d["pit_date"] = np.where(sd < bd, sd, p_prev)
    pcols = [c for c in pit.columns if c not in ("src", "buy_date", "sig_date")]
    m = d.merge(pit[pcols], on=["code6", "pit_date"], how="left")
    assert (m["pit_date"] < bd.values).all(), "CAUSALITY FAIL: pit_date >= buy_date"
    return m


def _win_table(df: pd.DataFrame, group_name: str, masks: list[tuple[str, pd.Series]]) -> pd.DataFrame:
    rows, p_list = [], []
    for label, mk in masks:
        mk = mk.reindex(df.index).fillna(False).astype(bool)
        for wn, lo, hi in WINDOWS:
            sub_w = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)]
            mw = mk.reindex(sub_w.index).fillna(False)
            st = d15_stats(sub_w[mw], ret_col="net_ret_120")
            pv = np.nan
            if wn == "ALL":
                rw = ~mw
                pv = welch_p(sub_w.loc[mw, "net_ret_120"].to_numpy(float), sub_w.loc[rw, "net_ret_120"].to_numpy(float))
                p_list.append(pv)
            rows.append({"tag": "StrictPIT_TrackB", "group": group_name, "bucket": label, "window": wn, **st, "welch_p_ALL": round(pv, 4) if np.isfinite(pv) else np.nan})
    out = pd.DataFrame(rows)
    qs = bh_fdr(p_list)
    all_idx = out.index[out["window"] == "ALL"].tolist()
    out["fdr_q_ALL"] = np.nan
    for i, q in zip(all_idx, qs):
        out.at[i, "fdr_q_ALL"] = q
    return out


def _per_strategy_matrix(trig: pd.DataFrame) -> pd.DataFrame:
    strats = sorted(trig["strategy"].unique())
    flags = [
        ("kpl_decoupled_lt02", trig["pit_kpl_max_excorr_60d"].notna() & (trig["pit_kpl_max_excorr_60d"] < 0.2)),
        ("kpl_high_ge05", trig["pit_kpl_max_excorr_60d"] >= 0.5),
        ("no_kpl_250d", trig["pit_kpl_days_250d"].fillna(0) == 0),
        ("csrc_decoupled_lt01", trig["pit_csrc_excorr_60d"].notna() & (trig["pit_csrc_excorr_60d"] < 0.1)),
        ("csrc_high_ge04", trig["pit_csrc_excorr_60d"] >= 0.4),
        ("micro_rfm_lt15", trig["real_free_mcap_yi"] < 15.0),
        ("micro_rfm_lt25", trig["real_free_mcap_yi"] < 25.0),
        ("inst_zero", trig["fund_cnt_strict_pit"].fillna(-1) == 0),
        ("inst_ge10", trig["fund_cnt_strict_pit"] >= 10),
        ("biz_low_purity_lt05", trig["pit_biz_top1_pct"] < 0.5),
        ("biz_pure_ge08", trig["pit_biz_top1_pct"] >= 0.8),
        ("emerging_add_365d", trig["pit_emerging_add_365d"] == 1),
        ("rev_yoy_lt0", trig["pit_rev_yoy"] < 0),
        ("rev_yoy_ge30", trig["pit_rev_yoy"] >= 30),
        ("rev_accel_ge15", trig["pit_rev_accel"] >= 15),
        ("np_turnaround", trig["pit_np_turnaround"] == 1),
        ("is_loss_diag", trig["pit_is_loss"] == 1),
    ]
    rows = []
    for s in strats:
        sd = trig[trig["strategy"] == s]
        for fnm, fmk in flags:
            fm = fmk.reindex(sd.index).fillna(False)
            for wn, lo, hi in WINDOWS:
                sw = sd[(sd["buy_date"] >= lo) & (sd["buy_date"] <= hi)]
                sm = fm.reindex(sw.index).fillna(False)
                st_in = d15_stats(sw[sm], ret_col="net_ret_120")
                st_out = d15_stats(sw[~sm], ret_col="net_ret_120")
                if wn != "ALL" and st_in["n"] == 0:
                    continue
                rows.append({
                    "tag": "StrictPIT_TrackB", "strategy": s, "flag": fnm, "window": wn,
                    "n_flag": st_in["n"], "wr_flag%": st_in["wr%"], "mean_flag%": st_in["mean%"],
                    "n_rest": st_out["n"], "wr_rest%": st_out["wr%"], "mean_rest%": st_out["mean%"],
                    "diff_mean_pp": round(st_in["mean%"] - st_out["mean%"], 2) if np.isfinite(st_in["mean%"]) and np.isfinite(st_out["mean%"]) else np.nan,
                })
    return pd.DataFrame(rows)


def _s62_ablation(pkg: dict, ctx: dict, pit: pd.DataFrame, tp_pit: pd.DataFrame) -> pd.DataFrame:
    pa = pkg["prev_all"]
    v2_m = _attach_pit(pkg["v2_s62"], pit, pa)
    v3_m = _attach_pit(pkg["v3_s62"], pit, pa)
    t2_m = _attach_pit(pkg["t2_m3_s62"], pit, pa)

    # Check exact number of days with >=2 competing candidates
    all_t1 = pd.concat([v2_m[["buy_date", "code6"]], v3_m[["buy_date", "code6"]]], ignore_index=True)
    comp_days = int((all_t1.groupby("buy_date").size() >= 2).sum())
    print(f"[TrackB] T1 days with >=2 competing candidates: {comp_days} / {all_t1['buy_date'].nunique()}")

    def _filt(orig: pd.DataFrame, att: pd.DataFrame, keep_mask: pd.Series) -> pd.DataFrame:
        return orig.loc[keep_mask.to_numpy(bool)].copy().reset_index(drop=True)

    # Vetoes (with parameter perturbation grid — ZERO PE/PB, ZERO banning losing stocks!)
    veto_specs = [
        ("00_S62_LIVE_BASE", lambda a: pd.Series(True, index=a.index)),
        ("B_Veto_RFM_lt10", lambda a: ~(a["real_free_mcap_yi"] < 10.0)),
        ("B_Veto_RFM_lt15", lambda a: ~(a["real_free_mcap_yi"] < 15.0)),
        ("B_Veto_RFM_lt20", lambda a: ~(a["real_free_mcap_yi"] < 20.0)),
        ("B_Veto_RFM_lt25", lambda a: ~(a["real_free_mcap_yi"] < 25.0)),
        ("B_Veto_RFM_lt30", lambda a: ~(a["real_free_mcap_yi"] < 30.0)),
        ("B_Veto_FMV_lt25", lambda a: ~(a["float_mv_yi"] < 25.0)),
        ("B_Veto_FMV_lt40", lambda a: ~(a["float_mv_yi"] < 40.0)),
        ("B_Veto_INST_ZERO_ALL", lambda a: ~(a["fund_cnt_strict_pit"].fillna(-1) == 0)),
        ("B_Veto_INST0_AND_RFM20", lambda a: ~((a["fund_cnt_strict_pit"].fillna(-1) == 0) & (a["real_free_mcap_yi"] < 20.0))),
        ("B_Veto_INST0_AND_RFM30", lambda a: ~((a["fund_cnt_strict_pit"].fillna(-1) == 0) & (a["real_free_mcap_yi"] < 30.0))),
        ("B_Veto_NO_KPL_250d", lambda a: a["pit_kpl_days_250d"].fillna(0) > 0),
        ("B_Veto_KPL_EX60_lt01_keepNa", lambda a: ~(a["pit_kpl_excorr_60d"] < 0.1)),
        ("B_Veto_KPL_EX60_lt02_keepNa", lambda a: ~(a["pit_kpl_excorr_60d"] < 0.2)),
        ("B_Veto_KPL_EX60_lt03_keepNa", lambda a: ~(a["pit_kpl_excorr_60d"] < 0.3)),
        ("B_Veto_KPL_MAX60_lt01_keepNa", lambda a: ~(a["pit_kpl_max_excorr_60d"] < 0.1)),
        ("B_Veto_KPL_MAX60_lt02_keepNa", lambda a: ~(a["pit_kpl_max_excorr_60d"] < 0.2)),
        ("B_Veto_KPL_MAX60_lt03_keepNa", lambda a: ~(a["pit_kpl_max_excorr_60d"] < 0.3)),
        ("B_Veto_KPL_EX60_lt02_dropNoKPL", lambda a: a["pit_kpl_excorr_60d"].fillna(-9) >= 0.2),
        ("B_Veto_KPL_EX20_lt02", lambda a: ~(a["pit_kpl_excorr_20d"] < 0.2)),
        ("B_Veto_KPL_EX120_lt02", lambda a: ~(a["pit_kpl_excorr_120d"] < 0.2)),
        ("B_Veto_CSRC_EX60_lt00", lambda a: ~(a["pit_csrc_excorr_60d"] < 0.0)),
        ("B_Veto_CSRC_EX60_lt01", lambda a: ~(a["pit_csrc_excorr_60d"] < 0.1)),
        ("B_Veto_CSRC_EX60_lt02", lambda a: ~(a["pit_csrc_excorr_60d"] < 0.2)),
        ("B_Veto_CSRC_EX60_lt03", lambda a: ~(a["pit_csrc_excorr_60d"] < 0.3)),
        ("B_Veto_CSRC_EX20_lt01", lambda a: ~(a["pit_csrc_excorr_20d"] < 0.1)),
        ("B_Veto_CSRC_EX120_lt01", lambda a: ~(a["pit_csrc_excorr_120d"] < 0.1)),
        ("B_Veto_BIZ_TOP1_lt03", lambda a: ~(a["pit_biz_top1_pct"] < 0.3)),
        ("B_Veto_BIZ_TOP1_lt05", lambda a: ~(a["pit_biz_top1_pct"] < 0.5)),
        ("B_Veto_EMERGING_ADD_365d", lambda a: ~(a["pit_emerging_add_365d"] == 1)),
        ("B_Veto_REV_YOY_lt0", lambda a: ~(a["pit_rev_yoy"] < 0.0)),
        ("B_Veto_REV_YOY_lt_m20", lambda a: ~(a["pit_rev_yoy"] < -20.0)),
        ("B_Veto_REV_ACCEL_lt_m20", lambda a: ~(a["pit_rev_accel"] < -20.0)),
    ]
    rows = []
    for name, fn in veto_specs:
        res = run_s62_5y(_filt(pkg["v2_s62"], v2_m, fn(v2_m)), _filt(pkg["v3_s62"], v3_m, fn(v3_m)), _filt(pkg["t2_m3_s62"], t2_m, fn(t2_m)), pkg, ctx, fee_bps=120.0)
        rows.append({"tag": "StrictPIT_TrackB", "variant": name, "comp_days_t1": comp_days, **res})

    # Priority tie-break tests within same-day same-tier competition (+1000 additive score)
    def _boost_df(orig: pd.DataFrame, att: pd.DataFrame, mask_fn) -> pd.DataFrame:
        o = orig.copy()
        sc = o["score"].astype(float).to_numpy()
        o["score"] = np.where(mask_fn(att).to_numpy(bool), sc + 1000.0, sc)
        return o

    for pnm, pfn in [
        ("B_Prio_KPL_MAX60_ge05", lambda a: a["pit_kpl_max_excorr_60d"].fillna(-9) >= 0.5),
        ("B_Prio_CSRC_EX60_ge04", lambda a: a["pit_csrc_excorr_60d"].fillna(-9) >= 0.4),
        ("B_Prio_KPL_DAYS_ge10", lambda a: a["pit_kpl_days_250d"].fillna(0) >= 10),
        ("B_Prio_REV_YOY_ge30", lambda a: a["pit_rev_yoy"].fillna(-999) >= 30.0),
        ("B_Prio_REV_ACCEL_ge15", lambda a: a["pit_rev_accel"].fillna(-999) >= 15.0),
        ("B_Prio_TURNAROUND", lambda a: a["pit_np_turnaround"].fillna(0) == 1),
        ("B_Prio_INST_ge10", lambda a: a["fund_cnt_strict_pit"].fillna(0) >= 10),
        ("B_Prio_BIZ_PURE_ge08", lambda a: a["pit_biz_top1_pct"].fillna(0) >= 0.8),
        ("B_Prio_RFM_ge50", lambda a: a["real_free_mcap_yi"].fillna(0) >= 50.0),
        ("B_Prio_RFM_lt25", lambda a: a["real_free_mcap_yi"].fillna(9999) < 25.0),
    ]:
        res = run_s62_5y(_boost_df(pkg["v2_s62"], v2_m, pfn), _boost_df(pkg["v3_s62"], v3_m, pfn), _boost_df(pkg["t2_m3_s62"], t2_m, pfn), pkg, ctx, fee_bps=120.0)
        rows.append({"tag": "StrictPIT_TrackB", "variant": pnm, "comp_days_t1": comp_days, **res})

    # Near-miss Tier2 Expand on 2025-2026 (strictly causal PIT traits!)
    scales = tp_pit["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    near8 = (tp_pit["score_fjoint"].to_numpy(float) < tp_pit["thr"].to_numpy(float)) & (tp_pit["score_fjoint"].to_numpy(float) + 0.08 * scales >= tp_pit["thr"].to_numpy(float)) & (~tp_pit["is_untrig"].fillna(False).to_numpy(bool)) & np.isfinite(tp_pit["net_ret_080"].to_numpy(float))
    exist_v3 = set(zip(pkg["v3_s62"]["buy_date"].astype(str).str[:10], pkg["v3_s62"]["code6"].astype(str).str.zfill(6)))
    nm_specs = [
        ("B_T2Exp_KPL_MAX60_ge04_8pct", tp_pit["pit_kpl_max_excorr_60d"] >= 0.4),
        ("B_T2Exp_KPL_MAX60_ge05_8pct", tp_pit["pit_kpl_max_excorr_60d"] >= 0.5),
        ("B_T2Exp_CSRC_EX60_ge04_8pct", tp_pit["pit_csrc_excorr_60d"] >= 0.4),
        ("B_T2Exp_KPL_DAYS_ge5_EX03_8pct", (tp_pit["pit_kpl_days_250d"] >= 5) & (tp_pit["pit_kpl_max_excorr_60d"] >= 0.3)),
        ("B_T2Exp_REV_YOY_ge30_8pct", tp_pit["pit_rev_yoy"] >= 30.0),
        ("B_T2Exp_REV_ACCEL_ge20_8pct", tp_pit["pit_rev_accel"] >= 20.0),
        ("B_T2Exp_TURNAROUND_8pct", tp_pit["pit_np_turnaround"] == 1),
        ("B_T2Exp_INST_ge10_8pct", tp_pit["fund_cnt_strict_pit"] >= 10),
        ("B_T2Exp_BIZ_PURE_ge07_8pct", tp_pit["pit_biz_top1_pct"] >= 0.7),
        ("B_T2Exp_COMBO_RESON_REV20_8pct", (tp_pit["pit_kpl_max_excorr_60d"] >= 0.3) & (tp_pit["pit_rev_yoy"] >= 20.0)),
    ]
    for tnm, tmk in nm_specs:
        m = near8 & tmk.fillna(False).to_numpy(bool) & (tp_pit["buy_date"] >= "2025-02-13").to_numpy(bool) & (tp_pit["buy_date"] <= pkg["hi_dt"]).to_numpy(bool)
        cand = tp_pit.loc[m].copy()
        cand["score"] = (tp_pit["score_fjoint"].to_numpy(float) + 0.08 * scales)[m]
        cand["gross_ret"] = (1.0 + cand["net_ret_080"].astype(float)) / 0.992 - 1.0
        if not cand.empty:
            cand = cand[~cand.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in exist_v3, axis=1)]
        t2_add = p3.prepare_tier2_candidates(cand, "s_pit_nm_rescue", ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], min_amt_t=0.0, sub_prio=2.0) if not cand.empty else pd.DataFrame()
        t2_exp = pd.concat([pkg["t2_m3_s62"], t2_add], ignore_index=True).drop_duplicates(subset=["buy_date", "code6"]) if not t2_add.empty else pkg["t2_m3_s62"]
        res = run_s62_5y(pkg["v2_s62"], pkg["v3_s62"], t2_exp, pkg, ctx, fee_bps=120.0)
        res["cand_n"] = len(t2_add)
        rows.append({"tag": "StrictPIT_TrackB", "variant": tnm, "comp_days_t1": comp_days, **res})
    return pd.DataFrame(rows)


def _nearmiss_grid(tp_pit: pd.DataFrame, pkg: dict, ctx: dict) -> pd.DataFrame:
    r3 = p3.run_s6_forward_mirror(pkg["v3_s62"], pkg["t2_m3_s62"], ctx["stk_map"], ctx["rk"], pkg["cal_m3"], ctx["prev_all"], ctx["hs300_map"], 120.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    busy = set()
    for rr in r3["tdf"].itertuples(index=False):
        bd, ed = str(rr.buy_date)[:10], str(rr.exit_date)[:10]
        for d in pkg["cal_m3"]:
            if bd <= d < ed:
                busy.add(d)
    tp = tp_pit.copy()
    tp["is_empty_slot"] = ~tp["buy_date"].isin(busy)
    tp["hs300_tr_ret"] = hs300_trade_excess(tp, pkg["hs300_map"])
    scales = tp["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    untrig = tp["is_untrig"].fillna(False).to_numpy(bool)
    ok_r = np.isfinite(tp["net_ret_120"].to_numpy(float))

    defs = [
        ("ALL_NEAR", pd.Series(True, index=tp.index)),
        ("KPL_MAX60_ge03", tp["pit_kpl_max_excorr_60d"] >= 0.3),
        ("KPL_MAX60_ge04", tp["pit_kpl_max_excorr_60d"] >= 0.4),
        ("KPL_MAX60_ge05", tp["pit_kpl_max_excorr_60d"] >= 0.5),
        ("KPL_MAX60_lt02", tp["pit_kpl_max_excorr_60d"] < 0.2),
        ("CSRC_EX60_ge03", tp["pit_csrc_excorr_60d"] >= 0.3),
        ("CSRC_EX60_ge04", tp["pit_csrc_excorr_60d"] >= 0.4),
        ("CSRC_EX60_lt01", tp["pit_csrc_excorr_60d"] < 0.1),
        ("KPL_DAYS_ge5_EX03", (tp["pit_kpl_days_250d"] >= 5) & (tp["pit_kpl_max_excorr_60d"] >= 0.3)),
        ("REV_YOY_ge30", tp["pit_rev_yoy"] >= 30.0),
        ("REV_ACCEL_ge20", tp["pit_rev_accel"] >= 20.0),
        ("NP_TURNAROUND", tp["pit_np_turnaround"] == 1),
        ("INST_ge10", tp["fund_cnt_strict_pit"] >= 10),
        ("INST_ZERO", tp["fund_cnt_strict_pit"] == 0),
        ("BIZ_PURE_ge07", tp["pit_biz_top1_pct"] >= 0.7),
        ("RFM_ge30", tp["real_free_mcap_yi"] >= 30.0),
        ("COMBO_EX03_REV20", (tp["pit_kpl_max_excorr_60d"] >= 0.3) & (tp["pit_rev_yoy"] >= 20.0)),
    ]
    rows = []
    for width in (0.05, 0.08, 0.10, 0.12):
        nm_m = (tp["score_fjoint"].to_numpy(float) < tp["thr"].to_numpy(float)) & (tp["score_fjoint"].to_numpy(float) + width * scales >= tp["thr"].to_numpy(float)) & (~untrig) & ok_r
        for fnm, fmk in defs:
            for slot_lbl in (("ALL", "EMPTY_SLOT_ONLY") if width == 0.08 else ("EMPTY_SLOT_ONLY",)):
                m = nm_m & fmk.fillna(False).to_numpy(bool) & (tp["is_empty_slot"].to_numpy(bool) if slot_lbl == "EMPTY_SLOT_ONLY" else True)
                d = tp.loc[m].copy()
                d25 = d[d["buy_date"] < "2026-01-01"]
                d26 = d[d["buy_date"] >= "2026-01-01"]
                sh = run_shadow_1slot(d, pkg["cal_m3"], ctx["hs300_map"]) if not d.empty else {}
                sa, s25, s26 = d15_stats(d, "net_ret_120"), d15_stats(d25, "net_ret_120"), d15_stats(d26, "net_ret_120")
                rows.append({
                    "tag": "StrictPIT_TrackB", "width": width, "filter": fnm, "slot_scope": slot_lbl,
                    "n_all": sa["n"], "wr_all%": sa["wr%"], "mean_all%": sa["mean%"], "ew_all%": sa["ew_day%"], "ex_hs%": sa["ex_hs_mean%"],
                    "n_25": s25["n"], "wr_25%": s25["wr%"], "mean_25%": s25["mean%"],
                    "n_26": s26["n"], "wr_26%": s26["wr%"], "mean_26%": s26["mean%"],
                    "sh_n": sh.get("n", 0), "sh_nav120": sh.get("nav120", 1.0), "sh_nav25": sh.get("nav25", 1.0), "sh_nav26": sh.get("nav26", 1.0), "sh_mdd%": sh.get("mdd120", 0.0),
                })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    pkg = load_s62_ssot(verify_sha=True)
    ctx = build_s62_ctx(pkg)
    pit = pd.read_parquet(OUT / "pit_features_keyed.parquet")
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit["pit_date"] = pit["pit_date"].astype(str).str[:10]

    trades = _attach_pit(load_all_ssot_trades(pkg), pit, pkg["prev_all"])
    trig = trades[~trades["is_untrig"].fillna(False).astype(bool)].copy().reset_index(drop=True)
    print(f"[TrackB] trig={len(trig)} | rev_yoy_ok={trig['pit_rev_yoy'].notna().mean():.3f} | kpl60_ok={trig['pit_kpl_max_excorr_60d'].notna().mean():.3f}")

    # 1. Univariate tests across Dev1/Dev2/OOS/ALL
    uni_dfs = []
    specs = [
        ("pit_biz_top1_pct", [("<0.30", trig["pit_biz_top1_pct"] < 0.3), ("0.30-0.50", trig["pit_biz_top1_pct"].between(0.3, 0.5, inclusive="left")), ("0.50-0.80", trig["pit_biz_top1_pct"].between(0.5, 0.8, inclusive="left")), (">=0.80", trig["pit_biz_top1_pct"] >= 0.8)]),
        ("pit_emerging_add_365d", [("em_1", trig["pit_emerging_add_365d"] == 1), ("em_0", trig["pit_emerging_add_365d"] == 0)]),
        ("pit_csrc_excorr_60d", [("<0.10", trig["pit_csrc_excorr_60d"] < 0.1), ("0.10-0.25", trig["pit_csrc_excorr_60d"].between(0.1, 0.25, inclusive="left")), ("0.25-0.40", trig["pit_csrc_excorr_60d"].between(0.25, 0.4, inclusive="left")), (">=0.40", trig["pit_csrc_excorr_60d"] >= 0.4), ("missing", trig["pit_csrc_excorr_60d"].isna())]),
        ("pit_kpl_excorr_60d", [("NO_KPL", trig["pit_kpl_days_250d"].fillna(0) == 0), ("<0.10", trig["pit_kpl_excorr_60d"] < 0.1), ("0.10-0.25", trig["pit_kpl_excorr_60d"].between(0.1, 0.25, inclusive="left")), ("0.25-0.40", trig["pit_kpl_excorr_60d"].between(0.25, 0.4, inclusive="left")), (">=0.40", trig["pit_kpl_excorr_60d"] >= 0.4)]),
        ("pit_kpl_max_excorr_60d", [("<0.20", trig["pit_kpl_max_excorr_60d"] < 0.2), ("0.20-0.35", trig["pit_kpl_max_excorr_60d"].between(0.2, 0.35, inclusive="left")), ("0.35-0.50", trig["pit_kpl_max_excorr_60d"].between(0.35, 0.5, inclusive="left")), (">=0.50", trig["pit_kpl_max_excorr_60d"] >= 0.5), ("missing", trig["pit_kpl_max_excorr_60d"].isna())]),
        ("pit_kpl_days_250d", [("0_days", trig["pit_kpl_days_250d"].fillna(0) == 0), ("1-5d", trig["pit_kpl_days_250d"].between(1, 5)), ("6-20d", trig["pit_kpl_days_250d"].between(6, 20)), (">20d", trig["pit_kpl_days_250d"] > 20)]),
        ("pit_rev_yoy", [("<0%", trig["pit_rev_yoy"] < 0), ("0-20%", trig["pit_rev_yoy"].between(0, 20, inclusive="left")), ("20-50%", trig["pit_rev_yoy"].between(20, 50, inclusive="left")), (">=50%", trig["pit_rev_yoy"] >= 50)]),
        ("pit_rev_accel", [("<-10pp", trig["pit_rev_accel"] < -10), ("-10..10pp", trig["pit_rev_accel"].between(-10, 10)), ("10..30pp", trig["pit_rev_accel"].between(10, 30, inclusive="right")), (">30pp", trig["pit_rev_accel"] > 30)]),
        ("pit_np_inflection_diag", [("loss_1_diag", trig["pit_is_loss"] == 1), ("profit_0", trig["pit_is_loss"] == 0), ("turnaround_1", trig["pit_np_turnaround"] == 1), ("loss_narrow_1", trig["pit_np_loss_narrow"] == 1)]),
        ("pit_np_yoy", [("<0%", trig["pit_np_yoy"] < 0), ("0-30%", trig["pit_np_yoy"].between(0, 30, inclusive="left")), ("30-100%", trig["pit_np_yoy"].between(30, 100, inclusive="left")), (">=100%", trig["pit_np_yoy"] >= 100)]),
        ("pit_real_free_mcap_yi", [("<15", trig["real_free_mcap_yi"] < 15), ("15-25", trig["real_free_mcap_yi"].between(15, 25, inclusive="left")), ("25-50", trig["real_free_mcap_yi"].between(25, 50, inclusive="left")), ("50-150", trig["real_free_mcap_yi"].between(50, 150, inclusive="left")), (">=150", trig["real_free_mcap_yi"] >= 150)]),
        ("pit_fund_cnt_strict", [("0_deserted", trig["fund_cnt_strict_pit"] == 0), ("1-5", trig["fund_cnt_strict_pit"].between(1, 5)), ("6-20", trig["fund_cnt_strict_pit"].between(6, 20)), (">20", trig["fund_cnt_strict_pit"] > 20)]),
        ("pit_top50_pm_cnt", [("pm_0", trig["top50_pm_curr_yr_cnt"].fillna(0) == 0), ("pm_ge1", trig["top50_pm_curr_yr_cnt"] >= 1)]),
        ("pit_gm_chg_yoy", [("<-3pp", trig["pit_gm_chg_yoy"] < -3), ("-3..3pp", trig["pit_gm_chg_yoy"].between(-3, 3)), (">3pp", trig["pit_gm_chg_yoy"] > 3)]),
    ]
    for gnm, mks in specs:
        uni_dfs.append(_win_table(trig, gnm, mks))
    pd.concat(uni_dfs, ignore_index=True).to_csv(OUT / "track_b_univariate_tests.csv", index=False)

    # 2. Per-strategy matrix (all 14)
    _per_strategy_matrix(trig).to_csv(OUT / "track_b_per_strategy_matrix.csv", index=False)

    # 3. Near-miss + S6.2 ablation
    tp = pickle.load(open(TPOOL_PKL, "rb"))["tpool"].copy()
    tp["buy_date"] = tp["buy_date"].astype(str).str[:10]
    tp["sig_date"] = tp["sig_date"].astype(str).str[:10]
    tp["exit_date"] = tp["exit_date"].astype(str).str[:10]
    tp_pit = _attach_pit(tp, pit, pkg["prev_all"])

    t_abl = _s62_ablation(pkg, ctx, pit, tp_pit)
    t_abl.to_csv(OUT / "track_b_s62_portfolio_ablation.csv", index=False)

    t_nm = _nearmiss_grid(tp_pit, pkg, ctx)
    t_nm.to_csv(OUT / "track_b_nearmiss_rescue.csv", index=False)

    b = t_abl.iloc[0]
    print(f"[TrackB BASELINE] M2: n={b['n_M2']} nav120={b['nav_M2']} mdd={b['mdd_M2%']}% | M3: n={b['n_M3']} nav120={b['nav_M3']} (25:{b['nav_25']}/26:{b['nav_26']})")
    print(f"[DONE Track B] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
