#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD051 Scorecards: Mode 1 (IS-Locked Rerank+Penalty), Mode 2 (Edge Promotion), Mode 3 (Expanding WF Delta + 2024-12-31 Truncation Proof)."""

import math
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"
RD036_P2 = f"{SIM}/backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"
RD028 = f"{SIM}/backtests_astock2/rd028_old_hot_stock_6strat_5y_20261125"

for p in (WAVE1, RD036_P2, RD028):
    if p not in sys.path:
        sys.path.insert(0, p)

import _wf_core as wfc
import _common_rd036 as cm36
import step4_mod_rules_and_sim as m1

WF_FEATURES = [
    "hist_zt_n", "hist_zt_next1d_ret", "hist_zt_lianban_rate", "hist_zt_damian_rate", "hist_zt_last3_ret",
    "zt_next1d_ret_eb_m5", "zt_damian_eb_m5",
    "same_scene_n", "same_scene_is_new_face", "same_scene_t0_intr", "same_scene_zt_rate",
    "same_scene_t1_ret", "same_scene_damian_rate", "same_scene_ret_eb_m3", "same_scene_g10_ret_eb_m3",
    "knn1_k5_t0_intr", "knn1_k5_t1_ret", "knn1_k5_damian_rate", "knn1_k5_ret_eb_m5",
    "knn2_k5_t0_intr", "knn2_k5_t1_ret", "knn2_k5_damian_rate", "knn2_k5_ret_eb_m3",
]

MODE1_RULES = [
    ("M1_SameScene_Bid", "SameScene EB>2.5%&dm<25%:+w, dm>=40%|ret<-2%:-w"),
    ("M1_SameScene_DamianPen", "SameScene n>=2 & (dm>=45% | t1_ret<=-2%):-w"),
    ("M1_Scumbag_HardVeto", "SameScene n>=2 & (dm>=50% | t1_ret<=-3%):-2w"),
    ("M1_KNN2_Bid", "KNN2 n>=3: eb>=2.5%:+w, dm>=45%|t1<=-2%:-w"),
    ("M1_KNN1_T0_Bid", "KNN1 n>=3: t0>=1.5%:+w, dm>=45%:-w"),
    ("M1_ZT_DamianPen", "ZT n>=3 & dm>=40%:-w"),
    ("M1_ZT_LianbanAntiCrowd", "ZT n>=5: lianban<15%:+w, lianban>=35%:-w"),
    ("M1_Composite_SelfMem", "0.5*(SameScene+KNN2) good:+w, scumbag:-w"),
]

MODE1_WEIGHTS = {
    "1to2": [10.0, 20.0],
    "2to3": [5.0, 10.0],
    "3to4": [5.0, 10.0],
    "high": [5.0, 10.0],
    "pry": [5.0, 10.0],
    "20cm": [4.0, 8.0, 12.0],
}

PASS_THRESH = {"1to2": 304.8, "2to3": 90.0, "3to4": 90.0, "high": 88.0, "pry": 165.0, "20cm": 82.0}


def compute_mode1_delta(df: pd.DataFrame, rule_id: str, w: float) -> np.ndarray:
    n_ss = df["same_scene_n"].fillna(0).to_numpy(float)
    r_ss_eb = df["same_scene_ret_eb_m3"].fillna(0.0).to_numpy(float)
    r_ss = df["same_scene_t1_ret"].fillna(0.0).to_numpy(float)
    dm_ss = df["same_scene_damian_rate"].fillna(0.0).to_numpy(float)

    n_k2 = df["knn2_k5_n"].fillna(0).to_numpy(float)
    r_k2_eb = df["knn2_k5_ret_eb_m3"].fillna(0.0).to_numpy(float)
    r_k2 = df["knn2_k5_t1_ret"].fillna(0.0).to_numpy(float)
    dm_k2 = df["knn2_k5_damian_rate"].fillna(0.0).to_numpy(float)

    n_k1 = df["knn1_k5_n"].fillna(0).to_numpy(float)
    t0_k1 = df["knn1_k5_t0_intr"].fillna(0.0).to_numpy(float)
    dm_k1 = df["knn1_k5_damian_rate"].fillna(0.0).to_numpy(float)

    n_zt = df["hist_zt_n"].fillna(0).to_numpy(float)
    dm_zt = df["hist_zt_damian_rate"].fillna(0.0).to_numpy(float)
    lb_zt = df["hist_zt_lianban_rate"].fillna(0.0).to_numpy(float)

    if rule_id == "M1_SameScene_Bid":
        good = (n_ss >= 2) & (r_ss_eb >= 0.025) & (dm_ss < 0.25)
        bad = (n_ss >= 2) & ((dm_ss >= 0.40) | (r_ss <= -0.02))
        return np.where(good, w, np.where(bad, -w, 0.0))
    if rule_id == "M1_SameScene_DamianPen":
        bad = (n_ss >= 2) & ((dm_ss >= 0.45) | (r_ss <= -0.02))
        return np.where(bad, -w, 0.0)
    if rule_id == "M1_Scumbag_HardVeto":
        bad = (n_ss >= 2) & ((dm_ss >= 0.50) | (r_ss <= -0.03))
        return np.where(bad, -2.0 * w, 0.0)
    if rule_id == "M1_KNN2_Bid":
        good = (n_k2 >= 3) & (r_k2_eb >= 0.025) & (dm_k2 < 0.25)
        bad = (n_k2 >= 3) & ((dm_k2 >= 0.45) | (r_k2 <= -0.02))
        return np.where(good, w, np.where(bad, -w, 0.0))
    if rule_id == "M1_KNN1_T0_Bid":
        good = (n_k1 >= 3) & (t0_k1 >= 0.015) & (dm_k1 < 0.25)
        bad = (n_k1 >= 3) & (dm_k1 >= 0.45)
        return np.where(good, w, np.where(bad, -w, 0.0))
    if rule_id == "M1_ZT_DamianPen":
        bad = (n_zt >= 3) & (dm_zt >= 0.40)
        return np.where(bad, -w, 0.0)
    if rule_id == "M1_ZT_LianbanAntiCrowd":
        good = (n_zt >= 5) & (lb_zt < 0.15)
        bad = (n_zt >= 5) & (lb_zt >= 0.35)
        return np.where(good, w, np.where(bad, -w, 0.0))
    if rule_id == "M1_Composite_SelfMem":
        good = (n_ss >= 2) & (r_ss_eb >= 0.02) & (dm_ss < 0.25) & (n_k2 >= 3) & (r_k2_eb >= 0.01)
        bad = ((n_ss >= 2) & (dm_ss >= 0.45)) | ((n_k2 >= 3) & (dm_k2 >= 0.45))
        return np.where(good, w, np.where(bad, -w, 0.0))
    raise ValueError(rule_id)


def compute_mode2_edge_promote(df: pd.DataFrame, st: str, rule_id: str) -> np.ndarray:
    """Mode 2: Promote ONLY edge candidates (is_pass_official==0 & sim_ok==1) with strong good gene."""
    n_ss = df["same_scene_n"].fillna(0).to_numpy(float)
    r_ss = df["same_scene_t1_ret"].fillna(0.0).to_numpy(float)
    dm_ss = df["same_scene_damian_rate"].fillna(0.0).to_numpy(float)
    n_k2 = df["knn2_k5_n"].fillna(0).to_numpy(float)
    r_k2 = df["knn2_k5_t1_ret"].fillna(0.0).to_numpy(float)
    dm_k2 = df["knn2_k5_damian_rate"].fillna(0.0).to_numpy(float)
    sc = df["orig_score"].to_numpy(float)
    is_edge = (df["is_pass_official"].to_numpy(int) == 0) & (df["sim_ok"].to_numpy(int) == 1)

    if rule_id == "M2_Edge_SameScene_Strict":
        good = (n_ss >= 2) & (r_ss >= 0.02) & (dm_ss < 0.25)
    elif rule_id == "M2_Edge_KNN2_Strict":
        good = (n_k2 >= 3) & (r_k2 >= 0.02) & (dm_k2 < 0.25)
    else:
        raise ValueError(rule_id)

    thr = PASS_THRESH[st]
    if st == "20cm":
        near = (sc >= 76.0) & (sc < 82.0)
        boost = 6.0
    elif st == "1to2":
        near = (sc >= 285.0) & (sc < 305.0)
        boost = 20.0
    else:
        near = (sc >= thr - 10.0) & (sc < thr)
        boost = 10.0
    return np.where(is_edge & good & near, boost, 0.0)


def _eval_standalone_windows(slot_df: pd.DataFrame, cal_5y: list[str]) -> dict:
    """Fast exact MTM & trade summary over FULL_5Y, IS_2124, WF_2326, OOS_2526, Y2026."""
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    if not slot_df.empty:
        for r in slot_df.itertuples(index=False):
            segs = getattr(r, "mtm_5y_030", None)
            if segs:
                for ti, m in segs:
                    if 0 <= int(ti) < T:
                        day_mult[int(ti)] *= float(m)
            else:
                bi, ei = idx_5y.get(str(r.buy_date)[:10]), idx_5y.get(str(r.exit_date)[:10])
                if bi is not None and ei is not None and ei > bi:
                    day_mult[bi : ei + 1] *= (1.0 + float(r.net_ret_030)) ** (1.0 / (ei - bi + 1))
    dr = day_mult - 1.0

    def _w(sdt: str, edt: str) -> dict:
        pos = [i for i, d in enumerate(cal_5y) if sdt <= d <= edt]
        dw = dr[pos]
        sd = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
        sh = float(np.mean(dw) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
        sub = slot_df[slot_df["buy_date"].between(sdt, edt)] if not slot_df.empty else slot_df
        rets = sub["net_ret_030"].to_numpy(float) if not sub.empty else np.array([])
        nav = float(np.prod(1.0 + rets)) if len(rets) else 1.0
        sr = np.sort(rets)
        ex3 = float(np.prod(1.0 + sr[:-3])) if len(rets) > 3 else 1.0
        ex5 = float(np.prod(1.0 + sr[:-5])) if len(rets) > 5 else 1.0
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        return {"n": int(len(rets)), "wr": round(wr, 2), "nav": round(nav, 4), "ex3": round(ex3, 4), "ex5": round(ex5, 4), "sh": round(sh, 3)}

    return {
        "FULL_5Y": _w("2021-11-16", "2026-11-16"),
        "IS_2124": _w("2021-11-16", "2024-12-31"),
        "WF_2326": _w("2023-01-03", "2026-11-16"),
        "OOS_2526": _w("2025-01-01", "2026-11-16"),
        "Y2026": _w("2026-01-01", "2026-11-16"),
    }


def _sim_strategy_with_delta(st: str, pool_df: pd.DataFrame, delta: np.ndarray, cm20_thr: float = 82.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = pool_df["orig_score"].to_numpy(float) + delta
    if st == "20cm":
        m = pool_df["can_buy_hygiene"].fillna(True).to_numpy(bool) & np.isfinite(sc) & (sc >= cm20_thr)
        sub = pool_df[m].copy()
        if sub.empty:
            return sub, sub
        sub["_sc_adj"] = sc[m]
        srt = sub.sort_values(["buy_date", "_sc_adj", "code"], ascending=[True, False, True], kind="mergesort")
        t_idx, fd = [], ""
        for r in srt.itertuples():
            if (not fd) or (r.buy_date > fd):
                t_idx.append(r.Index)
                fd = str(r.exit_date)
        return sub.reset_index(drop=True), srt.loc[t_idx].copy().reset_index(drop=True)
    return cm36.sim_strategy(st, pool_df, sc, wf_only=False)


def run_mode3_wf_for_strategy(df_st: pd.DataFrame, st: str, max_delta: int) -> tuple[pd.DataFrame, dict]:
    """Run strict exit_date < t Expanding WF Delta Scorecard on RD051 features."""
    min_tr = 20 if st == "high" else 40
    min_rare = 15 if st == "high" else 25
    can_buy = (df_st["sim_ok"].to_numpy(int) == 1) & df_st["net_ret_030"].notna().to_numpy(bool)
    df_run = df_st.copy()
    df_run["net_ret"] = df_run["net_ret_030"].astype(float)
    out_df, meta = wfc.run_expanding_scorecard_loop(
        df_run,
        feature_cols=WF_FEATURES,
        mode="delta_patch",
        wf_start_date="2023-01-03",
        min_warmup_trades=min_tr,
        min_warmup_trades_rare=min_rare,
        min_warmup_months=12,
        recalc_freq="monthly",
        top_k=6,
        min_k=2,
        max_corr=0.65,
        min_t_stat=1.0,
        shrink_tau=20.0,
        max_delta=max_delta,
        orig_score_col="orig_score",
        max_corr_orig=0.65,
        can_buy_mask=can_buy,
        save_snapshot_freq="monthly",
    )
    return out_df, meta


def run_all_standalone_and_wf(cache: dict, feat_df: pd.DataFrame) -> dict:
    cal_5y = cache["cal_5y"]
    pools_ext = cache["pools_ext"]

    # Map features onto pools_ext[st] in exact row order
    feat_map = {}
    f_cols_keep = ["c6", "bd", "strategy"] + list(dict.fromkeys(
        WF_FEATURES + [
            "same_scene_ret_eb_m3", "knn2_k5_ret_eb_m3", "hist_zt_lianban_rate",
            "knn2_k5_n", "knn1_k5_n", "is_pass_official",
        ]
    ))
    for st, g in feat_df[f_cols_keep].groupby("strategy"):
        feat_map[st] = g.drop(columns=["strategy"])

    enriched_pools: dict[str, pd.DataFrame] = {}
    for st in cm36.ALL6:
        dp = pools_ext[st].copy()
        dp["c6"] = dp["code"].astype(str).str.zfill(6)
        dp["bd"] = dp["buy_date"].astype(str).str[:10]
        # Drop any overlapping column before merge
        mcols = [c for c in feat_map[st].columns if c not in ("c6", "bd")]
        dp = dp.drop(columns=[c for c in mcols if c in dp.columns], errors="ignore")
        dp = dp.merge(feat_map[st], on=["c6", "bd"], how="left")
        assert len(dp) == len(pools_ext[st]), f"Merge len mismatch on {st}"
        enriched_pools[st] = dp

    # 1. Mode 1 IS-first Grid & Lock
    mode1_rows = []
    mode1_locked_deltas: dict[str, np.ndarray] = {}
    mode1_locked_info: dict[str, dict] = {}
    base_stand = {}

    for st in cm36.ALL6:
        dp = enriched_pools[st]
        _, sl_b = _sim_strategy_with_delta(st, dp, np.zeros(len(dp)), cm20_thr=82.0)
        wb = _eval_standalone_windows(sl_b, cal_5y)
        base_stand[st] = wb
        b_is = wb["IS_2124"]
        b_keys_is = set(zip(sl_b[sl_b["buy_date"] <= "2024-12-31"]["buy_date"], sl_b[sl_b["buy_date"] <= "2024-12-31"]["code"]))

        best_score = -999.0
        best_rule = None
        best_delta = np.zeros(len(dp), dtype=float)
        for rid, desc in MODE1_RULES:
            for w in MODE1_WEIGHTS[st]:
                dvec = compute_mode1_delta(dp, rid, w)
                _, sl = _sim_strategy_with_delta(st, dp, dvec, cm20_thr=82.0)
                wm = _eval_standalone_windows(sl, cal_5y)
                m_is = wm["IS_2124"]
                keys_is = set(zip(sl[sl["buy_date"] <= "2024-12-31"]["buy_date"], sl[sl["buy_date"] <= "2024-12-31"]["code"]))
                n_chg_is = len(b_keys_is ^ keys_is)
                is_suff = m_is["n"] >= max(6, int(round(0.75 * b_is["n"])))
                is_beat = (
                    n_chg_is > 0 and is_suff
                    and m_is["sh"] > b_is["sh"] + 1e-4
                    and m_is["ex3"] > b_is["ex3"] * 1.0001
                    and m_is["nav"] > b_is["nav"] * 1.0001
                )
                rk_sc = (
                    (m_is["sh"] - b_is["sh"]) * 2.0
                    + math.log(max(1e-9, m_is["ex3"]) / max(1e-9, b_is["ex3"]))
                    + 0.5 * math.log(max(1e-9, m_is["nav"]) / max(1e-9, b_is["nav"]))
                ) if (n_chg_is > 0 and is_suff) else -999.0
                mode1_rows.append({
                    "strategy": st, "rule": rid, "w": w, "n_chg_is": n_chg_is, "strict_is_beat": is_beat,
                    "is_rank_score": round(rk_sc, 4),
                    "is_n": m_is["n"], "is_nav": m_is["nav"], "is_ex3": m_is["ex3"], "is_sh": m_is["sh"],
                    "oos_n": wm["OOS_2526"]["n"], "oos_nav": wm["OOS_2526"]["nav"], "oos_ex3": wm["OOS_2526"]["ex3"], "oos_sh": wm["OOS_2526"]["sh"],
                    "y26_nav": wm["Y2026"]["nav"], "full_nav": wm["FULL_5Y"]["nav"], "full_sh": wm["FULL_5Y"]["sh"],
                    "base_is_nav": b_is["nav"], "base_oos_nav": wb["OOS_2526"]["nav"], "base_y26_nav": wb["Y2026"]["nav"],
                })
                if is_beat and rk_sc > best_score:
                    best_score = rk_sc
                    best_rule = (rid, w, wm, n_chg_is)
                    best_delta = dvec

        mode1_locked_deltas[st] = best_delta
        if best_rule is not None:
            mode1_locked_info[st] = {"rule": best_rule[0], "w": best_rule[1], "n_chg_is": best_rule[3], "wm": best_rule[2], "locked_improved": True}
        else:
            mode1_locked_info[st] = {"rule": "NONE_KEEP_BASE", "w": 0.0, "n_chg_is": 0, "wm": wb, "locked_improved": False}

    # 2. Mode 2 Edge Promotion cohort audit
    mode2_rows = []
    mode2_deltas: dict[str, np.ndarray] = {}
    for st in cm36.ALL6:
        dp = enriched_pools[st]
        for rid in ("M2_Edge_SameScene_Strict", "M2_Edge_KNN2_Strict"):
            d2 = compute_mode2_edge_promote(dp, st, rid)
            if rid == "M2_Edge_SameScene_Strict":
                mode2_deltas[st] = d2
            prom = dp[d2 > 0]
            p_is = prom[prom["bd"] <= "2024-12-31"]
            p_oos = prom[prom["bd"] >= "2025-01-01"]
            _, sl_m2 = _sim_strategy_with_delta(st, dp, d2, cm20_thr=82.0)
            wm2 = _eval_standalone_windows(sl_m2, cal_5y)
            mode2_rows.append({
                "strategy": st, "rule": rid,
                "n_prom_all": int(len(prom)),
                "prom_wr_all": round(float((prom["net_ret_030"] > 0).mean() * 100.0), 2) if len(prom) else np.nan,
                "prom_mean_all_pp": round(float(prom["net_ret_030"].mean() * 100.0), 2) if len(prom) else np.nan,
                "n_prom_is": int(len(p_is)),
                "prom_mean_is_pp": round(float(p_is["net_ret_030"].mean() * 100.0), 2) if len(p_is) else np.nan,
                "n_prom_oos": int(len(p_oos)),
                "prom_wr_oos": round(float((p_oos["net_ret_030"] > 0).mean() * 100.0), 2) if len(p_oos) else np.nan,
                "prom_mean_oos_pp": round(float(p_oos["net_ret_030"].mean() * 100.0), 2) if len(p_oos) else np.nan,
                "stand_oos_nav": wm2["OOS_2526"]["nav"], "base_oos_nav": base_stand[st]["OOS_2526"]["nav"],
                "stand_full_nav": wm2["FULL_5Y"]["nav"], "base_full_nav": base_stand[st]["FULL_5Y"]["nav"],
            })

    # 3. Mode 3 Expanding Walk-Forward Delta + 2024-12-31 Truncation Proof
    mode3_rows = []
    wf_deltas: dict[str, np.ndarray] = {}
    wf_trunc_audit = {}
    for st in cm36.ALL6:
        dp = enriched_pools[st]
        md = 20 if st == "1to2" else 10
        out_full, meta_full = run_mode3_wf_for_strategy(dp, st, max_delta=md)
        d_wf = out_full["wf_delta_score"].fillna(0.0).to_numpy(float)
        wf_deltas[st] = d_wf

        # Physical truncation at 2024-12-31
        dp_tr = dp[dp["bd"] <= "2024-12-31"].copy().reset_index(drop=True)
        out_tr, _ = run_mode3_wf_for_strategy(dp_tr, st, max_delta=md)
        f_sub = out_full[out_full["bd"] <= "2024-12-31"].sort_values(["bd", "c6"]).reset_index(drop=True)
        t_sub = out_tr.sort_values(["bd", "c6"]).reset_index(drop=True)
        diff_wf = float(np.max(np.abs(f_sub["wf_delta_score"].fillna(0.0).to_numpy(float) - t_sub["wf_delta_score"].fillna(0.0).to_numpy(float))))
        assert diff_wf == 0.0, f"WF truncation mismatch on {st}: {diff_wf}"
        wf_trunc_audit[st] = {"n_le_2024": int(len(t_sub)), "max_abs_diff": diff_wf, "actual_wf_start": meta_full["wf_actual_start"]}

        _, sl_wf = _sim_strategy_with_delta(st, dp, d_wf, cm20_thr=82.0)
        wm3 = _eval_standalone_windows(sl_wf, cal_5y)
        wb = base_stand[st]
        last_factors = [(f["name"], f["t_cluster"], f["bin_pts"]) for f in (meta_full["latest_scorecard"] or {}).get("factors", [])]
        mode3_rows.append({
            "strategy": st, "max_delta": md, "wf_start": meta_full["wf_actual_start"], "n_rebuilds": meta_full["n_rebuilds"],
            "base_wf_nav": wb["WF_2326"]["nav"], "wf_nav": wm3["WF_2326"]["nav"],
            "base_wf_sh": wb["WF_2326"]["sh"], "wf_sh": wm3["WF_2326"]["sh"],
            "base_oos_nav": wb["OOS_2526"]["nav"], "oos_nav": wm3["OOS_2526"]["nav"],
            "base_oos_sh": wb["OOS_2526"]["sh"], "oos_sh": wm3["OOS_2526"]["sh"],
            "base_y26_nav": wb["Y2026"]["nav"], "y26_nav": wm3["Y2026"]["nav"],
            "latest_factors": str(last_factors),
        })

    return {
        "enriched_pools": enriched_pools,
        "base_stand": base_stand,
        "mode1_df": pd.DataFrame(mode1_rows),
        "mode1_locked_deltas": mode1_locked_deltas,
        "mode1_locked_info": mode1_locked_info,
        "mode2_df": pd.DataFrame(mode2_rows),
        "mode2_deltas": mode2_deltas,
        "mode3_df": pd.DataFrame(mode3_rows),
        "wf_deltas": wf_deltas,
        "wf_trunc_audit": wf_trunc_audit,
    }
