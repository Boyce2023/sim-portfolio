#!/usr/bin/env python3
"""
S1_V41 (Policy Bottom Rapid Reversal) Double-Audit & Live-Seal Helpers.
Strict PIT, memory-safe (< 1.8 GB RSS), zero upstream mutations.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
S1_SUPP_DIR = REFINERY / "s1_policy_bottom/s1_supp_pair_triple_and_weekly1000"
SHARED_DIR = REFINERY / "shared_audit_engine"
SEAL_DIR = REFINERY / "s1_policy_bottom/s1_v4_final_seal"
W567A_DIR = REFINERY / "s1_policy_bottom/w567a_entry_exit_hold_grid"
W2A_CACHE = REFINERY / "s1_policy_bottom/w2a_500_pv_chip_pm_factors/_cache/w2a_top60_factors"
W2B_CACHE = REFINERY / "s1_policy_bottom/w2b_550_policy_heat_buyside_factors/_cache/w2b_top60_factors"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
NT_DAILY_PARQ = ROOT / "output/csrc_policy_100factors_20261114/national_team/etf_national_team_daily.parquet"
PB_DAILY_PARQ = REFINERY / "s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
W1B_DAILY_PARQ = REFINERY / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
NL_BELL_DIR = REFINERY / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"
TODAY_FEAT_PARQ = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
TODAY_IDX_JSON = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_indices.json"
AUCTION_DB = SIM / "data/auction/auction.db"
STMT_3S_PARQ = SIM / "data/a_three_statements_pit_2015_2026.parquet"

for p in (str(S1_SUPP_DIR), str(SHARED_DIR), str(SEAL_DIR), str(W567A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import supp_engine as se  # noqa: E402
import step3b_v41_seal_trunc_and_redteam as s3b  # noqa: E402
import pit_kill_switch_v4 as ks_mod  # noqa: E402
import v4_universal_double_audit as da  # noqa: E402


import resource


def rss_mb() -> float:
    return da.rss_mb()


def peak_rss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0), 1)


def make_fast_by_ticker(env: se.SuppEnv) -> dict[str, dict]:
    return {
        str(tk): {
            "d": env.dates,
            "d_to_i": env.d2i,
            "adj_open": env.adj_open[:, j],
            "adj_close": env.adj_c_ff[:, j],
        }
        for j, tk in enumerate(env.tickers)
    }


def sim_dual(
    env: se.SuppEnv,
    sh_cfg: dict,
    bu_cfg: dict,
    bps: int = 30,
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    w_sh: float = 0.25,
    max_t: int | None = None,
) -> tuple[dict, dict, dict]:
    bc, sc = se._cost_pair(bps)
    orig_tr = None
    if max_t is not None and max_t + 1 < env.T:
        orig_tr = env.triggers["Ladder_S1_F616"].copy()
        m = orig_tr.copy()
        m[max_t + 1 :] = False
        env.triggers["Ladder_S1_F616"] = m
    try:
        kw_sh = dict(sh_cfg)
        kw_sh["trigger_name"] = kw_sh.pop("trigger", "Ladder_S1_F616")
        kw_bu = dict(bu_cfg)
        kw_bu["trigger_name"] = kw_bu.pop("trigger", "Ladder_S1_F616")
        sh = se.simulate_supp(env, gap_lo=gap_lo, gap_hi=gap_hi, buy_cost=bc, sell_cost=sc, **kw_sh)
        bu = se.simulate_supp(env, gap_lo=gap_lo, gap_hi=gap_hi, buy_cost=bc, sell_cost=sc, **kw_bu)
        bl = s3b.build_blend_sim(env, sh, bu, w_sh, False)
        return sh, bu, bl
    finally:
        if orig_tr is not None:
            env.triggers["Ladder_S1_F616"] = orig_tr


def gk_summary(env: se.SuppEnv, by_tk: dict, trades_df: pd.DataFrame, bps: int = 30, d_end: str | None = None) -> dict:
    bc, sc = se._cost_pair(bps)
    end_dt = d_end or str(env.dates[-1])
    w10 = da.compute_window_metrics(env.dates, env.csi300_open, env.csi300_close, trades_df, "ret", by_tk, bc, sc, "2016-01-01", end_dt)
    wis = da.compute_window_metrics(env.dates, env.csi300_open, env.csi300_close, trades_df, "ret", by_tk, bc, sc, "2016-01-01", "2023-12-31")
    wo24 = da.compute_window_metrics(env.dates, env.csi300_open, env.csi300_close, trades_df, "ret", by_tk, bc, sc, "2024-01-01", end_dt)
    wo25 = da.compute_window_metrics(env.dates, env.csi300_open, env.csi300_close, trades_df, "ret", by_tk, bc, sc, "2025-01-01", end_dt)
    return {"10Y": w10, "IS1623": wis, "OOS2426": wo24, "OOS2526": wo25}


@contextmanager
def custom_shield_override(scale_fn):
    orig = se.compute_regime_scale_array
    se.compute_regime_scale_array = scale_fn
    try:
        yield
    finally:
        se.compute_regime_scale_array = orig


@contextmanager
def dynamic_coop_mu_override(env: se.SuppEnv, coop_by_year: dict[int, list[dict]]):
    orig_fn = env.get_supp_candidates

    def _wrapped(t: int, archetype: str, abl_cfg=None, w2b_weights=None, w3b_recipe=None, coop_terms=None, plateau_mult: float = 1.0):
        if coop_terms and any(isinstance(c, dict) and c.get("op") == "INV_U_RAW" for c in coop_terms):
            yr = int(str(env.dates[t])[:4])
            use_yr = max(2020, yr)
            if use_yr in coop_by_year:
                coop_terms = coop_by_year[use_yr]
        return orig_fn(t, archetype, abl_cfg=abl_cfg, w2b_weights=w2b_weights, w3b_recipe=w3b_recipe, coop_terms=coop_terms, plateau_mult=plateau_mult)

    env.get_supp_candidates = _wrapped
    try:
        yield
    finally:
        env.get_supp_candidates = orig_fn


def collect_active_pairs(env: se.SuppEnv, orig_buy_open: np.ndarray) -> tuple[list[int], list[int]]:
    is_entry_day, _, _ = se.build_entry_schedule(env, "Ladder_S1_F616", "ClusterRelay_Win5", "Slots_1", 0.65, 5)
    sig_ts = np.where(is_entry_day)[0] - 1
    sig_ts = sig_ts[(sig_ts >= 0) & (sig_ts + 1 < env.T)]
    cand_t, cand_j = [], []
    for t in sig_ts:
        elig = env.is_non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0) & orig_buy_open[t]
        for j in np.where(elig)[0]:
            cand_t.append(int(t))
            cand_j.append(int(j))
    return cand_t, cand_j


def run_killswitch_ablation(
    env: se.SuppEnv,
    by_tk: dict,
    cfgs: dict[str, tuple[dict, dict]],
    base_runs: dict[str, tuple[dict, dict, dict]],
) -> dict[str, Any]:
    """Run 12-rule KillSwitch HARD_KILL ablation (with & without replacement) + NL bell test."""
    orig_buy_open = env.buy_open.copy()
    cand_t, cand_j = collect_active_pairs(env, orig_buy_open)
    c_sig_dates = [env.dates[t] for t in cand_t]
    c_ent_dates = [env.dates[t + 1] for t in cand_t]
    c_codes = [env.tickers[j] for j in cand_j]

    ks_eng = ks_mod.KillSwitchEngine()
    out: dict[str, Any] = {"pool_size": len(cand_t), "modes": {}, "nl_bell_ablation": {}}
    hk_ent_by_mode: dict[str, np.ndarray] = {}

    try:
        for mode in ("fundamental_only", "full_pit"):
            ks_sig = ks_eng.evaluate_pairs(c_sig_dates, c_codes, mode=mode)
            ks_ent = ks_eng.evaluate_pairs(c_ent_dates, c_codes, mode=mode)
            hk_sig = ks_sig["hard_kill"].to_numpy(bool)
            hk_ent = ks_ent["hard_kill"].to_numpy(bool)
            hk_ent_by_mode[mode] = hk_ent

            mode_res: dict[str, Any] = {
                "pool_hits_sig_date": int(hk_sig.sum()),
                "pool_hits_ent_date": int(hk_ent.sum()),
                "pool_sig_vs_ent_diff": int((hk_sig != hk_ent).sum()),
                "configs": {},
            }

            # 1) Without replacement (cash when hit)
            for nm, (_, _, bl_base) in base_runs.items():
                tr_b = bl_base["trades"]
                ev_b = ks_eng.evaluate_pairs(tr_b["entry_date"].tolist(), tr_b["ticker"].tolist(), mode=mode)
                keep = ~ev_b["hard_kill"].to_numpy(bool)
                tr_norep = tr_b.loc[keep].copy()
                gk_nr = gk_summary(env, by_tk, tr_norep, 30)
                mode_res["configs"].setdefault(nm, {})["no_replacement"] = {
                    "n_trades": int(len(tr_norep)),
                    "n_dropped": int((~keep).sum()),
                    "gk_30bps": gk_nr,
                }

            # 2) With replacement (mask buy_open[sig_t, j] = False before slot selection)
            bo_mut = orig_buy_open.copy()
            for idx in np.where(hk_ent)[0]:
                bo_mut[cand_t[idx], cand_j[idx]] = False
            env.buy_open = bo_mut

            for nm, (shc, buc) in cfgs.items():
                _, _, bl_rep = sim_dual(env, shc, buc, 30)
                _, _, bl_rep80 = sim_dual(env, shc, buc, 80)
                gk_rep = gk_summary(env, by_tk, bl_rep["trades"], 30)
                gk_rep80 = gk_summary(env, by_tk, bl_rep80["trades"], 80)

                tr_b = base_runs[nm][2]["trades"]
                tr_k = bl_rep["trades"]
                kb = set(zip(tr_b["entry_date"], tr_b["ticker"], tr_b["leg"]))
                kk = set(zip(tr_k["entry_date"], tr_k["ticker"], tr_k["leg"]))
                drop = tr_b[tr_b.apply(lambda r: (r["entry_date"], r["ticker"], r["leg"]) not in kk, axis=1)]
                add = tr_k[tr_k.apply(lambda r: (r["entry_date"], r["ticker"], r["leg"]) not in kb, axis=1)]
                drop_ks = ks_eng.evaluate_pairs(drop["entry_date"].tolist(), drop["ticker"].tolist(), mode=mode)

                dropped_list = []
                for (_, dr), (_, kr) in zip(drop.iterrows(), drop_ks.iterrows()):
                    dropped_list.append({
                        "signal_date": str(dr["signal_date"]),
                        "entry_date": str(dr["entry_date"]),
                        "exit_date": str(dr["exit_date"]),
                        "ticker": str(dr["ticker"]),
                        "name": str(dr["name"]),
                        "leg": str(dr["leg"]),
                        "alloc_frac": round(float(dr["alloc_frac"]), 4),
                        "ret_pct": round(float(dr["ret"]) * 100.0, 2),
                        "hard_rules": str(kr["hard_rules"]),
                        "soft_rules": str(kr["soft_rules"]),
                        "evidence": str(kr["evidence"]),
                    })
                added_list = [
                    {
                        "signal_date": str(ar["signal_date"]),
                        "entry_date": str(ar["entry_date"]),
                        "exit_date": str(ar["exit_date"]),
                        "ticker": str(ar["ticker"]),
                        "name": str(ar["name"]),
                        "leg": str(ar["leg"]),
                        "alloc_frac": round(float(ar["alloc_frac"]), 4),
                        "ret_pct": round(float(ar["ret"]) * 100.0, 2),
                    }
                    for _, ar in add.iterrows()
                ]
                gk_base = gk_summary(env, by_tk, tr_b, 30)
                mode_res["configs"][nm]["with_replacement"] = {
                    "n_trades": int(len(tr_k)),
                    "sim_10y_pct": round(float((bl_rep["nav"][-1] - 1.0) * 100.0), 1),
                    "gk_30bps": gk_rep,
                    "gk_80bps_10y": gk_rep80["10Y"],
                    "net_delta_vs_no_ks": {
                        "d_10y_pp": round(gk_rep["10Y"]["ret_pct"] - gk_base["10Y"]["ret_pct"], 1),
                        "d_is_pp": round(gk_rep["IS1623"]["ret_pct"] - gk_base["IS1623"]["ret_pct"], 1),
                        "d_oos24_pp": round(gk_rep["OOS2426"]["ret_pct"] - gk_base["OOS2426"]["ret_pct"], 1),
                        "d_oos25_pp": round(gk_rep["OOS2526"]["ret_pct"] - gk_base["OOS2526"]["ret_pct"], 1),
                        "d_wr_pp": round(gk_rep["10Y"]["wr_pct"] - gk_base["10Y"]["wr_pct"], 1),
                        "d_mdd_pp": round(gk_rep["10Y"]["mdd_pct"] - gk_base["10Y"]["mdd_pct"], 1),
                        "d_calmar": round(gk_rep["10Y"]["calmar"] - gk_base["10Y"]["calmar"], 2),
                    },
                    "dropped_trades": dropped_list,
                    "replacement_trades": added_list,
                }
            out["modes"][mode] = mode_res
            env.buy_open = orig_buy_open
            del ks_sig, ks_ent, ev_b, tr_norep
            gc.collect()
    finally:
        env.buy_open = orig_buy_open
        ks_eng.close()
        del ks_eng
        gc.collect()

    # Check POLICY_BOTTOM nonlinear bell factors orthogonal value vs S1_V41 INV_U_RAW
    try:
        nl_meta = json.loads((NL_BELL_DIR / "_meta.json").read_text(encoding="utf-8"))
        nl_cols = [c for c in ("nl01_pb_raw_vol_120d_bell", "nl04_pb_raw_turn_60d_szinv", "nl19_pb_d2_cap_log_fmv_szinv") if (NL_BELL_DIR / f"{c}.npy").exists()]
        if nl_cols and list(nl_meta["codes"]) == list(env.codes):
            nl_mats = {c: np.load(NL_BELL_DIR / f"{c}.npy", mmap_mode="r") for c in nl_cols}
            sh_w2, bu_w2 = cfgs["W2"]
            orig_get = env.get_supp_candidates

            for test_nm, w_nl in [("nl01_0.20_both", {"nl01_pb_raw_vol_120d_bell": 0.20}), ("nl04_0.20_both", {"nl04_pb_raw_turn_60d_szinv": 0.20}), ("nl19_0.20_both", {"nl19_pb_d2_cap_log_fmv_szinv": 0.20}), ("combo_0.15_both", {c: 0.15 for c in nl_cols})]:
                def _nl_get(t, arch, abl_cfg=None, w2b_weights=None, w3b_recipe=None, coop_terms=None, plateau_mult=1.0, _w=w_nl):
                    idx, sc = orig_get(t, arch, abl_cfg=abl_cfg, w2b_weights=w2b_weights, w3b_recipe=w3b_recipe, coop_terms=coop_terms, plateau_mult=plateau_mult)
                    if len(idx) == 0:
                        return idx, sc
                    sc2 = sc.copy()
                    for fn, wt in _w.items():
                        v = np.nan_to_num(nl_mats[fn][t, idx].astype(np.float64), nan=0.0)
                        sc2 += wt * v
                    ord_i = np.argsort(-sc2, kind="mergesort")
                    return idx[ord_i].astype(np.int32), sc2[ord_i].astype(np.float64)

                env.get_supp_candidates = _nl_get
                _, _, bl_nl = sim_dual(env, sh_w2, bu_w2, 30)
                env.get_supp_candidates = orig_get
                gk_nl = gk_summary(env, by_tk, bl_nl["trades"], 30)
                out["nl_bell_ablation"][test_nm] = {
                    "n_trades": int(len(bl_nl["trades"])),
                    "sim_10y_pct": round(float((bl_nl["nav"][-1] - 1.0) * 100.0), 1),
                    "gk_10y_ret": gk_nl["10Y"]["ret_pct"],
                    "gk_10y_wr": gk_nl["10Y"]["wr_pct"],
                    "gk_10y_mdd": gk_nl["10Y"]["mdd_pct"],
                }
            del nl_mats
    except Exception as exc:
        out["nl_bell_ablation"]["error"] = str(exc)

    out["cand_t"] = cand_t
    out["cand_j"] = cand_j
    out["hk_ent_full_pit"] = hk_ent_by_mode["full_pit"]
    return out


def build_wave10a_valve_series(dates: np.ndarray) -> pd.DataFrame:
    """Exact stateful Wave 10A 3-Tier Cooling Valve + Fast Re-Entry Override (EOD T -> T+1)."""
    pb = pd.read_parquet(PB_DAILY_PARQ, columns=["date", "pct_above_ma60", "mkt_amt_pct250", "csi300_close", "csi300_ma60", "csi300_cc_ret", "ew_lvl", "v3_score_eod"])
    w1b = pd.read_parquet(W1B_DAILY_PARQ, columns=["date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d"])
    wk = pd.read_parquet(WEEKLY_PARQ, columns=["entry_date", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m"])
    wk = wk[wk["entry_date"].notna()].copy()
    wk["ed"] = wk["entry_date"].astype(str).str.slice(0, 10)
    wk = wk.sort_values("ed").drop_duplicates("ed")

    df = pd.DataFrame({"date": [str(d) for d in dates]})
    df = df.merge(pb.drop_duplicates("date"), on="date", how="left").merge(w1b.drop_duplicates("date"), on="date", how="left")
    df["_dt"] = pd.to_datetime(df["date"])
    wk["_dt"] = pd.to_datetime(wk["ed"])
    df = pd.merge_asof(df.sort_values("_dt"), wk[["_dt", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m"]].sort_values("_dt"), on="_dt", direction="backward")
    df["ew_ma20"] = df["ew_lvl"].rolling(20, min_periods=5).mean()
    df["ew_ma60"] = df["ew_lvl"].rolling(60, min_periods=10).mean()
    df["ma60_3d_ma"] = df["pct_above_ma60"].rolling(3, min_periods=1).mean()
    df["amt_3d_ma"] = df["mkt_amt_pct250"].rolling(3, min_periods=1).mean()
    df["csi_ret5d"] = df["csi300_close"] / df["csi300_close"].shift(5) - 1.0

    state_exp = 1.0
    hold_days = 10
    ovr_ttl = 0
    exps, tiers, ovrs = [], [], []

    for r in df.itertuples(index=False):
        ma60 = float(r.pct_above_ma60) if pd.notna(r.pct_above_ma60) else 0.5
        ma60_3d = float(r.ma60_3d_ma) if pd.notna(r.ma60_3d_ma) else 0.5
        amt250 = float(r.mkt_amt_pct250) if pd.notna(r.mkt_amt_pct250) else 0.5
        amt_3d = float(r.amt_3d_ma) if pd.notna(r.amt_3d_ma) else 0.5
        ew = float(r.ew_lvl) if pd.notna(r.ew_lvl) else 1.0
        ew20 = float(r.ew_ma20) if pd.notna(r.ew_ma20) else ew
        ew60 = float(r.ew_ma60) if pd.notna(r.ew_ma60) else ew
        c3 = float(r.csi300_close) if pd.notna(r.csi300_close) else 1.0
        c3_60 = float(r.csi300_ma60) if pd.notna(r.csi300_ma60) else c3
        c3_r1 = float(r.csi300_cc_ret) if pd.notna(r.csi300_cc_ret) else 0.0
        c3_r5 = float(r.csi_ret5d) if pd.notna(r.csi_ret5d) else 0.0
        v3 = float(r.v3_score_eod) if pd.notna(r.v3_score_eod) else 0.0
        g2 = int(r.gate_g2_drain_welded) if pd.notna(r.gate_g2_drain_welded) else 0
        wp3m = float(r.wp_net_waterpool_trading_mcap_3m) if pd.notna(r.wp_net_waterpool_trading_mcap_3m) else 0.0
        l1 = float(r.llm_is_hard_action_rescue_1d) if pd.notna(r.llm_is_hard_action_rescue_1d) else 0.0
        l5 = float(r.llm_is_strong_rescue_5d) if pd.notna(r.llm_is_strong_rescue_5d) else 0.0

        t0 = (ma60 < 0.25) and (amt_3d < 0.25) and (ew < ew60 or c3 < c3_60) and (g2 == 1 or wp3m < -0.35)
        t1 = (not t0) and (ma60_3d < 0.35) and (ew < ew60) and (amt_3d < 0.25 or g2 == 1)
        rec = (ma60 >= 0.35) or (amt250 >= 0.45 and ew > ew20)

        if t0:
            state_exp = 0.0
            hold_days = 0
        elif t1:
            if state_exp == 0.0 and not rec and hold_days < 3:
                hold_days += 1
            else:
                state_exp = 0.5
                hold_days = 0
        else:
            if state_exp < 1.0:
                hold_days += 1
                if hold_days >= 3 and rec:
                    state_exp = 1.0
            else:
                state_exp = 1.0

        ovr_trig = ((l1 >= 1 or l5 >= 1) and (v3 >= 65 or amt250 >= 0.50 or c3_r1 >= 0.02)) or (v3 >= 70 and c3_r1 >= 0.015)
        if ovr_trig:
            ovr_ttl = 10
        elif ovr_ttl > 0:
            ovr_ttl -= 1

        eff = state_exp
        if ovr_ttl > 0:
            fast_cap = 1.0 if ((amt250 >= 0.50 and (ma60 >= 0.25 or c3_r5 > 0.015)) or ma60 >= 0.35) else 0.5
            eff = max(state_exp, fast_cap)

        exps.append(eff)
        tiers.append(state_exp)
        ovrs.append(ovr_ttl > 0)

    df["w10a_base_exp"] = tiers
    df["w10a_ovr_active"] = ovrs
    df["w10a_eff_exp"] = exps
    return df[["date", "w10a_base_exp", "w10a_ovr_active", "w10a_eff_exp", "pct_above_ma60", "mkt_amt_pct250", "csi300_cc_ret", "v3_score_eod", "llm_is_strong_rescue_5d", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m"]]


def _fit_mu_on_pool(env: se.SuppEnv, train_end_year: int) -> dict[str, float]:
    """Strictly causal <= (train_end_year)-12-31 optimization of INV_U_RAW centers mu* on Broad S1 pool."""
    cut = f"{train_end_year}-12-31"
    cut_idx = int(np.searchsorted(env.dates, cut, side="right") - 1)
    # Use signal days t with t + 21 <= cut_idx so 20d forward exit never leaks past cut!
    max_sig_t = cut_idx - 21
    ts_all = np.where(env.triggers["Ladder_S1_F616"])[0]
    ts = ts_all[ts_all <= max_sig_t]
    mu_grid = [round(0.25 + 0.05 * k, 2) for k in range(11)]
    out_mu = {"w6_gm_qoq": 0.70, "fmv": 0.40, "w6_turn": 0.50}

    fields = {"w6_gm_qoq": env.w6_gm_qoq, "fmv": env.fmv, "w6_turn": env.w6_turn}
    for fld, mat in fields.items():
        # Collect (rk01, fwd20_excess) across broad S1 oversold pool <= cut
        rks, rets = [], []
        for t in ts:
            if t + 21 >= env.T:
                continue
            m = env.is_non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0) & env.buy_open[t]
            dd60 = np.nan_to_num(env.dd60[t], nan=0.0)
            dd120 = np.nan_to_num(env.dd120[t], nan=0.0)
            r1 = np.nan_to_num(env.ret_1d[t], nan=0.0)
            as_ = np.nan_to_num(env.amt_spk[t], nan=1.0)
            is_20_s = env.is_kcb | (env.is_cyb if t >= env.i20_idx else False)
            is_20_b = is_20_s if t >= env.i20_idx else (env.is_kcb | env.is_cyb | (np.nan_to_num(env.mr40[t], nan=0.0) >= 0.25))
            cand_m = m & is_20_b & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.04) & (as_ >= 1.15)
            js = np.flatnonzero(cand_m)
            if len(js) < 5:
                continue
            vals = mat[t, js].astype(np.float64)
            ok = np.isfinite(vals)
            if ok.sum() < 5:
                continue
            js_ok = js[ok]
            v_ok = vals[ok]
            rk = se.rankdata(v_ok, method="average") / float(len(v_ok))
            fwd = env.adj_c_ff[t + 21, js_ok] / np.maximum(env.adj_open[t + 1, js_ok], 1e-6) - 1.0
            c_fwd = env.csi300_close[t + 21] / np.maximum(env.csi300_open[t + 1], 1e-6) - 1.0
            ex = fwd - c_fwd
            vld = np.isfinite(ex)
            if vld.any():
                rks.append(rk[vld])
                rets.append(ex[vld])
        if not rks:
            continue
        rk_all = np.concatenate(rks)
        ex_all = np.concatenate(rets)
        best_mu, best_score = out_mu[fld], -1e9
        for mu in mu_grid:
            f = 1.0 - 2.0 * np.abs(rk_all - mu)
            hi = f >= np.percentile(f, 70)
            lo = f <= np.percentile(f, 30)
            sp = float(np.mean(ex_all[hi]) - np.mean(ex_all[lo]))
            if sp > best_score:
                best_score = sp
                best_mu = mu
        out_mu[fld] = float(best_mu)
    return out_mu


def run_true_walk_forward(
    env: se.SuppEnv,
    by_tk: dict,
    sh_cfg: dict,
    bu_cfg: dict,
    variant: str,
    fixed_nav_df: pd.DataFrame,
    years: list[int] | None = None,
) -> dict[str, Any]:
    """
    Execute genuine rolling Walk-Forward via v4_universal_double_audit.run_walk_forward_audit.
    Variants: 'W1_WF', 'W2_WF_Q95', 'W2_WF_Q98', 'W2_FIXED_2', 'NOSHIELD_WF'.
    """
    yrs = years or [2020, 2021, 2022, 2023, 2024, 2025, 2026]
    wk_df = pd.read_parquet(WEEKLY_PARQ)
    wk_legal = wk_df[wk_df["entry_date"].notna()].copy()
    wk_legal["ed"] = wk_legal["entry_date"].astype(str).str.slice(0, 10)
    wk_legal = wk_legal.sort_values("ed").reset_index(drop=True)
    st_mask = wk_legal["f2_pct_above_ma20"].fillna(1.0).to_numpy(np.float64) < 0.50

    inj_arr = env.wk_pit["wp_inject_total_incl_div_mcap_12m"]
    nwp_arr = env.wk_pit["wp_net_waterpool_incl_div_mcap_12m"]
    srv_arr = env.wk_pit["f5_me_exchange_surv_w30"]

    params_by_year: dict[int, dict] = {}
    coop_by_year: dict[int, list[dict]] = {}
    wf_replay_cache: dict[int, dict] = {}
    bc, sc = se._cost_pair(30)

    def fit_fn(train_end_year: int, ctx: dict) -> dict:
        test_yr = train_end_year + 1
        cut = f"{train_end_year}-12-31"
        mu_map = _fit_mu_on_pool(env, train_end_year)
        m_st = (wk_legal["ed"].to_numpy() <= cut) & st_mask
        inj_st = wk_legal.loc[m_st, "wp_inject_total_incl_div_mcap_12m"].dropna().to_numpy(np.float64)
        srv_st = wk_legal.loc[m_st, "f5_me_exchange_surv_w30"].dropna().to_numpy(np.float64)

        q10_inj = float(np.percentile(inj_st, 10))
        q95_srv = float(np.percentile(srv_st, 95))
        q98_srv = float(np.percentile(srv_st, 98))

        if variant == "W1_WF":
            thr = q10_inj
        elif variant == "W2_WF_Q95":
            thr = q95_srv
        elif variant == "W2_WF_Q98":
            thr = q98_srv
        elif variant == "W2_FIXED_2":
            thr = 2.0
        else:
            thr = np.nan

        coop_yr = []
        for term in bu_cfg["coop_s2_terms"]:
            t2 = dict(term)
            if t2.get("op") == "INV_U_RAW":
                t2["mu"] = mu_map.get(t2["field"], t2["mu"])
            coop_yr.append(t2)

        p = {
            "test_year": test_yr,
            "train_cutoff": cut,
            "mu_map": mu_map,
            "mu_star": round(float(np.mean(list(mu_map.values()))), 4),
            "shield_thr": round(float(thr), 4) if np.isfinite(thr) else None,
            "n_stress_weeks": int(m_st.sum()),
        }
        params_by_year[test_yr] = p
        coop_by_year[test_yr] = coop_yr
        return p

    def eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        max_date = min(f"{yr}-12-31", str(env.dates[-1]))
        max_t = int(np.searchsorted(env.dates, max_date, side="right") - 1)

        def _wf_scale(e: se.SuppEnv, sm: str | None) -> np.ndarray:
            arr = np.ones(e.T, dtype=np.float64)
            if variant == "NOSHIELD_WF":
                return arr
            for t in range(e.T):
                y_t = int(str(e.dates[t])[:4])
                p_y = params_by_year[max(2020, min(yr, y_t))]
                thr_y = p_y["shield_thr"]
                if variant == "W1_WF":
                    if inj_arr[t] < thr_y and nwp_arr[t] < 0.0:
                        arr[t] = 0.0
                else:
                    if nwp_arr[t] < 0.0 and srv_arr[t] >= thr_y:
                        arr[t] = 0.0
            return arr

        shc = dict(sh_cfg)
        buc = dict(bu_cfg)
        shc["shield_mode"] = "WF_CUSTOM"
        buc["shield_mode"] = "WF_CUSTOM"
        with custom_shield_override(_wf_scale), dynamic_coop_mu_override(env, {k: v for k, v in coop_by_year.items() if k <= yr}):
            _, _, bl_yr = sim_dual(env, shc, buc, 30, max_t=max_t)

        cal_sub = env.dates[: max_t + 1]
        mtm = da.build_daily_mtm_series(cal_sub, env.csi300_open[: max_t + 1], env.csi300_close[: max_t + 1], bl_yr["trades"], by_tk, bc, sc)
        m_y = (mtm["date"] >= f"{yr}-01-01") & (mtm["date"] <= max_date)
        sub_mtm = mtm.loc[m_y]

        tr_df = bl_yr["trades"]
        tr_y = tr_df[(tr_df["entry_date"] >= f"{yr}-01-01") & (tr_df["entry_date"] <= max_date)]
        if yr == 2026:
            ctx["_final_stitched_trades"] = tr_df.copy()
            ctx["_final_stitched_mtm"] = mtm.copy()

        out_yr = {
            "daily_ret": sub_mtm["port_ret"].to_numpy(np.float64),
            "csi300_ret": sub_mtm["csi300_ret"].to_numpy(np.float64),
            "n_trades": int(len(tr_y)),
            "wr_pct": round(float((tr_y["ret"] > 0).mean() * 100.0), 1) if len(tr_y) else 0.0,
            "mu_map": params["mu_map"],
            "shield_thr": params["shield_thr"],
        }
        wf_replay_cache[yr] = out_yr
        return out_yr

    ctx: dict[str, Any] = {}
    wf_res = da.run_walk_forward_audit(yrs, fit_fn, eval_fn, fixed_is_nav_df=fixed_nav_df, context=ctx)
    wf_res["params_by_year"] = params_by_year
    # Add yearly comparison against fixed IS16-23 lock
    fixed_yearly = []
    for yr in yrs:
        sub_f = fixed_nav_df[(fixed_nav_df["date"] >= f"{yr}-01-01") & (fixed_nav_df["date"] <= f"{yr}-12-31")]
        fr = sub_f["port_ret"].to_numpy(np.float64)
        cr = sub_f["csi300_ret"].to_numpy(np.float64)
        f_ret = (float(np.prod(1.0 + fr)) - 1.0) * 100.0 if len(fr) else 0.0
        c_ret = (float(np.prod(1.0 + cr)) - 1.0) * 100.0 if len(cr) else 0.0
        nav_f = np.cumprod(1.0 + fr) if len(fr) else np.array([1.0])
        pk_f = np.maximum.accumulate(np.concatenate(([1.0], nav_f)))
        mdd_f = float(np.min(np.concatenate(([1.0], nav_f)) / np.maximum(pk_f, 1e-12) - 1.0)) * 100.0
        fixed_yearly.append({"year": yr, "fixed_ret_pct": round(f_ret, 1), "fixed_mdd_pct": round(mdd_f, 1), "csi300_pct": round(c_ret, 1)})
    wf_res["fixed_yearly_comparison"] = fixed_yearly
    wf_res["wf_replay_cache"] = wf_replay_cache
    return wf_res, ctx


def build_plateau_grid(
    env: se.SuppEnv,
    by_tk: dict,
    sh_cfg: dict,
    bu_cfg: dict,
    shield_kind: str,
) -> pd.DataFrame:
    """Real +/-20% parameter plateau sweep evaluated strictly in Gatekeeper MTM 30bps."""
    bc, sc = se._cost_pair(30)
    rows: list[dict[str, Any]] = []

    def _eval(param_name: str, sh_c: dict, bu_c: dict, w_sh: float = 0.25, scale_fn=None):
        if scale_fn is not None:
            with custom_shield_override(scale_fn):
                _, _, bl = sim_dual(env, sh_c, bu_c, 30, w_sh=w_sh)
        else:
            _, _, bl = sim_dual(env, sh_c, bu_c, 30, w_sh=w_sh)
        tr = bl["trades"]
        m10 = da.compute_window_metrics(env.dates, env.csi300_open, env.csi300_close, tr, "ret", by_tk, bc, sc, "2016-01-01", str(env.dates[-1]))
        mo = da.compute_window_metrics(env.dates, env.csi300_open, env.csi300_close, tr, "ret", by_tk, bc, sc, "2024-01-01", str(env.dates[-1]))
        rows.append({
            "param_name": param_name,
            "n_trades": int(len(tr)),
            "ret_pct": m10["ret_pct"],
            "wr_pct": m10["wr_pct"],
            "mdd_pct": m10["mdd_pct"],
            "calmar": m10["calmar"],
            "oos_excess": mo["excess_pct"],
            "oos_ret_pct": mo["ret_pct"],
            "oos_wr_pct": mo["wr_pct"],
        })

    # 1. Blend weight w_sh +/- 20%
    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        _eval(f"w_sh={0.25*mult:.3f}", sh_cfg, bu_cfg, w_sh=0.25 * mult)

    # 2. W2B Shield weights +/- 20%
    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        sh2 = dict(sh_cfg)
        sh2["w2b_s1_weights"] = {k: v * mult for k, v in sh_cfg["w2b_s1_weights"].items()}
        _eval(f"w2b_sh_mult={mult:.1f}", sh2, bu_cfg)

    # 3. W2B Burst weight +/- 20%
    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        bu2 = dict(bu_cfg)
        bu2["w2b_s2_weights"] = {k: v * mult for k, v in bu_cfg["w2b_s2_weights"].items()}
        _eval(f"w2b_bu_mult={mult:.1f}", sh_cfg, bu2)

    # 4. COOP MUL3 weight +/- 20%
    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        bu2 = dict(bu_cfg)
        bu2["coop_s2_terms"] = [
            {**t, "weight": t["weight"] * mult} if t.get("op") == "MUL3" else dict(t)
            for t in bu_cfg["coop_s2_terms"]
        ]
        _eval(f"coop_mul3_w={0.60*mult:.2f}", sh_cfg, bu2)

    # 5. COOP INV_U_RAW weights +/- 20%
    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        bu2 = dict(bu_cfg)
        bu2["coop_s2_terms"] = [
            {**t, "weight": t["weight"] * mult} if t.get("op") == "INV_U_RAW" else dict(t)
            for t in bu_cfg["coop_s2_terms"]
        ]
        _eval(f"coop_invu_w_mult={mult:.1f}", sh_cfg, bu2)

    # 6. INV_U_RAW centers mu* +/- 20%
    for fld, base_mu in (("w6_gm_qoq", 0.70), ("fmv", 0.40), ("w6_turn", 0.50)):
        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
            bu2 = dict(bu_cfg)
            bu2["coop_s2_terms"] = [
                {**t, "mu": base_mu * mult} if t.get("field") == fld else dict(t)
                for t in bu_cfg["coop_s2_terms"]
            ]
            _eval(f"mu_{fld}={base_mu*mult:.3f}", sh_cfg, bu2)

    # 7. Exit parameters +/- 20%
    ep_base = dict(sh_cfg["exit_params"])
    for key, vals in [
        ("chk_day", [8, 9, 10, 11, 12]),
        ("promo_ret", [0.096, 0.108, 0.12, 0.132, 0.144]),
        ("floor_ret", [0.064, 0.072, 0.08, 0.088, 0.096]),
        ("trail", [0.12, 0.135, 0.15, 0.165, 0.18]),
        ("max_hold", [40, 45, 50, 55, 60]),
    ]:
        for val in vals:
            ep2 = dict(ep_base)
            ep2[key] = val
            sh2 = {**sh_cfg, "exit_params": ep2}
            bu2 = {**bu_cfg, "exit_params": ep2}
            _eval(f"exit_{key}={val}", sh2, bu2)

    # 8. Weekly Shield thresholds +/- 20%
    inj = env.wk_pit["wp_inject_total_incl_div_mcap_12m"]
    nwp = env.wk_pit["wp_net_waterpool_incl_div_mcap_12m"]
    srv = env.wk_pit["f5_me_exchange_surv_w30"]

    if shield_kind == "W1":
        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
            thr = 1.95 * mult
            _eval(f"w1_inj_thr={thr:.3f}", sh_cfg, bu_cfg, scale_fn=lambda e, sm, _t=thr: np.where((inj < _t) & (nwp < 0.0), 0.0, 1.0))
        for nwp_t in (-0.10, -0.05, 0.0, 0.05):
            _eval(f"w1_nwp_thr={nwp_t:+.2f}", sh_cfg, bu_cfg, scale_fn=lambda e, sm, _n=nwp_t: np.where((inj < 1.95) & (nwp < _n), 0.0, 1.0))
    elif shield_kind == "W2":
        for thr in (1.0, 1.6, 2.0, 2.4, 3.0):
            _eval(f"w2_surv_thr={thr:.1f}", sh_cfg, bu_cfg, scale_fn=lambda e, sm, _t=thr: np.where((nwp < 0.0) & (srv >= _t), 0.0, 1.0))
        for nwp_t in (-0.10, -0.05, 0.0, 0.05):
            _eval(f"w2_nwp_thr={nwp_t:+.2f}", sh_cfg, bu_cfg, scale_fn=lambda e, sm, _n=nwp_t: np.where((nwp < _n) & (srv >= 2.0), 0.0, 1.0))

    df_p = pd.DataFrame(rows)
    df_p["pass"] = (df_p["ret_pct"] > 0) & (df_p["wr_pct"] >= 50.0)
    return df_p


def run_wave10b_ablation(
    env: se.SuppEnv,
    by_tk: dict,
    sh_cfg: dict,
    bu_cfg: dict,
    ks_pairs_mask: tuple[list[int], list[int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate Wave 10B gap intervals, Mode C dip-entry, and Mode B 14:50 close on real S1_V41 trades."""
    orig_bo = env.buy_open.copy()
    if ks_pairs_mask is not None:
        ct, cj, hk = ks_pairs_mask
        bo = orig_bo.copy()
        for idx in np.where(hk)[0]:
            bo[ct[idx], cj[idx]] = False
        env.buy_open = bo

    res: dict[str, Any] = {"gap_sweeps": {}, "mode_c_dip": {}, "mode_b_close": {}, "auction_0925_caps_wan": {}}
    try:
        for lbl, glo, ghi in [
            ("gap_[-2.5,+5.5]_base", -0.025, 0.055),
            ("gap_[-2.5,+5.0]", -0.025, 0.050),
            ("gap_[-2.5,+4.0]", -0.025, 0.040),
            ("gap_[-2.0,+5.5]", -0.020, 0.055),
            ("gap_[-2.0,+4.0]", -0.020, 0.040),
        ]:
            _, _, bl = sim_dual(env, sh_cfg, bu_cfg, 30, gap_lo=glo, gap_hi=ghi)
            gk = gk_summary(env, by_tk, bl["trades"], 30)
            res["gap_sweeps"][lbl] = {"n_trades": int(len(bl["trades"])), "gk_30bps": gk}

        # Mode C pullback dip on gap > +4.0% trades + Mode B close comparison on base ledger
        _, _, bl_base = sim_dual(env, sh_cfg, bu_cfg, 30, gap_lo=-0.025, gap_hi=0.055)
        tr = bl_base["trades"].copy()
        raw_dates = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")])
        d_start = int(np.searchsorted(raw_dates, env.dates[0]))
        adj_low = np.load(W2B_RAW / "adj_low.npy", mmap_mode="r")[d_start : d_start + env.T]
        bc, sc = se._cost_pair(30)

        tr_mc = tr.copy()
        mc_cases = []
        mb_filled, ma_same, mb_all, ma_all = [], [], [], []
        for idx, row in tr.iterrows():
            ti = int(row["signal_t"])
            ji = int(row["j"])
            ex_i = int(row["exit_t"])
            c0 = float(env.adj_c_ff[ti, ji])
            o1 = float(env.adj_open[ti + 1, ji])
            c1 = float(env.adj_c_ff[ti + 1, ji])
            gross_ratio = (1.0 + float(row["ret"])) / ((1.0 - bc) * (1.0 - sc))
            approx_exit = o1 * gross_ratio
            gap = (o1 / c0 - 1.0) * 100.0
            t1_c = (c1 / c0 - 1.0) * 100.0
            mb_r = ((approx_exit / c1) * (1.0 - bc) * (1.0 - sc) - 1.0) * 100.0
            ma_r = float(row["ret"]) * 100.0
            mb_all.append(mb_r)
            ma_all.append(ma_r)
            if -1.0 <= t1_c <= 7.0:
                mb_filled.append(mb_r)
                ma_same.append(ma_r)
            if gap > 4.0:
                filled_info = None
                for k in (1, 2, 3):
                    if ti + k < ex_i and float(adj_low[ti + k, ji]) <= c0 * 1.02:
                        fill_px = min(float(env.adj_open[ti + k, ji]), c0 * 1.02)
                        mc_ret = ((approx_exit / fill_px) * (1.0 - bc) * (1.0 - sc) - 1.0)
                        tr_mc.loc[idx, "ret"] = mc_ret
                        tr_mc.loc[idx, "entry_t"] = ti + k
                        tr_mc.loc[idx, "entry_date"] = env.dates[ti + k]
                        filled_info = {
                            "fill_offset_d": k,
                            "fill_date": str(env.dates[ti + k]),
                            "fill_vs_t0_pct": round((fill_px / c0 - 1.0) * 100.0, 2),
                            "mode_c_ret_pct": round(mc_ret * 100.0, 2),
                        }
                        break
                mc_cases.append({
                    "signal_date": str(row["signal_date"]),
                    "ticker": str(row["ticker"]),
                    "name": str(row["name"]),
                    "leg": str(row["leg"]),
                    "gap_pct": round(gap, 2),
                    "orig_ret_pct": round(ma_r, 2),
                    "mode_c_fill": filled_info,
                })

        gk_mc = gk_summary(env, by_tk, tr_mc, 30)
        res["mode_c_dip"] = {"high_gap_cases": mc_cases, "gk_30bps_with_mode_c": gk_mc}
        res["mode_b_close"] = {
            "n_total": int(len(tr)),
            "n_filled_t1_m1_p7": int(len(mb_filled)),
            "mode_b_filled_mean_pct": round(float(np.mean(mb_filled)), 2) if mb_filled else 0.0,
            "mode_a_same_mean_pct": round(float(np.mean(ma_same)), 2) if ma_same else 0.0,
            "mode_b_uncond_mean_pct": round(float(np.mean(mb_all)), 2),
            "mode_a_uncond_mean_pct": round(float(np.mean(ma_all)), 2),
            "alpha_lag_bps": round((float(np.mean(mb_all)) - float(np.mean(ma_all))) * 100.0, 0),
        }
    finally:
        env.buy_open = orig_bo

    # Real 2026-11-23 auction.db capacity caps joined with 2026-11-27 amt20
    if AUCTION_DB.exists() and TODAY_FEAT_PARQ.exists():
        df27 = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "amt20_pre_yi", "is_st", "is_bj"])
        df27["c6s"] = df27["c6"].astype(str).str.zfill(6)
        con = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
        snap = pd.read_sql("SELECT code, amount AS auc_wan FROM snapf WHERE date=(SELECT MAX(date) FROM snapf) AND amount > 0", con)
        con.close()
        snap["c6s"] = snap["code"].astype(str).str.slice(0, 6)
        m_auc = snap.merge(df27, on="c6s", how="inner")
        m_auc = m_auc[(m_auc["is_st"] == 0) & (m_auc["is_bj"] == 0)]
        for lbl, lo, hi in [("tier_2_to_5yi", 2.0, 5.0), ("tier_5_to_10yi", 5.0, 10.0), ("tier_10_to_20yi", 10.0, 20.0), ("tier_ge_20yi", 20.0, 1e9)]:
            a = m_auc.loc[(m_auc["amt20_pre_yi"] >= lo) & (m_auc["amt20_pre_yi"] < hi), "auc_wan"].to_numpy(np.float64)
            if len(a):
                p25, med = float(np.percentile(a, 25)), float(np.median(a))
                res["auction_0925_caps_wan"][lbl] = {
                    "n": int(len(a)),
                    "auc_p25_wan": round(p25, 1),
                    "auc_median_wan": round(med, 1),
                    "cap_5pct_p25_wan": round(p25 * 0.05, 1),
                    "cap_5pct_median_wan": round(med * 0.05, 1),
                }
    return res


def run_20241231_truncation_proof(
    champion_id: str,
    sh_cfg: dict,
    bu_cfg: dict,
    full_bl_trades: pd.DataFrame,
    full_mtm_df: pd.DataFrame,
    cand_t: list[int],
    cand_j: list[int],
    full_hk_ent: np.ndarray,
    full_env_dates: np.ndarray,
    full_env_tickers: np.ndarray,
) -> dict[str, Any]:
    """Physical <= 2024-12-31 truncation proof including W2A/W2B/W2C/W6/W567A/DYN + weekly1000 + NT + KillSwitchEngine."""
    cutoff = "2024-12-31"
    tmp_root = Path("/tmp/s1_v41_trunc_20241231")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        n_tr24 = int(np.sum(full_env_dates <= cutoff))
        tr_w567a = tmp_root / "w567a"
        tr_w2 = tmp_root / "wave2"
        tr_w6 = tmp_root / "w6"
        tr_w2a = tmp_root / "w2a"
        tr_w2b = tmp_root / "w2b"
        tr_w2c = tmp_root / "w2c"
        tr_wk_p = tmp_root / "weekly_tr.parquet"
        tr_nt_p = tmp_root / "nt_tr.parquet"

        s3b.slice_dir_to_20241231(s3b.W567A_DIR / "_cache", tr_w567a, n_tr24)
        subprocess.run([sys.executable, str(s3b.W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tr_w2), "--cutoff", cutoff], check=True)
        subprocess.run([sys.executable, str(s3b.A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tr_w6), "--cutoff", cutoff], check=True)
        s3b.slice_dir_to_20241231(s3b.W2A_DIR, tr_w2a, n_tr24)
        s3b.slice_dir_to_20241231(s3b.W2C_DIR, tr_w2c, n_tr24)

        wk = pd.read_parquet(WEEKLY_PARQ)
        wk_tr = wk[
            wk["entry_date"].notna()
            & (wk["date"].astype(str).str.slice(0, 10) <= cutoff)
            & (wk["entry_date"].astype(str).str.slice(0, 10) <= cutoff)
        ].copy()
        wk_tr.to_parquet(tr_wk_p, index=False)
        del wk, wk_tr

        nt = pd.read_parquet(NT_DAILY_PARQ)
        nt_tr = nt[nt["date"].astype(str).str.slice(0, 10) <= cutoff].copy()
        nt_tr.to_parquet(tr_nt_p, index=False)
        del nt, nt_tr

        # Physically rebuild needed W2B factors strictly <= 2024-12-31 in child subprocesses (0 parent RSS overhead)
        tr_w2b.mkdir(parents=True, exist_ok=True)
        w2b_need = sorted([
            "h_S1_D3_07_Beta_Amplified_Oversold_Score",
            "d6_scis_us_minus_stk_20d",
            "d2_sw2_lmr_x_dd120",
        ])
        keep_json = tmp_root / "_w2b_keep.json"
        keep_json.write_text(json.dumps(w2b_need, ensure_ascii=False), encoding="utf-8")
        for script in ("w2b_factors_part1.py", "w2b_factors_part2.py", "w2b_factors_part3.py"):
            subprocess.run([sys.executable, str(s3b.W2B_SRC / script), "--cutoff", cutoff, "--mode", "cache_selected", "--out-dir", str(tr_w2b), "--keep-json", str(keep_json)], check=True)

        # Write exact _meta.json, verify W2B matrix truncation, then run SuppEnv + KillSwitch(<=cutoff) in child process (<700MB RSS)
        tr_cfg_p = tmp_root / "_tr_cfg.json"
        tr_cfg_p.write_text(json.dumps({"sh": sh_cfg, "bu": bu_cfg}, ensure_ascii=False), encoding="utf-8")
        helper_dir = str(Path(__file__).resolve().parent)
        trunc_runner_code = f"""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, {str(s3b.W2B_SRC)!r})
sys.path.insert(0, {helper_dir!r})
from w2b_common import load_grid_context
import s1_v41_audit_helpers as H
import supp_engine as se, pit_kill_switch_v4 as ks_mod, v4_universal_double_audit as da

ctx = load_grid_context(cutoff={cutoff!r})
w2bm = json.loads(Path({str(s3b.W2B_DIR / '_meta.json')!r}).read_text())
fm = {{str(c): i for i, c in enumerate(w2bm['codes'])}}
col = np.array([fm[str(c)] for c in ctx['codes']], dtype=np.int32)
need = {w2b_need!r}
mx_d, mx_mm = 0.0, 0
for fn in need:
    at = np.load(Path({str(tr_w2b)!r}) / f"{{fn}}.npy")
    af = np.load(Path({str(s3b.W2B_DIR)!r}) / f"{{fn}}.npy", mmap_mode='r')[:{n_tr24}, col]
    mx_mm += int(np.sum(np.isnan(at) != np.isnan(af)))
    both = np.isfinite(at) & np.isfinite(af)
    if np.any(both):
        mx_d = max(mx_d, float(np.max(np.abs(at[both].astype(np.float64) - af[both].astype(np.float64)))))
assert mx_mm == 0 and mx_d == 0.0, f"W2B trunc mismatch: {{mx_mm}}, {{mx_d}}"
meta = {{'dates_ev': ctx['dates_ev'].tolist(), 'codes': ctx['codes'].tolist(), 'tickers': ctx['tickers'].tolist(), 'shape': [int(ctx['T_ev']), int(ctx['N'])], 'factors': need}}
Path({str(tr_w2b / '_meta.json')!r}).write_text(json.dumps(meta, ensure_ascii=False))
del ctx

env_tr = se.SuppEnv(
    dyn_policy_cache=None,
    weekly_parquet=Path({str(tr_wk_p)!r}),
    nt_daily_parquet=Path({str(tr_nt_p)!r}),
    w567a_cache=Path({str(tr_w567a)!r}),
    wave2_cache=Path({str(tr_w2)!r}),
    w6_cache=Path({str(tr_w6)!r}),
    w2a_cache=Path({str(tr_w2a)!r}),
    w2b_cache=Path({str(tr_w2b)!r}),
    w2c_cache=Path({str(tr_w2c)!r}),
    cutoff_date={cutoff!r},
)
assert len(env_tr.dates) == {n_tr24} and str(env_tr.dates[-1]) <= {cutoff!r}

ks_tr_eng = ks_mod.KillSwitchEngine(cache_dir=Path({str(tmp_root / 'ks_cache')!r}), as_of_cutoff_date={cutoff!r})
orig_bo = env_tr.buy_open.copy()
tr_ct, tr_cj = H.collect_active_pairs(env_tr, orig_bo)
tr_ent_dates = [env_tr.dates[t + 1] for t in tr_ct]
tr_codes = [env_tr.tickers[j] for j in tr_cj]
tr_ks = ks_tr_eng.evaluate_pairs(tr_ent_dates, tr_codes, mode="full_pit")
tr_hk = tr_ks["hard_kill"].to_numpy(bool)
ks_tr_eng.close()

tr_map_rows = [[str(env_tr.dates[t]), str(env_tr.tickers[j]), bool(h)] for t, j, h in zip(tr_ct, tr_cj, tr_hk)]
bo_mut = orig_bo.copy()
for idx in np.where(tr_hk)[0]:
    bo_mut[tr_ct[idx], tr_cj[idx]] = False
env_tr.buy_open = bo_mut

cfg_tr = json.loads(Path({str(tr_cfg_p)!r}).read_text())
_, _, bl_tr = H.sim_dual(env_tr, cfg_tr["sh"], cfg_tr["bu"], 30)
by_tk_tr = H.make_fast_by_ticker(env_tr)
bc, sc = se._cost_pair(30)
mtm_tr = da.build_daily_mtm_series(env_tr.dates, env_tr.csi300_open, env_tr.csi300_close, bl_tr["trades"], by_tk_tr, bc, sc)

mtm_tr.to_parquet(Path({str(tmp_root / 'tr_mtm.parquet')!r}), index=False)
bl_tr["trades"].to_parquet(Path({str(tmp_root / 'tr_trades.parquet')!r}), index=False)
Path({str(tmp_root / 'tr_ks_meta.json')!r}).write_text(json.dumps({{
    "n_d": int(len(env_tr.dates)),
    "w2b_mat_diff": mx_d,
    "w2b_nan_mm": mx_mm,
    "tr_map_rows": tr_map_rows,
    "child_peak_rss_mb": H.peak_rss_mb(),
}}))
"""
        subprocess.run([sys.executable, "-c", trunc_runner_code], check=True)

        tr_meta = json.loads((tmp_root / "tr_ks_meta.json").read_text())
        mtm_tr = pd.read_parquet(tmp_root / "tr_mtm.parquet")
        trades_tr = pd.read_parquet(tmp_root / "tr_trades.parquet")

        full_map = {
            (str(full_env_dates[t]), str(full_env_tickers[j])): bool(h)
            for t, j, h in zip(cand_t, cand_j, full_hk_ent)
            if str(full_env_dates[t + 1]) <= cutoff
        }
        tr_map = {(r[0], r[1]): bool(r[2]) for r in tr_meta["tr_map_rows"]}
        ks_mismatches = sum(1 for k in set(full_map) | set(tr_map) if full_map.get(k) != tr_map.get(k))

        n_d = int(tr_meta["n_d"])
        mtm_sub = full_mtm_df[full_mtm_df["date"] <= cutoff].reset_index(drop=True)
        nav_max_diff = float(np.max(np.abs(mtm_sub["nav"].to_numpy(np.float64) - mtm_tr["nav"].to_numpy(np.float64))))
        ret_max_diff = float(np.max(np.abs(mtm_sub["port_ret"].to_numpy(np.float64) - mtm_tr["port_ret"].to_numpy(np.float64))))

        # Trade reconciliation for entries strictly <= 2024-12-31
        f_sub = full_bl_trades[full_bl_trades["entry_date"] <= cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        t_sub = trades_tr[trades_tr["entry_date"] <= cutoff].sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
        trade_mismatch = 0
        max_ret_diff = 0.0
        if len(f_sub) != len(t_sub):
            trade_mismatch = abs(len(f_sub) - len(t_sub))
        else:
            for i in range(len(f_sub)):
                if f_sub.loc[i, "entry_date"] != t_sub.loc[i, "entry_date"] or f_sub.loc[i, "ticker"] != t_sub.loc[i, "ticker"] or f_sub.loc[i, "leg"] != t_sub.loc[i, "leg"]:
                    trade_mismatch += 1
                if str(f_sub.loc[i, "exit_date"]) <= cutoff:
                    if str(f_sub.loc[i, "exit_date"]) != str(t_sub.loc[i, "exit_date"]):
                        trade_mismatch += 1
                    max_ret_diff = max(max_ret_diff, abs(float(f_sub.loc[i, "ret"]) - float(t_sub.loc[i, "ret"])))

        pass_trunc = (nav_max_diff == 0.0) and (ret_max_diff == 0.0) and (trade_mismatch == 0) and (max_ret_diff == 0.0) and (ks_mismatches == 0)
        gc.collect()

        return {
            "champion_id": champion_id,
            "cutoff_date": cutoff,
            "n_trunc_days": n_d,
            "trunc_end_date": str(mtm_tr["date"].iloc[-1]),
            "max_abs_diff": nav_max_diff,
            "max_abs_nav_diff": nav_max_diff,
            "max_abs_daily_ret_diff": ret_max_diff,
            "max_closed_trade_ret_diff": max_ret_diff,
            "trade_mismatches": int(trade_mismatch),
            "killswitch_hit_mismatches": int(ks_mismatches),
            "n_trades_entry_le_cutoff_full": int(len(f_sub)),
            "n_trades_entry_le_cutoff_trunc": int(len(t_sub)),
            "verdict": "PASS_EXACT_ZERO_LEAK" if pass_trunc else "FAIL",
        }
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def build_monday_20261130_s1_v41_card(
    env: se.SuppEnv,
    w10a_df: pd.DataFrame,
    out_csv: Path,
) -> dict[str, Any]:
    """
    Score 2026-11-27 close S1_V41 (industry-agnostic) candidates with exact causal 11-27 factor updates,
    pass through pit_kill_switch_v4.evaluate_live_candidates('2026-11-30 09:25:00'), and attach Wave 10B caps.
    """
    t26 = env.T - 1
    df27 = pd.read_parquet(TODAY_FEAT_PARQ)
    idx27 = json.loads(TODAY_IDX_JSON.read_text(encoding="utf-8"))
    df27["c6s"] = df27["c6"].astype(str).str.zfill(6)

    c2j = {str(c): j for j, c in enumerate(env.codes)}
    j_arr = np.array([c2j.get(c, -1) for c in df27["c6s"]], dtype=np.int32)
    has_hist = j_arr >= 0

    # Causal 2026-11-27 price & volume updates from env[:t26] + df27
    c26 = np.where(has_hist, env.adj_c_ff[t26, np.maximum(j_arr, 0)], np.nan)
    c27 = c26 * (1.0 + df27["ret_t0"].to_numpy(np.float64))
    c_19ago = np.where(has_hist, env.adj_c_ff[t26 - 19, np.maximum(j_arr, 0)], np.nan)
    c_39ago = np.where(has_hist, env.adj_c_ff[t26 - 39, np.maximum(j_arr, 0)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        max59 = np.where(has_hist, np.nanmax(env.adj_c_ff[t26 - 58 : t26 + 1, np.maximum(j_arr, 0)], axis=0), np.nan)
        max119 = np.where(has_hist, np.nanmax(env.adj_c_ff[t26 - 118 : t26 + 1, np.maximum(j_arr, 0)], axis=0), np.nan)

    r20_27 = np.where(has_hist & (c_19ago > 0), c27 / c_19ago - 1.0, df27["ret_20d_pre"].to_numpy(np.float64))
    r40_27 = np.where(has_hist & (c_39ago > 0), c27 / c_39ago - 1.0, df27["ret_20d_pre"].to_numpy(np.float64))
    dd60_27 = np.where(has_hist & (max59 > 0), c27 / np.maximum(c27, max59) - 1.0, df27["c_ma60_t0"].to_numpy(np.float64))
    dd120_27 = np.where(has_hist & (max119 > 0), c27 / np.maximum(c27, max119) - 1.0, df27["dist_hi250_t0"].to_numpy(np.float64))

    amt20_27 = (19.0 * df27["amt20_pre_yi"].fillna(0.0).to_numpy(np.float64) + df27["amount_yi"].fillna(0.0).to_numpy(np.float64)) / 20.0
    r1 = df27["ret_t0"].fillna(0.0).to_numpy(np.float64)
    amt_spk = df27["vol_spike_t0"].fillna(0.0).to_numpy(np.float64)
    fmv = df27["float_mv_yi"].fillna(0.0).to_numpy(np.float64)
    turn_27 = np.where(has_hist, (19.0 * np.nan_to_num(env.w6_turn[t26, np.maximum(j_arr, 0)], nan=0.0) + df27["turnover"].fillna(0.0).to_numpy(np.float64)) / 20.0, df27["turnover"].fillna(0.0).to_numpy(np.float64))

    # Map cached W2A/W2B/W6 arrays & update price-linked legs cleanly to 2026-11-27
    arr_scis26 = np.load(W2B_CACHE / "d6_scis_us_minus_stk_20d.npy", mmap_mode="r")[t26]
    r20_26 = env.adj_c_ff[t26] / np.maximum(env.adj_c_ff[t26 - 20], 1e-6) - 1.0
    us_r20_26 = np.where(has_hist, (arr_scis26 + r20_26)[np.maximum(j_arr, 0)], np.nan)
    scis_us_27 = us_r20_26 - r20_27

    arr_d307_26 = np.load(W2B_CACHE / "h_S1_D3_07_Beta_Amplified_Oversold_Score.npy", mmap_mode="r")[t26]
    beta_26 = np.where(has_hist & (r20_26[np.maximum(j_arr, 0)] < -1e-4), arr_d307_26[np.maximum(j_arr, 0)] / np.maximum(-r20_26[np.maximum(j_arr, 0)], 1e-4), np.nan)
    # Fill remaining betas from 120d regression ending t26
    csi_r120 = np.diff(env.csi300_close[t26 - 120 : t26 + 1]) / np.maximum(env.csi300_close[t26 - 120 : t26], 1e-6)
    var_m = float(np.var(csi_r120))
    for i_df in np.where(has_hist & ~np.isfinite(beta_26))[0]:
        jj = int(j_arr[i_df])
        sr = np.diff(env.adj_c_ff[t26 - 120 : t26 + 1, jj]) / np.maximum(env.adj_c_ff[t26 - 120 : t26, jj], 1e-6)
        if np.all(np.isfinite(sr)) and var_m > 1e-10:
            beta_26[i_df] = float(np.cov(sr, csi_r120, ddof=0)[0, 1] / var_m)
    beta_26 = np.nan_to_num(beta_26, nan=float(np.nanmedian(beta_26)))
    d307_27 = beta_26 * np.maximum(0.0, -r20_27)

    arr_bstar26 = np.load(W2A_CACHE / "d8_beta_dn_star50_120d.npy", mmap_mode="r")[t26]
    bstar_27 = np.where(has_hist, arr_bstar26[np.maximum(j_arr, 0)], np.nan)  # STAR50 was +15.07% on 11-27 (not down day)
    arr_lmr_dd26 = np.load(W2B_CACHE / "d2_sw2_lmr_x_dd120.npy", mmap_mode="r")[t26]
    lmr_dd_27 = np.where(has_hist, arr_lmr_dd26[np.maximum(j_arr, 0)], np.nan)
    gm_qoq_27 = np.where(has_hist, env.w6_gm_qoq[t26, np.maximum(j_arr, 0)], np.nan)
    d1_os40_27 = -r40_27

    # Eligibility masks for S1_V41
    is_20cm = df27["is_20cm"].fillna(0).to_numpy() == 1
    trad = (df27["is_bj"] == 0) & (df27["is_st"] == 0) & (df27["is_tradable"] == 1) & (df27["list_days_t0"] >= 60) & (amt20_27 >= 2.0)
    roe = df27["roe"].fillna(-999.0).to_numpy(np.float64)
    ocf = df27["ocf_to_ni"].fillna(0.0).to_numpy(np.float64)
    rvy = df27["rev_yoy"].fillna(-999.0).to_numpy(np.float64)
    not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))

    elig_sh = trad & is_20cm & not_collapse & ((dd60_27 <= -0.19) | (dd120_27 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
    elig_bu = trad & is_20cm & not_collapse & ((dd60_27 <= -0.18) | (dd120_27 <= -0.25)) & (r1 >= 0.04) & (amt_spk >= 1.15) & (amt_spk <= 3.0)

    def _rk01(v: np.ndarray, m: np.ndarray) -> np.ndarray:
        res = np.zeros(len(v), dtype=np.float64)
        ok = m & np.isfinite(v)
        if ok.sum() > 1:
            res[ok] = se.rankdata(v[ok], method="average") / float(ok.sum())
        return res

    # Industry-agnostic S1_V41 Shield & Burst scores (W2B_SHIELD_AG / W2B_BURST_AG / COOP_BURST_AG)
    w03_proxy = np.zeros(len(df27), dtype=np.float64)
    valid_hist_mask = has_hist
    ir_z = np.clip(df27["ir_cnt_60d"].fillna(0.0).to_numpy() / 5.0, 0.0, 1.0)
    fl_z = np.clip(df27["flash_news_60d"].fillna(0.0).to_numpy() / 5.0, 0.0, 1.0)
    lhb_z = np.clip(df27["lhb_inst_net_60d_yi"].fillna(0.0).to_numpy() / 2.0, -0.5, 1.0)
    w03_proxy = 0.20 * ir_z + 0.15 * fl_z + 0.15 * lhb_z + 0.08 * (df27["pos_preann_90d"].fillna(0).to_numpy() >= 1)

    rk_d307_sh = _rk01(d307_27, elig_sh)
    rk_scus_sh = _rk01(scis_us_27, elig_sh)
    sh_base = 0.42 * (-dd60_27) + 0.25 * (-dd120_27) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0) + w03_proxy
    sh_score = np.where(elig_sh, sh_base + 0.18 * rk_d307_sh + 0.15 * rk_scus_sh, -1e9)

    rk_scus_bu = _rk01(scis_us_27, elig_bu)
    rk_os40_bu = _rk01(d1_os40_27, elig_bu)
    rk_lmr_bu = _rk01(lmr_dd_27, elig_bu)
    rk_bstar_bu = _rk01(bstar_27, elig_bu)
    coop_mul3 = 0.60 * (rk_os40_bu * rk_lmr_bu * rk_bstar_bu)

    rk_gm = _rk01(gm_qoq_27, elig_bu)
    rk_fmv = _rk01(fmv, elig_bu)
    rk_trn = _rk01(turn_27, elig_bu)
    coop_invu = 0.25 * (1.0 - 2.0 * np.abs(rk_gm - 0.70)) + 0.20 * (1.0 - 2.0 * np.abs(rk_fmv - 0.40)) + 0.20 * (1.0 - 2.0 * np.abs(rk_trn - 0.50))
    bu_base = 0.38 * (-dd120_27) + 0.32 * (-dd60_27) + 0.38 * r1 + 0.10 * np.minimum(amt_spk, 2.8) + w03_proxy
    bu_score = np.where(elig_bu, bu_base + 0.35 * rk_scus_bu + coop_mul3 + coop_invu, -1e9)

    # Top candidates union (Top 8 Burst + Top 5 Shield)
    top_bu_idx = np.argsort(-bu_score)[:8]
    top_sh_idx = np.argsort(-sh_score)[:5]
    pick_indices = list(dict.fromkeys(list(top_bu_idx) + list(top_sh_idx)))
    pick_codes = [str(df27.loc[i, "c6s"]) for i in pick_indices]

    ks_live = ks_mod.evaluate_live_candidates("2026-11-30 09:25:00", pick_codes, mode="full_pit", live_db_refresh=True)
    ks_map = {str(r["code"]).zfill(6): r for _, r in ks_live.iterrows()}

    # Auction.db capacity caps from latest snapf (2026-11-23)
    con = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
    snap = pd.read_sql("SELECT code, amount AS auc_wan FROM snapf WHERE date=(SELECT MAX(date) FROM snapf) AND amount > 0", con)
    con.close()
    snap["c6s"] = snap["code"].astype(str).str.slice(0, 6)
    m_auc = snap.merge(df27[["c6s", "amt20_pre_yi", "is_st", "is_bj"]], on="c6s", how="inner")
    m_auc = m_auc[(m_auc["is_st"] == 0) & (m_auc["is_bj"] == 0)]

    def _cap_wan(amt20_v: float) -> float:
        if amt20_v >= 20.0:
            sub = m_auc[m_auc["amt20_pre_yi"] >= 20.0]["auc_wan"]
        elif amt20_v >= 10.0:
            sub = m_auc[(m_auc["amt20_pre_yi"] >= 10.0) & (m_auc["amt20_pre_yi"] < 20.0)]["auc_wan"]
        elif amt20_v >= 5.0:
            sub = m_auc[(m_auc["amt20_pre_yi"] >= 5.0) & (m_auc["amt20_pre_yi"] < 10.0)]["auc_wan"]
        else:
            sub = m_auc[(m_auc["amt20_pre_yi"] >= 2.0) & (m_auc["amt20_pre_yi"] < 5.0)]["auc_wan"]
        return round(float(np.median(sub) * 0.05), 1) if len(sub) else 7.2

    # Latest Weekly1000 & Wave 10A macro verdict for 2026-11-30
    wk_last = pd.read_parquet(WEEKLY_PARQ)
    wk_last = wk_last[wk_last["entry_date"].notna()].sort_values("entry_date").iloc[-1]
    inj_now = float(wk_last["wp_inject_total_incl_div_mcap_12m"])
    nwp_now = float(wk_last["wp_net_waterpool_incl_div_mcap_12m"])
    srv_now = float(wk_last["f5_me_exchange_surv_w30"])

    # Compute Wave 10A on 2026-11-27
    pb27 = pd.read_parquet(PB_DAILY_PARQ).sort_values("date").iloc[-1]
    w1b27 = pd.read_parquet(W1B_DAILY_PARQ).sort_values("date").iloc[-1]
    w10a_ovr_27 = bool(
        ((float(w1b27["llm_is_hard_action_rescue_1d"]) >= 1 or float(w1b27["llm_is_strong_rescue_5d"]) >= 1)
         and (float(pb27["v3_score_eod"]) >= 65 or float(pb27["mkt_amt_pct250"]) >= 0.50 or float(pb27["csi300_cc_ret"]) >= 0.02))
        or (float(pb27["v3_score_eod"]) >= 70 and float(pb27["csi300_cc_ret"]) >= 0.015)
    )
    w1_red = (inj_now < 1.95) and (nwp_now < 0.0)
    w2_red = (nwp_now < 0.0) and (srv_now >= 2.0)
    macro_verdict = "SKIP_0PCT_WEEKLY_SHIELD_RED" if w1_red else ("ACTIVE_FAST_REENTRY_50PCT" if w10a_ovr_27 else "ACTIVE_100PCT")

    card_rows = []
    bu_rank_map = {int(i): r + 1 for r, i in enumerate(np.argsort(-bu_score))}
    sh_rank_map = {int(i): r + 1 for r, i in enumerate(np.argsort(-sh_score))}

    for rank_i, i in enumerate(pick_indices, 1):
        r = df27.loc[i]
        c6s = str(r["c6s"])
        kr = ks_map.get(c6s, {})
        ks_verd = str(kr.get("verdict", "UNKNOWN"))
        c_close = float(r["close"])
        a20 = float(amt20_27[i])
        cap_w = _cap_wan(a20)
        lot_px_wan = c_close * 200.0 / 10000.0
        bu_rk = bu_rank_map[i] if elig_bu[i] else 999
        sh_rk = sh_rank_map[i] if elig_sh[i] else 999
        leg_role = "BOTH_75B_25S" if (i in top_bu_idx and i in top_sh_idx) else ("BURST_75PCT" if i in top_bu_idx else "SHIELD_25PCT")
        card_rows.append({
            "card_rank": rank_i,
            "c6": c6s,
            "name": str(r["name"]),
            "sw1": str(r["sw1"]),
            "sw2": str(r["sw2"]),
            "leg_role": leg_role,
            "burst_rank": int(bu_rk),
            "shield_rank": int(sh_rk),
            "s1_v41_burst_score": round(float(bu_score[i]), 4) if elig_bu[i] else None,
            "s1_v41_shield_score": round(float(sh_score[i]), 4) if elig_sh[i] else None,
            "close_1127": round(c_close, 2),
            "ret_t0_pct": round(float(r1[i]) * 100.0, 2),
            "ret_20d_27_pct": round(float(r20_27[i]) * 100.0, 2),
            "dd60_27_pct": round(float(dd60_27[i]) * 100.0, 2),
            "amt20_yi": round(a20, 2),
            "vol_spike_t0": round(float(amt_spk[i]), 2),
            "float_mv_yi": round(float(fmv[i]), 1),
            "ks_v4_verdict": ks_verd,
            "ks_hard_rules": str(kr.get("hard_rules", "")),
            "ks_soft_rules": str(kr.get("soft_rules", "")),
            "ks_evidence": str(kr.get("evidence", "")),
            "macro_shield_verdict": macro_verdict,
            "recommended_pos_pct": 0.0 if (w1_red or ks_verd == "HARD_KILL") else (75.0 if "BURST" in leg_role else 25.0),
            "sweet_open_lo_px": round(c_close * 0.975, 2),
            "sweet_open_hi_px": round(c_close * 1.040, 2),
            "hard_abort_px": round(c_close * 1.050, 2),
            "mode_c_dip_limit_px": round(c_close * 1.020, 2),
            "auction_0925_cap_wan": cap_w,
            "min_200sh_lot_wan": round(lot_px_wan, 2),
            "order_method": f"09:25竞价限价<=+4.0%(上限{cap_w}万/笔,超限拆入连续竞价);开盘>+5.0%严禁追高",
        })

    card_df = pd.DataFrame(card_rows)
    card_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    return {
        "signal_date": "2026-11-27",
        "target_trade_date": "2026-11-30",
        "indices_1127": {
            "up_ratio_pct": round(idx27["up_stocks"] / idx27["tradable_stocks"] * 100.0, 2),
            "two_market_amt_yi": round(float(idx27["two_market_amt_yi_indices"]), 2),
            "csi300_ret_pct": round(float(pb27["csi300_cc_ret"]) * 100.0, 2),
            "v3_score_eod": round(float(pb27["v3_score_eod"]), 2),
            "mkt_amt_pct250": round(float(pb27["mkt_amt_pct250"]), 3),
            "llm_strong_rescue_5d": float(w1b27["llm_is_strong_rescue_5d"]),
            "wave10a_fast_reentry_override": w10a_ovr_27,
        },
        "weekly1000_shield": {
            "entry_date": str(wk_last["entry_date"])[:10],
            "wp_inject_pct_of_300": round(inj_now, 4),
            "net_wp_share": round(nwp_now, 4),
            "wp_n_surv_w30": srv_now,
            "w1_red_skip": w1_red,
            "w2_red_skip": w2_red,
            "macro_verdict": macro_verdict,
        },
        "n_eligible_burst_pool": int(elig_bu.sum()),
        "n_eligible_shield_pool": int(elig_sh.sum()),
        "n_card_rows": int(len(card_df)),
        "ks_hard_kill_cnt": int((card_df["ks_v4_verdict"] == "HARD_KILL").sum()),
        "ks_soft_warn_cnt": int((card_df["ks_v4_verdict"] == "SOFT_WARN").sum()),
        "card_preview": card_df.head(10).to_dict("records"),
    }
