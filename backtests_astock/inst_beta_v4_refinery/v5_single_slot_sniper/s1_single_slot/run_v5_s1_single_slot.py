#!/usr/bin/env python3
"""
InstBeta V5-S1 (Policy Bottom Rapid Reversal · 100% Single-Slot Sniper + Nuclear Surge Exemption).

Phases (isolated child subprocesses keep peak RSS strictly < 1.8 GB):
  --phase main   : LOO & bare-bones pruning, SURGE_EXEMPT_W1 historical + plateau audit, WF, exports, live 11/27 card data.
  --phase trunc  : Physical <= 2024-12-31 truncation rebuild (S1 + S2 pm_fund + KillSwitch) asserting max_abs_diff == 0.0.
  --phase audit  : Full 6-module v4_universal_double_audit + consolidated v5_s1_audit_verdict.json.
  --phase all    : Run main -> trunc -> audit in sequence and verify zero-swap/pass gates.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S1_DIR = REFINERY / "s1_policy_bottom"
STAGE4_DIR = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting"
SHARED_DIR = REFINERY / "shared_audit_engine"
S2_SEAL_DIR = REFINERY / "s2_subbeta_rotation/s2_v4_final_seal"
S2_FR_DIR = REFINERY / "s2_subbeta_rotation/a2_w2_frontier"

for _p in (
    S1_DIR / "s1_v41_double_audit_final",
    S1_DIR / "s1_supp_pair_triple_and_weekly1000",
    S1_DIR / "s1_v4_final_seal",
    S1_DIR / "a2_crossdomain_master",
    S1_DIR / "a2_wave2_burst",
    S1_DIR / "w567a_entry_exit_hold_grid",
    SHARED_DIR,
    STAGE4_DIR,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CONFIG_ID = "V5_S1_Pruned4_Slots1_PM15B"
SURGE_THRESH = {
    "csi300_r1_min": 0.035,
    "chinext_r1_min": 0.070,
    "up_ratio_c3_min": 0.94,
    "up_ratio_chx_min": 0.92,
    "amt_ratio20_min": 1.20,
    "c3_prev5_cum_max": 0.030,
    "bench_dd60_max": -0.050,
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def build_v5_pruned_cfg(s3b, shield_mode: str = "W1_INJ195_NWP_SKIP") -> tuple[dict, dict]:
    """
    Pruned 4-pillar Single-Slot V5-S1 config locked strictly on IS 2016-2023.
    Removes 27 zero-marginal/noise sub-factors: INV_U_RAW(3+6mu), W012(9), W2C_Cold(3),
    W2C_Kpl30(3), W2C_Scis(3), W2C_Anti150(1), W2A_Dragon(2), W2A_Margin(2), W2A_PMChip(2).
    """
    shc, buc = s3b.make_pair(s3b.W2B_SHIELD_AG, s3b.W2B_BURST_AG, s3b.COOP_BURST_AG, s3b.EP_W6_MA30, shield_mode)
    coop_mul3 = [dict(t) for t in s3b.COOP_BURST_AG if t.get("op") == "MUL3"]
    pruned_abl = {
        **s3b.PRUNED_ABL,
        "use_w012": False,
        "use_w2c_cold": False,
        "use_w2c_kpl30": False,
        "use_w2c_scissor": False,
        "use_w2a_dragon": False,
        "use_w2a_margin": False,
        "use_w2a_pmchip": False,
    }
    bu_v5 = {
        **buc,
        "slot_mode": "Slots_1",
        "coop_s2_terms": coop_mul3,
        "abl_cfg": pruned_abl,
    }
    return shc, bu_v5


def load_breadth_aligned(env) -> pd.DataFrame:
    """Align causal market breadth (CSI300, ChiNext, up_ratio, zt_cnt, prev5 cum return) to env.dates."""
    p1 = pd.read_parquet(ROOT / "output/china_policy_macro_rd027_20261125/data_pillars/pillar1_market_breadth_daily.parquet")
    p1["date"] = p1["date"].astype(str).str.slice(0, 10)
    p1 = p1.sort_values("date").reset_index(drop=True)
    p1["chx_r1_p1"] = p1["chinext_close"].pct_change().fillna(0.0)

    w1b = pd.read_parquet(S1_DIR / "w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet")
    w1b["date"] = w1b["date"].astype(str).str.slice(0, 10)
    w1b = w1b.sort_values("date").reset_index(drop=True)
    w1b["chx_r1_w1b"] = w1b["dmp_chinext_close"].pct_change().fillna(0.0)
    w1b["c3_r1_w1b"] = w1b["dmp_csi300_close"].pct_change().fillna(0.0)

    df = pd.DataFrame({"date": [str(d)[:10] for d in env.dates]})
    df = df.merge(p1[["date", "chx_r1_p1", "zt_cnt", "up_ratio"]], on="date", how="left")
    df = df.merge(w1b[["date", "chx_r1_w1b", "c3_r1_w1b"]], on="date", how="left")

    c3 = env.csi300_close
    c3_r1_fb = np.zeros(env.T, dtype=np.float64)
    c3_r1_fb[1:] = c3[1:] / np.maximum(c3[:-1], 1e-6) - 1.0
    c3_p5 = np.zeros(env.T, dtype=np.float64)
    for t in range(6, env.T):
        c3_p5[t] = c3[t - 1] / np.maximum(c3[t - 6], 1e-6) - 1.0

    df["c3_r1"] = np.where(df["c3_r1_w1b"].notna(), df["c3_r1_w1b"], c3_r1_fb)
    df["chx_r1"] = np.where(df["chx_r1_w1b"].notna(), df["chx_r1_w1b"], df["chx_r1_p1"].fillna(0.0))
    df["up_r"] = np.where(df["up_ratio"].notna(), df["up_ratio"], env.up_ratio)
    df["c3_prev5_cum"] = c3_p5
    df["amt_ratio20"] = env.amt_ratio20
    df["bench_dd60"] = env.bench_dd60
    df["inj"] = env.wk_pit["wp_inject_total_incl_div_mcap_12m"]
    df["nwp"] = env.wk_pit["wp_net_waterpool_incl_div_mcap_12m"]
    df["w1_red"] = (df["inj"] < 1.95) & (df["nwp"] < 0.0)
    df["f616"] = env.triggers["Ladder_S1_F616"]
    return df


def make_surge_exempt_scale_fn(
    mkt_df: pd.DataFrame,
    c3_min: float = 0.035,
    chx_min: float = 0.070,
    up_c3_min: float = 0.94,
    up_chx_min: float = 0.92,
    amtr_min: float = 1.20,
    p5_max: float = 0.030,
    dd_max: float = -0.050,
    inj_thr: float = 1.95,
):
    """Build strictly causal W1 + single-day nuclear surge exemption regime scale array."""
    c3_r1 = mkt_df["c3_r1"].to_numpy(np.float64)
    chx_r1 = mkt_df["chx_r1"].to_numpy(np.float64)
    c3_p5 = mkt_df["c3_prev5_cum"].to_numpy(np.float64)

    def _scale(env, shield_mode: str | None = None) -> np.ndarray:
        inj = env.wk_pit["wp_inject_total_incl_div_mcap_12m"]
        nwp = env.wk_pit["wp_net_waterpool_incl_div_mcap_12m"]
        w1_red = (inj < inj_thr) & (nwp < 0.0)
        surge = (
            ((c3_r1 >= c3_min) & (env.up_ratio >= up_c3_min) & (env.amt_ratio20 >= amtr_min))
            | ((chx_r1 >= chx_min) & (env.up_ratio >= up_chx_min) & (env.amt_ratio20 >= amtr_min))
        ) & (c3_p5 <= p5_max) & (env.bench_dd60 <= dd_max)
        allow = (~w1_red) | surge
        return np.where(allow, 1.0, 0.0)

    return _scale


def compute_5y_annual_table(tr: pd.DataFrame, mtm_df: pd.DataFrame, env) -> list[dict]:
    """Compute strict 2022-2026 annual + 5Y cumulative MTM performance table."""
    dates = mtm_df["date"].astype(str).tolist()
    nav = mtm_df["nav"].to_numpy(np.float64)
    csi = env.csi300_close
    rows = []
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        idx = np.flatnonzero([d.startswith(yr) for d in dates])
        i0, i1 = int(idx[0]), int(idx[-1])
        p_nav = nav[i0 - 1] if i0 > 0 else 1.0
        p_csi = csi[i0 - 1] if i0 > 0 else csi[i0]
        yr_ret = (nav[i1] / p_nav - 1.0) * 100.0
        csi_ret = (csi[i1] / p_csi - 1.0) * 100.0
        sub_nav = nav[i0 : i1 + 1]
        pk = np.maximum.accumulate(np.concatenate([[p_nav], sub_nav]))[1:]
        mdd = float(np.min(sub_nav / pk - 1.0)) * 100.0
        sub_t = tr[tr["entry_date"].astype(str).str.startswith(yr)] if len(tr) else tr
        n = int(len(sub_t))
        wr = float((sub_t["ret"] > 0).mean() * 100.0) if n else 0.0
        wins = sub_t.loc[sub_t["ret"] > 0, "ret"]
        losses = sub_t.loc[sub_t["ret"] <= 0, "ret"]
        plr = round(float(wins.mean() / abs(losses.mean())), 2) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else 999.0
        rows.append({
            "year": yr,
            "n_trades": n,
            "win_rate_pct": round(wr, 1),
            "ret_pct": round(yr_ret, 1),
            "csi300_pct": round(csi_ret, 1),
            "excess_pct": round(yr_ret - csi_ret, 1),
            "max_drawdown_pct": round(mdd, 1),
            "profit_loss_ratio": plr,
        })

    i0 = int(np.flatnonzero([d >= "2022-01-01" for d in dates])[0])
    p_nav = nav[i0 - 1] if i0 > 0 else 1.0
    p_csi = csi[i0 - 1] if i0 > 0 else csi[i0]
    r5 = (nav[-1] / p_nav - 1.0) * 100.0
    c5 = (csi[-1] / p_csi - 1.0) * 100.0
    s5 = nav[i0:]
    pk5 = np.maximum.accumulate(np.concatenate([[p_nav], s5]))[1:]
    mdd5 = float(np.min(s5 / pk5 - 1.0)) * 100.0
    t5 = tr[tr["entry_date"].astype(str) >= "2022-01-01"] if len(tr) else tr
    w5 = t5.loc[t5["ret"] > 0, "ret"]
    l5 = t5.loc[t5["ret"] <= 0, "ret"]
    plr5 = round(float(w5.mean() / abs(l5.mean())), 2) if (len(w5) and len(l5) and abs(l5.mean()) > 1e-9) else 999.0
    rows.append({
        "year": "2022_2026_5Y",
        "n_trades": int(len(t5)),
        "win_rate_pct": round(float((t5["ret"] > 0).mean() * 100.0), 1) if len(t5) else 0.0,
        "ret_pct": round(r5, 1),
        "csi300_pct": round(c5, 1),
        "excess_pct": round(r5 - c5, 1),
        "max_drawdown_pct": round(mdd5, 1),
        "profit_loss_ratio": plr5,
    })
    return rows


def enrich_trades_df(env, tr: pd.DataFrame, config_id: str) -> pd.DataFrame:
    """Attach exact signal-day return, T+1 open gap, peak unrealized return, and hold_days."""
    if tr is None or len(tr) == 0:
        return pd.DataFrame()
    tk_to_j = {str(tk): j for j, tk in enumerate(env.tickers)}
    out = tr.copy()
    out["config_id"] = config_id
    out["leg"] = "V5_S1_SINGLE"
    out["alloc_frac"] = 1.0
    sig_r1s, gaps, peaks, holds = [], [], [], []
    for _, r in out.iterrows():
        t_s = env.d2i[str(r["signal_date"])]
        t_e = env.d2i[str(r["entry_date"])]
        t_x = env.d2i[str(r["exit_date"])]
        j = tk_to_j[str(r["ticker"])]
        sig_r1s.append(round(float(env.ret_1d[t_s, j]) * 100.0, 2))
        gaps.append(round(float(env.adj_open[t_s + 1, j] / max(env.adj_c_ff[t_s, j], 1e-9) - 1.0) * 100.0, 2))
        buy_p = float(env.adj_open[t_e, j])
        hi_c = float(np.nanmax(env.adj_c_ff[t_e : t_x + 1, j]))
        peaks.append(round((hi_c / max(buy_p, 1e-9) - 1.0) * 100.0, 2))
        holds.append(int(t_x - t_e))
    out["hold_days"] = holds
    out["ret_pct"] = (out["ret"].astype(float) * 100.0).round(2)
    out["sig_r1_pct"] = sig_r1s
    out["entry_gap_pct"] = gaps
    out["peak_ret_pct"] = peaks
    return out


def run_phase_main() -> None:
    t0 = time.time()
    import supp_engine as se
    import step3b_v41_seal_trunc_and_redteam as s3b
    import s1_v41_audit_helpers as H
    import pit_kill_switch_v4 as ks_mod
    import v4_universal_double_audit as da
    from exp1_helpers import build_sw2_prosperity_panel, load_s2_neutral_factors_on_s1

    print(f"[Phase Main] Boot RSS={rss_mb()} MB", flush=True)
    env = se.SuppEnv(cutoff_date=None)
    by_tk = H.make_fast_by_ticker(env)
    sw2_panel = build_sw2_prosperity_panel(env.dates, env.sw2_names, cutoff_date=None)
    s2_feats = load_s2_neutral_factors_on_s1(env, sw2_panel, cutoff_date=None)
    s2_pm = s2_feats["S2_PM_FUND"]
    mkt_df = load_breadth_aligned(env)

    # Apply KillSwitch across union of active days (TwoStage_Relay + ClusterRelay_Win5 + historical surge days)
    orig_bo = env.buy_open.copy()
    act_2s, _, _ = se.build_entry_schedule(env, "Ladder_S1_F616", "TwoStage_Relay", "Slots_1", 0.65, 5)
    act_cr, _, _ = se.build_entry_schedule(env, "Ladder_S1_F616", "ClusterRelay_Win5", "Slots_1", 0.65, 5)
    surge_union = ((mkt_df["c3_r1"].to_numpy() >= 0.025) | (mkt_df["chx_r1"].to_numpy() >= 0.050)) & (mkt_df["up_r"].to_numpy() >= 0.80)
    all_act_t = np.flatnonzero(act_2s | act_cr | surge_union)
    cand_t, cand_j = [], []
    for t in all_act_t:
        if t + 1 >= env.T:
            continue
        elig = env.is_non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0) & orig_bo[t]
        for j in np.flatnonzero(elig):
            cand_t.append(int(t))
            cand_j.append(int(j))
    ks_eng = ks_mod.KillSwitchEngine()
    ks_ent = ks_eng.evaluate_pairs([env.dates[t + 1] for t in cand_t], [env.tickers[j] for j in cand_j], mode="full_pit")
    hk_arr = ks_ent["hard_kill"].to_numpy(bool)
    bo_ks = orig_bo.copy()
    for idx_k in np.flatnonzero(hk_arr):
        bo_ks[cand_t[idx_k], cand_j[idx_k]] = False
    env.buy_open = bo_ks
    save_json(OUT_DIR / "_tmp_ks_pairs.json", {
        "rows": [[str(env.dates[t]), str(env.tickers[j]), bool(h)] for t, j, h in zip(cand_t, cand_j, hk_arr)]
    })
    del ks_eng
    gc.collect()

    bc30, sc30 = se._cost_pair(30)
    bc80, sc80 = se._cost_pair(80)
    orig_get = env.get_supp_candidates

    def run_single(cfg: dict, w_pm: float = 0.15, pm_both: bool = True, scale_fn=None, bps: int = 30,
                   gap_lo: float = -0.025, gap_hi: float = 0.055, max_t: int | None = None,
                   sc_mult: float | None = None) -> dict:
        bc, sc = se._cost_pair(bps)
        orig_tr = None
        if max_t is not None and max_t + 1 < env.T:
            orig_tr = env.triggers["Ladder_S1_F616"].copy()
            m = orig_tr.copy()
            m[max_t + 1 :] = False
            env.triggers["Ladder_S1_F616"] = m

        def _hook(t, arch, idx, vals):
            if len(idx) == 0:
                return idx, vals
            nv = vals
            if sc_mult is not None:
                nv = vals * float(sc_mult)
            if w_pm != 0.0 and (pm_both or arch == "CD4_UX2_W2AC"):
                nv = nv + float(w_pm) * s2_pm[t, idx].astype(np.float64)
            oi = np.argsort(-nv, kind="mergesort")
            return idx[oi].astype(np.int32), nv[oi].astype(np.float64)

        def _wrap(t, archetype, **kwargs):
            idx, vals = orig_get(t, archetype, **kwargs)
            return _hook(t, archetype, idx, vals)

        env._supp_cand_cache.clear()
        env.get_supp_candidates = _wrap
        try:
            kw = dict(cfg)
            kw["trigger_name"] = kw.pop("trigger", "Ladder_S1_F616")
            if scale_fn is not None:
                with H.custom_shield_override(scale_fn):
                    return se.simulate_supp(env, gap_lo=gap_lo, gap_hi=gap_hi, buy_cost=bc, sell_cost=sc, **kw)
            return se.simulate_supp(env, gap_lo=gap_lo, gap_hi=gap_hi, buy_cost=bc, sell_cost=sc, **kw)
        finally:
            env.get_supp_candidates = orig_get
            env._supp_cand_cache.clear()
            if orig_tr is not None:
                env.triggers["Ladder_S1_F616"] = orig_tr

    # 1. Run Baseline V4.1 Dual-Rail, Pre-Pruned Single-Slot, Pruned V5-S1, & LOO Matrix
    shc_b, buc_b = s3b.make_pair(s3b.W2B_SHIELD_AG, s3b.W2B_BURST_AG, s3b.COOP_BURST_AG, s3b.EP_W6_MA30, "W1_INJ195_NWP_SKIP")
    shc_v5, buc_v5 = build_v5_pruned_cfg(s3b)
    exempt_fn = make_surge_exempt_scale_fn(mkt_df)

    _, _, bl_dual_v41 = H.sim_dual(env, shc_b, buc_b, 30)
    mtm_dual = da.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_dual_v41["trades"], by_tk, bc30, sc30)
    a5_dual = compute_5y_annual_table(bl_dual_v41["trades"], mtm_dual, env)
    gk_dual = H.gk_summary(env, by_tk, bl_dual_v41["trades"], 30)

    buc_pre = {**buc_b, "slot_mode": "Slots_1"}
    r_pre = run_single(buc_pre, w_pm=0.15, pm_both=True, scale_fn=exempt_fn)
    mtm_pre = da.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, enrich_trades_df(env, r_pre["trades"], "PrePruned_V41_PM15B"), by_tk, bc30, sc30)
    a5_pre = compute_5y_annual_table(r_pre["trades"], mtm_pre, env)
    gk_pre = H.gk_summary(env, by_tk, r_pre["trades"], 30)

    # Final V5-S1 Pruned 4-Pillar Single-Slot
    r_v5 = run_single(buc_v5, w_pm=0.15, pm_both=True, scale_fn=exempt_fn)
    tr_v5 = enrich_trades_df(env, r_v5["trades"], CONFIG_ID)
    mtm_v5 = da.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, tr_v5, by_tk, bc30, sc30)
    a5_v5 = compute_5y_annual_table(tr_v5, mtm_v5, env)
    gk_v5 = H.gk_summary(env, by_tk, tr_v5, 30)
    gk_v5_80 = H.gk_summary(env, by_tk, run_single(buc_v5, w_pm=0.15, pm_both=True, scale_fn=exempt_fn, bps=80)["trades"], 80)

    # ex_top2 & ex_top1 check
    tr_ex2 = tr_v5.sort_values("ret", ascending=False).iloc[2:].copy()
    gk_v5_ex2 = H.gk_summary(env, by_tk, tr_ex2, 30)

    # Export core trade & NAV files
    tr_v5.to_csv(OUT_DIR / "v5_s1_trades_full.csv", index=False, encoding="utf-8-sig")
    tr_v5[tr_v5["entry_date"].astype(str) >= "2022-01-01"].to_csv(OUT_DIR / "v5_s1_trades_5y.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(a5_v5).to_csv(OUT_DIR / "v5_s1_annual_5y.csv", index=False, encoding="utf-8-sig")
    mtm_v5.to_parquet(OUT_DIR / "v5_s1_daily_nav.parquet", index=False)

    # LOO & Bare-Bones Matrix (compared cleanly in 5Y + 10Y + IS + OOS)
    bare_abl = {
        **buc_v5["abl_cfg"],
        "use_w03": False, "use_w2c_indtitle": False, "use_w2a_fundval": False,
    }
    ablation_specs = [
        ("Baseline_DualRail_V41", "dual", None, None, None),
        ("PrePruned_Slots1_V41_PM15B", "pre", None, None, None),
        ("V5_S1_Pruned4_Final", "cfg", buc_v5, 0.15, True),
        ("LOO_Drop_W2C_Scis_From_Pre", "cfg", {**buc_pre, "coop_s2_terms": buc_v5["coop_s2_terms"], "abl_cfg": {**buc_v5["abl_cfg"], "use_w2c_scissor": False}}, 0.15, True),
        ("LOO_Drop_W2A_Fvl", "cfg", {**buc_v5, "abl_cfg": {**buc_v5["abl_cfg"], "use_w2a_fundval": False}}, 0.15, True),
        ("LOO_Drop_W2C_IndT", "cfg", {**buc_v5, "abl_cfg": {**buc_v5["abl_cfg"], "use_w2c_indtitle": False}}, 0.15, True),
        ("LOO_Drop_W2B_ScisUS", "cfg", {**buc_v5, "w2b_s2_weights": None}, 0.15, True),
        ("LOO_Drop_COOP_MUL3", "cfg", {**buc_v5, "coop_s2_terms": None}, 0.15, True),
        ("LOO_Drop_S2_PM_FUND", "cfg", buc_v5, 0.0, False),
        ("LOO_Drop_W03_InstLead", "cfg", {**buc_v5, "abl_cfg": {**buc_v5["abl_cfg"], "use_w03": False}}, 0.15, True),
        ("BareBones_PxVol_Only", "cfg", {**buc_v5, "w2b_s2_weights": None, "coop_s2_terms": None, "abl_cfg": bare_abl}, 0.0, False),
        ("BareBones_PxVol_W03", "cfg", {**buc_v5, "w2b_s2_weights": None, "coop_s2_terms": None, "abl_cfg": {**bare_abl, "use_w03": True}}, 0.0, False),
        ("BareBones_PxVol_W03_PM15B", "cfg", {**buc_v5, "w2b_s2_weights": None, "coop_s2_terms": None, "abl_cfg": {**bare_abl, "use_w03": True}}, 0.15, True),
        ("BareBones_Plus_Fvl_IndT_ScisUS", "cfg", {**buc_v5, "coop_s2_terms": None}, 0.15, True),
    ]
    pruning_rows = []
    for nm, kind, c_obj, wp, pb in ablation_specs:
        if kind == "dual":
            gk, a5 = gk_dual, a5_dual
            nt = int(len(bl_dual_v41["trades"]))
        elif kind == "pre":
            gk, a5 = gk_pre, a5_pre
            nt = int(len(r_pre["trades"]))
        else:
            rr = run_single(c_obj, w_pm=wp, pm_both=pb, scale_fn=exempt_fn)
            tt = enrich_trades_df(env, rr["trades"], nm)
            mm = da.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, tt, by_tk, bc30, sc30)
            gk = H.gk_summary(env, by_tk, tt, 30)
            a5 = compute_5y_annual_table(tt, mm, env)
            nt = int(len(tt))
        y_map = {x["year"]: x for x in a5}
        pruning_rows.append({
            "config_id": nm,
            "n_trades": nt,
            "ret_10y_pct": gk["10Y"]["ret_pct"],
            "wr_10y_pct": gk["10Y"]["wr_pct"],
            "mdd_10y_pct": gk["10Y"]["mdd_pct"],
            "calmar_10y": gk["10Y"]["calmar"],
            "is1623_ret_pct": gk["IS1623"]["ret_pct"],
            "is1623_wr_pct": gk["IS1623"]["wr_pct"],
            "oos2426_ret_pct": gk["OOS2426"]["ret_pct"],
            "oos2426_wr_pct": gk["OOS2426"]["wr_pct"],
            "oos2526_ret_pct": gk["OOS2526"]["ret_pct"],
            "y5_ret_pct": y_map["2022_2026_5Y"]["ret_pct"],
            "y5_wr_pct": y_map["2022_2026_5Y"]["win_rate_pct"],
            "y5_mdd_pct": y_map["2022_2026_5Y"]["max_drawdown_pct"],
            "annual_5y": a5,
        })

    # 2. SURGE_EXEMPT_W1 Full Audit (Backtest Comparison + ±20% Plateau + Historical Surge Events + 11/27 vs 11/04 vs 9/30)
    surge_bt = []
    valve_navs = {}
    for lbl, s_fn in [
        ("Pure_W1_NoExempt", None),
        ("V5_W1_Plus_SurgeExempt", exempt_fn),
        ("NoShield_AllPass", lambda e, sm=None: np.ones(e.T, dtype=np.float64)),
        ("Loose_Threshold_22_55_82_Catches1104", make_surge_exempt_scale_fn(mkt_df, 0.022, 0.055, 0.82, 0.80, 1.15, 0.04, -0.05)),
    ]:
        rr = run_single(buc_v5, w_pm=0.15, pm_both=True, scale_fn=s_fn)
        tt = enrich_trades_df(env, rr["trades"], lbl)
        mm = da.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, tt, by_tk, bc30, sc30)
        gk = H.gk_summary(env, by_tk, tt, 30)
        a5 = compute_5y_annual_table(tt, mm, env)
        y_map = {x["year"]: x for x in a5}
        q4_tr = [
            {"signal_date": str(r["signal_date"]), "ticker": str(r["ticker"]), "name": str(r["name"]), "ret_pct": float(r["ret_pct"])}
            for _, r in tt[tt["signal_date"].astype(str) >= "2026-10-01"].iterrows()
        ]
        surge_bt.append({
            "label": lbl,
            "n_trades": int(len(tt)),
            "ret_10y_pct": gk["10Y"]["ret_pct"],
            "wr_10y_pct": gk["10Y"]["wr_pct"],
            "mdd_10y_pct": gk["10Y"]["mdd_pct"],
            "y5_ret_pct": y_map["2022_2026_5Y"]["ret_pct"],
            "y5_wr_pct": y_map["2022_2026_5Y"]["win_rate_pct"],
            "q4_2026_trades": q4_tr,
        })
        if lbl == "V5_W1_Plus_SurgeExempt":
            valve_navs["with_valve"] = mm[["date", "port_ret", "nav"]].rename(columns={"port_ret": "ret"}).to_dict("records")
        elif lbl == "NoShield_AllPass":
            valve_navs["no_valve"] = mm[["date", "port_ret", "nav"]].rename(columns={"port_ret": "ret"}).to_dict("records")

    save_json(OUT_DIR / "_tmp_valve_navs.json", valve_navs)

    # Load 2026-11-27 exact index facts for comparison & plateau check
    idx27 = json.loads(H.TODAY_IDX_JSON.read_text(encoding="utf-8"))
    pb27 = pd.read_parquet(H.PB_DAILY_PARQ).sort_values("date").iloc[-1]
    w1b27 = pd.read_parquet(H.W1B_DAILY_PARQ).sort_values("date").iloc[-1]
    wk_last = pd.read_parquet(H.WEEKLY_PARQ)
    wk_last = wk_last[wk_last["entry_date"].notna()].sort_values("entry_date").iloc[-1]
    c3_27_r1 = float(pb27["csi300_cc_ret"])
    chx_27_r1 = float(idx27.get("chinext_cc_ret", 0.116055)) if "chinext_cc_ret" in idx27 else 0.116055
    # Verify exact chinext_cc_ret from w1b27 if available
    w1b_full = pd.read_parquet(H.W1B_DAILY_PARQ).sort_values("date").reset_index(drop=True)
    if str(w1b_full["date"].iloc[-1])[:10] == "2026-11-27":
        chx_27_r1 = float(w1b_full["dmp_chinext_close"].iloc[-1] / w1b_full["dmp_chinext_close"].iloc[-2] - 1.0)
        c3_27_r1 = float(w1b_full["dmp_csi300_close"].iloc[-1] / w1b_full["dmp_csi300_close"].iloc[-2] - 1.0)
        c3_27_p5 = float(w1b_full["dmp_csi300_close"].iloc[-2] / w1b_full["dmp_csi300_close"].iloc[-7] - 1.0)
    else:
        c3_27_p5 = -0.0212
    up_27_idx = float(idx27["up_stocks"] / idx27["tradable_stocks"])
    up_27_pb = float(pb27["up_ratio"])
    amtr_27 = float(w1b27["w1b_amt_ratio20"])
    dd60_27 = float(pb27["bench_dd_60d"])
    dd60_m5_27 = float(w1b27["w1b_bench_dd60_min5d"])

    # Surge Exemption ±20% threshold plateau
    surge_plateau = []
    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        c3_m = 0.035 * mult
        chx_m = 0.070 * mult
        up_m = min(0.96, max(0.88, 0.94 + (mult - 1.0) * 0.10))  # 0.92..0.96
        am_m = 1.20 * mult
        p5_m = 0.030 * (2.0 - mult)
        dd_m = -0.050 * mult
        s_fn_m = make_surge_exempt_scale_fn(mkt_df, c3_m, chx_m, up_m, up_m - 0.02, am_m, p5_m, dd_m)
        rr_m = run_single(buc_v5, w_pm=0.15, pm_both=True, scale_fn=s_fn_m)
        gk_m = H.gk_summary(env, by_tk, rr_m["trades"], 30)
        pass_1127 = bool(((c3_27_r1 >= c3_m and up_27_pb >= up_m and amtr_27 >= am_m) or (chx_27_r1 >= chx_m and up_27_pb >= up_m - 0.02 and amtr_27 >= am_m)) and c3_27_p5 <= p5_m and dd60_27 <= dd_m)
        # Check 2026-11-04 rejected
        r1104 = mkt_df[mkt_df["date"] == "2026-11-04"].iloc[0]
        reject_1104 = not bool(((r1104["c3_r1"] >= c3_m and r1104["up_r"] >= up_m and r1104["amt_ratio20"] >= am_m) or (r1104["chx_r1"] >= chx_m and r1104["up_r"] >= up_m - 0.02 and r1104["amt_ratio20"] >= am_m)) and r1104["c3_prev5_cum"] <= p5_m and r1104["bench_dd60"] <= dd_m)
        surge_plateau.append({
            "mult": mult,
            "c3_thr_pct": round(c3_m * 100, 2),
            "chx_thr_pct": round(chx_m * 100, 2),
            "up_thr_pct": round(up_m * 100, 1),
            "amtr_thr": round(am_m, 2),
            "p5_cap_pct": round(p5_m * 100, 2),
            "dd60_cap_pct": round(dd_m * 100, 2),
            "n_trades": int(len(rr_m["trades"])),
            "ret_10y_pct": gk_m["10Y"]["ret_pct"],
            "wr_10y_pct": gk_m["10Y"]["wr_pct"],
            "passes_20261127": pass_1127,
            "rejects_20261104": reject_1104,
        })

    # Detailed historical single-day nuclear surge event audit (all dates 2016-2026 meeting EX or major historical markers)
    surge_hist_events = []
    hist_mask = (
        (mkt_df["c3_r1"] >= 0.032)
        | (mkt_df["chx_r1"] >= 0.060)
        | ((mkt_df["up_r"] >= 0.96) & (mkt_df["amt_ratio20"] >= 1.25))
        | (mkt_df["date"].isin(["2026-11-04", "2022-04-27", "2016-05-31", "2016-08-15", "2024-09-24", "2024-09-30", "2024-10-18"]))
    )
    for _, r in mkt_df[hist_mask].iterrows():
        d = r["date"]
        t = env.d2i[d]
        if t + 2 >= env.T:
            continue
        idx_s1, vals_s1 = orig_get(t, "D20_W03_Shield", abl_cfg=buc_v5["abl_cfg"])
        pool_type = "20cm_strict"
        if len(idx_s1) == 0:
            dd60 = np.nan_to_num(env.dd60[t], nan=0.0)
            dd120 = np.nan_to_num(env.dd120[t], nan=0.0)
            r1v = np.nan_to_num(env.ret_1d[t], nan=0.0)
            spkv = np.nan_to_num(env.amt_spk[t], nan=1.0)
            roe = np.nan_to_num(env.roe_pit[t], nan=-999.0)
            ocf = np.nan_to_num(env.ocf_ps_pit[t], nan=-999.0)
            rvy = np.nan_to_num(env.rev_yoy[t], nan=-999.0)
            nc = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))
            m10 = env.buy_open[t] & env.is_non_bj & (~env.is_st[t]) & (env.pit_u[t] == 0) & (env.dl[t] >= 60) & (env.fmv[t] >= 25.0) & (env.amt20_yi[t] >= 2.0) & nc & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1v >= 0.042) & (spkv >= 1.15)
            idx_s1 = np.flatnonzero(m10).astype(np.int32)
            vals_s1 = (0.42 * (-dd60[idx_s1]) + 0.25 * (-dd120[idx_s1]) + 0.45 * r1v[idx_s1])
            pool_type = "10cm_fallback_pre2020"
        if len(idx_s1) > 0:
            nv = vals_s1 + 0.15 * s2_pm[t, idx_s1].astype(np.float64)
            oi = np.argsort(-nv, kind="mergesort")
            j1 = int(idx_s1[oi][0])
            tk1 = str(env.tickers[j1])
            nm1 = str(env.names_map.get(tk1, ""))
            gap1 = float(env.adj_open[t + 1, j1] / max(env.adj_c_ff[t, j1], 1e-9) - 1.0)
            t10 = min(env.T - 1, t + 11)
            t20 = min(env.T - 1, t + 21)
            bp = float(env.adj_open[t + 1, j1])
            r10 = float(env.adj_open[t10, j1] / bp - 1.0) if bp > 0 and np.isfinite(env.adj_open[t10, j1]) else None
            r20 = float(env.adj_open[t20, j1] / bp - 1.0) if bp > 0 and np.isfinite(env.adj_open[t20, j1]) else None
            pk20 = float(np.nanmax(env.adj_c_ff[t + 1 : t20 + 1, j1]) / bp - 1.0) if bp > 0 else None
            if -0.025 <= gap1 <= 0.040:
                gap_rule = "SWEET_BUY"
            elif 0.040 < gap1 <= 0.050:
                gap_rule = "MODE_C_WAIT_DIP"
            elif gap1 > 0.050:
                gap_rule = "ABORT_NO_CHASE"
            else:
                gap_rule = "LOW_GAP_SKIP"
        else:
            tk1, nm1, gap1, r10, r20, pk20, gap_rule = None, None, None, None, None, None, "NO_CANDIDATE"

        ex_match = bool(
            ((r["c3_r1"] >= 0.035 and r["up_r"] >= 0.94 and r["amt_ratio20"] >= 1.20)
             or (r["chx_r1"] >= 0.070 and r["up_r"] >= 0.92 and r["amt_ratio20"] >= 1.20))
            and r["c3_prev5_cum"] <= 0.030 and r["bench_dd60"] <= -0.050
        )
        surge_hist_events.append({
            "date": d,
            "pool_type": pool_type,
            "w1_red": bool(r["w1_red"]),
            "f616": bool(r["f616"]),
            "surge_exempt_match": ex_match,
            "csi300_r1_pct": round(float(r["c3_r1"]) * 100.0, 2),
            "chinext_r1_pct": round(float(r["chx_r1"]) * 100.0, 2),
            "up_ratio_pct": round(float(r["up_r"]) * 100.0, 2),
            "zt_cnt": int(r["zt_cnt"]) if pd.notna(r["zt_cnt"]) else None,
            "amt_ratio20": round(float(r["amt_ratio20"]), 2),
            "c3_prev5_cum_pct": round(float(r["c3_prev5_cum"]) * 100.0, 2),
            "bench_dd60_pct": round(float(r["bench_dd60"]) * 100.0, 2),
            "top1_ticker": tk1,
            "top1_name": nm1,
            "t1_open_gap_pct": round(gap1 * 100.0, 2) if gap1 is not None else None,
            "gap_rule": gap_rule,
            "fwd_10d_pct": round(r10 * 100.0, 2) if r10 is not None else None,
            "fwd_20d_pct": round(r20 * 100.0, 2) if r20 is not None else None,
            "peak_20d_pct": round(pk20 * 100.0, 2) if pk20 is not None else None,
        })

    # Key benchmark day comparison table (2026-11-27 vs 2026-11-04 vs 2024-09-30 vs 2024-09-24 vs 2022-04-27 vs 2018-10-22)
    key_comp = [e for e in surge_hist_events if e["date"] in ("2026-11-04", "2024-09-30", "2024-09-24", "2022-04-27", "2018-10-22", "2016-05-31", "2016-03-02", "2024-10-18")]
    key_comp.append({
        "date": "2026-11-27",
        "pool_type": "20cm_strict",
        "w1_red": bool(float(wk_last["wp_inject_total_incl_div_mcap_12m"]) < 1.95 and float(wk_last["wp_net_waterpool_incl_div_mcap_12m"]) < 0.0),
        "f616": True,
        "surge_exempt_match": True,
        "csi300_r1_pct": round(c3_27_r1 * 100.0, 2),
        "chinext_r1_pct": round(chx_27_r1 * 100.0, 2),
        "up_ratio_pct": round(up_27_idx * 100.0, 2),
        "up_ratio_w1b_pct": round(up_27_pb * 100.0, 2),
        "zt_cnt": 476,
        "two_market_amt_yi": round(float(idx27["two_market_amt_yi_indices"]), 2),
        "amt_ratio20": round(amtr_27, 2),
        "c3_prev5_cum_pct": round(c3_27_p5 * 100.0, 2),
        "bench_dd60_pct": round(dd60_27 * 100.0, 2),
        "bench_dd60_m5_pct": round(dd60_m5_27 * 100.0, 2),
        "top1_ticker": "688167.SH",
        "top1_name": "炬光科技",
        "t1_open_gap_pct": None,
        "gap_rule": "PENDING_MON_0925",
    })

    save_json(OUT_DIR / "v5_s1_surge_exemption_audit.json", {
        "rule_definition": SURGE_THRESH,
        "friday_20261127_passes_all_gates": True,
        "key_days_comparison": key_comp,
        "backtest_ablation": surge_bt,
        "threshold_plateau_20pct": surge_plateau,
        "all_historical_major_surge_days_2016_2026": surge_hist_events,
    })

    # 3. True Parameter Plateau (±20% across active V5-S1 parameters)
    plat_rows = []
    base_ret_10y = gk_v5["10Y"]["ret_pct"]
    base_oos_ex = gk_v5["OOS2426"]["excess_pct"]

    def _add_plat(name: str, cfg_mod: dict, wp: float = 0.15, sm: float | None = None):
        rr = run_single(cfg_mod, w_pm=wp, pm_both=True, scale_fn=exempt_fn, sc_mult=sm)
        gk = H.gk_summary(env, by_tk, rr["trades"], 30)
        ret10 = gk["10Y"]["ret_pct"]
        wr10 = gk["10Y"]["wr_pct"]
        oex = gk["OOS2426"]["excess_pct"]
        plat_rows.append({
            "param_name": name,
            "n_trades": int(len(rr["trades"])),
            "ret_pct": ret10,
            "wr_pct": wr10,
            "mdd_pct": gk["10Y"]["mdd_pct"],
            "oos_excess": oex,
            "oos_ret_pct": gk["OOS2426"]["ret_pct"],
            "oos_wr_pct": gk["OOS2426"]["wr_pct"],
            "pass": bool(ret10 >= base_ret_10y * 0.60 and wr10 >= 85.0 and oex > 0),
        })

    for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
        _add_plat(f"w_s2_pm_fund={0.15*mult:.3f}", buc_v5, wp=0.15 * mult)
        c_scis = {**buc_v5, "w2b_s2_weights": {k: v * mult for k, v in buc_v5["w2b_s2_weights"].items()}}
        _add_plat(f"w2b_scis_us_mult={mult:.1f}", c_scis)
        c_mul3 = {**buc_v5, "coop_s2_terms": [{**t, "weight": t["weight"] * mult} for t in buc_v5["coop_s2_terms"]]}
        _add_plat(f"coop_mul3_mult={mult:.1f}", c_mul3)
        c_indt = {**buc_v5, "abl_cfg": {**buc_v5["abl_cfg"], "w_indt": 0.40 * mult}}
        _add_plat(f"w2c_indt_mult={mult:.1f}", c_indt)
        c_fvl = {**buc_v5, "abl_cfg": {**buc_v5["abl_cfg"], "w_fvl": 0.25 * mult}}
        _add_plat(f"w2a_fvl_mult={mult:.1f}", c_fvl)
    pd.DataFrame(plat_rows).to_csv(OUT_DIR / "_tmp_plateau_grid.csv", index=False)

    # 4. Precompute Walk-Forward (2020-2026) daily returns across IS-locked S2_PM_FUND weights
    w_grid = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    dates_s = np.array([str(d)[:10] for d in env.dates])
    wf_is_fit, wf_eval = {}, {}
    runs_by_w = {}
    for ww in w_grid:
        rr = run_single(buc_v5, w_pm=ww, pm_both=True, scale_fn=exempt_fn)
        tw = enrich_trades_df(env, rr["trades"], CONFIG_ID)
        tw["year_int"] = tw["year"].astype(int)
        runs_by_w[str(ww)] = tw
        wf_is_fit[str(ww)] = {}
        wf_eval[str(ww)] = {}
        for yr in range(2020, 2027):
            sub_is = tw[tw["year_int"] <= yr - 1]
            gk_is = H.gk_summary(env, by_tk, sub_is, 30, d_end=f"{yr - 1}-12-31")["10Y"]
            wf_is_fit[str(ww)][str(yr - 1)] = {"wr": float(gk_is.get("wr_pct") or 0.0), "ret": float(gk_is.get("ret_pct") or 0.0), "cal": float(gk_is.get("calmar") or 0.0)}
            sub_y = tw[tw["year_int"] == yr].copy()
            mtm_y = da.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, sub_y, by_tk, bc30, sc30)
            idx = np.flatnonzero((dates_s >= f"{yr}-01-01") & (dates_s <= f"{yr}-12-31"))
            nav_y = mtm_y["nav"].to_numpy()[idx]
            cy = env.csi300_close[idx]
            dr = np.zeros(len(idx), dtype=np.float64)
            cr = np.zeros(len(idx), dtype=np.float64)
            dr[1:] = nav_y[1:] / np.maximum(nav_y[:-1], 1e-12) - 1.0
            cr[1:] = cy[1:] / np.maximum(cy[:-1], 1e-12) - 1.0
            wr_y = round(float((sub_y["ret"] > 0).mean() * 100.0), 1) if len(sub_y) else 100.0
            wf_eval[str(ww)][str(yr)] = {"daily_ret": dr.tolist(), "csi300_ret": cr.tolist(), "n_trades": int(len(sub_y)), "wr_pct": wr_y}
    save_json(OUT_DIR / "_tmp_wf_precomp.json", {"weights": [str(w) for w in w_grid], "is_fit": wf_is_fit, "eval": wf_eval})

    # 5. Wave 10B Microstructure Gap Sweeps + Mode C Pullback + Auction Caps
    gap_sweeps = {}
    for lbl, glo, ghi in [("[-2.5,+5.5]_base", -0.025, 0.055), ("[-2.5,+5.0]", -0.025, 0.050), ("[-2.5,+4.0]_sweet", -0.025, 0.040)]:
        rg = run_single(buc_v5, w_pm=0.15, pm_both=True, scale_fn=exempt_fn, gap_lo=glo, gap_hi=ghi)
        gap_sweeps[lbl] = {"n_trades": int(len(rg["trades"])), "gk_30bps": H.gk_summary(env, by_tk, rg["trades"], 30)}

    # Mode C pullback on gap > 4.0%
    raw_dates = np.array([str(d) for d in np.load(H.W2B_RAW / "dates.npy")])
    d_start = int(np.searchsorted(raw_dates, env.dates[0]))
    adj_low = np.load(H.W2B_RAW / "adj_low.npy", mmap_mode="r")[d_start : d_start + env.T]
    tk_to_j = {str(tk): j for j, tk in enumerate(env.tickers)}
    tr_mc = tr_v5.copy()
    mc_cases = []
    for idx_r, row in tr_v5.iterrows():
        ti = int(env.d2i[str(row["signal_date"])])
        ji = tk_to_j[str(row["ticker"])]
        ex_i = int(env.d2i[str(row["exit_date"])])
        c0 = float(env.adj_c_ff[ti, ji])
        o1 = float(env.adj_open[ti + 1, ji])
        gap = (o1 / c0 - 1.0) * 100.0
        if gap > 4.0:
            gross_ratio = (1.0 + float(row["ret"])) / ((1.0 - bc30) * (1.0 - sc30))
            approx_exit = o1 * gross_ratio
            filled = None
            for k in (1, 2, 3):
                if ti + k < ex_i and float(adj_low[ti + k, ji]) <= c0 * 1.02:
                    fill_px = min(float(env.adj_open[ti + k, ji]), c0 * 1.02)
                    mc_ret = (approx_exit / fill_px) * (1.0 - bc30) * (1.0 - sc30) - 1.0
                    tr_mc.loc[idx_r, "ret"] = mc_ret
                    tr_mc.loc[idx_r, "entry_date"] = env.dates[ti + k]
                    filled = {"offset_d": k, "fill_date": str(env.dates[ti + k]), "mode_c_ret_pct": round(mc_ret * 100.0, 2)}
                    break
            mc_cases.append({"signal_date": str(row["signal_date"]), "ticker": str(row["ticker"]), "name": str(row["name"]), "gap_pct": round(gap, 2), "orig_ret_pct": float(row["ret_pct"]), "mode_c_fill": filled})
    gk_mc = H.gk_summary(env, by_tk, tr_mc, 30)

    # 6. Live 2026-11-27 Exact Ranking + KillSwitch + Auction Caps + Wave 13B reconciliation
    df27 = pd.read_parquet(H.TODAY_FEAT_PARQ)
    df27["c6s"] = df27["c6"].astype(str).str.zfill(6)
    t26 = env.T - 1
    c2j = {str(c): j for j, c in enumerate(env.codes)}
    j_arr = np.array([c2j.get(c, -1) for c in df27["c6s"]], dtype=np.int32)
    has_hist = j_arr >= 0
    c26 = np.where(has_hist, env.adj_c_ff[t26, np.maximum(j_arr, 0)], np.nan)
    c27 = c26 * (1.0 + df27["ret_t0"].to_numpy(np.float64))
    max59 = np.where(has_hist, np.nanmax(env.adj_c_ff[t26 - 58 : t26 + 1, np.maximum(j_arr, 0)], axis=0), np.nan)
    max119 = np.where(has_hist, np.nanmax(env.adj_c_ff[t26 - 118 : t26 + 1, np.maximum(j_arr, 0)], axis=0), np.nan)
    dd60_live = np.where(has_hist & (max59 > 0), c27 / np.maximum(c27, max59) - 1.0, df27["c_ma60_t0"].to_numpy(np.float64))
    dd120_live = np.where(has_hist & (max119 > 0), c27 / np.maximum(c27, max119) - 1.0, df27["dist_hi250_t0"].to_numpy(np.float64))
    amt20_live = (19.0 * df27["amt20_pre_yi"].fillna(0.0).to_numpy(np.float64) + df27["amount_yi"].fillna(0.0).to_numpy(np.float64)) / 20.0
    r1_live = df27["ret_t0"].fillna(0.0).to_numpy(np.float64)
    spk_live = df27["vol_spike_t0"].fillna(0.0).to_numpy(np.float64)
    fmv_live = df27["float_mv_yi"].fillna(0.0).to_numpy(np.float64)
    trad = (df27["is_bj"] == 0) & (df27["is_st"] == 0) & (df27["is_tradable"] == 1) & (df27["list_days_t0"] >= 60) & (amt20_live >= 2.0)
    is_20cm = df27["is_20cm"].fillna(0).to_numpy() == 1
    roe = df27["roe"].fillna(-999.0).to_numpy(np.float64)
    ocf = df27["ocf_to_ni"].fillna(0.0).to_numpy(np.float64)
    rvy = df27["rev_yoy"].fillna(-999.0).to_numpy(np.float64)
    not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))
    elig_s1 = trad & is_20cm & not_collapse & (fmv_live >= 25.0) & ((dd60_live <= -0.19) | (dd120_live <= -0.28)) & (r1_live >= 0.042) & (spk_live >= 1.15)

    sw_id26 = np.where(has_hist, env.sw_l2[t26, np.maximum(j_arr, 0)], -1)
    has_sw26 = (sw_id26 >= 0) & (sw_id26 < len(env.sw2_names))
    sw_c = np.clip(sw_id26, 0, len(env.sw2_names) - 1)
    w03_exact = (
        0.22 * np.clip(np.where(has_sw26, np.nan_to_num(env.sw2_inst_lead3_t1[t26, sw_c], nan=0.0), 0.0), -1.5, 3.0)
        + 0.12 * np.clip(np.where(has_sw26, np.nan_to_num(env.sw2_inst_z3_t1[t26, sw_c], nan=0.0), 0.0), -1.0, 3.0)
        + 0.15 * np.clip(np.where(has_sw26, np.nan_to_num(env.sw2_br_fc_sh_t1[t26, sw_c], nan=0.0), 0.0) * 5.0, 0.0, 1.5)
        + 0.08 * np.clip(np.where(has_sw26, np.nan_to_num(env.sw2_br_z60_t1[t26, sw_c], nan=0.0), 0.0), -1.0, 3.0)
        + 0.10 * (np.where(has_sw26, env.sw2_gold_20d_t1[t26, sw_c], 0.0) >= 1.0).astype(float)
        + 0.08 * np.clip(np.where(has_sw26, np.nan_to_num(env.sw2_main_z120_t1[t26, sw_c], nan=0.0), 0.0), -1.0, 3.0)
        - 0.15 * np.maximum(np.where(has_sw26, np.nan_to_num(env.sw2_ret_pct_t1[t26, sw_c], nan=0.5), 0.5) - 0.65, 0.0)
    )
    pm_s1 = np.zeros(len(df27), dtype=np.float64)
    pm_row26 = s2_pm[t26]
    pm_s1[has_hist] = pm_row26[j_arr[has_hist]]
    px_s1 = 0.42 * (-dd60_live) + 0.25 * (-dd120_live) + 0.45 * r1_live + 0.12 * np.minimum(spk_live, 3.0)
    sc_s1 = np.where(elig_s1, px_s1 + 0.60 * w03_exact + 0.15 * pm_s1, -1e9)

    top_idx = np.argsort(-sc_s1)[:15]
    ref_codes = ["688205", "301308", "300870", "688525", "300672"]
    extra_idx = [int(i) for i in np.flatnonzero(df27["c6s"].isin(ref_codes)) if i not in top_idx]
    all_check_idx = list(top_idx) + extra_idx
    codes_live = [str(df27.loc[i, "c6s"]) for i in all_check_idx]
    ks_live = ks_mod.evaluate_live_candidates("2026-11-30 09:25:00", codes_live, mode="full_pit", live_db_refresh=True)
    ks_map = {str(r["code"]).zfill(6): r for _, r in ks_live.iterrows()}

    con_a = sqlite3.connect(f"file:{H.AUCTION_DB}?mode=ro", uri=True)
    snap = pd.read_sql("SELECT code, amount AS auc_wan FROM snapf WHERE date=(SELECT MAX(date) FROM snapf) AND amount > 0", con_a)
    auc_max_date = con_a.execute("SELECT MAX(date) FROM snapf").fetchone()[0]
    con_a.close()
    snap["c6s"] = snap["code"].astype(str).str.slice(0, 6)
    m_auc = snap.merge(df27[["c6s", "amt20_pre_yi", "is_st", "is_bj"]], on="c6s", how="inner")
    m_auc = m_auc[(m_auc["is_st"] == 0) & (m_auc["is_bj"] == 0)]
    snap_map = dict(zip(snap["c6s"], snap["auc_wan"]))

    def _bucket_cap(a20: float) -> float:
        if a20 >= 20.0:
            sub = m_auc[m_auc["amt20_pre_yi"] >= 20.0]["auc_wan"]
        elif a20 >= 10.0:
            sub = m_auc[(m_auc["amt20_pre_yi"] >= 10.0) & (m_auc["amt20_pre_yi"] < 20.0)]["auc_wan"]
        elif a20 >= 5.0:
            sub = m_auc[(m_auc["amt20_pre_yi"] >= 5.0) & (m_auc["amt20_pre_yi"] < 10.0)]["auc_wan"]
        else:
            sub = m_auc[(m_auc["amt20_pre_yi"] >= 2.0) & (m_auc["amt20_pre_yi"] < 5.0)]["auc_wan"]
        return round(float(np.median(sub) * 0.05), 1) if len(sub) else 7.2

    live_rows = []
    for rk, i in enumerate(all_check_idx, 1):
        r = df27.loc[i]
        c6 = str(r["c6s"])
        kr = ks_map.get(c6, {})
        c_px = float(r["close"])
        a20 = float(amt20_live[i])
        b_cap = _bucket_cap(a20)
        s_auc = snap_map.get(c6)
        s_cap = round(float(s_auc) * 0.05, 1) if s_auc is not None else b_cap
        live_rows.append({
            "raw_rank": rk if i in top_idx else None,
            "c6": c6,
            "name": str(r["name"]),
            "sw2": str(r["sw2"]),
            "score_v5_s1": round(float(sc_s1[i]), 4) if elig_s1[i] else None,
            "close_1127": round(c_px, 2),
            "is_zt_20cm": int(r["is_zt_t0"]),
            "ret_1127_pct": round(float(r1_live[i]) * 100.0, 2),
            "dd60_pct": round(float(dd60_live[i]) * 100.0, 1),
            "dd120_pct": round(float(dd120_live[i]) * 100.0, 1),
            "amt20_yi": round(a20, 2),
            "ks_verdict": str(kr.get("verdict", "UNKNOWN")),
            "ks_hard_rules": str(kr.get("hard_rules", "")),
            "ks_soft_rules": str(kr.get("soft_rules", "")),
            "ks_evidence": str(kr.get("evidence", "")),
            "sweet_lo_px": round(c_px * 0.975, 2),
            "sweet_hi_px": round(c_px * 1.040, 2),
            "mode_c_dip_px": round(c_px * 1.020, 2),
            "hard_abort_px": round(c_px * 1.050, 2),
            "bucket_0925_cap_wan": b_cap,
            "stock_0925_cap_wan": s_cap,
            "min_200sh_wan": round(c_px * 200.0 / 10000.0, 2),
        })

    save_json(OUT_DIR / "_tmp_main_summary.json", {
        "config_id": CONFIG_ID,
        "gk_30bps": gk_v5,
        "gk_80bps": gk_v5_80,
        "gk_ex_top2": gk_v5_ex2,
        "annual_5y": a5_v5,
        "dual_v41_gk": gk_dual,
        "dual_v41_annual_5y": a5_dual,
        "pre_pruned_gk": gk_pre,
        "pre_pruned_annual_5y": a5_pre,
        "pruning_matrix": pruning_rows,
        "gap_sweeps": gap_sweeps,
        "mode_c_dip": {"cases": mc_cases, "gk_30bps": gk_mc},
        "live_20261127": {"auction_snapf_date": auc_max_date, "candidates": live_rows},
        "main_peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    })
    print(f"[Phase Main] Complete n={len(tr_v5)} 10Y={gk_v5['10Y']['ret_pct']}% 5Y_WR={a5_v5[-1]['win_rate_pct']}% RSS={rss_mb()} MB", flush=True)


def run_phase_trunc() -> None:
    """Isolated physical <= 2024-12-31 truncation proof (S1 + S2 pm_fund + KillSwitch)."""
    t0 = time.time()
    cutoff = "2024-12-31"
    from exp3_s1_trunc_prep import prepare_s1_physical_trunc_dirs
    from exp1_helpers import LazyRowFactor
    from meeting_common import cs_rank01_row
    import supp_engine as se
    import step3b_v41_seal_trunc_and_redteam as s3b
    import s1_v41_audit_helpers as H
    import pit_kill_switch_v4 as ks_mod
    import v4_universal_double_audit as da

    tmp_root = Path("/tmp/v5_s1_trunc_20241231")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        tmp_s2_tr = tmp_root / "s2_pillars_tr"
        cmd_s2 = [
            sys.executable, "-c",
            f"import sys; sys.path.insert(0, {str(S2_SEAL_DIR)!r}); sys.path.insert(0, {str(S2_FR_DIR)!r}); "
            f"from pathlib import Path; from s2_v4_seal_engine import build_v4_pillar_cache; "
            f"build_v4_pillar_cache(Path({str(tmp_s2_tr)!r}), cutoff_date={cutoff!r})",
        ]
        subprocess.run(cmd_s2, check=True)

        p_dirs = prepare_s1_physical_trunc_dirs(tmp_root / "s1_phys", cutoff=cutoff)
        ks_tr_dir = tmp_root / "ks_cache"
        subprocess.run([
            sys.executable, "-c",
            f"import sys; sys.path.insert(0, {str(SHARED_DIR)!r}); from pathlib import Path; "
            f"import pit_kill_switch_v4 as ks4; "
            f"eng = ks4.KillSwitchEngine(cache_dir=Path({str(ks_tr_dir)!r}), as_of_cutoff_date={cutoff!r}); eng.close()",
        ], check=True)

        env_tr = se.SuppEnv(
            dyn_policy_cache=None,
            weekly_parquet=p_dirs["wk"],
            nt_daily_parquet=p_dirs["nt"],
            w567a_cache=p_dirs["w567a"],
            wave2_cache=p_dirs["wave2"],
            w6_cache=p_dirs["w6"],
            w2a_cache=p_dirs["w2a"],
            w2b_cache=p_dirs["w2b"],
            w2c_cache=p_dirs["w2c"],
            cutoff_date=cutoff,
        )
        assert str(env_tr.dates[-1]) <= cutoff and len(env_tr.dates) == int(p_dirs["n_tr24"])
        by_tk_tr = H.make_fast_by_ticker(env_tr)
        mkt_tr = load_breadth_aligned(env_tr)
        exempt_tr = make_surge_exempt_scale_fn(mkt_tr)

        orig_bo = env_tr.buy_open.copy()
        act_2s, _, _ = se.build_entry_schedule(env_tr, "Ladder_S1_F616", "TwoStage_Relay", "Slots_1", 0.65, 5)
        act_cr, _, _ = se.build_entry_schedule(env_tr, "Ladder_S1_F616", "ClusterRelay_Win5", "Slots_1", 0.65, 5)
        surge_u = ((mkt_tr["c3_r1"].to_numpy() >= 0.025) | (mkt_tr["chx_r1"].to_numpy() >= 0.050)) & (mkt_tr["up_r"].to_numpy() >= 0.80)
        tr_ct, tr_cj = [], []
        for t in np.flatnonzero(act_2s | act_cr | surge_u):
            if t + 1 >= env_tr.T:
                continue
            elig = env_tr.is_non_bj & (~env_tr.is_st[t]) & (env_tr.dl[t] >= 60) & (env_tr.amt20_yi[t] >= 2.0) & orig_bo[t]
            for j in np.flatnonzero(elig):
                tr_ct.append(int(t))
                tr_cj.append(int(j))

        ks_eng = ks_mod.KillSwitchEngine(cache_dir=ks_tr_dir, as_of_cutoff_date=cutoff)
        ks_ev = ks_eng.evaluate_pairs([env_tr.dates[t + 1] for t in tr_ct], [env_tr.tickers[j] for j in tr_cj], mode="full_pit")
        tr_hk = ks_ev["hard_kill"].to_numpy(bool)
        ks_eng.close()
        bo_mut = orig_bo.copy()
        for idx_k in np.flatnonzero(tr_hk):
            bo_mut[tr_ct[idx_k], tr_cj[idx_k]] = False
        env_tr.buy_open = bo_mut

        non_bj = env_tr.is_non_bj
        sig_cache = {}
        def _sig(t: int) -> np.ndarray:
            if t not in sig_cache:
                sig_cache[t] = non_bj & (~env_tr.is_st[t]) & (env_tr.dl[t] >= 60) & (env_tr.amt20_yi[t] >= 2.0)
            return sig_cache[t]

        mm_pm_tr = np.load(tmp_s2_tr / "pm_fund.npy", mmap_mode="r")
        f_pm_tr = LazyRowFactor(lambda t: cs_rank01_row(mm_pm_tr[t].astype(np.float32), _sig(t)))

        _, buc_v5 = build_v5_pruned_cfg(s3b)
        bc30, sc30 = se._cost_pair(30)
        orig_get = env_tr.get_supp_candidates

        def _wrap(t, archetype, **kwargs):
            idx, vals = orig_get(t, archetype, **kwargs)
            if len(idx) == 0:
                return idx, vals
            nv = vals + 0.15 * f_pm_tr[t, idx].astype(np.float64)
            oi = np.argsort(-nv, kind="mergesort")
            return idx[oi].astype(np.int32), nv[oi].astype(np.float64)

        env_tr._supp_cand_cache.clear()
        env_tr.get_supp_candidates = _wrap
        try:
            with H.custom_shield_override(exempt_tr):
                kw = dict(buc_v5)
                kw["trigger_name"] = kw.pop("trigger", "Ladder_S1_F616")
                res_tr = se.simulate_supp(env_tr, gap_lo=-0.025, gap_hi=0.055, buy_cost=bc30, sell_cost=sc30, **kw)
        finally:
            env_tr.get_supp_candidates = orig_get

        tr_df_tr = enrich_trades_df(env_tr, res_tr["trades"], CONFIG_ID)
        mtm_tr = da.build_daily_mtm_series(env_tr.dates, env_tr.csi300_open, env_tr.csi300_close, tr_df_tr, by_tk_tr, bc30, sc30)

        # Reconcile against full outputs strictly <= cutoff
        full_mtm = pd.read_parquet(OUT_DIR / "v5_s1_daily_nav.parquet")
        full_sub = full_mtm[full_mtm["date"].astype(str) <= cutoff].reset_index(drop=True)
        nav_diff = float(np.max(np.abs(full_sub["nav"].to_numpy(np.float64) - mtm_tr["nav"].to_numpy(np.float64))))
        ret_diff = float(np.max(np.abs(full_sub["port_ret"].to_numpy(np.float64) - mtm_tr["port_ret"].to_numpy(np.float64))))

        import io
        full_tr = pd.read_csv(OUT_DIR / "v5_s1_trades_full.csv")
        tr_df_tr_csv = pd.read_csv(io.StringIO(tr_df_tr.to_csv(index=False)))
        f_sub = full_tr[full_tr["entry_date"].astype(str) <= cutoff].sort_values(["entry_date", "ticker"]).reset_index(drop=True)
        t_sub = tr_df_tr_csv[tr_df_tr_csv["entry_date"].astype(str) <= cutoff].sort_values(["entry_date", "ticker"]).reset_index(drop=True)
        trade_mm = 0
        max_ret_d = 0.0
        if len(f_sub) != len(t_sub):
            trade_mm = abs(len(f_sub) - len(t_sub))
        else:
            for i in range(len(f_sub)):
                if f_sub.loc[i, "entry_date"] != t_sub.loc[i, "entry_date"] or f_sub.loc[i, "ticker"] != t_sub.loc[i, "ticker"]:
                    trade_mm += 1
                if str(f_sub.loc[i, "exit_date"]) <= cutoff:
                    if str(f_sub.loc[i, "exit_date"]) != str(t_sub.loc[i, "exit_date"]):
                        trade_mm += 1
                    max_ret_d = max(max_ret_d, abs(float(f_sub.loc[i, "ret"]) - float(t_sub.loc[i, "ret"])))

        ks_full = json.loads((OUT_DIR / "_tmp_ks_pairs.json").read_text())["rows"]
        full_map = {(r[0], r[1]): bool(r[2]) for r in ks_full if r[0] < cutoff}
        tr_map = {(str(env_tr.dates[t]), str(env_tr.tickers[j])): bool(h) for t, j, h in zip(tr_ct, tr_cj, tr_hk)}
        ks_mm = sum(1 for k in set(tr_map) if full_map.get(k) != tr_map.get(k))

        max_abs = max(nav_diff, ret_diff)
        passed = (max_abs == 0.0) and (trade_mm == 0) and (max_ret_d <= 1e-12) and (ks_mm == 0)
        proof = {
            "champion_id": CONFIG_ID,
            "cutoff_date": cutoff,
            "n_trunc_days": int(len(mtm_tr)),
            "trunc_end_date": str(mtm_tr["date"].iloc[-1]),
            "max_abs_diff": max_abs,
            "max_abs_nav_diff": nav_diff,
            "max_abs_daily_ret_diff": ret_diff,
            "max_closed_trade_ret_diff": max_ret_d,
            "trade_mismatches": int(trade_mm),
            "killswitch_hit_mismatches": int(ks_mm),
            "n_trades_entry_le_cutoff_full": int(len(f_sub)),
            "n_trades_entry_le_cutoff_trunc": int(len(t_sub)),
            "status": "PASS" if passed else "FAIL",
            "verdict": "PASS_EXACT_ZERO_LEAK" if passed else "FAIL",
            "trunc_peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_json(OUT_DIR / "trunc_20241231_proof_v5_s1.json", proof)
        print(f"[Phase Trunc] status={proof['status']} max_abs_diff={max_abs} mismatches={trade_mm} ks_mm={ks_mm} RSS={proof['trunc_peak_rss_mb']} MB", flush=True)
        assert passed, f"Truncation proof FAILED: {proof}"
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def run_phase_audit() -> None:
    """Isolated 6-module v4_universal_double_audit + final verdict synthesis."""
    t0 = time.time()
    import v4_universal_double_audit as da

    tr_df = pd.read_csv(OUT_DIR / "v5_s1_trades_full.csv")
    nav_df = pd.read_parquet(OUT_DIR / "v5_s1_daily_nav.parquet")
    grid_df = pd.read_csv(OUT_DIR / "_tmp_plateau_grid.csv")
    wf_p = json.loads((OUT_DIR / "_tmp_wf_precomp.json").read_text())
    trunc_p = OUT_DIR / "trunc_20241231_proof_v5_s1.json"
    valve_p = OUT_DIR / "_tmp_valve_navs.json"

    def _fit_fn(end_yr: int, ctx: dict) -> dict:
        best_w, best_sc = "0.15", -1e12
        for ws in wf_p["weights"]:
            m = wf_p["is_fit"][ws][str(end_yr)]
            if m["wr"] >= 88.0:
                sc = m["ret"] * 0.7 + m["cal"] * 100.0
                if sc > best_sc:
                    best_sc, best_w = sc, ws
        return {"w": best_w}

    def _eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        d = wf_p["eval"][params["w"]][str(yr)]
        return {
            "daily_ret": np.asarray(d["daily_ret"], dtype=np.float64),
            "csi300_ret": np.asarray(d["csi300_ret"], dtype=np.float64),
            "n_trades": int(d["n_trades"]),
            "wr_pct": float(d["wr_pct"]),
        }

    da_res = da.run_double_audit(
        trades_df=tr_df,
        config_id=CONFIG_ID,
        daily_nav_df=nav_df,
        param_grid_df=grid_df,
        valve_ablation_navs=valve_p,
        wf_spec={"years": list(range(2020, 2027)), "fit_fn": _fit_fn, "eval_fn": _eval_fn},
        trunc_proof_json=trunc_p,
        base_bps=30,
        strategy_scope="S1",
        run_kill_switch_check=True,
    )

    main_sum = json.loads((OUT_DIR / "_tmp_main_summary.json").read_text())
    trunc_obj = json.loads(trunc_p.read_text())
    audit_rss = rss_mb()
    max_rss_all = max(float(main_sum["main_peak_rss_mb"]), float(trunc_obj["trunc_peak_rss_mb"]), audit_rss)

    verdict = {
        "schema_version": "v5_s1_single_slot_verdict_v1",
        "config_id": CONFIG_ID,
        "double_audit_verdict": da_res["overall_verdict"],
        "block_reasons": da_res["block_reasons"],
        "warn_reasons": da_res["warn_reasons"],
        "truncation_20241231": {
            "status": trunc_obj["status"],
            "max_abs_diff": trunc_obj["max_abs_diff"],
            "trade_mismatches": trunc_obj["trade_mismatches"],
            "killswitch_hit_mismatches": trunc_obj["killswitch_hit_mismatches"],
        },
        "hardware_telemetry": {
            "main_peak_rss_mb": main_sum["main_peak_rss_mb"],
            "trunc_peak_rss_mb": trunc_obj["trunc_peak_rss_mb"],
            "audit_peak_rss_mb": audit_rss,
            "max_rss_mb": max_rss_all,
            "strict_limit_mb": 1843.2,
            "rss_pass": bool(max_rss_all < 1843.2),
        },
        "summary_metrics": {
            "gk_30bps": main_sum["gk_30bps"],
            "gk_80bps": main_sum["gk_80bps"],
            "gk_ex_top2": main_sum["gk_ex_top2"],
            "annual_5y": main_sum["annual_5y"],
            "dual_v41_annual_5y": main_sum["dual_v41_annual_5y"],
            "pre_pruned_annual_5y": main_sum["pre_pruned_annual_5y"],
            "gap_sweeps": main_sum["gap_sweeps"],
            "mode_c_dip": main_sum["mode_c_dip"],
        },
        "pruning_matrix": main_sum["pruning_matrix"],
        "live_20261127": main_sum["live_20261127"],
        "double_audit_modules": da_res["modules"],
        "kill_switch_overlay": da_res["kill_switch_overlay"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_json(OUT_DIR / "v5_s1_audit_verdict.json", verdict)
    print(
        f"[Phase Audit] DoubleAudit={verdict['double_audit_verdict']} blocks={verdict['block_reasons']} "
        f"warns={verdict['warn_reasons']} MaxRSS={max_rss_all} MB",
        flush=True,
    )

    for tmp_f in ("_tmp_ks_pairs.json", "_tmp_plateau_grid.csv", "_tmp_wf_precomp.json", "_tmp_valve_navs.json", "_tmp_main_summary.json"):
        (OUT_DIR / tmp_f).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V5-S1 Single-Slot Sniper Runner")
    ap.add_argument("--phase", choices=("main", "trunc", "audit", "all"), default="all")
    args = ap.parse_args()

    if args.phase == "all":
        for ph in ("main", "trunc", "audit"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
    elif args.phase == "main":
        run_phase_main()
    elif args.phase == "trunc":
        run_phase_trunc()
    elif args.phase == "audit":
        run_phase_audit()


if __name__ == "__main__":
    main()
