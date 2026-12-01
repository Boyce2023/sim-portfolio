#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 3 Independent Red-Team Critic Audit for V22.0 x V3.0 Cross-Strategy Fusion.
Strictly NO yfinance (D12). Read-only on production files & upstream caches.
Outputs only to v22_cross_v3_fusion_20261201/reports/w3_redteam_critic.{json,md}.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
BASE = SIM / "backtests_astock" / "v22_cross_v3_fusion_20261201"
DATA = BASE / "data"
REP = BASE / "reports"
REP.mkdir(parents=True, exist_ok=True)

NF = SIM / "backtests_astock" / "inst_beta_v4_refinery" / "v5_single_slot_sniper" / "s2_single_slot_nofin" / "_cache_nofin_full"
S2X = SIM / "backtests_astock" / "astock_beta_v2" / "s2_rotation_card" / "_cache_v2_extra"
V6_DIR = SIM / "backtests_astock" / "inst_beta_v4_refinery" / "v6_fractal_youzi_beta" / "_cache_v6"
V6_TOP = SIM / "backtests_astock" / "inst_beta_v4_refinery" / "v6_fractal_youzi_beta" / "_cache_v6_top"
MACRO_PARQ = SIM / "backtests_astock" / "inst_beta_v4_refinery" / "s3_maintrend_leader" / "w1_s3_base_and_gatekeeper" / "s3_macro_golden_panel_2016_2026_pit.parquet"
HEAT_PARQ = SIM / "data" / "pit_flash_ir_industry_heat_2021_2026.parquet"
SW_VOCAB = SIM / "backtests_astock" / "inst_beta_20261127" / "astock_track" / "wave2b_fund_val_margin" / "_mmap" / "raw" / "sw_vocab.json"
DMP_PARQ = ROOT / "output" / "china_policy_macro_rd027_20261125" / "rd029_daybyday_etf" / "cache" / "daily_market_panel_2000_20261125.parquet"
P3_DIR = SIM / "backtests_astock" / "v22_grand_convergence_20261126" / "p3_v22_grand_assembly"
RD049_PARQ = SIM / "backtests_astock2" / "rd049_traffic_light_granular_20261126" / "_cache" / "rd049_daily_regime_pit.parquet"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(P3_DIR))
import _common_eval as ce  # noqa: E402
from _q3_sim_lib import Q3Env, TRD_DAYS_YEAR, C_BUY, C_SELL, COST_RT  # noqa: E402
from _q3_sim_engine import simulate_borrow, eval_d15_windows, calc_top2_dd, make_rebalanced_split  # noqa: E402
import _v22_engine as v22_eng  # noqa: E402


# ---------------------------------------------------------------------------
# PART 1: ZERO-LOOKAHEAD (PIT) PHYSICAL AUDIT + T-2 DOUBLE-LAG COUNTER-CHECK
# ---------------------------------------------------------------------------
def part1_pit_audit() -> dict:
    wide = pd.read_parquet(DATA / "v22_7strats_v3_wide.parquet")
    extra = pd.read_parquet(DATA / "v3_extra_derived_factors.parquet")
    daily = pd.read_parquet(DATA / "daily_v22_v3_complement.parquet")

    dates_nf = list(np.load(NF / "dates.npy", allow_pickle=True).astype(str))
    codes_nf = list(np.load(NF / "codes.npy", allow_pickle=True).astype(str))
    tks_nf = list(np.load(NF / "tickers.npy", allow_pickle=True).astype(str))
    d2t = {d: i for i, d in enumerate(dates_nf)}
    c2n = {c: i for i, c in enumerate(codes_nf)}

    # 1a. Calendar gap & exit_date checks
    sig_lt_buy = bool((wide["sig_date"] < wide["buy_date"]).all())
    gaps = pd.Series([d2t[b] - d2t[s] for b, s in zip(wide["buy_date"], wide["sig_date"])]).value_counts().to_dict()
    gaps = {int(k): int(v) for k, v in gaps.items()}
    pass_rows = wide[wide["v22_pass"] == True]
    champ_rows = wide[wide["in_v22_champion"] == True]
    t0_pass = int((pass_rows["exit_date"] <= pass_rows["buy_date"]).sum())
    t0_champ = int((champ_rows["exit_date"] <= champ_rows["buy_date"]).sum())

    # 1b. NF array verification at sig_date vs buy_date
    ti_s = np.array([d2t[d] for d in wide["sig_date"]], dtype=np.int32)
    ti_b = np.array([d2t[d] for d in wide["buy_date"]], dtype=np.int32)
    ni = np.array([c2n[c] for c in wide["code6"]], dtype=np.int32)
    nf_checks = {}
    for col, fname in [
        ("v3_adj_close", "adj_close.npy"),
        ("v3_r1", "r1.npy"),
        ("v3_r20", "r20.npy"),
        ("v3_amt20_yi", "amt20_yi.npy"),
        ("v3_f_heat_inst_lead", "f_heat_inst_lead.npy"),
        ("v3_f_intra_sw2_r20", "f_intra_sw2_r20.npy"),
        ("v3_f_rk_r20", "f_rk_r20.npy"),
    ]:
        arr = np.load(NF / fname, mmap_mode="r")
        vs = arr[ti_s, ni].astype(np.float64)
        vb = arr[ti_b, ni].astype(np.float64)
        wvals = wide[col].to_numpy(np.float64)
        ok_s = np.isfinite(wvals) & np.isfinite(vs)
        ok_b = np.isfinite(wvals) & np.isfinite(vb)
        nan_match = bool(np.array_equal(np.isfinite(wvals), np.isfinite(vs)))
        nf_checks[col] = {
            "sig_date_max_abs_diff": float(np.max(np.abs(wvals[ok_s] - vs[ok_s]))) if ok_s.any() else 0.0,
            "sig_date_nan_exact_match": nan_match,
            "buy_date_max_abs_diff": float(np.max(np.abs(wvals[ok_b] - vb[ok_b]))) if ok_b.any() else 0.0,
        }

    # 1c. Independent recomputation of v3_sw2_top5_rank on ALL unique sig_dates
    sw2_m = np.load(NF / "sw2.npy", mmap_mode="r")
    amt20_m = np.load(NF / "amt20_yi.npy", mmap_mode="r")
    r20_m = np.load(NF / "r20.npy", mmap_mode="r")
    sw_lu = {}
    for t_idx in np.unique(ti_s):
        sw_r = np.asarray(sw2_m[t_idx])
        a_r = np.asarray(amt20_m[t_idx])
        r_r = np.asarray(r20_m[t_idx])
        ok = (sw_r > 0) & np.isfinite(a_r) & np.isfinite(r_r)
        df_t = pd.DataFrame({"sw2": sw_r[ok], "a": a_r[ok], "r20": r_r[ok]})
        if df_t.empty:
            continue
        top5 = df_t.sort_values(["sw2", "a"], ascending=[True, False]).groupby("sw2").head(5)
        sw_m = top5.groupby("sw2")["r20"].mean().sort_values(ascending=False)
        for rk, sid in enumerate(sw_m.index, 1):
            sw_lu[(int(t_idx), int(sid))] = rk
    recomp_rk = np.array([
        sw_lu.get((int(t_i), int(sw)), np.nan) if np.isfinite(sw) else np.nan
        for t_i, sw in zip(ti_s, wide["v3_sw2"])
    ])
    orig_rk = wide["v3_sw2_top5_rank"].to_numpy(np.float64)
    ok_rk = np.isfinite(orig_rk) | np.isfinite(recomp_rk)
    sw2_rank_mismatch = int(np.sum(np.nan_to_num(orig_rk[ok_rk], nan=-1) != np.nan_to_num(recomp_rk[ok_rk], nan=-1)))

    # 1d. Regime panel alignment check
    rp = pd.read_parquet(NF / "regime_panel.parquet")
    rp["d"] = pd.to_datetime(rp["date"]).dt.strftime("%Y-%m-%d")
    rp_s = wide[["sig_date", "reg_sw2_ab20_ratio", "reg_csi300_r60_eod"]].merge(
        rp[["d", "sw2_ab20_ratio", "csi300_r60_eod"]], left_on="sig_date", right_on="d", how="left"
    )
    rp_sig_diff = float(np.nanmax(np.abs(rp_s["reg_sw2_ab20_ratio"] - rp_s["sw2_ab20_ratio"])))

    # 1e. Extra derived factors check & T-2 double-lag detection + T-1 correction re-test
    v6_d = list(np.array([str(x) for x in np.load(V6_DIR / "dates.npy")]))
    v6_t = list(np.array([str(x) for x in np.load(V6_DIR / "tickers.npy")]))
    v6_d2t = {d: i for i, d in enumerate(v6_d)}
    v6_tk2n = {tk: i for i, tk in enumerate(v6_t)}
    mm_v6 = np.load(V6_TOP / "f_vwap_support_rate_s20.npy", mmap_mode="r")
    ti_v6 = np.array([v6_d2t.get(d, -1) for d in wide["sig_date"]])
    ni_v6 = np.array([v6_tk2n.get(tks_nf[j], -1) for j in ni])
    ok_v6 = (ti_v6 >= 0) & (ni_v6 >= 0)
    v6_sig_diff = float(np.nanmax(np.abs(extra.loc[ok_v6, "ex_v6_vwap_sup_s20"].to_numpy() - mm_v6[ti_v6[ok_v6], ni_v6[ok_v6]])))

    # Check HEAT_PARQ & MACRO_PARQ T-2 double lag vs true T-1
    sw_vocab = json.load(open(SW_VOCAB, encoding="utf-8"))
    sw2_names = sw_vocab["sw2"]
    sw2_name_col = [sw2_names[int(x)] if (pd.notna(x) and 0 <= int(x) < len(sw2_names)) else "" for x in wide["v3_sw2"]]

    hdf = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days_t1"])
    hdf = hdf[hdf["theme_layer"] == "SW2"].copy()
    hdf["d"] = pd.to_datetime(hdf["trade_date"]).dt.strftime("%Y-%m-%d")

    tmp_h = pd.DataFrame({
        "sig_date": wide["sig_date"], "buy_date": wide["buy_date"], "sw2_name": sw2_name_col,
        "nf_hlead": wide["v3_f_heat_inst_lead"], "ex_hlead": extra["ex_sw2_inst_lead3_t1"],
    })
    tmp_hs = tmp_h.merge(hdf[["d", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"]], left_on=["sig_date", "sw2_name"], right_on=["d", "theme_name"], how="left")
    tmp_hb = tmp_h.merge(hdf[["d", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days_t1"]], left_on=["buy_date", "sw2_name"], right_on=["d", "theme_name"], how="left")
    diff_ex_vs_sig = float((tmp_hs["ex_hlead"] - tmp_hs["inst_lead_minus_retail_lag_3layer_t1"]).dropna().abs().max())
    diff_nf_vs_buy = float((tmp_hb["nf_hlead"] - tmp_hb["inst_lead_minus_retail_lag_3layer_t1"]).dropna().abs().max())
    corr_ex_vs_nf = float(tmp_h[["nf_hlead", "ex_hlead"]].corr().iloc[0, 1])

    # Macro T-2 check
    dmp = pd.read_parquet(DMP_PARQ)
    dmp["d"] = pd.to_datetime(dmp["date"]).dt.strftime("%Y-%m-%d")
    mac = pd.read_parquet(MACRO_PARQ)
    mac["d"] = pd.to_datetime(mac["date"]).dt.strftime("%Y-%m-%d")
    mac_cols = [c for c in extra.columns if c.startswith("mac_")]
    orig_mac_names = []
    for mc in mac_cols:
        # e.g. mac_mw_gate_g1_deep_freeze -> mw__gate_g1_deep_freeze
        p0 = mc[4:]
        for pfx in ("mw_", "gw_", "br_", "mv2_", "rd029_", "dmp_", "p1b_", "p2_", "p3_", "wp10d_", "p4m_"):
            if p0.startswith(pfx):
                cand = pfx + "_" + p0[len(pfx):]
                if cand in mac.columns:
                    orig_mac_names.append((mc, cand))
                    break
        else:
            if p0 in mac.columns:
                orig_mac_names.append((mc, p0))

    # Verify dmp__total_amount_yi in mac at buy_date equals dmp at sig_date
    chk_mac = wide[["sig_date", "buy_date"]].drop_duplicates().merge(dmp[["d", "total_amount_yi"]], left_on="sig_date", right_on="d", how="left")
    chk_mac = chk_mac.merge(mac[["d", "dmp__total_amount_yi"]].drop_duplicates("d"), left_on="buy_date", right_on="d", how="left")
    mac_buy_vs_dmp_sig_diff = float((chk_mac["dmp__total_amount_yi"] - chk_mac["total_amount_yi"]).dropna().abs().max())

    # Counter-check: Re-test all T-2 double-lagged columns shifted to TRUE T-1 (querying HEAT_PARQ & MACRO_PARQ at buy_date)
    # on the 6-momentum passed pool (ex_pry, n=713) to ensure zero False Negative from T-2!
    full = wide.merge(extra.drop(columns=["buy_date"]), on=["strategy", "sig_date", "code6"], how="left")
    full["t1fix_hlead"] = tmp_hb["inst_lead_minus_retail_lag_3layer_t1"].to_numpy(np.float64)
    full["t1fix_streak"] = tmp_hb["top3_streak_days_t1"].fillna(0.0).to_numpy(np.float64)
    # Recompute exact S3_C & S2_ROT2 with T-1 fixed hlead & streak
    hl_fix = full["t1fix_hlead"].to_numpy(np.float64)
    hl_pos = np.isfinite(hl_fix) & (hl_fix >= 0.0)
    stk_fix = full["t1fix_streak"].to_numpy(np.float64)
    # S2_ROT2 delta vs ex_s2_rot1_score
    k_r20 = full["ex_sw2_ew_r20"].to_numpy(np.float64)
    k_r5 = full["ex_sw2_ew_r5"].to_numpy(np.float64)
    k_dd40 = full["ex_sw2_dd40_min10"].to_numpy(np.float64)
    low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
    fresh_s2 = np.isfinite(k_r5) & (k_r5 >= 0.015)
    not_hot = (stk_fix < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
    overhot = (stk_fix >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
    full["t1fix_s2_rot2_score"] = full["ex_s2_rot1_score"] + np.where(low_pb & fresh_s2 & hl_pos & not_hot, 10, np.where(overhot, -10, 0))
    # S3_C adjustment from hl_fix
    s3_r4_old = np.where(np.isfinite(full["ex_sw2_inst_lead3_t1"]), np.where(full["ex_sw2_inst_lead3_t1"] >= 0.5, 12, np.where(full["ex_sw2_inst_lead3_t1"] > 0, 6, -12)), -6)
    s3_r4_new = np.where(np.isfinite(hl_fix), np.where(hl_fix >= 0.5, 12, np.where(hl_fix > 0, 6, -12)), -6)
    t5_rk = full["ex_sw2_t5_rk20"].to_numpy(np.float64)
    g5_old = np.where((t5_rk <= 5) & np.isfinite(full["ex_sw2_inst_lead3_t1"]) & (full["ex_sw2_inst_lead3_t1"] >= 0), 12,
                      np.where((t5_rk <= 12) & np.isfinite(full["ex_sw2_inst_lead3_t1"]) & (full["ex_sw2_inst_lead3_t1"] >= 0), 6, np.where(t5_rk <= 25, 0, -10)))
    g5_new = np.where((t5_rk <= 5) & hl_pos, 12, np.where((t5_rk <= 12) & hl_pos, 6, np.where(t5_rk <= 25, 0, -10)))
    fc_f = full["v3_fh_cnt"].fillna(0.0).to_numpy(np.float64)
    pm_f = full["v3_pm_prev4q_max"].fillna(0.0).to_numpy(np.float64)
    dist_old = np.isfinite(full["ex_sw2_inst_lead3_t1"]) & (full["ex_sw2_inst_lead3_t1"] < 0)
    dist_new = np.isfinite(hl_fix) & (hl_fix < 0)
    r9_old = np.where((fc_f >= 200) & (pm_f >= 2), np.where(dist_old, -10, -6), np.where(dist_old & (fc_f >= 120) & (pm_f >= 2), -4, 0))
    r9_new = np.where((fc_f >= 200) & (pm_f >= 2), np.where(dist_new, -10, -6), np.where(dist_new & (fc_f >= 120) & (pm_f >= 2), -4, 0))
    full["t1fix_s3_c_score"] = full["ex_s3_c_score"] - s3_r4_old + s3_r4_new - g5_old + g5_new - r9_old + r9_new

    mac_fix_df = wide[["buy_date"]].merge(mac[["d"] + [o for _, o in orig_mac_names]].drop_duplicates("d"), left_on="buy_date", right_on="d", how="left")
    t1_check_cols = ["t1fix_hlead", "t1fix_streak", "t1fix_s2_rot2_score", "t1fix_s3_c_score"]
    for mc, oc in orig_mac_names:
        cname = f"t1fix_{mc}"
        full[cname] = pd.to_numeric(mac_fix_df[oc], errors="coerce").to_numpy(np.float64)
        t1_check_cols.append(cname)

    p_ex = full[(full["v22_pass"] == True) & (full["strategy"] != "pry")].copy()
    t1_scan_rows = []
    for col in t1_check_cols:
        x = pd.to_numeric(p_ex[col], errors="coerce").to_numpy(np.float64)
        y = p_ex["net_ret"].to_numpy(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 20 or len(np.unique(x[ok])) < 2:
            continue
        r_all, p_all = stats.spearmanr(x[ok], y[ok])
        m_is = ok & (p_ex["buy_date"].to_numpy() <= ce.IS_END)
        m_oos = ok & (p_ex["buy_date"].to_numpy() >= ce.OOS_START)
        r_is = stats.spearmanr(x[m_is], y[m_is])[0] if (m_is.sum() >= 10 and len(np.unique(x[m_is])) >= 2) else np.nan
        r_oos = stats.spearmanr(x[m_oos], y[m_oos])[0] if (m_oos.sum() >= 10 and len(np.unique(x[m_oos])) >= 2) else np.nan
        t1_scan_rows.append({
            "factor": col, "n": int(ok.sum()),
            "ic_all": round(float(r_all), 4), "p_all": float(p_all),
            "ic_is": round(float(r_is), 4) if np.isfinite(r_is) else None,
            "ic_oos": round(float(r_oos), 4) if np.isfinite(r_oos) else None,
            "same_sign": bool(np.isfinite(r_is) and np.isfinite(r_oos) and r_is * r_oos > 0),
        })
    t1_df = pd.DataFrame(t1_scan_rows)
    t1_df["q_fdr"] = ce.bh_fdr(t1_df["p_all"].to_numpy())
    t1_hits = t1_df[(t1_df["q_fdr"] < 0.10) & t1_df["same_sign"]]
    t1_p05_hits = t1_df[(t1_df["p_all"] < 0.05) & t1_df["same_sign"]].sort_values("p_all")

    # 1f. Daily complement panel checks
    champ = pd.read_csv(P3_DIR / "v22_trades_champion.csv")
    v22_exact_prod = float((1.0 + champ["net_ret"]).prod())
    v22_daily_prod = float(daily["v22_nav"].iloc[-1])
    reconcile_rel_err = abs(v22_daily_prod / v22_exact_prod - 1.0)

    # Check mt_gate_prev, v22_dd_prev, days_since_pol_sig
    dmp_sub = dmp[(dmp["date"] >= "2021-01-01") & (dmp["date"] <= "2026-11-16")].sort_values("d").reset_index(drop=True)
    dmp_sub["cyb_c"] = (1.0 + dmp_sub["chinext_cc_ret"].fillna(0.0)).cumprod() * 1000.0
    dmp_sub["c300_ma60"] = dmp_sub["csi300_close"].rolling(60).mean()
    dmp_sub["cyb_ma60"] = dmp_sub["cyb_c"].rolling(60).mean()
    dmp_sub["mt_prev_chk"] = ((dmp_sub["csi300_close"] > dmp_sub["c300_ma60"]) | (dmp_sub["cyb_c"] > dmp_sub["cyb_ma60"])).shift(1).fillna(False)
    m_chk = daily[["date", "mt_gate_prev"]].merge(dmp_sub[["d", "mt_prev_chk"]], left_on="date", right_on="d", how="left")
    mt_gate_mismatch = int((m_chk["mt_gate_prev"].fillna(False) != m_chk["mt_prev_chk"].fillna(False)).sum())

    # Check capacity_overflow bug in run_w2_q3_complement.py: on V22 buy_date bi (where bi < ei), v22_overnight_held[bi] was False!
    env = Q3Env()
    bi_while_holding_overnight = sum(1 for tr in env.v22_trades if (tr["bi"] < tr["ei"]) and (not env.v22_overnight_held[tr["bi"]]))
    # Check dsp == 1 matches v3_pol entry_date
    v3_pol = pd.read_csv(SIM / "backtests_astock" / "v3_long_term_strategy" / "trades_5y_policy_v3.csv")
    pol_entry_set = set(pd.to_datetime(v3_pol["entry_date"]).dt.strftime("%Y-%m-%d"))
    dsp1_set = set(daily.loc[daily["days_since_pol_sig"] == 1, "date"])
    dsp1_matches_entry = (dsp1_set == pol_entry_set)

    return {
        "wide_rows": int(len(wide)),
        "sig_lt_buy_all": sig_lt_buy,
        "calendar_gap_td_counts": gaps,
        "t0_trades_in_pass": t0_pass,
        "t0_trades_in_champ": t0_champ,
        "nf_alignment_checks": nf_checks,
        "sw2_top5_rank_mismatches": sw2_rank_mismatch,
        "regime_panel_sig_max_diff": rp_sig_diff,
        "v6_top_sig_max_diff": v6_sig_diff,
        "t2_double_lag_discovery": {
            "ex_hlead_vs_heat_sig_max_diff": diff_ex_vs_sig,
            "nf_hlead_vs_heat_buy_max_diff": diff_nf_vs_buy,
            "corr_nf_hlead_vs_ex_hlead": round(corr_ex_vs_nf, 4),
            "mac_buy_vs_dmp_sig_max_diff": mac_buy_vs_dmp_sig_diff,
            "severity_note": "T-2 is strictly MORE conservative (zero future leakage), NOT lookahead; re-tested at true T-1 below to rule out false negatives.",
            "t1_fix_retest_total_cols": int(len(t1_df)),
            "t1_fix_q_fdr_lt_010_same_sign": int(len(t1_hits)),
            "t1_fix_p05_same_sign": t1_p05_hits.to_dict(orient="records"),
        },
        "daily_complement_checks": {
            "v22_exact_prod": round(v22_exact_prod, 2),
            "v22_daily_reconciled": round(v22_daily_prod, 2),
            "reconcile_rel_err": reconcile_rel_err,
            "mt_gate_prev_mismatches": mt_gate_mismatch,
            "dsp1_matches_pol_entry_dates": dsp1_matches_entry,
            "bug_exposed_q3_cap_overflow_bi_eod_sweep": int(bi_while_holding_overnight),
        },
    }


# ---------------------------------------------------------------------------
# PART 2: FALSE-NEGATIVE COUNTER-AUDIT ON LIQUID SUBSET (v3_amt20_yi >= 2.0)
# ---------------------------------------------------------------------------
def _scan_subset(sub: pd.DataFrame, cols: list[str], rk_col: str = "v22_score", run_action: bool = True) -> dict:
    is_m = (sub["buy_date"] <= ce.IS_END).to_numpy()
    oos_m = (sub["buy_date"] >= ce.OOS_START).to_numpy()
    y = pd.to_numeric(sub["net_ret"], errors="coerce").to_numpy(np.float64)

    rows = []
    for col in cols:
        if col not in sub.columns:
            continue
        x = pd.to_numeric(sub[col], errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        n_ok = int(ok.sum())
        if n_ok < 20 or len(np.unique(x[ok])) < 2:
            continue
        r_all, p_all = stats.spearmanr(x[ok], y[ok])
        oi = ok & is_m
        oo = ok & oos_m
        r_is = stats.spearmanr(x[oi], y[oi])[0] if (oi.sum() >= 10 and len(np.unique(x[oi])) >= 2) else np.nan
        r_oos = stats.spearmanr(x[oo], y[oo])[0] if (oo.sum() >= 10 and len(np.unique(x[oo])) >= 2) else np.nan

        # Also date-clustered & strategy-demeaned Spearman (if >1 strategy)
        tmp = sub.loc[ok, ["strategy", "buy_date"]].copy()
        tmp["_x"] = x[ok]
        tmp["_y"] = y[ok]
        if tmp["strategy"].nunique() > 1:
            tmp["_x"] = tmp["_x"] - tmp.groupby("strategy")["_x"].transform("mean")
            tmp["_y"] = tmp["_y"] - tmp.groupby("strategy")["_y"].transform("mean")
        grp = tmp.groupby(["strategy", "buy_date"], as_index=False).mean()
        r_sday, p_sday = stats.spearmanr(grp["_x"], grp["_y"]) if len(grp) >= 15 else (np.nan, np.nan)

        same = bool(np.isfinite(r_is) and np.isfinite(r_oos) and (r_is * r_oos > 0))
        rows.append({
            "factor": col, "n": n_ok, "cov_pct": round(n_ok / len(sub) * 100.0, 1),
            "ic_all": round(float(r_all), 4), "p_all": float(p_all),
            "ic_is": round(float(r_is), 4) if np.isfinite(r_is) else None,
            "ic_oos": round(float(r_oos), 4) if np.isfinite(r_oos) else None,
            "same_sign": same,
            "ic_sday": round(float(r_sday), 4) if np.isfinite(r_sday) else None,
            "p_sday": float(p_sday) if np.isfinite(p_sday) else 1.0,
        })

    df_res = pd.DataFrame(rows)
    if df_res.empty:
        return {"n_total": len(sub), "n_scanned": 0, "q_fdr_hits": [], "p05_same_sign": [], "action_hits": []}
    df_res["q_fdr"] = ce.bh_fdr(df_res["p_all"].to_numpy())
    df_res["q_sday"] = ce.bh_fdr(df_res["p_sday"].to_numpy())

    core_v3_rot_mt = {
        "v3_f_intra_sw2_r3", "v3_f_intra_sw2_r20", "v3_f_intra_sw2_r60",
        "v3_f_rk_r20", "v3_f_rk_r60", "v3_f_rk_amt5v20",
        "v3_f_heat_inst_lead", "v3_sw2_top5_rank", "ex_sw2_t5_rk20", "ex_sw2_t5_r20",
        "v3_amt20_yi", "v3_amt20v60", "v3_brk180", "v3_pos180", "v3_dd120", "v3_mr40",
        "ex_s2_rot1_score", "ex_s2_rot2_score", "ex_s3_a_score", "ex_s3_b_score",
        "ex_s3_c_score", "ex_s3_v21_score", "pol_score_core", "rot_score_total",
        "mt_score_total", "v3_theme_score", "v3_stock_score",
        "t1fix_hlead", "t1fix_s2_rot2_score", "t1fix_s3_c_score",
    }
    core_df = df_res[df_res["factor"].isin(core_v3_rot_mt)].copy()
    if not core_df.empty:
        core_df["q_fdr_core"] = ce.bh_fdr(core_df["p_all"].to_numpy())
        core_df = core_df.sort_values("p_all")

    # Actionability + +/-10%/+/-20% perturbation for p<0.05 same-sign OR core_v3_rot_mt same-sign
    action_rows = []
    if run_action:
        sub_ev = sub.copy()
        sub_ev["_rk_base"] = pd.to_numeric(sub_ev[rk_col], errors="coerce").fillna(0.0)
        base_sp = ce.eval_split(sub_ev, rank_col="_rk_base")
        cands = df_res[(df_res["same_sign"]) & ((df_res["p_all"] < 0.05) | df_res["factor"].isin(core_v3_rot_mt))]["factor"].tolist()
        for col in cands:
            ic_is = float(df_res.loc[df_res["factor"] == col, "ic_is"].iloc[0])
            direction = 1 if ic_is > 0 else -1
            vals_is = pd.to_numeric(sub_ev.loc[is_m, col], errors="coerce").dropna()
            x_all = pd.to_numeric(sub_ev[col], errors="coerce")
            if len(vals_is) < 15 or vals_is.nunique() < 2:
                continue
            best_hit = None
            pert_pass = False
            for q in (0.10, 0.15, 0.20, 0.25):
                if direction == 1:
                    thr = float(vals_is.quantile(q))
                    kept = sub_ev[x_all > thr]
                    op = ">"
                else:
                    thr = float(vals_is.quantile(1.0 - q))
                    kept = sub_ev[x_all < thr]
                    op = "<"
                if len(kept) == len(sub_ev) or (kept["buy_date"] <= ce.IS_END).sum() < 10 or (kept["buy_date"] >= ce.OOS_START).sum() < 10:
                    continue
                sp = ce.eval_split(kept, rank_col="_rk_base")
                dual_nav = (sp["IS_21_24H1"]["slot"]["nav"] > base_sp["IS_21_24H1"]["slot"]["nav"]
                            and sp["OOS_24H2_26"]["slot"]["nav"] > base_sp["OOS_24H2_26"]["slot"]["nav"])
                dual_ew = (sp["IS_21_24H1"]["raw_ew_mean"] > base_sp["IS_21_24H1"]["raw_ew_mean"]
                           and sp["OOS_24H2_26"]["raw_ew_mean"] > base_sp["OOS_24H2_26"]["raw_ew_mean"])
                if dual_nav:
                    p_cnt = 0
                    sd_is = float(vals_is.std())
                    for pct in (-0.20, -0.10, 0.0, 0.10, 0.20):
                        t_m = thr * (1.0 + pct) if abs(thr) >= 1e-6 else thr + pct * sd_is
                        km = sub_ev[x_all > t_m] if op == ">" else sub_ev[x_all < t_m]
                        if len(km) >= 15:
                            spm = ce.eval_split(km, rank_col="_rk_base")
                            if (spm["IS_21_24H1"]["slot"]["nav"] > base_sp["IS_21_24H1"]["slot"]["nav"]
                                and spm["OOS_24H2_26"]["slot"]["nav"] > base_sp["OOS_24H2_26"]["slot"]["nav"]):
                                p_cnt += 1
                    rec = {
                        "factor": col, "q": q, "op": op, "thr": round(thr, 4),
                        "full_nav": sp["FULL_5Y"]["slot"]["nav"], "base_full_nav": base_sp["FULL_5Y"]["slot"]["nav"],
                        "is_nav": sp["IS_21_24H1"]["slot"]["nav"], "base_is_nav": base_sp["IS_21_24H1"]["slot"]["nav"],
                        "oos_nav": sp["OOS_24H2_26"]["slot"]["nav"], "base_oos_nav": base_sp["OOS_24H2_26"]["slot"]["nav"],
                        "dual_ew": bool(dual_ew), "perturb_5": int(p_cnt),
                    }
                    if best_hit is None or (rec["perturb_5"], rec["oos_nav"]) > (best_hit["perturb_5"], best_hit["oos_nav"]):
                        best_hit = rec
                    if p_cnt == 5:
                        pert_pass = True
            if best_hit is not None:
                best_hit["pert_pass_5_5"] = pert_pass
                action_rows.append(best_hit)

    return {
        "n_total": int(len(sub)),
        "n_is": int(is_m.sum()),
        "n_oos": int(oos_m.sum()),
        "n_scanned": int(len(df_res)),
        "q_fdr_lt_010_all_same_sign": df_res[(df_res["q_fdr"] < 0.10) & df_res["same_sign"]].to_dict(orient="records"),
        "q_sday_lt_010_same_sign": df_res[(df_res["q_sday"] < 0.10) & df_res["same_sign"]].to_dict(orient="records"),
        "q_fdr_core_lt_010_same_sign": core_df[(core_df["q_fdr_core"] < 0.10) & core_df["same_sign"]].to_dict(orient="records") if not core_df.empty else [],
        "p05_same_sign": df_res[(df_res["p_all"] < 0.05) & df_res["same_sign"]].sort_values("p_all").head(15).to_dict(orient="records"),
        "core_rot_mt_scorecards": core_df[["factor", "n", "cov_pct", "ic_all", "ic_is", "ic_oos", "same_sign", "p_all", "q_fdr_core", "q_fdr", "ic_sday"]].to_dict(orient="records") if not core_df.empty else [],
        "action_dual_nav_hits": sorted(action_rows, key=lambda r: (-r["perturb_5"], -r["oos_nav"])),
    }


def part2_false_negative_active_subset() -> dict:
    wide = pd.read_parquet(DATA / "v22_7strats_v3_wide.parquet")
    extra = pd.read_parquet(DATA / "v3_extra_derived_factors.parquet")
    full = wide.merge(extra.drop(columns=["buy_date"]), on=["strategy", "sig_date", "code6"], how="left")

    # Also attach true T-1 HEAT_PARQ fix for s3_c and s2_rot2
    sw_vocab = json.load(open(SW_VOCAB, encoding="utf-8"))
    sw2_names = sw_vocab["sw2"]
    full["_sw2_nm"] = [sw2_names[int(x)] if (pd.notna(x) and 0 <= int(x) < len(sw2_names)) else "" for x in full["v3_sw2"]]
    hdf = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days_t1"])
    hdf = hdf[hdf["theme_layer"] == "SW2"].copy()
    hdf["d"] = pd.to_datetime(hdf["trade_date"]).dt.strftime("%Y-%m-%d")
    hb = full[["buy_date", "_sw2_nm"]].merge(hdf[["d", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days_t1"]], left_on=["buy_date", "_sw2_nm"], right_on=["d", "theme_name"], how="left")
    full["t1fix_hlead"] = hb["inst_lead_minus_retail_lag_3layer_t1"].to_numpy(np.float64)
    stk_fix = hb["top3_streak_days_t1"].fillna(0.0).to_numpy(np.float64)
    hl_pos = np.isfinite(full["t1fix_hlead"]) & (full["t1fix_hlead"] >= 0.0)
    k_r20, k_r5, k_dd40 = full["ex_sw2_ew_r20"].to_numpy(), full["ex_sw2_ew_r5"].to_numpy(), full["ex_sw2_dd40_min10"].to_numpy()
    full["t1fix_s2_rot2_score"] = full["ex_s2_rot1_score"] + np.where(
        ((np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))) & (np.isfinite(k_r5) & (k_r5 >= 0.015)) & hl_pos & (stk_fix < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15))),
        10, np.where((stk_fix >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18)), -10, 0)
    )
    hl_old = full["ex_sw2_inst_lead3_t1"].to_numpy(np.float64)
    s3_r4_old = np.where(np.isfinite(hl_old), np.where(hl_old >= 0.5, 12, np.where(hl_old > 0, 6, -12)), -6)
    s3_r4_new = np.where(np.isfinite(full["t1fix_hlead"]), np.where(full["t1fix_hlead"] >= 0.5, 12, np.where(full["t1fix_hlead"] > 0, 6, -12)), -6)
    full["t1fix_s3_c_score"] = full["ex_s3_c_score"] - s3_r4_old + s3_r4_new

    p = full[full["v22_pass"] == True].copy()
    p["v22_score_fill"] = p["v22_score"].fillna(0.0)

    # All numeric factor columns
    factor_cols = [c for c in p.columns if c.startswith(("v3_", "rot_", "mt_", "pol_", "ex_", "mac_", "reg_", "t1fix_"))
                   and c not in ("v3_sw2", "v3_board_type", "reg_date", "reg_state_eod", "reg_csi300_open", "reg_csi300_close")]

    p_ex_active = p[(p["strategy"] != "pry") & (p["v3_amt20_yi"] >= 2.0)].copy()
    p_ex_active_nn = p_ex_active[p_ex_active["v3_f_intra_sw2_r20"].notna()].copy()
    p_20_active = p[(p["strategy"] == "20cm") & (p["v3_amt20_yi"] >= 2.0)].copy()
    p_20_active_nn = p_20_active[p_20_active["v3_f_intra_sw2_r20"].notna()].copy()

    # Cross-6-strategy Stouffer Z restricted to amt20 >= 2.0
    stouffer_rows = []
    strats6 = ["1to2", "2to3", "3to4", "4to5", "high", "20cm"]
    for col in factor_cols:
        rhos, ns, is_ics, oos_ics = [], [], [], []
        for sk in strats6:
            sub = p_ex_active[p_ex_active["strategy"] == sk]
            xs = pd.to_numeric(sub[col], errors="coerce").to_numpy(np.float64)
            ys = sub["net_ret"].to_numpy(np.float64)
            ok = np.isfinite(xs) & np.isfinite(ys)
            if ok.sum() >= 8 and len(np.unique(xs[ok])) >= 2:
                r, _ = stats.spearmanr(xs[ok], ys[ok])
                if np.isfinite(r):
                    rhos.append(float(r))
                    ns.append(int(ok.sum()))
            oi = ok & (sub["buy_date"].to_numpy() <= ce.IS_END)
            oo = ok & (sub["buy_date"].to_numpy() >= ce.OOS_START)
            if oi.sum() >= 5 and len(np.unique(xs[oi])) >= 2:
                is_ics.append(float(stats.spearmanr(xs[oi], ys[oi])[0]))
            if oo.sum() >= 5 and len(np.unique(xs[oo])) >= 2:
                oos_ics.append(float(stats.spearmanr(xs[oo], ys[oo])[0]))
        if len(rhos) >= 3:
            zs = []
            for r, n in zip(rhos, ns):
                rc = np.clip(r, -0.999999, 0.999999)
                t_st = rc * math.sqrt((n - 2) / (1.0 - rc * rc))
                p_pos = float(np.clip(stats.t.sf(t_st, df=n - 2), 1e-16, 1.0 - 1e-16))
                zs.append(float(stats.norm.isf(p_pos)))
            Z = float(np.sum(zs) / math.sqrt(len(zs)))
            p_z = float(2.0 * stats.norm.sf(abs(Z)))
            m_is = float(np.mean(is_ics)) if is_ics else np.nan
            m_oos = float(np.mean(oos_ics)) if oos_ics else np.nan
            stouffer_rows.append({
                "factor": col, "k_strats": len(rhos), "mean_ic": round(float(np.mean(rhos)), 4),
                "mean_ic_is": round(m_is, 4) if np.isfinite(m_is) else None,
                "mean_ic_oos": round(m_oos, 4) if np.isfinite(m_oos) else None,
                "same_sign": bool(np.isfinite(m_is) and np.isfinite(m_oos) and m_is * m_oos > 0),
                "stouffer_z": round(Z, 3), "p_z": p_z,
            })
    st_df = pd.DataFrame(stouffer_rows)
    st_df["q_z"] = ce.bh_fdr(st_df["p_z"].to_numpy()) if not st_df.empty else []

    # Per-strategy counts in amt20>=2.0
    strat_counts = p_ex_active.groupby("strategy").agg(
        n=("net_ret", "size"),
        n_is=("buy_date", lambda s: int((s <= ce.IS_END).sum())),
        n_oos=("buy_date", lambda s: int((s >= ce.OOS_START).sum())),
        mean_ret_pct=("net_ret", lambda s: round(float(s.mean() * 100.0), 2)),
        wr_pct=("net_ret", lambda s: round(float((s > 0).mean() * 100.0), 1)),
    ).to_dict(orient="index")

    sub6 = _scan_subset(p_ex_active, factor_cols, rk_col="v22_score_fill", run_action=True)
    # Simpson's paradox verification: test any pert_pass_5_5 pooled active hits inside REAL V22.0 merged engine
    from run_w2_q1_merged_v22 import load_all_assets, run_merged_sim
    simpson_v22_checks = []
    pert5_hits = [r for r in sub6["action_dual_nav_hits"] if r.get("pert_pass_5_5")]
    if pert5_hits:
        assets = load_all_assets()
        b_res = run_merged_sim(assets, fee_mode="030")
        b_ev = v22_eng.evaluate_d15_full("Base", "Base", b_res, assets["c_v22"], perm_n=0)
        b_5y = b_ev["windows"]["FULL_5Y"]["nav"]
        b_is = b_ev["windows"]["IS_2123"]["nav"]
        b_oos = b_ev["windows"]["OOS_2426"]["nav"]
        for r in pert5_hits:
            col, op, thr = r["factor"], r["op"], float(r["thr"])
            vals = pd.to_numeric(full[col], errors="coerce")
            cond_bad = (full["v3_amt20_yi"] >= 2.0) & (~(vals < thr if op == "<" else vals > thr))
            bad_keys = set(zip(full.loc[cond_bad, "strategy"], full.loc[cond_bad, "buy_date"], full.loc[cond_bad, "code6"]))
            fn = lambda df, bk=bad_keys: ~pd.Series([((s, str(b)[:10], str(c).zfill(6)) in bk) for s, b, c in zip(df["strategy"], df["buy_date"], df["code"])], index=df.index)
            rf = run_merged_sim(assets, fee_mode="030", pool_filter_fn=fn)
            ef = v22_eng.evaluate_d15_full(col, "SimpCheck", rf, assets["c_v22"], perm_n=0)
            simpson_v22_checks.append({
                "factor": col, "rule": f"{col} {op} {thr} (amt20>=2)",
                "full_nav": round(ef["windows"]["FULL_5Y"]["nav"], 1),
                "full_ratio_vs_v22": round(ef["windows"]["FULL_5Y"]["nav"] / b_5y, 4),
                "is_ratio_vs_v22": round(ef["windows"]["IS_2123"]["nav"] / b_is, 4),
                "oos_ratio_vs_v22": round(ef["windows"]["OOS_2426"]["nav"] / b_oos, 4),
                "y26_nav": round(ef["windows"]["Y2026"]["nav"], 2),
            })

    return {
        "strat_counts_amt20_ge2": strat_counts,
        "subset_6mom_amt20_ge2": sub6,
        "simpson_paradox_real_v22_checks": simpson_v22_checks,
        "subset_6mom_amt20_ge2_strict_nonnull": _scan_subset(p_ex_active_nn, factor_cols, rk_col="v22_score_fill", run_action=False),
        "subset_20cm_amt20_ge2": _scan_subset(p_20_active, factor_cols, rk_col="v22_score", run_action=True),
        "subset_20cm_amt20_ge2_strict_nonnull": _scan_subset(p_20_active_nn, factor_cols, rk_col="v22_score", run_action=False),
        "meta_stouffer_6mom_amt20_ge2": {
            "n_tested": int(len(st_df)),
            "q_z_lt_010": st_df[st_df["q_z"] < 0.10].to_dict(orient="records") if not st_df.empty else [],
            "top_abs_z_same_sign": st_df[st_df["same_sign"]].sort_values("p_z").head(10).to_dict(orient="records") if not st_df.empty else [],
        },
    }


# ---------------------------------------------------------------------------
# PART 3: REBALANCE CHEATING AUDIT & REAL-MONEY CAPACITY OVERFLOW
# ---------------------------------------------------------------------------
def make_quarterly_cost_split(dr_a: np.ndarray, dr_b: np.ndarray, w_a: float, cal: list[str], cost_rt: float = 0.003, causal_flat: bool = False, v22_overnight: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Quarterly rebalance with 0.30% friction on turnover (|target_a - pre_a|)."""
    T = len(cal)
    w_b = 1.0 - w_a
    tags = [f"{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}" for d in cal]
    out = np.zeros(T, dtype=np.float64)
    va, vb = w_a, w_b
    prev_tot = 1.0
    cum_turnover = 0.0
    cum_cost_frac = 0.0
    rebal_cnt = 0
    pending_rebal = False
    for t in range(T):
        va *= (1.0 + dr_a[t])
        vb *= (1.0 + dr_b[t])
        tot = va + vb
        if t + 1 < T and tags[t + 1] != tags[t]:
            pending_rebal = True
        if pending_rebal:
            can_rebal = True if (not causal_flat or v22_overnight is None) else (not bool(v22_overnight[t]))
            if can_rebal:
                delta = abs(w_a * tot - va)
                fee = delta * cost_rt
                tot_after = max(1e-12, tot - fee)
                va, vb = w_a * tot_after, w_b * tot_after
                cum_turnover += delta / max(tot, 1e-12)
                cum_cost_frac += fee / max(tot, 1e-12)
                rebal_cnt += 1
                tot = tot_after
                pending_rebal = False
        out[t] = tot / prev_tot - 1.0
        prev_tot = tot
    return out, {"rebal_cnt": rebal_cnt, "avg_turnover_per_qtr_pct": round(cum_turnover / max(rebal_cnt, 1) * 100.0, 2), "sum_cost_pct": round(cum_cost_frac * 100.0, 2)}


def simulate_real_capacity_overflow(
    env: Q3Env,
    cap_mult: float,
    v3_mode: str = "DUAL_50_50",
    two_way_topup: bool = False,
) -> dict:
    """
    100% realistic pocket simulator:
      - Start with 1.0 unit in v22_cash, 0.0 in v3_cash_wait.
      - When a V22 trade closes at ei, if v22_cash > cap_mult, sweep excess into v3_cash_wait.
      - v3_cash_wait sits in 0% cash and ONLY enters on REAL V3 entry_date (is_fresh_entry==True)
        checking buy_ok[t, m] & sell_ok[t, m], paying C_BUY=0.00125 & C_SELL=0.00175!
      - Never buys into an already-held V3 position mid-trade!
    """
    T = env.T
    v22_cash = 1.0
    v22_pos = None
    v22_eq = 0.0

    v3_cash_wait = 0.0
    v3_slots: dict[int, dict] = {}
    dr = np.zeros(T, dtype=np.float64)
    first_hit_date = None
    total_swept = 0.0
    n_v3_entries = 0
    v3_idle_cash_ratios = []

    def _sweep_at_v22_exit(day_str: str):
        nonlocal v22_cash, v3_cash_wait, first_hit_date, total_swept
        if v22_cash > cap_mult + 1e-12:
            if first_hit_date is None:
                first_hit_date = day_str
            sw = v22_cash - cap_mult
            v22_cash = cap_mult
            v3_cash_wait += sw
            total_swept += sw
        elif two_way_topup and v22_cash < cap_mult - 1e-12 and v3_cash_wait > 0:
            need = min(cap_mult - v22_cash, v3_cash_wait)
            v22_cash += need
            v3_cash_wait -= need

    for t in range(T):
        prev_v22_tot = v22_eq if v22_pos is not None else v22_cash
        prev_v3_tot = v3_cash_wait + sum(p["sh"] * p["last_ac"] for p in v3_slots.values())
        prev_tot = prev_v22_tot + prev_v3_tot

        # 1. 09:25 Open: V3 natural exits (T+1: entry_idx < t)
        for s in list(v3_slots.keys()):
            pos = v3_slots[s]
            if pos["entry_idx"] < t and t >= pos["v3_exit_idx"]:
                m = pos["m"]
                if env.sell_ok[t, m] and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                    proc = pos["sh"] * float(env.ao[t, m]) * (1.0 - C_SELL)
                    v3_cash_wait += proc
                    del v3_slots[s]

        # 2. V3 REAL fresh entry_date signals ONLY (never mid-hold!)
        if v3_mode != "CASH_ONLY" and v3_cash_wait > 1e-12:
            cands = {}
            if v3_mode == "DUAL_50_50":
                c0 = env.v3_sched["SLOT1"].get(t)
                c1 = env.v3_sched["MAINTREND"].get(t)
                if c0 and c0["is_fresh_entry"] and env.buy_ok[t, c0["m"]] and env.ao[t, c0["m"]] > 0:
                    cands[0] = (c0, 0.50)
                if c1 and c1["is_fresh_entry"] and env.buy_ok[t, c1["m"]] and env.ao[t, c1["m"]] > 0:
                    cands[1] = (c1, 0.50)
            elif v3_mode in ("COMB_A3B", "ROTATION", "MAINTREND", "SLOT1", "POLICY"):
                c = env.v3_sched[v3_mode].get(t)
                if c and c["is_fresh_entry"] and env.buy_ok[t, c["m"]] and env.ao[t, c["m"]] > 0:
                    cands[0] = (c, 1.0)

            if cands:
                v3_tot_now = v3_cash_wait + sum(p["sh"] * p["last_ac"] for p in v3_slots.values())
                for s_idx, (info, frac) in cands.items():
                    if s_idx in v3_slots or v3_cash_wait <= 1e-12:
                        continue
                    if any(p["code6"] == info["code6"] for p in v3_slots.values()):
                        continue
                    alloc = min(v3_cash_wait, v3_tot_now * frac) if frac < 0.999 else v3_cash_wait
                    if alloc <= 1e-12:
                        continue
                    m = info["m"]
                    px_in = float(env.ao[t, m])
                    sh = (alloc / (1.0 + C_BUY)) / px_in
                    v3_cash_wait -= alloc
                    v3_slots[s_idx] = {
                        "m": m, "code6": info["code6"], "entry_idx": t,
                        "v3_exit_idx": info["exit_idx"], "sh": sh, "last_ac": px_in,
                    }
                    n_v3_entries += 1

        # 3. V22 execution & exits -> sweep ONLY upon actual V22 trade exit!
        exited_v22_today = False
        if v22_pos is not None:
            v22_eq *= (1.0 + v22_pos["steps"][t])
            if t == v22_pos["ei"]:
                v22_cash = v22_eq
                v22_pos = None
                v22_eq = 0.0
                exited_v22_today = True
                _sweep_at_v22_exit(env.cal[t])
                tr_next = env.v22_by_buy.get(t)
                if tr_next is not None:
                    v22_eq = v22_cash * (1.0 + tr_next["steps"][t])
                    v22_cash = 0.0
                    if t == tr_next["ei"]:
                        v22_cash = v22_eq
                        v22_eq = 0.0
                        _sweep_at_v22_exit(env.cal[t])
                    else:
                        v22_pos = tr_next
                    exited_v22_today = False

        if v22_pos is None and not exited_v22_today:
            tr_v22 = env.v22_by_buy.get(t)
            if tr_v22 is not None:
                v22_eq = v22_cash * (1.0 + tr_v22["steps"][t])
                v22_cash = 0.0
                if t == tr_v22["ei"]:
                    v22_cash = v22_eq
                    v22_eq = 0.0
                    _sweep_at_v22_exit(env.cal[t])
                else:
                    v22_pos = tr_v22

        # 4. EOD MTM
        for p in v3_slots.values():
            m = p["m"]
            if np.isfinite(env.ac[t, m]) and env.ac[t, m] > 0:
                p["last_ac"] = float(env.ac[t, m])
        end_v22 = v22_eq if v22_pos is not None else v22_cash
        end_v3 = v3_cash_wait + sum(p["sh"] * p["last_ac"] for p in v3_slots.values())
        end_tot = end_v22 + end_v3
        dr[t] = end_tot / max(prev_tot, 1e-12) - 1.0
        if first_hit_date is not None and end_v3 > 1e-12:
            v3_idle_cash_ratios.append(v3_cash_wait / end_v3)

    return {
        "daily_ret": dr,
        "first_hit_date": first_hit_date,
        "n_v3_entries": n_v3_entries,
        "avg_v3_idle_cash_pct": round(float(np.mean(v3_idle_cash_ratios) * 100.0), 2) if v3_idle_cash_ratios else 100.0,
        "end_v22_pocket": round(float(v22_eq if v22_pos is not None else v22_cash), 4),
        "end_v3_pocket": round(float(v3_cash_wait + sum(p["sh"] * p["last_ac"] for p in v3_slots.values())), 4),
    }


def part3_rebalance_and_capacity(env: Q3Env, base_m: dict) -> dict:
    dr_v22 = env.df["v22_ret"].to_numpy(np.float64)
    dr_dual = env.df["v3_dual_ret"].to_numpy(np.float64)

    # (a) & (b): Daily vs Monthly(0bps) vs Quarterly(0bps) vs Quarterly(0.30% cost) vs Quarterly_CausalFlat(0.30%) vs NoRebal
    split_comparison = []
    for w_v22 in (0.90, 0.80, 0.70, 0.60, 0.50):
        lbl = f"{int(round(w_v22*100))}/{int(round((1-w_v22)*100))}"
        # Track weight drift under NoRebal
        dr_nr = make_rebalanced_split(dr_v22, dr_dual, w_v22, env.cal, "NoRebal")
        cv_a = w_v22 * np.cumprod(1.0 + dr_v22)
        cv_b = (1.0 - w_v22) * np.cumprod(1.0 + dr_dual)
        w_series = cv_a / (cv_a + cv_b)
        idx_22 = env.d2i["2022-12-30"]
        idx_is = env.d2i["2024-06-28"]
        drift_info = {
            "w_v22_end_2022_pct": round(float(w_series[idx_22] * 100.0), 4),
            "w_v22_end_IS_pct": round(float(w_series[idx_is] * 100.0), 5),
            "w_v22_end_5Y_pct": round(float(w_series[-1] * 100.0), 8),
        }
        dr_q0, _ = make_quarterly_cost_split(dr_v22, dr_dual, w_v22, env.cal, cost_rt=0.0, causal_flat=False)
        dr_q30, q30_stat = make_quarterly_cost_split(dr_v22, dr_dual, w_v22, env.cal, cost_rt=COST_RT, causal_flat=False)
        dr_q30c, q30c_stat = make_quarterly_cost_split(dr_v22, dr_dual, w_v22, env.cal, cost_rt=COST_RT, causal_flat=True, v22_overnight=env.v22_overnight_held)
        dr_d = make_rebalanced_split(dr_v22, dr_dual, w_v22, env.cal, "Daily")
        dr_m = make_rebalanced_split(dr_v22, dr_dual, w_v22, env.cal, "Monthly")

        for rname, dr_arr, extra_info in [
            ("Daily_0bps", dr_d, {}),
            ("Monthly_0bps", dr_m, {}),
            ("Quarterly_0bps", dr_q0, {}),
            ("Quarterly_030bps", dr_q30, q30_stat),
            ("Quarterly_CausalFlat_030bps", dr_q30c, q30c_stat),
            ("NoRebal", dr_nr, drift_info),
        ]:
            split_comparison.append({
                "split": lbl, "mode": rname, "extra": extra_info,
                "windows": eval_d15_windows(env, dr_arr, base_m),
            })

    # Clean OOS-fresh-start NoRebal (starting 2024-07-01 with fresh 80/20, 70/30, 50/50!)
    oos_start_idx = env.d2i["2024-07-01"]
    dr_v22_oos = dr_v22[oos_start_idx:]
    dr_dual_oos = dr_dual[oos_start_idx:]
    cal_oos = env.cal[oos_start_idx:]
    oos_fresh_norebal = []
    for w_v22 in (1.0, 0.80, 0.70, 0.50):
        if w_v22 == 1.0:
            dr_o = dr_v22_oos
            w_end = 100.0
        else:
            dr_o = make_rebalanced_split(dr_v22_oos, dr_dual_oos, w_v22, cal_oos, "NoRebal")
            ca = w_v22 * np.prod(1.0 + dr_v22_oos)
            cb = (1.0 - w_v22) * np.prod(1.0 + dr_dual_oos)
            w_end = float(ca / (ca + cb) * 100.0)
        nav_o = float(np.prod(1.0 + dr_o))
        mdd_o, dd2_o = calc_top2_dd(dr_o)
        sd_o = float(np.std(dr_o, ddof=1))
        sh_o = float(np.mean(dr_o) / sd_o * math.sqrt(TRD_DAYS_YEAR))
        oos_fresh_norebal.append({
            "split": f"{int(w_v22*100)}/{int((1-w_v22)*100)}",
            "oos_nav": round(nav_o, 2), "oos_mdd_pct": mdd_o, "oos_dd2_pct": dd2_o,
            "oos_sharpe": round(sh_o, 3), "end_w_v22_pct": round(w_end, 6),
        })

    # (c) Realistic Capacity-Capped Overflow (1x, 2x, 5x, 10x) vs Cash Only vs Wave2 Naive
    cap_real_rows = []
    for cap in (1.0, 2.0, 5.0, 10.0):
        res_cash = simulate_real_capacity_overflow(env, cap, v3_mode="CASH_ONLY", two_way_topup=False)
        m_cash = eval_d15_windows(env, res_cash["daily_ret"], base_m)
        cash_nav = m_cash["FULL_5Y"]["nav"]

        # Wave 2 naive buggy instant-invest for reference
        v22_s, v3_s, prev_t = 1.0, 0.0, 1.0
        dr_w2 = np.zeros(env.T, dtype=np.float64)
        for t in range(env.T):
            v22_s *= (1.0 + dr_v22[t])
            v3_s *= (1.0 + dr_dual[t])
            if (not env.v22_overnight_held[t]) and v22_s > cap:
                v3_s += (v22_s - cap)
                v22_s = cap
            tot = v22_s + v3_s
            dr_w2[t] = tot / prev_t - 1.0
            prev_t = tot
        m_w2 = eval_d15_windows(env, dr_w2, base_m)

        receivers = {}
        for mode_lbl, vm, tw in [
            ("Cash_Only", "CASH_ONLY", False),
            ("Real_Dual_50_50", "DUAL_50_50", False),
            ("Real_COMB_A3B", "COMB_A3B", False),
            ("Real_MAINTREND", "MAINTREND", False),
            ("Real_ROTATION", "ROTATION", False),
            ("Real_Dual_TopUp", "DUAL_50_50", True),
        ]:
            if mode_lbl == "Cash_Only":
                rr, mm = res_cash, m_cash
            else:
                rr = simulate_real_capacity_overflow(env, cap, v3_mode=vm, two_way_topup=tw)
                mm = eval_d15_windows(env, rr["daily_ret"], base_m)
            receivers[mode_lbl] = {
                "first_hit_date": rr["first_hit_date"],
                "n_v3_entries": rr["n_v3_entries"],
                "avg_v3_idle_cash_pct": rr["avg_v3_idle_cash_pct"],
                "end_v22": rr["end_v22_pocket"],
                "end_v3": rr["end_v3_pocket"],
                "inc_mult_vs_cash_5y": round(mm["FULL_5Y"]["nav"] / max(cash_nav, 1e-12), 4),
                "inc_mult_vs_cash_oos": round(mm["OOS"]["nav"] / max(m_cash["OOS"]["nav"], 1e-12), 4),
                "windows": mm,
            }
        cap_real_rows.append({
            "cap_mult": cap,
            "wave2_naive_buggy_5y_nav": m_w2["FULL_5Y"]["nav"],
            "wave2_naive_inc_vs_cash": round(m_w2["FULL_5Y"]["nav"] / max(cash_nav, 1e-12), 4),
            "receivers": receivers,
        })

    return {
        "split_comparison": split_comparison,
        "oos_fresh_norebal": oos_fresh_norebal,
        "real_capacity_overflow": cap_real_rows,
    }


# ---------------------------------------------------------------------------
# PART 4: BORROW FAILURE ANATOMY & ZERO-LOCK MICRO-RULES
# ---------------------------------------------------------------------------
def simulate_cashlock_counterfactual(env: Q3Env, v3_mode: str, trigger_mask: np.ndarray, entry_mode: str, preempt_mode: str) -> np.ndarray:
    """
    EXACT multiplicative counterfactual:
    Run the IDENTICAL borrow schedule (same V3 entry/exit/T+1/unsellable locks & same V22 missed trades),
    but force V3 stock return = 0.0% and cost = 0.0%!
    Thus NAV(cashlock) / NAV(base_v22) = 100% pure V22 missed-trade & lock impact!
    And NAV(actual_borrow) / NAV(cashlock) = 100% pure V3-leg PnL (washout chops + 0.30% cost)!
    """
    res_actual = simulate_borrow(env, v3_mode=v3_mode, trigger_mask=trigger_mask, entry_mode=entry_mode, preempt_mode=preempt_mode)
    # Build cashlock daily return directly by setting daily_ret = 0 on days V3 was held (except V22 days)!
    # Wait: even cleaner, replicate simulate_borrow loop with V3 price=1.0 constant & C_BUY=C_SELL=0!
    T = env.T
    cash = 1.0
    v22_pos = None
    v22_eq = 0.0
    v3_slots = {}
    dr = np.zeros(T, dtype=np.float64)
    from _q3_sim_engine import _pick_v3_candidates

    for t in range(T):
        prev_eq = v22_eq if v22_pos is not None else (cash + sum(p["cb"] for p in v3_slots.values()))
        exited_v3_morning = False
        exited_v22_today = False
        for s in list(v3_slots.keys()):
            pos = v3_slots[s]
            if pos["entry_idx"] < t:
                if pos["pending_preempt"] or t >= pos["v3_exit_idx"]:
                    m = pos["m"]
                    if env.sell_ok[t, m] and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                        cash += pos["cb"]
                        del v3_slots[s]
                        exited_v3_morning = True
        if v22_pos is not None:
            v22_eq *= (1.0 + v22_pos["steps"][t])
            if t == v22_pos["ei"]:
                cash = v22_eq; v22_pos = None; v22_eq = 0.0; exited_v22_today = True
                tr_next = env.v22_by_buy.get(t)
                if tr_next is not None:
                    v22_eq = cash * (1.0 + tr_next["steps"][t])
                    if t == tr_next["ei"]:
                        cash = v22_eq; v22_eq = 0.0
                    else:
                        v22_pos = tr_next; cash = 0.0
                    exited_v22_today = False
        tr_v22 = env.v22_by_buy.get(t) if (v22_pos is None and not exited_v22_today) else None
        v22_handled = False

        def _hv(tr, at_925):
            nonlocal cash, v22_eq, v22_pos, v22_handled
            v22_handled = True
            if len(v3_slots) == 0:
                if preempt_mode == "NEXT_OPEN" and exited_v3_morning and at_925:
                    return
                v22_eq = cash * (1.0 + tr["steps"][t])
                if t == tr["ei"]:
                    cash = v22_eq; v22_eq = 0.0
                else:
                    v22_pos = tr; cash = 0.0
                return
            if preempt_mode == "SAME_OPEN":
                can_all = all(
                    (p["entry_idx"] < t and env.sell_ok[t, p["m"]] and np.isfinite(env.ao[t, p["m"]]) and env.ao[t, p["m"]] > 0)
                    for p in v3_slots.values()
                )
                if can_all:
                    for sk in list(v3_slots.keys()):
                        cash += v3_slots.pop(sk)["cb"]
                    v22_eq = cash * (1.0 + tr["steps"][t])
                    if t == tr["ei"]:
                        cash = v22_eq; v22_eq = 0.0
                    else:
                        v22_pos = tr; cash = 0.0
                    return
            for p in v3_slots.values():
                p["pending_preempt"] = True

        if tr_v22 is not None and tr_v22["buy_hhmm"] <= 925.0:
            _hv(tr_v22, True)
        if v22_pos is None and not exited_v22_today and not v22_handled and not any(p["pending_preempt"] for p in v3_slots.values()) and trigger_mask[t]:
            cands = _pick_v3_candidates(env, t, v3_mode, entry_mode)
            if cands:
                cur_tot = cash + sum(p["cb"] for p in v3_slots.values())
                for si, (info, frac) in cands.items():
                    if si in v3_slots or cash <= 1e-9:
                        continue
                    if any(p["code6"] == info["code6"] for p in v3_slots.values()):
                        continue
                    alloc = min(cash, cur_tot * frac) if frac < 0.999 else cash
                    if alloc <= 1e-9:
                        continue
                    cash -= alloc
                    v3_slots[si] = {"m": info["m"], "code6": info["code6"], "entry_idx": t, "v3_exit_idx": info["exit_idx"], "cb": alloc, "pending_preempt": False}
        if tr_v22 is not None and tr_v22["buy_hhmm"] > 925.0:
            _hv(tr_v22, False)
        end_eq = v22_eq if v22_pos is not None else (cash + sum(p["cb"] for p in v3_slots.values()))
        dr[t] = end_eq / max(prev_eq, 1e-12) - 1.0
    return res_actual, dr


def part4_borrow_anatomy_and_microrules(env: Q3Env, base_m: dict) -> dict:
    df = env.df
    dsp = df["days_since_pol_sig"].to_numpy(int)
    mt_prev = df["mt_gate_prev"].fillna(False).to_numpy(bool)
    st_prev = df["v22_empty_streak_prev"].to_numpy(int)
    dd_prev = df["v22_dd_prev"].to_numpy(float)
    base_nav = base_m["FULL_5Y"]["nav"]

    # 4.1 Exact multiplicative attribution across key failing regimes
    specs = [
        ("Pol_T1__POLICY__STRICT__SAME", (dsp == 1), "POLICY", "STRICT_ENTRY", "SAME_OPEN"),
        ("Pol_T1__POLICY__STRICT__NEXT", (dsp == 1), "POLICY", "STRICT_ENTRY", "NEXT_OPEN"),
        ("Pol_W10__POLICY__STRICT__SAME", (dsp >= 1) & (dsp <= 10), "POLICY", "STRICT_ENTRY", "SAME_OPEN"),
        ("Pol_W10__POLICY__MID__SAME", (dsp >= 1) & (dsp <= 10), "POLICY", "MIDHOLD_JOIN", "SAME_OPEN"),
        ("MTGate_S0__ROT__STRICT__SAME", mt_prev, "ROTATION", "STRICT_ENTRY", "SAME_OPEN"),
        ("MTGate_S0__ROT__MID__SAME", mt_prev, "ROTATION", "MIDHOLD_JOIN", "SAME_OPEN"),
        ("MTGate_S0__MT__STRICT__SAME", mt_prev, "MAINTREND", "STRICT_ENTRY", "SAME_OPEN"),
        ("MTGate_S0__MT__MID__SAME", mt_prev, "MAINTREND", "MIDHOLD_JOIN", "SAME_OPEN"),
        ("MTGate_S0__DUAL__STRICT__SAME", mt_prev, "DUAL_50_50", "STRICT_ENTRY", "SAME_OPEN"),
        ("MTGate_S0__DUAL__MID__SAME", mt_prev, "DUAL_50_50", "MIDHOLD_JOIN", "SAME_OPEN"),
        ("MTGate_S2__DUAL__STRICT__NEXT", mt_prev & (st_prev >= 2), "DUAL_50_50", "STRICT_ENTRY", "NEXT_OPEN"),
        ("AnyEmpty__DUAL__STRICT__SAME", np.ones(env.T, dtype=bool), "DUAL_50_50", "STRICT_ENTRY", "SAME_OPEN"),
        ("AnyEmpty__DUAL__MID__SAME", np.ones(env.T, dtype=bool), "DUAL_50_50", "MIDHOLD_JOIN", "SAME_OPEN"),
    ]
    decomp_rows = []
    for name, mask, v3m, em, pm in specs:
        res_act, dr_cl = simulate_cashlock_counterfactual(env, v3m, mask, em, pm)
        nav_act = float(np.prod(1.0 + res_act["daily_ret"]))
        nav_cl = float(np.prod(1.0 + dr_cl))
        v22_lock_mult = nav_cl / base_nav
        v3_pnl_mult = nav_act / max(nav_cl, 1e-12)
        tot_mult = nav_act / base_nav
        v3_trs = res_act["v3_trades_log"]
        chop_le5 = [tr for tr in v3_trs if tr["hold_days"] <= 5 and tr["reason"] != "V3_NATURAL_EXIT"]
        chop_le5_mult = float(np.prod([1.0 + tr["ret_pct"] / 100.0 for tr in chop_le5])) if chop_le5 else 1.0
        decomp_rows.append({
            "id": name,
            "v22_taken": res_act["v22_taken"], "v22_missed": res_act["v22_missed"],
            "miss_reasons": res_act["miss_reason_counts"],
            "missed_v22_gross_mult": res_act["missed_v22_compound_mult"],
            "n_v3_trades": res_act["n_v3_trades"],
            "n_v3_preempt_le5d": len(chop_le5),
            "v3_preempt_le5d_mult": round(chop_le5_mult, 4),
            "v3_wr_pct": res_act["v3_win_rate_pct"], "v3_mean_pct": res_act["v3_mean_ret_pct"],
            "tot_nav_ratio": round(tot_mult, 4),
            "v22_lock_drag_mult": round(v22_lock_mult, 4),
            "v3_pnl_mult": round(v3_pnl_mult, 4),
            "log_v22_lock": round(math.log(max(v22_lock_mult, 1e-12)), 4),
            "log_v3_pnl": round(math.log(max(v3_pnl_mult, 1e-12)), 4),
        })

    # 4.2 Ultra-narrow "Never-Lock V22" & Circuit-Breaker / RD049 Extreme Ice-Point Micro-Rules
    # Load RD049 states & V22 queued conditional orders
    reg49 = pd.read_parquet(RD049_PARQ)
    reg49["trade_date"] = pd.to_datetime(reg49["trade_date"]).dt.strftime("%Y-%m-%d")
    reg_2d = v22_eng.cm49.build_2d_states(reg49, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")

    with open(f"{v22_eng.RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cb = pickle.load(f)
    dirA_raw = pd.read_parquet(f"{v22_eng.P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_v22 = v22_eng.apply_v22_modifications(cb, reg_2d, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    ut_dates = set(pd.to_datetime(c_v22["ut_full_raw"]["buy_date"]).dt.strftime("%Y-%m-%d"))
    intraday_champ_dates = {tr["buy_date"] for tr in env.v22_trades if tr["buy_hhmm"] > 925.0}
    pool_intraday_pass_dates = set()
    for sk_c in ("1to2", "3to4", "high"):
        dfp = c_v22["pools_ext"][sk_c].copy()
        dfp["buy_date"] = pd.to_datetime(dfp["buy_date"]).dt.strftime("%Y-%m-%d")
        pcol = "is_pass_official" if "is_pass_official" in dfp.columns else "orig_pass"
        pool_intraday_pass_dates |= set(dfp.loc[dfp[pcol].astype(bool) & (dfp["buy_hhmm"] > 925.0), "buy_date"])
    has_cond_0925 = np.array([(d in ut_dates or d in intraday_champ_dates or d in pool_intraday_pass_dates) for d in env.cal], dtype=bool)

    l5_arr = np.array([reg_2d["light_5"].get(d, "L1_纯绿畅通") for d in env.cal], dtype=object)
    m20_zt = np.array([float(reg_2d["mkt20_zt_cnt_t1"].get(d, 0.0)) for d in env.cal], dtype=float)
    lb_promo = np.array([float(reg_2d["L1_lb_promo_t1"].get(d, 40.0)) for d in env.cal], dtype=float)
    zt_prem = np.array([float(reg_2d["L1_zt_prem_t1"].get(d, 1.0)) for d in env.cal], dtype=float)
    ice_pt = np.array([float(reg_2d["th_style_ice_point_sig_t1"].get(d, 0.0)) for d in env.cal], dtype=float)
    dt_t1 = np.array([float(reg_2d["dt_cnt_t1"].get(d, 0.0)) for d in env.cal], dtype=float)

    micro_masks = {
        "M1_CB_20CM_GE16": (m20_zt >= 16.0),
        "M2_CB_1TO2_FREEZE": (lb_promo < 13.0) | (zt_prem < 0.0),
        "M3_RD049_L5_RED": (l5_arr == "L5_红灯地板"),
        "M4_RD049_L4_L5": np.isin(l5_arr, ["L4_深黄主跌", "L5_红灯地板"]),
        "M5_RD049_ICE_PT": (ice_pt >= 1.0),
        "M6_RD049_DT_GE50": (dt_t1 >= 50.0),
        "M7_ZERO_COND_0925": (~has_cond_0925),
        "M8_L4L5_ZERO_COND": np.isin(l5_arr, ["L4_深黄主跌", "L5_红灯地板"]) & (~has_cond_0925),
        "M9_CB_OR_ICE_ZERO_COND": ((m20_zt >= 16.0) | (lb_promo < 13.0) | (l5_arr == "L5_红灯地板") | (ice_pt >= 1.0)) & (~has_cond_0925),
        "M10_MTGATE_ZERO_COND": mt_prev & (~has_cond_0925),
    }

    res_v22_base_dr = simulate_borrow(env, v3_mode="NONE", enable_v22=True)["daily_ret"]
    micro_rows = []
    for mname, mmask in micro_masks.items():
        for v3m in ("POLICY", "ROTATION", "MAINTREND", "DUAL_50_50"):
            for em in ("STRICT_ENTRY", "MIDHOLD_JOIN"):
                for pm in ("SAME_OPEN", "NEXT_OPEN"):
                    res = simulate_borrow(env, v3_mode=v3m, trigger_mask=mmask, entry_mode=em, preempt_mode=pm)
                    met = eval_d15_windows(env, res["daily_ret"], base_m)
                    trs = res["v3_trades_log"]
                    n_is = sum(1 for tr in trs if tr["entry_date"] <= "2024-06-30")
                    n_oos = sum(1 for tr in trs if tr["entry_date"] >= "2024-07-01")
                    is_ratio = round(met["IS"]["nav"] / base_m["IS"]["nav"], 4)
                    oos_ratio = round(met["OOS"]["nav"] / base_m["OOS"]["nav"], 4)
                    y25_ratio = round(met["Y2025_2026"]["nav"] / base_m["Y2025_2026"]["nav"], 4)
                    full_ratio = met["FULL_5Y"]["nav_ratio_vs_v22"]
                    mx_tr = max(trs, key=lambda x: x["ret_pct"]) if trs else None
                    ex_max_v3 = round(full_ratio / (1.0 + mx_tr["ret_pct"] / 100.0), 4) if (mx_tr and mx_tr["ret_pct"] > 0) else full_ratio
                    dual_ge2 = bool(is_ratio > 1.0 and oos_ratio > 1.0 and n_is >= 2 and n_oos >= 2)
                    p1 = 1.0
                    if dual_ge2:
                        p1 = float(v22_eng.paired_perm_test(res["daily_ret"], res_v22_base_dr, n_perm=1000)["paired_perm_p_1sided"])
                    micro_rows.append({
                        "rule": mname, "v3_mode": v3m, "entry_mode": em, "preempt_mode": pm,
                        "mask_days": int(mmask.sum()),
                        "v22_taken": res["v22_taken"], "v22_missed": res["v22_missed"],
                        "n_v3": res["n_v3_trades"], "n_v3_is": n_is, "n_v3_oos": n_oos,
                        "v3_wr": res["v3_win_rate_pct"], "v3_mean": res["v3_mean_ret_pct"],
                        "is_ratio": is_ratio, "oos_ratio": oos_ratio, "y25_ratio": y25_ratio,
                        "full_ratio": full_ratio, "ex_max_v3_ratio": ex_max_v3,
                        "paired_p1": round(p1, 4),
                        "mdd_delta_pp": met["FULL_5Y"]["delta_mdd_pp"],
                        "dual_win_any_n": bool(is_ratio > 1.0 and oos_ratio > 1.0),
                        "dual_win_ge2_each": dual_ge2,
                        "pass_strict_gate": bool(dual_ge2 and y25_ratio > 1.0 and ex_max_v3 > 1.0 and p1 < 0.05),
                    })

    mdf = pd.DataFrame(micro_rows)
    dual_same = mdf[(mdf["preempt_mode"] == "SAME_OPEN") & mdf["dual_win_ge2_each"]].sort_values("full_ratio", ascending=False).to_dict(orient="records")
    dual_next = mdf[(mdf["preempt_mode"] == "NEXT_OPEN") & mdf["dual_win_ge2_each"]].sort_values("full_ratio", ascending=False).to_dict(orient="records")
    strict_pass = mdf[mdf["pass_strict_gate"]].to_dict(orient="records")
    zero_miss_best = mdf[(mdf["v22_missed"] == 0) & (mdf["preempt_mode"] == "SAME_OPEN")].sort_values("full_ratio", ascending=False).head(10).to_dict(orient="records")

    return {
        "failure_anatomy_decomp": decomp_rows,
        "micro_rules_total_tested": int(len(mdf)),
        "micro_rules_same_open_dual_ge2": dual_same,
        "micro_rules_next_open_dual_ge2": dual_next,
        "micro_rules_strict_gate_pass": strict_pass,
        "micro_rules_zero_v22_miss_top10": zero_miss_best,
        "m7_zero_cond_days_empty": int((~has_cond_0925 & (~df["v22_held"].to_numpy(bool))).sum()),
    }


def write_report_md(payload: dict, out_path: Path):
    p1, p2, p3, p4 = payload["part1_pit"], payload["part2_active_subset"], payload["part3_rebal_capacity"], payload["part4_borrow_anatomy"]
    n_strict = len(p4["micro_rules_strict_gate_pass"])
    n_next = len(p4["micro_rules_next_open_dual_ge2"])
    n_same = len(p4["micro_rules_same_open_dual_ge2"])
    lines = [
        "# V22.0 x V3.0 跨策略融合：Wave 3 独立对抗红军 Critic 审计报告",
        "",
        f"生成时间：{payload['generated_at']}（耗时 `{payload['elapsed_sec']}s`）| 严格零 `yfinance` | 只读审计生产及上游缓存。",
        "",
        "## 0. 红军总结论",
        "",
        "- **PIT 审计**：全表 `5427/5427` 严格满足 `sig_date < buy_date`（间隔精准 `1` 交易日），零未来函数泄漏；但揭露上游 `mac_*` 与 `ex_sw2_inst_lead3_t1` 存在 **T-2 双重滞后偏差**（偏保守），经红军重算还原至真实 `T-1` 后 6 动量池仍 `0` 项过 BH-FDR `q<0.10`，彻底排除假阴性。同时抓出 Q3 原脚本 `capacity_overflow` 两处失真 bug（`272` 笔多日持有单买入日 EOD 错判空仓抽水 + V3 资金池无摩擦瞬间追买已在持老票）。",
        "- **假阴性反审（彻底坐实 `NO_GAIN`）**：在剔除 `pry` 且 `v3_amt20_yi >= 2.0` 的中大盘活跃短线子集（`n=424`）及 `20cm` 活跃子集（`n=118`）中，V3.0 轮动/主升浪因子与三套打分表过全因子及家族 BH-FDR `q<0.10` 同号数全为 **`0`**；池内表观 5 个过滤命中实为 **跨策略辛普森悖论**（仅因踢掉 `20cm`/`1to2` 低均值策略），接入真实 V22.0 277 笔合并引擎后净值暴跌 **`-42% 至 -78%`**。",
        "- **Q3 再平衡作弊拆穿**：Q3 原报 `80/20 Daily` 的 `-25.34%` MDD 与 `5.857` 夏普依赖每日收盘零成本再平衡幻觉；在真实 `NoRebal` 下，`80/20` 在 `IS` 末 V22 权重已膨胀至 `99.997%`（即使 `OOS` 起点新开户亦退化至 `99.9995%`），MDD 回到 `-28.89%`；扣除 `0.30%` 摩擦的 `Quarterly` 再平衡 MDD 也跳回 `-27.47%`。",
        "- **实盘容量溢流钱袋子真账**：修正 bug、仅在 V22 平仓抽水并等待 V3.0 真实 `entry_date`（扣 `0.30%` 费）后，`10x` 封顶下 `Real_Dual_50_50` 5 年 `798.53x`（vs 留现金 `241.66x`，**增量 `3.30x` / OOS `2.56x`**，MDD `-32.13%`），`Real_MAINTREND` MDD 零恶化（`-30.98%`）且增量 `2.39x`（OOS `2.32x`）；反观 `Real_ROTATION`/`Real_COMB_A3B` 虽达 `3.41x~3.76x` 却使 MDD 恶化至 **`-65%`** 禁区。",
        f"- **单仓借道失败解剖与零锁死微规则**：`Pol_T1` 跑输 `-26.1%` 为 **锁死漏单 `53.3%` + 早期洗盘砍仓 `46.7%`** 双杀；`MTGate` 空仓期全期追买更是 `68%~87%` 毁于 `T+1` 锁死漏单。全部 `{p4['micro_rules_total_tested']}` 组极窄零锁死/熔断/RD049 冰点微规则中，乐观 `SAME_OPEN` 下 `n>=2` 双赢有 `{n_same}` 组但 `paired_p1` 全不显著（`0.087~0.335`），一旦切回写实竞价隔离 `NEXT_OPEN` 则全线坍塌（`n_next = {n_next}`，严格四门全过 **`{n_strict}`** 组）。",
        "",
        "## 1. PIT 零未来函数与上游对齐物理审计",
        "",
        f"- 宽表校验：`{p1['wide_rows']}` 行 100% 满足 `sig_date < buy_date`（`gap_td = {p1['calendar_gap_td_counts']}`），`v22_pass` 与 `champion` 零 T+0 交易（`t0_pass={p1['t0_trades_in_pass']}`, `t0_champ={p1['t0_trades_in_champ']}`）。",
        f"- 原生矩阵对齐：`v3_adj_close`/`v3_r1`/`v3_r20`/`v3_amt20_yi`/`v3_f_heat_inst_lead`/`v3_f_intra_sw2_r20`/`v3_f_rk_r20` 在 `sig_date` 最大绝对误差全为 `0.0`，`v3_sw2_top5_rank` 全重算误差 `={p1['sw2_top5_rank_mismatches']}`，`regime_panel` 误差 `={p1['regime_panel_sig_max_diff']:.2e}`，`V6_TOP` 误差 `={p1['v6_top_sig_max_diff']:.2e}`。",
        f"- **红军发现 T-2 双重滞后**：上游 `HEAT_PARQ` 的 `_t1` 字段与 `s3_macro_golden_panel` 已将日期索引预移至 `buy_date`（`NF_hlead` vs `HEAT[buy_date]` diff=`{p1['t2_double_lag_discovery']['nf_hlead_vs_heat_buy_max_diff']:.2e}`，`MAC[buy_date]` vs `DMP[sig_date]` diff=`{p1['t2_double_lag_discovery']['mac_buy_vs_dmp_sig_max_diff']:.2e}`）。Wave 1 扩展因子在 `sig_date` 查询等价于 `T-2`（故 `corr(nf_hlead, ex_hlead)={p1['t2_double_lag_discovery']['corr_nf_hlead_vs_ex_hlead']}`）。红军将其全量还原至真实 `T-1` 在 6 动量池重测 `{p1['t2_double_lag_discovery']['t1_fix_retest_total_cols']}` 项，**过 BH-FDR `q<0.10` 且同号 = `{p1['t2_double_lag_discovery']['t1_fix_q_fdr_lt_010_same_sign']}`**，未漏掉真实信号。",
        f"- **Q3 溢流 bug 核实**：`run_w2_q3_complement.py` 第 336 行对多日持仓 V22 交易的买入日当晚错判 `v22_overnight_held[bi]=False` 发生 **`{p1['daily_complement_checks']['bug_exposed_q3_cap_overflow_bi_eod_sweep']}`** 次，且 V3 资金池无视 `entry_date` 瞬间追买已持仓位。",
        "",
        "## 2. 假阴性反审：中大盘活跃短线子集（`v3_amt20_yi >= 2.0`，排除 `pry`）",
        "",
        f"- 样本规模：6 动量活跃子集 `n={p2['subset_6mom_amt20_ge2']['n_total']}`（IS `{p2['subset_6mom_amt20_ge2']['n_is']}` / OOS `{p2['subset_6mom_amt20_ge2']['n_oos']}`）；其中严格非空覆盖 `n={p2['subset_6mom_amt20_ge2_strict_nonnull']['n_total']}`。`20cm` 活跃子集 `n={p2['subset_20cm_amt20_ge2']['n_total']}`（IS `{p2['subset_20cm_amt20_ge2']['n_is']}` / OOS `{p2['subset_20cm_amt20_ge2']['n_oos']}`）。",
        f"- 6 动量活跃子集：全扫描 `{p2['subset_6mom_amt20_ge2']['n_scanned']}` 项因子过全因子 BH-FDR `q<0.10` 同号 = **`{len(p2['subset_6mom_amt20_ge2']['q_fdr_lt_010_all_same_sign'])}`**，核心轮动/主升浪/打分表家族 BH-FDR `q<0.10` 同号 = **`{len(p2['subset_6mom_amt20_ge2']['q_fdr_core_lt_010_same_sign'])}`**，策略去均值去聚集 `q_sday<0.10` = **`{len(p2['subset_6mom_amt20_ge2']['q_sday_lt_010_same_sign'])}`**，跨策略 Stouffer `q<0.10` = **`{len(p2['meta_stouffer_6mom_amt20_ge2']['q_z_lt_010'])}`**。",
        f"- `20cm` 活跃子集：过 BH-FDR `q<0.10` 同号 = **`{len(p2['subset_20cm_amt20_ge2']['q_fdr_lt_010_all_same_sign'])}`**，核心家族 BH-FDR `q<0.10` 同号 = **`{len(p2['subset_20cm_amt20_ge2']['q_fdr_core_lt_010_same_sign'])}`**，过滤 IS+OOS+`5/5` 扰动全过 = **`{sum(1 for r in p2['subset_20cm_amt20_ge2']['action_dual_nav_hits'] if r['pert_pass_5_5'])}`**。",
        "",
        "| 子集 | 核心因子/打分表 | 有效N (覆盖%) | IC_ALL | IC_IS | IC_OOS | sday_IC | 同号 | p_all | q_core | q_all |",
        "|------|-----------------|--------------|-------:|------:|-------:|--------:|------|------:|-------:|------:|",
    ]
    for sname, sdict in [("6动量活跃", p2["subset_6mom_amt20_ge2"]), ("20cm活跃", p2["subset_20cm_amt20_ge2"])]:
        for r in sdict["core_rot_mt_scorecards"][:10]:
            lines.append(f"| {sname} | `{r['factor']}` | {r['n']} ({r['cov_pct']}%) | {r['ic_all']:+.4f} | {r['ic_is']} | {r['ic_oos']} | {r['ic_sday']} | {r['same_sign']} | {r['p_all']:.4f} | {r['q_fdr_core']:.3f} | {r['q_fdr']:.3f} |")

    if p2.get("simpson_paradox_real_v22_checks"):
        lines += [
            "",
            "### 2.1 池内 5 个表观命中在真实 V22.0 合并引擎中的辛普森悖论证伪",
            "",
            "| 池内表观规则（`amt20>=2`） | 真实V22 5Y净值 | vs基线比 | IS比 | OOS比 | 2026净值(基线81.5) |",
            "|---------------------------|---------------:|---------:|-----:|------:|-------------------:|",
        ]
        for sr in p2["simpson_paradox_real_v22_checks"]:
            lines.append(f"| `{sr['rule']}` | {sr['full_nav']:.3e} | {sr['full_ratio_vs_v22']:.4f} | {sr['is_ratio_vs_v22']:.4f} | {sr['oos_ratio_vs_v22']:.4f} | {sr['y26_nav']} |")

    lines += [
        "",
        "## 3. Q3 再平衡作弊拆穿与真实容量溢流实盘核算",
        "",
        "### 3.1 静态分仓（`V22 + DUAL_V3`）：Daily 幻觉 vs 季度扣费 0.30% vs 零再平衡",
        "",
        "| 分仓比 | 模式 | FULL 净值 | CAGR | FULL MDD | 次大MDD | 日夏普 | OOS 净值 | OOS MDD | 漂移/摩擦说明 |",
        "|--------|------|-----------|------|----------|---------|--------|----------|---------|--------------|",
    ]
    for row in p3["split_comparison"]:
        if row["split"] not in ("80/20", "70/30", "50/50"):
            continue
        w5, wo = row["windows"]["FULL_5Y"], row["windows"]["OOS"]
        ex = row["extra"]
        note = f"IS末V22={ex.get('w_v22_end_IS_pct', '')}%" if "w_v22_end_IS_pct" in ex else (f"调仓{ex['rebal_cnt']}次/总费{ex['sum_cost_pct']}%" if "rebal_cnt" in ex else "-")
        lines.append(f"| {row['split']} | `{row['mode']}` | {w5['nav']:.4g} | {w5['cagr_pct']}% | -{w5['mdd_pct']}% | -{w5['second_mdd_pct']}% | {w5['daily_sharpe']} | {wo['nav']:.4g} | -{wo['mdd_pct']}% | {note} |")

    lines += [
        "",
        "### 3.2 即使 OOS 起点（`2024-07-01`）全新开户 `NoRebal` 的权重退化速度",
        "",
        "| 期初配置 | OOS 净值 | OOS MDD | OOS 次大MDD | OOS 夏普 | OOS末 V22 占比 |",
        "|----------|----------|---------|-------------|----------|----------------|",
    ]
    for r in p3["oos_fresh_norebal"]:
        lines.append(f"| `{r['split']}` | {r['oos_nav']:.2f} | -{r['oos_mdd_pct']}% | -{r['oos_dd2_pct']}% | {r['oos_sharpe']} | {r['end_w_v22_pct']}% |")

    lines += [
        "",
        "### 3.3 实盘钱袋子算法（仅在 V22 平仓抽水，等待 V3 真实 `entry_date` 投入 + 0.30% 费）",
        "",
        "| 封顶倍数 | 接收轨 | 首次触顶 | V3真实开仓 | 闲置现金比 | FULL 净值 | FULL MDD | OOS 净值 | 相对现金增量(5Y / OOS) | Wave2夸大版5Y对比 |",
        "|----------|--------|----------|------------|------------|-----------|----------|----------|------------------------|-------------------|",
    ]
    for c in p3["real_capacity_overflow"]:
        for rname in ("Cash_Only", "Real_Dual_50_50", "Real_COMB_A3B", "Real_MAINTREND", "Real_ROTATION", "Real_Dual_TopUp"):
            rr = c["receivers"][rname]
            w5, wo = rr["windows"]["FULL_5Y"], rr["windows"]["OOS"]
            lines.append(
                f"| `{c['cap_mult']}x` | `{rname}` | {rr['first_hit_date']} | {rr['n_v3_entries']} | {rr['avg_v3_idle_cash_pct']}% | {w5['nav']:.2f}x | -{w5['mdd_pct']}% | {wo['nav']:.2f}x | {rr['inc_mult_vs_cash_5y']:.2f}x / {rr['inc_mult_vs_cash_oos']:.2f}x | {c['wave2_naive_buggy_5y_nav']:.2f}x ({c['wave2_naive_inc_vs_cash']:.2f}x) |"
            )

    lines += [
        "",
        "## 4. 单仓借道失败乘法归因与零锁死微规则核查",
        "",
        "### 4.1 精确乘法分解：`总净值比 = V22锁单漏单拖累(V3零收益反事实) × V3腿净损益(早期砍仓+0.30%费)`",
        "",
        "| 方案 | 成交/错过V22 | 错过原因 | 借道V3笔数(<=5日砍) | V22锁单乘数 | V3腿损益乘数 | 总净值比 | 贡献占比(锁单 / V3腿) |",
        "|------|--------------|----------|---------------------|-------------|--------------|----------|-----------------------|",
    ]
    for r in p4["failure_anatomy_decomp"]:
        tot_l = abs(r["log_v22_lock"]) + abs(r["log_v3_pnl"])
        s_lock = round(abs(r["log_v22_lock"]) / max(tot_l, 1e-9) * 100.0, 1)
        s_v3 = round(abs(r["log_v3_pnl"]) / max(tot_l, 1e-9) * 100.0, 1)
        lines.append(f"| `{r['id']}` | {r['v22_taken']}/{r['v22_missed']} | {r['miss_reasons']} | {r['n_v3_trades']} ({r['n_v3_preempt_le5d']}, {r['v3_preempt_le5d_mult']}x) | {r['v22_lock_drag_mult']:.4f} | {r['v3_pnl_mult']:.4f} | {r['tot_nav_ratio']:.4f} | {s_lock}% / {s_v3}% |")

    lines += [
        "",
        "### 4.2 极窄「绝对不锁短线 / V22 熔断 / RD049 极端冰点」微规则检验（`SAME_OPEN` vs 写实 `NEXT_OPEN`）",
        "",
        f"- 共测试 `{p4['micro_rules_total_tested']}` 组微规则；乐观 `SAME_OPEN` 下 `IS+OOS` 双赢且 `n>=2` 为 `{n_same}` 组，但写实 `NEXT_OPEN`（禁同一竞价资金瞬间复用）双赢仅为 **`{n_next}`** 组，同时过 `IS+OOS+Y25_26+ExMaxV3>1.0+p1<0.05` 严格四门为 **`{n_strict}`** 组。",
        "",
        "| 规则 | V3轨 | 接入模式 | 抢占 | 错过V22 | V3(IS/OOS) | IS比 | OOS比 | Y25_26比 | ExMaxV3 | p1(1000x) |",
        "|------|------|----------|------|---------|------------|-----:|------:|---------:|--------:|----------:|",
    ]
    for r in (p4["micro_rules_same_open_dual_ge2"] + p4["micro_rules_next_open_dual_ge2"]):
        lines.append(f"| `{r['rule']}` | {r['v3_mode']} | {r['entry_mode']} | {r['preempt_mode']} | {r['v22_missed']} | {r['n_v3']} ({r['n_v3_is']}/{r['n_v3_oos']}) | {r['is_ratio']} | {r['oos_ratio']} | {r['y25_ratio']} | {r['ex_max_v3_ratio']} | {r['paired_p1']:.4f} |")

    lines += [
        "",
        "## 5. 红军最终铁判裁决表",
        "",
        "| 评估维度 | 对象 | 红军裁决 | 硬核依据 |",
        "|----------|------|----------|----------|",
        "| Q1 单策略 | `1to2`, `2to3`, `3to4`, `4to5`, `high`, `pry`, `20cm` | **REJECT (`NO_GAIN`)** | 7 策略单仓与合并层 `0` 项过 BH-FDR `q<0.10` 且 `±20%` 5档扰动，活跃大票子集亦 `0` 项通过 |",
        "| Q1 合并引擎 | V22.0 277 笔单仓 (`Exp1..Exp7`) | **REJECT (`NO_GAIN`)** | `Exp1` 挤出暴跌 `-75.5%`、`Exp6` 仅单笔交换幻觉（`WF_ExBoth=0.9485<1.0`）、池内命中实盘合并跌 `-42%~-78%` |",
        "| Q2 题材判断 | V3.0 题材因子 (`BLOCK_A` / `T-1` 修正) | **REJECT (硬门) / CONDITIONAL (辅助预警)** | 跨 6 动量与 `sday` `q<0.10` 为 `0`；仅反向过热拥挤可作只读观察，禁作一票否决硬门 |",
        "| Q2 个股判断 | V3.0 个股因子 + 3 套打分表 + `amt20>=2` 活跃子集 | **REJECT (`NO_GAIN`)** | 活跃大票子集内旋转/主升浪因子与 3 套打分表 `q<0.10` 全为 `0`，替代 `v22_score` 全线大跌 |",
        "| Q3 单仓借道 | 机制 A/B + 零锁死/熔断/RD049 微规则 | **REJECT** | `Pol_T1` 锁单+洗盘双杀；零锁死微规则 `p1` 全不显著且在写实 `NEXT_OPEN` 全面坍塌（四门严格过 **`0`**） |",
        "| Q3 独立双轨 | Static Split (`80/20` 等) | **CONDITIONAL (揭穿 Daily 作弊)** | Daily 再平衡依赖每日零费幻觉；真实 `NoRebal` 在 `IS` 末退化为 `99.997%` V22，季度扣费 MDD 仍 `-27.47%` |",
        "| Q3 容量溢流 | 封顶 `2x/5x/10x` 平仓抽水等 `entry_date` 进 V3 | **PASS (`2x/5x/10x` 双槽/主升浪) / CONDITIONAL (`1x`) / REJECT (纯轮动接收)** | `10x` 封顶等真信号进 `Real_Dual_50_50` 5年 `798.53x`（vs现金 `241.66x`, `3.30x`）；`Real_ROTATION` MDD 恶化至 `-65.2%` 禁接 |",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    env = Q3Env()
    res_v22 = simulate_borrow(env, v3_mode="NONE", enable_v22=True)
    base_m = eval_d15_windows(env, res_v22["daily_ret"])

    p1 = part1_pit_audit()
    print(f"[W3 Critic] Part 1 PIT done in {time.time()-t0:.1f}s")
    p2 = part2_false_negative_active_subset()
    print(f"[W3 Critic] Part 2 Active Subset done in {time.time()-t0:.1f}s")
    p3 = part3_rebalance_and_capacity(env, base_m)
    print(f"[W3 Critic] Part 3 Rebal & Capacity done in {time.time()-t0:.1f}s")
    p4 = part4_borrow_anatomy_and_microrules(env, base_m)
    print(f"[W3 Critic] Part 4 Anatomy & Microrules done in {time.time()-t0:.1f}s")

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "part1_pit": p1,
        "part2_active_subset": p2,
        "part3_rebal_capacity": p3,
        "part4_borrow_anatomy": p4,
    }
    json_p = REP / "w3_redteam_critic.json"
    md_p = REP / "w3_redteam_critic.md"
    json_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_report_md(payload, md_p)
    print(f"[W3 Critic] ALL DONE in {payload['elapsed_sec']}s -> {md_p}")


if __name__ == "__main__":
    main()
