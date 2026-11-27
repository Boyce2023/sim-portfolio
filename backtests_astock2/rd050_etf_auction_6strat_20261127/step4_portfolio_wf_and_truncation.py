#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD050 Step 4: V20 / V21 / V22 Portfolio Integration + Expanding WF (exit_date < t) + 2024-12-31 Physical Truncation Proof.
Modes tested on V20 (CFG_V20), V21 (CFG_V21), and V22 (RD049 2D State Machine S3_RD049_Tier_Full):
  - Mode 1: Tail / Divergence Filtering Gates (M1_3to4_HypedTails, M1_3to4_PrimaryTails, M1_20cm_HypedHigh08, M1_Pry_HypedWeak05, Combos)
  - Mode 2: Same-Day Collision Re-Ranking / Tie-Breaking (within identical phase & prio, zero dropped trades)
  - Mode 3: Strict Causal Expanding Walk-Forward (exit_date < t) Scorecard Factor & Adaptive Filter
  - Full D15 4-must-check scorecard across FULL_5Y, IS_le24, OOS_2526, WF_2326, Y2025_2026, Y2026 + ex_top5 + daily MTM Sharpe + excess CSI300 + paired-t + 1000x perm
  - End-to-End Physical 2024-12-31 Truncation Zero-Leakage Proof (max_abs_diff == 0.0)
Zero yfinance (D12). Peak RSS < 2.2 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import math
import pickle
import resource
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd050_etf_auction_6strat_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"

for p in (RD038, RD049, WAVE1):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import _wf_sim_and_metrics as wfm
import step4_mod_rules_and_sim as m1

EVAL_WINS = [
    ("FULL_5Y", "2021-11-16", eng.WF_END),
    ("IS_le24", "2021-11-16", "2024-12-31"),
    ("OOS_2526", "2025-01-01", eng.WF_END),
    ("WF_2326", eng.WF_START, eng.WF_END),
    ("Y2025_2026", "2025-01-01", eng.WF_END),
    ("Y2026", "2026-01-01", eng.WF_END),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def clone_cache(cache: dict) -> dict:
    c2 = {**cache}
    c2["pools_ext"] = {k: v.copy() for k, v in cache["pools_ext"].items()}
    c2["ut_full_raw"] = cache["ut_full_raw"].copy()
    c2["sc20_aligned"] = {k: v.copy() for k, v in cache["sc20_aligned"].items()}
    c2["other5_variants"] = {
        st: {vk: {"score": vv["score"].copy(), "mask": (vv["mask"].copy() if vv["mask"] is not None else None)} for vk, vv in vmap.items()}
        for st, vmap in cache["other5_variants"].items()
    }
    return c2


def build_etf_lookup(etf_df: pd.DataFrame) -> dict:
    cols = ["primary_etf_open", "primary_etf_open_ex1000", "hyped_etf_open", "hyped_etf_open_ex1000", "piggyback_max_open", "csi1000_etf_open"]
    lu = {}
    for r in etf_df[["strategy", "buy_date", "code"] + cols].itertuples(index=False):
        lu[(r.strategy, str(r.buy_date)[:10], str(r.code).zfill(6))] = {c: getattr(r, c) for c in cols}
    return lu


def attach_etf_cols_to_df(df: pd.DataFrame, st: str, etf_lu: dict) -> pd.DataFrame:
    out = df.copy()
    bds = out["buy_date"].astype(str).str[:10].tolist()
    c6s = out["code"].astype(str).str.zfill(6).tolist()
    cols = ["primary_etf_open", "primary_etf_open_ex1000", "hyped_etf_open", "hyped_etf_open_ex1000", "piggyback_max_open", "csi1000_etf_open"]
    for col in cols:
        out[col] = [etf_lu.get((st, b, c), {}).get(col, np.nan) for b, c in zip(bds, c6s)]
    return out


def apply_mode1_filter(cache: dict, etf_lu: dict, rule: str) -> dict:
    c2 = clone_cache(cache)

    def bad_mask(st: str, bds: list[str], c6s: list[str]) -> np.ndarray:
        n = len(bds)
        bad = np.zeros(n, dtype=bool)
        for i in range(n):
            f = etf_lu.get((st, bds[i], c6s[i]))
            if not f:
                continue
            ho = f["hyped_etf_open"]
            po = f["primary_etf_open"]
            c1 = f["csi1000_etf_open"]
            if rule in ("M1_3to4_HypedTails", "M1_Combo_34Tails_20cmHigh08", "M1_Combo_All3") and st == "3to4":
                if np.isfinite(ho) and (ho < -0.010 or ho >= 0.010):
                    bad[i] = True
            if rule == "M1_3to4_PrimaryTails" and st == "3to4":
                if np.isfinite(po) and (po < -0.010 or po >= 0.010):
                    bad[i] = True
            if rule in ("M1_20cm_HypedHigh08", "M1_Combo_34Tails_20cmHigh08", "M1_Combo_All3") and st == "20cm":
                if np.isfinite(ho) and ho >= 0.008:
                    bad[i] = True
            if rule in ("M1_Pry_HypedWeak05", "M1_Combo_All3") and st == "pry":
                if np.isfinite(ho) and ho < -0.005:
                    bad[i] = True
            if rule == "M1_Pry_Csi1000Weak05" and st == "pry":
                if np.isfinite(c1) and c1 < -0.005:
                    bad[i] = True
        return bad

    for st, df_st in c2["pools_ext"].items():
        bds = df_st["buy_date"].astype(str).str[:10].tolist()
        c6s = df_st["code"].astype(str).str.zfill(6).tolist()
        bad = bad_mask(st, bds, c6s)
        df_st["can_buy_hygiene"] = df_st["can_buy_hygiene"].to_numpy(bool) & (~bad)

    # Also filter matching untriggered wait slots consistently (09:25 ETF open known before intraday trigger)
    ut = c2["ut_full_raw"]
    if not ut.empty:
        keep_u = np.ones(len(ut), dtype=bool)
        for st_u in ut["strategy"].unique():
            mu = (ut["strategy"] == st_u).to_numpy(bool)
            bds = ut.loc[mu, "buy_date"].astype(str).str[:10].tolist()
            c6s = ut.loc[mu, "code"].astype(str).str.zfill(6).tolist()
            keep_u[mu] = ~bad_mask(st_u, bds, c6s)
        c2["ut_full_raw"] = ut[keep_u].copy().reset_index(drop=True)
    return c2


def run_mode2_rerank_sim(cache: dict, cfg: dict, etf_lu: dict, rerank_mode: str, fee_mode: str = "030") -> dict:
    """
    Mode 2: Same-day collision tie-breaking / re-ranking within identical (buy_date, phase, prio).
    Preserves exact tiers, thresholds, and candidate counts — ONLY changes who wins a same-tier collision.
    """
    cal_5y = cache["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    pool6, ut_df = eng.build_bundle_pools(cache, cfg, fee_mode=fee_mode)
    df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    df["prio"] = df["tier"].map(m1.S2C_MAP).fillna(999).astype(int)
    df = df[df["prio"] < 999].copy()
    is_s_cond = df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    df["phase"] = np.where((df["buy_hhmm"] == 925) | is_s_cond, 0, 1)

    # Compute collision sort key strictly from T0 09:25 ETF features
    tie_keys = []
    for r in df.itertuples(index=False):
        f = etf_lu.get((r.strategy, str(r.buy_date)[:10], str(r.code).zfill(6)), {})
        ho = f.get("hyped_etf_open", np.nan)
        po = f.get("primary_etf_open", np.nan)
        val_h = float(ho) if np.isfinite(ho) else -9.0
        val_p = float(po) if np.isfinite(po) else -9.0
        if rerank_mode == "M2a_RankHypedDesc":
            tie_keys.append(val_h)
        elif rerank_mode == "M2b_RankPrimaryDesc":
            tie_keys.append(val_p)
        elif rerank_mode == "M2c_RankSweetSpot":
            tie_keys.append(-abs(float(ho)) if np.isfinite(ho) else -9.0)
        elif rerank_mode == "M2d_NearScoreTie2":
            # Bucket score by 2-pt bands so near-ties break by hyped_etf_open
            tie_keys.append(math.floor(float(r.score) / 2.0) * 100.0 + (val_h * 100.0 if np.isfinite(ho) else -50.0))
        else:
            tie_keys.append(float(r.score))

    df["etf_tie_key"] = tie_keys
    if rerank_mode == "M2d_NearScoreTie2":
        sort_cols = ["buy_date", "phase", "prio", "etf_tie_key", "score", "buy_hhmm", "code"]
        asc = [True, True, True, False, False, True, True]
    else:
        sort_cols = ["buy_date", "phase", "prio", "etf_tie_key", "score", "buy_hhmm", "code"]
        asc = [True, True, True, False, False, True, True]

    srt = df.sort_values(sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)
    by_dt = {dt: grp for dt, grp in srt.groupby("buy_date", sort=False)}
    taken, waits = [], []
    cur_ed, cur_eh = "", 0
    for dt in cal_5y:
        grp = by_dt.get(dt)
        if grp is None:
            continue
        for r in grp.itertuples(index=False):
            if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                if r.is_untrig:
                    waits.append({"buy_date": r.buy_date, "wait_strategy": r.strategy, "wait_code": r.code})
                    cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                else:
                    rec = r._asdict()
                    rec["swapped_in"] = False
                    taken.append(rec)
                    cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])
                break

    tr_df = pd.DataFrame(taken)
    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    if not tr_df.empty:
        for r in tr_df.itertuples(index=False):
            segs = getattr(r, "mtm_use", None)
            if segs:
                for ti, mult in segs:
                    if 0 <= int(ti) < T:
                        day_mult[int(ti)] *= float(mult)
    dr_5y = day_mult - 1.0
    wf_off = idx_5y[eng.WF_START]
    dr_wf = dr_5y[wf_off:]
    nav_5y_tr = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    tr_wf = tr_df[tr_df["buy_date"] >= eng.WF_START] if not tr_df.empty else tr_df
    nav_wf_tr = float(np.prod(1.0 + tr_wf["net_ret"].to_numpy(float))) if not tr_wf.empty else 1.0
    return {
        "trades_df": tr_df, "waits": waits, "swaps": [],
        "dr_5y": dr_5y, "dr_wf": dr_wf,
        "mtm_diff_5y": abs(float(np.prod(day_mult)) - nav_5y_tr),
        "mtm_diff_wf": abs(float(np.prod(1.0 + dr_wf)) - nav_wf_tr),
    }


def apply_mode3_expanding_wf(cache: dict, cfg: dict, etf_lu: dict, wf_mode: str) -> dict:
    """
    Mode 3: Strict Causal Expanding Walk-Forward (exit_date < t) ETF Scorecard / Adaptive Gate.
    For t < 2023-01-03, leaves baseline scores/hygiene 100% untouched (zero retrospective leakage).
    For t >= 2023-01-03, fits strictly on settled passing trades (exit_date < t) per strategy.
    """
    c2 = clone_cache(cache)
    for st in ("3to4", "2to3", "high", "pry", "1to2", "20cm"):
        df = c2["pools_ext"][st]
        if st == "20cm":
            base_sc = c2["sc20_aligned"]["stack_c50_avg"].copy() if cfg.get("s20") != "base_76" else df["orig_score"].to_numpy(float).copy()
            thr_pass = 80.0 if cfg.get("s20") != "base_76" else 76.0
        else:
            vkey = {"3to4": cfg.get("s34", "base"), "2to3": cfg.get("s23", "base"), "high": cfg.get("shi", "base"), "pry": cfg.get("spr", "base"), "1to2": cfg.get("s12", "base")}[st]
            if vkey == "base":
                base_sc = df["orig_score"].to_numpy(float).copy()
                base_mask = np.ones(len(df), dtype=bool)
            else:
                base_sc = c2["other5_variants"][st][vkey]["score"].copy()
                bm = c2["other5_variants"][st][vkey]["mask"]
                base_mask = bm.copy() if bm is not None else np.ones(len(df), dtype=bool)
            thr_pass = {"3to4": 90.0, "high": 88.0, "pry": 165.0, "2to3": 90.0, "1to2": 300.0}[st]

        bds = df["buy_date"].astype(str).str[:10].to_numpy()
        eds = df["exit_date"].astype(str).str[:10].to_numpy()
        c6s = df["code"].astype(str).str.zfill(6).to_numpy()
        rets = df["net_ret_030"].to_numpy(float)
        hyg = df["can_buy_hygiene"].to_numpy(bool)
        is_settled_cand = hyg & (base_sc >= thr_pass) & np.isfinite(rets)
        if st != "20cm":
            is_settled_cand &= base_mask

        h_arr = np.array([etf_lu.get((st, bds[i], c6s[i]), {}).get("hyped_etf_open", np.nan) for i in range(len(df))], dtype=float)
        p_arr = np.array([etf_lu.get((st, bds[i], c6s[i]), {}).get("primary_etf_open", np.nan) for i in range(len(df))], dtype=float)

        new_sc = base_sc.copy()
        new_hyg = hyg.copy()

        # Process chronologically by buy_date; only use settled trades with exit_date < cur_bd
        order = np.argsort(bds, kind="mergesort")
        settled_idx = np.where(is_settled_cand)[0]
        # Sort settled candidates by exit_date for O(N) expanding pointer
        s_ord = settled_idx[np.argsort(eds[settled_idx], kind="mergesort")]
        ptr = 0
        hist_h, hist_p, hist_r = [], [], []

        unique_dts = sorted(set(bds[order]))
        for cur_dt in unique_dts:
            while ptr < len(s_ord) and eds[s_ord[ptr]] < cur_dt:
                si = s_ord[ptr]
                hist_h.append(h_arr[si])
                hist_p.append(p_arr[si])
                hist_r.append(rets[si])
                ptr += 1

            if cur_dt < eng.WF_START or len(hist_r) < 20:
                continue

            hh = np.array(hist_h, dtype=float)
            hp = np.array(hist_p, dtype=float)
            hr = np.array(hist_r, dtype=float)

            # Learn strictly from settled trades < cur_dt
            m_h = np.isfinite(hh)
            idx_cur = np.where(bds == cur_dt)[0]

            if wf_mode in ("M3_WF_TailGuard_Filter", "M3_WF_TailGuard_Score8"):
                # Check tail_low (<-1%) and tail_high (>=+1%) vs middle [-1%, +1%)
                mh_ok = hh[m_h]; rh_ok = hr[m_h]
                mid_m = (mh_ok >= -0.010) & (mh_ok < 0.010)
                if mid_m.sum() >= 10:
                    mid_mean = float(rh_ok[mid_m].mean())
                    low_m = mh_ok < -0.010
                    hi_m = mh_ok >= 0.010
                    pen_low = (low_m.sum() >= 5) and (float(rh_ok[low_m].mean()) - mid_mean <= -0.030)
                    pen_hi = (hi_m.sum() >= 5) and (float(rh_ok[hi_m].mean()) - mid_mean <= -0.030)
                    for i in idx_cur:
                        hv = h_arr[i]
                        if not np.isfinite(hv):
                            continue
                        bad_tail = (pen_low and hv < -0.010) or (pen_hi and hv >= 0.010)
                        if bad_tail:
                            if wf_mode == "M3_WF_TailGuard_Filter":
                                new_hyg[i] = False
                            else:
                                new_sc[i] -= 8.0

            elif wf_mode == "M3_WF_LinearScore":
                # Fit Spearman IC on settled hyped_etf_open -> net_ret
                if m_h.sum() >= 25 and np.std(hh[m_h]) > 1e-6:
                    r_ic, p_ic = stats.spearmanr(hh[m_h], hr[m_h])
                    t_ic = float(r_ic * math.sqrt((m_h.sum() - 2) / max(1e-12, 1.0 - r_ic * r_ic))) if np.isfinite(r_ic) else 0.0
                    if abs(t_ic) >= 1.5:
                        mu_h = float(np.mean(hh[m_h]))
                        sd_h = float(np.std(hh[m_h], ddof=1))
                        sign_w = 1.0 if r_ic > 0 else -1.0
                        for i in idx_cur:
                            if np.isfinite(h_arr[i]) and sd_h > 1e-6:
                                z = (h_arr[i] - mu_h) / sd_h
                                new_sc[i] += float(np.clip(sign_w * z * 3.0, -6.0, 6.0))

        df["can_buy_hygiene"] = new_hyg
        if st == "20cm":
            if cfg.get("s20") != "base_76":
                c2["sc20_aligned"]["stack_c50_avg"] = new_sc
            else:
                df["orig_score"] = new_sc
        else:
            vkey = {"3to4": cfg.get("s34", "base"), "2to3": cfg.get("s23", "base"), "high": cfg.get("shi", "base"), "pry": cfg.get("spr", "base"), "1to2": cfg.get("s12", "base")}[st]
            if vkey == "base":
                df["orig_score"] = new_sc
            else:
                c2["other5_variants"][st][vkey]["score"] = new_sc
    return c2


def eval_full(name: str, base_sys: str, sim_res: dict, cache: dict, ref_dr_5y: np.ndarray, ref_dr_wf: np.ndarray, perm_n: int = 1000) -> dict:
    cal_5y = cache["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    bench = cache["bench_5y"]
    csi_5y = bench["csi300_daily_ret"].to_numpy(float)
    ew_5y = bench["alla_ew_daily_ret"].to_numpy(float)
    tr_df = sim_res["trades_df"]
    dr_5y = sim_res["dr_5y"]
    dr_wf = sim_res["dr_wf"]

    wins = {}
    for wn, sdt, edt in EVAL_WINS:
        wins[wn] = wfm._calc_one_window(tr_df, None, dr_5y, cal_5y, idx_5y, csi_5y, ew_5y, sdt, edt)

    perm_wf = {"same_day_p_nav": np.nan, "any_cand_day_p_nav": np.nan}
    if perm_n > 0 and not tr_df.empty:
        tr_wf = tr_df[tr_df["buy_date"] >= eng.WF_START]
        perm_wf = wfm.perm_test_trading_days(tr_wf, cache["master_cand_perm"], eng.WF_START, eng.WF_END, n_perm=perm_n, seed=20261127)

    # Paired t-test vs corresponding baseline on BOTH WF_2326 and OOS_2526
    def _paired(a, b):
        dd = a - b
        nz = np.abs(dd) > 1e-12
        sd = float(np.std(dd, ddof=1))
        T = len(dd)
        t_st = float(np.mean(dd) / (sd / math.sqrt(T))) if sd > 1e-12 else 0.0
        p2 = float(2.0 * stats.t.sf(abs(t_st), df=T - 1)) if sd > 1e-12 else 1.0
        return {"paired_t": round(t_st, 3), "paired_p_2sided": round(p2, 4), "n_diff_days": int(nz.sum())}

    oos_off = next(i for i, d in enumerate(cal_5y) if d >= "2025-01-01")
    paired_wf = _paired(dr_wf, ref_dr_wf) if ref_dr_wf is not None else {"paired_t": 0.0, "paired_p_2sided": 1.0, "n_diff_days": 0}
    paired_oos = _paired(dr_5y[oos_off:], ref_dr_5y[oos_off:]) if ref_dr_5y is not None else {"paired_t": 0.0, "paired_p_2sided": 1.0, "n_diff_days": 0}

    return {
        "base_sys": base_sys, "variant": name,
        "mtm_diff_5y": round(sim_res["mtm_diff_5y"], 9),
        "mtm_diff_wf": round(sim_res["mtm_diff_wf"], 9),
        "n_waits": len(sim_res["waits"]),
        "windows": wins,
        "perm_wf": perm_wf,
        "vs_base_wf": paired_wf,
        "vs_base_oos2526": paired_oos,
    }


def run_truncation_proof(cache: dict, reg: pd.DataFrame, etf_df: pd.DataFrame) -> dict:
    """Physical 2024-12-31 truncation proof across Step 2 features AND Step 4 causal WF + V20/V21/V22 ledgers."""
    cutoff = "2024-12-31"
    print(f"[Truncation Proof] Running Step 2 --cutoff {cutoff} ...")
    subprocess.run([sys.executable, f"{OUT_DIR}/step2_map_stocks_to_etfs.py", "--cutoff", cutoff], check=True)
    etf_tr = pd.read_parquet(f"{OUT_DIR}/pools_with_etf_features_trunc_{cutoff}.parquet")
    etf_full_sub = etf_df[etf_df["buy_date"] <= cutoff].sort_values(["strategy", "buy_date", "code"]).reset_index(drop=True)
    etf_tr_srt = etf_tr.sort_values(["strategy", "buy_date", "code"]).reset_index(drop=True)
    assert len(etf_full_sub) == len(etf_tr_srt), "Row count mismatch in truncation!"

    check_num_cols = [
        "t0_intraday_ret", "t0_high_vs_open", "t0_pct", "csi1000_etf_open",
        "primary_etf_open", "primary_etf_open_ex1000", "hyped_etf_open", "hyped_etf_open_ex1000",
        "all_etf_max_open", "all_etf_mean_open", "piggyback_max_open", "piggyback_mean_open",
    ]
    feat_max_diff = 0.0
    for c in check_num_cols:
        a = etf_full_sub[c].to_numpy(float)
        b = etf_tr_srt[c].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9)))
        feat_max_diff = max(feat_max_diff, float(np.max(d)))
    assert feat_max_diff == 0.0, f"Step 2 feature truncation diff={feat_max_diff}"

    # Truncate cache & reg strictly <= cutoff
    t_cache = {
        "cal_5y": [d for d in cache["cal_5y"] if d <= cutoff],
        "bench_5y": cache["bench_5y"][cache["bench_5y"]["trade_date"] <= cutoff].copy().reset_index(drop=True),
        "pools_ext": {st: df[df["buy_date"] <= cutoff].copy().reset_index(drop=True) for st, df in cache["pools_ext"].items()},
        "ut_full_raw": cache["ut_full_raw"][cache["ut_full_raw"]["buy_date"] <= cutoff].copy().reset_index(drop=True),
        "sc20_aligned": {k: v[(cache["pools_ext"]["20cm"]["buy_date"] <= cutoff).to_numpy(bool)].copy() for k, v in cache["sc20_aligned"].items()},
        "other5_variants": {
            st: {
                vk: {
                    "score": vv["score"][(cache["pools_ext"][st]["buy_date"] <= cutoff).to_numpy(bool)].copy(),
                    "mask": (vv["mask"][(cache["pools_ext"][st]["buy_date"] <= cutoff).to_numpy(bool)].copy() if vv["mask"] is not None else None),
                }
                for vk, vv in vmap.items()
            }
            for st, vmap in cache["other5_variants"].items()
        },
        "b0_lu": {k: v for k, v in cache["b0_lu"].items() if k[2] <= cutoff},
        "swap_close_lu": {k: v for k, v in cache["swap_close_lu"].items() if k[1] <= cutoff},
    }
    reg2_full = cm49.build_2d_states(reg).set_index("trade_date")
    reg2_trunc = cm49.build_2d_states(reg[reg["trade_date"] <= cutoff].copy()).set_index("trade_date")

    lu_full = build_etf_lookup(etf_df)
    lu_trunc = build_etf_lookup(etf_tr_srt)

    proofs = {}
    for bname, cfg, use_v22 in [("V20", cm49.CFG_V20, False), ("V21", cm49.CFG_V21, False), ("V22", cm49.CFG_V21, True)]:
        for vname, kind in [("M1_3to4_HypedTails", "m1"), ("M3_WF_TailGuard_Score8", "m3")]:
            cf_f = cm49.apply_rd049_filter(cache, reg2_full, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True) if use_v22 else clone_cache(cache)
            cf_t = cm49.apply_rd049_filter(t_cache, reg2_trunc, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True) if use_v22 else clone_cache(t_cache)
            if kind == "m1":
                cf_f = apply_mode1_filter(cf_f, lu_full, vname)
                cf_t = apply_mode1_filter(cf_t, lu_trunc, vname)
            else:
                cf_f = apply_mode3_expanding_wf(cf_f, cfg, lu_full, vname)
                cf_t = apply_mode3_expanding_wf(cf_t, cfg, lu_trunc, vname)
            sf = eng.run_bundle_sim(cf_f, cfg, fee_mode="030")
            st = eng.run_bundle_sim(cf_t, cfg, fee_mode="030")
            df_f = sf["trades_df"][sf["trades_df"]["exit_date"] <= cutoff].sort_values(["buy_date", "code"]).reset_index(drop=True)
            df_t = st["trades_df"][st["trades_df"]["exit_date"] <= cutoff].sort_values(["buy_date", "code"]).reset_index(drop=True)
            assert len(df_f) == len(df_t)
            assert list(zip(df_f["buy_date"], df_f["code"], df_f["strategy"])) == list(zip(df_t["buy_date"], df_t["code"], df_t["strategy"]))
            sc_diff = float(np.max(np.abs(df_f["score"].to_numpy(float) - df_t["score"].to_numpy(float))))
            ret_diff = float(np.max(np.abs(df_f["net_ret"].to_numpy(float) - df_t["net_ret"].to_numpy(float))))
            assert sc_diff == 0.0 and ret_diff == 0.0
            proofs[f"{bname}_{vname}"] = {"n_le_cutoff": int(len(df_f)), "max_abs_score_diff": sc_diff, "max_abs_ret_diff": ret_diff}

    return {"cutoff": cutoff, "step2_features_max_abs_diff": feat_max_diff, "ledgers": proofs, "zero_leakage_pass": True}


def main():
    t0 = time.time()
    print("[Step4] Loading RD038 cache, RD049 T-1 regime, and RD050 ETF features...")
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg).set_index("trade_date")
    etf_df = pd.read_parquet(f"{OUT_DIR}/pools_with_etf_features.parquet")
    etf_lu = build_etf_lookup(etf_df)

    # 1. Standalone Strategy Impact Audit (on official passing pool & V21 strategies)
    stand_rows = []
    for st in ("3to4", "20cm", "pry", "2to3", "1to2", "high"):
        df_s = cache["pools_ext"][st].copy()
        df_s = attach_etf_cols_to_df(df_s, st, etf_lu)
        if st == "20cm":
            sc_base = cache["sc20_aligned"]["stack_c50_avg"].copy()
            # Match V20 vs V21 standalone 20cm
            _, sl_b = m1.sim_standalone("20cm", df_s, np.zeros(len(df_s)), cm20_thr=76.0)
        else:
            _, sl_b = eng.cm.sim_strategy(st, df_s, df_s["orig_score"].to_numpy(float), wf_only=False)
        for wn, ws, we in [("FULL_5Y", "2021-11-16", eng.WF_END), ("IS_le24", "2021-11-16", "2024-12-31"), ("OOS_2526", "2025-01-01", eng.WF_END)]:
            sub = sl_b[sl_b["buy_date"].between(ws, we)]
            r = sub["net_ret_030"].to_numpy(float) if "net_ret_030" in sub else sub["net_ret"].to_numpy(float)
            stand_rows.append({"strategy": st, "variant": "BASE", "window": wn, "n": len(r), "wr_pct": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0, "mean_pct": round(float(r.mean() * 100), 2) if len(r) else 0.0, "nav": round(float(np.prod(1.0 + r)), 4) if len(r) else 1.0})

        # Test standalone Mode 1 filter where applicable
        for f_lbl, cond_bad in [
            ("M1_3to4_HypedTails", (st == "3to4") & ((df_s["hyped_etf_open"] < -0.010) | (df_s["hyped_etf_open"] >= 0.010))),
            ("M1_20cm_HypedHigh08", (st == "20cm") & (df_s["hyped_etf_open"] >= 0.008)),
            ("M1_Pry_HypedWeak05", (st == "pry") & (df_s["hyped_etf_open"] < -0.005)),
        ]:
            if not cond_bad.any():
                continue
            df_f = df_s.copy()
            df_f["can_buy_hygiene"] = df_f["can_buy_hygiene"].to_numpy(bool) & (~cond_bad.to_numpy(bool))
            if st == "20cm":
                _, sl_f = m1.sim_standalone("20cm", df_f, np.zeros(len(df_f)), cm20_thr=76.0)
            else:
                _, sl_f = eng.cm.sim_strategy(st, df_f, df_f["orig_score"].to_numpy(float), wf_only=False)
            for wn, ws, we in [("FULL_5Y", "2021-11-16", eng.WF_END), ("IS_le24", "2021-11-16", "2024-12-31"), ("OOS_2526", "2025-01-01", eng.WF_END)]:
                sub = sl_f[sl_f["buy_date"].between(ws, we)]
                r = sub["net_ret_030"].to_numpy(float) if "net_ret_030" in sub else sub["net_ret"].to_numpy(float)
                stand_rows.append({"strategy": st, "variant": f_lbl, "window": wn, "n": len(r), "wr_pct": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0, "mean_pct": round(float(r.mean() * 100), 2) if len(r) else 0.0, "nav": round(float(np.prod(1.0 + r)), 4) if len(r) else 1.0})
    pd.DataFrame(stand_rows).to_csv(f"{OUT_DIR}/rd050_standalone_impact.csv", index=False, encoding="utf-8-sig")

    # 2. Full Portfolio Matrix across V20, V21, V22
    systems = [
        ("V20", cm49.CFG_V20, False),
        ("V21", cm49.CFG_V21, False),
        ("V22", cm49.CFG_V21, True),
    ]
    variants = [
        ("BASE", "base"),
        ("M1_3to4_HypedTails", "m1"),
        ("M1_3to4_PrimaryTails", "m1"),
        ("M1_20cm_HypedHigh08", "m1"),
        ("M1_Pry_HypedWeak05", "m1"),
        ("M1_Pry_Csi1000Weak05", "m1"),
        ("M1_Combo_34Tails_20cmHigh08", "m1"),
        ("M1_Combo_All3", "m1"),
        ("M2a_RankHypedDesc", "m2"),
        ("M2b_RankPrimaryDesc", "m2"),
        ("M2c_RankSweetSpot", "m2"),
        ("M2d_NearScoreTie2", "m2"),
        ("M3_WF_TailGuard_Filter", "m3"),
        ("M3_WF_TailGuard_Score8", "m3"),
        ("M3_WF_LinearScore", "m3"),
    ]

    all_evals = []
    flat_rows = []
    diff_trades_log = []

    for bname, cfg, use_v22 in systems:
        base_c = cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True) if use_v22 else clone_cache(cache)
        sim_base = eng.run_bundle_sim(base_c, cfg, fee_mode="030")
        ref_dr_5y, ref_dr_wf = sim_base["dr_5y"], sim_base["dr_wf"]
        base_tr_set = set(zip(sim_base["trades_df"]["buy_date"], sim_base["trades_df"]["code"], sim_base["trades_df"]["strategy"]))

        for vname, vtype in variants:
            if vtype == "base":
                sim_r = sim_base
                ev = eval_full(vname, bname, sim_r, cache, None, None, perm_n=1000)
            elif vtype == "m1":
                c_mod = apply_mode1_filter(base_c, etf_lu, vname)
                sim_r = eng.run_bundle_sim(c_mod, cfg, fee_mode="030")
                ev = eval_full(vname, bname, sim_r, cache, ref_dr_5y, ref_dr_wf, perm_n=500)
            elif vtype == "m2":
                sim_r = run_mode2_rerank_sim(base_c, cfg, etf_lu, vname, fee_mode="030")
                ev = eval_full(vname, bname, sim_r, cache, ref_dr_5y, ref_dr_wf, perm_n=500)
            else:
                c_mod = apply_mode3_expanding_wf(base_c, cfg, etf_lu, vname)
                sim_r = eng.run_bundle_sim(c_mod, cfg, fee_mode="030")
                ev = eval_full(vname, bname, sim_r, cache, ref_dr_5y, ref_dr_wf, perm_n=500)

            assert sim_r["mtm_diff_5y"] / max(1.0, float(np.prod(1.0 + sim_r["dr_5y"]))) < 1e-10
            all_evals.append(ev)

            # Log trade diffs vs base for key variants
            if vtype != "base":
                cur_tr_set = set(zip(sim_r["trades_df"]["buy_date"], sim_r["trades_df"]["code"], sim_r["trades_df"]["strategy"]))
                if cur_tr_set != base_tr_set:
                    added = sorted(cur_tr_set - base_tr_set)
                    removed = sorted(base_tr_set - cur_tr_set)
                    diff_trades_log.append({
                        "base_sys": bname, "variant": vname,
                        "n_added": len(added), "n_removed": len(removed),
                        "added_sample": added[:5], "removed_sample": removed[:5],
                    })

            row = {
                "base_sys": bname, "variant": vname, "type": vtype,
                "paired_t_wf": ev["vs_base_wf"]["paired_t"],
                "paired_p_wf": ev["vs_base_wf"]["paired_p_2sided"],
                "n_diff_days_wf": ev["vs_base_wf"]["n_diff_days"],
                "paired_t_oos2526": ev["vs_base_oos2526"]["paired_t"],
                "paired_p_oos2526": ev["vs_base_oos2526"]["paired_p_2sided"],
                "n_diff_days_oos": ev["vs_base_oos2526"]["n_diff_days"],
                "perm_p_wf": ev["perm_wf"]["same_day_p_nav"],
            }
            for wn, _ , _ in EVAL_WINS:
                w = ev["windows"][wn]
                for mk in ("n", "wr_pct", "plr", "mean_pct", "nav", "ex_top5_nav", "daily_mdd_pct", "daily_sharpe", "daily_calmar", "excess_csi300_pp"):
                    row[f"{wn}_{mk}"] = w.get(mk, np.nan)
            flat_rows.append(row)

    flat_df = pd.DataFrame(flat_rows)
    flat_df.to_csv(f"{OUT_DIR}/rd050_portfolio_grid.csv", index=False, encoding="utf-8-sig")

    # 3. Physical 2024-12-31 Truncation Zero-Leakage Proof
    trunc_proof = run_truncation_proof(cache, reg, etf_df)

    audit_out = {
        "task": "RD050 Step 4 Portfolio Integration & Truncation Proof",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "trade_diffs_summary": diff_trades_log,
        "truncation_proof_2024_12_31": trunc_proof,
        "evals": all_evals,
    }
    def _san(o):
        if isinstance(o, dict): return {str(k): _san(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [_san(v) for v in o]
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, (np.floating, float)):
            v = float(o)
            return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
        if isinstance(o, (np.bool_, bool)): return bool(o)
        if isinstance(o, np.ndarray): return _san(o.tolist())
        return o

    with open(f"{OUT_DIR}/rd050_step4_audit.json", "w", encoding="utf-8") as f:
        json.dump(_san(audit_out), f, indent=2, ensure_ascii=False)

    # Print concise comparison table
    cols_show = [
        "base_sys", "variant", "FULL_5Y_n", "FULL_5Y_wr_pct", "FULL_5Y_nav", "FULL_5Y_ex_top5_nav", "FULL_5Y_daily_mdd_pct", "FULL_5Y_daily_sharpe",
        "IS_le24_nav", "OOS_2526_n", "OOS_2526_nav", "OOS_2526_daily_mdd_pct", "OOS_2526_daily_sharpe",
        "Y2026_nav", "paired_t_wf", "paired_p_wf", "n_diff_days_wf",
    ]
    print("\n=== [Step4 PORTFOLIO COMPARISON] ===")
    print(flat_df[cols_show].to_string(index=False))
    print("\n=== [Truncation Proof] ===", json.dumps(trunc_proof, ensure_ascii=False))
    print(f"[Step4 DONE in {time.time()-t0:.1f}s | RSS={rss_mb()}MB]")


if __name__ == "__main__":
    main()
