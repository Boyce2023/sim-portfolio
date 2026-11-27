#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD050 Step 4B: True Pre-Selection Mode 2 (Intra-Strategy & Cross-Strategy Collision Re-Ranking)
+ Threshold Plateau Check (0.8%, 1.0%, 1.2%, 1.5%) + Trade-by-Trade Diff Forensics.
Zero yfinance (D12). Peak RSS < 2.2 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import resource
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

for p in (RD038, RD049, WAVE1, OUT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import step4_portfolio_wf_and_truncation as s4


def apply_true_mode2_intra_rerank(cache: dict, cfg: dict, etf_lu: dict, mode: str) -> dict:
    """
    Modify scores ONLY within the same tier (never crossing S/A/pass thresholds!) BEFORE
    sim_strategy picks the single daily winner per strategy, so intra-strategy same-day
    collisions truly re-rank by ETF auction!
    """
    c2 = s4.clone_cache(cache)

    def _tie_delta(st: str, bd: str, c6: str) -> float:
        f = etf_lu.get((st, bd, c6), {})
        ho = f.get("hyped_etf_open", np.nan)
        po = f.get("primary_etf_open", np.nan)
        if mode == "M2_True_Intra_HypedDesc":
            val = float(ho) if np.isfinite(ho) else -0.05
            # Map [-0.10, +0.10] -> [0.00, 0.08] (tiny enough to never cross integer threshold, note 1to2 rounds to 0.1!)
            return (val + 0.10) * 0.4
        elif mode == "M2_True_Intra_PrimaryDesc":
            val = float(po) if np.isfinite(po) else -0.05
            return (val + 0.10) * 0.4
        elif mode == "M2_True_Intra_SweetSpot":
            val = -abs(float(ho)) if np.isfinite(ho) else -0.05
            return (val + 0.10) * 0.4
        elif mode == "M2_True_Intra_ExactTieOnly":
            val = float(ho) if np.isfinite(ho) else -0.05
            return (val + 0.10) * 0.004
        return 0.0

    for st in ("3to4", "2to3", "high", "pry", "1to2", "20cm"):
        df = c2["pools_ext"][st]
        bds = df["buy_date"].astype(str).str[:10].tolist()
        c6s = df["code"].astype(str).str.zfill(6).tolist()
        if st == "20cm":
            sc = c2["sc20_aligned"]["stack_c50_avg"] if cfg.get("s20") != "base_76" else df["orig_score"].to_numpy(float)
            thr = 80.0 if cfg.get("s20") != "base_76" else 76.0
        else:
            vkey = {"3to4": cfg.get("s34", "base"), "2to3": cfg.get("s23", "base"), "high": cfg.get("shi", "base"), "pry": cfg.get("spr", "base"), "1to2": cfg.get("s12", "base")}[st]
            sc = df["orig_score"].to_numpy(float) if vkey == "base" else c2["other5_variants"][st][vkey]["score"]
            thr = {"3to4": 90.0, "high": 88.0, "pry": 165.0, "2to3": 90.0, "1to2": 300.0}[st]

        # Only adjust within-band scores when `mode` is NOT ExactTieOnly:
        # For Intra_* modes: preserve integer tier thresholds (e.g. >=90, >=96, >=102, >=165, >=175, >=82)
        # by adding strictly < 0.09 inside [floor(sc), floor(sc)+0.09] or within exact same tier!
        new_sc = sc.copy()
        for i in range(len(df)):
            if not (df.iloc[i]["can_buy_hygiene"] and sc[i] >= thr):
                continue
            d = _tie_delta(st, bds[i], c6s[i])
            if mode == "M2_True_Intra_ExactTieOnly":
                new_sc[i] = sc[i] + d  # breaks exact ties ONLY (diff < 0.001)
            else:
                # Preserve tier boundaries while giving ETF priority over 1-3pt raw score noise within same tier:
                # Set fractional tier base + ETF delta inside [tier_floor, tier_ceil)
                if st == "1to2":
                    # 1to2 rounds to 0.1 in _rd038_engine; keep >=340 vs <340 intact
                    band_base = 340.0 if sc[i] >= 340.0 else 300.0
                    new_sc[i] = band_base + round(d * 10.0, 1)  # 0.0..0.8 inside same tier
                elif st in ("3to4", "2to3"):
                    s_cut = 102.0 if st == "3to4" else 96.0
                    band_base = s_cut if sc[i] >= s_cut else 90.0
                    new_sc[i] = band_base + d
                elif st == "pry":
                    band_base = 175.0 if sc[i] >= 175.0 else 165.0
                    new_sc[i] = band_base + d
                elif st == "high":
                    band_base = 96.0 if sc[i] >= 96.0 else 88.0
                    new_sc[i] = band_base + d
                elif st == "20cm":
                    band_base = 82.0 if sc[i] >= 82.0 else thr
                    new_sc[i] = band_base + d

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


def apply_3to4_plateau(cache: dict, etf_lu: dict, cut: float) -> dict:
    c2 = s4.clone_cache(cache)
    for key_df in ("pools_ext",):
        df = c2["pools_ext"]["3to4"]
        bds = df["buy_date"].astype(str).str[:10].tolist()
        c6s = df["code"].astype(str).str.zfill(6).tolist()
        bad = np.zeros(len(df), dtype=bool)
        for i in range(len(df)):
            ho = etf_lu.get(("3to4", bds[i], c6s[i]), {}).get("hyped_etf_open", np.nan)
            if np.isfinite(ho) and (ho < -cut or ho >= cut):
                bad[i] = True
        df["can_buy_hygiene"] = df["can_buy_hygiene"].to_numpy(bool) & (~bad)
    ut = c2["ut_full_raw"]
    if not ut.empty:
        keep_u = np.ones(len(ut), dtype=bool)
        for i, r in enumerate(ut.itertuples(index=False)):
            if r.strategy == "3to4":
                ho = etf_lu.get(("3to4", str(r.buy_date)[:10], str(r.code).zfill(6)), {}).get("hyped_etf_open", np.nan)
                if np.isfinite(ho) and (ho < -cut or ho >= cut):
                    keep_u[i] = False
        c2["ut_full_raw"] = ut[keep_u].copy().reset_index(drop=True)
    return c2


def main():
    t0 = time.time()
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg).set_index("trade_date")
    etf_df = pd.read_parquet(f"{OUT_DIR}/pools_with_etf_features.parquet")
    etf_lu = s4.build_etf_lookup(etf_df)

    # 1. Count actual intra-strategy same-day collisions among passing candidates
    print("=== Intra-Strategy Passing Collision Days ===")
    for st in ("3to4", "2to3", "1to2", "pry", "20cm", "high"):
        d = cache["pools_ext"][st]
        thr = {"3to4": 90.0, "high": 88.0, "pry": 165.0, "2to3": 90.0, "1to2": 300.0, "20cm": 76.0}[st]
        sub = d[d["can_buy_hygiene"] & (d["orig_score"] >= thr)]
        vc = sub.groupby("buy_date").size()
        print(f"  {st:5s}: pass_cands={len(sub):4d}, days={len(vc):4d}, collision_days(>=2)={int((vc>=2).sum()):3d}")

    # 2. Run True Mode 2 across V20, V21, V22 + 3to4 Threshold Plateau (0.8%, 1.0%, 1.2%, 1.5%)
    rows = []
    for bname, cfg, use_v22 in [("V20", cm49.CFG_V20, False), ("V21", cm49.CFG_V21, False), ("V22", cm49.CFG_V21, True)]:
        base_c = cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True) if use_v22 else s4.clone_cache(cache)
        sim_base = eng.run_bundle_sim(base_c, cfg, fee_mode="030")
        ref5, refwf = sim_base["dr_5y"], sim_base["dr_wf"]

        ev_b = s4.eval_full("BASE", bname, sim_base, cache, None, None, perm_n=0)
        rows.append(ev_b)

        for m2_name in ("M2_True_Intra_ExactTieOnly", "M2_True_Intra_HypedDesc", "M2_True_Intra_PrimaryDesc", "M2_True_Intra_SweetSpot"):
            c_m2 = apply_true_mode2_intra_rerank(base_c, cfg, etf_lu, m2_name)
            sim_m2 = eng.run_bundle_sim(c_m2, cfg, fee_mode="030")
            rows.append(s4.eval_full(m2_name, bname, sim_m2, cache, ref5, refwf, perm_n=0))

        for cut in (0.008, 0.010, 0.012, 0.015):
            c_pl = apply_3to4_plateau(base_c, etf_lu, cut)
            sim_pl = eng.run_bundle_sim(c_pl, cfg, fee_mode="030")
            rows.append(s4.eval_full(f"Plateau_3to4_cut_{cut*100:.1f}pct", bname, sim_pl, cache, ref5, refwf, perm_n=0))

    flat = []
    for ev in rows:
        w5, wi, wo, w26 = ev["windows"]["FULL_5Y"], ev["windows"]["IS_le24"], ev["windows"]["OOS_2526"], ev["windows"]["Y2026"]
        flat.append({
            "sys": ev["base_sys"], "variant": ev["variant"],
            "n": w5["n"], "wr": w5["wr_pct"], "nav_5y": round(w5["nav"] / 1e6, 2),
            "ex5_5y": round(w5["ex_top5_nav"] / 1e6, 2), "mdd_5y": w5["daily_mdd_pct"], "sh_5y": w5["daily_sharpe"],
            "is_nav": round(wi["nav"], 1), "oos_nav": round(wo["nav"], 1), "oos_mdd": wo["daily_mdd_pct"], "oos_sh": wo["daily_sharpe"],
            "y26_nav": round(w26["nav"], 2), "t_wf": ev["vs_base_wf"]["paired_t"], "p_wf": ev["vs_base_wf"]["paired_p_2sided"],
            "diff_d_wf": ev["vs_base_wf"]["n_diff_days"], "t_oos": ev["vs_base_oos2526"]["paired_t"],
        })
    fdf = pd.DataFrame(flat)
    fdf.to_csv(f"{OUT_DIR}/rd050_mode2_and_plateau.csv", index=False, encoding="utf-8-sig")
    print("\n=== True Mode 2 & 3to4 Threshold Plateau (NAV in Millions for 5Y) ===")
    print(fdf.to_string(index=False))

    # 3. Print exact trade-by-trade diffs for V22 M1_3to4_HypedTails vs V22 BASE
    b22 = cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True)
    s22_base = eng.run_bundle_sim(b22, cm49.CFG_V21, fee_mode="030")["trades_df"]
    s22_m1 = eng.run_bundle_sim(apply_3to4_plateau(b22, etf_lu, 0.010), cm49.CFG_V21, fee_mode="030")["trades_df"]
    kb = {(r.buy_date, r.code, r.strategy): r for r in s22_base.itertuples(index=False)}
    km = {(r.buy_date, r.code, r.strategy): r for r in s22_m1.itertuples(index=False)}
    print("\n=== V22 M1_3to4_HypedTails Removed vs Added Trades ===")
    print("REMOVED from V22 BASE:")
    for k in sorted(set(kb) - set(km)):
        r = kb[k]
        ho = etf_lu.get((r.strategy, r.buy_date, r.code), {}).get("hyped_etf_open", np.nan)
        print(f"  - {r.buy_date} {r.code} {r.name:6s} {r.strategy:4s} ret={r.net_ret*100:+6.2f}% hyped_open={ho*100 if np.isfinite(ho) else np.nan:+5.2f}%")
    print("ADDED in V22 M1_3to4_HypedTails:")
    for k in sorted(set(km) - set(kb)):
        r = km[k]
        ho = etf_lu.get((r.strategy, r.buy_date, r.code), {}).get("hyped_etf_open", np.nan)
        print(f"  + {r.buy_date} {r.code} {r.name:6s} {r.strategy:4s} ret={r.net_ret*100:+6.2f}% hyped_open={ho*100 if np.isfinite(ho) else np.nan:+5.2f}%")
    print(f"[Step4B DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
