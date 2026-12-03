#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_research_cache.py
Builds compact, strictly PIT, 100% 5m+1m+7F+regime research caches for:
  - full (max_date = 2026-11-16) -> _cache/research_assets_full.pkl
  - trunc2024 (max_date = 2024-12-31) -> _cache/research_assets_trunc2024.pkl
Zero yfinance (D12). Read-only on all SQLite DBs (mode=ro). Zero 2016-2020.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import pickle
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
V231_CACHE = V231_DIR / "_cache"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
TEN_CACHE = TEN_DIR / "_cache"
RD038_DIR = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
P1A_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"
F1_34_DIR = SIM / "backtests_astock/exit_factors_v2_20261118/f1_3to4"
E3_R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"
E3_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
V23_CACHE_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
FG_DIR = SIM / "backtests_astock/v22_fangong_scorecard_20261201"
P3_45_DIR = SIM / "backtests_astock2/p3_deep_100"
RD048_W1A = SIM / "backtests_astock2/rd048_4small_gems_polish_integration_20261126/wave1a_gem1_gem3"
WAVE1_BASE = SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"

for _p in (
    OUT_DIR, V231_DIR, TEN_DIR, RD038_DIR, P3_V22_DIR, P1A_DIR, F1_34_DIR,
    E3_R1_DIR, E3_500_DIR, P3_45_DIR, RD048_W1A,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = E3_R1_DIR / "_cache"
import step0_audit_baseline_and_coverage as s0a  # noqa: E402
import step0_prepare_ten_strategy_assets as s0_ten  # noqa: E402
import step4_v231_fusion_sim as s4_v231  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step2_truncation_proof as v22_trunc  # noqa: E402
import step1_build_exit_pit_db as s1_34  # noqa: E402
import exit_factor_engine as efe  # noqa: E402
from step1_gem1_4to5_polish import build_daily_7factor_hold_map, load_daily_bars_rich  # noqa: E402
from run_dirB_3to4_to_4to5 import compute_4to5_hold_states  # noqa: E402


LOCAL_5M_PRIO = [
    ("v15_complete", SIM / "data/cand_5m_bars_v15_complete.parquet"),
    ("rd039_bs_patch", SIM / "backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet"),
    ("slip_patch", SIM / "output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet"),
    ("gt60_patch", SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet"),
    ("open_miss_bf", SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet"),
    ("rd043_bs", SIM / "backtests_astock2/rd043_tail_rush_arbitrage_20261126/rd043_baostock_5m_exec_sample.parquet"),
    ("v231_bs_backfill", CACHE_DIR / "baostock_5m_v231_backfill.parquet"),
    ("rd052_5m", SIM / "backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet"),
    ("rd053_5m", SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet"),
    ("e3h_r2_5m", SIM / "backtests_astock/rd_human_opt_20261203/e3_human_r2/_cache/e3h_r2_5m_bars_full.parquet"),
    ("e3_r10_5m", SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec/_cache/r10_5m_bars_full.parquet"),
    ("e2_r2_5m", SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2/_cache/r2_trades_5m.parquet"),
]


def load_volume_prioritized_5m1m(
    needed_codes: set[str], raw_open_map: dict[tuple[str, str], float], max_dt: str
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], np.ndarray], dict[str, int]]:
    """Load 5m bars strictly <= max_dt, replacing zero-volume entries whenever volume > 0 source exists."""
    b5m: dict[tuple[str, str], np.ndarray] = {}
    b1m: dict[tuple[str, str], np.ndarray] = {}
    src_counts: dict[str, int] = {}

    def _add(dst: dict, c6: str, dt: str, arr: np.ndarray) -> bool:
        if dt > max_dt or arr is None or len(arr) == 0:
            return False
        k = (c6, dt)
        cur = dst.get(k)
        new_vol = float(np.sum(arr[:, 5]))
        if cur is not None:
            cur_vol = float(np.sum(cur[:, 5]))
            if cur_vol > 0.0 or new_vol <= 0.0:
                return False
        o_day = raw_open_map.get(k)
        o_5m = float(arr[0, 1])
        if o_day and o_day > 0 and o_5m > 0 and abs(o_5m / o_day - 1.0) > 0.02:
            scale = o_day / o_5m
            arr = arr.copy()
            arr[:, 1:5] *= scale
            arr[:, 6] *= scale
        dst[k] = arr
        return True

    for tag, fpath in LOCAL_5M_PRIO:
        if not fpath.exists():
            continue
        pf_cols = set(ds.dataset(fpath).schema.names)
        c_col = "c6" if "c6" in pf_cols else ("code" if "code" in pf_cols else None)
        d_col = "date" if "date" in pf_cols else ("dt" if "dt" in pf_cols else None)
        h_col = "hhmm_int" if "hhmm_int" in pf_cols else ("hhmm" if "hhmm" in pf_cols else None)
        if not (c_col and d_col and h_col and {"open", "high", "low", "close"}.issubset(pf_cols)):
            continue
        req = [c_col, d_col, h_col, "open", "high", "low", "close"]
        if "volume" in pf_cols:
            req.append("volume")
        if "amount" in pf_cols:
            req.append("amount")
        df = pd.read_parquet(fpath, columns=req)
        df["_c6"] = df[c_col].astype(str).str[:6].str.zfill(6)
        df = df[df["_c6"].isin(needed_codes)].copy()
        if df.empty:
            src_counts[tag] = 0
            continue
        df["_dt"] = df[d_col].astype(str).str[:10]
        df = df[df["_dt"] <= max_dt].copy()
        if df.empty:
            src_counts[tag] = 0
            continue
        if df[h_col].dtype == object:
            df["_hh"] = df[h_col].astype(str).str.replace(":", "").str[:4].astype(int)
        else:
            df["_hh"] = df[h_col].astype(int)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        if "amount" not in df.columns:
            df["amount"] = 0.0
        df = df.sort_values(["_c6", "_dt", "_hh"])
        added = 0
        for (c6, dt), grp in df.groupby(["_c6", "_dt"], sort=False):
            arr = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
            if _add(b5m, c6, dt, arr):
                added += 1
        src_counts[tag] = added

    sub2_p = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/sub2_5m_bars_cache.pkl"
    if sub2_p.exists():
        sub2 = pickle.load(open(sub2_p, "rb"))
        added = 0
        for k, v in sub2.items():
            c6, dt = str(k[0]).zfill(6), str(k[2])[:10]
            if dt <= max_dt and c6 in needed_codes and isinstance(v, pd.DataFrame) and not v.empty:
                sub = v[v["date"] == dt] if "date" in v.columns else v
                if not sub.empty:
                    hh = sub["hhmm"].astype(str).str.replace(":", "").astype(int).to_numpy(dtype=np.float64)
                    arr = np.column_stack([
                        hh, sub["open"].to_numpy(float), sub["high"].to_numpy(float),
                        sub["low"].to_numpy(float), sub["close"].to_numpy(float),
                        sub["volume"].to_numpy(float), sub["amount"].to_numpy(float),
                    ])
                    if _add(b5m, c6, dt, arr):
                        added += 1
        src_counts["sub2_pkl"] = added

    p1m = SIM / "data/qmt_1y_1m_bars_202512_202611.parquet"
    if p1m.exists() and max_dt >= "2025-12-04":
        df1 = pd.read_parquet(p1m, columns=["c6", "dt", "hhmm", "open", "high", "low", "close", "volume", "amount"])
        df1["c6"] = df1["c6"].astype(str).str[:6].str.zfill(6)
        df1["_dt"] = df1["dt"].astype(str).str[:10]
        df1 = df1[df1["c6"].isin(needed_codes) & (df1["_dt"] <= max_dt)].sort_values(["c6", "_dt", "hhmm"])
        for (c6, dt), grp in df1.groupby(["c6", "_dt"], sort=False):
            arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
            _add(b1m, c6, dt, arr)

    return b5m, b1m, src_counts


def build_cache(is_trunc: bool) -> Path:
    t0 = time.time()
    max_dt = "2024-12-31" if is_trunc else "2026-11-16"
    end_loader = "2024-12-31" if is_trunc else "2026-12-01"
    tag = "trunc2024" if is_trunc else "full"
    out_path = CACHE_DIR / f"research_assets_{tag}.pkl"
    print(f"\n[Step 1 Cache Builder mode={tag}, max_dt={max_dt}] Starting...", flush=True)

    d_full = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff=end_loader, use_cache=True)
    rd38_full = pickle.load(open(RD038_DIR / "_cache/rd038_master_cache.pkl", "rb"))

    if is_trunc:
        v23_base = pickle.load(open(TEN_CACHE / "v23_pools_trunc2024.pkl", "rb"))
        px_base = pickle.load(open(TEN_CACHE / "px_compact_trunc2024.pkl", "rb"))
        feat_dict = pickle.load(open(V231_CACHE / "pit_features_trunc2024.pkl", "rb"))
        reg_trunc = v22_trunc.s0.build_regime_table(end_cutoff=max_dt)
        reg_idx = v22.cm49.build_2d_states(reg_trunc, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
        rd38_use = v22_trunc.build_trunc_master_cache(rd38_full)
        dirA_raw = v22_trunc.build_trunc_dira_raw(rd38_use["cal_5y"])
        raw45 = pickle.load(open(P3_V22_DIR / "_cache/v22_dirb_ledgers_trunc2024.pkl", "rb"))["ledgers"]["SJ114_7f_DtDefer"]["raw"]
    else:
        v23_base = pickle.load(open(TEN_CACHE / "v23_pools_full.pkl", "rb"))
        px_base = pickle.load(open(TEN_CACHE / "px_compact_full.pkl", "rb"))
        feat_dict = pickle.load(open(V231_CACHE / "pit_features_full.pkl", "rb"))
        reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
        reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
        rd38_use = rd38_full
        dirA_raw = pd.read_parquet(P1A_DIR / "dirA_pass_Risk7D2_Tight80_raw.parquet")
        raw45 = pickle.load(open(P3_V22_DIR / "_cache/v22_dirb_ledgers_full.pkl", "rb"))["ledgers"]["SJ114_7f_DtDefer"]["raw"]

    del rd38_full
    c_v22 = v22.apply_v22_modifications(rd38_use, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)

    cal_5y = v23_base["cal_5y"]
    bench5 = pd.read_parquet(V23_CACHE_DIR / "cal_benchmarks.parquet")
    bench5 = bench5[bench5["date"].astype(str).str[:10] <= max_dt].reset_index(drop=True)
    c300_ret = bench5["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    c1k_ret = bench5["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64)

    extra_codes = (
        set(px_base["codes"])
        | set(feat_dict["fangong"]["c6"])
        | set(feat_dict["20cm"]["c6"])
        | set(feat_dict["high"]["c6"])
        | set(feat_dict["ut_high"]["c6"])
        | set(raw45["code"].astype(str).str.zfill(6))
    )
    for st in ("3to4", "2to3", "1to2", "pry", "20cm", "high"):
        extra_codes |= set(c_v22["pools_ext"][st]["code"].astype(str).str.zfill(6))
    px = s0_ten._build_compact_px(d_full, extra_codes, "2020-08-24", end_loader)

    vp_v231 = s4_v231.build_modified_v23_pools(
        v23_base, rd38_use, feat_dict, d_full,
        mode_20="filter_puresort", mode_hi="dual_m1bonus", use_fg_5f=True,
        fees=("030", "050", "080"),
    )

    # Extract ALL eligible raw candidate pools matching V23.1 rules exactly
    elig_pools: dict[str, pd.DataFrame] = {}
    for st, vkey, thr_v in [("3to4", "m4_4way_bl15", 90.0), ("2to3", "m2_pair_cold45_d15", 90.0), ("1to2", None, 295.0), ("pry", "m1_skip_cold50", 165.0)]:
        df = c_v22["pools_ext"][st].copy()
        vc = c_v22["other5_variants"][st].get(vkey) if vkey else None
        if vc is not None:
            sc, mk = vc["score"], vc["mask"]
        else:
            sc, mk = df["orig_score"].to_numpy(float), None
        # Also mark exact official sim_strategy pass vs raw >= threshold
        elig_m = df["can_buy_hygiene"].fillna(True).to_numpy(bool) & np.isfinite(sc) & (sc >= thr_v) & (mk if mk is not None else True)
        if st == "1to2":
            # In V23.1 CFG_V21, 1to2 uses sim_strategy thresholds (304.8 / 329.8 / 295 V19)
            _, sl12 = v22.eng.cm.sim_strategy("1to2", df, sc, wf_only=False)
            taken_12 = set(zip(sl12["buy_date"].astype(str).str[:10], sl12["code"].astype(str).str.zfill(6)))
            elig_m = elig_m & ((df["orig_pass"].astype(int) == 1) | df.apply(lambda r: (str(r["buy_date"])[:10], str(r["code"]).zfill(6)) in taken_12, axis=1).to_numpy(bool))
        sub = df[elig_m & df["buy_date"].between(cal_5y[0], cal_5y[-1])].copy()
        sub["c6"] = sub["code"].astype(str).str.zfill(6)
        sub["score_v231"] = sc[elig_m & df["buy_date"].between(cal_5y[0], cal_5y[-1])]
        elig_pools[st] = sub.reset_index(drop=True)

    # 20cm V23.1 eligible
    df20 = rd38_use["pools_ext"]["20cm"].copy()
    df20["c6"] = df20["code"].astype(str).str.zfill(6)
    df20["stack_c50"] = rd38_use["sc20_aligned"]["stack_c50_avg"]
    m20 = df20[["buy_date", "c6"]].merge(feat_dict["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    sc20_b = np.where(df20["buy_date"] < "2023-01-03", df20["orig_score"].to_numpy(float), df20["stack_c50"].to_numpy(float))
    thr20 = np.where(df20["buy_date"] < "2023-01-03", 82.0, 80.0)
    ok20 = df20["can_buy_hygiene"].fillna(True).to_numpy(bool) & ((sc20_b + m20["delta_thm"].fillna(0.0).to_numpy(float)) >= thr20) & df20["buy_date"].between(cal_5y[0], cal_5y[-1]).to_numpy(bool)
    e20 = df20[ok20].copy()
    e20["score_v231"] = sc20_b[ok20]
    e20["delta_thm"] = m20["delta_thm"].fillna(0.0).to_numpy(float)[ok20]
    elig_pools["20cm"] = e20.reset_index(drop=True)

    # high V23.1 eligible
    dfhi = rd38_use["pools_ext"]["high"].copy()
    dfhi["c6"] = dfhi["code"].astype(str).str.zfill(6)
    dfhi["sc_v21"] = rd38_use["other5_variants"]["high"]["m1_causal_cold_drop40_t0"]["score"]
    mhi = dfhi[["buy_date", "c6"]].merge(
        feat_dict["high"][["buy_date", "c6", "dual_mine_ok", "score_v231"]].drop_duplicates(["buy_date", "c6"]),
        on=["buy_date", "c6"], how="left",
    )
    okhi = (
        dfhi["can_buy_hygiene"].fillna(True).to_numpy(bool)
        & mhi["dual_mine_ok"].fillna(True).to_numpy(bool)
        & (mhi["score_v231"].fillna(dfhi["sc_v21"]).to_numpy(float) >= 88.0)
        & dfhi["buy_date"].between(cal_5y[0], cal_5y[-1]).to_numpy(bool)
    )
    ehi = dfhi[okhi].copy()
    ehi["score_v231"] = mhi["score_v231"].fillna(dfhi["sc_v21"]).to_numpy(float)[okhi]
    elig_pools["high"] = ehi.reset_index(drop=True)

    # 4to5 raw45 (SJ114_7f_DtDefer)
    e45 = raw45[raw45["buy_date"].between(cal_5y[0], cal_5y[-1])].copy()
    e45["c6"] = e45["code"].astype(str).str.zfill(6)
    elig_pools["4to5"] = e45.reset_index(drop=True)

    # Fangong Tape17 & Union22 leg-level datasets
    w2 = pd.read_parquet(FG_DIR / "data/w2_winner_scores.parquet")
    dates = [str(x)[:10] for x in d_full["dates"]]
    d2i = d_full["d2i"]
    c2j = d_full["c2j"]
    fg_waves = {}
    for wkey, flag_col in [("tape17", "in_tape17"), ("union22", "in_union22")]:
        sub_w = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2[flag_col])].copy()
        sub_w["t0_date"] = sub_w["t0_date"].astype(str).str[:10]
        sub_w["buy_date"] = sub_w["buy_date"].astype(str).str[:10]
        sub_w["c6"] = sub_w["code6"].astype(str).str.zfill(6)
        sub_w = sub_w[sub_w["buy_date"] <= max_dt].drop_duplicates(["t0_date", "c6"]).copy()
        f_sub = feat_dict["fangong"][feat_dict["fangong"][flag_col]][["t0_date", "c6", "delta_thm"]].drop_duplicates(["t0_date", "c6"])
        sub_w = sub_w.merge(f_sub, on=["t0_date", "c6"], how="left")
        sub_w["rk_score"] = sub_w["M4_PureTape_Integer"].astype(float) + sub_w["delta_thm"].fillna(0.0)
        wlist = []
        for t0_d in sorted(sub_w["t0_date"].unique()):
            g = sub_w[sub_w["t0_date"] == t0_d].copy()
            bdt = str(g["buy_date"].iloc[0])
            if bdt > max_dt or bdt not in d2i:
                continue
            i1 = d2i[bdt]
            g["j"] = g["c6"].map(c2j)
            g = g[g["j"].notna()].copy()
            if g.empty:
                continue
            jj = g["j"].astype(int).to_numpy()
            ao1, pac1 = d_full["adj_open"][i1, jj], d_full["prev_adj_c"][i1, jj]
            ah1, al1 = d_full["adj_high"][i1, jj], d_full["adj_low"][i1, jj]
            op_r = ao1 / pac1 - 1.0
            lim = np.where(d_full["is_30_mat"][0, jj], 0.30, np.where(d_full["is_20_mat"][i1, jj], 0.20, np.where(d_full["is_st"][i1, jj], 0.05, 0.10)))
            one_zt = (np.abs(ah1 - al1) <= np.maximum(ah1 * 1e-4, 1e-4)) & (op_r >= lim - 0.003)
            ok = d_full["has_trade"][i1, jj] & (~d_full["is_st"][i1, jj]) & (~one_zt) & np.isfinite(op_r) & (op_r < lim - 0.003) & (op_r >= -0.08) & (op_r <= 0.08) & (ao1 > 0)
            g = g[ok].sort_values(["rk_score", "ticker"], ascending=[False, True], kind="mergesort").head(3)
            if not g.empty:
                wlist.append({
                    "t0_date": t0_d, "buy_date": bdt, "score": float(g["rk_score"].mean()),
                    "legs": [{"c6": str(r.c6).zfill(6), "name": str(r.name), "rk": float(r.rk_score)} for r in g.itertuples(index=False)],
                })
        fg_waves[wkey] = wlist
    needed_codes = set(extra_codes)
    for wlist in fg_waves.values():
        for wv in wlist:
            for lg in wv["legs"]:
                needed_codes.add(lg["c6"])

    # Daily bars + 5m/1m
    raw_open_map, daily_by_code = s0a.build_raw_open_and_daily(d_full, needed_codes)
    b5m, b1m, src_counts = load_volume_prioritized_5m1m(needed_codes, raw_open_map, max_dt=max_dt)

    # Indices (strictly <= max_dt)
    idx_raw = json.load(open(SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json", encoding="utf-8"))
    sh_map = {k: float(v) for k, v in idx_raw.get("sh000002", {}).items() if k <= max_dt}
    sz_map = {k: float(v) for k, v in idx_raw.get("sz399107", {}).items() if k <= max_dt}
    csi_map = {k: float(v) for k, v in idx_raw.get("sh000300", {}).items() if k <= max_dt}

    # Build 3to4 PIT 7-factor holding states (strictly <= max_dt!)
    print(f"  Building 3to4 7-factor PIT states <= {max_dt}...", flush=True)
    c_34 = s1_34.build_exit_pit_data(max_dt, verbose=False)
    for e in c_34["buy_entries"]:
        if e["skel"] and e["sc_v40"] >= 90.0 and e["buy_px"] is None:
            e["buy_px"] = 1.0  # ensure states cover all eligible >=90
    st_raw_34 = efe.precompute_trade_day_states(c_34, min_score=90.0)
    F7_KEYS = ("xf21_135", "xf03_20m", "xf28_35", "xf02", "xf07_new", "xf22", "xf23_reb20")
    states_3to4: dict[tuple[str, str], dict[str, dict]] = {}
    for e in c_34["buy_entries"]:
        if not e["skel"] or e["sc_v40"] < 90.0:
            continue
        bd = str(e["buy_date"])[:10]
        c6 = str(e["code"]).zfill(6)
        cb = c_34["code_bars_ext"].get(c6)
        if cb is None:
            continue
        smap = st_raw_34.get(e["idx"], {})
        dt_map = {}
        for k_pos, ddict in smap.items():
            if 0 <= int(k_pos) < len(cb["dts"]):
                dt_k = str(cb["dts"][int(k_pos)])[:10]
                rpts = sum(int(bool(ddict.get(fk, False))) for fk in F7_KEYS)
                dt_map[dt_k] = {
                    "risk7": int(rpts),
                    "xf21_135": bool(ddict.get("xf21_135", False)),
                    "xf03_20m": bool(ddict.get("xf03_20m", False)),
                    "xf28_35": bool(ddict.get("xf28_35", False)),
                    "xf02": bool(ddict.get("xf02", False)),
                    "xf07_new": bool(ddict.get("xf07_new", False)),
                    "xf22": bool(ddict.get("xf22", False)),
                    "xf23_reb20": bool(ddict.get("xf23_reb20", False)),
                    "p_elo": float(ddict.get("p_elo", 100.0)),
                }
        states_3to4[(bd, c6)] = dt_map
    mkt_env_3to4 = {k: v for k, v in c_34.get("mkt_env", {}).items() if k <= max_dt}
    del c_34, st_raw_34

    # Build 4to5 7-factor holding states (strictly <= max_dt!)
    print(f"  Building 4to5 7-factor PIT states <= {max_dt}...", flush=True)
    df_sc_cols = [
        "dt", "c6", "open", "high", "low", "close", "open_pct", "ret_1d", "is_zt", "hit_zt", "is_yizi_zt",
        "is_dt", "is_yizi_dt", "is_st_pit", "is_20cm", "prev_streak", "streak", "turn_pct", "real_turn_pct_t1",
        "lock_top10_pct_pre", "free_mcap_yi_t1", "amount_yi_t1", "hr10d_space_t1", "hr30d_space_t1",
        "tox_reg_30d_pre", "abn_notice_30d_pre", "d1_open_board_cnt_t1", "d1_first_seal_hhmm_t1", "lhb_on_t1",
        "lhb_inst_net_yi_t1", "lhb_lhasa_share_t1", "lhb_has_quant_t1", "kpl_in_t1", "kpl_zt3_t1",
    ]
    codes45 = set(e45["c6"])
    sc_ds = ds.dataset(WAVE1_BASE / "stock_day_core_features_pit.parquet", format="parquet")
    df_sc45 = pd.concat([
        b.to_pandas() for b in sc_ds.scanner(
            columns=df_sc_cols, filter=ds.field("c6").isin(sorted(codes45)) & (ds.field("dt") <= max_dt), batch_size=65536
        ).to_batches()
    ], ignore_index=True)
    df_mk = pd.read_parquet(WAVE1_BASE / "market_daily_all_new_factors_pit.parquet")
    df_mk = df_mk[df_mk["trade_date"] <= max_dt].copy()
    rich45 = load_daily_bars_rich(codes45, max_dt=max_dt)
    rctx45 = build_daily_7factor_hold_map(codes45, df_mk, df_sc45, rich45, max_dt=max_dt)
    e45_tmp = e45.rename(columns={"c6": "code6"}).copy()
    e45_tmp["code6"] = e45_tmp["code"].astype(str).str.zfill(6)
    h45_raw = compute_4to5_hold_states(e45_tmp, rich45, rctx45, max_dt=max_dt)
    states_4to5: dict[tuple[str, str], dict[str, dict]] = {}
    for (c6_k, bd_k), kmap in h45_raw.items():
        cb45 = rich45.get(c6_k)
        if cb45 is None:
            continue
        states_4to5[(bd_k, c6_k)] = {str(cb45["dts"][kk])[:10]: v for kk, v in kmap.items() if kk < len(cb45["dts"])}

    # Market regime daily map strictly <= max_dt
    mkt_regime = {}
    for r in df_mk.itertuples(index=False):
        mkt_regime[str(r.trade_date)[:10]] = {
            c: float(getattr(r, c)) if pd.notna(getattr(r, c)) else np.nan
            for c in df_mk.columns if c != "trade_date"
        }

    # ZT micro tape & daily amount strictly <= max_dt
    con_tp = sqlite3.connect(f"file:{SIM / 'data/zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    q_c = ",".join(f"'{c}'" for c in sorted(needed_codes))
    df_tp = pd.read_sql_query(
        f"SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, plate_name "
        f"FROM zt_micro_tape WHERE sec_code IN ({q_c}) AND trade_date >= '2021-10-01' AND trade_date <= ?",
        con_tp, params=(max_dt,),
    )
    con_tp.close()
    amt_map = {}
    for c6_k, cb45 in rich45.items():
        for dt_k, am_k in zip(cb45["dts"], cb45["amt"]):
            amt_map[(str(dt_k)[:10], c6_k)] = float(am_k)
    # Also populate daily amount from a_daily for 1to2 / 20cm codes
    da_amt = pd.concat([
        b.to_pandas() for b in ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(
            columns=["date", "ticker", "amount"],
            filter=(ds.field("date") >= pd.Timestamp("2021-10-01")) & (ds.field("date") <= pd.Timestamp(max_dt)),
            batch_size=65536,
        ).to_batches()
    ], ignore_index=True)
    da_amt["c6"] = da_amt["ticker"].astype(str).str[:6].str.zfill(6)
    da_amt = da_amt[da_amt["c6"].isin(needed_codes)].copy()
    da_amt["dt"] = da_amt["date"].dt.strftime("%Y-%m-%d")
    for r in da_amt.itertuples(index=False):
        amt_map[(r.dt, r.c6)] = float(r.amount or 0.0)
    tape_map = {
        (str(r.trade_date)[:10], str(r.sec_code).zfill(6)): {
            "first_seal_time": str(r.first_seal_time or "99:99:99"),
            "seal_amount": float(r.seal_amount or 0.0),
            "seal_ratio": float(r.seal_amount or 0.0) / max(1.0, amt_map.get((str(r.trade_date)[:10], str(r.sec_code).zfill(6)), 0.0)) if amt_map.get((str(r.trade_date)[:10], str(r.sec_code).zfill(6)), 0.0) > 0 else np.nan,
            "open_board_count": int(r.open_board_count if pd.notna(r.open_board_count) else 0),
            "plate_name": str(r.plate_name or ""),
        }
        for r in df_tp.itertuples(index=False)
    }

    # Mark exact DirA Tight80 D2 tightening keys for 3to4 parity
    dira_tight80_keys = set()
    p6_34_base = rd38_use["pools_ext"]["3to4"].copy()
    p6_34_base["c6"] = p6_34_base["code"].astype(str).str.zfill(6)
    m_da = p6_34_base.merge(
        dirA_raw[["buy_date", "code", "net_ret_030", "exit_date", "exit_hhmm"]].assign(c6=dirA_raw["code"].astype(str).str.zfill(6)),
        on=["buy_date", "c6"], how="inner", suffixes=("_v41", "_da"),
    )
    for r in m_da.itertuples(index=False):
        if abs(float(r.net_ret_030_v41) - float(r.net_ret_030_da)) > 1e-6 or str(r.exit_date_v41)[:10] != str(r.exit_date_da)[:10]:
            dira_tight80_keys.add((str(r.buy_date)[:10], str(r.c6).zfill(6)))

    out_obj = {
        "max_dt": max_dt,
        "cal_5y": cal_5y,
        "c300_ret": c300_ret,
        "c1k_ret": c1k_ret,
        "v23_base": v23_base,
        "vp_v231_base": vp_v231,
        "px": px,
        "elig_pools": elig_pools,
        "fg_waves": fg_waves,
        "daily_by_code": daily_by_code,
        "b5m": b5m,
        "b1m": b1m,
        "src_counts": src_counts,
        "sh_map": sh_map,
        "sz_map": sz_map,
        "csi_map": csi_map,
        "states_3to4": states_3to4,
        "states_4to5": states_4to5,
        "dira_tight80_keys": dira_tight80_keys,
        "mkt_regime": mkt_regime,
        "mkt_env_3to4": mkt_env_3to4,
        "tape_map": tape_map,
    }
    with open(out_path, "wb") as f:
        pickle.dump(out_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  [SAVED] {out_path} ({sz_mb:.1f} MB) in {time.time() - t0:.1f}s | b5m={len(b5m)}, b1m={len(b1m)}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "trunc2024", "both"], default="both")
    args = parser.parse_args()
    if args.mode in ("full", "both"):
        build_cache(is_trunc=False)
    if args.mode in ("trunc2024", "both"):
        build_cache(is_trunc=True)


if __name__ == "__main__":
    main()
