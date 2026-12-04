#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_rebuild_data.py
Prepares read-only, strictly PIT research caches inside rd_v25_redlight_rebuild_20261203/_cache/:
  1. Loads research_assets_full/trunc2024, vp_v232_full/trunc2024, rd038_master_cache, pit_features.
  2. Augments 5m bars from local parquets + baostock backfill (only for missing needed pairs),
     strictly date-partitioned for full vs trunc2024.
  3. Builds unified True-Future (2026-11-12..2026-12-03) candidate tables & daily_by_code/b5m
     reusing exact causal caches from rd_v25_overfitting_audit_20261203/_tmp_caches.
  4. Saves _cache/rebuild_assets.pkl and _cache/rebuild_assets_trunc2024.pkl.
Zero yfinance (D12). Zero production writes.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import json
import pickle
import sys
import time
import types
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import baostock as bs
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

DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
V25_MIRROR_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
RD038_DIR = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
AUDIT_TMP = AUDIT_DIR / "_tmp_caches"
SCRIPTS_DIR = SIM / "scripts"

for _p in (DEEP_DIR, V25_MIRROR_DIR, V231_DIR, RD038_DIR, P3_V22_DIR, TEN_DIR, AUDIT_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step2_truncation_proof as v22_trunc  # noqa: E402
import replay_helpers as rh  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402
import fast_20cm_deepopen_today as f20  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import live_3to4_v40_engine as f34  # noqa: E402
import fast_rd049_regime_today as rd49  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import fast_v22_shadow_today as fv22  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LOCAL_5M_FILES = [
    SIM / "data/cand_5m_bars_v15_complete.parquet",
    SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet",
    SIM / "backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet",
    SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet",
    SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec/_cache/r10_5m_bars_full.parquet",
    SIM / "backtests_astock/rd_human_opt_20261203/e3_human_r2/_cache/e3h_r2_5m_bars_full.parquet",
    SIM / "backtests_astock/rd_v25_overfitting_audit_20261203/_tmp_caches/bs_5m_true_fut.parquet",
]


def _scale_bars(arr: np.ndarray, raw_open: float | None) -> np.ndarray:
    if arr is None or len(arr) == 0:
        return arr
    o_bar = float(arr[0, 1])
    if raw_open and raw_open > 0 and o_bar > 0 and abs(o_bar / raw_open - 1.0) > 0.02:
        sc = raw_open / o_bar
        arr = arr.copy()
        arr[:, 1:5] *= sc
        arr[:, 6] *= sc
    return arr


def load_missing_5m_bars(
    base_b5m: dict[tuple[str, str], np.ndarray],
    needed_pairs: set[tuple[str, str]],
    bs_needed_pairs: set[tuple[str, str]],
    raw_open_map: dict[tuple[str, str], float],
    max_dt: str,
    allow_baostock: bool = True,
) -> dict[tuple[str, str], np.ndarray]:
    b5m = {k: v for k, v in base_b5m.items() if k[1] <= max_dt}
    missing = {p for p in needed_pairs if p[1] <= max_dt and p not in b5m}
    if not missing:
        return b5m

    miss_codes = {c for c, _ in missing}
    miss_dts = {d for _, d in missing}
    bs_cache_p = CACHE_DIR / "bs_5m_rebuild_backfill.parquet"
    files = list(LOCAL_5M_FILES) + ([bs_cache_p] if bs_cache_p.exists() else [])

    for fp in files:
        if not fp.exists() or not missing:
            continue
        pf_cols = set(ds.dataset(fp).schema.names)
        cc = "c6" if "c6" in pf_cols else ("code" if "code" in pf_cols else None)
        dc = "date" if "date" in pf_cols else ("dt" if "dt" in pf_cols else None)
        hc = "hhmm_int" if "hhmm_int" in pf_cols else ("hhmm" if "hhmm" in pf_cols else None)
        if not (cc and dc and hc):
            continue
        req = [cc, dc, hc, "open", "high", "low", "close"]
        if "volume" in pf_cols:
            req.append("volume")
        if "amount" in pf_cols:
            req.append("amount")
        df = pd.read_parquet(fp, columns=req)
        df["_c6"] = df[cc].astype(str).str[:6].str.zfill(6)
        df = df[df["_c6"].isin(miss_codes)].copy()
        if df.empty:
            continue
        df["_dt"] = df[dc].astype(str).str[:10]
        df = df[df["_dt"].isin(miss_dts) & (df["_dt"] <= max_dt)].copy()
        if df.empty:
            continue
        if df[hc].dtype == object:
            df["_hh"] = df[hc].astype(str).str.replace(":", "").str[:4].astype(int)
        else:
            df["_hh"] = df[hc].astype(int)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        if "amount" not in df.columns:
            df["amount"] = 0.0
        df = df.sort_values(["_c6", "_dt", "_hh"])
        for (c6, dt), grp in df.groupby(["_c6", "_dt"], sort=False):
            k = (c6, dt)
            if k in missing:
                arr = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                if len(arr) >= 2:
                    b5m[k] = _scale_bars(arr, raw_open_map.get(k))
                    missing.discard(k)

    # Fetch remaining critical pairs from baostock once if needed
    still_miss = {p for p in missing if p in bs_needed_pairs and p[1] <= max_dt}
    if allow_baostock and still_miss:
        by_code = defaultdict(list)
        for c6, dt in sorted(still_miss):
            by_code[c6].append(dt)
        print(f"  [Baostock 5m Backfill] Fetching {len(still_miss)} critical pairs across {len(by_code)} codes...", flush=True)
        bs_old = pd.read_parquet(bs_cache_p) if bs_cache_p.exists() else pd.DataFrame()
        new_rows = []
        bs.login()
        try:
            for idx_c, (c6, dts) in enumerate(sorted(by_code.items()), 1):
                pref = "sh" if c6.startswith(("6", "9")) else "sz"
                rs = bs.query_history_k_data_plus(
                    f"{pref}.{c6}", "date,time,open,high,low,close,volume,amount",
                    start_date=min(dts), end_date=max(dts), frequency="5", adjustflag="3",
                )
                dts_set = set(dts)
                while rs.error_code == "0" and rs.next():
                    row = rs.get_row_data()
                    dt_s = row[0]
                    if dt_s not in dts_set:
                        continue
                    hh = int(str(row[1])[8:12])
                    new_rows.append({
                        "c6": c6, "dt": dt_s, "hhmm": hh,
                        "open": float(row[2]), "high": float(row[3]),
                        "low": float(row[4]), "close": float(row[5]),
                        "volume": float(row[6] or 0.0), "amount": float(row[7] or 0.0),
                    })
                if idx_c % 25 == 0 or idx_c == len(by_code):
                    print(f"    [{idx_c}/{len(by_code)}] fetched {len(new_rows)} rows...", flush=True)
        finally:
            bs.logout()
        if new_rows:
            df_new = pd.DataFrame(new_rows)
            df_comb = pd.concat([bs_old, df_new], ignore_index=True).drop_duplicates(["c6", "dt", "hhmm"])
            df_comb.to_parquet(bs_cache_p, index=False)
            for (c6, dt), grp in df_new.sort_values(["c6", "dt", "hhmm"]).groupby(["c6", "dt"], sort=False):
                k = (c6, dt)
                arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                if len(arr) >= 2:
                    b5m[k] = _scale_bars(arr, raw_open_map.get(k))
                    missing.discard(k)
        print(f"  [Baostock 5m Backfill] Done (remaining non-critical missing: {len(missing)})", flush=True)
    return b5m


def compute_raw_base_pools(pq: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Exact Raw Base Pools matching Part 1 of V25_OVERFITTING_FORENSIC_REPORT."""
    df = pq[pq["date"] >= "2021-11-01"].sort_values(["code6", "date"]).reset_index(drop=True)
    cal = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(cal)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)
    adjf = np.where((df["close"] > 0) & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    df["adj_open"] = df["open"] * adjf
    df["adj_c"] = np.where(df["adj_close"] > 0, df["adj_close"], df["close"])

    g = df.groupby("code6", sort=False)
    df["prev_streak"] = g["streak"].shift(1).fillna(0).astype(int)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["prev_is_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    df["prev_is_dt"] = g["is_dt"].shift(1).fillna(False).astype(bool)
    df["prev_open"] = g["open"].shift(1)
    df["prev_close"] = g["close"].shift(1)
    df["prev_low"] = g["low"].shift(1)
    df["prev_pre_c"] = g["pre_close"].shift(1)
    df["prev_zt_cnt_20d"] = g["zt_cnt_20d"].shift(1).fillna(99)
    df["prev_dist_ma20"] = g["dist_ma20"].shift(1).fillna(0.0)
    df["prev_dd20_high"] = g["dd_from_20d_high"].shift(1).fillna(0.0)
    df["prev_d_idx"] = g["d_idx"].shift(1).fillna(-99).astype(np.int32)

    df["t1_adj_c"] = g["adj_c"].shift(-1)
    df["t1_d_idx"] = g["d_idx"].shift(-1).fillna(-99).astype(np.int32)
    valid_open = (df["adj_open"] > 0) & (df["d_idx"] - df["prev_d_idx"] <= 3)
    df["o2t1c_030"] = np.where(
        valid_open & (df["t1_adj_c"] > 0) & (df["t1_d_idx"] - df["d_idx"] <= 5),
        df["t1_adj_c"] / df["adj_open"] - 1.0 - 0.003,
        np.nan,
    )
    df["o2t0c_030"] = np.where(valid_open & (df["adj_c"] > 0), df["adj_c"] / df["adj_open"] - 1.0 - 0.003, np.nan)

    df = df[df["date"] >= "2021-11-16"].copy()
    is10 = df["mkt"].isin(["SH10", "SZ10"]) & (~df["is_st"])
    is20 = (df["mkt"] == "20cm") & (~df["is_st"])
    adj_ok = (df["d_idx"] - df["prev_d_idx"] == 1)
    non_yz_open = (~df["is_yizi"]) & (df["open"] > 0) & (df["open_ret"] < 0.097)
    non_yz20_open = (~df["is_yizi"]) & (df["open"] > 0) & (df["open_ret"] < 0.195)
    prev_dt_px = np.floor(df["prev_pre_c"] * 0.90 * 100.0 + 0.5) / 100.0
    prev_touch_dt = (df["prev_low"] <= prev_dt_px + 0.011) & (df["prev_pre_c"] > 0)

    masks = {
        "20cm": is20 & adj_ok & df["prev_is_zt"] & (~df["prev_is_yizi"]) & non_yz20_open & df["open_ret"].between(-0.100, -0.030),
        "pry": is10 & adj_ok & prev_touch_dt & (~df["prev_is_dt"]) & (df["prev_zt_cnt_20d"] == 0) & (df["prev_dist_ma20"] < -0.15) & (df["prev_dd20_high"] < -0.20) & non_yz_open & df["open_ret"].between(0.000, 0.050),
        "2to3": is10 & adj_ok & (df["prev_streak"] == 2) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(-0.065, 0.025),
        "3to4": is10 & adj_ok & (df["prev_streak"] == 3) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(0.030, 0.092),
    }
    keep_cols = ["date", "code6", "o2t1c_030", "o2t0c_030"]
    raw_pools = {k: df[m][keep_cols].copy().reset_index(drop=True) for k, m in masks.items()}
    o2t1c_lu = df.set_index(["date", "code6"])["o2t1c_030"].to_dict()
    o2t0c_lu = df.set_index(["date", "code6"])["o2t0c_030"].to_dict()
    return raw_pools, o2t1c_lu, o2t0c_lu


def extract_true_future_all_cands(pq: pd.DataFrame, cal_all: list[str]) -> dict[str, Any]:
    """
    Re-evaluate ALL True-Future (2026-11-12 .. 2026-12-03) premarket caches strictly causally,
    preserving full candidate factor dictionaries for 20cm, pry, 2to3, and 3to4.
    """
    tf_dts = [d for d in cal_all if "2026-11-12" <= d <= "2026-12-03"]
    sh21.CAUSAL_CACHE_PKL = str(AUDIT_TMP / "causal_20261111.pkl")
    causal = pickle.load(open(sh21.CAUSAL_CACHE_PKL, "rb"))
    fv22._load_csrc_ind_map()
    fv22._load_ths_recent_concepts()

    tf_20cm, tf_pry, tf_2to3, tf_3to4 = [], [], [], []
    tf_other_strats = []  # 1to2, high, 4to5, fangong from part2_true_future_pnl.json

    p2_pnl = json.loads((AUDIT_DIR / "part2_true_future_pnl.json").read_text(encoding="utf-8"))
    p2_sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))

    # Load daily_by_code & b5m for True Future
    pq_recent = pq[pq["date"] >= "2026-10-01"].copy()
    cal_recent = sorted(pq_recent["date"].unique())
    mkt_stats_by_dt = {}
    for dt_s, grp in pq_recent.groupby("date", sort=True):
        non_st = grp[~grp["is_st"]]
        dt20 = int(non_st[non_st["mkt"] == "20cm"]["is_dt"].sum())
        dt10 = int(non_st[non_st["mkt"].isin(["SH10", "SZ10"])]["is_dt"].sum())
        zt10 = int(non_st[non_st["mkt"].isin(["SH10", "SZ10"])]["is_zt"].sum())
        non_st10 = non_st[non_st["mkt"].isin(["SH10", "SZ10"])]
        zt_px_arr = np.floor(non_st10["pre_close"].fillna(0).to_numpy(float) * 1.10 * 100.0 + 0.5) / 100.0
        op_arr = non_st10["open"].fillna(0).to_numpy(float)
        zt_open = int(((op_arr > 0) & (zt_px_arr > 0) & (op_arr >= zt_px_arr - 0.011)).sum())
        mkt_stats_by_dt[dt_s] = {"mkt20_dt": dt20, "mkt10_dt": dt10, "zt10": zt10, "zt_open_cnt": zt_open}

    mkt_regime_t1 = {}
    for i in range(1, len(cal_recent)):
        cur_d, prev_d = cal_recent[i], cal_recent[i - 1]
        ps = mkt_stats_by_dt[prev_d]
        mkt_regime_t1[cur_d] = {"mkt20_dt_cnt_t1": float(ps["mkt20_dt"]), "L1_dt_cnt_t1": float(ps["mkt20_dt"] + ps["mkt10_dt"])}

    # Pre-scan day_* caches to collect ALL candidate codes for 20cm, pry, 2to3, 3to4
    needed_codes = set()
    for bdt in tf_dts:
        sdt = cal_all[cal_all.index(bdt) - 1]
        day_dd = AUDIT_TMP / f"day_{sdt}"
        q_full = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c20 = json.loads((day_dd / "20cm_deepopen_premarket_cache.json").read_text(encoding="utf-8"))
        cpry = json.loads((day_dd / "pry_premarket_cache.json").read_text(encoding="utf-8"))
        c23 = json.loads((day_dd / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
        c34 = json.loads((day_dd / "3to4_premarket_cache.json").read_text(encoding="utf-8"))
        for c in c20.get("candidates", []):
            needed_codes.add(str(c["code"]).zfill(6))
        for c in cpry.get("candidates", []):
            needed_codes.add(str(c["code"]).zfill(6))
        for c in c23.get("candidates", []):
            needed_codes.add(str(c["code"]).zfill(6))
        for c in c34.get("candidates", []):
            needed_codes.add(str(c["code"]).zfill(6))

    daily_by_code, raw_open_map, cal_w = p2pnl.build_daily_by_code(needed_codes, pq)
    needed_pairs = set()
    for bdt in tf_dts:
        bi_w = cal_w.index(bdt)
        span = cal_w[bi_w:min(len(cal_w), bi_w + 8)]
        for c6 in needed_codes:
            for d_s in span:
                needed_pairs.add((c6, d_s))
    # Only load from existing 1m/5m caches + baostock for actual active candidates
    active_pairs = set()

    # Run causal evaluations day-by-day
    for bdt in tf_dts:
        sdt = cal_all[cal_all.index(bdt) - 1]
        day_dd = AUDIT_TMP / f"day_{sdt}"
        q_full = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        orig_v22_dd = fv22.DATA_DIR
        orig_sh21_fetch_qq = sh21.fetch_qq
        orig_sh21_causal = sh21.build_or_load_causal_cache
        orig_rd49 = rd49.compute_rd049_regime
        orig_p750 = fv22.compute_pos750_t1
        orig_qzt = fv22._query_zt_tape_latest_concept
        try:
            fv22.DATA_DIR = str(day_dd)
            sh21.T1_CACHE_JSON = str(day_dd / "t1_cache.json")
            sh21.fetch_qq = lambda codes, **kw: {str(c)[-6:].zfill(6): q_full[str(c)[-6:].zfill(6)] for c in codes if str(c)[-6:].zfill(6) in q_full}
            sh21.build_or_load_causal_cache = lambda force_refresh=False, cutoff_dt=None: causal
            rd49.compute_rd049_regime = lambda sig_date=None, buy_date=None, premarket=False, allow_net=True: orig_rd49(sig_date=sdt, buy_date=bdt, premarket=False, allow_net=False)
            def _p750_w(codes, sd, allow_tencent_splice=True, include_delisted=False):
                fv22.DATA_DIR = orig_v22_dd
                try:
                    return orig_p750(codes, sdt, allow_tencent_splice=False, include_delisted=True)
                finally:
                    fv22.DATA_DIR = str(day_dd)
            def _qzt_w(c6_arg, sd_arg):
                fv22.DATA_DIR = orig_v22_dd
                try:
                    return orig_qzt(c6_arg, sd_arg)
                finally:
                    fv22.DATA_DIR = str(day_dd)
            fv22.compute_pos750_t1 = _p750_w
            fv22._query_zt_tape_latest_concept = _qzt_w

            vargs = types.SimpleNamespace(premarket=False, strict=False, dry_run=True, json_only=True, refresh_cache=False, threshold=f45.DEFAULT_4TO5_THRESHOLD, mock_open="")
            res = fv22.run_v22_shadow(vargs, return_details=True)
        finally:
            fv22.DATA_DIR = orig_v22_dd
            sh21.fetch_qq = orig_sh21_fetch_qq
            sh21.build_or_load_causal_cache = orig_sh21_causal
            rd49.compute_rd049_regime = orig_rd49
            fv22.compute_pos750_t1 = orig_p750
            fv22._query_zt_tape_latest_concept = orig_qzt

        det = res["_details"]
        reg_info = res["rd049"]
        bi_w = cal_w.index(bdt)
        span = cal_w[bi_w:min(len(cal_w), bi_w + 6)]

        # 20cm candidates (keep all buyable in [-10%, -3%], non-halt, non-tox, non-reg)
        c20_obj = json.loads((day_dd / "20cm_deepopen_premarket_cache.json").read_text(encoding="utf-8"))
        for r20 in det["c20_v22_eval"]:
            if r20.get("is_live") and (not r20.get("is_yizi")) and (-0.10 <= float(r20.get("open_pct", 0.0)) <= -0.03) and (not c20_obj.get("halt_ge16")) and (not r20.get("has_tox_90d")) and (not r20.get("has_reg_10d")):
                c6 = str(r20["code"]).zfill(6)
                for d_s in span:
                    active_pairs.add((c6, d_s))
                tf_20cm.append({
                    **r20,
                    "buy_date": bdt,
                    "sig_date": sdt,
                    "c6": c6,
                    "mkt20_zt_cnt": c20_obj.get("mkt20_zt_cnt", 0),
                    "idx_r3_sz399107": c20_obj.get("idx_r3_sz399107", 0.0),
                })

        # pry candidates (keep all buyable in [0%, +5%])
        for rp in det["pry_eval"]:
            if rp.get("is_yizi") or not (0.0 <= float(rp.get("open_pct", -1.0)) <= 0.05):
                continue
            if any("ST" in str(v) or "一字" in str(v) or "出[0%" in str(v) for v in rp.get("veto_reasons", [])):
                continue
            c6 = str(rp["code"]).zfill(6)
            for d_s in span:
                active_pairs.add((c6, d_s))
            tf_pry.append({
                **rp,
                "buy_date": bdt,
                "sig_date": sdt,
                "c6": c6,
                "mkt10_zt": reg_info["mkt10_zt_cnt_t1"],
                "dt_cnt": reg_info["dt_cnt_t1"],
            })

        # 2to3 candidates (keep all passing hard gates & score >= 85)
        for r23 in det["e23_eval"]:
            bad_v = [v for v in r23.get("veto_reasons", []) if not str(v).startswith(("总分", "待"))]
            if not bad_v and (int(r23.get("base_score", 0)) >= 85 or int(r23.get("score", 0)) >= 85):
                c6 = str(r23["code"]).zfill(6)
                for d_s in span:
                    active_pairs.add((c6, d_s))
                tf_2to3.append({**r23, "buy_date": bdt, "sig_date": sdt, "c6": c6, "mkt10_zt": reg_info["mkt10_zt_cnt_t1"]})

        # 3to4 candidates (keep all passing skeleton & score >= 88)
        for r34 in det["t34_eval"]:
            if r34.get("passed_skeleton") and int(r34.get("sc_base", -999)) >= 88:
                c6 = str(r34["code"]).zfill(6)
                for d_s in span:
                    active_pairs.add((c6, d_s))
                tf_3to4.append({**r34, "buy_date": bdt, "sig_date": sdt, "c6": c6, "light_5": reg_info["light_5"]})

    # Load 1m/5m bars for active_pairs (plus real_broker_trades & p2_pnl signals)
    for r in p2_pnl["all_triggered_signals_table"]:
        bd = str(r["buy_date"])[:10]
        if bd in cal_w:
            bi_w = cal_w.index(bd)
            for c6_s in str(r["code6"]).split("|"):
                for d_s in cal_w[bi_w:min(len(cal_w), bi_w + 8)]:
                    active_pairs.add((c6_s.zfill(6), d_s))
    b5m_tf, b1m_tf, b_any_tf = p2pnl.load_or_fetch_intraday(active_pairs, raw_open_map)

    return {
        "tf_dts": tf_dts,
        "cal_w": cal_w,
        "daily_by_code": daily_by_code,
        "b5m": b_any_tf,
        "b1m": b1m_tf,
        "mkt_regime_t1": mkt_regime_t1,
        "mkt_stats_by_dt": mkt_stats_by_dt,
        "cands_20cm": tf_20cm,
        "cands_pry": tf_pry,
        "cands_2to3": tf_2to3,
        "cands_3to4": tf_3to4,
        "p2_pnl": p2_pnl,
    }


def enrich_20cm_from_pit(df20: pd.DataFrame, pq_full: pd.DataFrame, tf_20cm_list: list[dict], feat20: pd.DataFrame, lu_o2t1c: dict, lu_o2t0c: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach clean physical PIT features identically for historical 20cm (687) and True-Future 20cm."""
    pq_sub = pq_full[pq_full["date"] >= "2021-10-01"].sort_values(["code6", "date"]).reset_index(drop=True)
    g = pq_sub.groupby("code6", sort=False)
    pq_sub["prev_ret"] = g["ret"].shift(1)
    pq_sub["prev_open_ret"] = g["open_ret"].shift(1)
    pq_sub["prev_intraday_ret"] = g["intraday_ret"].shift(1)
    pq_sub["prev_amt_yi"] = g["amt_yi"].shift(1)
    pq_sub["prev_turn_pct"] = g["turn_pct"].shift(1)
    pq_sub["prev_dist_ma5"] = g["dist_ma5"].shift(1)
    pq_sub["prev_dist_ma20"] = g["dist_ma20"].shift(1)
    pq_sub["prev_dd20"] = g["dd_from_20d_high"].shift(1)
    pq_sub["prev_ret_5d"] = g["ret_5d"].shift(1)
    pq_sub["prev_ret_20d"] = g["ret_20d"].shift(1)
    pq_sub["prev_zt_cnt_20d"] = g["zt_cnt_20d"].shift(1)
    pq_sub["prev_zt_cnt_60d"] = g["zt_cnt_60d"].shift(1)
    pq_sub["prev_first_seal"] = g["first_seal_hhmm"].shift(1)
    pq_sub["prev_reopen_cnt"] = g["reopen_cnt"].shift(1)
    pq_sub["prev_seal_ratio"] = g["seal_ratio"].shift(1)
    pq_sub["prev_rfm_yi"] = g["real_free_mcap_yi"].shift(1)
    pq_sub["prev_lhb_lasa"] = g["lhb_lasa_buy_pct"].shift(1)
    pq_sub["prev_lhb_youzi"] = g["lhb_youzi_net_yi"].shift(1)
    pq_sub["prev_lhb_inst"] = g["lhb_inst_net_1d_yi"].shift(1)
    pq_sub["prev_lhb_quant"] = g["lhb_quant_net_yi"].shift(1)

    # Same-day 09:25 mkt20 yizi count
    is20_nonst = (pq_sub["mkt"] == "20cm") & (~pq_sub["is_st"])
    pq_sub["is20_yz_open"] = is20_nonst & pq_sub["is_yizi"] & (pq_sub["open_ret"] >= 0.195)
    mkt20_yz_by_dt = pq_sub.groupby("date")["is20_yz_open"].sum().to_dict()
    mkt10_zt_by_dt = pq_sub[(pq_sub["mkt"].isin(["SH10", "SZ10"])) & (~pq_sub["is_st"])].groupby("date")["is_zt"].sum().to_dict()
    pq_sub["prev_dt"] = g["date"].shift(1)
    pq_sub["pit_mkt10_zt"] = pq_sub["prev_dt"].map(mkt10_zt_by_dt).fillna(0.0)
    pq_sub["pit_mkt20_yz0925"] = pq_sub["date"].map(mkt20_yz_by_dt).fillna(0.0)

    pit_cols = [
        "date", "code6", "open_ret", "prev_amt_yi", "prev_turn_pct", "prev_dist_ma5", "prev_dist_ma20",
        "prev_dd20", "prev_ret_5d", "prev_ret_20d", "prev_zt_cnt_20d", "prev_zt_cnt_60d",
        "prev_first_seal", "prev_reopen_cnt", "prev_seal_ratio", "prev_rfm_yi",
        "prev_lhb_lasa", "prev_lhb_youzi", "prev_lhb_inst", "prev_lhb_quant",
        "prev_intraday_ret", "pit_mkt10_zt", "pit_mkt20_yz0925",
    ]
    pit_lu = pq_sub[pq_sub["date"] >= "2021-11-16"][pit_cols].rename(columns={"date": "buy_date", "code6": "c6"}).drop_duplicates(["buy_date", "c6"])

    d20 = df20.copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20 = d20[d20["buy_date"].between("2021-11-16", "2026-11-16") & d20["can_buy_hygiene"].fillna(True)].copy()
    thm_cols = ["buy_date", "c6", "m1_zt_1d", "m1_early_turn_1d", "m2_sw2_flash_avail", "m2_sw2_heat_z60", "m2_sw2_ew_ret5", "m4_t1_peer_open_avg", "delta_thm"]
    d20 = d20.merge(feat20[thm_cols].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    d20 = d20.merge(pit_lu, on=["buy_date", "c6"], how="left")
    d20["o2t1c_030"] = [lu_o2t1c.get((r.buy_date, r.c6), np.nan) for r in d20.itertuples(index=False)]
    d20["o2t0c_030"] = [lu_o2t0c.get((r.buy_date, r.c6), np.nan) for r in d20.itertuples(index=False)]

    # Standardize unified physical columns shared identically with True-Future
    d20["phy_open_pct"] = d20["open_pct"].astype(float)
    d20["phy_rfm"] = d20["sd_free_mcap_yi_t1"].astype(float)
    d20["phy_dist3d30"] = d20["rd25_dist_3d30_t1"].astype(float)
    d20["phy_zt60d"] = d20["rd25_zt_days_60d_t1"].astype(float)
    d20["phy_seal_ratio"] = d20["sd_d1_seal_ratio_t1"].astype(float)
    d20["phy_inst_net_wan"] = d20["sd_lhb_inst_net_yi_t1"].astype(float) * 10000.0
    d20["phy_mkt10_zt"] = d20["mkt10_zt_est_t1"].astype(float)
    d20["phy_mkt20_yz0925"] = d20["mkt20_0925_zt_cnt"].astype(float)
    d20["phy_is_mon"] = (d20["s20cm_F09_monday_pen"].astype(float) < 0).astype(float)
    d20["phy_m1_nosiphon"] = ((d20["m1_zt_1d"].fillna(0) >= 1) & (d20["m1_early_turn_1d"].fillna(0) == 0)).astype(float)
    d20["phy_m1_orphan"] = (d20["m1_zt_1d"].fillna(0) == 0).astype(float)
    d20["phy_m4_peer_open"] = d20["m4_t1_peer_open_avg"].fillna(0.0).astype(float)

    # Build True-Future DataFrame with identical columns
    tf_rows = []
    for r in tf_20cm_list:
        tf_s = r.get("s20_theme_factors") or {}
        sf = r.get("static_factors") or {}
        row_d = {
            "buy_date": r["buy_date"],
            "sig_date": r["sig_date"],
            "c6": r["c6"],
            "code": r["c6"],
            "name": r["name"],
            "orig_score": float(r["raw_v11_score"]),
            "stack_c50": float(r["score"]),
            "delta_thm": float(r["s20_theme_delta"]),
            "s20cm_F01_open_gap": float(r["f01_open_gap"]),
            "s20cm_F02_rfm_le20": float(sf.get("F02_rfm", 0)),
            "s20cm_F03_dist3d30_ge10": float(sf.get("F03_dist3d30", 0)),
            "s20cm_F04_zt60d_ge2": float(sf.get("F04_zt60d", 0)),
            "s20cm_F05_seal_ratio_ge10_pen": float(sf.get("F05_seal10", 0)),
            "s20cm_F06_inst_net_pos": float(sf.get("F06_inst", 0)),
            "s20cm_F07_mkt10_zt_gt55": float(sf.get("F07_mkt10", 0)),
            "s20cm_F08_yizi20_siphon_pen": float(r["f08_yizi20_siphon"]),
            "s20cm_F09_monday_pen": float(sf.get("F09_mon", 0)),
            "phy_open_pct": float(r["open_pct"]),
            "phy_rfm": float(r["real_free_mcap"]),
            "phy_dist3d30": float(r["dist_3d30"]),
            "phy_zt60d": float(r["zt_cnt_60d"]),
            "phy_seal_ratio": float(r["zt_seal_ratio"]),
            "phy_inst_net_wan": float(r["lhb_inst_net"]),
            "phy_mkt10_zt": float(r["mkt10_zt_cnt"]),
            "phy_mkt20_yz0925": float(1.0 if r["f08_yizi20_siphon"] < 0 else 0.0),
            "phy_is_mon": float(1.0 if r["is_monday"] else 0.0),
            "phy_m1_nosiphon": float(1.0 if int(tf_s.get("M1_pion_nosiphon", 0) or 0) > 0 else 0.0),
            "phy_m1_orphan": float(1.0 if int(tf_s.get("M1_orphan", 0) or 0) < 0 else 0.0),
            "phy_m4_peer_open": float(r["s20_peer_open_avg"] if r.get("s20_peer_open_avg") is not None else 0.0),
            "o2t1c_030": lu_o2t1c.get((r["buy_date"], r["c6"]), np.nan),
            "o2t0c_030": lu_o2t0c.get((r["buy_date"], r["c6"]), np.nan),
        }
        tf_rows.append(row_d)
    tf_df = pd.DataFrame(tf_rows)
    if not tf_df.empty:
        tf_df = tf_df.merge(pit_lu, on=["buy_date", "c6"], how="left")
    return d20.reset_index(drop=True), tf_df


def build_mode_bundle(mode: str, pq_full: pd.DataFrame, tf_data: dict | None = None) -> Path:
    t0 = time.time()
    is_trunc = (mode == "trunc2024")
    max_dt = "2024-12-31" if is_trunc else "2026-11-16"
    print(f"\n[Step 0 Builder mode={mode}, max_dt={max_dt}] Loading upstream caches...", flush=True)

    c_assets = pickle.load(open(DEEP_DIR / f"_cache/research_assets_{'trunc2024' if is_trunc else 'full'}.pkl", "rb"))
    vp_v232 = pickle.load(open(V25_MIRROR_DIR / f"_cache/vp_v232_{'trunc2024' if is_trunc else 'full'}.pkl", "rb"))
    feat_dict = pickle.load(open(V231_DIR / f"_cache/pit_features_{'trunc2024' if is_trunc else 'full'}.pkl", "rb"))
    rd38_full = pickle.load(open(RD038_DIR / "_cache/rd038_master_cache.pkl", "rb"))

    if is_trunc:
        reg_trunc = v22_trunc.s0.build_regime_table(end_cutoff=max_dt)
        reg_idx = v22.cm49.build_2d_states(reg_trunc, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
        rd38_use = v22_trunc.build_trunc_master_cache(rd38_full)
        dirA_raw = v22_trunc.build_trunc_dira_raw(rd38_use["cal_5y"])
    else:
        reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
        reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
        rd38_use = rd38_full
        dirA_raw = pd.read_parquet(SIM / "backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual/dirA_pass_Risk7D2_Tight80_raw.parquet")
    del rd38_full

    c_v22 = v22.apply_v22_modifications(rd38_use, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    cal_5y = c_assets["cal_5y"]
    d2i_cal = {d: i for i, d in enumerate(cal_5y)}

    # Build raw_open_map for 5m bar scaling
    raw_open_map = {}
    for c6, dc in c_assets["daily_by_code"].items():
        for i_d, dt_s in enumerate(dc["dates"]):
            op = float(dc["open_raw"][i_d])
            if op > 0:
                raw_open_map[(c6, dt_s)] = op

    # Identify all missing 5m bar pairs for:
    #   - 20cm (all rows in rd38_use[20cm], D0..D3 where high>=7.5% or all D1/D2)
    #   - 2to3 (orig_score >= 86 or ml >= 86, D0..D3)
    #   - 3to4 (orig_score >= 88 or ml >= 88, D0..D3)
    needed_pairs = set()
    bs_needed_pairs = set()
    d20_u = rd38_use["pools_ext"]["20cm"]
    for r in d20_u[d20_u["buy_date"].between("2021-11-16", max_dt)].itertuples(index=False):
        c6 = str(r.code).zfill(6)
        bd = str(r.buy_date)[:10]
        i0 = d2i_cal.get(bd)
        dc = c_assets["daily_by_code"].get(c6)
        if i0 is None:
            continue
        for off in (1, 2, 3):
            if i0 + off < len(cal_5y):
                dk = cal_5y[i0 + off]
                needed_pairs.add((c6, dk))
                if dc is not None and dk in dc["d2i"]:
                    kd = dc["d2i"][dk]
                    pck = ise.prev_close_raw_adj(dc, kd)
                    if off == 1 and pck > 0 and (float(dc["high_raw"][kd]) / pck - 1.0) >= 0.075:
                        bs_needed_pairs.add((c6, dk))

    d23_u = c_v22["pools_ext"]["2to3"]
    sc23_ml = c_v22["other5_variants"]["2to3"]["m2_pair_cold45_d15"]["score"]
    m23_need = d23_u["buy_date"].between("2021-11-16", max_dt).to_numpy(bool) & ((d23_u["orig_score"].to_numpy(float) >= 88.0) | (sc23_ml >= 88.0))
    for r in d23_u[m23_need].itertuples(index=False):
        c6 = str(r.code).zfill(6)
        i0 = d2i_cal.get(str(r.buy_date)[:10])
        dc = c_assets["daily_by_code"].get(c6)
        if i0 is not None:
            for off in (0, 1, 2, 3):
                if i0 + off < len(cal_5y):
                    dk = cal_5y[i0 + off]
                    needed_pairs.add((c6, dk))
                    if off == 1 or (off == 2 and dc is not None and str(r.buy_date)[:10] in dc["d2i"] and bool(dc["is_zt"][dc["d2i"][str(r.buy_date)[:10]]])):
                        bs_needed_pairs.add((c6, dk))

    d34_u = c_v22["pools_ext"]["3to4"]
    sc34_ml = c_v22["other5_variants"]["3to4"]["m4_4way_bl15"]["score"]
    m34_need = d34_u["buy_date"].between("2021-11-16", max_dt).to_numpy(bool) & ((d34_u["orig_score"].to_numpy(float) >= 88.0) | (sc34_ml >= 88.0))
    for r in d34_u[m34_need].itertuples(index=False):
        c6 = str(r.code).zfill(6)
        i0 = d2i_cal.get(str(r.buy_date)[:10])
        if i0 is not None:
            for off in (0, 1, 2, 3):
                if i0 + off < len(cal_5y):
                    dk = cal_5y[i0 + off]
                    needed_pairs.add((c6, dk))
                    if off in (0, 1):
                        bs_needed_pairs.add((c6, dk))

    print(f"  Augmenting 5m bars for {len(needed_pairs)} pairs (bs_critical={len(bs_needed_pairs)}) <= {max_dt}...", flush=True)
    b5m_aug = load_missing_5m_bars(c_assets["b5m"], needed_pairs, bs_needed_pairs, raw_open_map, max_dt=max_dt, allow_baostock=(not is_trunc))
    c_assets_aug = {**c_assets, "b5m": b5m_aug}

    # Compute raw base pools from stock_flow_chip_pit strictly <= max_dt (or 2026-12-03 for full)
    pq_slice = pq_full[pq_full["date"] <= max_dt] if is_trunc else pq_full
    raw_pools, lu_o2t1c, lu_o2t0c = compute_raw_base_pools(pq_slice)

    # Enrich 20cm pool
    d20_raw = rd38_use["pools_ext"]["20cm"].copy()
    d20_raw["stack_c50"] = rd38_use["sc20_aligned"]["stack_c50_avg"]
    tf_20cm_list = tf_data["cands_20cm"] if (tf_data is not None and not is_trunc) else []
    df20_hist, df20_tf = enrich_20cm_from_pit(d20_raw, pq_slice, tf_20cm_list, feat_dict["20cm"], lu_o2t1c, lu_o2t0c)

    # Simulate V25.0 20cm exit (trail 13:15) on ALL 20cm_hist rows so every candidate has exact V25 net_ret_030 & net_ret_080!
    cfg20_v25 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    cal_set = set(cal_5y)
    r30_v25, r80_v25, ex_dt_v25, ex_hh_v25, rsn_v25, mtm30_v25, mtm80_v25 = [], [], [], [], [], [], []
    for row in df20_hist.to_dict("records"):
        res30 = ise.sim_trade_causal(row, "20cm", c_assets_aug, cfg20_v25, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
        res80 = ise.sim_trade_causal(row, "20cm", c_assets_aug, cfg20_v25, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=True)
        r30_v25.append(float(res30["net_ret"]))
        r80_v25.append(float(res80["net_ret"]))
        ex_dt_v25.append(res30["exit_date"])
        ex_hh_v25.append(int(res30["exit_hhmm"]))
        rsn_v25.append(res30["exit_reason"])
        mtm30_v25.append(res30["mtm_pairs_json"])
        mtm80_v25.append(res80["mtm_pairs_json"])
    df20_hist["v25_net_ret_030"] = r30_v25
    df20_hist["v25_net_ret_080"] = r80_v25
    df20_hist["v25_exit_date"] = ex_dt_v25
    df20_hist["v25_exit_hhmm"] = ex_hh_v25
    df20_hist["v25_exit_reason"] = rsn_v25
    df20_hist["v25_mtm_030"] = mtm30_v25
    df20_hist["v25_mtm_080"] = mtm80_v25

    # Enrich pry pool (all 759 rd38 rows + P2 mask + o2t1c + reg_idx mkt10/dt)
    dpry = c_v22["pools_ext"]["pry"].copy()
    dpry["c6"] = dpry["code"].astype(str).str.zfill(6)
    dpry["buy_date"] = dpry["buy_date"].astype(str).str[:10]
    dpry = dpry[dpry["buy_date"].between("2021-11-16", max_dt)].copy().reset_index(drop=True)
    dpry["p2_pass"] = dpry["can_buy_hygiene"].fillna(True).to_numpy(bool)
    dpry["dt_cnt_t1"] = dpry["buy_date"].map(reg_idx["dt_cnt_t1"].to_dict()).fillna(0.0)
    dpry["o2t1c_030"] = [lu_o2t1c.get((r.buy_date, r.c6), np.nan) for r in dpry.itertuples(index=False)]
    dpry["o2t0c_030"] = [lu_o2t0c.get((r.buy_date, r.c6), np.nan) for r in dpry.itertuples(index=False)]

    out_obj = {
        "mode": mode,
        "max_dt": max_dt,
        "cal_5y": cal_5y,
        "c300_ret": c_assets["c300_ret"],
        "c1k_ret": c_assets["c1k_ret"],
        "c_assets_aug": c_assets_aug,
        "vp_v232": vp_v232,
        "c_v22": c_v22,
        "reg_idx": reg_idx,
        "raw_pools": raw_pools,
        "lu_o2t1c": lu_o2t1c,
        "lu_o2t0c": lu_o2t0c,
        "df20_hist": df20_hist,
        "df20_tf": df20_tf,
        "dpry_hist": dpry,
        "tf_data": tf_data if not is_trunc else None,
    }
    out_p = CACHE_DIR / f"rebuild_assets_{mode}.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(out_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [SAVED] {out_p.name} ({out_p.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return out_p


def main() -> None:
    t0 = time.time()
    pq_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "ret_5d", "ret_20d", "dd_from_20d_high", "dist_ma5", "dist_ma20",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct",
    ]
    pq_full = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=pq_cols)
    cal_all = sorted(pq_full["date"].unique())

    print("[Step 0] Extracting True-Future (2026-11-12 .. 2026-12-03) causal candidate pools...", flush=True)
    tf_data = extract_true_future_all_cands(pq_full, cal_all)
    print(f"  True-Future cands: 20cm={len(tf_data['cands_20cm'])}, pry={len(tf_data['cands_pry'])}, 2to3={len(tf_data['cands_2to3'])}, 3to4={len(tf_data['cands_3to4'])}", flush=True)

    build_mode_bundle("full", pq_full, tf_data=tf_data)
    build_mode_bundle("trunc2024", pq_full, tf_data=None)
    print(f"\n[Step 0 ALL DONE in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
