#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_audit_baseline_and_coverage.py
Step 1: Reconstruct V23.1 Full baseline (274 trades / 110.2e9x), audit exact 5m/1m bar coverage
(v15_complete vs local_union vs full_with_baostock vs qmt_1m) across all 8 strategies,
and compute Theoretical Scissors (Peak vs Close vs Actual).
Zero yfinance (D12). Read-only on all upstream files.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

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
E3_R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"
E3_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"

for _p in (str(V231_DIR), str(TEN_DIR), str(RD038_DIR), str(P3_V22_DIR), str(E3_R1_DIR), str(E3_500_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = E3_R1_DIR / "_cache"
import step0_prepare_ten_strategy_assets as s0_ten  # noqa: E402
import step4_v231_fusion_sim as s4_v231  # noqa: E402


LOCAL_5M_FILES = [
    ("v15_complete", SIM / "data/cand_5m_bars_v15_complete.parquet"),
    ("rd039_bs_patch", SIM / "backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet"),
    ("slip_patch", SIM / "output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet"),
    ("gt60_patch", SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet"),
    ("open_miss_bf", SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet"),
    ("rd043_bs", SIM / "backtests_astock2/rd043_tail_rush_arbitrage_20261126/rd043_baostock_5m_exec_sample.parquet"),
    ("rd052_5m", SIM / "backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet"),
    ("rd053_5m", SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet"),
    ("e3h_r2_5m", SIM / "backtests_astock/rd_human_opt_20261203/e3_human_r2/_cache/e3h_r2_5m_bars_full.parquet"),
    ("e3_r10_5m", SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec/_cache/r10_5m_bars_full.parquet"),
    ("e2_r2_5m", SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2/_cache/r2_trades_5m.parquet"),
]
BACKFILL_5M = CACHE_DIR / "baostock_5m_v231_backfill.parquet"


def load_intraday_indexes(needed_codes: set[str], raw_open_map: dict[tuple[str, str], float]) -> dict[str, Any]:
    """Load 5m bars (separating v15_complete, local_union, and full_with_baostock) and 1m bars."""
    b5m_v15: dict[tuple[str, str], np.ndarray] = {}
    b5m_union: dict[tuple[str, str], np.ndarray] = {}
    b5m_full: dict[tuple[str, str], np.ndarray] = {}
    src_counts: dict[str, int] = {}

    def _add_arr(dst: dict, c6: str, dt: str, arr: np.ndarray) -> bool:
        k = (c6, dt)
        if k in dst or arr is None or len(arr) == 0:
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

    files_to_load = list(LOCAL_5M_FILES) + [("v231_bs_backfill", BACKFILL_5M)]
    for tag, fpath in files_to_load:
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
            if tag == "v15_complete":
                _add_arr(b5m_v15, c6, dt, arr)
            if tag != "v231_bs_backfill":
                _add_arr(b5m_union, c6, dt, arr)
            if _add_arr(b5m_full, c6, dt, arr):
                added += 1
        src_counts[tag] = added

    sub2_p = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/sub2_5m_bars_cache.pkl"
    if sub2_p.exists():
        sub2 = pickle.load(open(sub2_p, "rb"))
        added = 0
        for k, v in sub2.items():
            c6, dt = str(k[0]).zfill(6), str(k[2])[:10]
            if c6 in needed_codes and isinstance(v, pd.DataFrame) and not v.empty:
                sub = v[v["date"] == dt] if "date" in v.columns else v
                if not sub.empty:
                    hh = sub["hhmm"].astype(str).str.replace(":", "").astype(int).to_numpy(dtype=np.float64)
                    arr = np.column_stack([
                        hh, sub["open"].to_numpy(float), sub["high"].to_numpy(float),
                        sub["low"].to_numpy(float), sub["close"].to_numpy(float),
                        sub["volume"].to_numpy(float), sub["amount"].to_numpy(float),
                    ])
                    _add_arr(b5m_union, c6, dt, arr)
                    if _add_arr(b5m_full, c6, dt, arr):
                        added += 1
        src_counts["sub2_pkl"] = added

    b1m: dict[tuple[str, str], np.ndarray] = {}
    p1m = SIM / "data/qmt_1y_1m_bars_202512_202611.parquet"
    if p1m.exists():
        df1 = pd.read_parquet(p1m, columns=["c6", "dt", "hhmm", "open", "high", "low", "close", "volume", "amount"])
        df1["c6"] = df1["c6"].astype(str).str[:6].str.zfill(6)
        df1 = df1[df1["c6"].isin(needed_codes)].sort_values(["c6", "dt", "hhmm"])
        for (c6, dt), grp in df1.groupby(["c6", "dt"], sort=False):
            arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
            _add_arr(b1m, c6, str(dt)[:10], arr)

    return {"b5m_v15": b5m_v15, "b5m_union": b5m_union, "b5m_full": b5m_full, "b1m": b1m, "src_counts": src_counts}


def build_raw_open_and_daily(d_full: dict[str, Any], codes: set[str]) -> tuple[dict[tuple[str, str], float], dict[str, dict[str, Any]]]:
    """Extract raw open map and per-code daily arrays from d_full."""
    dates = [str(x)[:10] for x in d_full["dates"]]
    d2i = d_full["d2i"]
    c2j = d_full["c2j"]
    raw_open_map: dict[tuple[str, str], float] = {}
    daily_by_code: dict[str, dict[str, Any]] = {}
    for c6 in codes:
        if c6 not in c2j:
            continue
        j = c2j[c6]
        o_r = d_full["open_raw"][:, j]
        h_r = d_full["high_raw"][:, j]
        l_r = d_full["low_raw"][:, j]
        c_r = d_full["close_raw"][:, j]
        ao = d_full["adj_open"][:, j]
        ah = d_full["adj_high"][:, j]
        al = d_full["adj_low"][:, j]
        ac = d_full["adj_close"][:, j]
        pac = d_full["prev_adj_c"][:, j]
        ht = d_full["has_trade"][:, j]
        izt = d_full["is_zt"][:, j]
        ildt = d_full["is_locked_dt"][:, j]
        zt_px = d_full["zt_px"][:, j]
        dt_px = d_full["dt_px"][:, j]
        adjf = np.where(c_r > 0, ac / c_r, 1.0)
        for ti, dt_s in enumerate(dates):
            if dt_s >= "2021-01-01" and ht[ti] and o_r[ti] > 0:
                raw_open_map[(c6, dt_s)] = float(o_r[ti])
        daily_by_code[c6] = {
            "dates": dates, "d2i": d2i,
            "open_raw": o_r, "high_raw": h_r, "low_raw": l_r, "close_raw": c_r,
            "ao": ao, "ah": ah, "al": al, "ac": ac, "pac": pac, "adjf": adjf,
            "ht": ht, "is_zt": izt, "is_ldt": ildt, "zt_px": zt_px, "dt_px": dt_px,
        }
    return raw_open_map, daily_by_code


def audit_pool_coverage_and_scissors(
    pool_df: pd.DataFrame,
    strat_name: str,
    b5m_v15: dict,
    b5m_union: dict,
    b5m_full: dict,
    b1m: dict,
    daily_by_code: dict,
    cal_5y: list[str],
    d2i_cal: dict[str, int],
    fee_rt: float = 0.0030,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute exact 5m/1m coverage and Theoretical Scissors on holding windows."""
    if pool_df.empty:
        return {"n": 0}, pd.DataFrame()

    rows = []
    for r in pool_df.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        ed = str(r.exit_date)[:10]
        bi = d2i_cal.get(bd)
        ei = d2i_cal.get(ed)
        if bi is None or ei is None or ei <= bi:
            continue

        if strat_name in ("jiushi", "fangong") and hasattr(r, "legs_json") and r.legs_json:
            legs = json.loads(r.legs_json)
            for lg in legs:
                c6 = str(lg["code6"]).zfill(6)
                ed_lg = str(lg["exit_date"])[:10]
                ei_lg = d2i_cal.get(ed_lg, ei)
                rows.append(_analyze_single_trade(
                    c6, str(lg["name"]), bd, int(r.buy_hhmm), ed_lg, int(lg["exit_hhmm"]),
                    float(lg["net_ret"]), float(r.score), strat_name, bi, ei_lg,
                    b5m_v15, b5m_union, b5m_full, b1m, daily_by_code, cal_5y, fee_rt,
                    buy_px_adj=float(lg["p_in"]),
                ))
        else:
            c6 = str(r.code6).zfill(6)
            rows.append(_analyze_single_trade(
                c6, str(getattr(r, "name", "")), bd, int(r.buy_hhmm), ed, int(r.exit_hhmm),
                float(r.net_ret), float(r.score), strat_name, bi, ei,
                b5m_v15, b5m_union, b5m_full, b1m, daily_by_code, cal_5y, fee_rt,
                buy_px_adj=None,
            ))

    df = pd.DataFrame([x for x in rows if x is not None])
    if df.empty:
        return {"n": 0}, df

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "cov_b0_v15_pct": round(float(sub["has_b0_v15"].mean() * 100.0), 1),
            "cov_b0_union_pct": round(float(sub["has_b0_union"].mean() * 100.0), 1),
            "cov_b0_full_pct": round(float(sub["has_b0_full"].mean() * 100.0), 1),
            "cov_t1_v15_pct": round(float(sub["has_t1_v15"].mean() * 100.0), 1),
            "cov_t1_union_pct": round(float(sub["has_t1_union"].mean() * 100.0), 1),
            "cov_t1_full_pct": round(float(sub["has_t1_full"].mean() * 100.0), 1),
            "cov_hold_days_v15_pct": round(float(sub["hold_days_v15"].sum() / max(1, sub["hold_days_tot"].sum()) * 100.0), 1),
            "cov_hold_days_union_pct": round(float(sub["hold_days_union"].sum() / max(1, sub["hold_days_tot"].sum()) * 100.0), 1),
            "cov_hold_days_full_pct": round(float(sub["hold_days_full"].sum() / max(1, sub["hold_days_tot"].sum()) * 100.0), 1),
            "cov_1m_2512_2611_pct": round(float(sub.loc[sub["in_1m_win"], "has_t1_1m"].mean() * 100.0), 1) if sub["in_1m_win"].any() else None,
            "n_1m_win": int(sub["in_1m_win"].sum()),
            "wr_pct": round(float((sub["actual_ret"] > 0).mean() * 100.0), 1),
            "actual_mean_pct": round(float(sub["actual_ret"].mean() * 100.0), 2),
            "t1_close_mean_pct": round(float(sub["t1_close_ret"].mean() * 100.0), 2),
            "ed_close_mean_pct": round(float(sub["ed_close_ret"].mean() * 100.0), 2),
            "max_peak_mean_pct": round(float(sub["max_peak_ret"].mean() * 100.0), 2),
            "min_trough_mean_pct": round(float(sub["min_trough_ret"].mean() * 100.0), 2),
            "peak_giveback_pp": round(float((sub["max_peak_ret"] - sub["actual_ret"]).mean() * 100.0), 2),
            "pct_exit_lt1500": round(float((sub["exit_hhmm"] < 1500).mean() * 100.0), 1),
            "pct_hit_p5_peak": round(float((sub["max_peak_ret"] >= 0.05).mean() * 100.0), 1),
            "pct_hit_p8_giveback_gt3": round(float(((sub["max_peak_ret"] >= 0.08) & (sub["max_peak_ret"] - sub["actual_ret"] >= 0.03)).mean() * 100.0), 1),
            "avg_hold_days": round(float(sub["hold_days_tot"].mean()), 2),
        }

    summary = {
        "ALL": _agg(df),
        "IS_21_24": _agg(df[df["buy_date"] <= "2024-12-31"]),
        "OOS_25_26": _agg(df[df["buy_date"] >= "2025-01-01"]),
        "Y2025": _agg(df[df["buy_date"].between("2025-01-01", "2025-12-31")]),
        "Y2026": _agg(df[df["buy_date"] >= "2026-01-01"]),
    }
    return summary, df


def _analyze_single_trade(
    c6: str, name: str, bd: str, bh: int, ed: str, eh: int,
    actual_ret: float, score: float, strat: str, bi: int, ei: int,
    b5m_v15: dict, b5m_union: dict, b5m_full: dict, b1m: dict, daily_by_code: dict, cal_5y: list[str],
    fee_rt: float, buy_px_adj: float | None = None,
) -> dict[str, Any] | None:
    dc = daily_by_code.get(c6)
    if dc is None or bd not in dc["d2i"] or ed not in dc["d2i"]:
        return None
    d_bi = dc["d2i"][bd]
    d_ei = dc["d2i"][ed]
    if d_ei <= d_bi:
        return None

    if buy_px_adj is not None and buy_px_adj > 0:
        b_adj = buy_px_adj
    elif bh <= 925:
        b_adj = float(dc["ao"][d_bi])
    elif eh == 1500:
        b_adj = float(dc["ac"][d_ei]) * (1.0 - fee_rt) / max(1e-6, 1.0 + actual_ret)
    elif eh == 925:
        b_adj = float(dc["ao"][d_ei]) * (1.0 - fee_rt) / max(1e-6, 1.0 + actual_ret)
    else:
        b_adj = float(dc["ac"][d_bi])

    hold_dts = [dc["dates"][k] for k in range(d_bi + 1, d_ei + 1)]
    t1_dt = hold_dts[0]
    in_1m_win = ("2025-12-04" <= t1_dt <= "2026-11-20")

    ah_slice = dc["ah"][d_bi + 1 : d_ei + 1]
    al_slice = dc["al"][d_bi + 1 : d_ei + 1]
    valid_h = ah_slice[np.isfinite(ah_slice) & (ah_slice > 0)]
    valid_l = al_slice[np.isfinite(al_slice) & (al_slice > 0)]
    max_ah = float(np.max(valid_h)) if len(valid_h) else b_adj
    min_al = float(np.min(valid_l)) if len(valid_l) else b_adj
    t1_ac = float(dc["ac"][d_bi + 1]) if np.isfinite(dc["ac"][d_bi + 1]) else b_adj
    ed_ac = float(dc["ac"][d_ei]) if np.isfinite(dc["ac"][d_ei]) else b_adj

    return {
        "strategy": strat, "code6": c6, "name": name, "buy_date": bd, "buy_hhmm": bh,
        "exit_date": ed, "exit_hhmm": eh, "score": score,
        "actual_ret": actual_ret,
        "t1_close_ret": (t1_ac / b_adj) * (1.0 - fee_rt) - 1.0,
        "ed_close_ret": (ed_ac / b_adj) * (1.0 - fee_rt) - 1.0,
        "max_peak_ret": (max_ah / b_adj) * (1.0 - fee_rt) - 1.0,
        "min_trough_ret": (min_al / b_adj) * (1.0 - fee_rt) - 1.0,
        "hold_days_tot": len(hold_dts),
        "hold_days_v15": sum((c6, dt) in b5m_v15 for dt in hold_dts),
        "hold_days_union": sum((c6, dt) in b5m_union for dt in hold_dts),
        "hold_days_full": sum((c6, dt) in b5m_full for dt in hold_dts),
        "has_b0_v15": (c6, bd) in b5m_v15,
        "has_b0_union": (c6, bd) in b5m_union,
        "has_b0_full": (c6, bd) in b5m_full,
        "has_t1_v15": (c6, t1_dt) in b5m_v15,
        "has_t1_union": (c6, t1_dt) in b5m_union,
        "has_t1_full": (c6, t1_dt) in b5m_full,
        "in_1m_win": in_1m_win,
        "has_t1_1m": (c6, t1_dt) in b1m,
    }


def main() -> None:
    t0 = time.time()
    print("[Step 0] Loading V23.1 Full caches and reconstructing baseline...", flush=True)
    px = pickle.load(open(TEN_CACHE / "px_compact_full.pkl", "rb"))
    v23_base = pickle.load(open(TEN_CACHE / "v23_pools_full.pkl", "rb"))
    rd38 = pickle.load(open(RD038_DIR / "_cache/rd038_master_cache.pkl", "rb"))
    feat_full = pickle.load(open(V231_CACHE / "pit_features_full.pkl", "rb"))
    d_full = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)

    extra_codes = set(px["codes"]) | set(feat_full["fangong"]["c6"]) | set(feat_full["20cm"]["c6"]) | set(feat_full["high"]["c6"]) | set(feat_full["ut_high"]["c6"])
    px = s0_ten._build_compact_px(d_full, extra_codes, "2020-08-24", "2026-12-01")
    cal_5y = v23_base["cal_5y"]
    d2i_cal = {d: i for i, d in enumerate(cal_5y)}

    vp_v231 = s4_v231.build_modified_v23_pools(
        v23_base, rd38, feat_full, d_full,
        mode_20="filter_puresort", mode_hi="dual_m1bonus", use_fg_5f=True,
        fees=("030", "050", "080"),
    )
    sr_v231 = sim.run_ten_strategy_single_slot(cal_5y, px, vp_v231, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    tdf = sr_v231["trades_df"]
    print(f"  [PARITY] V23.1 Full n={len(tdf)}, nav={np.prod(1+sr_v231['dr']):.4e}x", flush=True)

    blk030 = vp_v231["pools_by_fee"]["030"]
    all_codes = set(blk030["pool6"]["code6"].astype(str).str.zfill(6))
    all_codes |= set(blk030["ep45"]["code6"].astype(str).str.zfill(6))
    for lg_j in blk030["fangong"]["legs_json"]:
        for lg in json.loads(lg_j):
            all_codes.add(str(lg["code6"]).zfill(6))

    raw_open_map, daily_by_code = build_raw_open_and_daily(d_full, all_codes)
    idx_5m1m = load_intraday_indexes(all_codes, raw_open_map)
    print(f"  [5m/1m Loaded] src_counts={idx_5m1m['src_counts']} | b1m={len(idx_5m1m['b1m'])} pairs", flush=True)

    p6 = blk030["pool6"]
    standalone_pools = {
        "3to4": p6[p6["strategy"] == "3to4"],
        "20cm": p6[p6["strategy"] == "20cm"],
        "high": p6[p6["strategy"] == "high"],
        "1to2": p6[p6["strategy"] == "1to2"],
        "2to3": p6[p6["strategy"] == "2to3"],
        "4to5": blk030["ep45"],
        "fangong": blk030["fangong"],
        "pry": p6[p6["strategy"] == "pry"],
    }

    audit_out: dict[str, Any] = {"src_counts": idx_5m1m["src_counts"], "standalone": {}, "merged_v231": {}}
    all_diag_rows = []
    print("\n=== STANDALONE POOL COVERAGE (v15 / local_union / after_backfill) & SCISSORS ===")
    for st, pdf in standalone_pools.items():
        sm, ddf = audit_pool_coverage_and_scissors(
            pdf, st, idx_5m1m["b5m_v15"], idx_5m1m["b5m_union"], idx_5m1m["b5m_full"], idx_5m1m["b1m"],
            daily_by_code, cal_5y, d2i_cal, fee_rt=0.0030,
        )
        audit_out["standalone"][st] = sm
        if not ddf.empty:
            ddf["scope"] = "standalone"
            all_diag_rows.append(ddf)
        a = sm.get("ALL", {})
        if a.get("n", 0) > 0:
            print(
                f"  {st:8s} n={a['n']:3d} | hold_5m: v15={a['cov_hold_days_v15_pct']:5.1f}% uni={a['cov_hold_days_union_pct']:5.1f}% full={a['cov_hold_days_full_pct']:5.1f}% "
                f"| t1_full={a['cov_t1_full_pct']:5.1f}% | act={a['actual_mean_pct']:+5.2f}% pk={a['max_peak_mean_pct']:+5.2f}% gb={a['peak_giveback_pp']:4.2f}pp"
            )

    print("\n=== MERGED V23.1 FULL SINGLE-SLOT COVERAGE & SCISSORS ===")
    for st in ["3to4", "20cm", "high", "1to2", "2to3", "4to5", "jiushi", "pry"]:
        sub_m = tdf[tdf["strategy"] == st]
        sm, _ = audit_pool_coverage_and_scissors(
            sub_m, st, idx_5m1m["b5m_v15"], idx_5m1m["b5m_union"], idx_5m1m["b5m_full"], idx_5m1m["b1m"],
            daily_by_code, cal_5y, d2i_cal, fee_rt=0.0030,
        )
        audit_out["merged_v231"][st] = sm
        a = sm.get("ALL", {})
        if a.get("n", 0) > 0:
            print(
                f"  {st:8s} n={a['n']:3d} | hold_5m: v15={a['cov_hold_days_v15_pct']:5.1f}% uni={a['cov_hold_days_union_pct']:5.1f}% full={a['cov_hold_days_full_pct']:5.1f}% "
                f"| act={a['actual_mean_pct']:+5.2f}% pk={a['max_peak_mean_pct']:+5.2f}% gb={a['peak_giveback_pp']:4.2f}pp"
            )

    (OUT_DIR / "step0_coverage_and_scissors.json").write_text(
        json.dumps(met.sanitize_json(audit_out), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if all_diag_rows:
        pd.concat(all_diag_rows, ignore_index=True).to_parquet(CACHE_DIR / "step0_diag_trades.parquet", index=False)
    print(f"\n[Step 0 DONE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
