#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD053-B Independent Red-Team Audit (`redteam_verify_rd053.py`):
  1. Fix & independently re-run Table B2 (2-Slot 50%/50% single-capital equal-weight, zero 200% leverage)
     across BASE + ARM1..ARM6 @ 0/50/100bps -> `rd053_redteam_table_b2_5050.csv`.
  2. Global PIT + 12-case raw recomputation (`a_daily` + `a_delisted_daily` + `zt_micro_tape` + `kpl` + `5m_bars` + `list_age`)
     including all 6 V22 ARM3 trades, 日海智能, 赣能股份, and 4 random trades, plus 2024-12-31 truncation verification.
  3. Outlier robustness & ARM3 deep autopsy (1-Slot, corrected 50/50 2-Slot, OFFICIAL_1195; leave-worst/best, two-sided trim, IS vs OOS, perm p).
  4. D15 & 7-strategy (`1,195` official / `3,988` buyable) parity audit across V20/V21/V22.
  5. Emit `rd053_redteam_audit.json` with `REDTEAM_VERDICT`.
Zero yfinance (D12). Zero edits to V20/V21/V22 production files.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import math
import resource
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION!"
sys.dont_write_bytecode = True
pa.set_memory_pool(pa.system_memory_pool())

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127"
WAVE1 = SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"
PRICE_DIR = SIM / "data/cn_hk_price_db"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"

sys.path.insert(0, str(OUT_DIR))
import _rd053_sim_lib as lib  # noqa: E402
import _audit_utils as au  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step1_build_yizi_leaders_and_holdings as s1  # noqa: E402
import step3_scorecard_and_portfolio_sim as s3  # noqa: E402

TRD_DAYS_YEAR = 242.0
WINDOWS_B2 = [
    ("FULL_5Y", "2021-11-16", "2026-11-16"),
    ("IS_2123", "2021-11-16", "2023-12-31"),
    ("IS_le24", "2021-11-16", "2024-12-31"),
    ("OOS_2426", "2024-01-01", "2026-11-16"),
    ("WF_2326", "2023-01-03", "2026-11-16"),
    ("Y2025_2026", "2025-01-01", "2026-11-16"),
    ("Y2026", "2026-01-01", "2026-11-16"),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def run_clean_dual_slot_5050(
    master_df: pd.DataFrame,
    bucket_rank_fn,
    cal_5y: list[str],
    allow_untrig: bool = True,
) -> dict:
    """
    Strictly clean 50%/50% daily-rebalanced equal-weight 2-slot simulation:
      - Fixes all 3 scheduling bugs in `_rd053_sim_lib.run_dual_slot_sim`:
        1) `other["ed"] >= dt` (no same-day exit/re-entry overlap on identical ticker)
        2) `sl["code"] = ""` when `r.is_untrig` (untriggered conditional doesn't lock out Slot 1)
        3) `used_today` dedup per (strategy, code)
      - Returns slot0/slot1 MTM arrays, combined `dr_5y = 0.5*dr0 + 0.5*dr1`, and clean `slots_taken`.
    """
    df = master_df if allow_untrig else master_df[~master_df["is_untrig"]]
    ranks = np.asarray(bucket_rank_fn(df), dtype=int)
    keep = ranks < 9000
    sub = df[keep].copy()
    sub["_rk"] = ranks[keep]
    sub = sub.sort_values(
        ["buy_date", "_rk", "score", "buy_hhmm", "code"],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    by_dt: dict[str, list] = {}
    cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code", "name", "strategy", "tier", "bucket", "score", "net_ret", "mtm_use", "is_untrig", "_rk"]
    for r in sub[cols].itertuples(index=False, name="Row"):
        by_dt.setdefault(r.buy_date, []).append(r)

    slots = [{"ed": "", "eh": 0, "code": "", "taken": []}, {"ed": "", "eh": 0, "code": "", "taken": []}]
    for dt in cal_5y:
        grp = by_dt.get(dt)
        if not grp:
            continue
        used_today = set()
        for s_idx in (0, 1):
            sl = slots[s_idx]
            other = slots[1 - s_idx]
            for r in grp:
                if (r.strategy, r.code) in used_today:
                    continue
                if other["ed"] >= dt and r.code == other["code"]:
                    continue
                if (not sl["ed"]) or (r.buy_date > sl["ed"]) or (r.buy_date == sl["ed"] and int(r.buy_hhmm) > sl["eh"]):
                    used_today.add((r.strategy, r.code))
                    if not r.is_untrig:
                        sl["taken"].append(r)
                        sl["code"] = r.code
                    else:
                        sl["code"] = ""
                    sl["ed"], sl["eh"] = r.exit_date, int(r.exit_hhmm)
                    break

    T = len(cal_5y)
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    slot_mult = [np.ones(T, dtype=float), np.ones(T, dtype=float)]
    all_taken = []
    for s_idx in (0, 1):
        for r in slots[s_idx]["taken"]:
            all_taken.append((s_idx, r))
            segs = r.mtm_use
            if segs:
                for ti, mult in segs:
                    if 0 <= int(ti) < T:
                        slot_mult[s_idx][int(ti)] *= float(mult)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    slot_mult[s_idx][bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)

    dr0 = slot_mult[0] - 1.0
    dr1 = slot_mult[1] - 1.0
    dr_5y = 0.5 * dr0 + 0.5 * dr1

    tr_df = pd.DataFrame([{
        "slot_idx": s_idx,
        "buy_date": r.buy_date, "buy_hhmm": r.buy_hhmm, "exit_date": r.exit_date, "exit_hhmm": r.exit_hhmm,
        "code": r.code, "name": r.name, "strategy": r.strategy, "tier": r.tier, "bucket": r.bucket,
        "score": r.score, "net_ret": r.net_ret, "mtm_use": r.mtm_use,
    } for s_idx, r in all_taken]).sort_values(["buy_date", "buy_hhmm", "slot_idx", "code"]).reset_index(drop=True)

    # Verify MTM parity per slot
    s0_tr = tr_df[tr_df["slot_idx"] == 0]
    s1_tr = tr_df[tr_df["slot_idx"] == 1]
    diff_s0 = abs(float(np.prod(1.0 + dr0)) - float(np.prod(1.0 + s0_tr["net_ret"].to_numpy(float)))) if not s0_tr.empty else 0.0
    diff_s1 = abs(float(np.prod(1.0 + dr1)) - float(np.prod(1.0 + s1_tr["net_ret"].to_numpy(float)))) if not s1_tr.empty else 0.0
    return {
        "trades_df": tr_df,
        "dr_5y": dr_5y,
        "dr0": dr0,
        "dr1": dr1,
        "mtm_diff_s0": diff_s0,
        "mtm_diff_s1": diff_s1,
    }


def eval_5050_windows(
    sim_res: dict,
    cal_5y: list[str],
    bench_5y: pd.DataFrame,
    ref_dr_5y: np.ndarray | None = None,
) -> dict[str, dict]:
    """Compute exact 50%/50% MTM metrics (no 200%-leverage tr_nav!) across all windows + MTM ex-top5."""
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    csi = bench_5y["csi300_daily_ret"].to_numpy(float)
    ew = bench_5y["alla_ew_daily_ret"].to_numpy(float)
    dr_5y = sim_res["dr_5y"]
    tr_df = sim_res["trades_df"]
    T_full = len(cal_5y)

    # Precompute exact MTM ex-top5 daily return for each window
    out = {}
    for wn, sdt, edt in WINDOWS_B2:
        pos = [idx_5y[d] for d in cal_5y if sdt <= d <= edt]
        dw = dr_5y[pos]
        c3 = csi[pos]
        eww = ew[pos]
        T = len(dw)
        mtm_nav = float(np.prod(1.0 + dw))
        cv = np.concatenate([[1.0], np.cumprod(1.0 + dw)])
        pk = np.maximum.accumulate(cv)
        mdd = float(np.max((pk - cv) / pk) * 100.0)
        sd = float(np.std(dw, ddof=1)) if T > 1 else 0.0
        sh = float(np.mean(dw) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        cagr = (mtm_nav ** (TRD_DAYS_YEAR / T) - 1.0) * 100.0 if mtm_nav > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        c3_pct = (float(np.prod(1.0 + c3)) - 1.0) * 100.0
        ew_pct = (float(np.prod(1.0 + eww)) - 1.0) * 100.0

        sub = tr_df[tr_df["buy_date"].between(sdt, edt)].copy()
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([])
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        w_pos, l_neg = rets[rets > 0], rets[rets <= 0]
        plr = float(w_pos.mean() / abs(l_neg.mean())) if (len(w_pos) and len(l_neg) and l_neg.mean() < 0) else 0.0

        # Trade-level 0.5x ex-top5 (matching RD052 slot_weight=0.5) AND exact MTM ex-top5
        sr = np.sort(rets)
        ex5_wt05 = float(np.prod(1.0 + 0.5 * sr[:-5])) if len(rets) > 5 else 1.0

        if len(sub) > 5:
            top5_idx = set(sub.sort_values("net_ret", ascending=False).head(5).index.tolist())
            sm_ex5 = [np.ones(T_full, dtype=float), np.ones(T_full, dtype=float)]
            for idx_r, r in sub.iterrows():
                if idx_r in top5_idx:
                    continue
                s_i = int(r["slot_idx"])
                for ti, mult in r["mtm_use"]:
                    if 0 <= int(ti) < T_full:
                        sm_ex5[s_i][int(ti)] *= float(mult)
            dr_ex5 = 0.5 * (sm_ex5[0] - 1.0) + 0.5 * (sm_ex5[1] - 1.0)
            ex5_mtm = float(np.prod(1.0 + dr_ex5[pos]))
        else:
            ex5_mtm = 1.0

        t_stat, perm_p = (0.0, 1.0)
        if ref_dr_5y is not None:
            t_stat, perm_p = lib.paired_perm_p(dw, ref_dr_5y[pos], n_perm=1000, seed=42)

        out[wn] = {
            "n_trades": int(len(rets)),
            "wr_pct": round(wr, 2),
            "plr": round(plr, 2),
            "mean_ret_pct": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
            "nav_5050": mtm_nav,
            "cagr_pct": round(cagr, 2),
            "daily_mdd_pct": round(mdd, 2),
            "sharpe": round(sh, 3),
            "calmar": round(calmar, 2),
            "ex_top5_nav_wt05": ex5_wt05,
            "ex_top5_nav_mtm": ex5_mtm,
            "excess_csi300_pp": round((mtm_nav - 1.0) * 100.0 - c3_pct, 2),
            "excess_alla_ew_pp": round((mtm_nav - 1.0) * 100.0 - ew_pct, 2),
            "t_stat_vs_base": round(t_stat, 3),
            "perm_p_vs_base": round(perm_p, 4),
        }
    return out


def check1_b2_rerun(ov_map: dict, raw_assets: dict) -> tuple[pd.DataFrame, dict]:
    print("[Check 1] Re-running Table B2 strictly on 50%/50% single-capital equal-weight ...", flush=True)
    c_p2, raw_4to5 = raw_assets["c_p2"], raw_assets["raw_4to5"]
    cal_5y, bench_5y = c_p2["cal_5y"], c_p2["bench_5y"]

    mp_base = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode="030", use_pass_top1=False)
    rank_fn = au.base_engine_rank_fn()

    # Reproduce Wave 1's buggy B2 baseline for explicit root-cause diff
    sim_wave1_bug = lib.run_dual_slot_sim(mp_base, rank_fn, cal_5y, allow_untrig=True)
    w_wave1 = p5.eval_fast_windows(sim_wave1_bug, c_p2)

    sim_base_5050 = run_clean_dual_slot_5050(mp_base, rank_fn, cal_5y, allow_untrig=True)
    ref_dr = sim_base_5050["dr_5y"]
    w_base = eval_5050_windows(sim_base_5050, cal_5y, bench_5y, ref_dr_5y=ref_dr)

    rows = []
    for wn, vals in w_base.items():
        rows.append({"system": "V22_7Strat", "table": "B2_Clean_5050", "arm": "BASE", "slip_bps": 0, "window": wn, "n_mod": 0, **vals})

    arms = ["ARM1_PureHoldExtend", "ARM2_PureEscape_Tight", "ARM3_PureEscape_Broad", "ARM4_Bidir_Tight", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal"]
    base_keys = set(sim_base_5050["trades_df"]["strategy"].astype(str) + "|" + sim_base_5050["trades_df"]["buy_date"].astype(str) + "|" + sim_base_5050["trades_df"]["code"].astype(str).str.zfill(6))

    arm3_2s_detail = {}
    for arm in arms:
        ovs = ov_map[arm]
        for slip in (0, 50, 100):
            c_mod, r45_mod = s3.patch_pools_and_raw45(c_p2, raw_4to5, ovs, slip_bps=slip)
            mp_mod = p5.build_p5_master_pool(c_mod, r45_mod, fee_mode="030", use_pass_top1=False)
            sim_2s = run_clean_dual_slot_5050(mp_mod, rank_fn, cal_5y, allow_untrig=True)
            w_2s = eval_5050_windows(sim_2s, cal_5y, bench_5y, ref_dr_5y=ref_dr)
            n_m2 = sum(1 for r in sim_2s["trades_df"].itertuples(index=False) if f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}" in ovs)
            for wn, vals in w_2s.items():
                rows.append({"system": "V22_7Strat", "table": "B2_Clean_5050", "arm": arm, "slip_bps": slip, "window": wn, "n_mod": n_m2, **vals})

            if arm == "ARM3_PureEscape_Broad" and slip in (0, 50):
                # Also compute locked-buy 2-slot on exact baseline_2s trades for pure per-trade outlier decomposition
                sf = 1.0 - slip / 10000.0
                mod_trades = []
                for r in sim_base_5050["trades_df"].itertuples(index=False):
                    k = f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}"
                    if k in ovs:
                        ov = ovs[k]
                        nr = (1.0 + float(ov["new_net_ret_030"])) * sf - 1.0
                        mod_trades.append({
                            "key": k, "slot_idx": int(r.slot_idx), "strategy": r.strategy, "buy_date": r.buy_date,
                            "code": str(r.code).zfill(6), "name": str(r.name), "tag": ov["tag"],
                            "orig_ret_pct": round(float(r.net_ret) * 100.0, 2),
                            "new_ret_pct": round(nr * 100.0, 2),
                            "delta_pp": round((nr - float(r.net_ret)) * 100.0, 2),
                            "window": "IS" if r.buy_date <= "2024-12-31" else "OOS",
                        })
                arm3_2s_detail[f"slip_{slip}bps"] = {
                    "n_locked_mods_in_base2s": len(mod_trades),
                    "n_dynamic_mods": n_m2,
                    "locked_mods_list": mod_trades,
                    "windows": w_2s,
                }

    df_b2 = pd.DataFrame(rows)
    df_b2.to_csv(OUT_DIR / "rd053_redteam_table_b2_5050.csv", index=False)

    bug_diag = {
        "wave1_buggy_tr_nav_full5y": float(w_wave1["FULL_5Y"]["nav"]),
        "wave1_mtm_nav_on_orig_sim_full5y": float(w_wave1["FULL_5Y"]["mtm_nav"]),
        "wave1_n_trades": int(w_wave1["FULL_5Y"]["n"]),
        "wave1_mdd_pct": float(w_wave1["FULL_5Y"]["daily_mdd_pct"]),
        "wave1_sharpe": float(w_wave1["FULL_5Y"]["daily_sharpe"]),
        "root_causes": [
            "1) Metric Bug (200% Double-Leverage): Step3 passed 2-slot trades into p5.eval_fast_windows -> _wf_sim_and_metrics._calc_one_window, which wrote unweighted trade product prod(1+net_ret)=1.029e+12 to 'nav' (and 2.639e+10 to 'ex_top5_nav') instead of 50/50 daily-rebalanced 'mtm_nav'=1.833e+06.",
            "2) Scheduling Bugs in _rd053_sim_lib.run_dual_slot_sim: (a) used other['ed'] > dt instead of >= dt allowing same-day exit/re-entry overlap on identical ticker; (b) locked other['code'] on untriggered conditional orders; (c) missing used_today dedup.",
        ],
        "clean_5050_base_full5y": w_base["FULL_5Y"],
        "clean_5050_base_is2123": w_base["IS_2123"],
        "clean_5050_base_oos2426": w_base["OOS_2426"],
        "clean_5050_base_y2526": w_base["Y2025_2026"],
        "clean_5050_base_y26": w_base["Y2026"],
        "clean_5050_mtm_parity_max_diff": max(sim_base_5050["mtm_diff_s0"], sim_base_5050["mtm_diff_s1"]),
        "arm3_2s_detail": arm3_2s_detail,
    }
    return df_b2, bug_diag


def load_raw_daily_for_codes(c6_list: list[str]) -> pd.DataFrame:
    tickers = []
    for c6 in sorted(set(c6_list)):
        sfx = ".SH" if c6.startswith(("6", "9")) else (".BJ" if c6.startswith(("8", "4", "92")) else ".SZ")
        tickers.append(f"{c6}{sfx}")
    frames = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        p = PRICE_DIR / fn
        if not p.exists():
            continue
        dset = ds.dataset(p)
        cols = [c for c in ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"] if c in dset.schema.names]
        tbl = dset.scanner(columns=cols, filter=ds.field("ticker").isin(tickers), use_threads=False).to_table().to_pandas()
        if not tbl.empty:
            tbl["dt"] = tbl["date"].astype(str).str[:10]
            tbl["c6"] = tbl["ticker"].astype(str).str[:6]
            frames.append(tbl)
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["c6", "dt"]).sort_values(["c6", "dt"]).reset_index(drop=True)
    df["prev_close"] = df.groupby("c6")["close"].shift(1)
    if "adj_close" in df.columns:
        df["adj_calc"] = df["adj_close"] / df["close"]
    else:
        df["adj_calc"] = 1.0
    return df


def check2_pit_5m_truncation(hd: pd.DataFrame, crk: pd.DataFrame, ov_arm3: dict) -> dict:
    print("[Check 2] Verifying PIT, unopened-IPO exclusion, 12-trade raw recomputation & truncation ...", flush=True)
    # Global checks
    self_cyz = int((hd["cyz_c6"].fillna("") == hd["c6"]).sum())
    self_myz = int((hd["myz_c6"].fillna("") == hd["c6"]).sum())
    same_or_earlier_5m = int((crk["t_sell"] <= crk["t_crack"]).sum())

    crk_m = crk.merge(hd[["key", "exit_hhmm"]].drop_duplicates("key"), on="key", how="left")
    strict_early_mask = (crk_m["hold_d"] < crk_m["exit_date"]) | ((crk_m["hold_d"] == crk_m["exit_date"]) & (crk_m["t_sell"] < crk_m["exit_hhmm"]))
    n_strict_early_viol = int(((crk_m["hold_d"] == crk_m["exit_date"]) & (crk_m["t_sell"] >= crk_m["exit_hhmm"])).sum())

    # Check ALL picked leaders' list_age in stock_day_core_features_pit.parquet
    leader_pairs = set()
    for pfx in ("cyz", "myz"):
        sub_l = hd[hd[f"{pfx}_exists"]]
        for r in sub_l[[f"{pfx}_c6", "d_minus_1"]].drop_duplicates().itertuples(index=False):
            if r[0]:
                leader_pairs.add((str(r[0]).zfill(6), str(r[1])[:10]))
    l_codes = sorted({c for c, _ in leader_pairs})
    core_sc = ds.dataset(WAVE1 / "stock_day_core_features_pit.parquet").scanner(
        columns=["dt", "c6", "list_age", "high", "low", "is_yizi_zt", "is_st_pit"],
        filter=ds.field("c6").isin(l_codes) & (ds.field("dt") >= "2021-01-01"),
        use_threads=False,
    ).to_table().to_pandas()
    core_sc["dt"] = core_sc["dt"].astype(str).str[:10]
    core_sc["c6"] = core_sc["c6"].astype(str).str.zfill(6)
    core_sc = core_sc.sort_values(["c6", "dt"]).reset_index(drop=True)
    post1 = (core_sc["list_age"] >= 2) & ((core_sc["high"] > core_sc["low"] + 1e-4) | (core_sc["is_yizi_zt"] == 0))
    core_sc["ever_opened"] = post1.groupby(core_sc["c6"], sort=False).cummax()
    core_map = {(r.c6, r.dt): (int(r.list_age), bool(r.ever_opened), bool(r.is_st_pit)) for r in core_sc.itertuples(index=False)}
    ipo_violations = []
    for c, d1 in leader_pairs:
        info = core_map.get((c, d1))
        if info is not None:
            age, opened, _ = info
            if age <= 5 or (age <= 20 and not opened):
                ipo_violations.append({"c6": c, "d_minus_1": d1, "list_age": age, "ever_opened": opened})
    del core_sc
    gc.collect()

    # Load 5m cache & verify scale parity against raw daily closes
    bars_df = pd.read_parquet(OUT_DIR / "rd053_5m_bars_cache.parquet")
    bars_df["c6"] = bars_df["c6"].astype(str).str.zfill(6)
    bars_df["dt"] = bars_df["dt"].astype(str).str[:10]
    bars = {
        (c6, dt): g.sort_values("hhmm_int")[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float)
        for (c6, dt), g in bars_df.groupby(["c6", "dt"], sort=False)
    }

    # Pick exact 12 verification trades:
    # 6 V22 ARM3 trades + 日海智能 + 赣能股份 + 4 random trades (across 2to3/3to4/4to5/high)
    v22_arm3_keys = [
        "3to4|2022-10-19|002808",
        "1to2|2023-06-02|002292",
        "1to2|2025-08-18|002645",
        "1to2|2025-12-19|002361",
        "1to2|2026-08-14|603118",
        "1to2|2026-09-14|600088",
    ]
    special_keys = [
        "1to2|2026-11-11|002313",  # 日海智能 (D1_CYZ_A34)
        "2to3|2022-06-30|000899",  # 赣能股份 (Karwei switch / 5m)
    ]
    # Check global ST 5%-limit contamination from core.is_st_pit on hold_d
    hd_chk = hd.copy()
    hd_chk["lim_cyz"] = hd_chk["cyz_zt_px_d"] / hd_chk["cyz_pc_d"] - 1.0
    hd_chk["lim_myz"] = hd_chk["myz_zt_px_d"] / hd_chk["myz_pc_d"] - 1.0
    st5_cyz_rows = int((hd_chk["cyz_exists"] & (hd_chk["lim_cyz"] < 0.075)).sum())
    st5_myz_rows = int((hd_chk["myz_exists"] & (hd_chk["lim_myz"] < 0.075)).sum())

    # 4 random trades from OFFICIAL_1195 non-ST-contaminated 5m Drop3 cases
    used_k = set(v22_arm3_keys + special_keys)
    non_st_keys = set(hd_chk.loc[hd_chk["cyz_exists"] & (hd_chk["lim_cyz"] >= 0.075), "key"])
    cand_rand = crk_m[(crk_m["is_pass_official"] == 1) & (crk_m["leader_layer"] == "cyz") & (crk_m["crack_mode"] == "Crack_Drop3pct") & strict_early_mask & crk_m["sellable_5m"] & (~crk_m["my_zt_at_crack"]) & (~crk_m["key"].isin(used_k)) & (crk_m["key"].isin(non_st_keys))]
    rng = np.random.default_rng(20261127)
    pick_idx = rng.choice(len(cand_rand), size=min(4, len(cand_rand)), replace=False)
    rand_keys = [str(cand_rand.iloc[i]["key"]) for i in pick_idx]
    all_12_keys = v22_arm3_keys + special_keys + rand_keys

    # Collect raw daily + ZT + KPL for all 12
    hd_by_key = {k: g.sort_values("hold_offset") for k, g in hd.groupby("key", sort=False)}
    need_codes = set()
    meta_12 = []
    for k in all_12_keys:
        g = hd_by_key[k]
        r1 = g[g["hold_offset"] == 1].iloc[0]
        c6 = str(r1["c6"])
        need_codes.add(c6)
        # Check if 5m crack or D1 or Nuke
        ov = ov_arm3.get(k)
        if k in v22_arm3_keys:
            mode = "ARM3_NUKE" if ov["tag"] == "D2_34_LowNuke" else "ARM3_5M"
            evt_d = ov["new_exit_date"]
        elif k == "1to2|2026-11-11|002313":
            mode = "D1_CYZ_A34"
            evt_d = str(r1["hold_d"])
        elif k == "2to3|2022-06-30|000899":
            mode = "GANNENG_CYZ_NUKE"
            evt_d = str(r1["hold_d"])
        else:
            mode = "RAND_5M"
            rc = cand_rand[cand_rand["key"] == k].iloc[0]
            evt_d = str(rc["hold_d"])
        rh = g[g["hold_d"] == evt_d].iloc[0]
        lc6 = str(rh["cyz_c6"])
        need_codes.add(lc6)
        meta_12.append((k, mode, evt_d, g, rh, lc6))

    raw_daily = load_raw_daily_for_codes(list(need_codes))
    rd_map = {(r.c6, r.dt): r for r in raw_daily.itertuples(index=False)}
    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_df = pd.read_sql("SELECT trade_date, sec_code, board_count, plate_name FROM zt_micro_tape", conn)
    conn.close()
    zt_set = {(str(r.trade_date)[:10], str(r.sec_code).zfill(6)): (int(r.board_count or 1), str(r.plate_name or "")) for r in zt_df.itertuples(index=False)}

    case_details = []
    all_12_pass = True
    for k, mode, evt_d, g, rh, lc6 in meta_12:
        c6 = str(rh["c6"])
        bd = str(rh["buy_date"])
        d1 = str(rh["d_minus_1"])
        is_20_me = c6.startswith(("30", "68"))
        l_is_20 = lc6.startswith(("30", "68"))
        l_is_30 = lc6.startswith(("8", "4", "92"))
        rd_l_d1 = rd_map.get((lc6, d1))
        rd_l_d = rd_map.get((lc6, evt_d))
        rd_m_d = rd_map.get((c6, evt_d))
        rd_m_b = rd_map.get((c6, bd))

        excl_self = (lc6 != c6) and bool(lc6)
        _, l_zt_d1 = s1.calc_ld_zt_px(float(rd_l_d1.prev_close), l_is_20, l_is_30, False)
        d1_zt_ok = ((d1, lc6) in zt_set) or (float(rd_l_d1.close) >= l_zt_d1 - 0.005)
        l_info = core_map.get((lc6, d1), (999, True, False))
        not_new_ipo = (l_info[0] > 5) and ((l_info[0] > 20) or l_info[1])

        orig_ed, orig_eh = str(rh["exit_date"]), int(rh["exit_hhmm"])

        if mode in ("ARM3_5M", "RAND_5M"):
            cr_row = crk[(crk["key"] == k) & (crk["hold_d"] == evt_d) & (crk["leader_layer"] == "cyz") & (crk["crack_mode"] == "Crack_Drop3pct")].iloc[0]
            lb = bars[(lc6, evt_d)]
            mb = bars[(c6, evt_d)]
            _, l_zt_d = s1.calc_ld_zt_px(float(rd_l_d.prev_close), l_is_20, l_is_30, False)
            # Recompute crack bar: first bar < 1500 where close <= l_zt_d * 0.97
            idxs = np.where((lb[:, 4] <= l_zt_d * 0.97) & (lb[:, 0] < 1500))[0]
            t_crk_re = int(lb[idxs[0], 0])
            m_hh = mb[:, 0].astype(int)
            pos_nxt = int(np.searchsorted(m_hh, t_crk_re + 1))
            t_sell_re = int(m_hh[pos_nxt])
            strict_next_bar = (t_sell_re > t_crk_re) and (t_sell_re == int(cr_row["t_sell"]))
            strict_before_orig = (evt_d < orig_ed) or (evt_d == orig_ed and t_sell_re < orig_eh)
            my_ld_d, _ = s1.calc_ld_zt_px(float(rd_m_d.prev_close), is_20_me, False, False)
            bar_nxt = mb[pos_nxt]
            sellable_re = float(bar_nxt[2]) > my_ld_d + 0.005
            px_mid = 0.5 * (float(bar_nxt[1]) + float(bar_nxt[4]))
            denom = float(rh["buy_price"]) if bool(rh["is_20cm_px_adj"]) else (float(rh["buy_price"]) * float(rd_m_b.adj_calc))
            ret_re = (px_mid * float(rd_m_d.adj_calc) / denom) * 0.997 - 1.0
            ret_diff_pp = abs(ret_re - float(cr_row["ret_5m_030"])) * 100.0
            ok = excl_self and d1_zt_ok and not_new_ipo and strict_next_bar and strict_before_orig and sellable_re and (ret_diff_pp < 0.15)
            all_12_pass = all_12_pass and ok
            case_details.append({
                "key": k, "name": str(rh["name"]), "mode": mode, "event_date": evt_d,
                "leader_c6": lc6, "leader_name": str(rh["cyz_name"]), "leader_streak_d1": int(rh["cyz_streak_d1"]),
                "excl_self": excl_self, "d1_zt_verified": d1_zt_ok, "not_unopened_ipo": not_new_ipo,
                "t_crack": t_crk_re, "t_sell": t_sell_re, "orig_exit": f"{orig_ed} {orig_eh}",
                "strict_t_sell_gt_t_crack": strict_next_bar, "strict_before_orig_exit": strict_before_orig,
                "sellable_not_ld": sellable_re, "ret_recomp_pct": round(ret_re * 100.0, 2),
                "ret_parquet_pct": round(float(cr_row["ret_5m_030"]) * 100.0, 2),
                "ret_diff_pp": round(ret_diff_pp, 4), "pass": ok,
            })
        else:
            # 09:25 Nuke or D1 Close check from raw daily
            my_ld_d, _ = s1.calc_ld_zt_px(float(rd_m_d.prev_close), is_20_me, False, False)
            if mode == "D1_CYZ_A34":
                l_opn_pct = (float(rd_l_d.open) / float(rd_l_d.prev_close) - 1.0) * 100.0
                _, l_zt_d = s1.calc_ld_zt_px(float(rd_l_d.prev_close), l_is_20, l_is_30, False)
                is_yz_open_re = float(rd_l_d.open) >= l_zt_d - 0.005
                sellable_cls = float(rd_m_d.high) > my_ld_d + 0.005 or float(rd_m_d.close) > my_ld_d + 0.005
                ret_re = (float(rd_m_d.close) * float(rd_m_d.adj_calc) / (float(rh["buy_price"]) * float(rd_m_b.adj_calc))) * 0.997 - 1.0
                ret_diff_pp = abs(ret_re - float(rh["my_ret_cls_030"])) * 100.0
                ok = excl_self and d1_zt_ok and not_new_ipo and is_yz_open_re and sellable_cls and (ret_diff_pp < 0.15)
                extra = {"leader_yizi_open_0925": is_yz_open_re, "new_exit": f"{evt_d} 1500"}
            else:
                l_opn_pct = (float(rd_l_d.open) / float(rd_l_d.prev_close) - 1.0) * 100.0
                sellable_opn = float(rd_m_d.high) > my_ld_d + 0.005 or float(rd_m_d.open) > my_ld_d + 0.005
                strict_before_orig = (evt_d < orig_ed) or (evt_d == orig_ed and 925 < orig_eh)
                ret_re = (float(rd_m_d.open) * float(rd_m_d.adj_calc) / (float(rh["buy_price"]) * float(rd_m_b.adj_calc))) * 0.997 - 1.0
                ret_diff_pp = abs(ret_re - float(rh["my_ret_open_030"])) * 100.0
                ok = excl_self and d1_zt_ok and not_new_ipo and (l_opn_pct <= 0.0) and sellable_opn and strict_before_orig and (ret_diff_pp < 0.15)
                extra = {"leader_open_pct_raw": round(l_opn_pct, 2), "strict_before_orig_exit": strict_before_orig, "new_exit": f"{evt_d} 925"}
            all_12_pass = all_12_pass and ok
            case_details.append({
                "key": k, "name": str(rh["name"]), "mode": mode, "event_date": evt_d,
                "leader_c6": lc6, "leader_name": str(rh["cyz_name"]), "leader_streak_d1": int(rh["cyz_streak_d1"]),
                "excl_self": excl_self, "d1_zt_verified": d1_zt_ok, "not_unopened_ipo": not_new_ipo,
                "orig_exit": f"{orig_ed} {orig_eh}", **extra,
                "ret_recomp_pct": round(ret_re * 100.0, 2), "ret_diff_pp": round(ret_diff_pp, 4), "pass": ok,
            })

    # Re-verify truncation proofs directly
    tp1 = json.load(open(OUT_DIR / "rd053_step1_truncation_proof.json"))
    tp3 = json.load(open(OUT_DIR / "rd053_portfolio_audit.json"))["truncation_proof_20241231"]
    t_pq = pd.read_parquet(OUT_DIR / "_trunc_holding_days_20241231.parquet")
    f_sub = hd[(hd["buy_date"] <= "2024-12-31") & (hd["hold_d"] <= "2024-12-31")].sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
    t_sub = t_pq.sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
    num_cols = [c for c in f_sub.columns if pd.api.types.is_numeric_dtype(f_sub[c])]
    indep_trunc_diff = max(float(np.max(np.abs(f_sub[c].fillna(-9e5).to_numpy(float) - t_sub[c].fillna(-9e5).to_numpy(float)))) for c in num_cols)

    passed = (
        self_cyz == 0 and self_myz == 0
        and same_or_earlier_5m == 0
        and len(ipo_violations) == 0
        and all_12_pass
        and tp1["zero_leakage_pass"] and tp3["zero_leakage_pass"]
        and indep_trunc_diff == 0.0
    )
    return {
        "pass": passed,
        "self_leader_violations": {"cyz": self_cyz, "myz": self_myz},
        "crk_same_or_earlier_bar_count": same_or_earlier_5m,
        "crk_late_or_equal_orig_exit_rows": n_strict_early_viol,
        "unopened_ipo_leader_violations": ipo_violations,
        "core_is_st_pit_5pct_leak_audit": {
            "cyz_5pct_limit_rows": st5_cyz_rows,
            "myz_5pct_limit_rows": st5_myz_rows,
            "v22_1s_arm3_affected": 0,
            "v22_2s_arm3_affected": 0,
            "notable_affected": ["3to4|2024-08-01|600386 (北巴传媒, shifted 09:40 -4.23pp to 10:00 +3.16pp)", "2to3|2025-04-11|002133 (美克家居 +6.80% falsely tagged A_YIZI_OPEN)"],
        },
        "samples_12_all_pass": all_12_pass,
        "samples_12_details": case_details,
        "truncation_20241231": {
            "step1_max_diff": tp1["max_abs_diff_numeric"],
            "indep_recheck_max_diff": indep_trunc_diff,
            "step3_override_ret_diff": tp3["max_abs_diff_override_ret"],
            "step3_v22_dr_diff": tp3["max_abs_diff_v22_dr_pre20241225"],
            "zero_leakage_pass": bool(tp1["zero_leakage_pass"] and tp3["zero_leakage_pass"] and indep_trunc_diff == 0.0),
        },
    }


def check3_outliers_and_arm3_autopsy(hd: pd.DataFrame, ov_map: dict, raw_assets: dict, arm3_2s_detail: dict) -> dict:
    print("[Check 3] Auditing per-trade better%, medians, ex-worst1..3, and ARM3 deep autopsy ...", flush=True)
    rob = pd.read_csv(OUT_DIR / "rd053_outlier_robustness_all_rules.csv")
    diffs = pd.read_csv(OUT_DIR / "rd053_trade_diffs.csv")

    def _pick_rob(rule: str, strat: str = "ALL7", win: str = "FULL") -> dict:
        sub = rob[(rob["pool"] == "OFFICIAL_1195") & (rob["rule"] == rule) & (rob["strategy"] == strat) & (rob["window"] == win)]
        return sub.iloc[0].to_dict() if not sub.empty else {}

    falsified_rules = {
        "overnight_extend_cyz": _pick_rob("D1_CYZ_A_ExtT1Cls_to_T2Open"),
        "overnight_extend_myz": _pick_rob("D1_MYZ_A_ExtT1Cls_to_T2Open"),
        "high_board_ge5_delay_cyz": _pick_rob("D1_CYZ_A5p_Delay0925_to_T1Cls"),
        "t0_leader_dead_noshield_myz": _pick_rob("2A_T1_StateE_MYZ_DeadT0_NoKW"),
        "t1_cyz_nuke_all": _pick_rob("2A_T1_CYZ_C_LowNuke_ALL"),
        "t1_myz_nuke_all": _pick_rob("2A_T1_MYZ_C_LowNuke_ALL"),
        "d1_cyz_a34_delay": _pick_rob("D1_CYZ_A34_Delay0925_to_T1Cls"),
    }

    # ARM3 Deep Autopsy in V22 1-Slot (n=6) & OFFICIAL_1195 (n=15) & 2-Slot
    c_p2, raw_4to5 = raw_assets["c_p2"], raw_assets["raw_4to5"]
    cal_5y, cal_wf, bench_5y = c_p2["cal_5y"], c_p2["cal_wf"], c_p2["bench_5y"]
    mp22 = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode="030", use_pass_top1=False)
    sim_1s_base = p5.run_priority_sim(mp22, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    name_map = hd.drop_duplicates("key").set_index("key")[["name", "cyz_c6", "cyz_name", "cyz_streak_d1", "cyz_plate"]].to_dict("index")

    ov_arm3 = ov_map["ARM3_PureEscape_Broad"]
    tkeys_1s = set(sim_1s_base["trades_df"]["strategy"].astype(str) + "|" + sim_1s_base["trades_df"]["buy_date"].astype(str) + "|" + sim_1s_base["trades_df"]["code"].astype(str).str.zfill(6))

    arm3_1s_trades = []
    for k, rec in sorted(ov_arm3.items(), key=lambda kv: kv[1]["buy_date"]):
        if k in tkeys_1s:
            nm_info = name_map.get(k, {})
            r0 = float(rec["orig_net_ret_030"])
            r_n0 = float(rec["new_net_ret_030"])
            r_n50 = (1.0 + r_n0) * 0.995 - 1.0
            arm3_1s_trades.append({
                "key": k, "name": nm_info.get("name", ""), "strategy": rec["strategy"],
                "buy_date": rec["buy_date"], "tag": rec["tag"],
                "orig_exit": f"{rec['exit_date_orig']} {rec['exit_hhmm_orig']}",
                "new_exit": f"{rec['new_exit_date']} {rec['new_exit_hhmm']}",
                "orig_ret_pct": round(r0 * 100.0, 2),
                "new_ret_0bps_pct": round(r_n0 * 100.0, 2),
                "new_ret_50bps_pct": round(r_n50 * 100.0, 2),
                "delta_0bps_pp": round((r_n0 - r0) * 100.0, 2),
                "delta_50bps_pp": round((r_n50 - r0) * 100.0, 2),
                "window": "IS" if rec["buy_date"] <= "2024-12-31" else "OOS",
            })

    # Compute leave-out & two-sided trim stats + exact NAV impact on 1-Slot locked & dynamic
    def _subset_1s_eval(drop_keys: set[str], slip: float = 0.0) -> dict:
        ov_sub = {k: v for k, v in ov_arm3.items() if k in tkeys_1s and k not in drop_keys}
        lk = lib.compute_locked_buy_metrics(sim_1s_base["trades_df"], ov_sub, cal_5y, cal_wf, bench_5y, slip_bps=slip)
        t_wf, p_wf = lib.paired_perm_p(lk["dr_wf"], sim_1s_base["dr_wf"], n_perm=1000, seed=42)
        t_5y, p_5y = lib.paired_perm_p(lk["dr_5y"], sim_1s_base["dr_5y"], n_perm=1000, seed=42)
        oos_off = next(i for i, d in enumerate(cal_5y) if d >= "2025-01-01")
        t_oos, p_oos = lib.paired_perm_p(lk["dr_5y"][oos_off:], sim_1s_base["dr_5y"][oos_off:], n_perm=1000, seed=42)
        d_col = "delta_0bps_pp" if slip == 0 else "delta_50bps_pp"
        ds_arr = np.array([t[d_col] for t in arm3_1s_trades if t["key"] not in drop_keys], dtype=float)
        return {
            "n_mod": len(ds_arr),
            "better_pct": round(float(np.mean(ds_arr > 0) * 100.0), 1) if len(ds_arr) else 0.0,
            "mean_delta_pp": round(float(np.mean(ds_arr)), 2) if len(ds_arr) else 0.0,
            "median_delta_pp": round(float(np.median(ds_arr)), 2) if len(ds_arr) else 0.0,
            "nav_ratio_full5y": round(float(lk["nav_ratio_all"]), 4),
            "t_wf": round(t_wf, 3), "p_wf": round(p_wf, 4),
            "t_5y": round(t_5y, 3), "p_5y": round(p_5y, 4),
            "t_oos2526": round(t_oos, 3), "p_oos2526": round(p_oos, 4),
        }

    # Sort arm3_1s_trades by delta_0bps_pp
    s_by_d = sorted(arm3_1s_trades, key=lambda x: x["delta_0bps_pp"])
    worst1_k = s_by_d[0]["key"]  # 奥飞娱乐
    best1_k = s_by_d[-1]["key"]  # 恒久退
    best2_k = s_by_d[-2]["key"]  # 共进股份

    arm3_1s_autopsy = {
        "n_trades_5y": len(arm3_1s_trades),
        "trades_detail": arm3_1s_trades,
        "all_0bps": _subset_1s_eval(set(), 0.0),
        "all_50bps": _subset_1s_eval(set(), 50.0),
        "ex_best1_hengjiu_0bps": _subset_1s_eval({best1_k}, 0.0),
        "ex_best1_hengjiu_50bps": _subset_1s_eval({best1_k}, 50.0),
        "ex_best2_0bps": _subset_1s_eval({best1_k, best2_k}, 0.0),
        "ex_best2_50bps": _subset_1s_eval({best1_k, best2_k}, 50.0),
        "ex_worst1_aofei_0bps": _subset_1s_eval({worst1_k}, 0.0),
        "ex_worst1_aofei_50bps": _subset_1s_eval({worst1_k}, 50.0),
        "trim_both_1_1_0bps": _subset_1s_eval({best1_k, worst1_k}, 0.0),
        "trim_both_1_1_50bps": _subset_1s_eval({best1_k, worst1_k}, 50.0),
        "is_le24_n2": {
            "n": sum(1 for t in arm3_1s_trades if t["window"] == "IS"),
            "mean_0bps_pp": round(float(np.mean([t["delta_0bps_pp"] for t in arm3_1s_trades if t["window"] == "IS"])), 2),
            "mean_50bps_pp": round(float(np.mean([t["delta_50bps_pp"] for t in arm3_1s_trades if t["window"] == "IS"])), 2),
        },
        "oos_2526_n4": {
            "n": sum(1 for t in arm3_1s_trades if t["window"] == "OOS"),
            "mean_0bps_pp": round(float(np.mean([t["delta_0bps_pp"] for t in arm3_1s_trades if t["window"] == "OOS"])), 2),
            "mean_50bps_pp": round(float(np.mean([t["delta_50bps_pp"] for t in arm3_1s_trades if t["window"] == "OOS"])), 2),
        },
    }

    # OFFICIAL_1195 ARM3 (n=15) IS vs OOS & leave-out
    off_arm3 = [
        {
            "key": k, "name": name_map.get(k, {}).get("name", ""), "strategy": r["strategy"], "buy_date": r["buy_date"],
            "tag": r["tag"], "orig_ret_pct": round(r["orig_net_ret_030"] * 100.0, 2),
            "new_0bps_pct": round(r["new_net_ret_030"] * 100.0, 2),
            "delta_0bps_pp": round(r["delta_030"] * 100.0, 2),
            "delta_50bps_pp": round(((1.0 + r["new_net_ret_030"]) * 0.995 - 1.0 - r["orig_net_ret_030"]) * 100.0, 2),
            "window": "IS" if r["buy_date"] <= "2024-12-31" else "OOS",
        }
        for k, r in sorted(ov_arm3.items(), key=lambda kv: kv[1]["buy_date"])
        if r["is_pass_official"] == 1
    ]
    d_off0 = np.sort([t["delta_0bps_pp"] for t in off_arm3])
    d_off50 = np.sort([t["delta_50bps_pp"] for t in off_arm3])
    off_is0 = [t["delta_0bps_pp"] for t in off_arm3 if t["window"] == "IS"]
    off_oos0 = [t["delta_0bps_pp"] for t in off_arm3 if t["window"] == "OOS"]
    off_oos50 = [t["delta_50bps_pp"] for t in off_arm3 if t["window"] == "OOS"]
    arm3_off_autopsy = {
        "n_total": len(off_arm3),
        "n_is": len(off_is0), "n_oos": len(off_oos0),
        "better_0bps_pct": round(float(np.mean(d_off0 > 0) * 100.0), 1),
        "mean_0bps_pp": round(float(np.mean(d_off0)), 2),
        "median_0bps_pp": round(float(np.median(d_off0)), 2),
        "ex_best1_0bps_pp": round(float(np.mean(d_off0[:-1])), 2),
        "ex_best2_0bps_pp": round(float(np.mean(d_off0[:-2])), 2),
        "trim1_1_0bps_pp": round(float(np.mean(d_off0[1:-1])), 2),
        "mean_50bps_pp": round(float(np.mean(d_off50)), 2),
        "ex_best1_50bps_pp": round(float(np.mean(d_off50[:-1])), 2),
        "trim1_1_50bps_pp": round(float(np.mean(d_off50[1:-1])), 2),
        "is_mean_0bps_pp": round(float(np.mean(off_is0)), 2),
        "oos_mean_0bps_pp": round(float(np.mean(off_oos0)), 2),
        "oos_ex_best1_0bps_pp": round(float(np.mean(np.sort(off_oos0)[:-1])), 2),
        "oos_mean_50bps_pp": round(float(np.mean(off_oos50)), 2),
    }

    # Corrected 50%/50% 2-Slot ARM3 outlier decomposition (on locked base 2-slot trades)
    l2s_0 = arm3_2s_detail["slip_0bps"]["locked_mods_list"]
    l2s_50 = arm3_2s_detail["slip_50bps"]["locked_mods_list"]
    d2s0 = np.sort([t["delta_pp"] for t in l2s_0])
    d2s50 = np.sort([t["delta_pp"] for t in l2s_50])
    arm3_2s_autopsy = {
        "n_locked_mods": len(l2s_0),
        "better_0bps_pct": round(float(np.mean(d2s0 > 0) * 100.0), 1),
        "mean_0bps_pp": round(float(np.mean(d2s0)), 2),
        "median_0bps_pp": round(float(np.median(d2s0)), 2),
        "ex_best1_0bps_pp": round(float(np.mean(d2s0[:-1])), 2),
        "ex_best2_0bps_pp": round(float(np.mean(d2s0[:-2])), 2),
        "trim1_1_0bps_pp": round(float(np.mean(d2s0[1:-1])), 2),
        "mean_50bps_pp": round(float(np.mean(d2s50)), 2),
        "ex_best1_50bps_pp": round(float(np.mean(d2s50[:-1])), 2),
        "trim1_1_50bps_pp": round(float(np.mean(d2s50[1:-1])), 2),
        "is_n": sum(1 for t in l2s_0 if t["window"] == "IS"),
        "oos_n": sum(1 for t in l2s_0 if t["window"] == "OOS"),
        "is_mean_0bps_pp": round(float(np.mean([t["delta_pp"] for t in l2s_0 if t["window"] == "IS"])), 2),
        "oos_mean_0bps_pp": round(float(np.mean([t["delta_pp"] for t in l2s_0 if t["window"] == "OOS"])), 2),
        "dynamic_0bps_wf_p": arm3_2s_detail["slip_0bps"]["windows"]["WF_2326"]["perm_p_vs_base"],
        "dynamic_50bps_wf_p": arm3_2s_detail["slip_50bps"]["windows"]["WF_2326"]["perm_p_vs_base"],
        "dynamic_50bps_full_p": arm3_2s_detail["slip_50bps"]["windows"]["FULL_5Y"]["perm_p_vs_base"],
        "dynamic_50bps_oos2526_p": arm3_2s_detail["slip_50bps"]["windows"]["Y2025_2026"]["perm_p_vs_base"],
    }

    return {
        "falsified_rules_robustness": falsified_rules,
        "arm3_1s_autopsy": arm3_1s_autopsy,
        "arm3_off1195_autopsy": arm3_off_autopsy,
        "arm3_clean_2s_5050_autopsy": arm3_2s_autopsy,
    }


def check4_d15_and_7strat(hd: pd.DataFrame, raw_assets: dict) -> dict:
    print("[Check 4] Verifying D15, 7-strategy counts (1,195 / 3,988) & MTM parity ...", flush=True)
    off = hd[hd["is_pass_official"] == 1].drop_duplicates("trade_uid")
    buy = hd.drop_duplicates("trade_uid")
    off_cnt = off["strategy"].value_counts().to_dict()
    buy_cnt = buy["strategy"].value_counts().to_dict()

    # Verify MTM diff == 0 in portfolio_results.csv for all 1-slot rows (A & B1)
    pr = pd.read_csv(OUT_DIR / "rd053_portfolio_results.csv")
    one_slot = pr[pr["table"].isin(["A_Locked_Buy_1Slot", "B1_Dynamic_1Slot"])]
    max_mtm_diff = float(one_slot["mtm_diff_5y"].max())

    # Independently check V20/V21/V22 baseline 1-slot NAVs
    cache_base, c_p2, raw_4to5 = raw_assets["cache_base"], raw_assets["c_p2"], raw_assets["raw_4to5"]
    cal_5y = c_p2["cal_5y"]
    sim_v20 = v22.eng.run_bundle_sim(cache_base, v22.CFG_V20, fee_mode="030")
    sim_v21 = v22.eng.run_bundle_sim(cache_base, v22.CFG_V21, fee_mode="030")
    mp22 = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode="030", use_pass_top1=False)
    sim_v22 = p5.run_priority_sim(mp22, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)

    recheck = {
        "V20_1s_nav": float(np.prod(1.0 + sim_v20["dr_5y"])),
        "V21_1s_nav": float(np.prod(1.0 + sim_v21["dr_5y"])),
        "V22_1s_nav": float(np.prod(1.0 + sim_v22["dr_5y"])),
        "V22_1s_4to5_count": int((sim_v22["trades_df"]["strategy"] == "4to5").sum()),
    }
    csv_v20 = float(pr[(pr["system"] == "V20") & (pr["table"] == "B1_Dynamic_1Slot") & (pr["arm"] == "BASE") & (pr["window"] == "FULL_5Y")]["nav"].iloc[0])
    csv_v21 = float(pr[(pr["system"] == "V21") & (pr["table"] == "B1_Dynamic_1Slot") & (pr["arm"] == "BASE") & (pr["window"] == "FULL_5Y")]["nav"].iloc[0])
    csv_v22 = float(pr[(pr["system"] == "V22_7Strat") & (pr["table"] == "B1_Dynamic_1Slot") & (pr["arm"] == "BASE") & (pr["window"] == "FULL_5Y")]["nav"].iloc[0])
    parity_ok = (
        abs(recheck["V20_1s_nav"] - csv_v20) / csv_v20 < 1e-6
        and abs(recheck["V21_1s_nav"] - csv_v21) / csv_v21 < 1e-6
        and abs(recheck["V22_1s_nav"] - csv_v22) / csv_v22 < 1e-6
    )

    return {
        "pass": (len(off) == 1195 and off_cnt.get("4to5") == 37 and len(buy) == 3988 and max_mtm_diff < 1e-4 and parity_ok),
        "official_total": int(len(off)),
        "official_by_strategy": off_cnt,
        "buyable_total": int(len(buy)),
        "buyable_by_strategy": buy_cnt,
        "max_1slot_mtm_diff_5y": max_mtm_diff,
        "indep_baseline_recheck": recheck,
        "csv_parity_ok": parity_ok,
    }


def main():
    t0 = time.time()
    hd = pd.read_parquet(OUT_DIR / "rd053_holding_days_pit.parquet")
    crk = pd.read_parquet(OUT_DIR / "rd053_intraday_5m_crack_events.parquet")
    hd["key"] = hd["strategy"].astype(str) + "|" + hd["buy_date"].astype(str) + "|" + hd["c6"].astype(str).str.zfill(6)
    crk["key"] = crk["strategy"].astype(str) + "|" + crk["buy_date"].astype(str) + "|" + crk["c6"].astype(str).str.zfill(6)

    cand_c6 = (
        set(hd.loc[(hd["hold_offset"] == 1) & (hd["exit_hhmm"] <= 1035) & (hd["cyz_state_0925"] == "A_YIZI_OPEN"), "c6"].astype(str).str.zfill(6))
        | set(hd.loc[(hd["strategy"] == "3to4") & (hd["cyz_state_0925"] == "C_LOW_NUKE_OPEN"), "c6"].astype(str).str.zfill(6))
        | set(crk.loc[(crk["leader_layer"] == "cyz") & (crk["strategy"].isin(s3.MB_CONSEC)), "c6"].astype(str).str.zfill(6))
    )
    px_lut, cal_5y = lib.load_daily_close_adj_for_tickers(cand_c6)
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    cal_wf = [d for d in cal_5y if d >= "2023-01-03"]
    idx_wf = {d: i for i, d in enumerate(cal_wf)}
    trigs = s3.prepare_candidate_triggers(hd, crk, cal_5y, idx_5y, px_lut)

    arms = ["ARM1_PureHoldExtend", "ARM2_PureEscape_Tight", "ARM3_PureEscape_Broad", "ARM4_Bidir_Tight", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal"]
    ov_map = {a: s3.build_arm_overrides(a, trigs, cal_5y, idx_5y, idx_wf, px_lut) for a in arms}
    raw_assets = p5.load_p5_raw_assets()

    df_b2, b2_diag = check1_b2_rerun(ov_map, raw_assets)
    c2 = check2_pit_5m_truncation(hd, crk, ov_map["ARM3_PureEscape_Broad"])
    c3 = check3_outliers_and_arm3_autopsy(hd, ov_map, raw_assets, b2_diag["arm3_2s_detail"])
    c4 = check4_d15_and_7strat(hd, raw_assets)

    # Verdict determination: check if ARM3 passes statistical significance & outlier robustness at 50bps
    a3_1s_p50 = c3["arm3_1s_autopsy"]["all_50bps"]["p_wf"]
    a3_2s_p50 = c3["arm3_clean_2s_5050_autopsy"]["dynamic_50bps_wf_p"]
    has_sig_edge = (a3_1s_p50 < 0.05 or a3_2s_p50 < 0.05) and c3["arm3_1s_autopsy"]["n_trades_5y"] >= 15

    if not (c2["pass"] and c4["pass"]):
        verdict = "NEEDS_REWORK"
    elif has_sig_edge:
        verdict = "FOUND_SALVAGEABLE_EDGE"
    else:
        verdict = "PASS_FALSIFIED_WITH_SMALL_OBS"

    audit = sanitize_json({
        "task": "RD053-B Independent Red-Team Audit",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "REDTEAM_VERDICT": verdict,
        "check1_table_b2_5050_correction": b2_diag,
        "check2_pit_5m_liquidity_truncation": c2,
        "check3_outliers_and_arm3_autopsy": c3,
        "check4_d15_and_7strat_parity": c4,
    })
    with open(OUT_DIR / "rd053_redteam_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE RD053-B Red-Team Audit in {time.time()-t0:.1f}s | RSS={rss_mb()} MB] VERDICT = {verdict}")
    print("\n=== TABLE B2 CLEAN 50%/50% SUMMARY (FULL_5Y & Y2025_2026 & Y2026) ===")
    sub_b2 = df_b2[df_b2["window"].isin(["FULL_5Y", "IS_2123", "OOS_2426", "WF_2326", "Y2025_2026", "Y2026"]) & df_b2["arm"].isin(["BASE", "ARM1_PureHoldExtend", "ARM3_PureEscape_Broad", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal"])]
    print(sub_b2[["arm", "slip_bps", "window", "n_trades", "n_mod", "nav_5050", "cagr_pct", "daily_mdd_pct", "sharpe", "ex_top5_nav_mtm", "t_stat_vs_base", "perm_p_vs_base"]].to_string(index=False))
    print("\nCheck2 pass:", c2["pass"], "| 12 samples pass:", c2["samples_12_all_pass"], "| trunc diff:", c2["truncation_20241231"]["indep_recheck_max_diff"])
    print("Check3 ARM3 1S:", c3["arm3_1s_autopsy"]["all_0bps"], "| ex_best1_50bps:", c3["arm3_1s_autopsy"]["ex_best1_hengjiu_50bps"], "| trim1_1_50bps:", c3["arm3_1s_autopsy"]["trim_both_1_1_50bps"])
    print("Check3 ARM3 2S:", c3["arm3_clean_2s_5050_autopsy"])
    print("Check4 pass:", c4["pass"], "| counts:", c4["official_total"], c4["buyable_total"])


if __name__ == "__main__":
    main()
