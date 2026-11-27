#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052 Step 2: 5-Minute Bar Fetching (Local Caches + Baostock) & Full Empirical Audit
of Scenarios 1, 2, and 3 across 1,158 Official Passing Trades & 3,927 Buyable Pool.

Outputs in `rd052_leader_limitdown_exit_score_20261127/`:
  - `rd052_5m_bars_cache.parquet`
  - `rd052_scenario1_t0_events.parquet` & `rd052_scenario2_t1_auction.parquet` & `rd052_scenario3_intraday_5m.parquet`
  - `rd052_scenarios_summary.json`
  - `rd052_scenarios_by_strategy.csv`
  - `rd052_micro_cases.json`
"""
import os
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy",
           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if "PROXY" in _k.upper():
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = "1"

import gc
import json
import pickle
import resource
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"

for p in (RD038, RD049):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49

HOLD_PQ = f"{OUT_DIR}/rd052_holding_days_pit.parquet"
CACHE_5M_PQ = f"{OUT_DIR}/rd052_5m_bars_cache.parquet"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def to_bs_code(c6: str) -> str:
    c6 = str(c6).zfill(6)
    if c6.startswith(("6", "9")):
        return f"sh.{c6}"
    return f"sz.{c6}"


def collect_needed_5m_pairs(hold_df: pd.DataFrame) -> tuple[set[tuple[str, str]], dict[tuple[str, str], tuple[float, float]]]:
    """Identify all (c6, dt) pairs needed for Scenario 3 across Official 1158 + V20/V21/V22 trades & pools."""
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg).set_index("trade_date")

    target_uids = set(hold_df.loc[hold_df["is_pass_official"] == 1, "trade_uid"])
    # Include all trades selected or eligible in V20, V21, V22_Tier, V22_R2D
    for cfg_name, c_obj, cfg in [
        ("V20", cache, cm49.CFG_V20),
        ("V21", cache, cm49.CFG_V21),
        ("V22_Tier", cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12, d_l3=9, d_l2=9, af03_weak=True, pry_cold=True), cm49.CFG_V21),
        ("V22_R2D", cm49.apply_rd049_filter(cache, reg_idx, mode="runion", r0=38, rk=12, raf=45, af03_weak=True, pry_cold=True), cm49.CFG_V21),
    ]:
        sr = eng.run_bundle_sim(c_obj, cfg, fee_mode="030")
        for df_src in (sr["trades_df"], sr["pool6"]):
            for r in df_src.itertuples(index=False):
                target_uids.add(f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}")

    sub = hold_df[hold_df["trade_uid"].isin(target_uids)].copy()
    s3 = sub[(sub["hold_offset"] >= 1) & ~((sub["is_exit_day"]) & (sub["exit_hhmm"] == 925))].copy()

    pairs = set()
    for pfx in ("cbl1", "cbl2", "cal", "ind", "mkt"):
        m = s3[s3[f"{pfx}_hit_ld_d"] & (~s3[f"{pfx}_is_ld_opn_d"])]
        for r in m.itertuples(index=False):
            pairs.add((r.c6, r.hold_d))
            lc6 = getattr(r, f"{pfx}_c6")
            if lc6:
                pairs.add((lc6, r.hold_d))

    # Build raw daily (open, close) map for scale verification from hold_df
    raw_px_map = {}
    for r in s3.itertuples(index=False):
        raw_px_map[(r.c6, r.hold_d)] = (float(r.my_open), float(r.my_close))
    return pairs, raw_px_map


def load_and_fetch_5m_bars(
    pairs: set[tuple[str, str]],
    raw_px_map: dict[tuple[str, str], tuple[float, float]],
) -> tuple[dict[tuple[str, str], np.ndarray], dict]:
    """Load 5m bars from existing cache -> local parquets -> Baostock fallback, saving unified cache."""
    bars = {}  # (c6, dt) -> np.ndarray shape (N, 7): [hhmm_int, open, high, low, close, volume, amount]
    src_counts = {"cached_rd052": 0, "local_parquet": 0, "baostock": 0, "missing": 0}

    def _norm_add(c6: str, dt: str, arr: np.ndarray, src_tag: str):
        key = (c6, dt)
        if key in bars or arr is None or len(arr) == 0:
            return
        # Check unadjusted price alignment against raw open/close if available
        rc = raw_px_map.get(key)
        if rc is not None and np.isfinite(rc[1]) and rc[1] > 0:
            c_last = float(arr[-1, 4])
            if c_last > 0 and abs(c_last / rc[1] - 1.0) > 0.015:
                scale = rc[1] / c_last
                arr = arr.copy()
                arr[:, 1:5] *= scale
                arr[:, 6] *= scale
        bars[key] = arr.astype(np.float64)
        src_counts[src_tag] += 1

    # 1. Existing RD052 cache if present
    if os.path.exists(CACHE_5M_PQ):
        cdf = pd.read_parquet(CACHE_5M_PQ)
        cdf["c6"] = cdf["c6"].astype(str).str.zfill(6)
        cdf["dt"] = cdf["dt"].astype(str).str[:10]
        for (c6, dt), g in cdf.sort_values(["c6", "dt", "hhmm_int"]).groupby(["c6", "dt"], sort=False):
            if (c6, dt) in pairs:
                _norm_add(c6, dt, g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float), "cached_rd052")

    # 2. Local 5m parquets
    rem = pairs - set(bars.keys())
    if rem:
        rem_codes = {c for c, _ in rem}
        for p in [
            f"{SIM}/data/all_strategies_5m_complete_pit.parquet",
            f"{SIM}/output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet",
            f"{SIM}/backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet",
        ]:
            if not os.path.exists(p):
                continue
            dfp = pd.read_parquet(p, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            dfp["c6"] = dfp["c6"].astype(str).str.zfill(6)
            dfp = dfp[dfp["c6"].isin(rem_codes)].copy()
            if dfp.empty:
                continue
            dfp["dt"] = dfp["date"].astype(str).str[:10]
            dfp["_keep"] = [((c, d) in rem) for c, d in zip(dfp["c6"], dfp["dt"])]
            dfp = dfp[dfp["_keep"]].sort_values(["c6", "dt", "hhmm_int"])
            for (c6, dt), g in dfp.groupby(["c6", "dt"], sort=False):
                _norm_add(c6, dt, g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float), "local_parquet")
            del dfp
        gc.collect()

    # 3. Baostock for missing pairs (no proxy!)
    rem = sorted(pairs - set(bars.keys()))
    print(f"[Step2] 5m bars needed={len(pairs)} | local/cached={len(bars)} | Baostock to fetch={len(rem)}", flush=True)
    if rem:
        import baostock as bs
        lg = bs.login()
        assert lg.error_code == "0", f"Baostock login failed: {lg.error_msg}"
        fetched_rows = []
        # Group by c6 to minimize overhead if multiple consecutive dates exist, or fetch cleanly per (c6, dt)
        for idx_i, (c6, dt) in enumerate(rem, 1):
            bs_code = to_bs_code(c6)
            ok = False
            for att in range(3):
                rs = bs.query_history_k_data_plus(
                    bs_code, "date,time,code,open,high,low,close,volume,amount",
                    start_date=dt, end_date=dt, frequency="5", adjustflag="3",
                )
                if rs.error_code == "0" and rs.data:
                    arr_rows = []
                    for row in rs.data:
                        # row[1] like '20251103093500000' -> hhmm_int = int(row[1][8:12])
                        hh = int(str(row[1])[8:12])
                        op, hi, lo, cl = float(row[3]), float(row[4]), float(row[5]), float(row[6])
                        vol, amt = float(row[7] or 0.0), float(row[8] or 0.0)
                        arr_rows.append([hh, op, hi, lo, cl, vol, amt])
                    arr = np.array(arr_rows, dtype=np.float64)
                    arr = arr[np.argsort(arr[:, 0])]
                    _norm_add(c6, dt, arr, "baostock")
                    ok = True
                    break
                elif rs.error_code == "0" and not rs.data:
                    # Try re-query or check BSE (baostock lacks 8/4/92 sometimes)
                    break
                else:
                    time.sleep(0.3 * (att + 1))
            if not ok:
                src_counts["missing"] += 1
            if idx_i % 50 == 0 or idx_i == len(rem):
                print(f"  Baostock progress: {idx_i}/{len(rem)} (fetched={src_counts['baostock']}, missing={src_counts['missing']})", flush=True)
        bs.logout()

    # Save unified 5m cache parquet
    out_rows = []
    for (c6, dt), arr in sorted(bars.items()):
        for r in arr:
            out_rows.append((c6, dt, int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6])))
    if out_rows:
        cdf_out = pd.DataFrame(out_rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        cdf_out.to_parquet(CACHE_5M_PQ, index=False)
        print(f"[Step2] Saved {len(cdf_out):,} 5m bar rows ({len(bars)} pairs) to {CACHE_5M_PQ}", flush=True)

    return bars, src_counts


def eval_early_exit_metrics(df_trig: pd.DataFrame, new_ret_col: str, orig_col: str = "net_ret_030") -> dict:
    if df_trig.empty:
        return {"n": 0}
    orig = df_trig[orig_col].to_numpy(float)
    newr = df_trig[new_ret_col].to_numpy(float)
    diff = newr - orig
    return {
        "n": int(len(df_trig)),
        "orig_mean_pct": round(float(orig.mean() * 100.0), 2),
        "new_mean_pct": round(float(newr.mean() * 100.0), 2),
        "delta_mean_pp": round(float(diff.mean() * 100.0), 2),
        "orig_med_pct": round(float(np.median(orig) * 100.0), 2),
        "new_med_pct": round(float(np.median(newr) * 100.0), 2),
        "orig_wr_pct": round(float((orig > 0).mean() * 100.0), 1),
        "new_wr_pct": round(float((newr > 0).mean() * 100.0), 1),
        "orig_big_loss_le7_pct": round(float((orig <= -0.07).mean() * 100.0), 1),
        "new_big_loss_le7_pct": round(float((newr <= -0.07).mean() * 100.0), 1),
        "better_rate_pct": round(float((diff > 1e-6).mean() * 100.0), 1),
        "worse_rate_pct": round(float((diff < -1e-6).mean() * 100.0), 1),
        "day_eq_delta_pp": round(float(df_trig.assign(_d=diff).groupby("buy_date")["_d"].mean().mean() * 100.0), 2),
    }


def analyze_scenario_1(hold_df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Scenario 1: Leader dies / broken-board big face on buy_date T -> Exit at T+1 09:25 open."""
    p_all = hold_df[hold_df["is_pass_official"] == 1].copy()
    t0 = p_all[p_all["hold_offset"] == 0].copy()
    t1_lu = p_all[p_all["hold_offset"] == 1].set_index("trade_uid")

    # Map T+1 open status onto t0
    for col in ("my_ret_open_030", "my_is_ld_yizi", "my_is_ld_opn", "my_open_pct", "is_exit_day", "exit_hhmm"):
        t0[f"tp1_{col}"] = t0["trade_uid"].map(t1_lu[col])

    # Already exiting at T+1 09:25 under original rule
    t0["orig_already_tp1_925"] = (t0["tp1_is_exit_day"] == True) & (t0["tp1_exit_hhmm"] == 925)
    t0["can_sell_tp1_925"] = (~t0["tp1_my_is_ld_yizi"].fillna(True)) & t0["tp1_my_ret_open_030"].notna()

    for bps in (0, 30, 50, 100):
        slip = bps / 10000.0
        # Only modify if NOT already T+1 09:25 exit AND sellable at T+1 09:25
        r_tp1 = (1.0 + t0["tp1_my_ret_open_030"].fillna(t0["net_ret_030"])) * (1.0 - slip) - 1.0
        t0[f"s1_ret_{bps}bps"] = np.where(t0["can_sell_tp1_925"] & (~t0["orig_already_tp1_925"]), r_tp1, t0["net_ret_030"])

    res = {}
    strat_rows = []
    for pfx, lbl in [("cbl1", "概念连板龙一"), ("cbl2", "概念前2板龙一"), ("cal", "概念成交龙一"), ("ind", "行业龙一"), ("mkt", "全场总龙一")]:
        sigs = {
            f"{pfx}_cls_ld": t0[f"{pfx}_cls_ld_d"],
            f"{pfx}_hit_ld": t0[f"{pfx}_hit_ld_d"],
            f"{pfx}_broken_damian": t0[f"{pfx}_is_broken_damian_d"],
            f"{pfx}_cls_or_damian": t0[f"{pfx}_cls_ld_d"] | t0[f"{pfx}_is_broken_damian_d"],
        }
        res[pfx] = {"label": lbl, "signals": {}}
        for sname, mask in sigs.items():
            sub_all = t0[mask].copy()
            sub_mod = sub_all[~sub_all["orig_already_tp1_925"]].copy()
            sub_sell = sub_mod[sub_mod["can_sell_tp1_925"]].copy()
            sub_is = sub_mod[sub_mod["buy_date"] <= "2024-12-31"]
            sub_oos = sub_mod[sub_mod["buy_date"] >= "2025-01-01"]
            # Split by holding stock's own strength at T close (ZT vs non-ZT)
            sub_zt = sub_mod[sub_mod["my_is_zt"]]
            sub_nozt = sub_mod[~sub_mod["my_is_zt"]]

            res[pfx]["signals"][sname] = {
                "n_total_trig": int(len(sub_all)),
                "n_already_925": int(sub_all["orig_already_tp1_925"].sum()),
                "n_modifiable": int(len(sub_mod)),
                "n_unsellable_yizi": int((~sub_mod["can_sell_tp1_925"]).sum()),
                "modifiable_0bps": eval_early_exit_metrics(sub_mod, "s1_ret_0bps"),
                "modifiable_30bps": eval_early_exit_metrics(sub_mod, "s1_ret_30bps"),
                "modifiable_50bps": eval_early_exit_metrics(sub_mod, "s1_ret_50bps"),
                "modifiable_100bps": eval_early_exit_metrics(sub_mod, "s1_ret_100bps"),
                "is_le24_0bps": eval_early_exit_metrics(sub_is, "s1_ret_0bps"),
                "oos_2526_0bps": eval_early_exit_metrics(sub_oos, "s1_ret_0bps"),
                "my_t0_zt_0bps": eval_early_exit_metrics(sub_zt, "s1_ret_0bps"),
                "my_t0_nonzt_0bps": eval_early_exit_metrics(sub_nozt, "s1_ret_0bps"),
            }
            for st, g in sub_mod.groupby("strategy"):
                m0 = eval_early_exit_metrics(g, "s1_ret_0bps")
                m50 = eval_early_exit_metrics(g, "s1_ret_50bps")
                strat_rows.append({
                    "scenario": "S1_T0_Dead_to_T1_0925", "leader": pfx, "signal": sname, "strategy": st,
                    "n": m0["n"], "orig_mean_pct": m0["orig_mean_pct"], "new_0bps_pct": m0["new_mean_pct"],
                    "delta_0bps_pp": m0["delta_mean_pp"], "delta_50bps_pp": m50["delta_mean_pp"],
                    "orig_wr_pct": m0["orig_wr_pct"], "new_wr_pct": m0["new_wr_pct"],
                    "orig_bigloss_pct": m0["orig_big_loss_le7_pct"], "new_bigloss_pct": m0["new_big_loss_le7_pct"],
                })

    t0.to_parquet(f"{OUT_DIR}/rd052_scenario1_t0_events.parquet", index=False)
    return res, strat_rows


def analyze_scenario_2(hold_df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Scenario 2: Leader nuke / LD open at T+1 09:25 auction (strictly excluding already-925 exits)."""
    p_all = hold_df[hold_df["is_pass_official"] == 1].copy()
    t1 = p_all[(p_all["hold_offset"] == 1) & ~((p_all["is_exit_day"]) & (p_all["exit_hhmm"] == 925))].copy()
    t1["can_sell_925"] = (~t1["my_is_ld_yizi"]) & t1["my_ret_open_030"].notna()
    # Residual interval return from T+1 09:25 open to original exit:
    t1["post_open_orig_ret"] = (1.0 + t1["net_ret_030"]) / (1.0 + t1["my_ret_open_030"]) - 1.0

    for bps in (0, 30, 50, 100):
        slip = bps / 10000.0
        r_tp1 = (1.0 + t1["my_ret_open_030"]) * (1.0 - slip) - 1.0
        t1[f"s2_ret_{bps}bps"] = np.where(t1["can_sell_925"], r_tp1, t1["net_ret_030"])

    res = {"n_hold_past_925": int(len(t1))}
    strat_rows = []
    for pfx, lbl in [("cbl1", "概念连板龙一"), ("cbl2", "概念前2板龙一"), ("cal", "概念成交龙一"), ("ind", "行业龙一"), ("mkt", "全场总龙一")]:
        sigs = {
            f"{pfx}_ld_open": t1[f"{pfx}_is_ld_opn_d"],
            f"{pfx}_nuke_le5": t1[f"{pfx}_opn_pct_d"] <= -5.0,
            f"{pfx}_nuke_le7": t1[f"{pfx}_opn_pct_d"] <= -7.0,
        }
        res[pfx] = {"label": lbl, "signals": {}}
        for sname, mask in sigs.items():
            sub = t1[mask].copy()
            sub_is = sub[sub["buy_date"] <= "2024-12-31"]
            sub_oos = sub[sub["buy_date"] >= "2025-01-01"]
            sub_strong = sub[sub["my_open_pct"] >= 2.0]
            sub_weak = sub[sub["my_open_pct"] < 0.0]
            res[pfx]["signals"][sname] = {
                "n": int(len(sub)),
                "n_unsellable_yizi": int((~sub["can_sell_925"]).sum()),
                "post_open_to_orig_mean_pct": round(float(sub["post_open_orig_ret"].mean() * 100.0), 2) if len(sub) else 0.0,
                "post_open_to_orig_med_pct": round(float(sub["post_open_orig_ret"].median() * 100.0), 2) if len(sub) else 0.0,
                "0bps": eval_early_exit_metrics(sub, "s2_ret_0bps"),
                "30bps": eval_early_exit_metrics(sub, "s2_ret_30bps"),
                "50bps": eval_early_exit_metrics(sub, "s2_ret_50bps"),
                "100bps": eval_early_exit_metrics(sub, "s2_ret_100bps"),
                "is_le24_0bps": eval_early_exit_metrics(sub_is, "s2_ret_0bps"),
                "oos_2526_0bps": eval_early_exit_metrics(sub_oos, "s2_ret_0bps"),
                "my_open_ge2_0bps": eval_early_exit_metrics(sub_strong, "s2_ret_0bps"),
                "my_open_lt0_0bps": eval_early_exit_metrics(sub_weak, "s2_ret_0bps"),
            }
            for st, g in sub.groupby("strategy"):
                m0 = eval_early_exit_metrics(g, "s2_ret_0bps")
                m50 = eval_early_exit_metrics(g, "s2_ret_50bps")
                strat_rows.append({
                    "scenario": "S2_T1_Auction_Nuke", "leader": pfx, "signal": sname, "strategy": st,
                    "n": m0["n"], "orig_mean_pct": m0["orig_mean_pct"], "new_0bps_pct": m0["new_mean_pct"],
                    "delta_0bps_pp": m0["delta_mean_pp"], "delta_50bps_pp": m50["delta_mean_pp"],
                    "orig_wr_pct": m0["orig_wr_pct"], "new_wr_pct": m0["new_wr_pct"],
                    "orig_bigloss_pct": m0["orig_big_loss_le7_pct"], "new_bigloss_pct": m0["new_big_loss_le7_pct"],
                })

    # Also evaluate KPL plate breadth auction shock
    for bname, mask in [
        ("plate_peer_nuke5_ge2", t1["plate_peer_nuke5"] >= 2),
        ("plate_peer_ld_opn_ge1", t1["plate_peer_ld_opn"] >= 1),
        ("plate_peer_opn_le_m3", t1["plate_peer_opn_mean"] <= -3.0),
    ]:
        sub = t1[mask]
        res[bname] = {
            "n": int(len(sub)),
            "post_open_to_orig_mean_pct": round(float(sub["post_open_orig_ret"].mean() * 100.0), 2) if len(sub) else 0.0,
            "0bps": eval_early_exit_metrics(sub, "s2_ret_0bps"),
            "50bps": eval_early_exit_metrics(sub, "s2_ret_50bps"),
        }

    t1.to_parquet(f"{OUT_DIR}/rd052_scenario2_t1_auction.parquet", index=False)
    return res, strat_rows


def analyze_scenario_3(hold_df: pd.DataFrame, bars: dict) -> tuple[pd.DataFrame, dict, list[dict]]:
    """
    Scenario 3: Exact 5-minute bar verification on d >= T+1 intraday leader limit-down.
    """
    p_all = hold_df[hold_df["is_pass_official"] == 1].copy()
    cand = p_all[(p_all["hold_offset"] >= 1) & ~((p_all["is_exit_day"]) & (p_all["exit_hhmm"] == 925))].copy()

    ev_rows = []
    for pfx in ("cbl1", "cbl2", "cal", "ind", "mkt"):
        sub = cand[cand[f"{pfx}_hit_ld_d"] & (~cand[f"{pfx}_is_ld_opn_d"])].copy()
        for r in sub.itertuples(index=False):
            lc6 = getattr(r, f"{pfx}_c6")
            l_ld_px = float(getattr(r, f"{pfx}_ld_px_d"))
            lname = str(getattr(r, f"{pfx}_name") or "")
            l_bars = bars.get((lc6, r.hold_d))
            m_bars = bars.get((r.c6, r.hold_d))
            if l_bars is None or m_bars is None or not np.isfinite(l_ld_px):
                continue

            # Find first 5m bar where leader's low <= ld_px + 0.005
            hit_mask = l_bars[:, 3] <= l_ld_px + 0.005
            if not hit_mask.any():
                # Rare edge: daily low touched LD due to float noise or bar rounding; check closest bar
                min_i = int(np.argmin(l_bars[:, 3]))
                if l_bars[min_i, 3] <= l_ld_px + 0.015:
                    hit_idx = min_i
                else:
                    continue
            else:
                hit_idx = int(np.argmax(hit_mask))

            t_ld = int(l_bars[hit_idx, 0])
            if t_ld >= 1500:
                # Hit LD on final 14:55-15:00 bar -> no next intraday bar on day d
                ev_rows.append({
                    "trade_uid": r.trade_uid, "strategy": r.strategy, "buy_date": r.buy_date,
                    "exit_date": r.exit_date, "hold_d": r.hold_d, "hold_offset": r.hold_offset,
                    "c6": r.c6, "name": r.name, "leader_type": pfx, "leader_c6": lc6, "leader_name": lname,
                    "t_ld": t_ld, "t_sell": -1, "status": "HIT_AT_1500_NO_NEXT_BAR",
                    "net_ret_orig": float(r.net_ret_030), "sellable": False,
                })
                continue

            # Find holding stock's bar at t_ld and immediately next bar (t_ld + 5m -> first bar > t_ld)
            m_hh = m_bars[:, 0].astype(int)
            pos_at = np.searchsorted(m_hh, t_ld)
            pos_next = np.searchsorted(m_hh, t_ld + 1)
            if pos_next >= len(m_bars):
                continue
            t_sell = int(m_hh[pos_next])

            # Check if original exit already happened BEFORE or AT t_sell
            if r.is_exit_day and int(r.exit_hhmm) <= t_sell:
                ev_rows.append({
                    "trade_uid": r.trade_uid, "strategy": r.strategy, "buy_date": r.buy_date,
                    "exit_date": r.exit_date, "hold_d": r.hold_d, "hold_offset": r.hold_offset,
                    "c6": r.c6, "name": r.name, "leader_type": pfx, "leader_c6": lc6, "leader_name": lname,
                    "t_ld": t_ld, "t_sell": t_sell, "status": "ORIG_ALREADY_EXITED",
                    "net_ret_orig": float(r.net_ret_030), "sellable": False,
                })
                continue

            bar_at = m_bars[min(pos_at, len(m_bars) - 1)]
            bar_nxt = m_bars[pos_next]
            my_ld_px = float(r.my_ld_px)
            my_zt_px = float(r.my_zt_px)
            my_pc = float(r.my_pc)

            # Sellability check at bar_nxt: if high <= my_ld_px + 0.005 (sealed at LD for whole 5m bar)
            is_sealed_ld_next = np.isfinite(my_ld_px) and (bar_nxt[2] <= my_ld_px + 0.005)
            # Holding stock's state at t_ld
            px_at_tld = float(bar_at[4])  # close of t_ld bar
            ret_at_tld_vs_pc = (px_at_tld / my_pc - 1.0) * 100.0 if (np.isfinite(my_pc) and my_pc > 0) else np.nan
            ret_at_tld_vs_open = (px_at_tld / float(r.my_open) - 1.0) * 100.0 if float(r.my_open) > 0 else np.nan
            is_zt_at_tld = np.isfinite(my_zt_px) and (px_at_tld >= my_zt_px - 0.005)

            px_mid = 0.5 * (float(bar_nxt[1]) + float(bar_nxt[4]))
            px_opn = float(bar_nxt[1])
            px_cls = float(bar_nxt[4])

            # Total trade net_ret if sold at bar_nxt
            ret_mid_0 = ((px_mid * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0) if float(r.buy_px_adj) > 0 else np.nan
            ret_opn_0 = ((px_opn * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0) if float(r.buy_px_adj) > 0 else np.nan
            ret_cls_0 = ((px_cls * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0) if float(r.buy_px_adj) > 0 else np.nan
            # Post-sell intraday drift (sell mid -> day close) and post-sell to orig exit
            post_to_eod_pct = (float(r.my_close) / px_mid - 1.0) * 100.0 if px_mid > 0 else np.nan
            post_to_orig_pct = ((1.0 + float(r.net_ret_030)) / (1.0 + ret_mid_0) - 1.0) * 100.0 if (np.isfinite(ret_mid_0) and ret_mid_0 > -0.99) else np.nan

            ev_rows.append({
                "trade_uid": r.trade_uid, "strategy": r.strategy, "buy_date": r.buy_date,
                "exit_date": r.exit_date, "hold_d": r.hold_d, "hold_offset": r.hold_offset,
                "c6": r.c6, "name": r.name, "exit_hhmm": int(r.exit_hhmm), "exit_reason": r.exit_reason,
                "leader_type": pfx, "leader_c6": lc6, "leader_name": lname,
                "t_ld": t_ld, "t_sell": t_sell,
                "status": "UNSELLABLE_LD_SEALED" if is_sealed_ld_next else "EXECUTABLE",
                "sellable": not is_sealed_ld_next,
                "my_open": float(r.my_open), "my_close": float(r.my_close),
                "my_ld_px": my_ld_px, "my_zt_px": my_zt_px,
                "px_at_tld": px_at_tld, "px_next_mid": px_mid, "px_next_open": px_opn, "px_next_close": px_cls,
                "ret_at_tld_vs_pc_pct": ret_at_tld_vs_pc,
                "ret_at_tld_vs_open_pct": ret_at_tld_vs_open,
                "is_zt_at_tld": bool(is_zt_at_tld),
                "post_to_eod_pct": post_to_eod_pct,
                "post_to_orig_pct": post_to_orig_pct,
                "net_ret_orig": float(r.net_ret_030),
                "s3_mid_0bps": float(r.net_ret_030) if is_sealed_ld_next else ret_mid_0,
                "s3_mid_50bps": float(r.net_ret_030) if is_sealed_ld_next else ((1.0 + ret_mid_0) * 0.995 - 1.0),
                "s3_mid_100bps": float(r.net_ret_030) if is_sealed_ld_next else ((1.0 + ret_mid_0) * 0.990 - 1.0),
                "s3_opn_0bps": float(r.net_ret_030) if is_sealed_ld_next else ret_opn_0,
                "s3_cls_0bps": float(r.net_ret_030) if is_sealed_ld_next else ret_cls_0,
                "is_exit_day": bool(r.is_exit_day),
            })

    ev_df = pd.DataFrame(ev_rows)
    if not ev_df.empty:
        for bcol in ("sellable", "is_zt_at_tld", "is_exit_day"):
            if bcol in ev_df.columns:
                ev_df[bcol] = ev_df[bcol].fillna(False).astype(bool)
    ev_df.to_parquet(f"{OUT_DIR}/rd052_scenario3_intraday_5m.parquet", index=False)

    res = {}
    strat_rows = []
    for pfx, lbl in [("cbl1", "概念连板龙一"), ("cbl2", "概念前2板龙一"), ("cal", "概念成交龙一"), ("ind", "行业龙一"), ("mkt", "全场总龙一")]:
        sub_all = ev_df[ev_df["leader_type"] == pfx]
        # Valid active events (before original exit and not 15:00 end-of-day)
        sub_act = sub_all[sub_all["status"].isin(["EXECUTABLE", "UNSELLABLE_LD_SEALED"])].copy()
        # Note: if a trade hit multiple days, take FIRST actionable event per trade_uid
        sub_first = sub_act.sort_values(["trade_uid", "hold_d", "t_ld"]).groupby("trade_uid", as_index=False).first()

        sub_exec = sub_first[sub_first["sellable"]].copy()
        sub_zt = sub_first[sub_first["is_zt_at_tld"]]
        sub_strong = sub_first[(~sub_first["is_zt_at_tld"]) & (sub_first["ret_at_tld_vs_pc_pct"] >= 2.0)]
        sub_mid = sub_first[(sub_first["ret_at_tld_vs_pc_pct"] >= -2.0) & (sub_first["ret_at_tld_vs_pc_pct"] < 2.0)]
        sub_weak = sub_first[sub_first["ret_at_tld_vs_pc_pct"] < 0.0]
        sub_deep_weak = sub_first[sub_first["ret_at_tld_vs_pc_pct"] < -2.0]
        sub_is = sub_first[sub_first["buy_date"] <= "2024-12-31"]
        sub_oos = sub_first[sub_first["buy_date"] >= "2025-01-01"]

        def _pack(g):
            if g.empty:
                return {"n": 0}
            m0 = eval_early_exit_metrics(g, "s3_mid_0bps", "net_ret_orig")
            m50 = eval_early_exit_metrics(g, "s3_mid_50bps", "net_ret_orig")
            m100 = eval_early_exit_metrics(g, "s3_mid_100bps", "net_ret_orig")
            return {
                **m0,
                "new_50bps_pct": m50["new_mean_pct"], "delta_50bps_pp": m50["delta_mean_pp"],
                "new_100bps_pct": m100["new_mean_pct"], "delta_100bps_pp": m100["delta_mean_pp"],
                "at_tld_vs_pc_mean_pct": round(float(g["ret_at_tld_vs_pc_pct"].mean()), 2),
                "at_tld_vs_open_mean_pct": round(float(g["ret_at_tld_vs_open_pct"].mean()), 2),
                "post_to_eod_mean_pct": round(float(g["post_to_eod_pct"].mean()), 2),
                "post_to_orig_mean_pct": round(float(g["post_to_orig_pct"].mean()), 2),
            }

        res[pfx] = {
            "label": lbl,
            "n_raw_events": int(len(sub_all)),
            "n_hit_1500": int((sub_all["status"] == "HIT_AT_1500_NO_NEXT_BAR").sum()),
            "n_already_exited": int((sub_all["status"] == "ORIG_ALREADY_EXITED").sum()),
            "n_actionable_trades": int(len(sub_first)),
            "n_unsellable_ld": int((~sub_first["sellable"]).sum()),
            "all_first_events": _pack(sub_first),
            "executable_only": _pack(sub_exec),
            "is_le24": _pack(sub_is),
            "oos_2526": _pack(sub_oos),
            "state_at_tld": {
                "zt_sealed": _pack(sub_zt),
                "nonzt_strong_ge2": _pack(sub_strong),
                "flat_m2_p2": _pack(sub_mid),
                "weak_lt0": _pack(sub_weak),
                "deep_weak_lt_m2": _pack(sub_deep_weak),
            },
        }
        for st, g in sub_first.groupby("strategy"):
            pk = _pack(g)
            strat_rows.append({
                "scenario": "S3_Intraday_5m_LD", "leader": pfx, "signal": f"{pfx}_intraday_ld", "strategy": st,
                "n": pk["n"], "orig_mean_pct": pk["orig_mean_pct"], "new_0bps_pct": pk["new_mean_pct"],
                "delta_0bps_pp": pk["delta_mean_pp"], "delta_50bps_pp": pk["delta_50bps_pp"],
                "orig_wr_pct": pk["orig_wr_pct"], "new_wr_pct": pk["new_wr_pct"],
                "orig_bigloss_pct": pk["orig_big_loss_le7_pct"], "new_bigloss_pct": pk["new_big_loss_le7_pct"],
            })

    return ev_df, res, strat_rows


def extract_micro_cases(hold_df: pd.DataFrame, ev3_df: pd.DataFrame) -> list[dict]:
    """Select 8-10 real micro cases (both true rescues and false-kill sold-at-floor/missed-leader cases)."""
    cases = []
    # Intraday 5m cases (executable, sorted by delta)
    ex3 = ev3_df[(ev3_df["sellable"] == True) & (ev3_df["leader_type"].isin(["cbl1", "ind", "cal"]))].copy()
    ex3["is_zt_at_tld"] = ex3["is_zt_at_tld"].fillna(False).astype(bool)
    ex3["delta_pp"] = (ex3["s3_mid_0bps"] - ex3["net_ret_orig"]) * 100.0
    ex3 = ex3.sort_values(["trade_uid", "hold_d", "t_ld"]).groupby("trade_uid", as_index=False).first()

    # Top 4 True Rescues (S3 intraday)
    for _, r in ex3.sort_values("delta_pp", ascending=False).head(4).iterrows():
        cases.append({
            "case_type": "S3_TRUE_RESCUE",
            "strategy": r["strategy"], "code": r["c6"], "name": r["name"],
            "buy_date": r["buy_date"], "exit_date_orig": r["exit_date"], "event_date": r["hold_d"],
            "leader_type": r["leader_type"], "leader_code": r["leader_c6"], "leader_name": r["leader_name"],
            "t_ld_hhmm": int(r["t_ld"]), "t_sell_hhmm": int(r["t_sell"]),
            "my_ret_at_tld_vs_pc_pct": round(float(r["ret_at_tld_vs_pc_pct"]), 2),
            "px_next_mid": round(float(r["px_next_mid"]), 2),
            "orig_net_ret_pct": round(float(r["net_ret_orig"] * 100.0), 2),
            "early_0bps_pct": round(float(r["s3_mid_0bps"] * 100.0), 2),
            "delta_pp": round(float(r["delta_pp"]), 2),
            "is_zt_at_tld": bool(r["is_zt_at_tld"]),
        })

    # False-Kills / Missed New Leader Rotation (S3 intraday)
    fk_zt = ex3[ex3["is_zt_at_tld"] == True].sort_values("delta_pp").head(2)
    fk_other = ex3[ex3["is_zt_at_tld"] == False].sort_values("delta_pp").head(3)
    for _, r in pd.concat([fk_zt, fk_other]).iterrows():
        cases.append({
            "case_type": "S3_FALSE_KILL_NEW_LEADER_ZT" if bool(r["is_zt_at_tld"]) else "S3_FALSE_KILL_SELL_AT_FLOOR",
            "strategy": r["strategy"], "code": r["c6"], "name": r["name"],
            "buy_date": r["buy_date"], "exit_date_orig": r["exit_date"], "event_date": r["hold_d"],
            "leader_type": r["leader_type"], "leader_code": r["leader_c6"], "leader_name": r["leader_name"],
            "t_ld_hhmm": int(r["t_ld"]), "t_sell_hhmm": int(r["t_sell"]),
            "my_ret_at_tld_vs_pc_pct": round(float(r["ret_at_tld_vs_pc_pct"]), 2),
            "px_next_mid": round(float(r["px_next_mid"]), 2),
            "orig_net_ret_pct": round(float(r["net_ret_orig"] * 100.0), 2),
            "early_0bps_pct": round(float(r["s3_mid_0bps"] * 100.0), 2),
            "delta_pp": round(float(r["delta_pp"]), 2),
            "is_zt_at_tld": bool(r["is_zt_at_tld"]),
        })

    # Also add top 2 Scenario 2 (T+1 09:25 auction) true rescue & false-kill cases
    s2 = pd.read_parquet(f"{OUT_DIR}/rd052_scenario2_t1_auction.parquet")
    s2_c = s2[s2["cbl1_is_ld_opn_d"] | (s2["cbl1_opn_pct_d"] <= -5.0) | s2["ind_is_ld_opn_d"]].copy()
    if not s2_c.empty:
        s2_c["delta_pp"] = (s2_c["s2_ret_0bps"] - s2_c["net_ret_030"]) * 100.0
        for tag, row in [("S2_TRUE_RESCUE", s2_c.sort_values("delta_pp", ascending=False).iloc[0]),
                         ("S2_FALSE_KILL", s2_c.sort_values("delta_pp").iloc[0])]:
            cases.append({
                "case_type": tag,
                "strategy": row["strategy"], "code": row["c6"], "name": row["name"],
                "buy_date": row["buy_date"], "exit_date_orig": row["exit_date"], "event_date": row["hold_d"],
                "leader_type": "cbl1/ind", "leader_code": row["cbl1_c6"] or row["ind_c6"],
                "leader_name": row["cbl1_name"] or row["ind_name"],
                "t_ld_hhmm": 925, "t_sell_hhmm": 925,
                "my_ret_at_tld_vs_pc_pct": round(float(row["my_open_pct"]), 2),
                "px_next_mid": round(float(row["my_open"]), 2),
                "orig_net_ret_pct": round(float(row["net_ret_030"] * 100.0), 2),
                "early_0bps_pct": round(float(row["s2_ret_0bps"] * 100.0), 2),
                "delta_pp": round(float(row["delta_pp"]), 2),
                "is_zt_at_tld": bool(row["my_open_pct"] >= 9.5),
            })

    return cases


def main():
    t0 = time.time()
    print("[Step2] Loading rd052_holding_days_pit.parquet ...", flush=True)
    hold_df = pd.read_parquet(HOLD_PQ)

    pairs, raw_px_map = collect_needed_5m_pairs(hold_df)
    bars, src_counts = load_and_fetch_5m_bars(pairs, raw_px_map)

    print("[Step2] Analyzing Scenario 1, 2, and 3 ...", flush=True)
    s1_res, s1_rows = analyze_scenario_1(hold_df)
    s2_res, s2_rows = analyze_scenario_2(hold_df)
    ev3_df, s3_res, s3_rows = analyze_scenario_3(hold_df, bars)

    cases = extract_micro_cases(hold_df, ev3_df)

    pd.DataFrame(s1_rows + s2_rows + s3_rows).to_csv(
        f"{OUT_DIR}/rd052_scenarios_by_strategy.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "bars_5m_coverage": {
            "pairs_needed": len(pairs),
            "pairs_loaded": len(bars),
            "hit_rate_pct": round(len(bars) / max(1, len(pairs)) * 100.0, 2),
            "sources": src_counts,
        },
        "scenario_1_t0_dead": s1_res,
        "scenario_2_t1_auction": s2_res,
        "scenario_3_intraday_5m": s3_res,
    }
    with open(f"{OUT_DIR}/rd052_scenarios_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(f"{OUT_DIR}/rd052_micro_cases.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE Step 2 in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)
    print("5m coverage:", summary["bars_5m_coverage"])
    print("\n--- S1 (cbl1 / ind / mkt cls_or_damian) ---")
    for k in ("cbl1", "cal", "ind", "mkt"):
        d = s1_res[k]["signals"][f"{k}_cls_or_damian"]
        print(f"  {k}: n_mod={d['n_modifiable']} | 0bps={d['modifiable_0bps']} | 50bps={d['modifiable_50bps']}")
    print("\n--- S2 (T+1 09:25 nuke <=-5% / ld_open) ---")
    for k in ("cbl1", "cal", "ind", "mkt"):
        for sig in (f"{k}_ld_open", f"{k}_nuke_le5"):
            d = s2_res[k]["signals"][sig]
            print(f"  {sig}: n={d['n']} | post_orig={d['post_open_to_orig_mean_pct']}% | 0bps={d['0bps'].get('delta_mean_pp')}pp | 50bps={d['50bps'].get('delta_mean_pp')}pp | strong>=2={d['my_open_ge2_0bps'].get('delta_mean_pp')} | weak<0={d['my_open_lt0_0bps'].get('delta_mean_pp')}")
    print("\n--- S3 (Intraday 5m LD) ---")
    for k in ("cbl1", "cal", "ind", "mkt"):
        d = s3_res[k]["all_first_events"]
        st = s3_res[k]["state_at_tld"]
        print(f"  {k}: n={d.get('n')} | unsellable={s3_res[k]['n_unsellable_ld']} | 0bps_delta={d.get('delta_mean_pp')}pp | 50bps_delta={d.get('delta_50bps_pp')}pp | at_tld_vs_pc={d.get('at_tld_vs_pc_mean_pct')}% | post_eod={d.get('post_to_eod_mean_pct')}% | zt={st['zt_sealed'].get('n')}/{st['zt_sealed'].get('delta_mean_pp')} | weak<0={st['weak_lt0'].get('n')}/{st['weak_lt0'].get('delta_mean_pp')}")


if __name__ == "__main__":
    main()
