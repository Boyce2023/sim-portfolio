#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part1_alpha_vs_beta.py — Alpha vs Market Base-Pool Beta Decomposition (2021-11-16 .. 2026-12-03).
Measures Strategy Return MINUS Raw Base Pool Return across E1_IS, E2_VAL, E3_VAULT, E4_Q4_RECENT.
Zero yfinance (D12). Read-only on upstream files.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json, pickle, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")


def assign_epoch(dt: str) -> str:
    if dt <= "2023-12-31":
        return "E1_IS"
    if dt <= "2025-06-30":
        return "E2_VAL"
    if dt <= "2026-09-30":
        return "E3_VAULT"
    return "E4_Q4_RECENT"


def main() -> None:
    t0 = time.time()
    print("[Part 1] Loading stock_flow_chip_pit.parquet...", flush=True)
    cols = [
        "date", "code6", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak",
        "zt_cnt_20d", "dist_ma20", "dd_from_20d_high",
    ]
    df = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    df = df[df["date"] >= "2021-11-01"].copy()
    df.sort_values(["code6", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Global calendar index to verify next-day adjacency
    cal = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(cal)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)

    # Adjusted prices (adj_close / close)
    adjf = np.where((df["close"] > 0) & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    df["adj_open"] = df["open"] * adjf
    df["adj_c"] = np.where(df["adj_close"] > 0, df["adj_close"], df["close"])

    g = df.groupby("code6", sort=False)
    df["prev_streak"] = g["streak"].shift(1).fillna(0).astype(int)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0).astype(int)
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
    df["prev2_d_idx"] = g["d_idx"].shift(2).fillna(-99).astype(np.int32)

    # Market max streak on T-2 (shifted to T)
    day_max_st = df[~df["is_st"] & df["mkt"].isin(["SH10", "SZ10"])].groupby("date")["streak"].max().to_dict()
    df["mkt_max_st"] = df["date"].map(day_max_st).fillna(0).astype(int)
    df["prev2_mkt_max_st"] = g["mkt_max_st"].shift(2).fillna(99).astype(int)

    # Forward returns (T+1 close & T+2 close vs buy_date open, net 30bps)
    df["t1_adj_c"] = g["adj_c"].shift(-1)
    df["t1_d_idx"] = g["d_idx"].shift(-1).fillna(-99).astype(np.int32)
    df["t2_adj_c"] = g["adj_c"].shift(-2)
    df["t2_d_idx"] = g["d_idx"].shift(-2).fillna(-99).astype(np.int32)

    valid_open = (df["adj_open"] > 0) & (df["d_idx"] - df["prev_d_idx"] <= 3)
    df["ret_o2t0c_030"] = np.where(valid_open & (df["adj_c"] > 0), df["adj_c"] / df["adj_open"] - 1.0 - 0.003, np.nan)
    df["ret_o2t1c_030"] = np.where(valid_open & (df["t1_adj_c"] > 0) & (df["t1_d_idx"] - df["d_idx"] <= 5), df["t1_adj_c"] / df["adj_open"] - 1.0 - 0.003, np.nan)
    df["ret_o2t2c_030"] = np.where(valid_open & (df["t2_adj_c"] > 0) & (df["t2_d_idx"] - df["d_idx"] <= 6), df["t2_adj_c"] / df["adj_open"] - 1.0 - 0.003, np.nan)

    # Slice >= 2021-11-16
    df = df[df["date"] >= "2021-11-16"].copy()
    is10 = df["mkt"].isin(["SH10", "SZ10"]) & (~df["is_st"])
    is20 = (df["mkt"] == "20cm") & (~df["is_st"])
    adj_ok = (df["d_idx"] - df["prev_d_idx"] == 1)
    non_yz_open = (~df["is_yizi"]) & (df["open"] > 0) & (df["open_ret"] < 0.097)
    non_yz20_open = (~df["is_yizi"]) & (df["open"] > 0) & (df["open_ret"] < 0.195)

    # Exact Raw Base Pools
    prev_dt_px = np.floor(df["prev_pre_c"] * 0.90 * 100.0 + 0.5) / 100.0
    prev_touch_dt = (df["prev_low"] <= prev_dt_px + 0.011) & (df["prev_pre_c"] > 0)

    pools_mask = {
        "1to2": is10 & adj_ok & (df["prev_streak"] == 1) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(0.020, 0.080),
        "2to3": is10 & adj_ok & (df["prev_streak"] == 2) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(-0.065, 0.025),
        "3to4": is10 & adj_ok & (df["prev_streak"] == 3) & (~df["prev_is_yizi"]) & non_yz_open & df["open_ret"].between(0.030, 0.092),
        "4to5": is10 & adj_ok & (df["prev_streak"] == 4) & non_yz_open & df["open_ret"].between(0.020, 0.075),
        "20cm": is20 & adj_ok & df["prev_is_zt"] & (~df["prev_is_yizi"]) & non_yz20_open & df["open_ret"].between(-0.100, -0.030),
        "high": is10 & adj_ok & (df["d_idx"] - df["prev2_d_idx"] == 2) & (df["prev2_streak"] >= 4) & (df["prev2_streak"] == df["prev2_mkt_max_st"]) & (~df["prev_is_zt"]) & (df["prev_close"] > df["prev_open"]) & non_yz_open & df["open_ret"].between(-0.065, 0.045),
        "pry": is10 & adj_ok & prev_touch_dt & (~df["prev_is_dt"]) & (df["prev_zt_cnt_20d"] == 0) & (df["prev_dist_ma20"] < -0.15) & (df["prev_dd20_high"] < -0.20) & non_yz_open & df["open_ret"].between(0.000, 0.050),
    }

    # Build lookup of (date, code6) -> ret_o2t1c_030 for ALL stocks (to measure pure selection alpha)
    df["epoch"] = df["date"].map(assign_epoch)
    raw_stats = {}
    for st, msk in pools_mask.items():
        sub = df[msk & df["ret_o2t1c_030"].notna()].copy()
        st_res = {}
        wins = [
            ("ALL", (sub["date"] >= "2021-11-16")),
            ("E1_IS", (sub["epoch"] == "E1_IS")),
            ("E2_VAL", (sub["epoch"] == "E2_VAL")),
            ("E3_VAULT", (sub["epoch"] == "E3_VAULT")),
            ("E4_Q4_RECENT", (sub["epoch"] == "E4_Q4_RECENT")),
            ("E4_Q4_PRE", (sub["date"] >= "2026-10-01") & (sub["date"] <= "2026-11-16")),
            ("E4_TRUE_FUT", (sub["date"] >= "2026-11-12")),
        ]
        for wn, wm in wins:
            wsub = sub[wm]
            r = wsub["ret_o2t1c_030"].to_numpy(float)
            r2 = wsub["ret_o2t2c_030"].dropna().to_numpy(float)
            st_res[wn] = {
                "n_raw": int(len(r)),
                "n_days": int(wsub["date"].nunique()),
                "raw_o2t1c_mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
                "raw_o2t1c_wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
                "raw_o2t1c_med_pct": round(float(np.median(r) * 100.0), 2) if len(r) else None,
                "raw_o2t2c_mean_pct": round(float(r2.mean() * 100.0), 2) if len(r2) else None,
            }
        raw_stats[st] = st_res

    # Load V23.2 (V25.0) standalone pools & 00_V232_Base & elig_pools
    vp232 = pickle.load(open(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/vp_v232_full.pkl", "rb"))
    st2 = pickle.load(open(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/stage2_trades_030.pkl", "rb"))
    c_full = pickle.load(open(SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_full.pkl", "rb"))

    # Attach exact o2t1c_030 to every stock in elig_pools & vp232
    o2t1c_lu = df.set_index(["date", "code6"])["ret_o2t1c_030"].to_dict()

    p6 = vp232["pools_by_fee"]["030"]["pool6"].copy()
    ep45 = vp232["pools_by_fee"]["030"]["ep45"].copy()
    fg = vp232["pools_by_fee"]["030"]["fangong"].copy()
    stand_all = pd.concat([p6, ep45], ignore_index=True)
    stand_all["code6"] = stand_all["code6"].astype(str).str.zfill(6)
    stand_all["epoch"] = stand_all["buy_date"].map(assign_epoch)
    stand_all["o2t1c_030"] = [o2t1c_lu.get((str(r.buy_date)[:10], r.code6), np.nan) for r in stand_all.itertuples(index=False)]

    strat_epoch_table = {}
    for st in ["1to2", "2to3", "3to4", "4to5", "20cm", "high", "pry"]:
        gsub = stand_all[stand_all["strategy"] == st]
        ep_res = {}
        for wn, lo, hi in [
            ("ALL", "2021-11-16", "2026-11-16"),
            ("E1_IS", "2021-11-16", "2023-12-31"),
            ("E2_VAL", "2024-01-01", "2025-06-30"),
            ("E3_VAULT", "2025-07-01", "2026-09-30"),
            ("E4_Q4_PRE", "2026-10-01", "2026-11-16"),
        ]:
            w = gsub[(gsub["buy_date"] >= lo) & (gsub["buy_date"] <= hi)]
            r_net = w["net_ret"].to_numpy(float)
            r_1d = w["o2t1c_030"].dropna().to_numpy(float)
            rw = raw_stats[st][wn if wn != "E4_Q4_PRE" else "E4_Q4_PRE"]
            raw_m = rw["raw_o2t1c_mean_pct"]
            ep_res[wn] = {
                "n": int(len(w)),
                "strat_net_mean_pct": round(float(r_net.mean() * 100.0), 2) if len(r_net) else None,
                "strat_net_wr_pct": round(float((r_net > 0).mean() * 100.0), 2) if len(r_net) else None,
                "strat_o2t1c_mean_pct": round(float(r_1d.mean() * 100.0), 2) if len(r_1d) else None,
                "raw_o2t1c_mean_pct": raw_m,
                "alpha_total_pp": round(float(r_net.mean() * 100.0) - raw_m, 2) if (len(r_net) and raw_m is not None) else None,
                "alpha_selection_only_pp": round(float(r_1d.mean() * 100.0) - raw_m, 2) if (len(r_1d) and raw_m is not None) else None,
            }
        strat_epoch_table[st] = ep_res

    # Also compute overall V25.0 single-slot portfolio vs matched base pool weighted by strategy
    v25_df = st2["00_V232_Base"].copy()
    v25_df["code6"] = v25_df["code6"].astype(str).str.zfill(6)
    v25_df["epoch"] = v25_df["buy_date"].map(assign_epoch)
    port_epoch = {}
    for wn, lo, hi in [
        ("ALL", "2021-11-16", "2026-11-16"),
        ("E1_IS", "2021-11-16", "2023-12-31"),
        ("E2_VAL", "2024-01-01", "2025-06-30"),
        ("E3_VAULT", "2025-07-01", "2026-09-30"),
        ("E4_Q4_PRE", "2026-10-01", "2026-11-16"),
    ]:
        w = v25_df[(v25_df["buy_date"] >= lo) & (v25_df["buy_date"] <= hi)]
        r = w["net_ret"].to_numpy(float)
        port_epoch[wn] = {
            "n": int(len(w)),
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
            "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
            "med_pct": round(float(np.median(r) * 100.0), 2) if len(r) else None,
            "trades": w[["buy_date", "code6", "name", "strategy", "net_ret"]].to_dict("records") if wn == "E4_Q4_PRE" else [],
        }

    out = {
        "raw_base_pool_stats": raw_stats,
        "standalone_alpha_vs_raw": strat_epoch_table,
        "v25_portfolio_epochs_pre_cutoff": port_epoch,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (AUDIT_DIR / "part1_alpha_vs_beta.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== RAW BASE POOL (open -> T+1 close, net 30bps) BY EPOCH ===")
    for st, d in raw_stats.items():
        print(f"  {st:5s}: ALL={d['ALL']['raw_o2t1c_mean_pct']:+.2f}% (n={d['ALL']['n_raw']}) | "
              f"E1={d['E1_IS']['raw_o2t1c_mean_pct']:+.2f}% ({d['E1_IS']['n_raw']}) | "
              f"E2={d['E2_VAL']['raw_o2t1c_mean_pct']:+.2f}% ({d['E2_VAL']['n_raw']}) | "
              f"E3={d['E3_VAULT']['raw_o2t1c_mean_pct']:+.2f}% ({d['E3_VAULT']['n_raw']}) | "
              f"Q4_PRE={d['E4_Q4_PRE']['raw_o2t1c_mean_pct']:+.2f}% ({d['E4_Q4_PRE']['n_raw']}) | "
              f"TRUE_FUT={d['E4_TRUE_FUT']['raw_o2t1c_mean_pct'] if d['E4_TRUE_FUT']['raw_o2t1c_mean_pct'] is not None else 'NA'} ({d['E4_TRUE_FUT']['n_raw']})")

    print("\n=== STRATEGY STANDALONE ALPHA OVER RAW POOL (Total Edge / Pure Selection Alpha) ===")
    for st, d in strat_epoch_table.items():
        parts = []
        for wn in ["E1_IS", "E2_VAL", "E3_VAULT", "E4_Q4_PRE"]:
            v = d[wn]
            parts.append(f"{wn}:n={v['n']} st={v['strat_net_mean_pct']}% sel={v['strat_o2t1c_mean_pct']}% raw={v['raw_o2t1c_mean_pct']}% alp={v['alpha_total_pp']}pp(sel={v['alpha_selection_only_pp']}pp)")
        print(f"  {st:5s}: " + " | ".join(parts))
    print(f"\n[DONE] Saved part1_alpha_vs_beta.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
