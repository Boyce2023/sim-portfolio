#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD053 Step 2: 5-Minute Bar Fetching + Full Baseline & Bidirectional Empirical Suite.

Covers all 7 strategies (Official 1,195 = 1,158 6-strat + 37 4to5 SJ114; plus Full Buyable 3,988):
  1. 5m Bar Fetcher (local parquets + RD052 cache read-only + Baostock proxy-free fallback)
     for every intraday yizi-leader crack day (State D) across holding & leader stocks.
  2. Baseline Association Table (Pre-open vs Post-open to Orig Exit / T+1 Close, ZT%, Damian%,
     Trade-Mean & Day-Equal-Mean) across Layer 1 (cyz), Layer 2 (myz), Existence Control,
     State E (T0 prior yizi leader dead), and Board-Height Stage Effects (2b / 3-4b / 5b+ / 6b+).
  3. Direction 1 (Positive Hold Extension / 格局延卖):
     - T+1 <=1035 exits -> T+1 15:00 (and conditional ZT ride to T+2)
     - T+1 >=1345 exits -> T+2 09:25 / T+2 15:00 (with strict limit-down DtDefer & red-hold check)
  4. Direction 2 (Negative Early Escape / 提前逃生):
     - T+1 09:25 auction escape (cyz/myz C_LOW_NUKE / B+C / State E) + Karwei Strong-Hold Shield
     - Intraday 5m State D crack escape (Crack_FirstOpen / Crack_Drop3 / Crack_Red) at next 5m bar
     - Slippage stress (0 / 30 / 50 / 100 bps)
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
import resource
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd053_yizi_youzi_leader_hold_20261127"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"
HOLD_PQ = f"{OUT_DIR}/rd053_holding_days_pit.parquet"
CACHE_5M_PQ = f"{OUT_DIR}/rd053_5m_bars_cache.parquet"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def to_bs_code(c6: str) -> str:
    c6 = str(c6).zfill(6)
    return f"sh.{c6}" if c6.startswith(("6", "9")) else f"sz.{c6}"


def collect_needed_5m_pairs(hold_df: pd.DataFrame) -> tuple[set[tuple[str, str]], dict[tuple[str, str], float]]:
    """Collect all (c6, hold_d) pairs needed for intraday yizi-crack (State D) across ALL buyable trades."""
    sub = hold_df[(hold_df["hold_offset"] >= 1) & (hold_df["in_orig_window"])].copy()
    sub = sub[~((sub["is_exit_day"]) & (sub["exit_hhmm"] == 925))]

    pairs = set()
    raw_close_map = {}

    for r in sub.itertuples(index=False):
        raw_close_map[(r.c6, r.hold_d)] = float(r.my_close)
        if r.cyz_exists and pd.notna(r.cyz_pc_d) and pd.notna(r.cyz_ret_1d_d):
            raw_close_map[(r.cyz_c6, r.hold_d)] = float(r.cyz_pc_d) * (1.0 + float(r.cyz_ret_1d_d) / 100.0)
        if r.myz_exists and pd.notna(r.myz_pc_d) and pd.notna(r.myz_ret_1d_d):
            raw_close_map[(r.myz_c6, r.hold_d)] = float(r.myz_pc_d) * (1.0 + float(r.myz_ret_1d_d) / 100.0)

        need_my = False
        if bool(r.cyz_cracked_yizi_intraday_d) and r.cyz_c6:
            pairs.add((r.cyz_c6, r.hold_d))
            need_my = True
        if bool(r.myz_cracked_yizi_intraday_d) and r.myz_c6:
            pairs.add((r.myz_c6, r.hold_d))
            need_my = True
        if need_my:
            pairs.add((r.c6, r.hold_d))

    return pairs, raw_close_map


def load_and_fetch_5m_bars(
    pairs: set[tuple[str, str]],
    raw_close_map: dict[tuple[str, str], float],
) -> tuple[dict[tuple[str, str], np.ndarray], dict]:
    """Load 5m bars from rd053 cache -> local parquets -> Baostock fallback (zero proxy)."""
    bars = {}
    src_counts = {"cached_rd053": 0, "local_parquet": 0, "baostock": 0, "missing": 0}

    def _norm_add(c6: str, dt: str, arr: np.ndarray, src_tag: str):
        key = (c6, dt)
        if key in bars or arr is None or len(arr) == 0:
            return
        rc = raw_close_map.get(key)
        if rc is not None and np.isfinite(rc) and rc > 0:
            c_last = float(arr[-1, 4])
            if c_last > 0 and abs(c_last / rc - 1.0) > 0.015:
                scale = rc / c_last
                arr = arr.copy()
                arr[:, 1:5] *= scale
                arr[:, 6] *= scale
        bars[key] = arr.astype(np.float64)
        src_counts[src_tag] += 1

    if os.path.exists(CACHE_5M_PQ):
        cdf = pd.read_parquet(CACHE_5M_PQ)
        cdf["c6"] = cdf["c6"].astype(str).str.zfill(6)
        cdf["dt"] = cdf["dt"].astype(str).str[:10]
        for (c6, dt), g in cdf.sort_values(["c6", "dt", "hhmm_int"]).groupby(["c6", "dt"], sort=False):
            if (c6, dt) in pairs:
                _norm_add(c6, dt, g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float), "cached_rd053")

    rem = pairs - set(bars.keys())
    if rem:
        rem_codes = sorted({c for c, _ in rem})
        local_sources = [
            (f"{SIM}/data/all_strategies_5m_complete_pit.parquet", "date"),
            (f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet", "dt"),
            (f"{SIM}/output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet", "date"),
            (f"{SIM}/backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet", "date"),
        ]
        for p, dt_col in local_sources:
            if not os.path.exists(p) or not rem:
                continue
            rem_codes = sorted({c for c, _ in rem})
            cols = ["c6", dt_col, "hhmm_int", "open", "high", "low", "close", "volume", "amount"]
            try:
                sc = ds.dataset(p).scanner(columns=cols, filter=ds.field("c6").isin(rem_codes), batch_size=131072, use_threads=False)
                dfp = sc.to_table().to_pandas()
            except Exception:
                dfp = pd.read_parquet(p, columns=cols)
                dfp = dfp[dfp["c6"].astype(str).str.zfill(6).isin(rem_codes)].copy()
            if dfp.empty:
                continue
            dfp["c6"] = dfp["c6"].astype(str).str.zfill(6)
            dfp["dt"] = dfp[dt_col].astype(str).str[:10]
            dfp["_keep"] = [((c, d) in rem) for c, d in zip(dfp["c6"], dfp["dt"])]
            dfp = dfp[dfp["_keep"]].sort_values(["c6", "dt", "hhmm_int"])
            for (c6, dt), g in dfp.groupby(["c6", "dt"], sort=False):
                _norm_add(c6, dt, g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float), "local_parquet")
            rem = pairs - set(bars.keys())
            del dfp
            gc.collect()
            pa.default_memory_pool().release_unused()

    rem = sorted(pairs - set(bars.keys()))
    print(f"[Step2] 5m pairs needed={len(pairs)} | local/cached={len(bars)} | Baostock to fetch={len(rem)}", flush=True)
    missing_list = []
    if rem:
        import baostock as bs
        lg = bs.login()
        assert lg.error_code == "0", f"Baostock login failed: {lg.error_msg}"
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
                    break
                else:
                    time.sleep(0.3 * (att + 1))
            if not ok:
                src_counts["missing"] += 1
                missing_list.append((c6, dt))
            if idx_i % 50 == 0 or idx_i == len(rem):
                print(f"  Baostock progress: {idx_i}/{len(rem)} (fetched={src_counts['baostock']}, missing={src_counts['missing']})", flush=True)
        bs.logout()

    out_rows = []
    for (c6, dt), arr in sorted(bars.items()):
        for r in arr:
            out_rows.append((c6, dt, int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6])))
    if out_rows:
        cdf_out = pd.DataFrame(out_rows, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        cdf_out.to_parquet(CACHE_5M_PQ, index=False)
        print(f"[Step2] Saved {len(cdf_out):,} 5m bar rows ({len(bars)} pairs) to {CACHE_5M_PQ}", flush=True)

    return bars, {"src_counts": src_counts, "n_needed": len(pairs), "n_fetched_total": len(bars), "hit_rate_pct": round(len(bars) / max(1, len(pairs)) * 100.0, 2), "missing_sample": missing_list[:20]}


def load_fallback_defer_bars(hold_df: pd.DataFrame) -> dict[tuple[str, str], tuple[float, float, float, bool, bool]]:
    """Load up to T+6 post-T+2 daily bars ONLY for rare trades whose extended hold lands on limit-down at T+1/T+2."""
    sub = hold_df[(hold_df["hold_offset"] >= 1) & (hold_df["hold_offset"] <= 2) & (hold_df["my_is_dt_cls"] | hold_df["my_is_dt_yizi"])]
    codes = sorted(sub["c6"].unique().tolist())
    if not codes:
        return {}
    sd = ds.dataset(f"{WAVE1}/stock_day_core_features_pit.parquet").scanner(
        columns=["dt", "c6", "open", "close", "adj_factor", "is_dt", "is_yizi_dt"],
        filter=ds.field("c6").isin(codes) & (ds.field("dt") >= "2021-01-01"),
        use_threads=False,
    ).to_table().to_pandas()
    sd["dt"] = sd["dt"].astype(str).str[:10]
    sd["c6"] = sd["c6"].astype(str).str.zfill(6)
    sd = sd.sort_values(["c6", "dt"]).reset_index(drop=True)
    lu = {}
    by_c6 = {}
    for c6, g in sd.groupby("c6", sort=False):
        by_c6[c6] = g.reset_index(drop=True)
    return by_c6


def summarize_group_metrics(df_sub: pd.DataFrame) -> dict:
    """Compute pre-open, post-open incremental, ZT%, damian%, trade-mean and day-eq-mean metrics."""
    n = len(df_sub)
    if n == 0:
        return {"n": 0, "n_days": 0}
    op_pct = df_sub["my_open_pct"].to_numpy(float)
    r_orig = df_sub["net_ret_030"].to_numpy(float)
    r_open = df_sub["my_ret_open_030"].to_numpy(float)
    r_cls_t1 = df_sub["my_ret_cls_030"].to_numpy(float)

    # Incremental post-open return: from T+1 09:25 open to orig exit, and T+1 09:25 open to T+1 close
    valid_po = np.isfinite(r_open) & (1.0 + r_open > 1e-6) & (~df_sub["my_is_dt_yizi"].to_numpy(bool))
    po_orig = np.where(valid_po, (1.0 + r_orig) / (1.0 + r_open) - 1.0, np.nan)
    po_t1_cls = np.where(valid_po & np.isfinite(r_cls_t1), (1.0 + r_cls_t1) / (1.0 + r_open) - 1.0, np.nan)
    cl_op_t1 = (df_sub["my_close"].to_numpy(float) / df_sub["my_open"].to_numpy(float) - 1.0) * 100.0
    damian = (df_sub["my_ret_1d"].to_numpy(float) <= -5.0) | (cl_op_t1 <= -5.0)

    day_eq_ret = float(df_sub.groupby("buy_date")["net_ret_030"].mean().mean() * 100.0)
    day_eq_po = float(df_sub.assign(_po=po_orig).dropna(subset=["_po"]).groupby("buy_date")["_po"].mean().mean() * 100.0) if np.isfinite(po_orig).any() else np.nan
    day_eq_op = float(df_sub.groupby("buy_date")["my_open_pct"].mean().mean())

    return {
        "n": int(n),
        "n_days": int(df_sub["buy_date"].nunique()),
        "my_open_pct": round(float(np.nanmean(op_pct)), 2),
        "day_eq_open_pct": round(day_eq_op, 2),
        "post_open_to_orig_pct": round(float(np.nanmean(po_orig) * 100.0), 2) if np.isfinite(po_orig).any() else np.nan,
        "day_eq_post_open_orig_pct": round(day_eq_po, 2) if np.isfinite(day_eq_po) else np.nan,
        "post_open_to_t1_cls_pct": round(float(np.nanmean(po_t1_cls) * 100.0), 2) if np.isfinite(po_t1_cls).any() else np.nan,
        "my_zt_t1_pct": round(float(df_sub["my_is_zt"].mean() * 100.0), 1),
        "my_damian_t1_pct": round(float(np.mean(damian) * 100.0), 1),
        "orig_net_ret_pct": round(float(r_orig.mean() * 100.0), 2),
        "day_eq_net_ret_pct": round(day_eq_ret, 2),
        "orig_wr_pct": round(float((r_orig > 0).mean() * 100.0), 1),
    }


def build_baseline_and_stage_tables(hold_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build full baseline association & streak stage-effect tables across Official (1,195) and Buyable (3,988)."""
    tp1_all = hold_df[hold_df["hold_offset"] == 1].copy()

    # Precompute refined state sub-labels
    for pfx in ("cyz", "myz"):
        sa = tp1_all[f"{pfx}_seal_amt_d1"].fillna(0.0)
        st925 = tp1_all[f"{pfx}_state_0925"]
        op = tp1_all[f"{pfx}_opn_pct_d"]
        sub_lbl = np.where(
            ~tp1_all[f"{pfx}_exists"], "NO_LEADER",
            np.where(
                st925 == "A_YIZI_OPEN",
                np.where(sa >= 1e8, "A1_YIZI_StrongSeal_ge1yi", "A2_YIZI_WeakSeal_lt1yi"),
                np.where(
                    st925 == "B_HIGH_OPEN",
                    np.where(op >= 5.0, "B2_HIGH_ge5pct", "B1_HIGH_0_to_5pct"),
                    np.where(op <= -5.0, "C2_NUKE_le_m5pct", "C1_LOW_m5_to_0pct"),
                ),
            ),
        )
        tp1_all[f"{pfx}_state_0925_fine"] = sub_lbl

    assoc_rows = []
    pools = [("OFFICIAL_1195", tp1_all[tp1_all["is_pass_official"] == 1]), ("BUYABLE_ALL", tp1_all)]
    strat_slices = [
        ("ALL7", lambda d: d),
        ("EX_PRY", lambda d: d[d["strategy"] != "pry"]),
        ("1to2", lambda d: d[d["strategy"] == "1to2"]),
        ("2to3", lambda d: d[d["strategy"] == "2to3"]),
        ("3to4", lambda d: d[d["strategy"] == "3to4"]),
        ("4to5", lambda d: d[d["strategy"] == "4to5"]),
        ("high", lambda d: d[d["strategy"] == "high"]),
        ("pry", lambda d: d[d["strategy"] == "pry"]),
        ("20cm", lambda d: d[d["strategy"] == "20cm"]),
    ]
    win_slices = [
        ("FULL", lambda d: d),
        ("IS_le24", lambda d: d[d["buy_date"] <= "2024-12-31"]),
        ("OOS_2526", lambda d: d[d["buy_date"] >= "2025-01-01"]),
        ("Y2026", lambda d: d[d["buy_date"] >= "2026-01-01"]),
    ]

    for pool_lbl, p_df in pools:
        for st_lbl, st_fn in strat_slices:
            ds_st = st_fn(p_df)
            for w_lbl, w_fn in win_slices:
                dw = w_fn(ds_st)
                if dw.empty:
                    continue
                # Skip fine per-strategy × IS/OOS explosion for minor bins only when pool is BUYABLE_ALL
                if pool_lbl == "BUYABLE_ALL" and w_lbl == "Y2026":
                    continue
                # 1. Layer 1 cyz_state_0925 + existence + State E + fine + EOD State D
                groups_to_run = [
                    ("cyz_0925", "ALL", dw),
                    ("cyz_0925", "HAS_CYZ_LEADER", dw[dw["cyz_exists"]]),
                    ("cyz_0925", "NO_CYZ_LEADER", dw[~dw["cyz_exists"]]),
                ]
                for gval, gdf in dw.groupby("cyz_state_0925"):
                    groups_to_run.append(("cyz_0925", gval, gdf))
                if st_lbl in ("ALL7", "EX_PRY") or w_lbl == "FULL":
                    for gval, gdf in dw.groupby("cyz_state_0925_fine"):
                        if gval != "NO_LEADER":
                            groups_to_run.append(("cyz_0925_fine", gval, gdf))
                    for gval, gdf in dw[dw["cyz_state_0925"] == "A_YIZI_OPEN"].groupby("cyz_state_eod"):
                        groups_to_run.append(("cyz_eod_among_A", gval, gdf))
                groups_to_run.append(("stateE_cyz", "T0_CYZ_DEAD", dw[dw["t0_cyz_prev_dead_t0"]]))
                groups_to_run.append(("stateE_cyz", "T0_CYZ_BROKEN", dw[dw["t0_cyz_prev_broken_t0"]]))

                # 2. Layer 2 myz_state_0925 + fine + State E
                for gval, gdf in dw.groupby("myz_state_0925"):
                    groups_to_run.append(("myz_0925", gval, gdf))
                if st_lbl in ("ALL7", "EX_PRY") or w_lbl == "FULL":
                    for gval, gdf in dw.groupby("myz_state_0925_fine"):
                        if gval != "NO_LEADER":
                            groups_to_run.append(("myz_0925_fine", gval, gdf))
                    for gval, gdf in dw[dw["myz_state_0925"] == "A_YIZI_OPEN"].groupby("myz_state_eod"):
                        groups_to_run.append(("myz_eod_among_A", gval, gdf))
                groups_to_run.append(("stateE_myz", "T0_MYZ_DEAD", dw[dw["t0_myz_prev_dead_t0"]]))
                groups_to_run.append(("stateE_myz", "T0_MYZ_ALIVE_OR_NONE", dw[~dw["t0_myz_prev_dead_t0"]]))

                for dim_lbl, val_lbl, gdf in groups_to_run:
                    if gdf.empty:
                        continue
                    m = summarize_group_metrics(gdf)
                    assoc_rows.append({"pool": pool_lbl, "strategy": st_lbl, "window": w_lbl, "dimension": dim_lbl, "state": val_lbl, **m})

    # Stage Effects: board count (2b / 3-4b / 5b+ / 6b+) x state_0925
    stage_rows = []
    for pool_lbl, p_df in pools:
        for st_lbl, st_fn in [("ALL7", lambda d: d), ("EX_PRY", lambda d: d[d["strategy"] != "pry"]), ("1to2", lambda d: d[d["strategy"] == "1to2"]), ("20cm", lambda d: d[d["strategy"] == "20cm"]), ("3to4", lambda d: d[d["strategy"] == "3to4"]), ("pry", lambda d: d[d["strategy"] == "pry"])]:
            ds_st = st_fn(p_df)
            for pfx in ("cyz", "myz"):
                sub_ex = ds_st[ds_st[f"{pfx}_exists"]]
                if sub_ex.empty:
                    continue
                sk = sub_ex[f"{pfx}_streak_d1"]
                bins = [
                    ("2b", sk == 2),
                    ("3_4b_accel", (sk >= 3) & (sk <= 4)),
                    ("5b_plus_high", sk >= 5),
                    ("6b_plus_climax", sk >= 6),
                ]
                for b_lbl, b_mask in bins:
                    db = sub_ex[b_mask]
                    for state_v in ["A_YIZI_OPEN", "B_HIGH_OPEN", "C_LOW_NUKE_OPEN"]:
                        gs = db[db[f"{pfx}_state_0925"] == state_v]
                        if gs.empty:
                            continue
                        m = summarize_group_metrics(gs)
                        stage_rows.append({"pool": pool_lbl, "strategy": st_lbl, "leader_layer": pfx, "streak_stage": b_lbl, "state_0925": state_v, **m})

    return pd.DataFrame(assoc_rows), pd.DataFrame(stage_rows)


def evaluate_dir1_hold_extensions(hold_df: pd.DataFrame, defer_bars: dict) -> pd.DataFrame:
    """
    Direction 1 (Positive Hold Extension / 格局延卖):
      When cyz or myz continues yizi at T+1 09:25 (A_YIZI_OPEN), test holding longer:
        - H1_DelayToT1_1500: for trades exiting at T+1 <=1035 -> delay to T+1 15:00
        - H2_DelayToT1_1500_ZTRideT2: same, and if my_is_zt at T+1 15:00 -> ride to T+2 15:00
        - H3_ExtT1_1500_to_T2_0925: for trades exiting at T+1 >=1345 -> extend to T+2 09:25
        - H4_ExtT1_1500_to_T2_1500: for trades exiting at T+1 >=1345 -> extend to T+2 15:00
        - H5_Combined_BidirecPlus1: <=1035 -> T+1 15:00 & >=1345 -> T+2 09:25 (and T+2 15:00)
      Includes strict limit-down DtDefer liquidity handling!
    """
    by_uid = {uid: g.sort_values("hold_offset").reset_index(drop=True) for uid, g in hold_df.groupby("trade_uid", sort=False)}

    def _safe_defer_exit(c6: str, start_dt: str, buy_px_adj: float, fee: float = 0.003) -> tuple[str, int, float, bool]:
        """If exit is locked limit-down, defer to next tradable non-yizi-dt open (or close)."""
        g = defer_bars.get(c6)
        if g is None or g.empty:
            return start_dt, 1500, np.nan, True
        sub = g[g["dt"] > start_dt]
        for r in sub.itertuples(index=False):
            if not bool(r.is_yizi_dt):
                px = float(r.open) * float(r.adj_factor)
                ret = (px / buy_px_adj) * (1.0 - fee) - 1.0
                return r.dt, 925, float(ret), True
        last = sub.iloc[-1] if not sub.empty else g.iloc[-1]
        px = float(last["close"]) * float(last["adj_factor"])
        return str(last["dt"]), 1500, float((px / buy_px_adj) * (1.0 - fee) - 1.0), True

    # Build per-trade T+1 / T+2 candidate hold-extend returns once
    base_records = []
    for uid, g in by_uid.items():
        if len(g) < 2:
            continue
        t1_sub = g[g["hold_offset"] == 1]
        if t1_sub.empty:
            continue
        t1 = t1_sub.iloc[0]
        if str(t1["exit_date"]) != str(t1["hold_d"]):
            # Trade already holds to T+2 or later under original rule
            continue
        t2_sub = g[g["hold_offset"] == 2]
        t2 = t2_sub.iloc[0] if not t2_sub.empty else None

        buy_px_adj = float(t1["buy_px_adj"])
        # T+1 15:00 exit (with DtDefer if locked limit-down at close)
        dt_defer_t1 = False
        if not bool(t1["my_is_dt_cls"]):
            r_t1_1500 = float(t1["my_ret_cls_030"])
            ed_t1, eh_t1 = str(t1["hold_d"]), 1500
        elif t2 is not None and (not bool(t2["my_is_dt_yizi"])):
            r_t1_1500 = float(t2["my_ret_open_030"])
            ed_t1, eh_t1, dt_defer_t1 = str(t2["hold_d"]), 925, True
        else:
            ed_t1, eh_t1, r_t1_1500, dt_defer_t1 = _safe_defer_exit(str(t1["c6"]), str(t1["hold_d"]), buy_px_adj)

        # T+2 09:25 exit
        r_t2_0925, ed_t2o, eh_t2o, dt_defer_t2o = np.nan, "", 925, False
        r_t2_1500, ed_t2c, eh_t2c, dt_defer_t2c = np.nan, "", 1500, False
        if t2 is not None:
            if not bool(t2["my_is_dt_yizi"]):
                r_t2_0925 = float(t2["my_ret_open_030"])
                ed_t2o, eh_t2o = str(t2["hold_d"]), 925
            else:
                ed_t2o, eh_t2o, r_t2_0925, dt_defer_t2o = _safe_defer_exit(str(t1["c6"]), str(t2["hold_d"]), buy_px_adj)

            if not bool(t2["my_is_dt_cls"]):
                r_t2_1500 = float(t2["my_ret_cls_030"])
                ed_t2c, eh_t2c = str(t2["hold_d"]), 1500
            else:
                ed_t2c, eh_t2c, r_t2_1500, dt_defer_t2c = _safe_defer_exit(str(t1["c6"]), str(t2["hold_d"]), buy_px_adj)

        base_records.append({
            "trade_uid": uid,
            "strategy": str(t1["strategy"]),
            "is_pass_official": int(t1["is_pass_official"]),
            "buy_date": str(t1["buy_date"]),
            "orig_exit_hhmm": int(t1["exit_hhmm"]),
            "orig_ret": float(t1["net_ret_030"]),
            "my_open_pct_t1": float(t1["my_open_pct"]) if pd.notna(t1["my_open_pct"]) else np.nan,
            "my_ret_1d_t1": float(t1["my_ret_1d"]) if pd.notna(t1["my_ret_1d"]) else np.nan,
            "my_is_zt_t1": bool(t1["my_is_zt"]),
            "my_is_dt_opn_t1": bool(t1["my_is_dt_opn"]),
            "cyz_exists": bool(t1["cyz_exists"]),
            "cyz_streak": int(t1["cyz_streak_d1"]),
            "cyz_seal_amt": float(t1["cyz_seal_amt_d1"]),
            "cyz_state_0925": str(t1["cyz_state_0925"]),
            "cyz_state_eod": str(t1["cyz_state_eod"]),
            "myz_exists": bool(t1["myz_exists"]),
            "myz_streak": int(t1["myz_streak_d1"]),
            "myz_seal_amt": float(t1["myz_seal_amt_d1"]),
            "myz_state_0925": str(t1["myz_state_0925"]),
            "myz_state_eod": str(t1["myz_state_eod"]),
            "r_t1_1500": r_t1_1500, "dt_defer_t1": dt_defer_t1,
            "r_t2_0925": r_t2_0925, "dt_defer_t2o": dt_defer_t2o,
            "r_t2_1500": r_t2_1500, "dt_defer_t2c": dt_defer_t2c,
        })

    bdf = pd.DataFrame(base_records)
    rules = [
        # (rule_name, elig_mask_fn, trig_mask_fn, new_ret_fn, defer_col)
        ("D1_CYZ_A_Delay0925_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: d["cyz_state_0925"] == "A_YIZI_OPEN", lambda d: d["r_t1_1500"], "dt_defer_t1"),
        ("D1_CYZ_A_Delay0925_RedOpen_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: (d["cyz_state_0925"] == "A_YIZI_OPEN") & (d["my_open_pct_t1"] >= 0.0), lambda d: d["r_t1_1500"], "dt_defer_t1"),
        ("D1_CYZ_A_Delay0925_to_T1Cls_ZTRideT2", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: d["cyz_state_0925"] == "A_YIZI_OPEN", lambda d: np.where(d["my_is_zt_t1"] & np.isfinite(d["r_t2_1500"]), d["r_t2_1500"], d["r_t1_1500"]), "dt_defer_t1"),
        ("D1_CYZ_A34_Delay0925_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: (d["cyz_state_0925"] == "A_YIZI_OPEN") & (d["cyz_streak"].between(2, 4)), lambda d: d["r_t1_1500"], "dt_defer_t1"),
        ("D1_CYZ_A5p_Delay0925_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: (d["cyz_state_0925"] == "A_YIZI_OPEN") & (d["cyz_streak"] >= 5), lambda d: d["r_t1_1500"], "dt_defer_t1"),
        ("D1_MYZ_A_Delay0925_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: d["myz_state_0925"] == "A_YIZI_OPEN", lambda d: d["r_t1_1500"], "dt_defer_t1"),
        ("D1_MYZ_A34_Delay0925_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: (d["myz_state_0925"] == "A_YIZI_OPEN") & (d["myz_streak"].between(2, 4)), lambda d: d["r_t1_1500"], "dt_defer_t1"),
        ("D1_MYZ_A5p_Delay0925_to_T1Cls", lambda d: d["orig_exit_hhmm"] <= 1035, lambda d: (d["myz_state_0925"] == "A_YIZI_OPEN") & (d["myz_streak"] >= 5), lambda d: d["r_t1_1500"], "dt_defer_t1"),

        ("D1_CYZ_A_ExtT1Cls_to_T2Open", lambda d: d["orig_exit_hhmm"] >= 1345, lambda d: d["cyz_state_0925"] == "A_YIZI_OPEN", lambda d: d["r_t2_0925"], "dt_defer_t2o"),
        ("D1_CYZ_AHeld_RedT1_ExtT1Cls_to_T2Open", lambda d: d["orig_exit_hhmm"] >= 1345, lambda d: (d["cyz_state_eod"] == "A_YIZI_HELD_ALLDAY") & (d["my_ret_1d_t1"] >= 0.0), lambda d: d["r_t2_0925"], "dt_defer_t2o"),
        ("D1_CYZ_AHeld_RedT1_ExtT1Cls_to_T2Cls", lambda d: d["orig_exit_hhmm"] >= 1345, lambda d: (d["cyz_state_eod"] == "A_YIZI_HELD_ALLDAY") & (d["my_ret_1d_t1"] >= 0.0), lambda d: d["r_t2_1500"], "dt_defer_t2c"),
        ("D1_MYZ_A_ExtT1Cls_to_T2Open", lambda d: d["orig_exit_hhmm"] >= 1345, lambda d: d["myz_state_0925"] == "A_YIZI_OPEN", lambda d: d["r_t2_0925"], "dt_defer_t2o"),
        ("D1_MYZ_AHeld_RedT1_ExtT1Cls_to_T2Open", lambda d: d["orig_exit_hhmm"] >= 1345, lambda d: (d["myz_state_eod"] == "A_YIZI_HELD_ALLDAY") & (d["my_ret_1d_t1"] >= 0.0), lambda d: d["r_t2_0925"], "dt_defer_t2o"),
        ("D1_MYZ_AHeld_RedT1_ExtT1Cls_to_T2Cls", lambda d: d["orig_exit_hhmm"] >= 1345, lambda d: (d["myz_state_eod"] == "A_YIZI_HELD_ALLDAY") & (d["my_ret_1d_t1"] >= 0.0), lambda d: d["r_t2_1500"], "dt_defer_t2c"),
    ]

    rows = []
    for pool_lbl, p_mask in [("OFFICIAL_1195", bdf["is_pass_official"] == 1), ("BUYABLE_ALL", pd.Series(True, index=bdf.index))]:
        bp = bdf[p_mask].copy()
        for rname, efn, tfn, nfn, dcol in rules:
            em = efn(bp)
            tm = em & tfn(bp)
            sub_all = bp[tm].copy()
            if sub_all.empty:
                continue
            sub_all["new_ret"] = nfn(sub_all)
            sub_all = sub_all[np.isfinite(sub_all["new_ret"])].copy()
            for st_lbl, st_m in [("ALL7", pd.Series(True, index=sub_all.index)), ("EX_PRY", sub_all["strategy"] != "pry")] + [(s, sub_all["strategy"] == s) for s in sorted(sub_all["strategy"].unique())]:
                for w_lbl, w_m in [("FULL", pd.Series(True, index=sub_all.index)), ("IS_le24", sub_all["buy_date"] <= "2024-12-31"), ("OOS_2526", sub_all["buy_date"] >= "2025-01-01"), ("Y2026", sub_all["buy_date"] >= "2026-01-01")]:
                    if pool_lbl == "BUYABLE_ALL" and w_lbl == "Y2026":
                        continue
                    sw = sub_all[st_m & w_m]
                    if sw.empty:
                        continue
                    orig = sw["orig_ret"].to_numpy(float)
                    newr = sw["new_ret"].to_numpy(float)
                    diff = newr - orig
                    rows.append({
                        "pool": pool_lbl, "rule": rname, "strategy": st_lbl, "window": w_lbl,
                        "n_trig": int(len(sw)), "n_days": int(sw["buy_date"].nunique()),
                        "n_dt_deferred": int(sw[dcol].sum()),
                        "orig_mean_pct": round(float(orig.mean() * 100.0), 2),
                        "new_mean_pct": round(float(newr.mean() * 100.0), 2),
                        "delta_mean_pp": round(float(diff.mean() * 100.0), 2),
                        "day_eq_delta_pp": round(float(sw.assign(_d=diff).groupby("buy_date")["_d"].mean().mean() * 100.0), 2),
                        "orig_wr_pct": round(float((orig > 0).mean() * 100.0), 1),
                        "new_wr_pct": round(float((newr > 0).mean() * 100.0), 1),
                        "orig_min_pct": round(float(orig.min() * 100.0), 2),
                        "new_min_pct": round(float(newr.min() * 100.0), 2),
                        "better_rate_pct": round(float((diff > 1e-6).mean() * 100.0), 1),
                    })
    return pd.DataFrame(rows)


def extract_intraday_5m_crack_events(hold_df: pd.DataFrame, bars: dict) -> pd.DataFrame:
    """For every holding day (d >= T+1 in orig window) where cyz or myz cracked intraday, resolve exact 5m t_open_yizi and exit returns."""
    sub = hold_df[(hold_df["hold_offset"] >= 1) & (hold_df["in_orig_window"])].copy()
    sub = sub[~((sub["is_exit_day"]) & (sub["exit_hhmm"] == 925))]
    sub = sub[sub["cyz_cracked_yizi_intraday_d"] | sub["myz_cracked_yizi_intraday_d"]].copy()

    events = []
    for r in sub.itertuples(index=False):
        m_bars = bars.get((r.c6, r.hold_d))
        if m_bars is None or len(m_bars) < 2:
            continue
        m_hh = m_bars[:, 0].astype(int)
        my_ld = float(r.my_ld_px)
        my_zt = float(r.my_zt_px)
        my_pc = float(r.my_pc)

        for pfx in ("cyz", "myz"):
            if not getattr(r, f"{pfx}_cracked_yizi_intraday_d"):
                continue
            lc6 = getattr(r, f"{pfx}_c6")
            l_zt = float(getattr(r, f"{pfx}_zt_px_d"))
            l_pc = float(getattr(r, f"{pfx}_pc_d"))
            lb = bars.get((lc6, r.hold_d))
            if lb is None or not np.isfinite(l_zt) or not np.isfinite(l_pc):
                continue

            # Three causal 5m crack definitions on leader's 5m bars (strictly < 1500):
            #   1) first_open: close_5m < l_zt - 0.005 (bar ends open below limit-up)
            #   2) drop3: close_5m <= l_zt * 0.97
            #   3) red: close_5m < l_pc
            crack_modes = {
                "Crack_FirstOpen": lb[:, 4] < l_zt - 0.005,
                "Crack_Drop3pct": lb[:, 4] <= l_zt * 0.97,
                "Crack_Red": lb[:, 4] < l_pc,
            }
            for cmode, mask in crack_modes.items():
                idxs = np.where(mask & (lb[:, 0] < 1500))[0]
                if len(idxs) == 0:
                    continue
                t_crack = int(lb[idxs[0], 0])
                pos_at = min(int(np.searchsorted(m_hh, t_crack)), len(m_bars) - 1)
                pos_nxt = int(np.searchsorted(m_hh, t_crack + 1))
                if pos_nxt >= len(m_bars):
                    continue
                t_sell = int(m_hh[pos_nxt])
                if r.is_exit_day and int(r.exit_hhmm) <= t_sell:
                    continue

                bar_at = m_bars[pos_at]
                bar_nxt = m_bars[pos_nxt]
                sellable_5m = not (np.isfinite(my_ld) and bar_nxt[2] <= my_ld + 0.005)
                px_at = float(bar_at[4])
                ret_at_pc = (px_at / my_pc - 1.0) * 100.0 if (np.isfinite(my_pc) and my_pc > 0) else 0.0
                is_zt_at = np.isfinite(my_zt) and (px_at >= my_zt - 0.005)
                px_mid = 0.5 * (float(bar_nxt[1]) + float(bar_nxt[4]))
                ret_5m = ((px_mid * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0) if float(r.buy_px_adj) > 0 else np.nan
                if not np.isfinite(ret_5m):
                    continue

                events.append({
                    "trade_uid": r.trade_uid, "strategy": r.strategy, "is_pass_official": int(r.is_pass_official),
                    "buy_date": r.buy_date, "exit_date": r.exit_date, "c6": r.c6, "name": r.name,
                    "hold_d": r.hold_d, "hold_offset": int(r.hold_offset),
                    "leader_layer": pfx, "leader_c6": lc6, "leader_name": getattr(r, f"{pfx}_name"),
                    "leader_streak_d1": int(getattr(r, f"{pfx}_streak_d1")),
                    "crack_mode": cmode, "t_crack": t_crack, "t_sell": t_sell,
                    "sellable_5m": bool(sellable_5m),
                    "my_zt_at_crack": bool(is_zt_at), "my_ret_at_crack": round(ret_at_pc, 2),
                    "orig_net_ret_030": float(r.net_ret_030), "ret_5m_030": float(ret_5m),
                })

    ev_5m = pd.DataFrame(events)
    if not ev_5m.empty:
        ev_5m = ev_5m.sort_values(["trade_uid", "leader_layer", "crack_mode", "hold_d", "t_sell"]).reset_index(drop=True)
    return ev_5m


def evaluate_dir2_early_escapes(hold_df: pd.DataFrame, ev_5m: pd.DataFrame) -> pd.DataFrame:
    """
    Direction 2 (Negative Early Escape / 提前逃生):
      2A: T+1 (and >=T+1) 09:25 auction escape when cyz/myz ends yizi & gaps down / nukes,
          plus State E (T0 prior yizi leader dead), plus Karwei Strong-Hold Shield!
      2B: Intraday 5m State D crack escape (at next 5m bar t_sell).
      Tested across 0 / 30 / 50 / 100 bps extra slippage!
    """
    sub_orig = hold_df[(hold_df["hold_offset"] >= 1) & (hold_df["in_orig_window"])].copy()
    sub_orig = sub_orig[~((sub_orig["is_exit_day"]) & (sub_orig["exit_hhmm"] == 925))].copy()
    sub_orig["sellable_0925"] = (~sub_orig["my_is_dt_yizi"]) & sub_orig["my_ret_open_030"].notna()

    # Map T0 my_is_zt for Karwei shield
    t0_zt_map = hold_df[hold_df["hold_offset"] == 0].set_index("trade_uid")["my_is_zt"].to_dict()
    sub_orig["t0_my_zt"] = sub_orig["trade_uid"].map(t0_zt_map).fillna(False)

    # Strong Karwei vs Weak holding at 09:25
    op_arr = sub_orig["my_open_pct"].fillna(0.0)
    sub_orig["is_karwei_strong"] = (op_arr >= 3.0) | (sub_orig["t0_my_zt"] & (op_arr >= 2.0))
    sub_orig["is_weak_hold"] = op_arr < 0.0

    # Define 09:25 early-escape triggers
    auc_triggers = [
        ("2A_T1_CYZ_C_LowNuke", lambda d: (d["hold_offset"] == 1) & (d["cyz_state_0925"] == "C_LOW_NUKE_OPEN")),
        ("2A_T1_CYZ_C_Nuke5", lambda d: (d["hold_offset"] == 1) & d["cyz_exists"] & (d["cyz_opn_pct_d"] <= -5.0)),
        ("2A_T1_CYZ_EndYizi_BC", lambda d: (d["hold_offset"] == 1) & d["cyz_state_0925"].isin(["B_HIGH_OPEN", "C_LOW_NUKE_OPEN"])),
        ("2A_T1_CYZ_EndYizi_Weak3", lambda d: (d["hold_offset"] == 1) & d["cyz_exists"] & (d["cyz_opn_pct_d"] < 3.0)),
        ("2A_T1_MYZ_C_LowNuke", lambda d: (d["hold_offset"] == 1) & (d["myz_state_0925"] == "C_LOW_NUKE_OPEN")),
        ("2A_T1_MYZ_C_Nuke5", lambda d: (d["hold_offset"] == 1) & d["myz_exists"] & (d["myz_opn_pct_d"] <= -5.0)),
        ("2A_T1_MYZ_EndYizi_Weak3", lambda d: (d["hold_offset"] == 1) & d["myz_exists"] & (d["myz_opn_pct_d"] < 3.0)),
        ("2A_T1_StateE_CYZ_DeadT0", lambda d: (d["hold_offset"] == 1) & d["t0_cyz_prev_dead_t0"]),
        ("2A_T1_StateE_MYZ_DeadT0", lambda d: (d["hold_offset"] == 1) & d["t0_myz_prev_dead_t0"]),
        ("2A_AnyDay_CYZ_C_LowNuke", lambda d: d["cyz_state_0925"] == "C_LOW_NUKE_OPEN"),
        ("2A_AnyDay_MYZ_C_LowNuke", lambda d: d["myz_state_0925"] == "C_LOW_NUKE_OPEN"),
    ]

    rows = []
    for rname, mfn in auc_triggers:
        trig_df = sub_orig[mfn(sub_orig) & sub_orig["sellable_0925"]].sort_values(["trade_uid", "hold_offset"]).drop_duplicates("trade_uid", keep="first")
        if trig_df.empty:
            continue
        for shield_lbl, sh_fn in [
            ("ALL", lambda d: pd.Series(True, index=d.index)),
            ("NO_KARWEI_SHIELD", lambda d: ~d["is_karwei_strong"]),
            ("ONLY_KARWEI_STRONG", lambda d: d["is_karwei_strong"]),
            ("ONLY_WEAK_OPEN_LT0", lambda d: d["is_weak_hold"]),
        ]:
            ds_sh = trig_df[sh_fn(trig_df)]
            if ds_sh.empty:
                continue
            for bps in (0, 30, 50, 100):
                slip = bps / 10000.0
                for pool_lbl, pm in [("OFFICIAL_1195", ds_sh["is_pass_official"] == 1), ("BUYABLE_ALL", pd.Series(True, index=ds_sh.index))]:
                    dp = ds_sh[pm]
                    if dp.empty:
                        continue
                    for st_lbl, sm in [("ALL7", pd.Series(True, index=dp.index)), ("EX_PRY", dp["strategy"] != "pry")] + [(s, dp["strategy"] == s) for s in sorted(dp["strategy"].unique())]:
                        if bps in (30, 100) and (shield_lbl != "ALL" or st_lbl not in ("ALL7", "EX_PRY")):
                            continue
                        for w_lbl, wm in [("FULL", pd.Series(True, index=dp.index)), ("IS_le24", dp["buy_date"] <= "2024-12-31"), ("OOS_2526", dp["buy_date"] >= "2025-01-01"), ("Y2026", dp["buy_date"] >= "2026-01-01")]:
                            if pool_lbl == "BUYABLE_ALL" and w_lbl == "Y2026":
                                continue
                            if bps != 0 and w_lbl != "FULL":
                                continue
                            sw = dp[sm & wm]
                            if sw.empty:
                                continue
                            orig = sw["net_ret_030"].to_numpy(float)
                            newr = (1.0 + sw["my_ret_open_030"].to_numpy(float)) * (1.0 - slip) - 1.0
                            diff = newr - orig
                            rows.append({
                                "pool": pool_lbl, "rule": rname, "shield": shield_lbl, "slip_bps": bps,
                                "strategy": st_lbl, "window": w_lbl,
                                "n_trig": int(len(sw)), "n_days": int(sw["buy_date"].nunique()),
                                "orig_mean_pct": round(float(orig.mean() * 100.0), 2),
                                "new_mean_pct": round(float(newr.mean() * 100.0), 2),
                                "delta_mean_pp": round(float(diff.mean() * 100.0), 2),
                                "day_eq_delta_pp": round(float(sw.assign(_d=diff).groupby("buy_date")["_d"].mean().mean() * 100.0), 2),
                                "orig_wr_pct": round(float((orig > 0).mean() * 100.0), 1),
                                "new_wr_pct": round(float((newr > 0).mean() * 100.0), 1),
                                "orig_big_loss_le7_pct": round(float((orig <= -0.07).mean() * 100.0), 1),
                                "new_big_loss_le7_pct": round(float((newr <= -0.07).mean() * 100.0), 1),
                                "better_rate_pct": round(float((diff > 1e-6).mean() * 100.0), 1),
                            })

    # 2B: Intraday 5m State D crack escapes
    if not ev_5m.empty:
        for pfx in ("cyz", "myz"):
            for cmode in ("Crack_FirstOpen", "Crack_Drop3pct", "Crack_Red"):
                sub_e = ev_5m[(ev_5m["leader_layer"] == pfx) & (ev_5m["crack_mode"] == cmode) & ev_5m["sellable_5m"]].drop_duplicates("trade_uid", keep="first")
                if sub_e.empty:
                    continue
                for shield_lbl, sh_fn in [
                    ("ALL", lambda d: pd.Series(True, index=d.index)),
                    ("NOT_ZT_AT_CRACK", lambda d: ~d["my_zt_at_crack"]),
                    ("WEAK_RED_AT_CRACK", lambda d: (~d["my_zt_at_crack"]) & (d["my_ret_at_crack"] < 0.0)),
                    ("ONLY_ZT_AT_CRACK", lambda d: d["my_zt_at_crack"]),
                ]:
                    ds_sh = sub_e[sh_fn(sub_e)]
                    if ds_sh.empty:
                        continue
                    for bps in (0, 50, 100):
                        slip = bps / 10000.0
                        for pool_lbl, pm in [("OFFICIAL_1195", ds_sh["is_pass_official"] == 1), ("BUYABLE_ALL", pd.Series(True, index=ds_sh.index))]:
                            dp = ds_sh[pm]
                            if dp.empty:
                                continue
                            for st_lbl, sm in [("ALL7", pd.Series(True, index=dp.index)), ("EX_PRY", dp["strategy"] != "pry")] + [(s, dp["strategy"] == s) for s in sorted(dp["strategy"].unique())]:
                                if bps != 0 and (shield_lbl != "ALL" or st_lbl not in ("ALL7", "EX_PRY")):
                                    continue
                                for w_lbl, wm in [("FULL", pd.Series(True, index=dp.index)), ("IS_le24", dp["buy_date"] <= "2024-12-31"), ("OOS_2526", dp["buy_date"] >= "2025-01-01")]:
                                    if bps != 0 and w_lbl != "FULL":
                                        continue
                                    sw = dp[sm & wm]
                                    if sw.empty:
                                        continue
                                    orig = sw["orig_net_ret_030"].to_numpy(float)
                                    newr = (1.0 + sw["ret_5m_030"].to_numpy(float)) * (1.0 - slip) - 1.0
                                    diff = newr - orig
                                    rows.append({
                                        "pool": pool_lbl, "rule": f"2B_5m_{pfx.upper()}_{cmode}", "shield": shield_lbl, "slip_bps": bps,
                                        "strategy": st_lbl, "window": w_lbl,
                                        "n_trig": int(len(sw)), "n_days": int(sw["buy_date"].nunique()),
                                        "orig_mean_pct": round(float(orig.mean() * 100.0), 2),
                                        "new_mean_pct": round(float(newr.mean() * 100.0), 2),
                                        "delta_mean_pp": round(float(diff.mean() * 100.0), 2),
                                        "day_eq_delta_pp": round(float(sw.assign(_d=diff).groupby("buy_date")["_d"].mean().mean() * 100.0), 2),
                                        "orig_wr_pct": round(float((orig > 0).mean() * 100.0), 1),
                                        "new_wr_pct": round(float((newr > 0).mean() * 100.0), 1),
                                        "orig_big_loss_le7_pct": round(float((orig <= -0.07).mean() * 100.0), 1),
                                        "new_big_loss_le7_pct": round(float((newr <= -0.07).mean() * 100.0), 1),
                                        "better_rate_pct": round(float((diff > 1e-6).mean() * 100.0), 1),
                                    })
    return pd.DataFrame(rows)


def extract_micro_cases(hold_df: pd.DataFrame, ev_5m: pd.DataFrame) -> dict:
    """Extract classic positive and negative concrete trade-level micro cases (8+ cases)."""
    off = hold_df[(hold_df["is_pass_official"] == 1) & (hold_df["hold_offset"] == 1)].copy()
    cases = {}

    # 1. CYZ A_YIZI_OPEN lifted our holding stock (delayed T+1 09:25 -> T+1 15:00 big gain)
    c1 = off[(off["exit_date"] == off["hold_d"]) & (off["exit_hhmm"] <= 1035) & (off["cyz_state_0925"] == "A_YIZI_OPEN") & (~off["my_is_dt_cls"])].copy()
    c1["delta"] = c1["my_ret_cls_030"] - c1["net_ret_030"]
    cases["cyz_yizi_lifts_hold_top"] = c1.sort_values("delta", ascending=False).head(3)[["trade_uid", "strategy", "buy_date", "c6", "name", "cyz_c6", "cyz_name", "cyz_streak_d1", "cyz_plate", "net_ret_030", "my_ret_cls_030", "delta"]].to_dict("records")

    # 2. CYZ A_YIZI_OPEN stayed top-sealed, YET our rear-row holding faded / lost money
    cases["cyz_yizi_fades_rear_hold_worst"] = c1.sort_values("delta", ascending=True).head(3)[["trade_uid", "strategy", "buy_date", "c6", "name", "cyz_c6", "cyz_name", "cyz_streak_d1", "cyz_plate", "net_ret_030", "my_ret_cls_030", "delta"]].to_dict("records")

    # 3. CYZ/MYZ C_LOW_NUKE_OPEN dragged our holding down -> 09:25 auction escape saved big loss
    c3 = off[(~((off["is_exit_day"]) & (off["exit_hhmm"] == 925))) & (off["cyz_state_0925"] == "C_LOW_NUKE_OPEN") & (~off["my_is_dt_yizi"])].copy()
    c3["save"] = c3["my_ret_open_030"] - c3["net_ret_030"]
    cases["cyz_nuke_drags_hold_saved"] = c3.sort_values("save", ascending=False).head(3)[["trade_uid", "strategy", "buy_date", "exit_date", "c6", "name", "cyz_c6", "cyz_name", "cyz_streak_d1", "cyz_opn_pct_d", "my_open_pct", "net_ret_030", "my_ret_open_030", "save"]].to_dict("records")

    # 4. CYZ/MYZ C_LOW_NUKE_OPEN, YET our holding switched to new Karwei dragon (big win!)
    cases["cyz_nuke_karwei_switch_dragon"] = c3.sort_values("save", ascending=True).head(3)[["trade_uid", "strategy", "buy_date", "exit_date", "c6", "name", "cyz_c6", "cyz_name", "cyz_streak_d1", "cyz_opn_pct_d", "my_open_pct", "net_ret_030", "my_ret_open_030", "save"]].to_dict("records")

    # 5. State D Intraday 5m crack saved vs false-sell
    if not ev_5m.empty:
        e_sub = ev_5m[(ev_5m["is_pass_official"] == 1) & (ev_5m["crack_mode"] == "Crack_FirstOpen") & ev_5m["sellable_5m"]].copy()
        e_sub["save"] = e_sub["ret_5m_030"] - e_sub["orig_net_ret_030"]
        cases["stateD_5m_crack_saved"] = e_sub.sort_values("save", ascending=False).head(3).to_dict("records")
        cases["stateD_5m_crack_karwei"] = e_sub.sort_values("save", ascending=True).head(3).to_dict("records")

    return cases


def main():
    t0 = time.time()
    print("[Step2] Loading Step 1 holding days ...", flush=True)
    hold_df = pd.read_parquet(HOLD_PQ)

    pairs, raw_close_map = collect_needed_5m_pairs(hold_df)
    bars, audit_5m = load_and_fetch_5m_bars(pairs, raw_close_map)
    with open(f"{OUT_DIR}/rd053_q8_5m_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_5m, f, ensure_ascii=False, indent=2)
    print("5m Audit:", json.dumps(audit_5m, ensure_ascii=False))

    print("[Step2] Building baseline association & board-height stage tables ...", flush=True)
    assoc_df, stage_df = build_baseline_and_stage_tables(hold_df)
    assoc_df.to_csv(f"{OUT_DIR}/rd053_baseline_assoc_summary.csv", index=False, encoding="utf-8-sig")
    stage_df.to_csv(f"{OUT_DIR}/rd053_stage_effects.csv", index=False, encoding="utf-8-sig")

    print("[Step2] Evaluating Direction 1 (Positive Hold Extensions) ...", flush=True)
    defer_bars = load_fallback_defer_bars(hold_df)
    dir1_df = evaluate_dir1_hold_extensions(hold_df, defer_bars)
    dir1_df.to_csv(f"{OUT_DIR}/rd053_dir1_hold_extend.csv", index=False, encoding="utf-8-sig")

    print("[Step2] Extracting Intraday 5m State D crack events & evaluating Direction 2 ...", flush=True)
    ev_5m = extract_intraday_5m_crack_events(hold_df, bars)
    ev_5m.to_parquet(f"{OUT_DIR}/rd053_intraday_5m_crack_events.parquet", index=False)
    dir2_df = evaluate_dir2_early_escapes(hold_df, ev_5m)
    dir2_df.to_csv(f"{OUT_DIR}/rd053_dir2_early_escape.csv", index=False, encoding="utf-8-sig")

    cases = extract_micro_cases(hold_df, ev_5m)
    with open(f"{OUT_DIR}/rd053_micro_cases.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)

    print(f"[DONE Step2 in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)

    # Print quick executive diagnostics
    print("\n--- Baseline Assoc (OFFICIAL_1195, ALL7 & EX_PRY, FULL) ---")
    b_sub = assoc_df[(assoc_df["pool"] == "OFFICIAL_1195") & (assoc_df["window"] == "FULL") & (assoc_df["strategy"].isin(["ALL7", "EX_PRY"])) & (assoc_df["dimension"].isin(["cyz_0925", "myz_0925", "stateE_cyz", "stateE_myz"]))]
    print(b_sub[["strategy", "dimension", "state", "n", "n_days", "my_open_pct", "post_open_to_orig_pct", "post_open_to_t1_cls_pct", "my_zt_t1_pct", "my_damian_t1_pct", "orig_net_ret_pct", "day_eq_net_ret_pct"]].to_string(index=False))

    print("\n--- Dir 1 Hold Extension Summary (OFFICIAL_1195, FULL) ---")
    d1_sub = dir1_df[(dir1_df["pool"] == "OFFICIAL_1195") & (dir1_df["window"] == "FULL") & (dir1_df["strategy"].isin(["ALL7", "EX_PRY"]))]
    print(d1_sub[["rule", "strategy", "n_trig", "n_dt_deferred", "orig_mean_pct", "new_mean_pct", "delta_mean_pp", "day_eq_delta_pp", "orig_wr_pct", "new_wr_pct", "new_min_pct"]].to_string(index=False))

    print("\n--- Dir 2 Early Escape Summary (OFFICIAL_1195, FULL, 0bps) ---")
    d2_sub = dir2_df[(dir2_df["pool"] == "OFFICIAL_1195") & (dir2_df["window"] == "FULL") & (dir2_df["slip_bps"] == 0) & (dir2_df["strategy"].isin(["ALL7", "EX_PRY"])) & (dir2_df["shield"].isin(["ALL", "NO_KARWEI_SHIELD", "ONLY_KARWEI_STRONG", "NOT_ZT_AT_CRACK", "WEAK_RED_AT_CRACK", "ONLY_ZT_AT_CRACK"]))]
    print(d2_sub[["rule", "shield", "strategy", "n_trig", "orig_mean_pct", "new_mean_pct", "delta_mean_pp", "day_eq_delta_pp", "orig_wr_pct", "new_wr_pct", "better_rate_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
