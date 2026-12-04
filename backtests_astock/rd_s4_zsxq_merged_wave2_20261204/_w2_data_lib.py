#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_data_lib.py — Wave 2 shared PIT data loader, continuous pwl() scoring, 20cm sell-tree & rolling adaptive weights."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEV_LO, DEV_HI = "2025-02-13", "2025-12-31"
OOS_LO, OOS_HI = "2026-01-01", "2026-12-03"

W1_EV_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
W1_IND_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet"
W1_MKT_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"
W1_ATLAS_PKL = SIM / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204/_cache/eval_datasets.pkl"
PWL20_PQ = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
PWL20_DIR = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204"
PB20_IDX_PKL = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl"

A2_MACRO_PQ = SIM / "backtests_astock2/zsxq_v2_strategy_fusion_20261204/_cache/macro_daily_20261203.parquet"
A2_STATE_PQ = SIM / "data/feature_store/zsxq_v2_event_state_pit.parquet"

REBUILD_FULL_PKL = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl"
TRIB_PRE_PKL = SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl"
AUDIT_TF_JSON = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203/part2_true_future_pnl.json"

for _p in (
    str(PWL20_DIR),
    str(SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"),
    str(SIM / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204"),
    str(SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"),
    str(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"),
    str(SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"),
    str(SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    """Standard piecewise-linear smooth scorer."""
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def sanitize_json(obj: Any) -> Any:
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


def build_event_matrix(max_dt: str = OOS_HI) -> pd.DataFrame:
    """Strictly PIT (< dt 09:25) per-(dt, c6) event indicators from Wave 1 zsxq_structured_events_pit.parquet."""
    cols = [
        "parsed_time", "session_bucket", "next_open_trade_date", "tickers", "n_tk",
        "hardness", "has_concrete_num", "has_price_kw", "has_price_letter", "has_shortage_kw",
        "has_halt_kw", "has_beat_kw", "has_turnaround", "earn_pct", "price_pct", "has_tier1",
        "has_official", "ov_tsmc_semi", "ov_nvda_aihw", "ov_openai_app", "th_semi", "th_ai_hw", "th_ai_app",
        "neg_debunk", "neg_cut", "neg_reg",
    ]
    ev = pd.read_parquet(W1_EV_PQ, columns=cols)
    pt = ev["parsed_time"].fillna("").astype(str)
    ntd = ev["next_open_trade_date"].fillna("").astype(str)
    sb = ev["session_bucket"].fillna("").astype(str)
    is_ov = sb.isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])
    m_pit = is_ov & (pt < (ntd + " 09:25")) & (ntd >= DEV_LO) & (ntd <= max_dt) & (ev["n_tk"] >= 1)
    ev = ev.loc[m_pit].copy()

    ev["dt"] = ntd.loc[m_pit].to_numpy()
    is_pre = (sb.loc[m_pit] == "PRE_OPEN").to_numpy(bool)
    is_solid_h = (ev["hardness"].astype(str) == "SOLID").to_numpy(bool)
    ev["ev_shortage"] = (ev["has_shortage_kw"].to_numpy(bool) | ev["has_halt_kw"].to_numpy(bool)).astype(np.float32)
    ev["ev_tier1_solid"] = (ev["has_tier1"].to_numpy(bool) & (is_solid_h | ev["has_concrete_num"].to_numpy(bool) | ev["has_official"].to_numpy(bool))).astype(np.float32)
    ev["ev_price_hike"] = (ev["has_price_kw"].to_numpy(bool) | ev["has_price_letter"].to_numpy(bool) | (ev["price_pct"].fillna(0.0).to_numpy(float) > 0)).astype(np.float32)
    ev["ev_preopen_semi"] = (is_pre & (ev["ov_tsmc_semi"].to_numpy(bool) | ev["th_semi"].to_numpy(bool))).astype(np.float32)
    ev["ev_preopen_ai"] = (is_pre & (ev["ov_nvda_aihw"].to_numpy(bool) | ev["ov_openai_app"].to_numpy(bool) | ev["th_ai_hw"].to_numpy(bool) | ev["th_ai_app"].to_numpy(bool))).astype(np.float32)
    ev["ev_earnings_beat"] = (ev["has_beat_kw"].to_numpy(bool) | ev["has_turnaround"].to_numpy(bool) | (ev["earn_pct"].fillna(0.0).to_numpy(float) >= 30.0)).astype(np.float32)
    ev["ev_hard_cnt"] = (is_solid_h | ev["has_concrete_num"].to_numpy(bool)).astype(np.float32)
    ev["ev_neg_cnt"] = (ev["neg_debunk"].to_numpy(bool) | ev["neg_cut"].to_numpy(bool) | ev["neg_reg"].to_numpy(bool)).astype(np.float32)

    ev_cols = ["ev_shortage", "ev_tier1_solid", "ev_price_hike", "ev_preopen_semi", "ev_preopen_ai", "ev_earnings_beat", "ev_hard_cnt", "ev_neg_cnt"]
    spec = 1.0 / np.sqrt(np.maximum(1.0, ev["n_tk"].to_numpy(np.float32)))
    for c in ev_cols:
        ev[c] = ev[c] * spec

    rows = []
    dt_arr = ev["dt"].tolist()
    tk_arr = ev["tickers"].astype(str).tolist()
    vals = ev[ev_cols].to_numpy(np.float32)
    for i in range(len(ev)):
        d = dt_arr[i]
        v = vals[i]
        for tk in tk_arr[i].split(","):
            c6 = tk.strip()[:6].zfill(6) if tk.strip() else ""
            if len(c6) == 6 and c6.isdigit():
                rows.append((d, c6, *v))
    df_out = pd.DataFrame(rows, columns=["dt", "c6"] + ev_cols)
    df_out = df_out.groupby(["dt", "c6"], as_index=False)[ev_cols].max()
    return df_out


def load_kpl_and_astock2_tables(cal_dates: list[str], max_dt: str = OOS_HI) -> dict[str, pd.DataFrame]:
    """Load strictly PIT KPL_THEME ts, stock kpl_plate/sw2 map, and T-1 lagged astock2 macro/state tables."""
    cal_ok = [d for d in cal_dates if d <= max_dt]
    prev_map = {cal_ok[i]: cal_ok[i - 1] for i in range(1, len(cal_ok))}

    ind = pd.read_parquet(W1_IND_PQ)
    kpl = ind[(ind["layer"] == "KPL_THEME") & (ind["dt"] >= DEV_LO) & (ind["dt"] <= max_dt)].copy()
    kpl = kpl.rename(columns={"industry": "kpl_plate"})

    mp = pd.read_parquet(W1_MKT_PQ, columns=["dt", "c6", "kpl_plate", "sw2"])
    mp = mp[(mp["dt"] >= DEV_LO) & (mp["dt"] <= max_dt)].drop_duplicates(["dt", "c6"])

    # astock2 macro_daily & event_state: trade_date is T-1 EOD -> map onto dt via prev_map!
    mac = pd.read_parquet(A2_MACRO_PQ, columns=["trade_date", "top3_sov_sw2", "top3_sov_sub", "top3_sov_sub_5d", "top3_sov_sw2_5d", "eod_neg_div_rate", "eod_neg_div_3d"])
    inv_prev = {v: k for k, v in prev_map.items()}
    mac["dt"] = mac["trade_date"].astype(str).map(inv_prev)
    mac = mac.dropna(subset=["dt"]).drop(columns=["trade_date"])
    mac = mac[mac["dt"] <= max_dt].drop_duplicates("dt")

    st_a2 = pd.read_parquet(
        A2_STATE_PQ,
        columns=[
            "trade_date", "theme_layer", "theme_name", "sm_days_since_burst", "sm_active_streak",
            "sm_S_negdiv_5d", "F2_04_resp_confirm_rate_5d", "F2_19_resp_vol_accept_ratio_5d",
            "F2_09_resp_neg_div_5d_sum", "F4_21_is_state5_break", "F3_03_quiet_days_before_burst",
        ],
    )
    st_a2 = st_a2[st_a2["theme_layer"] == "SW2"].copy()
    st_a2["dt"] = st_a2["trade_date"].astype(str).map(inv_prev)
    st_a2 = st_a2.dropna(subset=["dt"]).rename(columns={"theme_name": "sw2"}).drop(columns=["trade_date", "theme_layer"])
    st_a2 = st_a2[st_a2["dt"] <= max_dt].drop_duplicates(["dt", "sw2"])

    return {"kpl_ts": kpl, "stk_plate": mp, "a2_macro": mac, "a2_sw2_state": st_a2}


def attach_all_w2_features(
    df_in: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    ev_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach KPL_THEME TS, event features, and T-1 lagged astock2 macro/state onto any (dt, c6) dataframe."""
    df = df_in.copy()
    df["dt"] = df["dt"].astype(str).str[:10]
    df["c6"] = df["c6"].astype(str).str.zfill(6)

    mp = tables["stk_plate"]
    drop_mp = [c for c in ("kpl_plate", "sw2") if c in df.columns]
    if drop_mp and "kpl_plate" in df.columns:
        pass
    else:
        if "sw2" in df.columns:
            df = df.merge(mp[["dt", "c6", "kpl_plate"]], on=["dt", "c6"], how="left")
        else:
            df = df.merge(mp, on=["dt", "c6"], how="left")

    kpl_cols = [
        "solid_ewma_3d", "solid_ewma_7d", "solid_ewma_15d", "flaky_ratio_5d",
        "ind_money_confirm_5d", "ind_money_confirm_10d", "ind_money_t1_5d",
        "ind_waves_10d", "spiral_break_flag",
    ]
    kpl = tables["kpl_ts"][["dt", "kpl_plate"] + kpl_cols].rename(columns={c: f"kpl_{c}" for c in kpl_cols})
    kpl = kpl.drop_duplicates(["dt", "kpl_plate"])
    df = df.merge(kpl, on=["dt", "kpl_plate"], how="left")

    ev_cols = [c for c in ev_df.columns if c.startswith("ev_")]
    df = df.merge(ev_df, on=["dt", "c6"], how="left")
    for c in ev_cols:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    mac = tables["a2_macro"]
    df = df.merge(mac, on="dt", how="left")

    st_a2 = tables["a2_sw2_state"]
    df = df.merge(st_a2, on=["dt", "sw2"], how="left")
    return df


def compute_pit_rolling_adaptive_signals(
    df_obs: pd.DataFrame,
    cal_dates: list[str],
    max_dt: str = OOS_HI,
    eb_m_ev: float = 12.0,
    eb_m_kpl: float = 6.0,
) -> pd.DataFrame:
    """
    Strictly PIT rolling adaptive T+1 feedback:
    At morning T (09:25), only trades whose signal_date <= T-2 (so T+1 close return already settled!) are visible.
    Computes trailing 5d (1w), 10d (2w), 20d (4w) EB-shrunk excess returns for:
      - 6 event types: ev_shortage, ev_tier1_solid, ev_price_hike, ev_preopen_semi, ev_preopen_ai, ev_earnings_beat
      - KPL themes (kpl_plate)
    Returns a DataFrame indexed by (dt, c6) with rolling adaptive scores.
    """
    cal_ok = [d for d in cal_dates if d <= max_dt]
    d2i = {d: i for i, d in enumerate(cal_ok)}
    sub = df_obs[(df_obs["dt"] >= DEV_LO) & (df_obs["dt"] <= max_dt)].copy()
    sub = sub.dropna(subset=["ret_t1_030"]).copy()
    sub["ti"] = sub["dt"].map(d2i)
    sub = sub.dropna(subset=["ti"]).copy()
    sub["ti"] = sub["ti"].astype(int)

    # Excess over same-day cross-sectional mean of the pool
    day_mean = sub.groupby("ti")["ret_t1_030"].transform("mean")
    sub["ex_t1"] = (sub["ret_t1_030"] - day_mean).astype(np.float64)

    ev_keys = ["ev_shortage", "ev_tier1_solid", "ev_price_hike", "ev_preopen_semi", "ev_preopen_ai", "ev_earnings_beat"]
    T = len(cal_ok)

    # Accumulate daily sums/counts by ti for each event key
    ev_daily_sum = {k: np.zeros(T, dtype=np.float64) for k in ev_keys}
    ev_daily_cnt = {k: np.zeros(T, dtype=np.float64) for k in ev_keys}
    ti_arr = sub["ti"].to_numpy(int)
    ex_arr = sub["ex_t1"].to_numpy(float)
    for k in ev_keys:
        hit = sub[k].to_numpy(float) > 0.0
        if hit.any():
            np.add.at(ev_daily_sum[k], ti_arr[hit], ex_arr[hit])
            np.add.at(ev_daily_cnt[k], ti_arr[hit], 1.0)

    # KPL plate daily sums/counts
    kpl_sum: dict[tuple[int, str], float] = defaultdict(float)
    kpl_cnt: dict[tuple[int, str], int] = defaultdict(int)
    for ti_v, kp, ex_v in zip(ti_arr, sub["kpl_plate"].fillna("").astype(str), ex_arr):
        if kp:
            kpl_sum[(ti_v, kp)] += ex_v
            kpl_cnt[(ti_v, kp)] += 1

    # Compute strictly causal trailing [T-2-W+1 .. T-2] for W in (5, 10, 20)
    ev_w_scores = {W: {k: np.zeros(T, dtype=np.float64) for k in ev_keys} for W in (5, 10, 20)}
    for W in (5, 10, 20):
        for k in ev_keys:
            cs_s = np.cumsum(ev_daily_sum[k])
            cs_c = np.cumsum(ev_daily_cnt[k])
            for t in range(T):
                hi_i = t - 2
                if hi_i < 0:
                    continue
                lo_i = max(0, hi_i - W + 1)
                s_v = cs_s[hi_i] - (cs_s[lo_i - 1] if lo_i > 0 else 0.0)
                c_v = cs_c[hi_i] - (cs_c[lo_i - 1] if lo_i > 0 else 0.0)
                ev_w_scores[W][k][t] = s_v / (c_v + eb_m_ev)

    # Map back onto sub rows
    out_ev = {}
    for W in (5, 10, 20):
        sc_w = np.zeros(len(df_obs), dtype=np.float64)
        obs_ti = df_obs["dt"].map(d2i).fillna(-1).to_numpy(int)
        valid_t = obs_ti >= 0
        for k in ev_keys:
            w_arr = ev_w_scores[W][k]
            active_k = (df_obs[k].to_numpy(float) > 0.0) & valid_t
            sc_w[active_k] += w_arr[obs_ti[active_k]]
        out_ev[f"adapt_ev_{W}d"] = sc_w * 100.0  # in percentage points

    # KPL plate rolling trailing [T-2-W+1 .. T-2]
    obs_ti = df_obs["dt"].map(d2i).fillna(-1).to_numpy(int)
    obs_kp = df_obs["kpl_plate"].fillna("").astype(str).tolist()
    for W in (10, 20):
        k_arr = np.zeros(len(df_obs), dtype=np.float64)
        # Cache (t, kp)
        cache_tk: dict[tuple[int, str], float] = {}
        for idx in range(len(df_obs)):
            t = obs_ti[idx]
            kp = obs_kp[idx]
            if t < 2 or not kp:
                continue
            key = (t, kp)
            if key not in cache_tk:
                lo_i = max(0, t - 2 - W + 1)
                s_v, c_v = 0.0, 0
                for j in range(lo_i, t - 1):
                    c_j = kpl_cnt.get((j, kp), 0)
                    if c_j:
                        s_v += kpl_sum[(j, kp)]
                        c_v += c_j
                cache_tk[key] = s_v / (c_v + eb_m_kpl)
            k_arr[idx] = cache_tk[key] * 100.0
        out_ev[f"adapt_kpl_{W}d"] = k_arr

    return pd.DataFrame(out_ev, index=df_obs.index)


def build_full_20cm_sim_cache(ra_full: dict[str, Any], p20_full: pd.DataFrame) -> dict[str, Any]:
    """Build daily_by_code + b5m cache covering all 20cm stocks for S4 intraday sell-tree."""
    ca = ra_full["c_assets_aug"]
    tf = ra_full["tf_data"]
    dbc = dict(ca["daily_by_code"])
    for c6, dc in tf["daily_by_code"].items():
        if c6 not in dbc:
            dbc[c6] = dc

    # Build complete 2025-2026 daily_by_code for all 20cm stocks directly from panel20_enriched
    sub = p20_full.sort_values(["c6", "dt"], kind="mergesort")
    for c6, g in sub.groupby("c6", sort=False):
        dts = g["dt"].tolist()
        dbc[c6] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "open_raw": g["open"].to_numpy(np.float64),
            "high_raw": g["high"].to_numpy(np.float64),
            "low_raw": g["low"].to_numpy(np.float64),
            "close_raw": g["close"].to_numpy(np.float64),
            "adjf": g["adjf"].to_numpy(np.float64),
            "ao": g["adj_open"].to_numpy(np.float64),
            "ah": (g["high"].to_numpy(np.float64) * g["adjf"].to_numpy(np.float64)),
            "ac": g["adj_c"].to_numpy(np.float64),
            "pac": (g["pre_c"].to_numpy(np.float64) * g["adjf"].to_numpy(np.float64)),
            "zt_px": g["zt_px"].to_numpy(np.float64),
            "dt_px": g["dt_px"].to_numpy(np.float64),
            "is_zt": g["is_zt"].to_numpy(bool),
            "ht": np.ones(len(dts), dtype=bool),
        }

    b5m = dict(ca["b5m"])
    b5m.update(tf["b5m"])
    p5_fp = SIM / "data/all_strategies_5m_complete_pit.parquet"
    if p5_fp.exists():
        c20_set = set(sub["c6"].unique())
        df5 = pd.read_parquet(p5_fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"], filters=[("date", ">=", DEV_LO)])
        df5 = df5[df5["c6"].isin(c20_set)].sort_values(["c6", "date", "hhmm_int"])
        for (c6, dt_s), g in df5.groupby(["c6", "date"], sort=False):
            if (c6, dt_s) not in b5m:
                b5m[(c6, dt_s)] = g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)

    cal_full = sorted(set(ra_full["cal_5y"]) | set(tf["cal_w"]))
    mkt_reg = dict(ca.get("mkt_regime", {}))
    mkt_reg.update(tf.get("mkt_regime_t1", {}))
    return {
        "cal_5y": cal_full, "max_dt": cal_full[-1],
        "daily_by_code": dbc, "b5m": b5m, "b1m": dict(ca.get("b1m", {})),
        "sh_map": {}, "sz_map": {}, "mkt_regime": mkt_reg,
        "states_3to4": {}, "states_4to5": {}, "dira_tight80_keys": set(), "tape_map": {},
    }


def build_20cm_unified_pool(
    tables: dict[str, pd.DataFrame],
    ev_df: pd.DataFrame,
    ra_full: dict[str, Any],
    max_dt: str = OOS_HI,
) -> pd.DataFrame:
    """Build 20cm candidate universe (2025-02-13..max_dt) with PWL scores, KPL, Events, simple2 & S4 sell-tree exits."""
    import _sim_eval_lib as sel  # noqa: E402
    import intraday_sell_engine as ise  # noqa: E402
    from _unified_core import compute_unified_scores  # noqa: E402

    p20_all = pd.read_parquet(PWL20_PQ)
    p20_all = p20_all[p20_all["dt"] >= "2025-01-01"].sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    p20_hyg = p20_all[(p20_all["dt"] >= DEV_LO) & (p20_all["dt"] <= max_dt) & p20_all["hygiene_std"]].copy().reset_index(drop=True)

    sc = compute_unified_scores(p20_hyg)
    p20_hyg["pwl_raw_a"] = sc["raw_a"]
    p20_hyg["pwl_raw_b"] = sc["raw_b"]
    p20_hyg["pwl_hit_a"] = sc["hit_a"]
    p20_hyg["pwl_hit_b"] = sc["hit_b"]
    p20_hyg["pwl_hit_u"] = sc["hit_u"]
    p20_hyg["pwl_elig_a"] = sc["elig_a"]
    p20_hyg["pwl_elig_b"] = sc["elig_b"]
    p20_hyg["pwl_sc_rank"] = sc["sc_rank"]
    p20_hyg["pwl_cross_res"] = sc["cross_res"]

    cand = p20_hyg[sc["elig_a"] | sc["elig_b"]].copy().reset_index(drop=True)
    cand["prev_stk_amt_mkt_bps"] = cand["stk_amt_mkt_bps"].fillna(0.0).astype(float)

    with open(PB20_IDX_PKL, "rb") as f:
        daily_idx20 = pickle.load(f)
    sim_cache = build_full_20cm_sim_cache(ra_full, p20_all[p20_all["dt"] <= max_dt])
    cal_set = set(sim_cache["cal_5y"])
    cfg20 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    fee_ratio = (1.0 - 0.0080) / (1.0 - 0.0030)

    s_ed, s_eh, s_r30, s_r80, s_m30, s_m80 = [], [], [], [], [], []
    t_r30, t1_r30 = [], []
    v_ed, v_eh, v_r30, v_r80, v_m30, v_m80 = [], [], [], [], [], []

    for r in cand.to_dict("records"):
        c6, dt_s = r["c6"], r["dt"]
        dc20 = daily_idx20[c6]
        res_s = sel.sim_20cm_exit(dc20, dt_s, mode="simple2", fee=0.0030, entry_type="open")
        res_t1 = sel.sim_20cm_exit(dc20, dt_s, mode="t1_close", fee=0.0030, entry_type="open")
        r80_s = (1.0 + res_s["net_ret"]) * fee_ratio - 1.0
        m80_s = [[p[0], p[1]] for p in res_s["mtm"]]
        if m80_s:
            m80_s[-1][1] = m80_s[-1][1] * fee_ratio
        s_ed.append(res_s["exit_date"]); s_eh.append(res_s["exit_hhmm"])
        s_r30.append(res_s["net_ret"]); s_r80.append(r80_s)
        s_m30.append(res_s["mtm"]); s_m80.append(m80_s)
        t1_r30.append(res_t1["net_ret"])

        # S4 full intraday sell-tree
        row_in = {
            "buy_date": dt_s, "buy_hhmm": 925, "c6": c6, "code": c6,
            "name": str(r.get("name", c6)), "score": float(r["pwl_raw_a"]),
            "open_pct": float(r["open_ret"]),
            "exit_date": res_s["exit_date"], "exit_hhmm": res_s["exit_hhmm"],
            "net_ret": float(res_s["net_ret"]),
        }
        r_v30 = ise.sim_trade_causal(row_in, "20cm", sim_cache, cfg20, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
        r_v80 = ise.sim_trade_causal(row_in, "20cm", sim_cache, cfg20, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=True)
        v_ed.append(r_v30["exit_date"]); v_eh.append(r_v30["exit_hhmm"])
        v_r30.append(r_v30["net_ret"]); v_r80.append(r_v80["net_ret"])
        v_m30.append(json.loads(r_v30["mtm_pairs_json"])); v_m80.append(json.loads(r_v80["mtm_pairs_json"]))

    cand["simp_exit_date"] = s_ed; cand["simp_exit_hhmm"] = s_eh
    cand["simp_ret_030"] = s_r30; cand["simp_ret_080"] = s_r80
    cand["simp_mtm_030"] = s_m30; cand["simp_mtm_080"] = s_m80
    cand["ret_t1_030"] = t1_r30
    cand["s4_exit_date"] = v_ed; cand["s4_exit_hhmm"] = v_eh
    cand["s4_ret_030"] = v_r30; cand["s4_ret_080"] = v_r80
    cand["s4_mtm_030"] = v_m30; cand["s4_mtm_080"] = v_m80

    cand = attach_all_w2_features(cand, tables, ev_df)
    return cand
