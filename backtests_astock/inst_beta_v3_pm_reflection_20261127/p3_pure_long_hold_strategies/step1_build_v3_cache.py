#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_v3_cache.py
Builds strictly causal (zero lookahead) V3 caches:
1) ret_250d.npy, ret_60d.npy, ma_120.npy (2891 x 5828, float32)
2) sw2_ma60, sw2_r20, sw2_r60, sw2_ex20_300, sw2_ex20_chx, sw3_ma60, sw3_r20, sw3_ex20_300
3) sw2_class.npy (0=Excluded Fin/RE, 1=GrowthTech, 2=CycleEnergyAero, 3=QualityOther)
4) gates_v3_pit.parquet (independent opening gates & 5d slow-bear flags for S1..S5)
5) Verifies strict `2024-12-31` physical truncation parity (max_abs_diff == 0.000000).
Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common_v3 import (
    ROOT, W2B_MMAP, W3_CACHE, P1_DIR, P2_CACHE, A2_V2_DIR, V3_CACHE,
    get_grid_meta, build_sw2_class_vec, check_mem, rss_mb,
)

RD029_DIR = f"{ROOT}/sim-portfolio/backtests_astock2/china_policy_macro_rd027"
if RD029_DIR not in sys.path:
    sys.path.insert(0, RD029_DIR)
from rd029_engine import score_v3_causal, _map_event_obs_idx


def compute_pv_lookbacks(meta: dict, cutoff_t_all: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i0 = meta["i0_2b"]
    T_all = meta["T_all_2b"] if cutoff_t_all is None else cutoff_t_all
    T_e = T_all - i0
    N = meta["N"]

    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[:T_all]
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[:T_all]
    amt = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[:T_all]
    ac_ff = pd.DataFrame(np.where(ht, ac, np.nan)).ffill().to_numpy(dtype=np.float32)

    r250 = np.full((T_e, N), np.nan, dtype=np.float32)
    r60 = np.full((T_e, N), np.nan, dtype=np.float32)
    for t_e in range(T_e):
        t_a = i0 + t_e
        cur = ac_ff[t_a]
        p250 = ac_ff[t_a - 250] if t_a >= 250 else ac_ff[0]
        p60 = ac_ff[t_a - 60] if t_a >= 60 else np.full(N, np.nan, dtype=np.float32)
        ok250 = np.isfinite(cur) & (cur > 0) & np.isfinite(p250) & (p250 > 0)
        ok60 = np.isfinite(cur) & (cur > 0) & np.isfinite(p60) & (p60 > 0)
        r250[t_e, ok250] = (cur[ok250] / p250[ok250] - 1.0).astype(np.float32)
        r60[t_e, ok60] = (cur[ok60] / p60[ok60] - 1.0).astype(np.float32)

    ma120 = pd.DataFrame(ac_ff[max(0, i0 - 125):T_all]).rolling(120, min_periods=60).mean().to_numpy(dtype=np.float32)
    off = i0 - max(0, i0 - 125)
    ma120 = ma120[off:]

    amt_tr = np.where(ht[max(0, i0 - 10):T_all] & (amt[max(0, i0 - 10):T_all] > 0), amt[max(0, i0 - 10):T_all], np.nan).astype(np.float32)
    amt5 = pd.DataFrame(amt_tr).rolling(5, min_periods=3).mean().to_numpy(dtype=np.float32)
    off_a = i0 - max(0, i0 - 10)
    amt5_yi = (amt5[off_a:] / np.float32(1e8)).astype(np.float32)
    del ht, ac, amt, amt_tr, amt5, ac_ff
    gc.collect()
    return r250, r60, ma120, amt5_yi


def compute_sw_metrics(meta: dict, sw2_cls: np.ndarray, cutoff_t_e: int | None = None) -> dict:
    T_e = meta["T_e"] if cutoff_t_e is None else cutoff_t_e
    bm = np.load(f"{W3_CACHE}/benchmarks.npz")
    c300 = bm["csi300_close"][:T_e].astype(np.float64)
    chx = bm["chinext_close"][:T_e].astype(np.float64)

    r20_300 = np.zeros(T_e, dtype=np.float64)
    r60_300 = np.zeros(T_e, dtype=np.float64)
    r20_chx = np.zeros(T_e, dtype=np.float64)
    r20_300[20:] = c300[20:] / np.maximum(c300[:-20], 1e-9) - 1.0
    r60_300[60:] = c300[60:] / np.maximum(c300[:-60], 1e-9) - 1.0
    r20_chx[20:] = chx[20:] / np.maximum(chx[:-20], 1e-9) - 1.0

    def _proc(prefix: str):
        idx = np.load(f"{P2_CACHE}/{prefix}_idx.npy", mmap_mode="r")[:T_e].astype(np.float64)
        ma10 = np.load(f"{P2_CACHE}/{prefix}_ma10.npy", mmap_mode="r")[:T_e].astype(np.float32)
        ma20 = np.load(f"{P2_CACHE}/{prefix}_ma20.npy", mmap_mode="r")[:T_e].astype(np.float32)
        cnt = np.load(f"{P2_CACHE}/{prefix}_cnt.npy", mmap_mode="r")[:T_e]
        ma60 = pd.DataFrame(idx).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float32)
        r20 = np.zeros_like(idx, dtype=np.float32)
        r60 = np.zeros_like(idx, dtype=np.float32)
        r20[20:] = (idx[20:] / np.maximum(idx[:-20], 1e-9) - 1.0).astype(np.float32)
        r60[60:] = (idx[60:] / np.maximum(idx[:-60], 1e-9) - 1.0).astype(np.float32)
        ex20_300 = (r20 - r20_300[:, None].astype(np.float32)).astype(np.float32)
        ex60_300 = (r60 - r60_300[:, None].astype(np.float32)).astype(np.float32)
        ex20_chx = (r20 - r20_chx[:, None].astype(np.float32)).astype(np.float32)
        return {
            f"{prefix}_idx": idx.astype(np.float32),
            f"{prefix}_ma10": ma10,
            f"{prefix}_ma20": ma20,
            f"{prefix}_ma60": ma60,
            f"{prefix}_cnt": cnt,
            f"{prefix}_r20": r20,
            f"{prefix}_r60": r60,
            f"{prefix}_ex20_300": ex20_300,
            f"{prefix}_ex60_300": ex60_300,
            f"{prefix}_ex20_chx": ex20_chx,
        }

    out = _proc("sw2")
    out.update(_proc("sw3"))

    # Aggregate causal SW2 cluster health signals
    sw2_idx = out["sw2_idx"]
    sw2_ma20 = out["sw2_ma20"]
    sw2_ma60 = out["sw2_ma60"]
    sw2_cnt = out["sw2_cnt"]
    sw2_ex20 = out["sw2_ex20_300"]

    sw2_r20 = out["sw2_r20"]
    m_cyc = (sw2_cls[None, :] == 2) & (sw2_cnt >= 4)
    cyc_strong = m_cyc & (sw2_idx > sw2_ma20) & (sw2_idx > sw2_ma60) & (sw2_ex20 >= 0.06) & (sw2_r20 >= 0.06)
    cyc_above20 = m_cyc & (sw2_idx > sw2_ma20)

    m_gro = (sw2_cls[None, :] == 1) & (sw2_cnt >= 4)
    gro_strong = m_gro & (sw2_idx > sw2_ma20) & (sw2_ex20 >= 0.01)

    out["n_cyc_strong"] = cyc_strong.sum(axis=1).astype(np.int16)
    out["n_cyc_above20"] = cyc_above20.sum(axis=1).astype(np.int16)
    out["n_gro_strong"] = gro_strong.sum(axis=1).astype(np.int16)

    # Zero-SOE-Giant-Cap-Drag Causal SW2/SW3 Ignition Scores (V3-P2 fix for Energy/Power/Defense/PCB!)
    i0 = meta["i0_2b"]
    T_2b_end = i0 + T_e
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:T_2b_end]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:T_2b_end]
    ld = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0:T_2b_end]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:T_2b_end]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:T_2b_end]
    r20_stk = np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:T_2b_end]
    r5_stk = np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:T_2b_end]
    ac_stk = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:T_2b_end]
    ma20_stk = np.load(f"{W3_CACHE}/ma_20.npy", mmap_mode="r")[:T_e]
    amt20_60 = np.load(f"{W3_CACHE}/amt20_60_ratio.npy", mmap_mode="r")[:T_e]
    sw_l2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:T_2b_end]
    sw_l3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0:T_2b_end]
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    unk2, unk3 = int(vocab["unk2"]), int(vocab["unk3"])
    n_sw2 = out["sw2_idx"].shape[1]
    n_sw3 = out["sw3_idx"].shape[1]

    sw2_ign_v3 = np.full((T_e, n_sw2), np.float32(0.35), dtype=np.float32)
    sw3_ign_v3 = np.full((T_e, n_sw3), np.float32(0.35), dtype=np.float32)
    non_bj = (bt != 2)

    for t in range(T_e):
        pool = non_bj & trad[t] & (~is_st[t]) & (ld[t] >= 120) & (fmv[t] >= 30.0) & ((amt20[t] / 1e8) >= 1.5)
        if pool.sum() < 20:
            continue
        r20_v = np.nan_to_num(r20_stk[t, pool], nan=0.0).astype(np.float64)
        r5_v = np.nan_to_num(r5_stk[t, pool], nan=0.0).astype(np.float64)
        c_v, m_v = ac_stk[t, pool], ma20_stk[t, pool]
        ab_v = np.where((m_v > 0) & np.isfinite(c_v), (c_v > m_v).astype(np.float64), 0.0)
        ae_v = np.nan_to_num(amt20_60[t, pool], nan=1.0).astype(np.float64)

        for g_arr, unk_id, min_cnt, out_mat in [
            (sw_l2[t, pool], unk2, 4, sw2_ign_v3),
            (sw_l3[t, pool], unk3, 3, sw3_ign_v3),
        ]:
            df_t = pd.DataFrame({"g": g_arr, "r20": r20_v, "r5": r5_v, "ab": ab_v, "ae": ae_v})
            df_t = df_t[df_t["g"] != unk_id]
            if df_t.empty:
                continue
            grp = df_t.groupby("g", sort=False)
            cnt = grp["r20"].count()
            keep_g = cnt[cnt >= min_cnt].index
            if len(keep_g) < 5:
                continue
            df_k = df_t[df_t["g"].isin(keep_g)]
            g2 = df_k.groupby("g", sort=False)
            med20 = g2["r20"].median()
            med5 = g2["r5"].median()
            abm = g2["ab"].mean()
            aem = g2["ae"].median()
            top20 = g2["r20"].apply(lambda s: float(np.sort(s.to_numpy())[-max(1, (len(s) + 4) // 5):].mean()))
            sc = (
                0.30 * top20.rank(pct=True)
                + 0.25 * med20.rank(pct=True)
                + 0.20 * med5.rank(pct=True)
                + 0.15 * abm.rank(pct=True)
                + 0.10 * aem.rank(pct=True)
            )
            gids = sc.index.to_numpy(int)
            out_mat[t, gids] = sc.to_numpy(np.float32)

    out["sw2_ignit_v3"] = sw2_ign_v3
    out["sw3_ignit_v3"] = sw3_ign_v3
    return out


def build_gates_df(meta: dict, sw_out: dict, cutoff_date: str | None = None) -> pd.DataFrame:
    dates_ev = meta["dates_ev"]
    if cutoff_date is not None:
        dates_ev = dates_ev[dates_ev <= cutoff_date]
    n = len(dates_ev)

    p1 = pd.read_parquet(f"{P1_DIR}/beta_valve_v2_pit.parquet")
    a2 = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet")
    p1b = pd.read_parquet(f"{P1_DIR}/_cache_pit_market_base.parquet")
    v3_raw = pd.read_parquet(f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/v3_raw_panel_2016_20261125.parquet")
    nt_ev = pd.read_json(f"{ROOT}/output/csrc_policy_100factors_20261114/national_team/nt_official_events.json")
    ev = pd.read_parquet(f"{ROOT}/output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_20261125.parquet")
    rd_ldg = pd.read_csv(f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/rd029_trades_ledger.csv")

    if cutoff_date is not None:
        p1 = p1[p1["date"] <= cutoff_date].copy()
        a2 = a2[a2["date"] <= cutoff_date].copy()
        p1b = p1b[p1b["date"] <= cutoff_date].copy()
        ev = ev[ev["event_date"].astype(str).str[:10] <= cutoff_date].copy()
        rd_ldg = rd_ldg[rd_ldg["signal_date"].astype(str) <= cutoff_date].copy()

    # Strictly causal V3 score computed from raw inputs up to cutoff_date (fallback to p1b only for 2026-11-26)
    v3_sc = score_v3_causal(v3_raw, nt_ev, cutoff_date=cutoff_date)[["date", "v3_score_eod", "v3_score_live"]].rename(
        columns={"v3_score_eod": "rd_v3_eod", "v3_score_live": "rd_v3_live"}
    )

    df = pd.DataFrame({"date": dates_ev})
    df = df.merge(
        p1[[
            "date", "chinext_gt_ma20", "csi1000_gt_ma20", "csi300_gt_ma20",
            "star50_gt_ma20", "b20_pct_above_ma20", "b10_pct_above_ma20", "mkt_pct_above_ma20",
        ]],
        on="date", how="left",
    ).merge(
        a2[[
            "date", "all_a_above_ma20", "sw2_ab20_ratio", "n_idx_ab20",
            "waterpool_score_pit", "nt_v3_max10d_pit", "policy_rescue_20d_pit",
            "four_gate_count", "up_ratio", "mkt_amt_ratio20", "mkt_amt_ratio60",
            "csi300_close", "csi300_r1", "chinext_r1", "csi1000_r1", "csi300_dd60",
            "ch2_trigger", "ch2_fast_lane_w6", "ch3_bear_freeze", "ch3_mania_cool",
        ]],
        on="date", how="left",
    ).merge(
        p1b[["date", "rd029_rescue_trigger_pit", "v3_score_eod", "v3_score_live", "chinext_ret20d"]],
        on="date", how="left",
    ).merge(v3_sc, on="date", how="left")

    df["v3_eod_causal"] = df["rd_v3_eod"].combine_first(df["v3_score_eod"]).fillna(0.0)
    df["v3_live_causal"] = df["rd_v3_live"].combine_first(df["v3_score_live"]).fillna(0.0)

    chx20 = (df["chinext_gt_ma20"].fillna(0).to_numpy(int) == 1)
    chx_r20 = df["chinext_ret20d"].fillna(0.0).to_numpy(float)
    c1k20 = (df["csi1000_gt_ma20"].fillna(0).to_numpy(int) == 1)
    st50_20 = (df["star50_gt_ma20"].fillna(0).to_numpy(int) == 1)
    c300_20 = (df["csi300_gt_ma20"].fillna(0).to_numpy(int) == 1)
    f1_idx_real = c300_20 | (chx20 & (chx_r20 >= 0.02))
    b20_ma20 = df["b20_pct_above_ma20"].fillna(0.0).to_numpy(float)
    all_ab20 = df["all_a_above_ma20"].fillna(0.0).to_numpy(float)
    n_idx_ab20 = df["n_idx_ab20"].fillna(0).to_numpy(int)
    ar60 = df["mkt_amt_ratio60"].fillna(1.0).to_numpy(float)
    bear_frz = (df["ch3_bear_freeze"].fillna(0).to_numpy(int) == 1)
    mania_cl = (df["ch3_mania_cool"].fillna(0).to_numpy(int) == 1)
    ch2_fl = (df["ch2_fast_lane_w6"].fillna(0).to_numpy(int) == 1)

    n_cyc_str = sw_out["n_cyc_strong"][:n]
    n_cyc_ab20 = sw_out["n_cyc_above20"][:n]
    n_gro_str = sw_out["n_gro_strong"][:n]

    # =========================================================================
    # Causal RD029 S1_EOD_ge60 + V3>=60/65/70/75 + master_events_v2 Policy Radar
    # =========================================================================
    dts_list = list(dates_ev)
    d2i = {str(d): i for i, d in enumerate(dts_list)}
    cal_arr = np.array(dts_list)
    v3_eod_arr = df["v3_eod_causal"].to_numpy(float)

    pre16_set = set(
        rd_ldg.loc[
            (rd_ldg["strategy"] == "S1_EOD_ge60") & (rd_ldg["signal_date"].astype(str) < "2016-02-01"),
            "signal_date",
        ].astype(str)
    )
    pre16_mask = np.array([str(d) in pre16_set for d in dts_list], dtype=bool)

    def _run_sm_extend(raw_trig: np.ndarray, hold_len: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact RD029 S1_EOD state machine: trigger opens `hold_len`-day active window (extends on re-trigger)."""
        entry_trig = np.zeros(n, dtype=bool)
        sm_active = np.zeros(n, dtype=bool)
        in_pos = False
        hold_rem = 0
        for t in range(n):
            tr = bool(raw_trig[t])
            if not in_pos:
                if tr:
                    in_pos = True
                    hold_rem = hold_len
                    entry_trig[t] = True
            else:
                if tr:
                    hold_rem = hold_len
                else:
                    hold_rem -= 1
                if hold_rem <= 0:
                    in_pos = False
            sm_active[t] = in_pos

        def _win(tr_arr: np.ndarray, wlen: int) -> np.ndarray:
            w = np.zeros(n, dtype=bool)
            for idx_t in np.flatnonzero(tr_arr):
                w[idx_t : min(n, idx_t + wlen)] = True
            return w

        return entry_trig, _win(entry_trig, 5), sm_active, _win(entry_trig, 20)

    def _raw_win(raw_trig: np.ndarray, wlen: int) -> np.ndarray:
        w = np.zeros(n, dtype=bool)
        for idx_t in np.flatnonzero(raw_trig):
            w[idx_t : min(n, idx_t + wlen)] = True
        return w

    raw_v3_60 = pre16_mask | ((cal_arr >= "2016-02-01") & (v3_eod_arr >= 60.0))
    raw_v3_65 = pre16_mask | ((cal_arr >= "2016-02-01") & (v3_eod_arr >= 65.0))
    raw_v3_70 = pre16_mask | ((cal_arr >= "2016-02-01") & (v3_eod_arr >= 70.0))
    raw_v3_75 = pre16_mask | ((cal_arr >= "2016-02-01") & (v3_eod_arr >= 75.0))

    s1e60_trig, s1e60_win5d, s1e60_win20d, s1e60_raw_win20d = _run_sm_extend(raw_v3_60, 20)
    _, v3_ge65_5d, v3_ge65_20d, _ = _run_sm_extend(raw_v3_65, 20)
    _, v3_ge70_5d, v3_ge70_20d, _ = _run_sm_extend(raw_v3_70, 20)
    _, v3_ge75_5d, v3_ge75_20d, _ = _run_sm_extend(raw_v3_75, 20)
    v3_ge60_raw5d = _raw_win(raw_v3_60, 5)

    # master_events_v2 causal rescue events (strictly <= cutoff_date, mapped causally)
    ev_obs = _map_event_obs_idx(ev["event_date"], dts_list, cal_arr, d2i)
    ev["obs_idx"] = ev_obs
    ev_v = ev[(ev["obs_idx"] >= 0) & (ev["obs_idx"] < n)].copy()
    m_me_hard = (ev_v["action_verb_stage"] == "HARD_ACTION_NOW") & (ev_v["market_rescue_signal"] >= 1)
    m_me_top = (ev_v["action_verb_stage"] == "HARD_ACTION_NOW") & (ev_v["market_rescue_signal"] >= 2)
    me_hard_arr = np.zeros(n, dtype=bool)
    me_top_arr = np.zeros(n, dtype=bool)
    for oi in ev_v.loc[m_me_hard, "obs_idx"].to_numpy(int):
        me_hard_arr[oi] = True
    for oi in ev_v.loc[m_me_top, "obs_idx"].to_numpy(int):
        me_top_arr[oi] = True
    me_hard_5d = _raw_win(me_hard_arr, 5)
    me_top_5d = _raw_win(me_top_arr, 5)
    me_top_20d = _raw_win(me_top_arr, 20)

    # 1) S1_GrowthMainline: STRICTLY excludes SH-Comp / Insurance-Bank illusion & W4 Fake Beta (F1_IdxReal)!
    # Pure domain separation: S1 runs Growth/Tech trend, S3 runs RD029 S1_EOD_ge60 policy bottom (zero chop cross-pollution!)
    growth_idx_ok = (chx20 | c1k20 | st50_20) & f1_idx_real & ((b20_ma20 >= 0.34) | (all_ab20 >= 0.40))
    gate_s1_no_fl = growth_idx_ok & (n_gro_str >= 1) & (~bear_frz)
    gate_s1_old_pv = ((((chx20 | c1k20 | st50_20) & ((b20_ma20 >= 0.34) | (all_ab20 >= 0.40))) & (n_gro_str >= 1)) | ch2_fl) & (~bear_frz)
    gate_s1 = gate_s1_no_fl

    # Slow 5-day bear confirmation for S1 exit safety (ONLY breaks if ALL growth indices < MA20 for >=5 consecutive days)
    gro_weak_day = (~chx20) & (~c1k20) & (~st50_20)
    gro_bear_streak = np.zeros(n, dtype=np.int16)
    for t in range(n):
        gro_bear_streak[t] = (gro_bear_streak[t - 1] + 1) if (t > 0 and gro_weak_day[t]) else (1 if gro_weak_day[t] else 0)
    growth_bear_5d = (gro_bear_streak >= 5)

    # 2) S2_CycleEnergyAero: ONLY opens when >=2 of 13 hard Cycle/Energy/Aerospace SW2 sectors break MA20 & MA60 & beat CSI300 >=6%
    gate_s2 = (n_cyc_str >= 2) & (~bear_frz)
    cyc_weak_day = (n_cyc_ab20 == 0)
    cyc_bear_streak = np.zeros(n, dtype=np.int16)
    for t in range(n):
        cyc_bear_streak[t] = (cyc_bear_streak[t - 1] + 1) if (t > 0 and cyc_weak_day[t]) else (1 if cyc_weak_day[t] else 0)
    cycle_bear_5d = (cyc_bear_streak >= 5)

    # 3) S3_PolicyEvent: UPGRADED directly to RD029 `S1_EOD_ge60` (old pure PV kept ONLY as ablation baseline)
    dd60 = df["csi300_dd60"].fillna(0.0).to_numpy(float)
    rd029 = (df["rd029_rescue_trigger_pit"].fillna(0).to_numpy(int) == 1)
    v3 = df["nt_v3_max10d_pit"].fillna(0.0).to_numpy(float)
    ar20 = df["mkt_amt_ratio20"].fillna(1.0).to_numpy(float)
    up_r = df["up_ratio"].fillna(0.5).to_numpy(float)
    r1_300 = df["csi300_r1"].fillna(0.0).to_numpy(float)
    r1_chx = df["chinext_r1"].fillna(0.0).to_numpy(float)
    ch2_tr = (df["ch2_trigger"].fillna(0).to_numpy(int) == 1)
    c300_c = df["csi300_close"].to_numpy(float)

    raw_s3_old = ch2_tr | (
        (dd60 <= -0.06)
        & rd029
        & (v3 >= 72.0)
        & (ar20 >= 1.03)
        & (up_r >= 0.83)
        & (r1_300 >= 0.025)
        & (r1_chx >= 0.035)
    )
    gate_s3_old_pv = np.zeros(n, dtype=bool)
    last_tr = -999
    anc_old = np.nan
    for t in range(n):
        if raw_s3_old[t] and (t - last_tr >= 15):
            last_tr = t
            anc_old = c300_c[t]
            gate_s3_old_pv[t] = True
        elif 1 <= (t - last_tr) <= 2 and np.isfinite(anc_old) and c300_c[t] >= anc_old * 0.990:
            gate_s3_old_pv[t] = True

    s3_anchor_low_brk = np.zeros(n, dtype=bool)
    anc_c300 = np.nan
    for t in range(n):
        if s1e60_trig[t]:
            anc_c300 = c300_c[t]
        elif np.isfinite(anc_c300) and (c300_c[t] < anc_c300 * 0.985):
            s3_anchor_low_brk[t] = True

    # Primary S3 gates anchored to RD029 S1_EOD_ge60: 5d window & 20d active window
    gate_s3 = s1e60_win5d
    gate_s3_w20 = s1e60_win20d

    # 4) S4_FreshFaceRotation: Pure growth/emerging breadth + F1_IdxReal (zero fake Beta / zero bear chop!)
    gate_s4 = ((chx20 | c1k20) & f1_idx_real & (b20_ma20 >= 0.38)) & (~bear_frz)

    # 5) S5_QualityTrend (kept only as reference column, excluded per Buwen directive)
    gate_s5 = (~bear_frz) & (~mania_cl) & (n_idx_ab20 >= 2) & (all_ab20 >= 0.42) & (ar60 >= 0.82) & (ar60 <= 1.55)

    out = pd.DataFrame({
        "date": dates_ev,
        "gate_s1": gate_s1.astype(np.int8),
        "gate_s1_no_fl": gate_s1_no_fl.astype(np.int8),
        "gate_s1_old_pv": gate_s1_old_pv.astype(np.int8),
        "gate_s2": gate_s2.astype(np.int8),
        "gate_s3": gate_s3.astype(np.int8),
        "gate_s3_w20": gate_s3_w20.astype(np.int8),
        "gate_s3_old_pv": gate_s3_old_pv.astype(np.int8),
        "gate_s4": gate_s4.astype(np.int8),
        "gate_s5": gate_s5.astype(np.int8),
        "s3_epic_trig": s1e60_trig.astype(np.int8),
        "s1e60_win5d": s1e60_win5d.astype(np.int8),
        "s1e60_win20d": s1e60_win20d.astype(np.int8),
        "s1e60_raw_win20d": s1e60_raw_win20d.astype(np.int8),
        "v3_ge60_raw5d": v3_ge60_raw5d.astype(np.int8),
        "v3_ge65_5d": v3_ge65_5d.astype(np.int8),
        "v3_ge65_20d": v3_ge65_20d.astype(np.int8),
        "v3_ge70_5d": v3_ge70_5d.astype(np.int8),
        "v3_ge70_20d": v3_ge70_20d.astype(np.int8),
        "v3_ge75_5d": v3_ge75_5d.astype(np.int8),
        "v3_ge75_20d": v3_ge75_20d.astype(np.int8),
        "me_hard_5d": me_hard_5d.astype(np.int8),
        "me_top_5d": me_top_5d.astype(np.int8),
        "me_top_20d": me_top_20d.astype(np.int8),
        "v3_eod_causal": df["v3_eod_causal"].to_numpy(np.float32),
        "s3_anchor_brk": s3_anchor_low_brk.astype(np.int8),
        "growth_bear_5d": growth_bear_5d.astype(np.int8),
        "cycle_bear_5d": cycle_bear_5d.astype(np.int8),
        "n_cyc_strong": n_cyc_str,
        "n_gro_strong": n_gro_str,
        "bear_freeze": bear_frz.astype(np.int8),
        "csi300_above20": c300_20.astype(np.int8),
        "chinext_above20": chx20.astype(np.int8),
    })
    for col in ("gate_s1", "gate_s2", "gate_s3", "gate_s4", "gate_s5", "s3_epic_trig", "growth_bear_5d", "cycle_bear_5d"):
        out[f"{col}_t1"] = out[col].shift(1)
    return out


def main():
    t0 = time.time()
    meta = get_grid_meta()
    sw2_cls, sw2_names, _ = build_sw2_class_vec()
    np.save(f"{V3_CACHE}/sw2_class.npy", sw2_cls)

    dates_all = np.load(f"{W2B_MMAP}/raw/dates.npy")
    i24_all = int(np.searchsorted(dates_all, "2024-12-31", side="right"))
    assert str(dates_all[i24_all - 1]) == "2024-12-31"
    i24_e = int(np.searchsorted(meta["dates_ev"], "2024-12-31", side="right"))
    assert str(meta["dates_ev"][i24_e - 1]) == "2024-12-31"

    def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
        nm = int(np.sum(np.isnan(a) != np.isnan(b)))
        if nm > 0:
            raise AssertionError(f"NaN mismatch count={nm}")
        both = np.isfinite(a) & np.isfinite(b)
        return float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0

    print("[step1-V3] Computing causal lookbacks (ret_250d, ret_60d, ma_120, amt5_yi)...", flush=True)
    r250, r60, ma120, amt5_yi = compute_pv_lookbacks(meta)
    np.save(f"{V3_CACHE}/ret_250d.npy", r250)
    np.save(f"{V3_CACHE}/ret_60d.npy", r60)
    np.save(f"{V3_CACHE}/ma_120.npy", ma120)
    np.save(f"{V3_CACHE}/amt5_yi.npy", amt5_yi)
    del r250, r60, ma120, amt5_yi
    gc.collect()

    r250_tr, r60_tr, ma120_tr, amt5_tr = compute_pv_lookbacks(meta, cutoff_t_all=i24_all)
    diffs = {
        "ret_250d": _max_diff(np.load(f"{V3_CACHE}/ret_250d.npy", mmap_mode="r")[:i24_e], r250_tr),
        "ret_60d": _max_diff(np.load(f"{V3_CACHE}/ret_60d.npy", mmap_mode="r")[:i24_e], r60_tr),
        "ma_120": _max_diff(np.load(f"{V3_CACHE}/ma_120.npy", mmap_mode="r")[:i24_e], ma120_tr),
        "amt5_yi": _max_diff(np.load(f"{V3_CACHE}/amt5_yi.npy", mmap_mode="r")[:i24_e], amt5_tr),
    }
    del r250_tr, r60_tr, ma120_tr, amt5_tr
    gc.collect()

    print("[step1-V3] Computing causal SW2/SW3 MA60 & zero-SOE-drag ignition scores...", flush=True)
    sw_out = compute_sw_metrics(meta, sw2_cls)
    for k, arr in list(sw_out.items()):
        if arr.ndim == 2:
            np.save(f"{V3_CACHE}/{k}.npy", arr)
            del sw_out[k]
    gc.collect()

    gates_full = build_gates_df(meta, sw_out)
    gates_full.to_parquet(f"{V3_CACHE}/gates_v3_pit.parquet", index=False)
    del sw_out
    gc.collect()

    sw_tr = compute_sw_metrics(meta, sw2_cls, cutoff_t_e=i24_e)
    np.save(f"{V3_CACHE}/trunc2024_sw2_ignit_v3.npy", sw_tr["sw2_ignit_v3"])
    np.save(f"{V3_CACHE}/trunc2024_sw3_ignit_v3.npy", sw_tr["sw3_ignit_v3"])
    gates_tr = build_gates_df(meta, sw_tr, cutoff_date="2024-12-31")

    diffs.update({
        "sw2_ex20_300": _max_diff(np.load(f"{V3_CACHE}/sw2_ex20_300.npy", mmap_mode="r")[:i24_e], sw_tr["sw2_ex20_300"]),
        "sw2_ma60": _max_diff(np.load(f"{V3_CACHE}/sw2_ma60.npy", mmap_mode="r")[:i24_e], sw_tr["sw2_ma60"]),
        "sw3_ex20_300": _max_diff(np.load(f"{V3_CACHE}/sw3_ex20_300.npy", mmap_mode="r")[:i24_e], sw_tr["sw3_ex20_300"]),
        "sw2_ignit_v3": _max_diff(np.load(f"{V3_CACHE}/sw2_ignit_v3.npy", mmap_mode="r")[:i24_e], sw_tr["sw2_ignit_v3"]),
        "sw3_ignit_v3": _max_diff(np.load(f"{V3_CACHE}/sw3_ignit_v3.npy", mmap_mode="r")[:i24_e], sw_tr["sw3_ignit_v3"]),
    })
    del sw_tr
    gc.collect()
    gates_pre = gates_full[gates_full["date"] <= "2024-12-31"].reset_index(drop=True)
    for col in gates_full.columns:
        if col == "date":
            continue
        diffs[f"gate_{col}"] = _max_diff(gates_pre[col].to_numpy(float), gates_tr[col].to_numpy(float))

    max_all = max(diffs.values())
    assert max_all == 0.0, f"2024-12-31 truncation leak: {diffs}"

    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_eval": i24_e,
        "max_abs_diff_all": max_all,
        "per_item_diff": diffs,
        "gate_open_pct_12y": {
            c: round(float(gates_full[c].mean() * 100.0), 1)
            for c in ("gate_s1", "gate_s2", "gate_s3", "gate_s4", "gate_s5")
        },
        "s3_epic_trigger_dates": gates_full.loc[gates_full["s3_epic_trig"] == 1, "date"].tolist(),
        "aug_sep_2026_gate_open_days": {
            c: int(gates_full[(gates_full["date"] >= "2026-08-01") & (gates_full["date"] <= "2026-09-30")][c].sum())
            for c in ("gate_s1", "gate_s2", "gate_s3", "gate_s4", "gate_s5")
        },
        "status": "PASS",
    }
    with open(f"{V3_CACHE}/trunc_20241231_step1_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)

    check_mem("step1_build_v3_cache")
    print(f"[STEP1-V3 PASS] trunc_max_diff={max_all:.6f} | gate_open_pct={proof['gate_open_pct_12y']} | S3_trigs={len(proof['s3_epic_trigger_dates'])} | {time.time()-t0:.1f}s", flush=True)
    print("S3 epic triggers:", proof["s3_epic_trigger_dates"], flush=True)


if __name__ == "__main__":
    main()
