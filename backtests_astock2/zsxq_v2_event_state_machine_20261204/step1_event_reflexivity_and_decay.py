#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1: Event-level hard-number validation, reflexivity, fatigue decay curve, session & tier analysis."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent
V1_DIR = V2_DIR.parent / "zsxq_pit_upgrade_20261204"
for _p in (str(V2_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import zsxq_common as zc  # noqa: E402
import step3_eval_5_hypotheses as s3  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402
import zsxq_v2_common as zv2  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

IS_END = "2026-02-28"
OOS_START = "2026-03-01"


def _load_t2_daily_mats(cal_hub: list[str], sw2_list: list[str], sub_ids: list[str]) -> dict[str, np.ndarray]:
    """Load strictly causal daily Table 2 arrays aligned to (T_hub, K_all)."""
    T = len(cal_hub)
    d2i = {d: i for i, d in enumerate(cal_hub)}
    keys = [("SW2", s) for s in sw2_list] + [("SUB_THEME", s) for s in sub_ids]
    k2idx = {k: i for i, k in enumerate(keys)}
    K = len(keys)
    cols = [
        "trade_date", "theme_layer", "theme_id", "amt_surge_20d", "F_rel_strength_1d",
        "F_up_dn_spread_ratio", "F_amt_share_2d_chg", "us_ret_1d", "F_spiral_break_alert", "score_track2_money",
    ]
    t2 = pd.read_parquet(zc.TABLE2_PQ, columns=cols, filters=[("trade_date", ">=", cal_hub[0]), ("trade_date", "<=", cal_hub[-1])])
    out = {c: np.full((T, K), np.nan, dtype=np.float32) for c in cols[3:]}
    ti = t2["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki = np.array([k2idx.get((l, t), -1) for l, t in zip(t2["theme_layer"], t2["theme_id"])], dtype=np.int32)
    ok = (ti >= 0) & (ki >= 0)
    ti_o, ki_o = ti[ok], ki[ok]
    for c in cols[3:]:
        out[c][ti_o, ki_o] = t2[c].to_numpy(np.float32)[ok]
    return out


def _compute_causal_fatigue(
    ti_eod: np.ndarray,
    sw2_out: list[tuple[int, ...]],
    sub_out: list[tuple[int, ...]],
    is_head: np.ndarray,
    T: int,
    K_sw2: int,
    K_all: int,
    zsxq_start_ti: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal days_since_burst (T, K_all) and active_streak (T, K_all)."""
    cnt = np.zeros((T, K_all), dtype=np.float32)
    for i in range(len(ti_eod)):
        t = int(ti_eod[i])
        if t < zsxq_start_ti or not is_head[i]:
            continue
        for k in sw2_out[i]:
            cnt[t, k] += 1.0
        for k in sub_out[i]:
            cnt[t, K_sw2 + k] += 1.0

    # Strictly causal 60d prior mean & std starting from zsxq_start_ti
    cs1 = np.cumsum(cnt, axis=0)
    cs2 = np.cumsum(cnt * cnt, axis=0)
    mu = np.zeros((T, K_all), dtype=np.float32)
    z60 = np.zeros((T, K_all), dtype=np.float32)
    for t in range(zsxq_start_ti + 1, T):
        hi = t - 1
        lo = max(zsxq_start_ti - 1, t - 61)
        n_w = hi - lo
        if n_w >= 10:
            s1 = cs1[hi] - (cs1[lo] if lo >= 0 else 0.0)
            s2 = cs2[hi] - (cs2[lo] if lo >= 0 else 0.0)
            m_v = s1 / n_w
            sd = np.sqrt(np.maximum(s2 / n_w - m_v * m_v, 0.09))
            mu[t] = m_v
            z60[t] = (cnt[t] - m_v) / sd

    active = (cnt >= 2.0) & ((z60 >= 0.8) | (cnt >= 1.5 * np.maximum(mu, 0.5)))
    days_since_burst = np.zeros((T, K_all), dtype=np.int16)
    active_streak = np.zeros((T, K_all), dtype=np.int16)
    for k in range(K_all):
        in_burst = False
        b_day = 0
        q_gap = 99
        stk = 0
        for t in range(T):
            if active[t, k]:
                stk += 1
                if not in_burst:
                    in_burst = True
                    b_day = 1
                else:
                    b_day += 1
                q_gap = 0
            else:
                stk = 0
                if in_burst:
                    q_gap += 1
                    b_day += 1
                    if q_gap >= 5 or b_day > 35:
                        in_burst = False
                        b_day = 0
            days_since_burst[t, k] = b_day if in_burst else 0
            active_streak[t, k] = stk
    return days_since_burst, active_streak
def _summarize_group(
    dates: np.ndarray,
    ret_map: dict[str, np.ndarray],
    vol_accept: np.ndarray,
    mask: np.ndarray,
    section: str,
    group: str,
    level: str,
) -> list[dict]:
    """Summarize IS / OOS / ALL metrics across T0..T+20 and volume acceptance rate."""
    out: list[dict] = []
    horizons = ("T0", "T+1", "T+2", "T+5", "T+10", "T+20")
    for sp in ("IS", "OOS", "ALL"):
        if sp == "IS":
            sm = mask & (dates <= IS_END)
        elif sp == "OOS":
            sm = mask & (dates >= OOS_START)
        else:
            sm = mask
        row = {"section": section, "level": level, "group": group, "split": sp, "n_events": int(sm.sum())}
        va = vol_accept[sm]
        va_ok = va[np.isfinite(va)]
        row["vol_accept_pct"] = round(float(va_ok.mean() * 100.0), 2) if len(va_ok) > 0 else np.nan
        for h in horizons:
            arr = ret_map[h][sm]
            ok = arr[np.isfinite(arr)]
            if len(ok) > 0:
                dts_ok = dates[sm][np.isfinite(arr)]
                dew = pd.DataFrame({"d": dts_ok, "r": ok}).groupby("d", sort=False)["r"].mean()
                row[f"{h}_n"] = int(len(ok))
                row[f"{h}_ex_pct"] = round(float(ok.mean() * 100.0), 3)
                row[f"{h}_dew_pct"] = round(float(dew.mean() * 100.0), 3)
                row[f"{h}_wr_pct"] = round(float((ok > 0).mean() * 100.0), 2)
            else:
                row[f"{h}_n"] = 0
                row[f"{h}_ex_pct"] = np.nan
                row[f"{h}_dew_pct"] = np.nan
                row[f"{h}_wr_pct"] = np.nan
        out.append(row)
    return out
def _run_event_alignment(
    df_v: pd.DataFrame,
    feats: pd.DataFrame,
    ti_eod: np.ndarray,
    sw2_out: list[tuple[int, ...]],
    sub_out: list[tuple[int, ...]],
    st_out: list[tuple[int, ...]],
    hub: dict,
    panels: dict,
    t2_mats: dict[str, np.ndarray],
    days_burst: np.ndarray,
    streak_mat: np.ndarray,
) -> tuple[dict, dict, dict, dict]:
    """Align 181k events to theme and focused-stock T0..T+20 excess returns and market reaction."""
    d2i, T_hub = hub["d2i"], hub["T"]
    K_sw2 = panels["K_sw2"]
    n = len(df_v)
    sb_arr = df_v["clean_session_bucket"].astype(str).tolist()
    next_arr = df_v["clean_next_open_trade_date"].astype(str).tolist()
    eod_arr = df_v["eod_trade_date"].astype(str).tolist()

    horizons = ("T0", "T+1", "T+2", "T+5", "T+10", "T+20")
    th_ret = {h: np.full(n, np.nan, dtype=np.float32) for h in horizons}
    st_ret = {h: np.full(n, np.nan, dtype=np.float32) for h in horizons}
    th_meta = {k: np.full(n, np.nan, dtype=np.float32) for k in (
        "vol_accept", "gap_ex", "o2c_ex", "rel1d", "amt_sg", "spread", "us_ret", "burst_d", "streak_d"
    )}
    st_meta = {k: np.full(n, np.nan, dtype=np.float32) for k in ("vol_accept", "gap_ex", "o2c_ex", "rel1d", "amt_sg")}
    ev_dates = np.array([""] * n, dtype=object)

    th_open_h = panels["th_open_h"]
    th_c2c, th_gap, th_o2c = panels["th_c2c"], panels["th_gap"], panels["th_o2c_raw"]
    stk_open_h = panels["stk_open_h"]
    stk_c2c, stk_gap, stk_o2c = panels["stk_c2c_ex"], panels["stk_gap_ex"], panels["stk_o2c_ex"]
    amt_sg_m = t2_mats["amt_surge_20d"]
    rel1d_m = t2_mats["F_rel_strength_1d"]
    spread_m = t2_mats["F_up_dn_spread_ratio"]
    us_m = t2_mats["us_ret_1d"]

    def _mmean(mat: np.ndarray, ti: int, ks: tuple[int, ...]) -> float:
        vals = [float(mat[ti, k]) for k in ks if np.isfinite(mat[ti, k])]
        return float(np.mean(vals)) if vals else np.nan

    for i in range(n):
        sb = sb_arr[i]
        ti_e = int(ti_eod[i])
        ti_ent = d2i.get(next_arr[i], -1)
        if ti_e < 0 or ti_ent < 0 or ti_ent >= T_hub:
            continue
        is_pre = sb in ("PRE_OPEN", "NON_TRADE_DAY")
        ti_react = ti_ent if is_pre else (ti_e if sb == "INTRADAY" else ti_ent)
        ev_dates[i] = next_arr[i] if is_pre else eod_arr[i]
        if ti_react >= T_hub:
            continue

        ks = sw2_out[i] + tuple(K_sw2 + k for k in sub_out[i])
        if 1 <= len(ks) <= 12:
            if is_pre:
                th_ret["T0"][i] = _mmean(th_open_h[0], ti_ent, ks)
                for h_nm, h_d in (("T+1", 1), ("T+2", 2), ("T+5", 5), ("T+10", 10), ("T+20", 20)):
                    th_ret[h_nm][i] = _mmean(th_open_h[h_d], ti_ent, ks)
            else:
                th_ret["T0"][i] = _mmean(th_c2c, ti_e, ks)
                for h_nm, h_d in (("T+1", 0), ("T+2", 1), ("T+5", 4), ("T+10", 9), ("T+20", 19)):
                    th_ret[h_nm][i] = _mmean(th_open_h[h_d], ti_ent, ks)

            va_l = [
                1.0 if (amt_sg_m[ti_react, k] >= 1.15 and rel1d_m[ti_react, k] > 0.0 and spread_m[ti_react, k] > 0.0) else 0.0
                for k in ks if np.isfinite(amt_sg_m[ti_react, k]) and np.isfinite(rel1d_m[ti_react, k])
            ]
            if va_l:
                th_meta["vol_accept"][i] = float(np.mean(va_l))
            th_meta["gap_ex"][i] = _mmean(th_gap, ti_react, ks)
            th_meta["o2c_ex"][i] = _mmean(th_o2c, ti_react, ks)
            th_meta["rel1d"][i] = _mmean(rel1d_m, ti_react, ks)
            th_meta["amt_sg"][i] = _mmean(amt_sg_m, ti_react, ks)
            th_meta["spread"][i] = _mmean(spread_m, ti_react, ks)
            th_meta["us_ret"][i] = _mmean(us_m, ti_react, ks)
            bd = [int(days_burst[ti_e, k]) for k in ks if days_burst[ti_e, k] > 0]
            sk = [int(streak_mat[ti_e, k]) for k in ks if streak_mat[ti_e, k] > 0]
            th_meta["burst_d"][i] = float(np.median(bd)) if bd else 0.0
            th_meta["streak_d"][i] = float(np.median(sk)) if sk else 0.0

        js = st_out[i]
        if 1 <= len(js) <= 5:
            if is_pre:
                st_ret["T0"][i] = _mmean(stk_open_h[0], ti_ent, js)
                for h_nm, h_d in (("T+1", 1), ("T+2", 2), ("T+5", 5), ("T+10", 10), ("T+20", 20)):
                    st_ret[h_nm][i] = _mmean(stk_open_h[h_d], ti_ent, js)
            else:
                st_ret["T0"][i] = _mmean(stk_c2c, ti_e, js)
                for h_nm, h_d in (("T+1", 0), ("T+2", 1), ("T+5", 4), ("T+10", 9), ("T+20", 19)):
                    st_ret[h_nm][i] = _mmean(stk_open_h[h_d], ti_ent, js)
            st_meta["gap_ex"][i] = _mmean(stk_gap, ti_react, js)
            st_meta["o2c_ex"][i] = _mmean(stk_o2c, ti_react, js)
            st_meta["rel1d"][i] = _mmean(stk_c2c, ti_react, js)
            sg_l = [
                float(hub["amt_yi"][ti_react, j] / max(float(hub["amt20"][ti_react, j]), 0.1))
                for j in js if np.isfinite(hub["amt20"][ti_react, j]) and hub["amt20"][ti_react, j] > 0
            ]
            if sg_l:
                st_meta["amt_sg"][i] = float(np.mean(sg_l))
            va_s = [
                1.0 if (hub["amt_yi"][ti_react, j] > 1.15 * max(float(hub["amt20"][ti_react, j]), 0.1)
                        and hub["ret_d"][ti_react, j] > 0 and hub["ac"][ti_react, j] >= hub["ao"][ti_react, j] * 0.995) else 0.0
                for j in js if np.isfinite(hub["amt20"][ti_react, j]) and np.isfinite(hub["ret_d"][ti_react, j])
            ]
            if va_s:
                st_meta["vol_accept"][i] = float(np.mean(va_s))

    return th_ret, st_ret, th_meta, st_meta, ev_dates
def _collect_all_tables(
    df_v: pd.DataFrame,
    feats: pd.DataFrame,
    th_ret: dict,
    st_ret: dict,
    th_meta: dict,
    st_meta: dict,
    ev_dates: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict] = []
    hd = df_v["is_cluster_head"].to_numpy(bool) & (ev_dates != "")
    has_th = np.isfinite(th_ret["T0"])
    has_st = np.isfinite(st_ret["T0"])
    sb = df_v["clean_session_bucket"].astype(str).to_numpy()
    is_pre = (sb == "PRE_OPEN") | (sb == "NON_TRADE_DAY")

    # A. Hard vs Fluff
    grp_a = [
        ("01_All_Valid_Head", np.ones(len(df_v), dtype=bool)),
        ("02_Hard_Num_ge1", feats["has_hard_num"].to_numpy(bool)),
        ("03_Hard_Fact_Core", feats["is_hard_fact"].to_numpy(bool)),
        ("04_Hard_Score_ge3", feats["hard_score"].to_numpy() >= 3.0),
        ("05_Hard_Score_ge5", feats["hard_score"].to_numpy() >= 5.0),
        ("06_Soft_NoHardFact", ~feats["is_hard_fact"].to_numpy(bool)),
        ("07_Vague_Word_NoNum", feats["has_vague_word"].to_numpy(bool) & (~feats["has_hard_num"].to_numpy(bool))),
        ("08_Strict_Vague_Only", feats["is_vague_only"].to_numpy(bool)),
    ]
    for g_nm, m_g in grp_a:
        rows.extend(_summarize_group(ev_dates, th_ret, th_meta["vol_accept"], hd & has_th & m_g, "A_HARD_VS_FLUFF", g_nm, "THEME"))
        rows.extend(_summarize_group(ev_dates, st_ret, st_meta["vol_accept"], hd & has_st & m_g, "A_HARD_VS_FLUFF", g_nm, "STOCK_FOC5"))

    # B. Fatigue Decay Curve (Days since burst & Streak, plus Hard vs Soft inside burst)
    bd = th_meta["burst_d"]
    sk = th_meta["streak_d"]
    is_hf = feats["is_hard_fact"].to_numpy(bool)
    grp_b = [
        ("B1_Quiet_Day0", bd == 0),
        ("B2_Burst_Day1", bd == 1),
        ("B3_Burst_Day2_3", (bd >= 2) & (bd <= 3)),
        ("B4_Burst_Day4_7", (bd >= 4) & (bd <= 7)),
        ("B5_Burst_Day8_15", (bd >= 8) & (bd <= 15)),
        ("B6_Burst_Day16_30", (bd >= 16) & (bd <= 30)),
        ("S1_Streak_1d", sk == 1),
        ("S2_Streak_2_3d", (sk >= 2) & (sk <= 3)),
        ("S3_Streak_4_7d", (sk >= 4) & (sk <= 7)),
        ("S4_Streak_8plus", sk >= 8),
        ("BH1_Day1_3_Hard", (bd >= 1) & (bd <= 3) & is_hf),
        ("BH2_Day1_3_Soft", (bd >= 1) & (bd <= 3) & (~is_hf)),
        ("BH3_Day8_30_Hard", (bd >= 8) & (bd <= 30) & is_hf),
        ("BH4_Day8_30_Soft", (bd >= 8) & (bd <= 30) & (~is_hf)),
    ]
    for g_nm, m_g in grp_b:
        rows.extend(_summarize_group(ev_dates, th_ret, th_meta["vol_accept"], hd & has_th & m_g, "B_FATIGUE_DECAY", g_nm, "THEME"))

    # C. Overseas & Session Buckets
    ov = feats["is_overseas_map"].to_numpy(bool)
    og = feats["has_overseas_giant"].to_numpy(bool)
    us_r = th_meta["us_ret"]
    grp_c = [
        ("C1_Overseas_PRE_OPEN", ov & (sb == "PRE_OPEN")),
        ("C2_Overseas_NON_TRADE", ov & (sb == "NON_TRADE_DAY")),
        ("C3_Overseas_INTRADAY", ov & (sb == "INTRADAY")),
        ("C4_Overseas_POST_CLOSE", ov & (sb == "POST_CLOSE")),
        ("C5_OSGiant_Hard_Overnight", og & is_hf & is_pre),
        ("C6_OSGiant_Overnight_US_Up", og & is_pre & np.isfinite(us_r) & (us_r > 0.005)),
        ("C7_OSGiant_Overnight_US_Dn", og & is_pre & np.isfinite(us_r) & (us_r < -0.005)),
        ("C8_Domestic_PRE_OPEN", (~ov) & (sb == "PRE_OPEN")),
        ("C9_Domestic_INTRADAY", (~ov) & (sb == "INTRADAY")),
        ("C10_Domestic_POST_CLOSE", (~ov) & (sb == "POST_CLOSE")),
        ("C11_Domestic_NON_TRADE", (~ov) & (sb == "NON_TRADE_DAY")),
    ]
    for g_nm, m_g in grp_c:
        rows.extend(_summarize_group(ev_dates, th_ret, th_meta["vol_accept"], hd & has_th & m_g, "C_OVERSEAS_SESSION", g_nm, "THEME"))
        rows.extend(_summarize_group(ev_dates, st_ret, st_meta["vol_accept"], hd & has_st & m_g, "C_OVERSEAS_SESSION", g_nm, "STOCK_FOC5"))
    # D. Order / Price Hike / Earnings Tiers (crossed with Session)
    ot = feats["order_tier"].to_numpy()
    ic_ord = feats["is_contract_order"].to_numpy(bool)
    ht = feats["hike_tier"].to_numpy()
    et = feats["earn_tier"].to_numpy()
    eb = feats["earn_beat_flag"].to_numpy(bool)
    em = feats["earn_miss_flag"].to_numpy(bool)
    is_oc = df_v["is_order_cat"].to_numpy(bool)

    grp_d = [
        ("D_Ord_0_NoNum", is_oc & (ot == 0)),
        ("D_Ord_1_lt1yi", ot == 1),
        ("D_Ord_2_1to5yi", ot == 2),
        ("D_Ord_3_5to20yi", ot == 3),
        ("D_Ord_4_ge20yi", ot == 4),
        ("D_Ord_Contract_ge1yi", ic_ord & (ot >= 2)),
        ("D_Ord_Contract_Overnight", ic_ord & (ot >= 2) & is_pre),
        ("D_Hike_1_SoftNoNum", ht == 1),
        ("D_Hike_2_lt10pct_or_Unit", ht == 2),
        ("D_Hike_3_10to30pct", ht == 3),
        ("D_Hike_4_ge30pct", ht == 4),
        ("D_Earn_Neg_or_Miss", et == -1),
        ("D_Earn_1_0to30pct", et == 1),
        ("D_Earn_2_30to100pct", et == 2),
        ("D_Earn_3_ge100pct", et == 3),
        ("D_Earn_BeatFlag", eb),
        ("D_Earn_Beat_Overnight", eb & is_pre),
        ("D_Earn_MissFlag", em),
    ]
    for g_nm, m_g in grp_d:
        rows.extend(_summarize_group(ev_dates, th_ret, th_meta["vol_accept"], hd & has_th & m_g, "D_CATALYST_TIERS", g_nm, "THEME"))
        rows.extend(_summarize_group(ev_dates, st_ret, st_meta["vol_accept"], hd & has_st & m_g, "D_CATALYST_TIERS", g_nm, "STOCK_FOC5"))
    return pd.DataFrame(rows)


def _eval_neg_divergence(
    df_v: pd.DataFrame,
    feats: pd.DataFrame,
    ti_eod: np.ndarray,
    sw2_out: list[tuple[int, ...]],
    sub_out: list[tuple[int, ...]],
    st_out: list[tuple[int, ...]],
    hub: dict,
    panels: dict,
    th_meta: dict,
    st_meta: dict,
) -> list[dict]:
    """Strictly causal post-reaction returns (entry at open[ti_react+1]) after observing hard news reaction."""
    d2i, T_hub = hub["d2i"], hub["T"]
    K_sw2 = panels["K_sw2"]
    n = len(df_v)
    sb_arr = df_v["clean_session_bucket"].astype(str).tolist()
    next_arr = df_v["clean_next_open_trade_date"].astype(str).tolist()
    cal = hub["cal"]

    horizons = ("T0", "T+1", "T+2", "T+5", "T+10", "T+20")
    post_th = {h: np.full(n, np.nan, dtype=np.float32) for h in horizons}
    post_st = {h: np.full(n, np.nan, dtype=np.float32) for h in horizons}
    react_dates = np.array([""] * n, dtype=object)

    th_open_h = panels["th_open_h"]
    stk_open_h = panels["stk_open_h"]

    def _mmean(mat: np.ndarray, ti: int, ks: tuple[int, ...]) -> float:
        vals = [float(mat[ti, k]) for k in ks if np.isfinite(mat[ti, k])]
        return float(np.mean(vals)) if vals else np.nan

    for i in range(n):
        sb = sb_arr[i]
        ti_e = int(ti_eod[i])
        ti_ent = d2i.get(next_arr[i], -1)
        if ti_e < 0 or ti_ent < 0:
            continue
        is_pre = sb in ("PRE_OPEN", "NON_TRADE_DAY")
        ti_react = ti_ent if is_pre else (ti_e if sb == "INTRADAY" else ti_ent)
        if ti_react + 1 >= T_hub:
            continue
        react_dates[i] = cal[ti_react]
        ti_post_ent = ti_react + 1
        ks = sw2_out[i] + tuple(K_sw2 + k for k in sub_out[i])
        if 1 <= len(ks) <= 12:
            post_th["T0"][i] = th_meta["rel1d"][i]
            for h_nm, h_d in (("T+1", 0), ("T+2", 1), ("T+5", 4), ("T+10", 9), ("T+20", 19)):
                post_th[h_nm][i] = _mmean(th_open_h[h_d], ti_post_ent, ks)
        js = st_out[i]
        if 1 <= len(js) <= 5:
            post_st["T0"][i] = st_meta["rel1d"][i]
            for h_nm, h_d in (("T+1", 0), ("T+2", 1), ("T+5", 4), ("T+10", 9), ("T+20", 19)):
                post_st[h_nm][i] = _mmean(stk_open_h[h_d], ti_post_ent, js)

    hd = df_v["is_cluster_head"].to_numpy(bool) & (react_dates != "")
    hard_pos = (
        (feats["hard_score"].to_numpy() >= 2.5)
        & (~feats["earn_miss_flag"].to_numpy(bool))
        & (feats["earn_tier"].to_numpy() >= 0)
    )
    rel, sg, sp = th_meta["rel1d"], th_meta["amt_sg"], th_meta["spread"]
    gap, o2c = th_meta["gap_ex"], th_meta["o2c_ex"]

    rows: list[dict] = []
    th_regimes = [
        ("E1_HardNews_HighVol_UpAccept", (sg >= 1.15) & (rel > 0.005) & (sp > 0.0)),
        ("E2_HardNews_HighOpen_Fade", (gap > 0.010) & (o2c < -0.012)),
        ("E3_HardNews_HighVol_DropTrap", ((sg >= 1.15) & (rel < -0.005)) | ((sg >= 1.05) & (sp <= -0.10))),
        ("E4_HardNews_LowVol_Muted", (sg < 1.0) & (np.abs(rel) <= 0.005)),
    ]
    for g_nm, mg in th_regimes:
        m_full = hd & hard_pos & np.isfinite(post_th["T+1"]) & mg
        rows.extend(_summarize_group(react_dates, post_th, th_meta["vol_accept"], m_full, "E_NEG_DIVERGENCE_POST_REACT", g_nm, "THEME"))

    s_rel, s_sg, s_gap, s_o2c = st_meta["rel1d"], st_meta["amt_sg"], st_meta["gap_ex"], st_meta["o2c_ex"]
    st_regimes = [
        ("E1_HardNews_HighVol_UpAccept", (s_sg >= 1.15) & (s_rel > 0.01)),
        ("E2_HardNews_HighOpen_Fade", (s_gap > 0.015) & (s_o2c < -0.020)),
        ("E3_HardNews_HighVol_DropTrap", (s_sg >= 1.15) & (s_rel < -0.01)),
        ("E4_HardNews_LowVol_Muted", (s_sg < 1.0) & (np.abs(s_rel) <= 0.01)),
    ]
    for g_nm, mg in st_regimes:
        m_full = hd & hard_pos & np.isfinite(post_st["T+1"]) & mg
        rows.extend(_summarize_group(react_dates, post_st, st_meta["vol_accept"], m_full, "E_NEG_DIVERGENCE_POST_REACT", g_nm, "STOCK_FOC5"))
    return rows
def _eval_theme_day_decay(
    cal: list[str],
    panels: dict,
    t2_mats: dict[str, np.ndarray],
    days_burst: np.ndarray,
    streak_mat: np.ndarray,
    zsxq_start_ti: int,
) -> list[dict]:
    """Evaluate strictly causal Theme-Day fatigue decay (entry at open[t+1] -> close[t+h])."""
    T = len(cal)
    K = panels["K_all"]
    dts = np.repeat(np.array(cal, dtype=object), K)
    bd = days_burst.ravel()
    sk = streak_mat.ravel()
    va = ((t2_mats["amt_surge_20d"] >= 1.15) & (t2_mats["F_rel_strength_1d"] > 0) & (t2_mats["F_up_dn_spread_ratio"] > 0)).astype(np.float32).ravel()
    # Entry next morning t+1 -> close t+h corresponds to th_open_h[h-1][t+1]
    th_open_h = panels["th_open_h"]
    ret_map = {}
    for nm, hd in (("T0", None), ("T+1", 0), ("T+2", 1), ("T+5", 4), ("T+10", 9), ("T+20", 19)):
        arr = np.full((T, K), np.nan, dtype=np.float32)
        if hd is None:
            arr[:] = t2_mats["F_rel_strength_1d"]
        else:
            arr[:-1] = th_open_h[hd][1:]
        ret_map[nm] = arr.ravel()

    valid_t = np.zeros((T, K), dtype=bool)
    valid_t[zsxq_start_ti:] = True
    vt = valid_t.ravel() & np.isfinite(ret_map["T+1"])
    rows: list[dict] = []
    for g_nm, mg in [
        ("TD1_Burst_Day1", bd == 1),
        ("TD2_Burst_Day2_3", (bd >= 2) & (bd <= 3)),
        ("TD3_Burst_Day4_7", (bd >= 4) & (bd <= 7)),
        ("TD4_Burst_Day8_15", (bd >= 8) & (bd <= 15)),
        ("TD5_Burst_Day16_30", (bd >= 16) & (bd <= 30)),
        ("TD6_Streak_1d", sk == 1),
        ("TD7_Streak_2_3d", (sk >= 2) & (sk <= 3)),
        ("TD8_Streak_4_7d", (sk >= 4) & (sk <= 7)),
        ("TD9_Streak_8plus", sk >= 8),
    ]:
        rows.extend(_summarize_group(dts, ret_map, va, vt & mg, "B2_THEME_DAY_DECAY", g_nm, "THEME_DAY"))
    return rows


def main() -> int:
    t0 = time.time()
    zv2.V2_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "topic_hash", "date", "parsed_time", "clean_session_bucket", "clean_next_open_trade_date",
        "eod_trade_date", "preopen_trade_date", "is_empty_or_ad", "is_recap", "is_cluster_head",
        "is_minutes", "is_broker_report", "is_flash", "is_ocr_dense", "has_file_report",
        "is_price_hike", "is_order_cat", "is_stock_risk", "pit_listed_tickers", "risk_tickers",
        "n_pit_tickers", "stripped_text", "full_clean_text",
    ]
    df_raw = pd.read_parquet(zv2.V1_DIR / "_cleaned_zsxq_pit.parquet", columns=cols)
    df_v = df_raw[(~df_raw["is_empty_or_ad"]) & (~df_raw["is_recap"])].reset_index(drop=True)
    del df_raw
    gc.collect()
    print(f"[Step1] Valid posts: {len(df_v)}", flush=True)

    feats = zv2.parse_post_hard_features(df_v)
    hub = s3.load_eval_hub()
    cal = hub["cal"]
    d2i = hub["d2i"]
    zsxq_start_ti = d2i["2025-02-13"]

    t2_meta = pd.read_parquet(zc.TABLE2_PQ, columns=["theme_layer", "theme_id"], filters=[("trade_date", "==", "2026-12-03")])
    sw2_list = sorted(t2_meta[t2_meta["theme_layer"] == "SW2"]["theme_id"].astype(str).unique().tolist())
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    K_sw2, K_sub = len(sw2_list), len(sub_ids)
    K_all = K_sw2 + K_sub

    ti_eod, ti_pre, sw2_out, sub_out, st_out = zv2.map_posts_to_themes(
        df_v, cal, hub["codes"], sw2_list, sub_ids, "2026-12-03"
    )
    # Save parsed post features cache (row-independent, pure event extractions)
    cache_df = pd.concat([
        df_v[["topic_hash", "date", "clean_session_bucket", "clean_next_open_trade_date", "eod_trade_date",
              "preopen_trade_date", "is_cluster_head", "is_minutes", "is_broker_report", "is_flash",
              "is_ocr_dense", "has_file_report", "is_price_hike", "is_order_cat", "is_stock_risk",
              "risk_tickers", "n_pit_tickers"]],
        feats,
    ], axis=1)
    cache_df["sw2_idxs"] = [",".join(map(str, x)) for x in sw2_out]
    cache_df["sub_idxs"] = [",".join(map(str, x)) for x in sub_out]
    cache_df["st_js"] = [",".join(map(str, x)) for x in st_out]
    cache_df.to_parquet(zv2.V2_DIR / "_parsed_events_v2.parquet", index=False, compression="zstd")
    del cache_df
    gc.collect()

    panels = zv2.build_theme_return_panels(hub, sw2_list, sub_ids, "2026-12-03")
    t2_mats = _load_t2_daily_mats(cal, sw2_list, sub_ids)
    days_burst, streak_mat = _compute_causal_fatigue(
        ti_eod, sw2_out, sub_out, df_v["is_cluster_head"].to_numpy(bool), hub["T"], K_sw2, K_all, zsxq_start_ti
    )
    th_ret, st_ret, th_meta, st_meta, ev_dates = _run_event_alignment(
        df_v, feats, ti_eod, sw2_out, sub_out, st_out, hub, panels, t2_mats, days_burst, streak_mat
    )
    df_abc = _collect_all_tables(df_v, feats, th_ret, st_ret, th_meta, st_meta, ev_dates)
    rows_e = _eval_neg_divergence(df_v, feats, ti_eod, sw2_out, sub_out, st_out, hub, panels, th_meta, st_meta)
    rows_td = _eval_theme_day_decay(cal, panels, t2_mats, days_burst, streak_mat, zsxq_start_ti)

    df_out = pd.concat([df_abc, pd.DataFrame(rows_e), pd.DataFrame(rows_td)], ignore_index=True)
    df_out.to_csv(zv2.V2_DIR / "event_response_decay.csv", index=False)

    meta_out = {
        "n_valid_posts": int(len(df_v)),
        "n_cluster_heads": int(df_v["is_cluster_head"].sum()),
        "n_hard_num_posts": int(feats["has_hard_num"].sum()),
        "n_hard_fact_posts": int(feats["is_hard_fact"].sum()),
        "n_vague_only_posts": int(feats["is_vague_only"].sum()),
        "n_overseas_giant_posts": int(feats["has_overseas_giant"].sum()),
        "n_order_amt_posts": int((feats["order_tier"] >= 1).sum()),
        "n_hike_num_posts": int((feats["hike_tier"] >= 2).sum()),
        "n_earn_beat_posts": int(feats["earn_beat_flag"].sum()),
        "n_earn_miss_posts": int(feats["earn_miss_flag"].sum()),
        "rows_in_decay_csv": int(len(df_out)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (zv2.V2_DIR / "step1_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Step1 DONE]", json.dumps(meta_out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
