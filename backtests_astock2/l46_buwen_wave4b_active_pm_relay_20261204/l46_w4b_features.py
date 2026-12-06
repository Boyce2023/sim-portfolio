#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w4b_features.py — Strictly PIT (<= sig_date, <= cutoff) Active PM, Crowding & 3-Stage Relay features."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from l46_w4b_common import DATA_DIR


def _load_full_fund_crowding(
    ds_all: np.ndarray, c6_all: np.ndarray, work_idx: np.ndarray, target_c6: set[str], cutoff: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load strictly PIT (< sig_date, <= cutoff) full-holdings (H1/FY rm in {6,12}) mutual fund counts & float %."""
    n = len(ds_all)
    full_fc = np.zeros(n, dtype=np.float32)
    full_hp = np.zeros(n, dtype=np.float32)

    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float"],
    )
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh["rm"] = pd.to_datetime(fh["rdate"]).dt.month
    fh = fh[fh["rm"].isin([6, 12]) & (fh["avail"] <= cutoff) & fh["c6"].isin(target_c6)].sort_values(["c6", "avail", "rdate"])
    fh_map = {
        c: (
            g["avail"].to_numpy("<U10"),
            np.nan_to_num(g["fund_cnt"].to_numpy(np.float32), nan=0.0),
            np.nan_to_num(g["hold_pct_float"].to_numpy(np.float32), nan=0.0),
        )
        for c, g in fh.groupby("c6", sort=False)
    }

    for i in work_idx:
        rec = fh_map.get(c6_all[i])
        if rec is None:
            continue
        # Strictly pit_avail_date < sig_date
        idx = int(np.searchsorted(rec[0], ds_all[i], side="left")) - 1
        if idx >= 0:
            full_fc[i] = rec[1][idx]
            full_hp[i] = rec[2][idx]
    return full_fc, full_hp


def _load_top50_active_pm_pit(
    ds_all: np.ndarray, c6_all: np.ndarray, work_idx: np.ndarray, target_c6: set[str], cutoff: str,
) -> dict[str, np.ndarray]:
    """Load strictly zero-lookahead Top50 Active Equity PM holdings (excl ETFs) unlocked strictly after year-end."""
    n = len(ds_all)
    pm1_cnt = np.zeros(n, dtype=np.float32)
    pm1_nh = np.zeros(n, dtype=np.float32)
    pm1_new = np.zeros(n, dtype=np.float32)
    pm1_ha = np.zeros(n, dtype=np.float32)
    pm1_nw = np.zeros(n, dtype=np.float32)
    pm1_wc = np.zeros(n, dtype=np.float32)
    pm3_cnt = np.zeros(n, dtype=np.float32)
    pm3_nh = np.zeros(n, dtype=np.float32)

    ros = pd.read_parquet(DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet", columns=["year", "fund_code", "rank_end_date"])
    ros["fund_code"] = ros["fund_code"].astype(str).str.zfill(6)
    ros["red"] = ros["rank_end_date"].astype(str).str[:10]
    ros = ros[ros["red"] <= cutoff].copy()
    ros_by_yr = {int(y): set(g["fund_code"]) for y, g in ros.groupby("year")}
    # Enforce year-end unlock (YYYY+1)-01-01 so full-year ranking is never used inside same calendar year
    fund_min_unlock = {fc: f"{int(y) + 1}-01-01" for fc, y in ros.groupby("fund_code")["year"].min().items()}

    pm = pd.read_parquet(
        DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet",
        columns=[
            "fund_code", "report_date", "pit_avail_date", "stock_code", "is_ashare",
            "nav_weight_pct", "is_new_entry", "is_heavy_add", "is_new_or_heavy_add", "weight_chg_pp",
        ],
    )
    pm = pm[pm["is_ashare"].astype(bool)].copy()
    pm["fund_code"] = pm["fund_code"].astype(str).str.zfill(6)
    pm["c6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
    pm["avail"] = pm["pit_avail_date"].astype(str).str[:10]
    pm["rdate"] = pm["report_date"].astype(str).str[:10]
    pm["unlock"] = pm["fund_code"].map(fund_min_unlock).fillna("2099-12-31")
    pm = pm[(pm["avail"] <= cutoff) & (pm["unlock"] <= cutoff)].copy()
    pm_meta = pm[["fund_code", "avail", "rdate", "unlock"]].drop_duplicates().sort_values(["fund_code", "rdate"])
    pm = pm[pm["c6"].isin(target_c6)].copy()
    pm_by_c6 = {
        c: (
            g["fund_code"].to_numpy(),
            g["rdate"].to_numpy(),
            g["is_new_or_heavy_add"].fillna(False).to_numpy(bool),
            g["is_new_entry"].fillna(False).to_numpy(bool),
            g["is_heavy_add"].fillna(False).to_numpy(bool),
            np.nan_to_num(g["nav_weight_pct"].to_numpy(np.float32), nan=0.0),
            np.nan_to_num(g["weight_chg_pp"].to_numpy(np.float32), nan=0.0),
        )
        for c, g in pm.groupby("c6", sort=False)
    }

    day_cache: dict[str, tuple[set[str], set[str], dict[str, str]]] = {}
    for d in sorted(set(ds_all[work_idx])):
        yr = int(d[:4])
        p1 = ros_by_yr.get(yr - 1, set())
        p3 = ros_by_yr.get(yr - 1, set()) | ros_by_yr.get(yr - 2, set()) | ros_by_yr.get(yr - 3, set())
        sub_m = pm_meta[(pm_meta["avail"] < d) & (pm_meta["unlock"] <= d)]
        lat = sub_m.groupby("fund_code")["rdate"].max().to_dict() if not sub_m.empty else {}
        day_cache[d] = (p1, p3, lat)

    for i in work_idx:
        rec = pm_by_c6.get(c6_all[i])
        if rec is None:
            continue
        p1, p3, lat = day_cache[ds_all[i]]
        fcs, rds, nhs, nws_e, has, nws, wcs = rec
        c1 = nh1 = nw1 = ha1 = c3 = nh3 = 0
        sum_w = sum_wc = 0.0
        for k in range(len(fcs)):
            fc_k = fcs[k]
            if lat.get(fc_k) != rds[k]:
                continue
            if fc_k in p3:
                c3 += 1
                if nhs[k]:
                    nh3 += 1
            if fc_k in p1:
                c1 += 1
                sum_w += float(nws[k])
                sum_wc += float(wcs[k])
                if nhs[k]:
                    nh1 += 1
                if nws_e[k]:
                    nw1 += 1
                if has[k]:
                    ha1 += 1
        pm1_cnt[i], pm1_nh[i], pm1_new[i], pm1_ha[i] = float(c1), float(nh1), float(nw1), float(ha1)
        pm1_nw[i], pm1_wc[i] = float(sum_w), float(sum_wc)
        pm3_cnt[i], pm3_nh[i] = float(c3), float(nh3)

    return {
        "pm1_cnt": pm1_cnt, "pm1_nh": pm1_nh, "pm1_new": pm1_new, "pm1_ha": pm1_ha,
        "pm1_nw": pm1_nw, "pm1_wc": pm1_wc, "pm3_cnt": pm3_cnt, "pm3_nh": pm3_nh,
    }


def _compute_sw2_leader_state(px: dict[str, Any], ctx43: dict[str, Any], df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute strictly causal SW2 big-leader 20d/5d surge & sector overextension breadth."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac, amt_m, is_st = px["ht"], px["ac_ff"], px["amt_yi"], px["is_st"]
    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    r20_m = np.full((T, N), np.nan, dtype=np.float32)
    r20_m[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0
    r5_m = np.full((T, N), np.nan, dtype=np.float32)
    r5_m[5:] = ac_c[5:] / np.maximum(ac_c[:-5], 1e-6) - 1.0
    amt20_m = pd.DataFrame(np.where(ht, amt_m, 0.0)).rolling(20, min_periods=5).mean().to_numpy(np.float32)

    sw2_m, K2, unk_k = ctx43["stock_sw2"], ctx43["K2"], ctx43["unk_k"]
    sw2_ldr_r20 = np.zeros((T, K2), dtype=np.float32)
    sw2_ldr_r5 = np.zeros((T, K2), dtype=np.float32)
    sw2_p90_r20 = np.zeros((T, K2), dtype=np.float32)
    sw2_n_ov30 = np.zeros((T, K2), dtype=np.float32)

    for t in range(20, T):
        sk = sw2_m[t]
        ok = ht[t] & (~is_st[t]) & (sk >= 0) & (sk != unk_k) & np.isfinite(r20_m[t]) & (amt20_m[t] >= 2.0)
        if not ok.any():
            continue
        sub = pd.DataFrame({"k": sk[ok], "r20": r20_m[t, ok], "r5": np.nan_to_num(r5_m[t, ok]), "a20": amt20_m[t, ok]})
        top3 = sub.sort_values(["k", "a20"], ascending=[True, False]).groupby("k", sort=False).head(3)
        l20 = top3.groupby("k")["r20"].max()
        l5 = top3.groupby("k")["r5"].max()
        p90 = sub.groupby("k")["r20"].quantile(0.90)
        ov30 = sub.assign(ov=(sub["r20"] >= 0.30).astype(float)).groupby("k")["ov"].sum()
        sw2_ldr_r20[t, l20.index.to_numpy()] = l20.to_numpy(np.float32)
        sw2_ldr_r5[t, l5.index.to_numpy()] = l5.to_numpy(np.float32)
        sw2_p90_r20[t, p90.index.to_numpy()] = p90.to_numpy(np.float32)
        sw2_n_ov30[t, ov30.index.to_numpy()] = ov30.to_numpy(np.float32)

    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj_all = df["j"].to_numpy(np.int32)
    row_sk = sw2_m[ti_all, jj_all]
    vk = (row_sk >= 0) & (row_sk != unk_k)
    sk_c = np.maximum(row_sk, 0)
    return {
        "ldr_r20": np.where(vk, sw2_ldr_r20[ti_all, sk_c], 0.0).astype(np.float32),
        "ldr_r5": np.where(vk, sw2_ldr_r5[ti_all, sk_c], 0.0).astype(np.float32),
        "sw2_p90_r20": np.where(vk, sw2_p90_r20[ti_all, sk_c], 0.0).astype(np.float32),
        "sw2_n_ov30": np.where(vk, sw2_n_ov30[ti_all, sk_c], 0.0).astype(np.float32),
    }


def build_wave4b_features(b: dict[str, Any], w2: dict[str, Any], w3: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal <= sig_date (<= cutoff) Wave 4B Active PM, Crowding & 3-Stage Relay features."""
    t0 = time.time()
    df, px, ctx43 = b["df"], b["px"], b["ctx43"]
    n = len(df)
    m_work = b["sc0"] >= 75.0
    work_idx = np.flatnonzero(m_work)
    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    target_c6 = set(c6_all[work_idx])

    full_fc, full_hp = _load_full_fund_crowding(ds_all, c6_all, work_idx, target_c6, cutoff)
    pm_d = _load_top50_active_pm_pit(ds_all, c6_all, work_idx, target_c6, cutoff)
    sw_d = _compute_sw2_leader_state(px, ctx43, df)

    fc_df = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "float_mv_yi", "amt_yi"],
        filters=[("date", "<=", cutoff)],
    )
    fc_df = fc_df[fc_df["code6"].isin(target_c6)].drop_duplicates(["date", "code6"]).copy()
    m_fc = pd.DataFrame({"date": ds_all[work_idx], "code6": c6_all[work_idx]}).merge(fc_df, on=["date", "code6"], how="left")
    fmv = np.full(n, 50.0, dtype=np.float32)
    amt_yi = np.full(n, 5.0, dtype=np.float32)
    fmv[work_idx] = pd.to_numeric(m_fc["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float32)
    amt_yi[work_idx] = pd.to_numeric(m_fc["amt_yi"], errors="coerce").fillna(5.0).to_numpy(np.float32)

    def _df(col: str, default: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    r5, r20, r60 = _df("ret_5d"), _df("ret_20d"), _df("ret_60d")
    b180, avm20, rt20 = _df("brk_180d"), _df("stk_amt_vs_ma20", 1.0), _df("real_turn_20d")
    rturn, abps, dd20 = _df("real_turn"), _df("stk_amt_mkt_bps"), _df("dd_from_20d_high")
    rk20, sw2_r20 = _df("intra_sw2_rk_r20", 0.5), _df("sw2_r20")
    dd_pk60, pwa = w2["dd_pk60"], w2["prior_wave_amp"]
    not_w2c = ~((pwa >= 0.25) & (dd_pk60 <= -0.03) & (rk20 < 0.90))

    pm_nhr = (pm_d["pm1_nh"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    pm_cr = (pm_d["pm1_cnt"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    act_pure = np.clip(0.60 * np.clip(pm_nhr / 0.40, 0.0, 1.0) + 0.40 * np.clip(pm_cr / 0.55, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    act_sizable = (act_pure * np.clip((fmv - 60.0) / 100.0, 0.0, 1.0) * np.clip((rt20 - 1.8) / 2.2, 0.0, 1.0)).astype(np.float32)

    print(f"[Wave4BFeatures] Built strictly PIT 4B-1 & 4B-2 features in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        "full_fc": full_fc, "full_hp": full_hp,
        **pm_d, **sw_d,
        "pm_nhr": pm_nhr, "pm_cr": pm_cr, "act_pure": act_pure, "act_sizable": act_sizable,
        "fmv": fmv, "amt_yi": amt_yi, "abps": abps, "rt20": rt20, "rturn": rturn,
        "avm20": avm20, "r5": r5, "r20": r20, "r60": r60, "b180": b180, "dd20": dd20,
        "rk20": rk20, "sw2_r20": sw2_r20, "dd_pk60": dd_pk60, "pwa": pwa, "not_w2c": not_w2c,
        "w1s": w3["w_s1"], "w2s": w3["w_s2"], "w3s": w3["w_s3"],
        "inst_w3": w3["inst"], "yz": w3["youzi"], "wash": w3["wash"], "dead": w3["dead_turn"],
        "us_cid": w3["us_cid"], "d3_soxx": w3["d3_soxx"],
    }
