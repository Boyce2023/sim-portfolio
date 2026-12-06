#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w4a_features.py — Strictly PIT (<= sig_date <= cutoff) Wave 4A feature builder."""
from __future__ import annotations

from collections import defaultdict
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from l46_w4a_common import DATA_DIR, RES_CACHE, build_wave2_features

CONS_NARROW = frozenset({
    "食品加工", "调味发酵品Ⅱ", "饮料乳品", "白酒Ⅱ", "非白酒", "休闲食品",
    "一般零售", "专业连锁Ⅱ", "旅游及景区", "酒店餐饮", "旅游零售Ⅱ",
    "纺织制造", "服装家纺", "饰品", "美容护理", "化妆品", "个护用品", "家居用品",
})


def _build_sw3_and_buwen_mats(px: dict[str, Any], cutoff: str) -> dict[str, np.ndarray | dict[str, int]]:
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    dates = px["dates"]
    codes = [str(c).zfill(6) for c in px["codes"]]
    c2j = {c: j for j, c in enumerate(codes)}

    tax = json.loads((DATA_DIR / "buwen_theme_taxonomy.json").read_text(encoding="utf-8"))
    sw3_rules = tax.get("sw3_default_map", {})
    master = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "primary_theme", "source"])
    ov_map = {
        str(r.code6).zfill(6): str(r.primary_theme)
        for r in master[master["source"].isin(["buwen_override", "buwen_knowledge"])].itertuples(index=False)
    }

    sw_df = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet")
    sw = sw_df[sw_df["start_date"].astype(str) <= cutoff].copy()
    sw["end_s"] = sw["end_date"].fillna("9999-12-31").astype(str)
    sw["st_s"] = sw["start_date"].astype(str)

    # Fixed <= 2021-12-31 SW2014->SW2021 crosswalk (completely cutoff-invariant post-2021)
    sw_cw = sw[sw["st_s"] <= "2021-12-31"]
    sw21 = sw_cw[sw_cw["is_sw2021"] & sw_cw["sw3"].notna()].sort_values(["code", "st_s"]).drop_duplicates("code", keep="first")[["code", "sw3"]].rename(columns={"sw3": "sw3_21"})
    sw14 = sw_cw[~sw_cw["is_sw2021"]].sort_values(["code", "st_s"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    cw = sw14.merge(sw21, on="code", how="inner").groupby(["industry_code", "sw3_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt", "sw3_21"], ascending=[True, False, True]
    ).drop_duplicates("industry_code", keep="first")
    ic_to_sw3 = dict(zip(cw["industry_code"].astype(str), cw["sw3_21"].astype(str)))

    sw3_list = sorted(sw["sw3"].dropna().unique().tolist())
    sw3_to_k = {s: i for i, s in enumerate(sw3_list)}
    K3 = len(sw3_list)

    def _map_buw(s3: str) -> str:
        return str(sw3_rules[s3]["theme"]) if s3 in sw3_rules else s3

    th_list = sorted(set(ov_map.values()) | {_map_buw(s3) for s3 in sw3_list})
    th2k = {s: i for i, s in enumerate(th_list)}
    KT = len(th_list)

    stock_sw3 = np.full((T, N), -1, dtype=np.int16)
    stock_th = np.full((T, N), -1, dtype=np.int16)
    for r in sw.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6))
        if j is None:
            continue
        s3 = str(r.sw3) if pd.notna(r.sw3) else ic_to_sw3.get(str(r.industry_code), "")
        if not s3:
            continue
        k3 = sw3_to_k.get(s3, -1)
        kt = th2k.get(_map_buw(s3), -1)
        i0 = max(0, int(np.searchsorted(dates, str(r.st_s), side="left")))
        i1 = min(T - 1, int(np.searchsorted(dates, str(r.end_s), side="right")) - 1)
        if i1 >= i0:
            if k3 >= 0:
                stock_sw3[i0 : i1 + 1, j] = k3
            if kt >= 0:
                stock_th[i0 : i1 + 1, j] = kt

    for c6, pth in ov_map.items():
        j = c2j.get(c6)
        if j is not None and pth in th2k:
            stock_th[:, j] = th2k[pth]

    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    r20_m = np.full((T, N), np.nan, dtype=np.float32)
    r20_m[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0

    def _grp_stats(k_mat: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
        r20_g = np.zeros((T, K), dtype=np.float32)
        rk20_g = np.full((T, K), 0.5, dtype=np.float32)
        for t in range(20, T):
            kt = k_mat[t]
            ok = ht[t] & (~px["is_st"][t]) & (kt >= 0) & np.isfinite(r20_m[t])
            if ok.any():
                kv = kt[ok]
                cnt = np.bincount(kv, minlength=K)
                r20_g[t] = np.where(cnt >= 2, np.bincount(kv, weights=r20_m[t, ok], minlength=K) / np.maximum(cnt, 1), 0.0)
                act = cnt >= 2
                if act.sum() >= 5:
                    rk20_g[t, act] = pd.Series(r20_g[t, act]).rank(pct=True).to_numpy(np.float32)
        return r20_g, rk20_g

    sw3_r20, sw3_rk20 = _grp_stats(stock_sw3, K3)
    th_r20, th_rk20 = _grp_stats(stock_th, KT)
    return {
        "stock_sw3": stock_sw3, "sw3_rk20": sw3_rk20,
        "stock_th": stock_th, "th_r20": th_r20, "th_rk20": th_rk20, "th2k": th2k,
    }


def _build_sub_rk20(px: dict[str, Any], cutoff: str) -> np.ndarray:
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz["codes"].astype("<U6"), px["codes"].astype("<U6")), "codes mismatch"
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    KS = len(npz["sub_ids"])
    npz.close()

    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    r20_m = np.full((T, N), np.nan, dtype=np.float32)
    r20_m[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0
    sub_r20 = np.full((T, KS), np.nan, dtype=np.float32)
    for s in range(KS):
        bit = np.uint64(1) << np.uint64(s)
        ok = ht & (~px["is_st"]) & ((sub_mask & bit) != 0) & np.isfinite(r20_m)
        cnt = ok.sum(axis=1)
        m_ok = cnt >= 3
        sub_r20[m_ok, s] = np.nansum(np.where(ok[m_ok], r20_m[m_ok], 0.0), axis=1) / cnt[m_ok]
    return pd.DataFrame(sub_r20).rank(axis=1, pct=True).fillna(0.5).to_numpy(np.float32)


def _load_pit_coverage(df: pd.DataFrame, work_mask: np.ndarray, cutoff: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    day_all = (pd.to_datetime(ds).astype("int64") // 86_400_000_000_000).astype(np.int32)
    idx_w = np.flatnonzero(work_mask)

    # 1. Broker reports trailing 365d
    br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code"], filters=[("publish_date", "<=", cutoff)])
    br["c6"] = br["code"].astype(str).str[:6].str.zfill(6)
    br["day_i"] = (pd.to_datetime(br["publish_date"].astype(str).str[:10]).astype("int64") // 86_400_000_000_000).astype(np.int32)
    br_by_c = {c6: np.sort(g["day_i"].to_numpy(np.int32)) for c6, g in br.groupby("c6")}
    brok_1y = np.zeros(len(df), dtype=np.int32)
    for i in idx_w:
        arr = br_by_c.get(c6_all[i])
        if arr is not None:
            d = int(day_all[i])
            brok_1y[i] = int(np.searchsorted(arr, d, side="right") - np.searchsorted(arr, d - 365, side="right"))

    # 2. ZSXQ PIT mentions trailing 90d (2025-02-13+)
    zsxq_90 = np.zeros(len(df), dtype=np.int32)
    zp = DATA_DIR.parent / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
    if cutoff >= "2025-02-13" and zp.exists():
        z = pd.read_parquet(zp, columns=["date", "tickers", "pit_ok"], filters=[("date", "<=", cutoff)])
        z = z[z["pit_ok"].fillna(False) & (z["tickers"].astype(str).str.len() > 0)]
        z_days = (pd.to_datetime(z["date"].astype(str).str[:10]).astype("int64") // 86_400_000_000_000).astype(np.int32)
        z_by_c: dict[str, list[int]] = defaultdict(list)
        for di, tks in zip(z_days.to_numpy(), z["tickers"].astype(str)):
            for tk in tks.split(","):
                tk = tk.strip()[:6]
                if len(tk) == 6 and tk.isdigit():
                    z_by_c[tk].append(int(di))
        z_arr = {c: np.sort(np.array(v, dtype=np.int32)) for c, v in z_by_c.items()}
        for i in idx_w:
            arr = z_arr.get(c6_all[i])
            if arr is not None:
                d = int(day_all[i])
                zsxq_90[i] = int(np.searchsorted(arr, d, side="right") - np.searchsorted(arr, d - 90, side="right"))

    # 3. PIT total_mv_yi (zero valuation ratios!)
    vp = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
    v = pd.read_parquet(vp, columns=["date", "code", "total_mv_yi"], filters=[("date", ">=", "2021-01-01"), ("date", "<=", cutoff)])
    v["dt"] = v["date"].astype(str).str[:10]
    v["c6"] = v["code"].astype(str).str[:6].str.zfill(6)
    keys = pd.DataFrame({"dt": ds, "c6": c6_all})
    tot_mv = keys.merge(v[["dt", "c6", "total_mv_yi"]], on=["dt", "c6"], how="left")["total_mv_yi"].to_numpy(np.float32)
    return brok_1y, zsxq_90, tot_mv


def build_wave4a_features(b: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal <= sig_date (<= cutoff) Wave 4A features wrapping W1 & W2."""
    t0 = time.time()
    w2 = build_wave2_features(b, cutoff, include_w1=True)
    px, df, ctx43, proj = b["px"], b["df"], b["ctx43"], b["proj"]
    T = int(px["T"])
    ti = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj = df["j"].to_numpy(np.int32)
    ds = df["date"].astype(str).to_numpy()

    sm = _build_sw3_and_buwen_mats(px, cutoff)
    sub_rk20 = _build_sub_rk20(px, cutoff)

    k3 = sm["stock_sw3"][ti, jj]; has_sw3 = k3 >= 0
    r_sw3_rk20 = np.where(has_sw3, sm["sw3_rk20"][ti, np.maximum(k3, 0)], 0.5).astype(np.float32)
    k_th = sm["stock_th"][ti, jj]; has_th = k_th >= 0
    r_th_rk20 = np.where(has_th, sm["th_rk20"][ti, np.maximum(k_th, 0)], 0.5).astype(np.float32)
    r_th_r20 = np.where(has_th, sm["th_r20"][ti, np.maximum(k_th, 0)], 0.0).astype(np.float32)
    has_sub = proj["has_sub"]
    r_sub_rk20 = np.where(has_sub, sub_rk20[ti, np.maximum(proj["b_idx"], 0)], 0.5).astype(np.float32)

    fine_sub_sw3 = np.where(has_sub & has_sw3, 0.6 * r_sub_rk20 + 0.4 * r_sw3_rk20, np.where(has_sub, r_sub_rk20, r_sw3_rk20)).astype(np.float32)
    fine_sub_buw = np.where(has_sub & has_th, 0.5 * r_sub_rk20 + 0.5 * r_th_rk20, np.where(has_th, r_th_rk20, r_sub_rk20)).astype(np.float32)

    k_pwr = sm["th2k"].get("传统电力_低波避坑", -999)
    k2 = ctx43["stock_sw2"][ti, jj]
    sw2_nm = np.array([str(ctx43["sw2_list"][k]) if 0 <= k < ctx43["K2"] else "未知" for k in k2], dtype=object)

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    rt20 = w2["rt20"]
    is_sw_dev = sw2_nm == "软件开发"
    is_it_srv = sw2_nm == "IT服务Ⅱ"
    is_big_pwr = (k_th == k_pwr) | ((sw2_nm == "电力") & (rt20 < 2.5))
    is_cons_nr = np.isin(sw2_nm, list(CONS_NARROW))
    is_bank = np.isin(sw2_nm, ["国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ"])
    is_zt = _a("is_zt") > 0.5
    b2_bad = (w2["w1"]["b2_trad"] > 0.5) | (w2["w1"]["b2_biosm"] > 0.5)

    # Counter-trend bear leader flags
    ma_bull = _a("ma_bull_align") == 1
    r20_stk = _a("ret_20d")
    abps = _a("stk_amt_mkt_bps")
    t2_sw2_t4 = _a("t2_sw2_t4")
    inst_act = ma_bull & (r20_stk >= 0.03) & (w2["fc"] >= 20.0) & (abps >= 6.0) & (rt20 >= 1.8) & (~is_big_pwr) & (~is_cons_nr) & (~is_bank) & (~b2_bad)

    # Premise high-vol flag for W2B
    gr = b["greeks"]
    r60_stk = _a("ret_60d")
    is_hi_vol = (gr["beta"] >= 0.85) | (gr["amp20"] >= 0.032) | (r60_stk >= 0.15) | (rt20 >= 2.5)

    # Coverage features
    brok_1y, zsxq_90, tot_mv = _load_pit_coverage(df, b["sc0"] >= 85.0, cutoff)
    brok_warm = ds >= "2021-07-01"
    zsxq_unseen = np.where(ds >= "2025-03-01", zsxq_90 == 0, True)
    cov_zero_sm100 = brok_warm & (tot_mv < 100.0) & (brok_1y <= 1) & (w2["fc"] < 20.0) & zsxq_unseen

    # BOC 601988.SH causal daily series
    j_boc = int(np.flatnonzero(px["codes"] == "601988")[0])
    boc_c = px["ac_ff"][:, j_boc]
    boc_ma20 = pd.Series(boc_c).rolling(20, min_periods=10).mean().to_numpy(np.float32)
    boc_r20 = pd.Series(boc_c).pct_change(20).fillna(0.0).to_numpy(np.float32)
    boc_ok = (boc_c > boc_ma20) & (boc_r20 > -0.02)

    print(f"[Wave4AFeatures] Built strictly PIT 4A-1/4A-2/Coverage/BOC features in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        "w2": w2, "ti": ti, "T": T, "ds": ds,
        "fine_sub_sw3": fine_sub_sw3, "fine_sub_buw": fine_sub_buw,
        "r_th_rk20": r_th_rk20, "r_th_r20": r_th_r20, "r_sub_rk20": r_sub_rk20, "r_sw3_rk20": r_sw3_rk20,
        "sw2_nm": sw2_nm, "is_sw_dev": is_sw_dev, "is_it_srv": is_it_srv,
        "is_big_pwr": is_big_pwr, "is_cons_nr": is_cons_nr, "is_zt": is_zt,
        "b2_bad": b2_bad, "inst_act": inst_act, "t2_sw2_t4": t2_sw2_t4,
        "is_hi_vol": is_hi_vol, "cov_zero_sm100": cov_zero_sm100,
        "brok_1y": brok_1y, "zsxq_90": zsxq_90, "tot_mv": tot_mv,
        "j_boc": j_boc, "boc_ok": boc_ok,
    }
