#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 3: True Monsters vs Fake A-Kill Discrimination on Unbiased Full Market (IS 2021-2023 & VAL 2024-2025, ZERO 2026 PEEK)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage1_19monster_dna"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_price_matrices() -> dict[str, Any]:
    """Build causal (T, N) matrices from a_daily + a_delisted_daily (2020-06-01..2026-03-01)."""
    t0 = time.time()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=cols)
    dl = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    px = pd.concat([ad, dl], ignore_index=True)
    del ad, dl
    px["ds"] = px["date"].astype(str).str[:10]
    px = px[(px["ds"] >= "2020-06-01") & (px["ds"] <= "2026-03-15")].copy()
    px["c6"] = px["ticker"].astype(str).str[:6]
    # Exclude BJ codes at source (83, 87, 43, 92) and deduplicate (c6, ds)
    px = px[~px["c6"].str.startswith(("83", "87", "43", "92"))].copy()
    px = px.sort_values(["c6", "ds", "amount"]).drop_duplicates(["c6", "ds"], keep="last").reset_index(drop=True)

    cal = np.array(sorted(px["ds"].unique()), dtype=object)
    codes = np.array(sorted(px["c6"].unique()), dtype=object)
    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(cal), len(codes)

    ti = px["ds"].map(d2i).to_numpy(np.int32)
    jj = px["c6"].map(c2j).to_numpy(np.int32)

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    raw_o = np.full((T, N), np.nan, dtype=np.float32)
    raw_h = np.full((T, N), np.nan, dtype=np.float32)
    raw_l = np.full((T, N), np.nan, dtype=np.float32)
    raw_c = np.full((T, N), np.nan, dtype=np.float32)
    vol = np.zeros((T, N), dtype=np.float32)

    c_raw = px["close"].to_numpy(np.float64)
    ac_raw = px["adj_close"].to_numpy(np.float64)
    rat = np.where(c_raw > 0, ac_raw / np.maximum(c_raw, 1e-6), 1.0)
    ao[ti, jj] = (px["open"].to_numpy(np.float64) * rat).astype(np.float32)
    ac[ti, jj] = ac_raw.astype(np.float32)
    ah[ti, jj] = (px["high"].to_numpy(np.float64) * rat).astype(np.float32)
    al[ti, jj] = (px["low"].to_numpy(np.float64) * rat).astype(np.float32)
    raw_o[ti, jj] = px["open"].to_numpy(np.float32)
    raw_h[ti, jj] = px["high"].to_numpy(np.float32)
    raw_l[ti, jj] = px["low"].to_numpy(np.float32)
    raw_c[ti, jj] = c_raw.astype(np.float32)
    vol[ti, jj] = np.nan_to_num(px["volume"].to_numpy(np.float32), nan=0.0)
    del px
    gc.collect()

    ht = (raw_o > 0) & (raw_c > 0) & (vol > 0)
    # Forward-filled close for causal rolling highs (using only <= t)
    ac_ff = pd.DataFrame(np.where(ht & (ac > 0), ac, np.nan)).ffill().to_numpy(np.float32)
    prev_ac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])

    hi20 = pd.DataFrame(ac_ff).rolling(20, min_periods=5).max().to_numpy(np.float32)
    hi60 = pd.DataFrame(ac_ff).rolling(60, min_periods=20).max().to_numpy(np.float32)
    hi120 = pd.DataFrame(ac_ff).rolling(120, min_periods=40).max().to_numpy(np.float32)
    lo120 = pd.DataFrame(ac_ff).rolling(120, min_periods=40).min().to_numpy(np.float32)
    ret120 = np.full((T, N), np.nan, dtype=np.float32)
    ret120[120:] = ac_ff[120:] / np.maximum(ac_ff[:-120], 1e-6) - 1.0
    dd120 = np.where(hi120 > 0, ac_ff / hi120 - 1.0, np.nan).astype(np.float32)

    # Causal days since 20d high (0 = today is 20d high, 1..20 = days since peak)
    is_pk20 = ht & np.isfinite(ac) & np.isfinite(hi20) & (ac >= hi20 - 1e-5)
    days_since_pk20 = np.full((T, N), 99, dtype=np.int16)
    cur = np.full(N, 99, dtype=np.int16)
    for t in range(T):
        cur = np.where(is_pk20[t], 0, np.minimum(cur + 1, 99))
        days_since_pk20[t] = cur

    # Limit thresholds per ticker & date
    is20_j = np.array([c.startswith(("300", "301", "688", "689")) for c in codes], dtype=bool)
    thr_mat = np.where(is20_j[None, :] & (cal[:, None] >= "2020-08-24"), 0.195, 0.095).astype(np.float32)

    op_ret = np.where(ht & (prev_ac > 0), ao / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)
    cl_ret = np.where(ht & (prev_ac > 0), ac / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)
    is_yizi_up = ht & (cl_ret >= thr_mat) & (raw_l >= raw_h - 1e-4) & (raw_o >= raw_h - 1e-4)
    is_yizi_dn = ht & (cl_ret <= -thr_mat) & (raw_l >= raw_h - 1e-4) & (raw_o >= raw_h - 1e-4)
    buyable_open = ht & (~is_yizi_up) & np.isfinite(op_ret) & (op_ret < thr_mat) & (ao > 0)
    sellable_open = ht & (~is_yizi_dn) & (ao > 0)

    print(f"[PX] Built ({T}, {N}) matrices in {time.time()-t0:.1f}s")
    return {
        "cal": cal, "codes": codes, "d2i": d2i, "c2j": c2j, "T": T, "N": N,
        "ao": ao, "ac": ac, "ac_ff": ac_ff, "ht": ht,
        "hi60": hi60, "hi120": hi120, "lo120": lo120, "ret120": ret120, "dd120": dd120,
        "days_since_pk20": days_since_pk20,
        "buyable_open": buyable_open, "sellable_open": sellable_open,
    }


def compute_forward_outcomes(px: dict[str, Any], t0_arr: np.ndarray, j_arr: np.ndarray) -> dict[str, np.ndarray]:
    """Given T0 entry indices (sig_ti + 1) and j indices, compute realistic tradable outcomes."""
    T, N = px["T"], px["N"]
    ao, ac_ff, sell_o = px["ao"], px["ac_ff"], px["sellable_open"]
    n = len(t0_arr)
    buy_px = ao[t0_arr, j_arr].astype(np.float64)

    fwd_30d_max = np.full(n, np.nan, dtype=np.float64)
    net80_5d = np.full(n, np.nan, dtype=np.float64)
    net80_10d = np.full(n, np.nan, dtype=np.float64)
    net80_20d = np.full(n, np.nan, dtype=np.float64)
    gross_10d = np.full(n, np.nan, dtype=np.float64)

    fee = 0.0080  # 80 bps round-trip friction
    for idx in range(n):
        t0 = int(t0_arr[idx])
        j = int(j_arr[idx])
        p0 = buy_px[idx]
        if not np.isfinite(p0) or p0 <= 0:
            continue
        # Max close across T0..min(T-1, T0+29) (30 trading days)
        t_end30 = min(T, t0 + 30)
        sub_c = ac_ff[t0:t_end30, j]
        if np.isfinite(sub_c).any():
            fwd_30d_max[idx] = float(np.nanmax(sub_c) / p0 - 1.0)

        def _sell_ret(h: int) -> tuple[float, float]:
            ts = t0 + h
            while ts < T and not sell_o[ts, j]:
                ts += 1
            if ts >= T:
                px_s = float(ac_ff[T - 1, j])
            else:
                px_s = float(ao[ts, j])
            if not np.isfinite(px_s) or px_s <= 0:
                return np.nan, np.nan
            g = px_s / p0 - 1.0
            return g, (1.0 + g) * (1.0 - fee) - 1.0

        _, net80_5d[idx] = _sell_ret(5)
        gross_10d[idx], net80_10d[idx] = _sell_ret(10)
        _, net80_20d[idx] = _sell_ret(20)

    return {
        "fwd_30d_max": fwd_30d_max,
        "gross_10d": gross_10d,
        "net80_5d": net80_5d,
        "net80_10d": net80_10d,
        "net80_20d": net80_20d,
    }


def eval_subset_metrics(df_sub: pd.DataFrame) -> dict[str, Any]:
    """Compute D15 daily-EW metrics + monster base rates & A-kill crash rate."""
    n = len(df_sub)
    if n == 0:
        return {"n": 0, "n_days": 0, "m50_pct": np.nan, "m100_pct": np.nan, "akill_pct": np.nan,
                "ew_5d": np.nan, "ew_10d": np.nan, "ew_20d": np.nan}
    # Daily EW aggregation first (D15 anti-cluster rule)
    dgrp = df_sub.groupby("ds", sort=False)
    ew_5d = float(dgrp["net80_5d"].mean().mean() * 100.0)
    ew_10d = float(dgrp["net80_10d"].mean().mean() * 100.0)
    ew_20d = float(dgrp["net80_20d"].mean().mean() * 100.0)
    m50 = float((df_sub["fwd_30d_max"] >= 0.50).mean() * 100.0)
    m100 = float((df_sub["fwd_30d_max"] >= 1.00).mean() * 100.0)
    akill = float((df_sub["gross_10d"] <= -0.15).mean() * 100.0)
    return {
        "n": int(n), "n_days": int(dgrp.ngroups),
        "m50_pct": round(m50, 2), "m100_pct": round(m100, 2), "akill_pct": round(akill, 2),
        "ew_5d": round(ew_5d, 2), "ew_10d": round(ew_10d, 2), "ew_20d": round(ew_20d, 2),
    }


def main() -> None:
    t0 = time.time()
    px = build_price_matrices()
    d2i, c2j = px["d2i"], px["c2j"]
    T, N = px["T"], px["N"]

    # Load Table 1 strictly 2021-01-04..2025-12-31, non-BJ, non-ST, listed_days >= 20
    sfc_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "ret", "amt_yi", "turn_pct",
        "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_10d",
        "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "amt_20d_mean", "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
        "lhb_lasa_buy_pct", "margin_elig", "reg_risk_10d", "reg_letter_10d",
        "zdjk_active", "tox_90d", "fund_cnt_strict_pit", "top50_pm_cnt",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    ]
    sfc = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=sfc_cols,
        filters=[("date", ">=", "2021-01-04"), ("date", "<=", "2025-12-31")],
    )
    sfc["ds"] = sfc["date"].astype(str).str[:10]
    sfc = sfc[(sfc["ds"] >= "2021-01-04") & (sfc["ds"] <= "2025-12-31")].copy()
    sfc = sfc[(sfc["mkt"] != "30cm") & (~sfc["is_st"].fillna(True)) & (sfc["listed_days"].fillna(0) >= 20)].copy()
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[~sfc["code6"].str.startswith(("83", "87", "43", "92"))].copy()

    # Cross-sectional daily ranks & mkt_amt_yi strictly PIT on date T-1
    sfc["mkt_amt_yi"] = sfc.groupby("ds")["amt_yi"].transform("sum").clip(lower=100.0)
    sfc["abps"] = (sfc["amt_yi"] / sfc["mkt_amt_yi"]) * 1e4
    sfc["amt_pct_rk"] = sfc.groupby("ds")["amt_yi"].rank(pct=True)

    # Map to matrix indices
    sfc["sig_ti"] = sfc["ds"].map(d2i).fillna(-1).astype(np.int32)
    sfc["j"] = sfc["code6"].map(c2j).fillna(-1).astype(np.int32)
    sfc = sfc[(sfc["sig_ti"] >= 0) & (sfc["j"] >= 0) & (sfc["sig_ti"] + 1 < T)].reset_index(drop=True)

    st_i = sfc["sig_ti"].to_numpy(np.int32)
    jj = sfc["j"].to_numpy(np.int32)
    t0_i = st_i + 1

    # Buyable on T0 open (non-halted, non-yizi, open_ret < limit_thr)
    buy_t0 = px["buyable_open"][t0_i, jj]
    sfc["buy_t0"] = buy_t0
    sfc["is_60d_hi"] = (px["ac_ff"][st_i, jj] >= px["hi60"][st_i, jj] * 0.995)
    sfc["is_120d_hi"] = (px["ac_ff"][st_i, jj] >= px["hi120"][st_i, jj] * 0.995)
    sfc["days_off_20d_hi"] = px["days_since_pk20"][st_i, jj]
    sfc["ret_120d"] = px["ret120"][st_i, jj]
    sfc["dd_120d"] = px["dd120"][st_i, jj]

    # Define the 3 Unbiased Mother Pools
    is_20 = sfc["mkt"] == "20cm"
    rfmv = sfc["real_free_mcap_yi"].fillna(sfc["float_mv_yi"]).to_numpy(np.float64)
    sfc["rfmv"] = rfmv
    sfc["real_turn"] = sfc["turn_pct"].fillna(0.0) / np.maximum(0.08, 1.0 - np.clip(sfc["lock_top10_pct"].fillna(0.0), 0.0, 92.0) / 100.0)
    sfc["amt_vol_ratio"] = sfc["amt_yi"].fillna(0.0) / np.maximum(sfc["amt_20d_mean"].fillna(0.05), 0.05)

    p1_mask = buy_t0 & (sfc["streak"].fillna(0) >= 3)
    p2_mask = (
        buy_t0
        & ((sfc["ret_20d"].fillna(0) >= 0.40) | (sfc["zt_cnt_20d"].fillna(0) >= 3))
        & (sfc["is_zt"].fillna(0) == 0)
        & sfc["days_off_20d_hi"].between(2, 12)
        & sfc["dd_from_20d_high"].between(-0.28, -0.05)
        & (sfc["dist_ma20"].fillna(-1) > 0.0)
    )
    brk_ret_ok = np.where(is_20, sfc["ret"].fillna(0) >= 0.12, sfc["ret"].fillna(0) >= 0.08)
    p3_mask = buy_t0 & (rfmv <= 25.0) & brk_ret_ok & (sfc["is_60d_hi"] | sfc["is_120d_hi"])

    any_pool = p1_mask | p2_mask | p3_mask
    pool_df = sfc.loc[any_pool].copy().reset_index(drop=True)
    pool_df["in_p1"] = p1_mask.loc[any_pool].to_numpy()
    pool_df["in_p2"] = p2_mask.loc[any_pool].to_numpy()
    pool_df["in_p3"] = p3_mask.loc[any_pool].to_numpy()
    del sfc
    gc.collect()

    print(f"[Pool] Extracted {len(pool_df)} rows across 3 pools (P1={pool_df['in_p1'].sum()}, P2={pool_df['in_p2'].sum()}, P3={pool_df['in_p3'].sum()}) in {time.time()-t0:.1f}s")

    # Attach Table 2 SW2 theme features (STRICTLY ZERO fwd_* columns!)
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw2"])
    tm["code6"] = tm["code6"].astype(str).str.zfill(6)
    c2sw2 = dict(zip(tm["code6"], tm["sw2"].astype(str)))
    pool_df["sw2"] = pool_df["code6"].map(c2sw2).fillna("未知")

    mr_cols = ["trade_date", "theme_layer", "theme_name", "score_track4_reflex", "score_track2_money", "F_rel_strength_1d", "F_zt_1d", "rk_rel_2d"]
    assert not any("fwd_" in c for c in mr_cols), "FORBIDDEN fwd_* col"
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=mr_cols,
        filters=[("trade_date", ">=", "2021-01-04"), ("trade_date", "<=", "2025-12-31")],
    )
    mr = mr[mr["theme_layer"] == "SW2"].copy()
    mr["ds"] = mr["trade_date"].astype(str).str[:10]
    mr["sw2"] = mr["theme_name"].astype(str)
    mr["t2_t4_pct"] = mr.groupby("ds")["score_track4_reflex"].rank(pct=True)
    mr_u = mr.drop_duplicates(["ds", "sw2"])[["ds", "sw2", "score_track4_reflex", "score_track2_money", "F_rel_strength_1d", "F_zt_1d", "t2_t4_pct"]]
    pool_df = pool_df.merge(mr_u, on=["ds", "sw2"], how="left")

    # Attach trailing 30d reg_tox notice count (strictly <= sig_date) from pit_reg_tox_notices_5y_complete
    rt5 = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    rt5["ds"] = rt5["pub_datetime_cst"].astype(str).str[:10]
    rt5 = rt5[(rt5["ds"] >= "2020-12-01") & (rt5["ds"] <= "2025-12-31")].copy()
    rt5["is_abn"] = rt5["title"].str.contains("异常波动|风险提示|问询函|关注函|核查", regex=True, na=False)
    rt_grp = rt5.groupby("sec_code")
    rt_dates_map = {k: np.sort(g["ds"].to_numpy()) for k, g in rt_grp}
    rt_abn_map = {k: np.sort(g.loc[g["is_abn"], "ds"].to_numpy()) for k, g in rt_grp}

    # Lookup 10d/30d prior notices using bisect (strictly < ds or <= ds at EOD T-1)
    import bisect
    pool_dates = pd.to_datetime(pool_df["ds"])
    pool_d30 = (pool_dates - pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d").to_numpy()
    pool_d10 = (pool_dates - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    pool_ds = pool_df["ds"].to_numpy()
    pool_c6 = pool_df["code6"].to_numpy()
    nt30 = np.zeros(len(pool_df), dtype=np.int16)
    abn10 = np.zeros(len(pool_df), dtype=np.int16)
    for i in range(len(pool_df)):
        arr = rt_dates_map.get(pool_c6[i])
        if arr is not None:
            nt30[i] = bisect.bisect_right(arr, pool_ds[i]) - bisect.bisect_left(arr, pool_d30[i])
        arr_a = rt_abn_map.get(pool_c6[i])
        if arr_a is not None:
            abn10[i] = bisect.bisect_right(arr_a, pool_ds[i]) - bisect.bisect_left(arr_a, pool_d10[i])
    pool_df["rt_30d_cnt"] = nt30
    pool_df["rt_abn_10d_cnt"] = abn10

    # Also query cninfo_notices_5y_pit.db (?mode=ro) trailing 10d count for pool_df codes
    con_cn = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    c_list = sorted(pool_df["code6"].unique().tolist())
    cn_rows = []
    for k in range(0, len(c_list), 500):
        chunk = c_list[k : k + 500]
        q = f"SELECT sec_code, trade_date_avail FROM notices WHERE sec_code IN ({','.join(['?']*len(chunk))}) AND trade_date_avail BETWEEN '2020-12-01' AND '2025-12-31'"
        cn_rows.extend(con_cn.execute(q, chunk).fetchall())
    con_cn.close()
    cn_df = pd.DataFrame(cn_rows, columns=["c6", "ds"])
    cn_map = {k: np.sort(g["ds"].to_numpy()) for k, g in cn_df.groupby("c6")}
    cn10 = np.zeros(len(pool_df), dtype=np.int16)
    for i in range(len(pool_df)):
        arr = cn_map.get(pool_c6[i])
        if arr is not None:
            cn10[i] = bisect.bisect_right(arr, pool_ds[i]) - bisect.bisect_left(arr, pool_d10[i])
    pool_df["cninfo_10d_cnt"] = cn10

    # Compute forward outcomes strictly from px matrices
    outc = compute_forward_outcomes(px, pool_df["sig_ti"].to_numpy(np.int32) + 1, pool_df["j"].to_numpy(np.int32))
    for k, v in outc.items():
        pool_df[k] = v
    pool_df = pool_df[pool_df["net80_10d"].notna()].copy().reset_index(drop=True)

    # Split IS (2021-2023) vs VAL (2024-2025)
    pool_df["split"] = np.where(pool_df["ds"] <= "2023-12-31", "IS_21_23", "VAL_24_25")

    # Define all strict-PIT candidate feature tests (cond_name, feature_family, pos_mask_fn, neg_mask_fn)
    def build_tests(df: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray, str, np.ndarray]]:
        rf = df["rfmv"].to_numpy(np.float64)
        lk = df["lock_top10_pct"].fillna(-1).to_numpy(np.float64)
        fc = df["fund_cnt_strict_pit"].fillna(0).to_numpy(np.float64)
        pm = df["top50_pm_cnt"].fillna(0).to_numpy(np.float64)
        am = df["amt_yi"].fillna(0).to_numpy(np.float64)
        rk_am = df["amt_pct_rk"].fillna(0).to_numpy(np.float64)
        rt = df["real_turn"].fillna(0).to_numpy(np.float64)
        avr = df["amt_vol_ratio"].fillna(1).to_numpy(np.float64)
        r60 = df["ret_60d"].fillna(0).to_numpy(np.float64)
        r120 = df["ret_120d"].fillna(0).to_numpy(np.float64)
        dd120 = df["dd_120d"].fillna(0).to_numpy(np.float64)
        lhb = df["lhb_listed"].fillna(False).to_numpy(bool)
        yz = df["lhb_youzi_net_yi"].fillna(0).to_numpy(np.float64)
        inst = df["lhb_inst_net_yi"].fillna(0).to_numpy(np.float64)
        lasa = df["lhb_lasa_buy_pct"].to_numpy(np.float64)
        zdjk = df["zdjk_active"].fillna(0).to_numpy(np.float64) > 0
        reg10 = df["reg_risk_10d"].fillna(0).to_numpy(np.float64) > 0
        tox = df["tox_90d"].fillna(0).to_numpy(np.float64) > 0
        t4 = df["score_track4_reflex"].fillna(50).to_numpy(np.float64)
        t4_p = df["t2_t4_pct"].fillna(0.5).to_numpy(np.float64)
        t2_rel = df["F_rel_strength_1d"].fillna(0).to_numpy(np.float64)
        t2_zt = df["F_zt_1d"].fillna(0).to_numpy(np.float64)
        rt_abn = df["rt_abn_10d_cnt"].to_numpy(np.float64)
        m_el = df["margin_elig"].fillna(False).to_numpy(bool)
        is20 = (df["mkt"] == "20cm").to_numpy(bool)
        op_ret = px["ao"][df["sig_ti"].to_numpy(np.int32) + 1, df["j"].to_numpy(np.int32)] / np.maximum(px["ac_ff"][df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)], 1e-6) - 1.0
        sr = df["seal_ratio"].to_numpy(np.float64)
        fsh = df["first_seal_hhmm"].to_numpy(np.float64)
        roc = df["reopen_cnt"].to_numpy(np.float64)
        dm20 = df["dist_ma20"].fillna(0).to_numpy(np.float64)
        dm60 = df["dist_ma60"].fillna(0).to_numpy(np.float64)

        return [
            ("rfmv_small_vs_mid", "Size_Float", "rfmv<=15", rf <= 15.0, "rfmv>=40", rf >= 40.0),
            ("rfmv_micro_vs_sweet", "Size_Float", "rfmv<=8", rf <= 8.0, "rfmv_15_45", (rf >= 15.0) & (rf <= 45.0)),
            ("lock_top10_high_vs_low", "Chip_Lock", "lock>=55%", lk >= 55.0, "lock<30%", (lk >= 0) & (lk < 30.0)),
            ("fund_zero_vs_inst", "Inst_Hold", "fund_pit==0", fc == 0, "fund_pit>=10", fc >= 10),
            ("fund_low15_vs_hi", "Inst_Hold", "fund_pit_1_9", (fc >= 1) & (fc <= 9), "fund_pit>=20", fc >= 20),
            ("top50pm_any_vs_0", "Inst_Hold", "pm50>=1", pm >= 1, "pm50==0", pm == 0),
            ("amt_top_rk_vs_low", "Liquidity", "amt_rk>=0.90", rk_am >= 0.90, "amt_rk<0.70", rk_am < 0.70),
            ("amt_yi_10_50_vs_lt3", "Liquidity", "amt_10_50yi", (am >= 10.0) & (am <= 50.0), "amt<3yi", am < 3.0),
            ("real_turn_hi_vs_lo", "Turnover", "rturn>=35%", rt >= 35.0, "rturn<15%", rt < 15.0),
            ("real_turn_mid_vs_ext", "Turnover", "rturn_15_35%", (rt >= 15.0) & (rt < 35.0), "rturn>=50%", rt >= 50.0),
            ("amt_surge_vs_fade", "Volume", "vol_ratio>=2.5", avr >= 2.5, "vol_ratio<1.2", avr < 1.2),
            ("clean_base_120d", "Base_Pos", "r120<20%&dd120<-15%", (r120 < 0.20) & (dd120 < -0.15), "r120>=60%", r120 >= 0.60),
            ("clean_base_60d", "Base_Pos", "r60<15%", r60 < 0.15, "r60>=60%", r60 >= 0.60),
            ("dist_ma60_low_vs_hi", "Base_Pos", "dm60<=35%", dm60 <= 0.35, "dm60>=80%", dm60 >= 0.80),
            ("lhb_inst_net_pos_vs_neg", "LHB_Flow", "inst_net>0", lhb & (inst > 0.05), "inst_net<0", lhb & (inst < -0.05)),
            ("lhb_youzi_pos_vs_neg", "LHB_Flow", "youzi_net>0.2", lhb & (yz > 0.20), "youzi_net<-0.2", lhb & (yz < -0.20)),
            ("lhb_lasa_low_vs_high", "LHB_Retail", "lasa<=18%", lhb & np.isfinite(lasa) & (lasa <= 18.0), "lasa>=35%", lhb & np.isfinite(lasa) & (lasa >= 35.0)),
            ("seal_early_vs_late", "ZT_Micro", "seal<=1030", np.isfinite(fsh) & (fsh <= 1030), "seal>=1400", np.isfinite(fsh) & (fsh >= 1400)),
            ("seal_clean_0reopen_vs_multi", "ZT_Micro", "reopen==0", np.isfinite(roc) & (roc == 0), "reopen>=2", np.isfinite(roc) & (roc >= 2)),
            ("seal_ratio_hi_vs_lo", "ZT_Micro", "seal_ratio>=0.15", np.isfinite(sr) & (sr >= 0.15), "seal_ratio<0.03", np.isfinite(sr) & (sr < 0.03)),
            ("reg_risk_10d_flag", "Regulatory", "reg10==1", reg10, "reg10==0", ~reg10),
            ("tox_90d_flag", "Regulatory", "tox90==1", tox, "tox90==0", ~tox),
            ("reg_abn_notice_10d", "Regulatory", "abn_notice>=1", rt_abn >= 1, "abn_notice==0", rt_abn == 0),
            ("t2_sw2_t4_top_vs_bot", "Mainline_T2", "t2_t4_pct>=0.80", t4_p >= 0.80, "t2_t4_pct<0.40", t4_p < 0.40),
            ("t2_sw2_zt_ge3_vs_0", "Mainline_T2", "sw2_zt>=3", t2_zt >= 3, "sw2_zt==0", t2_zt == 0),
            ("t2_sw2_rel_pos_vs_neg", "Mainline_T2", "sw2_rel>0", t2_rel > 0.005, "sw2_rel<0", t2_rel < -0.005),
            ("margin_elig_yes_vs_no", "Margin", "margin==1", m_el, "margin==0", ~m_el),
            ("board_20cm_vs_10cm", "Board", "20cm", is20, "10cm", ~is20),
            ("t0_open_low_vs_high", "Micro_Open", "t0_open<=+2%", op_ret <= 0.02, "t0_open>=+6%", op_ret >= 0.06),
            ("t0_open_dip_vs_chase", "Micro_Open", "t0_open_[-4%,+1%]", (op_ret >= -0.04) & (op_ret <= 0.01), "t0_open>=+4%", op_ret >= 0.04),
        ]

    base_rows = []
    disc_rows = []

    pools = [
        ("ALL_POOLS_UNION", np.ones(len(pool_df), dtype=bool)),
        ("POOL1_3B_PLUS", pool_df["in_p1"].to_numpy()),
        ("POOL2_WAVE2_PULLBACK", pool_df["in_p2"].to_numpy()),
        ("POOL3_SMALL_VACUUM_BRK", pool_df["in_p3"].to_numpy()),
        ("POOL3_20CM_ONLY", pool_df["in_p3"].to_numpy() & (pool_df["mkt"] == "20cm").to_numpy()),
        ("POOL3_10CM_ONLY", pool_df["in_p3"].to_numpy() & (pool_df["mkt"] != "20cm").to_numpy()),
    ]

    for p_name, pm_all in pools:
        for sp in ["IS_21_23", "VAL_24_25"]:
            m_sp = pm_all & (pool_df["split"].to_numpy() == sp)
            met = eval_subset_metrics(pool_df.loc[m_sp])
            base_rows.append({"pool": p_name, "split": sp, **met})

    print("=== Base Rates across 3 Unbiased Pools (IS 21-23 vs VAL 24-25) ===")
    print(pd.DataFrame(base_rows).to_string(index=False))

    # Run feature discrimination within each of the 3 main pools + union
    for p_name, pm_all in pools[:4]:
        sub = pool_df.loc[pm_all].reset_index(drop=True)
        tests = build_tests(sub)
        sp_arr = sub["split"].to_numpy()
        for feat_id, fam, pos_lbl, pos_m, neg_lbl, neg_m in tests:
            rec: dict[str, Any] = {"pool": p_name, "feature": feat_id, "family": fam, "pos_cond": pos_lbl, "neg_cond": neg_lbl}
            for sp_tag, sp_val in [("IS", "IS_21_23"), ("VAL", "VAL_24_25")]:
                mp_sp = (sp_arr == sp_val) & pos_m
                mn_sp = (sp_arr == sp_val) & neg_m
                ep = eval_subset_metrics(sub.loc[mp_sp])
                en = eval_subset_metrics(sub.loc[mn_sp])
                rec[f"{sp_tag}_pos_n"] = ep["n"]
                rec[f"{sp_tag}_neg_n"] = en["n"]
                rec[f"{sp_tag}_pos_m50"] = ep["m50_pct"]
                rec[f"{sp_tag}_neg_m50"] = en["m50_pct"]
                rec[f"{sp_tag}_m50_spread"] = round(ep["m50_pct"] - en["m50_pct"], 2) if (ep["n"] >= 15 and en["n"] >= 15) else np.nan
                rec[f"{sp_tag}_pos_m100"] = ep["m100_pct"]
                rec[f"{sp_tag}_neg_m100"] = en["m100_pct"]
                rec[f"{sp_tag}_pos_akill"] = ep["akill_pct"]
                rec[f"{sp_tag}_neg_akill"] = en["akill_pct"]
                rec[f"{sp_tag}_akill_diff"] = round(ep["akill_pct"] - en["akill_pct"], 2) if (ep["n"] >= 15 and en["n"] >= 15) else np.nan
                rec[f"{sp_tag}_pos_ew10"] = ep["ew_10d"]
                rec[f"{sp_tag}_neg_ew10"] = en["ew_10d"]
                rec[f"{sp_tag}_ew10_spread"] = round(ep["ew_10d"] - en["ew_10d"], 2) if (ep["n"] >= 15 and en["n"] >= 15) else np.nan
                rec[f"{sp_tag}_pos_ew20"] = ep["ew_20d"]
                rec[f"{sp_tag}_ew20_spread"] = round(ep["ew_20d"] - en["ew_20d"], 2) if (ep["n"] >= 15 and en["n"] >= 15) else np.nan
            # Consistency score across IS and VAL
            is_s = rec["IS_ew10_spread"]
            vl_s = rec["VAL_ew10_spread"]
            is_m = rec["IS_m50_spread"]
            vl_m = rec["VAL_m50_spread"]
            if np.isfinite(is_s) and np.isfinite(vl_s):
                rec["same_sign_ew10"] = (is_s > 0 and vl_s > 0) or (is_s < 0 and vl_s < 0)
                rec["min_abs_ew10_spread"] = round(min(abs(is_s), abs(vl_s)) * (1 if is_s > 0 else -1), 2) if rec["same_sign_ew10"] else 0.0
                rec["both_pos_ew10"] = (is_s > 0 and vl_s > 0)
                rec["both_pos_m50"] = (np.isfinite(is_m) and np.isfinite(vl_m) and is_m > 0 and vl_m > 0)
            else:
                rec["same_sign_ew10"] = False
                rec["min_abs_ew10_spread"] = 0.0
                rec["both_pos_ew10"] = False
                rec["both_pos_m50"] = False
            disc_rows.append(rec)

    disc_df = pd.DataFrame(disc_rows)
    base_df = pd.DataFrame(base_rows)
    disc_path = OUT_DIR / "true_vs_fake_monster_discrimination.csv"
    base_path = OUT_DIR / "unbiased_pool_baserates.csv"
    disc_df.to_csv(disc_path, index=False, encoding="utf-8-sig")
    base_df.to_csv(base_path, index=False, encoding="utf-8-sig")

    # Composite multi-factor probes inside each pool (check if any strict-PIT combination achieves positive EW net@80bps in BOTH IS & VAL)
    op_all = px["ao"][pool_df["sig_ti"].to_numpy(np.int32) + 1, pool_df["j"].to_numpy(np.int32)] / np.maximum(
        px["ac_ff"][pool_df["sig_ti"].to_numpy(np.int32), pool_df["j"].to_numpy(np.int32)], 1e-6
    ) - 1.0
    lhb_ok = pool_df["lhb_listed"].fillna(False).to_numpy(bool)
    lasa_v = pool_df["lhb_lasa_buy_pct"].to_numpy(np.float64)
    inst_v = pool_df["lhb_inst_net_yi"].fillna(0).to_numpy(np.float64)
    comp_defs = [
        ("P1_t2top_lasa_le18", pool_df["in_p1"].to_numpy() & (pool_df["t2_t4_pct"].fillna(0) >= 0.80) & (~lhb_ok | (np.nan_to_num(lasa_v, nan=0.0) <= 18.0))),
        ("P1_t2top_margin_rturn15_35", pool_df["in_p1"].to_numpy() & (pool_df["t2_t4_pct"].fillna(0) >= 0.80) & pool_df["margin_elig"].fillna(False).to_numpy(bool) & pool_df["real_turn"].between(12.0, 38.0).to_numpy()),
        ("P2_cleanbase60_rturn15_35", pool_df["in_p2"].to_numpy() & (pool_df["ret_60d"].fillna(0) < 0.25) & pool_df["real_turn"].between(10.0, 32.0).to_numpy() & (op_all <= 0.02)),
        ("P2_pm50_or_inst_rturn15_35", pool_df["in_p2"].to_numpy() & ((pool_df["top50_pm_cnt"].fillna(0) >= 1) | (lhb_ok & (inst_v > 0.05))) & pool_df["real_turn"].between(10.0, 32.0).to_numpy() & (op_all <= 0.02)),
        ("P2_t0dip_rturn15_35_notox", pool_df["in_p2"].to_numpy() & (pool_df["tox_90d"].fillna(0) == 0) & pool_df["real_turn"].between(12.0, 30.0).to_numpy() & (op_all >= -0.04) & (op_all <= 0.01) & (pool_df["dist_ma60"].fillna(0) <= 0.45)),
        ("P3_pm50_or_inst_rturn15_35", pool_df["in_p3"].to_numpy() & ((pool_df["top50_pm_cnt"].fillna(0) >= 1) | (lhb_ok & (inst_v > 0.05))) & pool_df["real_turn"].between(12.0, 35.0).to_numpy() & (op_all <= 0.03)),
        ("P3_20cm_cleanbase_vol2_lasa", pool_df["in_p3"].to_numpy() & (pool_df["mkt"] == "20cm").to_numpy() & (pool_df["amt_vol_ratio"] >= 2.0).to_numpy() & (pool_df["ret_60d"].fillna(0) < 0.35) & (~lhb_ok | (np.nan_to_num(lasa_v, nan=0.0) <= 18.0)) & (op_all <= 0.03)),
    ]
    comp_rows = []
    for cname, cm in comp_defs:
        rec_c: dict[str, Any] = {"probe": cname}
        for sp_tag, sp_val in [("IS", "IS_21_23"), ("VAL", "VAL_24_25")]:
            ep = eval_subset_metrics(pool_df.loc[cm & (pool_df["split"].to_numpy() == sp_val)])
            for k, v in ep.items():
                rec_c[f"{sp_tag}_{k}"] = v
        comp_rows.append(rec_c)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "composite_monster_probes.csv", index=False, encoding="utf-8-sig")
    print("\n=== Composite Multi-Factor Probes (IS vs VAL) ===")
    print(comp_df.to_string(index=False))

    print("\n=== Top Genuine IS+VAL Consistent Discriminators (UNION & POOLS, sorted by min_ew10_spread) ===")
    good = disc_df[disc_df["same_sign_ew10"] & (disc_df["min_abs_ew10_spread"].abs() > 0.3)].sort_values("min_abs_ew10_spread", ascending=False)
    show_c = ["pool","feature","pos_cond","IS_pos_ew10","IS_ew10_spread","VAL_pos_ew10","VAL_ew10_spread","IS_m50_spread","VAL_m50_spread","IS_akill_diff","VAL_akill_diff"]
    print(good[show_c].head(30).to_string(index=False))
    print("\n=== Bottom / Flip / Survivorship Illusion Candidates ===")
    bad = disc_df[disc_df["pool"] == "ALL_POOLS_UNION"].sort_values("VAL_pos_ew10")
    print(bad[show_c].head(15).to_string(index=False))
    print(f"\nSaved -> {disc_path} & {base_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
