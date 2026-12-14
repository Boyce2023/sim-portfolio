#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_y1_y2_panel.py — Build 5Y strict-PIT candidate panel for Y1 (Ice-Break) & Y2 (Old-Dragon Kawei)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

W1_DIR = Path(__file__).resolve().parent
if str(W1_DIR) not in sys.path:
    sys.path.insert(0, str(W1_DIR))
import _w1_common as w1c  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _jw_assembler as jwa  # noqa: E402


def main() -> None:
    t0 = time.time()
    cal, _, idx_maps = w1c.load_cal_and_hs300()
    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]
    ov_sets = w1c.load_all_overlaps()

    sw_df = pd.read_parquet(w1c.ML_LIVE, columns=["code6", "sw1_2021"])
    sw_df["code6"] = sw_df["code6"].astype(str).str.zfill(6)
    sw_map = dict(zip(sw_df["code6"], sw_df["sw1_2021"].fillna("UNKNOWN")))

    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "is_dt", "streak", "reopen_cnt",
        "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "lhb_lasa_buy_pct", "lhb_youzi_net_yi",
    ]
    df = pq.read_table(w1c.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-08-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)
    df["sw1"] = df["code6"].map(sw_map).fillna("UNKNOWN")

    # Exact Half-Up limit prices
    pc_arr = df["pre_close"].to_numpy(float)
    mkt_arr = df["mkt"].astype(str).to_numpy()
    df["zt_px"] = [w1c.zt_px_half_up(pc, m) for pc, m in zip(pc_arr, mkt_arr)]
    df["dt_px"] = [w1c.dt_px_half_up(pc, m) for pc, m in zip(pc_arr, mkt_arr)]
    df["is_zt_b"] = df["is_zt"].fillna(False).astype(bool) | (df["close"].notna() & df["zt_px"].notna() & (df["close"] >= df["zt_px"] - 1e-6))
    df["is_dt_b"] = df["is_dt"].fillna(False).astype(bool) | (df["close"].notna() & df["dt_px"].notna() & (df["close"] <= df["dt_px"] + 0.011))
    df["open_at_dt"] = df["open"].notna() & df["dt_px"].notna() & (df["open"] <= df["dt_px"] + 0.011)
    df["close_at_dt"] = df["close"].notna() & df["dt_px"].notna() & (df["close"] <= df["dt_px"] + 0.011)
    df["buyable_open"] = (~df["is_st"].fillna(True)) & df["open"].notna() & (df["open"] > 0) & df["zt_px"].notna() & (df["open"] < df["zt_px"] - 1e-6)
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    df["high_ret"] = np.where(df["pre_close"] > 0, df["high"] / df["pre_close"] - 1.0, 0.0)
    df["low_ret"] = np.where(df["pre_close"] > 0, df["low"] / df["pre_close"] - 1.0, 0.0)
    print(f"Loaded SFC {len(df)} rows in {time.time()-t0:.1f}s")

    # Per-stock shift(1) and T-2 streak
    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    chg = (df["code6"] != df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    lz = np.maximum.accumulate(np.where(df["is_zt_b"].values, idx, -1))
    df["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)

    g = df.groupby("code6", sort=False)
    df["max_stk_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["zt_cnt_20d"] = g["is_zt_b"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    df["t2_streak"] = g["streak"].shift(2).fillna(0)

    shift_cols = [
        "date", "is_st", "listed_days", "open", "close", "ret", "open_ret", "high_ret", "low_ret",
        "amt_yi", "real_turn", "is_zt_b", "is_dt_b", "streak", "reopen_cnt", "ds_zt",
        "max_stk_20d", "zt_cnt_20d", "zt_px", "reg_letter_10d", "halt_10d", "zdjk_active",
        "tox_90d", "lhb_lasa_buy_pct", "lhb_youzi_net_yi",
    ]
    for c in shift_cols:
        df[f"t1_{c}"] = g[c].shift(1)

    # Market-wide daily stats (strictly T-1 & T-2, aggregated over non-ST rows)
    consec_cal = df["date"].map(prev_cal) == df["t1_date"]
    nst = (~df["is_st"].fillna(True)) & (~df["t1_is_st"].fillna(True)) & consec_cal
    # Aggregate on T-date first, then shift to T+1 cleanly using calendar
    df_nst = df[~df["is_st"].fillna(True)].copy()
    mkt_t = df_nst.groupby("date").agg(
        mkt_amt_t=("amt_yi", lambda s: float(s.sum() / 10000.0)),
        mkt_adv_pct=("ret", lambda s: float((s > 0).mean() * 100.0)),
        mkt_zt_cnt=("is_zt_b", lambda s: int(s.sum())),
        mkt_dt_cnt=("is_dt_b", lambda s: int(s.sum())),
    )
    ten_nst = df_nst[df_nst["mkt"] != "20cm"]
    mkt_t["max_lb"] = ten_nst.groupby("date")["streak"].max().reindex(mkt_t.index).fillna(0).astype(int)

    # Yesterday's >=2-board stocks today's return (strictly causal at date T)
    lb2_prev = df_nst[consec_cal.loc[df_nst.index] & (df_nst["t1_streak"].fillna(0) >= 2)]
    mkt_t["lb_prem_avg"] = lb2_prev.groupby("date")["ret"].mean().reindex(mkt_t.index)

    mkt_t = mkt_t.sort_index()
    # Map calendar T -> T-1 and T-2 market metrics
    cal_set = [d for d in cal if d in mkt_t.index]
    mkt_c = mkt_t.reindex(cal_set)
    mkt_t1 = mkt_c.shift(1).add_prefix("t1_")
    mkt_t2 = mkt_c[["max_lb", "lb_prem_avg"]].shift(2).add_prefix("t2_")
    mkt_feat = pd.concat([mkt_t1, mkt_t2], axis=1).reset_index().rename(columns={"index": "date"})

    # Old Dragon breakdown event: at T-2, 10cm non-ST stocks with streak == t2_max_lb (>=3)
    df_old = df[nst & (df["mkt"] != "20cm")].merge(mkt_feat[["date", "t2_max_lb"]], on="date", how="left")
    is_old = (df_old["t2_max_lb"] >= 3) & (df_old["t2_streak"] == df_old["t2_max_lb"])
    old_rows = df_old[is_old].copy()
    old_agg = old_rows.groupby("date").agg(
        old_cnt=("code6", "count"),
        t1_old_all_broken=("t1_is_zt_b", lambda s: bool((~s.fillna(False)).all())),
        t1_old_any_dt=("t1_is_dt_b", lambda s: bool(s.fillna(False).any())),
        t1_old_min_ret=("t1_ret", "min"),
        t0_old_max_open=("open_ret", "max"),
        t0_old_min_open=("open_ret", "min"),
        t2_old_sw1_set=("sw1", lambda s: "|".join(sorted(set(s.astype(str))))),
        old_codes_set=("code6", lambda s: "|".join(sorted(set(s.astype(str))))),
    ).reset_index()

    df = df.merge(mkt_feat, on="date", how="left").merge(old_agg, on="date", how="left")
    df["t1_old_all_broken"] = df["t1_old_all_broken"].fillna(False)
    df["same_sw1_old"] = [
        (str(sw) in str(ss).split("|")) if isinstance(ss, str) and str(sw) != "UNKNOWN" else False
        for sw, ss in zip(df["sw1"], df["t2_old_sw1_set"])
    ]
    df["is_self_old"] = [
        (str(c) in str(cs).split("|")) if isinstance(cs, str) else False
        for c, cs in zip(df["code6"], df["old_codes_set"])
    ]

    # Broad Y1 + Y2 candidate filter (2021-11-01..2026-12-11, non-ST, listed>=20, consec_cal)
    base_ok = (
        (df["date"] >= "2021-11-01") & (df["date"] <= "2026-12-11")
        & consec_cal & (~df["is_st"].fillna(True)) & (~df["t1_is_st"].fillna(True))
        & (df["t1_listed_days"].fillna(0) >= 20) & df["buyable_open"]
    )
    y1_ice = (
        (df["t1_mkt_dt_cnt"].fillna(0) >= 15)
        | (df["t1_mkt_adv_pct"].fillna(100) < 30.0)
        | (df["t1_max_lb"].fillna(99) <= 4)
        | (df["t1_lb_prem_avg"].fillna(0) < -0.015)
    )
    y1_cand = (
        base_ok & y1_ice & (df["open_ret"].between(-0.01, 0.065)) & (df["t1_amt_yi"].fillna(0) >= 2.0)
        & (
            (df["t1_streak"].fillna(0) >= 2)
            | (df["t1_ret"].fillna(0) <= -0.025)
            | ((df["t1_high_ret"].fillna(0) >= 0.08) & (~df["t1_is_zt_b"].fillna(False)))
            | (df["t1_ds_zt"].fillna(99) == 1)
        )
    )
    y2_cand = (
        base_ok & df["t1_old_all_broken"] & (~df["is_self_old"])
        & (df["t2_max_lb"].fillna(0) >= 3)
        & (df["t1_is_zt_b"].fillna(False))
        & (df["t1_streak"].fillna(0) >= 1)
        & (df["open_ret"].between(-0.01, 0.065))
    )
    mask_union = y1_cand | y2_cand
    cand = df[mask_union].copy().reset_index(drop=True)
    cand["in_y1_broad"] = y1_cand[mask_union].to_numpy()
    cand["in_y2_broad"] = y2_cand[mask_union].to_numpy()
    print(f"Broad Y1/Y2 candidates: {len(cand)} rows (Y1={cand['in_y1_broad'].sum()}, Y2={cand['in_y2_broad'].sum()}) in {time.time()-t0:.1f}s")

    # Compute exact A1..A4 compliance (T-1) + zdjk_ext
    codes_needed = sorted(cand["code6"].unique().tolist())
    df_sub = df[df["code6"].isin(codes_needed)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sp_map, _ = c26.compute_abn_series_for_codes(df_sub, cal, idx_maps)
    sp_vals = [sp_map.get((d, c), (100.0, 200.0)) for d, c in zip(cand["t1_date"], cand["code6"])]
    cand["t1_sp10"] = [v[0] for v in sp_vals]
    cand["t1_sp30"] = [v[1] for v in sp_vals]
    cand["t1_min_abn_space"] = np.minimum(cand["t1_sp10"], cand["t1_sp30"])
    cand["zdjk_ext"] = [zdjk_fn(r.t1_date, r.date, r.code6) for r in cand.itertuples(index=False)]
    cand["a14_pass"] = (
        (cand["t1_sp10"] > 0.0) & (cand["t1_sp30"] > 18.0)
        & (cand["t1_reg_letter_10d"].fillna(0) == 0) & (cand["t1_halt_10d"].fillna(0) == 0)
        & (~cand["t1_zdjk_active"].fillna(False)) & (~cand["t1_tox_90d"].fillna(False))
        & (~cand["zdjk_ext"])
    )

    # Overlap tags
    pairs = list(zip(cand["date"], cand["code6"]))
    for k, s in ov_sets.items():
        cand[f"ov_{k}"] = [p in s for p in pairs]

    # Save simulation panel & candidate table
    panel_cols = ["date", "code6", "name", "mkt", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "zt_px", "dt_px", "is_zt_b", "is_dt_b", "open_at_dt", "close_at_dt"]
    df_sub[panel_cols].to_parquet(w1c.OUT_DIR / "_cache_panel_sim.parquet", index=False)
    cand.to_parquet(w1c.OUT_DIR / "_cache_y1_y2_pool.parquet", index=False)
    print(f"[01_build_y1_y2_panel DONE in {time.time()-t0:.1f}s] a14={int(cand['a14_pass'].sum())}")


if __name__ == "__main__":
    main()
