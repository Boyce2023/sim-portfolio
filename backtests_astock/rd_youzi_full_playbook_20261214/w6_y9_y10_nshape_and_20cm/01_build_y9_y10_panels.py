#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_y9_y10_panels.py — Build 5Y strict-PIT panels for Y9 (N-shape ZT re-pack) & Y10 (pure 20cm)."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np, pandas as pd, pyarrow.parquet as pq

W6_DIR = Path(__file__).resolve().parent
if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))
import _y9_common as y9c
import _y_common as yc
import _w2c_common as w2c
import _w2c_lhb_abn as wla
import _common_26h2 as c26
import _jw_assembler as jwa


def compute_nshape_features(df: pd.DataFrame) -> None:
    n = len(df)
    code = df["code6"].to_numpy()
    is_zt = df["is_zt_b"].to_numpy(bool)
    stk = df["streak"].fillna(0).to_numpy(np.int32)
    ret = df["ret"].fillna(0.0).to_numpy(float)
    amt = df["amt_yi"].fillna(0.0).to_numpy(float)
    adj_c = df["adj_close"].fillna(0.0).to_numpy(float)

    ds_zt = np.full(n, 999, dtype=np.int32)
    n_gap = np.full(n, 0, dtype=np.int32)
    n_prev_stk = np.full(n, 0, dtype=np.int32)
    n_brk_min_ret = np.full(n, np.nan, dtype=float)
    n_brk_shrink = np.zeros(n, dtype=bool)
    n_brk_peak = np.zeros(n, dtype=bool)

    last_zt_i = -1
    last_zt_stk = 0
    prev_c = ""
    for i in range(n):
        c = code[i]
        if c != prev_c:
            prev_c = c
            last_zt_i = -1
            last_zt_stk = 0
        if last_zt_i >= 0:
            ds_zt[i] = i - last_zt_i
        if is_zt[i] and stk[i] == 1 and last_zt_i >= 0:
            gap = i - 1 - last_zt_i
            if 1 <= gap <= 5 and last_zt_stk >= 2:
                n_gap[i] = gap
                n_prev_stk[i] = last_zt_stk
                n_brk_min_ret[i] = float(np.min(ret[last_zt_i + 1 : i]))
                n_brk_shrink[i] = bool(np.mean(amt[last_zt_i + 1 : i]) <= amt[last_zt_i])
                n_brk_peak[i] = bool(adj_c[i] > adj_c[last_zt_i])
        if is_zt[i]:
            last_zt_i = i
            last_zt_stk = int(stk[i])

    df["ds_zt"] = ds_zt
    df["n_gap"] = n_gap
    df["n_prev_stk"] = n_prev_stk
    df["n_brk_min_ret"] = n_brk_min_ret
    df["n_brk_shrink"] = n_brk_shrink
    df["n_brk_peak"] = n_brk_peak


def main() -> None:
    t0 = time.time()
    cal, idx_maps, _ = w2c.load_cal_and_idx()
    zdjk_fn = jwa.load_joint_base()["zdjk_fn"]
    ov = y9c.load_y9_y10_overlaps()
    eco = pd.read_parquet(y9c.W3R_DIR / "_cache_mkt_eco_pit.parquet")

    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close", "pre_close",
        "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "ret_20d",
        "is_zt", "is_dt", "streak", "reopen_cnt", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    df = pq.read_table(w2c.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-08-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)
    df["is_zt_b"] = df["is_zt"].fillna(False).astype(bool)
    df["is_dt_b"] = df["is_dt"].fillna(False).astype(bool)
    df["high_ret"] = np.where(df["pre_close"] > 0, df["high"] / df["pre_close"] - 1.0, 0.0)
    qual = (~df["is_st"].fillna(True)) & (df["listed_days"].fillna(0) >= 20) & (
        (df["streak"].fillna(0) >= 2) | ((df["mkt"] == "20cm") & (df["is_zt_b"] | ((df["high_ret"] - df["ret"].fillna(0)) >= 0.08)))
    )
    codes = set(df.loc[qual, "code6"].unique())
    df = df[df["code6"].isin(codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    df["zt_px"] = [yc.calc_zt_px(pc, m) for pc, m in zip(df["pre_close"], df["mkt"])]
    df["dt_px"] = [yc.calc_dt_px(pc, m) for pc, m in zip(df["pre_close"], df["mkt"])]
    df["hit_zt_intra"] = df["high"].notna() & df["zt_px"].notna() & (df["high"] >= df["zt_px"] - 1e-4)
    df["open_at_dt"] = df["open"].notna() & df["dt_px"].notna() & (df["open"] <= df["dt_px"] + 0.011)
    df["close_at_dt"] = df["close"].notna() & df["dt_px"].notna() & (df["close"] <= df["dt_px"] + 0.011)
    df["buyable_open"] = (~df["is_st"].fillna(True)) & df["open"].notna() & (df["open"] > 0) & df["zt_px"].notna() & (df["open"] < df["zt_px"] - 1e-6)
    g = df.groupby("code6", sort=False)
    df["amt_5d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["amt_vs_ma5"] = df["amt_yi"] / df["amt_5d_mean"].replace(0, np.nan)
    df["max_stk_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())
    compute_nshape_features(df)

    lhb = wla.build_1d_lhb_features(codes, cal)
    df = df.merge(lhb, on=["date", "code6"], how="left")
    df["lhb_1d_lasa_pct"] = df["lhb_1d_lasa_pct"].fillna(0.0)
    df["yz_anchor_15d"] = df.groupby("code6", sort=False)["is_yz_anchor_30m"].transform(lambda s: s.fillna(False).rolling(15, min_periods=1).sum() > 0)
    sp_map, _ = c26.compute_abn_series_for_codes(df, cal, idx_maps)
    sp_v = [sp_map.get((d, c), (100.0, 200.0)) for d, c in zip(df["date"], df["code6"])]
    df["sp10"], df["sp30"] = [v[0] for v in sp_v], [v[1] for v in sp_v]

    g = df.groupby("code6", sort=False)
    for c in ["date", "is_st", "listed_days", "ret", "high_ret", "amt_yi", "amt_vs_ma5", "real_turn", "is_zt_b", "hit_zt_intra", "streak", "ds_zt", "max_stk_20d", "n_gap", "n_prev_stk", "n_brk_min_ret", "n_brk_shrink", "n_brk_peak", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "lhb_1d_lasa_pct", "yz_anchor_15d", "sp10", "sp30"]:
        df[f"t1_{c}"] = g[c].shift(1)

    pcols = ["date", "code6", "name", "mkt", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "zt_px", "dt_px", "is_zt_b", "is_dt_b", "open_at_dt", "close_at_dt"]
    df[pcols].to_parquet(W6_DIR / "_cache_y9_y10_daily_panel.parquet", index=False)

    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    base_ok = df["date"].between("2021-11-01", "2026-12-11") & (df["date"].map(prev_cal) == df["t1_date"]) & df["buyable_open"] & (~df["t1_is_st"].fillna(True)) & (df["t1_listed_days"].fillna(0) >= 20)

    def finalize(sub_df: pd.DataFrame, out_name: str) -> pd.DataFrame:
        s = sub_df.copy().reset_index(drop=True).merge(eco, on="date", how="left")
        s["zdjk_ext"] = [zdjk_fn(r.t1_date, r.date, r.code6) for r in s.itertuples(index=False)]
        s["a14_pass"] = (s["t1_sp10"] > 0) & (s["t1_sp30"] > 18) & (s["t1_reg_letter_10d"].fillna(0) == 0) & (s["t1_halt_10d"].fillna(0) == 0) & (~s["t1_zdjk_active"].fillna(False)) & (~s["t1_tox_90d"].fillna(False)) & (~s["zdjk_ext"])
        ps = list(zip(s["date"], s["code6"]))
        for k in ("S5.0", "s_1to2", "s_20cm", "duli20cm_full", "R_C1_DeepDip", "Y5", "abn12", "c3_a14", "m5b_a14", "Core30_full", "L5.2"):
            s[f"ov_{k.replace('.', '_')}"] = [p in ov[k] for p in ps]
        opm = {(r.code6, r.date): float(r.open) for r in s.itertuples(index=False)}
        clm = {(r.code6, r.date): float(r.close) for r in s.itertuples(index=False)}
        b5 = w2c.load_verified_5m_bars({(r.code6, r.date) for r in s.itertuples(index=False)}, opm, clm)
        s["has_5m"] = [(r.code6, r.date) in b5 for r in s.itertuples(index=False)]
        s.to_parquet(W6_DIR / out_name, index=False)
        return s

    y9 = finalize(df[base_ok & (df["t1_n_gap"].fillna(0).between(1, 5)) & (df["t1_amt_yi"].fillna(0) >= 3.0) & df["open_ret"].between(-0.07 - 1e-9, 0.08 + 1e-9)], "_cache_y9_panel.parquet")
    y10_trig = (df["t1_hit_zt_intra"].fillna(False) & (~df["t1_is_zt_b"].fillna(False)) & (df["t1_ret"].fillna(0) < 0.02)) | (((df["t1_high_ret"].fillna(0) - df["t1_ret"].fillna(0)) >= 0.08) & (df["t1_ret"].fillna(0) < 0.0)) | (df["t1_ds_zt"].fillna(999).between(1, 5) & (df["t1_ret"].fillna(0) <= -0.025))
    y10 = finalize(df[base_ok & (df["mkt"] == "20cm") & y10_trig & (df["t1_amt_yi"].fillna(0) >= 3.0) & df["open_ret"].between(-0.08 - 1e-9, 0.10 + 1e-9)], "_cache_y10_panel.parquet")
    print(f"[01_build_y9_y10_panels DONE in {time.time()-t0:.1f}s] y9={len(y9)} (has5m={int(y9['has_5m'].sum())}), y10={len(y10)} (has5m={int(y10['has_5m'].sum())})")

if __name__ == "__main__":
    main()
