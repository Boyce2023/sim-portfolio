#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_l50_master_panel.py — Build strictly PIT wide-universe L5.0 master panel (2021-01-04..2026-12-02)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
DATA_DIR = ROOT / "sim-portfolio/data"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from l50_data_gate import run_q8_data_gate  # noqa: E402
from l50_px_builder import build_or_load_l50_px, compute_2020_warmed_technicals, compute_exact_outcomes  # noqa: E402
import l50_feature_builders as fb  # noqa: E402

FORBIDDEN_SUBSTRS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def _load_wide_universe_from_sf(px: dict[str, Any], cutoff: str = "2026-12-08") -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Stream stock_flow_chip_pit into (T,N) base matrices and extract ALL wide non-ST ld>=20 abps>=2.0 rows."""
    T, N = int(px["T"]), int(px["N"])
    d2i, c2j = px["d2i"], px["c2m"]
    ht, amt_yi_px, is_st_px = px["ht"], px["amt_yi"], px["is_st"]
    mkt_amt = np.maximum(np.where(ht & (~is_st_px), amt_yi_px, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)

    ret1_m = np.zeros((T, N), dtype=np.float32)
    ret20_m = np.zeros((T, N), dtype=np.float32)
    amt_m = np.zeros((T, N), dtype=np.float32)
    lhb_inst_m = np.zeros((T, N), dtype=np.float32)
    lhb_lasa_m = np.zeros((T, N), dtype=np.float32)

    sf_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "ret", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "amt_yi", "amt_20d_mean",
        "turn_pct", "turn_20d_mean", "lock_top10_pct", "real_free_mcap_yi", "float_mv_yi",
        "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d", "lhb_inst_net_yi", "lhb_lasa_buy_pct", "reg_risk_10d",
    ]
    chunks: list[pd.DataFrame] = []
    n_big_total, n_big_kept = 0, 0
    pf = pq.ParquetFile(STOCK_PQ)
    for rg_i in range(pf.num_row_groups):
        b = pf.read_row_group(rg_i, columns=sf_cols, use_threads=False).to_pandas()
        b["ds"] = b["date"].astype(str).str[:10]
        b = b[(b["ds"] >= "2021-01-04") & (b["ds"] <= cutoff) & b["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if b.empty:
            continue
        ti = b["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
        c6 = b["code6"].astype(str).str.zfill(6)
        jj = c6.map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        b = b.loc[ok].copy()
        ti, jj = ti[ok], jj[ok]
        b["sig_ti"], b["j"], b["code6"] = ti, jj, c6.to_numpy()[ok]

        r1 = np.nan_to_num(b["ret"].to_numpy(np.float32), nan=0.0)
        r20 = np.nan_to_num(b["ret_20d"].to_numpy(np.float32), nan=0.0)
        am = np.nan_to_num(b["amt_yi"].to_numpy(np.float32), nan=0.0)
        ret1_m[ti, jj], ret20_m[ti, jj], amt_m[ti, jj] = r1, r20, am
        lhb_inst_m[ti, jj] = np.nan_to_num(b["lhb_inst_net_yi"].to_numpy(np.float32), nan=0.0)
        lhb_lasa_m[ti, jj] = np.nan_to_num(b["lhb_lasa_buy_pct"].to_numpy(np.float32), nan=0.0)

        abps = (am / mkt_amt[ti]) * 1e4
        b["abps"] = abps.astype(np.float32)
        is_st_b = b["is_st"].fillna(True).to_numpy(bool)
        ld_b = b["listed_days"].fillna(0).to_numpy(np.float32)
        ht_b = ht[ti, jj]
        big_m = (~is_st_b) & (ld_b >= 20.0) & (abps >= 15.0) & ht_b
        n_big_total += int(big_m.sum())
        keep = (~is_st_b) & (ld_b >= 20.0) & (abps >= 2.0) & ht_b
        n_big_kept += int((keep & big_m).sum())
        if keep.any():
            chunks.append(b.loc[keep].drop(columns=["date", "mkt", "is_st"]))
        del b
        pa.default_memory_pool().release_unused()
    del pf
    assert n_big_total == n_big_kept, f"Dropped big active stocks: {n_big_total} vs {n_big_kept}"
    df = pd.concat(chunks, ignore_index=True).sort_values(["ds", "code6"], kind="mergesort").reset_index(drop=True)
    del chunks
    gc.collect()
    abps_m = (amt_m / mkt_amt[:, None]) * 1e4
    return df, {"ret1_m": ret1_m, "ret20_m": ret20_m, "amt_m": amt_m, "abps_m": abps_m,
                "lhb_inst_m": lhb_inst_m, "lhb_lasa_m": lhb_lasa_m, "n_big_verified": n_big_kept}

def main() -> None:
    t0 = time.time()
    cutoff = "2026-12-08"
    run_q8_data_gate()
    px = build_or_load_l50_px(cutoff)
    df_u, mats = _load_wide_universe_from_sf(px, cutoff)
    dates = df_u["ds"].to_numpy(object)
    c6s = df_u["code6"].to_numpy(object)
    names = df_u["name"].fillna("").astype(str).to_numpy(object)
    sig_ti = df_u["sig_ti"].to_numpy(np.int32)
    jj = df_u["j"].to_numpy(np.int32)
    ld = df_u["listed_days"].fillna(0).to_numpy(np.float32)

    tech = compute_2020_warmed_technicals(px, sig_ti, jj)
    outc = compute_exact_outcomes(px, sig_ti, jj)
    amt_yi_row = df_u["amt_yi"].fillna(0.0).to_numpy(np.float32)
    amt20_row = np.maximum(df_u["amt_20d_mean"].fillna(0.05).to_numpy(np.float32), 0.05)
    lock_p = np.clip(df_u["lock_top10_pct"].fillna(0.0).to_numpy(np.float32), 0.0, 92.0)
    rf = df_u["real_free_mcap_yi"].to_numpy(np.float32)
    fm = df_u["float_mv_yi"].to_numpy(np.float32)
    float_mv_row = np.where(np.isfinite(rf) & (rf >= 1.0), rf, np.where(np.isfinite(fm), fm, np.nan)).astype(np.float32)
    real_turn = (df_u["turn_pct"].fillna(0.0).to_numpy(np.float32) / np.maximum(0.08, 1.0 - lock_p / 100.0)).astype(np.float32)
    real_turn_20d = (df_u["turn_20d_mean"].fillna(0.0).to_numpy(np.float32) / np.maximum(0.08, 1.0 - lock_p / 100.0)).astype(np.float32)
    real_turn_ratio = (real_turn / np.maximum(real_turn_20d, 0.5)).astype(np.float32)

    dim4 = fb.build_dim4_smart_money(px, sig_ti, jj, dates, c6s, ld, mats["amt_m"], mats["lhb_inst_m"], mats["lhb_lasa_m"], amt20_row, cutoff)
    dim3, mkt, _ = fb.build_dim3_and_mkt(px, mats["ret1_m"], mats["ret20_m"], mats["abps_m"], sig_ti, jj, c6s, names, dim4["fund_cnt"], cutoff)
    del mats
    gc.collect()

    dim5 = fb.build_dim5_attention(dates, c6s, dim3["sw2"], dim3["sw1"], cutoff)
    r20_row = df_u["ret_20d"].fillna(0.0).to_numpy(np.float32)
    r60_row = df_u["ret_60d"].fillna(0.0).to_numpy(np.float32)
    dim67 = fb.build_dim6_policy_and_dim7_us(px, mkt, sig_ti, c6s, dim3["sw2"], r20_row, r60_row, cutoff)
    dim8 = fb.build_dim8_safety_and_l48(px, dates, c6s, dim3["sw1"], sig_ti, jj, tech["brk_180d"], real_turn_20d, cutoff, is_sanity_1208=False)

    panel_cols: dict[str, Any] = {
        "date": dates, "code6": c6s, "name": names, "sig_ti": sig_ti, "j": jj,
        "ret1": df_u["ret"].fillna(0.0).to_numpy(np.float32), "ret3": tech["ret3"],
        "ret5": df_u["ret_5d"].fillna(0.0).to_numpy(np.float32), "ret10": df_u["ret_10d"].fillna(0.0).to_numpy(np.float32),
        "ret20": r20_row, "ret60": r60_row,
        "pos60": tech["pos60"], "dd20": df_u["dd_from_20d_high"].fillna(0.0).to_numpy(np.float32),
        "dd60": tech["dd60"], "dd120": tech["dd120"], "brk_180d": tech["brk_180d"],
        "dist_ma5": df_u["dist_ma5"].fillna(0.0).to_numpy(np.float32),
        "dist_ma20": df_u["dist_ma20"].fillna(0.0).to_numpy(np.float32),
        "dist_ma60": df_u["dist_ma60"].fillna(0.0).to_numpy(np.float32),
        "ma_bull": tech["ma_bull"], "ma20_gt_ma60": tech["ma20_gt_ma60"], "hr30": tech["hr30"],
        "amp20": tech["amp20"], "clv": tech["clv"], "upper_shadow": tech["upper_shadow"],
        "is_20cm": (px["board_id"][jj] >= 2).astype(np.int8),
        "is_zt": df_u["is_zt"].fillna(0).to_numpy(np.int8), "zt_cnt_20d": df_u["zt_cnt_20d"].fillna(0).to_numpy(np.float32),
        "zt_cnt_60d": df_u["zt_cnt_60d"].fillna(0).to_numpy(np.float32), "streak": df_u["streak"].fillna(0).to_numpy(np.float32),
        "days_since_prev_zt": tech["days_since_prev_zt"], "listed_days": ld,
        "amt_yi": amt_yi_row, "abps": df_u["abps"].to_numpy(np.float32),
        "amt_vs_ma20": tech["amt_vs_ma20"], "amt_vs_ma5": tech["amt_vs_ma5"],
        "real_turn": real_turn, "real_turn_20d": real_turn_20d, "real_turn_ratio": real_turn_ratio, "float_mv_yi": float_mv_row,
        **dim3, **dim4, **dim5, **dim67,
        "is_yizi": df_u["is_yizi"].fillna(0).to_numpy(np.int8),
        "reg_risk_10d": df_u["reg_risk_10d"].fillna(0).to_numpy(np.int8),
        "climax_mine": tech["climax_mine"], **dim8, **outc,
    }
    del df_u, tech, outc, dim3, dim4, dim5, dim67, dim8, mkt
    gc.collect()
    master_df = pd.DataFrame(panel_cols)
    del panel_cols
    bad = [c for c in master_df.columns if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)]
    assert not bad, f"FORBIDDEN VALUATION/QOQ COLS: {bad}"
    assert "yfinance" not in sys.modules, "D12 VIOLATION"

    main_df = master_df[master_df["date"] <= "2026-12-02"].reset_index(drop=True)
    san_df = master_df[master_df["date"] > "2026-12-02"].reset_index(drop=True)
    del master_df
    gc.collect()

    main_p = OUT_DIR / "l50_master_panel_2021_2026.parquet"
    san_p = OUT_DIR / "l50_sanity_20261208.parquet"
    main_df.to_parquet(main_p, index=False, compression="zstd")
    san_df.to_parquet(san_p, index=False, compression="zstd")
    print(f"[MasterPanel] main={main_df.shape} ({main_p.stat().st_size/1024/1024:.1f} MB) | sanity={san_df.shape} | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
