#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_a1_tape_identity_5y_pit.py — Build 5Y strictly-PIT youzi/tape identity panel."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["POLARS_MAX_THREADS"] = "2"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import polars as pl

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_ROOT = SIM / "backtests_astock/rd_track_leader_alpha_20261221"
L3_JSON = SIM / "data/mainline_master/l3_core_pools_latest.json"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ELO_PQ = SIM / "data/mainline_master/stock_wave_elo_pit_5y.parquet"
OUT_PQ = OUT_ROOT / "a1_tape_identity_5y_pit.parquet"


def main() -> None:
    t0 = time.time()
    raw = json.loads(L3_JSON.read_text(encoding="utf-8"))
    pool_codes = sorted({str(c).zfill(6) for arr in raw["l1_segments"].values() for it in arr for c in it["codes"]})
    cols = [
        "date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "close", "pre_close",
        "ret", "open_ret", "intraday_ret", "amt_yi", "amt_20d_mean", "turn_pct", "turn_20d_mean",
        "float_mv_yi", "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "is_zt", "is_yizi", "streak",
        "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "lhb_listed", "lhb_inst_net_1d_yi",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "rzjme_yi",
    ]
    lf = (
        pl.scan_parquet(SFC_PQ)
        .select(cols)
        .filter(pl.col("code6").is_in(pool_codes))
        .rename({"date": "trade_date"})
        .with_columns(pl.col("trade_date").str.slice(0, 10))
        .sort(["code6", "trade_date"])
        .with_columns([
            (pl.col("mkt") == "20cm").alias("is_20cm"),
            pl.when(pl.col("amt_20d_mean") > 0).then(pl.col("amt_yi") / pl.col("amt_20d_mean")).otherwise(None).alias("vr20"),
            pl.col("amt_yi").rolling_mean(5, min_samples=1).over("code6").alias("amt_5d_mean"),
            pl.col("turn_pct").rolling_mean(5, min_samples=1).over("code6").alias("turn_5d_mean"),
            pl.col("is_zt").cast(pl.Int32).fill_null(0).rolling_sum(120, min_samples=1).over("code6").alias("zt_cnt_120d"),
            pl.col("is_zt").cast(pl.Int32).fill_null(0).rolling_sum(250, min_samples=1).over("code6").alias("zt_cnt_250d"),
            pl.col("streak").cast(pl.Int32).fill_null(0).rolling_max(60, min_samples=1).over("code6").alias("max_streak_60d"),
            pl.col("streak").cast(pl.Int32).fill_null(0).rolling_max(120, min_samples=1).over("code6").alias("max_streak_120d"),
            pl.col("streak").cast(pl.Int32).fill_null(0).rolling_max(250, min_samples=1).over("code6").alias("max_streak_250d"),
            pl.col("lhb_youzi_net_yi").fill_null(0.0).rolling_sum(5, min_samples=1).over("code6").alias("lhb_yz_5d_yi"),
            pl.col("lhb_inst_net_1d_yi").fill_null(0.0).rolling_sum(5, min_samples=1).over("code6").alias("lhb_inst_5d_yi"),
            pl.col("rzjme_yi").fill_null(0.0).rolling_sum(5, min_samples=1).over("code6").alias("rzjme_5d_yi"),
            (1.0 + pl.col("dd_from_20d_high")).alias("pos20"),
            pl.col("ret").shift(1).over("code6").alias("_prev_ret"),
        ])
        .with_columns([
            pl.when(pl.col("amt_20d_mean") > 0).then(pl.col("amt_5d_mean") / pl.col("amt_20d_mean")).otherwise(None).alias("vr_5d"),
            (pl.col("intraday_ret").fill_null(0.0) * pl.col("vr20").fill_null(0.0).clip(0.0, 10.0)).rolling_sum(5, min_samples=1).over("code6").alias("rush_5d"),
            ((pl.col("ret") >= 0.045) & (pl.col("vr20") >= 1.5) & (pl.col("_prev_ret") <= -0.015)).fill_null(False).alias("repack_t0"),
            (pl.col("float_mv_yi").rank(method="average").over("trade_date") / pl.col("float_mv_yi").count().over("trade_date")).alias("mcap_pct_daily"),
        ])
        .with_columns([
            ((pl.col("float_mv_yi") < 25.0) | (pl.col("mcap_pct_daily") < 0.20)).fill_null(False).alias("is_microcap_pit"),
            ((pl.col("float_mv_yi") > 300.0) | (pl.col("mcap_pct_daily") > 0.80)).fill_null(False).alias("is_megacap_pit"),
            pl.col("trade_date").str.to_date("%Y-%m-%d").alias("_dt"),
        ])
        .drop("_prev_ret")
    )
    df = lf.collect()

    elo = (
        pl.read_parquet(ELO_PQ, columns=["as_of_date", "code6", "raw_elo", "wave_elo_score", "lead_cnt", "wave_elo_pct_in_l2"])
        .filter(pl.col("code6").is_in(pool_codes))
        .with_columns(pl.col("as_of_date").cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d").alias("_dt"))
        .sort(["code6", "_dt", "wave_elo_score"], descending=[False, False, True])
        .unique(subset=["code6", "_dt"], keep="first")
        .rename({"lead_cnt": "wave_lead_cnt"})
        .drop("as_of_date")
    )
    df = df.sort(["code6", "_dt"]).join_asof(elo, on="_dt", by="code6", strategy="backward").drop("_dt")
    df = df.sort(["trade_date", "code6"])
    df.write_parquet(OUT_PQ, compression="zstd")
    print(f"[Step 1] Wrote {OUT_PQ} rows={len(df)} cols={len(df.columns)} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
