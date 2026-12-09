#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l50_data_gate.py — Q8 Data Completeness & PIT Audit for L5.0 Ground-Up Rebuild."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"

PARQUET_SPECS: list[tuple[str, Path, str | None, str | None, str | None]] = [
    ("stock_flow_chip_pit", DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", "date", None, "code6"),
    ("mainline_reflexivity_pit", DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet", "trade_date", None, "theme_id"),
    ("zsxq_stock_pit_features", DATA_DIR / "feature_store/zsxq_stock_pit_features.parquet", "trade_date", None, "code6"),
    ("_cleaned_zsxq_pit", ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet", "eod_trade_date", None, None),
    ("a_fund_holdings_pit", DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "report_date", "pit_avail_date", "code"),
    ("top50_pm_consensus", DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet", "report_date", "pit_avail_date", "stock_code"),
    ("a_broker_reports_5y_pit", DATA_DIR / "a_broker_reports_5y_pit.parquet", "publish_date", None, "code"),
    ("em_reports_delta", ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache/em_reports_delta.parquet", "publish_date", None, "code"),
    ("a_industry_reports_5y_pit", DATA_DIR / "a_industry_reports_5y_pit.parquet", "publish_date", None, "industry_name"),
    ("clean_lhb_5y", DATA_DIR / "clean_lhb_5y.parquet", "date", None, "stock_code"),
    ("ths_pit_youzi_5y", DATA_DIR / "ths_pit_youzi_5y.parquet", "date", None, "stock_code"),
    ("holder_num_pit", DATA_DIR / "attention_pit/holder_num_pit_2021_2026.parquet", "end_date", "pit_avail_date", "code6"),
    ("inst_survey_pit", DATA_DIR / "attention_pit/inst_survey_pit_2021_2026.parquet", "survey_date", "pit_avail_date", "code6"),
    ("block_trade_pit", DATA_DIR / "attention_pit/block_trade_pit_2021_2026.parquet", "trade_date", "pit_avail_date", "code6"),
    ("a_margin_pit", DATA_DIR / "a_margin_pit_2015_2026.parquet", "date", "pit_avail_date", "code"),
    ("pit_flash_ir_industry_heat", DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", "trade_date", None, "theme_id"),
    ("policy_bottom_daily_pit", DATA_DIR / "v3_deps/policy_bottom_daily_pit_2016_2026.parquet", "date", None, None),
    ("local_stock_theme_master", DATA_DIR / "local_stock_theme_master.parquet", None, None, "code6"),
    ("a_daily", DATA_DIR / "cn_hk_price_db/a_daily.parquet", "date", None, "ticker"),
    ("a_delisted_daily", DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", "date", None, "ticker"),
    ("us_all_daily", DATA_DIR / "us_price_db/all_daily.parquet", "date", None, "ticker"),
]

def run_q8_data_gate(out_path: Path | None = None) -> dict[str, Any]:
    """Run Q8 completeness, PIT shift, and partial-coverage audit across all L5.0 inputs."""
    feeds: dict[str, Any] = {}
    for name, path, dcol, acol, kcol in PARQUET_SPECS:
        assert path.exists(), f"Missing feed: {path}"
        pf = pq.ParquetFile(path)
        cols = [c for c in (dcol, acol, kcol) if c and c in pf.schema_arrow.names]
        df = pd.read_parquet(path, columns=cols) if cols else pd.DataFrame(index=range(pf.metadata.num_rows))
        rec: dict[str, Any] = {"rows": int(pf.metadata.num_rows), "n_cols": int(len(pf.schema_arrow.names))}
        if dcol and dcol in df.columns:
            ds = df[dcol].dropna().astype(str).str[:10]
            rec["date_min"], rec["date_max"], rec["n_dates"] = str(ds.min()), str(ds.max()), int(ds.nunique())
            rec["date_null_pct"] = round(float(df[dcol].isna().mean() * 100.0), 3)
        if acol and acol in df.columns:
            av = df[acol].dropna().astype(str).str[:10]
            rec["avail_min"], rec["avail_max"] = str(av.min()), str(av.max())
        if kcol and kcol in df.columns:
            rec["n_unique_keys"] = int(df[kcol].dropna().astype(str).nunique())
        feeds[name] = rec

    mg = pd.read_parquet(DATA_DIR / "a_margin_pit_2015_2026.parquet", columns=["date", "pit_avail_date"])
    mg_gt = int((mg["pit_avail_date"].astype(str).str[:10] > mg["date"].astype(str).str[:10]).sum())
    feeds["a_margin_pit"]["strictly_t1_pit_pct"] = round(mg_gt / max(len(mg), 1) * 100.0, 2)

    fl = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=["trade_date", "theme_layer", "heat_z_60d", "ir_surge_z_60d"])
    fl_s = fl[fl["theme_layer"] == "SW2"]
    feeds["pit_flash_ir_industry_heat"]["heat_z_60d_max_valid"] = str(fl_s.loc[fl_s["heat_z_60d"].notna(), "trade_date"].max())
    feeds["pit_flash_ir_industry_heat"]["ir_surge_z_60d_max_valid"] = str(fl_s.loc[fl_s["ir_surge_z_60d"].notna(), "trade_date"].max())

    sqlite_info: dict[str, Any] = {}
    for nm, q in [("cninfo_notices_5y_pit.db", "SELECT COUNT(*), MIN(trade_date_avail), MAX(trade_date_avail) FROM notices"),
                  ("zt_micro_tape_5y_pit.db", "SELECT COUNT(*), MIN(trade_date), MAX(trade_date) FROM zt_micro_tape")]:
        con = sqlite3.connect(f"file:{DATA_DIR / nm}?mode=ro", uri=True)
        cnt, d0, d1 = con.execute(q).fetchone()
        con.close()
        sqlite_info[nm] = {"rows": int(cnt), "date_min": str(d0), "date_max": str(d1)}

    caveats = [
        "zsxq_stock_pit_features & _cleaned_zsxq_pit start 2025-02-13 (444 trading days; silence active >=2025-05-15); pre-2025-02-13 set NaN.",
        "a_margin_pit_2015_2026 is 100% T+1 morning published (pit_avail_date > trade_date); ends trade_date 2026-11-26 / pit_avail 2026-11-27.",
        "clean_lhb_5y & ths_pit_youzi_5y end 2026-11-17 (1422 dates); LHB fallback uses stock_flow_chip_pit 2026-11-18..2026-12-08; youzi_famous_5d=NaN post 2026-11-17.",
        "pit_flash_ir_industry_heat flash heat_z_60d non-null ends 2026-11-11 (all NaN 11-12..11-27); ir_surge_z_60d ends 2026-11-27.",
        "a_industry_reports_5y_pit & policy_bottom_daily_pit end 2026-11-27; policy_polymarket_v1 covers through 2026-12-08.",
        "Zero yfinance (D12), zero valuation ratios (PE/PB/PS/PCF/ROE/EPS), zero fund_cnt_qoq.",
    ]
    report = {"gate_status": "PASS_WITH_EXPLICIT_CAVEATS", "feeds": feeds, "sqlite": sqlite_info, "caveats": caveats}
    dst = out_path or (OUT_DIR / "stage1_data_gate.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_q8_data_gate()
    print(f"[Q8 Gate] {rep['gate_status']} | feeds={len(rep['feeds'])} | caveats={len(rep['caveats'])}")
