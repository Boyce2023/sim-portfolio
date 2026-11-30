"""Build causal Wave-8 macro golden-window daily panel for S3 Stage 1."""
from __future__ import annotations

import gc
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from s3_pit_hygiene import (
    CNDB_DIR,
    S2_POLICY_DIR,
    assert_macro_pit_hygiene,
    assert_rss_budget,
)

CORE_MACRO_ALIGN_COLS = [
    "dmp__csi300_close",
    "dmp__chinext_close",
    "dmp__total_amount_yi",
    "dmp__up_ratio",
    "dmp_csi300_ab20",
    "dmp_csi300_ab60",
    "dmp_csi300_bull_20_60",
    "dmp_chinext_ab20",
    "dmp_chinext_ab60",
    "dmp_chinext_bull_20_60",
    "dmp_csi1000_ab20",
    "dmp_csi1000_ab60",
    "dmp_csi1000_bull_20_60",
    "dmp_amt_pct_250d",
    "dmp_amt_pct_750d",
    "p1b__pct_above_ma20",
    "p1b__pct_above_ma60",
    "gw__days_since_hard_rescue",
    "gw__rescue_0_20d",
    "gw__rescue_21_60d",
    "gw__amt250_sweet_30_70",
    "gw__chinext_bull_x_amt_sweet",
    "br__is_beta_on_t1",
    "br__four_gate_count",
    "wp10d__net_waterpool_trading_pct_mcap",
    "wp10d__net_waterpool_trading_pct_mcap_pct_3y",
    "rd029__S2_4Gate_DynExit_w",
    "p2__pos_win_21_60d",
    "p2__tight_win_0_45d",
    "gw_w8_chinext_gt20_gt60",
    "gw_w8_csi300_gt20_gt60",
    "gw_w8_csi1000_gt20_gt60",
    "gw_w8_golden_window",
]


def load_exchange_dates(cutoff_date: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (dates_all >= 2015-01-05, dates_ev >= 2016-01-04) as sorted str arrays."""
    tbl = pq.read_table(CNDB_DIR / "a_daily.parquet", columns=["date"])
    uniq = pd.to_datetime(tbl["date"].unique().to_pandas()).dt.strftime("%Y-%m-%d").tolist()
    del tbl
    gc.collect()
    dates = np.array(sorted(set(uniq)), dtype=object)
    if cutoff_date:
        dates = dates[dates <= cutoff_date]
    dates_all = dates[dates >= "2015-01-05"]
    dates_ev = dates[dates >= "2016-01-04"]
    return dates_all, dates_ev


def build_macro_golden_panel(dates_ev: np.ndarray, cutoff_date: str | None = None, out_path=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build causal daily macro golden panel via build_causal_policy_panel + Wave 8 gates."""
    if str(S2_POLICY_DIR) not in sys.path:
        sys.path.insert(0, str(S2_POLICY_DIR))
    from s2_policy_golden_ablation import build_causal_policy_panel

    res = build_causal_policy_panel(dates_ev, cutoff_date=cutoff_date)
    df = res["df"].copy()
    # Explicit Wave 8 composite causal gates (strictly built from T-1 aligned columns)
    cn_gt20_gt60 = ((df["dmp_chinext_ab20"] > 0.5) & (df["dmp_chinext_ab60"] > 0.5)).astype(np.float32)
    hs_gt20_gt60 = ((df["dmp_csi300_ab20"] > 0.5) & (df["dmp_csi300_ab60"] > 0.5)).astype(np.float32)
    zz_gt20_gt60 = ((df["dmp_csi1000_ab20"] > 0.5) & (df["dmp_csi1000_ab60"] > 0.5)).astype(np.float32)
    df["gw_w8_chinext_gt20_gt60"] = cn_gt20_gt60
    df["gw_w8_csi300_gt20_gt60"] = hs_gt20_gt60
    df["gw_w8_csi1000_gt20_gt60"] = zz_gt20_gt60
    df["gw_w8_golden_window"] = (
        (cn_gt20_gt60 > 0.5)
        & (df["gw__amt250_sweet_30_70"] > 0.5)
        & ((df["gw__rescue_21_60d"] > 0.5) | (df["gw__rescue_10_60d"] > 0.5) | (df["br__four_gate_count"] >= 2.0))
    ).astype(np.float32)

    # Cast all columns to float32 cleanly
    for col in df.columns:
        if df[col].dtype != np.float32:
            df[col] = df[col].astype(np.float32)

    audit = assert_macro_pit_hygiene(df, cutoff_date)
    audit["source_audit"] = res.get("audit", {})

    if out_path is not None:
        df_out = df.reset_index()
        df_out.to_parquet(out_path, index=False, compression="zstd", compression_level=3)
        del df_out
        gc.collect()

    align_cols = [c for c in CORE_MACRO_ALIGN_COLS if c in df.columns]
    df_align = df[align_cols].copy()
    del df, res
    gc.collect()
    assert_rss_budget(tag="macro_panel")
    return df_align, align_cols, audit


def main() -> None:
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(description="Build causal S3 macro golden-window daily panel.")
    ap.add_argument("--cutoff-date", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, dates_ev = load_exchange_dates(args.cutoff_date)
    macro_out = args.out_dir / "s3_macro_golden_panel_2016_2026_pit.parquet"
    _, align_cols, audit = build_macro_golden_panel(dates_ev, args.cutoff_date, out_path=macro_out)
    audit["align_cols"] = align_cols
    audit["peak_rss_mb"] = round(assert_rss_budget(tag="macro_cli_done"), 1)
    (args.out_dir / "s3_macro_audit_tmp.json").write_text(json.dumps(audit, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
