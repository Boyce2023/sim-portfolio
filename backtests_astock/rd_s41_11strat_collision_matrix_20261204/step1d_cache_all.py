#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_cache_all.py — Build and cache unified independent datasets for all 11 S4.1 strategies."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent
for p in (CUR, SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204", SIM / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import dual_core_temp_radar as dctr  # noqa: E402
import step1_extract_data as s1a  # noqa: E402
import step1b_extract_tier0 as s1b  # noqa: E402
import step1c_extract_duli20cm as s1c  # noqa: E402


def main() -> None:
    assets = ydl.load_all_assets()
    df30_9, df80_9 = s1a.extract_9_permanent(assets)

    tbl = pq.read_table(dctr.FEATURE_PARQ, columns=dctr.NEEDED_COLS, filters=[("date", ">=", "2025-12-01"), ("date", "<=", "2026-12-04")])
    df_t1 = tbl.to_pandas()
    idx_maps = dctr._load_indices()
    resets_map = dctr._load_severe_resets("2026-12-04")
    lhb_1d = dctr._load_lhb_1d_detail("2026-12-04")
    _, res_status, _, df_t2, t2_cal = dctr._load_table2_bundle("2026-12-04", idx_maps)

    df_5b = s1b.extract_5ban_2026(df_t1, "2026-12-04", idx_maps, resets_map)
    df_d20 = s1c.extract_duli20cm_2026(df_t1, "2026-12-04", lhb_1d, df_t2, t2_cal, res_status)

    bundle = {"df30_9": df30_9, "df80_9": df80_9, "df_5b": df_5b, "df_d20": df_d20}
    with open(CUR / "_cache/s41_11strat_datasets.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print("9-permanent counts (2025-02-13..2026-12-03):")
    sub = df30_9[df30_9["buy_date"] >= "2025-02-13"]
    print(sub.groupby(["sid", "is_untrig"]).size())
    print("\n5-board post-2026-07-01:", len(df_5b[df_5b["buy_date"] >= "2026-07-01"]),
          "SZ_avoid_sw:", int(df_5b[df_5b["buy_date"] >= "2026-07-01"]["actionable_sz_avoid_sw"].sum()),
          "All10_avoid_sw:", int(df_5b[df_5b["buy_date"] >= "2026-07-01"]["actionable_all10_avoid_sw"].sum()))
    print("duli20cm post-2026-07-01:", len(df_d20[df_d20["buy_date"] >= "2026-07-01"]),
          "L6b ON:", int(df_d20[df_d20["buy_date"] >= "2026-07-01"]["l6b_switch_on"].sum()))


if __name__ == "__main__":
    main()
