#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03b_m5b_dev_deep.py — Focused DEV (IS+VAL) plateau + VAULT unbox for M5b combinations."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _v3_common as vc  # noqa: E402
import _v3_loader as vl  # noqa: E402
import _common_26h2 as c26  # noqa: E402
from importlib import import_module
m5b_mod = import_module("03_opt_m5b")


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    m_raw = pd.read_parquet(vc.CACHE_DIR / "m5b_mother_pool.parquet")
    stk_map, rst_map = vl.load_stk_and_rst(ctx, set(m_raw["code6"]))

    is_s4 = m_raw["t1_days_since_zt"].isin([1, 2]) & (m_raw["t1_real_turn"] > 35.0) & m_raw["t1_min_abn_space"].between(0.01, 12.0)
    base_core = m_raw["a14_pass"].fillna(False) & (~m_raw["zdjk_ext"]) & (m_raw["t1_amt_20d_max"] >= 20.0) & (~is_s4) & m_raw["t1_days_since_anchor_50m"].between(1, 25) & m_raw["t0_open_ret"].between(-0.03, 0.03)

    cfg_t1c = {"hold_cap": 1, "zt_ride": False, "abn93": False}
    cfg_zt93 = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True}
    cfg_zt93_osl6 = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "dk_open_sl": -0.06}

    all_wins = [("P1a_Pre924", "2021-11-01", "2024-09-23"), ("P1b_924", "2024-09-24", "2024-10-31"),
                ("IS_21_23", "2021-11-01", "2023-12-31"), ("VAL_2024", "2024-01-01", "2024-12-31"),
                ("DEV_21_24", "2021-11-01", "2024-12-31"), ("P2_2025", "2025-01-01", "2025-12-31"),
                ("P3_2026", "2026-01-01", "2026-12-11"), ("P4_26H2", "2026-07-01", "2026-12-11"),
                ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]

    specs = [
        ("BASE_M5b_T1C", base_core & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20), cfg_t1c),
        ("OPT_M5b_ZT93", base_core & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20), cfg_zt93),
        ("OPT_M5b_Sp2_ZT93", base_core & m_raw["t1_min_abn_space"].between(2.0, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20), cfg_zt93),
        ("OPT_M5b_Sp2_18_ZT93", base_core & m_raw["t1_min_abn_space"].between(2.0, 18.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20), cfg_zt93),
        ("OPT_M5b_VR125_ZT93", base_core & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.25), cfg_zt93),
        ("OPT_M5b_VR130_ZT93", base_core & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.30), cfg_zt93),
        ("OPT_M5b_Sp2_VR130_ZT93", base_core & m_raw["t1_min_abn_space"].between(2.0, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.30), cfg_zt93),
        ("OPT_M5b_Sp2_18_VR130_ZT93", base_core & m_raw["t1_min_abn_space"].between(2.0, 18.0) & (m_raw["t1_vol_ratio_5d"] >= 1.30), cfg_zt93),
        ("OPT_M5b_GE13T_ZT93", base_core & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20) & (m_raw["t1_mkt_t"] >= 1.3), cfg_zt93),
        ("OPT_M5b_ZT93_OSL6", base_core & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20), cfg_zt93_osl6),
    ]
    rows = []
    for nm, mk, cfg in specs:
        tdf = m5b_mod.run_m5b_variant(m_raw[mk], stk_map, rst_map, ctx, cfg)
        rows.extend(m5b_mod.eval_m5b_variant(tdf, cal, c3_ret, nm, "DEEP", all_wins, run_rand_on={"ALL_5Y", "E25_26"}))
    df = pd.DataFrame(rows)
    df.to_csv(vc.CACHE_DIR / "m5b_deep_compare.csv", index=False)
    vcols = ["variant", "slots", "ALL_5Y_exec_n", "ALL_5Y_nav_120x", "P1a_Pre924_nav_120x", "P1b_924_nav_120x", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x", "E25_26_nav_120x", "ALL_5Y_mdd_120%", "ALL_5Y_exTop3_120x", "ALL_5Y_rand200_120_p10"]
    print(df[vcols].to_string(index=False))


if __name__ == "__main__":
    main()
