#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_extract_data.py — Extract exact independent datasets for all 11 S4.1 strategies."""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
OUT_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

for p in (YF_DIR, SIM / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _sim_engine as sim  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import dual_core_temp_radar as dctr  # noqa: E402


def extract_9_permanent(assets: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract 9 permanent S4.1 strategies (6 legacy 5Y+25/26, 3 20cm morning 25/26). Zero old 20cm/pry."""
    ra = assets["ra_full"]
    bps_lu = assets["bps_lu"]
    blk30 = ra["vp_v232"]["pools_by_fee"]["030"]
    blk80 = ra["vp_v232"]["pools_by_fee"]["080"]
    active6 = {"3to4", "high", "2to3", "1to2", "4to5", "jiushi"}

    def _build_legacy(blk: dict[str, Any], tf_d: dict[str, Any]) -> pd.DataFrame:
        p6 = blk["pool6"][(blk["pool6"]["buy_date"] <= "2026-11-11") & blk["pool6"]["strategy"].isin(active6)].copy()
        ut = blk["ut_df"][(blk["ut_df"]["buy_date"] <= "2026-11-11") & blk["ut_df"]["strategy"].isin(active6)].copy()
        ep = blk["ep45"][blk["ep45"]["buy_date"] <= "2026-11-11"].copy()
        fg = blk["fangong"][blk["fangong"]["buy_date"] <= "2026-11-11"].copy()
        fg["is_untrig"] = False
        base = pd.concat([p6, ut], ignore_index=True) if not ut.empty else p6.copy()
        base["prio"] = base["tier"].map(sim.S2C_MAP).fillna(999).astype(float)
        base = base[base["prio"] < 999].copy()
        df_pre = pd.concat([base, ep, fg], ignore_index=True)
        df_pre["is_untrig"] = df_pre["is_untrig"].fillna(False).astype(bool)
        df_pre["tie_amt_bps"] = [
            bps_lu.get((str(bd)[:10], str(c6).zfill(6)), 0.0)
            for bd, c6 in zip(df_pre["buy_date"], df_pre["code6"])
        ]
        rows = df_pre.to_dict("records")
        for sk in active6:
            for r in tf_d.get(sk, []):
                bd_s = str(r["buy_date"])[:10]
                if "2026-11-12" <= bd_s <= ydl.OOS_HI:
                    rc = dict(r)
                    rc["tie_amt_bps"] = bps_lu.get((bd_s, str(rc["code6"]).zfill(6)), 0.0)
                    rows.append(rc)
        return pd.DataFrame(rows)

    leg30 = _build_legacy(blk30, assets["tf_base_030"])
    leg80 = _build_legacy(blk80, assets["tf_base_080"])
    strat_map = {
        "high": "s_high", "3to4": "s_3to4", "2to3": "s_2to3",
        "1to2": "s_1to2", "4to5": "s_4to5", "jiushi": "s_fangong",
    }
    for d in (leg30, leg80):
        d["sid"] = d["strategy"].map(strat_map)
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)

    rec124 = ydl.build_20cm_morning_records(
        assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"],
        {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid",
        strat_fn=lambda lg: {
            "L4_V11_DeepOpen": "20cm_l4_v11",
            "L2_Inst": "20cm_l2_inst",
            "L1_LowOpen": "20cm_l1_lowopen",
        }[lg],
    )
    sid_20_map = {
        "L4_V11_DeepOpen": "s_20cm_l4_v11",
        "L2_Inst": "s_20cm_l2_inst",
        "L1_LowOpen": "s_20cm_l1_lowopen",
    }
    m30 = pd.DataFrame(rec124["030"])
    m80 = pd.DataFrame(rec124["080"])
    for d in (m30, m80):
        d["sid"] = d["leg"].map(sid_20_map)
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)

    df30 = pd.concat([leg30, m30], ignore_index=True)
    df80 = pd.concat([leg80, m80], ignore_index=True)
    return df30, df80
