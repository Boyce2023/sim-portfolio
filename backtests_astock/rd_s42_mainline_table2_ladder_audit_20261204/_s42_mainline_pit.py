#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s42_mainline_pit.py — Strictly T-1 PIT astock2 Table 2 (SW2) loader & DEV-frozen thresholds."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
TABLE2_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
THEME_MASTER_PQ = DATA_DIR / "local_stock_theme_master.parquet"

FORBIDDEN_FWD = {
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
}
SAFE_COLS = [
    "trade_date", "theme_layer", "theme_name",
    "score_track4_reflex", "score_track2_money",
    "F_big_core_net", "F_big_core_up5",
]
DEV_LO = "2021-11-16"
DEV_HI = "2025-12-31"


class MainlineTable2PIT:
    """Strictly causal T-1 Table 2 (SW2) feature lookup with DEV-frozen market quantiles."""

    def __init__(self) -> None:
        assert not (set(SAFE_COLS) & FORBIDDEN_FWD), "Forbidden fwd_* col in SAFE_COLS!"
        tm = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "sw2"])
        tm["c6"] = tm["code6"].astype(str).str.zfill(6)
        self.c6_to_sw2: dict[str, str] = dict(zip(tm["c6"], tm["sw2"].astype(str)))

        mr = pd.read_parquet(
            TABLE2_PQ,
            columns=SAFE_COLS,
            filters=[("theme_layer", "==", "SW2"), ("trade_date", ">=", "2021-01-01"), ("trade_date", "<=", "2026-12-04")],
        )
        assert not (set(mr.columns) & FORBIDDEN_FWD), "Forbidden fwd_* col loaded!"
        mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
        mr["theme_name"] = mr["theme_name"].astype(str)
        mr["t4_pct"] = mr.groupby("trade_date")["score_track4_reflex"].rank(pct=True)

        self.cal: list[str] = sorted(mr["trade_date"].unique().tolist())
        self.prev_map: dict[str, str] = {self.cal[i]: self.cal[i - 1] for i in range(1, len(self.cal))}

        # Daily market-level aggregates (strictly per trade_date)
        mkt = mr.groupby("trade_date", sort=True).agg(
            mkt_big_core_net=("F_big_core_net", "sum"),
            mkt_big_core_up5=("F_big_core_up5", "sum"),
            top5_t4=("score_track4_reflex", lambda s: float(s.nlargest(5).mean())),
        ).reset_index()

        # Freeze thresholds STRICTLY on DEV (2021-11-16 .. 2025-12-31), NEVER peeking into 2026 OOS
        mkt_dev = mkt[(mkt["trade_date"] >= DEV_LO) & (mkt["trade_date"] <= DEV_HI)]
        self.dev_thresholds: dict[str, float] = {
            "mkt_big_core_net_q67": float(mkt_dev["mkt_big_core_net"].quantile(2.0 / 3.0)),
            "mkt_big_core_net_q80": float(mkt_dev["mkt_big_core_net"].quantile(0.80)),
            "mkt_big_core_up5_q67": float(mkt_dev["mkt_big_core_up5"].quantile(2.0 / 3.0)),
            "mkt_big_core_up5_q80": float(mkt_dev["mkt_big_core_up5"].quantile(0.80)),
            "top5_t4_q33": float(mkt_dev["top5_t4"].quantile(1.0 / 3.0)),
            "dev_days": int(len(mkt_dev)),
            "dev_lo": DEV_LO,
            "dev_hi": DEV_HI,
        }

        self.sw2_lu: dict[tuple[str, str], tuple[float, float, float]] = {
            (r.trade_date, r.theme_name): (
                float(r.score_track4_reflex),
                float(r.score_track2_money),
                float(r.t4_pct),
            )
            for r in mr[["trade_date", "theme_name", "score_track4_reflex", "score_track2_money", "t4_pct"]].itertuples(index=False)
        }
        self.mkt_lu: dict[str, tuple[float, float, float]] = {
            r.trade_date: (float(r.mkt_big_core_net), float(r.mkt_big_core_up5), float(r.top5_t4))
            for r in mkt.itertuples(index=False)
        }

    def attach(self, df: pd.DataFrame, dt_col: str = "dt", c6_col: str = "c6") -> pd.DataFrame:
        """Attach strictly T-1 (sig_dt < buy_dt) Table 2 SW2 & market features."""
        dts = df[dt_col].astype(str).str[:10].tolist()
        c6s = df[c6_col].astype(str).str.zfill(6).tolist()
        n = len(dts)

        sig_dts: list[str] = []
        sw2_list: list[str] = []
        t4_score = np.zeros(n, dtype=np.float64)
        t2_score = np.zeros(n, dtype=np.float64)
        t4_pct = np.full(n, 0.5, dtype=np.float64)
        mkt_net = np.zeros(n, dtype=np.float64)
        mkt_up5 = np.zeros(n, dtype=np.float64)
        top5_t4 = np.zeros(n, dtype=np.float64)

        miss_sw2 = 0
        miss_t2 = 0
        for i, (bd, c6) in enumerate(zip(dts, c6s)):
            sdt = self.prev_map.get(bd, "")
            assert sdt and sdt < bd, f"PIT sig_dt violation for buy_date={bd}: sig_dt={sdt}"
            sig_dts.append(sdt)
            sw2 = self.c6_to_sw2.get(c6, "")
            sw2_list.append(sw2)
            if not sw2:
                miss_sw2 += 1
            rec = self.sw2_lu.get((sdt, sw2))
            if rec is None:
                miss_t2 += 1
            else:
                t4_score[i], t2_score[i], t4_pct[i] = rec
            mrec = self.mkt_lu.get(sdt)
            assert mrec is not None, f"Missing market Table 2 row for sig_dt={sdt}"
            mkt_net[i], mkt_up5[i], top5_t4[i] = mrec

        assert miss_sw2 == 0 and miss_t2 == 0, f"Unmapped Table 2 rows: miss_sw2={miss_sw2}, miss_t2={miss_t2}"
        return pd.DataFrame({
            "sig_dt": sig_dts,
            "sw2": sw2_list,
            "t4_score": t4_score,
            "t2_score": t2_score,
            "t4_pct": t4_pct,
            "mkt_big_core_net": mkt_net,
            "mkt_big_core_up5": mkt_up5,
            "top5_t4": top5_t4,
        }, index=df.index)
