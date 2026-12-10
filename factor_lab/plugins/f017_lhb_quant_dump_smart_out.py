#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f017_lhb_quant_dump_smart_out.py — F017: T-1 LHB Quant/Smart-Money Net Outflow (Defense KOL Reverse-Audit)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F017",
    "name": "昨龙虎榜量化砸盘出逃与主力净流出(防守专才LHB拆解)",
    "date": "2026-12-10",
    "hypothesis": "防守专才抓大跌票时T-1龙虎榜量化净买与机构净买显著转负，检验T-1量化大幅净卖出(<=-0.25亿)或机构+游资+量化三路合计净流出(<=-0.5亿)作为短线反向扣分/否决信号的有效性",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["lhb_quant_net_yi", "lhb_inst_net_yi", "lhb_youzi_net_yi"],
    "factor_cols": ["t1_quant_net", "t1_quant_dump", "t1_smart_out"],
    "ortho_key": "t1_smart_out",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    qn = g["lhb_quant_net_yi"].shift(1).fillna(0.0).astype(float)
    ins = g["lhb_inst_net_yi"].shift(1).fillna(0.0).astype(float)
    yz = g["lhb_youzi_net_yi"].shift(1).fillna(0.0).astype(float)
    tot = qn + ins + yz
    out["t1_quant_net"] = qn
    out["t1_quant_dump"] = (qn <= -0.25).astype(float)
    out["t1_smart_out"] = (tot <= -0.50).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("T-1量化净卖<=-0.25亿", lambda s: s["t1_quant_dump"] >= 1.0),
    ("T-1机构+游资+量化净流出<=-0.5亿", lambda s: s["t1_smart_out"] >= 1.0),
    ("T-1量化净买>=+0.3亿(正向对照)", lambda s: s["t1_quant_net"] >= 0.30),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_smart_out") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_smart_out") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
