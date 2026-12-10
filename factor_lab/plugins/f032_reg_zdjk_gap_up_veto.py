#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f032_reg_zdjk_gap_up_veto.py — F032 (胖刺猬+候猎+九凤盘龙): Regulatory/ZDJK Watch + T Morning Gap-Up Veto."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F032", "name": "重点监控或监管风险期竞价高开否决(胖刺猬+候猎+九凤)", "date": "2026-12-10",
    "hypothesis": "胖刺猬、候猎寻龙与九凤盘龙均高度警惕监管压制期高开：当T-1处于重点监控(zdjk_active)或近10日监管风险公告(reg_risk_10d>=1)且今早高开>=+2%时，先手借高开兑现极易砸盘",
    "expected_dir": "REV", "time_class": "B_0925竞价(含T日open_ret)", "is_sparse_event": False,
    "extra_sfc_cols": ["zdjk_active", "reg_risk_10d"], "factor_cols": ["t1_reg_flag", "reg_gap_up2"],
    "ortho_key": "reg_gap_up2", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zd = g["zdjk_active"].shift(1).fillna(0).astype(float)
    rr = g["reg_risk_10d"].shift(1).fillna(0).astype(float)
    rf = (zd >= 1.0) | (rr >= 1.0)
    op0 = out["open_ret"].fillna(0.0).astype(float)
    out["t1_reg_flag"] = rf.astype(float)
    out["reg_gap_up2"] = (rf & (op0 >= 0.02)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("重点监控/近10日监管风险(全开盘)", lambda s: s["t1_reg_flag"] >= 1.0),
    ("重点监控/监管风险+今早高开>=2%", lambda s: s["reg_gap_up2"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "reg_gap_up2") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "reg_gap_up2") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
