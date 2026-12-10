#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f020_leader_break_midtier_veto.py — F020 (96阿明): Market Max-Streak Leader Failed T-1 -> Mid-Tier Veto."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F020", "name": "龙头断板杀三四板中位接力避险(96阿明)", "date": "2026-12-10",
    "hypothesis": "96阿明独门避险：当T-2全市场最高连板龙头(>=4板)在T-1断板收跌时，次日做中位2至4板接力极易被补跌带崩，检验作为反向扣分/否决因子的全市场与单策略效应",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": [], "factor_cols": ["mkt_ldr_fail_t1", "midtier_after_ldr_fail"],
    "ortho_key": "midtier_after_ldr_fail", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    stk_t1 = g["streak"].shift(1).fillna(0).astype(int)
    stk_t2 = g["streak"].shift(2).fillna(0).astype(int)
    izt_t1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    ret_t1 = g["ret"].shift(1).fillna(0.0).astype(float)
    tmp = pd.DataFrame({"date": out["date"], "stk_t2": stk_t2, "izt_t1": izt_t1, "ret_t1": ret_t1})
    max_t2 = tmp.groupby("date")["stk_t2"].transform("max")
    is_top_fail = (tmp["stk_t2"] >= 4) & (tmp["stk_t2"] == max_t2) & (~tmp["izt_t1"]) & (tmp["ret_t1"] < 0.0)
    ldr_fail = is_top_fail.groupby(tmp["date"]).transform("max").astype(float)
    out["mkt_ldr_fail_t1"] = ldr_fail
    out["midtier_after_ldr_fail"] = ((ldr_fail >= 1.0) & (stk_t1 >= 2) & (stk_t1 <= 4)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("市场最高标昨断板收跌(全梯队)", lambda s: s["mkt_ldr_fail_t1"] >= 1.0),
    ("最高标断板后中位2至4板接力", lambda s: s["midtier_after_ldr_fail"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    key = "mkt_ldr_fail_t1" if strat == "1to2" else "midtier_after_ldr_fail"
    hit = _arr(df, dt_col, lu, key) >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "mkt_ldr_fail_t1") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
