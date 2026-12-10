#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_TEMPLATE_NEW_FACTOR.py — 复制本文件改名为 f00X_<slug>.py，填满 3 处即可一键跑完 Gate 0 至 Gate 4。

运行示例：
  /opt/homebrew/bin/python3.13 sim-portfolio/factor_lab/run_factor_audit.py \
      --plugin sim-portfolio/factor_lab/plugins/f00X_my_factor.py --register
"""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

# 1. 立项预登记（必填四问，缺一将被 Gate 0 拦截）
FACTOR_META: dict[str, Any] = {
    "fid": "F00X",                          # 顺延 FACTOR_REGISTRY.md 编号
    "name": "在此填写新因子简短中文名",
    "date": "2026-12-10",
    "hypothesis": "写清：谁被迫卖出、谁主动承接、为什么次日或持仓期留得出溢价",
    "expected_dir": "POS",                  # POS / REV / MIXED_BY_BOARD
    "time_class": "A_盘前固定(T-1收盘可算)", # A_盘前固定 / B_0925竞价 / C_盘中条件单 / D_持仓卖点
    "is_sparse_event": False,               # True 仅限稀缺事件(如龙虎榜/公告)，False 要求覆盖率>=95%
    "extra_sfc_cols": [],                   # 如需 BASE_SFC_COLS 以外的 SFC 列在此追加
    "factor_cols": ["my_feat"],             # compute_sfc_factor 输出的新列名列表
    "ortho_key": "my_feat",                 # Gate 4 与现役原子因子做相关检验的主列
    "ortho_event_fn": lambda x: np.isfinite(x) & (x > 0),  # 定义二值命中用于算 Jaccard 重合率
}


# 2. 严格 PIT（点时点）因子计算（禁止使用 T 日盘中/收盘价，严禁未来函数）
def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    sfc = sfc.reset_index(drop=True)
    vals = np.full(len(sfc), np.nan, dtype=float)
    # 示例：按个股滚动计算 T-1 指标并对齐到买日 index j
    for _, g in sfc.groupby("code6", sort=False):
        idx = g.index.to_numpy()
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        for j in range(1, len(idx)):
            vals[idx[j]] = amt[j - 1]  # 替换为真实 T-1 因果逻辑
    out = sfc.copy()
    out["my_feat"] = vals
    return out


# 3. Gate 1 全市场无偏分桶定义（建议列 4 至 6 档连续梯度）
GATE1_BUCKETS_10 = [
    ("条件_低档", lambda s: s["my_feat"] < 3.0),
    ("条件_中档", lambda s: (s["my_feat"] >= 3.0) & (s["my_feat"] < 10.0)),
    ("条件_高档", lambda s: s["my_feat"] >= 10.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, np.nan) for d, c in zip(bds, c6s)], dtype=float)


# 4. Gate 2+3 正反双向 + 至少 4 档平滑权重阶梯（命名须以 POS_ 或 REV_ 开头供自动折返裁判识别）
def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    v = _arr(df, dt_col, lu, "my_feat")
    hit = np.isfinite(v) & (v >= 10.0)
    if strat == "1to2":
        return [
            ("POS_+10", np.where(hit, 10.0, 0.0)), ("POS_+20", np.where(hit, 20.0, 0.0)),
            ("REV_-10", np.where(hit, -10.0, 0.0)), ("REV_-25", np.where(hit, -25.0, 0.0)),
            ("REV_VETO", np.where(hit, -999.0, 0.0)),
        ]
    return [
        ("POS_+5", np.where(hit, 5.0, 0.0)), ("POS_+10", np.where(hit, 10.0, 0.0)),
        ("REV_-5", np.where(hit, -5.0, 0.0)), ("REV_-10", np.where(hit, -10.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    v = _arr(df, "dt", lu, "my_feat")
    hit = np.isfinite(v) & (v >= 10.0)
    return [
        ("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+5", np.where(hit, 5.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)),
        ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-5", np.where(hit, -5.0, 0.0)), ("REV_-10", np.where(hit, -10.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]
