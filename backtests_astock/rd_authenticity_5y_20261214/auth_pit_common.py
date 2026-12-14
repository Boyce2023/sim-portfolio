#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared constants, PIT helpers, and theme keyword matching for authenticity_pit_5y."""
from __future__ import annotations

import os
import re
import sqlite3
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214"
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
SW2_PQ = DATA / "v3_deps/sw_2021_pit_clean.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
CB_PQ = DATA / "a_concept_business_pit.parquet"
BROKER_PQ = DATA / "a_broker_reports_5y_pit.parquet"
FUND_PQ = DATA / "a_fund_holdings_pit_2015_2026.parquet"
SURVEY_PQ = DATA / "attention_pit/inst_survey_pit_2021_2026.parquet"
ZSXQ_PQ = DATA / "zsxq_pit_theme_events.parquet"
NOTICES_DB = DATA / "cninfo_notices_5y_pit.db"
TOX_NOTICES_PQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
IR_QA_DB = SIM / "backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db"
DAILY_PQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELISTED_PQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"

STYLE_NOISE_PLATES = frozenset({
    "其他", "ST板块", "ST摘帽", "超跌", "股权转让", "壳资源", "次新股",
    "次新股(核准制次新股)", "注册制次新股", "新股", "连板", "昨日涨停", "首板",
    "反包", "公告", "回购", "高送转", "分红", "除权", "复牌", "退市", "微盘",
    "业绩增长", "中报增长", "一季报增长", "三季报增长", "年报增长", "季报增长",
    "昨日连板", "昨日首板", "昨日反包", "沪股通", "深股通", "融资融券",
})

THEME_SYNONYMS: dict[str, tuple[str, ...]] = {
    "芯片": ("芯片", "半导体", "集成电路", "晶圆", "光刻", "封测", "存储"),
    "半导体": ("半导体", "芯片", "集成电路", "晶圆", "光刻", "封测"),
    "机器人": ("机器人", "丝杠", "减速器", "伺服", "灵巧手", "传感器", "执行器", "电机"),
    "人工智能": ("人工智能", "算力", "大模型", "智能体", "服务器", "光模块", "AI"),
    "算力": ("算力", "服务器", "液冷", "光模块", "CPO", "数据中心", "交换机", "IDC"),
    "锂电池": ("锂电", "电池", "正极", "负极", "电解液", "隔膜", "锂矿", "碳酸锂"),
    "新能源": ("新能源", "锂电", "储能", "充电桩", "汽车电子", "电机电控"),
    "光伏": ("光伏", "硅料", "硅片", "电池片", "组件", "逆变器", "太阳能"),
    "汽车零部件": ("汽车", "汽配", "底盘", "转向", "制动", "热管理", "轮毂", "内饰"),
    "商业航天": ("航天", "卫星", "火箭", "遥感", "北斗", "宇航"),
    "低空经济": ("低空", "无人机", "通航", "飞行器", "eVTOL", "空管"),
    "军工": ("军工", "航空", "航天", "国防", "雷达", "导弹", "舰船", "航发"),
    "医药": ("医药", "制药", "生物", "医疗", "创新药", "原料药", "器械", "CXO"),
    "消费电子": ("消费电子", "声学", "光学", "模组", "终端", "散热", "连接器"),
    "智能电网": ("电网", "变压器", "开关", "特高压", "配网", "电表", "继电保护"),
    "化工": ("化工", "化学", "新材料", "树脂", "氟化工", "农药", "化肥", "聚氨酯"),
    "有色金属": ("有色", "铜", "铝", "稀土", "钨", "钼", "锡", "黄金", "锂"),
    "通信": ("通信", "光通信", "基站", "光纤", "光缆", "射频", "5G"),
}


def norm_plate(p: str) -> str:
    return str(p or "").split("(")[0].strip()


def get_plate_keywords(plate: str) -> tuple[str, ...]:
    p = norm_plate(plate)
    if not p:
        return ()
    for k, syns in THEME_SYNONYMS.items():
        if k in p:
            return syns
    stem = re.sub(r"(概念|板块|产业链|主题|题材|类)$", "", p).strip()
    if len(stem) >= 2 and stem != p:
        return (p, stem)
    return (p,)


def sqlite_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def rolling_corr_shift1(
    a: np.ndarray, b: np.ndarray, win: int, min_p: int
) -> np.ndarray:
    """Strictly causal rolling Pearson corr of (T, K) matrices, shifted by +1 so row t uses <= t-1."""
    T, K = a.shape
    m = np.isfinite(a) & np.isfinite(b)
    a0 = np.where(m, a, 0.0).astype(np.float64)
    b0 = np.where(m, b, 0.0).astype(np.float64)
    mf = m.astype(np.float64)

    def _win_sum(x: np.ndarray) -> np.ndarray:
        cs = np.empty((T + 1, K), dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(x, axis=0, out=cs[1:])
        hi = cs[1:]
        lo = np.zeros_like(hi)
        if T > win:
            lo[win:] = cs[1 : T - win + 1]
        return hi - lo

    n = _win_sum(mf)
    sa = _win_sum(a0)
    sb = _win_sum(b0)
    saa = _win_sum(a0 * a0)
    sbb = _win_sum(b0 * b0)
    sab = _win_sum(a0 * b0)

    n_safe = np.maximum(n, 1.0)
    va = saa - (sa * sa) / n_safe
    vb = sbb - (sb * sb) / n_safe
    cov = sab - (sa * sb) / n_safe
    denom = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
    ok = (n >= min_p) & (va > 1e-12) & (vb > 1e-12) & (denom > 1e-12)
    raw = np.full((T, K), np.nan, dtype=np.float32)
    raw[ok] = np.clip((cov[ok] / denom[ok]), -1.0, 1.0).astype(np.float32)

    out = np.full((T, K), np.nan, dtype=np.float32)
    out[1:] = raw[:-1]
    return out


def rolling_max_shift0(x: np.ndarray, win: int) -> np.ndarray:
    """Rolling max over trailing `win` rows including current row (used on already-shifted arrays)."""
    df = pd.DataFrame(x)
    return df.rolling(win, min_periods=1).max().to_numpy(np.float32)
