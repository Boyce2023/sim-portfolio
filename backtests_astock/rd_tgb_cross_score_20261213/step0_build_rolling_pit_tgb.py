#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_rolling_pit_tgb.py — Strictly causal day-by-day rolling PIT TGB cross-score & theme table builder."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_tgb_cross_score_20261213"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SIM / "scripts"))
sys.path.insert(0, str(SIM / "backtests_astock/taoguba_kol_v1_accuracy_audit_20261210"))
sys.path.insert(0, str(SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"))

import run_tgb_v1_4track_audit as aud  # noqa: E402
from tgb_kol_scorecard_lib import agg_bear_ext, agg_bull_ext, agg_regime_ext, classify_bear, classify_bull, classify_regime  # noqa: E402
from _pit_tags import load_sw_pit_intervals  # noqa: E402

SV_PQ = SIM / "data/tgb_kol_structured_views.parquet"
MV_PQ = SIM / "data/tgb_kol_market_theme_views.parquet"
ROSTER_JSON = SIM / "data/tgb_kol_roster.json"
KPL_JSONL = SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl"

THEME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("机器人", ("机器人", "人形", "减速器", "丝杠", "机器狗", "具身", "物理AI")),
    ("商业航天", ("商业航天", "航天", "卫星", "火箭", "低空", "飞行汽车")),
    ("AI应用与DeepSeek", ("DeepSeek", "Deepseek", "DS", "AI应用", "AI视频", "AI智能体", "智能体", "AI营销", "AI眼镜", "端侧AI", "Kimi", "人工智能", "国产AI", "大模型")),
    ("华为与国产算力", ("华为", "昇腾", "鸿蒙", "国产算力", "国产替代", "算力", "液冷", "数据中心", "AI硬件", "东数西算")),
    ("半导体芯片", ("芯片", "半导体", "存储", "光刻", "先进封装", "玻璃基板", "HBM", "MCU")),
    ("通信光模块PCB", ("PCB", "光通信", "光模块", "CPO", "通信", "铜缆", "5G", "6G")),
    ("大消费与旅游农业", ("消费", "旅游", "白酒", "酿酒", "食品", "饮料", "乳业", "农业", "零售", "冰雪", "免税", "酒店", "餐饮", "商超", "猪肉", "养殖")),
    ("医药创新药", ("医药", "创新药", "中药", "医疗", "减肥药", "CRO", "生物")),
    ("光伏与储能电池", ("光伏", "锂电", "固态电池", "电池", "储能", "新能源", "风电", "钠电")),
    ("电力与电网", ("电力", "电网", "热电", "核电", "可控核聚变", "特高压", "绿色电力")),
    ("化工", ("化工", "化纤", "农药", "磷化工", "氟化工", "染料", "TMA", "化学")),
    ("军工", ("军工", "国防", "无人机", "船舶", "航空装备")),
    ("量子科技与网安", ("量子", "网安", "信创", "网络安全", "数据安全")),
    ("有色与贵金属", ("黄金", "贵金属", "有色", "稀土", "铜", "铝", "小金属", "锂矿")),
    ("煤炭石油", ("石油", "油气", "煤炭", "天然气", "能源")),
    ("传媒游戏", ("传媒", "游戏", "短剧", "影视", "文化", "IP")),
    ("汽车与智驾", ("汽车", "智驾", "无人驾驶", "特斯拉", "汽配", "新能源车")),
    ("脑机接口", ("脑机",)),
    ("海峡两岸", ("海峡", "福建", "两岸")),
    ("老龙与抱团", ("抱团", "羊字辈", "老龙", "玄学", "并购重组")),
    ("数字货币与金融", ("数字货币", "稳定币", "金融", "券商", "互联金融", "多元金融")),
]

SW1_TO_CANON = {
    "食品饮料": "大消费与旅游农业", "商贸零售": "大消费与旅游农业", "社会服务": "大消费与旅游农业",
    "农林牧渔": "大消费与旅游农业", "美容护理": "大消费与旅游农业", "纺织服饰": "大消费与旅游农业",
    "医药生物": "医药创新药", "电力设备": "光伏与储能电池", "公用事业": "电力与电网",
    "基础化工": "化工", "国防军工": "军工", "有色金属": "有色与贵金属",
    "煤炭": "煤炭石油", "石油石化": "煤炭石油", "传媒": "传媒游戏",
    "汽车": "汽车与智驾", "通信": "通信光模块PCB", "电子": "半导体芯片",
    "计算机": "AI应用与DeepSeek", "机械设备": "机器人", "非银金融": "数字货币与金融",
}


def canon_theme_v2(raw_name: str) -> str:
    s = str(raw_name or "").strip()
    if not s:
        return "其他"
    for cname, kws in THEME_RULES:
        if any(w in s for w in kws):
            return cname
    return "其他"


def load_kpl_stock_themes_pit() -> dict[str, list[tuple[str, set[str]]]]:
    """Load strictly PIT daily KPL limit-up themes per code6 from 5Y JSONL."""
    by_code: dict[str, list[tuple[str, set[str]]]] = {}
    if not KPL_JSONL.exists():
        return by_code
    with KPL_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            dt_s = str(obj.get("date", ""))[:10]
            if dt_s < "2024-11-01":
                continue
            day_map: dict[str, set[str]] = {}
            for pl in obj.get("plates") or []:
                pname = str(pl.get("plate") or "")
                cp = canon_theme_v2(pname)
                for st in pl.get("stocks") or []:
                    if not st:
                        continue
                    c6 = str(st[0]).zfill(6)
                    s_set = day_map.setdefault(c6, set())
                    if cp != "其他":
                        s_set.add(cp)
                    for piece in st[2:4]:
                        for tok in str(piece or "").replace("(", "+").replace(")", "+").split("+"):
                            ct = canon_theme_v2(tok)
                            if ct != "其他":
                                s_set.add(ct)
            for c6, ths in day_map.items():
                if ths:
                    by_code.setdefault(c6, []).append((dt_s, ths))
    for c6 in by_code:
        by_code[c6].sort(key=lambda x: x[0])
    return by_code


def resolve_stock_themes_pit(
    c6: str, sig_date: str, kpl_map: dict[str, list[tuple[str, set[str]]]], sw_map: dict[str, list[tuple[str, str, str, str]]]
) -> set[str]:
    """Return canonical themes known strictly <= sig_date (trailing 45d KPL + PIT SW1 fallback)."""
    out: set[str] = set()
    min_kpl = (pd.Timestamp(sig_date) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    for dt_s, ths in kpl_map.get(c6, ()):
        if min_kpl <= dt_s <= sig_date:
            out.update(ths)
    if not out:
        for sd, ed, sw1, _sw2 in sw_map.get(c6, ()):
            if sd <= sig_date <= ed:
                ct = SW1_TO_CANON.get(sw1)
                if ct:
                    out.add(ct)
                break
    return out


def resolve_pit_views_strict(sv: pd.DataFrame) -> pd.DataFrame:
    d = sv.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["target_buy_date"] = d["target_buy_date"].astype(str).str[:10]
    d["pub_dt"] = d["pub_dt"].astype(str).str.strip()
    cutoff = d["target_buy_date"] + " 09:25:00"
    m = (
        d["tradable_at_open"].fillna(False).astype(bool)
        & (~d["is_hindsight_recap"].fillna(True).astype(bool))
        & d["code6"].str.match(r"^(00|60|30|68)\d{4}$")
        & (d["pub_dt"] <= cutoff)
    )
    d = d[m].sort_values(["kol", "target_buy_date", "code6", "pub_dt"], kind="mergesort")
    d = d.drop_duplicates(["kol", "target_buy_date", "code6"], keep="last").reset_index(drop=True)
    return d


def eval_outcomes_causal(df: pd.DataFrame, px_by_c: dict, c300_px: dict[str, float]) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        c6, bd = r.code6, r.target_buy_date
        dc = px_by_c.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        k = dc["d2i"][bd]
        n = len(dc["dates"])
        if k < 1 or dc["amt"][k] <= 0 or dc["open"][k] <= 0 or dc["close"][k] <= 0:
            continue
        op_ret = float(dc["open_ret"][k])
        zt_lim = 0.195 if dc["is_20"] else 0.096
        dt_lim = -0.195 if dc["is_20"] else -0.096
        unbuyable_zt = bool(dc["is_yizi"][k] and dc["is_zt"][k]) or (op_ret >= zt_lim)
        unbuyable_dt = bool(dc["is_yizi"][k] and dc["is_dt"][k]) or (op_ret <= dt_lim)
        ao_k = dc["ac"][k] * (dc["open"][k] / dc["close"][k])
        d0_ret = float(dc["ret"][k]) * 100.0
        d1_hold = (dc["ac"][k + 1] / dc["ac"][k - 1] - 1.0) * 100.0 if k + 1 < n else np.nan
        r_t1, ex300_t1, t1_exit_date = np.nan, np.nan, ""
        if k + 1 < n and ao_k > 0:
            ex_i = k + 1
            while ex_i < n - 1 and bool(dc["is_yizi"][ex_i] and dc["is_dt"][ex_i]):
                ex_i += 1
            t1_exit_date = dc["dates"][ex_i]
            r_t1 = ((dc["ac"][ex_i] / ao_k) * (1.0 - aud.FEE_RT) - 1.0) * 100.0
            d_prev = dc["dates"][k - 1]
            if d_prev in c300_px and t1_exit_date in c300_px and c300_px[d_prev] > 0:
                ex300_t1 = r_t1 - (c300_px[t1_exit_date] / c300_px[d_prev] - 1.0) * 100.0
        tc, tp = str(r.trigger_condition), str(r.trigger_polarity)
        if tc == "strong_to_strong" or tp == "open_up_strong":
            cond_met = (op_ret >= 0.020) and (not unbuyable_zt)
        elif tc == "weak_to_strong" or tp == "open_flat_red":
            cond_met = (op_ret >= 0.0) and (not unbuyable_zt)
        elif tc == "dip_support" or tp == "open_deep_dip":
            cond_met = (op_ret <= 0.0) and (not unbuyable_dt)
        else:
            cond_met = not unbuyable_zt
        rows.append({
            "kol": r.kol, "buy_date": bd, "sig_date": dc["dates"][k - 1], "t1_exit_date": t1_exit_date,
            "pub_dt": r.pub_dt, "code6": c6, "stock_name": r.stock_name, "stance": r.stance,
            "conviction": str(getattr(r, "conviction", "") or ""), "delta_type": str(getattr(r, "delta_type", "") or ""),
            "op_ret%": round(op_ret * 100.0, 2), "buyable": (not unbuyable_zt), "cond_met": bool(cond_met),
            "d0_ret%": round(d0_ret, 2), "d1_hold%": round(d1_hold, 2) if pd.notna(d1_hold) else np.nan,
            "r_t1%": round(r_t1, 2) if pd.notna(r_t1) else np.nan,
            "ex300_t1%": round(ex300_t1, 2) if pd.notna(ex300_t1) else np.nan,
        })
    return pd.DataFrame(rows)
