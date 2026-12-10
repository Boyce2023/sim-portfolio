#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f010_dual_hot_theme.py — Standardized Factor Plugin F010: Dual/Multi Hot-Theme Overlap on T-1 (翔宇研股)."""
from __future__ import annotations
import json, re
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

KPL_PATH = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl")
NON_THEME = {"其他", "公告", "ST板块", "无"}
PAREN_RE = re.compile(r"^([^()（）]+)[(（]([^()（）]+)[)）]$")

FACTOR_META: dict[str, Any] = {
    "fid": "F010",
    "name": "双主线/多热题材叠加(翔宇研股)",
    "date": "2026-12-10",
    "hypothesis": "昨日涨停同时叠加>=2个当日活跃热题材(各题材>=2只涨停股)，兼顾多条主线发酵共振与跨题材资金承接，溢价高于单题材或无板块孤立涨停股",
    "expected_dir": "POS",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": [],
    "factor_cols": ["n_hot_themes_t1", "is_dual_hot_theme", "in_named_kpl_plate_t1"],
    "ortho_key": "is_dual_hot_theme",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def _parse_slot(slot: str) -> tuple[str, str]:
    m = PAREN_RE.match(slot.strip())
    return (m.group(1).strip(), m.group(2).strip()) if m else (slot.strip(), "")


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 computation of active hot theme memberships (>=2 ZT stocks per theme on T-1)."""
    sfc = sfc.reset_index(drop=True)
    dts = sorted(sfc["date"].unique())
    dt_set = set(dts)
    prev_dt = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    zt_mask = sfc["is_zt"].fillna(False) & (~sfc["is_st"].fillna(False))
    zt_by_dt: dict[str, set[str]] = defaultdict(set)
    for d, c in zip(sfc.loc[zt_mask, "date"], sfc.loc[zt_mask, "code6"]):
        zt_by_dt[d].add(c)

    t1_hot_cnt: dict[tuple[str, str], int] = {}
    t1_named: dict[tuple[str, str], int] = {}
    with KPL_PATH.open(encoding="utf-8") as f:
        for ln in f:
            obj = json.loads(ln)
            d = str(obj.get("date", ""))[:10]
            if d not in dt_set:
                continue
            zts = zt_by_dt.get(d, set())
            term_zts: dict[str, set[str]] = defaultdict(set)
            stk_slots: dict[str, tuple[list[tuple[str, str]], str]] = {}
            for pl in obj.get("plates", []):
                pn = str(pl.get("plate", "")).strip()
                pn_clean = pn if (pn and pn not in NON_THEME and "," not in pn) else ""
                for s in pl.get("stocks", []):
                    c6 = str(s[0])[:6].zfill(6)
                    r_sh = str(s[2]).strip() if len(s) > 2 else ""
                    r_lg = str(s[3]).strip() if len(s) > 3 else ""
                    raw_parts = [p.strip() for p in r_lg.split("+") if p.strip() and p.strip() != "无"]
                    if not raw_parts:
                        fb = pn_clean or (r_sh if r_sh not in NON_THEME else "")
                        raw_parts = [fb] if fb else []
                    slots = [_parse_slot(p) for p in raw_parts]
                    slots = [(a, b) for a, b in slots if a and a not in NON_THEME]
                    stk_slots[c6] = (slots, pn_clean)
                    if c6 in zts:
                        if pn_clean:
                            term_zts[pn_clean].add(c6)
                        for a, b in slots:
                            term_zts[a].add(c6)
                            if b and b not in NON_THEME:
                                term_zts[b].add(c6)
            for c6, (slots, pn_clean) in stk_slots.items():
                n_hot = sum(1 for a, b in slots if max(len(term_zts[a]), len(term_zts[b]) if b else 0) >= 2)
                if n_hot == 0 and pn_clean and len(term_zts[pn_clean]) >= 2:
                    n_hot = 1
                t1_hot_cnt[(d, c6)] = n_hot
                t1_named[(d, c6)] = int(bool(pn_clean))

    p_dts = [prev_dt.get(d, "") for d in sfc["date"]]
    c6s = sfc["code6"].tolist()
    n_hot_arr = np.array([float(t1_hot_cnt.get((pd_, c), 0)) for pd_, c in zip(p_dts, c6s)], dtype=float)
    named_arr = np.array([float(t1_named.get((pd_, c), 0)) for pd_, c in zip(p_dts, c6s)], dtype=float)
    out = sfc.copy()
    out["n_hot_themes_t1"] = n_hot_arr
    out["is_dual_hot_theme"] = (n_hot_arr >= 2.0).astype(float)
    out["in_named_kpl_plate_t1"] = named_arr
    return out


GATE1_BUCKETS_10 = [
    ("无热题材(n_hot=0)", lambda s: s["n_hot_themes_t1"] == 0.0),
    ("单热题材(n_hot=1)", lambda s: s["n_hot_themes_t1"] == 1.0),
    ("双/多热题材叠加(n_hot>=2)", lambda s: s["n_hot_themes_t1"] >= 2.0),
    ("主板块且双热题材(n_hot>=2且非其他)", lambda s: (s["n_hot_themes_t1"] >= 2.0) & (s["in_named_kpl_plate_t1"] >= 1.0)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "n_hot_themes_t1") >= 2.0
    w = hit.astype(float)
    steps = (10.0, 20.0, 35.0) if strat == "1to2" else (5.0, 10.0, 20.0)
    return [(f"POS_+{int(s)}", w * s) for s in steps] + [(f"REV_-{int(s)}", -w * s) for s in steps] + [("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "n_hot_themes_t1") >= 2.0
    w = hit.astype(float)
    steps = (3.0, 5.0, 8.0, 12.0)
    return [(f"POS_+{int(s)}", w * s) for s in steps] + [(f"REV_-{int(s)}", -w * s) for s in steps] + [("REV_VETO", np.where(hit, -999.0, 0.0))]
