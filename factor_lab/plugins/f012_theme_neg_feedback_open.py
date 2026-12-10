#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f012_theme_neg_feedback_open.py — Standardized Factor Plugin F012: Theme Core Peer Negative Feedback Open Status."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KPL_JSONL = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl")

FACTOR_META: dict[str, Any] = {
    "fid": "F012",
    "name": "同题材高位核心负反馈开盘是否停止(庄哥说股)",
    "date": "2026-12-10",
    "hypothesis": "庄哥说股核心规则：同题材高辨识度核心(20日涨停>=2)在T-1大跌(<=-7%或跌停)后，若T0 09:25仍低开<=-3%(负反馈未止)，板块抛压未清应回避；若T0 09:25平开高开>=0%(负反馈停止修复)，板块可能迎来真正修复。",
    "expected_dir": "MIXED",
    "time_class": "B_0925竞价(T-1题材核心+T0开盘可得)",
    "is_sparse_event": False,
    "extra_sfc_cols": [],
    "factor_cols": [
        "theme_neg_fb_unstopped",
        "theme_neg_fb_repaired",
        "theme_neg_peer_cnt",
        "theme_neg_fb_state",
    ],
    "ortho_key": "theme_neg_fb_unstopped",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def _load_kpl_plates(valid_dates: set[str]) -> dict[str, list[tuple[str, set[str]]]]:
    kpl: dict[str, list[tuple[str, set[str]]]] = {}
    with KPL_JSONL.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            dt = str(rec["date"])[:10]
            if dt not in valid_dates:
                continue
            pls = []
            for p in rec.get("plates", []):
                pname = str(p.get("plate", ""))
                if not pname or pname == "其他":
                    continue
                mems = {str(s[0]).zfill(6) for s in p.get("stocks", []) if s}
                if mems:
                    pls.append((pname, mems))
            kpl[dt] = pls
    return kpl


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 theme core peer loss + T0 09:25 peer open_ret."""
    sfc = sfc.reset_index(drop=True)
    n_all = len(sfc)
    unstopped = np.zeros(n_all, dtype=float)
    repaired = np.zeros(n_all, dtype=float)
    peer_cnt = np.zeros(n_all, dtype=float)
    state = np.zeros(n_all, dtype=float)

    dts = sorted(sfc["date"].astype(str).str[:10].unique().tolist())
    kpl = _load_kpl_plates(set(dts))

    is_bad = (
        (~sfc["is_st"].fillna(False))
        & (sfc["zt_cnt_20d"].fillna(0) >= 2)
        & ((sfc["ret"].fillna(0.0) <= -0.07) | sfc["is_dt"].fillna(False))
    )
    bad_by_dt: dict[str, set[str]] = {}
    for dt, g in sfc[is_bad].groupby("date", sort=False):
        bad_by_dt[str(dt)[:10]] = set(g["code6"].astype(str).str.zfill(6))

    need_pairs: set[tuple[str, str]] = set()
    for i in range(1, len(dts)):
        dp, d = dts[i - 1], dts[i]
        for c in bad_by_dt.get(dp, ()):
            need_pairs.add((d, c))

    op_lu: dict[tuple[str, str], float] = {}
    if need_pairs:
        need_df = pd.DataFrame(list(need_pairs), columns=["date", "code6"])
        op_m = sfc.merge(need_df, on=["date", "code6"], how="inner")
        op_lu = {
            (str(d)[:10], str(c).zfill(6)): float(r)
            for d, c, r in zip(op_m["date"], op_m["code6"], op_m["open_ret"].fillna(0.0))
        }

    # Build day -> (code_to_row_idx) mapping fast via groupby
    day_code_idx: dict[str, dict[str, int]] = {}
    c6_arr = sfc["code6"].astype(str).str.zfill(6).to_numpy()
    dt_arr = sfc["date"].astype(str).str[:10].to_numpy()
    for i in range(n_all):
        d = dt_arr[i]
        mp = day_code_idx.get(d)
        if mp is None:
            mp = {}
            day_code_idx[d] = mp
        mp[c6_arr[i]] = i

    plate_hist: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    stock_hist: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    win_q: deque[list[tuple[str, str]]] = deque()

    for i, d in enumerate(dts):
        if i >= 1:
            dp = dts[i - 1]
            bads = bad_by_dt.get(dp, set())
            if bads:
                unst_3 = {c for c in bads if (d, c) in op_lu and op_lu[(d, c)] <= -0.03}
                unst_5 = {c for c in bads if (d, c) in op_lu and op_lu[(d, c)] <= -0.05}
                rep_set = {c for c in bads if (d, c) in op_lu and op_lu[(d, c)] >= 0.0}
                t1_plates: dict[str, set[str]] = defaultdict(set)
                for pl, mems in kpl.get(dp, []):
                    for c in mems:
                        t1_plates[c].add(pl)

                code_idx_map = day_code_idx.get(d, {})
                # Collect per-stock counts across relevant plates
                st_b_cnt: dict[str, int] = {}
                st_u3_cnt: dict[str, int] = {}
                st_u5_cnt: dict[str, int] = {}
                st_r_cnt: dict[str, int] = {}

                for pl, mem_counts in plate_hist.items():
                    mems = mem_counts.keys()
                    b_p = bads & mems
                    if not b_p:
                        continue
                    u3_p = unst_3 & mems
                    u5_p = unst_5 & mems
                    r_p = rep_set & mems
                    for c in mems:
                        if c not in code_idx_map:
                            continue
                        if c in t1_plates and pl not in t1_plates[c]:
                            continue
                        nb = len(b_p - {c})
                        if nb <= 0:
                            continue
                        nu3 = len(u3_p - {c})
                        nu5 = len(u5_p - {c})
                        nr = len(r_p - {c})
                        if nb > st_b_cnt.get(c, 0):
                            st_b_cnt[c] = nb
                        if nu3 > st_u3_cnt.get(c, 0):
                            st_u3_cnt[c] = nu3
                        if nu5 > st_u5_cnt.get(c, 0):
                            st_u5_cnt[c] = nu5
                        if nr > st_r_cnt.get(c, 0):
                            st_r_cnt[c] = nr

                for c, nb in st_b_cnt.items():
                    row_i = code_idx_map[c]
                    peer_cnt[row_i] = float(nb)
                    nu3 = st_u3_cnt.get(c, 0)
                    nu5 = st_u5_cnt.get(c, 0)
                    nr = st_r_cnt.get(c, 0)
                    if nu5 >= 1:
                        unstopped[row_i] = 2.0
                        state[row_i] = -1.0
                    elif nu3 >= 1:
                        unstopped[row_i] = 1.0
                        state[row_i] = -1.0
                    elif nr >= 1:
                        repaired[row_i] = 1.0
                        state[row_i] = 1.0

        # Push day d KPL plates AFTER computing day d (strictly causal for d+1 onward)
        today_pairs: list[tuple[str, str]] = []
        for pl, mems in kpl.get(d, []):
            for c in mems:
                plate_hist[pl][c] += 1
                stock_hist[c][pl] += 1
                today_pairs.append((pl, c))
        win_q.append(today_pairs)
        if len(win_q) > 15:
            old = win_q.popleft()
            for pl, c in old:
                plate_hist[pl][c] -= 1
                if plate_hist[pl][c] <= 0:
                    del plate_hist[pl][c]
                stock_hist[c][pl] -= 1
                if stock_hist[c][pl] <= 0:
                    del stock_hist[c][pl]

    out = sfc.copy()
    out["theme_neg_fb_unstopped"] = unstopped
    out["theme_neg_fb_repaired"] = repaired
    out["theme_neg_peer_cnt"] = peer_cnt
    out["theme_neg_fb_state"] = state
    return out


GATE1_BUCKETS_10 = [
    ("核心负反馈未止(核心T-1大跌且T0<= -3%)", lambda s: s["theme_neg_fb_unstopped"] >= 1.0),
    ("核心负反馈深低开未止(T0<= -5%)", lambda s: s["theme_neg_fb_unstopped"] >= 2.0),
    ("核心负反馈弱开中性(-3%<T0<0%)", lambda s: (s["theme_neg_peer_cnt"] >= 1.0) & (s["theme_neg_fb_state"] == 0.0)),
    ("核心负反馈停止修复(T-1大跌且T0>=0%)", lambda s: s["theme_neg_fb_repaired"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    u = _arr(df, dt_col, lu, "theme_neg_fb_unstopped") >= 1.0
    if strat == "1to2":
        return [
            ("REV_-10", np.where(u, -10.0, 0.0)),
            ("REV_-20", np.where(u, -20.0, 0.0)),
            ("REV_-35", np.where(u, -35.0, 0.0)),
            ("REV_VETO", np.where(u, -999.0, 0.0)),
            ("POS_+10", np.where(u, 10.0, 0.0)),
            ("POS_+20", np.where(u, 20.0, 0.0)),
        ]
    return [
        ("REV_-5", np.where(u, -5.0, 0.0)),
        ("REV_-10", np.where(u, -10.0, 0.0)),
        ("REV_-20", np.where(u, -20.0, 0.0)),
        ("REV_VETO", np.where(u, -999.0, 0.0)),
        ("POS_+5", np.where(u, 5.0, 0.0)),
        ("POS_+10", np.where(u, 10.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    u = _arr(df, "dt", lu, "theme_neg_fb_unstopped") >= 1.0
    return [
        ("REV_-3", np.where(u, -3.0, 0.0)),
        ("REV_-5", np.where(u, -5.0, 0.0)),
        ("REV_-10", np.where(u, -10.0, 0.0)),
        ("REV_VETO", np.where(u, -999.0, 0.0)),
        ("POS_+3", np.where(u, 3.0, 0.0)),
        ("POS_+5", np.where(u, 5.0, 0.0)),
    ]
