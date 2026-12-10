#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f005_theme_nuclear_dt.py — Factor F005: T-1 Same-Theme Peer Nuclear Collapse (TianDiBan / Unopenable YiZi-DT) (南山游龙)."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KPL_JSONL = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl")
SW_PIT_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/v3_deps/sw_2021_pit_clean.parquet")
IGNORE_PLATES = {"", "ST板块", "公告", "次新股", "新股与次新股", "其他"}

FACTOR_META: dict[str, Any] = {
    "fid": "F005",
    "name": "T-1同题材/同板块个股核按钮(天地板或一字跌停)",
    "date": "2026-12-10",
    "hypothesis": "T-1同KPL热点题材(缺KPL则回退PIT申万二级)出现其他非ST个股天地板或一字跌停核按钮时，板块情绪与接力资金风险偏好骤降，检验其作为次日打板负向扣分/否决因子的有效性",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": [],
    "factor_cols": [
        "t1_theme_nuke_any",
        "t1_theme_nuke_kpl20",
        "t1_theme_nuke_kpl5",
        "t1_theme_nuke_tdb",
        "t1_theme_nuke_yzdt",
        "t1_theme_nuke_sw2",
    ],
    "ortho_key": "t1_theme_nuke_any",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def _load_kpl_by_date(max_dt: str) -> dict[str, dict[str, set[str]]]:
    kpl: dict[str, dict[str, set[str]]] = {}
    with KPL_JSONL.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            d = str(obj["date"])[:10]
            if d < "2020-09-01" or d > max_dt:
                continue
            mp: dict[str, set[str]] = defaultdict(set)
            for pl in obj.get("plates", []):
                pnm = str(pl.get("plate", "")).strip()
                if pnm in IGNORE_PLATES:
                    continue
                for st in pl.get("stocks", []):
                    mp[str(st[0]).strip().zfill(6)].add(pnm)
            kpl[d] = mp
    return kpl


def _load_sw2_intervals() -> dict[str, list[tuple[str, str, str]]]:
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw2", "start_date", "end_date", "is_sw2021"])
    sw = sw[(sw["is_sw2021"] == True) & sw["sw2"].notna()].copy()  # noqa: E712
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw.sort_values(["c6", "sd"], kind="mergesort")
    out: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        out[r.c6].append((r.sd, r.ed, str(r.sw2).strip()))
    return out


def _get_sw2(intervals: dict[str, list[tuple[str, str, str]]], c6: str, dt: str) -> str:
    res = ""
    for sd, ed, nm in intervals.get(c6, ()):
        if sd <= dt <= ed:
            res = nm
    return res


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 same-theme peer TianDiBan / unopenable YiZi-DT detection."""
    sfc = sfc.reset_index(drop=True)
    n_all = len(sfc)
    dts = sfc["date"].to_numpy()
    c6s = sfc["code6"].to_numpy()
    max_dt = str(dts.max()) if n_all else "2099-12-31"

    pc = sfc["pre_close"].fillna(0.0).to_numpy(float)
    hi = sfc["high"].fillna(0.0).to_numpy(float)
    lo = sfc["low"].fillna(0.0).to_numpy(float)
    op = sfc["open"].fillna(0.0).to_numpy(float)
    cl = sfc["close"].fillna(0.0).to_numpy(float)
    lim_up = np.where(sfc["mkt"].to_numpy() == "20cm", 1.195, 1.095)
    is_dt = sfc["is_dt"].fillna(False).to_numpy(bool)
    is_yz = sfc["is_yizi"].fillna(False).to_numpy(bool)
    ok_stk = (~sfc["is_st"].fillna(False).to_numpy(bool)) & (sfc["listed_days"].fillna(0).to_numpy(float) > 20)

    is_tdb = ok_stk & (pc > 0) & (hi > 0) & (hi >= pc * lim_up) & (((cl / np.maximum(hi, 1e-9) - 1.0) <= -0.14) | is_dt)
    is_yzdt = ok_stk & is_dt & ((is_yz) | ((hi <= lo + 1e-6) & (op == cl)))
    is_nuke = is_tdb | is_yzdt

    kpl_by_dt = _load_kpl_by_date(max_dt)
    sw_int = _load_sw2_intervals()
    all_dts = sorted(set(kpl_by_dt.keys()) | set(dts.tolist()))
    dt_to_rows: dict[str, np.ndarray] = {}
    order = np.argsort(dts, kind="mergesort")
    u_dts, split_pos = np.unique(dts[order], return_index=True)
    for idx_u, d in enumerate(u_dts):
        end_p = split_pos[idx_u + 1] if idx_u + 1 < len(split_pos) else n_all
        dt_to_rows[str(d)] = order[split_pos[idx_u]:end_p]

    # Causal rolling 20d/5d KPL plate membership per stock (<= current day)
    recent_kpl: dict[str, deque[tuple[int, set[str]]]] = defaultdict(deque)
    f_any = np.zeros(n_all, dtype=float)
    f_k20 = np.zeros(n_all, dtype=float)
    f_k5 = np.zeros(n_all, dtype=float)
    f_tdb = np.zeros(n_all, dtype=float)
    f_yzdt = np.zeros(n_all, dtype=float)
    f_sw2 = np.zeros(n_all, dtype=float)

    for di, d in enumerate(all_dts):
        tod_kpl = kpl_by_dt.get(d, {})
        for c6, ps in tod_kpl.items():
            dq = recent_kpl[c6]
            dq.append((di, ps))
            while dq and (di - dq[0][0]) > 20:
                dq.popleft()
        ridx = dt_to_rows.get(d)
        if ridx is None or len(ridx) == 0:
            continue
        nk_mask = is_nuke[ridx]
        if not nk_mask.any():
            continue

        pl_nk20_tdb: dict[str, set[str]] = defaultdict(set)
        pl_nk20_yz: dict[str, set[str]] = defaultdict(set)
        pl_nk5_all: dict[str, set[str]] = defaultdict(set)
        sw2_nk_tdb: dict[str, set[str]] = defaultdict(set)
        sw2_nk_yz: dict[str, set[str]] = defaultdict(set)

        for r in ridx[nk_mask]:
            yc = str(c6s[r])
            tdb_flag, yz_flag = bool(is_tdb[r]), bool(is_yzdt[r])
            for i0, ps in recent_kpl.get(yc, ()):
                age = di - i0
                if age <= 20:
                    for p in ps:
                        if tdb_flag:
                            pl_nk20_tdb[p].add(yc)
                        if yz_flag:
                            pl_nk20_yz[p].add(yc)
                        if age <= 5:
                            pl_nk5_all[p].add(yc)
            sw_y = _get_sw2(sw_int, yc, d)
            if sw_y:
                if tdb_flag:
                    sw2_nk_tdb[sw_y].add(yc)
                if yz_flag:
                    sw2_nk_yz[sw_y].add(yc)

        for r in ridx:
            xc = str(c6s[r])
            xp = tod_kpl.get(xc)
            sw_x = _get_sw2(sw_int, xc, d)
            sw_tdb = (sw2_nk_tdb.get(sw_x, set()) - {xc}) if sw_x else set()
            sw_yz = (sw2_nk_yz.get(sw_x, set()) - {xc}) if sw_x else set()
            if sw_tdb or sw_yz:
                f_sw2[r] = 1.0
            if xp:
                k20_tdb, k20_yz, k5_all = set(), set(), set()
                for p in xp:
                    k20_tdb |= pl_nk20_tdb.get(p, set())
                    k20_yz |= pl_nk20_yz.get(p, set())
                    k5_all |= pl_nk5_all.get(p, set())
                k20_tdb.discard(xc)
                k20_yz.discard(xc)
                k5_all.discard(xc)
                if k20_tdb or k20_yz:
                    f_k20[r] = 1.0
                    f_any[r] = 1.0
                if k5_all:
                    f_k5[r] = 1.0
                if k20_tdb:
                    f_tdb[r] = 1.0
                if k20_yz:
                    f_yzdt[r] = 1.0
            else:
                if sw_tdb or sw_yz:
                    f_any[r] = 1.0
                if sw_tdb:
                    f_tdb[r] = 1.0
                if sw_yz:
                    f_yzdt[r] = 1.0

    # Shift day d (T-1) onto buy-day j (T0)
    same = np.zeros(n_all, dtype=bool)
    same[1:] = (c6s[1:] == c6s[:-1])
    out = sfc.copy()
    for nm, arr in [
        ("t1_theme_nuke_any", f_any),
        ("t1_theme_nuke_kpl20", f_k20),
        ("t1_theme_nuke_kpl5", f_k5),
        ("t1_theme_nuke_tdb", f_tdb),
        ("t1_theme_nuke_yzdt", f_yzdt),
        ("t1_theme_nuke_sw2", f_sw2),
    ]:
        out[nm] = np.where(same, np.roll(arr, 1), np.nan)
    return out


GATE1_BUCKETS_10 = [
    ("T-1同题材(KPL优先+SW2兜底)核按钮", lambda s: s["t1_theme_nuke_any"] >= 1.0),
    ("T-1纯KPL20d同题材核按钮", lambda s: s["t1_theme_nuke_kpl20"] >= 1.0),
    ("T-1纯KPL5d热题材核按钮", lambda s: s["t1_theme_nuke_kpl5"] >= 1.0),
    ("T-1同题材天地板核按钮", lambda s: s["t1_theme_nuke_tdb"] >= 1.0),
    ("T-1同题材一字跌停核按钮", lambda s: s["t1_theme_nuke_yzdt"] >= 1.0),
    ("T-1纯SW2同板块核按钮", lambda s: s["t1_theme_nuke_sw2"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_theme_nuke_any") >= 1.0
    if strat == "1to2":
        return [
            ("POS_+10", np.where(hit, 10.0, 0.0)), ("POS_+25", np.where(hit, 25.0, 0.0)),
            ("REV_-10", np.where(hit, -10.0, 0.0)), ("REV_-25", np.where(hit, -25.0, 0.0)),
            ("REV_VETO", np.where(hit, -999.0, 0.0)),
        ]
    return [
        ("POS_+5", np.where(hit, 5.0, 0.0)), ("POS_+15", np.where(hit, 15.0, 0.0)),
        ("REV_-5", np.where(hit, -5.0, 0.0)), ("REV_-15", np.where(hit, -15.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_theme_nuke_any") >= 1.0
    return [
        ("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)),
        ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]
