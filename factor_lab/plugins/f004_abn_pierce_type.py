#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f004_abn_pierce_type.py — Factor F004: 10d100% Abnormal-Move Soft/Accidental Breach vs High-Momentum Pierce (96阿明 + 玫瑰抓龙头)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

IDX_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/s44_index_klines_cache.json")
BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}

FACTOR_META: dict[str, Any] = {
    "fid": "F004",
    "name": "10d100%异动软突破(0..+3%)vs强力高举冲破(>5%)",
    "date": "2026-12-10",
    "hypothesis": "T-1以0%~+3%刚压线触发10日100%异动(差一分钱没控住、力度不强不弱)，次日最易遭资金恐慌抢跑或监管压制；而>5%高举冲破者强资金锁仓且顺势重置窗口；另检验擦边未破(剩余空间0~2%)是否提前分流避险",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["board_type"],
    "factor_cols": ["t1_abn10_over", "t1_abn10_space", "t1_abn10_soft", "t1_abn10_strong", "t1_abn10_near2"],
    "ortho_key": "t1_abn10_soft",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 10d100% deviation & space using 4 benchmark indices with historical reset."""
    sfc = sfc.reset_index(drop=True)
    n_all = len(sfc)
    cal = sorted(sfc["date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(cal)}
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    imaps = {p2: np.array([float(idx_raw[sym].get(d, 0.0)) for d in cal], dtype=float) for p2, sym in BENCH_MAP.items()}

    dts_arr = sfc["date"].to_numpy()
    mi_all = np.array([d2i[d] for d in dts_arr], dtype=np.int32)
    c6_arr = sfc["code6"].to_numpy()
    p2_arr = sfc["code6"].str[:2].to_numpy()
    ac_all = sfc["adj_close"].fillna(0.0).to_numpy(float)
    ld_all = sfc["listed_days"].fillna(0.0).to_numpy(float)

    same_stk = np.zeros(n_all, dtype=bool)
    same_stk[1:] = (c6_arr[1:] == c6_arr[:-1])

    idx_step = np.ones(n_all, dtype=float)
    for p2, iarr in imaps.items():
        m = (p2_arr == p2) & same_stk & (mi_all >= 1)
        vc, vp = iarr[mi_all[m]], iarr[mi_all[m] - 1]
        idx_step[m] = np.where((vc > 0) & (vp > 0), vc / vp, 1.0)

    min10_ac = np.full(n_all, np.inf, dtype=float)
    for k in range(1, 11):
        m = np.zeros(n_all, dtype=bool)
        m[k:] = (c6_arr[k:] == c6_arr[:-k])
        sh = np.roll(ac_all, k)
        min10_ac = np.minimum(min10_ac, np.where(m & (sh > 0), sh, np.inf))

    cand_abn = (ac_all >= 1.35 * min10_ac) & (min10_ac < np.inf)
    mi_gap = np.zeros(n_all, dtype=bool)
    mi_gap[1:] = same_stk[1:] & ((mi_all[1:] - mi_all[:-1]) > 1)
    bad_px = (ld_all <= 5.0) | (ac_all <= 0.0)
    bad_prev = np.zeros(n_all, dtype=bool)
    bad_prev[1:] = bad_px[:-1]
    need_check = cand_abn | mi_gap | bad_px | bad_prev

    chg = np.flatnonzero(~same_stk)
    starts, ends = chg, np.append(chg[1:], n_all)
    chain_all = np.ones(n_all, dtype=float)
    f10_post = np.zeros(n_all, dtype=np.int32)
    trig10_all = np.zeros(n_all, dtype=bool)
    v10_all = np.full(n_all, np.nan, dtype=float)

    for st, en in zip(starts, ends):
        n = en - st
        if n < 2:
            f10_post[st:en] = st
            continue
        ch = np.cumprod(idx_step[st:en])
        chain_all[st:en] = ch
        ac, ld, mi, chk = ac_all[st:en], ld_all[st:en], mi_all[st:en], need_check[st:en]
        f10 = 0
        f10_post[st] = st
        for t in range(1, n):
            if not chk[t]:
                f10_post[st + t] = st + f10
                continue
            if ld[t] <= 5.0 or ac[t] <= 0.0 or ac[t - 1] <= 0.0:
                f10 = t
                f10_post[st + t] = st + f10
                continue
            if mi[t] - mi[t - 1] > 1 and t - 1 > f10:
                f10 = t - 1
            lo10 = f10 if f10 > t - 10 else t - 10
            if lo10 <= t - 1 and cand_abn[st + t]:
                v10 = float(np.max((ac[t] / ac[lo10:t] - ch[t] / ch[lo10:t]) * 100.0))
                v10_all[st + t] = v10
                if v10 >= 100.0:
                    trig10_all[st + t] = True
                    f10 = t
            f10_post[st + t] = st + f10

    sp10 = np.full(n_all, 100.0, dtype=float)
    for k in range(0, 10):
        b_idx = np.arange(n_all) - k
        valid = (b_idx >= f10_post) & (ac_all > 0)
        b_safe = np.maximum(b_idx, 0)
        ac_b, ch_b = np.where(valid, ac_all[b_safe], 1.0), np.where(valid, chain_all[b_safe], 1.0)
        cand_sp = np.where(valid & (ac_b > 0) & (ch_b > 0), (ac_b / np.maximum(ac_all, 1e-9) * (1.0 + chain_all / ch_b) - 1.0) * 100.0, np.inf)
        sp10 = np.minimum(sp10, cand_sp)
    sp10 = np.where(trig10_all, 100.0 - v10_all, sp10)

    # Shift T-1 (s = j - 1) onto buy-day row j
    t1_sp = np.where(same_stk, np.roll(sp10, 1) / 100.0, np.nan)
    t1_trig = np.where(same_stk, np.roll(trig10_all, 1), False)
    t1_over = np.where(same_stk, np.where(t1_trig, (np.roll(v10_all, 1) - 100.0) / 100.0, 0.0), np.nan)

    out = sfc.copy()
    out["t1_abn10_over"] = t1_over
    out["t1_abn10_space"] = t1_sp
    out["t1_abn10_soft"] = np.where(same_stk, ((t1_trig) & (t1_over > 0.0) & (t1_over <= 0.03)).astype(float), np.nan)
    out["t1_abn10_strong"] = np.where(same_stk, ((t1_trig) & (t1_over > 0.05)).astype(float), np.nan)
    out["t1_abn10_near2"] = np.where(same_stk, ((~t1_trig) & (t1_sp > 0.0) & (t1_sp <= 0.02)).astype(float), np.nan)
    return out


GATE1_BUCKETS_10 = [
    ("T-1刚破10d100软突破(0..+3%)", lambda s: s["t1_abn10_soft"] >= 1.0),
    ("T-1温和破10d100(+3%..+5%)", lambda s: (s["t1_abn10_over"] > 0.03) & (s["t1_abn10_over"] <= 0.05)),
    ("T-1强力高举破10d100(>5%)", lambda s: s["t1_abn10_strong"] >= 1.0),
    ("T-1擦边未破10d100(空间0..2%)", lambda s: s["t1_abn10_near2"] >= 1.0),
    ("T-1紧邻门槛(空间0..5%)", lambda s: (s["t1_abn10_over"] == 0.0) & (s["t1_abn10_space"] > 0.0) & (s["t1_abn10_space"] <= 0.05)),
    ("T-1已破10d100全集(>0%)", lambda s: s["t1_abn10_over"] > 0.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_abn10_soft") >= 1.0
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
    hit = _arr(df, "dt", lu, "t1_abn10_soft") >= 1.0
    return [
        ("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)),
        ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]
