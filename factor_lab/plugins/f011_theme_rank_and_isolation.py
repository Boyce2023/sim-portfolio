#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f011_theme_rank_and_isolation.py — Standardized Factor Plugin F011: Theme Rank & Sector Isolation (小土堆爆金币 + 南山游龙)."""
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
    "fid": "F011",
    "name": "题材独苗孤立板与身位被卡小弟(小土堆+南山游龙)",
    "date": "2026-12-10",
    "hypothesis": "连板股所属最强题材全天涨停仅1家无发酵(独苗孤立板)或同题材存在更高连板/早30分钟以上放量卡位龙头(身位被卡小弟)均面临补跌或资金分流；反之有板块助攻的唯一最高标溢价占优",
    "expected_dir": "POS",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["first_seal_hhmm"],
    "factor_cols": [
        "strongest_theme_zt_cnt", "isolated_no_followup", "suppressed_follower",
        "is_theme_sole_leader_with_echo", "theme_struct_sig",
    ],
    "ortho_key": "suppressed_follower",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 computation of strongest theme echo, isolation, suppressed follower, and sole leader."""
    sfc = sfc.reset_index(drop=True)
    dts = sorted(sfc["date"].unique())
    dt_set = set(dts)
    prev_dt = {dts[i]: dts[i - 1] for i in range(1, len(dts))}

    zt_mask = sfc["is_zt"].fillna(False) & (~sfc["is_st"].fillna(False))
    zt_by_dt: dict[str, dict[str, tuple[int, int | None, float]]] = defaultdict(dict)
    sub_z = sfc.loc[zt_mask, ["date", "code6", "streak", "first_seal_hhmm", "amt_yi"]]
    for d, c, stk, hhmm, amt in zip(sub_z["date"], sub_z["code6"], sub_z["streak"], sub_z["first_seal_hhmm"], sub_z["amt_yi"]):
        smin = (int(hhmm) // 100) * 60 + (int(hhmm) % 100) if pd.notna(hhmm) else None
        zt_by_dt[d][c] = (int(stk), smin, float(amt))

    t1_stats: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    with KPL_PATH.open(encoding="utf-8") as f:
        for ln in f:
            obj = json.loads(ln)
            d = str(obj.get("date", ""))[:10]
            if d not in dt_set:
                continue
            zmap = zt_by_dt.get(d, {})
            if not zmap:
                continue
            th_zts: dict[str, set[str]] = defaultdict(set)
            stk_ths: dict[str, set[str]] = defaultdict(set)
            for pl in obj.get("plates", []):
                pn = str(pl.get("plate", "")).strip()
                p_list = [x.strip() for x in pn.split(",") if x.strip() and x.strip() not in NON_THEME] if pn else []
                for s in pl.get("stocks", []):
                    c6 = str(s[0])[:6].zfill(6)
                    if c6 not in zmap:
                        continue
                    ths = set(p_list)
                    r_sh = str(s[2]).strip() if len(s) > 2 else ""
                    r_lg = str(s[3]).strip() if len(s) > 3 else ""
                    if r_lg and r_lg != "无":
                        for part in r_lg.split("+"):
                            m = PAREN_RE.match(part.strip())
                            pm = m.group(1).strip() if m else part.strip()
                            if pm and pm not in NON_THEME:
                                ths.add(pm)
                    if not ths and r_sh and r_sh not in NON_THEME:
                        ths.add(r_sh)
                    stk_ths[c6] = ths
                    for t in ths:
                        th_zts[t].add(c6)
            for c6, (stk, smin, amt) in zmap.items():
                ths = stk_ths.get(c6, set())
                best_th = max(ths, key=lambda t: (len(th_zts[t]), max(zmap[x][0] for x in th_zts[t]))) if ths else ""
                cnt = len(th_zts[best_th]) if best_th else 1
                iso = int(stk >= 2 and cnt <= 1)
                supp, sole = 0, 0
                if best_th and cnt >= 2:
                    peers = [x for x in th_zts[best_th] if x != c6]
                    max_p = max(zmap[x][0] for x in peers)
                    faster = (smin is not None) and any(
                        (zmap[x][0] == stk) and (zmap[x][1] is not None) and (zmap[x][1] < smin - 30) and (zmap[x][2] > amt)
                        for x in peers
                    )
                    if max_p > stk or faster:
                        supp = 1
                    elif stk > max_p:
                        sole = 1
                t1_stats[(d, c6)] = (cnt, iso, supp, sole)

    p_dts = [prev_dt.get(d, "") for d in sfc["date"]]
    c6s = sfc["code6"].tolist()
    cnt_a = np.zeros(len(sfc), dtype=float)
    iso_a = np.zeros(len(sfc), dtype=float)
    sup_a = np.zeros(len(sfc), dtype=float)
    sol_a = np.zeros(len(sfc), dtype=float)
    for i, (pd_, c) in enumerate(zip(p_dts, c6s)):
        v = t1_stats.get((pd_, c))
        if v is not None:
            cnt_a[i], iso_a[i], sup_a[i], sol_a[i] = float(v[0]), float(v[1]), float(v[2]), float(v[3])

    out = sfc.copy()
    out["strongest_theme_zt_cnt"] = cnt_a
    out["isolated_no_followup"] = iso_a
    out["suppressed_follower"] = sup_a
    out["is_theme_sole_leader_with_echo"] = sol_a
    out["theme_struct_sig"] = sol_a - np.maximum(iso_a, sup_a)
    return out


GATE1_BUCKETS_10 = [
    ("独苗孤立连板(>=2板且最强题材<=1涨停)", lambda s: s["isolated_no_followup"] >= 1.0),
    ("身位被卡小弟(高标或早30m+大额封板压制)", lambda s: s["suppressed_follower"] >= 1.0),
    ("结构缺陷合计(独苗孤立或身位被卡)", lambda s: (s["isolated_no_followup"] >= 1.0) | (s["suppressed_follower"] >= 1.0)),
    ("有板块助攻的唯一最高标", lambda s: s["is_theme_sole_leader_with_echo"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    sig = _arr(df, dt_col, lu, "theme_struct_sig")
    flaw = (_arr(df, dt_col, lu, "isolated_no_followup") >= 1.0) | (_arr(df, dt_col, lu, "suppressed_follower") >= 1.0)
    steps = (10.0, 20.0, 35.0) if strat == "1to2" else (5.0, 10.0, 20.0)
    pos = [(f"POS_+{int(w)}", sig * w) for w in steps] + [("POS_VETO_FLAW", np.where(flaw, -999.0, 0.0))]
    rev = [(f"REV_-{int(w)}", -sig * w) for w in steps] + [("REV_BOOST_FLAW", np.where(flaw, 50.0, 0.0))]
    return pos + rev


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    sig = _arr(df, "dt", lu, "theme_struct_sig")
    flaw = (_arr(df, "dt", lu, "isolated_no_followup") >= 1.0) | (_arr(df, "dt", lu, "suppressed_follower") >= 1.0)
    steps = (3.0, 5.0, 8.0, 12.0)
    pos = [(f"POS_+{int(w)}", sig * w) for w in steps] + [("POS_VETO_FLAW", np.where(flaw, -999.0, 0.0))]
    rev = [(f"REV_-{int(w)}", -sig * w) for w in steps] + [("REV_BOOST_FLAW", np.where(flaw, 20.0, 0.0))]
    return pos + rev
