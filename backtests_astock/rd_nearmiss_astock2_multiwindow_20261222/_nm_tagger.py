#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_nm_tagger.py — Multi-window astock2 resonance tagger (Exact L3 & Broad L1/KPL)."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from _nm_kpl_map import lookup_pit_plate, map_kpl_plate_to_l1s


def build_code_maps(l3_info: dict[str, dict[str, Any]]) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, bool]]:
    code_to_l3: dict[str, set[str]] = {}
    code_to_l1: dict[str, set[str]] = {}
    code_tech: dict[str, bool] = {}
    for l3_id, info in l3_info.items():
        l1 = info["l1"]
        is_ta = bool(info.get("is_table_a", False))
        for c in info["codes"]:
            c6 = str(c).zfill(6)
            code_to_l3.setdefault(c6, set()).add(l3_id)
            code_to_l1.setdefault(c6, set()).add(l1)
            code_tech[c6] = code_tech.get(c6, False) or is_ta
    return code_to_l3, code_to_l1, code_tech


def _day_sets(dsig: dict[str, dict[str, Any]], d: str, l3_info: dict[str, dict[str, Any]]) -> tuple[set[str], set[str], set[str], set[str]]:
    rec = dsig.get(d)
    if not rec:
        return set(), set(), set(), set()
    ai = list(rec.get("ai_list") or [])
    l3_1 = set(ai[:1])
    l3_3 = set(ai[:3])
    l1_1 = {l3_info[x]["l1"] for x in l3_1 if x in l3_info}
    l1_3 = {l3_info[x]["l1"] for x in l3_3 if x in l3_info}
    return l3_1, l3_3, l1_1, l1_3


def tag_multiwindow(
    df: pd.DataFrame,
    daily_sig: dict[str, dict[str, Any]],
    l3_info: dict[str, dict[str, Any]],
    auc_by_dt: dict[str, dict[str, Any]],
    zt_exact: dict,
    zt_by_code: dict,
    plate_col: str | None = None,
) -> pd.DataFrame:
    """Attach all 6 timing windows x {L3_Exact, Broad_L1_KPL, Broad_Only} tags."""
    cal = sorted(daily_sig.keys())
    pos = {d: i for i, d in enumerate(cal)}
    c2l3, c2l1, c_tech = build_code_maps(l3_info)

    # Precompute daily sets for fast lookup
    ds_cache = {d: _day_sets(daily_sig, d, l3_info) for d in cal}

    recs = []
    for r in df.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd = str(r.sig_date)[:10]
        c6 = str(r.code6).zfill(6)
        pl = lookup_pit_plate(c6, sd, zt_exact, zt_by_code)
        if not pl and plate_col and hasattr(r, plate_col):
            pl = str(getattr(r, plate_col) or "").strip()

        my_l3 = c2l3.get(c6, set())
        my_l1_core = c2l1.get(c6, set())
        my_l1_kpl = map_kpl_plate_to_l1s(pl)
        my_l1_all = my_l1_core | my_l1_kpl
        in_l3 = bool(my_l3)
        is_tech = bool(c_tech.get(c6, False))

        # Locate sig_date in astock2 calendar (strictly <= sd < bd)
        idx = pos.get(sd, -1)
        if idx < 0:
            # Find latest date < bd
            cands = [i for i, d in enumerate(cal) if d < bd]
            idx = cands[-1] if cands else -1

        def _hit_window(day_indices: list[int]) -> tuple[bool, bool, bool, bool, int, int]:
            h3_1 = h3_3 = h1_1 = h1_3 = False
            cnt1 = cnt3 = 0
            for j in day_indices:
                if 0 <= j < len(cal):
                    l3_1, l3_3, l1_1, l1_3 = ds_cache[cal[j]]
                    m3_1 = bool(my_l3 & l3_1)
                    m3_3 = bool(my_l3 & l3_3)
                    m1_1 = bool(my_l1_all & l1_1)
                    m1_3 = bool(my_l1_all & l1_3)
                    h3_1 |= m3_1
                    h3_3 |= m3_3
                    h1_1 |= m1_1
                    h1_3 |= m1_3
                    cnt1 += int(m1_1)
                    cnt3 += int(m1_3)
            return h3_1, h3_3, h1_1, h1_3, cnt1, cnt3

        # 1. TodayPush (sig_date = T-1, known before T0 09:25)
        t0p = _hit_window([idx] if idx >= 0 else [])
        # 2. PrevPush (sig_date = T-2, yesterday's push, strict PIT)
        p1p = _hit_window([idx - 1] if idx >= 1 else [])
        # 3. PrevOrToday ({T-2, T-1}, strict PIT)
        u2p = _hit_window([j for j in (idx - 1, idx) if j >= 0])
        # 4. Past5d ([T-5 .. T-1], strict PIT)
        p5p = _hit_window([j for j in range(idx - 4, idx + 1) if j >= 0])
        # 5. Past5d_Only ([T-5 .. T-2] strictly excluding T-1)
        p5o = _hit_window([j for j in range(idx - 4, idx) if j >= 0])
        # 6. T0_Close_Lookahead (sig_date == T0, POST-CLOSE LOOKAHEAD REF ONLY)
        idx_t0 = pos.get(bd, -1)
        t0c = _hit_window([idx_t0] if idx_t0 >= 0 else [])
        # 7. T0_0925_Auc (strict PIT at T0 09:25)
        auc = auc_by_dt.get(bd, {})
        a_l3_1 = bool(my_l3 & auc.get("l3_top1", set()))
        a_l3_3 = bool(my_l3 & auc.get("l3_top3", set()))
        a_l1_1 = bool(my_l1_all & auc.get("l1_top1", set()))
        a_l1_3 = bool(my_l1_all & auc.get("l1_top3", set()))

        recs.append({
            "pit_plate": pl, "in_l3_pool": in_l3, "is_tech_a": is_tech, "has_l1_map": bool(my_l1_all),
            "l3_today_t1": t0p[0], "l3_today_t3": t0p[1], "b1_today_t1": t0p[2], "b1_today_t3": t0p[3],
            "l3_prev_t1": p1p[0], "l3_prev_t3": p1p[1], "b1_prev_t1": p1p[2], "b1_prev_t3": p1p[3],
            "l3_u2d_t1": u2p[0], "l3_u2d_t3": u2p[1], "b1_u2d_t1": u2p[2], "b1_u2d_t3": u2p[3],
            "l3_p5d_t1": p5p[0], "l3_p5d_t3": p5p[1], "b1_p5d_t1": p5p[2], "b1_p5d_t3": p5p[3],
            "b1_p5d_t1_ge2": p5p[4] >= 2, "b1_p5d_t3_ge2": p5p[5] >= 2,
            "l3_p5only_t1": p5o[0] and (not t0p[0]), "l3_p5only_t3": p5o[1] and (not t0p[1]),
            "b1_p5only_t1": p5o[2] and (not t0p[2]), "b1_p5only_t3": p5o[3] and (not t0p[3]),
            "l3_auc0925_t1": a_l3_1, "l3_auc0925_t3": a_l3_3, "b1_auc0925_t1": a_l1_1, "b1_auc0925_t3": a_l1_3,
            "l3_t0close_t1_LA": t0c[0], "l3_t0close_t3_LA": t0c[1], "b1_t0close_t1_LA": t0c[2], "b1_t0close_t3_LA": t0c[3],
        })
    tdf = pd.DataFrame(recs)
    out = df.reset_index(drop=True).copy()
    for c in tdf.columns:
        out[c] = tdf[c].values
    return out
