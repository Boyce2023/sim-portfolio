#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g23_helpers.py — Paradigms (Soft/FakePen/FakeVeto/StrongDay), T-1 StrongDay & Marginal Anatomy helpers."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _g_common import SFC_PQ, normalize_factor_for_injection
from _t1_gate23_helpers import calc_marginal_trade_stats, judge_ladder_gate23  # noqa: F401


def build_strong_day_lookup() -> dict[tuple[str, str], bool]:
    """Strictly T-1 PIT sector main-up strong-day lookup: (sig_date, code6) -> True if SW2 ZT cnt >= 3 or mkt ZT >= 60."""
    from _t1_common import load_sw_map
    sw = load_sw_map()
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "is_zt", "mkt"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & sfc["is_zt"].fillna(False)].copy()
    sfc = sfc.merge(sw[["code6", "sw2"]], on="code6", how="left")
    sfc["sw2"] = sfc["sw2"].fillna("未分类")
    sw_cnt = sfc.groupby(["date", "sw2"])["code6"].transform("count")
    mkt_cnt = sfc.groupby("date")["code6"].transform("count")
    sfc["strong"] = ((sfc["sw2"] != "未分类") & (sw_cnt >= 3)) | (mkt_cnt >= 75)
    sub = sfc[sfc["strong"]]
    return {(r.date, r.code6): True for r in sub[["date", "code6"]].itertuples(index=False)}


def make_variant_specs(
    v_raw: np.ndarray, is_bin: bool, is_neg_flag: bool, strong_mask: np.ndarray, is_20cm: bool = False,
    is_rank: bool = False,
) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """Return list of (variant_name, score_delta_vec, extra_keep_mask_or_None)."""
    s_norm = normalize_factor_for_injection(v_raw, is_bin)
    fin = np.isfinite(v_raw)
    if is_rank:
        s_auth = 1.0 - np.clip(s_norm, 0.0, 1.0)
        vals = v_raw[fin]
        q75 = float(np.percentile(vals, 75)) if len(vals) else 999.0
        is_fake = fin & (v_raw >= max(5.0, q75))
    elif is_neg_flag:
        s_auth = 1.0 - np.clip(s_norm, 0.0, 1.0)
        is_fake = fin & (v_raw > 0.5)
    else:
        s_auth = s_norm
        if is_bin:
            is_fake = fin & (v_raw <= 0.5)
        else:
            vals = v_raw[fin]
            q25 = float(np.percentile(vals, 25)) if len(vals) else 0.0
            is_fake = (~fin) | (v_raw <= max(0.0, q25) if (len(vals) and (vals == 0).mean() > 0.2) else v_raw <= q25)

    w_pos = [3.0, 5.0, 8.0, 10.0] if is_20cm else [5.0, 10.0, 15.0, 25.0]
    w_pen = -5.0 if is_20cm else -10.0
    specs: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for w in w_pos:
        specs.append((f"POS_+{int(w)}", s_auth * w, None))
    for w in w_pos:
        specs.append((f"REV_-{int(w)}", -s_auth * w, None))
    specs.append(("REV_VETO", np.zeros_like(s_auth), s_auth <= 0.5))
    specs.append((f"ALT_PEN_FAKE_{int(w_pen)}", np.where(is_fake, w_pen, 0.0), None))
    specs.append(("ALT_VETO_FAKE", np.zeros_like(s_auth), ~is_fake))
    specs.append((f"ALT_STRONG_PEN_{int(w_pen)}", np.where(is_fake & strong_mask, w_pen, 0.0), None))
    specs.append(("ALT_STRONG_VETO", np.zeros_like(s_auth), ~(is_fake & strong_mask)))
    return specs


def extract_marginal_rows(
    strat: str, factor: str, variant: str, base_pk: pd.DataFrame | None, var_pk: pd.DataFrame | None,
    dt_col: str = "dt", c6_col: str = "c6", name_col: str = "name", ret_col: str = "net_ret_080",
) -> list[dict[str, Any]]:
    bmap = {(str(r[0])[:10], str(r[1]).zfill(6)): (str(r[2]), float(r[3]))
            for r in base_pk[[dt_col, c6_col, name_col, ret_col]].itertuples(index=False)} if (base_pk is not None and not base_pk.empty) else {}
    vmap = {(str(r[0])[:10], str(r[1]).zfill(6)): (str(r[2]), float(r[3]))
            for r in var_pk[[dt_col, c6_col, name_col, ret_col]].itertuples(index=False)} if (var_pk is not None and not var_pk.empty) else {}
    out = []
    for k in sorted(set(bmap) - set(vmap)):
        out.append({"strategy": strat, "factor": factor, "variant": variant, "act": "DROP", "buy_date": k[0], "code6": k[1], "name": bmap[k][0], "net_ret_080%": round(bmap[k][1] * 100.0, 2)})
    for k in sorted(set(vmap) - set(bmap)):
        out.append({"strategy": strat, "factor": factor, "variant": variant, "act": "ADD", "buy_date": k[0], "code6": k[1], "name": vmap[k][0], "net_ret_080%": round(vmap[k][1] * 100.0, 2)})
    return out
