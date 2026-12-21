#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_step2_helpers.py — Candidate selectors & record builder for Step 2."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd

from _w2_eval_engine import eval_basket_forward


def build_signal_rows(ctx: dict[str, Any], scope: str, mode: str) -> list[dict[str, Any]]:
    """Expand c1_2y_signals_ssot into (sig, l3_id) pairs for Top1 or Top3."""
    c1 = ctx["c1"]
    if scope == "ZSXQ_FULL15":
        sub = c1[c1["has_zsxq"] & (c1["avail_days"] >= 15)]
    elif scope == "ALL_FULL15":
        sub = c1[c1["avail_days"] >= 15]
    elif scope == "C1_ZSXQ_FULL15":
        sub = c1[c1["c1_buy"] & c1["has_zsxq"] & (c1["avail_days"] >= 15)]
    elif scope == "ALL_OPENED":
        sub = c1[c1["avail_days"] >= 1]
    else:
        raise ValueError(scope)
    seg2id, d2i = ctx["seg2id"], ctx["d2i"]
    out = []
    for r in sub.itertuples(index=False):
        if r.trade_date not in d2i:
            continue
        lids = [r.l3_id_1]
        if mode == "Top3":
            for nm in (r.l3_name_2, r.l3_name_3):
                lid = seg2id.get(str(nm or "").strip())
                if lid and lid not in lids:
                    lids.append(lid)
        for rk, lid in enumerate(lids, 1):
            out.append({
                "trade_date": r.trade_date, "buy_date": r.buy_date, "ym": r.ym,
                "ti_sig": d2i[r.trade_date], "avail": int(r.avail_days),
                "l3_id": lid, "l3_rk": rk, "group": ctx["l3_group"].get(lid, "其他"),
                "c1_buy": bool(r.c1_buy), "has_zsxq": bool(r.has_zsxq),
            })
    return out


def run_selector(
    ctx: dict[str, Any],
    sig_rows: list[dict[str, Any]],
    pick_fn: Callable[[dict[str, Any]], list[str] | None],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run selector across sig_rows, returning paired trade+track records & stats."""
    d2i, c2j, hs = ctx["d2i"], ctx["c2j"], ctx["hs300_arr"]
    trk_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
    recs = []
    n_picked = 0
    for sr in sig_rows:
        ti, lid, av = sr["ti_sig"], sr["l3_id"], sr["avail"]
        key = (sr["trade_date"], lid)
        if key not in trk_cache:
            trk_cache[key] = eval_basket_forward(ctx, ti, ctx["l3_js"][lid], av)
        trk = trk_cache[key]
        if trk is None:
            continue
        codes = pick_fn(sr)
        if not codes:
            continue
        js = np.array([c2j[c] for c in codes if c in c2j], dtype=np.int32)
        ev = eval_basket_forward(ctx, ti, js, av)
        if ev is None:
            continue
        n_picked += 1
        p0 = hs[ti]
        pend_idx = min(ti + 15, len(hs) - 1)
        rec = {
            **sr,
            "picked_codes": ",".join(codes),
            "hs300_p0": float(p0) if np.isfinite(p0) else np.nan,
            "hs300_p_end": float(hs[pend_idx]) if np.isfinite(hs[pend_idx]) else np.nan,
            **ev,
        }
        for hz in ("max15", "d3", "d5", "d10", "d15", "live"):
            rec[f"trk_{hz}_r0"] = trk[f"{hz}_r0"]
        recs.append(rec)
    return recs, {"n_sig": len(sig_rows), "n_picked": n_picked}
