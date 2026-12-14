#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l51_wideband_helper.py — Read-only L5.1 wide-band backup (ONLY 2 proven positive-EV rules; ZERO narrow mutation)."""
from __future__ import annotations

from typing import Any
import numpy as np

# Frozen 2-rule backup spec (2021-2026 D15 + 2026 blind OOS verified: EW 106.97x->112.56x, 2S 69.54x->86.24x, 1S 552.88x->611.00x).
# Unmarked candidates are ALWAYS strict narrow L5.1. Backup only fires when narrow L5.1 has no buy.
WIDEBAND_SPEC: dict[str, Any] = {
    "pb_hn_hi": 15.0,          # Narrow < +10%; Backup [+10%, +15%) with pre-veto >= 105 & -2/1% soft slope >= 95
    "pb_hn_min_pre": 105.0,
    "vol1d_prev_lo": 1.35,     # Narrow veto prev<1.5 & avm>=1.8; Backup ONLY prev in [1.35, 1.50) (3/3 WR 100%)
}


def collect_eod_wide_candidates(
    cands: list[dict[str, Any]],
    qm: dict[str, Any],
    apply_row_l48_fn: Any,
    thr: float = 95.0,
    pol_min_n: int = 2,
    vol1d_avm_min: float = 1.8,
    vol1d_prev_avm_max: float = 1.5,
    max_items: int = 5,
) -> list[dict[str, Any]]:
    """Return read-only backup candidates for ONLY the 2 proven positive-EV wide-band rules."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _pack(r: dict[str, Any], wide_key: str, wide_tag: str, eff_sc: float, raw_sc: float) -> None:
        cs = str(r.get("code") or "").zfill(6)
        if cs in seen:
            return
        seen.add(cs)
        cl = float(r.get("close_raw") or 0.0)
        br = str(r.get("branch") or r.get("strat") or "")
        out.append({
            "code": cs, "ticker": str(r.get("ticker") or cs), "name": str(r.get("name") or cs),
            "branch": br, "strat": br, "strategy_cn": str(r.get("strategy_cn") or br),
            "sw2": str(r.get("sw2") or ""), "close_raw": round(cl, 4),
            "amt_yi": round(float(r.get("amt_yi") or 0.0), 2),
            "score_effective": round(float(eff_sc), 2), "score_raw": round(float(raw_sc), 2),
            "wide_key": wide_key, "wide_tag": wide_tag,
            "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5,
            "sweet_lo": round(cl * 0.98, 2) if cl > 0 else 0.0,
            "sweet_hi": round(cl * 1.045, 2) if cl > 0 else 0.0,
        })

    # 1. High-score PB holder-num soft slope [+10%, +15%)
    for r in cands:
        if str(r.get("branch") or r.get("strat") or "") != "PB" or bool(r.get("passed")):
            continue
        dt = r.get("l50_detail") or {}
        if not dt.get("vetoed") or dt.get("hn_chg") is None or dt.get("sc_before_hn_veto") is None:
            continue
        hn_f, sc_f = float(dt["hn_chg"]), float(dt["sc_before_hn_veto"])
        if 10.0 <= hn_f < float(WIDEBAND_SPEC["pb_hn_hi"]) and sc_f >= float(WIDEBAND_SPEC["pb_hn_min_pre"]):
            eff = sc_f - min(max((hn_f - 5.0) * 2.0, 0.0), 30.0)
            if eff >= thr:
                avm_c, avm_p = r.get("avm20_l51"), r.get("prev_avm20_l51")
                if not (avm_c is not None and avm_p is not None and np.isfinite(avm_c) and np.isfinite(avm_p) and float(avm_p) < vol1d_prev_avm_max and float(avm_c) >= vol1d_avm_min):
                    _pack(r, "WIDE_PB_HN", f"PB股东户数+{hn_f:.1f}%[宽口径+10%至+15%]", eff, sc_f)

    # 2. Non-POL Day-1 volume spike prev_avm in [1.35, 1.50)
    for r in cands:
        if str(r.get("blocked_reason") or "") != "NONPOL_VOL1D_FIRST_SPIKE":
            continue
        avm_c, avm_p = r.get("avm20_l51"), r.get("prev_avm20_l51")
        if avm_c is None or avm_p is None or not (np.isfinite(avm_c) and np.isfinite(avm_p)):
            continue
        ap = float(avm_p)
        sc_pre_v = float((r.get("breakdown") or {}).get("score_before_vol1d", 0.0) or 0.0)
        if sc_pre_v >= thr and ap >= float(WIDEBAND_SPEC["vol1d_prev_lo"]):
            _pack(r, "WIDE_VOL1D_PREV", f"前日量比{ap:.2f}x[宽口径1.35至1.50]", sc_pre_v, sc_pre_v)

    out.sort(key=lambda x: (-float(x["score_effective"]), str(x["code"])))
    return out[:max_items]


def format_eod_wide_line(wide_cands: list[dict[str, Any]], max_show: int = 3) -> str:
    if not wide_cands:
        return ""
    segs = [f"{w['branch']} {w['code']}{w['name']}({float(w['score_raw']):.2f}分，{w['wide_tag']}，甜区{float(w['sweet_lo']):.2f}至{float(w['sweet_hi']):.2f})" for w in wide_cands[:max_show]]
    return "【宽口径补位(窄口径优先，仅放宽1项)】" + " | ".join(segs) + "。"


def evaluate_0925_wide_candidates(
    narrow_cands: list[dict[str, Any]], wide_cands: list[dict[str, Any]], quotes: dict[str, dict[str, Any]], is_20cm_fn: Any, max_show: int = 3,
) -> list[dict[str, Any]]:
    """Evaluate 09:25 live quotes for the 2 proven wide-band backup rules within [-2.0%, +4.5%]."""
    from decimal import Decimal, ROUND_HALF_UP
    hits, seen = [], set()
    for w in wide_cands or []:
        c6 = str(w.get("code") or "").zfill(6)
        q = quotes.get(c6)
        if (not q) or (c6 in seen):
            continue
        px, base = float(q.get("open") or 0.0), float(q.get("prev_close") or w.get("close_raw") or 0.0)
        if px <= 0 or base <= 0:
            continue
        mult = Decimal("1.20") if is_20cm_fn(c6) else Decimal("1.10")
        zt_px = float((Decimal(str(round(base, 4))) * mult).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        gap = round((px / base - 1.0) * 100.0, 2)
        if (-2.0 - 1e-6 <= gap <= 4.5 + 1e-6) and (px < zt_px - 1e-6):
            seen.add(c6)
            hits.append({"code": c6, "name": str(w.get("name") or c6), "branch": str(w.get("branch") or ""), "score": round(float(w.get("score_raw") or 0.0), 2), "gap": gap, "px": round(px, 2), "wide_key": str(w.get("wide_key") or "WIDE"), "wide_tag": str(w.get("wide_tag") or "")})
    return hits[:max_show]


def format_0925_wide_line(wide_hits: list[dict[str, Any]]) -> str:
    if not wide_hits:
        return ""
    segs = [f"{h['branch']} {h['code']}{h['name']}({h['score']:.2f}分，开盘{h['gap']:+.2f}%/{h['px']:.2f}元，{h['wide_tag']})" for h in wide_hits]
    return "【宽口径09:25补位(窄口径无买单，仅放宽1项)】" + " | ".join(segs) + "。"
