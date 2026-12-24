#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v4_parser.py — Parse ALL 215 Sector V4 subsectors into per-stock snapshot table (事后截面诊断)."""
from __future__ import annotations

import json, os, re, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

V4_BASE = Path("/Users/huaichuaibeimeng/claude-projects/research/themes/sector_v4_library_20261223")
CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def _safe_float(v: Any) -> float:
    try:
        return float(v) if v is not None else np.nan
    except Exception:
        return np.nan


def _parse_style_flags(text: str) -> dict[str, int]:
    return {
        "txt_baima": int(any(w in text for w in ("白马", "中军", "总龙头", "核心龙头", "大市值", "稳健", "红利", "权重"))),
        "txt_youzi": int(any(w in text for w in ("游资", "连板", "妖股", "情绪", "高弹性", "弹性", "补涨", "题材", "炒作", "次新"))),
        "txt_inst": int(any(w in text for w in ("机构", "趋势", "业绩", "放量", "高景气", "北向"))),
        "txt_cangu": int(any(w in text for w in ("参股", "映射", "边缘", "跨界", "非主营", "纯度不足", "转型"))),
        "txt_hi_y": int("hi-y" in text),
        "txt_hi_b": int("hi-b" in text),
    }


def _quant_style(mcap: float, amt20: float, zt2y: float, maxbd: float) -> str:
    if np.isnan(mcap):
        return "UNKNOWN"
    if mcap >= 300 and amt20 >= 5 and (np.isnan(maxbd) or maxbd <= 2):
        return "白马大中军"
    if (not np.isnan(maxbd) and maxbd >= 4) or (not np.isnan(zt2y) and zt2y >= 15):
        return "游资连板"
    if mcap < 40 or (not np.isnan(amt20) and amt20 < 0.8):
        return "微盘低流动"
    if mcap >= 80 and (not np.isnan(amt20) and amt20 >= 2.0):
        return "趋势弹性"
    return "中小活跃"


def build_v4_stock_table(out_csv: Path | None = None) -> pd.DataFrame:
    subdirs = sorted([d for d in os.listdir(V4_BASE) if (V4_BASE / d / "decisions.json").exists()])
    recs: dict[str, dict[str, Any]] = {}

    def _get(c: str) -> dict[str, Any]:
        c = str(c).zfill(6)
        if c not in recs:
            recs[c] = {
                "code6": c, "core_segs": set(), "dual_segs": set(), "excl_segs": set(),
                "excl_buckets": set(), "l1s": set(), "has_hk_anchor": 0,
                "ex60_core": [], "ex250_core": [], "ex60_any": [], "ex250_any": [],
                "stay6m": [], "wave_avg": [], "mcap": np.nan, "amt20": np.nan, "atr60": np.nan,
                "ytd": np.nan, "ret6m": np.nan, "zt_2y": np.nan, "max_bd_2y": np.nan,
                "f26_yoy": np.nan, "f26_np": np.nan, "f26_np_yoy": np.nan, "f26_gm": np.nan,
                "f25_np": np.nan, "is_loss_26q3": np.nan,
                "txt_baima": 0, "txt_youzi": 0, "txt_inst": 0, "txt_cangu": 0,
                "txt_hi_y": 0, "txt_hi_b": 0, "in_pack_core": 0, "in_pack_any": 0,
            }
        return recs[c]

    for sd in subdirs:
        p = V4_BASE / sd
        dec = json.loads((p / "decisions.json").read_text(encoding="utf-8"))
        seg = dec.get("seg", sd)
        l1 = dec.get("l1", "")
        has_hk = 1 if len(dec.get("hk_overseas", []) or []) > 0 else 0
        core_set = {str(x).zfill(6) for x in dec.get("core_codes", []) or []}
        for c in core_set:
            r = _get(c)
            r["core_segs"].add(seg)
            if l1: r["l1s"].add(l1)
            r["has_hk_anchor"] = max(r["has_hk_anchor"], has_hk)
        for d in dec.get("dual_listed", []) or []:
            c = str(d.get("code", "")).zfill(6)
            if len(c) == 6 and c.isdigit():
                r = _get(c)
                r["dual_segs"].add(seg)
                if l1: r["l1s"].add(l1)
                r["has_hk_anchor"] = max(r["has_hk_anchor"], has_hk)
        for ex in dec.get("excluded", []) or []:
            c = str(ex.get("code", "")).zfill(6)
            if len(c) == 6 and c.isdigit():
                r = _get(c)
                r["excl_segs"].add(seg)
                r["excl_buckets"].add(str(ex.get("dest_bucket", "MISSING")))

        pk_p = p / "pack.json"
        if pk_p.exists():
            pk = json.loads(pk_p.read_text(encoding="utf-8"))
            for grp in ("tier_a", "tier_b"):
                for it in pk.get(grp, []) or []:
                    c = str(it.get("code", "")).zfill(6)
                    if not (len(c) == 6 and c.isdigit()): continue
                    r = _get(c)
                    r["in_pack_any"] = 1
                    ex_t = it.get("ex_tgt") or [None, None]
                    e60, e250 = _safe_float(ex_t[0] if len(ex_t) > 0 else None), _safe_float(ex_t[1] if len(ex_t) > 1 else None)
                    if np.isfinite(e60): r["ex60_any"].append(e60)
                    if np.isfinite(e250): r["ex250_any"].append(e250)
                    if c in core_set:
                        r["in_pack_core"] = 1
                        if np.isfinite(e60): r["ex60_core"].append(e60)
                        if np.isfinite(e250): r["ex250_core"].append(e250)
                        if np.isfinite(_safe_float(it.get("stay6m"))): r["stay6m"].append(_safe_float(it.get("stay6m")))
                        if np.isfinite(_safe_float(it.get("wave_avg"))): r["wave_avg"].append(_safe_float(it.get("wave_avg")))
                    for dst, src in [("mcap","mcap"),("amt20","amt20"),("atr60","atr60"),("ytd","ytd"),("ret6m","ret6m"),("zt_2y","zt_2y"),("max_bd_2y","max_bd_2y")]:
                        val = _safe_float(it.get(src))
                        if np.isfinite(val) and np.isnan(r[dst]): r[dst] = val
                    f26, f25 = it.get("f26") or {}, it.get("f25") or {}
                    for dst, src in [("f26_yoy","yoy"),("f26_np","np"),("f26_np_yoy","np_yoy"),("f26_gm","gm")]:
                        val = _safe_float(f26.get(src))
                        if np.isfinite(val) and np.isnan(r[dst]): r[dst] = val
                    v25np = _safe_float(f25.get("np"))
                    if np.isfinite(v25np) and np.isnan(r["f25_np"]): r["f25_np"] = v25np
                    if it.get("is_loss_26q3") is not None and np.isnan(r["is_loss_26q3"]):
                        r["is_loss_26q3"] = int(bool(it.get("is_loss_26q3")))

        rs_p = p / "render_spec.json"
        if rs_p.exists():
            rs = json.loads(rs_p.read_text(encoding="utf-8"))
            for gk, gv in (rs.get("groups") or {}).items():
                if gk == "hk": continue
                banner = str(gv.get("banner", ""))
                is_core_grp = (gk != "p0")
                for row in gv.get("rows", []) or []:
                    if not row: continue
                    m = CODE_RE.search(str(row[0]))
                    if not m: continue
                    c = m.group(1)
                    if c not in core_set and not is_core_grp:
                        pass
                    r = _get(c)
                    txt = (banner + " " + " ".join(str(x) for x in row[:5])) if is_core_grp else " ".join(str(x) for x in row[:5])
                    fl = _parse_style_flags(txt)
                    for fk, fv in fl.items():
                        r[fk] = max(r[fk], fv)

    # Handoff final files (microcap, conflict, unclassified, blued_42 additions, st/delist)
    fh = json.loads((V4_BASE / "astock3_final_handoff_20261223.json").read_text(encoding="utf-8"))
    hp = json.loads((V4_BASE / "astock3_handoff_proposal.json").read_text(encoding="utf-8"))
    micro_set = {str(x["code"]).zfill(6) for x in fh.get("microcap_reviewed", [])} | {str(x["code"]).zfill(6) for x in hp.get("microcap", [])}
    uncl_set = {str(x["code"]).zfill(6) for x in fh.get("unclassified_mid_large_pool", [])} | {str(x["code"]).zfill(6) for x in fh.get("conflict_hold", [])}
    st_set = {str(x["code"]).zfill(6) for x in fh.get("st_delist_34_items", [])}
    blued_set = set()
    for seg_k, lst in (fh.get("blued_42_pool_additions") or {}).items():
        for x in (lst if isinstance(lst, list) else []):
            c = str(x.get("code", x) if isinstance(x, dict) else x).zfill(6)
            if len(c) == 6 and c.isdigit(): blued_set.add(c)
    for c in micro_set | uncl_set | st_set | blued_set:
        _get(c)

    rows = []
    for c, r in recs.items():
        n_core = len(r["core_segs"])
        n_dual = len(r["dual_segs"])
        if n_core >= 2 or (n_core >= 1 and n_dual >= 1) or n_dual >= 2:
            status = "DUAL"
        elif n_core == 1:
            status = "CORE"
        elif c in micro_set or ("microcap" in r["excl_buckets"] and len(r["excl_buckets"] - {"microcap"}) == 0):
            status = "MICROCAP"
        elif c in uncl_set or ("uncertain" in r["excl_buckets"]):
            status = "UNCERTAIN"
        elif c in blued_set:
            status = "BLUED_42_ADD"
        elif len(r["excl_segs"]) > 0:
            status = "EXCLUDED_ONLY"
        else:
            status = "NOT_IN_V4"

        e60 = np.max(r["ex60_core"]) if r["ex60_core"] else (np.max(r["ex60_any"]) if r["ex60_any"] else np.nan)
        e250 = np.max(r["ex250_core"]) if r["ex250_core"] else (np.max(r["ex250_any"]) if r["ex250_any"] else np.nan)
        turnaround = int(np.isfinite(r["f26_np"]) and np.isfinite(r["f25_np"]) and r["f26_np"] > 0 and r["f25_np"] <= 0)
        qstyle = _quant_style(r["mcap"], r["amt20"], r["zt_2y"], r["max_bd_2y"])
        if r["txt_baima"] and not r["txt_youzi"]:
            tstyle = "白马中军"
        elif r["txt_youzi"] and not r["txt_baima"]:
            tstyle = "游资弹性"
        elif r["txt_baima"] and r["txt_youzi"]:
            tstyle = "龙头弹性混合"
        elif r["txt_cangu"]:
            tstyle = "参股映射"
        elif r["txt_inst"]:
            tstyle = "机构趋势"
        else:
            tstyle = "未标"

        rows.append({
            "code6": c, "v4_status": status, "v4_subsector_cnt": n_core,
            "v4_dual_cnt": n_dual, "v4_excl_cnt": len(r["excl_segs"]),
            "v4_l1_cat": sorted(r["l1s"])[0] if r["l1s"] else "",
            "v4_core_segs": "|".join(sorted(r["core_segs"])),
            "v4_excl_buckets": "|".join(sorted(r["excl_buckets"])),
            "v4_in_blued_add": int(c in blued_set),
            "v4_in_micro_handoff": int(c in micro_set),
            "v4_in_st_delist": int(c in st_set),
            "v4_has_hk_anchor": r["has_hk_anchor"],
            "v4_ex_corr_60": round(float(e60), 4) if np.isfinite(e60) else np.nan,
            "v4_ex_corr_250": round(float(e250), 4) if np.isfinite(e250) else np.nan,
            "v4_retention_rate": round(float(np.mean(r["stay6m"])), 2) if r["stay6m"] else np.nan,
            "v4_wave_avg": round(float(np.mean(r["wave_avg"])), 2) if r["wave_avg"] else np.nan,
            "v4_mcap": r["mcap"], "v4_amt20": r["amt20"], "v4_atr60": r["atr60"],
            "v4_ytd": r["ytd"], "v4_ret6m": r["ret6m"],
            "v4_zt_2y": r["zt_2y"], "v4_max_bd_2y": r["max_bd_2y"],
            "v4_rev_yoy_26q3": r["f26_yoy"], "v4_np_26q3": r["f26_np"],
            "v4_np_yoy_26q3": r["f26_np_yoy"], "v4_gm_26q3": r["f26_gm"],
            "v4_is_loss_26q3": r["is_loss_26q3"], "v4_turnaround_26q3": turnaround,
            "v4_txt_baima": r["txt_baima"], "v4_txt_youzi": r["txt_youzi"],
            "v4_txt_inst": r["txt_inst"], "v4_txt_cangu": r["txt_cangu"],
            "v4_txt_hi_y": r["txt_hi_y"], "v4_txt_hi_b": r["txt_hi_b"],
            "v4_txt_style": tstyle, "v4_quant_style": qstyle,
        })
    df = pd.DataFrame(rows).sort_values("code6").reset_index(drop=True)
    if out_csv is not None:
        df.to_csv(out_csv, index=False)
    print(f"[v4_parser] subsectors={len(subdirs)} | unique_codes={len(df)} | status={df['v4_status'].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "v4_stock_features.csv"
    build_v4_stock_table(out)
