#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m1_sector_v4_loader.py — Build master A-share stock map from sector_v4_library_20261223.
Strictly tagged as POST-HOC SNAPSHOT (事后截面诊断) — NEVER use as a causal PIT signal!
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

V4_DIR = Path("/Users/huaichuaibeimeng/claude-projects/research/themes/sector_v4_library_20261223")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_sector_v4_and_infoblind_20261223/w3_pending8_and_nearmiss")


def _norm6(x: Any) -> str:
    return str(x).strip().split(".")[0].zfill(6)


def _infer_capital_style(row: dict[str, Any]) -> str:
    """Transparent deterministic style label from sector_v4 snapshot facts."""
    txt = str(row.get("render_txt", ""))
    zt2y = row.get("v4_zt2y")
    mcap = row.get("v4_mcap")
    amt20 = row.get("v4_amt20")
    max_bd = row.get("v4_max_bd2y")
    if row["v4_bucket"] not in ("CORE_SINGLE", "CORE_DUAL"):
        return "NON_CORE"
    # Check explicit v4 wording first, fallback to objective turnover/board profile
    has_bm = any(w in txt for w in ("白马", "机构主导", "大盘中军", "公募重仓", "价值蓝筹"))
    has_yz = any(w in txt for w in ("游资", "连板", "妖股", "弹性标的", "短线高活", "接力"))
    if has_bm and not has_yz:
        return "INST_WHITEHORSE"
    if has_yz and not has_bm:
        return "YOUZI_ELASTIC"
    if pd.notna(mcap) and mcap >= 300 and (pd.isna(zt2y) or zt2y <= 6):
        return "INST_WHITEHORSE"
    if (pd.notna(zt2y) and zt2y >= 10) or (pd.notna(max_bd) and max_bd >= 4):
        return "YOUZI_ELASTIC"
    if pd.notna(mcap) and mcap >= 150 and pd.notna(amt20) and amt20 >= 3:
        return "INST_WHITEHORSE"
    return "MIXED_CORE"


def build_sector_v4_map(force: bool = False) -> pd.DataFrame:
    out_pq = OUT_DIR / "sector_v4_master_map.parquet"
    if out_pq.exists() and not force:
        return pd.read_parquet(out_pq)

    handoff_p = V4_DIR / "astock3_final_handoff_20261223.json"
    handoff = json.loads(handoff_p.read_text(encoding="utf-8"))

    core_pools: dict[str, set[str]] = {}
    dual_codes: set[str] = set()
    excl_codes: set[str] = set()
    pack_meta: dict[str, dict[str, Any]] = {}
    render_txt: dict[str, str] = {}
    code_names: dict[str, str] = {}

    for dec_p in sorted(V4_DIR.glob("*/decisions.json")):
        d = json.loads(dec_p.read_text(encoding="utf-8"))
        seg = str(d.get("seg") or dec_p.parent.name)
        for c in d.get("core_codes") or []:
            c6 = _norm6(c)
            core_pools.setdefault(c6, set()).add(seg)
        for dl in d.get("dual_listed") or []:
            c6 = _norm6(dl["code"] if isinstance(dl, dict) else dl)
            dual_codes.add(c6)
            core_pools.setdefault(c6, set()).add(seg)
        for ex in d.get("excluded") or []:
            c6 = _norm6(ex["code"] if isinstance(ex, dict) else ex)
            excl_codes.add(c6)
            if isinstance(ex, dict) and ex.get("name"):
                code_names.setdefault(c6, str(ex["name"]))

        pk_p = dec_p.parent / "pack.json"
        if pk_p.exists():
            pk = json.loads(pk_p.read_text(encoding="utf-8"))
            for tk in ("tier_a", "tier_b"):
                for m in pk.get(tk) or []:
                    c6 = _norm6(m.get("code"))
                    if m.get("name"):
                        code_names.setdefault(c6, str(m["name"]))
                    ex_tgt = m.get("ex_tgt") or [np.nan, np.nan]
                    c60 = float(ex_tgt[0]) if len(ex_tgt) > 0 and ex_tgt[0] is not None else np.nan
                    c250 = float(ex_tgt[1]) if len(ex_tgt) > 1 and ex_tgt[1] is not None else np.nan
                    f25 = m.get("f25") or {}
                    f26 = m.get("f26") or {}
                    prev = pack_meta.get(c6)
                    # Keep highest ex_corr60 record (or tier_a over tier_b)
                    prio_new = (1 if tk == "tier_a" else 0, c60 if np.isfinite(c60) else -9.0)
                    prio_old = (-1, -9.0) if prev is None else prev["_prio"]
                    if prio_new > prio_old:
                        pack_meta[c6] = {
                            "_prio": prio_new,
                            "v4_tier": m.get("tier") or ("A_CORE" if tk == "tier_a" else "B_OTHER"),
                            "v4_seg": seg,
                            "v4_mcap": m.get("mcap"),
                            "v4_amt20": m.get("amt20"),
                            "v4_atr60": m.get("atr60"),
                            "v4_stay6m": m.get("stay6m"),
                            "v4_ex_corr60": c60,
                            "v4_ex_corr250": c250,
                            "v4_zt2y": m.get("zt_2y"),
                            "v4_max_bd2y": m.get("max_bd_2y"),
                            "v4_rev_yoy25": f25.get("yoy"),
                            "v4_rev_yoy26": f26.get("yoy"),
                            "v4_np_yoy26": f26.get("np_yoy"),
                            "v4_gm26": f26.get("gm"),
                            "v4_is_loss26": bool(m.get("is_loss_26q3")) if m.get("is_loss_26q3") is not None else None,
                            "v4_wave_avg": m.get("wave_avg"),
                        }

        rs_p = dec_p.parent / "render_spec.json"
        if rs_p.exists():
            rs = json.loads(rs_p.read_text(encoding="utf-8"))
            for g in (rs.get("groups") or {}).values():
                if not isinstance(g, dict):
                    continue
                for r in g.get("rows") or []:
                    if not isinstance(r, list) or not r:
                        continue
                    m = re.search(r"\b(\d{6})\b", str(r[0]))
                    if m:
                        c6 = m.group(1)
                        txt = " ".join(str(x) for x in r[:4])
                        render_txt[c6] = (render_txt.get(c6, "") + " " + txt)[:500]

    # Blued 42 pool additions from handoff
    blued_add_codes: set[str] = set()
    for seg_nm, items in (handoff.get("blued_42_pool_additions") or {}).items():
        for it in items or []:
            c6 = _norm6(it["code"])
            blued_add_codes.add(c6)
            core_pools.setdefault(c6, set()).add(str(seg_nm))
            if it.get("is_dual"):
                dual_codes.add(c6)
            if it.get("name"):
                code_names.setdefault(c6, str(it["name"]))

    microcap_codes = {_norm6(x["code"]) for x in (handoff.get("microcap_reviewed") or [])}
    unclass_codes = {_norm6(x["code"]) for x in (handoff.get("unclassified_mid_large_pool") or [])}
    conflict_codes = {_norm6(x["code"]) for x in (handoff.get("conflict_hold") or [])}
    st_delist_codes = {_norm6(x["code"]) for x in (handoff.get("st_delist_34_items") or [])}

    all_codes = (
        set(core_pools.keys())
        | dual_codes
        | excl_codes
        | set(pack_meta.keys())
        | microcap_codes
        | unclass_codes
        | conflict_codes
        | st_delist_codes
    )

    rows: list[dict[str, Any]] = []
    for c6 in sorted(all_codes):
        pools = core_pools.get(c6, set())
        if c6 in core_pools:
            bucket = "CORE_DUAL" if (c6 in dual_codes or len(pools) >= 2) else "CORE_SINGLE"
        elif c6 in conflict_codes:
            bucket = "CONFLICT_HOLD"
        elif c6 in unclass_codes:
            bucket = "UNCLASS_MIDLARGE"
        elif c6 in microcap_codes:
            bucket = "MICROCAP"
        elif c6 in st_delist_codes:
            bucket = "ST_DELIST"
        elif c6 in excl_codes:
            bucket = "EXCLUDED_ONLY"
        else:
            bucket = "V4_OTHER"

        pm = pack_meta.get(c6, {})
        rec: dict[str, Any] = {
            "code6": c6,
            "v4_name": code_names.get(c6, ""),
            "v4_bucket": bucket,
            "v4_is_core": bucket in ("CORE_SINGLE", "CORE_DUAL"),
            "v4_pool_cnt": len(pools),
            "v4_is_blued_add": c6 in blued_add_codes,
            "v4_tier": pm.get("v4_tier", "BLUED_ADD" if c6 in blued_add_codes else "NONE"),
            "v4_seg": pm.get("v4_seg", next(iter(pools), "")),
            "v4_mcap": pd.to_numeric(pm.get("v4_mcap"), errors="coerce"),
            "v4_amt20": pd.to_numeric(pm.get("v4_amt20"), errors="coerce"),
            "v4_atr60": pd.to_numeric(pm.get("v4_atr60"), errors="coerce"),
            "v4_stay6m": pd.to_numeric(pm.get("v4_stay6m"), errors="coerce"),
            "v4_ex_corr60": pd.to_numeric(pm.get("v4_ex_corr60"), errors="coerce"),
            "v4_ex_corr250": pd.to_numeric(pm.get("v4_ex_corr250"), errors="coerce"),
            "v4_zt2y": pd.to_numeric(pm.get("v4_zt2y"), errors="coerce"),
            "v4_max_bd2y": pd.to_numeric(pm.get("v4_max_bd2y"), errors="coerce"),
            "v4_rev_yoy25": pd.to_numeric(pm.get("v4_rev_yoy25"), errors="coerce"),
            "v4_rev_yoy26": pd.to_numeric(pm.get("v4_rev_yoy26"), errors="coerce"),
            "v4_np_yoy26": pd.to_numeric(pm.get("v4_np_yoy26"), errors="coerce"),
            "v4_gm26": pd.to_numeric(pm.get("v4_gm26"), errors="coerce"),
            "v4_is_loss26": pm.get("v4_is_loss26"),
            "v4_wave_avg": pd.to_numeric(pm.get("v4_wave_avg"), errors="coerce"),
            "render_txt": render_txt.get(c6, ""),
        }
        rec["v4_capital_style"] = _infer_capital_style(rec)
        rec.pop("render_txt", None)
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_parquet(out_pq, index=False)
    print(f"[m1] saved {out_pq} rows={len(df)}")
    print("  buckets:", df["v4_bucket"].value_counts().to_dict())
    print("  styles:", df["v4_capital_style"].value_counts().to_dict())
    return df


if __name__ == "__main__":
    build_sector_v4_map(force=True)
