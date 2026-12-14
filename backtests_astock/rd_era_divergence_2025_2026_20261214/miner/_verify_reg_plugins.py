#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_reg_plugins.py — Fast 5-period + turnover verification for mined F004..F039 plugins."""
from __future__ import annotations

import importlib.util
import sys
from typing import Any

import pandas as pd

from _miner_common import SIM, eval_dew_spread_5seg
from _verify_reg_g23 import verify_reg_g23

FLAB_DIR = SIM / "factor_lab"
G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
for _p in (FLAB_DIR, G14_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _kit_core as kc  # noqa: E402
from _g_common import collect_needed_keys  # noqa: E402


def _load_plugin(fid: str) -> Any:
    matches = sorted((FLAB_DIR / "plugins").glob(f"{fid.lower()}_*.py"))
    assert matches, f"Plugin not found for {fid}"
    spec = importlib.util.spec_from_file_location(matches[0].stem, matches[0])
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _build_lu_fast(sfc_f: pd.DataFrame, cols: list[str], needed: set[tuple[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    idx_k = pd.MultiIndex.from_arrays([sfc_f["date"], sfc_f["code6"]])
    sub = sfc_f.loc[idx_k.isin(needed)]
    dts, c6s = sub["date"].tolist(), sub["code6"].tolist()
    arrs = {c: sub[c].tolist() for c in cols}
    return {(dts[i], c6s[i]): {c: arrs[c][i] for c in cols} for i in range(len(dts))}


def verify_reg_plugins(clues: list[dict[str, Any]], amt_map: dict[str, float]) -> list[dict[str, Any]]:
    keep_g1_fids = {"F013", "F016", "F017", "F018", "F019", "F026", "F032", "F036", "F037"}
    g1_clues = sorted([c for c in clues if c["source"] == "REGISTRY_G1" and c["fid"] in keep_g1_fids], key=lambda x: x["score"], reverse=True)[:25]
    g23_clues = [c for c in clues if c["source"] in ("REGISTRY_G23_10CM", "REGISTRY_G23_20CM")]
    fids = sorted({c["fid"] for c in g1_clues + g23_clues if c["fid"].startswith("F0") and c["fid"] <= "F039"})
    mods = {fid: _load_plugin(fid) for fid in fids}
    extra_cols = sorted({col for m in mods.values() for col in m.FACTOR_META.get("extra_sfc_cols", [])})
    sfc = kc.load_sfc(extra_cols)
    f_cols: list[str] = []
    for fid, m in mods.items():
        sfc = m.compute_sfc_factor(sfc)
        for fc in m.FACTOR_META["factor_cols"]:
            if fc not in f_cols:
                f_cols.append(fc)

    fm = pd.read_parquet(SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234/_cache/unbiased_transitions_5y.parquet",
                         columns=["sig_date", "buy_date", "code6", "grp", "net_ret_080"])
    fm["buy_date"] = fm["buy_date"].astype(str).str[:10]
    fm["code6"] = fm["code6"].astype(str).str.zfill(6)
    needed = collect_needed_keys() | set(zip(fm["buy_date"], fm["code6"]))
    lu = _build_lu_fast(sfc, f_cols, needed)
    del sfc
    for fc in f_cols:
        fm[fc] = [lu.get((d, c), {}).get(fc, float("nan")) for d, c in zip(fm["buy_date"], fm["code6"])]
    gmap = {"10cm_1B->2B": "10cm_1进2", "10cm_2B->3B": "10cm_2进3", "10cm_3B->4B": "10cm_3进4", "10cm_4B+": "10cm_4进5+", "20cm_1B": "20cm_1进2", "20cm_2B+": "20cm_2板+"}
    fm["grp2"] = fm["grp"].map(gmap).fillna(fm["grp"])

    out: list[dict[str, Any]] = []
    for c in g1_clues:
        if c["strategy"] not in gmap.values():
            continue
        m = mods[c["fid"]]
        bname = c["factor"].split(" | ", 1)[1]
        bmap = dict(m.GATE1_BUCKETS_10 + getattr(m, "GATE1_BUCKETS_20", []))
        if bname in bmap:
            sub = fm.loc[fm["grp2"] == c["strategy"]].copy()
            bm = bmap[bname](sub).fillna(False).to_numpy(bool)
            out.append({**c, "seg5": eval_dew_spread_5seg(sub, bm, ~bm, amt_map, "buy_date", "net_ret_080")})
    out.extend(verify_reg_g23(g23_clues, mods, lu, amt_map))
    return out
