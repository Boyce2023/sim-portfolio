#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD091 Loader: Build exact 4-granularity pool dicts (7 L0 / 32 L1 / 82 L2 / 217 L3) from latest 2026-12-23 files."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
MM = ROOT / "sim-portfolio/data/mainline_master"
L3_JSON = MM / "l3_core_pools_latest.json"
ML_PQ = MM / "all_a_mainline_live_master.parquet"


def load_all_granularities() -> dict:
    """Return pool code maps & L3->(L2, L1, L0) mappings from latest 2026-12-23 reorganized databases."""
    raw = json.loads(L3_JSON.read_text(encoding="utf-8"))
    # L0 (7 大类): group -> l1 list
    l1_to_l0 = {}
    for g_name, l1_list in raw["groups"].items():
        for l1 in l1_list:
            l1_to_l0[l1] = g_name

    # L3 (217 最细核心池) & L1 (32 中粗主线池) & L0 (7 粗大类池)
    l3_pools: dict[str, list[str]] = {}
    l1_pools: dict[str, set[str]] = defaultdict(set)
    l0_pools: dict[str, set[str]] = defaultdict(set)
    lid_to_l3: dict[str, str] = {}
    l3_to_l1: dict[str, str] = {}
    l3_to_l0: dict[str, str] = {}
    idx = 1
    for l1, arr in raw["l1_segments"].items():
        g0 = l1_to_l0.get(l1, "其他")
        for it in arr:
            lid = f"L3_{idx:03d}"
            seg = str(it["seg"]).strip()
            cs = list(dict.fromkeys(str(c).zfill(6) for c in it["codes"]))
            l3_pools[seg] = cs
            l1_pools[l1].update(cs)
            l0_pools[g0].update(cs)
            lid_to_l3[lid] = seg
            l3_to_l1[seg] = l1
            l3_to_l0[seg] = g0
            idx += 1

    # L2 (82 中细主线池) from latest 2026-12-23 19:46 all_a_mainline_live_master.parquet
    ml = pd.read_parquet(ML_PQ, columns=["code6", "is_st", "primary_l1_name", "primary_l2_name", "primary_core_tier"])
    ml = ml[~ml["is_st"]].copy()
    ml["c6"] = ml["code6"].astype(str).str.zfill(6)
    c6_to_l2 = dict(zip(ml["c6"], ml["primary_l2_name"].astype(str)))

    # L2 pools: (a) all non-ST stocks in each L2; (b) core T1/T2 stocks in each L2
    l2_all_pools = {k: sorted(g["c6"].unique().tolist()) for k, g in ml.groupby("primary_l2_name")}
    ml_core = ml[ml["primary_core_tier"].astype(str).str.startswith(("T1", "T2"))]
    l2_core_pools = {k: sorted(g["c6"].unique().tolist()) for k, g in ml_core.groupby("primary_l2_name")}
    # Fallback to all if core < 4
    for k, cs in l2_all_pools.items():
        if len(l2_core_pools.get(k, [])) < 4:
            l2_core_pools[k] = cs

    # Map each L3 segment -> its majority-vote parent L2
    l3_to_l2: dict[str, str] = {}
    for seg, cs in l3_pools.items():
        cnt = Counter(c6_to_l2[c] for c in cs if c in c6_to_l2)
        l3_to_l2[seg] = cnt.most_common(1)[0][0] if cnt else ""

    return {
        "L3_217": l3_pools,
        "L2_82_core": l2_core_pools,
        "L2_82_all": l2_all_pools,
        "L1_32": {k: sorted(v) for k, v in l1_pools.items()},
        "L0_7": {k: sorted(v) for k, v in l0_pools.items()},
        "lid_to_l3": lid_to_l3,
        "l3_to_l2": l3_to_l2,
        "l3_to_l1": l3_to_l1,
        "l3_to_l0": l3_to_l0,
    }
