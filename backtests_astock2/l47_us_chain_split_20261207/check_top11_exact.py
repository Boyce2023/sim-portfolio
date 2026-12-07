#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""check_top11_exact.py — Score the 11 newly-unlocked candidate rows using live l41+l46 engine."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
THIS_DIR = Path(__file__).resolve().parent
for p in (str(PROD_DIR), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import l41_theme_taxonomy as tax
import check_newly_unlocked as cnu
import l41_live_engine as l41
import l46_rules as l46

# Monkeypatch in memory for V1 (and note V2 targets subset)
def patch_live_us(chains, map_fn):
    tax.US_CHAINS = chains
    tax.map_sw2_to_us_cid = map_fn
    l41.US_CHAINS = chains
    l41.map_sw2_to_us_cid = map_fn
    l46.map_sw2_to_us_cid = map_fn
    def _patched_load_us_chain_ctx(cal, cutoff):
        u = cnu.load_us_custom(cal, cutoff, chains)
        return {**u, "max_us_date": cutoff}
    l41._load_us_chain_ctx = _patched_load_us_chain_ctx

targets = [
    ("2022-05-25", "603993", "V1|V2"),
    ("2022-04-01", "600456", "V1"),
    ("2025-12-01", "600392", "V1"),
    ("2022-10-18", "002648", "V1"),
    ("2022-10-14", "600508", "V1"),
    ("2022-11-11", "603799", "V1"),
    ("2022-05-25", "600985", "V1"),
    ("2022-11-04", "600392", "V2"),
    ("2022-05-25", "000683", "V1"),
    ("2022-11-02", "002756", "V2"),
    ("2022-02-22", "000422", "V1"),
]
eval_ds = sorted({d for d, _, _ in targets})

patch_live_us(cnu.US_V1, cnu.map_v1)
env = l41.build_l41_env(as_of_date="2025-12-05", eval_dates=eval_ds, warmup_cal_days=580, allow_live_fetch=False)
aux = l46.build_l46_aux_ctx(env)
for ds, c6, tag in targets:
    if "V1" not in tag: continue
    res = l46.score_l46_date(env, ds, apply_t1_open_filter=False, aux=aux)
    hits = [r for r in res["candidates"] if r["code"] == c6]
    top = res["passed"][0] if res["passed"] else None
    t_s = f"{top['code']} {top['name']}({top['branch']} {top['score']:.2f})" if top else "EMPTY"
    if hits:
        h = hits[0]
        print(f"[V1] {ds} {c6} {h['name']}: br={h['branch']} sc={h['score']:.2f} passed={h['passed']} rk={h.get('rank')} | top1={t_s}")
    else:
        print(f"[V1] {ds} {c6}: NOT_IN_CANDS (sc<=-1e8) | top1={t_s}")

# Check V2 dates
patch_live_us(cnu.US_V2, cnu.map_v2)
env["us_ctx"] = l41._load_us_chain_ctx(env["cal"], env["as_of"])
for ds, c6, tag in targets:
    if "V2" not in tag: continue
    res = l46.score_l46_date(env, ds, apply_t1_open_filter=False, aux=aux)
    hits = [r for r in res["candidates"] if r["code"] == c6]
    top = res["passed"][0] if res["passed"] else None
    t_s = f"{top['code']} {top['name']}({top['branch']} {top['score']:.2f})" if top else "EMPTY"
    if hits:
        h = hits[0]
        print(f"[V2] {ds} {c6} {h['name']}: br={h['branch']} sc={h['score']:.2f} passed={h['passed']} rk={h.get('rank')} | top1={t_s}")
    else:
        print(f"[V2] {ds} {c6}: NOT_IN_CANDS (sc<=-1e8) | top1={t_s}")
