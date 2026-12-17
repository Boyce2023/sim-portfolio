#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_tr_core.py — Exact S6.2 candidate transforms for W1, W3, W4, W5, W7, W9."""
from __future__ import annotations

import json, pickle, re, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from _w6_common import RD_S62, SIM, _adj, _r_3to4, _r_l1, apply_oh3, p3

for _p in (
    RD_S62 / "w3_hard_gates_20cm",
    RD_S62 / "w4_hard_gates_10cm_midhigh",
    RD_S62 / "w5_hard_gates_10cm_low_global",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def load_aux_packs(ctx: dict[str, Any]) -> dict[str, Any]:
    import _w5_1to2_lib as l12  # noqa: E402
    import _w5_global_tox as gtox  # noqa: E402

    env12 = l12.load_1to2_env(ctx["mkt_amt_t"])
    g17_df = l12.eval_1to2_gate_variant(env12, {"s1c_mode": "all5y_13t"})["s61_df"]
    g17_map = {(str(r.dt)[:10], str(r.c6).zfill(6)): r._asdict() for r in g17_df.itertuples(index=False)}

    p34 = pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_3to4.pkl", "rb"))["df_all"]
    p34["dt_s"] = p34["dt"].astype(str).str[:10]
    p34["c6_s"] = p34["c6"].astype(str).str.zfill(6)
    z34_map = {(r.dt_s, r.c6_s): float(r.f_T09_seal_early + r.f_T15_peers_nuke + r.f_T18_csi_drop + r.f_T21_lh3) for r in p34.itertuples(index=False)}

    # L4 TOX_STRICT_CLEAN on W3 _cache_w3_20cm_gates.pkl (with 实施完毕 fixed!)
    pack3 = pickle.load(open(RD_S62 / "w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl", "rb"))
    df_l4 = pack3["df_l4"].copy()
    l4_tox = df_l4[~df_l4["gate_tox"]].copy()
    l4_pairs = list(zip(l4_tox["sig_date"].astype(str).str[:10], l4_tox["code6"].astype(str).str.zfill(6)))
    n_l4 = gtox.query_notices_pit(l4_pairs)
    # Fix 实施完毕 exclusion in jianchi regex for exact QA audit
    re_exc_fix = re.compile(r"(?:不减持|承诺不减持|终止减持|减持.*(?:完成|结果|完毕)|实施完毕|提前终止减持)")
    evil_l4 = set()
    for sd_s, c6_s in set(l4_pairs):
        lo90 = (pd.Timestamp(sd_s) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        lo4 = (pd.Timestamp(sd_s) - pd.Timedelta(days=4)).strftime("%Y-%m-%d 00:00:00")
        hi = f"{sd_s} 23:59:59"
        h90 = [t for p, t in n_l4.get(c6_s, ()) if lo90 <= p <= hi]
        h4 = [t for p, t in n_l4.get(c6_s, ()) if lo4 <= p <= hi]
        jc = any(gtox.RE_TRUE_JIANCHI.search(t) and (not re_exc_fix.search(t)) for t in h90)
        la = any(gtox.RE_TRUE_LIAN.search(t) for t in h90)
        ts = any(gtox.RE_TRUE_TUISHI.search(t) for t in h90)
        wx = any(gtox.RE_TRUE_WENXUN.search(t) and (not gtox.RE_WENXUN_EXC.search(t)) for t in h90)
        cl = any(gtox.RE_TRUE_CLARIFY.search(t) for t in h4)
        if jc or la or ts or wx or cl:
            evil_l4.add((sd_s, c6_s))

    # L2 tox buckets (with 实施完毕 fixed!)
    df_l2 = pack3["df_l2"].copy()
    l2_tox = df_l2[~df_l2["gate_tox"]].copy()
    l2_pairs = list(zip(l2_tox["sig_date"].astype(str).str[:10], l2_tox["code6"].astype(str).str.zfill(6)))
    n_l2 = gtox.query_notices_pit(l2_pairs)
    evil_l2, pledge_l2 = set(), set()
    for sd_s, c6_s in set(l2_pairs):
        lo90 = (pd.Timestamp(sd_s) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        lo4 = (pd.Timestamp(sd_s) - pd.Timedelta(days=4)).strftime("%Y-%m-%d 00:00:00")
        hi = f"{sd_s} 23:59:59"
        h90 = [t for p, t in n_l2.get(c6_s, ()) if lo90 <= p <= hi]
        h4 = [t for p, t in n_l2.get(c6_s, ()) if lo4 <= p <= hi]
        jc = any(gtox.RE_TRUE_JIANCHI.search(t) and (not re_exc_fix.search(t)) for t in h90)
        la = any(gtox.RE_TRUE_LIAN.search(t) for t in h90)
        ts = any(gtox.RE_TRUE_TUISHI.search(t) for t in h90)
        wx = any(gtox.RE_TRUE_WENXUN.search(t) and (not gtox.RE_WENXUN_EXC.search(t)) for t in h90)
        cl = any(gtox.RE_TRUE_CLARIFY.search(t) for t in h4)
        lp = any(gtox.RE_LAWSUIT_PLG.search(t) for t in h90)
        if jc or la or ts or wx or cl:
            evil_l2.add((sd_s, c6_s))
        elif lp and not any(gtox.RE_IMPAIR_LOSS.search(t) for t in h90):
            pledge_l2.add((sd_s, c6_s))

    abn_d = pickle.load(open(RD_S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_abn12_full_legs.pkl", "rb"))
    tr3 = pickle.load(open(RD_S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_transient3_pools.pkl", "rb"))
    w9_df = pd.read_parquet(RD_S62 / "w9_reverse_bonus_factors/_cache/w9_full_pools.parquet")
    return {
        "g17_map": g17_map, "z34_map": z34_map, "df_l4": df_l4, "evil_l4": evil_l4,
        "evil_l2": evil_l2, "pledge_l2": pledge_l2, "abn_d": abn_d, "tr3": tr3, "w9_df": w9_df,
    }
