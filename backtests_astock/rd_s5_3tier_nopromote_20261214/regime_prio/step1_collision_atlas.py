#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_collision_atlas.py — Full 5Y & M3 collision atlas across 00_BASE and S5 bundles."""
from __future__ import annotations

import json, sys, time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_atlas_lib as al  # noqa: E402
import _rp_common as rpc  # noqa: E402

PRIO_ORDER = [
    "s_5ban", "s_duli_20cm", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2",
    "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
]
PERIODS = [
    ("ALL_5Y", "2021-11-16", "2026-12-03"),
    ("P1a", "2021-11-16", "2024-09-23"),
    ("M2", "2021-11-16", "2024-12-31"),
    ("Y3", "2024-01-01", "2026-12-03"),
    ("M3", "2025-02-13", "2026-12-03"),
    ("P2_2025", "2025-02-13", "2025-12-31"),
    ("26OOS", "2026-01-01", "2026-12-03"),
    ("26H2", "2026-07-01", "2026-12-03"),
]
AMT_SLICES = rpc.BUCKETS + [("GE1.3T", 1.3, 1e9), ("GE1.7T", 1.7, 1e9)]


def _phase_code(sid: str, bh: int, tier: str) -> int:
    if sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_4to5", "s_fangong"):
        return 0
    return 0 if (bh == 925 or tier in ("3to4_S(>=102)", "high_S(>=96)")) else 1


def main() -> None:
    t0 = time.time()
    env = rpc.gh.load_track1_env()
    st = env["st"]
    base = st["ctx"]["base"]

    atlas_rows: list[dict[str, Any]] = []
    daily_summary: dict[str, Any] = {}
    rk_order = {s: i for i, s in enumerate(PRIO_ORDER)}

    for bname in ("00_BASE", "BND4_Lean3_Ortho", "BND1_TIERED_HYBRID", "BND2_TIERED_HYBRID"):
        v2, v3 = rpc.get_filtered_pools(env, bname)
        g2 = al.filter_pit_gates(v2, base, False)
        g3 = al.filter_pit_gates(v3, base, True)
        ik2 = al.get_idle_elig_keys(base, v2, st["rk2"], base["cal_h"], False)
        ik3 = al.get_idle_elig_keys(base, v3, st["rk3"], base["cal_l"], True)
        idle_set = ik2 | ik3

        pool = pd.concat([g2, g3], ignore_index=True)
        pool["is_idle"] = [(r.buy_date, r.sid) in idle_set for r in pool.itertuples(index=False)]
        pool["phase"] = [_phase_code(str(r.sid), int(r.buy_hhmm), str(r.tier)) for r in pool.itertuples(index=False)]

        # Daily collision summary (POOL_TRIG & IDLE_TRIG, 9main vs 11all)
        trig = pool[~pool["is_untrig"].fillna(False)].copy()
        d_stat: dict[str, Any] = {}
        for sub_lbl, sub_df in [
            ("POOL_TRIG_ALL", trig),
            ("POOL_TRIG_9MAIN", trig[~trig["sid"].isin(["s_5ban", "s_duli_20cm"])]),
            ("IDLE_TRIG_ALL", trig[trig["is_idle"]]),
            ("IDLE_TRIG_9MAIN", trig[trig["is_idle"] & (~trig["sid"].isin(["s_5ban", "s_duli_20cm"]))]),
        ]:
            per_s: dict[str, Any] = {}
            for pnm, lo, hi in PERIODS:
                ps = sub_df[(sub_df["buy_date"] >= lo) & (sub_df["buy_date"] <= hi)]
                cnt_by_d = ps.groupby("buy_date")["sid"].nunique()
                bkt_c: dict[str, int] = {}
                col_dts = set(cnt_by_d[cnt_by_d >= 2].index)
                for bkt_nm, b_lo, b_hi in rpc.BUCKETS[1:]:
                    b_dts = set(ps.loc[(ps["amt_t1_T"] >= b_lo) & (ps["amt_t1_T"] < b_hi), "buy_date"])
                    bkt_c[bkt_nm] = int(len(col_dts & b_dts))
                per_s[pnm] = {"sig_days": int(len(cnt_by_d)), "col_ge2_days": int((cnt_by_d >= 2).sum()), "col_ge3_days": int((cnt_by_d >= 3).sum()), "by_bkt": bkt_c}
            d_stat[sub_lbl] = per_s
        daily_summary[bname] = d_stat

        # Pairwise H2H collision rows across POOL_TRIG and IDLE_TRIG
        for scope_nm, sc_df in [("POOL_TRIG", trig), ("IDLE_TRIG", trig[trig["is_idle"]])]:
            by_dt = {dt: grp for dt, grp in sc_df.groupby("buy_date", sort=True)}
            pair_recs = []
            for dt, grp in by_dt.items():
                if grp["sid"].nunique() < 2:
                    continue
                amt_v = float(grp["amt_t1_T"].iloc[0])
                s_map = {str(r.sid): r for r in grp.itertuples(index=False)}
                sids = sorted(s_map.keys(), key=lambda x: rk_order.get(x, 99))
                for sa, sb in combinations(sids, 2):
                    ra, rb = s_map[sa], s_map[sb]
                    same_ph = (ra.phase == rb.phase) and ((rk_order[sa] < 7 and rk_order[sb] < 7) or (rk_order[sa] >= 8 and rk_order[sb] >= 8))
                    pair_recs.append({
                        "buy_date": dt, "amt_t1_T": amt_v, "pair": f"{sa} vs {sb}",
                        "sid_a": sa, "sid_b": sb, "ret_a": float(ra.net_ret), "ret_b": float(rb.net_ret),
                        "same_phase": bool(same_ph),
                    })
            if not pair_recs:
                continue
            pdf = pd.DataFrame(pair_recs)
            for pair_nm, pgrp in pdf.groupby("pair", sort=False):
                sa, sb = str(pgrp["sid_a"].iloc[0]), str(pgrp["sid_b"].iloc[0])
                for pnm, lo, hi in PERIODS:
                    ps = pgrp[(pgrp["buy_date"] >= lo) & (pgrp["buy_date"] <= hi)]
                    if ps.empty:
                        continue
                    for b_nm, b_lo, b_hi in AMT_SLICES:
                        bs = ps[(ps["amt_t1_T"] >= b_lo) & (ps["amt_t1_T"] < b_hi)]
                        if bs.empty:
                            continue
                        st_p = al.calc_pair_h2h(bs["ret_a"].to_numpy(float), bs["ret_b"].to_numpy(float))
                        atlas_rows.append({
                            "bundle": bname, "scope": scope_nm, "pair": pair_nm, "sid_a": sa, "sid_b": sb,
                            "period": pnm, "bucket": b_nm, "same_phase_n": int(bs["same_phase"].sum()), **st_p,
                        })

    out_df = pd.DataFrame(atlas_rows)
    out_df.to_csv(rpc.OUT_DIR / "regime_collision_atlas.csv", index=False)
    (rpc.OUT_DIR / "_atlas_daily_summary.json").write_text(json.dumps(daily_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STEP1 ATLAS DONE in {time.time()-t0:.1f}s] rows={len(out_df)}", flush=True)
    for bnm, ds in daily_summary.items():
        p5 = ds["POOL_TRIG_9MAIN"]["ALL_5Y"]
        pm3 = ds["POOL_TRIG_9MAIN"]["M3"]
        im3 = ds["IDLE_TRIG_9MAIN"]["M3"]
        print(f"  {bnm:20s} | 5Y_Pool9M={p5['col_ge2_days']:3d}d ({p5['by_bkt']}) | M3_Pool9M={pm3['col_ge2_days']:2d}d | M3_Idle9M={im3['col_ge2_days']:2d}d ({im3['by_bkt']})")


if __name__ == "__main__":
    main()
