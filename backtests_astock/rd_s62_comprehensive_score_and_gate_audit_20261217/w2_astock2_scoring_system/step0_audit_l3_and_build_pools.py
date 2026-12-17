#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_audit_l3_and_build_pools.py — Audit rd076 L3口径 vs static JSON & build 2Y scored pools."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w2_common import (  # noqa: E402
    CACHE_DIR, L3_1214, L3_LATEST, OUT_DIR, RD076_PKTS, RD_PREV, SIM,
    add_derived_res_cols, build_daily_track_signals, tag_stock_resonance,
)
from _w2_pool_builders import (  # noqa: E402
    attach_fjoint_features, build_1to2_pool, build_20cm_pools,
    build_2to3_pool, build_3to4_pool, build_4to5_pool, build_shigh_pool,
)


def _flatten_l3(path: Path) -> dict[str, tuple[str, str, set[str]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out, idx = {}, 1
    for l1, arr in raw["l1_segments"].items():
        for it in arr:
            out[f"L3_{idx:03d}"] = (l1, str(it["seg"]).strip(), set(str(c).zfill(6) for c in it["codes"]))
            idx += 1
    return out


def audit_rd076_l3_mapping(dates: list[str], daily_sig: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Compare rd076 packet daily L3 counts & anonymity vs l3_core_pools_latest & 20261214."""
    pkts = json.loads(RD076_PKTS.read_text(encoding="utf-8"))
    m15 = _flatten_l3(L3_LATEST)
    m14 = _flatten_l3(L3_1214) if L3_1214.exists() else {}
    rows = []
    for dt in dates:
        txt = pkts[dt]["packet_text"]
        n_shown, n_mism15, n_mism14 = 0, 0, 0
        examples = []
        for ln in txt.splitlines():
            if not ln.startswith("L3_"):
                continue
            parts = ln.split("|")
            lid = parts[0].strip()
            cnt = int(parts[2].strip())
            n_shown += 1
            c15 = len(m15[lid][2]) if lid in m15 else -1
            c14 = len(m14[lid][2]) if lid in m14 else -1
            if c15 != cnt:
                n_mism15 += 1
                if len(examples) < 3:
                    examples.append(f"{lid}({cnt}vs{c15})")
            if c14 != cnt:
                n_mism14 += 1
        rows.append({
            "trade_date": dt,
            "n_shown_l3": n_shown,
            "mismatch_vs_latest1215": n_mism15,
            "mismatch_vs_1214": n_mism14,
            "has_high_streak_codes": False,  # anonymized as [高标]
            "ai_bullish_n": len(daily_sig[dt]["ai_list"]),
            "ai_avoid_n": len(daily_sig[dt]["ai_avoid"]),
            "examples": "; ".join(examples),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "w2_l3_mapping_audit.csv", index=False)
    print(f"[L3 Audit] 472d avg shown={df['n_shown_l3'].mean():.1f}, days with count diff vs latest={int((df['mismatch_vs_latest1215']>0).sum())}/472, vs 1214={int((df['mismatch_vs_1214']>0).sum())}/472")
    return df


def _hs300_ret(hs300_map: dict[str, float], sd: str, ed: str) -> float:
    p0, p1 = hs300_map.get(sd), hs300_map.get(ed)
    return float(p1 / p0 - 1.0) if (p0 and p1 and p0 > 0) else np.nan


def _apply_fjoint_score(df: pd.DataFrame) -> pd.Series:
    sc = df["score"].to_numpy(float).copy()
    m1 = (df["sid"] == "s_1to2").to_numpy(bool) & (
        (df["dd20_hl"] < -0.35)
        | ((df["dd20_hl"] < -0.25) & (df["runup_20d_hl"] >= 0.25) & (df["overhead_amt_ratio_20d"] >= 0.85))
    ).fillna(False).to_numpy(bool)
    sc[m1] -= 45.0
    m3 = (df["sid"] == "s_3to4").to_numpy(bool) & (
        df["dd20_hl"].between(-0.25, -0.10, inclusive="both") & (df["pos20_cc"] <= 0.50)
    ).fillna(False).to_numpy(bool)
    sc[m3] -= 15.0
    ml1 = (df["sid"] == "s_20cm_l1_lowopen").to_numpy(bool) & (df["days_since_peak_60d"] > 20).fillna(False).to_numpy(bool)
    sc[ml1] -= 4.0
    return pd.Series(sc, index=df.index)


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl", "rb"))
    s6 = pickle.load(open(SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb"))
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}

    sys.path.insert(0, str(SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"))
    import _fm_pit_audit as pa  # noqa: E402
    zd_df = pa.load_zdjk_records()

    dates, daily_sig, l3_info, code_to_l3 = build_daily_track_signals()
    audit_rd076_l3_mapping(dates, daily_sig)

    parts = [
        build_1to2_pool(prev_all, zd_df),
        build_2to3_pool(prev_all),
        build_3to4_pool(prev_all),
        build_4to5_pool(prev_all),
        build_shigh_pool(prev_all),
        build_20cm_pools(prev_all),
    ]
    pool = pd.concat(parts, ignore_index=True)
    pool = pool[pool["sig_date"].isin(set(dates))].copy().reset_index(drop=True)
    pool = attach_fjoint_features(pool)
    pool["score_fjoint"] = _apply_fjoint_score(pool)

    # Strict PIT astock2 resonance tags on sig_date
    tag_rows = [tag_stock_resonance(r.code6, r.sig_date, daily_sig, l3_info, code_to_l3) for r in pool.itertuples(index=False)]
    tdf = pd.DataFrame(tag_rows)
    pool = pd.concat([pool.reset_index(drop=True), tdf.reset_index(drop=True)], axis=1)
    pool = add_derived_res_cols(pool)
    pool["hs300_ret"] = [_hs300_ret(hs300_map, r.sig_date, r.exit_date) for r in pool.itertuples(index=False)]

    # Sanity summary
    for sid, g in pool.groupby("sid"):
        near = g[(g["margin"] < 0) & (g["margin"] >= (-35.0 if sid == "s_1to2" else -25.0))]
        print(f"  {sid:18s}: total={len(g):4d}, pass={(g['margin']>=0).sum():3d}, near={len(near):3d}, in_l3={g['in_l3'].sum():4d}, ai_top3={g['ai_top3'].sum():3d}")

    out_pkl = CACHE_DIR / "w2_scored_pools_2y.pkl"
    pickle.dump({"pool": pool, "dates": dates, "daily_sig": daily_sig, "l3_info": l3_info, "code_to_l3": code_to_l3}, open(out_pkl, "wb"))
    print(f"[Step 0 DONE in {time.time()-t0:.1f}s] -> {out_pkl}")


if __name__ == "__main__":
    main()
