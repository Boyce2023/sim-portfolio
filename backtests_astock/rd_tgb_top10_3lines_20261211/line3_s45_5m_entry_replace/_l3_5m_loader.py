#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l3_5m_loader.py — Load & verify 48-bar 5m OHLCVA across MAIN_5M, local caches, and Baostock gap-fill."""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import CACHE_DIR, MAIN_5M_PQ, SIM  # noqa: E402

LOCAL_5M_PQ_SOURCES = [
    ("main_pit", MAIN_5M_PQ),
    ("w2_lowopen", SIM / "data/wave2_s45_lowopen_5m_pit.parquet"),
    ("w2_paofu", SIM / "data/wave2_paofu_20cm_5m_pit.parquet"),
    ("cand_v15", SIM / "data/cand_5m_bars_v15_complete.parquet"),
    ("w2_intraday", SIM / "data/wave2_intraday_5m_pit.parquet"),
    ("w2_core30", SIM / "data/wave2_core30_dip_5m_pit.parquet"),
    ("w2_astock2", SIM / "data/wave2_astock2_5m_pit.parquet"),
    ("w2_lwy", SIM / "data/wave2_laiwuying_5m_pit.parquet"),
    ("p20_full", SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/intraday_5m_20cm_full.parquet"),
    ("exit_20", SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/exit_5m_20cm.parquet"),
    ("v231_bf", SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet"),
    ("bs_tf", SIM / "backtests_astock/rd_v25_overfitting_audit_20261203/_tmp_caches/bs_5m_true_fut.parquet"),
    ("bs_reb", SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/bs_5m_rebuild_backfill.parquet"),
    ("bs_45p", SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/bs_5m_4to5_patch.parquet"),
    ("bs_om", SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet"),
    ("gt60_p", SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet"),
    ("c34_5m", SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet"),
    ("rd053_5m", SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet"),
    ("abn12_5m", SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine/_cache/abn12_5m_bars.parquet"),
    ("zsxq_5m", SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204/_cache/intraday_5m_unbiased.parquet"),
    ("patch_1125", SIM / "output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet"),
]


def _pack_arr_checked(
    mat: np.ndarray, pair: tuple[str, str], open_map: dict, close_map: dict,
    stats: dict[str, int],
) -> np.ndarray | None:
    if len(mat) != 48:
        stats["bad_len"] += 1
        return None
    so, sc = open_map.get(pair, 0.0), close_map.get(pair, 0.0)
    if so <= 0 or abs(float(mat[0, 1]) - so) / so > 0.02:
        stats["bad_open"] += 1
        return None
    if sc <= 0 or abs(float(mat[-1, 4]) - sc) / sc > 0.02:
        stats["bad_close"] += 1
        return None
    stats["kept"] += 1
    return mat.astype(np.float64)


def _ingest_parquet(
    sp: Path, need_pairs: set[tuple[str, str]], open_map: dict, close_map: dict,
    out_bars: dict[tuple[str, str], np.ndarray], stats: dict[str, int],
) -> int:
    if not sp.exists():
        return 0
    cols = pq.ParquetFile(sp).schema_arrow.names
    c_col = "c6" if "c6" in cols else "code6"
    d_col = "date" if "date" in cols else "dt"
    h_col = "hhmm_int" if "hhmm_int" in cols else "hhmm"
    df = pd.read_parquet(sp, columns=[c_col, d_col, h_col, "open", "high", "low", "close", "volume", "amount"])
    df["c6"] = df[c_col].astype(str).str.slice(0, 6).str.zfill(6)
    df["bd"] = df[d_col].astype(str).str[:10]
    rem = need_pairs - set(out_bars.keys())
    if not rem:
        return 0
    df = df[df.set_index(["c6", "bd"]).index.isin(rem)]
    if df.empty:
        return 0
    df["hh_i"] = pd.to_numeric(df[h_col].astype(str).str.replace(":", "", regex=False), errors="coerce").fillna(0).astype(int)
    df = df.sort_values(["c6", "bd", "hh_i"], kind="mergesort")
    added = 0
    for (c6, bd), g in df.groupby(["c6", "bd"], sort=False):
        mat = g[["hh_i", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
        arr = _pack_arr_checked(mat, (c6, bd), open_map, close_map, stats)
        if arr is not None:
            out_bars[(c6, bd)] = arr
            added += 1
    return added


def load_all_verified_5m(
    need_pairs: set[tuple[str, str]],
    base_assets: dict[str, Any],
    open_map: dict,
    close_map: dict,
    fetch_missing: bool = True,
) -> dict[str, Any]:
    """Load MAIN_5M + local caches + optional Baostock gap-fill, checking len==48 & open/close<=2%."""
    bars: dict[tuple[str, str], np.ndarray] = {}
    stats = {"kept": 0, "bad_len": 0, "bad_open": 0, "bad_close": 0}
    src_counts: dict[str, int] = {}

    n_main = _ingest_parquet(MAIN_5M_PQ, need_pairs, open_map, close_map, bars, stats)
    src_counts["main_pit"] = n_main
    main_keys = set(bars.keys())

    for sn, sp in LOCAL_5M_PQ_SOURCES[1:]:
        n_add = _ingest_parquet(sp, need_pairs, open_map, close_map, bars, stats)
        if n_add > 0:
            src_counts[sn] = n_add

    for sn, d in [
        ("ca_b5m", base_assets["ra_full"]["c_assets_aug"]["b5m"]),
        ("tf_b5m", base_assets["P"]["tf_data_full"]["b5m"]),
        ("c45_b5m", base_assets["P"]["c_aug_45_b5m"]),
    ]:
        added = 0
        for k, arr in d.items():
            pair = (str(k[0]).zfill(6), str(k[1])[:10])
            if pair in need_pairs and pair not in bars:
                ok_arr = _pack_arr_checked(np.asarray(arr, dtype=np.float64), pair, open_map, close_map, stats)
                if ok_arr is not None:
                    bars[pair] = ok_arr
                    added += 1
        if added:
            src_counts[sn] = added

    sub2_p = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/sub2_5m_bars_cache.pkl"
    if sub2_p.exists():
        sub2 = pickle.load(open(sub2_p, "rb"))
        added = 0
        for k, v in sub2.items():
            pair = (str(k[0]).zfill(6), str(k[2])[:10])
            if pair in need_pairs and pair not in bars and isinstance(v, pd.DataFrame) and not v.empty:
                g = v[v["date"].astype(str).str[:10] == pair[1]].copy()
                if len(g) == 48:
                    g["hh_i"] = g["hhmm"].astype(str).str.replace(":", "", regex=False).astype(int)
                    g = g.sort_values("hh_i")
                    mat = g[["hh_i", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                    ok_arr = _pack_arr_checked(mat, pair, open_map, close_map, stats)
                    if ok_arr is not None:
                        bars[pair] = ok_arr
                        added += 1
        if added:
            src_counts["sub2"] = added

    gap_pq = CACHE_DIR / "missing_gap_5m.parquet"
    if gap_pq.exists():
        n_gap = _ingest_parquet(gap_pq, need_pairs, open_map, close_map, bars, stats)
        if n_gap:
            src_counts["gap_cache"] = n_gap

    rem = sorted(need_pairs - set(bars.keys()))
    if fetch_missing and rem:
        q_pq = CACHE_DIR / "missing_gap_queue.parquet"
        pd.DataFrame([{"c6": c, "date": d, "pool_tags": "LINE3_S45_GAP"} for c, d in rem]).to_parquet(q_pq, index=False)
        cmd = [
            "/opt/homebrew/bin/python3.13",
            str(SIM / "scripts/sync_5m_pit_warehouse.py"),
            "--queue", str(q_pq), "--out", str(gap_pq), "--workers", "2",
        ]
        subprocess.run(cmd, check=False)
        if gap_pq.exists():
            n_new = _ingest_parquet(gap_pq, need_pairs, open_map, close_map, bars, stats)
            if n_new:
                src_counts["baostock_new"] = n_new

    return {"bars": bars, "main_keys": main_keys, "stats": stats, "src_counts": src_counts}
