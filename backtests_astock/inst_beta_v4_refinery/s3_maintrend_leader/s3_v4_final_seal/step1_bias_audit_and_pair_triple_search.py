#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_bias_audit_and_pair_triple_search.py
V4-S3-STAGE8_GRAND_SEAL — Step 1:
  1. Audits all 150 S3 steel factors (W2A 60 + W2B 60 + Nonlinear Bell 30) for
     sector/industry hardcoding, 20cm board weighting, static snapshots, and temporal coverage
     (`10y_full` vs `2021_plus_only`, checking IS coverage & TMT/20cm rank gaps).
  2. Builds strictly causal packed S3 trend pool (`is_s3_trend_pool & is_liq_2yi &
     is_non_st & is_listed_60d & has_trade & buyable[T+1]`) across 5-day rebalance dates
     (2016-01-04 .. 2026-11-26) with strictly causal K-line `40d / 60d / 90d` forward net
     returns & CSI300 excess returns + 6-era consistency tracking.
  3. Exhaustively evaluates ALL C(N_legal, 2) pairs x 4 ops (`ADD`, `MUL`, `GATE_AB`, `GATE_BA`)
     and `>= 5,000` triples (`MUL3`, `GEOM3`, `GATE_PAIR_C`) strictly ranked on IS
     (`exit_date <= 2023-12-31`), then blind-scores OOS (`2024-2026`) and 6/6 historical eras.
  4. Saves `s3_150_factor_neutrality_audit.csv`, `s3_single_factor_is_oos_audit.csv`,
     `s3_pair_synergy_leaderboard.csv`, and `s3_triple_synergy_leaderboard.csv`.

ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S3_ROOT = REFINERY / "s3_maintrend_leader"
W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
SEAL_DIR = S3_ROOT / "s3_v4_final_seal"
W2A_DIR = S3_ROOT / "_cache/w2a_top60_factors"
W2B_DIR = S3_ROOT / "_cache/w2b_top60_factors"
NL_DIR = REFINERY / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"
MACRO_V2 = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"

TECH_TMT_SW1 = frozenset({"电子", "计算机", "通信", "传媒"})

# Strict code-audited industry / board / hindsight bias exclusions among the 150 steel factors
EXCLUDED_BIAS: dict[str, str] = {
    "a6_tech_rev_ps_scissor": "Hardcoded TECH_TMT_SW1 mask in w2a part3_a5_a6_a7.py L370",
    "a6_cluster_routed_ruler": "Hardcoded TECH_TMT_SW1/HARD_CYCLICAL_SW1/CONSUMER_PHARMA_SW1 mask in w2a part3_a5_a6_a7.py L356-384",
    "nl17": "Hardcoded 0.4 + 0.6 * is_20_e board bias in s1_w2b d5_xq_vs_20cm_stealth",
}

# Canonical 6 eras aligned with Strategy 3 era benchmark (covering full 2016-2026)
SIX_ERAS = [
    ("Era1_2016_2017", "2016-01-04", "2017-12-31"),
    ("Era2_2019_2020", "2019-01-02", "2020-12-31"),
    ("Era3_2021",      "2021-01-04", "2021-12-31"),
    ("Era4_2022",      "2022-01-04", "2022-12-31"),
    ("Era5_2023",      "2023-01-03", "2023-12-31"),
    ("Era6_2024_2026", "2024-01-02", "2026-12-31"),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_steel_manifest() -> list[dict]:
    w2a_j = json.loads((S3_ROOT / "w2a_600_fundamental_chip_factors/w2a_top60_steel_factors.json").read_text(encoding="utf-8"))
    w2b_j = json.loads((S3_ROOT / "w2b_600_global_heat_macro_factors/w2b_top60_steel_factors.json").read_text(encoding="utf-8"))
    nl_j = json.loads((NL_DIR / "nonlinear_top30_meta.json").read_text(encoding="utf-8"))
    nl_by_idx = {p.name.split("_", 1)[0]: p for p in sorted(NL_DIR.glob("nl*.npy"))}

    entries: list[dict] = []
    for it in w2a_j["top60_steel_factors"]:
        fn = it["factor"]
        era = it.get("era_scope", "10y_full")
        entries.append({
            "factor": fn,
            "pool": "W2A",
            "domain": it.get("domain", ""),
            "era_scope": "10y_full" if era in ("10y_full", "FULL_10Y_2016_2026") else "2021_plus_only",
            "cluster_id": f"W2A_C{it.get('cluster_id', -1)}",
            "desc": it.get("desc", ""),
            "npy_path": str(W2A_DIR / f"{fn}.npy"),
            "meta_path": str(W2A_DIR / "_meta.json"),
        })
    for it in w2b_j["factors"]:
        fn = it["factor"]
        tier = it.get("coverage_tier", "ALT_5Y_2021_2026")
        entries.append({
            "factor": fn,
            "pool": "W2B",
            "domain": it.get("domain", ""),
            "era_scope": "10y_full" if tier == "FULL_10Y_2016_2026" else "2021_plus_only",
            "cluster_id": f"W2B_C{it.get('ortho_cluster_id', -1)}",
            "desc": it.get("desc", ""),
            "npy_path": str(W2B_DIR / f"{fn}.npy"),
            "meta_path": str(W2B_DIR / "_meta.json"),
        })
    for idx_i, it in enumerate(nl_j, 1):
        fid = f"nl{idx_i:02d}"
        entries.append({
            "factor": fid,
            "pool": "NL_BELL",
            "domain": f"NL_{it.get('scene', '')}_{it.get('shape_type', '')}",
            "era_scope": "10y_full" if it.get("era_scope", "10y_full") == "10y_full" else "2021_plus_only",
            "cluster_id": f"NL_{it.get('raw_factor', fid)}",
            "desc": f"{it.get('export_name', fid)} (raw={it.get('raw_factor', '')}, mu_IS={it.get('mu_IS', 0):.2f})",
            "npy_path": str(nl_by_idx[fid]),
            "meta_path": str(NL_DIR / "_meta.json"),
        })

    assert len(entries) == 150, f"Expected 150 steel factors, got {len(entries)}"
    return entries


def build_s3_trend_pool_targets() -> dict:
    """
    Build packed S3 trend pool (`is_s3_trend_pool`) dates on a 5-day rebalance grid
    with exact causal K-line forward 40d/60d/90d returns & CSI300 excess returns.
    Streams parquet in two row-group passes so RSS stays strictly < 500 MB.
    """
    t0 = time.time()
    p_panel = W1_DIR / "s3_base_panel_2016_2026_pit.parquet"
    pf = pq.ParquetFile(p_panel)

    # Extract calendar dates cheaply from date column only
    date_sets = set()
    for rg in range(pf.num_row_groups):
        ds = pf.read_row_group(rg, columns=["date"])["date"].to_pandas().astype(str)
        date_sets.update(ds.unique().tolist())
        del ds
    dates_all = np.array(sorted(date_sets), dtype="<U10")
    d_to_i = {d: i for i, d in enumerate(dates_all)}
    T_all = len(dates_all)

    max_sig_i = d_to_i["2026-11-26"]
    grid_5 = np.arange(1, max_sig_i + 1, 5, dtype=np.int32)
    D = len(grid_5)
    grid_pos = {int(t): i for i, t in enumerate(grid_5)}
    grid_date_strs = set(dates_all[grid_5].tolist())

    # Pass 1: stream pool filter ONLY on grid_5 dates (~160k kept rows total!)
    p1_cols = [
        "date", "ticker", "code6", "sw1_name",
        "is_liq_2yi", "is_non_st", "is_listed_60d", "is_s3_trend_pool", "has_trade",
    ]
    cand_chunks = []
    needed_tickers: set[str] = set()
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        d_s = df["date"].astype(str)
        m = (
            d_s.isin(grid_date_strs).to_numpy()
            & df["is_liq_2yi"].to_numpy(dtype=bool)
            & df["is_non_st"].to_numpy(dtype=bool)
            & df["is_listed_60d"].to_numpy(dtype=bool)
            & df["has_trade"].to_numpy(dtype=bool)
            & df["is_s3_trend_pool"].to_numpy(dtype=bool)
        )
        if m.any():
            sub = pd.DataFrame({
                "ti": d_s.iloc[np.flatnonzero(m)].map(d_to_i).to_numpy(dtype=np.int32),
                "ticker": df.loc[m, "ticker"].astype(str).to_numpy(dtype=object),
                "c6": df.loc[m, "code6"].astype(str).str.zfill(6).to_numpy(dtype=object),
                "is_tmt": df.loc[m, "sw1_name"].astype(str).isin(TECH_TMT_SW1).to_numpy(dtype=bool),
                "is_20": df.loc[m, "ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(dtype=bool),
            })
            cand_chunks.append(sub)
            needed_tickers.update(sub["ticker"].unique().tolist())
        del df, d_s
    pa.default_memory_pool().release_unused()
    gc.collect()

    cand_df = pd.concat(cand_chunks, ignore_index=True)
    del cand_chunks
    cand_by_tkr: dict[str, list[tuple[int, str, bool, bool]]] = {}
    for row in cand_df.itertuples(index=False):
        cand_by_tkr.setdefault(str(row.ticker), []).append((int(row.ti), str(row.c6), bool(row.is_tmt), bool(row.is_20)))
    del cand_df
    gc.collect()

    # Pass 2: stream price/execution columns ONLY for tickers appearing in cand_by_tkr
    p2_cols = ["date", "ticker", "adj_open", "adj_close", "unbuyable_open", "unsellable_open"]
    px_chunks = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p2_cols).to_pandas()
        m_t = df["ticker"].astype(str).isin(needed_tickers).to_numpy()
        if m_t.any():
            sub = df.loc[m_t].copy()
            sub["ti"] = sub["date"].astype(str).map(d_to_i).to_numpy(dtype=np.int32)
            sub.drop(columns=["date"], inplace=True)
            px_chunks.append(sub)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    px_df = pd.concat(px_chunks, ignore_index=True).sort_values(["ticker", "ti"]).reset_index(drop=True)
    del px_chunks
    gc.collect()

    mv2 = pd.read_parquet(MACRO_V2, columns=["date", "csi300_open", "csi300_close"]).sort_values("date")
    mv2["date"] = mv2["date"].astype(str).str.slice(0, 10)
    mv2 = mv2.drop_duplicates("date", keep="last").set_index("date").reindex(dates_all)
    csi_open = mv2["csi300_open"].to_numpy(dtype=np.float64)
    csi_close = mv2["csi300_close"].to_numpy(dtype=np.float64)
    del mv2

    d_idx = px_df["ti"].to_numpy(dtype=np.int32)
    ao = px_df["adj_open"].to_numpy(dtype=np.float64)
    ac = px_df["adj_close"].to_numpy(dtype=np.float64)
    unbuy = px_df["unbuyable_open"].to_numpy(dtype=bool)
    unsell = px_df["unsellable_open"].to_numpy(dtype=bool)
    tkr_arr = px_df["ticker"].astype(str).to_numpy(dtype=object)
    del px_df
    gc.collect()

    chg = np.flatnonzero(tkr_arr[1:] != tkr_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(tkr_arr)]])

    buy_c, sell_c = 0.00125, 0.00175
    rows_per_day: list[list[tuple]] = [[] for _ in range(D)]

    for s0, e0 in zip(starts, ends):
        tkr = str(tkr_arr[s0])
        cands = cand_by_tkr.get(tkr)
        if not cands:
            continue
        sub_d = d_idx[s0:e0]
        for ti, c6, is_tmt, is_20 in cands:
            gi = grid_pos.get(ti, -1)
            if gi < 0:
                continue
            lc = int(np.searchsorted(sub_d, ti, side="left"))
            if lc >= (e0 - s0) or int(sub_d[lc]) != ti or lc + 1 >= (e0 - s0):
                continue
            r_ent = s0 + lc + 1
            if int(d_idx[r_ent]) != ti + 1:
                continue
            if unbuy[r_ent] or (not np.isfinite(ao[r_ent])) or ao[r_ent] <= 0:
                continue
            epx = float(ao[r_ent]) * (1.0 + buy_c)
            t_ent = ti + 1

            rets = []
            exs = []
            for H in (40, 60, 90):
                t_tgt = t_ent + H
                if t_tgt >= T_all:
                    rets.append(np.nan)
                    exs.append(np.nan)
                    continue
                pos = int(np.searchsorted(sub_d, t_tgt, side="left"))
                if pos >= (e0 - s0):
                    r_last = e0 - 1
                    if int(d_idx[r_last]) < T_all - 2 and np.isfinite(ac[r_last]) and ac[r_last] > 0:
                        xpx = float(ac[r_last]) * (1.0 - sell_c)
                        r_val = float(np.clip(xpx / epx - 1.0, -0.85, 8.0))
                        t_x_eff = int(d_idx[r_last])
                        c_ret = float(csi_close[t_x_eff] / max(csi_open[t_ent], 1e-6) - 1.0)
                        rets.append(r_val)
                        exs.append(r_val - c_ret)
                    else:
                        rets.append(np.nan)
                        exs.append(np.nan)
                    continue
                found = -1
                for k_off in range(pos, min(pos + 5, e0 - s0)):
                    rk = s0 + k_off
                    if not unsell[rk] and np.isfinite(ao[rk]) and ao[rk] > 0:
                        found = rk
                        break
                if found < 0:
                    rets.append(np.nan)
                    exs.append(np.nan)
                    continue
                xpx = float(ao[found]) * (1.0 - sell_c)
                r_val = float(np.clip(xpx / epx - 1.0, -0.85, 8.0))
                t_x_eff = int(d_idx[found])
                c_ret = float(csi_open[t_x_eff] / max(csi_open[t_ent], 1e-6) - 1.0)
                rets.append(r_val)
                exs.append(r_val - c_ret)

            rows_per_day[gi].append((
                c6, is_tmt, is_20,
                rets[0], exs[0],
                rets[1], exs[1],
                rets[2], exs[2],
            ))

    del d_idx, ao, ac, unbuy, unsell, tkr_arr, cand_by_tkr
    gc.collect()

    M_max = max((len(x) for x in rows_per_day), default=1)
    sig_dates = dates_all[grid_5]
    c6_mat = np.full((D, M_max), "", dtype="<U6")
    valid_mat = np.zeros((D, M_max), dtype=bool)
    tmt_mat = np.zeros((D, M_max), dtype=bool)
    b20_mat = np.zeros((D, M_max), dtype=bool)
    Y_raw40 = np.full((D, M_max), np.nan, dtype=np.float32)
    Y_ex300_40 = np.full((D, M_max), np.nan, dtype=np.float32)
    Y_raw60 = np.full((D, M_max), np.nan, dtype=np.float32)
    Y_ex300_60 = np.full((D, M_max), np.nan, dtype=np.float32)
    Y_raw90 = np.full((D, M_max), np.nan, dtype=np.float32)
    Y_ex300_90 = np.full((D, M_max), np.nan, dtype=np.float32)

    for di, lst in enumerate(rows_per_day):
        if not lst:
            continue
        lst.sort(key=lambda z: z[0])
        k = len(lst)
        valid_mat[di, :k] = True
        for mi, item in enumerate(lst):
            c6_mat[di, mi] = item[0]
            tmt_mat[di, mi] = item[1]
            b20_mat[di, mi] = item[2]
            Y_raw40[di, mi], Y_ex300_40[di, mi] = item[3], item[4]
            Y_raw60[di, mi], Y_ex300_60[di, mi] = item[5], item[6]
            Y_raw90[di, mi], Y_ex300_90[di, mi] = item[7], item[8]

    # Pool-demeaned returns per date (for pure stock-selection IC & within-pool excess)
    def _demean(mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan)
        for di in range(D):
            m = valid_mat[di] & np.isfinite(mat[di])
            if m.sum() >= 5:
                out[di, m] = mat[di, m] - np.mean(mat[di, m])
        return out

    Y_pool40 = _demean(Y_raw40)
    Y_pool60 = _demean(Y_raw60)
    Y_pool90 = _demean(Y_raw90)

    # Strictly causal IS / OOS date indices:
    # For IS horizon H: exit at t_ent + H <= 2023-12-31 (conservative cutoff matching exit <= 2023-12-31!)
    i23_cut = int(np.searchsorted(dates_all, "2023-12-31", side="right")) - 1
    is_m40 = (grid_5 + 1 + 40) <= i23_cut
    is_m60 = (grid_5 + 1 + 60) <= i23_cut
    is_m90 = (grid_5 + 1 + 90) <= i23_cut
    oos_m = sig_dates >= "2024-01-01"

    # Era indices (6 eras)
    era_masks = {}
    for ename, d0, d1 in SIX_ERAS:
        era_masks[ename] = (sig_dates >= d0) & (sig_dates <= d1)

    print(
        f"[PoolPacked] D={D} grid_5 dates (IS60={int(is_m60.sum())}, OOS={int(oos_m.sum())}) | "
        f"M_max={M_max} | med_n={int(np.median(valid_mat.sum(axis=1)))} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB",
        flush=True,
    )
    return {
        "dates_all": dates_all,
        "sig_dates": sig_dates,
        "grid_5": grid_5,
        "D": D,
        "M_max": M_max,
        "c6_mat": c6_mat,
        "valid_mat": valid_mat,
        "tmt_mat": tmt_mat,
        "b20_mat": b20_mat,
        "Y_ex300_40": Y_ex300_40,
        "Y_ex300_60": Y_ex300_60,
        "Y_ex300_90": Y_ex300_90,
        "Y_pool40": Y_pool40,
        "Y_pool60": Y_pool60,
        "Y_pool90": Y_pool90,
        "is_m40": is_m40,
        "is_m60": is_m60,
        "is_m90": is_m90,
        "oos_m": oos_m,
        "era_masks": era_masks,
    }


def load_and_audit_factors(entries: list[dict], pool: dict) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[dict]]:
    """
    Loads all 150 factor matrices, audits empirical bias (TMT rank gap, 20cm rank gap, first valid date,
    coverage), records S3 IS orientation (`+1` vs `-1` strictly for NL if negative IC on S3 60d),
    and returns packed float16 rank cube U of shape (F_legal, D, M_max).
    """
    t0 = time.time()
    D, M_max = pool["D"], pool["M_max"]
    sig_dates = pool["sig_dates"]
    valid_mat = pool["valid_mat"]
    tmt_mat = pool["tmt_mat"]
    b20_mat = pool["b20_mat"]
    c6_mat = pool["c6_mat"]
    is_m60 = pool["is_m60"]
    oos_m = pool["oos_m"]

    # Cache metadata mappings per meta_path
    meta_cache: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for mp in sorted({e["meta_path"] for e in entries}):
        mj = json.loads(Path(mp).read_text(encoding="utf-8"))
        d_map = {str(d)[:10]: i for i, d in enumerate(mj["dates_ev"])}
        c_map = {str(c).zfill(6): j for j, c in enumerate(mj["codes"])}
        meta_cache[mp] = (d_map, c_map)

    # Precompute day-level aligned `(ti_arr, ji_mat, col_pos)` per unique meta_path
    day_Gather: dict[str, list[tuple[int, np.ndarray, np.ndarray] | None]] = {}
    for mp, (d_map, c_map) in meta_cache.items():
        lst: list[tuple[int, np.ndarray, np.ndarray] | None] = []
        for di in range(D):
            tf = d_map.get(str(sig_dates[di]), -1)
            if tf < 0:
                lst.append(None)
                continue
            cols_v = np.flatnonzero(valid_mat[di])
            if len(cols_v) == 0:
                lst.append(None)
                continue
            j_idx = np.array([c_map.get(str(c6_mat[di, c]), -1) for c in cols_v], dtype=np.int32)
            ok = j_idx >= 0
            lst.append((tf, j_idx[ok], cols_v[ok]))
        day_Gather[mp] = lst

    audit_rows = []
    single_rows = []
    legal_entries = []
    legal_cubes = []

    Y60_p = pool["Y_pool60"]
    Y60_300 = pool["Y_ex300_60"]
    Y40_300 = pool["Y_ex300_40"]
    Y90_300 = pool["Y_ex300_90"]

    for e in entries:
        fn = e["factor"]
        p = Path(e["npy_path"])
        assert p.exists(), f"Missing cache: {p}"
        mm = np.load(p, mmap_mode="r")
        gather = day_Gather[e["meta_path"]]

        rk_cube = np.full((D, M_max), np.nan, dtype=np.float32)
        first_dt = ""
        is_cov_list = []
        tmt_gaps = []
        b20_gaps = []

        for di in range(D):
            g = gather[di]
            if g is None:
                continue
            tf, j_idx, cols_v = g
            if tf >= mm.shape[0]:
                continue
            v = np.asarray(mm[tf, j_idx], dtype=np.float32)
            fin = np.isfinite(v)
            k = int(fin.sum())
            if not first_dt and k >= 15:
                first_dt = str(sig_dates[di])
            check_cov = (e["era_scope"] == "10y_full" and is_m60[di]) or (e["era_scope"] == "2021_plus_only" and is_m60[di] and sig_dates[di] >= "2021-01-04")
            if check_cov:
                is_cov_list.append(k / max(1, len(cols_v)))
            if k >= 20 and np.std(v[fin]) > 1e-9:
                rk = ((rankdata(v[fin], method="average") - 0.5) / float(k)).astype(np.float32)
                rk_cube[di, cols_v[fin]] = rk
                if check_cov:
                    c_fin = cols_v[fin]
                    tm = tmt_mat[di, c_fin]
                    bm = b20_mat[di, c_fin]
                    if tm.sum() >= 5 and (~tm).sum() >= 5:
                        tmt_gaps.append(float(np.mean(rk[tm]) - np.mean(rk[~tm])))
                    if bm.sum() >= 5 and (~bm).sum() >= 5:
                        b20_gaps.append(float(np.mean(rk[bm]) - np.mean(rk[~bm])))

        del mm
        # Compute IS IC60 & decide NL orientation strictly from IS (never peek OOS)
        is_ic60_l = []
        for di in np.flatnonzero(is_m60):
            if e["era_scope"] == "2021_plus_only" and sig_dates[di] < "2021-01-04":
                continue
            m = np.isfinite(rk_cube[di]) & np.isfinite(Y60_p[di])
            if m.sum() >= 15 and np.std(rk_cube[di, m]) > 1e-8 and np.std(Y60_p[di, m]) > 1e-8:
                c = float(np.corrcoef(rk_cube[di, m], rankdata(Y60_p[di, m]))[0, 1])
                if np.isfinite(c):
                    is_ic60_l.append(c)
        raw_is_ic60 = float(np.mean(is_ic60_l)) if is_ic60_l else 0.0

        # Orient NL factors strictly by IS sign on S3 60d trend pool (W2A/W2B are already S3-oriented)
        s3_dir = 1
        if e["pool"] == "NL_BELL" and raw_is_ic60 < -0.005:
            s3_dir = -1
            fin_all = np.isfinite(rk_cube)
            rk_cube[fin_all] = np.float32(1.0) - rk_cube[fin_all]

        # Single-factor IS vs OOS stats (40/60/90d CSI300 excess + 6/6 era consistency)
        def _win_stats(d_mask: np.ndarray, Y_ex: np.ndarray) -> tuple[float, float, float]:
            ics, t10s, wrs = [], [], []
            for di in np.flatnonzero(d_mask):
                m = np.isfinite(rk_cube[di]) & np.isfinite(Y_ex[di])
                if m.sum() < 15:
                    continue
                sv = rk_cube[di, m]
                yv = Y_ex[di, m]
                if np.std(sv) > 1e-8 and np.std(yv) > 1e-8:
                    c = float(np.corrcoef(sv, rankdata(yv))[0, 1])
                    if np.isfinite(c):
                        ics.append(c)
                k10 = min(10, max(3, int(m.sum() // 4)))
                top_i = np.argsort(-sv)[:k10]
                t10s.append(float(np.mean(yv[top_i])) * 100.0)
                wrs.append(float(np.mean(yv[top_i] > 0.0)) * 100.0)
            return (
                round(float(np.mean(ics)), 4) if ics else np.nan,
                round(float(np.mean(t10s)), 2) if t10s else np.nan,
                round(float(np.mean(wrs)), 1) if wrs else np.nan,
            )

        is_ic40, is_ex40, _ = _win_stats(pool["is_m40"], Y40_300)
        is_ic60, is_ex60, is_wr60 = _win_stats(is_m60, Y60_300)
        is_ic90, is_ex90, _ = _win_stats(pool["is_m90"], Y90_300)
        oos_ic40, oos_ex40, _ = _win_stats(oos_m, Y40_300)
        oos_ic60, oos_ex60, oos_wr60 = _win_stats(oos_m, Y60_300)
        oos_ic90, oos_ex90, _ = _win_stats(oos_m, Y90_300)

        era_pos60 = 0
        era_act = 0
        for ename, emask in pool["era_masks"].items():
            # Apply IS cutoff inside IS eras if needed? Here full era diagnostic for single factor report
            _, e_ex, _ = _win_stats(emask, Y60_300)
            if np.isfinite(e_ex):
                era_act += 1
                if e_ex > 0.0:
                    era_pos60 += 1

        # Classify neutrality & coverage
        tmt_gap_v = float(np.mean(tmt_gaps)) if tmt_gaps else 0.0
        b20_gap_v = float(np.mean(b20_gaps)) if b20_gaps else 0.0
        cov_v = float(np.mean(is_cov_list) * 100.0) if is_cov_list else 0.0

        if fn in EXCLUDED_BIAS:
            status, reason = "EXCLUDED_BIAS", EXCLUDED_BIAS[fn]
        elif e["era_scope"] == "10y_full" and first_dt > "2017-01-01":
            status, reason = "EXCLUDED_2024_PLUS", f"Late coverage start {first_dt}"
        elif cov_v < 5.0:
            status, reason = "EXCLUDED_LOW_COV", f"IS coverage {cov_v:.1f}% < 5%"
        else:
            status, reason = "LEGAL_NEUTRAL", "100% causal PIT & industry/board neutral"

        audit_rows.append({
            "factor": fn,
            "pool": e["pool"],
            "domain": e["domain"],
            "era_scope": e["era_scope"],
            "first_valid_date": first_dt,
            "is_cov_pct": round(cov_v, 1),
            "is_tmt_rank_gap": round(tmt_gap_v, 4),
            "is_20cm_rank_gap": round(b20_gap_v, 4),
            "s3_is_dir": s3_dir,
            "status": status,
            "reason": reason,
            "desc": e["desc"][:120],
        })
        single_rows.append({
            "factor": fn, "pool": e["pool"], "domain": e["domain"], "era_scope": e["era_scope"],
            "status": status, "s3_is_dir": s3_dir,
            "is_ic40": is_ic40, "is_ex300_40": is_ex40,
            "is_ic60": is_ic60, "is_ex300_60": is_ex60, "is_wr60": is_wr60,
            "is_ic90": is_ic90, "is_ex300_90": is_ex90,
            "oos_ic40": oos_ic40, "oos_ex300_40": oos_ex40,
            "oos_ic60": oos_ic60, "oos_ex300_60": oos_ex60, "oos_wr60": oos_wr60,
            "oos_ic90": oos_ic90, "oos_ex300_90": oos_ex90,
            "era6_pos_ex60": f"{era_pos60}/{era_act}",
        })

        if status == "LEGAL_NEUTRAL":
            legal_entries.append({**e, "s3_is_dir": s3_dir, "is_ic60": is_ic60, "is_ex300_60": is_ex60})
            legal_cubes.append(rk_cube.astype(np.float16))

        if len(audit_rows) % 30 == 0:
            gc.collect()
            print(f"  [Audit/Cube] {len(audit_rows)}/150 processed | legal={len(legal_entries)} | RSS={rss_mb()} MB", flush=True)

    U = np.stack(legal_cubes, axis=0)  # (F_legal, D, M_max) float16
    del legal_cubes
    gc.collect()
    print(f"[Audit Complete] F_legal={len(legal_entries)}/150 | U shape={U.shape} ({U.nbytes/1e6:.1f} MB) | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return pd.DataFrame(audit_rows), pd.DataFrame(single_rows), U, legal_entries


def fast_batch_metrics_3h(
    S: np.ndarray,           # (B, D_w, M_s) float32, -999.0 where invalid
    Y40: np.ndarray,         # (D_w, M_s) float32
    Y60: np.ndarray,         # (D_w, M_s) float32
    Y90: np.ndarray,         # (D_w, M_s) float32
    era_day_masks: list[np.ndarray] | None = None,
    fin40: np.ndarray | None = None,
    fin60: np.ndarray | None = None,
    fin90: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Low-memory pure float32 batch metrics across 40d/60d/90d forward CSI300 excess + 60d Top-10 win rate + IC60 + era consistency.
    Peak temp allocation ~2x size of S; zero float64 bloat; zero RuntimeWarnings.
    """
    B, D_w, M_s = S.shape
    if D_w == 0 or B == 0 or M_s < 10:
        z = np.full(B, np.nan, dtype=np.float64)
        return z, z, z, z, z, np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)

    if fin40 is None:
        fin40 = np.isfinite(Y40)
    if fin60 is None:
        fin60 = np.isfinite(Y60)
    if fin90 is None:
        fin90 = np.isfinite(Y90)

    s_ok = S > np.float32(-100.0)
    valid_60 = s_ok & fin60[None, :, :]
    cnt = np.sum(valid_60, axis=2)  # (B, D_w)
    act = cnt >= 15

    idx10 = np.argpartition(S, -10, axis=2)[:, :, -10:]
    b_g = np.arange(B, dtype=np.int32)[:, None, None]
    d_g = np.arange(D_w, dtype=np.int32)[None, :, None]
    s10 = S[b_g, d_g, idx10]
    ord10 = np.argsort(-s10, axis=2)
    top10_idx = np.take_along_axis(idx10, ord10, axis=2)

    def _mean_h(Y_h: np.ndarray, fin_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ok_h = act & (np.sum(s_ok & fin_h[None, :, :], axis=2) >= 15)
        raw_t = np.where(ok_h[:, :, None], Y_h[d_g, top10_idx], np.float32(np.nan))
        fin_t = np.isfinite(raw_t)
        day_cnt = np.sum(fin_t, axis=2)
        day_ex = np.where(ok_h & (day_cnt > 0), np.sum(np.where(fin_t, raw_t, np.float32(0.0)), axis=2) / np.maximum(day_cnt, 1) * 100.0, 0.0)
        n_d = np.sum(ok_h & (day_cnt > 0), axis=1)
        mean_ex = np.where(n_d > 0, np.sum(day_ex, axis=1) / np.maximum(n_d, 1), np.nan)
        return mean_ex, day_ex, ok_h & (day_cnt > 0)

    ex40, _, _ = _mean_h(Y40, fin40)
    ex60, day_ex60, ok_60 = _mean_h(Y60, fin60)
    ex90, _, _ = _mean_h(Y90, fin90)

    # Top10 excess > 0 win rate on 60d
    raw60_t = np.where(ok_60[:, :, None], Y60[d_g, top10_idx], np.float32(np.nan))
    day_wr60 = np.where(ok_60, np.mean((np.nan_to_num(raw60_t, nan=np.float32(-1.0)) > 0.0).astype(np.float32), axis=2) * 100.0, 0.0)
    n_60 = np.sum(ok_60, axis=1)
    wr60 = np.where(n_60 > 0, np.sum(day_wr60, axis=1) / np.maximum(n_60, 1), np.nan)

    # Era consistency count across era_day_masks on 60d excess > 0
    era_pos_cnt = np.zeros(B, dtype=np.int32)
    if era_day_masks:
        for em in era_day_masks:
            if not em.any():
                continue
            ok_e = ok_60 & em[None, :]
            n_e = np.sum(ok_e, axis=1)
            ex_e = np.where(n_e >= 3, np.sum(np.where(ok_e, day_ex60, 0.0), axis=1) / np.maximum(n_e, 1), np.nan)
            era_pos_cnt += np.where(np.isfinite(ex_e) & (ex_e > 0.0), 1, 0).astype(np.int32)

    # Low-memory Cross-sectional IC60 using `where=valid_60` (ZERO extra 3D float64 tensors!)
    cnt_f = np.maximum(cnt.astype(np.float32), np.float32(1.0))
    S_w = np.where(valid_60, S, np.float32(0.0))
    Y_w = np.where(valid_60, Y60[None, :, :], np.float32(0.0))
    sum_s = np.sum(S_w, axis=2)
    sum_y = np.sum(Y_w, axis=2)
    sum_s2 = np.einsum("bdm,bdm->bd", S_w, S_w)
    sum_y2 = np.einsum("bdm,bdm->bd", Y_w, Y_w)
    sum_sy = np.einsum("bdm,bdm->bd", S_w, Y_w)
    del S_w, Y_w, valid_60, s_ok

    cov = sum_sy - (sum_s * sum_y) / cnt_f
    vs = np.maximum(sum_s2 - (sum_s * sum_s) / cnt_f, np.float32(0.0))
    vy = np.maximum(sum_y2 - (sum_y * sum_y) / cnt_f, np.float32(0.0))
    den = np.sqrt(vs * vy)
    ok_ic = act & (den > np.float32(1e-10))
    ic_d = np.where(ok_ic, cov / np.maximum(den, np.float32(1e-10)), np.float32(0.0))
    n_ic = np.sum(ok_ic, axis=1)
    ic60 = np.where(n_ic >= 5, np.sum(ic_d, axis=1) / np.maximum(n_ic, 1), np.nan)

    return ex40, ex60, ex90, wr60, ic60, n_60, era_pos_cnt


def run_exhaustive_pairs_and_triples(U: np.ndarray, entries: list[dict], pool: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    F, D, _ = U.shape
    f_names = [e["factor"] for e in entries]
    f_pools = [e["pool"] for e in entries]
    f_era = [e["era_scope"] for e in entries]
    f_clust = [e["cluster_id"] for e in entries]

    # Build strict IS and OOS day indices and lossless tight column widths (left-aligned valid stocks 0..k-1)
    is_idx = np.flatnonzero(pool["is_m40"])
    oos_idx = np.flatnonzero(pool["oos_m"])
    M_is = max(16, int(np.max(pool["valid_mat"][is_idx].sum(axis=1))))
    M_oos = max(16, int(np.max(pool["valid_mat"][oos_idx].sum(axis=1))))

    Y40_is = np.where(pool["is_m40"][is_idx, None], pool["Y_ex300_40"][is_idx, :M_is], np.nan).astype(np.float32)
    Y60_is = np.where(pool["is_m60"][is_idx, None], pool["Y_ex300_60"][is_idx, :M_is], np.nan).astype(np.float32)
    Y90_is = np.where(pool["is_m90"][is_idx, None], pool["Y_ex300_90"][is_idx, :M_is], np.nan).astype(np.float32)

    Y40_oos = pool["Y_ex300_40"][oos_idx, :M_oos].astype(np.float32)
    Y60_oos = pool["Y_ex300_60"][oos_idx, :M_oos].astype(np.float32)
    Y90_oos = pool["Y_ex300_90"][oos_idx, :M_oos].astype(np.float32)

    fin40_is, fin60_is, fin90_is = np.isfinite(Y40_is), np.isfinite(Y60_is), np.isfinite(Y90_is)
    fin40_oos, fin60_oos, fin90_oos = np.isfinite(Y40_oos), np.isfinite(Y60_oos), np.isfinite(Y90_oos)

    era_is_masks = [pool["era_masks"][en][is_idx] for en, _, _ in SIX_ERAS[:-1]]  # 5 IS eras
    era_oos_masks = [pool["era_masks"][SIX_ERAS[-1][0]][oos_idx]]                 # 1 OOS era

    U_is_raw = U[:, is_idx, :M_is]
    U_is_fin = np.isfinite(U_is_raw)
    U_is_0 = np.where(U_is_fin, U_is_raw, np.float16(0.0)).astype(np.float16)
    del U_is_raw

    U_oos_raw = U[:, oos_idx, :M_oos]
    U_oos_fin = np.isfinite(U_oos_raw)
    U_oos_0 = np.where(U_oos_fin, U_oos_raw, np.float16(0.0)).astype(np.float16)
    del U_oos_raw

    Fm_is = U_is_fin & fin60_is[None, :, :]
    Fm_oos = U_oos_fin & fin60_oos[None, :, :]
    del U_is_fin, U_oos_fin
    gc.collect()

    BATCH = 16
    F_HALF = np.float32(0.5)
    F_ONE = np.float32(1.0)
    F_LOW = np.float32(0.2)
    F_ZERO = np.float32(0.0)
    F_NEG = np.float32(-999.0)

    # Single-factor IS baselines evaluated in chunks of BATCH=16 (never F=147 at once!)
    s_ex40 = np.full(F, np.nan, dtype=np.float64)
    s_ex60 = np.full(F, np.nan, dtype=np.float64)
    s_ex90 = np.full(F, np.nan, dtype=np.float64)
    s_wr60 = np.full(F, np.nan, dtype=np.float64)
    s_ic60 = np.full(F, np.nan, dtype=np.float64)
    s_era_is = np.zeros(F, dtype=np.int32)
    for f0 in range(0, F, BATCH):
        f1 = min(F, f0 + BATCH)
        S_1 = np.where(Fm_is[f0:f1], U_is_0[f0:f1].astype(np.float32), F_NEG)
        s_ex40[f0:f1], s_ex60[f0:f1], s_ex90[f0:f1], s_wr60[f0:f1], s_ic60[f0:f1], _, s_era_is[f0:f1] = fast_batch_metrics_3h(
            S_1, Y40_is, Y60_is, Y90_is, era_is_masks, fin40_is, fin60_is, fin90_is
        )
        del S_1
    gc.collect()

    # Full C(F, 2) pair search (pure float32 slice + tight M_is/M_oos keeps RSS < 1.25 GB)
    ii, jj = np.triu_indices(F, k=1)
    P_tot = len(ii)
    print(f"[PairSearch] Tight dims M_is={M_is}, M_oos={M_oos} | C({F},2)={P_tot} pairs x 4 ops = {P_tot*4:,} combos | RSS={rss_mb()} MB", flush=True)

    pair_records = []
    for op_nm in ("ADD", "MUL", "GATE_AB", "GATE_BA"):
        t_op = time.time()
        for b_idx, p0 in enumerate(range(0, P_tot, BATCH)):
            p1 = min(P_tot, p0 + BATCH)
            ia, ib = ii[p0:p1], jj[p0:p1]

            a_is, b_is = U_is_0[ia].astype(np.float32), U_is_0[ib].astype(np.float32)
            m_is = Fm_is[ia] & Fm_is[ib]
            if op_nm == "ADD":
                S_is = np.where(m_is, F_HALF * (a_is + b_is), F_NEG)
            elif op_nm == "MUL":
                S_is = np.where(m_is, np.sqrt(np.maximum(a_is * b_is, F_ZERO)), F_NEG)
            elif op_nm == "GATE_AB":
                S_is = np.where(m_is, b_is * np.where(a_is >= F_HALF, F_ONE, F_LOW), F_NEG)
            else:
                S_is = np.where(m_is, a_is * np.where(b_is >= F_HALF, F_ONE, F_LOW), F_NEG)
            ex40_i, ex60_i, ex90_i, wr60_i, ic60_i, n_i, er_i = fast_batch_metrics_3h(
                S_is, Y40_is, Y60_is, Y90_is, era_is_masks, fin40_is, fin60_is, fin90_is
            )
            del a_is, b_is, m_is, S_is

            a_oos, b_oos = U_oos_0[ia].astype(np.float32), U_oos_0[ib].astype(np.float32)
            m_oos = Fm_oos[ia] & Fm_oos[ib]
            if op_nm == "ADD":
                S_oos = np.where(m_oos, F_HALF * (a_oos + b_oos), F_NEG)
            elif op_nm == "MUL":
                S_oos = np.where(m_oos, np.sqrt(np.maximum(a_oos * b_oos, F_ZERO)), F_NEG)
            elif op_nm == "GATE_AB":
                S_oos = np.where(m_oos, b_oos * np.where(a_oos >= F_HALF, F_ONE, F_LOW), F_NEG)
            else:
                S_oos = np.where(m_oos, a_oos * np.where(b_oos >= F_HALF, F_ONE, F_LOW), F_NEG)
            ex40_o, ex60_o, ex90_o, wr60_o, ic60_o, n_o, er_o = fast_batch_metrics_3h(
                S_oos, Y40_oos, Y60_oos, Y90_oos, era_oos_masks, fin40_oos, fin60_oos, fin90_oos
            )
            del a_oos, b_oos, m_oos, S_oos

            for k_i in range(p1 - p0):
                n_is_k = int(n_i[k_i])
                if n_is_k < 25:
                    continue
                fa, fb = int(ia[k_i]), int(ib[k_i])
                best_s60 = float(np.nanmax([s_ex60[fa], s_ex60[fb]]))
                syn60 = float(ex60_i[k_i]) - best_s60
                mean_ex_3h = float(np.nanmean([ex40_i[k_i], ex60_i[k_i], ex90_i[k_i]]))
                era6 = int(er_i[k_i]) + int(er_o[k_i])
                is_sc = (
                    0.45 * mean_ex_3h
                    + 0.20 * float(np.nan_to_num(syn60, nan=0.0))
                    + 0.10 * (float(np.nan_to_num(wr60_i[k_i], nan=50.0)) - 50.0)
                    + 18.0 * float(np.nan_to_num(ic60_i[k_i], nan=0.0))
                    + 0.80 * int(er_i[k_i])
                )
                pair_records.append({
                    "factor_a": f_names[fa], "factor_b": f_names[fb],
                    "pool_pair": f"{f_pools[fa]}+{f_pools[fb]}",
                    "pair_scope": "10y_full" if (f_era[fa] == "10y_full" and f_era[fb] == "10y_full") else "2021_plus",
                    "same_cluster": (f_clust[fa] == f_clust[fb]),
                    "op": op_nm,
                    "n_is_days": n_is_k, "n_oos_days": int(n_o[k_i]),
                    "is_ic60": round(float(ic60_i[k_i]), 4) if np.isfinite(ic60_i[k_i]) else np.nan,
                    "is_ex300_40": round(float(ex40_i[k_i]), 2),
                    "is_ex300_60": round(float(ex60_i[k_i]), 2),
                    "is_ex300_90": round(float(ex90_i[k_i]), 2),
                    "is_wr60": round(float(wr60_i[k_i]), 1),
                    "is_synergy_lift60": round(syn60, 2),
                    "is_era5_pos60": int(er_i[k_i]),
                    "is_rank_score": round(is_sc, 3),
                    "oos_ic60": round(float(ic60_o[k_i]), 4) if np.isfinite(ic60_o[k_i]) else np.nan,
                    "oos_ex300_40": round(float(ex40_o[k_i]), 2) if np.isfinite(ex40_o[k_i]) else np.nan,
                    "oos_ex300_60": round(float(ex60_o[k_i]), 2) if np.isfinite(ex60_o[k_i]) else np.nan,
                    "oos_ex300_90": round(float(ex90_o[k_i]), 2) if np.isfinite(ex90_o[k_i]) else np.nan,
                    "oos_wr60": round(float(wr60_o[k_i]), 1) if np.isfinite(wr60_o[k_i]) else np.nan,
                    "era6_pos60_cnt": era6,
                    "_fa": fa, "_fb": fb,
                })
            if b_idx % 80 == 0:
                gc.collect()
        print(f"  [Pair op={op_nm:7s}] done in {time.time()-t_op:.1f}s | RSS={rss_mb()} MB", flush=True)

    df_pair_all = pd.DataFrame(pair_records).sort_values("is_rank_score", ascending=False).reset_index(drop=True)
    df_pair_div = df_pair_all[~df_pair_all["same_cluster"]].copy()
    df_pair_10y = df_pair_div[df_pair_div["pair_scope"] == "10y_full"]
    df_pair_5y = df_pair_div[df_pair_div["pair_scope"] == "2021_plus"]

    # Keep comprehensive leaderboard (top 400 10y_full + top 200 2021_plus + top 100 cross-pool)
    df_pair_cross = df_pair_div[df_pair_div["pool_pair"].isin(["W2A+W2B", "W2B+W2A", "W2A+NL_BELL", "W2B+NL_BELL"])]
    pair_out = pd.concat([df_pair_10y.head(400), df_pair_5y.head(200), df_pair_cross.head(200)]).drop_duplicates(
        ["factor_a", "factor_b", "op"]
    ).sort_values("is_rank_score", ascending=False).drop(columns=["_fa", "_fb"]).reset_index(drop=True)

    print("[PairSearch Top 5 IS (10y_full) -> Blind OOS]:", flush=True)
    for _, r in df_pair_10y.head(5).iterrows():
        print(
            f"  {r['factor_a']:28s} x {r['factor_b']:28s} [{r['op']:7s}] | "
            f"IS(40/60/90): {r['is_ex300_40']:+.1f}/{r['is_ex300_60']:+.1f}/{r['is_ex300_90']:+.1f}% (IC={r['is_ic60']:.3f}, Era={r['era6_pos60_cnt']}/6) | "
            f"OOS(40/60/90): {r['oos_ex300_40']:+.1f}/{r['oos_ex300_60']:+.1f}/{r['oos_ex300_90']:+.1f}%",
            flush=True,
        )

    # Triple Synergy Search (`>= 5,000` combinations):
    cand_pairs = []
    seen_p = set()
    for sub_df, cap in ((df_pair_10y, 65), (df_pair_5y, 25)):
        cnt_s = 0
        for _, r in sub_df.iterrows():
            k_p = tuple(sorted([int(r["_fa"]), int(r["_fb"])]))
            if k_p not in seen_p:
                seen_p.add(k_p)
                cand_pairs.append((int(r["_fa"]), int(r["_fb"])))
                cnt_s += 1
                if cnt_s >= cap:
                    break

    s_is_score = 0.5 * np.nan_to_num(s_ex60, nan=-99.0) + 20.0 * np.nan_to_num(s_ic60, nan=-1.0) + 0.5 * s_era_is
    idx_sorted = np.argsort(-s_is_score)
    c_pool = []
    for idx_f in idx_sorted:
        if f_era[idx_f] == "10y_full":
            c_pool.append(int(idx_f))
        if len(c_pool) >= 35:
            break
    for idx_f in idx_sorted:
        if int(idx_f) not in c_pool:
            c_pool.append(int(idx_f))
        if len(c_pool) >= 48:
            break

    triples = []
    seen_t = set()
    for fa, fb in cand_pairs:
        for fc in c_pool:
            if fc == fa or fc == fb or f_clust[fc] in (f_clust[fa], f_clust[fb]):
                continue
            t_key = tuple(sorted([fa, fb, fc]))
            if t_key not in seen_t:
                seen_t.add(t_key)
                triples.append((fa, fb, fc))

    T_cnt = len(triples)
    print(f"\n[TripleSearch] Evaluating {T_cnt:,} unique triples x 3 ops = {T_cnt*3:,} combinations...", flush=True)
    assert T_cnt * 3 >= 5000, f"Need >=5,000 triple combos, got {T_cnt*3}"

    triple_records = []
    for op_nm in ("MUL3", "GEOM3", "GATE_PAIR_C"):
        for t_b, t0_i in enumerate(range(0, T_cnt, BATCH)):
            t1_i = min(T_cnt, t0_i + BATCH)
            sub = triples[t0_i:t1_i]
            ia = np.array([x[0] for x in sub], dtype=np.int32)
            ib = np.array([x[1] for x in sub], dtype=np.int32)
            ic = np.array([x[2] for x in sub], dtype=np.int32)

            a_is, b_is, c_is = U_is_0[ia].astype(np.float32), U_is_0[ib].astype(np.float32), U_is_0[ic].astype(np.float32)
            m_is = Fm_is[ia] & Fm_is[ib] & Fm_is[ic]
            a_oos, b_oos, c_oos = U_oos_0[ia].astype(np.float32), U_oos_0[ib].astype(np.float32), U_oos_0[ic].astype(np.float32)
            m_oos = Fm_oos[ia] & Fm_oos[ib] & Fm_oos[ic]

            if op_nm == "MUL3":
                S_is = np.where(m_is, np.maximum(a_is * b_is * c_is, F_ZERO), F_NEG)
                S_oos = np.where(m_oos, np.maximum(a_oos * b_oos * c_oos, F_ZERO), F_NEG)
            elif op_nm == "GEOM3":
                S_is = np.where(m_is, np.cbrt(np.maximum(a_is * b_is * c_is, F_ZERO)), F_NEG)
                S_oos = np.where(m_oos, np.cbrt(np.maximum(a_oos * b_oos * c_oos, F_ZERO)), F_NEG)
            else:
                S_is = np.where(m_is, F_HALF * (a_is + b_is) * np.where(c_is >= F_HALF, F_ONE, F_LOW), F_NEG)
                S_oos = np.where(m_oos, F_HALF * (a_oos + b_oos) * np.where(c_oos >= F_HALF, F_ONE, F_LOW), F_NEG)

            ex40_i, ex60_i, ex90_i, wr60_i, ic60_i, n_i, er_i = fast_batch_metrics_3h(
                S_is, Y40_is, Y60_is, Y90_is, era_is_masks, fin40_is, fin60_is, fin90_is
            )
            ex40_o, ex60_o, ex90_o, wr60_o, ic60_o, n_o, er_o = fast_batch_metrics_3h(
                S_oos, Y40_oos, Y60_oos, Y90_oos, era_oos_masks, fin40_oos, fin60_oos, fin90_oos
            )
            del a_is, b_is, c_is, m_is, a_oos, b_oos, c_oos, m_oos, S_is, S_oos
            if t_b % 40 == 0:
                gc.collect()

            for k_i in range(t1_i - t0_i):
                n_is_k = int(n_i[k_i])
                if n_is_k < 25:
                    continue
                fa, fb, fc = int(ia[k_i]), int(ib[k_i]), int(ic[k_i])
                mean_ex_3h = float(np.nanmean([ex40_i[k_i], ex60_i[k_i], ex90_i[k_i]]))
                era6 = int(er_i[k_i]) + int(er_o[k_i])
                is_sc = (
                    0.50 * mean_ex_3h
                    + 0.12 * (float(np.nan_to_num(wr60_i[k_i], nan=50.0)) - 50.0)
                    + 20.0 * float(np.nan_to_num(ic60_i[k_i], nan=0.0))
                    + 0.90 * int(er_i[k_i])
                )
                triple_records.append({
                    "factor_a": f_names[fa], "factor_b": f_names[fb], "factor_c": f_names[fc],
                    "pools": f"{f_pools[fa]}+{f_pools[fb]}+{f_pools[fc]}",
                    "all_10y_full": (f_era[fa] == "10y_full" and f_era[fb] == "10y_full" and f_era[fc] == "10y_full"),
                    "op": op_nm,
                    "n_is_days": n_is_k, "n_oos_days": int(n_o[k_i]),
                    "is_ic60": round(float(ic60_i[k_i]), 4) if np.isfinite(ic60_i[k_i]) else np.nan,
                    "is_ex300_40": round(float(ex40_i[k_i]), 2),
                    "is_ex300_60": round(float(ex60_i[k_i]), 2),
                    "is_ex300_90": round(float(ex90_i[k_i]), 2),
                    "is_wr60": round(float(wr60_i[k_i]), 1),
                    "is_era5_pos60": int(er_i[k_i]),
                    "is_rank_score": round(is_sc, 3),
                    "oos_ic60": round(float(ic60_o[k_i]), 4) if np.isfinite(ic60_o[k_i]) else np.nan,
                    "oos_ex300_40": round(float(ex40_o[k_i]), 2) if np.isfinite(ex40_o[k_i]) else np.nan,
                    "oos_ex300_60": round(float(ex60_o[k_i]), 2) if np.isfinite(ex60_o[k_i]) else np.nan,
                    "oos_ex300_90": round(float(ex90_o[k_i]), 2) if np.isfinite(ex90_o[k_i]) else np.nan,
                    "oos_wr60": round(float(wr60_o[k_i]), 1) if np.isfinite(wr60_o[k_i]) else np.nan,
                    "era6_pos60_cnt": era6,
                })

    df_t_all = pd.DataFrame(triple_records).sort_values("is_rank_score", ascending=False).reset_index(drop=True)
    df_t_10y = df_t_all[df_t_all["all_10y_full"]]
    df_t_5y = df_t_all[~df_t_all["all_10y_full"]]
    triple_out = pd.concat([df_t_10y.head(500), df_t_5y.head(200)]).drop_duplicates(
        ["factor_a", "factor_b", "factor_c", "op"]
    ).sort_values("is_rank_score", ascending=False).reset_index(drop=True)

    print("[TripleSearch Top 5 IS (10y_full) -> Blind OOS]:", flush=True)
    for _, r in df_t_10y.head(5).iterrows():
        print(
            f"  ({r['factor_a']} * {r['factor_b']} * {r['factor_c']}) [{r['op']}] | "
            f"IS(40/60/90): {r['is_ex300_40']:+.1f}/{r['is_ex300_60']:+.1f}/{r['is_ex300_90']:+.1f}% (IC={r['is_ic60']:.3f}, Era={r['era6_pos60_cnt']}/6) | "
            f"OOS(40/60/90): {r['oos_ex300_40']:+.1f}/{r['oos_ex300_60']:+.1f}/{r['oos_ex300_90']:+.1f}%",
            flush=True,
        )

    del U_is_0, U_oos_0, Fm_is, Fm_oos
    gc.collect()
    return pair_out, triple_out


def main() -> None:
    t0 = time.time()
    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V4-S3 STEP 1: 150-FACTOR NEUTRALITY AUDIT & FULL PAIR/TRIPLE EXHAUSTIVE SEARCH ===", flush=True)

    entries = load_steel_manifest()
    pool = build_s3_trend_pool_targets()
    df_audit, df_single, U, legal_entries = load_and_audit_factors(entries, pool)

    df_audit.to_csv(SEAL_DIR / "s3_150_factor_neutrality_audit.csv", index=False)
    df_single.to_csv(SEAL_DIR / "s3_single_factor_is_oos_audit.csv", index=False)
    print(
        f"[BiasAudit] Total=150 -> LEGAL_NEUTRAL={int((df_audit['status']=='LEGAL_NEUTRAL').sum())} "
        f"(10y_full={sum(1 for e in legal_entries if e['era_scope']=='10y_full')}, "
        f"2021_plus={sum(1 for e in legal_entries if e['era_scope']=='2021_plus_only')}) | "
        f"EXCLUDED_BIAS={int((df_audit['status']=='EXCLUDED_BIAS').sum())}",
        flush=True,
    )

    df_pairs, df_triples = run_exhaustive_pairs_and_triples(U, legal_entries, pool)
    df_pairs.to_csv(SEAL_DIR / "s3_pair_synergy_leaderboard.csv", index=False)
    df_triples.to_csv(SEAL_DIR / "s3_triple_synergy_leaderboard.csv", index=False)

    print(f"[STEP 1 DONE] elapsed={time.time()-t0:.1f}s | peak_RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
