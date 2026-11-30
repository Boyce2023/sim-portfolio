"""Causal broker, industry-report, W03 3-layer SW2 heat, and Xueqiu/Guba builders."""
from __future__ import annotations

import gc
import re
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

from s3_pit_hygiene import (
    DATA_DIR,
    EM_IND_TO_SW2,
    assert_broker_pit_hygiene,
    assert_rss_budget,
)
from s3_pit_sources import _causal_sliding_hist_p95, _norm_code6

EUPHORIA_RE = re.compile(
    r"(翻倍|起飞|目标价|暴涨|牛市|龙头|千亿|万亿|涨停|连板|主升浪|大牛|必涨|锁仓|不卖|格局|爆赚|买爆|起爆|妖股|十倍)"
)


def _rolling_sum_2d(arr: np.ndarray, win: int) -> np.ndarray:
    """Exact causal rolling sum along axis=0 for (T, N) int arrays."""
    cs = np.cumsum(arr.astype(np.int32), axis=0, dtype=np.int32)
    out = cs.copy()
    if win < arr.shape[0]:
        out[win:] = cs[win:] - cs[:-win]
    return out


def _save_sharded(tmp_dir: Path, name: str, arr: np.ndarray, chunk_size: int) -> list[str]:
    out_paths: list[str] = []
    n_s = arr.shape[1]
    for b, s0 in enumerate(range(0, n_s, chunk_size)):
        p = tmp_dir / f"{name}_b{b}.npy"
        np.save(p, arr[:, s0 : s0 + chunk_size].astype(np.float32, copy=False), allow_pickle=False)
        out_paths.append(str(p))
    return out_paths


def build_sw2_indrep_and_heat_matrices(
    dates_all: np.ndarray,
    sw2_list: list[str],
    cutoff_date: str | None,
) -> tuple[dict[str, np.ndarray], dict[str, int], dict]:
    """Build (T_all, N_sw2) causal matrices for indrep_30d_p95 & W03 3-layer SW2 heat."""
    n_t = len(dates_all)
    n_sw2 = len(sw2_list)
    sw2_to_idx = {name: i for i, name in enumerate(sw2_list)}

    ir = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "org_name", "industry_name"],
    )
    ir["publish_date"] = ir["publish_date"].astype(str).str.slice(0, 10)
    ir = ir[ir["org_name"] != "头豹研究院"].copy()
    if cutoff_date:
        ir = ir[ir["publish_date"] <= cutoff_date].copy()
    ir["sw2"] = ir["industry_name"].astype(str).map(lambda x: EM_IND_TO_SW2.get(x, x))
    ir = ir[ir["sw2"].isin(sw2_to_idx)].copy()
    t_idx = np.searchsorted(dates_all, ir["publish_date"].to_numpy(dtype=object), side="left") + 1
    keep = (t_idx >= 0) & (t_idx < n_t)
    t_idx = t_idx[keep]
    s_idx = ir["sw2"].iloc[keep].map(sw2_to_idx).to_numpy(dtype=np.int32)
    ir_1d = np.zeros((n_t, n_sw2), dtype=np.int32)
    np.add.at(ir_1d, (t_idx, s_idx), 1)
    ir_30d = _rolling_sum_2d(ir_1d, 30)
    ir_active = dates_all >= "2021-01-05"
    ir_pct, ir_p95 = _causal_sliding_hist_p95(ir_30d, ir_active, win_days=250, cap=200, min_pos_obs=20)
    ir_cnt_out = ir_30d.astype(np.float32)
    ir_cnt_out[~ir_active, :] = np.nan
    n_ir_used = int(len(ir))
    del ir, ir_1d, ir_30d, ir_pct
    gc.collect()

    ht = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "heat_z_60d_t1", "mainline_20d_z120_t1", "flash_x_ir_resonance_t1",
            "inst_ind_lead_z_3layer_t1", "inst_lead_minus_retail_lag_3layer_t1",
        ],
    )
    ht = ht[ht["theme_layer"] == "SW2"].copy()
    ht["trade_date"] = ht["trade_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        ht = ht[ht["trade_date"] <= cutoff_date].copy()
    date_to_t = {str(d): i for i, d in enumerate(dates_all)}
    ht["t_i"] = ht["trade_date"].map(date_to_t)
    ht["s_i"] = ht["theme_name"].map(sw2_to_idx)
    ht = ht.dropna(subset=["t_i", "s_i"]).copy()
    ti = ht["t_i"].to_numpy(dtype=np.int32)
    si = ht["s_i"].to_numpy(dtype=np.int32)

    col_map = {
        "w03_heat_z_60d": "heat_z_60d_t1",
        "w03_mainline_20d_z120": "mainline_20d_z120_t1",
        "w03_flash_x_ir_res": "flash_x_ir_resonance_t1",
        "w03_inst_lead_z": "inst_ind_lead_z_3layer_t1",
        "w03_inst_minus_retail": "inst_lead_minus_retail_lag_3layer_t1",
        "w03_3layer_heat": "inst_ind_lead_z_3layer_t1",
    }
    sw2_mats: dict[str, np.ndarray] = {
        "indrep_30d_cnt": ir_cnt_out,
        "indrep_30d_p95": ir_p95,
    }
    for out_k, src_k in col_map.items():
        mat = np.full((n_t, n_sw2), np.nan, dtype=np.float32)
        mat[ti, si] = ht[src_k].to_numpy(dtype=np.float32)
        sw2_mats[out_k] = mat
    avail = np.isfinite(sw2_mats["w03_3layer_heat"]).astype(np.float32)
    avail[dates_all < "2021-01-05", :] = np.nan
    sw2_mats["w03_heat_avail_flag"] = avail
    del ht
    gc.collect()
    return sw2_mats, sw2_to_idx, {"indrep_rows": n_ir_used, "sw2_count": n_sw2}


def _map_timestamps_causal_1500(
    dates_all: np.ndarray,
    d_arr: np.ndarray,
    hm_arr: np.ndarray,
    code6_to_s: dict[str, int],
    sym_list: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Map timestamps (<= T 15:00) strictly onto (t_idx, s_idx) with zero lookahead."""
    n_t = len(dates_all)
    idx = np.searchsorted(dates_all, d_arr, side="left")
    in_rng = idx < n_t
    after_close = np.zeros(len(idx), dtype=bool)
    after_close[in_rng] = (dates_all[idx[in_rng]] == d_arr[in_rng]) & (hm_arr[in_rng] > "15:00:00")
    idx[after_close] += 1
    valid = idx < n_t
    s_idx = np.array([code6_to_s.get(str(sym).strip().zfill(6), -1) for sym in sym_list], dtype=np.int32)
    valid &= s_idx >= 0
    if valid.any():
        v_idx = idx[valid]
        v_dates = dates_all[v_idx]
        d_sub = d_arr[valid]
        hm_sub = hm_arr[valid]
        assert np.all((d_sub < v_dates) | ((d_sub == v_dates) & (hm_sub <= "15:00:00"))), "Causal <=15:00 assertion failed"
        return v_idx, s_idx[valid], valid
    return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), valid


def build_broker_and_social_memmaps(
    dates_all: np.ndarray,
    tickers_all: list[str],
    cutoff_date: str | None,
    tmp_dir: Path,
    chunk_size: int = 250,
) -> tuple[dict[str, list[str]], dict[str, np.ndarray], dict[str, int], dict]:
    """Build causal broker crowding & Xueqiu/Guba <=15:00 batch-sharded matrices (<1 GB RSS)."""
    n_t = len(dates_all)
    n_s = len(tickers_all)
    code6_to_s = {t.split(".")[0]: i for i, t in enumerate(tickers_all)}
    paths: dict[str, list[str]] = {}

    # 1. Broker reports strictly publish_date <= T-1, exclude 头豹研究院, NO eps_pred growth
    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "org_name", "rating_change_label", "is_first_coverage"],
    )
    br["publish_date"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[br["org_name"] != "头豹研究院"].copy()
    if cutoff_date:
        br = br[br["publish_date"] <= cutoff_date].copy()
    audit_br = assert_broker_pit_hygiene(br, cutoff_date)

    # Compute broker 90d crowding across ALL broker-covered code6 (strictly publish_date <= cutoff_date)
    # BEFORE projecting onto tickers_all so 2025/2026 IPO pre-IPO broker reports do NOT alter 2024 cross-sectional p95!
    br["code6"] = _norm_code6(br["code"])
    all_br_codes = sorted(br["code6"].unique())
    br_to_i = {c: i for i, c in enumerate(all_br_codes)}
    n_br = len(all_br_codes)
    br["b_i"] = br["code6"].map(br_to_i).astype(np.int32)
    t_idx = np.searchsorted(dates_all, br["publish_date"].to_numpy(dtype=object), side="left") + 1
    keep = (t_idx >= 0) & (t_idx < n_t)
    ti = t_idx[keep]
    bi = br["b_i"].iloc[keep].to_numpy(dtype=np.int32)
    is_fc = br["is_first_coverage"].iloc[keep].fillna(False).astype(bool).to_numpy()
    is_upg = (br["rating_change_label"].iloc[keep].astype(str) == "调高").to_numpy()
    del br
    gc.collect()

    cov_1d = np.zeros((n_t, n_br), dtype=np.int16)
    np.add.at(cov_1d, (ti, bi), 1)
    fc_1d = np.zeros((n_t, n_br), dtype=np.int16)
    if is_fc.any():
        np.add.at(fc_1d, (ti[is_fc], bi[is_fc]), 1)
    upg_1d = np.zeros((n_t, n_br), dtype=np.int16)
    if is_upg.any():
        np.add.at(upg_1d, (ti[is_upg], bi[is_upg]), 1)

    # Precompute projection pairs (src_bi -> dst_si) onto tickers_all
    dst_s_list = []
    src_b_list = []
    for c6, si_val in code6_to_s.items():
        b_val = br_to_i.get(c6, -1)
        if b_val >= 0:
            dst_s_list.append(si_val)
            src_b_list.append(b_val)
    dst_si = np.array(dst_s_list, dtype=np.int32)
    src_bi = np.array(src_b_list, dtype=np.int32)

    def _proj_and_save(name_k: str, mat_br: np.ndarray, active_mask: np.ndarray | None = None) -> None:
        out = np.zeros((n_t, n_s), dtype=np.float32) if active_mask is not None else np.zeros((n_t, n_s), dtype=np.float32)
        if active_mask is not None:
            out[~active_mask, :] = np.nan
        if len(dst_si) > 0:
            if active_mask is not None:
                out[np.ix_(active_mask, dst_si)] = mat_br[np.ix_(active_mask, src_bi)].astype(np.float32, copy=False)
            else:
                out[:, dst_si] = mat_br[:, src_bi].astype(np.float32, copy=False)
        paths[name_k] = _save_sharded(tmp_dir, name_k, out, chunk_size)
        del out

    br_active = dates_all >= "2021-01-05"
    for name, win, src in [
        ("broker_cov_30d", 30, cov_1d),
        ("broker_cov_60d", 60, cov_1d),
        ("broker_cov_90d", 90, cov_1d),
        ("broker_cov_180d", 180, cov_1d),
        ("broker_first_cov_30d", 30, fc_1d),
        ("broker_upgrade_60d", 60, upg_1d),
    ]:
        arr = _rolling_sum_2d(src, win)
        _proj_and_save(name, arr, br_active)
        if name == "broker_cov_90d":
            br_pct, br_p95 = _causal_sliding_hist_p95(arr, br_active, win_days=250, cap=120, min_pos_obs=20)
            _proj_and_save("broker_crowding_pct_pit", br_pct, br_active)
            _proj_and_save("broker_crowding_p95_pit", br_p95, br_active)
            del br_pct, br_p95
        del arr
        gc.collect()
    del cov_1d, fc_1d, upg_1d
    gc.collect()
    assert_rss_budget(tag="broker_matrices")

    # 2. Xueqiu (?mode=ro, capped 16MB SQLite cache, 50K streaming batches)
    con = sqlite3.connect(f"file:{DATA_DIR / 'xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    con.execute("PRAGMA cache_size = -16384")
    con.execute("PRAGMA mmap_size = 0")
    xq_end = f"{cutoff_date} 15:00:00" if cutoff_date else "9999-12-31 23:59:59"

    xq_1d = np.zeros((n_t, n_s), dtype=np.int16)
    cur = con.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE created_time_str >= '2015-01-01' AND created_time_str <= ?",
        (xq_end,),
    )
    xq_rows = 0
    xq_max_ts = ""
    while True:
        batch = cur.fetchmany(50_000)
        if not batch:
            break
        xq_rows += len(batch)
        ts_list = [r[1] for r in batch if r[1] and len(r[1]) >= 10]
        sym_list = [r[0] for r in batch if r[1] and len(r[1]) >= 10]
        if not ts_list:
            continue
        b_max = max(ts_list)
        if b_max > xq_max_ts:
            xq_max_ts = b_max
        d_arr = np.array([t[:10] for t in ts_list], dtype=object)
        hm_arr = np.array([t[11:19] if len(t) >= 19 else "00:00:00" for t in ts_list], dtype=object)
        v_ti, v_si, _ = _map_timestamps_causal_1500(dates_all, d_arr, hm_arr, code6_to_s, sym_list)
        if len(v_ti) > 0:
            np.add.at(xq_1d, (v_ti, v_si), 1)
    cur.close()
    gc.collect()

    xq_end_date = min(cutoff_date or "2026-11-13", "2026-11-13")
    xq_active = (dates_all >= "2016-01-04") & (dates_all <= xq_end_date)
    xq_5d = _rolling_sum_2d(xq_1d, 5)
    xq_20d = _rolling_sum_2d(xq_1d, 20)
    xq1_pct, xq1_p95 = _causal_sliding_hist_p95(xq_1d.astype(np.int32), xq_active, win_days=250, cap=100, min_pos_obs=20)
    xq20_pct, xq20_p95 = _causal_sliding_hist_p95(xq_20d, xq_active, win_days=250, cap=250, min_pos_obs=20)
    for k, arr in [("xq_cnt_1d", xq_1d), ("xq_cnt_5d", xq_5d), ("xq_cnt_20d", xq_20d)]:
        out = arr.astype(np.float32)
        out[~xq_active, :] = np.nan
        paths[k] = _save_sharded(tmp_dir, k, out, chunk_size)
        del out
    paths["xq_1d_p95_pit"] = _save_sharded(tmp_dir, "xq_1d_p95_pit", xq1_p95, chunk_size)
    paths["xq_20d_roll_pct_pit"] = _save_sharded(tmp_dir, "xq_20d_roll_pct_pit", xq20_pct, chunk_size)
    paths["xq_20d_p95_pit"] = _save_sharded(tmp_dir, "xq_20d_p95_pit", xq20_p95, chunk_size)
    del xq_1d, xq_5d, xq_20d, xq1_pct, xq1_p95, xq20_pct, xq20_p95
    gc.collect()
    assert_rss_budget(tag="xq_done")

    # 3. Guba (?mode=ro, 50K streaming batches)
    gb_1d = np.zeros((n_t, n_s), dtype=np.int32)
    gb_euph_1d = np.zeros((n_t, n_s), dtype=np.int32)
    cur_g = con.execute(
        "SELECT sec_code, pub_time, title FROM guba_posts "
        "WHERE length(pub_time) >= 10 AND pub_time >= '2019-12-01' AND pub_time <= ?",
        (xq_end,),
    )
    gb_rows = 0
    gb_max_ts = ""
    while True:
        batch = cur_g.fetchmany(50_000)
        if not batch:
            break
        gb_rows += len(batch)
        ts_list = []
        sym_list = []
        euph_list = []
        for sym, pt, ttl in batch:
            if not pt or len(pt) < 10:
                continue
            ts_list.append(pt)
            sym_list.append(sym)
            euph_list.append(1 if (ttl and EUPHORIA_RE.search(ttl)) else 0)
        if not ts_list:
            continue
        b_max = max(ts_list)
        if b_max > gb_max_ts:
            gb_max_ts = b_max
        d_arr = np.array([t[:10] for t in ts_list], dtype=object)
        hm_arr = np.array([t[11:19] if len(t) >= 19 else "00:00:00" for t in ts_list], dtype=object)
        v_ti, v_si, valid = _map_timestamps_causal_1500(dates_all, d_arr, hm_arr, code6_to_s, sym_list)
        if len(v_ti) > 0:
            v_euph = np.array(euph_list, dtype=bool)[valid]
            np.add.at(gb_1d, (v_ti, v_si), 1)
            if v_euph.any():
                np.add.at(gb_euph_1d, (v_ti[v_euph], v_si[v_euph]), 1)
    cur_g.close()
    con.close()
    gc.collect()
    assert_rss_budget(tag="gb_load")

    gb_end_date = min(cutoff_date or "2026-11-12", "2026-11-12")
    gb_active = (dates_all >= "2020-01-02") & (dates_all <= gb_end_date)
    gb_5d = _rolling_sum_2d(gb_1d, 5)
    gb_euph_5d_sum = _rolling_sum_2d(gb_euph_1d, 5)
    del gb_euph_1d
    gb_euph_5d = np.where(gb_5d > 0, gb_euph_5d_sum.astype(np.float32) / np.maximum(gb_5d, 1), np.float32(0.0))
    gb_euph_5d[~gb_active, :] = np.nan
    paths["gb_euph_5d"] = _save_sharded(tmp_dir, "gb_euph_5d", gb_euph_5d, chunk_size)
    del gb_euph_5d_sum, gb_euph_5d
    gc.collect()

    for k, arr in [("gb_cnt_1d", gb_1d), ("gb_cnt_5d", gb_5d)]:
        out = arr.astype(np.float32)
        out[~gb_active, :] = np.nan
        paths[k] = _save_sharded(tmp_dir, k, out, chunk_size)
        del out
    del gb_5d
    gc.collect()

    gb_20d = _rolling_sum_2d(gb_1d, 20)
    del gb_1d
    gc.collect()
    out_20 = gb_20d.astype(np.float32)
    out_20[~gb_active, :] = np.nan
    paths["gb_cnt_20d"] = _save_sharded(tmp_dir, "gb_cnt_20d", out_20, chunk_size)
    del out_20
    gb20_pct, gb20_p95 = _causal_sliding_hist_p95(gb_20d, gb_active, win_days=250, cap=500, min_pos_obs=20)
    del gb_20d, gb20_pct
    paths["gb_20d_p95_pit"] = _save_sharded(tmp_dir, "gb_20d_p95_pit", gb20_p95, chunk_size)
    del gb20_p95
    gc.collect()
    rss = assert_rss_budget(tag="social_done")

    avail_1d = {
        "xq_avail_flag": xq_active.astype(np.float32),
        "gb_avail_flag": gb_active.astype(np.float32),
    }
    return paths, avail_1d, code6_to_s, {
        "broker": audit_br,
        "xq_rows_loaded": xq_rows,
        "xq_max_ts": xq_max_ts,
        "xq_coverage": f"2016-01-04..{xq_end_date}",
        "gb_rows_loaded": gb_rows,
        "gb_max_ts": gb_max_ts,
        "gb_coverage": f"2020-01-02..{gb_end_date}",
        "rss_mb": round(rss, 1),
    }


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Build broker & social causal sharded arrays in isolated subprocess.")
    ap.add_argument("--cutoff-date", type=str, default=None)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, required=True)
    ap.add_argument("--chunk-size", type=int, default=250)
    args = ap.parse_args()
    meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    dates_all = np.array(meta["dates_all"], dtype=object)
    tickers_all = list(meta["tickers_all"])
    paths, avail_1d, code6_to_s, audit = build_broker_and_social_memmaps(
        dates_all=dates_all,
        tickers_all=tickers_all,
        cutoff_date=args.cutoff_date,
        tmp_dir=args.tmp_dir,
        chunk_size=args.chunk_size,
    )
    for ak, arr in avail_1d.items():
        np.save(args.tmp_dir / f"avail1d_{ak}.npy", arr, allow_pickle=False)
    out_meta = {
        "paths": paths,
        "avail_1d": {k: str(args.tmp_dir / f"avail1d_{k}.npy") for k in avail_1d},
        "code6_to_s": code6_to_s,
        "audit": audit,
    }
    (args.tmp_dir / "broker_social_meta.json").write_text(json.dumps(out_meta, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
