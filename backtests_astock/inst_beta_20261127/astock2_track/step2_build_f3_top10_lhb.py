#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 2 (Streaming < 900 MB Peak RSS + Q8 #2 Non-Mainboard NaN Mask):
Build Family 3 (F3_INST_HOLDINGS_LHB, ~75 factors):
1) Top-10 Freeholders PIT (2015-2026): STRICTLY Main-Board 00/60 only! Non-mainboard (300/301/688/BJ)
   and uncovered 00/60 are masked strictly as NaN (NEVER 0, per Q8 #2).
   Strictly NOTICE_DATE >= 09:20 -> next trading day!
2) Dragon-Tiger List LHB Institutional/Northbound/Lhasa/Youzi Seats (2021-2026):
   lhb_buy.parquet + lhb_sell.parquet strictly <= T-1 (published 17:00 -> next trading day).
"""
import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import _common_2b as cm


def classify_holder_type(hname: str, htype: str) -> str:
    s = f"{htype} {hname}"
    if "社保" in s or "基本养老" in s:
        return "ss"
    if "香港中央结算" in hname:
        return "hk"
    if "QFII" in s or any(k in hname for k in ("UBS", "Morgan", "Goldman", "摩根", "高盛", "花旗", "汇丰", "瑞银", "巴克莱", "美林", "野村", "挪威", "阿布扎比", "淡马锡", "GIC", "贝莱德", "富达")):
        return "qfii"
    if "证券投资基金" in htype or ("基金" in htype and "私募" not in htype and "养老" not in s):
        return "pub"
    if "保险" in s or "人寿" in s or "泰康" in s or "太保" in s or "新华人寿" in s or "年金" in s:
        return "insur"
    if "私募" in s:
        return "priv"
    if "证券公司" in htype or "证券" in htype or "集合理财" in htype:
        return "broker"
    if "员工持股" in s:
        return "esop"
    if "个人" in htype:
        return "indiv"
    return "other"


def build_top10_pit_events(cutoff: str, cal_dates: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    with open(cm.SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json", encoding="utf-8") as f:
        t10_all = json.load(f)
    b_rows = []
    for c6, recs in t10_all.items():
        c6z = c6.zfill(6)
        if not recs or not c6z.startswith(("00", "60")):
            continue
        valid = [r for r in recs if str(r[0])[:10] <= cutoff]
        if not valid:
            continue
        valid.sort(key=lambda x: (str(x[0])[:10], str(x[1])[:10]))
        prev_r, prev_l, prev_yr_map = None, None, {}
        consec_up = 0
        for nd, ed, free_r, lock_r in valid:
            nd_s, ed_s = str(nd)[:10], str(ed)[:10]
            free_v, lock_v = float(free_r or 0.0), float(lock_r or 0.0)
            qoq_free = free_v - prev_r if prev_r is not None else np.nan
            qoq_lock = lock_v - prev_l if prev_l is not None else np.nan
            consec_up = (consec_up + 1) if (prev_r is not None and free_v > prev_r) else 0
            yoy_key = f"{int(ed_s[:4]) - 1}{ed_s[4:]}"
            yoy_free = free_v - prev_yr_map[yoy_key] if yoy_key in prev_yr_map else np.nan
            prev_yr_map[ed_s] = free_v
            prev_r, prev_l = free_v, lock_v
            b_rows.append((c6z, f"{nd_s} 15:30:00", free_v, lock_v, qoq_free, qoq_lock, yoy_free, float(consec_up)))
    del t10_all

    df_b = pd.DataFrame(b_rows, columns=["c6", "pub_dt", "top10_free_ratio", "top5pct_lock_ratio", "top10_free_qoq", "top5pct_lock_qoq", "top10_free_yoy", "top10_consec_up_q"])
    df_b["date_idx"] = cm.map_pub_dt_to_avail_idx(df_b["pub_dt"].to_numpy(), cal_dates)
    df_b = df_b[df_b["date_idx"] < len(cal_dates)].sort_values(["c6", "date_idx"]).drop_duplicates(["c6", "date_idx"], keep="last").drop(columns=["pub_dt"])

    with open(cm.SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json", encoding="utf-8") as f:
        t10_det = json.load(f)
    d_rows = []
    for c6, recs in t10_det.items():
        c6z = c6.zfill(6)
        if not recs or not c6z.startswith(("00", "60")):
            continue
        by_rep = {}
        for r in recs:
            nd = str(r.get("NOTICE_DATE") or "")[:10]
            ed = str(r.get("END_DATE") or "")[:10]
            if nd and nd <= cutoff:
                by_rep.setdefault((nd, ed), []).append(r)
        if not by_rep:
            continue
        prev_stats = None
        prev_holders = set()
        for (nd, ed) in sorted(by_rep.keys()):
            seen_h = {}
            for h in by_rep[(nd, ed)]:
                hn = str(h.get("HOLDER_NAME") or "").strip()
                if hn and hn not in seen_h:
                    seen_h[hn] = h
            cats = {k: [0, 0.0] for k in ("ss", "pub", "qfii", "hk", "insur", "priv", "broker", "esop", "indiv")}
            hhi, cur_holders, new_inst = 0.0, set(), 0
            for hn, h in seen_h.items():
                cur_holders.add(hn)
                ht = str(h.get("HOLDER_TYPE") or "")
                rt = float(h.get("FREE_HOLDNUM_RATIO") or 0.0)
                hhi += rt * rt
                cat = classify_holder_type(hn, ht)
                if cat in cats:
                    cats[cat][0] += 1; cats[cat][1] += rt
                    if cat in ("ss", "pub", "qfii", "insur", "priv") and prev_holders and (hn not in prev_holders):
                        new_inst += 1
            inst_cnt = sum(cats[k][0] for k in ("ss", "pub", "qfii", "insur", "priv", "broker"))
            inst_rat = sum(cats[k][1] for k in ("ss", "pub", "qfii", "insur", "priv", "broker"))
            row = {
                "c6": c6z, "pub_dt": f"{nd} 15:30:00",
                "ss_cnt": float(cats["ss"][0]), "ss_rat": cats["ss"][1],
                "pub_cnt": float(cats["pub"][0]), "pub_rat": cats["pub"][1],
                "qfii_cnt": float(cats["qfii"][0]), "qfii_rat": cats["qfii"][1],
                "hk_rat": cats["hk"][1], "hk_flag": 1.0 if cats["hk"][0] > 0 else 0.0,
                "insur_cnt": float(cats["insur"][0]), "insur_rat": cats["insur"][1],
                "priv_cnt": float(cats["priv"][0]), "priv_rat": cats["priv"][1],
                "broker_cnt": float(cats["broker"][0]), "broker_rat": cats["broker"][1],
                "esop_rat": cats["esop"][1], "esop_flag": 1.0 if cats["esop"][0] > 0 else 0.0,
                "indiv_cnt": float(cats["indiv"][0]), "indiv_rat": cats["indiv"][1],
                "inst_cnt": float(inst_cnt), "inst_rat": inst_rat,
                "inst_minus_indiv": inst_rat - cats["indiv"][1],
                "inst_new_entry": float(new_inst), "hhi_top10": hhi,
            }
            if prev_stats is not None:
                row["ss_qoq"] = row["ss_rat"] - prev_stats["ss_rat"]
                row["ss_new"] = 1.0 if (row["ss_cnt"] > prev_stats["ss_cnt"]) else 0.0
                row["pub_qoq"] = row["pub_rat"] - prev_stats["pub_rat"]
                row["pub_new"] = float(max(0.0, row["pub_cnt"] - prev_stats["pub_cnt"]))
                row["qfii_qoq"] = row["qfii_rat"] - prev_stats["qfii_rat"]
                row["hk_qoq"] = row["hk_rat"] - prev_stats["hk_rat"]
                row["insur_qoq"] = row["insur_rat"] - prev_stats["insur_rat"]
                row["priv_qoq"] = row["priv_rat"] - prev_stats["priv_rat"]
                row["broker_qoq"] = row["broker_rat"] - prev_stats["broker_rat"]
                row["indiv_qoq"] = row["indiv_rat"] - prev_stats["indiv_rat"]
                row["inst_qoq"] = row["inst_rat"] - prev_stats["inst_rat"]
            else:
                for k in ("ss_qoq", "ss_new", "pub_qoq", "pub_new", "qfii_qoq", "hk_qoq", "insur_qoq", "priv_qoq", "broker_qoq", "indiv_qoq", "inst_qoq"):
                    row[k] = np.nan
            prev_stats = row
            prev_holders = cur_holders
            d_rows.append(row)
    del t10_det

    df_d = pd.DataFrame(d_rows)
    df_d["date_idx"] = cm.map_pub_dt_to_avail_idx(df_d["pub_dt"].to_numpy(), cal_dates)
    df_d = df_d[df_d["date_idx"] < len(cal_dates)].sort_values(["c6", "date_idx"]).drop_duplicates(["c6", "date_idx"], keep="last").drop(columns=["pub_dt"])
    return df_b, df_d


def write_top10_long(cutoff: str, full_cal: np.ndarray, univ_path: Path, out_long_path: Path) -> None:
    t0 = time.time()
    df_b, df_d = build_top10_pit_events(cutoff, full_cal)
    gc.collect()
    dt_to_full = {d: i for i, d in enumerate(full_cal)}
    print(f"[F3_TOP10] Broad={len(df_b)}, Detail={len(df_d)}", flush=True)

    b_cols = ["top10_free_ratio", "top5pct_lock_ratio", "top10_free_qoq", "top5pct_lock_qoq", "top10_free_yoy", "top10_consec_up_q"]
    det_cols = [c for c in df_d.columns if c not in ("date_idx", "c6")]

    # Pack sparse PIT events (~9 MB total) into per-stock sorted arrays to eliminate 10.87M merge_asof memory explosion
    def pack_ev(df_ev: pd.DataFrame, cols: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        ev_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if df_ev.empty:
            return ev_map
        c6_arr = df_ev["c6"].to_numpy()
        di_arr = df_ev["date_idx"].to_numpy(dtype=np.int32)
        val_mat = df_ev[cols].to_numpy(dtype=np.float32)
        chg = np.flatnonzero(c6_arr[1:] != c6_arr[:-1]) + 1
        bounds = np.concatenate(([0], chg, [len(c6_arr)]))
        for i in range(len(bounds) - 1):
            s, e = int(bounds[i]), int(bounds[i + 1])
            ev_map[str(c6_arr[s])] = (di_arr[s:e].copy(), val_mat[s:e].copy())
        return ev_map

    b_ev = pack_ev(df_b, b_cols)
    d_ev = pack_ev(df_d, det_cols)
    del df_b, df_d; gc.collect()

    univ_lite = pd.read_parquet(univ_path, columns=["dt", "c6", "mcap_yi_t1"])
    u_dt = univ_lite["dt"].to_numpy()
    u_c6 = univ_lite["c6"].to_numpy()
    u_mc = univ_lite["mcap_yi_t1"].to_numpy(dtype=np.float32)
    u_di = univ_lite["dt"].map(dt_to_full).to_numpy(dtype=np.int32)
    del univ_lite
    pa.default_memory_pool().release_unused()
    gc.collect()

    n_tot = len(u_dt)
    out_names = (
        ["dt", "c6"]
        + [f"f3_{c}" for c in b_cols]
        + ["f3_top10_is_covered", "f3_freefloat_ex_top10", "f3_actual_free_mcap_yi"]
        + [f"f3_{c}" for c in det_cols]
        + ["f3_top10_det_covered"]
    )
    b_idx_free = b_cols.index("top10_free_ratio")
    b_idx_lock = b_cols.index("top5pct_lock_ratio")
    d_idx_inst = det_cols.index("inst_rat")

    def eval_chunk_asof(c6_chunk: np.ndarray, di_chunk: np.ndarray, ev_map: dict[str, tuple[np.ndarray, np.ndarray]], n_cols: int) -> np.ndarray:
        n_c = len(c6_chunk)
        res = np.full((n_c, n_cols), np.nan, dtype=np.float32)
        if not ev_map or n_c == 0:
            return res
        order = np.argsort(c6_chunk, kind="mergesort")
        c6_s = c6_chunk[order]
        di_s = di_chunk[order]
        chg = np.flatnonzero(c6_s[1:] != c6_s[:-1]) + 1
        bounds = np.concatenate(([0], chg, [n_c]))
        for i in range(len(bounds) - 1):
            st, en = int(bounds[i]), int(bounds[i + 1])
            c6k = str(c6_s[st])
            ev = ev_map.get(c6k)
            if ev is None:
                continue
            ev_di, ev_val = ev
            pos = np.searchsorted(ev_di, di_s[st:en], side="right") - 1
            ok = pos >= 0
            if np.any(ok):
                res[order[st:en][ok]] = ev_val[pos[ok]]
        return res

    writer = None
    bs = 500_000
    for start in range(0, n_tot, bs):
        end = min(start + bs, n_tot)
        c6_c = u_c6[start:end]
        di_c = u_di[start:end]
        mc_c = u_mc[start:end]
        m_chunk = np.array([str(x).startswith(("00", "60")) for x in c6_c], dtype=bool)

        b_mat = eval_chunk_asof(c6_c, di_c, b_ev, len(b_cols))
        d_mat = eval_chunk_asof(c6_c, di_c, d_ev, len(det_cols))
        b_mat[~m_chunk] = np.nan
        d_mat[~m_chunk] = np.nan

        free_r = b_mat[:, b_idx_free]
        lock_r = b_mat[:, b_idx_lock]
        is_cov = np.where(m_chunk, np.isfinite(free_r).astype(np.float32), np.nan).astype(np.float32)
        ex_top10 = (100.0 - free_r).astype(np.float32)
        lock_pct = np.clip(lock_r, 0.0, 95.0) / np.float32(100.0)
        act_mcap = (mc_c * (np.float32(1.0) - lock_pct)).astype(np.float32)
        det_cov = np.where(m_chunk, np.isfinite(d_mat[:, d_idx_inst]).astype(np.float32), np.nan).astype(np.float32)

        arrays = (
            [pa.array(u_dt[start:end]), pa.array(c6_c)]
            + [pa.array(b_mat[:, j]) for j in range(len(b_cols))]
            + [pa.array(is_cov), pa.array(ex_top10), pa.array(act_mcap)]
            + [pa.array(d_mat[:, j]) for j in range(len(det_cols))]
            + [pa.array(det_cov)]
        )
        tbl = pa.Table.from_arrays(arrays, names=out_names)
        if writer is None:
            writer = pq.ParquetWriter(out_long_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del b_mat, d_mat, arrays, tbl
        pa.default_memory_pool().release_unused()
    if writer:
        writer.close()
    del u_dt, u_c6, u_mc, u_di, b_ev, d_ev
    gc.collect()
    cm.check_mem_guard("F3 Top10 saved")
    print(f"[F3_TOP10] Saved {out_long_path} in {time.time()-t0:.1f}s", flush=True)


def write_lhb_21(cutoff: str, cal14: np.ndarray, univ_path: Path, out_lhb_path: Path) -> None:
    t0 = time.time()
    lb = pd.read_parquet(cm.SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet",
                         columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "TRADE_ID"])
    ls = pd.read_parquet(cm.SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet",
                         columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "TRADE_ID"])
    lb["dt"] = pd.to_datetime(lb["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
    ls["dt"] = pd.to_datetime(ls["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
    lb = lb[lb["dt"] <= cutoff].copy(); ls = ls[ls["dt"] <= cutoff].copy()
    lb["side"] = "B"; ls["side"] = "S"
    lhb = pd.concat([lb, ls], ignore_index=True)
    del lb, ls; gc.collect()

    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb = lhb.drop_duplicates(["dt", "c6", "TRADE_ID", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "side"])
    nm = lhb["OPERATEDEPT_NAME"].fillna("")
    lhb["is_inst"] = (nm == "机构专用").astype(np.int8)
    lhb["is_north"] = nm.str.contains("股通专用", regex=False).astype(np.int8)
    lhb["is_lhasa"] = nm.str.contains("东方财富.*拉萨", regex=True).astype(np.int8)
    lhb["is_quant"] = nm.str.contains("华鑫.*上海|中国国际金融上海分公司|华泰证券.*总部|瑞银证券上海花园石桥|摩根大通|麦格理", regex=True).astype(np.int8)
    lhb["buy_yi"] = lhb["BUY"].fillna(0.0) / 1e8
    lhb["sell_yi"] = lhb["SELL"].fillna(0.0) / 1e8
    lhb["net_yi"] = lhb["NET"].fillna(0.0) / 1e8
    lhb["inst_buy"] = lhb["buy_yi"] * lhb["is_inst"]
    lhb["inst_sell"] = lhb["sell_yi"] * lhb["is_inst"]
    lhb["inst_net"] = lhb["net_yi"] * lhb["is_inst"]
    lhb["inst_b_seat"] = ((lhb["is_inst"] == 1) & (lhb["side"] == "B")).astype(np.int8)
    lhb["inst_s_seat"] = ((lhb["is_inst"] == 1) & (lhb["side"] == "S")).astype(np.int8)
    lhb["north_net"] = lhb["net_yi"] * lhb["is_north"]
    lhb["lhasa_buy"] = lhb["buy_yi"] * lhb["is_lhasa"]
    lhb["lhasa_net"] = lhb["net_yi"] * lhb["is_lhasa"]
    lhb["quant_net"] = lhb["net_yi"] * lhb["is_quant"]

    agg = lhb.groupby(["dt", "c6"], as_index=False).agg(
        lhb_buy_yi=("buy_yi", "sum"), lhb_net_yi=("net_yi", "sum"),
        inst_buy=("inst_buy", "sum"), inst_sell=("inst_sell", "sum"), inst_net=("inst_net", "sum"),
        inst_b_seat=("inst_b_seat", "sum"), inst_s_seat=("inst_s_seat", "sum"),
        north_net=("north_net", "sum"), lhasa_buy=("lhasa_buy", "sum"), lhasa_net=("lhasa_net", "sum"),
        quant_net=("quant_net", "sum"),
    )
    agg["lhb_on"] = 1.0
    del lhb
    pa.default_memory_pool().release_unused()
    gc.collect()

    agg["avail_idx"] = cm.map_pub_dt_to_avail_idx((agg["dt"] + " 17:00:00").to_numpy(), cal14)
    agg = agg[agg["avail_idx"] < len(cal14)]

    u21 = pd.read_parquet(univ_path, columns=["dt", "date_idx", "c6", "mcap_yi_t1", "amt20_yi_t1"],
                          filters=[("dt", ">=", "2021-01-04")])
    d_start = int(np.searchsorted(cal14, "2020-09-01"))
    m_d = len(cal14) - d_start
    stocks = sorted(u21["c6"].unique())
    c6_to_s = {c: i for i, c in enumerate(stocks)}
    n_s = len(stocks)

    cols_map = ["lhb_on", "lhb_buy_yi", "lhb_net_yi", "inst_buy", "inst_sell", "inst_net",
                "inst_b_seat", "inst_s_seat", "north_net", "lhasa_buy", "lhasa_net", "quant_net"]
    grids = {c: np.zeros((m_d, n_s), dtype=np.float32) for c in cols_map}
    for r in agg.itertuples(index=False):
        di = int(r.avail_idx) - d_start
        si = c6_to_s.get(r.c6)
        if 0 <= di < m_d and si is not None:
            for c in cols_map:
                grids[c][di, si] = float(getattr(r, c))
    del agg; gc.collect()

    ev_ib = (grids["inst_net"] > 0).astype(np.int8)
    last_d = np.full(n_s, -9999, dtype=np.int32)
    ds_arr = np.full((m_d, n_s), 250.0, dtype=np.float32)
    for d in range(m_d):
        hit = ev_ib[d] > 0; last_d[hit] = d
        ds_arr[d] = np.where(last_d >= 0, np.minimum(d - last_d, 250), 250).astype(np.float32)
    del ev_ib, last_d

    sub_di = u21["date_idx"].to_numpy(dtype=np.int32) - d_start
    u_si = np.array([c6_to_s[c] for c in u21["c6"].to_numpy()], dtype=np.int32)
    mcap = np.maximum(u21["mcap_yi_t1"].to_numpy(dtype=np.float32), 1.0)
    amt20 = np.maximum(u21["amt20_yi_t1"].to_numpy(dtype=np.float32) * 20.0, 0.1)
    n_tot = len(u21)
    dt_arr = u21["dt"].to_numpy()
    c6_arr = u21["c6"].to_numpy()
    del u21
    pa.default_memory_pool().release_unused()
    gc.collect()

    writer = None
    bs = 650_000
    for start in range(0, n_tot, bs):
        end = min(start + bs, n_tot)
        s_di = sub_di[start:end]
        s_si = u_si[start:end]
        mc_c = mcap[start:end]
        a20_c = amt20[start:end]

        def batch_rsums(key: str, ws: tuple[int, ...]) -> dict[int, np.ndarray]:
            cs = np.cumsum(grids[key], axis=0, dtype=np.float64)
            hi = cs[s_di, s_si]
            res = {}
            for w in ws:
                idx_lo = s_di - w
                v = idx_lo >= 0
                lo = np.zeros_like(hi)
                if np.any(v):
                    lo[v] = cs[idx_lo[v], s_si[v]]
                res[w] = (hi - lo).astype(np.float32)
            del cs
            return res

        feats = {}
        d_in = batch_rsums("inst_net", (1, 5, 10, 20, 60))
        d_ib = batch_rsums("inst_buy", (5, 20, 60))
        d_is = batch_rsums("inst_sell", (20, 60))
        d_bs = batch_rsums("inst_b_seat", (1, 5, 20, 60))
        d_ss = batch_rsums("inst_s_seat", (1, 5, 20, 60))
        d_nn = batch_rsums("north_net", (5, 20, 60))
        d_ln = batch_rsums("lhasa_net", (5, 20, 60))
        d_lb = batch_rsums("lhasa_buy", (5, 20, 60))
        d_tb = batch_rsums("lhb_buy_yi", (5, 20, 60))
        d_qn = batch_rsums("quant_net", (20,))
        d_on = batch_rsums("lhb_on", (5, 20, 60))
        d_nt = batch_rsums("lhb_net_yi", (20, 60))

        for w in (1, 5, 10, 20, 60):
            feats[f"f3_lhb_inst_net_{w}d_yi"] = d_in[w]
        for w in (5, 20, 60):
            feats[f"f3_lhb_inst_buy_{w}d_yi"] = d_ib[w]
            feats[f"f3_lhb_inst_net_mcap_{w}d"] = (d_in[w] / mc_c).astype(np.float32)
            feats[f"f3_lhb_inst_net_amt_{w}d"] = (d_in[w] / a20_c).astype(np.float32)
        for w in (1, 5, 20, 60):
            feats[f"f3_lhb_inst_b_seats_{w}d"] = d_bs[w]
            if w in (5, 20, 60): feats[f"f3_lhb_inst_seat_diff_{w}d"] = (d_bs[w] - d_ss[w]).astype(np.float32)
        feats["f3_lhb_inst_purity_20d"] = (d_ib[20] / (d_ib[20] + d_is[20] + 1e-4)).astype(np.float32)
        feats["f3_lhb_inst_purity_60d"] = (d_ib[60] / (d_ib[60] + d_is[60] + 1e-4)).astype(np.float32)
        for w in (5, 20, 60):
            feats[f"f3_lhb_north_net_{w}d_yi"] = d_nn[w]
            if w in (20, 60):
                feats[f"f3_lhb_north_net_mcap_{w}d"] = (d_nn[w] / mc_c).astype(np.float32)
                feats[f"f3_lhb_inst_north_sync_{w}d"] = ((d_in[w] > 0) & (d_nn[w] > 0)).astype(np.float32)
            feats[f"f3_lhb_lhasa_net_{w}d_yi"] = d_ln[w]
            feats[f"f3_lhb_lhasa_share_{w}d"] = (d_lb[w] / np.maximum(d_tb[w], 1e-4)).astype(np.float32) * (d_tb[w] > 0).astype(np.float32)
            feats[f"f3_lhb_inst_minus_lhasa_{w}d"] = ((d_in[w] - d_ln[w]) / mc_c).astype(np.float32)
        feats["f3_lhb_quant_net_20d_yi"] = d_qn[20]
        for w in (5, 20, 60): feats[f"f3_lhb_on_cnt_{w}d"] = d_on[w]
        feats["f3_lhb_net_total_mcap_20d"] = (d_nt[20] / mc_c).astype(np.float32)
        feats["f3_lhb_net_total_mcap_60d"] = (d_nt[60] / mc_c).astype(np.float32)
        feats["f3_lhb_days_since_inst_buy"] = ds_arr[s_di, s_si]

        fkeys = list(feats.keys())
        arrs = [pa.array(dt_arr[start:end]), pa.array(c6_arr[start:end])]
        arrs.extend(pa.array(feats[k]) for k in fkeys)
        tbl = pa.Table.from_arrays(arrs, names=["dt", "c6"] + fkeys)
        del arrs, feats, d_in, d_ib, d_is, d_bs, d_ss, d_nn, d_ln, d_lb, d_tb, d_qn, d_on, d_nt
        if writer is None:
            writer = pq.ParquetWriter(out_lhb_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del tbl
        pa.default_memory_pool().release_unused()
    if writer:
        writer.close()
    del grids, ds_arr, sub_di, u_si, mcap, amt20, dt_arr, c6_arr
    gc.collect()
    cm.check_mem_guard("F3 LHB saved")
    print(f"[F3_LHB] Saved {out_lhb_path} in {time.time()-t0:.1f}s", flush=True)


def _run_top10(cutoff: str, tag: str) -> None:
    cutoff_ts = pd.Timestamp(cutoff)
    ad_d = pd.read_parquet(cm.DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=["date"],
                           filters=[("date", ">=", pd.Timestamp("2011-01-01")), ("date", "<=", cutoff_ts)])
    dl_d = pd.read_parquet(cm.DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=["date"],
                           filters=[("date", ">=", pd.Timestamp("2011-01-01")), ("date", "<=", cutoff_ts)])
    full_cal = np.array(sorted(set(pd.to_datetime(ad_d["date"]).dt.strftime("%Y-%m-%d")) | set(pd.to_datetime(dl_d["date"]).dt.strftime("%Y-%m-%d"))), dtype=str)
    del ad_d, dl_d
    write_top10_long(cutoff, full_cal, cm.CACHE_DIR / f"univ_{tag}.parquet", cm.CACHE_DIR / f"f3_top10_long_{tag}.parquet")


def _run_lhb(cutoff: str, tag: str) -> None:
    cal14 = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    write_lhb_21(cutoff, cal14, cm.CACHE_DIR / f"univ_{tag}.parquet", cm.CACHE_DIR / f"f3_lhb_21_{tag}.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    tag = cm.tag_for_cutoff(args.cutoff)
    ctx = mp.get_context("spawn")
    for fn in (_run_top10, _run_lhb):
        p = ctx.Process(target=fn, args=(args.cutoff, tag))
        p.start(); p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Step2 {fn.__name__} failed exitcode={p.exitcode}")


if __name__ == "__main__":
    main()
