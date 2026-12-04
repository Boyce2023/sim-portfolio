#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_aux_features.py — Subproc 2a (Table 2 + fwd states) & Subproc 2b (aux PIT + interactions)."""
from __future__ import annotations

import gc
import re
import sqlite3
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _wave6b_common import COEV_DIR, DATA_DIR, FWD_H, rss_mb

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
if str(W4A_DIR) not in sys.path:
    sys.path.insert(0, str(W4A_DIR))
import table2_pit_bridge as t2b  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx  # noqa: E402

TOX_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
IH_PQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
REGIME_PQ = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
MARGIN_PQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
IR_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)


def _attach_ev_counts(c_dates: np.ndarray, c_codes: np.ndarray, ev_by_c: dict[str, np.ndarray],
                      cal_arr: np.ndarray, d2i: dict[str, int], wins: tuple[int, ...], pfx: str) -> dict[str, np.ndarray]:
    M = len(c_dates)
    out = {f"{pfx}_{w}d": np.zeros(M, dtype=np.int16) for w in wins}
    cand_ti = np.array([d2i.get(d, -1) for d in c_dates], dtype=np.int32)
    ev_ti = {}
    for c6, dts in ev_by_c.items():
        idx = np.searchsorted(cal_arr, dts, side="left")
        idx = idx[idx < len(cal_arr)]
        if len(idx):
            ev_ti[c6] = np.sort(idx.astype(np.int32))
    by_c: dict[str, list[int]] = defaultdict(list)
    for ri, c6 in enumerate(c_codes):
        if c6 in ev_ti:
            by_c[c6].append(ri)
    for c6, r_idxs in by_c.items():
        ev = ev_ti[c6]
        tq = cand_ti[r_idxs]
        hi = np.searchsorted(ev, tq, side="right")
        for w in wins:
            lo = np.searchsorted(ev, tq - (w - 1), side="left")
            out[f"{pfx}_{w}d"][r_idxs] = np.maximum(0, hi - lo).astype(np.int16)
    return out


def run_subproc2a_t2(cand: pd.DataFrame, fwd: pd.DataFrame, cal_df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cal = cal_df["date"].astype(str).tolist()
    T = len(cal)

    ctx = t2b.load_table2_context(cutoff)
    cand = t2b.attach_table2_features(cand, ctx, t1_df=None, date_col="sig_date")

    ti = cand["sig_ti"].to_numpy(np.int32)
    jj = cand["j"].to_numpy(np.int32)
    K_sub = len(ctx["sub_ids"])
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    mem = (ctx["sub_mask"][ti, jj, None] & bits[None, :]) != 0
    sub_nc = np.nan_to_num(ctx["sub_mats"]["n_const"][ti], nan=0.0)
    mem_eff = np.where((mem & (sub_nc >= 5.0)).any(axis=1)[:, None], mem & (sub_nc >= 5.0), mem)
    sub_t4 = np.nan_to_num(ctx["sub_mats"]["score_track4_reflex"][ti], nan=50.0)
    sub_t2 = np.nan_to_num(ctx["sub_mats"]["score_track2_money"][ti], nan=50.0)
    b_idx = np.argmax(np.where(mem_eff, sub_t4 + 1e-4 * sub_t2, -1e9), axis=1)
    has_sub = mem_eff.any(axis=1)

    sub_names = np.array(ctx["sub_ids"], dtype=object)
    sw2_names = np.array(ctx["sw2_list"], dtype=object)
    sw2_i = ctx["stock_sw2"][ti, jj]
    cand["best_sub_id"] = np.where(has_sub, sub_names[b_idx], np.where(sw2_i >= 0, sw2_names[np.maximum(sw2_i, 0)], "NONE"))
    cand["best_sub_k"] = np.where(has_sub, b_idx, -1).astype(np.int32)
    t4_mat = np.where(sub_nc >= 5.0, sub_t4, -1.0)
    b_t4 = t4_mat[np.arange(len(cand)), b_idx]
    cand["t2_bsub_rk_t4"] = np.where(has_sub, 1 + (t4_mat > b_t4[:, None]).sum(axis=1), 99).astype(np.int16)

    bcn_npz = np.load(f"/tmp/w6b_bcn_{tag}.npz")
    for cname in ("bcn_rel_mkt_2d", "bcn_rel_mcap_2d", "bcn_rel_net_mkt_bps", "thm_inst_rel_mkt_bps"):
        mat = bcn_npz[cname]
        cand[f"t2_{cname}_bsub"] = np.where(has_sub, mat[ti, b_idx], 0.0).astype(np.float32)
        cand[f"t2_{cname}_max"] = np.where(has_sub, np.where(mem_eff, mat[ti], 0.0).max(axis=1), 0.0).astype(np.float32)
    t1_ti = np.minimum(ti + 1, T - 1)
    cand["t1_theme_op_mean"] = np.where(has_sub, bcn_npz["sub_op_m"][t1_ti, b_idx], cand["t1_mkt_op_mean"]).astype(np.float32)
    cand["t1_op_vs_theme"] = (cand["t1_op_ret"] - cand["t1_theme_op_mean"]).astype(np.float32)
    del bcn_npz

    mkt_a = np.maximum(cand["mkt_amt_yi"].to_numpy(np.float32), 100.0)
    cand["t2_bsub_lhb_net_mkt_bps"] = (cand["t2_bsub_lhb_net"] / mkt_a * 1e4).astype(np.float32)
    cand["t2_bsub_lhb_net_thm_bps"] = (cand["t2_bsub_lhb_net"] / np.maximum(cand["t2_bsub_amt_sh"] * mkt_a, 1.0) * 1e4).astype(np.float32)
    cand["t2_bsub_zt_ratio_2d"] = (cand["t2_bsub_zt2"] / np.maximum(sub_nc[np.arange(len(cand)), b_idx], 5.0)).astype(np.float32)

    ml_ok = (
        (cand["t2_bsub_t4_nb"] >= 45.0) | (cand["t2_bsub_t4"] >= 45.0)
        | (cand["t2_any_q1"] > 0.5) | (cand["t2_any_q2"] > 0.5)
        | (cand["t2_bsub_rk_t4"] <= 5) | (cand["t2_sw2_t4_nb"] >= 48.0) | (cand["t2_sw2_q1q2"] > 0.5)
    ).to_numpy(bool)
    cand = cand.loc[ml_ok].reset_index(drop=True)
    fwd = fwd.loc[ml_ok].reset_index(drop=True)
    assert (cand["sig_date"].to_numpy() == fwd["sig_date"].to_numpy()).all()
    assert (cand["code6"].to_numpy() == fwd["code6"].to_numpy()).all()

    req_c6 = set(cand["code6"].astype(str).unique())
    slim = build_slim_daily_t2_ctx(ctx, keep_tickers=req_c6)
    del ctx; gc.collect()

    slim_d2i, slim_c2j = slim["d2i"], slim["c2j"]
    sub_m, sw2_m, n_sub = slim["sub_mats"], slim["sw2_mats"], slim["n_sub"]
    j_slim = np.array([slim_c2j.get(c, -1) for c in cand["code6"].astype(str)], dtype=np.int32)
    t2_d_map = np.array([slim_d2i.get(str(d), -1) for d in cal], dtype=np.int32)
    sub_t4_s, sub_nc_s = np.nan_to_num(sub_m["score_track4_reflex"], nan=50.0), np.nan_to_num(sub_m["n_const"], nan=0.0)
    sub_qc_s, sub_brk_s, sub_deg_s = np.nan_to_num(sub_m["q_code"], nan=0.0), np.nan_to_num(sub_m["F_spiral_break_alert"], nan=0.0), np.nan_to_num(sub_m["trans_q1_to_q3q4"], nan=0.0)
    sw2_qc_s, sw2_brk_s, sw2_deg_s = np.nan_to_num(sw2_m["q_code"], nan=0.0), np.nan_to_num(sw2_m["F_spiral_break_alert"], nan=0.0), np.nan_to_num(sw2_m["trans_q1_to_q3q4"], nan=0.0)
    bits_s = np.uint64(1) << np.arange(n_sub, dtype=np.uint64)
    sig_ti = cand["sig_ti"].to_numpy(np.int32)

    fwd_t2 = {}
    for h in range(FWD_H):
        th_hub = np.minimum(sig_ti + h, T - 1)
        in_b = ((sig_ti + h) < T) & (j_slim >= 0)
        ti_s = np.where(in_b, t2_d_map[th_hub], -1)
        ok_s = in_b & (ti_s >= 0)
        ti_ok, js_ok = np.where(ok_s, ti_s, 0), np.where(ok_s, j_slim, 0)
        mem_s = (slim["sub_mask"][ti_ok, js_ok][:, None] & bits_s[None, :]) != 0
        mem_a = mem_s & (sub_nc_s[ti_ok] >= 5.0)
        mem_e = np.where(mem_a.any(axis=1)[:, None], mem_a, mem_s)
        has_s = mem_e.any(axis=1)
        bs = np.argmax(np.where(mem_e, sub_t4_s[ti_ok], -1e9), axis=1)
        sw2_k = slim["stock_sw2"][ti_ok, js_ok]
        has_w, sw2_sf = sw2_k >= 0, np.maximum(sw2_k, 0)
        qc_v = np.where(ok_s, np.where(has_s, sub_qc_s[ti_ok, bs], np.where(has_w, sw2_qc_s[ti_ok, sw2_sf], 0.0)), 0.0)
        brk_v = np.where(ok_s, np.where(has_s, sub_brk_s[ti_ok, bs], np.where(has_w, sw2_brk_s[ti_ok, sw2_sf], 0.0)), 0.0)
        abrk_v = np.where(ok_s, np.where(has_s, (mem_e & (sub_brk_s[ti_ok] > 0.5)).any(axis=1), brk_v > 0.5), False)
        deg_v = np.where(ok_s, np.where(has_s, sub_deg_s[ti_ok, bs], np.where(has_w, sw2_deg_s[ti_ok, sw2_sf], 0.0)), 0.0)
        fwd_t2[f"f_t2_qc_{h}"] = np.round(qc_v).astype(np.int8)
        fwd_t2[f"f_t2_brk_{h}"] = (brk_v > 0.5).astype(np.int8)
        fwd_t2[f"f_t2_abrk_{h}"] = abrk_v.astype(np.int8)
        fwd_t2[f"f_t2_deg_{h}"] = (deg_v > 0.5).astype(np.int8)
    fwd = pd.concat([fwd, pd.DataFrame(fwd_t2, index=fwd.index)], axis=1)
    del slim, fwd_t2; gc.collect()
    print(f"  [Subproc2a {cutoff}] rows={len(cand):,} cols={cand.shape[1]} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1550.0, f"RSS > 1550 MB: {rss_mb()}"
    return cand, fwd


def run_subproc2b_aux(cand: pd.DataFrame, cal_df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    cal = cal_df["date"].astype(str).tolist()
    cal_arr = np.array(cal, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal)}
    req_c6 = set(cand["code6"].astype(str).unique())

    cand = cand.copy()
    cand["_row_id"] = np.arange(len(cand), dtype=np.int32)
    mkt_a = np.maximum(cand["mkt_amt_yi"].to_numpy(np.float32), 100.0)
    rfmv = np.maximum(cand["real_free_mcap_yi"].fillna(cand["float_mv_yi"]).to_numpy(np.float32), 5.0)
    amt_t = np.maximum(cand["amt_yi"].to_numpy(np.float32), 0.1)
    amt20 = np.maximum(cand["amt_20d_mean"].to_numpy(np.float32), 0.1)

    extra = {
        "stk_amt_mkt_bps": (amt_t / mkt_a * 1e4).astype(np.float32),
        "stk_amt20_mkt_bps": (amt20 / mkt_a * 1e4).astype(np.float32),
        "stk_fmv_mkt_ratio": (cand["float_mv_yi"].to_numpy(np.float32) / mkt_a * 100.0).astype(np.float32),
        "stk_real_fmv_mkt_ratio": (rfmv / mkt_a * 100.0).astype(np.float32),
        "stk_amt_share_sub": (amt_t / np.maximum(cand["t2_bsub_amt_sh"].to_numpy(np.float32) * mkt_a, 1.0)).astype(np.float32),
    }
    seal_yi = cand["seal_ratio"].fillna(0.0).to_numpy(np.float32) * amt_t
    extra["stk_seal_to_fmv_pct"] = (seal_yi / rfmv * 100.0).astype(np.float32)
    extra["stk_seal_to_mkt_bps"] = (seal_yi / mkt_a * 1e4).astype(np.float32)
    fs = cand["first_seal_hhmm"].fillna(1500.0).to_numpy(np.float32)
    extra["stk_first_seal_min"] = (np.floor(fs / 100.0) * 60.0 + (fs % 100.0) - 570.0 - np.where(fs >= 1300.0, 90.0, 0.0)).clip(0, 240).astype(np.float32)
    extra["stk_clean_seal"] = ((cand["reopen_cnt"].fillna(0).to_numpy(np.float32) == 0) & (~cand["is_yizi"].to_numpy(bool))).astype(np.int8)

    inst_1d, yz_1d = cand["lhb_inst_net_yi"].fillna(0.0).to_numpy(np.float32), cand["lhb_youzi_net_yi"].fillna(0.0).to_numpy(np.float32)
    q_1d, n_1d = cand["lhb_quant_net_yi"].fillna(0.0).to_numpy(np.float32), cand["lhb_north_net_yi"].fillna(0.0).to_numpy(np.float32)
    extra["stk_lhb_inst_to_amt"] = (inst_1d / amt_t).astype(np.float32)
    extra["stk_lhb_inst_to_fmv_pct"] = (inst_1d / rfmv * 100.0).astype(np.float32)
    extra["stk_lhb_inst_to_mkt_bps"] = (inst_1d / mkt_a * 1e4).astype(np.float32)
    extra["stk_lhb_inst_3d_to_amt20"] = (cand["lhb_inst_3d_sum"].to_numpy(np.float32) / amt20).astype(np.float32)
    extra["stk_lhb_inst_10d_to_amt20"] = (cand["lhb_inst_10d_sum"].to_numpy(np.float32) / amt20).astype(np.float32)
    extra["stk_lhb_youzi_to_amt"] = (yz_1d / amt_t).astype(np.float32)
    extra["stk_lhb_youzi_to_fmv_pct"] = (yz_1d / rfmv * 100.0).astype(np.float32)
    extra["stk_lhb_quant_to_amt"] = (q_1d / amt_t).astype(np.float32)
    extra["stk_lhb_north_to_amt"] = (n_1d / amt_t).astype(np.float32)
    extra["stk_lhb_smart_to_amt"] = ((inst_1d + yz_1d + n_1d) / amt_t).astype(np.float32)
    extra["stk_lhb_smart_minus_lasa"] = (extra["stk_lhb_smart_to_amt"] - cand["lhb_lasa_buy_pct"].fillna(0.0).to_numpy(np.float32) / 100.0).astype(np.float32)
    extra["stk_rzye_to_fmv_pct"] = (cand["rzye_yi"].fillna(0.0).to_numpy(np.float32) / rfmv * 100.0).astype(np.float32)
    extra["stk_rzjme_to_amt"] = (cand["rzjme_yi"].fillna(0.0).to_numpy(np.float32) / amt_t).astype(np.float32)
    extra["reg_total_10d"] = (cand["reg_risk_10d"] + cand["reg_letter_10d"]).astype(np.int16)
    extra["clean_reg_flag"] = ((extra["reg_total_10d"] == 0) & (~cand["zdjk_active"].to_numpy(bool))).astype(np.int8)

    tox_df = pd.read_parquet(TOX_PQ, filters=[("pub_datetime_cst", "<=", f"{cutoff} 23:59:59")])
    tox_df["code6"] = tox_df["sec_code"].astype(str).str[:6].str.zfill(6)
    tox_df["pub_dt"] = tox_df["pub_datetime_cst"].astype(str).str[:10]
    tox_df["pub_hm"] = tox_df["pub_datetime_cst"].astype(str).str[11:16]
    tox_df["eff_avail_dt"] = np.where(tox_df["pub_hm"] <= "09:25", tox_df["pub_dt"], pd.to_datetime(tox_df["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tox_s = tox_df[tox_df["title"].astype(str).str.contains(TOX_STRICT_RE)]
    tox_ev = {c6: grp["eff_avail_dt"].to_numpy() for c6, grp in tox_s.groupby("code6", sort=False)}
    c_codes = cand["code6"].to_numpy()
    extra["tox_90d_t1_0925"] = (_attach_ev_counts(cand["t1_date"].to_numpy(), c_codes, tox_ev, cal_arr, d2i, (90,), "tx1")["tx1_90d"] > 0).astype(np.int8)
    extra["tox_90d_t2_0925"] = (_attach_ev_counts(cand["t2_date"].to_numpy(), c_codes, tox_ev, cal_arr, d2i, (90,), "tx2")["tx2_90d"] > 0).astype(np.int8)
    cand["t1_buyable_open"] &= (extra["tox_90d_t1_0925"] == 0)
    cand["t2_buyable_open"] &= (extra["tox_90d_t2_0925"] == 0)
    del tox_df, tox_s

    mg_pairs = set(zip(cand["t1_date"].astype(str), cand["code6"].astype(str)))
    mg_dts = set(cand["t1_date"].astype(str))
    mg_chunks = []
    for bi, batch in enumerate(pq.ParquetFile(MARGIN_PQ).iter_batches(batch_size=150_000, columns=["pit_avail_date", "code", "rzjme"])):
        b = batch.to_pandas()
        del batch
        b = b[(b["pit_avail_date"] >= "2021-01-01") & (b["pit_avail_date"] <= cutoff) & b["pit_avail_date"].isin(mg_dts)]
        if not b.empty:
            b["code6"] = b["code"].astype(str).str[:6].str.zfill(6)
            b = b[b["code6"].isin(req_c6)]
            if not b.empty:
                b = b[[(d, c) in mg_pairs for d, c in zip(b["pit_avail_date"], b["code6"])]]
                if not b.empty:
                    mg_chunks.append(b[["pit_avail_date", "code6", "rzjme"]])
        if bi % 8 == 7:
            pa.default_memory_pool().release_unused()
    pa.default_memory_pool().release_unused()
    mg_df = pd.concat(mg_chunks, ignore_index=True).rename(columns={"pit_avail_date": "t1_date"}).drop_duplicates(["t1_date", "code6"], keep="last") if mg_chunks else pd.DataFrame(columns=["t1_date", "code6", "rzjme"])
    cand = cand.merge(mg_df, on=["t1_date", "code6"], how="left").sort_values("_row_id").reset_index(drop=True)
    extra["t1_rzjme_to_amt"] = ((cand["rzjme"].fillna(0.0).to_numpy(np.float32) / 1e8) / amt_t).astype(np.float32)
    extra["t1_rzjme_to_fmv_pct"] = ((cand["rzjme"].fillna(0.0).to_numpy(np.float32) / 1e8) / rfmv * 100.0).astype(np.float32)
    cand = cand.drop(columns=["rzjme"])

    c_dates = cand["sig_date"].to_numpy()
    con_ir = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, trade_date_avail FROM ir_qa WHERE trade_date_avail <= ?", con_ir, params=(cutoff,))
    con_ir.close()
    ir_df["code6"] = ir_df["sec_code"].astype(str).str[:6].str.zfill(6)
    extra.update(_attach_ev_counts(c_dates, c_codes, {c6: g["trade_date_avail"].astype(str).str[:10].to_numpy() for c6, g in ir_df.groupby("code6")}, cal_arr, d2i, (5, 20, 60), "ir_qa"))
    del ir_df

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    cm_df = pd.read_sql_query("SELECT symbol, substr(pub_datetime_cst,1,10) AS dt FROM community_posts WHERE symbol != '' AND pub_datetime_cst <= ?", con_cm, params=(f"{cutoff} 23:59:59",))
    con_cm.close()
    cm_df["code6"] = cm_df["symbol"].astype(str).str.replace(r"^[A-Za-z]+", "", regex=True).str[:6].str.zfill(6)
    cm_df = cm_df[cm_df["code6"].isin(req_c6)]
    cm_cnt = _attach_ev_counts(c_dates, c_codes, {c6: g["dt"].to_numpy() for c6, g in cm_df.groupby("code6")}, cal_arr, d2i, (5, 20), "comm")
    extra["comm_5d"], extra["comm_20d"] = cm_cnt["comm_5d"], cm_cnt["comm_20d"]
    extra["comm_heat_ratio"] = (extra["comm_5d"].astype(np.float32) * 4.0 / np.maximum(extra["comm_20d"].astype(np.float32), 1.0)).astype(np.float32)
    del cm_df

    cand = pd.concat([cand, pd.DataFrame(extra, index=cand.index)], axis=1)
    ih_cols = ["trade_date", "theme_layer", "theme_id", "flash_share_5d", "surge_ratio_5d_vs_60d", "heat_z_60d", "mainline_20d_z120", "top3_streak_days", "top5_days_in_20d", "ir_surge_z_60d", "flash_x_ir_resonance", "broker_report_share_z_60d", "inst_ind_lead_z", "retail_lag_z", "inst_lead_minus_retail_lag", "early_inst_golden_flag", "sw2_ew_ret_5d"]
    ih = pd.read_parquet(IH_PQ, columns=ih_cols, filters=[("trade_date", "<=", cutoff)])
    ih = ih[ih["theme_layer"] == "SUB_THEME"].drop(columns=["theme_layer"]).rename(columns={"trade_date": "sig_date", "theme_id": "best_sub_id", **{c: f"ih_{c}" for c in ih_cols if c not in ("trade_date", "theme_layer", "theme_id")}})
    cand = cand.merge(ih, on=["sig_date", "best_sub_id"], how="left").sort_values("_row_id").reset_index(drop=True)
    for c in ih.columns:
        if c not in ("sig_date", "best_sub_id"):
            cand[c] = cand[c].fillna(0.0).astype(np.float32)

    rg_cols = ["trade_date", "heat_hhi_5d", "heat_hhi_20d", "top3_jaccard_5d", "leader_turnover_20d", "n_surging_themes_z15", "top1_streak_days"]
    rg = pd.read_parquet(REGIME_PQ, columns=rg_cols, filters=[("trade_date", "<=", cutoff)]).rename(columns={"trade_date": "sig_date", **{c: f"reg_{c}" for c in rg_cols if c != "trade_date"}})
    cand = cand.merge(rg, on="sig_date", how="left").sort_values("_row_id").reset_index(drop=True)
    for c in rg.columns:
        if c != "sig_date":
            cand[c] = cand[c].fillna(0.0).astype(np.float32)
    cand = cand.drop(columns=["_row_id"])

    ix = {
        "ix_t4_nobrk": (cand["t2_dual_t4_nb"] * (1.0 - cand["t2_any_brk"])).astype(np.float32),
        "ix_bcn_mkt_x_lowpos60": (cand["t2_bcn_rel_mkt_2d_max"] * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_bcn_mkt_x_t4": (cand["t2_bcn_rel_mkt_2d_max"] * cand["t2_bsub_t4_nb"]).astype(np.float32),
        "ix_bcn_mcap_x_lowpos20": (cand["t2_bcn_rel_mcap_2d_max"] * (1.0 - cand["pos_20d_box"])).astype(np.float32),
        "ix_sp_x_amt": (cand["t2_bsub_sp2"] * cand["amt_ratio_20d"]).astype(np.float32),
        "ix_sp_x_lowpos60": (cand["t2_bsub_sp2"] * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_q12_x_clean_seal": (cand["t2_any_q1q2_nobrk"] * cand["stk_clean_seal"]).astype(np.float32),
        "ix_q12_x_lowlasa": (cand["t2_any_q1q2_nobrk"] * (1.0 - cand["lhb_lasa_buy_pct"].fillna(0.0) / 100.0)).astype(np.float32),
        "ix_inst_to_amt_x_q12": (cand["stk_lhb_inst_to_amt"] * cand["t2_any_q1q2_nobrk"]).astype(np.float32),
        "ix_op_x_sp": (cand["t1_op_ret"].fillna(0.0) * cand["t2_bsub_sp2"]).astype(np.float32),
        "ix_op_x_lowpos": (cand["t1_op_ret"].fillna(0.0) * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_op_x_bcn_mkt": (cand["t1_op_ret"].fillna(0.0) * cand["t2_bcn_rel_mkt_2d_max"]).astype(np.float32),
        "ix_scis_x_lowpos": (cand["t2_scis_t4"] * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_waves_x_spiral": (cand["t2_bsub_waves10"] * cand["t2_bsub_spiral"]).astype(np.float32),
        "ix_shrink_before_x_q12": ((1.0 / np.maximum(cand["shrink_before_zt"], 0.25)) * cand["t2_any_q1q2_nobrk"]).astype(np.float32),
        "ix_ma_align_x_t4": (cand["ma_bull_align"].astype(np.float32) * cand["t2_bsub_t4_nb"]).astype(np.float32),
        "ix_seal_fmv_x_q12": (cand["stk_seal_to_fmv_pct"] * cand["t2_any_q1q2_nobrk"]).astype(np.float32),
        "ix_rel_lag_5d": (cand["t2_bsub_rel_5d"] - cand["ret_5d_ex_t0"]).astype(np.float32),
        "ix_rel_lag_10d": (cand["t2_bsub_rel_10d"] - cand["ret_10d_ex_t0"]).astype(np.float32),
        "ix_inst_lead_clean": (cand["ih_inst_lead_minus_retail_lag"] * (1.0 - cand["t2_any_q3_pure"])).astype(np.float32),
    }
    cand = pd.concat([cand, pd.DataFrame(ix, index=cand.index)], axis=1)
    print(f"  [Subproc2b {cutoff}] rows={len(cand):,} cols={cand.shape[1]} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1550.0, f"RSS > 1550 MB: {rss_mb()}"
    return cand
