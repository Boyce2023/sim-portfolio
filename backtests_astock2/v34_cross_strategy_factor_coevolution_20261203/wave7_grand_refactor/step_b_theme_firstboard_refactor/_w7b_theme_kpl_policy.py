#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_theme_kpl_policy.py — Deep PIT Theme Cold-Start, KPL Replay, Intra-Theme Leader Dominance & Policy Super-Amplifier."""
from __future__ import annotations

import gc
import json
import re
import sqlite3
import sys
from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _w7b_common import (
    BIZ_PQ, BROKER_PQ, COEV_DIR, COMM_DB, FWD_H, IH_PQ, IND_REP_PQ, IR_DB,
    KPL_JSONL, MARGIN_PQ, PB_PQ, REGIME_PQ, SW_PIT_PQ, TOX_PQ, W1B_PQ, ZT_DB, rss_mb,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
if str(W4A_DIR) not in sys.path:
    sys.path.insert(0, str(W4A_DIR))
import table2_pit_bridge as t2b  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx  # noqa: E402

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
ZT_POL_RE = re.compile(r"国务院|发改委|工信部|财政部|央行|证监会|国资委|国家|中央|政策|规划|补贴|试点|指南|意见|实施方案|改革|国企改革|化债|新质生产力|低空经济")
ZT_ORD_RE = re.compile(r"中标|签约|合同|订单|首台|突破|量产|获批|重组|并购|收购|实控人变更|股权转让|业绩|战略合作")
ZT_MA_RE = re.compile(r"重组|并购|收购|实控人变更|股权转让|借壳|资产注入")

SEMI_AI_SW2 = {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备", "电机Ⅱ", "专用设备"}
BRK_SW2 = {"证券Ⅱ", "多元金融", "保险Ⅱ"}
NEB_SW2 = {"电池", "光伏设备", "风电设备", "电网设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "乘用车", "汽车零部件"}
SOE_SW1 = {"银行", "公用事业", "煤炭", "石油石化", "交通运输", "建筑装饰"}
RE_SW1 = {"房地产", "建筑材料", "建筑装饰", "食品饮料", "家用电器", "商贸零售", "社会服务"}


def _parse_seal_sec(time_str: str | None, hhmm_fallback: float) -> float:
    s = str(time_str or "").strip()
    if len(s) >= 8 and s[2] == ":" and s[5] == ":":
        try:
            hh, mm, ss = int(s[:2]), int(s[3:5]), int(s[6:8])
            tot = hh * 3600 + mm * 60 + ss
            if tot <= 9 * 3600 + 30 * 60:
                return 0.0
            if tot <= 11 * 3600 + 30 * 60:
                return float(tot - (9 * 3600 + 30 * 60))
            if tot < 13 * 3600:
                return 7200.0
            return float(min(14400, 7200 + tot - 13 * 3600))
        except Exception:
            pass
    v = float(hhmm_fallback) if np.isfinite(hhmm_fallback) else 1500.0
    hh = np.floor(v / 100.0)
    mm = v % 100.0
    m_tr = hh * 60.0 + mm - 570.0 - (90.0 if v >= 1300.0 else 0.0)
    return float(np.clip(m_tr * 60.0, 0.0, 14400.0))


def _attach_ev_counts(
    c_dates: np.ndarray, c_codes: np.ndarray, ev_by_c: dict[str, np.ndarray],
    cal_arr: np.ndarray, d2i: dict[str, int], wins: tuple[int, ...], pfx: str, strict_lt: bool = False,
) -> dict[str, np.ndarray]:
    M = len(c_dates)
    out = {f"{pfx}_{w}d": np.zeros(M, dtype=np.int16) for w in wins}
    cand_ti = np.array([d2i.get(str(d), -1) for d in c_dates], dtype=np.int32)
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
    side_hi = "left" if strict_lt else "right"
    shift = 1 if strict_lt else 0
    for c6, r_idxs in by_c.items():
        ev = ev_ti[c6]
        tq = cand_ti[r_idxs]
        hi = np.searchsorted(ev, tq, side=side_hi)
        for w in wins:
            lo = np.searchsorted(ev, tq - (w - 1) - shift, side="left")
            out[f"{pfx}_{w}d"][r_idxs] = np.maximum(0, hi - lo).astype(np.int16)
    return out


def _compute_matrix_cold_start(mats: dict[str, np.ndarray], T: int, K: int) -> dict[str, np.ndarray]:
    """Compute strictly <= t Theme Cold-Start Novelty & Jump metrics on (T, K) Table 2 matrix."""
    zt1 = np.nan_to_num(mats["F_zt_1d"], nan=0.0).astype(np.float32)
    t4 = np.nan_to_num(mats["score_track4_reflex"], nan=50.0).astype(np.float32)
    amt_sh = np.nan_to_num(mats["amt_share"], nan=0.0).astype(np.float32)

    zt1_p5 = np.zeros((T, K), dtype=np.float32)
    zt1_p20 = np.zeros((T, K), dtype=np.float32)
    zt1_p60 = np.zeros((T, K), dtype=np.float32)
    zt1_p20_mx = np.zeros((T, K), dtype=np.float32)
    dormant = np.zeros((T, K), dtype=np.float32)
    t4_j1 = np.zeros((T, K), dtype=np.float32)
    t4_j3 = np.zeros((T, K), dtype=np.float32)
    amt_sh_20 = np.ones((T, K), dtype=np.float32)

    cs_zt = np.vstack([np.zeros((1, K), dtype=np.float64), np.cumsum(zt1, axis=0, dtype=np.float64)])
    cs_ash = np.vstack([np.zeros((1, K), dtype=np.float64), np.cumsum(amt_sh, axis=0, dtype=np.float64)])
    for t in range(1, T):
        zt1_p5[t] = (cs_zt[t] - cs_zt[max(0, t - 5)]).astype(np.float32)
        zt1_p20[t] = (cs_zt[t] - cs_zt[max(0, t - 20)]).astype(np.float32)
        zt1_p60[t] = (cs_zt[t] - cs_zt[max(0, t - 60)]).astype(np.float32)
        zt1_p20_mx[t] = np.max(zt1[max(0, t - 20) : t], axis=0)
        mean20 = (cs_ash[t] - cs_ash[max(0, t - 20)]) / max(1, min(t, 20))
        amt_sh_20[t] = (amt_sh[t] / np.maximum(mean20, 1e-4)).astype(np.float32)
        t4_j1[t] = t4[t] - t4[t - 1]
        t4_j3[t] = t4[t] - t4[max(0, t - 3)]

    cur_d = np.full(K, 60.0, dtype=np.float32)
    for t in range(T):
        dormant[t] = cur_d
        had_zt = zt1[t] >= 1.5
        cur_d = np.where(had_zt, 0.0, np.minimum(cur_d + 1.0, 60.0))

    cold_ign = (np.minimum(zt1, 6.0) * np.log1p(dormant) / (1.0 + zt1_p20 / 3.0)).astype(np.float32)
    return {
        "zt1_prev5": zt1_p5, "zt1_prev20": zt1_p20, "zt1_prev60": zt1_p60,
        "zt1_prev20_max": zt1_p20_mx, "dormant_days": dormant,
        "t4_jump1d": t4_j1, "t4_jump3d": t4_j3, "amt_sh_vs_20d": amt_sh_20,
        "cold_ign": cold_ign,
    }


def run_subproc2a_ctx(cutoff: str) -> None:
    """Subproc2a-1: Load ctx ONLY, attach Table 2 + cold-start + beacon + causal fwd_t2, keeping Peak RSS <= 1150 MB."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cal_df = pd.read_parquet(f"/tmp/w7b_cal_{tag}.parquet")
    cal = cal_df["date"].astype(str).tolist()
    T = len(cal)

    in_cols = ["sig_date", "ticker", "sig_ti", "code6", "mkt_amt_yi", "t1_op_ret", "t1_mkt_op_mean"]
    cand_min = pd.read_parquet(f"/tmp/w7b_base_{tag}.parquet", columns=in_cols)
    zt_min = pd.read_parquet(f"/tmp/w7b_zt_{tag}.parquet", columns=["sig_date", "code6", "sig_ti", "sub_mask_u64"])
    M = len(cand_min)
    sig_dates_s = cand_min["sig_date"].astype(str).tolist()
    c6_s = cand_min["code6"].astype(str).tolist()
    sig_ti_arr = cand_min["sig_ti"].to_numpy(np.int32)

    ctx = t2b.load_table2_context(cutoff)
    cand_t2 = t2b.attach_table2_features(cand_min, ctx, t1_df=None, date_col="sig_date")
    for c in cand_t2.columns:
        if c not in in_cols and cand_t2[c].dtype == np.float64:
            cand_t2[c] = cand_t2[c].astype(np.float32)

    d2i_ctx, c2j_ctx = ctx["d2i"], ctx["c2j"]
    ti = cand_min["sig_date"].astype(str).str[:10].map(d2i_ctx).fillna(0).to_numpy(np.int32)
    jj = cand_min["code6"].astype(str).str[:6].map(c2j_ctx).fillna(0).to_numpy(np.int32)
    K_sub = len(ctx["sub_ids"])
    K_sw2 = len(ctx["sw2_list"])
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
    extra_t2: dict[str, Any] = {}
    extra_t2["sw2_name"] = np.where(sw2_i >= 0, sw2_names[np.maximum(sw2_i, 0)], "NONE")
    extra_t2["best_sub_id"] = np.where(has_sub, sub_names[b_idx], extra_t2["sw2_name"])
    extra_t2["best_sub_k"] = np.where(has_sub, b_idx, -1).astype(np.int32)
    extra_t2["sw2_id"] = sw2_i.astype(np.int16)
    t4_mat = np.where(sub_nc >= 5.0, sub_t4, -1.0)
    b_t4 = t4_mat[np.arange(M), b_idx]
    extra_t2["t2_bsub_rk_t4"] = np.where(has_sub, 1 + (t4_mat > b_t4[:, None]).sum(axis=1), 99).astype(np.int16)

    T_ctx = len(ctx["cal"])
    cs_sub = _compute_matrix_cold_start(ctx["sub_mats"], T_ctx, K_sub)
    cs_sw2 = _compute_matrix_cold_start(ctx["sw2_mats"], T_ctx, K_sw2)
    cold_mat = cs_sub["cold_ign"][ti]
    c_idx = np.argmax(np.where(mem_eff, cold_mat + 1e-4 * sub_t4, -1e9), axis=1)
    for k, arr in cs_sub.items():
        extra_t2[f"t2_bsub_{k}"] = np.where(has_sub, arr[ti, b_idx], cs_sw2[k][ti, np.maximum(sw2_i, 0)]).astype(np.float32)
        extra_t2[f"t2_csub_{k}"] = np.where(has_sub, arr[ti, c_idx], cs_sw2[k][ti, np.maximum(sw2_i, 0)]).astype(np.float32)
    for k, arr in cs_sw2.items():
        extra_t2[f"t2_sw2_{k}"] = np.where(sw2_i >= 0, arr[ti, np.maximum(sw2_i, 0)], 0.0).astype(np.float32)
    extra_t2["t2_scis_cold_ign"] = (extra_t2["t2_bsub_cold_ign"] - extra_t2["t2_sw2_cold_ign"]).astype(np.float32)
    extra_t2["t2_scis_zt1_prev20"] = (extra_t2["t2_sw2_zt1_prev20"] - extra_t2["t2_bsub_zt1_prev20"]).astype(np.float32)
    extra_t2["t2_csub_t4"] = np.where(has_sub, sub_t4[np.arange(M), c_idx], cand_t2["t2_sw2_t4"].to_numpy(np.float32)).astype(np.float32)

    bcn_npz = np.load(f"/tmp/w7b_bcn_{tag}.npz")
    for cname in ("bcn_rel_mkt_2d", "bcn_rel_mcap_2d", "bcn_rel_net_mkt_bps", "thm_inst_rel_mkt_bps"):
        mat = bcn_npz[cname]
        extra_t2[f"t2_{cname}_bsub"] = np.where(has_sub, mat[ti, b_idx], 0.0).astype(np.float32)
        extra_t2[f"t2_{cname}_max"] = np.where(has_sub, np.where(mem_eff, mat[ti], 0.0).max(axis=1), 0.0).astype(np.float32)
    t1_ti = np.minimum(sig_ti_arr + 1, T - 1)
    extra_t2["t1_theme_op_mean"] = np.where(has_sub, bcn_npz["sub_op_m"][t1_ti, b_idx], cand_min["t1_mkt_op_mean"].to_numpy(np.float32)).astype(np.float32)
    extra_t2["t1_op_vs_theme"] = (cand_min["t1_op_ret"].to_numpy(np.float32) - extra_t2["t1_theme_op_mean"]).astype(np.float32)
    del bcn_npz

    mkt_a = np.maximum(cand_min["mkt_amt_yi"].to_numpy(np.float32), 100.0)
    extra_t2["t2_bsub_lhb_net_mkt_bps"] = (cand_t2["t2_bsub_lhb_net"].to_numpy(np.float32) / mkt_a * 1e4).astype(np.float32)
    extra_t2["t2_bsub_lhb_net_thm_bps"] = (cand_t2["t2_bsub_lhb_net"].to_numpy(np.float32) / np.maximum(cand_t2["t2_bsub_amt_sh"].to_numpy(np.float32) * mkt_a, 1.0) * 1e4).astype(np.float32)
    extra_t2["t2_bsub_zt_ratio_2d"] = (cand_t2["t2_bsub_zt2"].to_numpy(np.float32) / np.maximum(sub_nc[np.arange(M), b_idx], 5.0)).astype(np.float32)

    t2_only = pd.concat([cand_t2.drop(columns=in_cols, errors="ignore"), pd.DataFrame(extra_t2, index=cand_t2.index)], axis=1)
    t2_only.to_parquet(f"/tmp/w7b_t2cols_{tag}.parquet", index=False)

    # ZT best_sub_k
    z_ti = zt_min["sig_date"].astype(str).str[:10].map(d2i_ctx).fillna(0).to_numpy(np.int32)
    z_sm = zt_min["sub_mask_u64"].to_numpy(np.uint64)
    z_mem = (z_sm[:, None] & bits[None, :]) != 0
    z_nc = np.nan_to_num(ctx["sub_mats"]["n_const"][z_ti], nan=0.0)
    z_me = np.where((z_mem & (z_nc >= 5.0)).any(axis=1)[:, None], z_mem & (z_nc >= 5.0), z_mem)
    z_t4 = np.nan_to_num(ctx["sub_mats"]["score_track4_reflex"][z_ti], nan=50.0)
    zt_bsk = np.where(z_me.any(axis=1), np.argmax(np.where(z_me, z_t4, -1e9), axis=1), -1).astype(np.int32)
    np.save(f"/tmp/w7b_zt_bsk_{tag}.npy", zt_bsk)

    del cand_t2, cand_min, t2_only, extra_t2, zt_min, z_mem, z_nc, z_me, z_t4, mem, mem_eff, sub_nc, sub_t4, sub_t2, cold_mat, cs_sub, cs_sw2
    gc.collect()

    # Build causal Table 2 forward daily states directly from ctx (zero slim copy!)
    j_ctx = np.array([c2j_ctx.get(c, -1) for c in c6_s], dtype=np.int32)
    t2_d_map = np.array([d2i_ctx.get(d, -1) for d in cal], dtype=np.int32)
    sub_m, sw2_m = ctx["sub_mats"], ctx["sw2_mats"]
    sub_t4_s = np.nan_to_num(sub_m["score_track4_reflex"], nan=50.0)
    sub_nc_s = np.nan_to_num(sub_m["n_const"], nan=0.0)
    sub_qc_s = np.nan_to_num(sub_m["q_code"], nan=0.0)
    sub_brk_s = np.nan_to_num(sub_m["F_spiral_break_alert"], nan=0.0)
    sub_deg_s = np.nan_to_num(sub_m["trans_q1_to_q3q4"], nan=0.0)
    sw2_qc_s = np.nan_to_num(sw2_m["q_code"], nan=0.0)
    sw2_brk_s = np.nan_to_num(sw2_m["F_spiral_break_alert"], nan=0.0)
    sw2_deg_s = np.nan_to_num(sw2_m["trans_q1_to_q3q4"], nan=0.0)
    sub_mask_ctx = ctx["sub_mask"]
    stock_sw2_ctx = ctx["stock_sw2"]

    fwd_t2 = {}
    for h in range(FWD_H):
        th_hub = np.minimum(sig_ti_arr + h, T - 1)
        in_b = ((sig_ti_arr + h) < T) & (j_ctx >= 0)
        ti_s = np.where(in_b, t2_d_map[th_hub], -1)
        ok_s = in_b & (ti_s >= 0)
        ti_ok, js_ok = np.where(ok_s, ti_s, 0), np.where(ok_s, j_ctx, 0)
        mem_s = (sub_mask_ctx[ti_ok, js_ok][:, None] & bits[None, :]) != 0
        mem_a = mem_s & (sub_nc_s[ti_ok] >= 5.0)
        mem_e = np.where(mem_a.any(axis=1)[:, None], mem_a, mem_s)
        has_s = mem_e.any(axis=1)
        bs = np.argmax(np.where(mem_e, sub_t4_s[ti_ok], -1e9), axis=1)
        sw2_k = stock_sw2_ctx[ti_ok, js_ok]
        has_w, sw2_sf = sw2_k >= 0, np.maximum(sw2_k, 0)
        qc_v = np.where(ok_s, np.where(has_s, sub_qc_s[ti_ok, bs], np.where(has_w, sw2_qc_s[ti_ok, sw2_sf], 0.0)), 0.0)
        brk_v = np.where(ok_s, np.where(has_s, sub_brk_s[ti_ok, bs], np.where(has_w, sw2_brk_s[ti_ok, sw2_sf], 0.0)), 0.0)
        abrk_v = np.where(ok_s, np.where(has_s, (mem_e & (sub_brk_s[ti_ok] > 0.5)).any(axis=1), brk_v > 0.5), False)
        deg_v = np.where(ok_s, np.where(has_s, sub_deg_s[ti_ok, bs], np.where(has_w, sw2_deg_s[ti_ok, sw2_sf], 0.0)), 0.0)
        fwd_t2[f"f_t2_qc_{h}"] = np.round(qc_v).astype(np.int8)
        fwd_t2[f"f_t2_brk_{h}"] = (brk_v > 0.5).astype(np.int8)
        fwd_t2[f"f_t2_abrk_{h}"] = abrk_v.astype(np.int8)
        fwd_t2[f"f_t2_deg_{h}"] = (deg_v > 0.5).astype(np.int8)
    pd.DataFrame(fwd_t2).to_parquet(f"/tmp/w7b_fwdt2_{tag}.parquet", index=False)
    del ctx, fwd_t2
    gc.collect()
    print(f"  [Subproc2a-ctx {cutoff}] rows={M:,} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1500.0, f"RSS > 1500 MB: {rss_mb()}"


def run_subproc2a_intra(cutoff: str) -> None:
    """Subproc2a-2: Merge t2cols + fwdt2 & compute ZT micro + intra-theme leader dominance (no ctx in RAM)."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand = pd.read_parquet(f"/tmp/w7b_base_{tag}.parquet")
    t2cols = pd.read_parquet(f"/tmp/w7b_t2cols_{tag}.parquet")
    dup_cols = [c for c in t2cols.columns if c in cand.columns]
    if dup_cols:
        t2cols = t2cols.drop(columns=dup_cols)
    cand = pd.concat([cand, t2cols], axis=1)
    del t2cols
    gc.collect()

    fwd = pd.read_parquet(f"/tmp/w7b_fwd_{tag}.parquet")
    fwdt2 = pd.read_parquet(f"/tmp/w7b_fwdt2_{tag}.parquet")
    fwd = pd.concat([fwd, fwdt2], axis=1)
    fwd.to_parquet(f"/tmp/w7b_fwd_{tag}.parquet", index=False)
    del fwd, fwdt2
    gc.collect()

    zt_snap = pd.read_parquet(f"/tmp/w7b_zt_{tag}.parquet")
    zt_snap["best_sub_k"] = np.load(f"/tmp/w7b_zt_bsk_{tag}.npy")

    con_zt = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_db = pd.read_sql_query(
        "SELECT trade_date AS sig_date, sec_code AS code6, first_seal_time, seal_amount, board_count, open_board_count, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date <= ?",
        con_zt, params=(cutoff,),
    )
    con_zt.close()
    zt_db["code6"] = zt_db["code6"].astype(str).str[:6].str.zfill(6)
    zt_db = zt_db.drop_duplicates(["sig_date", "code6"], keep="last")
    zt_snap = zt_snap.merge(zt_db, on=["sig_date", "code6"], how="left")
    del zt_db

    zt_snap["seal_sec"] = [
        _parse_seal_sec(t_s, hh_f) for t_s, hh_f in zip(zt_snap["first_seal_time"], zt_snap["first_seal_hhmm"])
    ]
    zt_snap["seal_sec"] = np.where(zt_snap["is_yizi"] == 1, 0.0, zt_snap["seal_sec"]).astype(np.float32)
    zt_snap["zt_open_cnt"] = np.nan_to_num(np.where(zt_snap["open_board_count"].notna(), zt_snap["open_board_count"], zt_snap["reopen_cnt"]), nan=0.0).astype(np.float32)
    seal_yi_z = np.where(
        zt_snap["seal_amount"].notna() & (zt_snap["seal_amount"] > 0),
        zt_snap["seal_amount"].fillna(0.0).to_numpy(float) / 1e8,
        zt_snap["seal_ratio"].fillna(0.0).to_numpy(float) * zt_snap["amt_yi"].to_numpy(float),
    )
    zt_snap["seal_to_fmv_pct"] = (seal_yi_z / np.maximum(zt_snap["rfmv_yi"].to_numpy(float), 1.0) * 100.0).astype(np.float32)
    zt_snap["zt_rsn_policy"] = zt_snap["reason_desc"].fillna("").astype(str).str.contains(ZT_POL_RE).astype(np.int8)
    zt_snap["zt_rsn_order_tech"] = zt_snap["reason_desc"].fillna("").astype(str).str.contains(ZT_ORD_RE).astype(np.int8)
    zt_snap["zt_rsn_ma"] = zt_snap["reason_desc"].fillna("").astype(str).str.contains(ZT_MA_RE).astype(np.int8)
    zt_snap["zt_plate"] = zt_snap["plate_name"].fillna("").astype(str)

    sub_stats: dict[tuple[str, int], dict[str, Any]] = {}
    sw2_stats: dict[tuple[str, int], dict[str, Any]] = {}
    for (sd, sk), grp in zt_snap[zt_snap["best_sub_k"] >= 0].groupby(["sig_date", "best_sub_k"], sort=False):
        g = grp.sort_values(["seal_sec", "seal_to_fmv_pct", "amt_yi", "code6"], ascending=[True, False, False, True], kind="mergesort")
        c6s = g["code6"].tolist()
        secs, yzs, strks = g["seal_sec"].to_numpy(float), g["is_yizi"].to_numpy(int), g["streak"].to_numpy(int)
        fmvs, amts, i20s = g["seal_to_fmv_pct"].to_numpy(float), g["amt_yi"].to_numpy(float), g["is_20cm"].to_numpy(int)
        op1, yz1 = g["t1_op_ret"].to_numpy(float), g["t1_is_yizi_0925"].to_numpy(int)
        fb_c6s = [c for c, s in zip(c6s, strks) if s == 1]
        fmv_ord = {c6s[idx]: r + 1 for r, idx in enumerate(np.argsort(-fmvs, kind="mergesort"))}
        amt_ord = {c6s[idx]: r + 1 for r, idx in enumerate(np.argsort(-amts, kind="mergesort"))}
        tot_n, fb_n, max_bd, n20, nyz = len(c6s), len(fb_c6s), int(strks.max()), int(i20s.sum()), int(yzs.sum())
        fb_rk = {c: r + 1 for r, c in enumerate(fb_c6s)}
        pos_map = {}
        for idx, c in enumerate(c6s):
            n_earl = int((secs < secs[idx] - 1e-6).sum())
            n_yz_a = int(((yzs == 1) & (np.arange(tot_n) != idx)).sum())
            oth_m = np.arange(tot_n) != idx
            oth_op = op1[oth_m]
            p_op = float(np.nanmean(oth_op)) if np.isfinite(oth_op).any() else np.nan
            p_yz = int(yz1[oth_m].sum()) if tot_n > 1 else 0
            pos_map[c] = (idx + 1, fb_rk.get(c, 99), n_earl, n_yz_a, fmv_ord[c], amt_ord[c], p_op, p_yz)
        sub_stats[(str(sd), int(sk))] = {"tot": tot_n, "fb": fb_n, "max_bd": max_bd, "n20": n20, "nyz": nyz, "pos": pos_map}

    for (sd, wk), grp in zt_snap[zt_snap["sw2_id"] >= 0].groupby(["sig_date", "sw2_id"], sort=False):
        g = grp.sort_values(["seal_sec", "seal_to_fmv_pct", "amt_yi", "code6"], ascending=[True, False, False, True], kind="mergesort")
        c6s = g["code6"].tolist()
        secs, yzs, strks = g["seal_sec"].to_numpy(float), g["is_yizi"].to_numpy(int), g["streak"].to_numpy(int)
        fmvs, amts, i20s = g["seal_to_fmv_pct"].to_numpy(float), g["amt_yi"].to_numpy(float), g["is_20cm"].to_numpy(int)
        op1, yz1 = g["t1_op_ret"].to_numpy(float), g["t1_is_yizi_0925"].to_numpy(int)
        fb_c6s = [c for c, s in zip(c6s, strks) if s == 1]
        fmv_ord = {c6s[idx]: r + 1 for r, idx in enumerate(np.argsort(-fmvs, kind="mergesort"))}
        amt_ord = {c6s[idx]: r + 1 for r, idx in enumerate(np.argsort(-amts, kind="mergesort"))}
        tot_n, fb_n, max_bd, n20, nyz = len(c6s), len(fb_c6s), int(strks.max()), int(i20s.sum()), int(yzs.sum())
        fb_rk = {c: r + 1 for r, c in enumerate(fb_c6s)}
        pos_map = {}
        for idx, c in enumerate(c6s):
            n_earl = int((secs < secs[idx] - 1e-6).sum())
            n_yz_a = int(((yzs == 1) & (np.arange(tot_n) != idx)).sum())
            oth_m = np.arange(tot_n) != idx
            oth_op = op1[oth_m]
            p_op = float(np.nanmean(oth_op)) if np.isfinite(oth_op).any() else np.nan
            p_yz = int(yz1[oth_m].sum()) if tot_n > 1 else 0
            pos_map[c] = (idx + 1, fb_rk.get(c, 99), n_earl, n_yz_a, fmv_ord[c], amt_ord[c], p_op, p_yz)
        sw2_stats[(str(sd), int(wk))] = {"tot": tot_n, "fb": fb_n, "max_bd": max_bd, "n20": n20, "nyz": nyz, "pos": pos_map}

    M = len(cand)
    z_idx_df = zt_snap[["sig_date", "code6", "seal_sec", "zt_open_cnt", "seal_to_fmv_pct", "zt_rsn_policy", "zt_rsn_order_tech", "zt_rsn_ma", "zt_plate"]].drop_duplicates(["sig_date", "code6"])
    cand["_rid"] = np.arange(M, dtype=np.int32)
    cand = cand.merge(z_idx_df, on=["sig_date", "code6"], how="left").sort_values("_rid").drop(columns=["_rid"]).reset_index(drop=True)
    cand["seal_sec"] = cand["seal_sec"].fillna(14400.0).astype(np.float32)
    cand["zt_open_cnt"] = cand["zt_open_cnt"].fillna(0.0).astype(np.float32)
    cand["zt_rsn_policy"] = cand["zt_rsn_policy"].fillna(0).astype(np.int8)
    cand["zt_rsn_order_tech"] = cand["zt_rsn_order_tech"].fillna(0).astype(np.int8)
    cand["zt_rsn_ma"] = cand["zt_rsn_ma"].fillna(0).astype(np.int8)
    cand["zt_plate"] = cand["zt_plate"].fillna("").astype(str)

    def _fill_intra(stats_map: dict, key_col: str, pfx: str) -> dict[str, np.ndarray]:
        out = {
            f"{pfx}_zt_cnt": np.zeros(M, dtype=np.int16), f"{pfx}_fb_cnt": np.zeros(M, dtype=np.int16),
            f"{pfx}_max_board": np.zeros(M, dtype=np.int16), f"{pfx}_20cm_cnt": np.zeros(M, dtype=np.int16),
            f"{pfx}_yizi_cnt": np.zeros(M, dtype=np.int16), f"intra_{pfx}_time_rk": np.full(M, 99, dtype=np.int16),
            f"intra_{pfx}_fb_time_rk": np.full(M, 99, dtype=np.int16), f"intra_{pfx}_n_earlier": np.zeros(M, dtype=np.int16),
            f"intra_{pfx}_n_yizi_ahead": np.zeros(M, dtype=np.int16), f"intra_{pfx}_seal_fmv_rk": np.full(M, 99, dtype=np.int16),
            f"intra_{pfx}_amt_rk": np.full(M, 99, dtype=np.int16), f"intra_{pfx}_is_sole_20cm": np.zeros(M, dtype=np.int8),
            f"t1_{pfx}_peer_op_mean": np.full(M, np.nan, dtype=np.float32), f"t1_{pfx}_peer_yizi_cnt": np.zeros(M, dtype=np.int16),
        }
        sds, ks, c6s, i20s = cand["sig_date"].to_numpy(), cand[key_col].to_numpy(int), cand["code6"].to_numpy(), cand["is_20cm"].to_numpy(int)
        for ri in range(M):
            st = stats_map.get((str(sds[ri]), int(ks[ri])))
            if not st:
                continue
            out[f"{pfx}_zt_cnt"][ri] = st["tot"]
            out[f"{pfx}_fb_cnt"][ri] = st["fb"]
            out[f"{pfx}_max_board"][ri] = st["max_bd"]
            out[f"{pfx}_20cm_cnt"][ri] = st["n20"]
            out[f"{pfx}_yizi_cnt"][ri] = st["nyz"]
            out[f"intra_{pfx}_is_sole_20cm"][ri] = 1 if (i20s[ri] == 1 and st["n20"] == 1) else 0
            pm = st["pos"].get(str(c6s[ri]))
            if pm:
                out[f"intra_{pfx}_time_rk"][ri] = pm[0]
                out[f"intra_{pfx}_fb_time_rk"][ri] = pm[1]
                out[f"intra_{pfx}_n_earlier"][ri] = pm[2]
                out[f"intra_{pfx}_n_yizi_ahead"][ri] = pm[3]
                out[f"intra_{pfx}_seal_fmv_rk"][ri] = pm[4]
                out[f"intra_{pfx}_amt_rk"][ri] = pm[5]
                out[f"t1_{pfx}_peer_op_mean"][ri] = pm[6]
                out[f"t1_{pfx}_peer_yizi_cnt"][ri] = pm[7]
        return out

    intra_sub = _fill_intra(sub_stats, "best_sub_k", "sub")
    intra_sw2 = _fill_intra(sw2_stats, "sw2_id", "sw2")
    cand = pd.concat([cand, pd.DataFrame({**intra_sub, **intra_sw2}, index=cand.index)], axis=1)
    cand["t1_op_vs_sub_peer"] = (cand["t1_op_ret"] - cand["t1_sub_peer_op_mean"]).astype(np.float32)
    cand["t1_op_vs_sw2_peer"] = (cand["t1_op_ret"] - cand["t1_sw2_peer_op_mean"]).astype(np.float32)
    cand.to_parquet(f"/tmp/w7b_base_{tag}.parquet", index=False)
    zt_snap.to_parquet(f"/tmp/w7b_zt_{tag}.parquet", index=False)
    for p in (f"/tmp/w7b_t2cols_{tag}.parquet", f"/tmp/w7b_fwdt2_{tag}.parquet", f"/tmp/w7b_zt_bsk_{tag}.npy"):
        from pathlib import Path
        Path(p).unlink(missing_ok=True)
    print(f"  [Subproc2a-intra {cutoff}] rows={len(cand):,} cols={cand.shape[1]} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1500.0, f"RSS > 1500 MB: {rss_mb()}"


def _build_kpl_features(cand: pd.DataFrame, zt_snap: pd.DataFrame, cal: list[str], cutoff: str) -> pd.DataFrame:
    """Strictly causal chronological KPL replay (2018-04-03..cutoff) + ZT leader integration."""
    d2i = {d: i for i, d in enumerate(cal)}
    kpl_by_d: dict[str, list[tuple[str, list[str]]]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ds = str(obj["date"])
            if ds > cutoff:
                continue
            plist = []
            for p in obj.get("plates", []):
                pname = str(p.get("plate", "")).strip()
                c6s = [str(s[0]).zfill(6) for s in p.get("stocks", []) if s]
                if pname and c6s:
                    plist.append((pname, c6s))
            if plist:
                kpl_by_d[ds] = plist

    # Build zt lookup by (date, code6)
    zt_lk: dict[tuple[str, str], tuple[float, int, int, int, float, float, float, int]] = {}
    mkt_amt_map = dict(zip(cand["sig_date"], cand["mkt_amt_yi"]))
    for r in zt_snap.itertuples(index=False):
        ma = max(float(mkt_amt_map.get(str(r.sig_date), 10000.0)), 100.0)
        zt_lk[(str(r.sig_date), str(r.code6))] = (
            float(r.seal_sec), int(r.streak), int(r.is_yizi), int(r.is_20cm),
            float(r.seal_to_fmv_pct), float(r.amt_yi) / ma * 1e4,
            float(r.t1_op_ret) if pd.notna(r.t1_op_ret) else np.nan, int(r.t1_is_yizi_0925),
        )

    # Replay pre-2021-01-04 dates for plate history dormancy
    plate_hist: dict[str, deque[int]] = defaultdict(deque)
    plate_last_ti: dict[str, int] = {}
    stk_hist: dict[str, deque[int]] = defaultdict(deque)
    all_kpl_dates = sorted(kpl_by_d.keys())
    pre_dates = [d for d in all_kpl_dates if d < cal[0]]
    for pi, ds in enumerate(pre_dates):
        ti_neg = pi - len(pre_dates)
        seen_s: set[str] = set()
        for pn, c6s in kpl_by_d[ds]:
            plate_last_ti[pn] = ti_neg
            plate_hist[pn].append(ti_neg)
            while plate_hist[pn] and plate_hist[pn][0] <= ti_neg - 60:
                plate_hist[pn].popleft()
            seen_s.update(c6s)
        for c6 in seen_s:
            stk_hist[c6].append(ti_neg)
            while stk_hist[c6] and stk_hist[c6][0] <= ti_neg - 20:
                stk_hist[c6].popleft()

    cand_keys = set(zip(cand["sig_date"].astype(str), cand["code6"].astype(str)))
    kpl_rec: dict[tuple[str, str], dict[str, Any]] = {}

    for ti, ds in enumerate(cal):
        plist = kpl_by_d.get(ds, [])
        seen_today: set[str] = set()
        stk_plates_today: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for pn, c6s in plist:
            last_t = plate_last_ti.get(pn, -999)
            dormant = min(120, ti - last_t) if last_t > -900 else 120
            dq = plate_hist[pn]
            while dq and dq[0] <= ti - 60:
                dq.popleft()
            f5 = sum(1 for x in dq if x >= ti - 5)
            f20 = sum(1 for x in dq if x >= ti - 20)
            f60 = len(dq)

            # Update plate state AFTER reading strictly prior (< ti) dormancy/freq!
            plate_last_ti[pn] = ti
            dq.append(ti)

            # Inspect ZT members of this plate today
            mem_rows = []
            for ord_i, c6 in enumerate(c6s, 1):
                seen_today.add(c6)
                zv = zt_lk.get((ds, c6))
                if zv is not None:
                    mem_rows.append((c6, ord_i, *zv))

            zt_cnt = len(mem_rows)
            fb_cnt = sum(1 for x in mem_rows if x[3] == 1)
            max_bd = max((x[3] for x in mem_rows), default=0)
            n20 = sum(1 for x in mem_rows if x[5] == 1)
            nyz = sum(1 for x in mem_rows if x[4] == 1)
            early_r = (sum(1 for x in mem_rows if x[2] <= 1800.0) / zt_cnt) if zt_cnt > 0 else 0.0
            tot_bps = sum(x[7] for x in mem_rows)
            cold_ign = float(min(zt_cnt, 6) * np.log1p(dormant) / (1.0 + f20 / 2.0))

            if zt_cnt > 0:
                # Sort members by seal_sec asc
                s_by_t = sorted(mem_rows, key=lambda x: (x[2], -x[6], -x[7], x[0]))
                fmv_rk = {x[0]: r for r, x in enumerate(sorted(mem_rows, key=lambda x: (-x[6], x[0])), 1)}
                amt_rk = {x[0]: r for r, x in enumerate(sorted(mem_rows, key=lambda x: (-x[7], x[0])), 1)}
                fb_rk = {x[0]: r for r, x in enumerate([x for x in s_by_t if x[3] == 1], 1)}
                for pos_t, mr in enumerate(s_by_t, 1):
                    c6 = mr[0]
                    if (ds, c6) not in cand_keys:
                        continue
                    oth_ops = [x[8] for x in s_by_t if x[0] != c6 and np.isfinite(x[8])]
                    oth_yz = sum(x[9] for x in s_by_t if x[0] != c6)
                    yz_ah = sum(1 for x in s_by_t if x[0] != c6 and x[4] == 1)
                    stk_plates_today[c6].append({
                        "pn": pn, "ord": mr[1], "cnt": len(c6s), "zt_cnt": zt_cnt, "fb_cnt": fb_cnt,
                        "max_bd": max_bd, "dormant": dormant, "f5": f5, "f20": f20, "f60": f60,
                        "early_r": early_r, "n20": n20, "nyz": nyz, "tot_bps": tot_bps, "cold_ign": cold_ign,
                        "t_rk": pos_t, "fb_rk": fb_rk.get(c6, 99), "yz_ah": yz_ah,
                        "fmv_rk": fmv_rk[c6], "amt_rk": amt_rk[c6],
                        "sole20": 1 if (mr[5] == 1 and n20 == 1) else 0,
                        "p_op": float(np.mean(oth_ops)) if oth_ops else np.nan, "p_yz": oth_yz,
                    })

        for c6, p_infos in stk_plates_today.items():
            # Best plate = highest cold_ign + zt_cnt tiebreak
            best_p = max(p_infos, key=lambda d: (d["zt_cnt"], d["cold_ign"], -d["t_rk"]))
            best_c = max(p_infos, key=lambda d: (d["cold_ign"], d["zt_cnt"]))
            dq_s = stk_hist[c6]
            while dq_s and dq_s[0] <= ti - 20:
                dq_s.popleft()
            sh5 = sum(1 for x in dq_s if x >= ti - 5)
            sh20 = len(dq_s)
            kpl_rec[(ds, c6)] = {
                "kpl_hit_today": 1, "kpl_n_plates": len(p_infos),
                "kpl_best_plate": best_p["pn"],
                "kpl_min_order": min(d["ord"] for d in p_infos),
                "kpl_best_cnt": best_p["cnt"], "kpl_best_zt_cnt": best_p["zt_cnt"], "kpl_best_fb_cnt": best_p["fb_cnt"],
                "kpl_best_max_board": best_p["max_bd"], "kpl_best_dormant": best_p["dormant"],
                "kpl_best_freq_5d": best_p["f5"], "kpl_best_freq_20d": best_p["f20"], "kpl_best_freq_60d": best_p["f60"],
                "kpl_best_early_ratio": best_p["early_r"], "kpl_best_20cm_cnt": best_p["n20"],
                "kpl_best_yizi_cnt": best_p["nyz"], "kpl_best_amt_mkt_bps": best_p["tot_bps"],
                "kpl_best_cold_ign": best_c["cold_ign"], "kpl_max_cold_dormant": best_c["dormant"],
                "intra_kpl_time_rk": min(d["t_rk"] for d in p_infos),
                "intra_kpl_fb_time_rk": min(d["fb_rk"] for d in p_infos),
                "intra_kpl_n_yizi_ahead": best_p["yz_ah"],
                "intra_kpl_seal_fmv_rk": min(d["fmv_rk"] for d in p_infos),
                "intra_kpl_amt_rk": min(d["amt_rk"] for d in p_infos),
                "intra_kpl_is_sole_20cm": max(d["sole20"] for d in p_infos),
                "t1_kpl_peer_op_mean": best_p["p_op"], "t1_kpl_peer_yizi_cnt": best_p["p_yz"],
                "kpl_stk_hit_5d": sh5, "kpl_stk_hit_20d": sh20,
            }

        for c6 in seen_today:
            dq_s = stk_hist[c6]
            while dq_s and dq_s[0] <= ti - 20:
                dq_s.popleft()
            dq_s.append(ti)

    rows = []
    for sd, c6 in zip(cand["sig_date"].astype(str), cand["code6"].astype(str)):
        r = kpl_rec.get((sd, c6))
        if r is None:
            rows.append({
                "kpl_hit_today": 0, "kpl_n_plates": 0, "kpl_best_plate": "", "kpl_min_order": 99,
                "kpl_best_cnt": 0, "kpl_best_zt_cnt": 0, "kpl_best_fb_cnt": 0, "kpl_best_max_board": 0,
                "kpl_best_dormant": 120, "kpl_best_freq_5d": 0, "kpl_best_freq_20d": 0, "kpl_best_freq_60d": 0,
                "kpl_best_early_ratio": 0.0, "kpl_best_20cm_cnt": 0, "kpl_best_yizi_cnt": 0,
                "kpl_best_amt_mkt_bps": 0.0, "kpl_best_cold_ign": 0.0, "kpl_max_cold_dormant": 120,
                "intra_kpl_time_rk": 99, "intra_kpl_fb_time_rk": 99, "intra_kpl_n_yizi_ahead": 0,
                "intra_kpl_seal_fmv_rk": 99, "intra_kpl_amt_rk": 99, "intra_kpl_is_sole_20cm": 0,
                "t1_kpl_peer_op_mean": np.nan, "t1_kpl_peer_yizi_cnt": 0, "kpl_stk_hit_5d": 0, "kpl_stk_hit_20d": 0,
            })
        else:
            rows.append(r)
    kdf = pd.DataFrame(rows, index=cand.index)
    kdf["t1_op_vs_kpl_peer"] = (cand["t1_op_ret"] - kdf["t1_kpl_peer_op_mean"]).astype(np.float32)
    return kdf


def _build_policy_features(cand: pd.DataFrame, cal: list[str], cutoff: str) -> pd.DataFrame:
    """Strictly causal <= cutoff Policy Super-Amplifier features (W1B + PB + SW1/SW2/KPL match)."""
    w1b_cols = [
        "date", "v3_score_eod", "S1_EOD_ge60_w", "w1b_v3_max5_eod_or_live", "pos_cluster_causal_10d",
        "llm_is_rescue_1d", "llm_is_rescue_5d", "llm_is_strong_rescue_5d", "llm_is_hard_action_rescue_5d",
        "llm_is_top_auth_rescue_5d", "llm_is_state_min_rescue_5d", "llm_is_scio_or_politburo_5d",
        "llm_is_crackdown_5d", "llm_rescue_wt_5d",
        "llm_sc_market_rescue_signal_5d", "llm_sc_liquidity_long_term_capital_5d",
        "llm_sc_tech_innovation_support_5d", "llm_sc_tech_innovation_support_10d",
        "llm_sc_ma_restructuring_support_5d", "llm_sc_ma_restructuring_support_10d",
        "llm_sc_dividend_buyback_push_5d", "llm_sc_brokerage_investment_bank_5d",
        "llm_ns_semi_ai_tech_5d", "llm_ns_semi_ai_tech_10d",
        "llm_ns_broker_fintech_5d", "llm_ns_broker_fintech_10d",
        "llm_ns_new_energy_bio_5d", "llm_ns_new_energy_bio_10d",
        "llm_ns_soe_div_bank_5d", "llm_ns_soe_div_bank_10d",
        "llm_ns_ma_restruct_5d", "llm_ns_ma_restruct_10d",
        "llm_ns_cons_re_5d", "llm_ns_cons_re_10d",
        "llm_ns_micro_neg_5d",
    ]
    w1b = pd.read_parquet(W1B_PQ, columns=w1b_cols)
    w1b = w1b[w1b["date"].astype(str) <= cutoff].sort_values("date").drop_duplicates("date")
    pb = pd.read_parquet(PB_PQ, columns=["date", "rd029_s1_eod60_trig", "rd029_s1_eod60_win20d", "v3_eod_jump_1d", "v3_eod_max_5d"])
    pb = pb[pb["date"].astype(str) <= cutoff].sort_values("date").drop_duplicates("date")

    pol_cal = pd.DataFrame({"date": cal})
    pol_cal["dt"] = pd.to_datetime(pol_cal["date"])
    w1b["dt"] = pd.to_datetime(w1b["date"])
    pb["dt"] = pd.to_datetime(pb["date"])
    pol_cal = pd.merge_asof(pol_cal, w1b.drop(columns=["date"]), on="dt", direction="backward", tolerance=pd.Timedelta(days=6))
    pol_cal = pd.merge_asof(pol_cal, pb.drop(columns=["date"]), on="dt", direction="backward", tolerance=pd.Timedelta(days=6))
    pol_cal = pol_cal.drop(columns=["dt"]).fillna(0.0)
    # Zero out 1d-only signals on extrapolated post-1127 days (> max_w1b_date)
    max_w1b = str(w1b["date"].max())
    post_mask = pol_cal["date"].astype(str) > max_w1b
    if post_mask.any():
        for c in ("llm_is_rescue_1d", "v3_eod_jump_1d", "rd029_s1_eod60_trig"):
            pol_cal.loc[post_mask, c] = 0.0

    # Map SW2 -> SW1 strictly <= cutoff
    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[(sw["start_date"].astype(str).str[:10] <= cutoff) & sw["sw2"].notna() & sw["sw1"].notna()]
    sw2_to_sw1 = sw.sort_values("start_date").drop_duplicates("sw2", keep="last").set_index("sw2")["sw1"].to_dict()

    c_pol = cand[["sig_date", "sw2_name", "kpl_best_plate", "zt_plate", "zt_rsn_policy", "zt_rsn_ma"]].merge(
        pol_cal.rename(columns={"date": "sig_date"}), on="sig_date", how="left"
    ).fillna(0.0)

    sw2_s = c_pol["sw2_name"].astype(str)
    sw1_s = sw2_s.map(sw2_to_sw1).fillna("")
    kpl_p = c_pol["kpl_best_plate"].astype(str) + "|" + c_pol["zt_plate"].astype(str)
    is_semi = sw2_s.isin(SEMI_AI_SW2) | kpl_p.str.contains(r"算力|芯片|半导体|AI|人工智能|机器人|华为|鸿蒙|CPO|信创|量子|低空|商业航天|卫星|数据|算")
    is_brk = sw2_s.isin(BRK_SW2) | kpl_p.str.contains(r"券商|证券|金融|互金|多元金融")
    is_neb = sw2_s.isin(NEB_SW2) | kpl_p.str.contains(r"锂电|电池|固态|光伏|储能|风电|医药|创新药|医疗|新能源车|汽车|电网")
    is_soe = sw1_s.isin(SOE_SW1) | kpl_p.str.contains(r"国企改革|央企|中字头|电力|银行|一带一路")
    is_re = sw1_s.isin(RE_SW1) | kpl_p.str.contains(r"地产|房地产|消费|家电|免税|旅游|零售")
    is_ma = (c_pol["zt_rsn_ma"].to_numpy(int) == 1) | kpl_p.str.contains(r"并购|重组|化债|国企改革")

    sec_match_5d = (
        is_semi.to_numpy(float) * (c_pol["llm_ns_semi_ai_tech_5d"].to_numpy(float) + 0.5 * c_pol["llm_sc_tech_innovation_support_5d"].to_numpy(float))
        + is_brk.to_numpy(float) * (c_pol["llm_ns_broker_fintech_5d"].to_numpy(float) + 0.5 * c_pol["llm_sc_brokerage_investment_bank_5d"].to_numpy(float))
        + is_neb.to_numpy(float) * c_pol["llm_ns_new_energy_bio_5d"].to_numpy(float)
        + is_soe.to_numpy(float) * c_pol["llm_ns_soe_div_bank_5d"].to_numpy(float)
        + is_re.to_numpy(float) * c_pol["llm_ns_cons_re_5d"].to_numpy(float)
        + is_ma.astype(float) * (c_pol["llm_ns_ma_restruct_5d"].to_numpy(float) + 0.5 * c_pol["llm_sc_ma_restructuring_support_5d"].to_numpy(float))
    ).astype(np.float32)
    sec_match_10d = (
        is_semi.to_numpy(float) * (c_pol["llm_ns_semi_ai_tech_10d"].to_numpy(float) + 0.5 * c_pol["llm_sc_tech_innovation_support_10d"].to_numpy(float))
        + is_brk.to_numpy(float) * c_pol["llm_ns_broker_fintech_10d"].to_numpy(float)
        + is_neb.to_numpy(float) * c_pol["llm_ns_new_energy_bio_10d"].to_numpy(float)
        + is_soe.to_numpy(float) * c_pol["llm_ns_soe_div_bank_10d"].to_numpy(float)
        + is_re.to_numpy(float) * c_pol["llm_ns_cons_re_10d"].to_numpy(float)
        + is_ma.astype(float) * (c_pol["llm_ns_ma_restruct_10d"].to_numpy(float) + 0.5 * c_pol["llm_sc_ma_restructuring_support_10d"].to_numpy(float))
    ).astype(np.float32)

    out = pd.DataFrame({
        "pol_v3_eod": c_pol["v3_score_eod"].to_numpy(np.float32),
        "pol_v3_max5": c_pol["w1b_v3_max5_eod_or_live"].to_numpy(np.float32),
        "pol_v3_jump1d": c_pol["v3_eod_jump_1d"].to_numpy(np.float32),
        "pol_s1_ge60_win": c_pol["S1_EOD_ge60_w"].to_numpy(np.float32),
        "pol_rd029_win20d": c_pol["rd029_s1_eod60_win20d"].to_numpy(np.float32),
        "pol_pos_cluster10d": c_pol["pos_cluster_causal_10d"].to_numpy(np.float32),
        "pol_llm_rescue_5d": c_pol["llm_is_rescue_5d"].to_numpy(np.float32),
        "pol_llm_strong_5d": c_pol["llm_is_strong_rescue_5d"].to_numpy(np.float32),
        "pol_llm_hard_5d": c_pol["llm_is_hard_action_rescue_5d"].to_numpy(np.float32),
        "pol_llm_top_auth_5d": c_pol["llm_is_top_auth_rescue_5d"].to_numpy(np.float32),
        "pol_llm_state_min_5d": c_pol["llm_is_state_min_rescue_5d"].to_numpy(np.float32),
        "pol_llm_scio_pb_5d": c_pol["llm_is_scio_or_politburo_5d"].to_numpy(np.float32),
        "pol_llm_tech_innov_5d": c_pol["llm_sc_tech_innovation_support_5d"].to_numpy(np.float32),
        "pol_llm_ma_restruct_5d": c_pol["llm_sc_ma_restructuring_support_5d"].to_numpy(np.float32),
        "pol_llm_liq_5d": c_pol["llm_sc_liquidity_long_term_capital_5d"].to_numpy(np.float32),
        "pol_llm_crackdown_5d": c_pol["llm_is_crackdown_5d"].to_numpy(np.float32),
        "pol_llm_micro_neg_5d": c_pol["llm_ns_micro_neg_5d"].to_numpy(np.float32),
        "pol_sec_match_5d": sec_match_5d,
        "pol_sec_match_10d": sec_match_10d,
    }, index=cand.index)
    out["pol_macro_amp"] = (
        np.clip(out["pol_v3_max5"] / 60.0, 0.0, 1.5)
        + np.clip(out["pol_llm_state_min_5d"] + out["pol_llm_top_auth_5d"], 0.0, 3.0) * 0.6
        + np.clip(out["pol_llm_tech_innov_5d"] + out["pol_llm_ma_restruct_5d"], 0.0, 5.0) * 0.25
        + out["pol_s1_ge60_win"] * 0.8
    ).astype(np.float32)
    out["pol_super_amp"] = (
        out["pol_sec_match_5d"] * 1.2 + out["pol_macro_amp"] * 0.8 + cand["zt_rsn_policy"].to_numpy(np.float32) * 1.5
    ).astype(np.float32)
    return out


def run_subproc2b_kpl_policy_aux(cand_in: pd.DataFrame, zt_snap: pd.DataFrame, cal_df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    cal = cal_df["date"].astype(str).tolist()
    cal_arr = np.array(cal, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal)}
    req_c6 = set(cand_in["code6"].astype(str).unique())

    cand = cand_in.copy()
    cand["_row_id"] = np.arange(len(cand), dtype=np.int32)
    mkt_a = np.maximum(cand["mkt_amt_yi"].to_numpy(np.float32), 100.0)
    rfmv = np.maximum(cand["real_free_mcap_yi"].fillna(cand["float_mv_yi"]).to_numpy(np.float32), 5.0)
    amt_t = np.maximum(cand["amt_yi"].to_numpy(np.float32), 0.05)
    amt20 = np.maximum(cand["amt_20d_mean"].to_numpy(np.float32), 0.05)

    # Purely relative stock microstructure
    extra: dict[str, Any] = {
        "stk_amt_mkt_bps": (amt_t / mkt_a * 1e4).astype(np.float32),
        "stk_amt20_mkt_bps": (amt20 / mkt_a * 1e4).astype(np.float32),
        "stk_fmv_mkt_ratio": (cand["float_mv_yi"].to_numpy(np.float32) / mkt_a * 100.0).astype(np.float32),
        "stk_real_fmv_mkt_ratio": (rfmv / mkt_a * 100.0).astype(np.float32),
        "stk_amt_share_sub": (amt_t / np.maximum(cand["t2_bsub_amt_sh"].to_numpy(np.float32) * mkt_a, 1.0)).astype(np.float32),
        "stk_seal_to_fmv_pct": np.where(cand["seal_to_fmv_pct"].notna(), cand["seal_to_fmv_pct"].fillna(0.0), cand["seal_ratio"].fillna(0.0) * amt_t / rfmv * 100.0).astype(np.float32),
        "stk_seal_to_mkt_bps": ((cand["seal_ratio"].fillna(0.0).to_numpy(np.float32) * amt_t) / mkt_a * 1e4).astype(np.float32),
        "stk_first_seal_min": (cand["seal_sec"].to_numpy(np.float32) / 60.0).astype(np.float32),
        "stk_clean_seal": ((cand["zt_open_cnt"].fillna(0.0).to_numpy(np.float32) == 0) & (~cand["is_yizi"].to_numpy(bool))).astype(np.int8),
    }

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

    # Toxic notices strict < T+1 / T+2 09:25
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
    pa.default_memory_pool().release_unused()
    gc.collect()

    # T+1 margin for Mode B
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

    # IR QA, Community, Broker Reports (strictly < sig_date!), Industry Reports (< sig_date!)
    c_dates = cand["sig_date"].to_numpy()
    con_ir = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, trade_date_avail FROM ir_qa WHERE trade_date_avail <= ?", con_ir, params=(cutoff,))
    con_ir.close()
    ir_df["code6"] = ir_df["sec_code"].astype(str).str[:6].str.zfill(6)
    ir_cnt = _attach_ev_counts(c_dates, c_codes, {c6: g["trade_date_avail"].astype(str).str[:10].to_numpy() for c6, g in ir_df.groupby("code6")}, cal_arr, d2i, (5, 20, 60), "ir_qa")
    extra.update(ir_cnt)
    extra["ir_qa_surge"] = (ir_cnt["ir_qa_5d"].astype(np.float32) * 12.0 / np.maximum(ir_cnt["ir_qa_60d"].astype(np.float32), 1.0)).astype(np.float32)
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

    # Broker reports (strictly < sig_date, NO earnings/valuation cols!)
    br_df = pd.read_parquet(BROKER_PQ, columns=["publish_date", "code", "is_first_coverage"], filters=[("publish_date", "<=", cutoff)])
    br_df["code6"] = br_df["code"].astype(str).str[:6].str.zfill(6)
    br_df = br_df[br_df["code6"].isin(req_c6)]
    br_cnt = _attach_ev_counts(c_dates, c_codes, {c6: g["publish_date"].astype(str).str[:10].to_numpy() for c6, g in br_df.groupby("code6")}, cal_arr, d2i, (5, 20, 60), "stk_rep", strict_lt=True)
    extra.update(br_cnt)
    br_fc = br_df[br_df["is_first_coverage"].fillna(False).to_numpy(bool)]
    extra["stk_first_cov_20d"] = _attach_ev_counts(c_dates, c_codes, {c6: g["publish_date"].astype(str).str[:10].to_numpy() for c6, g in br_fc.groupby("code6")}, cal_arr, d2i, (20,), "fc", strict_lt=True)["fc_20d"]
    del br_df, br_fc
    pa.default_memory_pool().release_unused()

    # Industry reports (strictly < sig_date matched by sw2_name)
    ir_rep = pd.read_parquet(IND_REP_PQ, columns=["publish_date", "industry_name"], filters=[("publish_date", "<=", cutoff)])
    c_sw2 = cand["sw2_name"].astype(str).to_numpy()
    ind_cnt = _attach_ev_counts(c_dates, c_sw2, {nm: g["publish_date"].astype(str).str[:10].to_numpy() for nm, g in ir_rep.groupby("industry_name")}, cal_arr, d2i, (5, 20), "ind_rep", strict_lt=True)
    extra.update(ind_cnt)
    extra["ind_rep_surge_5v20"] = (ind_cnt["ind_rep_5d"].astype(np.float32) * 4.0 / np.maximum(ind_cnt["ind_rep_20d"].astype(np.float32), 1.0)).astype(np.float32)
    del ir_rep
    pa.default_memory_pool().release_unused()

    # Emerging Business PIT (strictly pit_avail_date <= sig_date)
    biz = pd.read_parquet(BIZ_PQ, columns=["pit_avail_date", "code", "item_name", "is_emerging_year_add"], filters=[("pit_avail_date", "<=", cutoff)])
    biz["code6"] = biz["code"].astype(str).str[:6].str.zfill(6)
    biz = biz[biz["code6"].isin(req_c6)].sort_values(["code6", "pit_avail_date"])
    biz_em = biz[biz["is_emerging_year_add"].fillna(False).to_numpy(bool)]
    em_dates: dict[str, str] = biz_em.groupby("code6")["pit_avail_date"].min().astype(str).to_dict()
    biz_items: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in biz.itertuples(index=False):
        biz_items[str(r.code6)].append((str(r.pit_avail_date)[:10], str(r.item_name or "")))
    extra["biz_is_emerging"] = np.array([1 if (c in em_dates and em_dates[c] <= str(d)) else 0 for c, d in zip(c_codes, c_dates)], dtype=np.int8)
    del biz, biz_em
    pa.default_memory_pool().release_unused()
    gc.collect()

    cand = pd.concat([cand, pd.DataFrame(extra, index=cand.index)], axis=1)

    # Industry Heat & Regime (<= cutoff, causal backward fill <=6d for final 3 days after 11/27)
    ih_cols = ["trade_date", "theme_layer", "theme_id", "flash_share_5d", "surge_ratio_5d_vs_60d", "heat_z_60d", "mainline_20d_z120", "top3_streak_days", "top5_days_in_20d", "ir_surge_z_60d", "flash_x_ir_resonance", "broker_report_share_z_60d", "inst_ind_lead_z", "retail_lag_z", "inst_lead_minus_retail_lag", "early_inst_golden_flag", "sw2_ew_ret_5d"]
    ih = pd.read_parquet(IH_PQ, columns=ih_cols, filters=[("trade_date", "<=", cutoff)])
    ih_sub = ih[ih["theme_layer"] == "SUB_THEME"].drop(columns=["theme_layer"]).rename(columns={"trade_date": "sig_date", "theme_id": "best_sub_id", **{c: f"ih_{c}" for c in ih_cols if c not in ("trade_date", "theme_layer", "theme_id")}})
    max_ih = str(ih_sub["sig_date"].max())
    if cal[-1] > max_ih:
        extra_dts = [d for d in cal if d > max_ih]
        last_slice = ih_sub[ih_sub["sig_date"] == max_ih]
        ih_sub = pd.concat([ih_sub] + [last_slice.assign(sig_date=ed) for ed in extra_dts], ignore_index=True)
    cand = cand.merge(ih_sub, on=["sig_date", "best_sub_id"], how="left").sort_values("_row_id").reset_index(drop=True)
    for c in ih_sub.columns:
        if c not in ("sig_date", "best_sub_id"):
            cand[c] = cand[c].fillna(0.0).astype(np.float32)
    del ih, ih_sub

    rg_cols = ["trade_date", "heat_hhi_5d", "heat_hhi_20d", "top3_jaccard_5d", "leader_turnover_20d", "n_surging_themes_z15", "top1_streak_days"]
    rg = pd.read_parquet(REGIME_PQ, columns=rg_cols, filters=[("trade_date", "<=", cutoff)]).rename(columns={"trade_date": "sig_date", **{c: f"reg_{c}" for c in rg_cols if c != "trade_date"}})
    rg["dt"] = pd.to_datetime(rg["sig_date"])
    c_rg = pd.DataFrame({"sig_date": cal, "dt": pd.to_datetime(cal)})
    c_rg = pd.merge_asof(c_rg, rg.drop(columns=["sig_date"]).sort_values("dt"), on="dt", direction="backward", tolerance=pd.Timedelta(days=6)).drop(columns=["dt"]).fillna(0.0)
    cand = cand.merge(c_rg, on="sig_date", how="left").sort_values("_row_id").reset_index(drop=True)
    for c in c_rg.columns:
        if c != "sig_date":
            cand[c] = cand[c].fillna(0.0).astype(np.float32)

    # KPL Dynamic Plates + Policy Super-Amplifier
    kdf = _build_kpl_features(cand, zt_snap, cal, cutoff)
    cand = pd.concat([cand, kdf], axis=1)

    # Emerging business text match with KPL / ZT / SUB_THEME
    sub_arr = cand["best_sub_id"].astype(str).to_numpy()
    kpl_arr = cand["kpl_best_plate"].astype(str).to_numpy()
    ztp_arr = cand["zt_plate"].astype(str).to_numpy()
    biz_match = np.zeros(len(cand), dtype=np.int8)
    for ri in range(len(cand)):
        c6, sd = str(c_codes[ri]), str(c_dates[ri])
        items = [it for dt_b, it in biz_items.get(c6, []) if dt_b <= sd and len(it) >= 2 and it != "其他"]
        if not items:
            continue
        th_txt = f"{sub_arr[ri]} {kpl_arr[ri]} {ztp_arr[ri]}"
        if any((len(it) >= 2 and it[:2] in th_txt) for it in items):
            biz_match[ri] = 1
    cand["biz_matches_theme"] = biz_match

    pdf = _build_policy_features(cand, cal, cutoff)
    cand = pd.concat([cand, pdf], axis=1).drop(columns=["_row_id"])

    # High-order Theme + Dominance + Policy interactions
    ix = {
        "ix_cold_x_leader": (cand["t2_bsub_cold_ign"] * (cand["intra_sub_fb_time_rk"] <= 2).astype(np.float32)).astype(np.float32),
        "ix_kpl_cold_x_leader": (cand["kpl_best_cold_ign"] * (cand["intra_kpl_fb_time_rk"] <= 2).astype(np.float32)).astype(np.float32),
        "ix_cold_x_lowpos60": (np.maximum(cand["t2_bsub_cold_ign"], cand["kpl_best_cold_ign"]) * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_pol_x_cold": (cand["pol_super_amp"] * np.log1p(np.maximum(cand["t2_bsub_cold_ign"], cand["kpl_best_cold_ign"]))).astype(np.float32),
        "ix_pol_x_t4": (cand["pol_super_amp"] * np.maximum(cand["t2_bsub_t4_nb"] - 45.0, 0.0) / 20.0).astype(np.float32),
        "ix_pol_x_leader": (cand["pol_super_amp"] * (cand["intra_sub_fb_time_rk"] == 1).astype(np.float32)).astype(np.float32),
        "ix_t4_nobrk": (cand["t2_dual_t4_nb"] * (1.0 - cand["t2_any_brk"])).astype(np.float32),
        "ix_bcn_mkt_x_lowpos60": (cand["t2_bcn_rel_mkt_2d_max"] * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_sp_x_lowpos60": (cand["t2_bsub_sp2"] * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_q12_x_clean_seal": (cand["t2_any_q1q2_nobrk"] * cand["stk_clean_seal"]).astype(np.float32),
        "ix_q12_x_lowlasa": (cand["t2_any_q1q2_nobrk"] * (1.0 - cand["lhb_lasa_buy_pct"].fillna(0.0) / 100.0)).astype(np.float32),
        "ix_scis_x_lowpos": (cand["t2_scis_t4"] * (1.0 - cand["prev_pos_60d_box"])).astype(np.float32),
        "ix_rel_lag_10d": (cand["t2_bsub_rel_10d"] - cand["ret_10d_ex_t0"]).astype(np.float32),
    }
    cand = pd.concat([cand, pd.DataFrame(ix, index=cand.index)], axis=1)
    keep_new = [c for c in cand.columns if c not in cand_in.columns or c in ("t1_buyable_open", "t2_buyable_open")]
    out_df = cand[keep_new]
    print(f"  [Subproc2b {cutoff}] rows={len(out_df):,} new_cols={out_df.shape[1]} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1500.0, f"RSS > 1500 MB: {rss_mb()}"
    return out_df
