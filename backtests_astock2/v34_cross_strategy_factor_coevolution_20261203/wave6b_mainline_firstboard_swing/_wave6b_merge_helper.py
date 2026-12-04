#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_merge_helper.py — Dynamic w3b_px_hub extension & W6B <-> V3.4 P1 merge harness."""
from __future__ import annotations

import gc, json, gzip, pickle, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _wave6b_common import COEV_DIR, STOCK_PQ, rss_mb

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"
W5_CACHE = W5_DIR / "_cache"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"

for _p in (str(W5_DIR), str(W4A_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
import w5_sim_engine as sim_e  # noqa: E402
import w5_r8_r9_synthesis_and_lock as r89  # noqa: E402
import w5_r10_vault_unbox_and_audit as r10_w5  # noqa: E402
import wave2b_engine as w2be  # noqa: E402


def _patch_w6b_exit(ext_zt: bool = True) -> None:
    if getattr(sim_e, "_w6b_patched", False):
        sim_e._w6b_ext_zt = ext_zt
        return
    orig_fn = sim_e.eval_w5_t2_exit

    def _wrapped(pos, t, hub, siphon, slim_ctx, exit_cfg):
        if pos.get("strat") == "W6B":
            m = pos["m"]
            age = t - pos["ent_t"] + 1
            hb = pos["H_base"]
            is_zt = bool(hub["is_zt"][t, m])
            if getattr(sim_e, "_w6b_ext_zt", True):
                trig = (age >= hb) and ((not is_zt) or (age >= hb + 5))
            else:
                trig = age >= hb
            return trig, f"FIXED_H{hb}" if trig else ""
        return orig_fn(pos, t, hub, siphon, slim_ctx, exit_cfg)

    sim_e.eval_w5_t2_exit = _wrapped
    sim_e._w6b_orig_exit = orig_fn
    sim_e._w6b_ext_zt = ext_zt
    sim_e._w6b_patched = True


def extend_hub_for_tickers(hub: dict[str, Any], req_tickers: list[str]) -> dict[str, Any]:
    """Append missing Wave 6B signal tickers to hub without touching indices 0..M-1."""
    missing = sorted({str(t) for t in req_tickers if str(t) not in hub["t2m"]})
    if not missing:
        return hub
    dates = hub["dates"]
    T, M0 = int(hub["T"]), int(hub["M"])
    K = len(missing)
    d2i = hub["d2i"]
    m_map = {tk: i for i, tk in enumerate(missing)}

    ht = np.zeros((T, K), dtype=bool)
    ao = np.full((T, K), np.nan, dtype=np.float32)
    ah = np.full((T, K), np.nan, dtype=np.float32)
    al = np.full((T, K), np.nan, dtype=np.float32)
    ac_ff = np.full((T, K), np.nan, dtype=np.float32)
    amt = np.zeros((T, K), dtype=np.float32)
    turn = np.zeros((T, K), dtype=np.float32)
    is_st = np.zeros((T, K), dtype=bool)
    is_zt = np.zeros((T, K), dtype=bool)
    is_dt = np.zeros((T, K), dtype=bool)
    is_ldt = np.zeros((T, K), dtype=bool)
    cl_r = np.full((T, K), np.nan, dtype=np.float32)
    hi_r = np.full((T, K), np.nan, dtype=np.float32)
    lo_r = np.full((T, K), np.nan, dtype=np.float32)
    qfq_m = np.ones((T, K), dtype=np.float32)

    miss_c6 = {tk[:6]: i for i, tk in enumerate(missing)}
    cols = ["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "amt_yi", "turn_pct", "is_st", "is_zt", "is_dt"]
    c6_set = set(miss_c6)
    pc_r = np.full((T, K), np.nan, dtype=np.float32)
    for bi, batch in enumerate(pq.ParquetFile(STOCK_PQ).iter_batches(batch_size=150_000, columns=cols)):
        b = batch.to_pandas()
        del batch
        b = b[b["code6"].isin(c6_set)]
        if b.empty:
            continue
        ti = b["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(miss_c6).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        ti, jj = ti[ok], jj[ok]
        b = b.loc[ok]
        qfq = np.where(b["qfq_factor"].to_numpy(np.float32) > 0, b["qfq_factor"].to_numpy(np.float32), 1.0)
        op, hi, lo, cl, pc = b["open"].to_numpy(np.float32), b["high"].to_numpy(np.float32), b["low"].to_numpy(np.float32), b["close"].to_numpy(np.float32), b["pre_close"].to_numpy(np.float32)
        ac = b["adj_close"].to_numpy(np.float32)
        ok_p = np.isfinite(op) & (op > 0) & np.isfinite(cl) & (cl > 0) & np.isfinite(ac) & (ac > 0)
        ht[ti[ok_p], jj[ok_p]] = True
        ao[ti, jj], ah[ti, jj], al[ti, jj] = op / qfq, hi / qfq, lo / qfq
        ac_ff[ti, jj] = ac
        cl_r[ti, jj], hi_r[ti, jj], lo_r[ti, jj], pc_r[ti, jj], qfq_m[ti, jj] = cl, hi, lo, pc, qfq
        amt[ti, jj] = np.nan_to_num(b["amt_yi"].to_numpy(np.float32), 0.0) * 1e8
        turn[ti, jj] = np.nan_to_num(b["turn_pct"].to_numpy(np.float32), 0.0)
        is_st[ti, jj] = b["is_st"].fillna(False).to_numpy(bool)
        is_zt[ti, jj] = b["is_zt"].fillna(False).to_numpy(bool)
        is_dt[ti, jj] = b["is_dt"].fillna(False).to_numpy(bool)
        if bi % 10 == 9:
            pa.default_memory_pool().release_unused()
    pa.default_memory_pool().release_unused()

    for m in range(K):
        last = np.nan
        for t in range(T):
            v = ac_ff[t, m]
            if np.isfinite(v) and v > 0:
                last = v
            elif np.isfinite(last):
                ac_ff[t, m] = last
    pac = np.vstack([np.full((1, K), np.nan, dtype=np.float32), ac_ff[:-1]])
    bid = np.array([3 if t[:3] in ("688", "689") else (2 if t[:3] in ("300", "301") else 1) for t in missing], dtype=np.int8)
    is20_m = (bid[None, :] == 3) | ((bid[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    lim_e = np.where(is_st, np.where((~is20_m) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is20_m, 0.20, 0.10)), np.where(is20_m, 0.20, 0.10)).astype(np.float32)
    is_ldt = is_dt & (hi_r <= np.round(pc_r * (1.0 - lim_e) + 1e-9, 2) + 0.005)
    op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    one_dt = ht & (np.abs(hi_r - lo_r) <= np.maximum(hi_r * 1e-4, 1e-4)) & (op_ret <= -lim_e + 0.0025)
    one_zt = ht & (np.abs(hi_r - lo_r) <= np.maximum(hi_r * 1e-4, 1e-4)) & (op_ret >= lim_e - 0.0025)
    sell_o = ht & (~one_dt) & (op_ret > -lim_e + 0.0025) & np.isfinite(ao) & (ao > 0)
    buy_o = ht & (~is_st) & (~one_zt) & (op_ret < lim_e - 0.0025) & np.isfinite(ao) & (ao > 0)

    ext = dict(hub)
    ext["M"] = M0 + K
    ext["t2m"] = {**hub["t2m"], **{tk: M0 + i for i, tk in enumerate(missing)}}
    ext["c2m"] = {**hub["c2m"], **{tk[:6]: M0 + i for i, tk in enumerate(missing)}}
    ext["tickers"] = np.concatenate([hub["tickers"], np.array(missing, dtype=hub["tickers"].dtype)])
    ext["codes"] = np.concatenate([hub["codes"], np.array([t[:6] for t in missing], dtype=hub["codes"].dtype)])
    ext["board_id"] = np.concatenate([hub["board_id"], bid])
    ext["last_idx"] = np.concatenate([hub["last_idx"], np.array([int(np.flatnonzero(ht[:, m])[-1]) if ht[:, m].any() else -1 for m in range(K)], dtype=np.int32)])

    def _hs(name, arr):
        ext[name] = np.hstack([hub[name], arr])

    _hs("is_20_mat", is20_m); _hs("ht", ht); _hs("ao", ao); _hs("ah", ah); _hs("al", al)
    _hs("ac_ff", ac_ff); _hs("pac", pac); _hs("amt", amt); _hs("turn", turn)
    _hs("sw2", np.full((T, K), -1, dtype=np.int16)); _hs("is_st", is_st)
    _hs("buyable_v3", buy_o); _hs("sellable_open_v3", sell_o); _hs("zt_px_adj", pac * (1.0 + lim_e))
    _hs("is_zt", is_zt); _hs("is_dt", is_dt); _hs("is_locked_dt", is_ldt)
    _hs("buyable_open_e", buy_o); _hs("sellable_open_e", sell_o)
    _hs("sellable_close_strict", ht & (~is_dt) & np.isfinite(ac_ff))
    _hs("sellable_close_nonldt", ht & (~is_ldt) & np.isfinite(ac_ff))
    print(f"  [hub extended] +{K} missing W6B tickers (M={ext['M']}, RSS={rss_mb()} MB)", flush=True)
    return ext


def build_w6b_swing_queue(df_pool: pd.DataFrame, outcomes: pd.DataFrame, hub: dict[str, Any], sc_col: str, min_thr: float = 55.0) -> dict[int, list[dict[str, Any]]]:
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    ok = outcomes["ok"].to_numpy(bool) & (pd.to_numeric(df_pool[sc_col], errors="coerce").to_numpy(float) >= min_thr)
    rows = []
    for idx in np.flatnonzero(ok):
        sd = str(df_pool["sig_date"].iloc[idx])
        ed = str(df_pool["t2_date"].iloc[idx])
        sig_t, ent_t = d2i.get(sd, -1), d2i.get(ed, -1)
        tk = str(df_pool["ticker"].iloc[idx])
        m = t2m.get(tk, -1)
        if sig_t < 0 or ent_t < 0 or ent_t >= T - 1 or m < 0:
            continue
        rows.append({
            "ent_t": ent_t, "sig_t": sig_t, "m": m, "code": str(df_pool["code6"].iloc[idx]).zfill(6),
            "ticker": tk, "score": float(df_pool[sc_col].iloc[idx]), "tie": float(df_pool[sc_col].iloc[idx]),
            "buy_mode": "OPEN", "p_in": float(outcomes["p_in"].iloc[idx]),
            "name": str(df_pool["name"].iloc[idx]), "sw2": str(df_pool["best_sub_id"].iloc[idx]),
            "gap_pct": round(float(df_pool["t2_op_ret"].iloc[idx]) * 100.0, 2) if pd.notna(df_pool["t2_op_ret"].iloc[idx]) else 0.0,
            "d1_amt_yi": float(df_pool["amt_yi"].iloc[idx]), "is_20": bool(int(df_pool["is_20cm"].iloc[idx]) == 1),
        })
    sub = pd.DataFrame(rows).sort_values(["ent_t", "score", "code"], ascending=[True, False, True], kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    for et, grp in sub.groupby("ent_t", sort=False):
        q[int(et)] = [{**r._asdict(), "rank": rk} for rk, r in enumerate(grp.itertuples(index=False), 1)]
    return q
