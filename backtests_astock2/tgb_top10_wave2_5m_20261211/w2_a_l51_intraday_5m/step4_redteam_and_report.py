#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_redteam_and_report.py — Phase 6-8 Red-Team (50x Joint Perturb, 2024-12-31 Trunc, 5-Trade Raw Spot-Check) & Summary."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_a_l51_intraday_5m"
sys.path.insert(0, str(L50_DIR))
sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
from l50_px_builder import _round2, calc_fee_rates  # noqa: E402
import step0_build_5m_hub as s0  # noqa: E402
import w2a_eval_lib as lib  # noqa: E402

END_DATE = "2026-12-02"


def run_50x_joint_perturb(
    df: pd.DataFrame, sp_base: dict[str, Any], px: dict[str, Any],
    bars_dict: dict[tuple[str, str], dict[str, np.ndarray]],
    cand_ref_df: pd.DataFrame, p5_ref_mults: dict[str, list[float]],
) -> pd.DataFrame:
    """50x +-10% joint perturbation of L5.1 (1.5, 1.8) + intraday 5m thresholds vs L5.1 baseline."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, END_DATE, side="right")) - 1

    # Precompute L5_CORE_CLEAN base & prev_avm on df
    ord_i = np.lexsort((df["date"].astype(str).to_numpy(), df["code6"].astype(str).to_numpy()))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(len(df))
    cs = df["code6"].astype(str).to_numpy()[ord_i]
    avm = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    prev_avm = np.where(np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1])), np.roll(avm[ord_i], 1), np.nan)[inv_i]

    sc_l5 = sp_base["sc_l5"]
    br = sp_base["br"]
    tr = sp_base["tr"]
    hd = sp_base["hd"]
    tie = sp_base["tie"]
    veto = np.zeros(len(df), dtype=bool) if sp_base["veto"] is None else np.asarray(sp_base["veto"], dtype=bool)
    l5p = sc_l5 >= 95.0
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    ds = df["date"].astype(str).to_numpy()
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    m_924 = (ds >= ref.CUTOFF_924_LO) & (ds <= ref.CUTOFF_924_HI)
    m_cand_pool = l5p & (~veto) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5)
    pool_idx = np.flatnonzero(m_cand_pool)

    # Map row_idx -> 5m metadata from cand_ref_df + any L5_CORE rows vetoed by C6 (for +-10% L5.1 perturbation)
    meta_map = cand_ref_df.set_index("row_idx")[["ent_date", "code6", "j", "hd", "sig_ti", "ent_ti", "raw_pre_close", "limit_up_raw", "qr_px", "gap_pct", "in_924"]].to_dict("index")
    extra_idx = [int(r) for r in pool_idx if int(r) not in meta_map]
    if extra_idx:
        ex_dates = sorted({str(dates[int(ent_ti[r])]) for r in extra_idx})
        ex_c6 = sorted({str(df["code6"].iat[r]).zfill(6) for r in extra_idx})
        sfc_ex = pd.read_parquet(
            DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
            columns=["date", "code6", "open", "pre_close", "qfq_factor", "is_st"],
            filters=[("date", "in", ex_dates), ("code6", "in", ex_c6)],
        )
        sfc_ex["date"] = pd.to_datetime(sfc_ex["date"]).dt.strftime("%Y-%m-%d")
        sfc_ex["code6"] = sfc_ex["code6"].astype(str).str.zfill(6)
        sfc_ex = sfc_ex.drop_duplicates(["date", "code6"]).set_index(["date", "code6"])
        b1_ex = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet")
        b2_ex = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet")
        b_ex = pd.concat([b1_ex, b2_ex], ignore_index=True)
        b_ex["c6"] = b_ex["c6"].astype(str).str.zfill(6)
        b_ex["date"] = b_ex["date"].astype(str).str[:10]
        b_ex = b_ex[b_ex["date"].isin(ex_dates) & b_ex["c6"].isin(ex_c6)].drop_duplicates(["date", "c6", "hhmm_int"]).sort_values(["date", "c6", "hhmm_int"])
        for (dk, ck), grp in b_ex.groupby(["date", "c6"], sort=False):
            if (str(dk), str(ck)) not in bars_dict and len(grp) == 48:
                vl = grp["volume"].to_numpy(np.float64)
                am = grp["amount"].to_numpy(np.float64)
                cl = grp["close"].to_numpy(np.float64)
                bars_dict[(str(dk), str(ck))] = {
                    "open": grp["open"].to_numpy(np.float64), "high": grp["high"].to_numpy(np.float64),
                    "low": grp["low"].to_numpy(np.float64), "close": cl, "volume": vl, "amount": am,
                    "vwap": np.where(np.cumsum(vl) > 0, np.cumsum(am) / np.maximum(np.cumsum(vl), 1e-9), cl),
                }
        for r in extra_idx:
            et = int(ent_ti[r])
            ed, c6 = str(dates[et]), str(df["code6"].iat[r]).zfill(6)
            jv = int(df["j"].iat[r])
            sr = sfc_ex.loc[(ed, c6)]
            rop, rpre = float(sr["open"]), float(sr["pre_close"])
            px_ao = float(px["ao"][et, jv])
            qr = px_ao / rop if (rop > 0 and np.isfinite(px_ao)) else (1.0 / float(sr["qfq_factor"]))
            lim = 0.05 if bool(sr["is_st"]) else (0.20 if int(df["is_20cm"].iat[r]) == 1 else 0.10)
            meta_map[r] = {
                "ent_date": ed, "code6": c6, "j": jv, "hd": int(hd[r]), "sig_ti": int(sig_ti[r]), "ent_ti": et,
                "raw_pre_close": rpre, "limit_up_raw": float(_round2(np.array([rpre * (1.0 + lim)]))[0]),
                "qr_px": qr, "gap_pct": float(gap[r]), "in_924": False,
            }

    idx935, idx1040, idx1445 = lib.HHMM_TO_IDX[935], lib.HHMM_TO_IDX[1040], lib.HHMM_TO_IDX[1445]
    c6_v = df["code6"].astype(str).to_numpy()
    cb30, cs30 = calc_fee_rates(30.0)

    specs = ["T1_0935_RED2GRN_FB", "T1_0935_VWAP_SKIP", "T2_SCAN1040_VWAP_FB", "M1_T5_1040_VWAP_VOL_FB", "M3_T3_0935_GAP0_STR_FB"]
    rng = np.random.default_rng(20261211)
    records: list[dict[str, Any]] = []

    for seed_i in range(50):
        u_prev = 1.5 * rng.uniform(0.9, 1.1)
        u_avm = 1.8 * rng.uniform(0.9, 1.1)
        u_ret_vw = -0.025 * rng.uniform(0.9, 1.1)
        u_ret_r2g = 0.0 + rng.uniform(-0.003, 0.003)
        u_vw_buf = rng.uniform(-0.002, 0.002)
        u_vol_m = 1.2 * rng.uniform(0.9, 1.1)
        u_m3_ret = -0.01 * rng.uniform(0.9, 1.1)
        u_m3_gap = rng.uniform(-0.3, 0.3)

        c6_m = (br != "POL") & (prev_avm < u_prev) & (avm >= u_avm)
        ok_rows = pool_idx[~c6_m[pool_idx]]
        order = np.lexsort((c6_v[ok_rows], -np.nan_to_num(tie[ok_rows], nan=0.0), -sc_l5[ok_rows], -tr[ok_rows], ent_ti[ok_rows]))
        sorted_rows = ok_rows[order]
        day_pools: dict[int, list[dict[str, Any]]] = {}
        for r_idx in sorted_rows:
            d_m = dict(meta_map[int(r_idx)])
            d_m["row_idx"] = int(r_idx)
            day_pools.setdefault(int(d_m["ent_ti"]), []).append(d_m)

        # Quick EW / 2Slot / Act1S evaluation per spec (30bps)
        for sp_nm in specs:
            traces30: dict[int, tuple[int, np.ndarray, float, int]] = {}
            day_r30: list[list[float]] = [[] for _ in range(i1_cut + 1)]
            busy, held_j = [-1, -1], [-1, -1]
            s2_dr = np.zeros((2, i1_cut + 1), dtype=np.float64)
            s2_act = np.zeros((2, i1_cut + 1), dtype=bool)
            s2_tr = []
            ew_tr = []

            def _pick_p(cands: list[dict[str, Any]]) -> tuple[dict[str, Any], float] | None:
                if sp_nm in ("T1_0935_RED2GRN_FB", "T1_0935_VWAP_SKIP", "T2_SCAN1040_VWAP_FB"):
                    c0 = cands[0]
                    b0 = bars_dict.get((c0["ent_date"], c0["code6"]))
                    if b0 is None:
                        return c0, float(px["ao"][int(c0["ent_ti"]), int(c0["j"])])
                    op0, cl0, vw0 = float(b0["open"][0]), float(b0["close"][0]), float(b0["vwap"][0])
                    if sp_nm == "T1_0935_RED2GRN_FB":
                        if (cl0 >= op0) and (cl0 / float(c0["raw_pre_close"]) - 1.0 > u_ret_r2g):
                            ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, idx935, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                            if ok: return c0, pq
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, idx1445, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                        return (c0, pq) if ok else None
                    elif sp_nm == "T1_0935_VWAP_SKIP":
                        if (cl0 > vw0 * (1.0 + u_vw_buf)) and (cl0 / float(c0["raw_pre_close"]) - 1.0 > u_ret_vw):
                            ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, idx935, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                            return (c0, pq) if ok else None
                        return None
                    else:
                        for t in range(1, idx1040 + 1):
                            cl, vw = float(b0["close"][t]), float(b0["vwap"][t])
                            if (cl > vw * (1.0 + u_vw_buf)) and (cl > op0) and (cl > float(b0["close"][t - 1])):
                                ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, t, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                                if ok: return c0, pq
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, idx1445, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                        return (c0, pq) if ok else None
                elif sp_nm == "M1_T5_1040_VWAP_VOL_FB":
                    if len(cands) == 1:
                        c0 = cands[0]
                        return c0, float(px["ao"][int(c0["ent_ti"]), int(c0["j"])])
                    sub = cands[:5]
                    b_list = [bars_dict.get((c["ent_date"], c["code6"])) for c in sub]
                    for t in range(0, idx1040 + 1):
                        for c, bar in zip(sub, b_list):
                            if bar is None: continue
                            opd, cl, vw = float(bar["open"][0]), float(bar["close"][t]), float(bar["vwap"][t])
                            trig = ((cl >= opd) and (cl > vw * (1.0 + u_vw_buf))) if t == 0 else ((cl > vw * (1.0 + u_vw_buf)) and (cl > opd) and (float(bar["volume"][t]) > u_vol_m * float(np.mean(bar["volume"][:t]))))
                            if trig:
                                ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, t, float(c["limit_up_raw"]), float(c["qr_px"]))
                                if ok: return c, pq
                    if b_list[0] is not None:
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(b_list[0], idx1040, float(sub[0]["limit_up_raw"]), float(sub[0]["qr_px"]))
                        if ok: return sub[0], pq
                    return None
                else:  # M3_T3_0935_GAP0_STR_FB
                    c0 = cands[0]
                    if float(c0["gap_pct"]) >= u_m3_gap:
                        return c0, float(px["ao"][int(c0["ent_ti"]), int(c0["j"])])
                    b0 = bars_dict.get((c0["ent_date"], c0["code6"]))
                    if b0 is None:
                        return c0, float(px["ao"][int(c0["ent_ti"]), int(c0["j"])])
                    op0, cl0, vw0 = float(b0["open"][0]), float(b0["close"][0]), float(b0["vwap"][0])
                    if not ((cl0 < op0) and (cl0 < vw0) and (cl0 / float(c0["raw_pre_close"]) - 1.0 < u_m3_ret)):
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, idx935, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                        if ok: return c0, pq
                    for alt in cands[1:3]:
                        ba = bars_dict.get((alt["ent_date"], alt["code6"]))
                        if ba is not None and float(ba["close"][0]) >= float(ba["open"][0]) and float(ba["close"][0]) > float(ba["vwap"][0]):
                            ok, _, pq, _ = lib.causal_fill_at_next_bar(ba, idx935, float(alt["limit_up_raw"]), float(alt["qr_px"]))
                            if ok: return alt, pq
                    ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, idx935, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                    return (c0, pq) if ok else None

            for et in sorted(day_pools):
                if et >= i1_cut or (ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI):
                    continue
                res_p = _pick_p(day_pools[et])
                if res_p is not None:
                    c_p, pq_p = res_p
                    ex_t, dr, nr = ref._trace_trade_px(px, int(c_p["j"]), et, i1_cut, int(c_p["hd"]), pq_p, cb30, cs30)
                    traces30[et] = (ex_t, dr, nr, int(c_p["sig_ti"]))
                    for si, rv in enumerate(dr):
                        if et + si <= i1_cut:
                            day_r30[et + si].append(float(rv))
                    ew_tr.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(nr)})
                free = [k for k in (0, 1) if et > busy[k]]
                if free:
                    hj = {held_j[k] for k in (0, 1) if busy[k] >= et and held_j[k] >= 0}
                    c_unh = [c for c in day_pools[et] if int(c["j"]) not in hj]
                    if c_unh:
                        res_2 = _pick_p(c_unh)
                        if res_2 is not None:
                            c2, pq2 = res_2
                            ex2, dr2, nr2 = ref._trace_trade_px(px, int(c2["j"]), et, i1_cut, int(c2["hd"]), pq2, cb30, cs30)
                            k0 = free[0]
                            dur2 = min(len(dr2), i1_cut - et + 1)
                            s2_dr[k0, et : et + dur2] = dr2[:dur2]
                            s2_act[k0, et : et + dur2] = True
                            busy[k0], held_j[k0] = int(ex2), int(c2["j"])
                            s2_tr.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex2, i1_cut)]), "ret": float(nr2)})

            p_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r30], dtype=np.float64)
            hf = np.array([1.0 if x else 0.0 for x in day_r30], dtype=np.float64)
            ew_m = ref._slice_metrics(dates[: i1_cut + 1], p_dr, hf, px["c300_c"][: i1_cut + 1], pd.DataFrame(ew_tr), "2021-01-04", END_DATE)
            s2_m = ref._slice_metrics(dates[: i1_cut + 1], np.mean(s2_dr, axis=0), np.any(s2_act, axis=0).astype(float), px["c300_c"][: i1_cut + 1], pd.DataFrame(s2_tr), "2021-01-04", END_DATE)
            a1_m = ref._replay_single_slot(traces30, dates[: i1_cut + 1], px["c300_c"][: i1_cut + 1], 0, i1_cut, 0)
            records.append({
                "Spec": sp_nm, "seed": seed_i,
                "EW_FU30": ew_m["mult"], "2S_FU30": s2_m["mult"], "1S_FU30": a1_m["mult"],
                "Beat_EW": ew_m["mult"] > 106.97, "Beat_2S": s2_m["mult"] > 69.54, "Beat_1S": a1_m["mult"] > 552.88,
            })
    return pd.DataFrame(records)


def run_trunc_2024_check(df_full: pd.DataFrame, px_full: dict[str, Any], hub_cand: pd.DataFrame, bars_dict: dict[tuple[str, str], dict[str, np.ndarray]]) -> dict[str, Any]:
    """Verify physical truncation <= 2024-12-31 gives 0.0 drift in L5.1 scores, picks, and 5m fill prices."""
    trunc_cut = "2024-12-31"
    df_t = df_full[df_full["date"] <= trunc_cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_t = ref._get_px(trunc_cut)
    sp_t = s0.build_l51_scores(df_t, px_t, trunc_cut, pit_cutoff=trunc_cut)
    sp_f = s0.build_l51_scores(df_full, px_full, END_DATE, pit_cutoff="2026-12-09")

    m_f24 = (df_full["date"] <= trunc_cut).to_numpy()
    sc_f24 = np.asarray(sp_f["sc"], dtype=np.float64)[m_f24]
    sc_t24 = np.asarray(sp_t["sc"], dtype=np.float64)
    max_sc_diff = float(np.max(np.abs(np.where(sc_f24 > -1e8, sc_f24, 0.0) - np.where(sc_t24 > -1e8, sc_t24, 0.0))))

    i1_t = int(np.searchsorted(px_t["dates"], trunc_cut, side="right")) - 1
    top1_t, *_ = ref._pick_and_sort_pool(df_t, sp_t["sc"], sp_t["hd"], None, None, -2.0, 4.5, 95.0, sp_t["tr"], sp_t["tie"], sp_t["veto"], i1_t)
    top1_f, *_ = ref._pick_and_sort_pool(df_full, sp_f["sc"], sp_f["hd"], None, None, -2.0, 4.5, 95.0, sp_f["tr"], sp_f["tie"], sp_f["veto"], i1_t)
    picks_t = {str(px_t["dates"][et]): str(df_t["code6"].iat[r]) for et, r in sorted(top1_t.items())}
    picks_f = {str(px_full["dates"][et]): str(df_full["code6"].iat[r]) for et, r in sorted(top1_f.items())}
    picks_ok = (picks_t == picks_f)

    # Check 5m fill price invariance when bars <= 2024-12-31
    max_fill_diff = 0.0
    sub24 = hub_cand[(hub_cand["ent_date"] <= trunc_cut) & (hub_cand["sw_rank"] == 1) & (hub_cand["has_5m"])]
    for _, r in sub24.iterrows():
        ed, c6 = r["ent_date"], r["code6"]
        bar = bars_dict[(ed, c6)]
        qr_t = float(px_t["ao"][int(r["ent_ti"]), int(r["j"])]) / float(r["raw_open_T0"])
        qr_f = float(r["qr_px"])
        max_fill_diff = max(max_fill_diff, abs(qr_t - qr_f) * float(bar["open"][1]))
    del df_t, px_t
    gc.collect()
    return {"max_score_diff": max_sc_diff, "picks_ok": picks_ok, "n_picks_24": len(picks_t), "max_5m_fill_diff": max_fill_diff}


def run_5trade_raw_spotcheck(
    cand_df: pd.DataFrame, diff_df: pd.DataFrame, px: dict[str, Any], i1_cut: int,
) -> list[dict[str, Any]]:
    """Verify 5 extreme trades directly from raw 5m parquet + a_daily.parquet (error < 1e-6)."""
    targets = [
        ("2026-04-23", "688025", "T1_0935_RED2GRN_FB", 44),    # 20cm 2026 fallback 14:45 -> 14:50
        ("2026-05-14", "300776", "T1_0935_RED2GRN_FB", 44),    # 20cm 2026 fallback 14:45 -> 14:50
        ("2023-03-24", "688111", "T1_0935_RED2GRN_FB", 44),    # 20cm 2023 fallback 14:45 -> 14:50
        ("2025-02-13", "688220", "A0_UNCOND_0940", 0),         # 20cm 2025 09:35 -> 09:40
        ("2026-01-06", "002738", "M3_T3_0935_GAP0_STR_FB", 0), # 10cm 2026 M3 Rank-2 switch 09:40
    ]
    b1 = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet")
    b2 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet")
    bars_raw = pd.concat([b1, b2], ignore_index=True)
    bars_raw["c6"] = bars_raw["c6"].astype(str).str.zfill(6)
    bars_raw["date"] = bars_raw["date"].astype(str).str[:10]
    bars_raw = bars_raw.drop_duplicates(["date", "c6", "hhmm_int"], keep="first")

    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet",
                         columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"])
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    cb30, cs30 = calc_fee_rates(30.0)

    out_rows = []
    for ed, c6, sp_nm, trig_idx in targets:
        cr = cand_df[(cand_df["ent_date"] == ed) & (cand_df["code6"] == c6)].iloc[0]
        et, jv, hb = int(cr["ent_ti"]), int(cr["j"]), int(cr["hd"])
        sub_b = bars_raw[(bars_raw["date"] == ed) & (bars_raw["c6"] == c6)].sort_values("hhmm_int")
        assert len(sub_b) == 48
        ad_e = ad[(ad["ds"] == ed) & (ad["c6"] == c6)].iloc[0]
        ad_qf = float(ad_e["qfq_factor"])
        qr_from_ad = 1.0 / ad_qf
        qr_px = float(px["ao"][et, jv]) / float(ad_e["open"])

        if trig_idx < 0:
            p_raw = float(ad_e["open"])
            fill_hhmm = 925
        else:
            fill_row = sub_b.iloc[trig_idx + 1]
            p_raw = float(fill_row["open"])
            fill_hhmm = int(fill_row["hhmm_int"])

        p_qfq_ad = p_raw * qr_from_ad
        p_qfq_px = p_raw * qr_px
        ex_t, _, net30_px = ref._trace_trade_px(px, jv, et, i1_cut, hb, p_qfq_px, cb30, cs30)
        ex_ds = str(px["dates"][ex_t])
        ad_x = ad[(ad["ds"] == ex_ds) & (ad["c6"] == c6)].iloc[0]
        ex_qfq_ad = float(ad_x["open"]) / float(ad_x["qfq_factor"])
        net30_ad = (ex_qfq_ad * (1.0 - cs30)) / (p_qfq_ad * (1.0 + cb30)) - 1.0

        # Compare against diff_df if in diff_df
        bt_match = diff_df[(diff_df["spec"] == sp_nm) & (diff_df["ent_date"] == ed)]
        bt_val = float(bt_match.iloc[0]["new_net30_pct"]) if (not bt_match.empty and sp_nm != "A0_BASE_0925") else float(cr["base_net30"]) * 100.0
        err_px_vs_ad = abs(net30_px - net30_ad)
        err_bt = abs(net30_px * 100.0 - bt_val)
        assert err_px_vs_ad < 1e-6, f"QFQ mismatch {ed} {c6}: {err_px_vs_ad}"
        assert err_bt < 1e-3, f"Backtest mismatch {ed} {c6}: {err_bt}"
        out_rows.append({
            "ent_date": ed, "code6": c6, "name": str(cr["name"]), "spec": sp_nm,
            "fill_hhmm": fill_hhmm, "p_fill_raw": round(p_raw, 4), "ad_qfq_factor": round(ad_qf, 6),
            "exit_date": ex_ds, "ex_open_raw": round(float(ad_x["open"]), 4),
            "net30_px_pct": round(net30_px * 100.0, 6), "net30_ad_pct": round(net30_ad * 100.0, 6),
            "abs_err_raw_ad": float(f"{err_px_vs_ad:.2e}"),
        })
    return out_rows


def check_e0_locked_exit(cand_df: pd.DataFrame, bars_dict: dict[tuple[str, str], dict[str, np.ndarray]], px: dict[str, Any], i1_cut: int) -> list[dict[str, Any]]:
    """Verify whether locking baseline E0 exit price/date alters Part A paired delta conclusion."""
    t1 = cand_df[(cand_df["sw_rank"] == 1) & (~cand_df["in_924"])].copy()
    cb30, cs30 = calc_fee_rates(30.0)
    idx935, idx1040, idx1445 = lib.HHMM_TO_IDX[935], lib.HHMM_TO_IDX[1040], lib.HHMM_TO_IDX[1445]
    out = []
    for sp_nm in ("A0_UNCOND_0940", "T1_0935_RED2GRN_FB", "T2_SCAN1040_VWAP_FB"):
        d_live, d_lock = [], []
        for _, r in t1.iterrows():
            et, jv, hb = int(r["ent_ti"]), int(r["j"]), int(r["hd"])
            ao_q = float(px["ao"][et, jv])
            ex_b, _, r_b = ref._trace_trade_px(px, jv, et, i1_cut, hb, ao_q, cb30, cs30)
            ex_px_b = float(px["ao"][ex_b, jv]) if ex_b < i1_cut else float(px["ac_ff"][ex_b, jv])
            bar = bars_dict.get((r["ent_date"], r["code6"]))
            if bar is None:
                pq = ao_q
            elif sp_nm == "A0_UNCOND_0940":
                ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, idx935, float(r["limit_up_raw"]), float(r["qr_px"]))
                pq = pq if ok else ao_q
            elif sp_nm == "T1_0935_RED2GRN_FB":
                op0, cl0 = float(bar["open"][0]), float(bar["close"][0])
                t_i = idx935 if (cl0 >= op0 and cl0 > float(r["raw_pre_close"])) else idx1445
                ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, t_i, float(r["limit_up_raw"]), float(r["qr_px"]))
                pq = pq if ok else ao_q
            else:
                pq = np.nan
                op0 = float(bar["open"][0])
                for t in range(1, idx1040 + 1):
                    cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                    if cl > vw and cl > op0 and cl > float(bar["close"][t - 1]):
                        ok, _, pq_x, _ = lib.causal_fill_at_next_bar(bar, t, float(r["limit_up_raw"]), float(r["qr_px"]))
                        if ok: pq = pq_x
                        break
                if not np.isfinite(pq):
                    ok, _, pq_x, _ = lib.causal_fill_at_next_bar(bar, idx1445, float(r["limit_up_raw"]), float(r["qr_px"]))
                    pq = pq_x if ok else ao_q
            _, _, r_live = ref._trace_trade_px(px, jv, et, i1_cut, hb, pq, cb30, cs30)
            r_lock = (ex_px_b * (1.0 - cs30)) / (pq * (1.0 + cb30)) - 1.0
            d_live.append((r_live - r_b) * 100.0)
            d_lock.append((r_lock - r_b) * 100.0)
        out.append({"spec": sp_nm, "live_E0_delta_pp": round(float(np.mean(d_live)), 3), "locked_exit_delta_pp": round(float(np.mean(d_lock)), 3)})
    return out


def main() -> None:
    t0 = time.time()
    df_full = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = ref._get_px("2026-12-09")
    i1_cut = int(np.searchsorted(px["dates"], END_DATE, side="right")) - 1
    sp_base = s0.build_l51_scores(df_full, px, END_DATE)
    with open(OUT_DIR / "_cache/w2a_l51_5m_hub.pkl", "rb") as f:
        hub = pickle.load(f)
    cand_df = hub["cand_df"]
    bars_dict = hub["bars_dict"]
    diff_df = pd.read_csv(OUT_DIR / "w2_a_diff_trades.csv", dtype={"base_code6": str, "new_code6": str})

    p50_path = OUT_DIR / "joint_50x_param_perturb.csv"
    if p50_path.exists():
        p50_df = pd.read_csv(p50_path)
    else:
        p50_df = run_50x_joint_perturb(df_full, sp_base, px, bars_dict, cand_df, hub["parity"]["perturb5_raw_mults"])
        p50_df.to_csv(p50_path, index=False)
    p50_sum = []
    for sp_nm, grp in p50_df.groupby("Spec", sort=False):
        p50_sum.append({
            "Spec": sp_nm,
            "EW_Med": round(float(grp["EW_FU30"].median()), 2), "EW_Beat%": round(float(grp["Beat_EW"].mean() * 100), 1),
            "2S_Med": round(float(grp["2S_FU30"].median()), 2), "2S_Beat%": round(float(grp["Beat_2S"].mean() * 100), 1),
            "1S_Med": round(float(grp["1S_FU30"].median()), 2), "1S_Beat%": round(float(grp["Beat_1S"].mean() * 100), 1),
        })

    trunc_res = run_trunc_2024_check(df_full, px, cand_df, bars_dict)
    spot5 = run_5trade_raw_spotcheck(cand_df, diff_df, px, i1_cut)
    e0_lock = check_e0_locked_exit(cand_df, bars_dict, px, i1_cut)

    d15_df = pd.read_csv(OUT_DIR / "full_blind_oos26_d15.csv")
    summary = {
        "verdict": "FAIL",
        "recommendation": "KEEP L5.1 (L51_CORE_CLEAN) 09:25 RANK-1 ENTRY UNCHANGED; DO NOT ADD ANY 5M CONFIRMATION OR MULTI-STOCK SWITCHING",
        "baseline_parity": {k: v for k, v in hub["parity"].items() if k != "perturb5_raw_mults"},
        "coverage": hub["coverage"],
        "truncation_2024_12_31": trunc_res,
        "joint_50x_perturb": p50_sum,
        "spotcheck_5_trades": spot5,
        "e0_live_vs_locked_exit": e0_lock,
        "d15_full_table": d15_df.to_dict("records"),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "w2_a_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== 50x JOINT PERTURBATION ===")
    print(pd.DataFrame(p50_sum).to_string(index=False))
    print("\n=== TRUNCATION 2024-12-31 ===", trunc_res)
    print("\n=== E0 LIVE vs LOCKED EXIT ===", e0_lock)
    print("\n=== 5-TRADE RAW SPOTCHECK ===")
    print(pd.DataFrame(spot5).to_string(index=False))


if __name__ == "__main__":
    main()
