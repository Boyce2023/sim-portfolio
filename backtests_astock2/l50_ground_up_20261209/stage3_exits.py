#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage3_exits.py — 13 Exit & Slot-Management Engines on L5.0 Schedule-Invariant Referee."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
DATA_DIR = ROOT / "sim-portfolio/data"
RES_CACHE = ROOT / "sim-portfolio/backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from l50_px_builder import calc_fee_rates, load_l50_px  # noqa: E402
import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage2_paradigms as s2p  # noqa: E402

EXIT_SPECS: list[tuple[str, str]] = [
    ("X0_E0_BASE", "Branch clock + ThickTrail + 3d ZT"),
    ("X1_FIXED_5D", "Pure fixed 5d hold"),
    ("X2_FIXED_10D", "Pure fixed 10d hold"),
    ("X3_FIXED_15D", "Pure fixed 15d hold"),
    ("X4_UNIFIED_10D_TRAIL", "Unified 10d clock + ThickTrail + 3d ZT"),
    ("X5_TIGHT_TRAIL_15_6", "Branch clock + TightTrail(age>=3,pk>=15%,6%DD,<MA5)"),
    ("X6_EARLY_FAIL_D46_M5", "E0 + age in {4..6} & cr<=-5% & <MA5 -> cash"),
    ("X7_D5_NEG_TO_CASH", "E0 + age==5 & cr<0% -> cash"),
    ("X8_LONG_NONPROMO_D8", "E0 + H>=15 & age==8 & cr<+2% & <MA5 -> cash"),
    ("X9_SISTER_WARN_D3", "E0 + age>=3 & cr<+3% & sw2_r3<=-4% -> cash"),
    ("X10_UNIV_SLOT_SWAP_NEG_T2", "E0 + age>=4 & cr<0% & ev_sig -> T+1 sell/T+2 buy"),
    ("X11_UNIV_SLOT_SWAP_WEAK_T2", "E0 + age>=4 & cr<+3% & ev_sig -> T+1 sell/T+2 buy"),
    ("X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE", "E0 + age>=4 & cr<0% & d+1 open swap (2x fee)"),
]


def build_causal_sw2_r3(px: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    """Build strictly causal daily sw2 index (T,N) and 3-day equal-weight sw2 return (T,K2)."""
    T, N = int(px["T"]), int(px["N"])
    npz_t = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    K2 = len(sw2_list)
    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    T0, N0 = len(npz_t["cal"]), len(npz_t["codes"])
    t_copy = min(T, T0)
    stock_sw2[:t_copy, :N0] = npz_t["stock_sw2"][:t_copy]
    if T > T0:
        stock_sw2[T0:, :N0] = npz_t["stock_sw2"][T0 - 1 : T0]
    npz_t.close()
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw2"])
    c6_to_sw2 = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw2"].astype(str)))
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    for j_e in range(N0, N):
        stock_sw2[:, j_e] = sw2_to_k.get(c6_to_sw2.get(str(px["codes"][j_e]), "未知"), -1)
    unk_id = sw2_to_k.get("未知", -1)

    ht, is_st, ac, pac = px["ht"], px["is_st"], px["ac_ff"], px["pac"]
    ok = ht & (~is_st) & np.isfinite(ac) & (ac > 0) & np.isfinite(pac) & (pac > 0)
    ret1 = np.where(ok, ac / np.maximum(pac, 1e-6) - 1.0, 0.0)
    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    for t in range(T):
        js = np.flatnonzero(ok[t])
        if not len(js):
            continue
        s2 = stock_sw2[t, js]
        vs = (s2 >= 0) & (s2 < K2)
        if vs.any():
            sv = s2[vs]
            cnt = np.bincount(sv, minlength=K2)
            sw2_r1[t] = np.where(cnt > 0, np.bincount(sv, weights=ret1[t, js[vs]], minlength=K2) / np.maximum(cnt, 1), 0.0)
    sw2_r3 = pd.DataFrame(1.0 + sw2_r1).rolling(3, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    return stock_sw2, sw2_r3, unk_id


def build_three_streams(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Construct the 3 entry streams: L4.8_BASE, L4.8_NO_ROT_POL2, and zero-L4.8 CLEAN_P7_P3_P4."""
    sc48 = df["sc_l48"].to_numpy(np.float64)
    br48 = df["br_l48"].to_numpy()
    hd48 = df["hd_l48"].to_numpy(np.int16)
    tr48 = df["tr_l48"].to_numpy(np.int32)
    tie48 = df["tie_l48"].to_numpy(np.float64)
    veto_s1 = (br48 == "ROT") & (df["rot_cons_veto_l48"].to_numpy(np.int8) == 1)

    p95 = sc48 >= 95.0
    cnt_pol = pd.Series((p95 & (br48 == "POL")).astype(np.int32)).groupby(df["date"]).transform("sum").to_numpy()
    sc_s2 = np.where((br48 == "ROT") | ((br48 == "POL") & (cnt_pol < 2)), -1e9, sc48)

    tr_mask = (df["date"] <= "2023-12-31").to_numpy()
    df_tr = df.loc[tr_mask].reset_index(drop=True)
    priors = s2p.fit_train_priors(df_tr)
    scores_all = s2p.score_all_paradigms(df, priors)
    p_names = ("P7_COLD_TO_HOT_INFLECTION", "P3_INVERTED_U_BELL", "P4_CONTRARIAN_SPRING")
    margins = []
    for nm in p_names:
        sc_p, _ = scores_all[nm]
        thr_p = s2p.calibrate_train_threshold(df_tr, sc_p[tr_mask], s2p.TARGET_TR_DAYS[nm])
        tr_ex = sc_p[tr_mask & (sc_p >= thr_p)] - thr_p
        sd_p = max(float(np.std(tr_ex)), 1e-6)
        margins.append(np.where(sc_p >= thr_p, (sc_p - thr_p) / sd_p, -1e9))
    best_p = np.argmax(np.vstack(margins), axis=0)
    max_m = np.maximum.reduce(margins)
    sc_s3 = np.where(max_m > -1e8, 100.0 + max_m, -1e9)
    hd_s3 = np.where(best_p == 2, 15, 10).astype(np.int16)

    return [
        {"name": "L4.8_BASE", "sc": sc48, "hd": hd48, "thr": 95.0, "tier": tr48, "tie": tie48, "veto": veto_s1},
        {"name": "L4.8_NO_ROT_POL2", "sc": sc_s2, "hd": hd48, "thr": 95.0, "tier": tr48, "tie": tie48, "veto": None},
        {"name": "CLEAN_P7_P3_P4", "sc": sc_s3, "hd": hd_s3, "thr": 100.0, "tier": None, "tie": None, "veto": None},
    ]


def build_evening_signal_sets(
    df: pd.DataFrame, sc: np.ndarray, thr: float, veto_mask: np.ndarray | None, i1_cut: int,
) -> list[set[int]]:
    """For each day d, return set of stock indices j with causal evening signal (score >= thr, not veto/yizi/924)."""
    T_len = i1_cut + 1
    ev_sets: list[set[int]] = [set() for _ in range(T_len)]
    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= ref.CUTOFF_924_LO) & (ds <= ref.CUTOFF_924_HI)
    veto = np.zeros(len(sc), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    yizi = df["is_yizi"].to_numpy(np.int8) == 1
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    m_ev = np.isfinite(sc) & (sc >= float(thr)) & (~veto) & (~m_924) & (~yizi) & (sig_ti >= 0) & (sig_ti < i1_cut)
    for r in np.flatnonzero(m_ev):
        ev_sets[int(sig_ti[r])].add(int(jj[r]))
    return ev_sets


def _should_exit_at_close(
    exit_id: str, age: int, hb: int, cr: float, pk: float, cur_ac: float, m5: float, zt_d: bool,
    has_sw2: bool, sw2_r3_val: float, has_ev_sig: bool,
) -> tuple[bool, bool, bool]:
    """Return (normal_pending, cut_pending, sameday_swap_elig) at day d close."""
    if exit_id == "X1_FIXED_5D":
        return (age >= 5), False, False
    if exit_id == "X2_FIXED_10D":
        return (age >= 10), False, False
    if exit_id == "X3_FIXED_15D":
        return (age >= 15), False, False
    if exit_id == "X4_UNIFIED_10D_TRAIL":
        if zt_d and age < 13:
            return False, False, False
        trail = (not zt_d) and (age >= 4) and (pk >= 0.20) and (cr < pk - 0.09) and (cur_ac < m5 * 0.998)
        return (trail or age >= 10), False, False

    if zt_d and age < hb + 3:
        return False, False, False
    if exit_id == "X5_TIGHT_TRAIL_15_6":
        trail = (not zt_d) and (age >= 3) and (pk >= 0.15) and (cr < pk - 0.06) and (cur_ac < m5)
        return (age >= hb), trail, False

    thick = (not zt_d) and (age >= 4) and (pk >= 0.20) and (cr < pk - 0.09) and (cur_ac < m5 * 0.998)
    base_trig = thick or (age >= hb)
    if exit_id == "X0_E0_BASE":
        return base_trig, False, False
    if exit_id == "X6_EARLY_FAIL_D46_M5":
        cut = (not zt_d) and (age in (4, 5, 6)) and (cr <= -0.05) and (cur_ac < m5)
        return base_trig, cut, False
    if exit_id == "X7_D5_NEG_TO_CASH":
        cut = (not zt_d) and (age == 5) and (cr < 0.0)
        return base_trig, cut, False
    if exit_id == "X8_LONG_NONPROMO_D8":
        cut = (hb >= 15) and (not zt_d) and (age == 8) and (cr < 0.02) and (cur_ac < m5)
        return base_trig, cut, False
    if exit_id == "X9_SISTER_WARN_D3":
        cut = (not zt_d) and (age >= 3) and (cr < 0.03) and has_sw2 and (sw2_r3_val <= -0.04)
        return base_trig, cut, False
    if exit_id == "X10_UNIV_SLOT_SWAP_NEG_T2":
        cut = (not zt_d) and (age >= 4) and (cr < 0.0) and has_ev_sig
        return base_trig, cut, False
    if exit_id == "X11_UNIV_SLOT_SWAP_WEAK_T2":
        cut = (not zt_d) and (age >= 4) and (cr < 0.03) and has_ev_sig
        return base_trig, cut, False
    if exit_id == "X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE":
        elig = (not base_trig) and (not zt_d) and (age >= 4) and (cr < 0.0)
        return base_trig, False, elig
    raise ValueError(f"Unknown exit_id: {exit_id}")


def trace_trade_exit(
    exit_id: str, px: dict[str, Any], m: int, ent_t: int, i1: int, hb: int, px_in: float,
    c_buy: float, c_sell: float, stock_sw2: np.ndarray, sw2_r3: np.ndarray, unk_id: int,
    ev_sets: list[set[int]], sd_pool_stocks: dict[int, set[int]],
) -> tuple[int, np.ndarray, float, int, bool]:
    """Trace exact daily MTM returns [ent_t..ex_t] for one trade under exit_id."""
    ht, ao, ac_ff, is_zt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    last_ac, pk, prev_eq = px_in, 0.0, 1.0
    pend_norm, pend_cut, swap_elig = False, False, False
    d_list: list[float] = []
    ex_t, ex_px, used_2x, was_cut = i1, px_in, False, False

    for d in range(ent_t, i1 + 1):
        can_sell = bool(ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0)
        do_swap = swap_elig and can_sell and (d in sd_pool_stocks) and bool(sd_pool_stocks[d] - {m})
        if (pend_norm or pend_cut or do_swap) and can_sell:
            ex_px = float(ao[d, m])
            cs_eff = (2.0 * c_sell) if (do_swap and not (pend_norm or pend_cut)) else c_sell
            used_2x = do_swap and not (pend_norm or pend_cut)
            was_cut = bool(pend_cut or used_2x)
            end_eq = (ex_px * (1.0 - cs_eff)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break

        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = i1
            break

        if not (pend_norm or pend_cut):
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            win = ac_ff[max(0, d - 4) : d + 1, m]
            fin = np.isfinite(win) & (win > 0)
            m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
            s2 = int(stock_sw2[d, m])
            has_s2 = (s2 >= 0) and (s2 != unk_id)
            s2_r3 = float(sw2_r3[d, s2]) if has_s2 else 0.0
            has_ev = bool(ev_sets[d] - {m}) if d < len(ev_sets) else False
            pn, pc, sw_el = _should_exit_at_close(exit_id, age, hb, cr, pk, cur_ac, m5, zt_d, has_s2, s2_r3, has_ev)
            pend_norm, pend_cut, swap_elig = pn, pc, sw_el

    cs_fin = (2.0 * c_sell) if used_2x else c_sell
    net_r = float((ex_px * (1.0 - cs_fin)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r, int(ex_t - ent_t), was_cut


def _replay_1slot_sameday(
    px: dict[str, Any], top1_by_ent: dict[int, int], pool_by_ent: dict[int, list[int]],
    sig_ti: np.ndarray, jj: np.ndarray, hd: np.ndarray, veto_mask: np.ndarray | None,
    stock_sw2: np.ndarray, sw2_r3: np.ndarray, unk_id: int,
    i0: int, i1: int, rt_bps: float, p_drop: float = 0.0, seed: int = 42,
) -> dict[str, Any]:
    """Causal 1-slot day-by-day simulator for X12 same-day 09:25 swap with 2x swap fee."""
    dates, c300 = px["dates"], px["c300_c"]
    ht, ao, ac_ff, is_zt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    c_buy, c_sell = calc_fee_rates(rt_bps)
    veto = np.zeros(len(sig_ti), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    rng = np.random.default_rng(seed) if p_drop > 0.0 else None
    T_w = i1 - i0 + 1
    dr = np.zeros(T_w, dtype=np.float64)
    hf = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    pos: dict[str, Any] | None = None

    for t in range(i0, i1 + 1):
        ds_t = str(dates[t])
        is_924 = ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI
        sold_wait = False
        if pos is not None and pos["pend"]:
            m = pos["m"]
            if ht[t, m] and sell_o[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                end_eq = (float(ao[t, m]) * (1.0 - c_sell)) / (pos["px_in"] * (1.0 + pos["cb"]))
                dr[t - i0] = end_eq / pos["prev_eq"] - 1.0
                hf[t - i0] = 1.0
                trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t, "ret": end_eq - 1.0, "hold": t - pos["ent_t"]})
                pos = None
                sold_wait = True

        if pos is not None and pos["swap_elig"] and t < i1 and not is_924 and t in pool_by_ent:
            m_old = pos["m"]
            if ht[t, m_old] and sell_o[t, m_old] and np.isfinite(ao[t, m_old]) and ao[t, m_old] > 0:
                cand_r = next((r for r in pool_by_ent[t] if (not veto[r]) and sig_ti[r] >= i0 and jj[r] != m_old), -1)
                if cand_r >= 0 and (rng is None or rng.random() >= p_drop):
                    m_new = int(jj[cand_r])
                    px_new = float(ao[t, m_new])
                    ex_mult = (float(ao[t, m_old]) * (1.0 - 2.0 * c_sell)) / (pos["px_in"] * (1.0 + pos["cb"]))
                    open_ratio = ex_mult / pos["prev_eq"]
                    trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t, "ret": ex_mult - 1.0, "hold": t - pos["ent_t"]})
                    pos = {"m": m_new, "ent_t": t, "hb": int(hd[cand_r]), "px_in": px_new, "cb": 2.0 * c_buy,
                           "last_ac": px_new, "pk": 0.0, "prev_eq": 1.0, "open_ratio": open_ratio, "pend": False, "swap_elig": False}

        if pos is None and not sold_wait and t < i1 and not is_924 and t in top1_by_ent:
            r0 = top1_by_ent[t]
            if int(sig_ti[r0]) >= i0 and (rng is None or rng.random() >= p_drop):
                m_new = int(jj[r0])
                px_new = float(ao[t, m_new])
                pos = {"m": m_new, "ent_t": t, "hb": int(hd[r0]), "px_in": px_new, "cb": c_buy,
                       "last_ac": px_new, "pk": 0.0, "prev_eq": 1.0, "open_ratio": 1.0, "pend": False, "swap_elig": False}

        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac_ff[t, m]) if (ht[t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = cur_ac / (pos["px_in"] * (1.0 + pos["cb"]))
            dr[t - i0] = pos["open_ratio"] * (end_eq / pos["prev_eq"]) - 1.0
            hf[t - i0] = 1.0
            pos["prev_eq"] = end_eq
            pos["open_ratio"] = 1.0
            if t == i1:
                end_fin = (cur_ac * (1.0 - c_sell)) / (pos["px_in"] * (1.0 + pos["cb"]))
                dr[t - i0] = (1.0 + dr[t - i0]) * (end_fin / pos["prev_eq"]) - 1.0
                trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t, "ret": end_fin - 1.0, "hold": t - pos["ent_t"]})
            elif not pos["pend"]:
                cr = cur_ac / pos["px_in"] - 1.0
                pos["pk"] = max(pos["pk"], cr)
                age = t - pos["ent_t"] + 1
                zt_d = bool(is_zt[t, m])
                win = ac_ff[max(0, t - 4) : t + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                pn, _, sw_el = _should_exit_at_close("X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE", age, pos["hb"], cr, pos["pk"], cur_ac, m5, zt_d, False, 0.0, False)
                pos["pend"], pos["swap_elig"] = pn, sw_el

    tr_df = pd.DataFrame(trades)
    res = ref._slice_metrics(dates[i0 : i1 + 1], dr, hf, c300[i0 : i1 + 1], tr_df, str(dates[i0]), str(dates[i1]))
    res["avg_hold"] = round(float(tr_df["hold"].mean()), 2) if not tr_df.empty else 0.0
    return res


def eval_k_slot_with_exit(
    exit_id: str, px: dict[str, Any], pool_by_ent: dict[int, list[int]],
    sig_ti: np.ndarray, jj: np.ndarray, hd: np.ndarray, veto_mask: np.ndarray | None,
    stock_sw2: np.ndarray, sw2_r3: np.ndarray, unk_id: int, ev_sets: list[set[int]],
    i0: int, i1_cut: int, K: int = 2, rt_bps: float = 30.0,
) -> dict[str, Any]:
    """Causal K-slot equal-weight rolling portfolio supporting X0..X12 (1/K capital per slot; cash earns 0%)."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    ht, ao, ac_ff, is_zt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    c_buy, c_sell = calc_fee_rates(rt_bps)
    veto = np.zeros(len(sig_ti), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    T_w = i1_cut - i0 + 1
    slot_dr = np.zeros((K, T_w), dtype=np.float64)
    slot_active = np.zeros((K, T_w), dtype=bool)
    slots: list[dict[str, Any] | None] = [None] * K
    trades: list[dict[str, Any]] = []
    n_swaps, n_cuts = 0, 0

    for t in range(i0, i1_cut + 1):
        ds_t = str(dates[t])
        is_924 = ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI
        just_sold = [False] * K
        sold_j_today: set[int] = set()

        for k in range(K):
            p = slots[k]
            if p is not None and (p["pn"] or p["pc"]):
                m = p["m"]
                if ht[t, m] and sell_o[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                    end_eq = (float(ao[t, m]) * (1.0 - c_sell)) / (p["px_in"] * (1.0 + p["cb"]))
                    slot_dr[k, t - i0] = end_eq / p["prev_eq"] - 1.0
                    slot_active[k, t - i0] = True
                    trades.append({"entry_date": str(dates[p["ent_t"]]), "exit_date": ds_t, "ret": end_eq - 1.0, "hold": t - p["ent_t"]})
                    if p["pc"]:
                        n_cuts += 1
                    slots[k] = None
                    just_sold[k] = True
                    sold_j_today.add(m)

        free_slots = [k for k in range(K) if slots[k] is None and not just_sold[k]]
        held_j = {slots[k]["m"] for k in range(K) if slots[k] is not None} | sold_j_today
        chosen_r = -1
        if t < i1_cut and not is_924 and t in pool_by_ent:
            for rid in pool_by_ent[t]:
                if veto[rid] or int(sig_ti[rid]) < i0 or int(jj[rid]) in held_j:
                    continue
                chosen_r = int(rid)
                break

        if free_slots and chosen_r >= 0:
            k0 = free_slots[0]
            m_new = int(jj[chosen_r])
            px_new = float(ao[t, m_new])
            slots[k0] = {"m": m_new, "ent_t": t, "hb": int(hd[chosen_r]), "px_in": px_new, "cb": c_buy,
                         "last_ac": px_new, "pk": 0.0, "prev_eq": 1.0, "open_ratio": 1.0, "pn": False, "pc": False, "sw_el": False, "cr": 0.0}
        elif (not free_slots) and (not any(just_sold)) and exit_id == "X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE" and chosen_r >= 0:
            cands_k = [k for k in range(K) if slots[k] is not None and slots[k]["sw_el"] and ht[t, slots[k]["m"]] and sell_o[t, slots[k]["m"]] and np.isfinite(ao[t, slots[k]["m"]]) and ao[t, slots[k]["m"]] > 0]
            if cands_k:
                k_sw = min(cands_k, key=lambda k: slots[k]["cr"])
                p_old = slots[k_sw]
                m_old = p_old["m"]
                ex_mult = (float(ao[t, m_old]) * (1.0 - 2.0 * c_sell)) / (p_old["px_in"] * (1.0 + p_old["cb"]))
                open_ratio = ex_mult / p_old["prev_eq"]
                trades.append({"entry_date": str(dates[p_old["ent_t"]]), "exit_date": ds_t, "ret": ex_mult - 1.0, "hold": t - p_old["ent_t"]})
                n_swaps += 1; n_cuts += 1
                m_new = int(jj[chosen_r])
                px_new = float(ao[t, m_new])
                slots[k_sw] = {"m": m_new, "ent_t": t, "hb": int(hd[chosen_r]), "px_in": px_new, "cb": 2.0 * c_buy,
                               "last_ac": px_new, "pk": 0.0, "prev_eq": 1.0, "open_ratio": open_ratio, "pn": False, "pc": False, "sw_el": False, "cr": 0.0}

        for k in range(K):
            p = slots[k]
            if p is None:
                continue
            m = p["m"]
            cur_ac = float(ac_ff[t, m]) if (ht[t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else p["last_ac"]
            p["last_ac"] = cur_ac
            end_eq = cur_ac / (p["px_in"] * (1.0 + p["cb"]))
            slot_dr[k, t - i0] = p["open_ratio"] * (end_eq / p["prev_eq"]) - 1.0
            slot_active[k, t - i0] = True
            p["prev_eq"] = end_eq
            p["open_ratio"] = 1.0
            p["cr"] = cur_ac / p["px_in"] - 1.0
            p["pk"] = max(p["pk"], p["cr"])
            if t == i1_cut:
                end_fin = (cur_ac * (1.0 - c_sell)) / (p["px_in"] * (1.0 + p["cb"]))
                slot_dr[k, t - i0] = (1.0 + slot_dr[k, t - i0]) * (end_fin / p["prev_eq"]) - 1.0
                trades.append({"entry_date": str(dates[p["ent_t"]]), "exit_date": ds_t, "ret": end_fin - 1.0, "hold": t - p["ent_t"]})

        if t < i1_cut:
            held_now = {slots[k]["m"] for k in range(K) if slots[k] is not None}
            is_swap_t2 = exit_id in ("X10_UNIV_SLOT_SWAP_NEG_T2", "X11_UNIV_SLOT_SWAP_WEAK_T2")
            ev_id_close = "X0_E0_BASE" if is_swap_t2 else exit_id
            for k in range(K):
                p = slots[k]
                if p is None or p["pn"] or p["pc"]:
                    continue
                m = p["m"]
                age = t - p["ent_t"] + 1
                zt_d = bool(is_zt[t, m])
                win = ac_ff[max(0, t - 4) : t + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else p["last_ac"]
                s2 = int(stock_sw2[t, m])
                has_s2 = (s2 >= 0) and (s2 != unk_id)
                s2_r3 = float(sw2_r3[t, s2]) if has_s2 else 0.0
                pn, pc, sw_el = _should_exit_at_close(ev_id_close, age, p["hb"], p["cr"], p["pk"], p["last_ac"], m5, zt_d, has_s2, s2_r3, False)
                p["pn"], p["pc"], p["sw_el"] = pn, pc, sw_el
            if is_swap_t2 and all(slots[k] is not None for k in range(K)) and (t < len(ev_sets)) and bool(ev_sets[t] - held_now):
                cr_lim = 0.0 if exit_id == "X10_UNIV_SLOT_SWAP_NEG_T2" else 0.03
                elig_k = [k for k in range(K) if (not slots[k]["pn"]) and (not slots[k]["pc"]) and (not bool(is_zt[t, slots[k]["m"]]))
                          and (t - slots[k]["ent_t"] + 1 >= 4) and (slots[k]["cr"] < cr_lim)]
                if elig_k:
                    k_cut = min(elig_k, key=lambda k: slots[k]["cr"])
                    slots[k_cut]["pc"] = True
                    n_swaps += 1

    port_dr = np.mean(slot_dr, axis=0)
    port_hf = np.any(slot_active, axis=0).astype(np.float64)
    tr_df = pd.DataFrame(trades)
    d_sub, c_sub = dates[i0 : i1_cut + 1], c300[i0 : i1_cut + 1]
    out: dict[str, Any] = {
        "n_swaps": n_swaps,
        "n_cuts": n_cuts,
        "avg_hold": round(float(tr_df["hold"].mean()), 2) if not tr_df.empty else 0.0,
    }
    for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", str(dates[i1_cut])), ("FULL", "2021-01-04", str(dates[i1_cut]))]:
        out[nm] = ref._slice_metrics(d_sub, port_dr, port_hf, c_sub, tr_df, lo, hi)
    return out


def eval_exit_on_stream(
    exit_id: str, exit_desc: str, stream: dict[str, Any], df: pd.DataFrame, px: dict[str, Any],
    stock_sw2: np.ndarray, sw2_r3: np.ndarray, unk_id: int, i0_full: int, i0_val: int, i0_o26: int, i1_cut: int,
    base_p5_refs: dict[str, list[float]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Evaluate one exit engine on one entry stream across EW_Top1, MC50_Perturb5, 1Slot, 2Slot, 3Slot (30/120bps)."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    T_w = len(dates)
    sc, hd, thr = stream["sc"], stream["hd"], float(stream["thr"])
    tier, tie, veto = stream["tier"], stream["tie"], stream["veto"]
    top1_by_ent, pool_by_ent, sig_ti, _, _, hd_arr, jj = ref._pick_and_sort_pool(
        df, sc, hd, None, None, -2.0, 4.5, thr, tier, tie, veto, i1_cut,
    )
    ev_sets = build_evening_signal_sets(df, sc, thr, veto, i1_cut)
    veto_b = np.zeros(len(sc), dtype=bool) if veto is None else np.asarray(veto, dtype=bool)
    sd_pool_stocks: dict[int, set[int]] = {
        et: {int(jj[r]) for r in rids if not veto_b[r]} for et, rids in pool_by_ent.items()
    }

    c_b30, c_s30 = calc_fee_rates(30.0)
    c_b120, c_s120 = calc_fee_rates(120.0)
    day_r30: list[list[float]] = [[] for _ in range(T_w)]
    day_r120: list[list[float]] = [[] for _ in range(T_w)]
    ew_trades: list[dict[str, Any]] = []
    traces_30: dict[int, tuple[int, np.ndarray, float, int]] = {}
    traces_120: dict[int, tuple[int, np.ndarray, float, int]] = {}
    holds_ew: list[int] = []
    n_cuts_ew = 0

    for et in sorted(top1_by_ent):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
            continue
        r0 = top1_by_ent[et]
        m = int(jj[r0])
        px_in = float(px["ao"][et, m])
        ex_t, dr30, net30, h_d, was_cut = trace_trade_exit(
            exit_id, px, m, et, i1_cut, int(hd_arr[r0]), px_in, c_b30, c_s30,
            stock_sw2, sw2_r3, unk_id, ev_sets, sd_pool_stocks,
        )
        _, dr120, net120, _, _ = trace_trade_exit(
            exit_id, px, m, et, i1_cut, int(hd_arr[r0]), px_in, c_b120, c_s120,
            stock_sw2, sw2_r3, unk_id, ev_sets, sd_pool_stocks,
        )
        traces_30[et] = (ex_t, dr30, net30, int(sig_ti[r0]))
        traces_120[et] = (ex_t, dr120, net120, int(sig_ti[r0]))
        holds_ew.append(h_d)
        if was_cut:
            n_cuts_ew += 1
        for s_i, rv in enumerate(dr30):
            if et + s_i < T_w:
                day_r30[et + s_i].append(float(rv))
                day_r120[et + s_i].append(float(dr120[s_i]))
        ew_trades.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": net30, "ret120": net120})

    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r30], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r120], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r30], dtype=np.float64)
    ew_df = pd.DataFrame(ew_trades)
    ew_df120 = ew_df.assign(ret=ew_df["ret120"]) if not ew_df.empty else ew_df
    ew_m = {
        nm + "_" + f_tag: ref._slice_metrics(dates, vec, hf, c300, df_t, lo, hi)
        for f_tag, vec, df_t in [("30", p30, ew_df), ("120", p120, ew_df120)]
        for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                           ("OOS26", "2026-01-01", str(dates[-1])), ("FULL", "2021-01-04", str(dates[-1]))]
    }
    ew_rets = ew_df["ret"].to_numpy(np.float64) if not ew_df.empty else np.zeros(0)

    def _p5_win(tr_map: dict[int, Any], i0_w: int, rt_bps: float, ref_l: list[float] | None) -> tuple[dict[str, Any], list[float]]:
        if exit_id != "X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE":
            return rext.eval_mc50_perturb5_window(tr_map, dates, c300, i0_w, i1_cut, 0.05, 50, 42, ref_l)
        act = _replay_1slot_sameday(px, top1_by_ent, pool_by_ent, sig_ti, jj, hd_arr, veto, stock_sw2, sw2_r3, unk_id, i0_w, i1_cut, rt_bps, 0.0, 42)
        runs = [_replay_1slot_sameday(px, top1_by_ent, pool_by_ent, sig_ti, jj, hd_arr, veto, stock_sw2, sw2_r3, unk_id, i0_w, i1_cut, rt_bps, 0.05, 42 + s) for s in range(50)]
        mults = np.array([r["mult"] for r in runs], dtype=np.float64)
        mdds = np.array([r["mdd_pct"] for r in runs], dtype=np.float64)
        beat = float(np.mean(mults > np.asarray(ref_l, dtype=np.float64)) * 100.0) if ref_l is not None else 0.0
        summ = {
            "Perturb5_Med": round(float(np.median(mults)), 2), "Perturb5_P10": round(float(np.percentile(mults, 10)), 2),
            "Perturb5_P90": round(float(np.percentile(mults, 90)), 2), "Perturb5_Ratio": round(float(np.percentile(mults, 10)) / max(act["mult"], 1e-9), 3),
            "Perturb5_Mean_MDD": round(float(np.mean(mdds)), 2), "Actual_Start0": act["mult"], "Actual_Start0_Ex3": act["ex3_mult"],
            "Actual_Start0_MDD": act["mdd_pct"], "Actual_Start0_Calmar": act["calmar"], "Actual_Start0_WR": act["wr_pct"],
            "Actual_Start0_PnLR": act["pnl_ratio"], "Actual_Start0_N": act["n"], "Beat_L48_Pct": round(beat, 1),
        }
        return summ, [round(float(x), 4) for x in mults]

    p5_f, r_f = _p5_win(traces_30, i0_full, 30.0, base_p5_refs.get("FULL") if base_p5_refs else None)
    p5_v, r_v = _p5_win(traces_30, i0_val, 30.0, base_p5_refs.get("VAL_OOS") if base_p5_refs else None)
    p5_o, r_o = _p5_win(traces_30, i0_o26, 30.0, base_p5_refs.get("OOS26") if base_p5_refs else None)
    p5_f120, _ = _p5_win(traces_120, i0_full, 120.0, None)

    s2_30 = eval_k_slot_with_exit(exit_id, px, pool_by_ent, sig_ti, jj, hd_arr, veto, stock_sw2, sw2_r3, unk_id, ev_sets, i0_full, i1_cut, K=2, rt_bps=30.0)
    s2_120 = eval_k_slot_with_exit(exit_id, px, pool_by_ent, sig_ti, jj, hd_arr, veto, stock_sw2, sw2_r3, unk_id, ev_sets, i0_full, i1_cut, K=2, rt_bps=120.0)
    s3_30 = eval_k_slot_with_exit(exit_id, px, pool_by_ent, sig_ti, jj, hd_arr, veto, stock_sw2, sw2_r3, unk_id, ev_sets, i0_full, i1_cut, K=3, rt_bps=30.0)
    s3_120 = eval_k_slot_with_exit(exit_id, px, pool_by_ent, sig_ti, jj, hd_arr, veto, stock_sw2, sw2_r3, unk_id, ev_sets, i0_full, i1_cut, K=3, rt_bps=120.0)

    row = {
        "Stream": stream["name"], "Exit_ID": exit_id, "Rule": exit_desc,
        "EW_nTrades": len(ew_trades), "EW_Cuts": n_cuts_ew,
        "AvgHold": round(float(np.mean(holds_ew)), 2) if holds_ew else 0.0,
        "MeanRet_Pct": round(float(np.mean(ew_rets) * 100.0), 2) if len(ew_rets) else 0.0,
        "MedRet_Pct": round(float(np.median(ew_rets) * 100.0), 2) if len(ew_rets) else 0.0,
        "WR": ew_m["FULL_30"]["wr_pct"], "PnLR": ew_m["FULL_30"]["pnl_ratio"],
        "EW_TRAIN": ew_m["TRAIN_30"]["mult"], "EW_VAL": ew_m["VAL_30"]["mult"],
        "EW_OOS26": ew_m["OOS26_30"]["mult"], "EW_FULL": ew_m["FULL_30"]["mult"],
        "EW_FULL_120": ew_m["FULL_120"]["mult"], "EW_Ex3": ew_m["FULL_30"]["ex3_mult"], "EW_MDD": ew_m["FULL_30"]["mdd_pct"],
        "P5_Med": p5_f["Perturb5_Med"], "P5_P10": p5_f["Perturb5_P10"], "P5_P90": p5_f["Perturb5_P90"],
        "P5_Ratio": p5_f["Perturb5_Ratio"], "P5_Med_120": p5_f120["Perturb5_Med"], "Beat_X0_Pct": p5_f["Beat_L48_Pct"],
        "VAL_P5_Med": p5_v["Perturb5_Med"], "VAL_P5_P10": p5_v["Perturb5_P10"],
        "OOS26_P5_Med": p5_o["Perturb5_Med"], "OOS26_P5_P10": p5_o["Perturb5_P10"],
        "Act_1Slot": p5_f["Actual_Start0"], "Act_1S_Ex3": p5_f["Actual_Start0_Ex3"],
        "Act_1S_MDD": p5_f["Actual_Start0_MDD"], "Act_1S_Calmar": p5_f["Actual_Start0_Calmar"], "Act_1S_N": p5_f["Actual_Start0_N"],
        "2Slot_FULL": s2_30["FULL"]["mult"], "2Slot_TRAIN": s2_30["TRAIN"]["mult"], "2Slot_VAL": s2_30["VAL"]["mult"],
        "2Slot_OOS26": s2_30["OOS26"]["mult"], "2Slot_MDD": s2_30["FULL"]["mdd_pct"], "2Slot_Calmar": s2_30["FULL"]["calmar"],
        "2Slot_120": s2_120["FULL"]["mult"], "2Slot_OOS26_120": s2_120["OOS26"]["mult"],
        "2Slot_N": s2_30["FULL"]["n"], "2Slot_AvgHold": s2_30["avg_hold"], "2Slot_Swaps": s2_30["n_swaps"],
        "3Slot_FULL": s3_30["FULL"]["mult"], "3Slot_VAL": s3_30["VAL"]["mult"], "3Slot_OOS26": s3_30["OOS26"]["mult"],
        "3Slot_MDD": s3_30["FULL"]["mdd_pct"], "3Slot_Calmar": s3_30["FULL"]["calmar"], "3Slot_120": s3_120["FULL"]["mult"],
    }
    return row, {"FULL": r_f, "VAL_OOS": r_v, "OOS26": r_o}


def main() -> None:
    t0 = time.time()
    end_date = "2026-12-02"
    px = load_l50_px(end_date)
    dates = px["dates"]
    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1

    stock_sw2, sw2_r3, unk_id = build_causal_sw2_r3(px)
    df = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    streams = build_three_streams(df)

    # Strict X0_E0_BASE parity check against l50_referee_ext.evaluate_strategy_ext
    s1 = streams[0]
    ref_l48 = rext.evaluate_strategy_ext(
        df, s1["sc"], s1["hd"], thr=s1["thr"], tier_vec=s1["tier"], tie_vec=s1["tie"],
        veto_mask=s1["veto"], px=px, end_date=end_date,
    )
    x0_row, _ = eval_exit_on_stream(
        "X0_E0_BASE", EXIT_SPECS[0][1], s1, df, px, stock_sw2, sw2_r3, unk_id,
        i0_full, i0_val, i0_o26, i1_cut, base_p5_refs=None,
    )
    assert abs(x0_row["EW_FULL"] - ref_l48["EW_Top1"]["FULL_30"]["mult"]) < 1e-6, f"EW mismatch: {x0_row['EW_FULL']} vs {ref_l48['EW_Top1']['FULL_30']['mult']}"
    assert abs(x0_row["P5_Med"] - ref_l48["MC50_Perturb5"]["FULL"]["Perturb5_Med"]) < 1e-6, "P5_Med mismatch"
    assert abs(x0_row["2Slot_FULL"] - ref_l48["TwoSlot"]["30bps"]["FULL"]["mult"]) < 1e-6, f"2Slot mismatch: {x0_row['2Slot_FULL']} vs {ref_l48['TwoSlot']['30bps']['FULL']['mult']}"
    assert abs(x0_row["3Slot_FULL"] - ref_l48["ThreeSlot"]["30bps"]["FULL"]["mult"]) < 1e-6, "3Slot mismatch"
    print(f"[PARITY VERIFIED] X0_E0_BASE == l50_referee_ext (EW={x0_row['EW_FULL']}x, P5_Med={x0_row['P5_Med']}x, 2Slot={x0_row['2Slot_FULL']}x, 3Slot={x0_row['3Slot_FULL']}x)")

    all_rows: list[dict[str, Any]] = []
    for st in streams:
        st_t0 = time.time()
        x0_r, x0_p5_raw = eval_exit_on_stream(
            "X0_E0_BASE", EXIT_SPECS[0][1], st, df, px, stock_sw2, sw2_r3, unk_id,
            i0_full, i0_val, i0_o26, i1_cut, base_p5_refs=None,
        )
        all_rows.append(x0_r)
        for ex_id, ex_desc in EXIT_SPECS[1:]:
            r, _ = eval_exit_on_stream(
                ex_id, ex_desc, st, df, px, stock_sw2, sw2_r3, unk_id,
                i0_full, i0_val, i0_o26, i1_cut, base_p5_refs=x0_p5_raw,
            )
            all_rows.append(r)
        print(f"Finished stream {st['name']} (13 exits) in {time.time() - st_t0:.1f}s")

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_DIR / "stage3_exits_results.csv", index=False)

    show_cols = ["Exit_ID", "EW_FULL", "EW_OOS26", "2Slot_FULL", "2Slot_OOS26", "P5_Med", "P5_P10", "Act_1Slot", "AvgHold", "WR", "MeanRet_Pct", "EW_Cuts", "2Slot_Swaps"]
    for st in streams:
        print(f"\n=== {st['name']} ===")
        sub = res_df[res_df["Stream"] == st["name"]][show_cols]
        print(sub.to_string(index=False))
    print(f"\n[DONE] Total elapsed: {time.time() - t0:.1f}s -> stage3_exits_results.csv")


if __name__ == "__main__":
    main()
