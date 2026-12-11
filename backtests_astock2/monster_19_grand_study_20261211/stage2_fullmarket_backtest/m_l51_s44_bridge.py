#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m_l51_s44_bridge.py — L5.1 (L51_CORE_CLEAN) & S4.4 correlation, overlap, and empty-day fill bridge."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from m_exec_eval import CUTOFF_924_HI, CUTOFF_924_LO, slice_metrics, trace_trade
from m_px_hub import calc_fee_rates

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
S44_CSV = ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit/fm_trade_ledger_s44.csv"


def load_l51_baseline(px_m: dict[str, Any], end_date: str = "2026-12-02") -> dict[str, Any]:
    """Load exact L51_CORE_CLEAN baseline (255d, EW=106.97x, Act_1S=552.88x, 80bps=409.55x, 120bps=322.15x, OOS26=4.85x)."""
    if str(L50_DIR) not in sys.path:
        sys.path.insert(0, str(L50_DIR))
    import l50_referee as ref  # noqa: E402
    import stage4_l50_modules as s4a  # noqa: E402

    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px_l = ref._get_px("2026-12-08")
    m2 = s4a.build_m2_seesaw_pit(px_l, "2026-12-08")
    m3 = s4a.build_m3_resid_pit(px_l, "2026-12-08")
    bun = s4a.build_pit_bundle(df, px_l, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    amt_m, ht_m = px_l["amt_yi"], px_l["ht"]
    ti_arr, jj_arr = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    avm_c = np.full(len(df), np.nan, dtype=np.float64)
    avm_p = np.full(len(df), np.nan, dtype=np.float64)
    for jv in np.unique(jj_arr):
        m_j = jj_arr == jv
        tr_pos = np.flatnonzero(ht_m[:, int(jv)])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, int(jv)].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx = np.flatnonzero(m_j)
        pos_k = np.searchsorted(tr_pos, ti_arr[r_idx])
        ok = (pos_k < len(tr_pos)) & (tr_pos[np.minimum(pos_k, len(tr_pos) - 1)] == ti_arr[r_idx])
        avm_c[r_idx[ok]] = avm_s[pos_k[ok]]
        ok_p = ok & (pos_k >= 1)
        avm_p[r_idx[ok_p]] = avm_s[pos_k[ok_p] - 1]

    v1d = (base["br"] != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((base["sc"] >= 95.0) & v1d, -1e9, base["sc"])

    i1_cut = int(np.searchsorted(px_l["dates"], end_date, side="right")) - 1
    top1_l50, pool_l50, *_ = ref._pick_and_sort_pool(
        df, sc_l51, base["hd"], None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut
    )
    traces_by_bps: dict[int, dict[int, tuple[int, np.ndarray, float, int, int, str, str]]] = {}
    ew_dr_by_bps: dict[int, np.ndarray] = {}
    metrics_check: dict[str, Any] = {}
    top1_pairs: set[tuple[str, str]] = set()
    pool_pairs: set[tuple[str, str]] = set()
    for et, rids in pool_l50.items():
        ds_e = str(px_l["dates"][et])
        if CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
            continue
        for r in rids:
            pool_pairs.add((ds_e, str(df["code6"].iat[r]).zfill(6)))

    for bps in (30, 80, 120):
        cb, cs_f = calc_fee_rates(float(bps))
        tr_map: dict[int, tuple[int, np.ndarray, float, int, int, str, str]] = {}
        day_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        ew_tr: list[dict[str, Any]] = []
        for et, r0 in sorted(top1_l50.items()):
            ds_e = str(px_l["dates"][et])
            if CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
                continue
            m_l = int(df["j"].iat[r0])
            c6_s = str(df["code6"].iat[r0]).zfill(6)
            nm_s = str(df["name"].iat[r0])
            top1_pairs.add((ds_e, c6_s))
            m_px = px_m["c2m"].get(c6_s, -1)
            ex_t, dr, net_r = ref._trace_trade_px(px_l, m_l, et, i1_cut, int(base["hd"][r0]), float(px_l["ao"][et, m_l]), cb, cs_f)
            tr_map[et] = (ex_t, dr, net_r, int(df["sig_ti"].iat[r0]), m_px, c6_s, nm_s)
            for s_i, rv in enumerate(dr):
                if et + s_i <= i1_cut:
                    day_r[et + s_i].append(float(rv))
            ew_tr.append({"entry_date": ds_e, "exit_date": str(px_l["dates"][min(ex_t, i1_cut)]), "ret": float(net_r)})

        traces_by_bps[bps] = tr_map
        ew_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
        ew_dr_by_bps[bps] = ew_dr
        hf = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
        dr1s, hf1s = np.zeros(i1_cut + 1, dtype=np.float64), np.zeros(i1_cut + 1, dtype=np.float64)
        t1s_l, t = [], 0
        while t < i1_cut:
            tr = tr_map.get(t)
            if tr is None:
                t += 1
                continue
            ex_t, d_rets, net_r, *_ = tr
            dur = min(len(d_rets), i1_cut - t + 1)
            dr1s[t : t + dur], hf1s[t : t + dur] = d_rets[:dur], 1.0
            t1s_l.append({"entry_date": str(px_l["dates"][t]), "exit_date": str(px_l["dates"][min(ex_t, i1_cut)]), "ret": float(net_r)})
            t = ex_t + 1
        metrics_check[f"ew_{bps}"] = slice_metrics(px_l["dates"][: i1_cut + 1], ew_dr, hf, px_l["c300_c"][: i1_cut + 1], pd.DataFrame(ew_tr), "2021-01-04", end_date)
        metrics_check[f"1s_{bps}"] = slice_metrics(px_l["dates"][: i1_cut + 1], dr1s, hf1s, px_l["c300_c"][: i1_cut + 1], pd.DataFrame(t1s_l), "2021-01-04", end_date)
        metrics_check[f"1s_{bps}_26"] = slice_metrics(px_l["dates"][int(np.searchsorted(px_l["dates"], "2026-01-01")) : i1_cut + 1], dr1s[int(np.searchsorted(px_l["dates"], "2026-01-01")):], hf1s[int(np.searchsorted(px_l["dates"], "2026-01-01")):], px_l["c300_c"][int(np.searchsorted(px_l["dates"], "2026-01-01")) : i1_cut + 1], pd.DataFrame(t1s_l), "2026-01-01", end_date)

    ref._PX_CACHE.clear()
    del df, px_l, m2, m3, bun, base
    gc.collect()
    return {
        "i1_cut_1202": i1_cut, "traces_by_bps": traces_by_bps, "ew_dr_by_bps": ew_dr_by_bps,
        "metrics_check": metrics_check, "top1_pairs": top1_pairs, "pool_pairs": pool_pairs,
    }


def load_s44_series(px: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct S4.4 daily MTM returns (M2 Hist4Y + M3 Live2Y, 80bps) and trade sets."""
    s44 = pd.read_csv(S44_CSV, dtype={"code6": str})
    s44["code6"] = s44["code6"].astype(str).str.zfill(6)
    sub = s44[s44["model"].isin(["M2_FINAL_S44_CLEAN", "M3_FINAL_S44_CLEAN_Tier0SZ"])].copy()
    dates, d2i, c2m = px["dates"], px["d2i"], px["c2m"]
    T = int(px["T"])
    dr = np.zeros(T, dtype=np.float64)
    hf = np.zeros(T, dtype=bool)
    buy_pairs: set[tuple[str, str]] = set()
    sig_pairs: set[tuple[str, str]] = set()
    for r in sub.itertuples(index=False):
        bd, ed, c6, nr = str(r.buy_date)[:10], str(r.exit_date)[:10], str(r.code6), float(r.net_ret)
        buy_pairs.add((bd, c6))
        sig_pairs.add((str(r.sig_date)[:10], c6))
        t0, t1, m = d2i.get(bd, -1), d2i.get(ed, -1), c2m.get(c6, -1)
        if t0 < 0 or t1 < t0 or m < 0:
            continue
        if t0 == t1:
            dr[t0] = nr
            hf[t0] = True
            continue
        ac_seg = px["ac_ff"][t0 : t1 + 1, m].astype(np.float64)
        px_in = float(px["ao"][t0, m]) if np.isfinite(px["ao"][t0, m]) and px["ao"][t0, m] > 0 else float(ac_seg[0])
        eq = np.ones(t1 - t0 + 1, dtype=np.float64)
        for k in range(len(eq) - 1):
            eq[k] = max(ac_seg[k], 1e-6) / max(px_in, 1e-6)
        eq[-1] = 1.0 + nr
        prev_eq = np.concatenate(([1.0], eq[:-1]))
        dr[t0 : t1 + 1] = eq / np.maximum(prev_eq, 1e-9) - 1.0
        hf[t0 : t1 + 1] = True
    return {"dr": dr, "hf": hf, "buy_pairs": buy_pairs, "sig_pairs": sig_pairs, "n_trades": len(sub)}


def eval_l51_fill_and_yield(
    px: dict[str, Any], df_tr: pd.DataFrame, pool_tr: dict[int, list[int]],
    l51_traces: dict[int, tuple[int, np.ndarray, float, int, int, str, str]],
    exit_mode: str, rt_bps: float, i0: int, i1_cut: int,
    yield_at_0925: bool = True, excl_924: bool = True,
) -> dict[str, Any]:
    """L5.1 1-Slot + Track empty-day fill + unconditional next-day 09:25 yield (ZERO L5.1 core exit edits!)."""
    dates = px["dates"]
    c_b, c_s = calc_fee_rates(rt_bps)
    ht, ao, ac_ff = px["ht"], px["ao"], px["ac_ff"]
    is_zt, sell_o = px["is_zt"], px["sellable_open"]
    d_ma5, d_ma10 = px["tech"]["dist_ma5"], px["tech"]["dist_ma10"]
    jj_arr, sig_arr = df_tr["j"].to_numpy(np.int32), df_tr["sig_ti"].to_numpy(np.int32)
    T_w = i1_cut - i0 + 1

    l51_dr, l51_hf = np.zeros(T_w, dtype=np.float64), np.zeros(T_w, dtype=np.float64)
    l51_taken: list[int] = []
    t = i0
    while t < i1_cut:
        tr = l51_traces.get(t)
        if tr is None or tr[3] < i0:
            t += 1
            continue
        ex_t, d_rets, *_ = tr
        dur = min(len(d_rets), i1_cut - t + 1)
        l51_dr[t - i0 : t - i0 + dur], l51_hf[t - i0 : t - i0 + dur] = d_rets[:dur], 1.0
        l51_taken.append(t)
        t = ex_t + 1

    comb_dr, comb_hf = np.zeros(T_w, dtype=np.float64), np.zeros(T_w, dtype=np.float64)
    is_fix = exit_mode.startswith("FIX_")
    fix_h = int(exit_mode.split("_")[1][:-1]) if is_fix else 0
    hb_map = {
        "MA5_BRK": 60, "MA10_BRK": 60, "NON_ZT": 40, "ZT_MA5": 60,
        "THICK_20_10_H20": 20, "THICK_20_10_H30": 30, "THICK_20_10_H40": 40,
        "L41_E0_15D": 15, "L41_E0_20D": 20, "WAVE_MA10_H25": 25,
    }
    hb = hb_map.get(exit_mode, 20)

    owner, l51_busy_until, f_pos, last_ex = "CASH", -1, None, -1
    l51_comb_ent, fill_trades, n_yields = [], [], 0

    for cur_t in range(i0, i1_cut + 1):
        ds_t = str(dates[cur_t])
        is_924 = excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI)
        if owner == "L51":
            if cur_t <= l51_busy_until:
                continue
            owner = "CASH"

        if owner == "FILL" and f_pos is not None:
            m, px_in, prev_eq = f_pos["m"], f_pos["px_in"], f_pos["prev_eq"]
            l51_sig = l51_traces.get(cur_t) if (cur_t < i1_cut and not is_924) else None
            if yield_at_0925 and l51_sig is not None and l51_sig[3] >= i0:
                if ht[cur_t, m] and sell_o[cur_t, m] and np.isfinite(ao[cur_t, m]) and ao[cur_t, m] > 0:
                    ex_px = float(ao[cur_t, m])
                    end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                    r_ex_d = end_eq / prev_eq - 1.0
                    fill_trades.append({"entry_date": str(dates[f_pos["ent_t"]]), "exit_date": ds_t, "code6": f_pos["code6"], "ret": float(end_eq - 1.0), "reason": "YIELD_L51_0925"})
                    n_yields += 1
                    f_pos = None
                    ex_t, d_rets, *_ = l51_sig
                    dur = min(len(d_rets), i1_cut - cur_t + 1)
                    comb_dr[cur_t - i0] = (1.0 + r_ex_d) * (1.0 + d_rets[0]) - 1.0
                    if dur > 1:
                        comb_dr[cur_t - i0 + 1 : cur_t - i0 + dur] = d_rets[1:dur]
                    comb_hf[cur_t - i0 : cur_t - i0 + dur] = 1.0
                    l51_busy_until, owner = ex_t, "L51"
                    l51_comb_ent.append(cur_t)
                    continue
            need_open = f_pos["pending"] or (is_fix and (cur_t - f_pos["ent_t"]) >= fix_h)
            if need_open and ht[cur_t, m] and sell_o[cur_t, m] and np.isfinite(ao[cur_t, m]) and ao[cur_t, m] > 0:
                ex_px = float(ao[cur_t, m])
                end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                comb_dr[cur_t - i0] = end_eq / prev_eq - 1.0
                comb_hf[cur_t - i0] = 1.0
                fill_trades.append({"entry_date": str(dates[f_pos["ent_t"]]), "exit_date": ds_t, "code6": f_pos["code6"], "ret": float(end_eq - 1.0), "reason": f_pos["reason"]})
                f_pos, owner, last_ex = None, "CASH", cur_t
                continue
            cur_ac = float(ac_ff[cur_t, m]) if (ht[cur_t, m] and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0) else f_pos["last_ac"]
            f_pos["last_ac"] = cur_ac
            end_eq = cur_ac / (px_in * (1.0 + c_b))
            comb_dr[cur_t - i0] = end_eq / prev_eq - 1.0
            comb_hf[cur_t - i0] = 1.0
            f_pos["prev_eq"] = end_eq
            if cur_t == i1_cut:
                end_fin = (cur_ac * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                comb_dr[cur_t - i0] = (1.0 + comb_dr[cur_t - i0]) * (end_fin / end_eq) - 1.0
                fill_trades.append({"entry_date": str(dates[f_pos["ent_t"]]), "exit_date": ds_t, "code6": f_pos["code6"], "ret": float(end_fin - 1.0), "reason": "END_CUT"})
                f_pos, owner = None, "CASH"
                continue
            if not is_fix and not f_pos["pending"]:
                cr = cur_ac / px_in - 1.0
                f_pos["pk"] = max(f_pos["pk"], cr)
                age = cur_t - f_pos["ent_t"] + 1
                zt_d = bool(is_zt[cur_t, m])
                dm5 = float(d_ma5[cur_t, m]) if np.isfinite(d_ma5[cur_t, m]) else 0.0
                dm10 = float(d_ma10[cur_t, m]) if np.isfinite(d_ma10[cur_t, m]) else 0.0
                pk = f_pos["pk"]
                trig, rsn = False, f_pos["reason"]
                if exit_mode == "NON_ZT":
                    trig = (not zt_d and ht[cur_t, m]) or age >= hb
                    rsn = "NON_ZT" if not zt_d else "MAX_HB"
                elif exit_mode == "MA5_BRK":
                    trig = (not zt_d and ht[cur_t, m] and age >= 2 and dm5 < -0.002) or age >= hb
                    rsn = "MA5_BRK" if age < hb else "MAX_HB"
                elif exit_mode == "MA10_BRK":
                    trig = (not zt_d and ht[cur_t, m] and age >= 2 and dm10 < -0.002) or age >= hb
                    rsn = "MA10_BRK" if age < hb else "MAX_HB"
                elif exit_mode == "ZT_MA5":
                    trig = (not (zt_d and age < hb)) and ((not zt_d and ht[cur_t, m] and age >= 2 and dm5 < -0.002) or age >= hb)
                    rsn = "ZT_MA5_BRK" if age < hb else "MAX_HB"
                elif exit_mode.startswith("THICK_20_10_") or exit_mode.startswith("L41_E0_"):
                    dd_lim = 0.09 if exit_mode.startswith("L41_E0_") else 0.10
                    zt_pad = 3 if exit_mode.startswith("L41_E0_") else 5
                    trig = (not (zt_d and age < hb + zt_pad)) and ((not zt_d and age >= 4 and pk >= 0.20 and cr < pk - dd_lim and dm5 < -0.002) or age >= hb)
                    rsn = "THICK_TRAIL" if age < hb else "MAX_HB"
                elif exit_mode == "WAVE_MA10_H25":
                    trig = (not (zt_d and age < hb + 5)) and ((not zt_d and age >= 4 and pk >= 0.15 and cr < pk - 0.12 and dm10 < -0.002) or age >= hb)
                    rsn = "WAVE_TRAIL" if age < hb else "MAX_HB"
                if trig:
                    f_pos["pending"], f_pos["reason"] = True, rsn
            continue

        if owner == "CASH" and cur_t < i1_cut and (not is_924):
            l51_sig = l51_traces.get(cur_t)
            if l51_sig is not None and l51_sig[3] >= i0 and (cur_t > last_ex):
                ex_t, d_rets, *_ = l51_sig
                dur = min(len(d_rets), i1_cut - cur_t + 1)
                comb_dr[cur_t - i0 : cur_t - i0 + dur] = d_rets[:dur]
                comb_hf[cur_t - i0 : cur_t - i0 + dur] = 1.0
                l51_busy_until, owner = ex_t, "L51"
                l51_comb_ent.append(cur_t)
                continue
            if (cur_t > last_ex) and (cur_t in pool_tr):
                r_c = next((int(rid) for rid in pool_tr[cur_t] if int(sig_arr[rid]) >= i0), -1)
                if r_c >= 0:
                    m = int(jj_arr[r_c])
                    px_in = float(ao[cur_t, m])
                    cur_ac = float(ac_ff[cur_t, m]) if (ht[cur_t, m] and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0) else px_in
                    end_eq = cur_ac / (px_in * (1.0 + c_b))
                    comb_dr[cur_t - i0], comb_hf[cur_t - i0] = end_eq - 1.0, 1.0
                    f_pos = {"m": m, "ent_t": cur_t, "px_in": px_in, "last_ac": cur_ac, "prev_eq": end_eq, "pk": cur_ac / px_in - 1.0, "pending": False, "reason": "OPEN_EX", "code6": str(df_tr["code6"].iat[r_c])}
                    if not is_fix:
                        cr0, zt0 = cur_ac / px_in - 1.0, bool(is_zt[cur_t, m])
                        if exit_mode == "NON_ZT" and (not zt0 and ht[cur_t, m]):
                            f_pos["pending"], f_pos["reason"] = True, "NON_ZT"
                    owner = "FILL"
    return {
        "l51_dr": l51_dr, "l51_hf": l51_hf, "comb_dr": comb_dr, "comb_hf": comb_hf,
        "n_l51_base": len(l51_taken), "n_l51_comb": len(l51_comb_ent),
        "n_l51_disp": len(set(l51_taken) - set(l51_comb_ent)),
        "n_yields": n_yields, "fill_trades": fill_trades,
    }


def audit_integration(
    nm: str, px: dict[str, Any], df_tr: pd.DataFrame, pool_1202: dict[int, list[int]],
    ew1_dr_80_1202: np.ndarray, tr_ew1_80_1202: pd.DataFrame, tr_pool_80_1202: pd.DataFrame,
    exit_mode: str, l51_data: dict[str, Any], s44_data: dict[str, Any],
) -> dict[str, Any]:
    """Compute correlation & overlap vs L5.1 and S4.4, plus L5.1 empty-day fill impact (30/80/120bps)."""
    i1_1202 = int(l51_data["i1_cut_1202"])
    dates = px["dates"][: i1_1202 + 1]
    c300 = px["c300_c"][: i1_1202 + 1]
    m_ex924 = ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))

    def _corr_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        x, y = a[m_ex924], b[m_ex924]
        ca = float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else 0.0
        ma = (np.abs(x) > 1e-12) | (np.abs(y) > 1e-12)
        c_act = float(np.corrcoef(x[ma], y[ma])[0, 1]) if (ma.sum() > 10 and np.std(x[ma]) > 1e-12 and np.std(y[ma]) > 1e-12) else 0.0
        return round(ca, 4), round(c_act, 4)

    c_l51_all, c_l51_act = _corr_pair(ew1_dr_80_1202[: i1_1202 + 1], l51_data["ew_dr_by_bps"][80][: i1_1202 + 1])
    c_s44_all, c_s44_act = _corr_pair(ew1_dr_80_1202[: i1_1202 + 1], s44_data["dr"][: i1_1202 + 1])

    tr_top1_p = set(zip(tr_ew1_80_1202["entry_date"].astype(str), tr_ew1_80_1202["code6"].astype(str))) if not tr_ew1_80_1202.empty else set()
    tr_pool_p = set(zip(tr_pool_80_1202["entry_date"].astype(str), tr_pool_80_1202["code6"].astype(str))) if not tr_pool_80_1202.empty else set()

    fill_rows: list[dict[str, Any]] = []
    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    for bps in (30, 80, 120):
        l51_tr = l51_data["traces_by_bps"][bps]
        ry = eval_l51_fill_and_yield(px, df_tr, pool_1202, l51_tr, exit_mode, float(bps), 0, i1_1202, True, True)
        rn = eval_l51_fill_and_yield(px, df_tr, pool_1202, l51_tr, exit_mode, float(bps), 0, i1_1202, False, True)
        for wnm, lo, hi in [("IS", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"), ("OOS26_1202", "2026-01-01", "2026-12-02"), ("FULL_1202", "2021-01-04", "2026-12-02")]:
            if wnm == "OOS26_1202":
                ry_w = eval_l51_fill_and_yield(px, df_tr, pool_1202, l51_tr, exit_mode, float(bps), i0_26, i1_1202, True, True)
                rn_w = eval_l51_fill_and_yield(px, df_tr, pool_1202, l51_tr, exit_mode, float(bps), i0_26, i1_1202, False, True)
                d_s, c_s = dates[i0_26 : i1_1202 + 1], c300[i0_26 : i1_1202 + 1]
                mb = slice_metrics(d_s, ry_w["l51_dr"], ry_w["l51_hf"], c_s, pd.DataFrame(), lo, hi, True)
                my = slice_metrics(d_s, ry_w["comb_dr"], ry_w["comb_hf"], c_s, pd.DataFrame(), lo, hi, True)
                mn = slice_metrics(d_s, rn_w["comb_dr"], rn_w["comb_hf"], c_s, pd.DataFrame(), lo, hi, True)
                disp_y, yld_n, fill_n = ry_w["n_l51_disp"], ry_w["n_yields"], len(ry_w["fill_trades"])
            else:
                mb = slice_metrics(dates, ry["l51_dr"], ry["l51_hf"], c300, pd.DataFrame(), lo, hi, True)
                my = slice_metrics(dates, ry["comb_dr"], ry["comb_hf"], c300, pd.DataFrame(), lo, hi, True)
                mn = slice_metrics(dates, rn["comb_dr"], rn["comb_hf"], c300, pd.DataFrame(), lo, hi, True)
                disp_y, yld_n, fill_n = ry["n_l51_disp"], ry["n_yields"], len(ry["fill_trades"])
            fill_rows.append({
                "Track": nm, "bps": bps, "Window": wnm,
                "L51_Base": mb["mult"], "L51_MDD": mb["mdd_pct"], "L51_InMkt": mb["in_mkt_pct"],
                "Fill_Yield": my["mult"], "Fill_Yield_MDD": my["mdd_pct"], "Fill_Yield_InMkt": my["in_mkt_pct"],
                "Fill_NoYield": mn["mult"], "Fill_NoYield_MDD": mn["mdd_pct"],
                "n_disp": disp_y, "n_yields": yld_n, "n_fills": fill_n,
            })

    return {
        "track": nm,
        "corr_l51_all_80bps": c_l51_all, "corr_l51_act_80bps": c_l51_act,
        "corr_s44_all_80bps": c_s44_all, "corr_s44_act_80bps": c_s44_act,
        "n_top1_trades_1202": len(tr_top1_p), "n_pool_trades_1202": len(tr_pool_p),
        "overlap_top1_vs_l51_top1": len(tr_top1_p & l51_data["top1_pairs"]),
        "overlap_pool_vs_l51_pool": len(tr_pool_p & l51_data["pool_pairs"]),
        "overlap_top1_vs_s44": len(tr_top1_p & s44_data["buy_pairs"]),
        "overlap_pool_vs_s44": len(tr_pool_p & s44_data["buy_pairs"]),
        "fill_rows": fill_rows,
    }
