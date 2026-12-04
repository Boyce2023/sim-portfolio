#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_scorers_and_ml.py — Exact Track-A (Pre2021_FeatureParity) Scorers, Frozen 2024-12-31 ML Overlays,
and Feature Coverage Auditor across 2016-01-04 .. 2026-11-26.

Zero yfinance (D12). Zero lookahead. Zero refitting on 2016-2020.
"""
from __future__ import annotations

import bisect
import datetime
import math
import pickle
import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

import _panel_engine as pe


CSRC_PURE_OUTSIDER = {
    "A01", "A02", "A03", "A04", "A05",
    "D44", "D45", "D46",
    "E47", "E48", "E49", "E50",
    "F51", "F52",
    "G53", "G54", "G55", "G56", "G58", "G59",
    "H61", "H62",
    "K70",
    "L72", "N77", "N78",
    "C13", "C14", "C15", "C17", "C18", "C19", "C20", "C21", "C22",
}
HARD_TECH_RE = re.compile(
    r"(?:机器人|减速器|工业母机|芯片|半导体|光通信|算力|人工智能|AI|软件|信创|华为|消费电子|PCB|通信|数据|数字|智能驾驶|无人驾驶)"
)


def _cnt_ts(arr: list[str] | None, lo: str, hi_ex: str) -> int:
    if not arr:
        return 0
    return max(0, bisect.bisect_left(arr, hi_ex) - bisect.bisect_left(arr, lo))


def _get_lock_pit(anc: dict[str, Any], c6: str, sig_dt: str, default_val: float | None = None) -> float | None:
    recs = anc["holders"].get(c6)
    if not recs:
        return default_val
    valid = [x for x in recs if x[0] <= sig_dt]
    if not valid:
        return default_val
    best = max(valid, key=lambda x: (x[1], x[0]))
    return float(np.clip(best[2], 0.0, 95.0))


def _get_csrc_pit(anc: dict[str, Any], c6: str, sig_dt: str) -> str:
    ivs = anc["csrc_pit"].get(c6)
    if ivs:
        chosen = ""
        for sd, ed, ind in ivs:
            if sd <= sig_dt <= ed:
                return ind
            if sd <= sig_dt:
                chosen = ind
        if chosen:
            return chosen
    return anc["csrc_static"].get(c6, "")


def _get_xq_2d(anc: dict[str, Any], c6: str, d1_dt: str, buy_dt: str) -> int:
    return _cnt_ts(anc["xq_ts_map"].get(c6), f"{d1_dt} 00:00:00", f"{buy_dt} 09:25:00")


def _get_xq_1d_3d_1y(anc: dict[str, Any], d2i_cal: dict[str, int], c6: str, buy_dt: str) -> tuple[float, float, float]:
    xa = anc["xq_eff_map"].get(c6)
    bi = d2i_cal.get(buy_dt, -1)
    if xa is None or bi < 0:
        return 0.0, 0.0, 0.0
    r = int(np.searchsorted(xa, bi, side="right"))
    l1 = int(np.searchsorted(xa, bi, side="left"))
    l3 = int(np.searchsorted(xa, bi - 2, side="left"))
    l1y = int(np.searchsorted(xa, bi - 242, side="left"))
    r1y = int(np.searchsorted(xa, bi - 5, side="left"))
    return float(r - l1), float(r - l3), float(max(0, r1y - l1y))


def _has_tox_reg_pit(anc: dict[str, Any], c6: str, sig_dt: str, buy_dt: str) -> tuple[bool, bool, bool, bool, bool]:
    """Check causal CNINFO notices (active 2020-09-11+ only; returns False before that)."""
    if sig_dt < "2020-09-11":
        return False, False, False, False, False
    sd_ts = datetime.date.fromisoformat(sig_dt)
    cut90 = f"{(sd_ts - datetime.timedelta(days=90)).isoformat()} 00:00:00"
    cut10 = f"{(sd_ts - datetime.timedelta(days=10)).isoformat()} 00:00:00"
    cut5 = f"{(sd_ts - datetime.timedelta(days=5)).isoformat()} 00:00:00"
    end_ts = f"{buy_dt} 09:25:00"
    tox = _cnt_ts(anc["tox_ts"].get(c6), cut90, end_ts) > 0
    reg = _cnt_ts(anc["reg_ts"].get(c6), cut10, end_ts) > 0
    hard = _cnt_ts(anc["hard_ts"].get(c6), cut5, end_ts) > 0
    ma = _cnt_ts(anc["ma_ts"].get(c6), cut5, end_ts) > 0
    earn = _cnt_ts(anc["earn_ts"].get(c6), cut5, end_ts) > 0
    return tox, reg, hard, ma, earn


class _OHCausalEngine:
    """Fast per-ticker cached exact RD030 causal OH engine (<0.01ms/query)."""

    def __init__(self, arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]]) -> None:
        self.arrs = arrs
        self.tk_ranges = tk_ranges
        self._tk_cache: dict[str, tuple] = {}

    def _build_ticker(self, tk: str) -> tuple:
        s_row, e_row = self.tk_ranges[tk]
        izt = self.arrs["is_zt"][s_row:e_row]
        d_idx = self.arrs["d_idx"][s_row:e_row]
        ac_list = self.arrs["adj_c"][s_row:e_row].tolist()
        d_list = d_idx.tolist()
        n = len(d_list)

        zt_b = np.flatnonzero(izt).tolist()
        zt_m = [d_list[b] for b in zt_b]
        stk_at_zt = [0] * len(zt_b)
        for j, b in enumerate(zt_b):
            stk_at_zt[j] = (stk_at_zt[j - 1] + 1) if (j > 0 and zt_b[j - 1] == b - 1) else 1

        # Precompute strictly causal trap completions (b_complete, d_idx_complete) across full ticker span
        trap_b: list[int] = []
        trap_m: list[int] = []
        state = 0
        anc_s = 0
        pk = 0.0
        for b in range(20, n):
            acb = ac_list[b]
            if state == 0:
                lo_i = anc_s if anc_s > b - 20 else b - 20
                if b > lo_i:
                    mn = min(ac_list[lo_i:b])
                    if mn > 0.0 and (acb / mn - 1.0) >= 0.30:
                        state = 1
                        pk = acb
            else:
                if acb > pk:
                    pk = acb
                elif pk > 0.0 and (acb / pk - 1.0) <= -0.25:
                    trap_b.append(b)
                    trap_m.append(d_list[b])
                    state = 0
                    anc_s = b + 1

        tup = (s_row, d_list, izt, zt_b, zt_m, stk_at_zt, trap_b, trap_m)
        self._tk_cache[tk] = tup
        return tup

    def query(self, tk: str, buy_row: int) -> dict[str, float]:
        tup = self._tk_cache.get(tk) or self._build_ticker(tk)
        s_row, d_list, izt, zt_b, zt_m, stk_at_zt, trap_b, trap_m = tup
        n = buy_row - s_row
        if n <= 0:
            return {
                "oh_waves_3y_g20": 0.0, "oh_waves_3y_g15": 0.0, "oh_streak3_waves_3y": 0.0,
                "oh_trap_waves_3y": 0.0, "oh_active_years_5y": 0.0,
                "oh_cool_days_since_last_zt": 180.0, "abn_max_streak_30d_t1": 0.0,
                "max_s_1y": 0, "max_s_3y": 0,
            }

        m_T = int(self.arrs["d_idx"][buy_row])
        # Max streak in last 30 bars <= sig_row
        lo30 = max(0, n - 30)
        max_s30 = 0
        cur_s = 0
        for j in range(lo30, n):
            cur_s = (cur_s + 1) if izt[j] else 0
            if cur_s > max_s30:
                max_s30 = cur_s

        z_end = bisect.bisect_left(zt_b, n)
        if z_end == 0:
            return {
                "oh_waves_3y_g20": 0.0, "oh_waves_3y_g15": 0.0, "oh_streak3_waves_3y": 0.0,
                "oh_trap_waves_3y": 0.0, "oh_active_years_5y": 0.0,
                "oh_cool_days_since_last_zt": 180.0, "abn_max_streak_30d_t1": float(max_s30),
                "max_s_1y": 0, "max_s_3y": 0,
            }

        if (n - zt_b[z_end - 1]) <= 5:
            ws = z_end - 1
            while ws > 0 and (zt_b[ws] - zt_b[ws - 1]) <= 5:
                ws -= 1
            cutoff_bar = zt_b[ws] - 1
            z_end_ex = ws
        else:
            cutoff_bar = n - 1
            z_end_ex = z_end
        m_cut = d_list[cutoff_bar] if cutoff_bar >= 0 else -1

        w3_g20 = w3_g15 = w3_stk3 = ay5 = max_s_1y = max_s_3y = 0
        cool_zt = 180.0
        if z_end_ex > 0 and m_cut >= 0:
            cool_zt = float(max(0, m_T - 1 - zt_m[z_end_ex - 1]))
            lo3y_m = m_T - 750
            lo1y_m = m_T - 250
            z3 = bisect.bisect_left(zt_m, lo3y_m, 0, z_end_ex)
            if z_end_ex > z3:
                w3_g20 = 1
                w3_g15 = 1
                for j in range(z3 + 1, z_end_ex):
                    gap = zt_m[j] - zt_m[j - 1]
                    if gap >= 20:
                        w3_g20 += 1
                    if gap >= 15:
                        w3_g15 += 1
            last_s3_m = -9999
            for j in range(z3, z_end_ex):
                mj = zt_m[j]
                sj = stk_at_zt[j]
                if sj > max_s_3y:
                    max_s_3y = sj
                if mj >= lo1y_m and sj > max_s_1y:
                    max_s_1y = sj
                if sj == 3 and (mj - last_s3_m) >= 15:
                    w3_stk3 += 1
                    last_s3_m = mj
            for sl in range(5):
                lo_s = m_T - 250 * (sl + 1)
                hi_s = min(m_T - 250 * sl - 1, m_cut)
                if hi_s >= lo_s:
                    if bisect.bisect_right(zt_m, hi_s, 0, z_end_ex) > bisect.bisect_left(zt_m, lo_s, 0, z_end_ex):
                        ay5 += 1

        # O(log K) causal trap count inside [m_T - 750 .. cutoff_bar]
        trap3 = 0
        if cutoff_bar >= 20 and trap_b:
            t_hi = bisect.bisect_right(trap_b, cutoff_bar)
            t_lo = bisect.bisect_left(trap_m, m_T - 750, 0, t_hi)
            trap3 = max(0, t_hi - t_lo)

        return {
            "oh_waves_3y_g20": float(w3_g20),
            "oh_waves_3y_g15": float(w3_g15),
            "oh_streak3_waves_3y": float(w3_stk3),
            "oh_trap_waves_3y": float(trap3),
            "oh_active_years_5y": float(ay5),
            "oh_cool_days_since_last_zt": float(cool_zt),
            "abn_max_streak_30d_t1": float(max_s30),
            "max_s_1y": int(max_s_1y),
            "max_s_3y": int(max_s_3y),
        }


def _score_frozen_card_row(row: dict[str, float], card: dict) -> int:
    tot = 0
    for f in card.get("factors", []):
        fn = f["name"]
        v = row.get(fn, np.nan)
        if v is None or not np.isfinite(float(v)):
            tot += int(f["nan_pt"])
            continue
        xv = float(v)
        ed = f["edges"]
        pts = f["bin_pts"]
        if f.get("is_discrete"):
            idx = int(np.argmin(np.abs(xv - np.asarray(ed, dtype=float))))
            tot += int(pts[idx])
        elif len(ed) == 1:
            tot += int(pts[1 if xv > float(ed[0]) else 0])
        else:
            tot += int(pts[0 if xv <= float(ed[0]) else (1 if xv <= float(ed[1]) else 2)])
    return int(tot)


def score_2to3_frozen_ml_delta(row: dict[str, float], frozen_ml: dict[str, Any]) -> int:
    """Evaluate exact frozen 2024-12-31 `card23_m2_cold45_d15` on cold days (mkt10 < 45)."""
    card = frozen_ml["card23_m2_cold45_d15"]
    used = {f["name"]: f for f in card["factors"]}
    tot = 0
    for pm in card.get("dyn_pairs_meta", []):
        pn = pm["name"]
        if pn not in used:
            continue
        ca = pm["col_a_name"]
        cb = pm["col_b_name"]
        va = row.get(ca, np.nan)
        vb = row.get(cb, np.nan)
        xa = float(va) if (va is not None and np.isfinite(float(va))) else float(pm["med_a"])
        xb = float(vb) if (vb is not None and np.isfinite(float(vb))) else float(pm["med_b"])
        ha = xa > float(pm["thr_a"])
        hb = xb > float(pm["thr_b"])
        tag = pm["tag"]
        if tag == "HiHi": dv = 1.0 if (ha and hb) else 0.0
        elif tag == "HiLo": dv = 1.0 if (ha and (not hb)) else 0.0
        elif tag == "LoHi": dv = 1.0 if ((not ha) and hb) else 0.0
        elif tag == "LoLo": dv = 1.0 if ((not ha) and (not hb)) else 0.0
        else:
            za = max(-3.0, min(3.0, (xa - float(pm["med_a"])) / float(pm["iqr_a"]))) * float(pm["sgn_a"])
            zb = max(-3.0, min(3.0, (xb - float(pm["med_b"])) / float(pm["iqr_b"]))) * float(pm["sgn_b"])
            dv = za * zb
        f = used[pn]
        ed = f["edges"]
        pts = f["bin_pts"]
        if f.get("is_discrete"):
            idx = int(np.argmin(np.abs(dv - np.asarray(ed, dtype=float))))
            tot += int(pts[idx])
        elif len(ed) == 1:
            tot += int(pts[1 if dv > float(ed[0]) else 0])
        else:
            tot += int(pts[0 if dv <= float(ed[0]) else (1 if dv <= float(ed[1]) else 2)])
    return int(tot)


def score_3to4_frozen_m4_bl(row: dict[str, float], frozen_ml: dict[str, Any]) -> bool:
    """Return True if blocked by frozen 2024-12-31 `card34_m4_bl15`."""
    m_mn = frozen_ml["card34_m4_bl15"]
    base_meta = m_mn["base_meta"]
    rules = m_mn["rules"]
    thr = max(1.0, float(m_mn["q_cuts"]["q85"]))
    lits = np.zeros(2 * len(base_meta), dtype=bool)
    for m in base_meta:
        bi = int(m["base_idx"])
        v = row.get(m["name"], np.nan)
        xv = float(v) if (v is not None and np.isfinite(float(v))) else float(m["med"])
        hi = xv > float(m["thr"])
        lits[2 * bi] = hi
        lits[2 * bi + 1] = (not hi)
    tot = 0.0
    for r in rules:
        if all(lits[2 * int(li) + int(s)] for li, s in r["lits"]):
            tot += float(r["pts"])
    return bool(tot >= thr)


def score_20cm_frozen_stack_delta(row: dict[str, float], frozen_ml: dict[str, Any]) -> float:
    """Evaluate exact frozen 2024-12-31 `stack_c50_avg` delta over v20_cold50."""
    d_cb = _score_frozen_card_row(row, frozen_ml["card20_cb15"])
    d_mn = _score_frozen_card_row(row, frozen_ml["card20_mn15"])
    # 3-way rules
    r3_row = {}
    for r in frozen_ml["rules_3way_20"]:
        hit = True
        for t in r["terms"]:
            v = row.get(t["name"], np.nan)
            xv = float(v) if (v is not None and np.isfinite(float(v))) else float(t["med"])
            cond = (xv > float(t["thr"])) if int(t["state"]) == 1 else (xv <= float(t["thr"]))
            if not cond:
                hit = False
                break
        r3_row[r["name"]] = 1.0 if hit else 0.0
    d_3w = _score_frozen_card_row(r3_row, frozen_ml["card20_3w12"])
    return float(np.round((d_cb + d_mn + d_3w) / 3.0))


def _calc_tight100_200_hist(arrs: dict[str, np.ndarray], s_row: int, b_row: int, idx_map: dict[str, float]) -> float | None:
    """Exact 4to5 min(10d 100% dev, 30d 200% dev) hard ceiling price frozen at sig_dt (b_row - 1)."""
    sig_r = b_row - 1
    if sig_r <= s_row:
        return None
    dt_v = arrs["dt"]
    cl_v = arrs["close"]
    adjf_v = arrs["adjf"]
    ir = idx_map.get(str(dt_v[sig_r]))
    if not ir or ir <= 0:
        return None
    cur_adjf = float(adjf_v[sig_r])
    p100 = 1e12
    p200 = 1e12
    found = False
    for k in range(1, min(10, sig_r - s_row) + 1):
        b = sig_r - k
        bi = idx_map.get(str(dt_v[b]))
        if bi and bi > 0 and float(cl_v[b]) > 0:
            bc_raw = float(cl_v[b]) * (float(adjf_v[b]) / cur_adjf)
            p100 = min(p100, bc_raw * (1.0 + ir / bi))
            found = True
    for k in range(1, min(30, sig_r - s_row) + 1):
        b = sig_r - k
        bi = idx_map.get(str(dt_v[b]))
        if bi and bi > 0 and float(cl_v[b]) > 0:
            bc_raw = float(cl_v[b]) * (float(adjf_v[b]) / cur_adjf)
            p200 = min(p200, bc_raw * (2.0 + ir / bi))
            found = True
    return min(p100, p200) if found else None


def _score_3to4_pool(cand_rows: list[dict[str, Any]], arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]], frozen_ml: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple[str, str], float]]:
    """Score Raw_3to4, 3to4_NoML, and 3to4_WithML_M4Bl15 cleanly."""
    if not cand_rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    df = pd.DataFrame(cand_rows)
    # Daily top1 3-board open rank across buyable candidates on each buy_date
    max_op_by_dt = df[df["buyable_open"]].groupby("buy_date")["open_pct"].max().to_dict()

    raw_list, noml_list, withml_list = [], [], []
    skel_scores: dict[tuple[str, str], float] = {}
    for r in df.to_dict("records"):
        bd = r["buy_date"]
        max_op = max_op_by_dt.get(bd, -9.9)
        is_top1 = bool(r["buyable_open"] and r["open_pct"] >= max_op - 1e-6)
        r["is_top1_3b_open"] = is_top1

        # Simulate Daily-Bar execution once for Raw & passing pools
        if r["open_pct"] >= 0.065:
            buy_px = r["open_raw"]
            bh = 925
            untrig = False
        else:
            trig_px = min(r["zt_px"], round(r["pre_c"] * 1.065, 2))
            if r["high_raw"] >= trig_px:
                buy_px = max(r["open_raw"], min(r["high_raw"], trig_px))
                bh = 945
                untrig = False
            else:
                buy_px = r["open_raw"]
                bh = 1030
                untrig = True

        if not untrig:
            ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], buy_px, 0.0030)
            ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], buy_px, 0.0080)
        else:
            ex30 = {"exit_date": bd, "exit_hhmm": 1030, "net_ret": 0.0, "mtm_pairs": [], "exit_reason": "untrig"}
            ex80 = ex30

        base_rec = {
            "strategy": "3to4", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": bh,
            "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
            "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": untrig,
            "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
            "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
            "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
        }
        if not untrig:
            raw_list.append({**base_rec, "score": 78.0, "tier": "3to4_Raw"})

        if r["prev_is_yizi"] or r["has_tox"] or r["has_reg"] or (not (0.030 <= float(r["open_pct"]) <= 0.092)):
            continue

        # Track A V4.0 Scorecard (unobservable tape/LHB/reg = 0 neutral)
        sc = 78
        if not is_top1: sc -= 12
        lock_ok = (r["lock_top10"] >= 45.0) or (r["real_free_mcap"] >= 45.0)
        if not lock_ok: sc -= 10
        to = r["prev_to"]
        if not (8.5 <= to <= 31.0): sc -= 10
        elif 9.5 <= to <= 28.0: sc += 3
        if r["px_d3"] <= 20.0: sc += 8
        if r["mkt_max_board"] <= 4: sc += 8
        if r["p_elo"] >= 115.0: sc += 3
        if 35 <= r["mkt_zt_prev"] <= 85: sc += 5
        if r["fb_ho_cnt"] >= 2 and r["fb_yz_cnt"] == 0: sc += 4
        if r["fb_yz_cnt"] >= 1: sc -= 7
        if r["peers_open_avg"] < -0.015: sc -= 10
        if r["prev_3b_dt_cnt"] == 0: sc += 3
        elif r["prev_3b_dt_cnt"] >= 2: sc -= 4
        if r["csi_1d_prev"] <= -0.020 or r["csi_5d_prev"] <= -0.030: sc -= 8
        if int(bd[5:7]) in (1, 5): sc -= 4
        if r["pos20_d0"] <= 0.40: sc += 5
        if r["xq_cnt_2d"] >= 4: sc -= 15

        skel_scores[(bd, r["ticker"])] = float(sc)
        if sc < 90:
            continue
        tier_s = "3to4_S(>=102)" if sc >= 102 else "3to4_A(90-101)"
        rec_noml = {**base_rec, "score": float(sc), "tier": tier_s}
        noml_list.append(rec_noml)

        # Frozen 2024-12-31 m4_4way_bl15 check (unobservable s34_af_08/yz_lhb/comm_actm set neutral 0)
        ml_row = {
            "mkt10_zt_est_t1": float(r["mkt10_zt_prev"]),
            "yz_lhb_net_yi_t1": 0.0,
            "L1_dt_cnt_t1": float(r["mkt_dt_prev"]),
            "nt_big4_oil_ret_t1": float(r["nt_big4_oil_ret_t1"]),
            "w24_xq_1y_pre": float(r["w24_xq_1y_pre"]),
            "oh_waves_3y_g20": float(r["oh_waves_3y_g20"]),
            "oh_comm_active_month_ratio_1y": float(r["oh_comm_actm_1y"]),
            "s34_af_08": 0.0,
            "oh_trap_waves_3y": float(r["oh_trap_waves_3y"]),
            "oh_active_years_5y": float(r["oh_active_years_5y"]),
        }
        if not score_3to4_frozen_m4_bl(ml_row, frozen_ml):
            withml_list.append(rec_noml)

    return pd.DataFrame(raw_list), pd.DataFrame(noml_list), pd.DataFrame(withml_list), skel_scores


def _score_2to3_pool(cand_rows: list[dict[str, Any]], arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]], frozen_ml: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score Raw_2to3, 2to3_NoML, and 2to3_OrigML (frozen 2024-12-31 10 rules on cold days < 45)."""
    if not cand_rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    raw_list, noml_list, origml_list = [], [], []
    for r in cand_rows:
        bd = r["buy_date"]
        ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], r["open_raw"], 0.0030)
        ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], r["open_raw"], 0.0080)
        base_rec = {
            "strategy": "2to3", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": 925,
            "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
            "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": False,
            "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
            "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
            "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
        }
        raw_list.append({**base_rec, "score": 60.0, "tier": "2to3_Raw"})

        op_chk = float(r["open_pct"])
        if r["prev_is_yizi"] or (not (-0.065 <= op_chk <= 0.025)) or r["has_tox"] or r["has_reg"] or r["plate_sz"] >= 15:
            continue

        b01 = int(r["b01_hhi_low_q25"])
        top1_sh = float(r["raw_top1_share"])
        p12 = float(r["mkt_p12_prev"])
        p23 = float(r["mkt_p23_prev"])
        maxb = int(r["mkt_max_board"])
        rk_noev = int(r["plate_rk_noev"])
        psz = int(r["plate_sz"])
        s_elo = float(r["d2_s_elo"])
        p3b = int(r["plate_3b_cnt"])
        xq_cnt = int(r["xq_cnt_tot"])
        d2_lp = float(r["d2_low_pct"])
        pos20 = float(r["pos20_d0"])
        rturn = r["d2_real_turn"]
        lock_v = r["lock_top10"]
        op = float(r["open_pct"])

        elo_ice = (s_elo <= 95.0)
        mid_warm = (3 <= rk_noev <= 7) or (2 <= psz <= 6)
        hot_crowd = ((rk_noev <= 2) and (psz >= 7)) or (psz >= 12)
        both_low = (p12 < 0.18) and (p23 < 0.28)
        p4_4 = (
            -8 if (rturn is not None and rturn < 15.0)
            else (8 if (lock_v is not None and rturn is not None and lock_v >= 50.0 and 25.0 <= rturn <= 65.0)
                  else (5 if (lock_v is not None and rturn is not None and lock_v >= 50.0 and 15.0 <= rturn < 25.0) else 0))
        )
        # Note: in fast_2to3_today, if rturn is None -> rturn_lt15 defaults to 30.0 (not <15), lock_v defaults to 0 -> p4_4 = 0! Exact match!

        sc = 60
        if r["has_kpl"]:
            sc += (6 if b01 == 1 else (-10 if top1_sh >= 0.30 else 0))
            sc += (-10 if hot_crowd else (5 if mid_warm else 0))
            sc += (8 if elo_ice else 0)
            sc += (-8 if p3b >= 1 else 0)
        sc += (8 if both_low else (5 if p23 < 0.28 else 0))
        sc += (6 if maxb <= 3 else 0)
        sc += (0 if xq_cnt == 0 else (-18 if xq_cnt >= 4 else -10))
        sc += (6 if d2_lp <= -0.02 else 0)
        sc += (6 if pos20 <= 0.40 else 0)
        sc += p4_4
        if r["u1_outsider"]: sc += 4
        if r["u2_own_new"]: sc += 4
        if r["u3_dying"]: sc -= 8
        if r["d1_is_yizi"]: sc -= 6
        if op < 0.0: sc += 5

        if sc >= 90:
            noml_list.append({**base_rec, "score": float(sc), "tier": "2to3_S(>=96)" if sc >= 96 else "2to3_A(90-95)"})

        # OrigML: apply 10 frozen pairwise rules when mkt10_zt_cnt < 45
        ml_delta = 0
        if r["mkt10_zt_prev"] < 45.0:
            ml_row = {
                "w24_xq_1y_pre": float(r["w24_xq_1y_pre"]),
                "w24_xq_1d_pre": float(r["w24_xq_1d_pre"]),
                "L3_mcap_pct_t1": float(r["L3_mcap_pct_t1"]),
                "sd_mcap_yi_t1": float(r["mcap_yi"]),
                "nt_big4_oil_ret_t1": float(r["nt_big4_oil_ret_t1"]),
                "xtr_lock50": 1.0 if (lock_v is not None and lock_v >= 50.0) else 0.0,
                "nt_v3_score_live_t1": 0.0,  # National Team V3 absent pre-2021 -> neutral 0
                "L1_max_board_t1": float(maxb),
                "oh_xq_posts_1y_pct": float(r["oh_xq_posts_1y_pct"]),
            }
            ml_delta = score_2to3_frozen_ml_delta(ml_row, frozen_ml)
        sc_ml = sc + ml_delta
        if sc_ml >= 90:
            origml_list.append({**base_rec, "score": float(sc_ml), "tier": "2to3_S(>=96)" if sc_ml >= 96 else "2to3_A(90-95)"})

    return pd.DataFrame(raw_list), pd.DataFrame(noml_list), pd.DataFrame(origml_list)


def _score_high_pool(cand_rows: list[dict[str, Any]], arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score Raw_high and high (V5.1 Track A, zero LHB/tape bias)."""
    if not cand_rows:
        return pd.DataFrame(), pd.DataFrame()
    raw_list, pass_list = [], []
    for r in cand_rows:
        bd = r["buy_date"]
        op2 = float(r["open_pct"])
        if op2 >= 0.0:
            buy_px = r["open_raw"]
            bh = 925
            untrig = False
        else:
            trig = min(r["zt_px"], round(r["open_raw"] * 1.015, 2))
            if trig >= r["zt_px"] - 0.011:
                continue
            if r["high_raw"] >= trig:
                buy_px = max(r["open_raw"], min(r["high_raw"], trig))
                bh = 945
                untrig = False
            else:
                buy_px = r["open_raw"]
                bh = 1130
                untrig = True

        if not untrig:
            ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], buy_px, 0.0030)
            ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], buy_px, 0.0080)
        else:
            ex30 = {"exit_date": bd, "exit_hhmm": 1130, "net_ret": 0.0, "mtm_pairs": [], "exit_reason": "untrig"}
            ex80 = ex30

        base_rec = {
            "strategy": "high", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": bh,
            "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
            "open_pct": op2, "o2t1c_030": r["o2t1c_030"], "is_untrig": untrig,
            "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
            "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
            "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
        }
        if not untrig:
            raw_list.append({**base_rec, "score": 60.0, "tier": "high_Raw"})

        if r["has_tox"] or r["has_reg"] or r["d1_to"] > 35.0:
            continue

        sc = 60
        sc += (12 if r["brk_r10_d1"] >= 0.20 else -8)
        sc += (10 if r["n_zt_d1"] < 70 else (-10 if r["n_zt_d1"] >= 95 else 0))
        sc += (8 if r["csi5_d1"] >= -0.005 else (-10 if r["csi5_d1"] < -0.025 else 0))
        sc += (8 if r["d1_op"] < 0.0 else 0)
        sc += (6 if r["d0_tight"] >= 35.0 else 0)
        sc += (6 if (r["p_elo"] < 135.0 and not r["is_dom"]) else 0)
        sc += (5 if r["close_d1"] <= 20.0 else (-10 if r["close_d1"] > 35.0 else 0))
        sc += (5 if r["turn_boards_cnt"] >= 4 else (-5 if r["turn_boards_cnt"] <= 2 else 0))
        sc += (5 if r["d1_low_pct"] <= -0.06 else 0)
        sc += (6 if (r["lock_val"] >= 45.0 or r["fmcap_val"] >= 45.0) else -6)
        sc += (6 if r["max_s_1y"] >= 5 else (3 if r["max_s_3y"] >= 5 else 0))
        sc += r["pts_theme"] + r["pts_tech"]
        sc += (8 if op2 < 0.0 else (6 if op2 <= 0.025 else 0))

        if sc >= 88:
            pass_list.append({**base_rec, "score": float(sc), "tier": "high_S(>=96)" if sc >= 96 else "high_A(88-95)"})

    return pd.DataFrame(raw_list), pd.DataFrame(pass_list)


def _score_4to5_pool(
    cand_rows: list[dict[str, Any]],
    arrs: dict[str, np.ndarray],
    tk_ranges: dict[str, tuple[int, int]],
    s34_skel_scores: dict[tuple[str, str], float],
    held34_keys: set[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score Raw_4to5 and 4to5 (RD048 SJ114 Track A)."""
    if not cand_rows:
        return pd.DataFrame(), pd.DataFrame()
    raw_list, pass_list = [], []
    for r in cand_rows:
        bd = r["buy_date"]
        ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], r["open_raw"], 0.0030)
        ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], r["open_raw"], 0.0080)
        base_rec = {
            "strategy": "4to5", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": 925,
            "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
            "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": False,
            "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
            "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
            "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
        }
        raw_list.append({**base_rec, "score": 100.0, "tier": "4to5_Raw"})

        if r["has_tox"] or r["has_reg"] or (not (0.020 <= float(r["open_pct"]) <= 0.075)):
            continue
        hr_pit = (r["tight_px"] / r["open_raw"] - 1.0) if r["open_raw"] > 0 else 0.0
        if hr_pit < 0.12:
            continue

        sc = 100
        lock_v = r["lock_top10"]
        rfm = r["real_free_mcap"]
        if (lock_v >= 50.0) and (12.0 <= rfm <= 35.0): sc += 8
        elif (lock_v >= 45.0) or (rfm >= 45.0): sc += 3
        else: sc -= 8

        sc += (6 if hr_pit >= 0.25 else (4 if hr_pit >= 0.22 else 0))
        max_b = int(r["mkt_max_board"])
        sc += (5 if max_b == 4 else (2 if max_b == 5 else (-5 if max_b >= 6 else 0)))
        rival_cnt = int(r["b4_rival_cnt"])
        is_sole = (rival_cnt <= 1)
        is_top1 = bool(r["is_top1_4b_open"])
        if is_sole: sc += 6
        elif is_top1 and rival_cnt < 2: sc += 3
        else: sc -= 5

        d4_s34 = s34_skel_scores.get((r["sig_date"], r["ticker"]), -999.0)
        is_held_34 = (r["sig_date"], r["ticker"]) in held34_keys
        left_sc = 0
        if (82.0 <= d4_s34 <= 89.0) and is_sole: left_sc += 5
        if is_held_34: left_sc += 4
        if ((r["d4_open_pct"] > 0.092) or (not r["d4_buyable_open"]) or r["d3_prev_is_yizi"]) and (0.020 <= r["open_pct"] <= 0.060):
            left_sc += 3
        sc += left_sc

        if r["plate_3b_cnt"] >= 1: sc -= 6
        if r["px_d4"] > 20.0: sc -= 6
        if r["d4_mkt_nuke_cnt"] >= 1: sc -= 3
        if r["f47_reb_zt_r10"] >= 0.20: sc += 6
        dow = int(r["dow"])
        if dow == 1 or r["is_post_holiday"]: sc += 6
        elif dow in (4, 5): sc -= 3
        if int(bd[5:7]) in (1, 5): sc -= 6

        if sc >= 114:
            pass_list.append({**base_rec, "score": float(sc), "tier": "4to5"})

    return pd.DataFrame(raw_list), pd.DataFrame(pass_list)


def _score_1to2_day(day_rows: list[dict[str, Any]], mkt_row: dict[str, Any], fb20_cln_cnt: int, is_monday: bool, arrs: dict[str, np.ndarray], tk_ranges: dict[str, tuple[int, int]]) -> tuple[list[dict], list[dict], list[dict]]:
    """Score Raw_1to2, 1to2_FrozenProd (V20), and 1to2_QuantOnly_Diag for one trading day."""
    if not day_rows:
        return [], [], []
    df = pd.DataFrame(day_rows)
    bd = str(df["buy_date"].iloc[0])
    has_kpl = bool(df["has_kpl"].iloc[0])

    # Daily auction aggregates
    valid_ops = df[df["open_raw"] > 0]["open_pct"]
    prev_zt_auc_avg = float(valid_ops.mean()) if len(valid_ops) else 0.0
    nuclear_halt = bool(len(valid_ops) > 0 and prev_zt_auc_avg < 0.0)
    promo_ma5 = float(mkt_row["d1_1to2_promo_ma5"])
    promo_freeze = bool(promo_ma5 < 0.13)
    seal_r = float(mkt_row["d1_1to2_seal_rate"])
    zt_cnt = int(mkt_row["mkt_zt_cnt"])
    dt_cnt = int(mkt_row["mkt_dt_cnt"])
    tot_thr = 329.8 if seal_r > 0.75 else 304.8
    sc_climax = (-15.0 if zt_cnt >= 100 else (-10.0 if zt_cnt >= 95 else 0.0)) - (10.0 if seal_r >= 0.80 else 0.0)
    v20_fb20_pen = -25.0 if fb20_cln_cnt >= 2 else 0.0

    # Theme ranking on this day
    valid_p = df[(df["plate"] != "其他") & (~df["is_event_basket"]) & (df["p_sz"] >= 2)]
    rk_theme_map: dict[str, int] = {}
    t1_med = t2_med = t3_med = 0.0
    t1_sz = t2_sz = t3_sz = 0
    t1_plate = ""
    if not valid_p.empty:
        p_med_s = valid_p.groupby("plate")["s_prior_dual"].median().sort_values(ascending=False)
        p_sz_s = valid_p.groupby("plate")["p_sz"].first()
        rk_theme_map = {k: i + 1 for i, k in enumerate(p_med_s.index)}
        pls = list(p_med_s.index)
        if len(pls) >= 1:
            t1_plate = pls[0]; t1_med = float(p_med_s.iloc[0]); t1_sz = int(p_sz_s[pls[0]])
        if len(pls) >= 2:
            t2_med = float(p_med_s.iloc[1]); t2_sz = int(p_sz_s[pls[1]])
        if len(pls) >= 3:
            t3_med = float(p_med_s.iloc[2]); t3_sz = int(p_sz_s[pls[2]])

    is_dominant_t1 = bool((t1_med - t2_med >= 20.0) or ((t1_sz >= 6) and (t1_sz / max(1, t2_sz) >= 2.0)))
    is_melee = bool(len(rk_theme_map) >= 3 and (t1_med - t3_med <= 15.0) and max(t1_sz, t2_sz, t3_sz) <= 5 and min(t1_sz, t2_sz, t3_sz) >= 2)
    v18_dom_t3 = bool((t1_med >= 65.0) and (t1_med - t3_med >= 35.0) and (t3_med < 42.0))

    df["rk_theme"] = df["plate"].map(rk_theme_map).fillna(99).astype(int)
    is_front_lock = df["d2_is_yizi"] | ((not is_monday) & (df["open_pct"] > 0.078)) | (is_monday & (df["open_pct"] > 0.088))
    df["front_lock_cnt"] = is_front_lock.astype(int).groupby(df["plate"]).transform("sum")
    df["plate_d2_yizi_cnt"] = df["d2_is_yizi"].astype(int).groupby(df["plate"]).transform("sum")
    myz = int(df["d2_is_yizi"].sum())

    df["gate_buyable"] = df["buyable_open"] & df["gate_ok"]
    in_std_win = df["gate_buyable"] & ((is_monday & df["open_pct"].between(0.020, 0.088)) | ((not is_monday) & df["open_pct"].between(0.022, 0.078)))
    df["_tbo"] = np.where(in_std_win, df["open_pct"], -9.99)
    df["true_buy_rk"] = df.groupby("plate")["_tbo"].rank(ascending=False, method="min")
    df["_bo"] = np.where(df["gate_buyable"], df["open_pct"], -9.99)
    df["mkt_open_rk"] = df["_bo"].rank(ascending=False, method="min")
    df["subbranch_rk"] = df.groupby(["plate", "r_short"])["_bo"].rank(ascending=False, method="min")
    p2 = df.groupby("plate")["_bo"].transform(lambda s: s.nlargest(2).iloc[-1] if (s > -1.0).sum() >= 2 else -0.05)
    df["open_lead"] = np.where(df["true_buy_rk"] == 1, df["open_pct"] - p2, 0.0)

    has_sub = (df["p_sz"] >= 8) & (df["r_short"] != df["plate"]) & (df["r_short"] != "其他") & (df["r_short"] != "")
    rk_bon = np.where(df["true_buy_rk"] == 1, 35.0, np.where(has_sub & (df["subbranch_rk"] == 1), 24.0, np.where(df["true_buy_rk"] == 2, 8.0, -25.0)))
    is_swave = (df["rk_theme"] == 1) & (df["p_sz"] >= 8) & (df["true_buy_rk"] == 1)
    has_mah = df["notice_hard"] | df["is_ma"]
    flc = df["front_lock_cnt"]
    tbrk = df["true_buy_rk"]
    yizi_gran = np.select(
        [(flc == 1) & (tbrk == 1) & np.isin(myz, [1, 2]), (flc == 1) & (tbrk == 1), (flc == 1) & (tbrk >= 2), (flc >= 2) & is_swave, (flc == 2) & (~is_swave), (flc >= 3) & (~is_swave), (flc == 0) & (myz == 0) & (~has_mah)],
        [8.0, 0.0, 0.0, 5.0, -15.0, -22.0, -5.0], default=0.0,
    )
    auc_bonus = (
        rk_bon
        + np.where(df["mkt_open_rk"] <= 3, 20.0, np.where(df["mkt_open_rk"] <= 6, 12.0, 0.0))
        + np.where(df["open_lead"] >= 0.020, 22.0, np.where(df["open_lead"] >= 0.010, 12.0, 0.0))
        + np.where(df["plate_d2_yizi_cnt"] >= 1, 10.0, 0.0)
        + np.where(df["open_pct"].between(0.040, 0.082), 20.0, np.where(df["open_pct"].between(0.018, 0.040), 12.0, 0.0))
    )
    roll20 = float(mkt_row.get("roll20_ho_zt", 0.45))
    weak_pen = 0.0 if is_monday else np.where(df["open_pct"] < (0.035 if roll20 < 0.45 else 0.031), -25.0 if roll20 < 0.45 else -15.0, 0.0)

    df["s_prior_wk"] = df["s_prior_wk_static"] + yizi_gran * 0.5
    df["s_quant"] = df["s_q_base"] + auc_bonus + weak_pen + yizi_gran * 0.5
    v18_cap_pen = np.where((df["plate_d2_yizi_cnt"] >= 1) & (df["mcap_yi"] > 90.0), -25.0, 0.0)
    v18_t3_pen = np.where(v18_dom_t3 & (df["rk_theme"] >= 3), -15.0, 0.0)
    df["tot"] = df["s_prior_wk"] + df["s_quant"] + sc_climax + v18_cap_pen + v18_t3_pen + v20_fb20_pen
    df["tot_no_t3"] = df["tot"] - v18_t3_pen

    p_sum = df.groupby("plate")["open_pct"].transform("sum")
    p_cnt = df.groupby("plate")["open_pct"].transform("count")
    peers_avg = np.where(p_cnt > 1, (p_sum - df["open_pct"]) / (p_cnt - 1), 0.0)
    p_avg = p_sum / np.maximum(p_cnt, 1)
    hi_cnt = (df["open_pct"] >= 0.020).astype(int).groupby(df["plate"]).transform("sum")
    pass_l3 = (p_cnt <= 1) | ((peers_avg >= -0.010) & ((p_avg >= -0.005) | (hi_cnt >= 2)))
    pass_nd = (~((df["p_sz"] >= 2) & (df["true_buy_rk"] >= 3))) & (~((df["plate_d2_yizi_cnt"] >= 1) & (df["d1_tightness"] < 15.0)))
    common_ok = df["gate_buyable"] & (not nuclear_halt) & (not promo_freeze)

    o_ok = df["open_pct"].between(0.020, 0.088) if is_monday else df["open_pct"].between(0.022, 0.078)
    pur = df["purifier_ok"] & pass_l3 & pass_nd
    m_t1 = common_ok & o_ok & (df["s_prior_wk"] >= 45.0) & (df["tot"] >= tot_thr) & pur
    m_t2 = common_ok & (df["p_sz"] == 1) & (df["is_pioneer_word"] | df["has_new"] | df["own_new"] | df["notice_hard"] | df["is_ma"]) & df["open_pct"].between(0.035, 0.078) & (df["mkt_open_rk"] <= 3) & df["pass_l2"] & df["p_tight"] & ((df["dd20_d0"] <= 0.88) | df["clean_brk60"])
    mm = m_t1 | m_t2
    tot_v18 = (mm | (common_ok & df["open_pct"].between(0.015, 0.090) & (df["s_prior_wk"] >= 38.0) & (df["tot"] >= tot_thr) & pur)) if is_monday else mm
    cat_ok = df["notice_hard"] | df["is_ma"] | df["is_pioneer_word"] | df["has_new"] | df["own_new"]
    fb_dom = (~tot_v18) & common_ok & o_ok & pur & df["rk_theme"].isin([2, 3]) & (df["true_buy_rk"] == 1) & (df["xq_cnt_pre"] < 4) & (df["pos20_d0"] <= 0.40) & cat_ok & (df["tot_no_t3"] >= 295.0)
    tot_mask = tot_v18 | fb_dom
    df["rank_sv"] = np.where(mm, df["tot"] + 1000.0, np.where(tot_v18, df["tot"], df["tot"] - 500.0))

    if tot_mask.any() and has_kpl:
        sub_ok = df[tot_mask]
        if (sub_ok["rk_theme"] == 1).any():
            if int(sub_ok.sort_values("rank_sv", ascending=False).iloc[0]["rk_theme"]) in range(4, 99):
                tot_mask = pd.Series(False, index=df.index)
        if is_dominant_t1 and tot_mask.any():
            if not (df[tot_v18]["plate"] == t1_plate).any():
                tot_mask = tot_mask & (df["rk_theme"] != 3)
        if is_melee and tot_mask.any():
            tot_mask = tot_mask & ((df["mkt_open_rk"] <= 2) | df["notice_hard"] | df["is_ma"])

    # Quant-Only Diagnostic (no KPL theme gate, uses 0-base chip+auction+climax >= 175)
    quant_only_sc = df["s_q_base"] + np.where(df["open_pct"].between(0.040, 0.082), 20.0, np.where(df["open_pct"].between(0.018, 0.040), 12.0, 0.0)) + np.where(df["mkt_open_rk"] <= 3, 20.0, np.where(df["mkt_open_rk"] <= 6, 12.0, 0.0)) + weak_pen + sc_climax
    qdiag_mask = common_ok & o_ok & df["gate_ok"] & df["p_tight"] & (quant_only_sc >= 175.0)

    raw_rows, prod_rows, qdiag_rows = [], [], []
    # Only evaluate top-1 winner for Prod & QDiag (matching live winner selection) plus all Raw
    prod_win = df[tot_mask].sort_values("rank_sv", ascending=False).head(1)
    qd_win = df[qdiag_mask].assign(_qsc=quant_only_sc[qdiag_mask]).sort_values("_qsc", ascending=False).head(1)

    for r in df[df["buyable_open"]].to_dict("records"):
        op_px = r["open_raw"]
        trig_p = min(r["zt_px"], max(round(op_px * 1.012, 2), round(r["pre_c"] * 1.065, 2)))
        if r["high_raw"] >= trig_p:
            bpx = max(op_px, min(r["high_raw"], trig_p))
            ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], bpx, 0.0030)
            ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], bpx, 0.0080)
            raw_rows.append({
                "strategy": "1to2", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": 1000,
                "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
                "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": False,
                "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
                "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"], "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
                "score": float(r["s_q_base"]), "tier": "1to2_Raw",
            })

    for sub_df, dst_list, use_q in [(prod_win, prod_rows, False), (qd_win, qdiag_rows, True)]:
        for r in sub_df.to_dict("records"):
            op_px = r["open_raw"]
            sc_v = float(r["_qsc"] if use_q else r["tot"])
            do_dir = bool(is_monday and sc_v >= 310.0 and r["open_lead"] >= 0.025 and (not use_q))
            if do_dir:
                bpx, bh, untrig = op_px, 925, False
            else:
                trig_p = min(r["zt_px"], max(round(op_px * 1.012, 2), round(r["pre_c"] * 1.065, 2)))
                if r["high_raw"] >= trig_p:
                    bpx, bh, untrig = max(op_px, min(r["high_raw"], trig_p)), 1000, False
                else:
                    bpx, bh, untrig = op_px, 1130, True
            if not untrig:
                ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], bpx, 0.0030)
                ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], bpx, 0.0080)
            else:
                ex30 = {"exit_date": bd, "exit_hhmm": 1130, "net_ret": 0.0, "mtm_pairs": [], "exit_reason": "untrig"}
                ex80 = ex30
            dst_list.append({
                "strategy": "1to2", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": bh,
                "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
                "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": untrig,
                "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
                "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
                "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
                "score": round(sc_v, 1), "tier": "1to2_S(>=340)" if sc_v >= 340 else "1to2_A",
            })

    return raw_rows, prod_rows, qdiag_rows


def _score_20cm_pool(
    cand_rows: list[dict[str, Any]],
    arrs: dict[str, np.ndarray],
    tk_ranges: dict[str, tuple[int, int]],
    frozen_ml: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """
    Score all 20cm variants on identical Daily-Bar Engine (>= 2019-07-29):
      - Raw_20cm: all non-yizi first-board 20cm candidates (same-day buyable)
      - 20cm_LitePure5F_Strict4: post-surgery V25 winner (seal_lt10=0 pre-2021 -> requires 4/4 remaining!)
      - 20cm_LitePure4F_NoSeal: 4 observable binary flags >= 3/4 parity test
      - 20cm_V231_Base: F01..F09 + S_20cm_Theme >= 80 (no ML)
      - 20cm_OrigML: frozen 2024-12-31 stack_c50_avg over V231_Base >= 80
    """
    keys = ["Raw_20cm", "20cm_LitePure5F_Strict4", "20cm_LitePure4F_NoSeal", "20cm_V231_Base", "20cm_OrigML"]
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in keys}
    if not cand_rows:
        return {k: pd.DataFrame() for k in keys}

    # Compute daily open_top3 on 20cm candidates per buy_date
    df_c = pd.DataFrame(cand_rows)
    op_top3_map: dict[str, float] = {}
    for bd, g in df_c.groupby("buy_date"):
        vals = np.sort(g["open_pct"].to_numpy(float))[::-1]
        op_top3_map[str(bd)] = float(vals[min(2, len(vals) - 1)])

    for r in cand_rows:
        bd = r["buy_date"]
        ex30 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], r["open_raw"], 0.0030)
        ex80 = pe.sim_chain_d2(arrs, tk_ranges, r["ticker"], r["buy_row"], r["open_raw"], 0.0080)
        base_rec = {
            "strategy": "20cm", "buy_date": bd, "sig_date": r["sig_date"], "buy_hhmm": 925,
            "code6": r["c6"], "c6": r["c6"], "ticker": r["ticker"], "is_delisted": r["is_delisted"],
            "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": False,
            "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
            "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
            "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
        }
        out["Raw_20cm"].append({**base_rec, "score": 70.0, "tier": "20cm_Raw"})

        if r["has_tox"] or r["has_reg"] or r["mkt20_zt_prev"] >= 16:
            continue

        op = float(r["open_pct"])
        if not (-0.10 <= op <= -0.030):
            continue

        # 1. LitePure5F & LitePure4F_NoSeal
        if -0.080 <= op <= -0.030:
            f_zt60 = int(r["zt_cnt_60d"] >= 2)
            f_noyz = int(r["mkt20_0925_yizi_cnt"] == 0)
            f_mkt10 = int(r["mkt10_zt_prev"] > 55)
            f_seal = 0  # pre-2021 zt_micro_tape absent -> strict 0 across Track A
            f_gap = int(-0.070 <= op <= -0.030)
            cnt5 = f_zt60 + f_noyz + f_mkt10 + f_seal + f_gap
            if cnt5 >= 4:
                out["20cm_LitePure5F_Strict4"].append({**base_rec, "score": float(cnt5), "tier": "20cm_S(>=82)"})
            cnt4 = f_zt60 + f_noyz + f_mkt10 + f_gap
            if cnt4 >= 3:
                out["20cm_LitePure4F_NoSeal"].append({**base_rec, "score": float(cnt4), "tier": "20cm_S(>=82)"})

        # 2. V23.1 Base (F01..F09 + S_20cm_Theme)
        f01 = -10 if op < -0.080 else (4 if -0.070 <= op <= -0.030 else 0)
        f02 = 4 if r["real_free_mcap"] <= 20.0 else 0
        f03 = 4 if r["dist_3d30"] >= 0.10 else 0
        f04 = 5 if r["zt_cnt_60d"] >= 2 else 0
        f05 = 0  # seal_ratio absent pre-2021 in Track A parity
        f06 = 0  # LHB absent pre-2021 in Track A parity
        f07 = 7 if r["mkt10_zt_prev"] > 70 else (4 if r["mkt10_zt_prev"] > 55 else 0)
        f08 = -5 if r["mkt20_0925_yizi_cnt"] >= 1 else 0
        f09 = -8 if r["is_monday"] else 0
        b_sc = 70 + f01 + f02 + f03 + f04 + f05 + f06 + f07 + f08 + f09
        sc_thm = b_sc + int(r["s20_theme_delta"])
        if sc_thm >= 80:
            out["20cm_V231_Base"].append({**base_rec, "score": float(b_sc), "tier": "20cm_S(>=82)"})

        # 3. OrigML (frozen 2024-12-31 stack_c50_avg applied over V231_Base)
        is_mon_f = 1.0 if r["is_monday"] else 0.0
        op_pct_v = op * 100.0
        zt_c = float(r["mkt_zt_prev"])
        xq_1d = float(r["w24_xq_1d_pre"])
        xq_1y_pct = float(r["oh_xq_posts_1y_pct"])
        ret20_pct = float(r["ret20_pct"])
        ml_row = {
            # card20_cb15
            "rd25_xq_3d_pre": float(r["w24_xq_3d_pre"]),
            "abn_above_ma10_t1": float(r["abn_above_ma10"]),
            "evo_mkt_zt_cnt_d1": zt_c,
            "us_vix_level_on": float(r["us_vix_level_on"]),
            "sd_comm_ring_tier": float(r["comm_ring_tier"]),
            "L3_off_low_250d_t1": float(r["off_low_250d"]),
            "xtr_open_top3": 1.0 if op >= op_top3_map.get(bd, 9.9) - 1e-7 else 0.0,
            "oh_dd_from_1y_high": float(r["dd_1y_high"]),
            "xtr_fix_monday": is_mon_f,
            "evo_mkt_broken_rate_d1": float(r["mkt_broken_rate"]),
            # card20_mn15 (unobservable pre-2021 stays np.nan -> nan_pt:0)
            "ix_margin_x_climax": float(r["mkt_margin_pct"]) * (1.0 if zt_c >= 80.0 else 0.0) if np.isfinite(r["mkt_margin_pct"]) else np.nan,
            "ix_comm_ring_x_cyc": float(r["comm_ring_tier"]) * float(np.sign(r["comm_cyc_t1"])) if np.isfinite(r["comm_cyc_t1"]) else np.nan,
            "ix_small_fmcap_x_ind_zt": (1.0 - float(r["rd25_rfm_pct_all_t1"])) * float(r["ind_zt_share5_t1"]) if np.isfinite(r["rd25_rfm_pct_all_t1"]) else np.nan,
            "ix_open_per_zt_heat": op_pct_v / (zt_c / 60.0 + 0.5),
            "ix_turn20_x_dd1y": float(np.log1p(max(0.0, float(r["cum_turn20"])))) * max(0.0, -float(r["dd_1y_high"])),
            "ix_monday_fix": is_mon_f,
            "ix_tox_reg_x_high_ret20": (1.0 if (r["has_tox"] or r["has_reg"]) else 0.0) * max(0.0, ret20_pct),
            "ix_amt_r5v60_x_turnpct": float(r["amt_ratio5v60_t1"]) * float(r["mkt_turn_pct_3y_t1"]) if (np.isfinite(r["amt_ratio5v60_t1"]) and np.isfinite(r["mkt_turn_pct_3y_t1"])) else np.nan,
            "ix_waves_per_cool": float(r["oh_waves_3y_g15"]) / float(np.log1p(max(0.0, float(r["oh_cool_days_since_last_zt"])))),
            "ix_xq_burst_x_low_comm1y": float(np.log1p(max(0.0, xq_1d))) * (1.0 - xq_1y_pct),
            # rules_3way_20 atomic terms
            "L2_ind_zt_share5_t1": float(r["ind_zt_share5_t1"]),
            "L3_ma_bull_score_t1": float(r["ma_bull_score"]),
            "abn_max_streak_30d_t1": float(r["abn_max_streak_30d_t1"]),
            "auc_rel_gap_vs_thm10": float(r["auc_rel_gap_vs_thm10"]),
            "auc_thm10_has_yizi_open": float(r["auc_thm10_has_yizi_open"]),
            "macro_cn_bond_10y_t1": float(r["macro_cn_bond_10y_t1"]),
            "mkt10_zt_est_t1": float(r["mkt10_zt_prev"]),
            "mkt_0925_fb20_deepopen_cnt": float(r["fb20_deep_cnt"]),
            "mkt_amt_pct_3y_t1": float(r["mkt_amt_pct_3y_t1"]),
            "mkt_bank_vs_tech_ret_t1": float(r["mkt_bank_vs_tech_ret_t1"]),
            "mkt_csi1000_ret1d_t1": float(r["mkt_csi1000_ret1d_t1"]),
            "mkt_margin_to_float_pct_t1": float(r["mkt_margin_pct"]),
            "mkt_zt_next_oc_t1": float(r["mkt_zt_next_oc_t1"]),
            "oh_streak3_waves_3y": float(r["oh_streak3_waves_3y"]),
            "rd25_zt_days_60d_t1": float(r["zt_cnt_60d"]),
            "sd_kpl_rank_t1": float(r["kpl_rk"]),
            "th_macro_40m_cycle_cos_t1": float(r["th_macro_40m_cycle_cos_t1"]),
            "xtr_mkt_zt_warm_35_85": 1.0 if 35.0 <= zt_c <= 85.0 else 0.0,
            "xtr_seal_ratio_ge10": 0.0,  # unobservable pre-2021 -> always Lo (0)
            "yz_famous_net_5d_t1": np.nan,  # unobservable pre-2021 -> rule median
        }
        ml_delta = score_20cm_frozen_stack_delta(ml_row, frozen_ml)
        # V25 Orig applied stack_c50_avg when cold (mkt10 < 50) or everywhere in cold/normal regime
        sc_ml_base = float(b_sc + ml_delta)
        if (sc_ml_base + int(r["s20_theme_delta"])) >= 80.0:
            out["20cm_OrigML"].append({**base_rec, "score": sc_ml_base, "tier": "20cm_S(>=82)"})

    return {k: pd.DataFrame(v) for k, v in out.items()}


def _score_5board_pool(
    cand_rows: list[dict[str, Any]],
    arrs: dict[str, np.ndarray],
    tk_ranges: dict[str, tuple[int, int]],
    bench: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """
    Score Tier-0 《独立五板》 across 2016-2026:
      - Deduplicate strictly by continuous wave (`wave_id = streak start`) so only FIRST open <= +5.5% non-yizi fires!
      - Compare 5board_SZ (00xxxx), 5board_All10 (00/60), 5board_All10_ChainD2, and 5board_Raw_All10.
    """
    keys = ["5board_Raw_All10", "5board_SZ", "5board_All10", "5board_All10_ChainD2"]
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in keys}
    if not cand_rows:
        return {k: pd.DataFrame() for k in keys}

    # Sort chronologically by ticker then buy_row so wave_id dedup is 100% causal
    cand_sorted = sorted(cand_rows, key=lambda x: (x["ticker"], x["buy_row"]))
    last_wave_by_tk: dict[str, int] = {}

    for r in cand_sorted:
        tk = r["ticker"]
        wid = int(r["wave_start_row"])
        ex_p95_30 = pe.sim_five_board_daily(arrs, tk_ranges, bench, tk, r["buy_row"], r["open_raw"], 0.0030)
        ex_p95_80 = pe.sim_five_board_daily(arrs, tk_ranges, bench, tk, r["buy_row"], r["open_raw"], 0.0080)
        ex_ch_30 = pe.sim_chain_d2(arrs, tk_ranges, tk, r["buy_row"], r["open_raw"], 0.0030)
        ex_ch_80 = pe.sim_chain_d2(arrs, tk_ranges, tk, r["buy_row"], r["open_raw"], 0.0080)

        sc_val = float(r["prev_streak"] * 100.0 + (r["lock_top10"] if r["lock_top10"] is not None else 40.0) - r["open_pct"] * 100.0)
        rec_p95 = {
            "strategy": "5board", "buy_date": r["buy_date"], "sig_date": r["sig_date"], "buy_hhmm": 925,
            "code6": r["c6"], "c6": r["c6"], "ticker": tk, "is_delisted": r["is_delisted"],
            "open_pct": r["open_pct"], "o2t1c_030": r["o2t1c_030"], "is_untrig": False,
            "exit_date": ex_p95_30["exit_date"], "exit_hhmm": ex_p95_30["exit_hhmm"], "exit_reason": ex_p95_30["exit_reason"],
            "net_ret_030": ex_p95_30["net_ret"], "net_ret_080": ex_p95_80["net_ret"],
            "mtm_030": ex_p95_30["mtm_pairs"], "mtm_080": ex_p95_80["mtm_pairs"],
            "score": sc_val, "tier": "5board_T0",
        }
        out["5board_Raw_All10"].append(rec_p95)

        if last_wave_by_tk.get(tk) == wid:
            continue
        last_wave_by_tk[tk] = wid

        out["5board_All10"].append(rec_p95)
        out["5board_All10_ChainD2"].append({
            **rec_p95,
            "exit_date": ex_ch_30["exit_date"], "exit_hhmm": ex_ch_30["exit_hhmm"], "exit_reason": ex_ch_30["exit_reason"],
            "net_ret_030": ex_ch_30["net_ret"], "net_ret_080": ex_ch_80["net_ret"],
            "mtm_030": ex_ch_30["mtm_pairs"], "mtm_080": ex_ch_80["mtm_pairs"],
        })
        if r["c6"].startswith("00"):
            out["5board_SZ"].append(rec_p95)

    return {k: pd.DataFrame(v) for k, v in out.items()}


def _score_fangong_pool(
    fg_days: dict[str, dict[str, Any]],
    arrs: dict[str, np.ndarray],
    tk_ranges: dict[str, tuple[int, int]],
) -> dict[str, pd.DataFrame]:
    """
    Score `fangong_Frozen20cm` (20cm stocks >= 2019-07-29) & `fangong_10cm_Diag` (10cm stocks >= 2016-01-04)
    through exact M4_PureTape_Integer + S_Fangong_Theme Top-3 EW basket.
    """
    rows_20, rows_10, raw_20, raw_10 = [], [], [], []
    for bd in sorted(fg_days.keys()):
        blk = fg_days[bd]
        sig_dt = blk["sig_date"]
        for mode_k, dst_list, dst_raw in [
            ("cands_20", rows_20, raw_20),
            ("cands_10", rows_10, raw_10),
        ]:
            cands = blk.get(mode_k, [])
            if not cands:
                continue
            scored = []
            for c in cands:
                # Raw record (single leg D5 exit for raw baseline)
                ex_raw30 = pe.sim_fangong_basket_daily(arrs, tk_ranges, [c], 0.0030)
                ex_raw80 = pe.sim_fangong_basket_daily(arrs, tk_ranges, [c], 0.0080)
                dst_raw.append({
                    "strategy": "jiushi", "buy_date": bd, "sig_date": sig_dt, "buy_hhmm": 925,
                    "code6": c["c6"], "c6": c["c6"], "ticker": c["ticker"], "is_delisted": c["is_delisted"],
                    "open_pct": c["open_pct"], "o2t1c_030": c["o2t1c_030"], "is_untrig": False,
                    "exit_date": ex_raw30["exit_date"], "exit_hhmm": 1500, "exit_reason": "fangong_raw",
                    "net_ret_030": ex_raw30["net_ret"], "net_ret_080": ex_raw80["net_ret"],
                    "mtm_030": ex_raw30["mtm_pairs"], "mtm_080": ex_raw80["mtm_pairs"],
                    "score": 60.0, "tier": "jiushi_Raw",
                })

                op = float(c["open_pct"])
                if (not c["buyable_open"]) or (not (-0.03 <= op < 0.06)):
                    continue
                bma5 = float(c["bias_ma5_pre"])
                rm1 = float(c["r1_tminus1"])
                dd20 = float(c["dd20_pre"])
                p1 = (4 if bma5 <= -0.08 else (2 if bma5 <= -0.04 else (-2 if bma5 > 0.01 else 0))) + (2 if rm1 <= -0.03 else (-2 if rm1 > 0.03 else 0)) + (2 if dd20 <= -0.25 else 0)
                r1_t0 = float(c["r1_t0"])
                r1_pts = int(np.clip(math.floor(r1_t0 * 100.0) - 5, 0, 15))
                upsh = float(c["upsh"])
                amtr20 = float(c["amtr20"])
                p2 = r1_pts + (3 if c["is_zt_t0"] else 0) + (3 if upsh <= 0.05 else (1 if upsh <= 0.12 else (-3 if upsh >= 0.18 else 0))) + (2 if 1.2 <= amtr20 <= 4.5 else (-1 if amtr20 < 0.8 else 0))
                rk_sw = float(c["in_sw2_rank"])
                br_sw = float(c["sw2_breadth"])
                p3 = (3 if rk_sw >= 0.90 else (1 if rk_sw >= 0.75 else (-2 if rk_sw < 0.40 else 0))) + (2 if br_sw >= 0.45 else 0)
                log_fmv = float(math.log(max(float(c["fmv_yi"]), 0.1)))
                p6 = (3 if -0.025 <= op <= 0.035 else (-2 if op >= 0.05 else 0)) + (2 if log_fmv <= 4.3 else (-2 if log_fmv >= 5.5 else 0))
                sc_int = int(60 + p1 + p2 + p3 + p6 + int(c["s_fg_theme"]))
                sc_tot = round(float(sc_int) + 0.001 * float(np.clip(amtr20, 0.0, 10.0)), 6)
                scored.append({**c, "score": sc_tot})

            if not scored:
                continue
            scored.sort(key=lambda x: (-x["score"], x["ticker"]))
            top3 = scored[:3]
            ex30 = pe.sim_fangong_basket_daily(arrs, tk_ranges, top3, 0.0030)
            ex80 = pe.sim_fangong_basket_daily(arrs, tk_ranges, top3, 0.0080)
            mean_sc = float(np.mean([x["score"] for x in top3]))
            dst_list.append({
                "strategy": "jiushi", "buy_date": bd, "sig_date": sig_dt, "buy_hhmm": 925,
                "code6": "|".join(x["c6"] for x in top3),
                "c6": top3[0]["c6"],
                "ticker": "|".join(x["ticker"] for x in top3),
                "is_delisted": any(x["is_delisted"] for x in top3),
                "open_pct": float(np.mean([x["open_pct"] for x in top3])),
                "o2t1c_030": float(np.mean([x["o2t1c_030"] for x in top3 if np.isfinite(x["o2t1c_030"])])) if any(np.isfinite(x["o2t1c_030"]) for x in top3) else np.nan,
                "is_untrig": False,
                "exit_date": ex30["exit_date"], "exit_hhmm": 1500, "exit_reason": "fangong_d5",
                "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
                "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
                "leg_details_030": ex30["leg_details"], "leg_details_080": ex80["leg_details"],
                "score": round(mean_sc, 3), "tier": "jiushi",
            })

    return {
        "fangong_Frozen20cm": pd.DataFrame(rows_20),
        "fangong_10cm_Diag": pd.DataFrame(rows_10),
        "Raw_fangong20": pd.DataFrame(raw_20),
        "Raw_fangong10": pd.DataFrame(raw_10),
    }


def compute_feature_coverage_audit() -> list[dict[str, Any]]:
    """Explicit feature observability audit across Pre-KPL, Post-KPL Pre-2021, and Post-2021."""
    return [
        {
            "strategy": "high (V5.1 + V23.1 DualMine)",
            "total_items": 16,
            "obs_16_18Q1": 11, "pct_16_18Q1": 68.8,
            "obs_18Q2_20": 12, "pct_18Q2_20": 75.0,
            "obs_21_26": 16, "pct_21_26": 100.0,
            "missing_pre21": "D0/D1 LHB lhasa/seat bayes, CNINFO tox/reg(<2020-09), KPL(<2018-04), Flash SW2 M2",
        },
        {
            "strategy": "4to5 (SJ114)",
            "total_items": 13,
            "obs_16_18Q1": 10, "pct_16_18Q1": 76.9,
            "obs_18Q2_20": 11, "pct_18Q2_20": 84.6,
            "obs_21_26": 13, "pct_21_26": 100.0,
            "missing_pre21": "CNINFO tox/reg(<2020-09), KPL plate_3b(<2018-04)",
        },
        {
            "strategy": "3to4_NoML (V4.0 Stripped)",
            "total_items": 16,
            "obs_16_18Q1": 12, "pct_16_18Q1": 75.0,
            "obs_18Q2_20": 14, "pct_18Q2_20": 87.5,
            "obs_21_26": 16, "pct_21_26": 100.0,
            "missing_pre21": "open_board_count>=1 (zt_micro_tape), CNINFO tox/reg(<2020-09), KPL(<2018-04)",
        },
        {
            "strategy": "3to4_WithML (+m4_4way_bl15)",
            "total_items": 26,
            "obs_16_18Q1": 19, "pct_16_18Q1": 73.1,
            "obs_18Q2_20": 21, "pct_18Q2_20": 80.8,
            "obs_21_26": 26, "pct_21_26": 100.0,
            "missing_pre21": "+ ML features yz_lhb_net_yi_t1, s34_af_08(first_seal), LHB",
        },
        {
            "strategy": "2to3_NoML (V12 Base)",
            "total_items": 16,
            "obs_16_18Q1": 10, "pct_16_18Q1": 62.5,
            "obs_18Q2_20": 15, "pct_18Q2_20": 93.8,
            "obs_21_26": 16, "pct_21_26": 100.0,
            "missing_pre21": "KPL plates/Elo(<2018-04), CNINFO tox/reg(<2020-09)",
        },
        {
            "strategy": "2to3_OrigML (+m2_pair_cold45)",
            "total_items": 26,
            "obs_16_18Q1": 18, "pct_16_18Q1": 69.2,
            "obs_18Q2_20": 23, "pct_18Q2_20": 88.5,
            "obs_21_26": 26, "pct_21_26": 100.0,
            "missing_pre21": "+ nt_v3_score_live_t1 (ETF/NT V3 proxy missing pre-2021 -> 0 neutral)",
        },
        {
            "strategy": "1to2_FrozenProd (V20)",
            "total_items": 20,
            "obs_16_18Q1": 6, "pct_16_18Q1": 30.0,
            "obs_18Q2_20": 15, "pct_18Q2_20": 75.0,
            "obs_21_26": 20, "pct_21_26": 100.0,
            "missing_pre21": "KPL plates(<2018-04 -> strategy cannot fire!), seal_ratio(zt_micro_tape), 5m early burst",
        },
        {
            "strategy": "20cm_LitePure5F (Post-Surgery)",
            "total_items": 5,
            "obs_16_18Q1": 0, "pct_16_18Q1": 0.0,
            "obs_18Q2_20": 4, "pct_18Q2_20": 80.0,
            "obs_21_26": 5, "pct_21_26": 100.0,
            "missing_pre21": "No 20cm before 2019-07-29; seal_lt10 (zt_micro_tape) missing in 2019-2020",
        },
        {
            "strategy": "20cm_OrigML (V231 + stack_c50)",
            "total_items": 37,
            "obs_16_18Q1": 0, "pct_16_18Q1": 0.0,
            "obs_18Q2_20": 26, "pct_18Q2_20": 70.3,
            "obs_21_26": 37, "pct_21_26": 100.0,
            "missing_pre21": "No 20cm <2019-07-29; LHB inst/famous, seal_ratio, flash SW2 M2, notices(<2020-09)",
        },
        {
            "strategy": "fangong_Frozen20cm (T0_TAPE)",
            "total_items": 10,
            "obs_16_18Q1": 0, "pct_16_18Q1": 0.0,
            "obs_18Q2_20": 7, "pct_18Q2_20": 70.0,
            "obs_21_26": 10, "pct_21_26": 100.0,
            "missing_pre21": "No 20cm <2019-07-29 (10cm_Diag = 90% observable); M2 flash SW2 & zt_micro_tape missing",
        },
        {
            "strategy": "5board_SZ / All10 (Tier-0)",
            "total_items": 3,
            "obs_16_18Q1": 3, "pct_16_18Q1": 100.0,
            "obs_18Q2_20": 3, "pct_18Q2_20": 100.0,
            "obs_21_26": 3, "pct_21_26": 100.0,
            "missing_pre21": "NONE — 100.0% computable from 2015 OHLCV + PIT isST + sh000002/sz399107",
        },
    ]


def _get_sw2_pit(sw2_hist: dict, c6: str, dt: str) -> tuple[str, str]:
    rec = sw2_hist.get(c6)
    if not rec:
        return "", ""
    pos = bisect.bisect_right(rec[0], dt) - 1
    return (rec[1][pos], rec[2][pos]) if pos >= 0 else ("", "")


def _check_us_drop_high(anc: dict[str, Any], sw1: str, sw2: str, buy_dt: str, cut: float = -0.03) -> bool:
    """Strictly causal US chain overnight drop < -3% for `high` Track-1 veto."""
    def _map_sw(s1: str, s2: str) -> int:
        if s2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"): return 0
        if s2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"): return 1
        if s2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"): return 2
        if s2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"): return 3
        if s2 in ("消费电子", "光学光电子"): return 4
        if s2 in ("化学制药", "生物制品", "医疗服务", "医疗器械"): return 5
        if s2 in ("工业金属", "小金属", "能源金属", "贵金属", "油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采"): return 6
        if s1 in ("通信", "计算机"): return 0
        if s1 == "电子": return 1
        if s1 in ("电力设备", "机械设备"): return 2
        if s1 == "汽车": return 3
        if s1 == "医药生物": return 5
        if s1 in ("有色金属", "石油石化", "煤炭"): return 6
        return -1

    cid = _map_sw(sw1, sw2)
    if cid < 0:
        return False
    bd_ts = datetime.date.fromisoformat(buy_dt)
    v1 = []
    for tk in anc["us_chains_s4"].get(cid, []):
        tup = anc["us_s4_tk"].get(tk)
        if not tup:
            continue
        dts, r1 = tup
        ix = bisect.bisect_left(dts, buy_dt) - 1
        if ix >= 0:
            gap_d = (bd_ts - datetime.date.fromisoformat(dts[ix])).days
            if gap_d <= 5 and np.isfinite(r1[ix]):
                v1.append(float(r1[ix]))
    return bool(v1 and float(np.mean(v1)) < cut)


def extract_and_score_track_a(
    panel: dict[str, Any],
    bench: dict[str, Any],
    mkt_stats: pd.DataFrame,
    anc: dict[str, Any],
    kpl: dict[str, Any],
    frozen_ml: dict[str, Any],
) -> dict[str, Any]:
    """
    Chronologically sweep 2016-01-04 .. 2026-11-26 with ZERO lookahead, extracting
    all strategy pools and scoring every Track-A variant cleanly.
    """
    import time
    t0 = time.time()
    df = panel["df"]
    arrs = pe.build_panel_arrays(panel)
    tk_ranges = panel["tk_ranges"]
    d2i_cal = panel["d2i_cal"]
    bench_df = bench["bench_df"]

    # Map CSRC industry per (c6, sig_dt) lazily + maintain 5d trailing industry ZT share
    # Build integer CSRC id for fast bincount on ZT stocks
    all_csrc = sorted(set(anc["csrc_static"].values()) | {x[2] for v in anc["csrc_pit"].values() for x in v} | {""})
    csrc2id = {s: i for i, s in enumerate(all_csrc)}
    ind_zt_q: list[np.ndarray] = []  # last 5 days array of ZT counts per csrc_id
    mkt_zt_q: list[int] = []
    n_csrc = len(all_csrc)

    # Precompute integer row offsets per dt on df (strictly aligned with arrs!)
    dt_col = df["dt"].to_numpy()
    order_dt = np.argsort(dt_col, kind="mergesort")
    dt_sorted = dt_col[order_dt]
    brk = np.flatnonzero(np.concatenate([[True], dt_sorted[1:] != dt_sorted[:-1], [True]]))
    dt_slice_map: dict[str, np.ndarray] = {
        str(dt_sorted[brk[k]]): order_dt[brk[k]:brk[k + 1]] for k in range(len(brk) - 1)
    }

    eval_dts = panel["eval_dts"]
    eval_start_i = next(i for i, d in enumerate(eval_dts) if d >= "2016-01-04")
    mkt_recs = mkt_stats.to_dict("index")
    bench_recs = bench_df.to_dict("index")

    # Fast numpy views of panel columns for candidate extraction
    c6_v = df["c6"].to_numpy()
    tk_v = df["ticker"].to_numpy()
    is_00_60_v = df["c6"].str.startswith(("00", "60")).to_numpy(bool)
    is_00_60_30_v = df["c6"].str.startswith(("00", "60", "30")).to_numpy(bool)
    op_v = df["open"].to_numpy(float)
    hi_v = df["high"].to_numpy(float)
    lo_v = df["low"].to_numpy(float)
    cl_v = df["close"].to_numpy(float)
    pc_v = df["pre_c"].to_numpy(float)
    zt_px_v = df["zt_px"].to_numpy(float)
    zt_v = df["is_zt"].to_numpy(bool)
    dt_flag_v = df["is_dt"].to_numpy(bool)
    yz_v = df["is_yizi"].to_numpy(bool)
    st_v = df["is_st"].to_numpy(bool)
    age_v = df["age_ok"].to_numpy(bool)
    buyop_v = df["buyable_open"].to_numpy(bool)
    stk_v = df["streak"].to_numpy(np.int32)
    ystk_v = df["yz_streak"].to_numpy(np.int32)
    pstk_v = df["prev_streak"].to_numpy(np.int32)
    is20_v = df["is_20_eff"].to_numpy(bool)
    ret1_v = df["ret_1d"].to_numpy(float)
    opct_v = df["o_pct"].to_numpy(float)
    lpct_v = df["l_pct"].to_numpy(float)
    amt_v = df["amount"].to_numpy(float)
    turn_v = df["turn_pct"].to_numpy(float)
    mcap_v = df["mcap_yi"].to_numpy(float)
    mcap_pct_v = df["mcap_pct"].to_numpy(float)
    vol_v = df["volume"].fillna(0.0).to_numpy(float)
    ld_v = df["listed_days"].to_numpy(np.int32)
    upsh_v = df["upsh"].to_numpy(float)
    pos20_v = df["f_pos20_d0"].to_numpy(float)
    dd20_v = df["f_dd20_d0"].to_numpy(float)
    dd60_v = df["f_dd60_d0"].to_numpy(float)
    dd1y_v = df["dd_1y_high"].to_numpy(float)
    off250_v = df["off_low_250d"].to_numpy(float)
    mabull_v = df["ma_bull_score"].to_numpy(float)
    abn_ma10_v = df["abn_above_ma10"].to_numpy(float)
    ma5_pre_v = df["ma5_pre"].to_numpy(float)
    amt20_v = df["f_amt_ma20"].to_numpy(float)
    amt20_pre_v = df["f_amt_pre20"].to_numpy(float)
    vr5_v = df["f_vol_ratio5"].to_numpy(float)
    zt60_v = df["zt_cnt_60d"].to_numpy(np.int32)
    zt20pre_v = df["f_zt_cnt_pre20"].to_numpy(float)
    brk60_v = df["f_break60"].to_numpy(np.int8)
    tight_v = df["d1_seal_tightness"].to_numpy(float)
    ret3_v = df["ret3"].to_numpy(float)
    ret10_pre_v = df["f_ret_pre10"].to_numpy(float)
    o2t1c_v = df["o2t1c_030"].to_numpy(float)
    dl_v = df["is_delisted_ticker"].to_numpy(bool)
    d0cl_v = df["f_d0_close"].to_numpy(float)
    d0pct_v = df["f_d0_pct"].to_numpy(float)
    ct20_v = df["cum_turn20"].to_numpy(float)
    act_mask_all = (~st_v) & (vol_v > 0) & age_v

    # Warm CSRC 5d queue from 2015-12-20 .. 2016-01-04
    warm_i = max(0, eval_start_i - 10)
    for di in range(warm_i, eval_start_i):
        sdt = eval_dts[di]
        idxs_s = dt_slice_map.get(sdt)
        cnt_arr = np.zeros(n_csrc, dtype=np.float64)
        mz = 0
        if idxs_s is not None:
            zt_w = idxs_s[act_mask_all[idxs_s] & zt_v[idxs_s]]
            for ri in zt_w.tolist():
                cs = _get_csrc_pit(anc, str(c6_v[ri]), sdt)
                cnt_arr[csrc2id.get(cs, 0)] += 1.0
                mz += 1
        ind_zt_q.append(cnt_arr); mkt_zt_q.append(mz)
        if len(ind_zt_q) > 5:
            ind_zt_q.pop(0); mkt_zt_q.pop(0)

    cands_3to4, cands_2to3, cands_high, cands_4to5, cands_20cm, cands_5b = [], [], [], [], [], []
    raw_1to2_all, prod_1to2_all, qdiag_1to2_all = [], [], []
    fg_days: dict[str, dict[str, Any]] = {}

    kpl_sk = kpl["stock_kpl"]
    kpl_dk = kpl["day_kpl"]
    kpl_dts = kpl["kpl_dates_set"]
    kpl_all_p = kpl["stock_all_plates"]
    kpl_zt_hist = kpl["stock_zt_hist"]

    # Roll20 high-open ZT rate for 1to2 weak penalty (strictly causal)
    roll20_ho: list[tuple[int, int]] = []
    oh_eng = _OHCausalEngine(arrs, tk_ranges)
    def _oh(tk: str, brow: int) -> dict[str, float]:
        return oh_eng.query(tk, brow)

    print(f"[TrackA] Extracting & scoring across {len(eval_dts) - eval_start_i} trading days (2016-01-04..{eval_dts[-1]})...", flush=True)
    for step_di, di in enumerate(range(eval_start_i, len(eval_dts))):
        if step_di > 0 and step_di % 600 == 0:
            print(f"[TrackA]   day {step_di}/{len(eval_dts) - eval_start_i} ({eval_dts[di]}) in {time.time()-t0:.1f}s", flush=True)
        bd = eval_dts[di]
        sig_dt = eval_dts[di - 1]
        d0_dt = eval_dts[di - 2] if di >= 2 else sig_dt
        idxs_b = dt_slice_map.get(bd)
        idxs_s = dt_slice_map.get(sig_dt)
        if idxs_b is None or idxs_s is None:
            continue

        # Fast dict lookups via .tolist()
        b_row_by_tk = dict(zip(tk_v[idxs_b].tolist(), idxs_b.tolist()))
        b_row_by_c6 = dict(zip(c6_v[idxs_b].tolist(), idxs_b.tolist()))
        s_row_by_c6 = dict(zip(c6_v[idxs_s].tolist(), idxs_s.tolist()))

        mk_sig = mkt_recs.get(sig_dt, {})
        mk_d0 = mkt_recs.get(d0_dt, {})
        mk_buy = mkt_recs.get(bd, {})
        bn_buy = bench_recs.get(bd, {})

        # Vectorized active subsets on sig_dt
        act_rows = idxs_s[act_mask_all[idxs_s]]
        zt_act = act_rows[zt_v[act_rows]]
        main_10_s_rows = act_rows[(~is20_v[act_rows]) & is_00_60_v[act_rows]]
        m10_zt_rows = main_10_s_rows[zt_v[main_10_s_rows]]

        # Update 5d trailing CSRC ZT share from sig_dt ZT rows (~50 rows/day)
        cnt_sig = np.zeros(n_csrc, dtype=np.float64)
        for ri in zt_act.tolist():
            cs = _get_csrc_pit(anc, str(c6_v[ri]), sig_dt)
            cnt_sig[csrc2id.get(cs, 0)] += 1.0
        mz_sig = int(len(zt_act))
        ind_zt_q.append(cnt_sig); mkt_zt_q.append(mz_sig)
        if len(ind_zt_q) > 5:
            ind_zt_q.pop(0); mkt_zt_q.pop(0)
        ind5_sum = np.sum(ind_zt_q, axis=0)
        mkt5_sum = max(float(sum(mkt_zt_q)), 1.0)

        s_3b_dt_cnt = int(np.sum((pstk_v[main_10_s_rows] == 3) & dt_flag_v[main_10_s_rows]))
        fb_rows = m10_zt_rows[stk_v[m10_zt_rows] == 1]

        is_mon = (datetime.date.fromisoformat(bd).weekday() == 0)
        dow_iso = datetime.date.fromisoformat(bd).isoweekday()
        gap_days = (datetime.date.fromisoformat(bd) - datetime.date.fromisoformat(sig_dt)).days
        is_post_hol = (gap_days >= 4)

        has_kpl = (sig_dt in kpl_dts)
        dk_sig = kpl_dk.get(sig_dt, {"b01_hhi_low_q25": 0, "top1_noev_sz": 0, "plate_elos": {}})
        max_b10 = int(mk_sig.get("mkt_max_b10", 0))
        mkt_zt_prev = int(mk_sig.get("mkt_zt_cnt", 0))
        mkt10_zt_prev = float(mk_sig.get("mkt10_zt_cnt", 0.0))
        mkt20_zt_prev = int(mk_sig.get("mkt20_zt_cnt", 0))
        mkt_dt_prev = int(mk_sig.get("mkt_dt_cnt", 0))
        mkt20_0925_yz = int(mk_buy.get("mkt20_0925_yizi_cnt", 0))
        fb20_deep_cnt = int(mk_buy.get("mkt_0925_fb20_deep", 0))

        # Check fb20_cln_cnt (1to2 V20 penalty: only 20cm first-board rows ~3/day)
        fb20_rows = act_rows[is20_v[act_rows] & (stk_v[act_rows] == 1)]
        fb20_cln_cnt = 0
        for ri in fb20_rows.tolist():
            br_f = b_row_by_tk.get(str(tk_v[ri]))
            if br_f is not None and opct_v[br_f] <= -0.03:
                tx, rg, _, _, _ = _has_tox_reg_pit(anc, str(c6_v[ri]), sig_dt, bd)
                if not tx and not rg:
                    fb20_cln_cnt += 1

        fb_ho = fb_yz = 0
        for fri in fb_rows.tolist():
            br_f = b_row_by_tk.get(str(tk_v[fri]))
            if br_f is not None:
                if yz_v[br_f]: fb_yz += 1
                elif opct_v[br_f] >= 0.04: fb_ho += 1

        b4_srows = m10_zt_rows[stk_v[m10_zt_rows] == 4]
        b4_open_max = -9.9
        b4_rivals = 0
        for r4 in b4_srows.tolist():
            br4 = b_row_by_tk.get(str(tk_v[r4]))
            if br4 is not None and buyop_v[br4]:
                b4_rivals += 1
                if opct_v[br4] > b4_open_max:
                    b4_open_max = float(opct_v[br4])

        thm10_yizi_open = 0.0
        mkt10_ldr_op = 0.0
        for ri in m10_zt_rows.tolist():
            br_m = b_row_by_tk.get(str(tk_v[ri]))
            if br_m is not None:
                if yz_v[br_m]: thm10_yizi_open = 1.0
                if buyop_v[br_m] and opct_v[br_m] * 100.0 > mkt10_ldr_op:
                    mkt10_ldr_op = float(opct_v[br_m] * 100.0)

        # Evaluate High Dragon Pool A / Pool B strictly on D0-ZT main10 stocks (~0..3 rows/day)
        d0_max_s = int(mk_d0.get("mkt_max_b10", 0))
        idxs_d0 = dt_slice_map.get(d0_dt)
        d0_top1_s = d0_top2_s = 0
        if idxs_d0 is not None:
            m10_d0 = idxs_d0[act_mask_all[idxs_d0] & (~is20_v[idxs_d0]) & is_00_60_v[idxs_d0]]
            if len(m10_d0) > 0:
                s_sorted = np.sort(stk_v[m10_d0])[::-1]
                d0_top1_s = int(s_sorted[0])
                d0_top2_s = int(s_sorted[1]) if len(s_sorted) >= 2 else 0

        pool_a_set: set[str] = set()
        pool_b_set: set[str] = set()
        hi_cand_rows: list[int] = []
        if d0_max_s >= 4 and len(main_10_s_rows) > 0:
            prev_r = np.maximum(0, main_10_s_rows - 1)
            d0_zt_cand = main_10_s_rows[(main_10_s_rows > 0) & zt_v[prev_r] & (stk_v[prev_r] >= 4)]
            top_d0_rows = []
            yz3_top_cnt = 0
            for ri_s in d0_zt_cand.tolist():
                tk_s = str(tk_v[ri_s])
                sr_tk_i, _ = tk_ranges[tk_s]
                d0_ri = ri_s - 1
                if d0_ri < sr_tk_i or str(arrs["dt"][d0_ri]) != d0_dt:
                    continue
                if int(stk_v[d0_ri]) == d0_max_s:
                    top_d0_rows.append((ri_s, d0_ri, tk_s))
                    if int(ystk_v[d0_ri]) >= 3:
                        yz3_top_cnt += 1
            if 1 <= len(top_d0_rows) <= 2:
                for ri_s, _, tk_s in top_d0_rows:
                    pool_a_set.add(tk_s)
                    if (not zt_v[ri_s]) and cl_v[ri_s] > op_v[ri_s]:
                        hi_cand_rows.append(ri_s)
            if len(top_d0_rows) >= 1 and yz3_top_cnt == len(top_d0_rows):
                non_yz_b = []
                for ri_s in d0_zt_cand.tolist():
                    tk_s = str(tk_v[ri_s])
                    sr_tk_i, _ = tk_ranges[tk_s]
                    d0_ri = ri_s - 1
                    if d0_ri >= sr_tk_i and str(arrs["dt"][d0_ri]) == d0_dt:
                        st_d0 = int(stk_v[d0_ri])
                        if 4 <= st_d0 < d0_max_s and int(ystk_v[d0_ri]) < 3:
                            non_yz_b.append((ri_s, st_d0, tk_s))
                if non_yz_b:
                    sm_b = max(x[1] for x in non_yz_b)
                    stp_b = [x for x in non_yz_b if x[1] == sm_b]
                    if 1 <= len(stp_b) <= 2:
                        for ri_s, _, tk_s in stp_b:
                            pool_b_set.add(tk_s)
                            if (not zt_v[ri_s]) and cl_v[ri_s] > op_v[ri_s]:
                                hi_cand_rows.append(ri_s)

        day_1to2_rows = []
        day_20cm_rows = []
        ho_day_n = ho_day_zt = 0

        # Only loop over the ~45 candidate rows/day instead of 4500 rows/day!
        cand_idx_list = m10_zt_rows.tolist() + fb20_rows[~yz_v[fb20_rows]].tolist() + hi_cand_rows
        seen_ri: set[int] = set()
        for ri_s in cand_idx_list:
            if ri_s in seen_ri:
                continue
            seen_ri.add(ri_s)
            tk = str(tk_v[ri_s])
            c6 = str(c6_v[ri_s])
            br = b_row_by_tk.get(tk)
            if br is None:
                continue

            st_k = int(stk_v[ri_s])
            is_zt_s = bool(zt_v[ri_s])
            is_20_s = bool(is20_v[ri_s])
            is_main10 = (not is_20_s) and bool(is_00_60_v[ri_s])

            could_enter = (
                (is_main10 and is_zt_s and st_k >= 1)
                or (is_20_s and is_zt_s and st_k == 1 and (not yz_v[ri_s]))
                or (is_main10 and (tk in pool_a_set or tk in pool_b_set) and (not is_zt_s) and cl_v[ri_s] > op_v[ri_s])
            )
            if not could_enter:
                continue

            sr_tk, _ = tk_ranges[tk]
            lock_v = _get_lock_pit(anc, c6, sig_dt, None)
            lock_40 = 40.0 if lock_v is None else lock_v
            lock_0 = 0.0 if lock_v is None else lock_v
            mcap_s = float(mcap_v[ri_s])
            rfm_v = mcap_s * (1.0 - lock_40 / 100.0)
            to_s = float(turn_v[ri_s])
            r_turn = to_s / (1.0 - lock_v / 100.0) if (lock_v is not None and lock_v < 95.0) else None
            has_tox, has_reg, not_hard, not_ma, not_earn = _has_tox_reg_pit(anc, c6, sig_dt, bd)
            xq_2d = _get_xq_2d(anc, c6, d0_dt, bd)
            xq_1d, xq_3d, xq_1y = _get_xq_1d_3d_1y(anc, d2i_cal, c6, bd)
            # Trailing 1y percentile proxy across active xq (fast monotonic approximation matching rd035 quantiles)
            xq_1y_pct = float(min(1.0, xq_1y / 120.0)) if xq_1y > 0 else 0.0
            km = kpl_sk.get((sig_dt, c6), {}) if has_kpl else {}
            plate = km.get("plate", "其他")
            r_short = km.get("r_short", "其他")
            p_elo = float(km.get("p_elo", 100.0))
            s_elo = float(km.get("s_elo", 100.0))
            p_sz = int(km.get("p_sz", 0))
            plate_peers = [p for p in km.get("plate_stocks", []) if p != c6]

            buy_op_ok = bool(buyop_v[br])
            op_raw_b = float(op_v[br])
            hi_raw_b = float(hi_v[br])
            pre_c_b = float(pc_v[br])
            zt_px_b = float(zt_px_v[br])
            op_pct_b = float(opct_v[br])
            is_yz_b = bool(yz_v[br])
            dl_flag = bool(dl_v[br])
            o2_val = float(o2t1c_v[br])

            # 1. 1to2 Pool (is_main10 & st_k == 1 & zt_s)
            if is_main10 and is_zt_s and st_k == 1:
                if buy_op_ok and op_pct_b >= 0.02:
                    ho_day_n += 1
                    ho_day_zt += int(zt_v[br])
                # 1to2 prior & quant static scores (100% aligned with fast_1to2_today.py:1340-1435)
                notice_bad_12 = bool(has_tox or has_reg)
                not_hard_12 = bool(not_hard and (not notice_bad_12))
                is_ma_12 = bool((km.get("is_ma", False) or not_ma) and (not notice_bad_12))
                is_tech_c = bool(km.get("is_tech_c", False))
                is_earn_12 = bool(km.get("is_earn", False) or not_earn)
                has_new_c = bool(km.get("has_new", False))
                own_new_c = bool(km.get("own_new", False))
                is_pw_c = bool(km.get("is_pioneer_word", False))
                is_ev_c = bool(km.get("is_event_basket", False)) if has_kpl else True
                rk_c = int(km.get("rk_c", 99))
                gap_c = float(km.get("gap_c", 0.0))
                is_dyp = bool(km.get("is_dying_pulse", False))
                sub_cl_cnt = int(km.get("sub_cluster_cnt", 1))
                spark_b = float(km.get("spark", 0.0))
                t_score_c = float(km.get("t_score_c", 95.0))
                p_sz_12 = int(km.get("p_sz", 1)) if has_kpl else 1

                csrc_c = _get_csrc_pit(anc, c6, sig_dt)
                csrc_sec = csrc_c[:3] if csrc_c else "UNK"
                is_hard_tech_12 = bool(HARD_TECH_RE.search(plate))
                is_pure_outsider_12 = bool(is_hard_tech_12 and (csrc_sec in CSRC_PURE_OUTSIDER) and (not (not_hard_12 or is_ma_12)))

                if has_kpl:
                    s_prior_dual = (
                        (28.0 if rk_c == 1 else (16.0 if rk_c == 2 else (8.0 if rk_c == 3 else 0.0)))
                        + (18.0 if p_sz_12 >= 4 else (10.0 if p_sz_12 >= 2 else -15.0))
                        + (12.0 if has_new_c else 0.0) + (8.0 if own_new_c else 0.0) + (10.0 if spark_b > 0.0 else 0.0)
                        + (18.0 if not_hard_12 else 0.0) + (18.0 if is_ma_12 else 0.0) + (12.0 if is_tech_c else 0.0)
                        + (12.0 if gap_c >= 20.0 else 0.0)
                        + float(np.clip((t_score_c - 100.0) * 0.25, 0.0, 25.0))
                        + float(np.clip((s_elo - 100.0) * 0.35, -10.0, 18.0))
                    )
                    is_gran = bool(is_pw_c or has_new_c or own_new_c or (sub_cl_cnt >= 2))
                    bonus_spear = (15.0 if is_gran else 0.0) + (10.0 if s_elo >= 105.0 else (-10.0 if s_elo <= 95.0 else 0.0))
                    f3_bonus = -35.0 if notice_bad_12 else 0.0
                    wk_add = 10.0 if is_mon else 0.0
                    name_pen = -20.0 if is_pure_outsider_12 else 0.0
                    s_prior_static = s_prior_dual + bonus_spear + wk_add + f3_bonus + name_pen
                else:
                    s_prior_dual = 0.0
                    s_prior_static = 0.0

                dd20_v_r = float(dd20_v[ri_s]) if np.isfinite(dd20_v[ri_s]) else 0.90
                dd60_v_r = float(dd60_v[ri_s]) if np.isfinite(dd60_v[ri_s]) else 0.85
                pos20_v_r = float(pos20_v[ri_s]) if np.isfinite(pos20_v[ri_s]) else 0.50
                d0_pct_r = float(d0pct_v[ri_s]) if np.isfinite(d0pct_v[ri_s]) else 0.0
                ret10_r = float(ret10_pre_v[ri_s]) if np.isfinite(ret10_pre_v[ri_s]) else 0.0
                vr_r = float(vr5_v[ri_s]) if np.isfinite(vr5_v[ri_s]) else 1.5
                zt_pre20_r = int(zt20pre_v[ri_s]) if np.isfinite(zt20pre_v[ri_s]) else 0
                c_brk60 = bool((int(brk60_v[ri_s]) == 1) and (ret10_r <= 0.08) and (zt_pre20_r == 0) and (to_s <= 14.0))
                d1_ti = float(tight_v[ri_s])
                d1_amt = float(amt_v[ri_s])
                seal_r_12 = float(mk_sig.get("d1_1to2_seal_rate", 0.55))

                sc_mcap = 28.0 if 60.0 <= mcap_s <= 155.0 else (10.0 if 40.0 <= mcap_s < 60.0 else (-20.0 if mcap_s < 35.0 else 0.0))
                sc_amt = 18.0 if 2.2e8 <= d1_amt <= 15e8 else (-25.0 if d1_amt < 1.8e8 else -10.0)
                sc_dd20 = 32.0 if dd20_v_r <= 0.86 else (18.0 if dd20_v_r <= 0.90 else (-40.0 if dd20_v_r > 0.95 else 0.0))
                sc_dd60 = 18.0 if dd60_v_r <= 0.76 else (10.0 if dd60_v_r <= 0.82 else (-15.0 if dd60_v_r > 0.92 else 0.0))
                sc_nshape = 22.0 if (zt_pre20_r >= 1 and dd20_v_r <= 0.86) else (-20.0 if (zt_pre20_r >= 1 and dd20_v_r > 0.92) else 0.0)
                sc_pos20 = 25.0 if pos20_v_r <= 0.30 else (12.0 if pos20_v_r <= 0.45 else (-35.0 if pos20_v_r > 0.75 else 0.0))
                sc_d0 = 25.0 if d0_pct_r <= -0.010 else (15.0 if d0_pct_r <= 0.005 else (-35.0 if d0_pct_r > 0.030 else 0.0))
                sc_ret10 = 15.0 if ret10_r <= 0.05 else (-35.0 if ret10_r > 0.18 else 0.0)
                sc_to = 15.0 if to_s <= 9.0 else (8.0 if to_s <= 15.0 else (-25.0 if to_s > 18.0 else 0.0))
                sc_vol = 15.0 if vr_r <= 1.75 else (-15.0 if vr_r > 2.3 else 0.0)
                sc_mkt_seal = 18.0 if seal_r_12 < 0.64 else (-25.0 if seal_r_12 >= 0.72 else 0.0)
                sc_mkt_dt = 12.0 if mkt_dt_prev <= 6 else (-15.0 if mkt_dt_prev >= 15 else 0.0)
                sc_mkt_zt = 12.0 if mkt_zt_prev >= 45 else (-18.0 if mkt_zt_prev < 35 else 0.0)

                s_q_base_orig = (
                    sc_mcap + sc_amt + sc_dd20 + sc_dd60 + sc_nshape + sc_pos20
                    + sc_d0 + sc_ret10 + sc_to + sc_vol + sc_mkt_seal + sc_mkt_dt + sc_mkt_zt
                )
                s_q_base = (
                    sc_mcap + sc_amt + 24.0 + sc_d0 + sc_ret10 + sc_to + sc_vol
                    + sc_mkt_seal + sc_mkt_dt + sc_mkt_zt
                ) if c_brk60 else s_q_base_orig

                pass_l1 = not is_ev_c
                pass_l2 = not is_dyp
                pass_ac = (p_sz_12 <= 35) and (not notice_bad_12)
                p_tight_ok = (d1_ti >= 37.0)
                gate_ok = bool(
                    (not yz_v[ri_s])
                    and (not is_earn_12)
                    and (not notice_bad_12)
                    and (18.0 <= mcap_s <= 220.0)
                    and (to_s <= 20.0)
                    and (not (zt_pre20_r >= 4 and pos20_v_r > 0.38))
                    and (cl_v[ri_s] <= 60.0)
                )
                pur_ok = bool(gate_ok and pass_l1 and pass_l2 and pass_ac and p_tight_ok)
                day_1to2_rows.append({
                    "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                    "has_kpl": has_kpl, "plate": plate, "r_short": r_short, "p_sz": p_sz_12, "is_event_basket": is_ev_c,
                    "s_prior_dual": s_prior_dual, "s_prior_wk_static": s_prior_static, "s_q_base": s_q_base,
                    "open_raw": op_raw_b, "high_raw": hi_raw_b, "pre_c": pre_c_b, "zt_px": zt_px_b,
                    "open_pct": op_pct_b, "buyable_open": buy_op_ok, "d2_is_yizi": is_yz_b, "o2t1c_030": o2_val,
                    "is_pioneer_word": is_pw_c, "has_new": has_new_c, "own_new": own_new_c, "notice_hard": not_hard_12,
                    "is_ma": is_ma_12, "dd20_d0": dd20_v_r, "clean_brk60": c_brk60, "pos20_d0": pos20_v_r,
                    "mcap_yi": mcap_s, "d1_tightness": d1_ti, "xq_cnt_pre": xq_2d,
                    "purifier_ok": pur_ok, "pass_l2": pass_l2, "p_tight": p_tight_ok, "gate_ok": gate_ok,
                })

            # 2. 2to3 Pool (is_main10 & st_k == 2 & zt_s & buy_op_ok)
            if is_main10 and is_zt_s and st_k == 2 and buy_op_ok:
                p3b = sum(1 for pc in plate_peers if (pc in s_row_by_c6 and int(stk_v[s_row_by_c6[pc]]) >= 3))
                top1_sh = 0.20
                if has_kpl and plate != "其他":
                    all_pl = kpl_all_p.get((sig_dt, c6), [])
                    top1_sh = max((sz_p for _, sz_p in all_pl), default=0) / max(1, mz_sig)
                d1_ri = ri_s - 1
                d1_ok = (d1_ri >= sr_tk and str(arrs["dt"][d1_ri]) == d0_dt)
                d1_yz = bool(d1_ok and yz_v[d1_ri])
                pos20_23 = float(pos20_v[d1_ri]) if (d1_ok and np.isfinite(pos20_v[d1_ri])) else 0.5
                oh_r = _oh(tk, br)
                csrc_c = _get_csrc_pit(anc, c6, sig_dt)
                u1_out = (csrc_c[:3] in CSRC_PURE_OUTSIDER) and (not km.get("is_tech_c", False))
                cands_2to3.append({
                    "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                    "open_raw": op_raw_b, "open_pct": op_pct_b, "o2t1c_030": o2_val,
                    "prev_is_yizi": bool(yz_v[ri_s]),
                    "has_tox": has_tox, "has_reg": has_reg, "has_kpl": has_kpl,
                    "plate_sz": p_sz, "b01_hhi_low_q25": int(dk_sig.get("b01_hhi_low_q25", 0)),
                    "raw_top1_share": top1_sh, "mkt_p12_prev": float(mk_sig.get("mkt_p12", 0.0)),
                    "mkt_p23_prev": float(mk_sig.get("mkt_p23", 0.0)), "mkt_max_board": max_b10,
                    "plate_rk_noev": int(km.get("rk_noev", 99)), "d2_s_elo": s_elo, "plate_3b_cnt": p3b,
                    "xq_cnt_tot": xq_2d, "d2_low_pct": float(lpct_v[ri_s]) if np.isfinite(lpct_v[ri_s]) else 0.0,
                    "pos20_d0": pos20_23,
                    "d2_real_turn": r_turn, "lock_top10": lock_v,
                    "u1_outsider": u1_out, "u2_own_new": bool(km.get("own_new", False)),
                    "u3_dying": bool(km.get("is_dying_pulse", False)), "d1_is_yizi": d1_yz,
                    "mkt10_zt_prev": mkt10_zt_prev, "mcap_yi": mcap_s,
                    "w24_xq_1y_pre": xq_1y, "w24_xq_1d_pre": xq_1d,
                    "L3_mcap_pct_t1": float(mcap_pct_v[ri_s]) if np.isfinite(mcap_pct_v[ri_s]) else 0.5,
                    "nt_big4_oil_ret_t1": float(bn_buy.get("nt_big4_oil_ret_t1", 0.0)),
                    "oh_xq_posts_1y_pct": xq_1y_pct,
                })

            # 3. 3to4 Pool (is_main10 & st_k == 3 & zt_s & buy_op_ok)
            if is_main10 and is_zt_s and st_k == 3 and buy_op_ok:
                peers_ops = []
                for pc in plate_peers:
                    br_p = b_row_by_c6.get(pc)
                    if br_p is not None and op_v[br_p] > 0:
                        peers_ops.append(float(opct_v[br_p]))
                peers_avg = float(np.mean(peers_ops)) if peers_ops else 0.0
                d1_dt_34 = eval_dts[di - 3] if di >= 3 else d0_dt
                d1_ri_34 = ri_s - 2
                pos20_34 = float(pos20_v[d1_ri_34]) if (d1_ri_34 >= sr_tk and str(arrs["dt"][d1_ri_34]) == d1_dt_34 and np.isfinite(pos20_v[d1_ri_34])) else 0.5
                xq_2d_34 = _get_xq_2d(anc, c6, d1_dt_34, bd)
                oh_r = _oh(tk, br)
                cands_3to4.append({
                    "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                    "open_raw": op_raw_b, "high_raw": hi_raw_b, "pre_c": pre_c_b, "zt_px": zt_px_b,
                    "open_pct": op_pct_b, "buyable_open": buy_op_ok, "o2t1c_030": o2_val,
                    "prev_is_yizi": bool(yz_v[ri_s]),
                    "has_tox": has_tox, "has_reg": has_reg,
                    "lock_top10": lock_40, "real_free_mcap": rfm_v, "prev_to": to_s,
                    "px_d3": float(cl_v[ri_s]), "mkt_max_board": max_b10, "p_elo": p_elo,
                    "mkt_zt_prev": mkt_zt_prev, "mkt10_zt_prev": mkt10_zt_prev, "mkt_dt_prev": mkt_dt_prev,
                    "fb_ho_cnt": fb_ho, "fb_yz_cnt": fb_yz, "peers_open_avg": peers_avg,
                    "prev_3b_dt_cnt": s_3b_dt_cnt,
                    "csi_1d_prev": float(mk_sig.get("csi300_ret", 0.0)),
                    "csi_5d_prev": float(mk_sig.get("csi300_5d", 0.0)),
                    "pos20_d0": pos20_34,
                    "xq_cnt_2d": xq_2d_34,
                    "nt_big4_oil_ret_t1": float(bn_buy.get("nt_big4_oil_ret_t1", 0.0)),
                    "w24_xq_1y_pre": xq_1y, "oh_waves_3y_g20": oh_r["oh_waves_3y_g20"],
                    "oh_comm_actm_1y": 0.0, "oh_trap_waves_3y": oh_r["oh_trap_waves_3y"],
                    "oh_active_years_5y": oh_r["oh_active_years_5y"],
                })

            # 4. 4to5 Pool (is_main10 & st_k == 4 & zt_s & buy_op_ok)
            if is_main10 and is_zt_s and st_k == 4 and buy_op_ok:
                idx_m_4 = bench["sh000002_map"] if c6.startswith("6") else bench["sz399107_map"]
                t100_200 = _calc_tight100_200_hist(arrs, sr_tk, br, idx_m_4)
                tight_px = t100_200 if (t100_200 is not None and t100_200 > 0) else 99999.0
                p3b4 = sum(1 for pc in plate_peers if (pc in s_row_by_c6 and int(stk_v[s_row_by_c6[pc]]) >= 3))
                d3_ri = ri_s - 1
                d3_yz = bool(d3_ri >= sr_tk and str(arrs["dt"][d3_ri]) == d0_dt and yz_v[d3_ri])
                d4_op = float(opct_v[ri_s]) if np.isfinite(opct_v[ri_s]) else 0.0
                d4_buyop = bool(buyop_v[ri_s])
                is_top1_4b = bool(op_pct_b >= b4_open_max - 1e-6)
                cands_4to5.append({
                    "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                    "open_raw": op_raw_b, "open_pct": op_pct_b, "o2t1c_030": o2_val,
                    "has_tox": has_tox, "has_reg": has_reg, "tight_px": tight_px,
                    "lock_top10": lock_40, "real_free_mcap": rfm_v, "mkt_max_board": max_b10,
                    "b4_rival_cnt": b4_rivals, "is_top1_4b_open": is_top1_4b,
                    "d4_open_pct": d4_op, "d4_buyable_open": d4_buyop, "d3_prev_is_yizi": d3_yz,
                    "plate_3b_cnt": p3b4, "px_d4": float(cl_v[ri_s]),
                    "d4_mkt_nuke_cnt": int(mk_sig.get("nuke_cnt", 0)),
                    "f47_reb_zt_r10": float(mk_sig.get("f47_reb_zt_r10", 0.0)),
                    "dow": dow_iso, "is_post_holiday": is_post_hol,
                })

            # 5. High Dragon Pool (Pool A / B on D0 + broken ZT & true-yang on D1 sig_dt)
            if is_main10 and (tk in pool_a_set or tk in pool_b_set) and (not is_zt_s) and cl_v[ri_s] > op_v[ri_s]:
                if (-0.065 <= op_pct_b <= 0.045) and (not is_yz_b):
                    d0_ri = ri_s - 1
                    d0_ok_h = (d0_ri >= sr_tk and str(arrs["dt"][d0_ri]) == d0_dt)
                    if d0_ok_h:
                        d0_cl_h = float(cl_v[d0_ri]); d0_op_h = float(op_v[d0_ri]); d0_hi_h = float(hi_v[d0_ri]); d0_pr_h = float(pc_v[d0_ri])
                        d0_lp_h = float(lpct_v[d0_ri]) if np.isfinite(lpct_v[d0_ri]) else 0.0
                        d0_bp_h = (d0_cl_h - d0_op_h) / (d0_pr_h + 1e-6) if d0_pr_h > 0 else 0.0
                        d0_tight = (30.0 if d0_cl_h == d0_hi_h else 0.0) + float(np.clip(d0_lp_h * 100.0, -10.0, 10.0)) * 1.5 + float(np.clip(d0_bp_h * 100.0, 0.0, 10.0)) * 2.0
                        st_d0_h = int(stk_v[d0_ri])
                    else:
                        d0_tight = 20.0
                        st_d0_h = 4
                    turn_b = 0
                    kk = d0_ri
                    while kk >= sr_tk and zt_v[kk]:
                        if not yz_v[kk]:
                            turn_b += 1
                        kk -= 1
                    oh_r = _oh(tk, br)
                    # Exact fast_high_dragon_today.py:944-956 pts_theme & 1007 pts_tech
                    pts_thm = 0
                    pts_tc = 0
                    if has_kpl:
                        past_zts = [x for x in kpl_zt_hist.get(c6, []) if x[0] < d0_dt]
                        d0_ts_h = datetime.date.fromisoformat(d0_dt)
                        zt_1y_h = [x for x in past_zts if (d0_ts_h - datetime.date.fromisoformat(x[0])).days <= 365]
                        hist_45_500 = {x[1] for x in past_zts if 45 <= (d0_ts_h - datetime.date.fromisoformat(x[0])).days <= 500}
                        if zt_1y_h and plate and plate != "其他":
                            pts_thm = 3 if (plate in hist_45_500) else -5
                        rdesc_h = str(km.get("reason_desc", ""))
                        if re.search(r"(?:算力|芯片|半导体|机器人|人工智能|AI|华为|低空|固态电池)", rdesc_h):
                            pts_tc = -4
                    sw1_h, sw2_h = _get_sw2_pit(anc["sw2_hist"], c6, sig_dt)
                    us_drop_veto = _check_us_drop_high(anc, sw1_h, sw2_h, bd, -0.03)
                    is_dom_h = bool(st_d0_h >= d0_top1_s and (st_d0_h - d0_top2_s) >= 2)
                    cands_high.append({
                        "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                        "open_raw": op_raw_b, "high_raw": hi_raw_b, "pre_c": pre_c_b, "zt_px": zt_px_b,
                        "open_pct": op_pct_b, "o2t1c_030": o2_val,
                        "has_tox": has_tox, "has_reg": has_reg, "us_drop_veto": us_drop_veto, "d1_to": to_s,
                        "brk_r10_d1": float(mk_sig.get("b4_r10", 0.0)), "n_zt_d1": mkt_zt_prev,
                        "csi5_d1": float(mk_sig.get("csi300_5d", 0.0)), "d1_op": float(opct_v[ri_s]),
                        "d0_tight": d0_tight, "p_elo": p_elo, "is_dom": is_dom_h,
                        "close_d1": float(cl_v[ri_s]), "turn_boards_cnt": turn_b,
                        "d1_low_pct": float(lpct_v[ri_s]) if np.isfinite(lpct_v[ri_s]) else 0.0,
                        "lock_val": lock_40, "fmcap_val": rfm_v,
                        "max_s_1y": oh_r["max_s_1y"], "max_s_3y": oh_r["max_s_3y"],
                        "pts_theme": pts_thm, "pts_tech": pts_tc,
                    })

            # 6. 20cm Deep Open Pool (>= 2019-07-29, non-yizi first board, close >= 2, amt >= 1e8, buyable_open)
            if is_20_s and is_zt_s and (not yz_v[ri_s]) and st_k == 1 and cl_v[ri_s] >= 2.0 and amt_v[ri_s] >= 1e8 and buy_op_ok:
                oh_r = _oh(tk, br)
                # dist_3d30 using exact 3-day sz399107 return ending on sig_dt
                r3_v = float(ret3_v[ri_s]) if np.isfinite(ret3_v[ri_s]) else 0.20
                d_m3_dt = eval_dts[di - 4] if di >= 4 else sig_dt
                sz_s = bench["sz399107_map"].get(sig_dt, 1.0)
                sz_3 = bench["sz399107_map"].get(d_m3_dt, sz_s)
                c_r3 = (sz_s / sz_3 - 1.0) if (sz_3 > 0) else 0.0
                dist_3d30 = round(0.30 - (r3_v - c_r3), 4)
                r20_base = float(arrs["adj_c"][max(sr_tk, ri_s - 20)])
                ret20_pct_v = (float(cl_v[ri_s]) * float(arrs["adjf"][ri_s]) / max(1e-6, r20_base) - 1.0) * 100.0 if (ri_s - sr_tk >= 20 and r20_base > 0) else 0.0
                # S_20cm_Theme (causal KPL proxy if has_kpl else 0)
                s20_thm = 0
                if has_kpl:
                    if km and km.get("p_sz", 0) >= 2:
                        s20_thm += 4
                    elif not km or km.get("p_sz", 0) <= 1:
                        s20_thm -= 4
                    if plate_peers:
                        pops = [float(opct_v[b_row_by_c6[p]]) for p in plate_peers if p in b_row_by_c6 and op_v[b_row_by_c6[p]] > 0]
                        if pops and float(np.mean(pops)) < -0.02:
                            s20_thm -= 6
                cs_s = _get_csrc_pit(anc, c6, sig_dt)
                cid_s = csrc2id.get(cs_s, 0)
                ind_sh5_v = float(ind5_sum[cid_s] / mkt5_sum * 100.0)
                rel_gap_thm = (op_pct_b * 100.0) - (np.mean([float(opct_v[b_row_by_c6[p]] * 100.0) for p in plate_peers if p in b_row_by_c6 and op_v[b_row_by_c6[p]] > 0]) if plate_peers else 0.0)
                day_20cm_rows.append({
                    "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                    "open_raw": op_raw_b, "open_pct": op_pct_b, "o2t1c_030": o2_val,
                    "has_tox": has_tox, "has_reg": has_reg,
                    "mkt20_zt_prev": mkt20_zt_prev, "mkt10_zt_prev": mkt10_zt_prev, "mkt_zt_prev": mkt_zt_prev,
                    "mkt20_0925_yizi_cnt": mkt20_0925_yz, "fb20_deep_cnt": fb20_deep_cnt,
                    "is_monday": is_mon, "real_free_mcap": rfm_v, "dist_3d30": dist_3d30,
                    "zt_cnt_60d": int(zt60_v[ri_s]), "s20_theme_delta": s20_thm,
                    "w24_xq_3d_pre": xq_3d, "w24_xq_1d_pre": xq_1d, "oh_xq_posts_1y_pct": xq_1y_pct,
                    "abn_above_ma10": float(abn_ma10_v[ri_s]), "us_vix_level_on": float(bn_buy.get("us_vix_level_on", 18.0)),
                    "comm_ring_tier": float(anc["comm_ring_map"].get(c6, 0)),
                    "off_low_250d": float(off250_v[ri_s]) if np.isfinite(off250_v[ri_s]) else 50.0,
                    "dd_1y_high": float(dd1y_v[ri_s]) if np.isfinite(dd1y_v[ri_s]) else -0.2,
                    "mkt_broken_rate": float(mk_sig.get("mkt_broken_rate", 0.30)),
                    "mkt_margin_pct": float(bn_buy.get("mkt_margin_to_float_pct_t1", np.nan)),
                    "comm_cyc_t1": float(bn_buy.get("comm_cyc_t1", np.nan)),
                    "rd25_rfm_pct_all_t1": float(mcap_pct_v[ri_s]) if np.isfinite(mcap_pct_v[ri_s]) else 0.5,
                    "ind_zt_share5_t1": ind_sh5_v, "cum_turn20": float(ct20_v[ri_s]) if np.isfinite(ct20_v[ri_s]) else 40.0,
                    "ret20_pct": float(ret20_pct_v),
                    "amt_ratio5v60_t1": float(bn_buy.get("L1_amt_ratio5v60_t1", np.nan)),
                    "mkt_turn_pct_3y_t1": float(bn_buy.get("mkt_turn_pct_3y_t1", np.nan)),
                    "oh_waves_3y_g15": oh_r["oh_waves_3y_g15"],
                    "oh_cool_days_since_last_zt": oh_r["oh_cool_days_since_last_zt"],
                    "ma_bull_score": float(mabull_v[ri_s]),
                    "abn_max_streak_30d_t1": oh_r["abn_max_streak_30d_t1"],
                    "auc_rel_gap_vs_thm10": float(rel_gap_thm),
                    "auc_thm10_has_yizi_open": thm10_yizi_open,
                    "macro_cn_bond_10y_t1": float(bn_buy.get("macro_cn_bond_10y_t1", 2.8)),
                    "mkt_amt_pct_3y_t1": float(bn_buy.get("mkt_amt_pct_3y_t1", 0.5)),
                    "mkt_bank_vs_tech_ret_t1": float(bn_buy.get("mkt_bank_vs_tech_ret_t1", 0.0)),
                    "mkt_csi1000_ret1d_t1": float(bn_buy.get("mkt_csi1000_ret1d_t1", 0.0)),
                    "mkt_zt_next_oc_t1": float(mk_sig.get("zt_next_oc", 0.0)),
                    "oh_streak3_waves_3y": oh_r["oh_streak3_waves_3y"],
                    "kpl_rk": float(km.get("rk_c", 99)),
                    "th_macro_40m_cycle_cos_t1": float(bn_buy.get("th_macro_40m_cycle_cos_t1", 0.0)),
                })

            # 7. Tier-0 《独立五板》 Pool (10cm non-ST, prev_streak >= 5, open <= +5.5% & non-yizi!)
            if is_main10 and is_zt_s and st_k >= 5 and buy_op_ok and op_pct_b <= 0.055 + 1e-8:
                # Find wave_start_row (first bar of continuous ZT streak ending at ri_s)
                ws_r = int(ri_s)
                while ws_r > sr_tk and zt_v[ws_r - 1]:
                    ws_r -= 1
                cands_5b.append({
                    "buy_date": bd, "sig_date": sig_dt, "buy_row": br, "ticker": tk, "c6": c6, "is_delisted": dl_flag,
                    "open_raw": op_raw_b, "open_pct": op_pct_b, "o2t1c_030": o2_val,
                    "prev_streak": st_k, "lock_top10": lock_v, "wave_start_row": ws_r,
                })

        if ho_day_n > 0:
            roll20_ho.append((ho_day_n, ho_day_zt))

        if day_1to2_rows:
            roll20_ho_rate = float(sum(ok for _, ok in roll20_ho[:-1][-20:]) / max(1, sum(n for n, _ in roll20_ho[:-1][-20:]))) if len(roll20_ho) > 1 else 0.45
            mk_sig_12 = {**mk_sig, "roll20_ho_zt": roll20_ho_rate}
            r12, p12, q12 = _score_1to2_day(day_1to2_rows, mk_sig_12, fb20_cln_cnt, is_mon, arrs, tk_ranges)
            raw_1to2_all.extend(r12); prod_1to2_all.extend(p12); qdiag_1to2_all.extend(q12)
        if day_20cm_rows:
            cands_20cm.extend(day_20cm_rows)

        # 8. Fangong Pool (ONLY on T0_TAPE triggered days: sig_dt triggered -> buy_date = bd!)
        if bool(mk_sig.get("t0_tape_triggered", False)):
            # Compute SW2 breadth & in-SW2 rank on sig_dt across all valid stocks
            sw2_groups: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for ri_s in idxs_s:
                if st_v[ri_s] or vol_v[ri_s] <= 0 or ld_v[ri_s] < 20 or not np.isfinite(ret1_v[ri_s]):
                    continue
                _, s2_nm = _get_sw2_pit(anc["sw2_hist"], str(c6_v[ri_s]), sig_dt)
                if s2_nm:
                    sw2_groups[s2_nm].append((int(ri_s), float(ret1_v[ri_s])))
            sw2_br: dict[str, float] = {}
            in_sw2_rk: dict[int, float] = {}
            for s2_nm, lst in sw2_groups.items():
                if len(lst) >= 3:
                    sw2_br[s2_nm] = sum(1 for _, v in lst if v >= 0.05) / len(lst)
                if len(lst) >= 2:
                    lst_s = sorted(lst, key=lambda x: x[1])
                    n_l = len(lst_s)
                    for idx_r, (ri_x, _) in enumerate(lst_s):
                        in_sw2_rk[ri_x] = (idx_r + 0.5) / n_l

            c20_fg, c10_fg = [], []
            for ri_s in idxs_s:
                if st_v[ri_s] or vol_v[ri_s] <= 0 or ld_v[ri_s] < 30 or cl_v[ri_s] < 1.5:
                    continue
                if amt20_v[ri_s] < 2e8 or not np.isfinite(dd60_v[ri_s]) or dd60_v[ri_s] - 1.0 > -0.20:
                    continue
                r1_s = float(ret1_v[ri_s]) if np.isfinite(ret1_v[ri_s]) else -1.0
                if r1_s < 0.05 or float(upsh_v[ri_s]) >= 0.25:
                    continue
                tk = str(tk_v[ri_s]); c6 = str(c6_v[ri_s])
                br = b_row_by_tk.get(tk)
                if br is None:
                    continue
                ma5_p = float(ma5_pre_v[ri_s]) if np.isfinite(ma5_pre_v[ri_s]) and ma5_pre_v[ri_s] > 0 else float(cl_v[ri_s])
                bma5 = (float(d0cl_v[ri_s]) / ma5_p - 1.0) if np.isfinite(d0cl_v[ri_s]) else 0.0
                a20_p = float(amt20_pre_v[ri_s]) if np.isfinite(amt20_pre_v[ri_s]) and amt20_pre_v[ri_s] > 0 else float(amt_v[ri_s])
                amtr20 = float(amt_v[ri_s]) / max(a20_p, 1.0)
                _, s2_nm = _get_sw2_pit(anc["sw2_hist"], c6, sig_dt)
                # Causal S_Fangong_Theme from KPL if active
                s_fg_thm = 0
                if has_kpl:
                    km_fg = kpl_sk.get((sig_dt, c6), {})
                    psz_f = int(km_fg.get("p_sz", 0))
                    if psz_f >= 3: s_fg_thm += 2
                    elif psz_f in (1, 2): s_fg_thm -= 2
                    if int(km_fg.get("n_yizi", 0)) >= 1: s_fg_thm -= 2

                rec_fg = {
                    "ticker": tk, "c6": c6, "b_row": br, "is_delisted": bool(dl_v[br]),
                    "open_pct": float(opct_v[br]), "buyable_open": bool(buyop_v[br]), "o2t1c_030": float(o2t1c_v[br]),
                    "bias_ma5_pre": bma5, "r1_tminus1": float(d0pct_v[ri_s]) if np.isfinite(d0pct_v[ri_s]) else 0.0,
                    "dd20_pre": (float(dd20_v[ri_s]) - 1.0) if np.isfinite(dd20_v[ri_s]) else -0.20,
                    "r1_t0": r1_s, "is_zt_t0": bool(zt_v[ri_s]), "upsh": float(upsh_v[ri_s]), "amtr20": amtr20,
                    "in_sw2_rank": float(in_sw2_rk.get(int(ri_s), 0.5)), "sw2_breadth": float(sw2_br.get(s2_nm, 0.0)),
                    "fmv_yi": float(mcap_v[ri_s]), "s_fg_theme": s_fg_thm,
                }
                if is20_v[ri_s]:
                    c20_fg.append(rec_fg)
                elif c6.startswith(("00", "60", "30")):
                    c10_fg.append(rec_fg)
            fg_days[bd] = {"sig_date": sig_dt, "cands_20": c20_fg, "cands_10": c10_fg}

    print(f"[TrackA] Extraction done in {time.time()-t0:.1f}s | Cands: 3to4={len(cands_3to4)} 2to3={len(cands_2to3)} high={len(cands_high)} 4to5={len(cands_4to5)} 20cm={len(cands_20cm)} 5b={len(cands_5b)} fg_days={len(fg_days)}", flush=True)

    # Score all pools (3to4 first so causal D4 state feeds into 4to5)
    raw_34, p_34_noml, p_34_withml, s34_skel_scores = _score_3to4_pool(cands_3to4, arrs, tk_ranges, frozen_ml)
    sl_34 = pe.select_standalone_slot(p_34_noml, "score") if not p_34_noml.empty else pd.DataFrame()
    held34_keys = set(zip(sl_34["buy_date"], sl_34["ticker"])) if not sl_34.empty else set()

    raw_23, p_23_noml, p_23_origml = _score_2to3_pool(cands_2to3, arrs, tk_ranges, frozen_ml)
    raw_hi, p_hi = _score_high_pool(cands_high, arrs, tk_ranges)
    p_hi_us = p_hi.copy()
    if not p_hi.empty:
        # Check US drop veto subset on high
        hi_veto_keys = {(r["buy_date"], r["ticker"]) for r in cands_high if r["us_drop_veto"]}
        p_hi_us = p_hi[~p_hi.apply(lambda row: (row["buy_date"], row["ticker"]) in hi_veto_keys, axis=1)].copy()

    raw_45, p_45 = _score_4to5_pool(cands_4to5, arrs, tk_ranges, s34_skel_scores, held34_keys)
    p20_dict = _score_20cm_pool(cands_20cm, arrs, tk_ranges, frozen_ml)
    p5b_dict = _score_5board_pool(cands_5b, arrs, tk_ranges, bench)
    pfg_dict = _score_fangong_pool(fg_days, arrs, tk_ranges)

    pools = {
        "high": p_hi,
        "high_USVeto": p_hi_us,
        "4to5": p_45,
        "3to4_NoML": p_34_noml,
        "3to4_WithML": p_34_withml,
        "2to3_OrigML": p_23_origml,
        "2to3_NoML": p_23_noml,
        "1to2_FrozenProd": pd.DataFrame(prod_1to2_all),
        "1to2_QuantDiag": pd.DataFrame(qdiag_1to2_all),
        "20cm_LitePure5F_Strict4": p20_dict["20cm_LitePure5F_Strict4"],
        "20cm_LitePure4F_NoSeal": p20_dict["20cm_LitePure4F_NoSeal"],
        "20cm_V231_Base": p20_dict["20cm_V231_Base"],
        "20cm_OrigML": p20_dict["20cm_OrigML"],
        "fangong_Frozen20cm": pfg_dict["fangong_Frozen20cm"],
        "fangong_10cm_Diag": pfg_dict["fangong_10cm_Diag"],
        "5board_SZ": p5b_dict["5board_SZ"],
        "5board_All10": p5b_dict["5board_All10"],
        "5board_All10_ChainD2": p5b_dict["5board_All10_ChainD2"],
    }
    raw_pools = {
        "Raw_high": raw_hi,
        "Raw_4to5": raw_45,
        "Raw_3to4": raw_34,
        "Raw_2to3": raw_23,
        "Raw_1to2": pd.DataFrame(raw_1to2_all),
        "Raw_20cm": p20_dict["Raw_20cm"],
        "Raw_5board": p5b_dict["5board_Raw_All10"],
        "Raw_fangong20": pfg_dict["Raw_fangong20"],
        "Raw_fangong10": pfg_dict["Raw_fangong10"],
    }
    return {
        "pools": pools,
        "raw_pools": raw_pools,
        "feature_coverage_audit": compute_feature_coverage_audit(),
        "arrs": arrs,
    }
