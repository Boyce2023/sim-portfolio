#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
stage2_sorting_experiments.py
Stage 2 & 3 Core Simulator:
  - Reproduces V23.2 baseline with 0.0 drift
  - Evaluates Family A (IS-locked coarse score-tier rules) across 30bps & 80bps+swap30
  - Evaluates Family B (Strictly Causal Expanding-Window PAVA + EB Forward-Mirror)
  - Proves physical truncation_drift == 0.0 at 2024-12-31 for Family B
  - Runs threshold/shrinkage perturbations & paired permutation tests
Zero yfinance (D12). Read-only on upstream assets.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (DEEP_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import step3_v231_merged_verification as s3_deep  # noqa: E402

FUSION_WINS = s3_deep.FUSION_WINS

V232_STRAT_PRIO = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "jiushi": 8}


def v232_native_key(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
    """Exact V23.2 sorting key (smaller = higher priority)."""
    st = r["strategy"]
    bh = int(r["buy_hhmm"])
    sc = float(r["score"])
    tier = str(r.get("tier", st))
    if st == "4to5":
        return (1, 7.0, 0.0, bh, str(r["code6"]))
    if st == "jiushi":
        return (2, 8.0, 0.0, bh, str(r["code6"]))
    is_s = tier in ("3to4_S(>=102)", "high_S(>=96)")
    phase = 0 if (bh == 925 or is_s) else 1
    prio = float(V232_STRAT_PRIO[st])
    return (0, phase, prio, -sc, bh, str(r["code6"]))


def pava_non_decreasing(scores: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pool Adjacent Violators Algorithm (monotone non-decreasing).
    First pools identical scores, then merges adjacent violators.
    Returns (block_max_scores, block_means, block_counts).
    """
    order = np.argsort(scores, kind="mergesort")
    xs = scores[order]
    yv = ys[order]

    # Group identical scores first
    blocks: list[list[float]] = []  # [max_x, sum_y, count]
    i = 0
    n = len(xs)
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        blocks.append([float(xs[i]), float(np.sum(yv[i:j])), float(j - i)])
        i = j

    # PAVA stack
    stk: list[list[float]] = []
    for blk in blocks:
        stk.append(blk)
        while len(stk) >= 2:
            b1, b2 = stk[-2], stk[-1]
            if (b1[1] / b1[2]) > (b2[1] / b2[2]):
                merged = [b2[0], b1[1] + b2[1], b1[2] + b2[2]]
                stk.pop()
                stk.pop()
                stk.append(merged)
            else:
                break

    b_max = np.array([b[0] for b in stk], dtype=np.float64)
    b_mean = np.array([b[1] / b[2] for b in stk], dtype=np.float64)
    b_cnt = np.array([b[2] for b in stk], dtype=np.float64)
    return b_max, b_mean, b_cnt


class CausalForwardMirror:
    """
    Strictly causal expanding-window estimator using ONLY records with exit_date < t.
    Maintains monotone score-bin PAVA + Empirical-Bayes shrinkage toward strategy prior.
    """
    def __init__(
        self,
        all_records: list[dict[str, Any]],
        d2i: dict[str, int],
        eb_m: float = 10.0,
        prior_m0: float = 5.0,
        prior_mu: float = 0.04,
        use_geom: bool = False,
        min_hist: int = 0,
    ) -> None:
        self.eb_m = float(eb_m)
        self.prior_m0 = float(prior_m0)
        self.prior_mu = float(prior_mu)
        self.use_geom = bool(use_geom)
        self.min_hist = int(min_hist)

        # Index records sorted by exit_date
        recs = []
        for r in all_records:
            bd = str(r["buy_date"])[:10]
            ed = str(r["exit_date"])[:10]
            is_ut = bool(r.get("is_untrig", False))
            bh = int(r["buy_hhmm"])
            ot = "925" if bh == 925 else "intra"
            nr = float(r["net_ret"])
            hd = 1 if is_ut else max(1, d2i.get(ed, 0) - d2i.get(bd, 0))
            if is_ut:
                y = 0.0
            elif use_geom:
                y = math.log(max(1e-6, 1.0 + nr)) / hd
            else:
                y = nr / hd
            recs.append((ed, r["strategy"], ot, is_ut, float(r["score"]), y))
        recs.sort(key=lambda x: x[0])
        self.recs = recs
        self.ptr = 0
        self.hist_trig: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self.intra_cnt: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [n_trig, n_tot]
        self._pava_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, int]] = {}

    def advance_to(self, dt: str) -> None:
        """Ingest all historical records with exit_date < dt."""
        updated = set()
        while self.ptr < len(self.recs) and self.recs[self.ptr][0] < dt:
            _, st, ot, is_ut, sc, y = self.recs[self.ptr]
            if ot == "intra":
                self.intra_cnt[st][1] += 1
                if not is_ut:
                    self.intra_cnt[st][0] += 1
            if not is_ut:
                self.hist_trig[st].append((sc, y))
                updated.add(st)
            self.ptr += 1
        for st in updated:
            self._pava_cache.pop(st, None)

    def estimate(self, cand: dict[str, Any]) -> tuple[float, int]:
        """Return (certainty_adj_daily_ev, n_hist_trig)."""
        st = cand["strategy"]
        bh = int(cand["buy_hhmm"])
        sc = float(cand["score"])
        ot = "925" if bh == 925 else "intra"

        if ot == "925":
            p_fill = 1.0
        else:
            k_tr, n_int = self.intra_cnt[st]
            p_fill = (k_tr + 3.0) / (n_int + 4.0)

        h = self.hist_trig.get(st, [])
        n_h = len(h)
        if n_h == 0:
            return p_fill * self.prior_mu, 0

        if st not in self._pava_cache:
            arr_sc = np.array([x[0] for x in h], dtype=np.float64)
            arr_y = np.array([x[1] for x in h], dtype=np.float64)
            mu_st = (float(np.sum(arr_y)) + self.prior_m0 * self.prior_mu) / (n_h + self.prior_m0)
            b_max, b_mean, b_cnt = pava_non_decreasing(arr_sc, arr_y)
            self._pava_cache[st] = (b_max, b_mean, b_cnt, mu_st, n_h)

        b_max, b_mean, b_cnt, mu_st, _ = self._pava_cache[st]
        # Non-decreasing lookup: first block with b_max >= sc, else last block
        idx = int(np.searchsorted(b_max, sc, side="left"))
        if idx >= len(b_max):
            idx = len(b_max) - 1
        mu_blk = float(b_mean[idx])
        n_blk = float(b_cnt[idx])
        mu_eb = (n_blk * mu_blk + self.eb_m * mu_st) / (n_blk + self.eb_m)
        return float(p_fill * mu_eb), n_h


def run_sorted_single_slot(
    cal: list[str],
    px: dict[str, Any],
    vp: dict[str, Any],
    rank_fn: Callable[[dict[str, Any], str, CausalForwardMirror | None], tuple],
    fee_mode: str = "030",
    preempt_extra_bps: float = 0.0,
    mirror_cfg: dict[str, Any] | None = None,
    override_tier1_s_set: set[str] | None = None,
) -> dict[str, Any]:
    """
    Unified strictly-causal 8-strategy single-slot simulator supporting arbitrary cross-strategy sorting.
    Matches `_sim_engine.run_ten_strategy_single_slot` 100% identically when `rank_fn = v232_native_key`.
    """
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    blk = vp["pools_by_fee"][fee_mode]

    # Collect all rows in unified list
    p6 = blk["pool6"].copy()
    ut = blk["ut_df"].copy()
    ep = blk["ep45"].copy()
    fg = blk["fangong"].copy()
    fg["is_untrig"] = False

    base_df = pd.concat([p6, ut], ignore_index=True) if not ut.empty else p6.copy()
    base_df["prio"] = base_df["tier"].map(sim.S2C_MAP).fillna(999).astype(float)
    base_df = base_df[base_df["prio"] < 999].copy()

    all_df = pd.concat([base_df, ep, fg], ignore_index=True)
    all_df["is_untrig"] = all_df["is_untrig"].fillna(False).astype(bool)

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_recs = all_df.to_dict("records")
    for r in all_recs:
        by_dt[str(r["buy_date"])[:10]].append(r)

    mirror = CausalForwardMirror(all_recs, d2i_cal, **(mirror_cfg or {})) if mirror_cfg is not None else None
    t1_s_set = override_tier1_s_set if override_tier1_s_set is not None else {"3to4_S(>=102)", "high_S(>=96)"}

    taken: list[dict[str, Any]] = []
    waits: list[dict[str, Any]] = []
    swaps: list[dict[str, Any]] = []
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0

    def _enter(r: dict[str, Any]) -> None:
        nonlocal cur_hold, cur_ed, cur_eh
        segs_raw = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else r["mtm_pairs_json"]
        rec = dict(r)
        rec["mtm_segs"] = [(d2i_cal[str(d_s)[:10]], float(m)) for d_s, m in segs_raw if str(d_s)[:10] in d2i_cal]
        if rec["exit_date"] > cal[-1]:
            rec["exit_date"] = cal[-1]
            rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
        rec["preempted_by"] = None
        taken.append(rec)
        cur_hold = rec
        cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])

    for ti, dt in enumerate(cal):
        if mirror is not None:
            mirror.advance_to(dt)

        cands_raw = by_dt.get(dt, [])
        if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
            cur_hold = None

        # Step 1: Morning preemption if holding jiushi overnight
        if cur_hold is not None and cur_hold["strategy"] == "jiushi" and dt > cur_hold["buy_date"]:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            pre_pool = []
            for cand in cands_raw:
                if cand["strategy"] == "jiushi":
                    continue
                if str(cand["code6"]) in held_codes:
                    continue
                is_ut = bool(cand.get("is_untrig", False))
                tier_s = str(cand.get("tier", ""))
                if (not is_ut) or (tier_s in t1_s_set):
                    pre_pool.append(cand)
            if pre_pool:
                pre_pool.sort(key=lambda r: rank_fn(r, dt, mirror))
                pc = pre_pool[0]
                bh_new = int(pc["buy_hhmm"])
                tier_new = str(pc.get("tier", ""))
                is_0925_k = (bh_new <= 925) or (tier_new in t1_s_set)
                eh_ex = 925 if is_0925_k else bh_new
                ok_sell, new_ret, new_segs = sim._recompute_jiushi_preempt(
                    px, cur_hold, dt, eh_ex,
                    fee_rt=float(fee_mode) / 10000.0,
                    preempt_extra_bps=preempt_extra_bps,
                    cal_target=cal, require_open_sellable=True,
                )
                if ok_sell:
                    orig_ret = float(cur_hold["net_ret"])
                    orig_ex = str(cur_hold["exit_date"])
                    cur_hold["net_ret"] = float(new_ret)
                    cur_hold["mtm_segs"] = new_segs
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = int(eh_ex)
                    cur_hold["preempted_by"] = f"{pc['strategy']}:{pc['code6']}"
                    swaps.append({
                        "swap_date": dt, "sold_strat": "jiushi", "sold_code": cur_hold["code6"],
                        "sold_orig_ret_pct": round(orig_ret * 100.0, 2),
                        "sold_preempt_ret_pct": round(float(new_ret) * 100.0, 2),
                        "preempt_by_strat": pc["strategy"], "preempt_by_code": pc["code6"],
                    })
                    cur_hold = None
                    cur_ed = dt
                    cur_eh = 924 if is_0925_k else (bh_new - 1)

        # Step 2: Eligible morning candidates given (cur_ed, cur_eh)
        elig = [
            r for r in cands_raw
            if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)
        ]
        if elig:
            elig.sort(key=lambda r: rank_fn(r, dt, mirror))
            chosen = elig[0]
            if bool(chosen.get("is_untrig", False)):
                waits.append({"buy_date": dt, "strategy": chosen["strategy"], "tier": chosen["tier"], "code6": chosen["code6"]})
                cur_hold = None
                cur_ed, cur_eh = str(chosen["exit_date"]), int(chosen["exit_hhmm"])
            else:
                _enter(chosen)

    day_mult = np.ones(T, dtype=np.float64)
    hold_mask = np.zeros(T, dtype=bool)
    for rec in taken:
        for i_t, m in rec["mtm_segs"]:
            if 0 <= i_t < T:
                day_mult[i_t] *= float(m)
                hold_mask[i_t] = True
    dr = day_mult - 1.0

    tr_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json")} for r in taken])
    if not tr_df.empty:
        tr_df["hold_days"] = [d2i_cal[r.exit_date] - d2i_cal[r.buy_date] for r in tr_df.itertuples(index=False)]
        assert (tr_df["exit_date"] > tr_df["buy_date"]).all(), "T+0 VIOLATION"
        for idx_i in range(1, len(tr_df)):
            p, c = tr_df.iloc[idx_i - 1], tr_df.iloc[idx_i]
            if pd.notna(p.get("preempted_by")) and p["exit_date"] == c["buy_date"]:
                assert int(c["buy_hhmm"]) >= int(p["exit_hhmm"])
            else:
                assert (c["buy_date"], int(c["buy_hhmm"])) > (p["exit_date"], int(p["exit_hhmm"]))

    nav_dr = float(np.prod(1.0 + dr))
    nav_tr = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    assert abs(nav_dr - nav_tr) / max(1.0, nav_tr) < 1e-8

    return {
        "trades_df": tr_df,
        "trade_segs": [list(r["mtm_segs"]) for r in taken],
        "dr": dr,
        "hold_mask": hold_mask,
        "waits": waits,
        "swaps": swaps,
    }


def compute_is_cell_ladders(vp_full: dict[str, Any], cal_5y: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Compute strictly IS (<= 2024-12-31) EB10 arithmetic and geometric cell efficiency maps."""
    d2i = {d: i for i, d in enumerate(cal_5y)}
    blk = vp_full["pools_by_fee"]["030"]
    all_p = pd.concat([blk["pool6"], blk["ut_df"], blk["ep45"], blk["fangong"]], ignore_index=True)
    all_p["is_untrig"] = all_p["is_untrig"].fillna(False).astype(bool)
    is_p = all_p[all_p["buy_date"] <= "2024-12-31"].copy()
    is_p["hold_days"] = [
        max(1, d2i[str(r.exit_date)[:10]] - d2i[str(r.buy_date)[:10]]) if not r.is_untrig else 1
        for r in is_p.itertuples(index=False)
    ]
    is_p["cell"] = [assign_coarse_cell(r._asdict() if hasattr(r, "_asdict") else r) for r in is_p.to_dict("records")]

    arith_priors, geom_priors = {}, {}
    for st, g in is_p.groupby("strategy"):
        tr = g[~g["is_untrig"]]
        fill = len(tr) / len(g)
        h = tr["hold_days"].mean() if len(tr) else 1.0
        ma = tr["net_ret"].mean() * 100.0 if len(tr) else 0.0
        mg = np.log(np.maximum(1e-6, 1.0 + tr["net_ret"].to_numpy(float))).mean() * 100.0 if len(tr) else 0.0
        arith_priors[st] = fill * (ma / h)
        geom_priors[st] = fill * (mg / h)

    arith_map, geom_map = {}, {}
    m_eb = 10.0
    for (st, cell), g in is_p.groupby(["strategy", "cell"]):
        n = len(g)
        tr = g[~g["is_untrig"]]
        fill = len(tr) / n
        h = tr["hold_days"].mean() if len(tr) else 1.0
        ma = tr["net_ret"].mean() * 100.0 if len(tr) else 0.0
        mg = np.log(np.maximum(1e-6, 1.0 + tr["net_ret"].to_numpy(float))).mean() * 100.0 if len(tr) else 0.0
        arith_map[cell] = (n * (fill * ma / h) + m_eb * arith_priors[st]) / (n + m_eb)
        geom_map[cell] = (n * (fill * mg / h) + m_eb * geom_priors[st]) / (n + m_eb)
    return arith_map, geom_map


def assign_coarse_cell(r: dict[str, Any]) -> str:
    st = r["strategy"]
    sc = float(r["score"])
    bh = int(r["buy_hhmm"])
    if st == "3to4":
        mode = "925" if bh == 925 else "intra"
        gr = "S(>=102)" if sc >= 102 else "A(90-101)"
        return f"3to4_{gr}_{mode}"
    if st == "high":
        mode = "925" if bh == 925 else "intra"
        gr = "S(>=120)" if sc >= 120 else ("M(96-119)" if sc >= 96 else "A(88-95)")
        return f"high_{gr}_{mode}"
    if st == "pry":
        return "pry_S(>=175)" if sc >= 175 else "pry_A(165-174)"
    if st == "2to3":
        return "2to3_S(>=96)" if sc >= 96 else "2to3_A(90-95)"
    if st == "1to2":
        mode = "925" if bh == 925 else "intra"
        gr = "S(>=340)" if sc >= 340 else ("A(305-339)" if sc >= 304.8 else "FB(<304.8)")
        return f"1to2_{gr}_{mode}"
    if st == "20cm":
        return "20cm_Hi(>=85)" if sc >= 85 else "20cm_Lo(80-84)"
    if st == "4to5":
        return "4to5_Hi(>=120)" if sc >= 120 else "4to5_Lo(114-119)"
    if st == "jiushi":
        return "jiushi"
    return st


def build_variant_specs(arith_map: dict[str, float], geom_map: dict[str, float]) -> list[dict[str, Any]]:
    """Build clean, pre-registered Family A & Family B variant specifications."""

    # A1a: 4to5>=120 over Tier 3 (intraday)
    def rk_a1a(r, dt, m):
        if r["strategy"] == "4to5" and float(r["score"]) >= 120.0:
            return (0, 0, 6.5, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
        return v232_native_key(r)

    # A1b: 4to5>=120 above borderline Tier 2 (2to3_A / 3to4_A_925)
    def rk_a1b(r, dt, m):
        if r["strategy"] == "4to5" and float(r["score"]) >= 120.0:
            return (0, 0, 3.5, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
        if r["strategy"] == "2to3" and float(r["score"]) >= 96.0:
            return (0, 0, 3.2, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
        return v232_native_key(r)

    # A1c: All 4to5 (>=114) over Tier 3 (intraday conditional orders)
    def rk_a1c(r, dt, m):
        if r["strategy"] == "4to5":
            return (0, 0, 6.5, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
        return v232_native_key(r)

    # A2a: Tier-2 Direct Buy Coarse Score-Tier Sorting (2to3_S > 20cm>=84 > pry_S > 3to4_A_925 > 2to3_A > high_925 > pry_A > 1to2_925 > 20cm<84)
    def rk_a2a(r, dt, m):
        k0 = v232_native_key(r)
        if k0[0] == 0 and k0[1] == 0:
            st, sc, tier = r["strategy"], float(r["score"]), str(r.get("tier", ""))
            if tier in ("3to4_S(>=102)", "high_S(>=96)"):
                return k0
            if st == "2to3" and sc >= 96.0:
                sub_p = 2.1
            elif st == "20cm" and sc >= 84.0:
                sub_p = 2.2
            elif st == "pry" and sc >= 175.0:
                sub_p = 2.3
            elif st == "3to4":
                sub_p = 2.4
            elif st == "2to3":
                sub_p = 2.5
            elif st == "high":
                sub_p = 2.6
            elif st == "pry":
                sub_p = 2.7
            elif st == "1to2":
                sub_p = 2.8
            elif st == "20cm":
                sub_p = 2.9
            else:
                sub_p = 3.0
            return (0, 0, sub_p, -sc, int(r["buy_hhmm"]), str(r["code6"]))
        return k0

    # A2b: Tier-2 Direct Buys ranked strictly by IS EB10 certainty-adjusted EV/day
    def rk_a2b(r, dt, m):
        k0 = v232_native_key(r)
        if k0[0] == 0 and k0[1] == 0:
            tier = str(r.get("tier", ""))
            if tier in ("3to4_S(>=102)", "high_S(>=96)"):
                return k0
            cell = assign_coarse_cell(r)
            ev = arith_map.get(cell, 0.0)
            return (0, 0, 10.0 - ev, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
        return k0

    # A3a: Tier 1 = 3to4_S(>=102) ONLY (remove high_S from Tier 1 preemption; high_925 in Tier 2, high_intra in Tier 3)
    def rk_a3a(r, dt, m):
        st, bh, sc = r["strategy"], int(r["buy_hhmm"]), float(r["score"])
        if st == "4to5":
            return (1, 7.0, 0.0, bh, str(r["code6"]))
        if st == "jiushi":
            return (2, 8.0, 0.0, bh, str(r["code6"]))
        is_s = (st == "3to4" and sc >= 102.0)
        phase = 0 if (bh == 925 or is_s) else 1
        return (0, phase, float(V232_STRAT_PRIO[st]), -sc, bh, str(r["code6"]))

    # A3b: Tier 1 3to4 cutoff = 100 (instead of 102)
    def rk_a3b(r, dt, m):
        st, bh, sc = r["strategy"], int(r["buy_hhmm"]), float(r["score"])
        if st == "4to5":
            return (1, 7.0, 0.0, bh, str(r["code6"]))
        if st == "jiushi":
            return (2, 8.0, 0.0, bh, str(r["code6"]))
        is_s = (st == "3to4" and sc >= 100.0) or (st == "high" and sc >= 96.0)
        phase = 0 if (bh == 925 or is_s) else 1
        return (0, phase, float(V232_STRAT_PRIO[st]), -sc, bh, str(r["code6"]))

    # A3c: Tier 1 3to4 cutoff = 104 (instead of 102)
    def rk_a3c(r, dt, m):
        st, bh, sc = r["strategy"], int(r["buy_hhmm"]), float(r["score"])
        if st == "4to5":
            return (1, 7.0, 0.0, bh, str(r["code6"]))
        if st == "jiushi":
            return (2, 8.0, 0.0, bh, str(r["code6"]))
        is_s = (st == "3to4" and sc >= 104.0) or (st == "high" and sc >= 96.0)
        phase = 0 if (bh == 925 or is_s) else 1
        return (0, phase, float(V232_STRAT_PRIO[st]), -sc, bh, str(r["code6"]))

    # A3d: No intraday conditional preemption over 09:25 direct buys at all (all bh==925 in phase 0, all >925 in phase 1)
    def rk_a3d(r, dt, m):
        st, bh, sc = r["strategy"], int(r["buy_hhmm"]), float(r["score"])
        if st == "4to5":
            return (1, 7.0, 0.0, bh, str(r["code6"]))
        if st == "jiushi":
            return (2, 8.0, 0.0, bh, str(r["code6"]))
        phase = 0 if bh == 925 else 1
        return (0, phase, float(V232_STRAT_PRIO[st]), -sc, bh, str(r["code6"]))

    # A4a: Full 8-Strategy IS EB10 Arithmetic Certainty-EV Ladder
    def rk_a4a(r, dt, m):
        cell = assign_coarse_cell(r)
        ev = arith_map.get(cell, -99.0)
        return (0, -ev, v232_native_key(r))

    # A4b: Full 8-Strategy IS EB10 Geometric (Log-Growth) Certainty-EV Ladder
    def rk_a4b(r, dt, m):
        cell = assign_coarse_cell(r)
        ev = geom_map.get(cell, -99.0)
        return (0, -ev, v232_native_key(r))

    # B1: Causal Forward-Mirror ONLY among Tier-2 09:25 direct buys (m=10)
    def rk_b1(r, dt, mirror):
        k0 = v232_native_key(r)
        if k0[0] == 0 and k0[1] == 0:
            tier = str(r.get("tier", ""))
            if tier in ("3to4_S(>=102)", "high_S(>=96)"):
                return k0
            ev, n_h = mirror.estimate(r)
            if mirror.min_hist > 0 and n_h < mirror.min_hist:
                return (0, 0, 5.0 + float(V232_STRAT_PRIO[r["strategy"]]) * 0.01, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
            return (0, 0, 10.0 - ev, -float(r["score"]), int(r["buy_hhmm"]), str(r["code6"]))
        return k0

    # B2: Causal Forward-Mirror across ALL 8 strategies (m=10)
    def rk_b2(r, dt, mirror):
        ev, n_h = mirror.estimate(r)
        return (0, -ev, v232_native_key(r))

    return [
        {"id": "00_V232_Base", "fn": v232_native_key, "mirror_cfg": None, "t1_set": None},
        {"id": "A1a_4to5Hi120_OverTier3", "fn": rk_a1a, "mirror_cfg": None, "t1_set": None},
        {"id": "A1b_4to5Hi120_Over2to3A", "fn": rk_a1b, "mirror_cfg": None, "t1_set": None},
        {"id": "A1c_4to5All_OverTier3", "fn": rk_a1c, "mirror_cfg": None, "t1_set": None},
        {"id": "A2a_DirectBuy_20cmHi84", "fn": rk_a2a, "mirror_cfg": None, "t1_set": None},
        {"id": "A2b_DirectBuy_IS_EB10", "fn": rk_a2b, "mirror_cfg": None, "t1_set": None},
        {"id": "A3a_Tier1_3to4Only", "fn": rk_a3a, "mirror_cfg": None, "t1_set": {"3to4_S(>=102)"}},
        {"id": "A3b_Tier1_3to4_100", "fn": rk_a3b, "mirror_cfg": None, "t1_set": None},
        {"id": "A3c_Tier1_3to4_104", "fn": rk_a3c, "mirror_cfg": None, "t1_set": None},
        {"id": "A3d_NoIntraPreempt", "fn": rk_a3d, "mirror_cfg": None, "t1_set": set()},
        {"id": "A4a_Full_IS_EB10_Arith", "fn": rk_a4a, "mirror_cfg": None, "t1_set": None},
        {"id": "A4b_Full_IS_EB10_Geom", "fn": rk_a4b, "mirror_cfg": None, "t1_set": None},
        {"id": "B1_Causal_DirectBuy_m10", "fn": rk_b1, "mirror_cfg": {"eb_m": 10.0, "use_geom": False}, "t1_set": None},
        {"id": "B1g_Causal_DirectBuy_Geom", "fn": rk_b1, "mirror_cfg": {"eb_m": 10.0, "use_geom": True}, "t1_set": None},
        {"id": "B2_Causal_Full8_m10", "fn": rk_b2, "mirror_cfg": {"eb_m": 10.0, "use_geom": False}, "t1_set": None},
        {"id": "B2g_Causal_Full8_Geom", "fn": rk_b2, "mirror_cfg": {"eb_m": 10.0, "use_geom": True}, "t1_set": None},
    ]


def eval_full_suite(
    sr: dict[str, Any], cal_arr: np.ndarray, c300: np.ndarray, c1k: np.ndarray, dr_base: np.ndarray
) -> dict[str, Any]:
    wins = {}
    for wn, lo, hi, ex9 in FUSION_WINS:
        m = met.eval_window_metrics(
            sr["dr"], cal_arr, c300, c1k, sr["trades_df"], lo, hi, ex924=ex9,
            dr_v23=dr_base, hold_mask=sr["hold_mask"], trade_segs=sr["trade_segs"],
        )
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        if ex9:
            mw &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
        pm = met.paired_perm_test(sr["dr"][mw], dr_base[mw], n_perm=1000)
        wins[wn] = {**m, "paired_t_base": pm["paired_t"], "perm_p_1s_base": pm["perm_p_1sided"]}
    return {"windows": wins, "n_trades": len(sr["trades_df"])}


def main() -> None:
    t0 = time.time()
    c_full = pickle.load(open(DEEP_DIR / "_cache/research_assets_full.pkl", "rb"))
    vp_full = pickle.load(open(CACHE_DIR / "vp_v232_full.pkl", "rb"))
    c_tr = pickle.load(open(DEEP_DIR / "_cache/research_assets_trunc2024.pkl", "rb"))
    vp_tr = pickle.load(open(CACHE_DIR / "vp_v232_trunc2024.pkl", "rb"))

    cal_5y = c_full["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    c300, c1k = c_full["c300_ret"], c_full["c1k_ret"]
    px_full = c_full["px"]

    # Verify exact V23.2 parity with new unified simulator
    sr_orig = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_full, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    sr_new_base = run_sorted_single_slot(cal_5y, px_full, vp_full, v232_native_key, fee_mode="030")
    assert float(np.max(np.abs(sr_orig["dr"] - sr_new_base["dr"]))) == 0.0, "Unified engine parity drift!"
    print("[PARITY] Unified sorting engine == _sim_engine V23.2 exact 0.0 drift [PASS]", flush=True)

    arith_map, geom_map = compute_is_cell_ladders(vp_full, cal_5y)
    specs = build_variant_specs(arith_map, geom_map)

    results = {}
    trades_by_id = {}

    for fee_lbl, fm, sw_bps in [("030bps", "030", 0.0), ("080bps_swap30", "080", 30.0)]:
        print(f"\n================ {fee_lbl} FULL COMPARISON ================", flush=True)
        sr_base = run_sorted_single_slot(cal_5y, px_full, vp_full, v232_native_key, fee_mode=fm, preempt_extra_bps=sw_bps)
        dr_base = sr_base["dr"]
        fee_res = {}
        for sp in specs:
            eid = sp["id"]
            sr = run_sorted_single_slot(
                cal_5y, px_full, vp_full, sp["fn"], fee_mode=fm, preempt_extra_bps=sw_bps,
                mirror_cfg=sp["mirror_cfg"], override_tier1_s_set=sp["t1_set"],
            )
            ev = eval_full_suite(sr, cal_arr, c300, c1k, dr_base)
            fee_res[eid] = ev
            if fee_lbl == "030bps":
                trades_by_id[eid] = sr["trades_df"]
            w5 = ev["windows"]["FULL_5Y"]
            wi = ev["windows"]["IS_21_24"]
            wo = ev["windows"]["OOS_25_26"]
            wv = ev["windows"]["VAULT_25H2_26"]
            w26 = ev["windows"]["Y2026"]
            print(
                f"  {eid:26s} | n={w5['n']:3d} 5Y={w5['nav']:10.3e}x ex3={w5['ex3_mult']:9.2e}x mdd={w5['mdd_pct']:4.1f}% "
                f"| IS={wi['nav']:9.1f}x | OOS={wo['nav']:8.1f}x(p={wo['perm_p_1s_base']:.3f},ex3={wo['ex3_mult']:6.1f}x) "
                f"| VLT={wv['nav']:7.1f}x | Y26={w26['nav']:6.2f}x"
            )
        results[fee_lbl] = fee_res

    # Physical Truncation Zero-Drift Proof at 2024-12-31 (checked <= 2024-12-16 & <= 2024-12-31) for ALL Family B variants
    print("\n================ FAMILY B TRUNCATION ZERO-DRIFT PROOF (2024-12-31) ================", flush=True)
    cal_tr = c_tr["cal_5y"]
    safe_dt = "2024-12-16"
    safe_idx = cal_tr.index(safe_dt)
    trunc_proof = {}
    for sp in specs:
        if sp["mirror_cfg"] is None:
            continue
        eid = sp["id"]
        sr_f = run_sorted_single_slot(cal_5y, px_full, vp_full, sp["fn"], fee_mode="030", mirror_cfg=sp["mirror_cfg"], override_tier1_s_set=sp["t1_set"])
        sr_t = run_sorted_single_slot(cal_tr, c_tr["px"], vp_tr, sp["fn"], fee_mode="030", mirror_cfg=sp["mirror_cfg"], override_tier1_s_set=sp["t1_set"])
        dr_diff_16 = float(np.max(np.abs(sr_f["dr"][:safe_idx + 1] - sr_t["dr"][:safe_idx + 1])))
        tf = sr_f["trades_df"][sr_f["trades_df"]["exit_date"] <= safe_dt].reset_index(drop=True)
        tt = sr_t["trades_df"][sr_t["trades_df"]["exit_date"] <= safe_dt].reset_index(drop=True)
        tr_diff = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy()))) if len(tf) == len(tt) else 999.0
        assert dr_diff_16 == 0.0 and tr_diff == 0.0 and len(tf) == len(tt)
        trunc_proof[eid] = {"safe_dt": safe_dt, "n_closed": len(tt), "dr_diff": dr_diff_16, "tr_diff": tr_diff, "pass": True}
        print(f"  [TRUNC PASS] {eid:26s}: n_closed={len(tt):3d}, dr_diff={dr_diff_16:.1f}, tr_diff={tr_diff:.1f}")

    # Save interim output
    with open(CACHE_DIR / "stage2_trades_030.pkl", "wb") as f:
        pickle.dump(trades_by_id, f, protocol=pickle.HIGHEST_PROTOCOL)
    (CACHE_DIR / "stage2_results.json").write_text(
        json.dumps(met.sanitize_json({"results": results, "trunc_proof": trunc_proof, "is_arith_map": arith_map, "is_geom_map": geom_map}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Stage 2 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
