#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_grand_seal_engine.py
InstBeta V4 Strategy 1 (S1_PolicyBottom) Stage 8 Grand Seal Engine:
Unifies:
  1. A2_CrossDomain_Master (W567A + Wave2 + W0-3_t1 + W2A + W2C + Wave6 Sniper)
  2. W2B Top 60 Steel Factors (D1 PolicyLLM 820, D2 Heat, D3 Hyp105, D4 IR/EPS/MAINOP, D5 XQ, D6 HK/US Scissors)
  3. W2B Timing Factor h_S1_D1_02 (me_t_rescue_weight_5d, timing IC 0.4521)
  4. W3B Parsimonious 5F-8F Geometric Fusion Pearls (`CHAMP_1__PRUNED_5F`, `ANCHOR_EvoS1Causal__PRUNED_5F`)
Strictly causal, zero akshare/yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, mmap_mode='r', RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
W2_DIR = S1_DIR / "a2_wave2_burst"
A2M_DIR = S1_DIR / "a2_crossdomain_master"
W2A_CACHE = S1_DIR / "_cache/w2a_top60_factors"
W2B_CACHE = S1_DIR / "_cache/w2b_top60_factors"
W2C_CACHE = S1_DIR / "_cache/w2c_top40_factors"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(W2_DIR))
sys.path.insert(0, str(A2M_DIR))

from w567a_sim_engine import build_entry_schedule, compute_metrics
from wave2_burst_engine import summarize_wave2
from wave2_burst_experiment import _cost_pair, blend_nav_annual, compute_ex_topk, impact_bps
from crossdomain_engine import CrossDomainEnv, _eval_w6_signals


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


class GrandSealEnv(CrossDomainEnv):
    """
    Unified read-only mmap environment loading ALL 160 Steel Factors:
      - W2A Top 60 (`w2a_all`)
      - W2B Top 60 (`w2b`) + `h_S1_D1_02` regime timing (`rwt5`, `hr5`, `rwt10`)
      - W2C Top 40 (`w2c_all`)
      - Wave 6 exit arrays + W567A + Wave 2 base arrays
    """

    def __init__(
        self,
        w567a_cache: Path = W567A_DIR / "_cache",
        wave2_cache: Path = W2_DIR / "wave2_cache",
        w6_cache: Path = A2M_DIR / "_w6_cache",
        w2a_cache: Path = W2A_CACHE,
        w2b_cache: Path = W2B_CACHE,
        w2c_cache: Path = W2C_CACHE,
        cutoff_date: str | None = None,
    ):
        super().__init__(
            w567a_cache=w567a_cache,
            wave2_cache=wave2_cache,
            w6_cache=w6_cache,
            w2c_cache=w2c_cache,
            w2a_cache=w2a_cache,
            cutoff_date=cutoff_date,
        )

        # Load full W2A 60 & W2C 40 metadata + mmap arrays
        with open(w2a_cache / "_meta.json", encoding="utf-8") as f:
            w2am = json.load(f)
        self.w2a_all_names = list(w2am["factors"])
        for fn in self.w2a_all_names:
            if fn not in self.w2a:
                fp = w2a_cache / f"{fn}.npy"
                if fp.exists():
                    self.w2a[fn] = np.load(fp, mmap_mode="r")

        with open(w2c_cache / "_meta.json", encoding="utf-8") as f:
            w2cm = json.load(f)
        self.w2c_all_names = list(w2cm["factors"])
        for fn in self.w2c_all_names:
            if fn not in self.w2c:
                fp = w2c_cache / f"{fn}.npy"
                if fp.exists():
                    self.w2c[fn] = np.load(fp, mmap_mode="r")

        # Load W2B Top 60 Steel Factors (mmap_mode='r', aligned by codes)
        with open(w2b_cache / "_meta.json", encoding="utf-8") as f:
            w2bm = json.load(f)
        w2b_codes = w2bm.get("codes") or [str(x)[:6] for x in w2bm["tickers"]]
        w2b_cmap = {str(c): idx for idx, c in enumerate(w2b_codes)}
        self.w2b_col_idx = np.array([w2b_cmap.get(str(c), -1) for c in self.codes], dtype=np.int32)
        w2b_dates = w2bm.get("dates_ev") or w2bm.get("dates")
        assert list(w2b_dates[: self.T]) == list(self.dates), "Date mismatch between Wave2 and W2B!"
        self.w2b_names = list(w2bm["factors"])
        self.w2b: dict[str, np.ndarray] = {}
        for fn in self.w2b_names:
            fp = w2b_cache / f"{fn}.npy"
            if fp.exists():
                self.w2b[fn] = np.load(fp, mmap_mode="r")

        # W2B Regime Timing Arrays from w1b_daily_pit_panel (strictly <= T)
        self.rwt5 = self.panel["me_t_rescue_weight_5d"].fillna(0.0).to_numpy(np.float64)
        self.hr5 = self.panel["me_t_is_hard_rescue_5d"].fillna(0.0).to_numpy(np.float64)
        self.rwt10 = self.panel["llm_rescue_wt_10d"].fillna(0.0).to_numpy(np.float64)
        self.cl10 = self.panel["pos_cluster_causal_10d"].fillna(0.0).to_numpy(np.float64)

        self._eod_pool_cache: dict[int, np.ndarray] = {}
        self._rk_all_cache: dict[tuple[int, str], np.ndarray | None] = {}
        self._gs_cand_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _get_eod_liq2yi(self, t: int) -> np.ndarray:
        """Strictly T-close tradable amt20 >= 2.0yi mask (ZERO T+1 buy_open peeking!)."""
        c = self._eod_pool_cache.get(t)
        if c is not None:
            return c
        ac = self.adj_c_ff[t]
        fmv = np.nan_to_num(self.fmv[t], nan=0.0)
        amt20 = np.nan_to_num(self.amt20_yi[t], nan=0.0)
        m = (
            np.isfinite(ac) & (ac > 0.0)
            & self.is_non_bj
            & (~self.is_st[t])
            & (self.pit_u[t] == 0)
            & (self.dl[t] >= 60)
            & (fmv >= 25.0)
            & (amt20 >= 2.0)
        )
        self._eod_pool_cache[t] = m
        return m

    def _causal_rank01(self, t: int, fname: str) -> np.ndarray | None:
        """
        Strictly causal T-close cross-sectional percentile rank in [0, 1] over `liq_2yi & isfinite`.
        Returns None if < 10 stocks have finite values (era-inactive or stale feed like HK post-2026-09-15).
        """
        key = (t, fname)
        if key in self._rk_all_cache:
            return self._rk_all_cache[key]
        if fname in self.w2b:
            raw = np.full(self.N, np.nan, dtype=np.float64)
            vm = self.w2b_col_idx >= 0
            raw[vm] = np.array(self.w2b[fname][t, self.w2b_col_idx[vm]], dtype=np.float64)
        elif fname in self.w2a:
            raw = np.array(self.w2a[fname][t, self.w2a_col_idx], dtype=np.float64)
        elif fname in self.w2c:
            if t < self.i21_ev:
                self._rk_all_cache[key] = None
                return None
            raw = np.array(self.w2c[fname][t, self.w2c_col_idx], dtype=np.float64)
        else:
            raise KeyError(f"Unknown factor: {fname}")

        liq = self._get_eod_liq2yi(t)
        ok = liq & np.isfinite(raw)
        cnt = int(np.sum(ok))
        if cnt < 10:
            self._rk_all_cache[key] = None
            return None
        out = np.full(self.N, np.nan, dtype=np.float64)
        out[ok] = (rankdata(raw[ok], method="average") - 0.5) / float(cnt)
        self._rk_all_cache[key] = out
        return out

    def _w2b_centered_boost(self, t: int, w2b_weights: dict[str, float]) -> np.ndarray:
        """
        Computes zero-mean bounded W2B steel factor adjustment in [-0.5*sum_w, +0.5*sum_w].
        Era-inactive or stale factors (e.g. 2021+ pre-2021, HK post-2026-09-15, Flash post-2026-11-11)
        cleanly contribute 0.0 (no distortion, zero lookahead!).
        """
        if not w2b_weights:
            return np.zeros(self.N, dtype=np.float64)
        boost = np.zeros(self.N, dtype=np.float64)
        for fn, wt in w2b_weights.items():
            if abs(wt) < 1e-9:
                continue
            rk = self._causal_rank01(t, fn)
            if rk is None:
                continue
            boost += float(wt) * np.where(np.isfinite(rk), rk - 0.5, 0.0)
        return boost

    def get_gs_candidates(
        self,
        t: int,
        archetype: str,
        abl_cfg: dict | None = None,
        w2b_weights: dict[str, float] | None = None,
        w3b_recipe: dict | None = None,
        plateau_mult: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Unified candidate selection & scoring supporting:
          - Any A2 CrossDomain archetype + optional W2B centered steel weights
          - Any W3B Geometric Fusion recipe (`w3b_recipe`) + optional W2B steel weights
        """
        if w3b_recipe is not None:
            return self._get_w3b_gs_candidates(t, w3b_recipe, w2b_weights=w2b_weights, plateau_mult=plateau_mult)

        if not w2b_weights and abs(plateau_mult - 1.0) < 1e-6:
            return self.get_cd_candidates(t, archetype, abl_cfg=abl_cfg)

        key = (
            t, archetype,
            json.dumps(abl_cfg or {}, sort_keys=True),
            json.dumps(w2b_weights or {}, sort_keys=True),
            round(plateau_mult, 4),
        )
        cached = self._gs_cand_cache.get(key)
        if cached is not None:
            return cached

        idx_base, sc_base = self.get_cd_candidates(t, archetype, abl_cfg=abl_cfg)
        if len(idx_base) == 0:
            res = (idx_base, sc_base)
            self._gs_cand_cache[key] = res
            return res

        if w2b_weights:
            b_arr = self._w2b_centered_boost(t, w2b_weights)
            vals = sc_base + b_arr[idx_base]
            ord_i = np.argsort(-vals, kind="mergesort")
            res = (idx_base[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        else:
            res = (idx_base, sc_base)
        self._gs_cand_cache[key] = res
        return res

    def _get_w3b_gs_candidates(
        self,
        t: int,
        recipe: dict,
        w2b_weights: dict[str, float] | None = None,
        plateau_mult: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (
            "W3B", t,
            json.dumps(recipe, sort_keys=True),
            json.dumps(w2b_weights or {}, sort_keys=True),
            round(plateau_mult, 4),
        )
        cached = self._gs_cand_cache.get(key)
        if cached is not None:
            return cached

        liq_2yi = self._get_eod_liq2yi(t)
        sw2_id = np.clip(self.sw_l2[t], 0, len(self.sw2_names) - 1)
        has_sw = (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
        has_heat = (self.sw2_flash_avail_t1[t] == 1)
        inst_l3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_lead3_t1[t, sw2_id], nan=0.0), 0.0)
        ret_pct = np.where(has_sw, np.nan_to_num(self.sw2_ret_pct_t1[t, sw2_id], nan=0.5), 0.5)
        sw2_r60 = np.where(has_sw, np.nan_to_num(self.sw2_ret60[t, sw2_id], nan=0.0), 0.0)
        ind_p95 = np.where(has_sw, self.ind_rep_p95[t, sw2_id], 0)
        ind_overheat = (ind_p95 == 1) & (sw2_r60 >= 0.25) & ((ret_pct >= 0.70) if has_heat else True)
        tox_core = (self.reg_tox_90d[t] == 1) | (self.zt_150yi_trap_5d[t] == 1) | ind_overheat
        p_neg = (self.preann_neg[t] == 1)
        br_down_veto = (self.br_down_60d[t] >= 1.0)
        xq_overheat = np.nan_to_num(self.xq_pct_20d[t], nan=0.5) >= 0.90
        roe = np.nan_to_num(self.roe_pit[t], nan=-999.0)
        ocf = np.nan_to_num(self.ocf_ps_pit[t], nan=-999.0)
        rvy = np.nan_to_num(self.rev_yoy[t], nan=-999.0)
        not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))

        m = liq_2yi & (~tox_core) & (~p_neg) & (~br_down_veto) & not_collapse
        if recipe.get("xq_veto", True):
            m &= (~xq_overheat)
        if recipe.get("low_crowd", False):
            m &= (self.fund_hold_pct[t] < 12.0)

        r1 = np.nan_to_num(self.ret_1d[t], nan=0.0)
        dd60 = np.nan_to_num(self.dd60[t], nan=0.0)
        dd120 = np.nan_to_num(self.dd120[t], nan=0.0)
        mr40 = np.nan_to_num(self.mr40[t], nan=0.0)
        zt250 = np.nan_to_num(self.zt250[t], nan=0.0)
        zt_e = np.nan_to_num(self.zt_early_250[t], nan=0.0)
        amt_spk = np.nan_to_num(self.amt_spk[t], nan=1.0)
        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb
        pm = plateau_mult
        u = recipe["universe"]
        prev_mom = (mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0)

        if u == "U_Strict20_Ov":
            m &= is_20_strict & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_Adap20_Ov":
            b_mask = is_20_strict if t >= self.i20_idx else (is_20_or_cyb | prev_mom)
            m &= b_mask & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_Adap20_PrevLdr":
            b_mask = is_20_strict if t >= self.i20_idx else (is_20_or_cyb | prev_mom)
            m &= b_mask & prev_mom & ((dd60 <= -0.14 * pm) | (dd120 <= -0.22 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.10 * pm) & (amt_spk < 2.85)
            if not np.any(m):
                m = liq_2yi & (~tox_core) & (~p_neg) & (~br_down_veto) & not_collapse & b_mask & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_Strict20_Deep":
            m &= is_20_strict & ((dd60 <= -0.20 * pm) | (dd120 <= -0.30 * pm)) & (r1 >= 0.045 * pm) & (amt_spk >= 1.20 * pm)
        else:
            raise ValueError(f"Unknown W3B universe: {u}")

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
            self._gs_cand_cache[key] = res
            return res

        # Score available-only weighted geometric/linear fusion (supports W2A + W2B + W2C!)
        weights = dict(recipe["weights"])
        if w2b_weights:
            for k, v in w2b_weights.items():
                weights[k] = weights.get(k, 0.0) + float(v)
        renorm_mode = recipe.get("renorm_mode", "per_stock")
        use_geom = recipe.get("fusion_mode", "geom") == "geom"

        num = np.zeros(self.N, dtype=np.float64)
        den = np.zeros(self.N, dtype=np.float64)
        act_items = []
        for fn, w in weights.items():
            if w <= 0.0:
                continue
            rk = self._causal_rank01(t, fn)
            if rk is not None:
                act_items.append((fn, float(w), rk))
        tot_w = sum(w for _, w, _ in act_items)
        for _, w, rk in act_items:
            fin = np.isfinite(rk)
            if renorm_mode == "era_neutral":
                r_use = np.where(fin, rk, 0.50)
                val = np.log(0.15 + r_use) if use_geom else r_use
                num += w * val
                den += w
            else:
                r_use = np.where(fin, rk, 0.0)
                val = np.where(fin, np.log(0.15 + r_use) if use_geom else r_use, 0.0)
                num += np.where(fin, w * val, 0.0)
                den += np.where(fin, w, 0.0)
        ok_d = den >= (0.30 * tot_w if renorm_mode == "per_stock" else 1e-9)
        if use_geom:
            sc = np.where(ok_d & (den > 1e-9), np.exp(num / np.maximum(den, 1e-9)) - 0.15, 0.0)
        else:
            sc = np.where(ok_d & (den > 1e-9), num / np.maximum(den, 1e-9), 0.0)

        if recipe.get("w03_tilt", 0.0) > 0.0:
            sc = sc + float(recipe["w03_tilt"]) * (np.where(has_heat, np.clip(inst_l3, -1.0, 2.0) * 0.25, 0.0))

        vals = sc[idx]
        ord_i = np.argsort(-vals, kind="mergesort")
        res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self._gs_cand_cache[key] = res
        return res


def build_gs_entry_schedule(
    env: GrandSealEnv,
    trigger_name: str,
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_2",
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    win_days: int = 5,
    rwt5_super_thr: float | None = None,
    rwt5_gate_thr: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extends `build_entry_schedule` cleanly with optional `h_S1_D1_02` (`me_t_rescue_weight_5d`)
    super-regime upgrade (`rwt5_super_thr`) or weak-day filter (`rwt5_gate_thr`).
    """
    if rwt5_super_thr is None and rwt5_gate_thr is None:
        return build_entry_schedule(
            env, trigger_name, entry_mode=entry_mode, slot_mode=slot_mode,
            min_relay_up=min_relay_up, relay_gap=relay_gap, win_days=win_days,
        )

    T = env.T
    raw_mask = env.triggers[trigger_name].copy()
    if rwt5_gate_thr is not None:
        raw_mask = raw_mask & ((env.rwt5 >= float(rwt5_gate_thr)) | (env.v3_eod >= 70.0))

    active_t = np.zeros(T, dtype=bool)
    target_slots = np.zeros(T, dtype=np.int32)
    is_relay = np.zeros(T, dtype=bool)

    is_super_t = (env.amt_ratio20 >= 1.40) | (env.v3_m5 >= 75.0) | (env.up_ratio >= 0.88)
    if rwt5_super_thr is not None:
        is_super_t = is_super_t | (env.rwt5 >= float(rwt5_super_thr))

    def _slots_for(t: int) -> int:
        if slot_mode == "Slots_1":
            return 1
        if slot_mode == "Slots_2":
            return 2
        if slot_mode == "Slots_3":
            return 3
        if slot_mode == "DynSlot_1_2":
            return 1 if is_super_t[t] else 2
        if slot_mode == "DynSlot_1_3":
            return 1 if is_super_t[t] else 3
        raise ValueError(f"Unknown slot_mode: {slot_mode}")

    if entry_mode in ("ClusterRelay_Win5", "ClusterRelay_Win3", "ClusterRelay_T1"):
        w = 1 if entry_mode == "ClusterRelay_T1" else (3 if entry_mode == "ClusterRelay_Win3" else win_days)
        last_wave, last_ep_start = -999, -999
        for t in np.flatnonzero(raw_mask):
            if t >= T - 1:
                continue
            in_cluster = (t - last_ep_start <= 25)
            if not in_cluster:
                if t - last_wave >= 10:
                    last_ep_start = int(t); last_wave = int(t)
                    s_cnt = _slots_for(t)
                    for k in range(t, min(T - 1, t + w)):
                        active_t[k] = True; target_slots[k] = s_cnt
            else:
                if (t - last_wave >= relay_gap) and (env.up_ratio[t] >= min_relay_up):
                    last_wave = int(t); s_cnt = _slots_for(t)
                    for k in range(t, min(T - 1, t + w)):
                        active_t[k] = True; target_slots[k] = max(target_slots[k], s_cnt); is_relay[k] = True
    elif entry_mode == "TwoStage_Relay":
        last_ep = -999
        for t in np.flatnonzero(raw_mask):
            if t >= T - 1:
                continue
            if t - last_ep >= 10:
                last_ep = int(t); s_cnt = _slots_for(t)
                for k in range(t, min(T - 1, t + 3)):
                    active_t[k] = True; target_slots[k] = s_cnt
                for k in range(t + 5, min(T - 1, t + 16)):
                    is_bull_k = (env.csi300_gt_ma60[k] and env.chinext_gt_ma20[k]) or (env.amt_ratio20[k] >= 1.30 and env.chinext_gt_ma20[k])
                    if is_bull_k or raw_mask[k]:
                        active_t[k] = True; target_slots[k] = max(target_slots[k], s_cnt); is_relay[k] = True
    else:
        return build_entry_schedule(
            env, trigger_name, entry_mode=entry_mode, slot_mode=slot_mode,
            min_relay_up=min_relay_up, relay_gap=relay_gap, win_days=win_days,
        )
    return active_t, target_slots, is_relay


def simulate_grand_seal(
    env: GrandSealEnv,
    trigger_name: str,
    archetype: str,
    entry_mode: str = "ClusterRelay_Win5",
    slot_mode: str = "Slots_1",
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    exit_mode: str = "AsymTail_D10_P12_F8_T15",
    exit_params: dict | None = None,
    stage2_archetype: str | None = None,
    abl_cfg: dict | None = None,
    w2b_s1_weights: dict[str, float] | None = None,
    w2b_s2_weights: dict[str, float] | None = None,
    w3b_s1_recipe: dict | None = None,
    w3b_s2_recipe: dict | None = None,
    rwt5_super_thr: float | None = None,
    rwt5_gate_thr: float | None = None,
    rwt5_s2_thr: float | None = None,
    plateau_mult: float = 1.0,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    use_ind_overheat_exit: bool = True,
) -> dict:
    """
    Strictly causal daily-MTM T+1 simulator supporting A2 CrossDomain, W2B Steel,
    h_S1_D1_02 Timing Regime, and W3B Geometric Fusion.
    """
    ep = dict(exit_params or {})
    T = env.T
    active_t, target_slots, is_relay_t = build_gs_entry_schedule(
        env, trigger_name, entry_mode=entry_mode, slot_mode=slot_mode,
        min_relay_up=min_relay_up, relay_gap=relay_gap,
        rwt5_super_thr=rwt5_super_thr, rwt5_gate_thr=rwt5_gate_thr,
    )

    adj_o = env.adj_open
    adj_c = env.adj_c_ff
    buy_op = env.buy_open
    sell_op = env.sell_open
    last_idx = env.last_idx
    ma_map = {"MA5": env.ma5, "MA10": env.ma10, "MA20": env.ma20, "MA30": env.ma30}

    use_w6_sniper = bool(ep.get("w6_sniper", False))
    use_w6_shield = bool(ep.get("w6_shield", False))
    w6_sniper_min_ret = float(ep.get("w6_sniper_min_ret", 0.15))
    w6_shield_max_trail = float(ep.get("w6_shield_max_trail", 0.24))
    w6_grace_promo = bool(ep.get("w6_grace_promo", False))
    w6_mode = str(ep.get("w6_mode", "full"))

    nav_daily = np.ones(T, dtype=np.float64)
    active_days = np.zeros(T, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}

    for t in range(T):
        if t > 0:
            still = []
            for p in positions:
                j = p["j"]
                if p["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_end = (t >= int(last_idx[j]))
                    if can_sell or is_end:
                        raw_px = float(adj_o[t, j]) if (can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0) else float(adj_c[min(t, max(0, int(last_idx[j]))), j])
                        net_px = raw_px * (1.0 - sell_cost)
                        cash += p["shares"] * net_px
                        ret = net_px / p["entry_px"] - 1.0
                        c300_o = env.csi300_open[p["entry_t"]]
                        b_ret = (env.csi300_open[t] / c300_o - 1.0) if (np.isfinite(env.csi300_open[t]) and np.isfinite(c300_o) and c300_o > 0) else 0.0
                        trades.append({
                            "j": j,
                            "ticker": str(env.tickers[j]),
                            "name": env.names_map.get(str(env.codes[j]), str(env.codes[j])),
                            "signal_t": p["signal_t"],
                            "signal_date": str(env.dates[p["signal_t"]]),
                            "entry_t": p["entry_t"],
                            "entry_date": str(env.dates[p["entry_t"]]),
                            "exit_t": t,
                            "exit_date": str(env.dates[t]),
                            "year": str(env.dates[p["entry_t"]])[:4],
                            "hold_days": t - p["entry_t"],
                            "entry_gap_pct": round(p["entry_gap"] * 100.0, 2),
                            "ret": float(ret),
                            "alloc_frac": p["alloc_frac"],
                            "csi300_ret": float(b_ret),
                            "reason": p["exit_reason"],
                            "stage": p["stage"],
                            "promoted": bool(p["promoted"]),
                            "dt_defer_days": int(p["dt_defer_days"]),
                        })
                        cd = 1 if p["exit_reason"].startswith(("Fixed_", "ASYM_BASE", "BEAR_")) else 3
                        cooldown_until[j] = t + cd
                    else:
                        p["dt_defer_days"] += 1
                        still.append(p)
                else:
                    still.append(p)
            positions = still

            tgt_slots = int(target_slots[t - 1])
            slots_free = tgt_slots - len(positions)
            if slots_free > 0 and active_t[t - 1]:
                use_arch = archetype
                use_w2b = w2b_s1_weights
                use_w3b = w3b_s1_recipe
                if stage2_archetype is not None or w3b_s2_recipe is not None:
                    is_bull_now = (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_ratio20[t - 1] >= 1.35 and env.chinext_gt_ma20[t - 1])
                    if rwt5_s2_thr is not None:
                        is_bull_now = is_bull_now or (env.rwt5[t - 1] >= float(rwt5_s2_thr))
                    if is_relay_t[t - 1] or is_bull_now:
                        if stage2_archetype is not None:
                            use_arch = stage2_archetype
                        use_w2b = w2b_s2_weights if w2b_s2_weights is not None else w2b_s1_weights
                        if w3b_s2_recipe is not None:
                            use_w3b = w3b_s2_recipe

                cand_cols, _ = env.get_gs_candidates(
                    t - 1, use_arch, abl_cfg=abl_cfg, w2b_weights=use_w2b,
                    w3b_recipe=use_w3b, plateau_mult=plateau_mult,
                )
                if len(cand_cols) > 0:
                    eq_open = cash
                    for p in positions:
                        pj = p["j"]
                        px_r = float(adj_o[t, pj]) if (np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c[t - 1, pj])
                        eq_open += p["shares"] * px_r

                    held_js = {p["j"] for p in positions}
                    chosen = []
                    for cj in cand_cols:
                        cj = int(cj)
                        if cj in held_js or cooldown_until.get(cj, -1) > t:
                            continue
                        if not buy_op[t - 1, cj]:
                            continue
                        op_px = float(adj_o[t, cj])
                        prev_c = float(adj_c[t - 1, cj])
                        if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                            continue
                        gap = op_px / prev_c - 1.0
                        if gap < gap_lo or gap > gap_hi:
                            continue
                        chosen.append((cj, op_px, gap))
                        held_js.add(cj)
                        if len(chosen) >= slots_free:
                            break

                    if chosen:
                        slot_target = eq_open / float(max(1, tgt_slots))
                        entry_is_bull = bool((env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_r20_2d_min[t - 1] >= 1.40 and env.chinext_gt_ma20[t - 1]))
                        for idx_c, (cj, op_px, gap_f) in enumerate(chosen):
                            rem = len(chosen) - idx_c
                            alloc = min(cash / float(rem), slot_target if tgt_slots > 1 else cash)
                            if alloc <= 1e-6:
                                continue
                            entry_px = op_px * (1.0 + buy_cost)
                            shares = alloc / entry_px
                            cash -= alloc
                            positions.append({
                                "j": cj,
                                "shares": shares,
                                "signal_t": t - 1,
                                "entry_t": t,
                                "entry_px": entry_px,
                                "peak_c": float(adj_c[t, cj]) if np.isfinite(adj_c[t, cj]) else op_px,
                                "below_ma_streak": 0,
                                "reclaimed_ma": False,
                                "promoted": False,
                                "entry_is_bull": entry_is_bull,
                                "pending_exit": False,
                                "exit_reason": "",
                                "entry_gap": float(gap_f),
                                "alloc_frac": float(alloc / max(eq_open, 1e-12)),
                                "stage": use_w3b.get("name", use_arch) if use_w3b else use_arch,
                                "dt_defer_days": 0,
                            })

        eq_close = cash
        for p in positions:
            j = p["j"]
            c_t = float(adj_c[t, j])
            if not np.isfinite(c_t) or c_t <= 0:
                c_t = p["entry_px"]
            eq_close += p["shares"] * c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t

        nav_daily[t] = eq_close
        active_days[t] = len(positions)
        if t == T - 1:
            break

        is_bull_live = bool((env.csi300_gt_ma60[t] and env.chinext_gt_ma20[t]) or (env.amt_r20_2d_min[t] >= 1.40 and env.chinext_gt_ma20[t]))

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1
            c_t = float(adj_c[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = peak_c / p["entry_px"] - 1.0
            trig = False
            reason = ""

            gid = int(env.sw_l2[t, j])
            sec_overheat = False
            if use_ind_overheat_exit and 0 <= gid < len(env.sw2_names):
                if env.ind_rep_p95[t, gid] == 1 and float(env.sw2_ret60[t, gid]) >= 0.25:
                    if env.sw2_flash_avail_t1[t] == 0 or float(np.nan_to_num(env.sw2_ret_pct_t1[t, gid], nan=0.0)) >= 0.70:
                        sec_overheat = True

            w6_sniper_hit, w6_shield_hit, w6_sniper_rsn = (False, False, "")
            if use_w6_sniper or use_w6_shield:
                w6_sniper_hit, w6_shield_hit, w6_sniper_rsn = _eval_w6_signals(env, t, j, c_t, ret_c, hold_d, gid, w6_mode=w6_mode)

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"

            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                    trig, reason = True, w6_sniper_rsn
                elif hold_d >= H:
                    trig, reason = True, exit_mode

            elif exit_mode.startswith("AsymTail_"):
                chk_d = int(ep.get("chk_day", 10))
                promo_ret = float(ep.get("promo_ret", 0.12))
                floor_ret = float(ep.get("floor_ret", 0.08))
                w_trail = float(ep.get("trail", 0.15))
                max_h = int(ep.get("max_hold", 50))
                cat_sl = float(ep.get("cat_sl", 0.99))
                promo_ma = ep.get("promo_ma", "MA20")
                exit_ma = ep.get("exit_ma", "MA20")
                ma_conf = int(ep.get("ma_conf", 2))
                use_heat_tighten = bool(ep.get("heat_tighten", False))

                if not p["promoted"]:
                    if ret_c <= -cat_sl:
                        trig, reason = True, "ASYM_CAT_SL"
                    elif use_w6_sniper and ret_c >= max(0.20, w6_sniper_min_ret) and w6_sniper_hit:
                        trig, reason = True, w6_sniper_rsn
                    elif hold_d >= chk_d:
                        ma_ok = True
                        if promo_ma is not None:
                            mv_p = float(ma_map[promo_ma][t, j])
                            if np.isfinite(mv_p) and c_t < mv_p:
                                ma_ok = False
                        if ret_c >= promo_ret and ma_ok and (not sec_overheat):
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        elif use_w6_shield and w6_grace_promo and ret_c >= max(0.08, promo_ret - 0.04) and w6_shield_hit:
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        else:
                            trig, reason = True, f"ASYM_BASE_{chk_d}d"

                if p["promoted"] and not trig:
                    eff_trail = w_trail
                    if use_heat_tighten and env.sw2_flash_avail_t1[t] == 1 and 0 <= gid < len(env.sw2_names):
                        hz = float(env.sw2_heat_z60_t1[t, gid])
                        if np.isfinite(hz) and hz < -0.3:
                            eff_trail = min(eff_trail, 0.10)
                    if use_w6_shield and w6_shield_hit:
                        eff_trail = max(eff_trail, w6_shield_max_trail)

                    if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                        trig, reason = True, w6_sniper_rsn
                    elif sec_overheat and ret_c > 0.0 and not (use_w6_shield and w6_shield_hit):
                        trig, reason = True, "ASYM_IND_OVERHEAT"
                    elif ret_c <= floor_ret:
                        trig, reason = True, f"ASYM_FLOOR_{int(floor_ret*100)}"
                    elif c_t <= peak_c * (1.0 - eff_trail):
                        trig, reason = True, f"ASYM_TRAIL_{int(w_trail*100)}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"ASYM_MAX_{max_h}d"
                    elif exit_ma is not None:
                        mv_e = float(ma_map[exit_ma][t, j])
                        p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv_e) and c_t < mv_e) else 0
                        if p["below_ma_streak"] >= ma_conf and ret_c < 0.45:
                            trig, reason = True, f"ASYM_{exit_ma}"

            elif exit_mode.startswith("RegimeAdapt_"):
                use_bull = is_bull_live if ep.get("dynamic_regime", True) else p["entry_is_bull"]
                bear_mode = ep.get("bear_mode", "Fixed_7d")
                fc_sl = float(ep.get("bear_sl", 0.12))
                if not use_bull:
                    if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                        trig, reason = True, w6_sniper_rsn
                    elif ret_c <= -fc_sl:
                        trig, reason = True, "BEAR_SL"
                    elif bear_mode.startswith("Fixed_"):
                        bh = int(bear_mode.split("_")[1].replace("d", ""))
                        if hold_d >= bh:
                            trig, reason = True, f"BEAR_FIXED_{bh}d"
                else:
                    w_trail = float(ep.get("bull_trail", 0.15))
                    bull_ma = ep.get("bull_ma", "MA30")
                    ma_conf = int(ep.get("bull_ma_conf", 2))
                    if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                        trig, reason = True, w6_sniper_rsn
                    elif sec_overheat and hold_d >= 5 and ret_c > 0.05:
                        trig, reason = True, "BULL_IND_OVERHEAT"
                    elif peak_ret < 0.15:
                        if ret_c <= -float(ep.get("bull_sl", 0.15)):
                            trig, reason = True, "BULL_SL"
                        elif hold_d >= 12 and ret_c < 0.02:
                            trig, reason = True, "BULL_STALL_12d"
                    else:
                        if ret_c <= float(ep.get("bull_be", -0.05)):
                            trig, reason = True, "BULL_BE"
                        elif c_t <= peak_c * (1.0 - w_trail):
                            trig, reason = True, f"BULL_TRAIL_{int(w_trail*100)}"
                        elif bull_ma is not None and ret_c < 0.45:
                            mv_b = float(ma_map[bull_ma][t, j])
                            p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv_b) and c_t < mv_b) else 0
                            if p["below_ma_streak"] >= ma_conf:
                                trig, reason = True, f"BULL_{bull_ma}"
                        if not trig and hold_d >= 55:
                            trig, reason = True, "BULL_MAX_55d"
            else:
                raise ValueError(f"Unsupported exit_mode: {exit_mode}")

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    for p in positions:
        j = p["j"]
        c_end = float(adj_c[T - 1, j])
        net_px = c_end * (1.0 - sell_cost)
        ret = net_px / p["entry_px"] - 1.0
        c300_o = env.csi300_open[p["entry_t"]]
        c300_c = env.csi300_close[T - 1]
        b_ret = (c300_c / c300_o - 1.0) if (np.isfinite(c300_c) and np.isfinite(c300_o) and c300_o > 0) else 0.0
        trades.append({
            "j": j,
            "ticker": str(env.tickers[j]),
            "name": env.names_map.get(str(env.codes[j]), str(env.codes[j])),
            "signal_t": p["signal_t"],
            "signal_date": str(env.dates[p["signal_t"]]),
            "entry_t": p["entry_t"],
            "entry_date": str(env.dates[p["entry_t"]]),
            "exit_t": T - 1,
            "exit_date": str(env.dates[T - 1]),
            "year": str(env.dates[p["entry_t"]])[:4],
            "hold_days": (T - 1) - p["entry_t"] + 1,
            "entry_gap_pct": round(p["entry_gap"] * 100.0, 2),
            "ret": float(ret),
            "alloc_frac": p["alloc_frac"],
            "csi300_ret": float(b_ret),
            "reason": "EOD_OPEN",
            "stage": p["stage"],
            "promoted": bool(p["promoted"]),
            "dt_defer_days": int(p["dt_defer_days"]),
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}
