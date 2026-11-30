#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w3b_fusion_engine.py
InstBeta V4 Strategy 1 (S1_PolicyBottom) Stage 3B/4: W2A Top 60 x W2C Top 40
x A2 Ladder Triggers x AsymTail + Wave 6 Sniper/Shield Cross-Source Fusion Engine.

Supports 3 engine eras:
  1. PureW2A_10Y (2016-2026): purely W2A Top 60 steel factors (26 orthogonal clusters).
  2. EvoW2A_W2C_10Y (2016-2026): 2016-2020 W2A only -> 2021-2026 dynamically activates W2C
     via strict zero-lookahead available-only weight renormalization!
  3. FullW2A_W2C_5Y (2021-2026): full cross-source W2A x W2C nonlinear fusion.

Hard execution rules:
  - amt20 >= 2.0 亿, float_mv >= 25.0 亿, list_days >= 60, non-BJ, non-ST, pit_u == 0
  - T+1 open buyable (~is_zt_open) within open gap sweet spot [-2.5%, +5.0%]
  - 30bps / 50bps / 80bps slippage tiers
  - ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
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
A2M_W6_DIR = S1_DIR / "a2_crossdomain_master/_w6_cache"
W2A_DIR = S1_DIR / "_cache/w2a_top60_factors"
W2C_DIR = S1_DIR / "_cache/w2c_top40_factors"
W3B_DIR = S1_DIR / "w3b_w2a_w2c_fusion"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(W2_DIR))
from w567a_sim_engine import build_entry_schedule
from wave2_burst_engine import Wave2Env


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


class W3BEnv(Wave2Env):
    """Unified read-only mmap environment combining W567A, Wave2, Wave6, W2A Top 60, and W2C Top 40."""

    def __init__(
        self,
        w567a_cache: Path = W567A_DIR / "_cache",
        wave2_cache: Path = W2_DIR / "wave2_cache",
        w6_cache: Path = A2M_W6_DIR,
        w2a_cache: Path = W2A_DIR,
        w2c_cache: Path = W2C_DIR,
        cutoff_date: str | None = None,
    ):
        super().__init__(w567a_cache, wave2_cache, cutoff_date=cutoff_date)
        self.i21 = int(np.searchsorted(self.dates, "2021-01-04", side="left"))

        # Wave 6 Exit & Shield Cache (23 mmap arrays)
        with open(w6_cache / "_w6_meta.json", encoding="utf-8") as f:
            w6m = json.load(f)
        w6_dates = np.array(w6m["dates_ev"], dtype="<U10")
        if cutoff_date is not None:
            w6_dates = w6_dates[w6_dates <= cutoff_date]
        assert np.array_equal(w6_dates, self.dates), "Date mismatch between Wave2 and W6 cache!"

        self.w6_turn = np.load(w6_cache / "turn.npy", mmap_mode="r")
        self.w6_amt_rat = np.load(w6_cache / "amt_ratio_20d.npy", mmap_mode="r")
        self.w6_atr20 = np.load(w6_cache / "atr20.npy", mmap_mode="r")
        self.w6_hi20 = np.load(w6_cache / "hi20.npy", mmap_mode="r")
        self.w6_ush = np.load(w6_cache / "upper_shadow_pct.npy", mmap_mode="r")
        self.w6_ret10 = np.load(w6_cache / "ret_10d.npy", mmap_mode="r")
        self.w6_ret20 = np.load(w6_cache / "ret_20d.npy", mmap_mode="r")
        self.w6_ret30 = np.load(w6_cache / "ret_30d.npy", mmap_mode="r")
        self.w6_ret60 = np.load(w6_cache / "ret_60d.npy", mmap_mode="r")
        self.w6_pm_n = np.load(w6_cache / "pm_n_hold.npy", mmap_mode="r")
        self.w6_pm_wt = np.load(w6_cache / "pm_sum_weight.npy", mmap_mode="r")
        self.w6_pm_chg = np.load(w6_cache / "pm_weight_chg_pp.npy", mmap_mode="r")
        self.w6_gm_qoq = np.load(w6_cache / "gm_q_qoq.npy", mmap_mode="r")
        self.w6_cl_qoq = np.load(w6_cache / "contract_liab_qoq_pit.npy", mmap_mode="r")
        self.w6_obc = np.load(w6_cache / "open_board_count.npy", mmap_mode="r")
        self.w6_late = np.load(w6_cache / "late_seal_1400.npy", mmap_mode="r")
        self.w6_srat = np.load(w6_cache / "seal_ratio_vs_prev_zt.npy", mmap_mode="r")
        self.w6_xq5 = np.load(w6_cache / "xq_cnt_5d.npy", mmap_mode="r")
        self.w6_xq_srg = np.load(w6_cache / "xq_surge_5v60.npy", mmap_mode="r")
        self.w6_gb5 = np.load(w6_cache / "gb_cnt_5d.npy", mmap_mode="r")
        self.w6_gb_euph = np.load(w6_cache / "gb_euph_ratio_5d.npy", mmap_mode="r")
        self.w6_gb_1v60 = np.load(w6_cache / "gb_surge_1v60.npy", mmap_mode="r")

        # W2A Top 60 Steel Factors (mmap read-only)
        with open(w2a_cache / "_meta.json", encoding="utf-8") as f:
            m2a = json.load(f)
        self.w2a_names = list(m2a["factors"])
        self.w2a: dict[str, np.ndarray] = {
            fn: np.load(w2a_cache / f"{fn}.npy", mmap_mode="r") for fn in self.w2a_names
        }

        # W2C Top 40 Steel Factors (mmap read-only)
        with open(w2c_cache / "_meta.json", encoding="utf-8") as f:
            m2c = json.load(f)
        self.w2c_names = list(m2c["factors"])
        self.w2c: dict[str, np.ndarray] = {
            fn: np.load(w2c_cache / f"{fn}.npy", mmap_mode="r") for fn in self.w2c_names
        }

        # Extra golden ladder triggers
        self.triggers["Ladder_F601_F616"] = self.triggers["F6_01"] | self.triggers["F6_16"]
        self.triggers["Ladder_V3_F601_F616"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_01"] | self.triggers["F6_16"]
        self.triggers["Ladder_S1_F616_F720"] = self.triggers["S1_EOD_ge60_causal"] | self.triggers["F6_16"] | self.triggers["F7_20"]

        self._pool_cache: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
        self._rk_cache: dict[tuple[int, str], np.ndarray | None] = {}
        self._cand_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _get_factor_arr(self, fname: str) -> np.ndarray:
        if fname in self.w2a:
            return self.w2a[fname]
        if fname in self.w2c:
            return self.w2c[fname]
        raise KeyError(f"Unknown steel factor: {fname}")

    def _get_day_pool(self, t: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Strictly causal T-close base tradability & cleanliness masks (no T+1 peeking!)."""
        cached = self._pool_cache.get(t)
        if cached is not None:
            return cached

        fmv = np.nan_to_num(np.array(self.fmv[t], dtype=np.float64), nan=0.0)
        amt20 = np.nan_to_num(np.array(self.amt20_yi[t], dtype=np.float64), nan=0.0)
        dl = np.array(self.dl[t], dtype=np.int64)
        ac = np.array(self.adj_c_ff[t], dtype=np.float64)

        sw2_id = np.clip(self.sw_l2[t], 0, len(self.sw2_names) - 1)
        has_sw = (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
        has_heat = (self.sw2_flash_avail_t1[t] == 1)

        inst_l3 = np.where(has_sw, np.nan_to_num(np.array(self.sw2_inst_lead3_t1[t, sw2_id], dtype=np.float64), nan=0.0), 0.0)
        inst_pct = np.where(has_sw, np.nan_to_num(np.array(self.sw2_inst_pct_t1[t, sw2_id], dtype=np.float64), nan=0.5), 0.5)
        ret_pct = np.where(has_sw, np.nan_to_num(np.array(self.sw2_ret_pct_t1[t, sw2_id], dtype=np.float64), nan=0.5), 0.5)
        gold20 = np.where(has_sw, np.array(self.sw2_gold_20d_t1[t, sw2_id], dtype=np.float64), 0.0)
        sw2_r60 = np.where(has_sw, np.nan_to_num(np.array(self.sw2_ret60[t, sw2_id], dtype=np.float64), nan=0.0), 0.0)
        ind_p95 = np.where(has_sw, np.array(self.ind_rep_p95[t, sw2_id], dtype=np.int32), 0)

        ind_overheat = (ind_p95 == 1) & (sw2_r60 >= 0.25) & ((ret_pct >= 0.70) if has_heat else True)
        tox_core = (self.reg_tox_90d[t] == 1) | (self.zt_150yi_trap_5d[t] == 1) | ind_overheat
        p_neg = (self.preann_neg[t] == 1)
        br_down_veto = (self.br_down_60d[t] >= 1.0)
        xq_overheat = np.nan_to_num(np.array(self.xq_pct_20d[t], dtype=np.float64), nan=0.5) >= 0.90

        roe = np.nan_to_num(np.array(self.roe_pit[t], dtype=np.float64), nan=-999.0)
        ocf = np.nan_to_num(np.array(self.ocf_ps_pit[t], dtype=np.float64), nan=-999.0)
        rvy = np.nan_to_num(np.array(self.rev_yoy[t], dtype=np.float64), nan=-999.0)
        not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))
        low_crowd = (np.array(self.fund_hold_pct[t], dtype=np.float64) < 12.0)

        # Strictly T-close liquidity universe (amt20 >= 2.0 亿)
        liq_2yi = (
            np.isfinite(ac) & (ac > 0.0)
            & self.is_non_bj
            & (~self.is_st[t])
            & (self.pit_u[t] == 0)
            & (dl >= 60)
            & (fmv >= 25.0)
            & (amt20 >= 2.0)
        )
        liq_clean = liq_2yi & (~tox_core) & (~p_neg) & (~br_down_veto) & not_collapse

        info = {
            "liq_clean": liq_clean,
            "xq_overheat": xq_overheat,
            "low_crowd": low_crowd,
            "r1": np.nan_to_num(np.array(self.ret_1d[t], dtype=np.float64), nan=0.0),
            "dd60": np.nan_to_num(np.array(self.dd60[t], dtype=np.float64), nan=0.0),
            "dd120": np.nan_to_num(np.array(self.dd120[t], dtype=np.float64), nan=0.0),
            "mr40": np.nan_to_num(np.array(self.mr40[t], dtype=np.float64), nan=0.0),
            "zt250": np.nan_to_num(np.array(self.zt250[t], dtype=np.float64), nan=0.0),
            "zt_early": np.nan_to_num(np.array(self.zt_early_250[t], dtype=np.float64), nan=0.0),
            "amt_spk": np.nan_to_num(np.array(self.amt_spk[t], dtype=np.float64), nan=1.0),
            "inst_l3": inst_l3,
            "inst_pct": inst_pct,
            "ret_pct": ret_pct,
            "gold20": gold20,
            "has_heat": np.full(self.N, has_heat, dtype=bool),
        }
        res = (liq_2yi, info)
        self._pool_cache[t] = res
        return res

    def _causal_factor_rank(self, t: int, fname: str) -> np.ndarray | None:
        """
        Strictly causal cross-sectional percentile rank in [0, 1] on day t over `liq_2yi & isfinite`.
        Returns None if < 10 stocks have finite values (era-inactive on day t, e.g. W2C pre-2021).
        NaN for stocks without finite values on active days.
        """
        key = (t, fname)
        if key in self._rk_cache:
            return self._rk_cache[key]

        liq_2yi, _ = self._get_day_pool(t)
        raw = np.array(self._get_factor_arr(fname)[t], dtype=np.float64)
        ok = liq_2yi & np.isfinite(raw)
        cnt = int(np.sum(ok))
        if cnt < 10:
            self._rk_cache[key] = None
            return None
        out = np.full(self.N, np.nan, dtype=np.float64)
        out[ok] = (rankdata(raw[ok], method="average") - 0.5) / float(cnt)
        self._rk_cache[key] = out
        return out

    def _score_fusion(
        self,
        t: int,
        weights: dict[str, float],
        fusion_mode: str = "geom",
        renorm_mode: str = "per_stock",
        ablation_drop: str | None = None,
    ) -> np.ndarray:
        """
        Zero-lookahead available-only weighted fusion:
          - Era-inactive factors (e.g. W2C 2016-2020, PM early 2016, EPS pre-2024) are excluded cleanly.
          - Remaining active weights auto-renormalize to sum = 1.0!
        """
        drop = ablation_drop or ""
        act_items: list[tuple[str, float, np.ndarray]] = []
        for fn, w in weights.items():
            if w <= 0.0 or fn == drop:
                continue
            rk = self._causal_factor_rank(t, fn)
            if rk is not None:
                act_items.append((fn, float(w), rk))

        if not act_items:
            return np.zeros(self.N, dtype=np.float64)

        def _combine_subset(items: list[tuple[str, float, np.ndarray]], use_geom: bool) -> tuple[np.ndarray, np.ndarray]:
            num = np.zeros(self.N, dtype=np.float64)
            den = np.zeros(self.N, dtype=np.float64)
            tot_w = sum(w for _, w, _ in items)
            for _, w, rk in items:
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
            return sc, ok_d

        if fusion_mode == "linear":
            sc, _ = _combine_subset(act_items, use_geom=False)
            return sc

        if fusion_mode == "geom":
            sc, _ = _combine_subset(act_items, use_geom=True)
            return sc

        if fusion_mode == "cross_prod":
            it_2a = [(fn, w, rk) for fn, w, rk in act_items if fn in self.w2a]
            it_2c = [(fn, w, rk) for fn, w, rk in act_items if fn in self.w2c]
            sc_2a, ok_2a = _combine_subset(it_2a, use_geom=True) if it_2a else (np.zeros(self.N), np.zeros(self.N, dtype=bool))
            if not it_2c:
                return sc_2a
            sc_2c, ok_2c = _combine_subset(it_2c, use_geom=True)
            both = ok_2a & ok_2c
            out = np.where(
                both,
                0.45 * sc_2a + 0.55 * sc_2c + 0.45 * np.sqrt(np.maximum(0.0, sc_2a * sc_2c)),
                np.where(ok_2c, sc_2c, sc_2a),
            )
            return out

        if fusion_mode == "soft_boost":
            sc, _ = _combine_subset(act_items, use_geom=True)
            # Soft resonance boost when top-conviction W2C or W2A catalyst fires
            boost = np.zeros(self.N, dtype=np.float64)
            if t >= self.i21:
                f_cold = np.nan_to_num(np.array(self.w2c["d1_cold_breakout_x_20cm"][t], dtype=np.float64), nan=0.0)
                f_kpl30 = np.nan_to_num(np.array(self.w2c["d4_kpl_core30_x_dd60"][t], dtype=np.float64), nan=-9.0)
                f_anti = np.nan_to_num(np.array(self.w2c["d3_clean_anti_150yi_x_prevldr"][t], dtype=np.float64), nan=0.5)
                if drop != "d1_cold_breakout_x_20cm":
                    boost += 0.10 * (f_cold > 0.25).astype(float)
                if drop != "d4_kpl_core30_x_dd60":
                    boost += 0.10 * (f_kpl30 > 0.50).astype(float)
                if drop != "d3_clean_anti_150yi_x_prevldr":
                    boost -= 0.25 * (f_anti < 0.0).astype(float)
            return sc + boost

        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    def get_w3b_candidates(
        self,
        t: int,
        recipe: dict,
        ablation_drop: str | None = None,
        plateau_mult: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return sorted candidate indices and descending scores on signal day t.
        recipe keys:
          - universe: str ('U_Strict20_Ov', 'U_Adap20_Ov', 'U_Adap20_PrevLdr', 'U_Strict20_PrevLdr', 'U_AllBoard_Ov', 'U_AllBoard_PrevLdr', 'U_Strict20_Broad')
          - weights: dict[str, float]
          - fusion_mode: str ('geom', 'cross_prod', 'linear', 'soft_boost')
          - renorm_mode: str ('per_stock', 'era_neutral')
          - xq_veto: bool (default True)
          - low_crowd: bool (default False)
          - w03_tilt: float (default 0.0)
          - board20_tilt: float (default 0.0)
        """
        r_key = json.dumps(recipe, sort_keys=True)
        key = (t, r_key, ablation_drop or "", round(plateau_mult, 4))
        cached = self._cand_cache.get(key)
        if cached is not None:
            return cached

        _, info = self._get_day_pool(t)
        liq_clean = info["liq_clean"]
        r1 = info["r1"]
        dd60 = info["dd60"]
        dd120 = info["dd120"]
        mr40 = info["mr40"]
        zt250 = info["zt250"]
        zt_e = info["zt_early"]
        amt_spk = info["amt_spk"]

        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb
        pm = plateau_mult

        m = liq_clean.copy()
        if recipe.get("xq_veto", True):
            m &= (~info["xq_overheat"])
        if recipe.get("low_crowd", False):
            m &= info["low_crowd"]

        u = recipe["universe"]
        prev_mom = (mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0)
        if u == "U_Strict20_Deep":
            m &= is_20_strict & ((dd60 <= -0.20 * pm) | (dd120 <= -0.30 * pm)) & (r1 >= 0.045 * pm) & (amt_spk >= 1.20 * pm)
        elif u == "U_Adap20_Deep":
            b_mask = is_20_strict if t >= self.i20_idx else (is_20_or_cyb | prev_mom)
            m &= b_mask & ((dd60 <= -0.20 * pm) | (dd120 <= -0.30 * pm)) & (r1 >= 0.045 * pm) & (amt_spk >= 1.20 * pm)
        elif u == "U_AllBoard_Deep":
            m &= ((dd60 <= -0.20 * pm) | (dd120 <= -0.30 * pm)) & (r1 >= 0.045 * pm) & (amt_spk >= 1.20 * pm)
        elif u == "U_Strict20_Ov":
            m &= is_20_strict & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_Strict20_Broad":
            m &= is_20_strict & ((dd60 <= -0.14 * pm) | (dd120 <= -0.22 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.10 * pm)
        elif u == "U_Adap20_Ov":
            b_mask = is_20_strict if t >= self.i20_idx else (is_20_or_cyb | prev_mom)
            m &= b_mask & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_Adap20_Broad":
            b_mask = is_20_strict if t >= self.i20_idx else (is_20_or_cyb | prev_mom)
            m &= b_mask & ((dd60 <= -0.14 * pm) | (dd120 <= -0.22 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.10 * pm)
        elif u == "U_Strict20_PrevLdr":
            m &= is_20_strict & prev_mom & ((dd60 <= -0.14 * pm) | (dd120 <= -0.22 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.10 * pm) & (amt_spk < 2.85)
            if not np.any(m):
                m = liq_clean & is_20_strict & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_Adap20_PrevLdr":
            b_mask = is_20_strict if t >= self.i20_idx else (is_20_or_cyb | prev_mom)
            m &= b_mask & prev_mom & ((dd60 <= -0.14 * pm) | (dd120 <= -0.22 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.10 * pm) & (amt_spk < 2.85)
            if not np.any(m):
                m = liq_clean & b_mask & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.04 * pm) & (amt_spk >= 1.15 * pm)
        elif u == "U_AllBoard_Ov":
            m &= ((dd60 <= -0.16 * pm) | (dd120 <= -0.24 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.12 * pm)
        elif u == "U_AllBoard_PrevLdr":
            m &= prev_mom & ((dd60 <= -0.14 * pm) | (dd120 <= -0.22 * pm)) & (r1 >= 0.035 * pm) & (amt_spk >= 1.10 * pm) & (amt_spk < 2.85)
            if not np.any(m):
                m = liq_clean & ((dd60 <= -0.18 * pm) | (dd120 <= -0.25 * pm)) & (r1 >= 0.038 * pm) & (amt_spk >= 1.15 * pm)
        else:
            raise ValueError(f"Unknown universe: {u}")

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
            self._cand_cache[key] = res
            return res

        sc = self._score_fusion(
            t,
            weights=recipe["weights"],
            fusion_mode=recipe.get("fusion_mode", "geom"),
            renorm_mode=recipe.get("renorm_mode", "per_stock"),
            ablation_drop=ablation_drop,
        )
        if recipe.get("w03_tilt", 0.0) > 0.0 and ablation_drop != "W03_InstLead":
            w03_t = float(recipe["w03_tilt"])
            sc = sc + w03_t * np.where(info["has_heat"], np.clip(info["inst_l3"], -1.0, 2.0) * 0.25, 0.0)
        if recipe.get("board20_tilt", 0.0) > 0.0 and ablation_drop != "Tape_20cm":
            sc = sc + float(recipe["board20_tilt"]) * is_20_strict.astype(float)

        vals = sc[idx]
        ord_i = np.argsort(-vals, kind="mergesort")
        res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self._cand_cache[key] = res
        return res


def _eval_w6_exit(env: W3BEnv, t: int, j: int, c_t: float, ret_c: float, gid: int) -> tuple[bool, bool, str]:
    """Strictly causal Wave 6 EOD T Sniper Blow-Off & Washout Hold Shield."""
    xq5 = int(env.w6_xq5[t, j])
    gb_1v60 = float(env.w6_gb_1v60[t, j])
    gb_euph = float(env.w6_gb_euph[t, j])
    gb5 = int(env.w6_gb5[t, j])
    turn = float(env.w6_turn[t, j])
    amt_r = float(np.nan_to_num(env.w6_amt_rat[t, j], nan=1.0))
    ret60 = float(np.nan_to_num(env.w6_ret60[t, j], nan=0.0))
    ret10 = float(np.nan_to_num(env.w6_ret10[t, j], nan=0.0))
    ret30 = float(np.nan_to_num(env.w6_ret30[t, j], nan=0.0))
    r1 = float(np.nan_to_num(env.ret_1d[t, j], nan=0.0))
    ush = float(np.nan_to_num(env.w6_ush[t, j], nan=0.0))
    clv = float(np.nan_to_num(env.clv[t, j], nan=0.5))
    pm_n = int(env.w6_pm_n[t, j])
    pm_chg = float(env.w6_pm_chg[t, j])
    gm_qoq = float(env.w6_gm_qoq[t, j])
    cl_qoq = float(env.w6_cl_qoq[t, j])
    obc = int(env.w6_obc[t, j])
    late14 = int(env.w6_late[t, j])

    ma10 = float(env.ma10[t, j])
    ma20 = float(env.ma20[t, j])
    above_ma20 = (not np.isfinite(ma20)) or (c_t >= ma20)
    below_ma10 = np.isfinite(ma10) and (c_t < ma10)

    inst_l3 = 0.0
    if env.sw2_flash_avail_t1[t] == 1 and 0 <= gid < len(env.sw2_names):
        v_l3 = float(env.sw2_inst_lead3_t1[t, gid])
        if np.isfinite(v_l3):
            inst_l3 = v_l3

    pm_cut = (pm_n >= 1) and (pm_chg < -1.0)
    fund_crack = (np.isfinite(gm_qoq) and gm_qoq < -0.015) or (np.isfinite(cl_qoq) and cl_qoq < -0.10)
    quiet_tape = (amt_r <= 0.85) or (turn < 0.06)
    social_silent = (xq5 == 0) and (gb_1v60 < 2.5) and not (gb5 >= 3 and gb_euph >= 0.25)
    shield_ok = above_ma20 and quiet_tape and social_silent and (not pm_cut) and (not fund_crack) and (inst_l3 > -1.0)

    # Wave 6 Sniper Blow-Off (EX_D3_02 xq_cnt_5d>=2, EX_D3_01 guba_euph>=0.25, EX_D4_06 climax, EX_D1_07 PM cut)
    xq_climax = (xq5 >= 2) and ((ret60 >= 0.80) or (amt_r >= 2.0) or (r1 <= -0.02) or (ush >= 0.03) or (turn >= 0.10) or (clv <= 0.35))
    gb_euph_top = (gb5 >= 3) and (gb_euph >= 0.25) and ((r1 <= -0.02) or (turn >= 0.10) or below_ma10)
    climax_dump = (ret60 >= 1.20 or ret_c >= 0.50) and (amt_r >= 2.5) and (r1 <= -0.04)
    zt_trap_top = (obc == 1 and amt_r >= 2.5 and (ret_c >= 0.25 or ret60 >= 0.80)) or (late14 == 1 and ret_c >= 0.35)
    pm_fund_break = (pm_cut and below_ma10) or (fund_crack and below_ma10 and turn >= 0.08)
    anom_heat = (ret10 >= 0.70 or ret30 >= 1.50) and (clv <= 0.40 or r1 <= -0.02) and (turn >= 0.10)

    p_pm = 1 if pm_cut else 0
    p_ind = 1 if (0 <= gid < len(env.sw2_names) and env.ind_rep_p95[t, gid] == 1) else 0
    p_inst = 1 if (inst_l3 <= -1.0) else 0
    p_soc = 1 if (gb_1v60 >= 3.0 or xq5 >= 2 or (gb5 >= 3 and gb_euph >= 0.25)) else 0
    p_fund = 1 if fund_crack else 0
    p_tape = 1 if ((turn >= 0.10 and below_ma10) or (amt_r >= 2.5 and below_ma10 and r1 <= -0.03)) else 0
    mp_score = p_pm + p_ind + p_inst + p_soc + p_fund + p_tape

    sniper_reason = ""
    if xq_climax:
        sniper_reason = "W6_XQ_CLIMAX"
    elif gb_euph_top:
        sniper_reason = "W6_GB_EUPH"
    elif climax_dump:
        sniper_reason = "W6_CLIMAX_DUMP"
    elif zt_trap_top:
        sniper_reason = "W6_ZT_EXHAUST"
    elif pm_fund_break:
        sniper_reason = "W6_PM_FUND_BRK"
    elif anom_heat:
        sniper_reason = "W6_ANOM_COOL"
    elif mp_score >= 3:
        sniper_reason = "W6_MP3_BLOWOFF"
    elif mp_score >= 2 and (turn >= 0.10 or r1 <= -0.03 or below_ma10):
        sniper_reason = "W6_MP2_TAPE"

    return bool(sniper_reason), bool(shield_ok), sniper_reason


def simulate_w3b(
    env: W3BEnv,
    trigger_name: str,
    recipe: dict,
    stage2_recipe: dict | None = None,
    sim_start_date: str = "2016-01-04",
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_1",
    gap_lo: float = -0.025,
    gap_hi: float = 0.050,
    exit_mode: str = "AsymTail_P15",
    exit_params: dict | None = None,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    ablation_drop: str | None = None,
    plateau_mult: float = 1.0,
) -> dict:
    """Strictly causal daily-MTM T+1 simulator for W3B across 2016-2026 or 2021-2026."""
    ep = dict(exit_params or {})
    T = env.T
    i0_sim = int(np.searchsorted(env.dates, sim_start_date, side="left"))
    active_t, target_slots, is_relay_t = build_entry_schedule(
        env, trigger_name, entry_mode=entry_mode, slot_mode=slot_mode,
        min_relay_up=min_relay_up, relay_gap=relay_gap,
    )

    adj_o = env.adj_open
    adj_c = env.adj_c_ff
    buy_op = env.buy_open
    sell_op = env.sell_open
    zt_op = env.is_zt_open
    last_idx = env.last_idx
    ma_map = {"MA5": env.ma5, "MA10": env.ma10, "MA20": env.ma20, "MA30": env.ma30}

    use_w6_sniper = bool(ep.get("w6_sniper", False)) and (ablation_drop != "W6_Sniper")
    use_w6_shield = bool(ep.get("w6_shield", False)) and (ablation_drop != "W6_Shield")
    w6_sniper_min_ret = float(ep.get("w6_sniper_min_ret", 0.15))
    w6_shield_max_trail = float(ep.get("w6_shield_max_trail", 0.22))
    w6_grace_promo = bool(ep.get("w6_grace_promo", False))

    nav_daily = np.ones(T, dtype=np.float64)
    active_days = np.zeros(T, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}

    for t in range(i0_sim, T):
        if t > i0_sim:
            still = []
            for p in positions:
                j = p["j"]
                if p["pending_exit"]:
                    can_sell = bool(sell_op[t, j]) and (not bool(env.is_dt_open[t, j]))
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
                        cd = 1 if p["exit_reason"].startswith(("Fixed_", "ASYM_BASE")) else 3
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
                use_rec = recipe
                stage_lbl = recipe.get("name", "S1")
                if stage2_recipe is not None:
                    is_bull_now = (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_ratio20[t - 1] >= 1.35 and env.chinext_gt_ma20[t - 1])
                    if is_relay_t[t - 1] or is_bull_now:
                        use_rec = stage2_recipe
                        stage_lbl = stage2_recipe.get("name", "S2")

                cand_cols, _ = env.get_w3b_candidates(
                    t - 1, use_rec, ablation_drop=ablation_drop, plateau_mult=plateau_mult,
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
                        if (not buy_op[t - 1, cj]) or bool(zt_op[t, cj]):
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
                                "stage": stage_lbl,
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
            if 0 <= gid < len(env.sw2_names):
                if env.ind_rep_p95[t, gid] == 1 and float(env.sw2_ret60[t, gid]) >= 0.25:
                    if env.sw2_flash_avail_t1[t] == 0 or float(np.nan_to_num(env.sw2_ret_pct_t1[t, gid], nan=0.0)) >= 0.70:
                        sec_overheat = True

            w6_sniper_hit, w6_shield_hit, w6_rsn = (False, False, "")
            if use_w6_sniper or use_w6_shield:
                w6_sniper_hit, w6_shield_hit, w6_rsn = _eval_w6_exit(env, t, j, c_t, ret_c, gid)

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"

            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                    trig, reason = True, w6_rsn
                elif hold_d >= H:
                    if use_w6_shield and ret_c >= 0.08 and w6_shield_hit and hold_d < H + 5:
                        pass
                    else:
                        trig, reason = True, exit_mode

            elif exit_mode.startswith("AsymTail_"):
                chk_d = int(ep.get("chk_day", 10))
                promo_ret = float(ep.get("promo_ret", 0.15))
                floor_ret = float(ep.get("floor_ret", 0.08))
                w_trail = float(ep.get("trail", 0.15))
                max_h = int(ep.get("max_hold", 50))
                promo_ma = ep.get("promo_ma", "MA10")
                exit_ma = ep.get("exit_ma", "MA20")
                ma_conf = int(ep.get("ma_conf", 2))

                if not p["promoted"]:
                    if use_w6_sniper and ret_c >= max(0.20, w6_sniper_min_ret) and w6_sniper_hit:
                        trig, reason = True, w6_rsn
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
                    if use_w6_shield and w6_shield_hit:
                        eff_trail = max(eff_trail, w6_shield_max_trail)
                    if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                        trig, reason = True, w6_rsn
                    elif sec_overheat and ret_c > 0.0 and not (use_w6_shield and w6_shield_hit):
                        trig, reason = True, "ASYM_IND_OVERHEAT"
                    elif ret_c <= floor_ret:
                        trig, reason = True, f"ASYM_FLOOR_{int(floor_ret*100)}"
                    elif c_t <= peak_c * (1.0 - eff_trail):
                        trig, reason = True, f"ASYM_TRAIL_{int(w_trail*100)}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"ASYM_MAX_{max_h}d"
                    elif exit_ma is not None:
                        if use_w6_shield and w6_shield_hit:
                            p["below_ma_streak"] = 0
                        else:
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
                        trig, reason = True, w6_rsn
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
                    eff_trail = max(w_trail, w6_shield_max_trail) if (use_w6_shield and w6_shield_hit) else w_trail
                    if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                        trig, reason = True, w6_rsn
                    elif sec_overheat and hold_d >= 5 and ret_c > 0.05 and not (use_w6_shield and w6_shield_hit):
                        trig, reason = True, "BULL_IND_OVERHEAT"
                    elif peak_ret < 0.15:
                        if ret_c <= -float(ep.get("bull_sl", 0.15)):
                            trig, reason = True, "BULL_SL"
                    elif peak_ret < 0.30:
                        if ret_c <= float(ep.get("bull_be", -0.05)):
                            trig, reason = True, "BULL_BE"
                    else:
                        if c_t <= peak_c * (1.0 - eff_trail):
                            trig, reason = True, "BULL_WIDE_TRAIL"
                    if (not trig) and (bull_ma is not None) and hold_d >= 8:
                        mv = float(ma_map[bull_ma][t, j])
                        if np.isfinite(mv) and c_t >= mv:
                            p["reclaimed_ma"] = True
                        if p["reclaimed_ma"] or peak_ret >= 0.25:
                            if use_w6_shield and w6_shield_hit:
                                p["below_ma_streak"] = 0
                            else:
                                p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                                if p["below_ma_streak"] >= ma_conf and peak_ret < 0.60:
                                    trig, reason = True, f"BULL_{bull_ma}"
            else:
                raise ValueError(f"Unknown exit_mode: {exit_mode}")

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


def compute_window_metrics(env: W3BEnv, sim: dict, d_start: str, d_end: str) -> dict:
    mask = (env.dates >= d_start) & (env.dates <= d_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 5:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0 : i1 + 1] / max(base_nav, 1e-12)
    tot_ret = (sub_nav[-1] - 1.0) * 100.0

    n_days = len(sub_nav)
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1 : i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0

    peak = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    dd = np.concatenate(([1.0], sub_nav)) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd)) * 100.0

    c_base = env.csi300_close[i0 - 1] if i0 > 0 else env.csi300_open[i0]
    c_ret = (float(env.csi300_close[i1] / max(c_base, 1e-9) - 1.0)) * 100.0
    excess = tot_ret - c_ret

    tr = sim["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if not tr.empty else pd.DataFrame()
    if len(tr_e) > 0:
        r = tr_e["ret"].to_numpy(np.float64)
        wins = r[r > 0]
        losses = r[r <= 0]
        wr = float(np.mean(r > 0) * 100.0)
        mean_r = float(np.mean(r) * 100.0)
        pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)
        avg_hold = float(tr_e["hold_days"].mean())
        def _ex_k(k: int) -> float:
            if len(r) <= k:
                return 0.0
            fac = float(sub_nav[-1])
            for _, row_t in tr_e.sort_values("ret", ascending=False).head(k).iterrows():
                af = float(row_t.get("alloc_frac", 0.5))
                fac /= max(0.05, 1.0 + af * float(row_t["ret"]))
            return round((fac - 1.0) * 100.0, 1)
        ex1, ex2, ex3 = _ex_k(1), _ex_k(2), _ex_k(3)
    else:
        wr, mean_r, pl, avg_hold, ex1, ex2, ex3 = None, None, None, 0.0, 0.0, 0.0, 0.0

    return {
        "n_trades": int(len(tr_e)),
        "ret_pct": round(tot_ret, 1),
        "csi300_pct": round(c_ret, 1),
        "excess_pct": round(excess, 1),
        "wr_pct": round(wr, 1) if wr is not None else None,
        "mean_pct": round(mean_r, 2) if mean_r is not None else None,
        "pl_ratio": round(pl, 2) if pl is not None else None,
        "mdd_pct": round(mdd, 1),
        "sharpe": round(sharpe, 2),
        "avg_hold": round(avg_hold, 1),
        "ex_top1_pct": ex1,
        "ex_top2_pct": ex2,
        "ex_top3_pct": ex3,
    }


def summarize_w3b(env: W3BEnv, sim: dict, sim_start_date: str = "2016-01-04") -> dict:
    last_d = str(env.dates[-1])
    eras = {
        "Guard_16_20": ("2016-01-04", min("2020-12-31", last_d)),
        "IS_16_23": ("2016-01-04", min("2023-12-31", last_d)),
        "IS_21_23": ("2021-01-04", min("2023-12-31", last_d)),
        "IS_21_24": ("2021-01-04", min("2024-12-31", last_d)),
        "OOS_24_26": ("2024-01-02", last_d),
        "IS_16_24": ("2016-01-04", min("2024-12-31", last_d)),
        "OOS_25_26": ("2025-01-02", last_d),
        "Full_10Y": (sim_start_date, last_d),
    }
    out = {}
    for k, (s, e) in eras.items():
        if s >= sim_start_date and s <= last_d:
            out[k] = compute_window_metrics(env, sim, s, e)
        elif sim_start_date > "2016-01-04" and k in ("IS_16_23", "IS_16_24"):
            # For 2021+ 5Y engine, mirror 21_23 / 21_24
            s_adj = max(s, sim_start_date)
            out[k] = compute_window_metrics(env, sim, s_adj, e) if s_adj <= last_d else {}
        else:
            out[k] = {}
    ann = {}
    yr0 = int(sim_start_date[:4])
    for yr in range(2016, 2027):
        ys = f"{yr}-01-01"
        ye = min(f"{yr}-12-31", last_d)
        ann[str(yr)] = compute_window_metrics(env, sim, ys, ye) if (yr >= yr0 and ys <= last_d) else {}
    out["Annual"] = ann
    return out
