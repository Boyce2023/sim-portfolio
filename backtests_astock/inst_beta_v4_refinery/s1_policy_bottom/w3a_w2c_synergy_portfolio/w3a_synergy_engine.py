#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w3a_synergy_engine.py
Strictly PIT, non-overlapping daily-MTM T+1 simulator (2021-01-04 to 2026-11-26)
for S1_PolicyBottom Stage 3A (W3A_W2C_Synergy):
  - Hard liquidity pool floor: `amt20 >= 2.0 亿`, `fmv >= 25.0 亿`, non-BJ, non-ST, `pit_u == 0`, buyable_open.
  - Fuses W2C Top 40 Steel Factors (12 orthogonal clusters) via pairwise/3-way nonlinear
    products, conditional resonance gates, and threshold filters.
  - Compares 4 Exit Engines head-to-head:
      1. Fixed_10d / Fixed_20d
      2. AsymTail (D10 <15% settle, >=15% +8% floor + 15% trail)
      3. AsymTail_W6_Sniper / AsymTail_W6_PureWide (Wave 6 Xueqiu/Guba blowoff sniper + Shakeout Shield)
      4. RegimeAdapt (Bear Fixed_7d vs Bull 15% wide trail + MA30)
  - Supports LOO factor ablation via `ablation_drop` parameter!
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
import sys
import time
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
W2C_TOP40_DIR = S1_DIR / "w2c_200_broker_concept_factors/_cache/w2c_top40_factors"
W3A_DIR = S1_DIR / "w3a_w2c_synergy_portfolio"
W6_CACHE_DEFAULT = W3A_DIR / "_w6_cache"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(W2_DIR))
from w567a_sim_engine import build_entry_schedule
from wave2_burst_engine import Wave2Env


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


def _causal_rk(vals: np.ndarray, mask: np.ndarray, default: float = 0.5) -> np.ndarray:
    """Strictly causal cross-sectional percentile rank on day t over `mask & isfinite`."""
    out = np.full(len(vals), default, dtype=np.float64)
    ok = mask & np.isfinite(vals)
    cnt = int(np.sum(ok))
    if cnt >= 5:
        out[ok] = (rankdata(vals[ok], method="average") - 0.5) / float(cnt)
    return out


class W3AEnv(Wave2Env):
    """Extends Wave2Env with W2C Top 40 mmap matrices & Wave 6 Exit Cache."""

    def __init__(
        self,
        w567a_cache: Path = W567A_DIR / "_cache",
        wave2_cache: Path = W2_DIR / "wave2_cache",
        w6_cache: Path = W6_CACHE_DEFAULT,
        w2c_cache: Path = W2C_TOP40_DIR,
        cutoff_date: str | None = None,
    ):
        super().__init__(w567a_cache, wave2_cache, cutoff_date=cutoff_date)
        self.i21 = int(np.searchsorted(self.dates, "2021-01-04"))

        # Load Wave 6 Exit Cache (mmap read-only)
        with open(w6_cache / "_w6_meta.json", encoding="utf-8") as f:
            w6m = json.load(f)
        w6_dates = np.array(w6m["dates_ev"], dtype="<U10")
        if cutoff_date is not None:
            w6_dates = w6_dates[w6_dates <= cutoff_date]
        assert np.array_equal(w6_dates, self.dates), "Date mismatch between Wave2 and W6 cache!"

        self.w6_turn = np.load(w6_cache / "turn.npy", mmap_mode="r")
        self.w6_ret10 = np.load(w6_cache / "ret_10d.npy", mmap_mode="r")
        self.w6_ret30 = np.load(w6_cache / "ret_30d.npy", mmap_mode="r")
        self.w6_ret60 = np.load(w6_cache / "ret_60d.npy", mmap_mode="r")
        self.w6_pm_hold = np.load(w6_cache / "pm_n_hold.npy", mmap_mode="r")
        self.w6_pm_wt = np.load(w6_cache / "pm_sum_weight.npy", mmap_mode="r")
        self.w6_pm_chg = np.load(w6_cache / "pm_weight_chg_pp.npy", mmap_mode="r")
        self.w6_gm_qoq = np.load(w6_cache / "gm_q_qoq.npy", mmap_mode="r")
        self.w6_cl_qoq = np.load(w6_cache / "contract_liab_qoq_pit.npy", mmap_mode="r")
        self.w6_obc = np.load(w6_cache / "open_board_count.npy", mmap_mode="r")
        self.w6_late = np.load(w6_cache / "late_seal_1400.npy", mmap_mode="r")
        self.w6_srat = np.load(w6_cache / "seal_ratio_vs_prev_zt.npy", mmap_mode="r")
        self.w6_xq5 = np.load(w6_cache / "xq_cnt_5d.npy", mmap_mode="r")
        self.w6_xqs5 = np.load(w6_cache / "xq_surge_5v60.npy", mmap_mode="r")
        self.w6_gb5 = np.load(w6_cache / "gb_cnt_5d.npy", mmap_mode="r")
        self.w6_gbeuph = np.load(w6_cache / "gb_euph_ratio_5d.npy", mmap_mode="r")
        self.w6_gbs1 = np.load(w6_cache / "gb_surge_1v60.npy", mmap_mode="r")
        self.w6_gbs5 = np.load(w6_cache / "gb_surge_5v60.npy", mmap_mode="r")

        # Load all W2C Top 40 steel factors (mmap read-only)
        with open(w2c_cache / "_meta.json", encoding="utf-8") as f:
            w2cm = json.load(f)
        self.w2c_names = list(w2cm["factors"])
        self.w2c: dict[str, np.ndarray] = {
            fn: np.load(w2c_cache / f"{fn}.npy", mmap_mode="r")
            for fn in self.w2c_names
        }

        # Add F6_01 | F6_16 and V3 | F6_01 | F6_16 golden ladders
        self.triggers["Ladder_F601_F616"] = self.triggers["F6_01"] | self.triggers["F6_16"]
        self.triggers["Ladder_V3_F601_F616"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_01"] | self.triggers["F6_16"]

        self.w3a_cand_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _w2c_row(self, name: str, t: int) -> np.ndarray:
        return np.array(self.w2c[name][t], dtype=np.float64)

    def get_w3a_candidates(
        self,
        t: int,
        archetype: str,
        ablation_drop: str | None = None,
        plateau_mult: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute causal W2C nonlinear fusion candidate list & descending score on day `t`.
        Strictly enforces `amt20 >= 2.0 亿`, `fmv >= 25.0 亿`, `dl >= 60`, non-BJ, non-ST, `pit_u == 0`.
        """
        key = (t, archetype, ablation_drop or "", round(plateau_mult, 4))
        cached = self.w3a_cand_cache.get(key)
        if cached is not None:
            return cached

        # Delegate pure Wave2 control baselines directly
        if archetype.startswith("BASE_"):
            res = self.get_candidates(t, archetype[5:])
            self.w3a_cand_cache[key] = res
            return res

        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb

        fmv = np.array(self.fmv[t], dtype=np.float64); fmv[~np.isfinite(fmv)] = 0.0
        amt20 = np.array(self.amt20_yi[t], dtype=np.float64); amt20[~np.isfinite(amt20)] = 0.0
        dl = self.dl[t]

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

        liq_2yi = (
            self.buy_open[t]
            & self.is_non_bj
            & (~self.is_st[t])
            & (self.pit_u[t] == 0)
            & (dl >= 60)
            & (fmv >= 25.0)
            & (amt20 >= 2.0)
        )
        liq_clean = liq_2yi & (~tox_core) & (~p_neg)

        r1 = np.nan_to_num(np.array(self.ret_1d[t], dtype=np.float64), nan=0.0)
        dd60 = np.nan_to_num(np.array(self.dd60[t], dtype=np.float64), nan=0.0)
        dd120 = np.nan_to_num(np.array(self.dd120[t], dtype=np.float64), nan=0.0)
        mr40 = np.nan_to_num(np.array(self.mr40[t], dtype=np.float64), nan=0.0)
        zt250 = np.nan_to_num(np.array(self.zt250[t], dtype=np.float64), nan=0.0)
        amt_spk = np.nan_to_num(np.array(self.amt_spk[t], dtype=np.float64), nan=1.0)
        roe = np.nan_to_num(np.array(self.roe_pit[t], dtype=np.float64), nan=-999.0)
        ocf = np.nan_to_num(np.array(self.ocf_ps_pit[t], dtype=np.float64), nan=-999.0)
        rvy = np.nan_to_num(np.array(self.rev_yoy[t], dtype=np.float64), nan=-999.0)
        not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))
        low_crowd = (np.array(self.fund_hold_pct[t], dtype=np.float64) < 12.0)

        # Extract W2C Orthogonal Clusters (with LOO Ablation & ±15% plateau scaling support)
        drop = ablation_drop or ""
        pm_s = plateau_mult  # threshold multiplier for plateau check (e.g. 0.85 or 1.15)

        v_cold20 = self._w2c_row("d1_cold_breakout_x_20cm", t)
        v_colddd = self._w2c_row("d1_cold_breakout_x_dd60", t)
        v_fcmr40 = self._w2c_row("d1_fc_surge_x_mr40", t)
        v_brsh30 = self._w2c_row("d1_br_sh30_x_dd60", t)
        v_tnet = self._w2c_row("d2_title_net_rev_x_dd60", t)
        v_nomiss = self._w2c_row("d2_br_no_miss_x_dd60", t)
        v_fcrev = self._w2c_row("d2_fc_x_rev_pos", t)
        v_brsw2 = self._w2c_row("d3_br_lead_sw2_ret_x_dd60", t)
        v_brxq20 = self._w2c_row("d3_br_lead_x_xq_ice_x_20cm", t)
        v_sweetdd = self._w2c_row("d3_sweet_spot_2_to_8_x_dd60", t)
        v_anti150 = self._w2c_row("d3_clean_anti_150yi_x_prevldr", t)
        v_brxqsg = self._w2c_row("d3_br_surge_minus_xq_surge", t)
        v_kplnew = self._w2c_row("d4_kpl_new_x_dd60", t)
        v_kplhot = self._w2c_row("d4_kpl_hot_x_prevldr", t)
        v_kplcore = self._w2c_row("d4_kpl_core30_x_dd60", t)
        v_inddd = self._w2c_row("d4_ind_rep_x_stk_dd60", t)
        v_indpl = self._w2c_row("d4_ind_rep_x_stk_prevldr", t)
        v_irconc = self._w2c_row("d4_ir_rep_new_concept_60d", t)
        v_d5cold = self._w2c_row("d5_pol_wrongkill_x_cold_breakout", t)
        v_d5kplc = self._w2c_row("d5_pol_low_kpl_core_prod30", t)
        v_d5dense = self._w2c_row("d5_pol_wrongkill_x_br_dense60", t)
        v_d5ice = self._w2c_row("d5_pol_wrongkill_x_br_lead_ice", t)
        v_d5top = self._w2c_row("d5_pol_wrongkill_x_top_org", t)
        v_d5tri = self._w2c_row("d5_pol_concept_x_br_x_ir_tri", t)
        v_d5_20br = self._w2c_row("d5_pol_20cm_oversold_x_br_intact", t)
        v_d5_gold = self._w2c_row("d5_golden_master_composite", t)

        # 2024+ EPS Revision (neutral if NaN pre-2024-02)
        v_eps_dd = self._w2c_row("d2_eps_rev_x_dd60", t)
        v_eps_pe = self._w2c_row("d2_eps_rev_x_cheap_pe", t)
        v_eps_30 = self._w2c_row("d2_eps_rev_30v90", t)

        # Causal cross-sectional percentile ranks in [0, 1] over `liq_2yi`
        rk_cold = _causal_rk(v_colddd, liq_2yi)
        rk_cold20 = _causal_rk(v_cold20, liq_2yi)
        rk_fcmr = _causal_rk(v_fcmr40, liq_2yi)
        rk_tnet = _causal_rk(v_tnet, liq_2yi)
        rk_nomiss = _causal_rk(v_nomiss, liq_2yi)
        rk_fcrev = _causal_rk(v_fcrev, liq_2yi)
        rk_brsw2 = _causal_rk(v_brsw2, liq_2yi)
        rk_brxq20 = _causal_rk(v_brxq20, liq_2yi)
        rk_sweet = _causal_rk(v_sweetdd, liq_2yi)
        rk_kplnew = _causal_rk(v_kplnew, liq_2yi)
        rk_kplhot = _causal_rk(v_kplhot, liq_2yi)
        rk_kplcore = _causal_rk(v_kplcore, liq_2yi)
        rk_inddd = _causal_rk(v_inddd, liq_2yi)
        rk_indpl = _causal_rk(v_indpl, liq_2yi)
        rk_brxqsg = _causal_rk(v_brxqsg, liq_2yi, default=0.5)
        rk_20br = _causal_rk(v_d5_20br, liq_2yi)
        rk_gold = _causal_rk(v_d5_gold, liq_2yi)
        rk_d5kplc = _causal_rk(v_d5kplc, liq_2yi)

        # Explicit Orthogonal Gates (respecting LOO ablation!)
        g_cold = (np.nan_to_num(v_colddd, nan=0.0) > 0.20 * pm_s) | (np.nan_to_num(v_d5cold, nan=-9.0) > 0.0)
        g_kpl_core30 = (np.nan_to_num(v_kplcore, nan=-9.0) > 0.50) | (np.nan_to_num(v_d5kplc, nan=-9.0) > 0.0)
        g_kpl_new = np.nan_to_num(v_kplnew, nan=0.0) > (0.22 * pm_s)
        g_ir_conc = np.nan_to_num(v_irconc, nan=0.0) >= 1.0
        g_br_dense = np.nan_to_num(v_d5dense, nan=-9.0) > 0.0
        g_br_ice = np.nan_to_num(v_d5ice, nan=-9.0) > 0.0
        g_top_org = np.nan_to_num(v_d5top, nan=-9.0) > 0.0
        g_20br = np.nan_to_num(v_d5_20br, nan=-9.0) > 0.0
        g_tri = np.nan_to_num(v_d5tri, nan=-9.0) > 0.0
        g_sweet = np.nan_to_num(v_sweetdd, nan=0.0) > (0.30 * pm_s)
        g_nomiss = np.nan_to_num(v_nomiss, nan=0.0) > (0.25 * pm_s)
        g_anti150 = np.nan_to_num(v_anti150, nan=0.0) > 0.0

        # Conditional EPS 2024+ adjustment (neutral 0.5 when NaN)
        eps_avail = np.isfinite(v_eps_dd)
        rk_eps = np.where(eps_avail, 0.5 * _causal_rk(v_eps_dd, liq_2yi) + 0.5 * _causal_rk(v_eps_pe, liq_2yi), 0.5)
        eps_veto = np.isfinite(v_eps_30) & (v_eps_30 < -0.10)

        # Ablation overrides: neutralize dropped component!
        if drop == "C1_ColdBr":
            rk_cold[:] = 0.5; rk_cold20[:] = 0.5; g_cold[:] = True
        elif drop == "C2_FcMom":
            rk_fcmr[:] = 0.5
        elif drop == "C3_Eps24":
            rk_eps[:] = 0.5; eps_veto[:] = False
        elif drop == "C4_BrDenseIce":
            g_br_dense[:] = True; g_br_ice[:] = True; g_top_org[:] = True; g_tri[:] = True
        elif drop == "C4_Anti150":
            g_anti150[:] = True
        elif drop == "C5_BrSw2Lead":
            rk_brsw2[:] = 0.5; rk_brxq20[:] = 0.5
        elif drop == "C6_IndRep":
            rk_inddd[:] = 0.5; rk_indpl[:] = 0.5
        elif drop == "C7_KPLCore30":
            rk_kplcore[:] = 0.5; rk_d5kplc[:] = 0.5; g_kpl_core30[:] = True
        elif drop == "C8_BrXqSurge":
            rk_brxqsg[:] = 0.5
        elif drop == "C9_20cmBr":
            rk_20br[:] = 0.5; g_20br[:] = True
        elif drop == "C10_FcRev":
            rk_fcrev[:] = 0.5
        elif drop == "C12_IRConcept":
            g_ir_conc[:] = True; g_kpl_new[:] = True
        elif drop == "Tape_20cm":
            is_20_strict = np.ones(self.N, dtype=bool)
        elif drop == "W03_InstLead":
            inst_l3[:] = 0.5; inst_pct[:] = 0.6; gold20[:] = 1.0

        # Base Tape Filters (with ±15% plateau multiplier support on key thresholds!)
        dd60_cut = -0.18 * pm_s
        dd120_cut = -0.25 * pm_s
        r1_cut = 0.04 * pm_s
        spk_cut = 1.15 * pm_s

        ov_strict = ((dd60 <= -0.20 * pm_s) | (dd120 <= -0.30 * pm_s)) & (r1 >= 0.045 * pm_s) & (amt_spk >= 1.20 * pm_s)
        ov_mid = ((dd60 <= dd60_cut) | (dd120 <= dd120_cut)) & (r1 >= r1_cut) & (amt_spk >= spk_cut)
        ov_broad = ((dd60 <= -0.15 * pm_s) | (dd120 <= -0.22 * pm_s)) & (r1 >= 0.035 * pm_s) & (amt_spk >= 1.10 * pm_s)
        prev_mom = (mr40 >= 0.25) | (zt250 >= 2.0) | (np.array(self.zt_early_250[t], dtype=np.float64) >= 1.0)
        w03_pos = ((inst_l3 >= 0.0) | (inst_pct >= 0.55) | (gold20 >= 1.0)) & (ret_pct < 0.85) if has_heat else np.ones(self.N, dtype=bool)

        # ================== W3A NONLINEAR SYNERGY ARCHETYPES ==================
        if archetype == "W3_P1_ColdBr_x_KPLCore30":
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ov_mid & g_anti150
            sc = ((0.1 + rk_cold20) * (0.1 + rk_kplcore)) ** 0.5 + 0.25 * (g_cold.astype(float) + g_kpl_core30.astype(float)) + 0.15 * rk_eps

        elif archetype == "W3_P2_BrSw2Lead_x_KPLCore30":
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ov_mid & g_anti150 & (g_kpl_core30 | g_kpl_new)
            sc = ((0.1 + rk_brsw2) * (0.1 + rk_kplcore)) ** 0.5 + 0.20 * rk_brxq20 + 0.15 * rk_eps

        elif archetype == "W3_P3_FcMom_x_KPLCore30":
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & prev_mom & ov_broad & g_anti150 & (g_kpl_core30 | g_ir_conc | g_kpl_new)
            sc = ((0.1 + rk_fcmr) * (0.1 + rk_kplcore)) ** 0.5 + 0.20 * rk_fcrev + 0.15 * rk_eps

        elif archetype == "W3_P4_BrDense_x_IndRep":
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ov_mid & g_anti150 & (g_br_dense | g_20br)
            sc = ((0.1 + rk_20br) * (0.1 + rk_inddd)) ** 0.5 + 0.25 * rk_tnet + 0.15 * rk_eps

        elif archetype == "W3_P5_BrIce_x_FcRev":
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_mid & g_anti150 & (g_br_ice | g_nomiss)
            sc = ((0.1 + rk_brxq20) * (0.1 + rk_fcrev)) ** 0.5 + 0.25 * rk_sweet + 0.15 * rk_eps

        elif archetype == "W3_P6_KPLHot_x_BrXqScis":
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_or_cyb & not_collapse & ov_broad & g_anti150 & (g_ir_conc | g_kpl_new | g_kpl_core30)
            sc = ((0.1 + rk_kplhot) * (0.1 + rk_brxqsg)) ** 0.5 + 0.20 * rk_brsw2 + 0.15 * is_20_strict.astype(float)

        elif archetype == "W3_P7_20cmBr_x_Anti150":
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_mid & g_anti150 & (~eps_veto)
            sc = ((0.1 + rk_20br) * (0.1 + rk_brxq20)) ** 0.5 + 0.25 * rk_kplcore + 0.15 * rk_eps

        elif archetype == "W3_P8_EPS24_x_Wrongkill":
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_mid & g_anti150 & (~eps_veto)
            sc = ((0.1 + rk_eps) * (0.1 + rk_cold20) * (0.1 + rk_gold)) ** (1.0 / 3.0) + 0.20 * rk_brsw2

        elif archetype == "W3_T1_20cm_ColdBr_KPLCore30_Gate":
            # Strict 3-Cluster Gate: 20cm + Oversold + (KPL Core30 | ColdBr | KPL New) + Anti150, NO loose fallback
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ov_mid & g_anti150 & (g_kpl_core30 | g_cold | g_kpl_new)
            sc = ((0.1 + rk_cold20) * (0.1 + rk_kplcore) * (0.1 + rk_brsw2)) ** (1.0 / 3.0) + 0.20 * rk_eps

        elif archetype == "W3_T2_20cm_IntactBr_KPLCore30_Strict":
            # Ultra-Clean Dual Pillar Gate: 20cm + Oversold + KPL Core30 + Intact Broker + Anti150
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ov_broad & g_anti150 & g_kpl_core30 & (g_br_dense | g_top_org | g_20br)
            sc = ((0.1 + rk_20br) * (0.1 + rk_kplcore) * (0.1 + rk_brsw2)) ** (1.0 / 3.0) + 0.20 * rk_fcrev + 0.15 * rk_eps

        elif archetype == "W3_T3_AllBoard_KPLCore30_BrLead":
            # All-Board with 20cm preference, strict KPL Core30 & Broker Lead & Anti150
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & not_collapse & ov_broad & g_anti150 & g_kpl_core30 & (g_br_ice | g_br_dense | g_cold)
            sc = ((0.1 + rk_kplcore) * (0.1 + rk_brsw2) * (0.1 + rk_fcrev)) ** (1.0 / 3.0) + 0.22 * is_20_strict.astype(float) + 0.15 * rk_eps

        elif archetype == "W3_T4_20cm_FcMom_KPLCore30_Relay":
            # Prev-leader 20cm relay requiring W2C KPL/IR/FirstCov confirmation
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & low_crowd & prev_mom & ov_broad & g_anti150 & (amt_spk < 2.80) & (g_kpl_core30 | g_kpl_new | g_ir_conc | g_cold)
            sc = ((0.1 + rk_fcmr) * (0.1 + rk_kplcore) * (0.1 + rk_brsw2)) ** (1.0 / 3.0) + 0.20 * rk_indpl + 0.15 * rk_eps

        elif archetype == "W3_T5_D20_W2C_SoftBoost":
            # Full D20 coverage (never skips trigger day), re-ranked purely by W2C multi-cluster fusion!
            m = liq_clean & is_20_strict & ov_strict
            sc = ((0.1 + rk_cold20) * (0.1 + rk_brxq20) * (0.1 + rk_kplcore) * (0.1 + rk_fcrev)) ** 0.25 + 0.20 * rk_20br + 0.15 * rk_eps + 0.10 * np.clip(inst_l3, -1.0, 2.0)

        elif archetype == "W3_T6_D20_W2C_CleanShield":
            # Cleanest Shield: D20_NoTox + W2C 4-cluster fusion + W0-3 inst_l3 + Anti150 + br_down_veto
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_mid & g_anti150 & (~eps_veto)
            sc = (
                ((0.1 + rk_cold20) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore) * (0.1 + rk_20br)) ** 0.25
                + 0.15 * rk_fcrev + 0.15 * rk_eps + 0.12 * np.clip(inst_l3, -1.0, 2.0)
                + 0.10 * g_kpl_core30.astype(float) + 0.08 * g_cold.astype(float)
            )

        elif archetype == "W3_T7_Wrongkill_GoldenTriad":
            # All-board W2C Master Triad
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & not_collapse & ov_broad & g_anti150 & (g_br_dense | g_20br | g_kpl_core30)
            sc = ((0.1 + rk_gold) * (0.1 + rk_kplcore) * (0.1 + rk_brsw2) * (0.1 + rk_fcrev)) ** 0.25 + 0.20 * is_20_strict.astype(float) + 0.15 * rk_eps

        elif archetype == "W3_T8_20cm_GoldenTriad_Strict":
            # Strict 20cm W2C Master Triad (pairs 20cm oversold + 5-cluster nonlinear fusion)
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_mid & g_anti150 & (~eps_veto) & (g_br_dense | g_kpl_core30 | g_cold | g_20br)
            sc = (
                ((0.1 + rk_cold20) * (0.1 + rk_gold) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore) * (0.1 + rk_fcrev)) ** 0.20
                + 0.15 * rk_eps + 0.10 * g_tri.astype(float) + 0.10 * np.clip(inst_l3, -1.0, 2.0)
            )

        elif archetype == "W3_T9_20cm_AntiCrowd_SweetSpot":
            # 2..8 Broker Sweet Spot (anti-crowding) x KPL/IR concept x BrLead vs SW2 retail
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_mid & g_anti150 & g_sweet & (g_kpl_core30 | g_ir_conc | g_cold | g_br_ice)
            sc = ((0.1 + rk_sweet) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore)) ** (1.0 / 3.0) + 0.20 * rk_brxqsg + 0.15 * rk_eps

        elif archetype == "W3_T10_UltraHighWR_Sniper":
            # Sniper: strictly 20cm deep oversold + W0-3 positive + W2C catalyst resonance (zero compromise!)
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ov_strict & g_anti150 & (~eps_veto) & w03_pos & (g_kpl_core30 | g_cold | g_br_ice | g_top_org | g_ir_conc)
            sc = (
                ((0.1 + rk_cold20) * (0.1 + rk_kplcore) * (0.1 + rk_brxq20) * (0.1 + rk_20br)) ** 0.25
                + 0.18 * rk_fcrev + 0.15 * rk_eps + 0.12 * np.clip(inst_l3, -0.5, 2.0)
            )

        elif archetype == "W3_T11_Burst20_W2C_Momentum":
            # High-Beta Burst Leg: strict 20cm prev-leader + W2C FcMom x BrSw2 x KPLCore30 x IndRep + W0-3 positive
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd & w03_pos & g_anti150 & (~eps_veto)
                & prev_mom & ov_broad & (amt_spk < 2.80)
            )
            sc = (
                ((0.1 + rk_fcmr) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore) * (0.1 + rk_indpl)) ** 0.25
                + 0.22 * rk_kplhot + 0.18 * rk_brxqsg + 0.15 * rk_eps
                + 0.15 * np.clip(inst_l3, -0.5, 2.5) + 0.12 * g_kpl_core30.astype(float)
            )

        elif archetype == "W3_T12_Stage2_KPL_Br_Relay":
            # Dedicated Stage-2 Cluster/Bull Relay Leg: 20cm + catalyst/momentum + W2C 5-cluster nonlinear score
            cat = (g_kpl_core30 | g_kpl_new | g_ir_conc | g_cold | g_br_dense | g_top_org)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd & g_anti150 & (~eps_veto)
                & (prev_mom | cat) & ov_broad & (amt_spk < 2.80)
            )
            sc = (
                ((0.1 + rk_fcmr) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore) * (0.1 + rk_inddd) * (0.1 + rk_fcrev)) ** 0.20
                + 0.20 * rk_kplhot + 0.15 * rk_brxqsg + 0.15 * rk_eps + 0.15 * np.clip(inst_l3, -0.5, 2.5)
            )

        elif archetype == "W3_S1_LowKPLCore30_20cm":
            # Direct W2C Steel Resonance (S5b2 + Cold20 + BrLeadSw2) on 20cm pullback
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & (dd60 <= -0.12 * pm_s) & (r1 >= 0.03 * pm_s) & (amt_spk >= 1.10 * pm_s) & g_anti150 & (~eps_veto)
            sc = ((0.1 + rk_kplcore) * (0.1 + rk_cold20) * (0.1 + rk_brsw2)) ** (1.0 / 3.0) + 0.25 * rk_d5kplc + 0.15 * rk_eps + 0.12 * g_kpl_core30.astype(float)

        elif archetype == "W3_S2_LowKPLCore30_AllB":
            # All-Board W2C Steel Resonance (prioritizes 20cm, captures mainboard core leaders too)
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & not_collapse & (dd60 <= -0.12 * pm_s) & (r1 >= 0.03 * pm_s) & (amt_spk >= 1.10 * pm_s) & g_anti150 & (~eps_veto)
            sc = ((0.1 + rk_kplcore) * (0.1 + rk_cold) * (0.1 + rk_brsw2) * (0.1 + rk_d5kplc)) ** 0.25 + 0.22 * is_20_strict.astype(float) + 0.15 * rk_eps

        elif archetype == "W3_S3_Dual_BrSw2_Cold_20cm":
            # Cold-start broker + SW2 broker lead + zero miss on 20cm oversold
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & (dd60 <= -0.15 * pm_s) & (r1 >= 0.035 * pm_s) & (amt_spk >= 1.10 * pm_s) & g_anti150 & (~eps_veto)
            sc = ((0.1 + rk_cold20) * (0.1 + rk_brsw2) * (0.1 + rk_nomiss)) ** (1.0 / 3.0) + 0.20 * rk_kplnew + 0.15 * rk_eps

        elif archetype == "W3_S4_Golden_AllB_2Yi":
            # Broad All-Board Golden Master + KPLCore30 + FcRev
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & not_collapse & (dd60 <= -0.14 * pm_s) & (r1 >= 0.03 * pm_s) & (amt_spk >= 1.10 * pm_s) & g_anti150 & (~eps_veto)
            sc = ((0.1 + rk_gold) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore) * (0.1 + rk_fcrev)) ** 0.25 + 0.20 * is_20_strict.astype(float) + 0.15 * rk_eps

        else:
            raise ValueError(f"Unknown W3A archetype: {archetype}")

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
        else:
            vals = sc[idx]
            ord_i = np.argsort(-vals, kind="mergesort")
            res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self.w3a_cand_cache[key] = res
        return res


def simulate_w3a(
    env: W3AEnv,
    trigger_name: str,
    archetype: str,
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_2",
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    exit_mode: str = "AsymTail_D10_P15_F8_T15",
    exit_params: dict | None = None,
    stage2_archetype: str | None = None,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    ablation_drop: str | None = None,
    plateau_mult: float = 1.0,
) -> dict:
    """
    Strictly causal non-overlapping daily-MTM T+1 simulator starting from 2021-01-04 (env.i21).
    Supports 4 Exit Engines:
      - Fixed_10d / Fixed_20d
      - AsymTail_* (D10 <15% settle, >=15% +8% floor + 15% trail)
      - AsymTail_W6_* (Wave 6 Xueqiu/Guba blowoff sniper + PM/Fund crack + Shakeout Shield!)
      - RegimeAdapt_* (Bear Fixed_7d vs Bull 15% wide trail + MA30)
    """
    ep = dict(exit_params or {})
    T = env.T
    i0_sim = env.i21
    active_t, target_slots, is_relay_t = build_entry_schedule(
        env, trigger_name, entry_mode=entry_mode, slot_mode=slot_mode,
        min_relay_up=min_relay_up, relay_gap=relay_gap,
    )

    adj_o = env.adj_open
    adj_c = env.adj_c_ff
    buy_op = env.buy_open
    sell_op = env.sell_open
    last_idx = env.last_idx
    ma_map = {"MA5": env.ma5, "MA10": env.ma10, "MA20": env.ma20, "MA30": env.ma30}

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
                use_arch = archetype
                if stage2_archetype is not None:
                    is_bull_now = (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_ratio20[t - 1] >= 1.35 and env.chinext_gt_ma20[t - 1])
                    if is_relay_t[t - 1] or is_bull_now:
                        use_arch = stage2_archetype

                cand_cols, _ = env.get_w3a_candidates(t - 1, use_arch, ablation_drop=ablation_drop, plateau_mult=plateau_mult)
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
                                "stage": use_arch,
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
            has_gid = (0 <= gid < len(env.sw2_names))
            sec_overheat = False
            if has_gid and env.ind_rep_p95[t, gid] == 1 and float(env.sw2_ret60[t, gid]) >= 0.25:
                if env.sw2_flash_avail_t1[t] == 0 or float(np.nan_to_num(env.sw2_ret_pct_t1[t, gid], nan=0.0)) >= 0.70:
                    sec_overheat = True

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"

            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if hold_d >= H:
                    trig, reason = True, exit_mode

            elif exit_mode.startswith("AsymTail_W6_"):
                chk_d = int(ep.get("chk_day", 10))
                promo_ret = float(ep.get("promo_ret", 0.15))
                floor_ret = float(ep.get("floor_ret", 0.08))
                w_trail = float(ep.get("trail", 0.15))
                max_h = int(ep.get("max_hold", 55))
                pure_wide = bool(ep.get("pure_wide", False))
                promo_ma = ep.get("promo_ma", "MA10")
                exit_ma = ep.get("exit_ma", "MA20")
                ma_conf = int(ep.get("ma_conf", 2))

                # Wave 6 Sniper Signals & Shakeout Shield at T close
                turn_t = float(env.w6_turn[t, j])
                r1_t = float(np.nan_to_num(env.ret_1d[t, j], nan=0.0))
                amt_spk_t = float(np.nan_to_num(env.amt_spk[t, j], nan=1.0))
                ret60_t = float(np.nan_to_num(env.w6_ret60[t, j], nan=0.0))
                ma10_t = float(env.ma10[t, j])
                ma20_t = float(env.ma20[t, j])
                above_ma10 = (not np.isfinite(ma10_t)) or (c_t >= ma10_t)
                above_ma20 = (not np.isfinite(ma20_t)) or (c_t >= ma20_t)

                xq5 = int(env.w6_xq5[t, j])
                gb5 = int(env.w6_gb5[t, j])
                gb_euph = float(env.w6_gbeuph[t, j])
                gb1_s = float(env.w6_gbs1[t, j])
                obc_t = int(env.w6_obc[t, j])
                pm_h = int(env.w6_pm_hold[t, j])
                pm_chg = float(env.w6_pm_chg[t, j])
                pm_cut = (pm_h >= 1 and pm_chg < -1.0)
                gm_q = float(env.w6_gm_qoq[t, j])
                cl_q = float(env.w6_cl_qoq[t, j])
                gm_crack = np.isfinite(gm_q) and (gm_q < -0.015)
                cl_crack = np.isfinite(cl_q) and (cl_q < -0.10)
                inst_l3 = float(np.nan_to_num(env.sw2_inst_lead3_t1[t, gid], nan=0.0)) if (has_gid and env.sw2_flash_avail_t1[t] == 1) else 0.0

                # Wave 6 Shakeout Shield (EX_D6_03 & EX_D4_07): shrunk volume above MA10/20 + silent social + no PM exit!
                quiet_vol_shield = (r1_t > -0.04) and (amt_spk_t <= 0.85) and (turn_t < 0.08) and above_ma20 and (not pm_cut) and (xq5 < 2) and (gb_euph < 0.25)
                low_turn_shield = (turn_t < 0.06) and above_ma10 and (not pm_cut) and (inst_l3 > -0.5) and (gb1_s < 2.5) and (xq5 == 0) and (not gm_crack)
                shield = False if (ablation_drop == "W6_Shield") else (quiet_vol_shield or low_turn_shield)

                # Wave 6 Sniper Blow-Off Triggers (EX_D3_01/02/04, EX_D1_07, EX_D4_06, EX_D6_01/02)
                social_blowoff = (
                    ((xq5 >= 2) and ((ret60_t >= 0.60) or (ret_c >= 0.25)))
                    or (gb5 >= 3 and gb_euph >= 0.25)
                    or (gb1_s >= 3.0 and ((not above_ma10) or obc_t == 1))
                )
                climax_blowoff = (
                    (ret60_t >= 1.20 and amt_spk_t >= 2.5 and r1_t <= -0.04)
                    or (pm_cut and (not above_ma10))
                    or ((gm_crack or cl_crack) and (not above_ma10) and (ret_c >= 0.20))
                )
                mp_score = (
                    int(pm_cut)
                    + int(has_gid and env.ind_rep_p95[t, gid] == 1)
                    + int(inst_l3 <= -1.0)
                    + int((gb1_s >= 3.0) or (xq5 >= 2) or (gb5 >= 3 and gb_euph >= 0.25))
                    + int(gm_crack or cl_crack)
                    + int((turn_t >= 0.10 and (not above_ma10)) or (amt_spk_t >= 2.5 and (not above_ma10) and r1_t <= -0.03))
                )
                w6_sniper = False if (ablation_drop == "W6_Sniper") else (social_blowoff or climax_blowoff or (mp_score >= 3) or ((mp_score >= 2) and (not shield)))

                if not p["promoted"]:
                    if hold_d >= chk_d:
                        ma_ok = True
                        if promo_ma is not None:
                            mv_p = float(ma_map[promo_ma][t, j])
                            if np.isfinite(mv_p) and c_t < mv_p:
                                ma_ok = False
                        if ret_c >= promo_ret and ma_ok and (not w6_sniper):
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        else:
                            trig, reason = True, f"W6_BASE_{chk_d}d"
                else:
                    if ret_c <= floor_ret:
                        trig, reason = True, f"W6_FLOOR_{int(floor_ret*100)}"
                    elif w6_sniper:
                        trig, reason = True, "W6_SNIPER_BLOWOFF"
                    elif c_t <= peak_c * (1.0 - w_trail):
                        trig, reason = True, f"W6_TRAIL_{int(w_trail*100)}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"W6_MAX_{max_h}d"
                    elif (not pure_wide) and (exit_ma is not None):
                        if shield:
                            p["below_ma_streak"] = 0
                        else:
                            mv_e = float(ma_map[exit_ma][t, j])
                            p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv_e) and c_t < mv_e) else 0
                            if p["below_ma_streak"] >= ma_conf and ret_c < 0.45:
                                trig, reason = True, f"W6_{exit_ma}"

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
                    if hold_d >= chk_d:
                        ma_ok = True
                        if promo_ma is not None:
                            mv_p = float(ma_map[promo_ma][t, j])
                            if np.isfinite(mv_p) and c_t < mv_p:
                                ma_ok = False
                        if ret_c >= promo_ret and ma_ok and (not sec_overheat):
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        else:
                            trig, reason = True, f"ASYM_BASE_{chk_d}d"
                else:
                    if sec_overheat and ret_c > 0.0:
                        trig, reason = True, "ASYM_IND_OVERHEAT"
                    elif ret_c <= floor_ret:
                        trig, reason = True, f"ASYM_FLOOR_{int(floor_ret*100)}"
                    elif c_t <= peak_c * (1.0 - w_trail):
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
                    if ret_c <= -fc_sl:
                        trig, reason = True, "BEAR_SL"
                    elif bear_mode.startswith("Fixed_"):
                        bh = int(bear_mode.split("_")[1].replace("d", ""))
                        if hold_d >= bh:
                            trig, reason = True, f"BEAR_FIXED_{bh}d"
                else:
                    w_trail = float(ep.get("bull_trail", 0.15))
                    bull_ma = ep.get("bull_ma", "MA30")
                    ma_conf = int(ep.get("bull_ma_conf", 2))
                    if sec_overheat and hold_d >= 5 and ret_c > 0.05:
                        trig, reason = True, "BULL_IND_OVERHEAT"
                    elif peak_ret < 0.15:
                        if ret_c <= -float(ep.get("bull_sl", 0.15)):
                            trig, reason = True, "BULL_SL"
                    elif peak_ret < 0.30:
                        if ret_c <= float(ep.get("bull_be", -0.05)):
                            trig, reason = True, "BULL_BE"
                    else:
                        if c_t <= peak_c * (1.0 - w_trail):
                            trig, reason = True, "BULL_WIDE_TRAIL"
                    if (not trig) and (bull_ma is not None) and hold_d >= 8:
                        mv = float(ma_map[bull_ma][t, j])
                        if np.isfinite(mv) and c_t >= mv:
                            p["reclaimed_ma"] = True
                        if p["reclaimed_ma"] or peak_ret >= 0.25:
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


def compute_w3a_metrics(env: W3AEnv, sim: dict, d_start: str, d_end: str) -> dict:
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
        ex1_pct, ex2_pct, ex3_pct = _ex_k(1), _ex_k(2), _ex_k(3)
    else:
        wr, mean_r, pl, avg_hold, ex1_pct, ex2_pct, ex3_pct = None, None, None, 0.0, 0.0, 0.0, 0.0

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
        "ex_top1_pct": ex1_pct,
        "ex_top2_pct": ex2_pct,
        "ex_top3_pct": ex3_pct,
    }


def summarize_w3a(env: W3AEnv, sim: dict) -> dict:
    last_d = str(env.dates[-1])
    eras = {
        "IS_21_24": ("2021-01-04", min("2024-12-31", last_d)),
        "OOS_25_26": ("2025-01-02", last_d),
        "All_21_26": ("2021-01-04", last_d),
    }
    out = {k: compute_w3a_metrics(env, sim, s, e) if s <= last_d else {} for k, (s, e) in eras.items()}
    ann = {}
    for yr in range(2021, 2027):
        ys = f"{yr}-01-01"
        ye = min(f"{yr}-12-31", last_d)
        ann[str(yr)] = compute_w3a_metrics(env, sim, ys, ye) if ys <= last_d else {}
    out["Annual"] = ann
    return out
