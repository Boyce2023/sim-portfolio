#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
wave2_burst_engine.py
Strictly PIT, open-executable T+1 simulator for `S1_A2_Wave2Burst_And_FactorPrep`:
  - Hard liquidity pool floor: `amt20 >= 2.0 亿` on EVERY archetype.
  - W0-3 3-layer lead-lag strictly `_t1` (`inst_lead_minus_retail_lag_3layer_t1`,
    `broker_first_cov_share_t1`, `broker_report_share_z_60d_t1`).
  - W0-1 first/cold-start broker coverage + downgrade veto (ZERO `eps_pred_y0/y1/y2`).
  - W0-2 KPL hot/new concept inclusion + MAINOP product purity (`pit_avail_date <= T-1`).
  - Wave 4/5 hard vetoes (`reg_tox_90d`, `zt_150yi_trap_5d`, `ind_overheat_p95`, `preann_neg`,
    `br_down_60d`, serial concept collector `kpl_adds_180d >= 3`).
  - Multi-wave ladder triggers + `AsymTail_D10_P15_F8_T15` / `RegimeAdapt`.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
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

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
W2_DIR = S1_DIR / "a2_wave2_burst"

sys.path.insert(0, str(W567A_DIR))
from w567a_sim_engine import MktEnv, build_entry_schedule, compute_metrics


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


class Wave2Env(MktEnv):
    """Extends W567A MktEnv (read-only mmap) with Wave2 strict-PIT arrays & multi-wave ladder triggers."""

    def __init__(self, w567a_cache: Path, wave2_cache: Path, cutoff_date: str | None = None):
        super().__init__(w567a_cache, cutoff_date=cutoff_date)

        with open(wave2_cache / "_wave2_meta.json", encoding="utf-8") as f:
            w2m = json.load(f)
        w2_dates = np.array(w2m["dates_ev"], dtype="<U10")
        if cutoff_date is not None:
            w2_dates = w2_dates[w2_dates <= cutoff_date]
        assert np.array_equal(w2_dates, self.dates), "Date mismatch between W567A and Wave2 cache!"

        self.amount_yi = np.load(wave2_cache / "amount_yi.npy", mmap_mode="r")
        self.is_zt_open = np.load(wave2_cache / "is_zt_open.npy", mmap_mode="r")
        self.is_dt_open = np.load(wave2_cache / "is_dt_open.npy", mmap_mode="r")
        self.is_zt_close = np.load(wave2_cache / "is_zt_close.npy", mmap_mode="r")
        self.sw2_ret60 = np.load(wave2_cache / "sw2_ret60.npy", mmap_mode="r")

        # Strictly _t1 W0-3 3-layer arrays
        self.sw2_inst_lead_t1 = np.load(wave2_cache / "sw2_inst_lead_t1.npy", mmap_mode="r")
        self.sw2_inst_lead3_t1 = np.load(wave2_cache / "sw2_inst_lead3_t1.npy", mmap_mode="r")
        self.sw2_inst_z3_t1 = np.load(wave2_cache / "sw2_inst_z3_t1.npy", mmap_mode="r")
        self.sw2_inst_pct_t1 = np.load(wave2_cache / "sw2_inst_pct_t1.npy", mmap_mode="r")
        self.sw2_ret_pct_t1 = np.load(wave2_cache / "sw2_ret_pct_t1.npy", mmap_mode="r")
        self.sw2_retail_z_t1 = np.load(wave2_cache / "sw2_retail_z_t1.npy", mmap_mode="r")
        self.sw2_gold_20d_t1 = np.load(wave2_cache / "sw2_gold_20d_t1.npy", mmap_mode="r")
        self.sw2_heat_z60_t1 = np.load(wave2_cache / "sw2_heat_z60_t1.npy", mmap_mode="r")
        self.sw2_main_z120_t1 = np.load(wave2_cache / "sw2_main_z120_t1.npy", mmap_mode="r")
        self.sw2_br_fc_sh_t1 = np.load(wave2_cache / "sw2_br_fc_sh_t1.npy", mmap_mode="r")
        self.sw2_br_z60_t1 = np.load(wave2_cache / "sw2_br_z60_t1.npy", mmap_mode="r")
        self.sw2_flash_avail_t1 = np.load(wave2_cache / "sw2_flash_avail_t1.npy", mmap_mode="r")
        self.sw2_br_avail_t1 = np.load(wave2_cache / "sw2_br_avail_t1.npy", mmap_mode="r")
        self.text_regime_t1 = np.load(wave2_cache / "text_regime_t1.npy", mmap_mode="r")
        self.top3_20v120_z_t1 = np.load(wave2_cache / "top3_20v120_z_t1.npy", mmap_mode="r")

        # W0-1 Broker & Industry reports
        self.br_cnt_30d = np.load(wave2_cache / "br_cnt_30d.npy", mmap_mode="r")
        self.br_cnt_60d = np.load(wave2_cache / "br_cnt_60d.npy", mmap_mode="r")
        self.br_prior_180d = np.load(wave2_cache / "br_prior_180d.npy", mmap_mode="r")
        self.br_first_60d = np.load(wave2_cache / "br_first_60d.npy", mmap_mode="r")
        self.br_top_fc_60d = np.load(wave2_cache / "br_top_fc_60d.npy", mmap_mode="r")
        self.br_up_60d = np.load(wave2_cache / "br_up_60d.npy", mmap_mode="r")
        self.br_down_60d = np.load(wave2_cache / "br_down_60d.npy", mmap_mode="r")
        self.br_crowd_p95 = np.load(wave2_cache / "br_crowd_p95.npy", mmap_mode="r")
        self.ind_rep_cnt = np.load(wave2_cache / "ind_rep_cnt_20d.npy", mmap_mode="r")
        self.ind_rep_surge = np.load(wave2_cache / "ind_rep_surge.npy", mmap_mode="r")
        self.ind_rep_fc_ratio = np.load(wave2_cache / "ind_rep_fc_ratio_20d.npy", mmap_mode="r")
        self.ind_rep_p95 = np.load(wave2_cache / "ind_rep_p95_250d.npy", mmap_mode="r")

        # Micro tape + retail + W0-2 KPL/Mainop + Fundamentals + Margin
        self.zt_early_250 = np.load(wave2_cache / "zt_early_250.npy", mmap_mode="r")
        self.zt_max_board_250 = np.load(wave2_cache / "zt_max_board_250.npy", mmap_mode="r")
        self.xq_surge_5d = np.load(wave2_cache / "xq_surge_5d.npy", mmap_mode="r")
        self.zt_150yi_trap_5d = np.load(wave2_cache / "zt_150yi_trap_5d.npy", mmap_mode="r")
        self.xq_pct_20d = np.load(wave2_cache / "xq_pct_20d.npy", mmap_mode="r")
        self.gb_pct_20d = np.load(wave2_cache / "gb_pct_20d.npy", mmap_mode="r")

        self.kpl_hot_20d = np.load(wave2_cache / "kpl_hot_20d.npy", mmap_mode="r")
        self.kpl_new_30d = np.load(wave2_cache / "kpl_new_30d.npy", mmap_mode="r")
        self.kpl_new_90d = np.load(wave2_cache / "kpl_new_90d.npy", mmap_mode="r")
        self.kpl_hot_new_60d = np.load(wave2_cache / "kpl_hot_new_60d.npy", mmap_mode="r")
        self.kpl_adds_180d = np.load(wave2_cache / "kpl_adds_180d.npy", mmap_mode="r")
        self.cb_ir_mention = np.load(wave2_cache / "cb_ir_mention_60d.npy", mmap_mode="r")
        self.cb_core_prod_30 = np.load(wave2_cache / "cb_core_prod_30.npy", mmap_mode="r")
        self.cb_top_gm = np.load(wave2_cache / "cb_top_gm.npy", mmap_mode="r")

        self.fund_hold_pct = np.load(wave2_cache / "fund_hold_pct.npy", mmap_mode="r")
        self.roe_pit = np.load(wave2_cache / "roe_pit.npy", mmap_mode="r")
        self.ocf_ps_pit = np.load(wave2_cache / "ocf_ps_pit.npy", mmap_mode="r")
        self.rev_accel = np.load(wave2_cache / "rev_accel.npy", mmap_mode="r")
        self.np_accel = np.load(wave2_cache / "np_accel.npy", mmap_mode="r")
        self.preann_pos = np.load(wave2_cache / "preann_pos.npy", mmap_mode="r")
        self.reg_tox_90d = np.load(wave2_cache / "reg_tox_90d.npy", mmap_mode="r")
        self.rzmre_5d_yi = np.load(wave2_cache / "rzmre_5d_yi.npy", mmap_mode="r")
        self.rzye_yi = np.load(wave2_cache / "rzye_yi.npy", mmap_mode="r")
        self.pe_ttm_pit = np.load(wave2_cache / "pe_ttm_pit.npy", mmap_mode="r")
        self.ps_ttm_pit = np.load(wave2_cache / "ps_ttm_pit.npy", mmap_mode="r")

        # Causal S1_EOD_ge60 + RD029 exact S1_EOD_ge60 + Multi-Wave Golden Ladders
        s1_raw = self.v3_eod >= 60.0
        s1_mask = np.zeros(self.T, dtype=bool)
        last_s1 = -999
        for i in np.flatnonzero(s1_raw):
            if i - last_s1 >= 20:
                s1_mask[i] = True
                last_s1 = int(i)
        self.triggers["S1_EOD_ge60_causal"] = s1_mask

        w2b_ev = json.load(open(S1_DIR / "w2b_550_policy_heat_buyside_factors/w2b_events_tracks.json", encoding="utf-8"))
        self.triggers["S1_EOD_ge60"] = np.isin(self.dates, list(set(w2b_ev["track_a_day0_dates"])))

        self.triggers["Ladder_V3_F616"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_16"]
        self.triggers["Ladder_V3_F601"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_01"]
        self.triggers["Ladder_V3_F720"] = self.triggers["V3Pol_Combo"] | self.triggers["F7_20"]
        self.triggers["Ladder_V3_F616_F720"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_16"] | self.triggers["F7_20"]
        self.triggers["Ladder_V3_F601_F720"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_01"] | self.triggers["F7_20"]
        self.triggers["Ladder_S1_F616"] = self.triggers["S1_EOD_ge60_causal"] | self.triggers["F6_16"]
        self.triggers["Ladder_S1_V3_F616"] = self.triggers["S1_EOD_ge60_causal"] | self.triggers["V3Pol_Combo"] | self.triggers["F6_16"]
        self.triggers["Ladder_F616_GT10"] = self.triggers["F6_16"] | self.triggers["GT10"]
        self.triggers["Ladder_All4_Gold"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_01"] | self.triggers["F7_20"] | self.triggers["GT10"]
        self.triggers["Ladder_All5_Burst"] = self.triggers["V3Pol_Combo"] | self.triggers["F6_01"] | self.triggers["F6_16"] | self.triggers["F7_20"] | self.triggers["S1_EOD_ge60_causal"]

        self.w2_cand_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    def get_candidates(self, t: int, archetype: str) -> tuple[np.ndarray, np.ndarray]:
        key = (t, archetype)
        cached = self.w2_cand_cache.get(key)
        if cached is not None:
            return cached

        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb

        fmv = np.nan_to_num(self.fmv[t], nan=0.0)
        amt20 = np.nan_to_num(self.amt20_yi[t], nan=0.0)
        dl = self.dl[t]

        sw2_id = np.clip(self.sw_l2[t], 0, len(self.sw2_names) - 1)
        has_sw = (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
        has_heat = (self.sw2_flash_avail_t1[t] == 1)
        has_br_sw = (self.sw2_br_avail_t1[t] == 1)

        inst_pct = np.where(has_sw, np.nan_to_num(self.sw2_inst_pct_t1[t, sw2_id], nan=0.5), 0.5)
        inst_l3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_lead3_t1[t, sw2_id], nan=0.0), 0.0)
        inst_z3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_z3_t1[t, sw2_id], nan=0.0), 0.0)
        ret_pct = np.where(has_sw, np.nan_to_num(self.sw2_ret_pct_t1[t, sw2_id], nan=0.5), 0.5)
        gold20 = np.where(has_sw, self.sw2_gold_20d_t1[t, sw2_id], 0.0)
        heat_z = np.where(has_sw, np.nan_to_num(self.sw2_heat_z60_t1[t, sw2_id], nan=0.0), 0.0)
        main_z = np.where(has_sw, np.nan_to_num(self.sw2_main_z120_t1[t, sw2_id], nan=0.0), 0.0)
        br_fc_sh = np.where(has_sw, np.nan_to_num(self.sw2_br_fc_sh_t1[t, sw2_id], nan=0.0), 0.0)
        br_z60 = np.where(has_sw, np.nan_to_num(self.sw2_br_z60_t1[t, sw2_id], nan=0.0), 0.0)

        sw2_r60 = np.where(has_sw, np.nan_to_num(self.sw2_ret60[t, sw2_id], nan=0.0), 0.0)
        ind_p95 = np.where(has_sw, self.ind_rep_p95[t, sw2_id], 0)
        ind_srg = np.where(has_sw, np.nan_to_num(self.ind_rep_surge[t, sw2_id], nan=1.0), 1.0)
        ind_fc_r = np.where(has_sw, np.nan_to_num(self.ind_rep_fc_ratio[t, sw2_id], nan=0.0), 0.0)

        # Wave 4/5 Hard Vetoes
        ind_overheat = (ind_p95 == 1) & (sw2_r60 >= 0.25) & ((ret_pct >= 0.70) if has_heat else True)
        tox_core = (self.reg_tox_90d[t] == 1) | (self.zt_150yi_trap_5d[t] == 1) | ind_overheat
        p_neg = self.preann_neg[t] == 1
        br_down_veto = self.br_down_60d[t] >= 1.0
        xq_overheat = np.nan_to_num(self.xq_pct_20d[t], nan=0.5) >= 0.90

        # HARD POOL LIQUIDITY FLOOR: amt20 >= 2.0 亿!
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

        r1 = np.nan_to_num(self.ret_1d[t], nan=0.0)
        clv = np.nan_to_num(self.clv[t], nan=0.5)
        dd60 = np.nan_to_num(self.dd60[t], nan=0.0)
        dd120 = np.nan_to_num(self.dd120[t], nan=0.0)
        mr40 = np.nan_to_num(self.mr40[t], nan=0.0)
        zt250 = np.nan_to_num(self.zt250[t], nan=0.0)
        amt_spk = np.nan_to_num(self.amt_spk[t], nan=1.0)
        rvy = np.nan_to_num(self.rev_yoy[t], nan=-999.0)
        npy = np.nan_to_num(self.np_yoy[t], nan=-999.0)
        roe = np.nan_to_num(self.roe_pit[t], nan=-999.0)
        ocf = np.nan_to_num(self.ocf_ps_pit[t], nan=-999.0)
        fhp = self.fund_hold_pct[t]
        pm_max4q = self.pm_max4q[t]
        zt_c = self.is_zt_close[t]

        # T0 SW2 sector relative strength fallback (always available 2016-2026)
        valid_s = self.is_non_bj & (~self.is_st[t]) & (dl >= 60) & np.isfinite(self.ret_1d[t]) & has_sw
        sw_top25 = np.zeros(self.N, dtype=bool)
        if np.any(valid_s):
            sids = self.sw_l2[t, valid_s]
            sr1 = r1[valid_s]
            cnts = np.bincount(sids, minlength=len(self.sw2_names))
            sums = np.bincount(sids, weights=sr1, minlength=len(self.sw2_names))
            ok_g = np.flatnonzero(cnts >= 5)
            if len(ok_g) > 0:
                means = sums[ok_g] / cnts[ok_g]
                k_top = max(5, int(len(ok_g) * 0.25))
                top_g = ok_g[np.argsort(-means)[:k_top]]
                sw_top25 = np.isin(self.sw_l2[t], top_g)

        br_c60 = self.br_cnt_60d[t]
        br_p180 = self.br_prior_180d[t]
        br_f60 = self.br_first_60d[t]
        br_top_fc = self.br_top_fc_60d[t]
        br_u60 = self.br_up_60d[t]
        br_c_p95 = self.br_crowd_p95[t] == 1
        zt_e = self.zt_early_250[t]
        zt_mb = self.zt_max_board_250[t]
        kpl_n30 = self.kpl_new_30d[t]
        kpl_n90 = self.kpl_new_90d[t]
        kpl_hn60 = self.kpl_hot_new_60d[t]
        kpl_180 = self.kpl_adds_180d[t]
        cb_ir = self.cb_ir_mention[t]
        cb_core = self.cb_core_prod_30[t] == 1
        pre_p = self.preann_pos[t]
        rzm_5d = np.nan_to_num(self.rzmre_5d_yi[t], nan=0.0)
        rz_ratio = rzm_5d / np.maximum(fmv, 10.0)

        # Cleanliness & Fundamental Guardrails:
        # `not_collapse`: blocks zombie bankrupt collapses (e.g. 2018 乐视退 roe=NaN/ocf=-0.21/rvy=-82%)
        # while preserving cyclical turnaround winners (森远股份 roe=-9.28/ocf=+0.012/rvy=-20.7, 荣科 roe=-0.49/rvy=-2.35).
        not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))
        clean_soft = (roe > -5.0) | (ocf > 0.0) | ((roe < -900.0) & (rvy > -30.0))
        clean_strict = (roe > 0.0) & (ocf >= -0.2)
        low_crowd = fhp < 12.0
        non_collector = (dl >= 180) & (kpl_180 < 3.0)
        cold_br = (br_p180 == 0.0) & (br_c60 >= 1.0) & (br_c60 <= 5.0)

        # W0-3 3-layer _t1 composite score (0.40 IR + 0.25 Broker + 0.35 Flash minus retail lag)
        if has_heat:
            w03_lock = ((inst_l3 >= 0.15) | (inst_pct >= 0.60) | (gold20 >= 1.0) | (main_z >= 0.5)) & (ret_pct < 0.85)
            w03_strict = (inst_l3 > 0.0) & (ret_pct < 0.80)
            w03_score = (
                0.22 * np.clip(inst_l3, -1.5, 3.0)
                + 0.12 * np.clip(inst_z3, -1.0, 3.0)
                + 0.15 * np.clip(br_fc_sh * 5.0, 0.0, 1.5)
                + 0.08 * np.clip(br_z60, -1.0, 3.0)
                + 0.10 * (gold20 >= 1.0).astype(float)
                + 0.08 * np.clip(main_z, -1.0, 3.0)
                - 0.15 * np.maximum(ret_pct - 0.65, 0.0)
            )
        else:
            w03_lock = sw_top25
            w03_strict = sw_top25
            w03_score = 0.22 * sw_top25.astype(float) + (0.08 * np.clip(br_z60, -1.0, 3.0) if has_br_sw else 0.0)

        # W0-1 + W0-2 Catalyst Bonus (zero eps_pred!)
        w012_bonus = (
            0.14 * (kpl_hn60 >= 1.0).astype(float)
            + 0.08 * ((kpl_n90 >= 1.0) & non_collector).astype(float)
            + 0.10 * (cold_br & (~xq_overheat)).astype(float)
            + 0.08 * (br_top_fc >= 1.0).astype(float)
            + 0.06 * (br_f60 >= 1.0).astype(float)
            + 0.06 * (cb_ir >= 1.0).astype(float)
            + 0.06 * cb_core.astype(float)
            + 0.06 * (pre_p >= 1).astype(float)
            + 0.08 * np.clip(rz_ratio * 20.0, 0.0, 1.0)
        )

        # ================== ARCHETYPES (ALL amt20 >= 2.0 亿) ==================
        if archetype == "D20_2yi_Base":
            m = liq_2yi & is_20_strict & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20)
            sc = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)

        elif archetype == "D20_NoTox_2yi":
            m = liq_clean & is_20_strict & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20)
            sc = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)

        elif archetype == "D20_W03_Shield":
            # Shield leg boosted with W0-3 3-layer _t1 + W0-1/W0-2 + W2A dry-oversold
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
            sc = 0.42 * (-dd60) + 0.25 * (-dd120) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0) + 0.6 * w03_score + 0.5 * w012_bonus

        elif archetype == "UA2_Relay_W03_T1":
            # Purified UA2_Relay: amt20 >= 2亿 + W0-3 3-layer _t1 + W0-1/W0-2 + Wave 4/5 hard vetoes + not_collapse
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_or_cyb & not_collapse & low_crowd
                & w03_lock
                & ((mr40 >= 0.30) | (zt250 >= 2.0) | (zt_e >= 1.0))
                & ((dd60 <= -0.15) | (dd120 <= -0.22))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_or_cyb & not_collapse & ((mr40 >= 0.30) | (zt250 >= 2.0)) & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.035) & (amt_spk >= 1.10)
            sc = 0.40 * (-dd120) + 0.30 * np.minimum(mr40, 1.8) + 0.35 * r1 + 0.12 * np.minimum(amt_spk, 2.8) + w03_score + w012_bonus

        elif archetype == "UA2_Strict20_W03":
            # Strict 20cm (blocks 2016-2019 10cm ChiNext; uses clean 20cm / falls back only post-2020)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd
                & w03_lock
                & ((mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0))
                & ((dd60 <= -0.15) | (dd120 <= -0.22))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.26)) & (r1 >= 0.035) & (amt_spk >= 1.10)
            sc = 0.42 * (-dd120) + 0.30 * np.minimum(mr40, 1.8) + 0.35 * r1 + 0.12 * np.minimum(amt_spk, 2.8) + w03_score + w012_bonus

        elif archetype == "UA2_AllBoard_W03_T1":
            # Allows 10cm prev-leader fallback pre-2020 when 20cm wasn't open yet, strictly amt20>=2亿 + clean + W0-3!
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & not_collapse & low_crowd & w03_lock
                & ((mr40 >= 0.35) | (zt250 >= 2.0) | (zt_e >= 1.0))
                & ((dd60 <= -0.18) | (dd120 <= -0.25))
                & (r1 >= 0.035) & (amt_spk >= 1.15) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & not_collapse & ((mr40 >= 0.35) | (zt250 >= 2.0)) & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.035)
            sc = 0.38 * (-dd120) + 0.28 * np.minimum(mr40, 1.8) + 0.35 * r1 + 0.22 * is_20_strict.astype(float) + w03_score + w012_bonus

        elif archetype == "UA3_Relay_W03_T1":
            # Upgraded UA3_Relay: W0-3 3-layer _t1 + broker_first_cov_share_t1 + broker_report_share_z_60d_t1 + PM/KPL NewFace
            pm_new = ((pm_max4q >= 1.0) & (pm_max4q <= 8.0)) | ((fhp >= 1.0) & (fhp < 12.0))
            cat_u3 = pm_new | (kpl_hn60 >= 1.0) | (kpl_n90 >= 1.0) | (br_f60 >= 1.0) | (br_fc_sh >= 0.05)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_or_cyb & not_collapse & low_crowd & cat_u3
                & (w03_lock | sw_top25 | (br_f60 >= 1.0))
                & ((mr40 >= 0.20) | (zt250 >= 1.0) | (zt_e >= 1.0) | (kpl_hn60 >= 1.0))
                & ((dd60 <= -0.14) | (dd120 <= -0.20))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_or_cyb & not_collapse & ((dd60 <= -0.16) | (dd120 <= -0.22)) & (r1 >= 0.035)
            sc = (
                0.38 * (-dd120) + 0.24 * np.minimum(mr40, 1.8) + 0.35 * r1
                + 0.14 * (pm_max4q >= 1.0).astype(float)
                + 1.15 * w03_score + 0.95 * w012_bonus
            )

        elif archetype == "UA2_W03_HighBeta":
            # Strict 20cm high-beta leader relay: blocks negative 3-layer W0-3 sectors + blocks extreme retail hype
            pos_3l = ((inst_l3 >= 0.0) | (inst_pct >= 0.50) | (gold20 >= 1.0)) & (ret_pct < 0.85) if has_heat else sw_top25
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd
                & pos_3l
                & ((mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0))
                & ((dd60 <= -0.15) | (dd120 <= -0.22))
                & (r1 >= 0.04) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.04)
            sc = (
                0.40 * (-dd120) + 0.34 * np.minimum(mr40, 2.0) + 0.36 * r1
                + 0.12 * np.minimum(zt_e, 3.0) + 1.10 * w03_score + 1.00 * w012_bonus
            )

        elif archetype == "UX1_W2AC_AlphaCombo":
            # Direct fusion of W2A (mr40 x dd120, rzmre, zt_early) + W2C (kpl_hot_new_60d, br_top_fc, sw2_inst_lead3_t1)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_or_cyb & not_collapse & low_crowd
                & ((dd60 <= -0.16) | (dd120 <= -0.22))
                & ((mr40 >= 0.25) | (zt250 >= 1.0) | (kpl_n90 >= 1.0) | (br_f60 >= 1.0))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & is_20_or_cyb & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.24)) & (r1 >= 0.035)
            sc = (
                0.42 * (-dd120) + 0.28 * np.minimum(mr40, 1.8) + 0.32 * r1
                + 0.16 * is_20_strict.astype(float)
                + 0.14 * np.minimum(zt_e, 3.0)
                + 1.15 * w03_score + 1.10 * w012_bonus
                - 0.15 * br_c_p95.astype(float)
            )

        elif archetype == "UX2_Purified_Burst20":
            # High-WR + High-Beta Hybrid: strictly 20cm (KCB + post-2020 CYB) + amt20>=2亿 + clean + W0-3/W0-1/W0-2
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse
                & ((dd60 <= -0.18) | (dd120 <= -0.25))
                & (r1 >= 0.04) & (amt_spk >= 1.15) & (amt_spk <= 3.0)
            )
            sc = (
                0.38 * (-dd120) + 0.32 * (-dd60) + 0.38 * r1
                + 0.22 * np.minimum(mr40, 1.8)
                + 0.12 * np.minimum(zt_e, 3.0)
                + 0.10 * np.minimum(amt_spk, 2.8)
                + 1.0 * w03_score + 0.9 * w012_bonus
            )

        elif archetype == "UX3_W03_StrictGate":
            # Requires strictly positive 3-layer inst lead (when W0-3 available) + clean prev-leader + non-overheat
            gate_3l = w03_strict if has_heat else sw_top25
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_or_cyb & not_collapse & low_crowd
                & gate_3l
                & ((mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0))
                & ((dd60 <= -0.14) | (dd120 <= -0.20))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.04)
            sc = 0.40 * (-dd120) + 0.30 * np.minimum(mr40, 1.8) + 0.35 * r1 + 1.2 * w03_score + 1.0 * w012_bonus

        elif archetype == "UB1_BrokerConcept_2yi":
            has_cat = (br_c60 >= 1.0) | (kpl_n90 >= 1.0) | (cb_ir >= 1.0) | (pre_p >= 1) | (zt_e >= 1.0)
            if str(self.dates[t]) < "2021-03-01":
                has_cat = np.ones(self.N, dtype=bool)
            t0_sweet = (r1 >= 0.04) & (r1 <= 0.165) & (~zt_c) & (amt_spk >= 1.10) & (amt_spk <= 2.60) & (clv >= 0.55)
            m = liq_clean & (~br_down_veto) & is_20_or_cyb & not_collapse & low_crowd & (w03_lock | (ind_srg >= 1.3)) & has_cat & ((dd60 <= -0.14) | (dd120 <= -0.22)) & t0_sweet
            if not np.any(m):
                m = liq_clean & is_20_or_cyb & not_collapse & ((dd60 <= -0.16) | (dd120 <= -0.24)) & (r1 >= 0.04) & (amt_spk >= 1.10)
            sc = 0.40 * (-dd120) + 0.25 * (-dd60) + 0.35 * r1 + 0.10 * np.minimum(amt_spk, 2.5) + w03_score + w012_bonus

        elif archetype == "UB3_CleanOversold_2yi":
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.28)) & (r1 >= 0.045) & (amt_spk >= 1.15)
            sc = (
                0.40 * (-dd120) + 0.35 * (-dd60) + 0.40 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
                + w03_score + w012_bonus + 0.10 * np.minimum(zt_e, 3.0) + 0.06 * low_crowd.astype(float)
            )
        else:
            raise ValueError(f"Unknown Wave2 archetype: {archetype}")

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
        else:
            vals = sc[idx]
            ord_i = np.argsort(-vals, kind="mergesort")
            res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self.w2_cand_cache[key] = res
        return res


def simulate_wave2(
    env: Wave2Env,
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
    use_ind_overheat_exit: bool = True,
) -> dict:
    """Strictly causal daily-MTM T+1 simulator supporting Wave 5 industry overheat tightening."""
    ep = dict(exit_params or {})
    T = env.T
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

                cand_cols, _ = env.get_candidates(t - 1, use_arch)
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

            # Wave 5 Overheat Exit Check on held stock's SW2 sector
            gid = int(env.sw_l2[t, j])
            sec_overheat = False
            if use_ind_overheat_exit and 0 <= gid < len(env.sw2_names):
                if env.ind_rep_p95[t, gid] == 1 and float(env.sw2_ret60[t, gid]) >= 0.25:
                    if env.sw2_flash_avail_t1[t] == 0 or float(np.nan_to_num(env.sw2_ret_pct_t1[t, gid], nan=0.0)) >= 0.70:
                        sec_overheat = True

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"

            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if hold_d >= H:
                    trig, reason = True, exit_mode

            elif exit_mode.startswith("AsymTail_"):
                chk_d = int(ep.get("chk_day", 10))
                promo_ret = float(ep.get("promo_ret", 0.15))
                floor_ret = float(ep.get("floor_ret", 0.08))
                w_trail = float(ep.get("trail", 0.15))
                max_h = int(ep.get("max_hold", 50))
                cat_sl = float(ep.get("cat_sl", 0.99))
                promo_ma = ep.get("promo_ma", "MA10")
                exit_ma = ep.get("exit_ma", "MA20")
                ma_conf = int(ep.get("ma_conf", 2))
                use_heat_tighten = bool(ep.get("heat_tighten", False))

                if not p["promoted"]:
                    if ret_c <= -cat_sl:
                        trig, reason = True, "ASYM_CAT_SL"
                    elif hold_d >= chk_d:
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

                if p["promoted"] and not trig:
                    eff_trail = w_trail
                    if use_heat_tighten and env.sw2_flash_avail_t1[t] == 1 and 0 <= gid < len(env.sw2_names):
                        hz = float(env.sw2_heat_z60_t1[t, gid])
                        if np.isfinite(hz) and hz < -0.3:
                            eff_trail = min(eff_trail, 0.10)
                    if sec_overheat and ret_c > 0.0:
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


def summarize_wave2(env: Wave2Env, sim: dict) -> dict:
    eras = {
        "IS_16_23": ("2016-01-04", "2023-12-31"),
        "IS_21_23": ("2021-01-04", "2023-12-31"),
        "OOS_24_26": ("2024-01-02", "2026-11-26"),
        "IS_16_24": ("2016-01-04", "2024-12-31"),
        "OOS_25_26": ("2025-01-02", "2026-11-26"),
        "Full_10Y": ("2016-01-04", "2026-11-26"),
    }
    out = {k: compute_metrics(env, sim, s, e) for k, (s, e) in eras.items()}
    ann = {}
    for yr in range(2016, 2027):
        ann[str(yr)] = compute_metrics(env, sim, f"{yr}-01-01", f"{yr}-12-31")
    out["Annual"] = ann
    return out
