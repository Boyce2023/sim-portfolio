#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
a2_frontier_engine.py
Strict PIT, open-executable T+1 simulator for S1_A2_MicroAndFrontier.
Combines W567A base cache + A2 cache (W0-3 heat, W0-1 broker/industry reports,
W0-2 KPL/IR/mainop concept, ZT micro tape, fund crowding, reg-tox, fundamentals).
Zero akshare, Zero yfinance, OMP_NUM_THREADS=1.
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
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
A2_DIR = S1_DIR / "a2_micro_and_frontier"

sys.path.insert(0, str(W567A_DIR))
from w567a_sim_engine import MktEnv, build_entry_schedule, compute_metrics, summarize_run


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


class A2Env(MktEnv):
    """Extends W567A MktEnv (read-only mmap) with A2 strict-PIT arrays & S1_EOD_ge60 trigger."""

    def __init__(self, w567a_cache: Path, a2_cache: Path, cutoff_date: str | None = None):
        super().__init__(w567a_cache, cutoff_date=cutoff_date)

        # Verify date/code alignment with a2_cache
        with open(a2_cache / "_a2_meta.json", encoding="utf-8") as f:
            a2m = json.load(f)
        a2_dates = np.array(a2m["dates_ev"], dtype="<U10")
        if cutoff_date is not None:
            a2_dates = a2_dates[a2_dates <= cutoff_date]
        assert np.array_equal(a2_dates, self.dates), "Date mismatch between W567A and A2 cache!"

        self.amount_yi = np.load(a2_cache / "amount_yi.npy", mmap_mode="r")
        self.is_zt_open = np.load(a2_cache / "is_zt_open.npy", mmap_mode="r")
        self.is_dt_open = np.load(a2_cache / "is_dt_open.npy", mmap_mode="r")
        self.is_zt_close = np.load(a2_cache / "is_zt_close.npy", mmap_mode="r")

        self.sw2_inst_lead = np.load(a2_cache / "sw2_inst_lead.npy", mmap_mode="r")
        self.sw2_inst_lead3 = np.load(a2_cache / "sw2_inst_lead3.npy", mmap_mode="r")
        self.sw2_inst_z3 = np.load(a2_cache / "sw2_inst_z3.npy", mmap_mode="r")
        self.sw2_inst_pct = np.load(a2_cache / "sw2_inst_pct.npy", mmap_mode="r")
        self.sw2_ret_pct = np.load(a2_cache / "sw2_ret_pct.npy", mmap_mode="r")
        self.sw2_gold_20d = np.load(a2_cache / "sw2_gold_20d.npy", mmap_mode="r")
        self.sw2_heat_z60 = np.load(a2_cache / "sw2_heat_z60.npy", mmap_mode="r")
        self.sw2_main_z120 = np.load(a2_cache / "sw2_main_z120.npy", mmap_mode="r")
        self.sw2_br_fc_sh = np.load(a2_cache / "sw2_br_fc_sh.npy", mmap_mode="r")
        self.sw2_br_z60 = np.load(a2_cache / "sw2_br_z60.npy", mmap_mode="r")
        self.sw2_flash_avail = np.load(a2_cache / "sw2_flash_avail.npy", mmap_mode="r")

        self.br_cnt_60d = np.load(a2_cache / "br_cnt_60d.npy", mmap_mode="r")
        self.br_first_60d = np.load(a2_cache / "br_first_60d.npy", mmap_mode="r")
        self.br_up_60d = np.load(a2_cache / "br_up_60d.npy", mmap_mode="r")
        self.ind_rep_cnt = np.load(a2_cache / "ind_rep_cnt_20d.npy", mmap_mode="r")
        self.ind_rep_surge = np.load(a2_cache / "ind_rep_surge.npy", mmap_mode="r")

        self.zt_early_250 = np.load(a2_cache / "zt_early_250.npy", mmap_mode="r")
        self.zt_max_board_250 = np.load(a2_cache / "zt_max_board_250.npy", mmap_mode="r")
        self.xq_surge_5d = np.load(a2_cache / "xq_surge_5d.npy", mmap_mode="r")
        self.zt_150yi_trap_5d = np.load(a2_cache / "zt_150yi_trap_5d.npy", mmap_mode="r")
        self.kpl_hot_20d = np.load(a2_cache / "kpl_hot_20d.npy", mmap_mode="r")
        self.kpl_new_20d = np.load(a2_cache / "kpl_new_20d.npy", mmap_mode="r")
        self.cb_kpl_first = np.load(a2_cache / "cb_kpl_first_60d.npy", mmap_mode="r")
        self.cb_ir_mention = np.load(a2_cache / "cb_ir_mention_60d.npy", mmap_mode="r")
        self.cb_emerg_biz = np.load(a2_cache / "cb_emerg_biz_1y.npy", mmap_mode="r")
        self.cb_top_gm = np.load(a2_cache / "cb_top_gm.npy", mmap_mode="r")

        self.fund_hold_pct = np.load(a2_cache / "fund_hold_pct.npy", mmap_mode="r")
        self.roe_pit = np.load(a2_cache / "roe_pit.npy", mmap_mode="r")
        self.ocf_ps_pit = np.load(a2_cache / "ocf_ps_pit.npy", mmap_mode="r")
        self.rev_accel = np.load(a2_cache / "rev_accel.npy", mmap_mode="r")
        self.np_accel = np.load(a2_cache / "np_accel.npy", mmap_mode="r")
        self.preann_pos = np.load(a2_cache / "preann_pos.npy", mmap_mode="r")
        self.reg_tox_90d = np.load(a2_cache / "reg_tox_90d.npy", mmap_mode="r")
        self.pe_ttm_pit = np.load(a2_cache / "pe_ttm_pit.npy", mmap_mode="r")
        self.ps_ttm_pit = np.load(a2_cache / "ps_ttm_pit.npy", mmap_mode="r")

        # Add S1_EOD_ge60 causal trigger (V3_eod >= 60 with 20-day episode spacing, matching RD029)
        s1_raw = self.v3_eod >= 60.0
        s1_mask = np.zeros(self.T, dtype=bool)
        last_s1 = -999
        for i in np.flatnonzero(s1_raw):
            if i - last_s1 >= 20:
                s1_mask[i] = True
                last_s1 = int(i)
        self.triggers["S1_EOD_ge60_causal"] = s1_mask

        # Also add exact RD029 S1_EOD_ge60 dates (checked causal against v3_eod>=60)
        w2b_ev = json.load(open(S1_DIR / "w2b_550_policy_heat_buyside_factors/w2b_events_tracks.json", encoding="utf-8"))
        s1_ds = set(w2b_ev["track_a_day0_dates"])
        self.triggers["S1_EOD_ge60"] = np.isin(self.dates, list(s1_ds))

        self.a2_cand_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    def get_candidates(self, t: int, archetype: str) -> tuple[np.ndarray, np.ndarray]:
        if archetype in (
            "D_20cm_Oversold", "D_Tech20_AllYrs", "B_PrevMom_Wronged", "B_20cm_PrevMom",
            "B_Tech20_PrevMom_AllYrs", "B_Qual20_Mainline", "AB_Top50PM_x_PrevMom",
            "A2_Top50PM_20cm", "Sel6_Semi20_Qual", "E_Broker_Fintech", "R_Regime_Adaptive",
        ):
            return super().get_candidates(t, archetype)

        key = (t, archetype)
        cached = self.a2_cand_cache.get(key)
        if cached is not None:
            return cached

        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb

        fmv = np.nan_to_num(self.fmv[t], nan=0.0)
        amt20 = np.nan_to_num(self.amt20_yi[t], nan=0.0)
        dl = self.dl[t]
        tox = (self.reg_tox_90d[t] == 1) | (self.zt_150yi_trap_5d[t] == 1)
        p_neg = self.preann_neg[t] == 1
        liq = (
            self.buy_open[t]
            & self.is_non_bj
            & (~self.is_st[t])
            & (self.pit_u[t] == 0)
            & (dl >= 60)
            & (fmv >= 25.0)
            & (amt20 >= 1.0)
            & (~tox)
            & (~p_neg)
        )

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
        ocf = np.nan_to_num(self.ocf_ps_pit[t], nan=0.0)
        fhp = self.fund_hold_pct[t]
        pm_max4q = self.pm_max4q[t]
        zt_c = self.is_zt_close[t]

        # SW2 W0-3 & W0-1 lookup (including newly backfilled 3-layer inst lead!)
        sw2_id = np.clip(self.sw_l2[t], 0, len(self.sw2_names) - 1)
        has_sw = (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
        has_heat = (self.sw2_flash_avail[t] == 1)
        inst_pct = np.where(has_sw, np.nan_to_num(self.sw2_inst_pct[t, sw2_id], nan=0.5), 0.5)
        inst_l3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_lead3[t, sw2_id], nan=0.0), 0.0)
        inst_z3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_z3[t, sw2_id], nan=0.0), 0.0)
        ret_pct = np.where(has_sw, np.nan_to_num(self.sw2_ret_pct[t, sw2_id], nan=0.5), 0.5)
        gold20 = np.where(has_sw, self.sw2_gold_20d[t, sw2_id], 0.0)
        heat_z = np.where(has_sw, np.nan_to_num(self.sw2_heat_z60[t, sw2_id], nan=0.0), 0.0)
        main_z = np.where(has_sw, np.nan_to_num(self.sw2_main_z120[t, sw2_id], nan=0.0), 0.0)
        ind_srg = np.where(has_sw, np.nan_to_num(self.ind_rep_surge[t, sw2_id], nan=1.0), 1.0)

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

        br_c = self.br_cnt_60d[t]
        br_f = self.br_first_60d[t]
        br_u = self.br_up_60d[t]
        zt_e = self.zt_early_250[t]
        zt_mb = self.zt_max_board_250[t]
        cb_k = self.cb_kpl_first[t]
        cb_i = self.cb_ir_mention[t]
        cb_e = self.cb_emerg_biz[t]
        kpl_n = self.kpl_new_20d[t]
        pre_p = self.preann_pos[t]

        # Hygiene presets
        clean_soft = (roe > -5.0) | (ocf > 0.0) | (roe < -900.0)
        clean_strict = (roe > 0.0) & (ocf >= -0.2)
        low_crowd = fhp < 12.0

        # W0-3 lock using 3-layer inst lead + anti-retail
        if has_heat:
            w03_lock = ((inst_pct >= 0.65) | (inst_l3 >= 0.5) | (gold20 >= 1.0) | (main_z >= 0.5)) & (ret_pct < 0.85)
            w03_score = (
                0.20 * inst_pct + 0.08 * np.clip(inst_l3, -1.0, 3.0) + 0.06 * np.clip(inst_z3, -1.0, 3.0)
                + 0.08 * (gold20 >= 1.0).astype(float) + 0.08 * np.clip(main_z, -1.0, 3.0)
                + 0.05 * np.clip(heat_z, -1.0, 3.0) - 0.12 * np.maximum(ret_pct - 0.70, 0.0)
            )
        else:
            w03_lock = sw_top25
            w03_score = 0.20 * sw_top25.astype(float)

        if archetype == "D20_NoTox":
            m = liq & is_20_strict & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20)
            sc = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)

        elif archetype == "UA1_InstLead_Oversold20":
            m = liq & is_20_strict & clean_soft & low_crowd & w03_lock & ((dd60 <= -0.18) | (dd120 <= -0.26)) & (r1 >= 0.045) & (amt_spk >= 1.15)
            if not np.any(m):
                m = liq & is_20_strict & clean_soft & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.15)
            sc = 0.45 * (-dd120) + 0.35 * (-dd60) + 0.40 * r1 + 0.10 * np.minimum(amt_spk, 3.0) + w03_score

        elif archetype == "UA2_InstLead_PrevMom20":
            m = liq & is_20_or_cyb & clean_soft & low_crowd & w03_lock & ((mr40 >= 0.30) | (zt250 >= 2.0) | (zt_e >= 1.0)) & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.8)
            if not np.any(m):
                m = liq & is_20_or_cyb & clean_soft & ((mr40 >= 0.30) | (zt250 >= 2.0)) & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.035) & (amt_spk >= 1.10)
            sc = 0.40 * (-dd120) + 0.30 * np.minimum(mr40, 1.8) + 0.35 * r1 + 0.12 * np.minimum(amt_spk, 2.8) + w03_score

        elif archetype == "UA3_InstGold_PMNewFace20":
            pm_new = ((pm_max4q >= 1.0) & (pm_max4q <= 8.0)) | ((fhp >= 1.0) & (fhp < 12.0))
            m = liq & is_20_or_cyb & clean_strict & pm_new & (w03_lock | sw_top25) & ((dd60 <= -0.14) | (dd120 <= -0.20)) & (r1 >= 0.035) & (amt_spk >= 1.10)
            if not np.any(m):
                m = liq & is_20_or_cyb & clean_soft & ((dd60 <= -0.16) | (dd120 <= -0.22)) & (r1 >= 0.035)
            sc = 0.40 * (-dd120) + 0.30 * (-dd60) + 0.35 * r1 + 0.15 * (pm_max4q >= 1.0).astype(float) + w03_score

        elif archetype == "UB1_BrokerConcept_Mainline20":
            has_cat = (br_c >= 1.0) | (cb_k >= 1.0) | (cb_i >= 1.0) | (cb_e >= 1.0) | (kpl_n >= 1.0) | (pre_p >= 1) | (zt_e >= 1.0)
            if str(self.dates[t]) < "2021-03-01":
                has_cat = np.ones(self.N, dtype=bool)
            t0_sweet = (r1 >= 0.04) & (r1 <= 0.165) & (~zt_c) & (amt_spk >= 1.10) & (amt_spk <= 2.60) & (clv >= 0.55)
            m = liq & is_20_or_cyb & clean_soft & low_crowd & (w03_lock | (ind_srg >= 1.3)) & has_cat & ((dd60 <= -0.14) | (dd120 <= -0.22)) & t0_sweet
            if not np.any(m):
                m = liq & is_20_or_cyb & clean_soft & ((dd60 <= -0.16) | (dd120 <= -0.24)) & (r1 >= 0.04) & (amt_spk >= 1.10)
            cat_sc = 0.12 * (br_f >= 1.0) + 0.08 * (br_u >= 1.0) + 0.10 * (cb_k >= 1.0) + 0.08 * (cb_i >= 1.0) + 0.10 * (cb_e >= 1.0) + 0.08 * (pre_p >= 1) + 0.08 * np.minimum(zt_e, 3.0)
            sc = 0.42 * (-dd120) + 0.25 * (-dd60) + 0.35 * r1 + 0.10 * np.minimum(amt_spk, 2.5) + w03_score + cat_sc

        elif archetype == "UB2_ZTMicro_InstHeat20":
            # Focus on IS-proven alpha anchors: deep dd120/dd60 + ZT early seal gene + W0-3 inst/heat + low crowding
            m = liq & is_20_or_cyb & clean_soft & low_crowd & ((dd60 <= -0.18) | (dd120 <= -0.26)) & ((mr40 >= 0.25) | (zt_e >= 1.0) | (zt250 >= 2.0)) & (r1 >= 0.04) & (amt_spk >= 1.15) & (amt_spk <= 2.80)
            if not np.any(m):
                m = liq & is_20_or_cyb & clean_soft & ((dd60 <= -0.18) | (dd120 <= -0.26)) & (r1 >= 0.04)
            sc = (
                0.45 * (-dd120) + 0.30 * (-dd60) + 0.35 * r1
                + 0.16 * np.minimum(zt_e, 3.0) + 0.06 * np.minimum(zt_mb, 4.0)
                + 0.12 * np.minimum(amt_spk, 2.5) + w03_score
                + 0.08 * (cb_e >= 1.0).astype(float)
            )

        elif archetype == "UB3_CleanOversold_InstBoost20":
            # Direct upgrade over D_20cm_Oversold: keeps high coverage, cleans tox/severe-loss, boosts with W0-3 + W0-1/W0-2 + ZT micro + low crowd
            m = liq & is_20_strict & clean_soft & ((dd60 <= -0.18) | (dd120 <= -0.28)) & (r1 >= 0.045) & (amt_spk >= 1.15)
            sc = (
                0.40 * (-dd120) + 0.35 * (-dd60) + 0.40 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
                + w03_score
                + 0.10 * np.minimum(zt_e, 3.0)
                + 0.08 * (cb_k >= 1.0).astype(float)
                + 0.06 * (br_c >= 1.0).astype(float)
                + 0.06 * (low_crowd).astype(float)
            )

        elif archetype == "UB4_DynamicMainline_Qual20":
            # Clean replacement of W567A Sel6_Semi20_Qual: NO hardcoded semi sector, uses W0-3 + ROE>0 + no tox + rev>=10
            m = liq & is_20_or_cyb & clean_strict & (rvy >= 10.0) & (fmv >= 40.0) & (amt20 >= 1.5) & (w03_lock | (ind_srg >= 1.2) | sw_top25) & ((mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0)) & ((dd60 <= -0.15) | (dd120 <= -0.18)) & (r1 >= 0.035) & (amt_spk < 2.6)
            if not np.any(m):
                m = liq & is_20_or_cyb & clean_strict & (rvy >= 10.0) & ((dd60 <= -0.15) | (dd120 <= -0.18)) & (r1 >= 0.035)
            sc = (
                0.35 * (-dd120) + 0.30 * np.minimum(mr40, 1.8) + 0.35 * r1
                + 0.15 * np.minimum(np.maximum(rvy, 0.0) / 100.0, 1.0)
                + w03_score + 0.10 * (br_c >= 1.0).astype(float)
            )

        elif archetype == "UC_AllBoard_InstBrokerLeader":
            # Prioritizes 20cm but allows top 10cm leader if 20cm not available (handles 2016-2020 cleanly too)
            m = liq & clean_soft & low_crowd & ((dd60 <= -0.18) | (dd120 <= -0.25)) & ((mr40 >= 0.30) | (zt_e >= 1.0) | (zt250 >= 3.0)) & (r1 >= 0.04) & (amt_spk >= 1.15) & (amt_spk <= 2.8)
            if not np.any(m):
                m = liq & clean_soft & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.035)
            sc = (
                0.38 * (-dd120) + 0.30 * (-dd60) + 0.35 * r1 + 0.18 * is_20_strict.astype(float)
                + 0.12 * np.minimum(zt_e, 3.0) + w03_score + 0.08 * ((br_f >= 1.0) | (cb_k >= 1.0)).astype(float)
            )
        else:
            raise ValueError(f"Unknown A2 archetype: {archetype}")

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
        else:
            vals = sc[idx]
            ord_i = np.argsort(-vals, kind="mergesort")
            res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self.a2_cand_cache[key] = res
        return res


def simulate_a2(
    env: A2Env,
    trigger_name: str,
    archetype: str,
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_2",
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    exit_mode: str = "Fixed_10d",
    exit_params: dict | None = None,
    stage2_archetype: str | None = None,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
) -> dict:
    """
    Strictly causal daily-MTM T+1 simulator supporting all W567A exits PLUS
    Asymmetric Profit-Lock + Right-Tail Release (`AsymTail_*`) and `Trail_*`.
    """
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

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"

            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if hold_d >= H:
                    trig, reason = True, exit_mode

            elif exit_mode.startswith("Trail_"):
                tr_pct = float(ep.get("trail", 0.15))
                max_h = int(ep.get("max_hold", 45))
                min_d = int(ep.get("grace", 3))
                if hold_d >= min_d and c_t <= peak_c * (1.0 - tr_pct):
                    trig, reason = True, f"TRAIL_{int(tr_pct*100)}"
                elif hold_d >= max_h:
                    trig, reason = True, f"TRAIL_MAX_{max_h}d"

            elif exit_mode.startswith("AsymTail_"):
                # Base hold chk_day (e.g. 10d):
                #   - Before chk_day: optional catastrophic SL (default None / 0.99 to preserve Fixed_10d win rate!)
                #   - At chk_day: if ret_c >= promo_ret and above promo_ma (if set), PROMOTE to winner ride; else exit!
                #   - Once promoted: hard profit floor (`floor_ret` e.g. +5%/+8%) + trail (`trail` e.g. 15%) + optional MA20/heat fade + max_hold
                chk_d = int(ep.get("chk_day", 10))
                promo_ret = float(ep.get("promo_ret", 0.12))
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
                        if ret_c >= promo_ret and ma_ok:
                            p["promoted"] = True
                            p["below_ma_streak"] = 0
                        else:
                            trig, reason = True, f"ASYM_BASE_{chk_d}d"

                if p["promoted"] and not trig:
                    eff_trail = w_trail
                    if use_heat_tighten and env.sw2_flash_avail[t] == 1:
                        gid = int(env.sw_l2[t, j])
                        if 0 <= gid < len(env.sw2_names):
                            hz = float(env.sw2_heat_z60[t, gid])
                            if np.isfinite(hz) and hz < -0.3:
                                eff_trail = min(eff_trail, 0.10)
                    if ret_c <= floor_ret:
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
                    if peak_ret < 0.15:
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


def summarize_a2(env: A2Env, sim: dict) -> dict:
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
