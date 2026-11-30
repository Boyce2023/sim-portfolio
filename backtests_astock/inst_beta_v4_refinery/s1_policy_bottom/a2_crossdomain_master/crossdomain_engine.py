#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
crossdomain_engine.py
S1_A2_CrossDomain_Master: Cross-Domain Fusion & Wave 6 Exit & Ablation Engine.
Fuses:
  - A2_Wave2Burst base & W0-3 3-layer _t1 signals
  - W2C Top 40 steel factors (strictly 2021_plus_only, zero 2024+ EPS peek, mmap_mode='r')
  - Research Wave 6 Sniper Blow-Off Exit & Shakeout Hold Shield (_w6_cache, mmap_mode='r')
Supports parameterized ablation_mask for rigorous Leave-One-Out (`ablation_leave_one_out.csv`).
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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
W2C_CACHE = S1_DIR / "w2c_200_broker_concept_factors/_cache/w2c_top40_factors"
W2A_CACHE = S1_DIR / "_cache/w2a_top60_factors"
A2M_DIR = S1_DIR / "a2_crossdomain_master"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(W2_DIR))
from w567a_sim_engine import build_entry_schedule, compute_metrics
from wave2_burst_engine import Wave2Env

W2A_SELECTED_9 = [
    "d1_ix_mr40_x_dd40_x_dry",
    "d8_hist_rebound_x_dd120",
    "d6_ix_rzmre5_x_dd60",
    "d4_px_zt_gene_x_dd60",
    "d5_ix_rev_ps_scis_x_dd120",
    "d5_ix_peg_g1_x_dd120",
    "d5_ix_cl_yoy_x_dd60",
    "d2_ix_pm_x_light_x_dd120",
    "d2_ix_fund_satrim_x_dd120",
]

W2C_SELECTED_21 = [
    "d1_cold_breakout_x_20cm",
    "d1_cold_breakout_x_dd60",
    "d1_fc_surge_x_mr40",
    "d2_title_net_rev_x_dd60",
    "d2_br_no_miss_x_dd60",
    "d3_fc_lead_xq_lag_x_dd60",
    "d3_br_lead_sw2_ret_x_dd60",
    "d3_br_lead_x_xq_ice_x_20cm",
    "d3_br_surge_minus_xq_surge",
    "d3_clean_anti_150yi_x_prevldr",
    "d4_kpl_new_x_dd60",
    "d4_kpl_core30_x_dd60",
    "d4_kpl_hot_x_prevldr",
    "d4_ind_rep_x_stk_dd60",
    "d4_ind_rep_x_stk_prevldr",
    "d5_pol_wrongkill_x_cold_breakout",
    "d5_pol_low_kpl_core_prod30",
    "d5_pol_20cm_oversold_x_br_intact",
    "d2_fc_x_rev_pos",
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


class CrossDomainEnv(Wave2Env):
    """Extends Wave2Env with W2C Top steel matrices & Wave 6 exit arrays (all mmap_mode='r')."""

    def __init__(
        self,
        w567a_cache: Path,
        wave2_cache: Path,
        w6_cache: Path,
        w2c_cache: Path = W2C_CACHE,
        w2a_cache: Path = W2A_CACHE,
        cutoff_date: str | None = None,
    ):
        super().__init__(w567a_cache, wave2_cache, cutoff_date=cutoff_date)

        with open(w6_cache / "_w6_meta.json", encoding="utf-8") as f:
            w6m = json.load(f)
        w6_dates = np.array(w6m["dates_ev"], dtype="<U10")
        if cutoff_date is not None:
            w6_dates = w6_dates[w6_dates <= cutoff_date]
        assert np.array_equal(w6_dates, self.dates), "Date mismatch between Wave2 and W6 cache!"

        self.i21_ev = int(np.searchsorted(self.dates, "2021-01-04", side="left"))

        # Align column indices cleanly (handles 2024-12-31 truncated universe N=5585 < 5828!)
        with open(w2a_cache / "_meta.json", encoding="utf-8") as f:
            w2am = json.load(f)
        w2a_codes = w2am.get("codes") or [str(x)[:6] for x in w2am["tickers"]]
        w2a_cmap = {str(c): idx for idx, c in enumerate(w2a_codes)}
        self.w2a_col_idx = np.array([w2a_cmap[str(c)] for c in self.codes], dtype=np.int32)
        assert list(w2am["dates_ev"][: self.T]) == list(self.dates), "Date mismatch between Wave2 and W2A!"

        with open(w2c_cache / "_meta.json", encoding="utf-8") as f:
            w2cm = json.load(f)
        w2c_codes = w2cm.get("codes") or [str(x)[:6] for x in w2cm["tickers"]]
        w2c_cmap = {str(c): idx for idx, c in enumerate(w2c_codes)}
        self.w2c_col_idx = np.array([w2c_cmap[str(c)] for c in self.codes], dtype=np.int32)
        w2c_dates = w2cm.get("dates_ev") or w2cm.get("dates")
        assert list(w2c_dates[: self.T]) == list(self.dates), "Date mismatch between Wave2 and W2C!"

        w6_codes = [str(c) for c in np.load(SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/codes.npy")]
        w6_cmap = {str(c): idx for idx, c in enumerate(w6_codes)}
        self.w6_col_idx = np.array([w6_cmap[str(c)] for c in self.codes], dtype=np.int32)

        # Load W2A verified Top orthogonal steel matrices (full 10Y 2016-2026, read-only mmap)
        self.w2a: dict[str, np.ndarray] = {}
        for fn in W2A_SELECTED_9:
            fp = w2a_cache / f"{fn}.npy"
            if fp.exists():
                self.w2a[fn] = np.load(fp, mmap_mode="r")

        # Load W2C verified Top steel matrices (read-only mmap; truncation 0.0 verified)
        self.w2c: dict[str, np.ndarray] = {}
        for fn in W2C_SELECTED_21:
            fp = w2c_cache / f"{fn}.npy"
            if fp.exists():
                self.w2c[fn] = np.load(fp, mmap_mode="r")

        # Load Wave 6 microstructure / social / PM / fundamental / ZT arrays (read-only mmap)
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

        self.cd_cand_cache: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}

    def _w2a_arr(self, t: int, name: str, default: float = 0.0) -> np.ndarray:
        if name not in self.w2a:
            return np.full(self.N, default, dtype=np.float32)
        return np.nan_to_num(self.w2a[name][t, self.w2a_col_idx], nan=default)

    def _w2c_arr(self, t: int, name: str, default: float = 0.0) -> np.ndarray:
        if t < self.i21_ev or name not in self.w2c:
            return np.full(self.N, default, dtype=np.float32)
        return np.nan_to_num(self.w2c[name][t, self.w2c_col_idx], nan=default)

    def get_cd_candidates(
        self,
        t: int,
        archetype: str,
        abl_cfg: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Parameterized cross-domain candidate selector.
        Supports all Wave2Env archetypes plus W2C Cross-Domain architectures,
        with clean Leave-One-Out toggles in `abl_cfg`:
          - use_w03: bool (default True)
          - use_w2c_cold: bool (default True)  [cold-start / first-coverage]
          - use_w2c_kpl30: bool (default True) [low KPL concept + core_prod >= 30%]
          - use_w2c_scissor: bool (default True) [broker lead minus retail lag]
          - use_w2c_indtitle: bool (default True) [title beat/no-miss + ind rep surge]
          - use_w2c_anti150: bool (default True) [Wave4 150yi+ZT+Xueqiu hard mine]
          - use_w012_bonus: bool (default True) [Wave2 W0-1/W0-2 bonus]
          - w_cold, w_kpl30, w_scis, w_indt: optional scale floats
        """
        acfg = abl_cfg or {}
        if not acfg and archetype in (
            "D20_2yi_Base", "D20_NoTox_2yi", "D20_W03_Shield",
            "UA2_Relay_W03_T1", "UA2_Strict20_W03", "UA2_W03_HighBeta",
            "UA2_AllBoard_W03_T1", "UA3_Relay_W03_T1", "UX1_W2AC_AlphaCombo",
            "UX2_Purified_Burst20", "UX3_W03_StrictGate", "UB1_BrokerConcept_2yi",
            "UB3_CleanOversold_2yi",
        ):
            return self.get_candidates(t, archetype)

        abl_key = json.dumps(acfg, sort_keys=True) if acfg else ""
        key = (t, archetype, abl_key)
        cached = self.cd_cand_cache.get(key)
        if cached is not None:
            return cached

        use_w03 = bool(acfg.get("use_w03", True))
        use_cold = bool(acfg.get("use_w2c_cold", True))
        use_kpl30 = bool(acfg.get("use_w2c_kpl30", True))
        use_scis = bool(acfg.get("use_w2c_scissor", True))
        use_indt = bool(acfg.get("use_w2c_indtitle", True))
        use_anti150 = bool(acfg.get("use_w2c_anti150", True))
        use_w012 = bool(acfg.get("use_w012_bonus", True))
        use_w2a_drg = bool(acfg.get("use_w2a_dragon", True))
        use_w2a_mrg = bool(acfg.get("use_w2a_margin", True))
        use_w2a_fvl = bool(acfg.get("use_w2a_fundval", True))
        use_w2a_pmc = bool(acfg.get("use_w2a_pmchip", True))

        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb
        fmv = np.nan_to_num(self.fmv[t], nan=0.0)
        amt20 = np.nan_to_num(self.amt20_yi[t], nan=0.0)
        dl = self.dl[t]

        sw2_id = np.clip(self.sw_l2[t], 0, len(self.sw2_names) - 1)
        has_sw = (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
        has_heat = (self.sw2_flash_avail_t1[t] == 1)
        has_br_sw = (self.sw2_br_avail_t1[t] == 1)

        inst_l3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_lead3_t1[t, sw2_id], nan=0.0), 0.0)
        inst_z3 = np.where(has_sw, np.nan_to_num(self.sw2_inst_z3_t1[t, sw2_id], nan=0.0), 0.0)
        inst_pct = np.where(has_sw, np.nan_to_num(self.sw2_inst_pct_t1[t, sw2_id], nan=0.5), 0.5)
        ret_pct = np.where(has_sw, np.nan_to_num(self.sw2_ret_pct_t1[t, sw2_id], nan=0.5), 0.5)
        gold20 = np.where(has_sw, self.sw2_gold_20d_t1[t, sw2_id], 0.0)
        main_z = np.where(has_sw, np.nan_to_num(self.sw2_main_z120_t1[t, sw2_id], nan=0.0), 0.0)
        br_fc_sh = np.where(has_sw, np.nan_to_num(self.sw2_br_fc_sh_t1[t, sw2_id], nan=0.0), 0.0)
        br_z60 = np.where(has_sw, np.nan_to_num(self.sw2_br_z60_t1[t, sw2_id], nan=0.0), 0.0)

        sw2_r60 = np.where(has_sw, np.nan_to_num(self.sw2_ret60[t, sw2_id], nan=0.0), 0.0)
        ind_p95 = np.where(has_sw, self.ind_rep_p95[t, sw2_id], 0)

        ind_overheat = (ind_p95 == 1) & (sw2_r60 >= 0.25) & ((ret_pct >= 0.70) if has_heat else True)
        tox_core = (self.reg_tox_90d[t] == 1) | (self.zt_150yi_trap_5d[t] == 1) | ind_overheat
        p_neg = self.preann_neg[t] == 1
        br_down_veto = self.br_down_60d[t] >= 1.0
        xq_overheat = np.nan_to_num(self.xq_pct_20d[t], nan=0.5) >= 0.90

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
        dd60 = np.nan_to_num(self.dd60[t], nan=0.0)
        dd120 = np.nan_to_num(self.dd120[t], nan=0.0)
        mr40 = np.nan_to_num(self.mr40[t], nan=0.0)
        zt250 = np.nan_to_num(self.zt250[t], nan=0.0)
        amt_spk = np.nan_to_num(self.amt_spk[t], nan=1.0)
        rvy = np.nan_to_num(self.rev_yoy[t], nan=-999.0)
        roe = np.nan_to_num(self.roe_pit[t], nan=-999.0)
        ocf = np.nan_to_num(self.ocf_ps_pit[t], nan=-999.0)
        fhp = self.fund_hold_pct[t]
        pm_max4q = self.pm_max4q[t]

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
        zt_e = self.zt_early_250[t]
        kpl_n90 = self.kpl_new_90d[t]
        kpl_hn60 = self.kpl_hot_new_60d[t]
        kpl_180 = self.kpl_adds_180d[t]
        cb_ir = self.cb_ir_mention[t]
        cb_core = self.cb_core_prod_30[t] == 1
        pre_p = self.preann_pos[t]
        rzm_5d = np.nan_to_num(self.rzmre_5d_yi[t], nan=0.0)
        rz_ratio = rzm_5d / np.maximum(fmv, 10.0)

        not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))
        low_crowd = fhp < 12.0
        non_collector = (dl >= 180) & (kpl_180 < 3.0)
        cold_br = (br_p180 == 0.0) & (br_c60 >= 1.0) & (br_c60 <= 5.0)

        if use_w03:
            if has_heat:
                w03_lock = ((inst_l3 >= 0.15) | (inst_pct >= 0.60) | (gold20 >= 1.0) | (main_z >= 0.5)) & (ret_pct < 0.85)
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
                w03_score = 0.22 * sw_top25.astype(float) + (0.08 * np.clip(br_z60, -1.0, 3.0) if has_br_sw else 0.0)
        else:
            w03_lock = np.ones(self.N, dtype=bool)
            w03_score = np.zeros(self.N, dtype=np.float64)

        if use_w012:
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
        else:
            w012_bonus = np.zeros(self.N, dtype=np.float64)

        # W2C Steel Pillar Components (strictly 2021+, 0.0 pre-2021 for clean fallback)
        if t >= self.i21_ev:
            f_cold20 = self._w2c_arr(t, "d1_cold_breakout_x_20cm", 0.0)
            f_cold_dd = self._w2c_arr(t, "d1_cold_breakout_x_dd60", 0.0)
            f_fc_mr = self._w2c_arr(t, "d1_fc_surge_x_mr40", 0.0)
            f_kpl30 = self._w2c_arr(t, "d4_kpl_core30_x_dd60", 0.0)
            f_kpl_new = self._w2c_arr(t, "d4_kpl_new_x_dd60", 0.0)
            f_kpl_hot = self._w2c_arr(t, "d4_kpl_hot_x_prevldr", 0.0)
            f_scis_sw2 = self._w2c_arr(t, "d3_br_lead_sw2_ret_x_dd60", 0.0)
            f_scis_fc = self._w2c_arr(t, "d3_fc_lead_xq_lag_x_dd60", 0.0)
            f_scis_20 = self._w2c_arr(t, "d3_br_lead_x_xq_ice_x_20cm", 0.0)
            f_tnet = self._w2c_arr(t, "d2_title_net_rev_x_dd60", 0.0)
            f_ind_dd = self._w2c_arr(t, "d4_ind_rep_x_stk_dd60", 0.0)
            f_fc_rev = self._w2c_arr(t, "d2_fc_x_rev_pos", 0.0)
            f_anti150 = self._w2c_arr(t, "d3_clean_anti_150yi_x_prevldr", 0.5)

            # Bounded normalized steel sub-scores in [0, 1]
            # Cold breakout: raw > 0.25 means actual cold breakout triggered (vs 0.20*rk_dd60 base)
            cold_hit = (f_cold20 > 0.25) | (f_cold_dd > 0.25)
            sc_cold = (0.55 * np.clip(f_cold20, 0.0, 1.0) + 0.25 * cold_hit.astype(float) + 0.25 * np.clip(f_fc_mr, 0.0, 1.0)) if use_cold else np.zeros(self.N)

            # KPL first-add + core_prod >= 30%: f_kpl30 > 0.5 means gate HIT (range +1..+2 vs -1..0)
            kpl30_hit = f_kpl30 > 0.5
            kpl_new_hit = f_kpl_new > 0.25
            kpl_hot_hit = f_kpl_hot > 0.25
            sc_kpl30 = (0.45 * kpl30_hit.astype(float) + 0.25 * np.clip((f_kpl30 - 1.0) * kpl30_hit, 0.0, 1.0) + 0.25 * np.clip(f_kpl_new, 0.0, 1.0) + 0.20 * kpl_hot_hit.astype(float)) if use_kpl30 else np.zeros(self.N)

            # Broker-lead vs retail-lag scissor
            sc_scis = (0.45 * np.clip(f_scis_sw2, 0.0, 1.0) + 0.30 * np.clip(f_scis_fc, 0.0, 1.0) + 0.25 * np.clip(f_scis_20, 0.0, 1.0)) if use_scis else np.zeros(self.N)

            # Title beat/net-rev + SW2 industry report surge + FC*Rev
            sc_indt = (0.35 * np.clip(f_tnet, 0.0, 1.0) + 0.40 * np.clip(f_ind_dd, 0.0, 1.0) + 0.25 * np.clip(f_fc_rev, 0.0, 1.0)) if use_indt else np.zeros(self.N)

            # Anti-150yi+ZT+Xueqiu hard trap penalty
            anti150_pen = (0.60 * (f_anti150 < 0.0).astype(float)) if use_anti150 else np.zeros(self.N)
        else:
            cold_hit = np.zeros(self.N, dtype=bool)
            kpl30_hit = np.zeros(self.N, dtype=bool)
            kpl_new_hit = np.zeros(self.N, dtype=bool)
            sc_cold = sc_kpl30 = sc_scis = sc_indt = anti150_pen = np.zeros(self.N)

        w_cold = float(acfg.get("w_cold", 0.55))
        w_kpl30 = float(acfg.get("w_kpl30", 0.55))
        w_scis = float(acfg.get("w_scis", 0.45))
        w_indt = float(acfg.get("w_indt", 0.40))
        w2c_steel = w_cold * sc_cold + w_kpl30 * sc_kpl30 + w_scis * sc_scis + w_indt * sc_indt - anti150_pen

        # W2A Full-10Y Orthogonal Steel Pillar Components (all strictly 2016-2026 causal)
        a_drg = self._w2a_arr(t, "d1_ix_mr40_x_dd40_x_dry", 0.0)
        a_reb = self._w2a_arr(t, "d8_hist_rebound_x_dd120", 0.0)
        a_rz = self._w2a_arr(t, "d6_ix_rzmre5_x_dd60", 0.0)
        a_ztg = self._w2a_arr(t, "d4_px_zt_gene_x_dd60", 0.0)
        a_rps = self._w2a_arr(t, "d5_ix_rev_ps_scis_x_dd120", 0.0)
        a_peg = self._w2a_arr(t, "d5_ix_peg_g1_x_dd120", 0.0)
        a_cl = self._w2a_arr(t, "d5_ix_cl_yoy_x_dd60", 0.0)
        a_pml = self._w2a_arr(t, "d2_ix_pm_x_light_x_dd120", 0.0)
        a_ftrim = self._w2a_arr(t, "d2_ix_fund_satrim_x_dd120", 0.0)

        sc_w2a_drg = (0.60 * np.clip(a_drg, 0.0, 1.0) + 0.40 * np.clip(a_reb, 0.0, 1.0)) if use_w2a_drg else np.zeros(self.N)
        sc_w2a_mrg = (0.55 * np.clip(a_rz, 0.0, 1.0) + 0.45 * np.clip(a_ztg, 0.0, 1.0)) if use_w2a_mrg else np.zeros(self.N)
        sc_w2a_fvl = (0.50 * np.clip(a_rps, 0.0, 1.0) + 0.30 * np.clip(a_peg, 0.0, 1.0) + 0.20 * np.clip(a_cl, 0.0, 1.0)) if use_w2a_fvl else np.zeros(self.N)
        sc_w2a_pmc = (0.55 * np.clip(a_pml, 0.0, 1.0) + 0.45 * np.clip(a_ftrim, 0.0, 1.0)) if use_w2a_pmc else np.zeros(self.N)
        w2a_steel = 0.45 * sc_w2a_drg + 0.35 * sc_w2a_mrg + 0.50 * sc_w2a_fvl + 0.40 * sc_w2a_pmc

        # ================= ARCHETYPES =================
        if archetype == "CD4_Shield_Drg":
            # Calibrated 4-Domain Shield: D20_W03_Shield + gentle W2A Prior-Dragon/Rebound boost + W2C Scissor + Anti150 veto
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
            w_drg_s = float(acfg.get("w_drg", 0.25))
            w_sc_s = float(acfg.get("w_sc", 0.20))
            sc = (
                0.42 * (-dd60) + 0.25 * (-dd120) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
                + 0.60 * w03_score + 0.50 * w012_bonus
                + w_drg_s * sc_w2a_drg + w_sc_s * (sc_scis + sc_cold) - anti150_pen
            )

        elif archetype == "CD4_UX2_W2AC":
            # Calibrated 4-Domain Burst: CD_UX2_W2C_Burst20 + calibrated W2A Prior-Dragon + FundVal/Scissor
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse
                & ((dd60 <= -0.18) | (dd120 <= -0.25))
                & (r1 >= 0.04) & (amt_spk >= 1.15) & (amt_spk <= 3.0)
            )
            w_drg_b = float(acfg.get("w_drg", 0.30))
            w_fvl_b = float(acfg.get("w_fvl", 0.25))
            sc = (
                0.38 * (-dd120) + 0.32 * (-dd60) + 0.38 * r1
                + 0.22 * np.minimum(mr40, 1.8)
                + 0.12 * np.minimum(zt_e, 3.0)
                + 0.10 * np.minimum(amt_spk, 2.8)
                + 1.0 * w03_score + 0.9 * w012_bonus + 1.05 * w2c_steel
                + w_drg_b * sc_w2a_drg + w_fvl_b * sc_w2a_fvl
            )

        elif archetype == "CD4_Shield_2yi":
            # 4-Domain Shield Leg: D20_W03_Shield + W2A Full-10Y Steel + W2C 2021+ Steel
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
            sc = (
                0.35 * (-dd60) + 0.22 * (-dd120) + 0.40 * r1 + 0.10 * np.minimum(amt_spk, 3.0)
                + 0.55 * w03_score + 0.45 * w012_bonus + 0.85 * w2a_steel + 0.85 * w2c_steel
            )

        elif archetype == "CD4_TriSteel_Burst20":
            # 4-Domain Cross-Domain Burst20: Strict 20cm x W0-3 x W2A x W2C nonlinear interaction
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd
                & ((dd60 <= -0.16) | (dd120 <= -0.22))
                & (r1 >= 0.036) & (amt_spk >= 1.10) & (amt_spk <= 2.90)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.26)) & (r1 >= 0.038)
            syn4 = np.where(w03_score > 0.0, 0.30 * w03_score * (1.0 + w2a_steel + w2c_steel), 0.0)
            sc = (
                0.32 * (-dd120) + 0.25 * (-dd60) + 0.24 * np.minimum(mr40, 1.8) + 0.32 * r1
                + 0.95 * w03_score + 0.80 * w012_bonus + 1.10 * w2a_steel + 1.05 * w2c_steel + syn4
            )

        elif archetype == "CD4_UA3_W2AC_Steel":
            # Upgraded UA3_Relay + W2A (Dragon/Margin/FundVal/PMChip) + W2C (Cold/KPL30/Scissor)
            pm_new = ((pm_max4q >= 1.0) & (pm_max4q <= 8.0)) | ((fhp >= 1.0) & (fhp < 12.0))
            cat_u3 = pm_new | (kpl_hn60 >= 1.0) | (kpl_n90 >= 1.0) | (br_f60 >= 1.0) | (br_fc_sh >= 0.05) | cold_hit | kpl30_hit | (a_pml >= 0.25) | (a_rps >= 0.45)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_or_cyb & not_collapse & low_crowd & cat_u3
                & (w03_lock | sw_top25 | (br_f60 >= 1.0) | cold_hit | kpl30_hit | (a_drg >= 0.30))
                & ((mr40 >= 0.20) | (zt250 >= 1.0) | (zt_e >= 1.0) | (kpl_hn60 >= 1.0) | kpl30_hit | (a_ztg >= 0.40))
                & ((dd60 <= -0.14) | (dd120 <= -0.20))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.85)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_or_cyb & not_collapse & ((dd60 <= -0.16) | (dd120 <= -0.22)) & (r1 >= 0.035)
            sc = (
                0.30 * (-dd120) + 0.22 * np.minimum(mr40, 1.8) + 0.30 * r1
                + 0.14 * (pm_max4q >= 1.0).astype(float)
                + 1.05 * w03_score + 0.85 * w012_bonus + 1.05 * w2a_steel + 1.05 * w2c_steel
            )

        elif archetype == "CD4_DragonScissor_20cm":
            # Pure Wrong-Kill Dragon + Valuation/Order Scissor + Cold Coverage (20cm)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd
                & ((dd60 <= -0.15) | (dd120 <= -0.22))
                & (r1 >= 0.035) & (amt_spk >= 1.05) & (amt_spk <= 2.90)
                & ((a_drg >= 0.12) | (a_rps >= 0.25) | cold_hit | kpl30_hit | w03_lock)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.038)
            sc = (
                0.30 * (-dd120) + 0.28 * (-dd60) + 0.30 * r1
                + 0.90 * w03_score + 0.70 * w012_bonus + 1.30 * w2a_steel + 1.15 * w2c_steel
            )

        elif archetype == "CD_D20_W2C_Shield":
            # Shield leg: D20_W03_Shield + W2C Steel Ranking & Core30/ColdSoft Boost
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
            sc = 0.42 * (-dd60) + 0.25 * (-dd120) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0) + 0.60 * w03_score + 0.50 * w012_bonus + 0.85 * w2c_steel

        elif archetype == "CD_D20_W2C_TierGate":
            # Hard nonlinear priority tier: if >=1 candidate matches (cold_hit | kpl30_hit | kpl_new_hit) prioritize them, else clean D20_W03_Shield fallback
            m_base = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
            tier_hit = cold_hit | kpl30_hit | kpl_new_hit
            m = m_base
            sc = 0.42 * (-dd60) + 0.25 * (-dd120) + 0.45 * r1 + 0.60 * w03_score + 0.50 * w012_bonus + 0.85 * w2c_steel + 1.50 * tier_hit.astype(float)

        elif archetype == "CD_UA3_W2C_Steel":
            # Upgraded UA3_Relay_W03_T1 + W2C Cold/KPL30/Scissor/IndRep
            pm_new = ((pm_max4q >= 1.0) & (pm_max4q <= 8.0)) | ((fhp >= 1.0) & (fhp < 12.0))
            cat_u3 = pm_new | (kpl_hn60 >= 1.0) | (kpl_n90 >= 1.0) | (br_f60 >= 1.0) | (br_fc_sh >= 0.05) | cold_hit | kpl30_hit
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_or_cyb & not_collapse & low_crowd & cat_u3
                & (w03_lock | sw_top25 | (br_f60 >= 1.0) | cold_hit | kpl30_hit)
                & ((mr40 >= 0.20) | (zt250 >= 1.0) | (zt_e >= 1.0) | (kpl_hn60 >= 1.0) | kpl30_hit)
                & ((dd60 <= -0.14) | (dd120 <= -0.20))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_or_cyb & not_collapse & ((dd60 <= -0.16) | (dd120 <= -0.22)) & (r1 >= 0.035)
            sc = (
                0.38 * (-dd120) + 0.24 * np.minimum(mr40, 1.8) + 0.35 * r1
                + 0.14 * (pm_max4q >= 1.0).astype(float)
                + 1.15 * w03_score + 0.95 * w012_bonus + 1.10 * w2c_steel
            )

        elif archetype == "CD_UA2_Strict20_W2C":
            # Upgraded UA2_Strict20_W03 + W2C Steel
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd
                & (w03_lock | cold_hit | kpl30_hit)
                & ((mr40 >= 0.25) | (zt250 >= 2.0) | (zt_e >= 1.0) | kpl30_hit)
                & ((dd60 <= -0.15) | (dd120 <= -0.22))
                & (r1 >= 0.035) & (amt_spk >= 1.10) & (amt_spk < 2.80)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.26)) & (r1 >= 0.035) & (amt_spk >= 1.10)
            sc = 0.42 * (-dd120) + 0.30 * np.minimum(mr40, 1.8) + 0.35 * r1 + 0.12 * np.minimum(amt_spk, 2.8) + w03_score + w012_bonus + 1.05 * w2c_steel

        elif archetype == "CD_UX2_W2C_Burst20":
            # Upgraded UX2_Purified_Burst20 + W2C Steel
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
                + 1.0 * w03_score + 0.9 * w012_bonus + 1.05 * w2c_steel
            )

        elif archetype == "CD_TriPillar_Burst20":
            # Pure Cross-Domain Nonlinear Tri-Pillar (A2 Structure x W03 3Layer x W2C Steel)
            m = (
                liq_clean & (~br_down_veto) & (~xq_overheat)
                & is_20_strict & not_collapse & low_crowd
                & ((dd60 <= -0.16) | (dd120 <= -0.22))
                & (r1 >= 0.038) & (amt_spk >= 1.10) & (amt_spk <= 2.90)
            )
            if not np.any(m):
                m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.26)) & (r1 >= 0.04)
            # Nonlinear interaction: W03 positive * (1 + W2C steel)
            synergy = np.where(w03_score > 0.0, 0.35 * w03_score * (1.0 + w2c_steel), 0.0)
            sc = (
                0.40 * (-dd120) + 0.30 * (-dd60) + 0.28 * np.minimum(mr40, 1.8) + 0.36 * r1
                + 1.00 * w03_score + 0.85 * w012_bonus + 1.10 * w2c_steel + synergy
            )
        elif archetype == "D20_W03_Shield":
            m = liq_clean & (~br_down_veto) & is_20_strict & not_collapse & ((dd60 <= -0.19) | (dd120 <= -0.28)) & (r1 >= 0.042) & (amt_spk >= 1.15)
            sc = 0.42 * (-dd60) + 0.25 * (-dd120) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0) + 0.6 * w03_score + 0.5 * w012_bonus

        elif archetype == "UX2_Purified_Burst20":
            m = liq_clean & (~br_down_veto) & (~xq_overheat) & is_20_strict & not_collapse & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.04) & (amt_spk >= 1.15) & (amt_spk <= 3.0)
            sc = 0.38 * (-dd120) + 0.32 * (-dd60) + 0.38 * r1 + 0.22 * np.minimum(mr40, 1.8) + 0.12 * np.minimum(zt_e, 3.0) + 0.10 * np.minimum(amt_spk, 2.8) + w03_score + 0.9 * w012_bonus

        else:
            # Fallback to parent Wave2Env if unknown
            return self.get_candidates(t, archetype)

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
        else:
            vals = sc[idx]
            ord_i = np.argsort(-vals, kind="mergesort")
            res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self.cd_cand_cache[key] = res
        return res


def _eval_w6_signals(
    env: CrossDomainEnv, t: int, j: int, c_t: float, ret_c: float, hold_d: int, gid: int, w6_mode: str = "full"
) -> tuple[bool, bool, str]:
    """
    Strictly causal Wave 6 EOD T evaluation for T+1 open exit / washout shield.
    Returns (sniper_blowoff, washout_shield, sniper_reason).
    """
    jw = int(env.w6_col_idx[j])
    xq5 = int(env.w6_xq5[t, jw])
    gb_1v60 = float(env.w6_gb_1v60[t, jw])
    gb_euph = float(env.w6_gb_euph[t, jw])
    gb5 = int(env.w6_gb5[t, jw])
    turn = float(env.w6_turn[t, jw])
    amt_r = float(np.nan_to_num(env.w6_amt_rat[t, jw], nan=1.0))
    ret60 = float(np.nan_to_num(env.w6_ret60[t, jw], nan=0.0))
    ret10 = float(np.nan_to_num(env.w6_ret10[t, jw], nan=0.0))
    ret30 = float(np.nan_to_num(env.w6_ret30[t, jw], nan=0.0))
    r1 = float(np.nan_to_num(env.ret_1d[t, j], nan=0.0))
    ush = float(np.nan_to_num(env.w6_ush[t, jw], nan=0.0))
    clv = float(np.nan_to_num(env.clv[t, j], nan=0.5))
    pm_n = int(env.w6_pm_n[t, jw])
    pm_chg = float(env.w6_pm_chg[t, jw])
    gm_qoq = float(env.w6_gm_qoq[t, jw])
    cl_qoq = float(env.w6_cl_qoq[t, jw])
    obc = int(env.w6_obc[t, jw])
    late14 = int(env.w6_late[t, jw])

    ma10 = float(env.ma10[t, j])
    ma20 = float(env.ma20[t, j])
    above_ma10 = (not np.isfinite(ma10)) or (c_t >= ma10)
    above_ma20 = (not np.isfinite(ma20)) or (c_t >= ma20)
    below_ma10 = np.isfinite(ma10) and (c_t < ma10)

    inst_l3 = 0.0
    if env.sw2_flash_avail_t1[t] == 1 and 0 <= gid < len(env.sw2_names):
        v_l3 = float(env.sw2_inst_lead3_t1[t, gid])
        if np.isfinite(v_l3):
            inst_l3 = v_l3

    # Washout Hold Shield (EX_D4_07 / EX_D6_03): quiet volume, above MA20, silent social, no PM/fundamental crack
    pm_cut = (pm_n >= 1) and (pm_chg < -1.0)
    fund_crack = (np.isfinite(gm_qoq) and gm_qoq < -0.015) or (np.isfinite(cl_qoq) and cl_qoq < -0.10)
    quiet_tape = (amt_r <= 0.85) or (turn < 0.06)
    social_silent = (xq5 == 0) and (gb_1v60 < 2.5) and not (gb5 >= 3 and gb_euph >= 0.25)
    shield_ok = above_ma20 and quiet_tape and social_silent and (not pm_cut) and (not fund_crack) and (inst_l3 > -1.0)

    # Sniper Blow-Off Signals (high-precision Wave 6 triggers)
    xq_climax = (xq5 >= 2) and ((amt_r >= 2.0) or (r1 <= -0.02) or (ush >= 0.03) or (turn >= 0.10) or (clv <= 0.35))
    gb_euph_top = (gb5 >= 3) and (gb_euph >= 0.25) and ((r1 <= -0.02) or (turn >= 0.10) or below_ma10)
    climax_dump = (ret60 >= 1.20 or ret_c >= 0.50) and (amt_r >= 2.5) and (r1 <= -0.04)
    zt_trap_top = (obc == 1 and amt_r >= 2.5 and (ret_c >= 0.25 or ret60 >= 0.80)) or (late14 == 1 and ret_c >= 0.35)
    pm_fund_break = (pm_cut and below_ma10) or (fund_crack and below_ma10 and turn >= 0.08)
    anom_heat = (ret10 >= 0.70 or ret30 >= 1.50) and (clv <= 0.40 or r1 <= -0.02) and (turn >= 0.10)

    # Multi-Pillar 6 Score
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
    elif climax_dump:
        sniper_reason = "W6_CLIMAX_DUMP"
    elif zt_trap_top:
        sniper_reason = "W6_ZT_EXHAUST"
    elif w6_mode != "strict":
        if gb_euph_top:
            sniper_reason = "W6_GB_EUPH"
        elif pm_fund_break:
            sniper_reason = "W6_PM_FUND_BRK"
        elif anom_heat:
            sniper_reason = "W6_ANOM_COOL"
        elif mp_score >= 3:
            sniper_reason = "W6_MP3_BLOWOFF"
        elif mp_score >= 2 and (turn >= 0.10 or r1 <= -0.03 or below_ma10):
            sniper_reason = "W6_MP2_TAPE"

    return bool(sniper_reason), bool(shield_ok), sniper_reason


def simulate_crossdomain(
    env: CrossDomainEnv,
    trigger_name: str,
    archetype: str,
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_2",
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    exit_mode: str = "AsymTail_D10_P15_F8_T15",
    exit_params: dict | None = None,
    stage2_archetype: str | None = None,
    abl_cfg: dict | None = None,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    use_ind_overheat_exit: bool = True,
) -> dict:
    """
    Strictly causal daily-MTM T+1 simulator supporting Cross-Domain selection,
    abl_cfg Leave-One-Out switches, and Research Wave 6 Sniper/Shield exit upgrades.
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

                cand_cols, _ = env.get_cd_candidates(t - 1, use_arch, abl_cfg=abl_cfg)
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

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1
            c_t = float(adj_c[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            trig = False
            reason = ""

            gid = int(env.sw_l2[t, j])
            sec_overheat = False
            if use_ind_overheat_exit and 0 <= gid < len(env.sw2_names):
                if env.ind_rep_p95[t, gid] == 1 and float(env.sw2_ret60[t, gid]) >= 0.25:
                    if env.sw2_flash_avail_t1[t] == 0 or float(np.nan_to_num(env.sw2_ret_pct_t1[t, gid], nan=0.0)) >= 0.70:
                        sec_overheat = True

            w6_sniper_hit = False
            w6_shield_hit = False
            w6_sniper_rsn = ""
            if use_w6_sniper or use_w6_shield:
                w6_sniper_hit, w6_shield_hit, w6_sniper_rsn = _eval_w6_signals(env, t, j, c_t, ret_c, hold_d, gid, w6_mode=w6_mode)

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"

            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if use_w6_sniper and ret_c >= w6_sniper_min_ret and w6_sniper_hit:
                    trig, reason = True, w6_sniper_rsn
                elif hold_d >= H:
                    if use_w6_shield and ret_c >= 0.08 and w6_shield_hit and hold_d < H + 5:
                        pass  # Shield quiet washout near Fixed_Hd
                    else:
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
                            # Soft washout grace: promote if holding MA20 with quiet volume & zero retail buzz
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
