#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w567a_sim_engine.py
Strictly causal daily-MTM A-share T+1 portfolio simulator for InstBeta V4 Strategy 2 (S2_SubBetaRotation).
Integrates:
  - W1B 4-state regime classifier (`STATE_1_UNIPOLAR_MAINLINE`, `STATE_2_FAST_ROTATION`,
    `STATE_3_TECH_EARLY_BREAK_DEFENSE`, `STATE_4_BEAR_FREEZE_CASH` + `tmt_oversold_rebound_gate_t1`)
  - W1A de-SOE / 3-layer info footprint SW2 sector ranking & `ind_rep_crowding_escape_alarm`
  - W2A Top-60 Steel Factor composites (Unipolar, FastRot, Defense, TMT-Rebound)
  - Research Wave 6 Sniper Blow-Off Exit + Shrunk-Vol MA10/MA20 Washout Hold Shield
  - 7 Exit Engines & 4-State Differentiated Holding Periods
  - Exact K-line open-to-open reconciliation matching `s2_final_redteam_gatekeeper.py`
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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
S1_W6_CACHE = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_crossdomain_master/_w6_cache"
W3_NAMES = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
S2_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation"
OUT_DIR = S2_ROOT / "w567a_entry_exit_hold_grid"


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


class S2MktEnv:
    """Memory-mapped read-only environment for S2 W567A simulation."""

    def __init__(self, cache_dir: Path, w6_cache_dir: Path = S1_W6_CACHE, cutoff_date: str | None = None):
        meta = json.loads((cache_dir / "_meta.json").read_text(encoding="utf-8"))
        self.dates = np.array(meta["dates_ev"], dtype="<U10")
        self.T = len(self.dates)
        self.N = int(meta["N"])
        self.codes = np.array(meta["codes"], dtype="<U6")
        self.tickers = np.array(meta["tickers"], dtype="<U12")
        self.bt = np.array(meta["bt"], dtype=np.int8)
        self.sw1_names = meta["sw1_names"]
        self.sw2_names = meta["sw2_names"]
        self.n_sw2 = len(self.sw2_names)
        self.w1a_feat = {nm: i for i, nm in enumerate(meta["w1a_feat_names"])}
        self.cutoff_date = cutoff_date

        self.names_map = json.loads(W3_NAMES.read_text(encoding="utf-8")) if W3_NAMES.exists() else {}

        # Core S2 cache arrays (mmap read-only)
        self.adj_open = np.load(cache_dir / "adj_open.npy", mmap_mode="r")
        self.adj_c_ff = np.load(cache_dir / "adj_c_ff.npy", mmap_mode="r")
        self.ret_1d = np.load(cache_dir / "ret_1d.npy", mmap_mode="r")
        self.r5 = np.load(cache_dir / "r5.npy", mmap_mode="r")
        self.r20 = np.load(cache_dir / "r20.npy", mmap_mode="r")
        self.ma5 = np.load(cache_dir / "ma5.npy", mmap_mode="r")
        self.ma10 = np.load(cache_dir / "ma10.npy", mmap_mode="r")
        self.ma20 = np.load(cache_dir / "ma20.npy", mmap_mode="r")
        self.ma30 = np.load(cache_dir / "ma30.npy", mmap_mode="r")
        self.amt20_yi = np.load(cache_dir / "amt20_yi.npy", mmap_mode="r")
        self.amt_5v60 = np.load(cache_dir / "amt_5v60.npy", mmap_mode="r")
        self.fmv = np.load(cache_dir / "float_mv_yi.npy", mmap_mode="r")
        self.pe = np.load(cache_dir / "peTTM_pit.npy", mmap_mode="r")
        self.buy_open_t = np.load(cache_dir / "buy_open_t.npy", mmap_mode="r")
        self.sell_open = np.load(cache_dir / "sellable_open.npy", mmap_mode="r")
        self.trad_sig = np.load(cache_dir / "trad_sig.npy", mmap_mode="r")
        self.ab20 = np.load(cache_dir / "ab20.npy", mmap_mode="r")
        self.ab60 = np.load(cache_dir / "ab60.npy", mmap_mode="r")
        self.sw_l1 = np.load(cache_dir / "sw_l1.npy", mmap_mode="r")
        self.sw_l2 = np.load(cache_dir / "sw_l2.npy", mmap_mode="r")
        self.last_idx = np.load(cache_dir / "last_trade_idx.npy")

        self.sw2_idx = np.load(cache_dir / "sw2_idx.npy")
        self.sw2_ma10 = np.load(cache_dir / "sw2_ma10.npy")
        self.sw2_ma20 = np.load(cache_dir / "sw2_ma20.npy")
        self.sw2_ab20 = np.load(cache_dir / "sw2_ab20.npy")

        # W2A Top-60 composite scores (mmap read-only)
        self.w2a_unip = np.load(cache_dir / "w2a_unip_score.npy", mmap_mode="r")
        self.w2a_unip_mid = np.load(cache_dir / "w2a_unip_mid_score.npy", mmap_mode="r")
        self.w2a_unip_v2 = np.load(cache_dir / "w2a_unip_v2_score.npy", mmap_mode="r")
        self.w2a_fast = np.load(cache_dir / "w2a_fast_score.npy", mmap_mode="r")
        self.w2a_fast_v2 = np.load(cache_dir / "w2a_fast_v2_score.npy", mmap_mode="r")
        self.w2a_def = np.load(cache_dir / "w2a_def_score.npy", mmap_mode="r")
        self.w2a_reb = np.load(cache_dir / "w2a_reb_score.npy", mmap_mode="r")

        # W1A SW2 cube (small: ~3 MB)
        self.w1a_cube = np.load(cache_dir / "w1a_sw2_cube.npy")

        # W1B 4-state regime aligned table
        w1b = pd.read_parquet(cache_dir / "w1b_regime_aligned.parquet")
        assert np.array_equal(w1b["date"].to_numpy(str), self.dates)
        self.w1b = w1b
        self.states_t1 = w1b["s2_state_t1"].to_numpy(str)
        self.s3_sub_t1 = w1b["s3_def_target_t1"].to_numpy(str)
        self.tmt_ov_t1 = w1b["tmt_oversold_rebound_gate_t1"].fillna(0).to_numpy(np.int8)
        self.tmt_ret1_t1 = w1b["tmt_ret1_t1"].fillna(0.0).to_numpy(np.float64)
        self.tmt_ret20_eod = w1b["tmt_ret20"].fillna(0.0).to_numpy(np.float64)
        self.csi300_open = w1b["csi300_open"].to_numpy(np.float64)
        self.csi300_close = w1b["csi300_close"].to_numpy(np.float64)

        # Wave 6 Sniper & Shield mmap arrays
        w6m = json.loads((w6_cache_dir / "_w6_meta.json").read_text(encoding="utf-8"))
        w6_dates = np.array(w6m["dates_ev"], dtype="<U10")
        if cutoff_date is not None:
            w6_dates = w6_dates[w6_dates <= cutoff_date]
        assert np.array_equal(w6_dates, self.dates), "W6 date mismatch!"
        self.w6_turn = np.load(w6_cache_dir / "turn.npy", mmap_mode="r")
        self.w6_amt_rat = np.load(w6_cache_dir / "amt_ratio_20d.npy", mmap_mode="r")
        self.w6_atr20 = np.load(w6_cache_dir / "atr20.npy", mmap_mode="r")
        self.w6_hi20 = np.load(w6_cache_dir / "hi20.npy", mmap_mode="r")
        self.w6_ush = np.load(w6_cache_dir / "upper_shadow_pct.npy", mmap_mode="r")
        self.w6_ret10 = np.load(w6_cache_dir / "ret_10d.npy", mmap_mode="r")
        self.w6_ret30 = np.load(w6_cache_dir / "ret_30d.npy", mmap_mode="r")
        self.w6_ret60 = np.load(w6_cache_dir / "ret_60d.npy", mmap_mode="r")
        self.w6_pm_n = np.load(w6_cache_dir / "pm_n_hold.npy", mmap_mode="r")
        self.w6_pm_chg = np.load(w6_cache_dir / "pm_weight_chg_pp.npy", mmap_mode="r")
        self.w6_gm_qoq = np.load(w6_cache_dir / "gm_q_qoq.npy", mmap_mode="r")
        self.w6_cl_qoq = np.load(w6_cache_dir / "contract_liab_qoq_pit.npy", mmap_mode="r")
        self.w6_obc = np.load(w6_cache_dir / "open_board_count.npy", mmap_mode="r")
        self.w6_late = np.load(w6_cache_dir / "late_seal_1400.npy", mmap_mode="r")
        self.w6_xq5 = np.load(w6_cache_dir / "xq_cnt_5d.npy", mmap_mode="r")
        self.w6_gb5 = np.load(w6_cache_dir / "gb_cnt_5d.npy", mmap_mode="r")
        self.w6_gb_euph = np.load(w6_cache_dir / "gb_euph_ratio_5d.npy", mmap_mode="r")
        self.w6_gb_1v60 = np.load(w6_cache_dir / "gb_surge_1v60.npy", mmap_mode="r")

        # Sector ID lookup sets
        self.m1 = {k: i for i, k in enumerate(self.sw1_names)}
        self.m2 = {k: i for i, k in enumerate(self.sw2_names)}
        self.sw1_tmt_ids = np.array([self.m1[x] for x in ("电子", "通信", "计算机", "传媒") if x in self.m1], dtype=np.int16)
        self.sw1_pharma_id = self.m1.get("医药生物", -1)
        self.sw1_cons_ids = np.array([self.m1[x] for x in ("食品饮料", "家用电器") if x in self.m1], dtype=np.int16)
        self.sw1_div_ids = np.array([self.m1[x] for x in ("银行", "煤炭", "公用事业", "石油石化") if x in self.m1], dtype=np.int16)
        self.tmt_sw1_bool = np.array([nm in {"电子", "通信", "计算机", "传媒"} for nm in self.sw1_names], dtype=bool)

        self.cand_cache: dict[tuple, np.ndarray] = {}

    def _w1a(self, t: int, col: str) -> np.ndarray:
        return self.w1a_cube[self.w1a_feat[col], t]

    def _rank_sw2_vec(self, vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
        out = np.full(len(vals), np.nan, dtype=np.float64)
        ok = valid & np.isfinite(vals)
        n = int(np.sum(ok))
        if n >= 5:
            out[ok] = rankdata(vals[ok], method="average") / float(n)
        return out

    def get_candidates(
        self,
        t_sig: int,
        mode: str,
        selector: str = "W1A_W2A",
        dip_gate: str = "Mild",
        top_sw2_k: int = 8,
    ) -> np.ndarray:
        """
        Strictly EOD `t_sig` sector + stock candidate ranking (returns sorted stock indices `j`).
        Note: `buy_open_t[t_sig + 1]` is checked in the open loop so `trad_sig[t_sig]` stays 100% causal.
        """
        key = (t_sig, mode, selector, dip_gate, top_sw2_k)
        c_hit = self.cand_cache.get(key)
        if c_hit is not None:
            return c_hit

        cands = np.flatnonzero(self.trad_sig[t_sig])
        if len(cands) < 5:
            res = np.empty(0, dtype=np.int32)
            self.cand_cache[key] = res
            return res

        fmv = np.nan_to_num(self.fmv[t_sig, cands], nan=0.0)
        pe = np.nan_to_num(self.pe[t_sig, cands], nan=-1.0)
        r5 = np.nan_to_num(self.r5[t_sig, cands], nan=0.0)
        r20 = np.nan_to_num(self.r20[t_sig, cands], nan=0.0)
        a5v60 = np.nan_to_num(self.amt_5v60[t_sig, cands], nan=1.0)
        ab20 = self.ab20[t_sig, cands]
        ab60 = self.ab60[t_sig, cands]
        sw1 = self.sw_l1[t_sig, cands]
        sw2 = self.sw_l2[t_sig, cands]

        # Anti-chasing low-dip entry microstructure gate
        if dip_gate == "NoGate":
            dip_ok = np.ones(len(cands), dtype=bool)
        elif dip_gate == "Mild":
            dip_ok = (r20 <= 0.15) & (r5 <= 0.04) & (a5v60 <= 2.40) & ab20
        elif dip_gate == "Strict_Dip":
            dip_ok = (r20 <= 0.12) & (r5 <= 0.03) & (a5v60 <= 2.00) & ab20
        elif dip_gate == "Pullback_MA":
            dip_ok = (r20 <= 0.15) & (r5 <= 0.02) & (a5v60 <= 1.80) & ab20
        elif dip_gate == "W1B_Exact":
            dip_ok = (r20 <= 0.12) & (r5 <= 0.03) & ab20
        else:
            raise ValueError(f"Unknown dip_gate: {dip_gate}")

        # W1A SW2 eligibility & blocking of `ind_rep_crowding_escape_alarm` (OOS -9.69% crash alarm!)
        n_liq = np.nan_to_num(self._w1a(t_sig, "n_stocks_amt20_ge2y"), nan=0.0)
        esc_alm = np.nan_to_num(self._w1a(t_sig, "ind_rep_crowding_escape_alarm"), nan=0.0) >= 1.0
        ew20 = self._w1a(t_sig, "ex_top3_ew_ret_20d")
        ew5 = self._w1a(t_sig, "ex_top3_ew_ret_5d")
        des20 = self._w1a(t_sig, "desoe_strength_20d")
        des5 = self._w1a(t_sig, "desoe_strength_5d")
        ma20_p = self._w1a(t_sig, "pct_above_ma20")
        ma20_chg5 = self._w1a(t_sig, "pct_above_ma20_chg5d")
        surge5v60 = self._w1a(t_sig, "ind_amt_share_surge_5v60")
        mv_yi = self._w1a(t_sig, "ind_total_mv_yi")
        fl120 = self._w1a(t_sig, "flash_share_120d")
        ovn = self._w1a(t_sig, "overnight_share")
        br_fc = self._w1a(t_sig, "broker_first_cov_share")
        inst_l3 = self._w1a(t_sig, "inst_lead_minus_retail_lag_3layer")
        gold = np.nan_to_num(self._w1a(t_sig, "early_inst_golden_flag"), nan=0.0)
        ret_pct = np.nan_to_num(self._w1a(t_sig, "retail_lag_pct_rank"), nan=0.5)

        sw2_elig = (n_liq >= 3.0) & (~esc_alm) & np.isfinite(ew20)
        sw2_elig[self.n_sw2 - 1] = False  # exclude '未知' if at tail

        if mode == "UNIP_CORE":
            if selector == "W1B_Naive":
                ok_s = np.flatnonzero(sw2_elig & (ew20 >= 0.0) & (ew20 <= 0.15))
                if len(ok_s) < 3:
                    ok_s = np.flatnonzero(sw2_elig)
                top_s = ok_s[np.argsort(-ew20[ok_s])[:10]]
                m_stk = np.isin(sw2, top_s) & (fmv <= 1500.0) & (pe > 0) & (pe < 60.0) & dip_ok
                sel = cands[m_stk]
                res = sel[np.argsort(-fmv[m_stk])].astype(np.int32)
            elif selector == "W1A_W2A_Orig":
                ok_sw = sw2_elig & (ew20 >= -0.02) & (ew20 <= 0.25)
                if np.sum(ok_sw) < 5:
                    ok_sw = sw2_elig
                sc_sw = (
                    0.35 * np.nan_to_num(self._rank_sw2_vec(des20, ok_sw), nan=0.0)
                    + 0.20 * np.nan_to_num(self._rank_sw2_vec(ma20_chg5, ok_sw), nan=0.5)
                    + 0.15 * np.nan_to_num(self._rank_sw2_vec(mv_yi, ok_sw), nan=0.5)
                    - 0.20 * np.nan_to_num(self._rank_sw2_vec(surge5v60, ok_sw), nan=0.5)
                )
                if np.any(np.isfinite(fl120) & ok_sw):
                    sc_sw += 0.25 * np.nan_to_num(self._rank_sw2_vec(fl120, ok_sw), nan=0.0)
                if np.any(np.isfinite(inst_l3) & ok_sw):
                    sc_sw += 0.25 * np.nan_to_num(self._rank_sw2_vec(inst_l3, ok_sw), nan=0.5) + 0.15 * np.nan_to_num(self._rank_sw2_vec(br_fc, ok_sw), nan=0.5)
                ok_idx = np.flatnonzero(ok_sw)
                top_s = ok_idx[np.argsort(-sc_sw[ok_idx])[:top_sw2_k]]
                w2a_sc = np.nan_to_num(self.w2a_unip[t_sig, cands], nan=0.0)
                m_stk = np.isin(sw2, top_s) & (fmv <= 2500.0) & ((pe > 0) & (pe < 80.0)) & dip_ok
                if not np.any(m_stk):
                    m_stk = np.isin(sw2, top_s) & dip_ok
                sel = cands[m_stk]
                res = sel[np.argsort(-w2a_sc[m_stk], kind="mergesort")].astype(np.int32)
            else:
                # IS-verified W1A Unipolar Breadth+Info SW2 + W2A Top-60 Unipolar V2 composite
                ok_sw = sw2_elig & (ew20 >= -0.02) & (ew20 <= 0.20)
                if np.sum(ok_sw) < 5:
                    ok_sw = sw2_elig
                sc_sw = (
                    0.45 * np.nan_to_num(self._rank_sw2_vec(ew20, ok_sw), nan=0.0)
                    + 0.30 * np.nan_to_num(self._rank_sw2_vec(ma20_p, ok_sw), nan=0.5)
                    + 0.25 * np.nan_to_num(self._rank_sw2_vec(ma20_chg5, ok_sw), nan=0.5)
                )
                if np.any(np.isfinite(inst_l3) & ok_sw):
                    sc_sw += (
                        0.20 * np.nan_to_num(self._rank_sw2_vec(inst_l3, ok_sw), nan=0.5)
                        - 0.10 * np.maximum(ret_pct - 0.75, 0.0)
                    )
                ok_idx = np.flatnonzero(ok_sw)
                top_s = ok_idx[np.argsort(-sc_sw[ok_idx])[:top_sw2_k]]

                w2a_mat = self.w2a_unip_mid if selector == "W1A_W2A_Mid" else self.w2a_unip_v2
                w2a_sc = np.nan_to_num(w2a_mat[t_sig, cands], nan=0.0)
                cap_ok = (fmv <= 800.0) if selector == "W1A_W2A_Mid" else (fmv <= 1500.0)
                m_stk = np.isin(sw2, top_s) & cap_ok & ((pe > 0) & (pe < 80.0)) & dip_ok
                if not np.any(m_stk):
                    m_stk = np.isin(sw2, top_s) & dip_ok
                sel = cands[m_stk]
                sc_sel = w2a_sc[m_stk]
                res = sel[np.argsort(-sc_sel, kind="mergesort")].astype(np.int32)

        elif mode == "FAST_TURN":
            if selector == "W1B_Naive":
                ok_s = np.flatnonzero(sw2_elig & (ew20 < 0.05) & (ew5 > 0.0))
                if len(ok_s) < 3:
                    ok_s = np.flatnonzero(sw2_elig)
                top_s = ok_s[np.argsort(-ew5[ok_s])[:10]]
                m_stk = np.isin(sw2, top_s) & (pe > 0) & (pe < 60.0) & ab20 & (r20 < 0.10) & (r5 <= 0.05)
                sel = cands[m_stk]
                res = sel[np.argsort(-fmv[m_stk])].astype(np.int32)
            elif selector == "W1A_W2A_Orig":
                rk_s560 = self._rank_sw2_vec(surge5v60, sw2_elig)
                ok_sw = sw2_elig & (ew20 <= 0.15) & (ew5 > -0.02) & (np.nan_to_num(rk_s560, nan=0.5) < 0.85)
                if np.sum(ok_sw) < 5:
                    ok_sw = sw2_elig & (ew20 <= 0.18)
                sc_sw = (
                    0.35 * np.nan_to_num(self._rank_sw2_vec(des5, ok_sw), nan=0.0)
                    + 0.25 * np.nan_to_num(self._rank_sw2_vec(ma20_chg5, ok_sw), nan=0.5)
                    - 0.20 * np.nan_to_num(self._rank_sw2_vec(ew20, ok_sw), nan=0.5)
                )
                ok_idx = np.flatnonzero(ok_sw)
                top_s = ok_idx[np.argsort(-sc_sw[ok_idx])[:top_sw2_k]]
                w2a_sc = np.nan_to_num(self.w2a_fast[t_sig, cands], nan=0.0)
                m_stk = np.isin(sw2, top_s) & (fmv <= 2500.0) & ((pe > 0) & (pe < 80.0)) & dip_ok
                if not np.any(m_stk):
                    m_stk = np.isin(sw2, top_s) & dip_ok
                sel = cands[m_stk]
                res = sel[np.argsort(-w2a_sc[m_stk], kind="mergesort")].astype(np.int32)
            else:
                # IS-verified Fast Rotation: cooled 20d (<6%), turning 5d (>0%), breadth + broker first-cov + W2A Fast V2
                ok_sw = sw2_elig & np.isfinite(ew5) & (ew20 < 0.06) & (ew5 > 0.0)
                if np.sum(ok_sw) < 5:
                    ok_sw = sw2_elig & np.isfinite(ew5) & (ew20 < 0.10)
                if np.sum(ok_sw) < 3:
                    ok_sw = sw2_elig
                sc_sw = (
                    0.40 * np.nan_to_num(self._rank_sw2_vec(ew5, ok_sw), nan=0.0)
                    + 0.35 * np.nan_to_num(self._rank_sw2_vec(ma20_chg5, ok_sw), nan=0.5)
                    + 0.25 * np.nan_to_num(self._rank_sw2_vec(ma20_p, ok_sw), nan=0.5)
                )
                if np.any(np.isfinite(br_fc) & ok_sw):
                    sc_sw += 0.25 * np.nan_to_num(self._rank_sw2_vec(br_fc, ok_sw), nan=0.5)
                ok_idx = np.flatnonzero(ok_sw)
                top_s = ok_idx[np.argsort(-sc_sw[ok_idx])[:top_sw2_k]]

                w2a_sc = np.nan_to_num(self.w2a_fast_v2[t_sig, cands], nan=0.0)
                cap_ok = (fmv <= 800.0) if selector == "W1A_W2A_Mid" else np.ones(len(cands), dtype=bool)
                fast_dip = dip_ok & (r20 < 0.10) if dip_gate != "NoGate" else dip_ok
                m_stk = np.isin(sw2, top_s) & cap_ok & (pe > 0) & (pe < 60.0) & fast_dip
                if not np.any(m_stk):
                    m_stk = np.isin(sw2, top_s) & (pe > 0) & (pe < 80.0) & dip_ok
                if not np.any(m_stk):
                    m_stk = np.isin(sw2, top_s) & dip_ok
                sel = cands[m_stk]
                sc_sel = w2a_sc[m_stk]
                res = sel[np.argsort(-sc_sel, kind="mergesort")].astype(np.int32)

        elif mode in ("DEF_PHARMA", "DEF_CONS", "DEF_BANKDIV"):
            if mode == "DEF_PHARMA":
                ms = (sw1 == self.sw1_pharma_id)
            elif mode == "DEF_CONS":
                ms = np.isin(sw1, self.sw1_cons_ids)
            else:
                ms = np.isin(sw1, self.sw1_div_ids)
            m_stk = ms & (pe > 0) & (r5 <= 0.04)
            if not np.any(m_stk):
                m_stk = ms
            sel = cands[m_stk]
            # IS empirically verified: flight-to-safety liquid Pharma/Div leaders (-fmv) beat value smallcaps (83.3% vs 50% WR)
            if selector == "W1A_W2A_Orig":
                w2a_sc = np.nan_to_num(self.w2a_def[t_sig, sel], nan=0.0)
                res = sel[np.argsort(-w2a_sc, kind="mergesort")].astype(np.int32)
            else:
                res = sel[np.argsort(-self.fmv[t_sig, sel], kind="mergesort")].astype(np.int32)

        elif mode == "REB_TMT":
            ms = np.isin(sw1, self.sw1_tmt_ids)
            m_stk = ms & (r20 <= -0.05) & (r5 <= 0.06)
            if not np.any(m_stk):
                m_stk = ms
            sel = cands[m_stk]
            w2a_sc = np.nan_to_num(self.w2a_reb[t_sig, sel], nan=0.0)
            res = sel[np.argsort(-w2a_sc, kind="mergesort")].astype(np.int32)

        else:
            res = np.empty(0, dtype=np.int32)

        self.cand_cache[key] = res
        return res


def _eval_w6_and_w1a_exits(
    env: S2MktEnv,
    t: int,
    j: int,
    c_t: float,
    ret_c: float,
    hold_d: int,
    gid: int,
) -> tuple[bool, bool, bool, bool, str]:
    """
    Strictly causal EOD T evaluation for T+1 open exits.
    Returns (w6_sniper, w6_shield, ind_rep_escape, sw2_break, w6_reason).
    """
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
    pm_n = int(env.w6_pm_n[t, j])
    pm_chg = float(env.w6_pm_chg[t, j])
    gm_qoq = float(env.w6_gm_qoq[t, j])
    cl_qoq = float(env.w6_cl_qoq[t, j])
    obc = int(env.w6_obc[t, j])
    late14 = int(env.w6_late[t, j])

    ma10 = float(env.ma10[t, j])
    ma20 = float(env.ma20[t, j])
    above_ma10 = (not np.isfinite(ma10)) or (c_t >= ma10)
    above_ma20 = (not np.isfinite(ma20)) or (c_t >= ma20)
    below_ma10 = np.isfinite(ma10) and (c_t < ma10)
    below_ma20 = np.isfinite(ma20) and (c_t < ma20)

    inst_l3 = 0.0
    ind_p95 = False
    ind_esc = False
    sw2_brk = False
    if 0 <= gid < env.n_sw2 - 1:
        v_l3 = float(env._w1a(t, "inst_lead_minus_retail_lag_3layer")[gid])
        if np.isfinite(v_l3):
            inst_l3 = v_l3
        v_p95 = float(env._w1a(t, "ind_rep_crowding_p95_flag")[gid])
        v_esc = float(env._w1a(t, "ind_rep_crowding_escape_alarm")[gid])
        ind_p95 = np.isfinite(v_p95) and (v_p95 >= 1.0)
        ind_esc = np.isfinite(v_esc) and (v_esc >= 1.0)

        s_idx = float(env.sw2_idx[t, gid])
        s_m20 = float(env.sw2_ma20[t, gid])
        s_ab20 = float(env.sw2_ab20[t, gid])
        if np.isfinite(s_idx) and np.isfinite(s_m20) and (s_idx < s_m20) and below_ma10:
            sw2_brk = True
        elif np.isfinite(s_ab20) and (s_ab20 < 0.25) and below_ma20:
            sw2_brk = True

    pm_cut = (pm_n >= 1) and (pm_chg < -1.0)
    fund_crack = (np.isfinite(gm_qoq) and gm_qoq < -0.015) or (np.isfinite(cl_qoq) and cl_qoq < -0.10)
    quiet_tape = (amt_r <= 0.85) or (turn < 0.06)
    social_silent = (xq5 == 0) and (gb_1v60 < 2.5) and not (gb5 >= 3 and gb_euph >= 0.25)
    shield_ok = above_ma20 and above_ma10 and quiet_tape and social_silent and (not pm_cut) and (not fund_crack) and (inst_l3 > -0.5)

    xq_climax = (xq5 >= 2) and ((amt_r >= 1.8) or (r1 <= -0.02) or (ush >= 0.03) or (turn >= 0.10) or below_ma10)
    gb_euph_top = (gb5 >= 3) and (gb_euph >= 0.25) and ((r1 <= -0.02) or (turn >= 0.10) or below_ma10)
    climax_dump = (ret60 >= 1.00 or ret_c >= 0.40) and (amt_r >= 2.5) and (r1 <= -0.04)
    zt_trap_top = (obc == 1 and amt_r >= 2.5 and (ret_c >= 0.20 or ret60 >= 0.80)) or (late14 == 1 and ret_c >= 0.30)
    pm_fund_break = (pm_cut and below_ma10) or (fund_crack and below_ma10 and turn >= 0.08)
    anom_heat = (ret10 >= 0.70 or ret30 >= 1.50) and (r1 <= -0.02 or ush >= 0.03) and (turn >= 0.10)

    p_pm = 1 if pm_cut else 0
    p_ind = 1 if ind_p95 else 0
    p_inst = 1 if (inst_l3 <= -1.0) else 0
    p_soc = 1 if (gb_1v60 >= 3.0 or xq5 >= 2 or (gb5 >= 3 and gb_euph >= 0.25)) else 0
    p_fund = 1 if fund_crack else 0
    p_tape = 1 if ((turn >= 0.10 and below_ma10) or (amt_r >= 2.5 and below_ma10 and r1 <= -0.03)) else 0
    mp_score = p_pm + p_ind + p_inst + p_soc + p_fund + p_tape

    w6_rsn = ""
    if xq_climax:
        w6_rsn = "W6_XQ_CLIMAX"
    elif gb_euph_top:
        w6_rsn = "W6_GB_EUPH"
    elif climax_dump:
        w6_rsn = "W6_CLIMAX_DUMP"
    elif zt_trap_top:
        w6_rsn = "W6_ZT_EXHAUST"
    elif pm_fund_break:
        w6_rsn = "W6_PM_FUND_BRK"
    elif anom_heat:
        w6_rsn = "W6_ANOM_COOL"
    elif mp_score >= 3:
        w6_rsn = "W6_MP3_BLOWOFF"
    elif mp_score >= 2 and (turn >= 0.10 or r1 <= -0.03 or below_ma10):
        w6_rsn = "W6_MP2_TAPE"

    return bool(w6_rsn), bool(shield_ok), bool(ind_esc), bool(sw2_brk), w6_rsn


def simulate_s2(
    env: S2MktEnv,
    config_id: str,
    cfg: dict,
    cost_bps: int = 30,
    max_t: int | None = None,
) -> dict:
    """
    Strictly causal daily-MTM T+1 simulator for Strategy 2 (`S2_SubBetaRotation`).
    cfg keys:
      - selector: 'W1B_Naive' | 'W1A_W2A' | 'W1A_W2A_Mid' | 'W1A_W2A_Orig'
      - dip_gate: 'NoGate' | 'Mild' | 'Strict_Dip' | 'Pullback_MA' | 'W1B_Exact'
      - gap_lo, gap_hi: opening auction gap window
      - top_sw2_k: int (e.g. 6, 8, 10)
      - cap_slots: int denominator for slot sizing (e.g. 2, 3, 4; enables reserve cash in S2/S3)
      - slots_s1, slots_s2, slots_s3, slots_s4_reb: int slot caps per regime
      - pd_s1, pd_s2, pd_s3, pd_s4: max entries per day (staggering)
      - max_sw2_s1, max_sw2_s2: max stocks per SW2 industry
      - cad_s1, cad_s2, cad_s3, cad_s4: min days between new entries in same mode
      - s3_force_swap_tech: bool (if True, entering STATE_3 closes TMT positions so Pharma defense can open)
      - exit_engine: 'Fixed' | 'AsymTail' | 'AsymW6' | 'IndRep95' | 'SectorBreak' | 'FastSL' | 'RegimeDiff'
      - h_s1, h_s2, h_s3, h_s4: base/max holding days per regime (0 in s4 means pure cash)
      - exit_params: dict of family-specific thresholds
    """
    bc, sc = _cost_pair(cost_bps)
    T = min(env.T, int(max_t)) if max_t is not None else env.T
    adj_o = env.adj_open
    adj_c = env.adj_c_ff
    buy_op_t = env.buy_open_t
    sell_op = env.sell_open
    last_idx = env.last_idx

    selector = cfg.get("selector", "W1A_W2A")
    dip_gate = cfg.get("dip_gate", "Mild")
    gap_lo = float(cfg.get("gap_lo", -0.03))
    gap_hi = float(cfg.get("gap_hi", 0.04))
    top_sw2_k = int(cfg.get("top_sw2_k", 10))

    cap_slots = int(cfg.get("cap_slots", 3))
    slots_s1 = int(cfg.get("slots_s1", 3))
    slots_s2 = int(cfg.get("slots_s2", 2))
    slots_s3 = int(cfg.get("slots_s3", 2))
    slots_s4_reb = int(cfg.get("slots_s4_reb", 0))
    pd_s1 = int(cfg.get("pd_s1", 1))
    pd_s2 = int(cfg.get("pd_s2", 1))
    pd_s3 = int(cfg.get("pd_s3", 2))
    pd_s4 = int(cfg.get("pd_s4", 1))
    max_sw2_s1 = int(cfg.get("max_sw2_s1", 1))
    max_sw2_s2 = int(cfg.get("max_sw2_s2", 1))
    cad_s1 = int(cfg.get("cad_s1", 5))
    cad_s2 = int(cfg.get("cad_s2", 5))
    cad_s3 = int(cfg.get("cad_s3", 5))
    cad_s4 = int(cfg.get("cad_s4", 5))
    s3_force_swap = bool(cfg.get("s3_force_swap_tech", False))
    s4_r1_min = float(cfg.get("s4_r1_min", 0.002))

    exit_engine = cfg.get("exit_engine", "RegimeDiff")
    h_s1 = int(cfg.get("h_s1", 35))
    h_s2 = int(cfg.get("h_s2", 15))
    h_s3 = int(cfg.get("h_s3", 5))
    h_s4 = int(cfg.get("h_s4", 15))
    ep = dict(cfg.get("exit_params", {}))

    s1_sub = str(ep.get("s1_sub", "W6Hold"))  # W6Hold | ShieldExt | W6Asym
    s2_sub = str(ep.get("s2_sub", "W6Hold"))  # W6Hold | W6TP | Fixed
    use_w6_sniper = bool(ep.get("use_w6_sniper", exit_engine in ("AsymW6", "RegimeDiff")))
    use_w6_shield = bool(ep.get("use_w6_shield", exit_engine in ("AsymW6", "RegimeDiff")))
    use_indrep95 = bool(ep.get("use_indrep95", exit_engine in ("IndRep95", "RegimeDiff")))
    use_secbrk = bool(ep.get("use_secbrk", exit_engine in ("SectorBreak",)))
    s1_w6_ret = float(ep.get("s1_w6_ret", 0.20))
    s2_w6_ret = float(ep.get("s2_w6_ret", 0.12))
    w6_min_ret = float(ep.get("w6_min_ret", 0.15))
    w6_shield_trail = float(ep.get("w6_shield_trail", 0.22))
    atr_mult = float(ep.get("atr_mult", 0.0))

    sl_s1 = float(ep.get("sl_s1", 0.18))
    sl_s2 = float(ep.get("sl_s2", 0.99))
    sl_s3 = float(ep.get("sl_s3", 0.99))
    sl_s4 = float(ep.get("sl_s4", 0.12))
    chk_d_s1 = int(ep.get("chk_d_s1", 20))
    promo_ret_s1 = float(ep.get("promo_ret_s1", 0.08))
    floor_ret_s1 = float(ep.get("floor_ret_s1", 0.01))
    trail_s1 = float(ep.get("trail_s1", 0.16))
    h1_base = int(ep.get("h1_base", 30))
    ext_ret = float(ep.get("ext_ret", 0.08))
    trail_s2 = float(ep.get("trail_s2", 0.10))
    promo_ret_s2 = float(ep.get("promo_ret_s2", 0.12))
    chk_d_s2 = int(ep.get("chk_d_s2", 8))
    s2_bear_cut = bool(ep.get("s2_bear_cut", False))

    nav_daily = np.ones(env.T, dtype=np.float64)
    active_days = np.zeros(env.T, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    last_ent_by_mode: dict[str, int] = {}
    cooldown_until: dict[int, int] = {}

    for t in range(T):
        if t > 0:
            # 1) Process exits scheduled for t open
            still = []
            for p in positions:
                j = p["j"]
                if p["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_end = (t >= int(last_idx[j]))
                    if can_sell or is_end:
                        if is_end and not can_sell:
                            raw_px = float(adj_c[min(t, max(0, int(last_idx[j]))), j])
                            rsn_fin = "DELIST_END"
                        else:
                            raw_px = float(adj_o[t, j])
                            rsn_fin = p["exit_reason"]
                        net_px = raw_px * (1.0 - sc)
                        cash += p["shares"] * net_px
                        ret_n = net_px / p["entry_px"] - 1.0
                        trades.append({
                            "config_id": config_id,
                            "signal_date": str(env.dates[p["signal_t"]]),
                            "entry_date": str(env.dates[p["entry_t"]]),
                            "exit_date": str(env.dates[t]),
                            "entry_t": p["entry_t"],
                            "exit_t": t,
                            "ticker": str(env.tickers[j]),
                            "name": env.names_map.get(str(env.codes[j]), str(env.codes[j])),
                            "sw2": p["sw2_name"],
                            "state": p["entry_state"],
                            "hold_days": t - p["entry_t"],
                            "entry_gap_pct": round(p["entry_gap"] * 100.0, 2),
                            "reason": rsn_fin,
                            "alloc_frac": p["alloc_frac"],
                            "ret": float(ret_n),
                        })
                        cooldown_until[j] = t + 2
                    else:
                        still.append(p)
                else:
                    still.append(p)
            positions = still

            # 2) Determine regime & tactical slot budget strictly from t-1 EOD (`w1b` row `t` is `*_t1`)
            st = str(env.states_t1[t])
            if st == "STATE_1_UNIPOLAR_MAINLINE":
                eff_mode, max_s, cad, max_sw2_cap, max_pd = "UNIP_CORE", slots_s1, cad_s1, max_sw2_s1, pd_s1
            elif st == "STATE_2_FAST_ROTATION":
                eff_mode, max_s, cad, max_sw2_cap, max_pd = "FAST_TURN", slots_s2, cad_s2, max_sw2_s2, pd_s2
            elif st == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                subm = str(env.s3_sub_t1[t])
                if subm == "CONS_OVERRIDE":
                    eff_mode = "DEF_CONS"
                elif subm == "DIV_FLOOR":
                    eff_mode = "DEF_BANKDIV"
                else:
                    eff_mode = "DEF_PHARMA"
                max_s, cad, max_sw2_cap, max_pd = slots_s3, cad_s3, 2, pd_s3
            else:
                # STATE_4_BEAR_FREEZE_CASH
                if slots_s4_reb > 0 and env.tmt_ov_t1[t] == 1 and env.tmt_ret1_t1[t] > s4_r1_min:
                    eff_mode, max_s, cad, max_sw2_cap, max_pd = "REB_TMT", slots_s4_reb, cad_s4, 1, pd_s4
                else:
                    eff_mode, max_s, cad, max_sw2_cap, max_pd = "CASH", 0, 999, 1, 0

            occ = len(positions)
            slots_free = min(max_s - occ, max_pd)
            last_m = last_ent_by_mode.get(eff_mode, -999)
            if slots_free > 0 and eff_mode != "CASH" and (t - last_m >= cad):
                t_sig = t - 1
                cands = env.get_candidates(t_sig, eff_mode, selector=selector, dip_gate=dip_gate, top_sw2_k=top_sw2_k)
                if len(cands) > 0:
                    eq_open = cash
                    for p in positions:
                        pj = p["j"]
                        px_r = float(adj_o[t, pj]) if (np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c[t - 1, pj])
                        eq_open += p["shares"] * px_r

                    held_js = {p["j"] for p in positions}
                    held_sw2_cnt: dict[int, int] = {}
                    for p in positions:
                        held_sw2_cnt[p["sw2_id"]] = held_sw2_cnt.get(p["sw2_id"], 0) + 1

                    chosen = []
                    for cj in cands:
                        cj = int(cj)
                        if cj in held_js or cooldown_until.get(cj, -1) > t:
                            continue
                        if not buy_op_t[t, cj]:
                            continue
                        sid = int(env.sw_l2[t_sig, cj])
                        if held_sw2_cnt.get(sid, 0) >= max_sw2_cap:
                            continue
                        op_px = float(adj_o[t, cj])
                        prev_c = float(adj_c[t_sig, cj])
                        if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                            continue
                        gap = op_px / prev_c - 1.0
                        if gap < gap_lo or gap > gap_hi:
                            continue
                        chosen.append((cj, op_px, gap, sid))
                        held_js.add(cj)
                        held_sw2_cnt[sid] = held_sw2_cnt.get(sid, 0) + 1
                        if len(chosen) >= slots_free:
                            break

                    if chosen:
                        last_ent_by_mode[eff_mode] = t
                        denom_slots = cap_slots if cap_slots > 0 else max_s
                        slot_target = eq_open / float(max(1, denom_slots))
                        for idx_c, (cj, op_px, gap_f, sid) in enumerate(chosen):
                            rem = len(chosen) - idx_c
                            alloc = min(cash / float(rem), slot_target if denom_slots > 1 else cash)
                            if alloc <= 1e-6:
                                continue
                            alloc_frac_real = round(float(alloc / max(eq_open, 1e-12)), 4)
                            entry_px = op_px * (1.0 + bc)
                            shares = alloc / entry_px
                            cash -= alloc
                            sw2_nm = env.sw2_names[sid] if (0 <= sid < env.n_sw2) else "未知"
                            sw1_id = int(env.sw_l1[t_sig, cj])
                            positions.append({
                                "j": cj,
                                "shares": shares,
                                "signal_t": t_sig,
                                "entry_t": t,
                                "entry_px": entry_px,
                                "peak_c": float(adj_c[t, cj]) if np.isfinite(adj_c[t, cj]) else op_px,
                                "below_ma_streak": 0,
                                "promoted": False,
                                "pending_exit": False,
                                "exit_reason": "",
                                "entry_gap": float(gap_f),
                                "alloc_frac": alloc_frac_real,
                                "entry_state": st if eff_mode != "REB_TMT" else "STATE_4_TMT_REBOUND",
                                "eff_mode": eff_mode,
                                "sw2_id": sid,
                                "sw2_name": sw2_nm,
                                "is_tmt": bool(0 <= sw1_id < len(env.tmt_sw1_bool) and env.tmt_sw1_bool[sw1_id]),
                            })

        # 3) EOD MTM NAV & Exit Evaluation for t+1 open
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

        next_st = str(env.states_t1[t + 1])
        tmt20_eod = float(env.tmt_ret20_eod[t])

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1
            c_t = float(adj_c[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = peak_c / p["entry_px"] - 1.0
            gid = int(env.sw_l2[t, j])
            est = p["entry_state"]

            trig = False
            reason = ""

            if t >= int(last_idx[j]):
                trig, reason = True, "DELIST_END"
            elif est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" and tmt20_eod < -0.08:
                trig, reason = True, "TMT_OVERSOLD_REV_TECH"
            elif s3_force_swap and p["is_tmt"] and next_st == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                trig, reason = True, "S3_FORCE_ROTATE_OUT_TECH"
            elif s2_bear_cut and est == "STATE_2_FAST_ROTATION" and next_st == "STATE_4_BEAR_FREEZE_CASH" and ret_c < 0.03:
                trig, reason = True, "BEAR_REGIME_CUT"
            else:
                # Compute Wave 6 & W1A exit flags when needed
                w6_sniper, w6_shield, ind_esc, sw2_brk, w6_rsn = (False, False, False, False, "")
                if use_w6_sniper or use_w6_shield or use_indrep95 or use_secbrk:
                    w6_sniper, w6_shield, ind_esc, sw2_brk, w6_rsn = _eval_w6_and_w1a_exits(env, t, j, c_t, ret_c, hold_d, gid)

                if exit_engine == "Fixed":
                    tgt_h = h_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (h_s2 if est == "STATE_2_FAST_ROTATION" else (h_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else h_s4))
                    if hold_d >= tgt_h:
                        trig, reason = True, f"TIME_{tgt_h}D"

                elif exit_engine == "FastSL":
                    tgt_h = h_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (h_s2 if est == "STATE_2_FAST_ROTATION" else (h_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else h_s4))
                    sl_v = sl_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (sl_s2 if est == "STATE_2_FAST_ROTATION" else (sl_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else sl_s4))
                    atr_v = float(env.w6_atr20[t, j]) if atr_mult > 0 else np.nan
                    if sl_v < 0.5 and ret_c <= -sl_v:
                        trig, reason = True, f"FAST_SL_{int(sl_v*100)}"
                    elif atr_mult > 0 and np.isfinite(atr_v) and atr_v > 0 and peak_ret >= 0.05 and c_t <= peak_c - atr_mult * atr_v:
                        trig, reason = True, f"CHAND_ATR_{atr_mult:g}"
                    elif hold_d >= tgt_h:
                        trig, reason = True, f"TIME_{tgt_h}D"

                elif exit_engine == "SectorBreak":
                    tgt_h = h_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (h_s2 if est == "STATE_2_FAST_ROTATION" else (h_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else h_s4))
                    sl_v = sl_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else sl_s2
                    if sl_v < 0.5 and ret_c <= -sl_v:
                        trig, reason = True, f"SEC_SL_{int(sl_v*100)}"
                    elif hold_d >= 4 and sw2_brk:
                        trig, reason = True, "SW2_MA20_BREAK"
                    elif hold_d >= tgt_h:
                        trig, reason = True, f"TIME_{tgt_h}D"

                elif exit_engine == "IndRep95":
                    tgt_h = h_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (h_s2 if est == "STATE_2_FAST_ROTATION" else (h_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else h_s4))
                    sl_v = sl_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else sl_s2
                    if sl_v < 0.5 and ret_c <= -sl_v:
                        trig, reason = True, f"IR95_SL_{int(sl_v*100)}"
                    elif ind_esc and ret_c > -0.05:
                        trig, reason = True, "W1A_INDREP95_ESCAPE"
                    elif hold_d >= tgt_h:
                        trig, reason = True, f"TIME_{tgt_h}D"

                elif exit_engine in ("AsymTail", "AsymW6"):
                    tgt_h = h_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (h_s2 if est == "STATE_2_FAST_ROTATION" else (h_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else h_s4))
                    sl_v = sl_s1 if est == "STATE_1_UNIPOLAR_MAINLINE" else (sl_s2 if est == "STATE_2_FAST_ROTATION" else (sl_s3 if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE" else sl_s4))
                    if est == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                        if sl_v < 0.5 and ret_c <= -sl_v:
                            trig, reason = True, "DEF_SL"
                        elif hold_d >= h_s3:
                            trig, reason = True, f"DEF_TIME_{h_s3}D"
                    else:
                        if not p["promoted"]:
                            if sl_v < 0.5 and ret_c <= -sl_v:
                                trig, reason = True, f"ASYM_SL_{int(sl_v*100)}"
                            elif use_indrep95 and ind_esc and not (use_w6_shield and w6_shield):
                                trig, reason = True, "W1A_INDREP95_ESCAPE"
                            elif use_w6_sniper and ret_c >= max(0.18, w6_min_ret) and w6_sniper:
                                trig, reason = True, w6_rsn
                            elif hold_d >= chk_d_s1:
                                if peak_ret >= promo_ret_s1 or (use_w6_shield and w6_shield and ret_c >= 0.04):
                                    p["promoted"] = True
                                    p["below_ma_streak"] = 0
                                else:
                                    trig, reason = True, f"ASYM_BASE_{chk_d_s1}D"
                        if p["promoted"] and not trig:
                            eff_trail = max(trail_s1, w6_shield_trail) if (use_w6_shield and w6_shield) else trail_s1
                            if use_w6_sniper and ret_c >= w6_min_ret and w6_sniper:
                                trig, reason = True, w6_rsn
                            elif use_indrep95 and ind_esc and not (use_w6_shield and w6_shield):
                                trig, reason = True, "W1A_INDREP95_ESCAPE"
                            elif ret_c <= floor_ret_s1:
                                trig, reason = True, f"ASYM_FLOOR_{int(floor_ret_s1*100)}"
                            elif c_t <= peak_c * (1.0 - eff_trail):
                                trig, reason = True, f"ASYM_TRAIL_{int(trail_s1*100)}"
                            elif hold_d >= tgt_h:
                                trig, reason = True, f"ASYM_MAX_{tgt_h}D"
                            elif not (use_w6_shield and w6_shield):
                                mv20 = float(env.ma20[t, j])
                                p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv20) and c_t < mv20) else 0
                                if p["below_ma_streak"] >= 2 and ret_c < 0.35:
                                    trig, reason = True, "ASYM_MA20_2D"

                elif exit_engine == "RegimeDiff":
                    # True 4-State Differentiated Exit Engine!
                    if est == "STATE_1_UNIPOLAR_MAINLINE":
                        if s1_sub == "W6Hold":
                            if sl_s1 < 0.5 and ret_c <= -sl_s1:
                                trig, reason = True, f"S1_SL_{int(sl_s1*100)}"
                            elif use_indrep95 and ind_esc and not (use_w6_shield and w6_shield):
                                trig, reason = True, "S1_INDREP95_ESCAPE"
                            elif use_w6_sniper and ret_c >= s1_w6_ret and w6_sniper:
                                trig, reason = True, w6_rsn
                            elif atr_mult > 0 and peak_ret >= 0.10 and np.isfinite(env.w6_atr20[t, j]) and env.w6_atr20[t, j] > 0 and c_t <= peak_c - atr_mult * float(env.w6_atr20[t, j]):
                                trig, reason = True, f"S1_ATR_{atr_mult:g}"
                            elif hold_d >= h_s1:
                                trig, reason = True, f"S1_MAX_{h_s1}D"
                        elif s1_sub == "ShieldExt":
                            if sl_s1 < 0.5 and ret_c <= -sl_s1:
                                trig, reason = True, f"S1_SL_{int(sl_s1*100)}"
                            elif use_indrep95 and ind_esc and not (use_w6_shield and w6_shield):
                                trig, reason = True, "S1_INDREP95_ESCAPE"
                            elif use_w6_sniper and ret_c >= s1_w6_ret and w6_sniper:
                                trig, reason = True, w6_rsn
                            elif hold_d >= h_s1:
                                trig, reason = True, f"S1_MAX_{h_s1}D"
                            elif hold_d >= h1_base:
                                can_ext = (ret_c >= ext_ret) or (use_w6_shield and w6_shield and ret_c >= 0.02)
                                if not can_ext:
                                    trig, reason = True, f"S1_BASE_{h1_base}D"
                                elif c_t <= peak_c * (1.0 - (w6_shield_trail if (use_w6_shield and w6_shield) else trail_s1)):
                                    trig, reason = True, f"S1_EXT_TR_{int(trail_s1*100)}"
                        else:
                            # W6Asym
                            if not p["promoted"]:
                                if sl_s1 < 0.5 and ret_c <= -sl_s1:
                                    trig, reason = True, f"S1_SL_{int(sl_s1*100)}"
                                elif use_indrep95 and ind_esc and not (use_w6_shield and w6_shield):
                                    trig, reason = True, "S1_INDREP95_ESCAPE"
                                elif use_w6_sniper and ret_c >= s1_w6_ret and w6_sniper:
                                    trig, reason = True, w6_rsn
                                elif hold_d >= chk_d_s1:
                                    if peak_ret >= promo_ret_s1 or (use_w6_shield and w6_shield and ret_c >= 0.03):
                                        p["promoted"] = True
                                        p["below_ma_streak"] = 0
                                    else:
                                        trig, reason = True, f"S1_BASE_{chk_d_s1}D"
                            if p["promoted"] and not trig:
                                eff_trail = max(trail_s1, w6_shield_trail) if (use_w6_shield and w6_shield) else trail_s1
                                if use_w6_sniper and ret_c >= w6_min_ret and w6_sniper:
                                    trig, reason = True, w6_rsn
                                elif use_indrep95 and ind_esc and not (use_w6_shield and w6_shield):
                                    trig, reason = True, "S1_INDREP95_ESCAPE"
                                elif ret_c <= floor_ret_s1:
                                    trig, reason = True, f"S1_FLOOR_{int(floor_ret_s1*100)}"
                                elif c_t <= peak_c * (1.0 - eff_trail):
                                    trig, reason = True, f"S1_TRAIL_{int(trail_s1*100)}"
                                elif hold_d >= h_s1:
                                    trig, reason = True, f"S1_MAX_{h_s1}D"

                    elif est == "STATE_2_FAST_ROTATION":
                        if sl_s2 < 0.5 and ret_c <= -sl_s2:
                            trig, reason = True, f"S2_SL_{int(sl_s2*100)}"
                        elif use_indrep95 and ind_esc:
                            trig, reason = True, "S2_INDREP95_ESCAPE"
                        elif s2_sub != "Fixed" and use_w6_sniper and ret_c >= s2_w6_ret and w6_sniper:
                            trig, reason = True, f"S2_{w6_rsn}"
                        elif s2_sub == "W6TP" and peak_ret >= promo_ret_s2 and c_t <= peak_c * (1.0 - trail_s2):
                            trig, reason = True, f"S2_TP_TRAIL_{int(trail_s2*100)}"
                        elif use_secbrk and hold_d >= 4 and sw2_brk and ret_c < 0.05:
                            trig, reason = True, "S2_SW2_BREAK"
                        elif hold_d >= h_s2:
                            trig, reason = True, f"S2_TIME_{h_s2}D"

                    elif est == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                        if sl_s3 < 0.5 and ret_c <= -sl_s3:
                            trig, reason = True, f"S3_SL_{int(sl_s3*100)}"
                        elif hold_d >= h_s3:
                            trig, reason = True, f"S3_DEF_{h_s3}D"

                    else:
                        # STATE_4_TMT_REBOUND
                        if sl_s4 < 0.5 and ret_c <= -sl_s4:
                            trig, reason = True, f"S4_SL_{int(sl_s4*100)}"
                        elif use_w6_sniper and ret_c >= s2_w6_ret and w6_sniper:
                            trig, reason = True, f"S4_{w6_rsn}"
                        elif peak_ret >= 0.18 and c_t <= peak_c * 0.88:
                            trig, reason = True, "S4_TP_TRAIL"
                        elif hold_d >= h_s4:
                            trig, reason = True, f"S4_REB_{h_s4}D"
                else:
                    raise ValueError(f"Unknown exit_engine: {exit_engine}")

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    # Close open positions at EOD T-1 (`2026-11-26` close -> `EOD_OPEN`)
    for p in positions:
        j = p["j"]
        c_end = float(adj_c[T - 1, j])
        net_px = c_end * (1.0 - sc)
        ret_n = net_px / p["entry_px"] - 1.0
        trades.append({
            "config_id": config_id,
            "signal_date": str(env.dates[p["signal_t"]]),
            "entry_date": str(env.dates[p["entry_t"]]),
            "exit_date": str(env.dates[T - 1]),
            "entry_t": p["entry_t"],
            "exit_t": T - 1,
            "ticker": str(env.tickers[j]),
            "name": env.names_map.get(str(env.codes[j]), str(env.codes[j])),
            "sw2": p["sw2_name"],
            "state": p["entry_state"],
            "hold_days": (T - 1) - p["entry_t"] + 1,
            "entry_gap_pct": round(p["entry_gap"] * 100.0, 2),
            "reason": "EOD_OPEN",
            "alloc_frac": p["alloc_frac"],
            "ret": float(ret_n),
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}


def compute_metrics(env: S2MktEnv, sim: dict, d_start: str, d_end: str) -> dict:
    mask = (env.dates >= d_start) & (env.dates <= d_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0 : i1 + 1] / max(base_nav, 1e-12)
    tot_ret = (sub_nav[-1] - 1.0) * 100.0

    n_days = len(sub_nav)
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    if n_days > 1:
        d_rets[1:] = nav[i0 + 1 : i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1)) if n_days > 1 else 0.0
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
        if len(r) > 2:
            ex2_fac = float(sub_nav[-1])
            for _, row_t in tr_e.sort_values("ret", ascending=False).head(2).iterrows():
                af = float(row_t["alloc_frac"])
                ex2_fac /= max(0.05, 1.0 + af * float(row_t["ret"]))
            ex2_pct = (ex2_fac - 1.0) * 100.0
        else:
            ex2_pct = 0.0
    else:
        wr, mean_r, pl, avg_hold, ex2_pct = None, None, None, 0.0, 0.0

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
        "ex_top2_pct": round(ex2_pct, 1),
    }


def summarize_run(env: S2MktEnv, sim: dict) -> dict:
    last_d = str(env.dates[-1])
    eras = {
        "IS_16_23": ("2016-01-04", "2023-12-31"),
        "OOS_24_26": ("2024-01-02", last_d),
        "IS_16_24": ("2016-01-04", "2024-12-31"),
        "OOS_25_26": ("2025-01-02", last_d),
        "Full_10Y": ("2016-01-04", last_d),
    }
    out = {k: compute_metrics(env, sim, s, e) for k, (s, e) in eras.items()}
    ann = {}
    for yr in range(2016, 2027):
        ann[str(yr)] = compute_metrics(env, sim, f"{yr}-01-01", f"{yr}-12-31")
    out["Annual"] = ann
    return out
