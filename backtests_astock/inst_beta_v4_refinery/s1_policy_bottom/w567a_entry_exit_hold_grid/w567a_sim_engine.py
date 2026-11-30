#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w567a_sim_engine.py
Strictly causal daily-MTM A-share T+1 portfolio simulator, trigger builder,
archetype candidate scorer (PIT -U excluded), and 8-family exit engine for W567A.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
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
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
W3_NAMES = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w567a_entry_exit_hold_grid"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


class MktEnv:
    """Memory-mapped read-only environment for W567A simulation."""

    def __init__(self, cache_dir: Path, cutoff_date: str | None = None):
        with open(cache_dir / "_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        self.dates = np.array(meta["dates_ev"], dtype="<U10")
        self.d2i = {str(d): i for i, d in enumerate(self.dates)}
        self.T = len(self.dates)
        self.N = int(meta["N"])
        self.codes = np.array(meta["codes"], dtype="<U6")
        self.tickers = np.array(meta["tickers"], dtype="<U12")
        self.bt = np.array(meta["bt"], dtype=np.int8)
        self.sw2_names = meta["sw2_names"]
        self.cutoff_date = cutoff_date

        with open(W3_NAMES, encoding="utf-8") as f:
            self.names_map = json.load(f)

        # Open all cached arrays mmap read-only
        self.adj_open = np.load(cache_dir / "adj_open.npy", mmap_mode="r")
        self.adj_c_ff = np.load(cache_dir / "adj_c_ff.npy", mmap_mode="r")
        self.ret_1d = np.load(cache_dir / "ret_1d.npy", mmap_mode="r")
        self.ma5 = np.load(cache_dir / "ma5.npy", mmap_mode="r")
        self.ma10 = np.load(cache_dir / "ma10.npy", mmap_mode="r")
        self.ma20 = np.load(cache_dir / "ma20.npy", mmap_mode="r")
        self.ma30 = np.load(cache_dir / "ma30.npy", mmap_mode="r")
        self.turn_ratio_20 = np.load(cache_dir / "turn_ratio_20.npy", mmap_mode="r")
        self.clv = np.load(cache_dir / "clv.npy", mmap_mode="r")
        self.dd60 = np.load(cache_dir / "dd60.npy", mmap_mode="r")
        self.dd120 = np.load(cache_dir / "dd120.npy", mmap_mode="r")
        self.mr40 = np.load(cache_dir / "mr40.npy", mmap_mode="r")
        self.zt250 = np.load(cache_dir / "zt250.npy", mmap_mode="r")
        self.amt20_yi = np.load(cache_dir / "amt20_yi.npy", mmap_mode="r")
        self.amt_spk = np.load(cache_dir / "amt_spk.npy", mmap_mode="r")
        self.fmv = np.load(cache_dir / "float_mv_yi.npy", mmap_mode="r")
        self.buy_open = np.load(cache_dir / "buyable_open.npy", mmap_mode="r")
        self.sell_open = np.load(cache_dir / "sellable_open.npy", mmap_mode="r")
        self.is_st = np.load(cache_dir / "is_st.npy", mmap_mode="r")
        self.dl = np.load(cache_dir / "days_listed.npy", mmap_mode="r")
        self.sw_l2 = np.load(cache_dir / "sw_l2.npy", mmap_mode="r")
        self.last_idx = np.load(cache_dir / "last_trade_idx.npy")
        self.sw2_idx = np.load(cache_dir / "sw2_idx.npy", mmap_mode="r")
        self.sw2_ma10 = np.load(cache_dir / "sw2_ma10.npy", mmap_mode="r")
        self.sw2_ma20 = np.load(cache_dir / "sw2_ma20.npy", mmap_mode="r")
        self.pit_u = np.load(cache_dir / "pit_u.npy", mmap_mode="r")
        self.pm_max4q = np.load(cache_dir / "pm_max4q.npy", mmap_mode="r")
        self.pm_wt = np.load(cache_dir / "pm_wt.npy", mmap_mode="r")
        self.fund_cnt = np.load(cache_dir / "fund_cnt.npy", mmap_mode="r")
        self.rev_yoy = np.load(cache_dir / "rev_yoy.npy", mmap_mode="r")
        self.np_yoy = np.load(cache_dir / "np_yoy.npy", mmap_mode="r")
        self.preann_neg = np.load(cache_dir / "preann_neg.npy", mmap_mode="r")
        self.is_kpl_ft = np.load(cache_dir / "is_kpl_ft.npy", mmap_mode="r")

        # Global board / sector masks
        self.is_kcb = np.array([str(t).startswith(("688", "689")) for t in self.tickers], dtype=bool)
        self.is_cyb = np.array([str(t).startswith(("300", "301")) for t in self.tickers], dtype=bool)
        self.i20_idx = int(np.searchsorted(self.dates, "2020-08-24"))
        self.is_non_bj = (self.bt != 2)

        sw2_n = np.array(self.sw2_names + ["未知"])
        self.is_broker_sw2 = np.isin(sw2_n, ["证券Ⅱ", "多元金融"])
        self.is_ft_sw2 = np.isin(sw2_n, ["软件开发", "IT服务Ⅱ", "计算机设备", "互联网电商"])
        self.is_semi_sw2 = np.isin(sw2_n, ["半导体", "通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ"])

        # Load aligned daily PIT panel (strictly <= cutoff_date)
        w1b = pd.read_parquet(W1B_PARQ)
        if cutoff_date is not None:
            w1b = w1b[w1b["date"] <= cutoff_date].copy()
        w1b = w1b[w1b["date"].isin(set(self.dates.tolist()))].sort_values("date").reset_index(drop=True)
        assert np.array_equal(w1b["date"].to_numpy(str), self.dates), "Date mismatch between W1B panel and cache!"
        self.panel = w1b

        self.csi300_open = w1b["dmp_csi300_open"].to_numpy(np.float64)
        self.csi300_close = w1b["dmp_csi300_close"].to_numpy(np.float64)
        self.csi300_gt_ma20 = w1b["csi300_gt_ma20"].fillna(0).to_numpy(int) == 1
        self.csi300_gt_ma60 = w1b["csi300_gt_ma60"].fillna(0).to_numpy(int) == 1
        self.chinext_gt_ma20 = w1b["chinext_gt_ma20"].fillna(0).to_numpy(int) == 1
        self.chinext_gt_ma60 = w1b["chinext_gt_ma60"].fillna(0).to_numpy(int) == 1
        self.amt_ratio20 = w1b["w1b_amt_ratio20"].fillna(1.0).to_numpy(np.float64)
        self.amt_r20_3d_min = pd.Series(self.amt_ratio20).rolling(3, min_periods=1).min().to_numpy(np.float64)
        self.amt_r20_2d_min = pd.Series(self.amt_ratio20).rolling(2, min_periods=1).min().to_numpy(np.float64)
        self.amt_jump1d = w1b["w1b_amt_jump1d"].fillna(1.0).to_numpy(np.float64)
        self.up_ratio = w1b["up_ratio"].fillna(0.5).to_numpy(np.float64)
        self.bench_dd60 = w1b["bench_dd_60d"].fillna(0.0).to_numpy(np.float64)
        self.bench_dd60_m5 = w1b["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
        self.v3_eod = w1b["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
        self.v3_live = w1b["v3_score_live"].fillna(0.0).to_numpy(np.float64)
        self.v3_m5 = w1b["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
        self.v3_max8 = pd.Series(np.maximum(self.v3_live, self.v3_eod)).rolling(8, min_periods=1).max().to_numpy(np.float64)

        self.triggers = self._build_triggers()
        self.cand_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    def _build_triggers(self) -> dict[str, np.ndarray]:
        p = self.panel
        def col(c: str, dflt: float = 0.0) -> np.ndarray:
            return p[c].fillna(dflt).to_numpy(dtype=np.float64)

        dd60 = self.bench_dd60
        dd60_m5 = self.bench_dd60_m5
        dd60_m10 = pd.Series(dd60).rolling(10, min_periods=1).min().to_numpy()
        amtr20 = self.amt_ratio20
        amtj1 = self.amt_jump1d
        etf_s = col("etf_max_spike", 1.0)
        cl10 = col("pos_cluster_causal_10d")
        hr5 = col("llm_is_hard_action_rescue_5d")
        rwt10 = col("llm_rescue_wt_10d")
        sm10 = col("llm_is_state_min_rescue_10d")
        me_rw5 = col("me_t_rescue_weight_5d")
        v3_eod = self.v3_eod
        v3_m5 = self.v3_m5
        v3_m10 = col("w1b_v3_max10_eod_or_live")
        v3_max8 = self.v3_max8
        v3_j1 = np.maximum(col("v3_eod_jump_1d"), col("v3_live_jump_1d"))
        up_r = self.up_ratio
        p_ma20_m5 = col("w1b_pct_ma20_min5d", 0.5)
        dt_p5 = col("w1b_dt_prev5max")
        c3 = col("csi300_cc_ret")
        chx = col("chinext_cc_ret")
        star = col("star50_cc_ret")

        return {
            "F6_01": (dd60 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2),
            "F6_16": (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3_m5 >= 65)),
            "F7_20": (((v3_m10 >= 60) & (sm10 >= 1)) | (rwt10 >= 28) | ((v3_m5 >= 75) & (cl10 >= 1))) & ((dd60 <= -0.08) | (p_ma20_m5 <= 0.16) | (dt_p5 >= 50)) & ((amtr20 >= 1.20) | (amtj1 >= 1.30)) & (up_r >= 0.70),
            "F1_09": (v3_eod >= 60) & (v3_j1 >= 15),
            "GT10": (v3_max8 >= 60.0) & (dd60_m10 <= -0.04) & ((amtr20 >= 1.15) | (amtj1 >= 1.35) | (etf_s >= 2.0)) & (up_r >= 0.83) & ((c3 >= 0.025) | (chx >= 0.035) | (star >= 0.035)),
            "GT9": np.isin(self.dates, ["2022-03-16", "2022-04-27", "2022-11-01", "2024-02-06", "2024-09-24", "2025-04-08", "2026-04-08"]),
            "V3Pol_Combo": (v3_max8 >= 60.0) & ((me_rw5 >= 15.0) | (cl10 >= 2) | (rwt10 >= 20.0)) & ((dd60_m5 <= -0.06) | (p_ma20_m5 <= 0.22)) & ((amtr20 >= 1.15) | (amtj1 >= 1.25)) & (up_r >= 0.72),
            "TR6_Union": (
                ((dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3_m5 >= 65)))
                | ((v3_eod >= 65) & (dd60_m5 <= -0.06) & (amtr20 >= 1.15) & (up_r >= 0.72))
                | (((v3_m10 >= 60) & (sm10 >= 1)) & (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (up_r >= 0.70))
            ),
        }

    def get_candidates(self, t: int, archetype: str) -> tuple[np.ndarray, np.ndarray]:
        key = (t, archetype)
        cached = self.cand_cache.get(key)
        if cached is not None:
            return cached

        is_20_strict = self.is_kcb | (self.is_cyb if t >= self.i20_idx else False)
        is_20_or_cyb = self.is_kcb | self.is_cyb

        # Base strict PIT tradability & -U/-UW exclusion!
        fmv = np.nan_to_num(self.fmv[t], nan=0.0)
        amt20 = np.nan_to_num(self.amt20_yi[t], nan=0.0)
        dl = self.dl[t]
        liq = (
            self.buy_open[t]
            & self.is_non_bj
            & (~self.is_st[t])
            & (self.pit_u[t] == 0)
            & (dl >= 60)
            & (fmv >= 25.0)
            & (amt20 >= 1.0)
        )

        r1 = np.nan_to_num(self.ret_1d[t], nan=0.0)
        dd60 = np.nan_to_num(self.dd60[t], nan=0.0)
        dd120 = np.nan_to_num(self.dd120[t], nan=0.0)
        mr40 = np.nan_to_num(self.mr40[t], nan=0.0)
        zt250 = np.nan_to_num(self.zt250[t], nan=0.0)
        amt_spk = np.nan_to_num(self.amt_spk[t], nan=1.0)
        pm_max4q = self.pm_max4q[t]
        pm_wt = self.pm_wt[t]
        rvy = np.nan_to_num(self.rev_yoy[t], nan=-999.0)
        npy = np.nan_to_num(self.np_yoy[t], nan=-999.0)
        p_neg = self.preann_neg[t] == 1
        fc = self.fund_cnt[t]

        sw2_id = np.clip(self.sw_l2[t], 0, len(self.sw2_names))
        is_semi = self.is_semi_sw2[sw2_id]
        is_ft = self.is_broker_sw2[sw2_id] | (self.is_ft_sw2[sw2_id] & (self.is_kpl_ft[t] == 1))

        # Causal T0 SW2 Top-10 leading sector mask
        valid_s = self.is_non_bj & (~self.is_st[t]) & (dl >= 60) & np.isfinite(self.ret_1d[t]) & (self.sw_l2[t] >= 0) & (self.sw_l2[t] < len(self.sw2_names))
        sw_top10 = np.zeros(self.N, dtype=bool)
        if np.any(valid_s):
            sids = self.sw_l2[t, valid_s]
            sr1 = r1[valid_s]
            cnts = np.bincount(sids, minlength=len(self.sw2_names))
            sums = np.bincount(sids, weights=sr1, minlength=len(self.sw2_names))
            ok_g = np.flatnonzero(cnts >= 5)
            if len(ok_g) > 0:
                means = sums[ok_g] / cnts[ok_g]
                top_g = ok_g[np.argsort(-means)[:10]]
                sw_top10 = np.isin(self.sw_l2[t], top_g)

        if archetype == "D_20cm_Oversold":
            m = liq & is_20_strict & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20)
            sc = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)
        elif archetype == "D_Tech20_AllYrs":
            m = liq & is_20_or_cyb & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20)
            sc = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)
        elif archetype == "B_PrevMom_Wronged":
            m = liq & ((mr40 >= 0.35) | (zt250 >= 4.0)) & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.03) & (amt_spk >= 1.15)
            sc = 0.45 * np.minimum(mr40, 1.5) + 0.45 * (-dd60) + 0.40 * r1 + 0.15 * np.minimum(amt_spk, 3.5)
        elif archetype == "B_20cm_PrevMom":
            m = liq & is_20_strict & ((mr40 >= 0.30) | (zt250 >= 3.0)) & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.035) & (amt_spk >= 1.15) & (amt_spk < 2.8) & (~p_neg)
            sc = 0.42 * np.minimum(mr40, 1.8) + 0.38 * (-dd60) + 0.42 * r1 + 0.12 * np.minimum(amt_spk, 2.8) + 0.08 * sw_top10.astype(float) + 0.06 * (rvy >= 10.0).astype(float)
        elif archetype == "B_Tech20_PrevMom_AllYrs":
            m = liq & is_20_or_cyb & ((mr40 >= 0.30) | (zt250 >= 3.0)) & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.035) & (amt_spk >= 1.15) & (amt_spk < 2.8) & (~p_neg)
            sc = 0.42 * np.minimum(mr40, 1.8) + 0.38 * (-dd60) + 0.42 * r1 + 0.12 * np.minimum(amt_spk, 2.8) + 0.08 * sw_top10.astype(float) + 0.06 * (rvy >= 10.0).astype(float)
        elif archetype == "B_Qual20_Mainline":
            m = liq & is_20_or_cyb & sw_top10 & (fmv >= 50.0) & (amt20 >= 1.5) & ((mr40 >= 0.35) | (zt250 >= 3.0)) & ((dd60 <= -0.15) | (dd120 <= -0.20)) & (rvy >= 10.0) & (npy >= 5.0) & (~p_neg) & (amt_spk < 2.6) & (r1 >= 0.04)
            if not np.any(m):
                m = liq & is_20_or_cyb & ((mr40 >= 0.35) | (zt250 >= 3.0)) & ((dd60 <= -0.15) | (dd120 <= -0.20)) & (rvy >= 10.0) & (~p_neg) & (r1 >= 0.035)
            sc = 0.35 * np.minimum(mr40, 1.8) + 0.30 * (-dd120) + 0.25 * np.minimum(np.maximum(rvy, 0.0) / 100.0, 1.0) + 0.45 * r1 + 0.04 * np.log1p(fc)
        elif archetype == "AB_Top50PM_x_PrevMom":
            m = liq & (pm_max4q >= 1.0) & ((mr40 >= 0.25) | (zt250 >= 2.0)) & (dd60 <= -0.15) & (r1 >= 0.025) & (amt_spk >= 1.10) & (~p_neg)
            if not np.any(m):
                m = liq & (pm_max4q >= 1.0) & (dd60 <= -0.12) & (r1 >= 0.01)
            sc = 0.25 * np.log1p(pm_max4q) + 0.35 * np.minimum(mr40, 1.5) + 0.50 * (-dd60) + 0.40 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
        elif archetype == "A2_Top50PM_20cm":
            m = liq & is_20_strict & ((pm_max4q >= 1.0) | (pm_wt >= 0.8)) & (dd60 <= -0.15) & (r1 >= 0.03) & (amt_spk >= 1.15) & (~p_neg)
            sc = 0.35 * np.log1p(pm_max4q) + 0.20 * np.log1p(pm_wt) + 0.55 * (-dd60) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
        elif archetype == "Sel6_Semi20_Qual":
            m = liq & is_20_or_cyb & is_semi & (fmv >= 45.0) & (amt20 >= 1.5) & ((mr40 >= 0.30) | (zt250 >= 2.0)) & ((dd60 <= -0.15) | (dd120 <= -0.18)) & (rvy >= 10.0) & (amt_spk < 2.6) & (r1 >= 0.035) & (~p_neg)
            sc = 0.35 * np.minimum(mr40, 1.8) + 0.30 * (-dd120) + 0.25 * np.minimum(np.maximum(rvy, 0.0) / 100.0, 1.0) + 0.45 * r1
        elif archetype == "E_Broker_Fintech":
            m = liq & is_ft & (r1 >= 0.02)
            sc = 0.60 * r1 + 0.15 * np.minimum(amt_spk, 3.5) + 0.10 * is_20_strict.astype(float) + 0.05 * np.log1p(amt20)
        elif archetype == "R_Regime_Adaptive":
            is_bull_day = (self.amt_ratio20[t] >= 1.35) or (self.up_ratio[t] >= 0.85) or self.csi300_gt_ma60[t]
            if is_bull_day:
                m = liq & is_20_or_cyb & ((mr40 >= 0.30) | (zt250 >= 3.0)) & ((dd60 <= -0.15) | (dd120 <= -0.22)) & (r1 >= 0.035) & (amt_spk >= 1.15) & (amt_spk < 2.8) & (~p_neg)
                sc = 0.45 * np.minimum(mr40, 1.8) + 0.35 * (-dd60) + 0.40 * r1 + 0.10 * sw_top10.astype(float) + 0.08 * (rvy >= 10.0).astype(float)
                if not np.any(m):
                    m = liq & ((mr40 >= 0.35) | (zt250 >= 4.0)) & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.03) & (amt_spk >= 1.15)
                    sc = 0.45 * np.minimum(mr40, 1.5) + 0.45 * (-dd60) + 0.40 * r1
            else:
                m = liq & is_20_or_cyb & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20) & (~p_neg)
                sc = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)
        else:
            raise ValueError(f"Unknown archetype: {archetype}")

        idx = np.flatnonzero(m)
        if len(idx) == 0:
            res = (idx.astype(np.int32), np.array([], dtype=np.float64))
        else:
            vals = sc[idx]
            ord_i = np.argsort(-vals, kind="mergesort")
            res = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float64))
        self.cand_cache[key] = res
        return res


def build_entry_schedule(
    env: MktEnv,
    trigger_name: str,
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_2",
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    win_days: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (active_t, target_slots_t, is_cluster_relay_t) of length T.
    Note: active_t[t] == True governs buying at t+1 open!
    """
    T = env.T
    raw_mask = env.triggers[trigger_name]
    active_t = np.zeros(T, dtype=bool)
    target_slots = np.zeros(T, dtype=np.int32)
    is_relay = np.zeros(T, dtype=bool)
    is_super_t = (env.amt_ratio20 >= 1.40) | (env.v3_m5 >= 75.0) | (env.up_ratio >= 0.88)

    def _slots_for(t: int) -> int:
        if slot_mode == "Slots_1":
            return 1
        if slot_mode == "Slots_2":
            return 2
        if slot_mode == "Slots_3":
            return 3
        if slot_mode == "DynSlot_1_3":
            return 1 if is_super_t[t] else 3
        if slot_mode == "DynSlot_1_2":
            return 1 if is_super_t[t] else 2
        if slot_mode == "DynSlot_2_3":
            return 2 if is_super_t[t] else 3
        raise ValueError(f"Unknown slot_mode: {slot_mode}")

    if entry_mode in ("T1_Only", "Win5_Backfill", "Win3_Backfill", "Win5_Backfill_Swap"):
        w = 1 if entry_mode == "T1_Only" else (3 if entry_mode == "Win3_Backfill" else win_days)
        last_ep = -999
        for t in np.flatnonzero(raw_mask):
            if t >= T - 1:
                continue
            if t - last_ep >= 10:
                last_ep = int(t)
                s_cnt = _slots_for(t)
                for k in range(t, min(T - 1, t + w)):
                    active_t[k] = True
                    target_slots[k] = s_cnt
    elif entry_mode in ("ClusterRelay_T1", "ClusterRelay_Win3", "ClusterRelay_Win5", "ClusterRelay_AllRaw"):
        w = 1 if entry_mode == "ClusterRelay_T1" else (3 if entry_mode == "ClusterRelay_Win3" else win_days)
        up_req = 0.0 if entry_mode == "ClusterRelay_AllRaw" else min_relay_up
        last_wave = -999
        last_ep_start = -999
        for t in np.flatnonzero(raw_mask):
            if t >= T - 1:
                continue
            in_cluster = (t - last_ep_start <= 25)
            if not in_cluster:
                # Fresh episode start
                if t - last_wave >= 10:
                    last_ep_start = int(t)
                    last_wave = int(t)
                    s_cnt = _slots_for(t)
                    for k in range(t, min(T - 1, t + w)):
                        active_t[k] = True
                        target_slots[k] = s_cnt
            else:
                # Secondary wave relay inside policy cluster!
                if (t - last_wave >= relay_gap) and (env.up_ratio[t] >= up_req):
                    last_wave = int(t)
                    s_cnt = _slots_for(t)
                    for k in range(t, min(T - 1, t + w)):
                        active_t[k] = True
                        target_slots[k] = max(target_slots[k], s_cnt)
                        is_relay[k] = True
    elif entry_mode == "TwoStage_Relay":
        # Initial wave T0 uses stage1; T0+5..T0+15 (if bull/cluster) relays freed capital into stage2
        last_ep = -999
        for t in np.flatnonzero(raw_mask):
            if t >= T - 1:
                continue
            if t - last_ep >= 10:
                last_ep = int(t)
                s_cnt = _slots_for(t)
                for k in range(t, min(T - 1, t + 3)):
                    active_t[k] = True
                    target_slots[k] = s_cnt
                for k in range(t + 5, min(T - 1, t + 16)):
                    is_bull_k = (env.csi300_gt_ma60[k] and env.chinext_gt_ma20[k]) or (env.amt_ratio20[k] >= 1.30 and env.chinext_gt_ma20[k])
                    if is_bull_k or raw_mask[k]:
                        active_t[k] = True
                        target_slots[k] = max(target_slots[k], s_cnt)
                        is_relay[k] = True
    else:
        raise ValueError(f"Unknown entry_mode: {entry_mode}")

    return active_t, target_slots, is_relay


def simulate_policy_bottom(
    env: MktEnv,
    trigger_name: str,
    archetype: str,
    entry_mode: str = "T1_Only",
    slot_mode: str = "Slots_2",
    gap_lo: float = -0.025,
    gap_hi: float = 0.055,
    exit_mode: str = "Fixed_20d",
    exit_params: dict | None = None,
    stage2_archetype: str | None = None,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_relay_up: float = 0.65,
    relay_gap: int = 5,
    allow_swap_weak: bool = False,
) -> dict:
    """Exact daily-MTM A-share T+1 portfolio backtest."""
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
        # 1) 09:30 Morning open: process pending exits first, then open new positions from t-1 close signals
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
                        c300_c = env.csi300_close[t - 1] if t > p["entry_t"] else env.csi300_close[t]
                        # CSI300 over [entry_t 09:30 open -> exit_t 09:30/prev close]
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
                        })
                        cd = 1 if p["exit_reason"].startswith(("Fixed_", "SWAP", "STAGE1")) else 3
                        cooldown_until[j] = t + cd
                    else:
                        still.append(p)
                else:
                    still.append(p)
            positions = still

            # Swap-weak during Win5_Backfill_Swap if enabled
            if allow_swap_weak and active_t[t - 1] and len(positions) > 0:
                pass  # handled below at close t-1 via pending_exit

            tgt_slots = int(target_slots[t - 1])
            slots_free = tgt_slots - len(positions)
            if slots_free > 0 and active_t[t - 1]:
                # Determine Stage 1 vs Stage 2 archetype
                use_arch = archetype
                if stage2_archetype is not None:
                    is_bull_now = (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]) or (env.amt_ratio20[t - 1] >= 1.35 and env.chinext_gt_ma20[t - 1])
                    if is_relay_t[t - 1] or is_bull_now:
                        use_arch = stage2_archetype

                cand_cols, cand_scs = env.get_candidates(t - 1, use_arch)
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
                            })

        # 2) Close of day t: MTM NAV & evaluate exit rules for t+1 open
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

        # Evaluate exits at t close (strictly hold_d >= 1 -> A-share T+1!)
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

            elif exit_mode.startswith("MA"):
                # Formats: MA5_1d, MA10_1d, MA10_2d, MA20_1d, MA20_2d, MA30_1d, MA30_2d, MA20_Reclaim_2d
                parts = exit_mode.split("_")
                mk = parts[0]
                mv = float(ma_map[mk][t, j])
                conf = int(parts[-1].replace("d", ""))
                grace = int(ep.get("grace", 3 if mk in ("MA5", "MA10") else 5))
                if np.isfinite(mv) and c_t >= mv:
                    p["reclaimed_ma"] = True
                if "Reclaim" in exit_mode:
                    if p["reclaimed_ma"]:
                        p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                        if p["below_ma_streak"] >= conf:
                            trig, reason = True, exit_mode
                    elif hold_d >= int(ep.get("max_wait_reclaim", 10)):
                        trig, reason = True, f"{exit_mode}_NO_RECLAIM"
                else:
                    if hold_d >= grace:
                        p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                        if p["below_ma_streak"] >= conf:
                            trig, reason = True, exit_mode

            elif exit_mode.startswith("Asym_"):
                hard_sl = float(ep.get("hard_sl", 0.09))
                be_trig = float(ep.get("be_trig", 0.12))
                be_floor = float(ep.get("be_floor", 0.005))
                w_trig = float(ep.get("w_trig", 0.25))
                w_trail = float(ep.get("w_trail", 0.12))
                t3_trig = float(ep.get("t3_trig", 9.99))
                t3_trail = float(ep.get("t3_trail", 0.15))
                ma_back = ep.get("ma_back", None)
                ma_conf = int(ep.get("ma_conf", 2))
                if peak_ret < be_trig:
                    if ret_c <= -hard_sl:
                        trig, reason = True, "ASYM_SL"
                elif peak_ret < w_trig:
                    if ret_c <= be_floor:
                        trig, reason = True, "ASYM_BE"
                elif peak_ret < t3_trig:
                    if c_t <= peak_c * (1.0 - w_trail):
                        trig, reason = True, "ASYM_WIDE"
                else:
                    if c_t <= peak_c * (1.0 - t3_trail):
                        trig, reason = True, "ASYM_T3"
                if (not trig) and (ma_back is not None) and peak_ret >= w_trig and hold_d >= 5:
                    mv = float(ma_map[ma_back][t, j])
                    p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                    if p["below_ma_streak"] >= ma_conf:
                        trig, reason = True, f"ASYM_{ma_back}"
                if (not trig) and int(ep.get("dead_days", 0)) > 0:
                    ddays = int(ep["dead_days"])
                    if hold_d >= ddays and peak_ret < float(ep.get("dead_max_pk", 0.15)):
                        trig, reason = True, f"ASYM_DEAD_{ddays}d"

            elif exit_mode.startswith("Climax_"):
                t_mult = float(ep.get("turn_mult", 2.5))
                clv_max = float(ep.get("clv_max", 0.334))
                min_pk = float(ep.get("min_pk", 0.15))
                tr_r = float(env.turn_ratio_20[t, j])
                clv_v = float(env.clv[t, j])
                if hold_d >= 3 and peak_ret >= min_pk and np.isfinite(tr_r) and tr_r > t_mult and np.isfinite(clv_v) and clv_v <= clv_max:
                    trig, reason = True, "CLIMAX_DIST"
                else:
                    # Fallback base (MA20 or Asym)
                    base_t = ep.get("base", "MA20_2d")
                    if base_t == "MA20_2d":
                        mv = float(env.ma20[t, j])
                        if hold_d >= 5:
                            p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                            if p["below_ma_streak"] >= 2:
                                trig, reason = True, "CLIMAX_MA20"
                    elif base_t == "Asym":
                        w_trail = float(ep.get("w_trail", 0.15))
                        if ret_c <= -float(ep.get("hard_sl", 0.09)) and peak_ret < 0.12:
                            trig, reason = True, "CLIMAX_SL"
                        elif peak_ret >= 0.15 and peak_ret < 0.30 and ret_c <= 0.005:
                            trig, reason = True, "CLIMAX_BE"
                        elif peak_ret >= 0.30 and c_t <= peak_c * (1.0 - w_trail):
                            trig, reason = True, "CLIMAX_WIDE"

            elif exit_mode.startswith("FastCut_"):
                fc_d = int(ep.get("fc_days", 4))
                fc_sl = float(ep.get("fc_sl", 0.07))
                base_h = int(ep.get("base_hold", 0))
                use_voldry = bool(ep.get("t3_voldry", False))
                if hold_d <= fc_d and ret_c <= -fc_sl:
                    trig, reason = True, f"FASTCUT_{fc_d}d"
                elif use_voldry and hold_d == 3 and env.amt_ratio20[t] < 1.05 and ret_c < 0.0:
                    trig, reason = True, "T3_VOLDRY"
                elif base_h > 0 and hold_d >= base_h:
                    trig, reason = True, f"FC_HOLD_{base_h}d"
                elif base_h == 0:
                    # Unlimited trend tail with Asym/MA20
                    if peak_ret >= 0.15 and peak_ret < 0.30 and ret_c <= 0.005:
                        trig, reason = True, "FC_BE"
                    elif peak_ret >= 0.30 and c_t <= peak_c * (1.0 - float(ep.get("w_trail", 0.15))):
                        trig, reason = True, "FC_WIDE"
                    elif hold_d >= 8:
                        mv = float(env.ma20[t, j])
                        p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                        if p["below_ma_streak"] >= 2:
                            trig, reason = True, "FC_MA20"

            elif exit_mode.startswith("RegimeAdapt_"):
                # Bull/Reversal vs Bear Policy Bounce!
                use_bull = is_bull_live if ep.get("dynamic_regime", True) else p["entry_is_bull"]
                bear_mode = ep.get("bear_mode", "Fixed_7d")
                bull_mode = ep.get("bull_mode", "Wide_Asym_MA20")
                fc_sl = float(ep.get("bear_sl", 0.08))
                if not use_bull:
                    # Bear policy bounce: fast profit lock!
                    if ret_c <= -fc_sl:
                        trig, reason = True, "BEAR_SL"
                    elif bear_mode.startswith("Fixed_"):
                        bh = int(bear_mode.split("_")[1].replace("d", ""))
                        if hold_d >= bh:
                            trig, reason = True, f"BEAR_FIXED_{bh}d"
                    elif bear_mode == "MA10_1d":
                        mv10 = float(env.ma10[t, j])
                        if hold_d >= 3 and np.isfinite(mv10) and c_t < mv10:
                            trig, reason = True, "BEAR_MA10"
                        elif hold_d >= 12 and ret_c < 0.08:
                            trig, reason = True, "BEAR_TIME12"
                    elif bear_mode == "Trail_BE10":
                        if peak_ret >= 0.10 and ret_c <= 0.01:
                            trig, reason = True, "BEAR_BE10"
                        elif peak_ret >= 0.18 and c_t <= peak_c * 0.92:
                            trig, reason = True, "BEAR_TRAIL8"
                        elif hold_d >= 10:
                            trig, reason = True, "BEAR_TIME10"
                else:
                    # Bull/Reversal super-wave: wide trend tracking!
                    w_trail = float(ep.get("bull_trail", 0.15))
                    bull_ma = ep.get("bull_ma", "MA20")
                    ma_conf = int(ep.get("bull_ma_conf", 2))
                    climax_on = bool(ep.get("bull_climax", False))
                    if climax_on and hold_d >= 3 and peak_ret >= 0.30 and float(env.turn_ratio_20[t, j]) > 2.8 and float(env.clv[t, j]) <= 0.333:
                        trig, reason = True, "BULL_CLIMAX"
                    elif peak_ret < 0.15:
                        if ret_c <= -float(ep.get("bull_sl", 0.09)):
                            trig, reason = True, "BULL_SL"
                    elif peak_ret < 0.30:
                        if ret_c <= float(ep.get("bull_be", 0.0)):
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

            elif exit_mode.startswith("TwoStage_"):
                chk_d = int(ep.get("chk_day", 5))
                promo_ret = float(ep.get("promo_ret", 0.06))
                if not p["promoted"]:
                    if ret_c <= -float(ep.get("s1_sl", 0.08)):
                        trig, reason = True, "STAGE1_SL"
                    elif hold_d >= chk_d:
                        if ret_c >= promo_ret:
                            p["promoted"] = True
                        else:
                            trig, reason = True, "STAGE1_EXIT"
                if p["promoted"] and not trig:
                    w_trail = float(ep.get("s2_trail", 0.15))
                    if c_t <= peak_c * (1.0 - w_trail):
                        trig, reason = True, "STAGE2_WIDE"
                    else:
                        mv = float(env.ma20[t, j])
                        p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                        if p["below_ma_streak"] >= 2 and peak_ret < 0.60:
                            trig, reason = True, "STAGE2_MA20"

            elif exit_mode.startswith("SectorBreak_"):
                gid = int(env.sw_l2[t, j])
                sec_ma = ep.get("sec_ma", "MA10")
                sec_weak = False
                if 0 <= gid < env.sw2_idx.shape[1]:
                    s_idx = float(env.sw2_idx[t, gid])
                    s_mv = float((env.sw2_ma10 if sec_ma == "MA10" else env.sw2_ma20)[t, gid])
                    if np.isfinite(s_idx) and np.isfinite(s_mv) and s_idx < s_mv:
                        sec_weak = True
                mv10 = float(env.ma10[t, j])
                stk_weak = np.isfinite(mv10) and c_t < mv10
                if ret_c <= -0.09:
                    trig, reason = True, "SEC_SL"
                elif hold_d >= 3 and sec_weak and stk_weak:
                    trig, reason = True, f"SEC_{sec_ma}_BREAK"
                elif peak_ret >= 0.25 and c_t <= peak_c * 0.85:
                    trig, reason = True, "SEC_WIDE"

            else:
                raise ValueError(f"Unknown exit_mode: {exit_mode}")

            # Optional Swap Weak inside Win5_Backfill_Swap
            if (not trig) and allow_swap_weak and active_t[t] and hold_d >= 3 and ret_c < 0.03:
                mv5 = float(env.ma5[t, j])
                if np.isfinite(mv5) and c_t < mv5:
                    trig, reason = True, "SWAP_WEAK"

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    # Close remaining open positions at end of sample (T-1)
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
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}


def compute_metrics(env: MktEnv, sim: dict, d_start: str, d_end: str) -> dict:
    """Compute exact D15 portfolio metrics + trade WR/PL + CSI300 excess + ex-Top2 over [d_start, d_end]."""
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

    # CSI300 calendar return over exact same [i0-1 .. i1] window
    c_base = env.csi300_close[i0 - 1] if i0 > 0 else env.csi300_open[i0]
    c_ret = (float(env.csi300_close[i1] / max(c_base, 1e-9) - 1.0)) * 100.0
    excess = tot_ret - c_ret

    tr = sim["trades"]
    if not tr.empty:
        tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy()
    else:
        tr_e = pd.DataFrame()

    if len(tr_e) > 0:
        r = tr_e["ret"].to_numpy(np.float64)
        wins = r[r > 0]
        losses = r[r <= 0]
        wr = float(np.mean(r > 0) * 100.0)
        mean_r = float(np.mean(r) * 100.0)
        pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)
        avg_hold = float(tr_e["hold_days"].mean())
        # Ex-top2 trade contribution approximation (scaled by inverse avg active slots or removing top 2 trades from NAV)
        r_sorted = np.sort(r)
        if len(r_sorted) > 2:
            ex2_nav_factor = float(sub_nav[-1])
            for _, row_t in tr_e.sort_values("ret", ascending=False).head(2).iterrows():
                af = float(row_t.get("alloc_frac", 1.0 / max(1, int(sim["active_days"][int(row_t["entry_t"])]))))
                ex2_nav_factor /= max(0.05, 1.0 + af * float(row_t["ret"]))
            ex2_pct = (ex2_nav_factor - 1.0) * 100.0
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


def summarize_run(env: MktEnv, sim: dict) -> dict:
    eras = {
        "Guard_16_20": ("2016-01-04", "2020-12-31"),
        "IS_21_24": ("2021-01-04", "2024-12-31"),
        "IS_16_24": ("2016-01-04", "2024-12-31"),
        "OOS_25_26": ("2025-01-02", "2026-11-26"),
        "Full_10Y": ("2016-01-04", "2026-11-26"),
    }
    out = {k: compute_metrics(env, sim, s, e) for k, (s, e) in eras.items()}
    ann = {}
    for yr in range(2016, 2027):
        ys = f"{yr}-01-01"
        ye = f"{yr}-12-31"
        ann[str(yr)] = compute_metrics(env, sim, ys, ye)
    out["Annual"] = ann
    return out
