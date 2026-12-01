#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Exact causal T+1 price-matrix simulator and D15 evaluator for V22.0 x V3.0 Q3."""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
BASE = SIM / "backtests_astock" / "v22_cross_v3_fusion_20261201"
P3_DIR = SIM / "backtests_astock" / "v22_grand_convergence_20261126" / "p3_v22_grand_assembly"
V3_DIR = SIM / "backtests_astock" / "v3_long_term_strategy"
NF_DIR = SIM / "backtests_astock" / "inst_beta_v4_refinery" / "v5_single_slot_sniper" / "s2_single_slot_nofin" / "_cache_nofin_full"

TRD_DAYS_YEAR = 242.0
C_BUY = 0.00125
C_SELL = 0.00175
COST_RT = 0.003

WINDOWS = [
    ("FULL_5Y", "2021-11-16", "2026-11-16"),
    ("IS", "2021-11-16", "2024-06-30"),
    ("OOS", "2024-07-01", "2026-11-16"),
    ("LAST_3Y", "2023-11-16", "2026-11-16"),
    ("Y2025_2026", "2025-01-01", "2026-11-16"),
    ("Y2022", "2022-01-01", "2022-12-31"),
    ("Y2023", "2023-01-01", "2023-12-31"),
    ("Y2024", "2024-01-01", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("Y2026", "2026-01-01", "2026-11-16"),
]


class Q3Env:
    """Read-only market price matrices, trade ledgers, and 5Y daily panel."""

    def __init__(self):
        self.df = pd.read_parquet(BASE / "data" / "daily_v22_v3_complement.parquet")
        self.cal = self.df["date"].astype(str).tolist()
        self.T = len(self.cal)
        self.d2i = {d: i for i, d in enumerate(self.cal)}
        self.csi300_ret = self.df["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)

        self.dates_nf = np.load(NF_DIR / "dates.npy", allow_pickle=True).astype(str)
        self.codes_nf = np.load(NF_DIR / "codes.npy", allow_pickle=True).astype(str)
        nf_d2i = {d: i for i, d in enumerate(self.dates_nf)}
        self.c2i = {c: i for i, c in enumerate(self.codes_nf)}
        nf_idx = np.array([nf_d2i[d] for d in self.cal], dtype=np.int32)

        # Slice NF matrices directly onto the 1212-day calendar for fast memory-safe access
        self.ao = np.array(np.load(NF_DIR / "adj_open.npy", mmap_mode="r")[nf_idx], dtype=np.float64)
        self.ac = np.array(np.load(NF_DIR / "adj_close.npy", mmap_mode="r")[nf_idx], dtype=np.float64)
        self.buy_ok = np.array(np.load(NF_DIR / "buyable_day.npy", mmap_mode="r")[nf_idx], dtype=bool)
        self.sell_ok = np.array(np.load(NF_DIR / "sellable_day.npy", mmap_mode="r")[nf_idx], dtype=bool)

        # Load V22 champion trades & reconcile exact daily MTM step returns (matching step0b)
        v22 = pd.read_csv(P3_DIR / "v22_trades_champion.csv")
        v22["buy_date"] = pd.to_datetime(v22["buy_date"]).dt.strftime("%Y-%m-%d")
        v22["exit_date"] = pd.to_datetime(v22["exit_date"]).dt.strftime("%Y-%m-%d")
        v22["code6"] = v22["code"].astype(str).str.zfill(6)
        self.v22_df = v22
        self.v22_trades, self.v22_by_buy = self._build_v22_trades(v22)
        self.v22_overnight_held = self._build_v22_overnight()

        # Load V3 trades
        self.v3_dfs = {}
        self.v3_sched = {}
        for k, fn in [
            ("POLICY", "trades_5y_policy_v3.csv"),
            ("ROTATION", "trades_5y_rotation_v3.csv"),
            ("MAINTREND", "trades_5y_maintrend_v3.csv"),
            ("SLOT1", "trades_5y_slot1_policy_rot_v3.csv"),
        ]:
            t = pd.read_csv(V3_DIR / fn)
            for c in ("signal_date", "entry_date", "exit_date"):
                t[c] = pd.to_datetime(t[c]).dt.strftime("%Y-%m-%d")
            t["code6"] = t["code"].astype(str).str.zfill(6)
            self.v3_dfs[k] = t
            self.v3_sched[k] = self._build_v3_sched(t)

        self.v3_sched["COMB_A3B"] = self._build_comb_a3b_sched()

    def _build_v22_trades(self, v22: pd.DataFrame):
        trades = []
        by_buy = {}
        for tid, r in v22.reset_index(drop=True).iterrows():
            bi = self.d2i[r["buy_date"]]
            ei = self.d2i[r["exit_date"]]
            ci = self.c2i[r["code6"]]
            tot_ret = float(r["net_ret"])
            nav_sim = 1.0
            steps = {}
            p_in = float(self.ao[bi, ci])
            for k, j in enumerate(range(bi, ei + 1)):
                if k == 0 and bi == ei:
                    rk = tot_ret
                elif k == 0:
                    rk = float(self.ac[j, ci]) / p_in - 1.0 - COST_RT / 2.0
                elif j == ei:
                    rk = (1.0 + tot_ret) / nav_sim - 1.0
                else:
                    rk = float(self.ac[j, ci]) / float(self.ac[j - 1, ci]) - 1.0
                nav_sim *= (1.0 + rk)
                steps[j] = rk
            tr = {
                "tid": int(tid), "bi": bi, "ei": ei,
                "buy_date": r["buy_date"], "exit_date": r["exit_date"],
                "buy_hhmm": float(r["buy_hhmm"]), "exit_hhmm": float(r["exit_hhmm"]),
                "code6": r["code6"], "name": str(r["name"]), "strategy": str(r["strategy"]),
                "net_ret": tot_ret, "steps": steps,
            }
            trades.append(tr)
            by_buy[bi] = tr
        return trades, by_buy

    def _build_v22_overnight(self) -> np.ndarray:
        """True on day t if V22 holds a position entering day t (i.e. bi < t <= ei)."""
        arr = np.zeros(self.T, dtype=bool)
        for tr in self.v22_trades:
            for j in range(tr["bi"] + 1, tr["ei"] + 1):
                arr[j] = True
        return arr

    def _build_v3_sched(self, df_t: pd.DataFrame) -> dict[int, dict]:
        """For each day t, map active V3 trade: fresh entry_idx==t or midhold entry_idx < t < exit_idx."""
        sched = {}
        for tid, r in df_t.reset_index(drop=True).iterrows():
            ei = self.d2i[r["entry_date"]]
            xi = self.d2i[r["exit_date"]]
            ci = self.c2i[r["code6"]]
            info = {
                "tid": int(tid), "strat": str(r["orig_strat"]), "code6": r["code6"],
                "name": str(r["name"]), "m": ci, "entry_idx": ei, "exit_idx": xi,
                "entry_date": r["entry_date"], "exit_date": r["exit_date"],
                "excess_score": int(r["excess_score"]), "ret_pct": float(r["ret_pct"]),
            }
            for j in range(ei, xi):
                sched[j] = {**info, "is_fresh_entry": (j == ei)}
        return sched

    def _build_comb_a3b_sched(self) -> dict[int, dict]:
        """Causal non-overlapping 100% single-slot union of S1, S2, S3 picking highest excess_score."""
        all_t = pd.concat([self.v3_dfs["POLICY"], self.v3_dfs["ROTATION"], self.v3_dfs["MAINTREND"]], ignore_index=True)
        pri = {"S1": 3, "S3": 2, "S2": 1}
        all_t["pri"] = all_t["orig_strat"].map(pri).fillna(0)
        all_t = all_t.sort_values(["entry_date", "excess_score", "pri"], ascending=[True, False, False])
        picked = []
        cur_exit = ""
        for _, r in all_t.iterrows():
            if cur_exit and r["entry_date"] < cur_exit:
                continue
            picked.append(r)
            cur_exit = r["exit_date"]
        return self._build_v3_sched(pd.DataFrame(picked))
