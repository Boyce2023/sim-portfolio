#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_deep_probe_2016_2023.py
Deep diagnostic strictly on TRAINING PERIOD (2016-01-04 .. 2023-12-29).
Zero 2024-2026 peeking!
Inspects:
1) Year-by-year (2016..2023) PnL & win rate of S1, S2, S3, S4, P3_Relay, V21_Router
2) Why S1 wins (+163.3%) and what hurts S1, S2 (-12.7%), S4 (-2.4%)
3) Predictive value inside 2016-2023 of `prev_year_top50_pit` PM consensus & 2021-2023 W0-3 Flash/IR lead-lag
4) Exit discipline sensitivity (wide-rail MA30/no-early-stop/no-SW2-whipsaw) strictly on 2016-2023
"""
from __future__ import annotations
import os, sys, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM}/data"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W3_CACHE = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards/_cache"
V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P2_DIR = f"{V2_ROOT}/p2_exit_and_entry_floor"
A2_V2_DIR = f"{V2_ROOT}/astock2_v2_track"
V3_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p3_pure_long_hold_strategies"
V3_CACHE = f"{V3_DIR}/_cache"
V3_SCORE_DIR = f"{V3_CACHE}/scores_v3"
P2_AUTOPSY_TRUNC = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy/_cache/trunc2024"
CONS_PARQ = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/astock2_v3_reflection"

for _p in (V3_DIR, P2_DIR, f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common_v3 import get_grid_meta
from scorecards_v3 import STRAT_IDS_V3
from exit_engine_v3 import MarketArraysV3, simulate_pure_strategy_v3


class TruncMkt(MarketArraysV3):
    def __init__(self, meta: dict, T_cut: int):
        super().__init__(meta)
        self.T_e = T_cut
        self.dates = self.dates[:T_cut]
        self.growth_bear_5d = self.growth_bear_5d[:T_cut]
        self.cycle_bear_5d = self.cycle_bear_5d[:T_cut]
        self.s3_anchor_brk = self.s3_anchor_brk[:T_cut]


def main():
    meta = get_grid_meta()
    dates_full = meta["dates_ev"]
    T_cut = int(np.searchsorted(dates_full, "2023-12-31", side="right"))
    dates = dates_full[:T_cut]
    mkt = TruncMkt(meta, T_cut)
    codes_2b = meta["codes_2b"]
    i0_2b = meta["i0_2b"]
    T_2b_end = i0_2b + T_cut

    spec_p3 = json.load(open(f"{V3_DIR}/v3_pure_scorecards_spec.json", encoding="utf-8"))
    top30 = {}
    for sid in STRAT_IDS_V3:
        z = np.load(f"{V3_SCORE_DIR}/{sid}_top30.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        top30[sid] = [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_cut)]

    gates = {
        "S1_GrowthMainline": (mkt.gates_df["gate_s1"].to_numpy(int) == 1),
        "S2_CycleEnergyAero": (mkt.gates_df["gate_s2"].to_numpy(int) == 1),
        "S3_PolicyEvent": (mkt.gates_df["gate_s3"].to_numpy(int) == 1),
        "S4_FreshFaceRotation": (mkt.gates_df["gate_s4"].to_numpy(int) == 1),
    }

    # 1) Year-by-year breakdown of S1..S4 on 2016..2023
    print("=== 1) YEAR-BY-YEAR BREAKDOWN (2016-2023) OF P3 STRATEGIES ===")
    sims = {}
    for sid in STRAT_IDS_V3:
        cfg = spec_p3["winning_independent_configs"][sid]
        sim = simulate_pure_strategy_v3(
            mkt, top30[sid], gates[sid], cfg["exit_cfg"], n_slots=3,
            min_score_entry=float(cfg["min_score_entry"]), gap_lo=-0.03,
            gap_hi=0.04 if sid == "S3_PolicyEvent" else 0.045,
            buy_cost=0.00125, sell_cost=0.00175, strat_name=sid,
        )
        sims[sid] = sim
        tr = sim["trades"]
        print(f"\n[{sid}]")
        for yr in range(2016, 2024):
            m = (dates >= f"{yr}-01-01") & (dates <= f"{yr}-12-31")
            idx = np.flatnonzero(m)
            i0, i1 = int(idx[0]), int(idx[-1])
            base = sim["nav"][i0 - 1]
            y_ret = (sim["nav"][i1] / base - 1.0) * 100.0
            try_ = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)]
            n_t = len(try_)
            win_t = (try_["ret"] > 0).mean() * 100.0 if n_t else 0.0
            avg_t = try_["ret"].mean() * 100.0 if n_t else 0.0
            hold_t = try_["hold_days"].mean() if n_t else 0.0
            print(f"  {yr}: nav_ret={y_ret:+6.1f}% | n={n_t:2d} | win={win_t:4.1f}% | avg_tr={avg_t:+5.2f}% | hold={hold_t:4.1f}d")

    # 2) Inspect S1, S2, S4 trade features vs winning/losing in 2016-2023
    non_bj_idx = np.load(f"{P2_AUTOPSY_TRUNC}/non_bj_idx.npy")
    j_to_p2 = np.full(len(codes_2b), -1, dtype=np.int32)
    for p2i, j in enumerate(non_bj_idx):
        j_to_p2[j] = p2i
    hp_semi = np.load(f"{P2_AUTOPSY_TRUNC}/hp_semi.npy", mmap_mode="r")[:T_cut]
    r250d = np.load(f"{V3_CACHE}/ret_250d.npy", mmap_mode="r")[:T_cut]
    sw_l2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0_2b:T_2b_end]
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        sw2_names = json.load(f)["sw2"]

    # Build strict PIT prev_year_top50_pit lookup (pit_avail_date <= T-1)
    cons_all = pd.read_parquet(CONS_PARQ)
    cons_pit = cons_all[(cons_all["pool_type"] == "prev_year_top50_pit") & (cons_all["pit_avail_date"] <= "2023-12-31")].copy()
    cons_pit = cons_pit.sort_values(["pit_avail_date", "quarter"])

    # Map each trading day t to latest available quarter in cons_pit
    avail_q_dates = sorted(cons_pit[["quarter", "pit_avail_date"]].drop_duplicates().to_records(index=False), key=lambda x: x[1])
    q_stock_map = {}
    q_sw2_top_map = {}
    for q_s, grp in cons_pit.groupby("quarter"):
        d_s = {}
        for r in grp.itertuples(index=False):
            d_s[str(r.stock_code).zfill(6)] = (int(r.n_top_pm_hold), int(r.n_top_pm_new_or_heavy_add), float(r.sum_weight_chg_pp), float(r.sum_nav_weight))
        q_stock_map[q_s] = d_s
        sw2_g = grp.groupby("sw2_2021")["n_top_pm_new_or_heavy_add"].sum().sort_values(ascending=False)
        q_sw2_top_map[q_s] = set(sw2_g.head(8).index.tolist())

    # Load W0-3 <= 2023-12-31
    fh = pd.read_parquet(
        f"{DATA_DIR}/pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "inst_ind_lead_z_t1", "retail_lag_z_t1", "inst_lead_minus_retail_lag_t1", "early_inst_golden_flag_t1", "mainline_20d_z120_t1"],
    )
    fh23 = fh[(fh["trade_date"] <= "2023-12-31") & (fh["theme_layer"] == "SW2")]
    fh_map = {
        (str(r.trade_date), str(r.theme_name)): (r.inst_ind_lead_z_t1, r.retail_lag_z_t1, r.inst_lead_minus_retail_lag_t1, r.early_inst_golden_flag_t1, r.mainline_20d_z120_t1)
        for r in fh23.itertuples(index=False)
    }

    # Check PM-PIT & W0-3 correlation with trade returns across S1, S2, S4 in 2016-2023
    print("\n=== 2) FEATURE CORRELATION WITH TRADE RETURNS IN 2016-2023 (S1, S2, S4) ===")
    for sid in ("S1_GrowthMainline", "S2_CycleEnergyAero", "S4_FreshFaceRotation"):
        tr = sims[sid]["trades"]
        tr = tr[tr["entry_t"].map(lambda x: dates[int(x)] >= "2016-01-04")].copy()
        rows_f = []
        for r in tr.itertuples(index=False):
            tsig = max(0, int(r.entry_t) - 1)
            dt_s = str(dates[tsig])
            j = int(r.j)
            c6 = str(codes_2b[j])
            p2i = int(j_to_p2[j])
            hp_s = float(hp_semi[tsig, p2i]) if p2i >= 0 else 0.0
            r250_v = float(r250d[tsig, j]) if np.isfinite(r250d[tsig, j]) else 0.0
            g2 = int(sw_l2[tsig, j])
            s2_n = sw2_names[g2] if 0 <= g2 < len(sw2_names) else "未知"

            # Latest PIT quarter where pit_avail_date <= dt_s
            latest_q = None
            for q_s, pd_s in avail_q_dates:
                if pd_s <= dt_s:
                    latest_q = q_s
            pm_add = 0
            pm_hold = 0
            pm_sw2_top8 = False
            if latest_q is not None:
                info = q_stock_map[latest_q].get(c6)
                if info:
                    pm_hold, pm_add = info[0], info[1]
                pm_sw2_top8 = s2_n in q_sw2_top_map[latest_q]

            lmr, rl, il, gf, mz = (np.nan, np.nan, np.nan, np.nan, np.nan)
            if dt_s >= "2021-01-20" and (dt_s, s2_n) in fh_map:
                il, rl, lmr, gf, mz = fh_map[(dt_s, s2_n)]

            rows_f.append({
                "ret": float(r.ret),
                "hold_days": int(r.hold_days),
                "reason": str(r.reason),
                "hp_semi": hp_s,
                "r250": r250_v,
                "pm_add": pm_add,
                "pm_hold": pm_hold,
                "pm_sw2_top8": pm_sw2_top8,
                "lmr": lmr,
                "rl": rl,
                "il": il,
                "gf": gf,
                "mz": mz,
            })
        df_t = pd.DataFrame(rows_f)
        print(f"\n[{sid}] total={len(df_t)} trades | win={(df_t['ret']>0).mean()*100:.1f}% | mean={df_t['ret'].mean()*100:+.2f}%")
        print("  By pm_add>=1:", df_t.groupby(df_t["pm_add"] >= 1)["ret"].agg(["count", lambda x: (x > 0).mean() * 100, lambda x: x.mean() * 100]).round(2).to_dict("index"))
        print("  By pm_sw2_top8:", df_t.groupby("pm_sw2_top8")["ret"].agg(["count", lambda x: (x > 0).mean() * 100, lambda x: x.mean() * 100]).round(2).to_dict("index"))
        print("  By hp_semi<12 & r250<0.8:", df_t.groupby((df_t["hp_semi"] < 12.0) & (df_t["r250"] < 0.80))["ret"].agg(["count", lambda x: (x > 0).mean() * 100, lambda x: x.mean() * 100]).round(2).to_dict("index"))
        df_21 = df_t[df_t["lmr"].notna()]
        if len(df_21) >= 6:
            print("  2021-2023 W0-3 lmr>=0:", df_21.groupby(df_21["lmr"] >= 0.0)["ret"].agg(["count", lambda x: (x > 0).mean() * 100, lambda x: x.mean() * 100]).round(2).to_dict("index"))
            print("  2021-2023 W0-3 retail_lag<=1.0:", df_21.groupby(df_21["rl"] <= 1.0)["ret"].agg(["count", lambda x: (x > 0).mean() * 100, lambda x: x.mean() * 100]).round(2).to_dict("index"))
        print("  By exit_reason:", df_t.groupby("reason")["ret"].agg(["count", lambda x: (x > 0).mean() * 100, lambda x: x.mean() * 100]).round(2).to_dict("index"))


if __name__ == "__main__":
    main()
