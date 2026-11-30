#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_32q_autopsy_2016_2023.py
Strictly isolated TRAINING PERIOD ONLY (2016-01-04 .. 2023-12-29, 32 quarters).
ZERO access to 2024-2026 data!

1) Runs BOTH baselines on 2016-2023 (3-slot, 30bps RT, pure open executable):
   - V2.1 Regime_Router (with VALVE_OFF_CASH & E7_Hybrid_Champion)
   - P3 Pure Long-Hold PriorityRelay (S2 > S1 > S3 > S4, no 1d valve kill) + individual S1..S4
2) Produces 3 Error Anatomy Tables strictly on 2016-2023:
   - Table A: missed_new_dragons_2016_2023.csv
   - Table B: false_positives_2016_2023.csv
   - Table C: premature_exits_2016_2023.csv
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
C1_FAC_DIR = f"{W3_CACHE}/1c_factors"
W3_ALT_DIR = f"{W3_CACHE}/alt_factors"
V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P4_DIR = f"{V2_ROOT}/p4_v21_final"
P2_DIR = f"{V2_ROOT}/p2_exit_and_entry_floor"
A2_V2_DIR = f"{V2_ROOT}/astock2_v2_track"
V3_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p3_pure_long_hold_strategies"
V3_CACHE = f"{V3_DIR}/_cache"
V3_SCORE_DIR = f"{V3_CACHE}/scores_v3"
V21_SCORE_DIR = f"{P4_DIR}/_cache/scores_v21"
P2_AUTOPSY_TRUNC = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy/_cache/trunc2024"

OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/astock2_v3_reflection"
CACHE_DIR = f"{OUT_DIR}/_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

for _p in (V3_DIR, P2_DIR, f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common_v3 import get_grid_meta, check_mem
from scorecards_v3 import STRAT_IDS_V3
from exit_engine_v2 import simulate_portfolio_v2, E7_CHAMPION_DEFAULTS
from exit_engine_v3 import MarketArraysV3, simulate_pure_strategy_v3, simulate_priority_relay_v3


class TruncMarketArraysV3(MarketArraysV3):
    """Restricts MarketArraysV3 strictly to `t <= T_cut - 1` (2023-12-29) so zero 2024-2026 exists."""
    def __init__(self, meta: dict, T_cut: int):
        super().__init__(meta)
        self.T_e = T_cut
        self.dates = self.dates[:T_cut]
        self.growth_bear_5d = self.growth_bear_5d[:T_cut]
        self.cycle_bear_5d = self.cycle_bear_5d[:T_cut]
        self.s3_anchor_brk = self.s3_anchor_brk[:T_cut]


def calc_train_metrics(sim_res: dict, mkt: TruncMarketArraysV3, csi500_c: np.ndarray, start: str, end: str, n_slots: int) -> dict:
    dates = mkt.dates
    mask = (dates >= start) & (dates <= end)
    idx = np.flatnonzero(mask)
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0:i1 + 1] / max(base_nav, 1e-12)
    tot = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0)
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1:i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    mdd = float(np.min(np.concatenate(([1.0], sub_nav)) / pk - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    exp = float((sim_res["active_days"][i0:i1 + 1] > 0).mean() * 100.0)

    tr = sim_res["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if (tr is not None and not tr.empty) else pd.DataFrame()
    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        win_p = float((r_arr > 0).mean() * 100.0)
        pay = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        rs = np.sort(r_arr)
        ex2 = float(np.prod(1.0 + rs[:-2] / float(n_slots)) - 1.0) if len(rs) > 2 else 0.0
        avg_hold = float(tr_e["hold_days"].mean())
    else:
        win_p, pay, ex2, avg_hold = 0.0, np.nan, 0.0, 0.0

    c300 = mkt.bm["csi300_close"]
    b300_base = c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]
    b300_tot = float(c300[i1] / max(b300_base, 1e-9) - 1.0)
    b500_base = csi500_c[i0 - 1] if i0 > 0 else csi500_c[i0]
    b500_tot = float(csi500_c[i1] / max(b500_base, 1e-9) - 1.0)

    return {
        "tot_ret_pct": round(tot * 100.0, 2),
        "ex_csi300_pct": round((tot - b300_tot) * 100.0, 2),
        "ex_csi500_pct": round((tot - b500_tot) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "exposure_pct": round(exp, 1),
        "n_trades": int(len(tr_e)),
        "win_pct": round(win_p, 1),
        "payoff": round(pay, 2) if np.isfinite(pay) else None,
        "avg_hold_d": round(avg_hold, 1),
        "ex_top2_pct": round(ex2 * 100.0, 2),
    }


def main():
    t0 = time.time()
    meta = get_grid_meta()
    dates_full = meta["dates_ev"]
    T_cut = int(np.searchsorted(dates_full, "2023-12-31", side="right"))
    dates = dates_full[:T_cut]
    assert dates[-1] <= "2023-12-31"

    mkt = TruncMarketArraysV3(meta, T_cut)
    codes_2b = meta["codes_2b"]
    i0_2b = meta["i0_2b"]
    T_2b_end = i0_2b + T_cut

    # Benchmarks strictly <= 2023-12-29
    a2_vp = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet")
    a2_vp = a2_vp[a2_vp["date"] <= "2023-12-31"].copy()
    a2_m = pd.DataFrame({"date": dates}).merge(a2_vp[["date", "csi500_close", "v2_fusion_p1_a2"]], on="date", how="left")
    csi500_c = a2_m["csi500_close"].ffill().to_numpy(dtype=np.float64)
    v2_fus = (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)

    # Stock names & SW vocab
    names = {}
    sm_path = f"{W3_CACHE}/stock_names_map.json"
    if os.path.exists(sm_path):
        for k, v in json.load(open(sm_path, encoding="utf-8")).items():
            names[str(k).zfill(6)] = str(v)
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    sw2_names = vocab["sw2"]
    sw3_names = vocab["sw3"]
    unk2, unk3 = int(vocab["unk2"]), int(vocab["unk3"])

    # Load P3 spec (configs only, zero OOS usage) & P3 top30 strictly [:T_cut]
    spec_p3 = json.load(open(f"{V3_DIR}/v3_pure_scorecards_spec.json", encoding="utf-8"))
    top30_p3 = {}
    for sid in STRAT_IDS_V3:
        z = np.load(f"{V3_SCORE_DIR}/{sid}_top30.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        top30_p3[sid] = [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_cut)]

    gates_p3 = {
        "S1_GrowthMainline": (mkt.gates_df["gate_s1"].to_numpy(int) == 1),
        "S2_CycleEnergyAero": (mkt.gates_df["gate_s2"].to_numpy(int) == 1),
        "S3_PolicyEvent": (mkt.gates_df["gate_s3"].to_numpy(int) == 1),
        "S4_FreshFaceRotation": (mkt.gates_df["gate_s4"].to_numpy(int) == 1),
    }
    strat_specs_p3 = {
        sid: {
            "cands": top30_p3[sid],
            "gate": gates_p3[sid],
            "min_score": float(spec_p3["winning_independent_configs"][sid]["min_score_entry"]),
            "gap_lo": -0.03,
            "gap_hi": 0.04 if sid == "S3_PolicyEvent" else 0.045,
            "exit_cfg": spec_p3["winning_independent_configs"][sid]["exit_cfg"],
        }
        for sid in STRAT_IDS_V3
    }
    prio_p3 = spec_p3["priority_order"]

    # Load V2.1 Regime_Router strictly [:T_cut]
    z_r = np.load(f"{V21_SCORE_DIR}/Regime_Router_top30.npz")
    r_cols, r_scs, r_ptr = z_r["cols"], z_r["scores"], z_r["ptr"]
    top30_v21 = [(r_cols[r_ptr[t]:r_ptr[t + 1]], r_scs[r_ptr[t]:r_ptr[t + 1]]) for t in range(T_cut)]
    mat_v21 = np.load(f"{V21_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")[:T_cut]

    # Run Baselines on 2016-2023 (and full 2015-2023)
    print("=== BASELINE PERFORMANCE (2016-01-04 .. 2023-12-29, 3-slot, 30bps RT) ===", flush=True)
    sim_v21 = simulate_portfolio_v2(
        mkt, top30_v21, mat_v21, v2_fus, n_slots=3,
        exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0,
        buy_cost=0.00125, sell_cost=0.00175, exit_params=dict(E7_CHAMPION_DEFAULTS),
        valve_cash_exit=True, valve_off_confirm_days=1,
    )
    sim_p3_relay = simulate_priority_relay_v3(
        mkt, prio_p3, strat_specs_p3, n_slots=3, buy_cost=0.00125, sell_cost=0.00175, relay_name="P3_Relay"
    )
    sims_p3_ind = {}
    for sid in STRAT_IDS_V3:
        sp = strat_specs_p3[sid]
        sims_p3_ind[sid] = simulate_pure_strategy_v3(
            mkt, sp["cands"], sp["gate"], sp["exit_cfg"], n_slots=3,
            min_score_entry=sp["min_score"], gap_lo=sp["gap_lo"], gap_hi=sp["gap_hi"],
            buy_cost=0.00125, sell_cost=0.00175, strat_name=sid,
        )

    baseline_metrics = {}
    for lbl, s_obj in [("V21_Router_3sl", sim_v21), ("P3_Relay_3sl", sim_p3_relay)] + [(sid, sims_p3_ind[sid]) for sid in STRAT_IDS_V3]:
        m_16_23 = calc_train_metrics(s_obj, mkt, csi500_c, "2016-01-04", "2023-12-29", 3)
        m_16_20 = calc_train_metrics(s_obj, mkt, csi500_c, "2016-01-04", "2020-12-31", 3)
        m_21_23 = calc_train_metrics(s_obj, mkt, csi500_c, "2021-01-04", "2023-12-29", 3)
        baseline_metrics[lbl] = {"2016_2023": m_16_23, "2016_2020": m_16_20, "2021_2023": m_21_23}
        print(f"  {lbl:22s} | 16-23={m_16_23['tot_ret_pct']:+6.1f}% ex300={m_16_23['ex_csi300_pct']:+6.1f}% ex500={m_16_23['ex_csi500_pct']:+6.1f}% | MDD={m_16_23['mdd_pct']:6.1f}% Sh={m_16_23['sharpe']:4.2f} Cal={m_16_23['calmar']:4.2f} Win={m_16_23['win_pct']:4.1f}% Hold={m_16_23['avg_hold_d']:4.1f}d n={m_16_23['n_trades']}", flush=True)

    # =========================================================================
    # Load feature handles (<= T_cut ONLY) for forensic Table A, B, C attribution
    # =========================================================================
    non_bj_idx = np.load(f"{P2_AUTOPSY_TRUNC}/non_bj_idx.npy")
    j_to_p2 = np.full(len(codes_2b), -1, dtype=np.int32)
    for p2i, j in enumerate(non_bj_idx):
        j_to_p2[j] = p2i

    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0_2b:T_2b_end]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0_2b:T_2b_end]
    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0_2b:T_2b_end]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0_2b:T_2b_end]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0_2b:T_2b_end] / np.float32(1e8)
    amt5 = np.load(f"{V3_CACHE}/amt5_yi.npy", mmap_mode="r")[:T_cut]
    amt20_60 = np.load(f"{W3_CACHE}/amt20_60_ratio.npy", mmap_mode="r")[:T_cut]
    amt_spk = np.load(f"{W3_CACHE}/amt_spike_t0.npy", mmap_mode="r")[:T_cut]
    zt_5d = np.load(f"{W3_CACHE}/zt_cnt_5d.npy", mmap_mode="r")[:T_cut]
    r20d = np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0_2b:T_2b_end]
    r250d = np.load(f"{V3_CACHE}/ret_250d.npy", mmap_mode="r")[:T_cut]
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0_2b:T_2b_end]
    ma20 = np.load(f"{W3_CACHE}/ma_20.npy", mmap_mode="r")[:T_cut]
    sw2_cls_vec = np.load(f"{V3_CACHE}/sw2_class.npy")
    sw_l2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0_2b:T_2b_end]
    sw_l3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0_2b:T_2b_end]
    sw2_idx = np.load(f"{V3_CACHE}/sw2_idx.npy", mmap_mode="r")[:T_cut]
    sw2_ma20 = np.load(f"{V3_CACHE}/sw2_ma20.npy", mmap_mode="r")[:T_cut]
    sw2_ex20 = np.load(f"{V3_CACHE}/sw2_ex20_300.npy", mmap_mode="r")[:T_cut]
    sw2_ign_v3 = np.load(f"{V3_CACHE}/trunc2024_sw2_ignit_v3.npy", mmap_mode="r")[:T_cut]
    sw3_ign_v3 = np.load(f"{V3_CACHE}/trunc2024_sw3_ignit_v3.npy", mmap_mode="r")[:T_cut]
    sw3_idx = np.load(f"{V3_CACHE}/sw3_idx.npy", mmap_mode="r")[:T_cut]
    sw3_ma20 = np.load(f"{V3_CACHE}/sw3_ma20.npy", mmap_mode="r")[:T_cut]
    sw3_ex20 = np.load(f"{V3_CACHE}/sw3_ex20_300.npy", mmap_mode="r")[:T_cut]
    in3_r20 = np.load(f"{W3_CACHE}/in_sw3_ret20_rank.npy", mmap_mode="r")[:T_cut]
    in3_r5 = np.load(f"{W3_CACHE}/in_sw3_ret5_rank.npy", mmap_mode="r")[:T_cut]
    pit_u_star = np.load(f"{P4_DIR}/_cache/pit_unprofitable_star_20241231.npy", mmap_mode="r")[:T_cut]
    hp_semi_p2 = np.load(f"{P2_AUTOPSY_TRUNC}/hp_semi.npy", mmap_mode="r")[:T_cut]
    gm_trap = np.load(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy", mmap_mode="r")[:T_cut]
    gm_qoq = np.load(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy", mmap_mode="r")[:T_cut]
    ocf_np = np.load(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", mmap_mode="r")[:T_cut]
    np_qoq = np.load(f"{C1_FAC_DIR}/f1_np_qoq.npy", mmap_mode="r")[:T_cut]
    rev_qy = np.load(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy", mmap_mode="r")[:T_cut]
    xq60 = np.load(f"{V2_ROOT}/p3_scorecards_v2/_cache/alt_v2/f4_xq_cnt_60d.npy", mmap_mode="r")[:T_cut]
    xqcov = np.load(f"{V2_ROOT}/p3_scorecards_v2/_cache/alt_v2/f4_xq_cov_flag.npy", mmap_mode="r")[:T_cut]

    # Also load W0-3 pit_flash_ir_industry_heat (SW2 layer, <= 2023-12-31) using *_t1 columns!
    fh = pd.read_parquet(
        f"{DATA_DIR}/pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "inst_ind_lead_z_t1", "retail_lag_z_t1", "inst_lead_minus_retail_lag_t1",
            "early_inst_golden_flag_t1", "mainline_20d_z120_t1", "flash_avail_flag",
        ],
    )
    fh23 = fh[(fh["trade_date"] <= "2023-12-31") & (fh["theme_layer"] == "SW2")].copy()
    fh_lookup = {}
    for r in fh23.itertuples(index=False):
        fh_lookup[(str(r.trade_date), str(r.theme_name))] = (
            float(r.inst_ind_lead_z_t1) if pd.notna(r.inst_ind_lead_z_t1) else np.nan,
            float(r.retail_lag_z_t1) if pd.notna(r.retail_lag_z_t1) else np.nan,
            float(r.inst_lead_minus_retail_lag_t1) if pd.notna(r.inst_lead_minus_retail_lag_t1) else np.nan,
            float(r.early_inst_golden_flag_t1) if pd.notna(r.early_inst_golden_flag_t1) else 0.0,
            float(r.mainline_20d_z120_t1) if pd.notna(r.mainline_20d_z120_t1) else np.nan,
        )

    # Prebuild quick Top-10 sets per day for V2.1 and P3
    v21_top10_raw = [set(cols[:10].tolist()) for cols, _ in top30_v21]
    v21_top10_open = [set(cols[:10].tolist()) if v2_fus[t] else set() for t, (cols, _) in enumerate(top30_v21)]
    v21_top5_open = [set(cols[:5].tolist()) if v2_fus[t] else set() for t, (cols, _) in enumerate(top30_v21)]

    p3_top10_raw = []
    p3_top10_open = []
    p3_top5_open = []
    for t in range(T_cut):
        s_raw, s_open, s_open5 = set(), set(), set()
        for sid in STRAT_IDS_V3:
            c_arr, sc_arr = top30_p3[sid][t]
            fl = strat_specs_p3[sid]["min_score"]
            valid_c = [int(c) for c, s in zip(c_arr, sc_arr) if s >= fl]
            s_raw.update(valid_c[:10])
            if gates_p3[sid][t]:
                s_open.update(valid_c[:10])
                s_open5.update(valid_c[:5])
        p3_top10_raw.append(s_raw)
        p3_top10_open.append(s_open)
        p3_top5_open.append(s_open5)

    # Traded sets per strategy
    tr_v21 = sim_v21["trades"].copy()
    tr_v21_2016 = tr_v21[tr_v21["entry_t"].map(lambda x: dates[int(x)] >= "2016-01-04")].copy()
    tr_p3 = sim_p3_relay["trades"].copy()
    tr_p3_2016 = tr_p3[tr_p3["entry_t"].map(lambda x: dates[int(x)] >= "2016-01-04")].copy()

    # Load True PM Winners (2016-2023)
    df_win = pd.read_parquet(f"{OUT_DIR}/pm_true_winners_2016_2023.parquet")

    # =========================================================================
    # TABLE A: MISSED NEW DRAGONS (2016-2023)
    # =========================================================================
    missed_rows = []
    captured_p3_cnt = 0
    captured_v21_cnt = 0

    for w in df_win.itertuples(index=False):
        j = int(w.j)
        p2i = int(j_to_p2[j])
        t0_q, t1_q = int(w.t0_q), int(w.t1_q)
        in_v21_raw = any(j in v21_top10_raw[t] for t in range(t0_q, t1_q + 1))
        in_v21_open = any(j in v21_top10_open[t] for t in range(t0_q, t1_q + 1))
        in_p3_raw = any(j in p3_top10_raw[t] for t in range(t0_q, t1_q + 1))
        in_p3_open = any(j in p3_top10_open[t] for t in range(t0_q, t1_q + 1))
        traded_v21 = bool(((tr_v21_2016["j"] == j) & (tr_v21_2016["entry_t"] >= t0_q) & (tr_v21_2016["entry_t"] <= min(T_cut - 1, t1_q + 20))).any())
        traded_p3 = bool(((tr_p3_2016["j"] == j) & (tr_p3_2016["entry_t"] >= t0_q) & (tr_p3_2016["entry_t"] <= min(T_cut - 1, t1_q + 20))).any())

        if in_v21_open:
            captured_v21_cnt += 1
        if in_p3_open:
            captured_p3_cnt += 1

        if in_p3_open and in_v21_open:
            continue  # captured by both blind Top-10s

        # Diagnose exact daily blockers over [t0_q .. t1_q] for P3 (and V2.1)
        reason_counts = {}
        best_v21_sc = float(np.max(mat_v21[t0_q:t1_q + 1, j]))
        # Check on active days inside quarter (where trad & ~is_st)
        q_days = [t for t in range(t0_q, t1_q + 1) if trad[t, j] and (not is_st[t, j])]
        n_q_active = len(q_days)
        n_v21_valve_open = sum(1 for t in q_days if v2_fus[t])
        n_p3_gate_open = 0

        # Also check flash/IR lead-lag on 2021-2023
        lead_lag_vals = []
        gold_days = 0
        for t in q_days:
            g2 = int(sw_l2[t, j])
            s2_n = sw2_names[g2] if 0 <= g2 < len(sw2_names) else "未知"
            if dates[t] >= "2021-01-20" and (dates[t], s2_n) in fh_lookup:
                il, rl, lmr, gf, mz = fh_lookup[(dates[t], s2_n)]
                if np.isfinite(lmr):
                    lead_lag_vals.append(lmr)
                if gf >= 0.5:
                    gold_days += 1

            cls = int(sw2_cls_vec[min(max(g2, 0), len(sw2_cls_vec) - 1)])
            hp_s = float(hp_semi_p2[t, p2i]) if (p2i >= 0 and np.isfinite(hp_semi_p2[t, p2i])) else 0.0
            u_flag = (int(pit_u_star[t, j]) == 1)
            gm_bad = ((gm_trap[t, j] >= 1.0) and (ocf_np[t, j] < 0.0)) or ((gm_qoq[t, j] < -5.0) and (np_qoq[t, j] < -20.0) and (ocf_np[t, j] < 0.0))
            ld_v = float(ldays[t, j]) if np.isfinite(ldays[t, j]) else 0.0
            fmv_v = float(fmv[t, j]) if np.isfinite(fmv[t, j]) else 0.0
            a20_v = float(amt20[t, j]) if np.isfinite(amt20[t, j]) else 0.0
            a5_v = float(amt5[t, j]) if np.isfinite(amt5[t, j]) else 0.0
            c_v, m20_v = float(ac[t, j]), float(ma20[t, j])
            cma20_v = (c_v / m20_v - 1.0) if (np.isfinite(c_v) and np.isfinite(m20_v) and m20_v > 0) else -1.0
            r20_v = float(r20d[t, j]) if np.isfinite(r20d[t, j]) else 0.0
            zt_v = float(zt_5d[t, j]) if np.isfinite(zt_5d[t, j]) else 0.0
            spk_v = float(amt_spk[t, j]) if np.isfinite(amt_spk[t, j]) else 1.0
            in3_r20_v = float(in3_r20[t, j]) if np.isfinite(in3_r20[t, j]) else 0.0
            in3_r5_v = float(in3_r5[t, j]) if np.isfinite(in3_r5[t, j]) else 0.0
            s2_ab20 = (g2 != unk2) and (sw2_idx[t, g2] > sw2_ma20[t, g2])
            s2_ex = float(sw2_ex20[t, g2]) if g2 != unk2 else -1.0
            s3_g = int(sw_l3[t, j])
            s3_ab20 = (s3_g != unk3) and (sw3_idx[t, s3_g] > sw3_ma20[t, s3_g])
            s3_ex = float(sw3_ex20[t, s3_g]) if s3_g != unk3 else -1.0
            s3_ign = float(sw3_ign_v3[t, s3_g]) if s3_g != unk3 else 0.35

            # Check primary gate status for relevant strategy
            rel_gate = gates_p3["S2_CycleEnergyAero"][t] if cls == 2 else (gates_p3["S1_GrowthMainline"][t] or gates_p3["S4_FreshFaceRotation"][t] or gates_p3["S3_PolicyEvent"][t])
            if rel_gate:
                n_p3_gate_open += 1

            if j in p3_top10_raw[t] and (not rel_gate):
                r_tag = "BLOCK_VALVE_CLOSED"
            elif cls in (0, 3):
                r_tag = "BLOCK_SW2_DOMAIN_EXCLUDED"  # S1/S2/S4 strictly drop cls==3 (Consumer/Quality/Pharma/Materials/Power) & cls==0 (Fin/RE)
            elif gm_bad or u_flag or (cls == 2 and rev_qy[t, j] < -10.0):
                r_tag = "BLOCK_STATIC_FUND_OR_U"
            elif ld_v < 120 or fmv_v < 50.0 or (a20_v < 2.0 and a5_v < 2.0) or (cls == 1 and (fmv_v < 80.0 or a20_v < 3.0)):
                r_tag = "BLOCK_LIQ_FMV_LISTING"
            elif not ((s2_ab20 and s2_ex >= 0.0) or (s3_ab20 and s3_ex >= 0.015)) or (s3_ign < 0.65):
                r_tag = "BLOCK_SECTOR_IGNIT_LOW"
            elif (in3_r20_v < 0.50) and (in3_r5_v < 0.65):
                r_tag = "BLOCK_IN_SW3_LAG"
            elif (cma20_v < -0.02) or (zt_v > 2) or (spk_v >= 3.0) or (cls == 2 and r20_v > 0.45):
                r_tag = "BLOCK_EXTENDED_OR_ZT"
            elif (cls == 1 and hp_s >= 32.0):
                r_tag = "BLOCK_HP_CROWD_CAP"
            else:
                r_tag = "BLOCK_CROWDED_OUT_OR_LOW_SCORE"

            reason_counts[r_tag] = reason_counts.get(r_tag, 0) + 1

        if in_p3_raw and (not in_p3_open):
            primary_blocker = "BLOCK_VALVE_CLOSED"
        elif in_p3_open:
            primary_blocker = "P3_CAPTURED_V21_MISSED"
        elif reason_counts:
            primary_blocker = max(reason_counts.items(), key=lambda x: x[1])[0]
        else:
            primary_blocker = "SUSPENDED_OR_ST"

        # If crowded out in top30 vs top10, check how crowded Top-10 was in V2.1 / P3
        old_king_top10_pct = np.nan
        if primary_blocker == "BLOCK_CROWDED_OUT_OR_LOW_SCORE" or (not in_v21_open and best_v21_sc >= 65.0):
            cnt_ok, cnt_tot = 0, 0
            for t in q_days[:15]:
                for tj in list(p3_top10_open[t])[:10]:
                    tp2 = int(j_to_p2[tj])
                    if tp2 >= 0:
                        cnt_tot += 1
                        if hp_semi_p2[t, tp2] >= 12.0 or (np.isfinite(r250d[t, tj]) and r250d[t, tj] >= 0.60):
                            cnt_ok += 1
            if cnt_tot > 0:
                old_king_top10_pct = round(cnt_ok / cnt_tot * 100.0, 1)

        missed_rows.append({
            "quarter": w.quarter,
            "stock_code": w.stock_code,
            "stock_name": w.stock_name,
            "sw1_2021": w.sw1_2021,
            "sw2_2021": w.sw2_2021,
            "sw3_2021": w.sw3_2021,
            "archetype": w.archetype,
            "hp_semi_pre": w.hp_semi_pre,
            "days_listed_pre": w.days_listed_pre,
            "fmv_pre_yi": w.fmv_pre_yi,
            "amt_q_end_yi": w.amt_q_end_yi,
            "n_top_pm_hold": w.n_top_pm_hold,
            "delta_pm_hold": w.delta_pm_hold,
            "n_top_pm_new_or_heavy_add": w.n_top_pm_new_or_heavy_add,
            "best_ret_pct": round(float(w.best_ret) * 100.0, 2),
            "best_ex300_pct": round(float(w.best_ex300) * 100.0, 2),
            "in_v21_raw_top10": in_v21_raw,
            "in_v21_open_top10": in_v21_open,
            "traded_v21": traded_v21,
            "in_p3_raw_top10": in_p3_raw,
            "in_p3_open_top10": in_p3_open,
            "traded_p3": traded_p3,
            "best_v21_score": round(best_v21_sc, 2) if np.isfinite(best_v21_sc) and best_v21_sc > -100 else -100.0,
            "n_q_active_days": n_q_active,
            "n_v21_valve_open": n_v21_valve_open,
            "n_p3_gate_open": n_p3_gate_open,
            "primary_blocker": primary_blocker,
            "top10_old_king_pct_on_miss": old_king_top10_pct,
            "mean_inst_lead_minus_retail_t1": round(float(np.mean(lead_lag_vals)), 3) if lead_lag_vals else np.nan,
            "flash_golden_days": gold_days,
        })

    df_missed = pd.DataFrame(missed_rows)
    df_missed.to_csv(f"{OUT_DIR}/missed_new_dragons_2016_2023.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # TABLE B: FALSE POSITIVES (2016-2023)
    # =========================================================================
    fp_rows = []
    c300 = mkt.bm["csi300_close"]

    def _audit_fp(model_lbl: str, tr_df: pd.DataFrame):
        for r in tr_df.itertuples(index=False):
            et, xt, j = int(r.entry_t), int(r.exit_t), int(r.j)
            tsig = max(0, et - 1)
            ret_f = float(r.ret)
            b_ret = float(c300[xt] / max(c300[tsig], 1e-9) - 1.0)
            ex300 = ret_f - b_ret
            if not (ret_f < 0.0 or ex300 < -0.10):
                continue
            p2i = int(j_to_p2[j])
            c6 = str(codes_2b[j])
            g2 = int(sw_l2[tsig, j])
            s2_n = sw2_names[g2] if 0 <= g2 < len(sw2_names) else "未知"
            s3_g = int(sw_l3[tsig, j])
            s3_n = sw3_names[s3_g] if 0 <= s3_g < len(sw3_names) else "未知"
            cls = int(sw2_cls_vec[min(max(g2, 0), len(sw2_cls_vec) - 1)])
            hp_s = float(hp_semi_p2[tsig, p2i]) if (p2i >= 0 and np.isfinite(hp_semi_p2[tsig, p2i])) else 0.0
            lo_8q = max(0, tsig - 504)
            with np.errstate(all="ignore"):
                hp8 = float(np.nanmax(hp_semi_p2[lo_8q:tsig + 1, p2i])) if p2i >= 0 else 0.0
            if not np.isfinite(hp8):
                hp8 = hp_s
            r250_v = float(r250d[tsig, j]) if np.isfinite(r250d[tsig, j]) else 0.0
            xq_v = float(xq60[tsig, j]) if (xqcov[tsig, j] > 0.5 and np.isfinite(xq60[tsig, j])) else 0.0
            rev_v = float(rev_qy[tsig, j]) if np.isfinite(rev_qy[tsig, j]) else np.nan
            gm_v = float(gm_qoq[tsig, j]) if np.isfinite(gm_qoq[tsig, j]) else np.nan
            np_v = float(np_qoq[tsig, j]) if np.isfinite(np_qoq[tsig, j]) else np.nan
            c300_ab20 = bool(mkt.gates_df["csi300_above20"].iloc[tsig] == 1)

            lmr_v, rl_v = np.nan, np.nan
            if dates[tsig] >= "2021-01-20" and (dates[tsig], s2_n) in fh_lookup:
                _, rl_v, lmr_v, _, _ = fh_lookup[(dates[tsig], s2_n)]

            # Attribution
            if (cls == 0) or ((not c300_ab20) and cls == 3) or (s2_n in ("证券Ⅱ", "保险Ⅱ", "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "电力", "物流")):
                cause = "FAKE_BETA_WEIGHT_OR_FIN_RE"
            elif (hp_s >= 15.0) or (hp8 >= 15.0 and r250_v >= 0.40) or (r250_v >= 0.90):
                cause = "OLD_HEAVY_CROWDED_KING"
            elif (hp_s < 3.0 and r250_v >= 0.40) or (xq_v >= 12.0) or (np.isfinite(lmr_v) and lmr_v < -0.3) or (np.isfinite(rl_v) and rl_v >= 1.5):
                cause = "RETAIL_OVERHEAT_LATE_BAGHOLD"
            elif (np.isfinite(rev_v) and rev_v < 0.0) or (np.isfinite(gm_v) and gm_v < -2.0) or (np.isfinite(np_v) and np_v < -15.0):
                cause = "FUNDAMENTAL_DETERIORATION"
            else:
                cause = "FALSE_BREAKOUT_OR_CHOP_STOP"

            fp_rows.append({
                "model": model_lbl,
                "sub_strategy": str(getattr(r, "sub_strategy", model_lbl)),
                "stock_code": c6,
                "stock_name": names.get(c6, ""),
                "sw2": s2_n,
                "sw3": s3_n,
                "sw2_cls": cls,
                "buy_date": str(dates[et]),
                "sell_date": str(dates[xt]),
                "hold_days": int(r.hold_days),
                "ret_pct": round(ret_f * 100.0, 2),
                "ex_csi300_pct": round(ex300 * 100.0, 2),
                "exit_reason": str(r.reason),
                "entry_score": round(float(r.entry_score), 2),
                "hp_semi": round(hp_s, 2),
                "hp_semi_8q_max": round(hp8, 2),
                "ret_250d_pre": round(r250_v * 100.0, 1),
                "xq_cnt_60d": round(xq_v, 1),
                "rev_q_yoy": round(rev_v, 1) if np.isfinite(rev_v) else np.nan,
                "csi300_ab20_at_entry": c300_ab20,
                "inst_lead_minus_retail_t1": round(lmr_v, 3) if np.isfinite(lmr_v) else np.nan,
                "fp_cause": cause,
            })

    _audit_fp("V21_Router_3sl", tr_v21_2016)
    _audit_fp("P3_Relay_3sl", tr_p3_2016)
    df_fp = pd.DataFrame(fp_rows)
    df_fp.to_csv(f"{OUT_DIR}/false_positives_2016_2023.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # TABLE C: PREMATURE EXITS (2016-2023)
    # =========================================================================
    # Map (year, stock_code) -> best_ret in pm_true_winners_2016_2023 for tagging PM winners
    pm_win_set = set(zip(df_win["year"], df_win["stock_code"]))
    pe_rows = []

    def _audit_pe(model_lbl: str, tr_df: pd.DataFrame):
        for r in tr_df.itertuples(index=False):
            et, xt, j = int(r.entry_t), int(r.exit_t), int(r.j)
            if xt >= T_cut - 5:
                continue
            c6 = str(codes_2b[j])
            yr_e = int(dates[et][:4])
            is_pm_win = ((yr_e, c6) in pm_win_set)
            # Compute forward post-exit returns capped strictly <= 2023-12-29
            px_exit = float(mkt.adj_open[xt, j]) if (mkt.sellable_open[xt, j] and np.isfinite(mkt.adj_open[xt, j]) and mkt.adj_open[xt, j] > 0) else float(mkt.adj_c_ff[xt, j])
            if not (np.isfinite(px_exit) and px_exit > 0):
                continue

            def _fwd_ret(h_d: int) -> float:
                th = min(T_cut - 1, xt + h_d)
                if th <= xt:
                    return np.nan
                return float(mkt.adj_c_ff[th, j] / px_exit - 1.0)

            f20 = _fwd_ret(20)
            f40 = _fwd_ret(40)
            f60 = _fwd_ret(60)
            th60 = min(T_cut - 1, xt + 60)
            win_arr = mkt.adj_c_ff[xt + 1:th60 + 1, j]
            fmax60 = float(np.nanmax(win_arr) / px_exit - 1.0) if len(win_arr) > 0 and np.any(np.isfinite(win_arr)) else np.nan

            # Premature exit: EITHER a true PM winner OR post_exit_max60 >= 20% OR post_exit_60 >= 15%
            if not (is_pm_win or (np.isfinite(fmax60) and fmax60 >= 0.20) or (np.isfinite(f60) and f60 >= 0.15)):
                continue

            g2 = int(sw_l2[xt, j])
            s2_n = sw2_names[g2] if 0 <= g2 < len(sw2_names) else "未知"
            pe_rows.append({
                "model": model_lbl,
                "sub_strategy": str(getattr(r, "sub_strategy", model_lbl)),
                "stock_code": c6,
                "stock_name": names.get(c6, ""),
                "sw2": s2_n,
                "is_pm_true_winner": is_pm_win,
                "buy_date": str(dates[et]),
                "sell_date": str(dates[xt]),
                "hold_days": int(r.hold_days),
                "trade_ret_pct": round(float(r.ret) * 100.0, 2),
                "peak_ret_pct": round(float(getattr(r, "peak_ret", np.nan)) * 100.0, 2) if pd.notna(getattr(r, "peak_ret", np.nan)) else np.nan,
                "exit_reason": str(r.reason),
                "post_20d_pct": round(f20 * 100.0, 2) if np.isfinite(f20) else np.nan,
                "post_40d_pct": round(f40 * 100.0, 2) if np.isfinite(f40) else np.nan,
                "post_60d_pct": round(f60 * 100.0, 2) if np.isfinite(f60) else np.nan,
                "post_max60_pct": round(fmax60 * 100.0, 2) if np.isfinite(fmax60) else np.nan,
            })

    _audit_pe("V21_Router_3sl", tr_v21_2016)
    _audit_pe("P3_Relay_3sl", tr_p3_2016)
    df_pe = pd.DataFrame(pe_rows)
    df_pe.to_csv(f"{OUT_DIR}/premature_exits_2016_2023.csv", index=False, encoding="utf-8-sig")

    # Summary JSON for Step 2
    autopsy_sum = {
        "baseline_2016_2023": baseline_metrics,
        "table_a_missed_dragons": {
            "total_true_pm_winners": int(len(df_win)),
            "v21_open_top10_captured": captured_v21_cnt,
            "v21_capture_rate_pct": round(captured_v21_cnt / len(df_win) * 100.0, 1),
            "p3_open_top10_captured": captured_p3_cnt,
            "p3_capture_rate_pct": round(captured_p3_cnt / len(df_win) * 100.0, 1),
            "n_missed_rows": int(len(df_missed)),
            "blocker_counts": df_missed["primary_blocker"].value_counts().to_dict(),
            "blocker_pct": (df_missed["primary_blocker"].value_counts(normalize=True) * 100.0).round(1).to_dict(),
        },
        "table_b_false_positives": {
            "by_model_count": df_fp.groupby("model").size().to_dict(),
            "v21_causes": df_fp[df_fp["model"] == "V21_Router_3sl"]["fp_cause"].value_counts().to_dict(),
            "p3_causes": df_fp[df_fp["model"] == "P3_Relay_3sl"]["fp_cause"].value_counts().to_dict(),
            "v21_mean_ret_by_cause": df_fp[df_fp["model"] == "V21_Router_3sl"].groupby("fp_cause")["ret_pct"].mean().round(2).to_dict(),
            "p3_mean_ret_by_cause": df_fp[df_fp["model"] == "P3_Relay_3sl"].groupby("fp_cause")["ret_pct"].mean().round(2).to_dict(),
        },
        "table_c_premature_exits": {
            "v21_count": int((df_pe["model"] == "V21_Router_3sl").sum()),
            "p3_count": int((df_pe["model"] == "P3_Relay_3sl").sum()),
            "v21_by_reason": df_pe[df_pe["model"] == "V21_Router_3sl"].groupby("exit_reason")[["trade_ret_pct", "post_20d_pct", "post_40d_pct", "post_60d_pct", "post_max60_pct"]].agg(["count", "mean"]).round(2).to_string(),
            "p3_by_reason": df_pe[df_pe["model"] == "P3_Relay_3sl"].groupby("exit_reason")[["trade_ret_pct", "post_20d_pct", "post_40d_pct", "post_60d_pct", "post_max60_pct"]].agg(["count", "mean"]).round(2).to_string(),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{CACHE_DIR}/step2_autopsy_2016_2023.json", "w", encoding="utf-8") as f:
        json.dump(autopsy_sum, f, ensure_ascii=False, indent=2)

    check_mem("step2_32q_autopsy")
    print(f"\n=== TABLE A MISSED DRAGONS (V21 cap={captured_v21_cnt}/{len(df_win)}={captured_v21_cnt/len(df_win)*100:.1f}%, P3 cap={captured_p3_cnt}/{len(df_win)}={captured_p3_cnt/len(df_win)*100:.1f}%) ===")
    print(df_missed["primary_blocker"].value_counts())
    print("\n=== TABLE B FALSE POSITIVES ===")
    print("V21 causes:", autopsy_sum["table_b_false_positives"]["v21_causes"])
    print("P3 causes:", autopsy_sum["table_b_false_positives"]["p3_causes"])
    print("\n=== TABLE C PREMATURE EXITS ===")
    print("V21 by reason:\n", autopsy_sum["table_c_premature_exits"]["v21_by_reason"])
    print("P3 by reason:\n", autopsy_sum["table_c_premature_exits"]["p3_by_reason"])


if __name__ == "__main__":
    main()
