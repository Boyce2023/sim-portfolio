#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v3_reflection_engine.py (V3.0 Clean Low-RSS Modular Engine)
Strict ZERO yfinance / ZERO akshare, single-thread BLAS/Arrow, peak RSS < 1.2 GB.
Supports `cutoff_date` physical truncation (`2023-12-31`, `2024-12-31`, or None).
"""
from __future__ import annotations
import os, sys, gc, json
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM}/data"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
W2A_MMAP = f"{INST_ROOT}/astock_track/wave2_pv_stability/_mmap"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W3_CACHE = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards/_cache"
C1_FAC_DIR = f"{W3_CACHE}/1c_factors"
W3_ALT_DIR = f"{W3_CACHE}/alt_factors"
V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P1_DIR = f"{V2_ROOT}/p1_beta_valve"
P2_DIR = f"{V2_ROOT}/p2_exit_and_entry_floor"
P3_CACHE = f"{V2_ROOT}/p3_scorecards_v2/_cache"
V2_ALT_DIR = f"{P3_CACHE}/alt_v2"
P4_CACHE = f"{V2_ROOT}/p4_v21_final/_cache"
A2_V2_DIR = f"{V2_ROOT}/astock2_v2_track"

P2_AUTOPSY_CACHE = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy/_cache"
P3_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p3_pure_long_hold_strategies"
V3_CACHE = f"{P3_DIR}/_cache"
CONS_PARQ = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
AUX15_HOLD = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/aux_2015_pm_holdings_pit.parquet"

OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/astock2_v3_reflection"
REF_CACHE = f"{OUT_DIR}/_cache"
os.makedirs(REF_CACHE, exist_ok=True)

for _p in (P3_DIR, P2_DIR, f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common_v3 import get_grid_meta, check_mem, rss_mb
from exit_engine_v2 import MarketArraysV2

STRAT_IDS_REF = [
    "S1_GrowthMainline",
    "S2_CycleEnergyAero",
    "S3_PolicyEvent",
    "S4_FreshFaceRotation",
]


def _rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.45) -> np.ndarray:
    out = np.full(len(mask), np.float32(default_val), dtype=np.float32)
    if arr is None:
        return out
    ok = mask & np.isfinite(arr)
    k = int(ok.sum())
    if k >= 5:
        out[ok] = (rankdata(arr[ok], method="average") / float(k)).astype(np.float32)
    return out


def _neg_rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.50) -> np.ndarray:
    if arr is None:
        return np.full(len(mask), np.float32(default_val), dtype=np.float32)
    return _rank_on_mask(-np.asarray(arr, dtype=np.float32), mask, default_val=default_val)


class ReflectionMarketArrays(MarketArraysV2):
    def __init__(self, meta: dict, cutoff_date: str | None = None):
        super().__init__(meta)
        dates_full = meta["dates_ev"]
        T_cut = len(dates_full) if cutoff_date is None else int(np.searchsorted(dates_full, cutoff_date, side="right"))
        self.T_e = T_cut
        self.dates = dates_full[:T_cut]
        self.sw2_ma60 = np.load(f"{V3_CACHE}/sw2_ma60.npy", mmap_mode="r")[:T_cut]
        self.ret_250d = np.load(f"{V3_CACHE}/ret_250d.npy", mmap_mode="r")[:T_cut]
        self.gates_df = pd.read_parquet(f"{V3_CACHE}/gates_v3_pit.parquet").iloc[:T_cut].reset_index(drop=True)
        assert np.array_equal(self.gates_df["date"].to_numpy(str), self.dates)
        self.growth_bear_5d = (self.gates_df["growth_bear_5d"].to_numpy(int) == 1)
        self.cycle_bear_5d = (self.gates_df["cycle_bear_5d"].to_numpy(int) == 1)
        self.s3_anchor_brk = (self.gates_df["s3_anchor_brk"].to_numpy(int) == 1)


def build_pm_pit_matrices(meta: dict, cutoff_date: str | None = None) -> dict[str, np.ndarray]:
    """Strictly PIT (`prev_year_top50_pit`, `pit_avail_date <= date[t]`) daily matrices."""
    dates_ev = meta["dates_ev"]
    T_e = len(dates_ev) if cutoff_date is None else int(np.searchsorted(dates_ev, cutoff_date, side="right"))
    dates_cut = dates_ev[:T_e]
    max_dt = str(dates_cut[-1])
    N = meta["N"]
    c6_to_j = {str(c): j for j, c in enumerate(meta["codes_2b"])}

    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        sw2_list = json.load(f)["sw2"]
    sw2_to_gid = {nm: gid for gid, nm in enumerate(sw2_list)}
    n_sw2 = len(sw2_list) + 1

    cons = pd.read_parquet(CONS_PARQ)
    cons_pit = cons[(cons["pool_type"] == "prev_year_top50_pit") & (cons["pit_avail_date"] <= max_dt)].copy()

    aux15 = pd.read_parquet(AUX15_HOLD)
    aux15 = aux15[aux15["is_ashare"] & (aux15["pit_avail_date"] <= max_dt)].copy()
    aux_rows = []
    if not aux15.empty:
        sw_parq = pd.read_parquet(f"{INST_ROOT}/data_patches/sw_2021_pit_clean.parquet")
        sw_parq["code"] = sw_parq["code"].astype(str).str.strip().str.zfill(6)
        sw2_latest = sw_parq[sw_parq["is_sw2021"]].sort_values(["code", "start_date"]).drop_duplicates("code", keep="last").set_index("code")["sw2"].to_dict()
        for (q_s, sc), g in aux15.groupby(["quarter", "stock_code"], sort=False):
            pdt = str(g["pit_avail_date"].iloc[0])[:10]
            if pdt > max_dt:
                continue
            c6 = str(sc).zfill(6)
            aux_rows.append({
                "quarter": str(q_s), "pit_avail_date": pdt, "stock_code": c6,
                "sw2_2021": str(sw2_latest.get(c6, "未知")),
                "n_top_pm_hold": int(g["fund_code"].nunique()),
                "n_top_pm_new_or_heavy_add": int(g["is_new_or_heavy_add"].sum()),
                "sum_weight_chg_pp": float(g.loc[g["has_prev_q_filing"], "weight_chg_pp"].fillna(0.0).sum()),
            })
    df_all = pd.concat([
        pd.DataFrame(aux_rows),
        cons_pit[["quarter", "pit_avail_date", "stock_code", "sw2_2021", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"]],
    ], ignore_index=True)

    q_meta = df_all[["quarter", "pit_avail_date"]].drop_duplicates().sort_values("pit_avail_date").reset_index(drop=True)
    q_list = list(zip(q_meta["quarter"], q_meta["pit_avail_date"]))
    q_groups = {q: grp for q, grp in df_all.groupby("quarter", sort=False)}

    pm_hold = np.zeros((T_e, N), dtype=np.float32)
    pm_add = np.zeros((T_e, N), dtype=np.float32)
    pm_wchg = np.zeros((T_e, N), dtype=np.float32)
    pm_sw2_rk = np.full((T_e, n_sw2), np.float32(0.50), dtype=np.float32)

    for qi, (q_s, pdt) in enumerate(q_list):
        t_start = int(np.searchsorted(dates_cut, pdt, side="left"))
        if t_start >= T_e:
            continue
        t_end = min(T_e, int(np.searchsorted(dates_cut, q_list[qi + 1][1], side="left"))) if qi + 1 < len(q_list) else T_e
        if t_end <= t_start:
            continue
        grp = q_groups[q_s]
        h_vec = np.zeros(N, dtype=np.float32)
        a_vec = np.zeros(N, dtype=np.float32)
        w_vec = np.zeros(N, dtype=np.float32)
        for r in grp.itertuples(index=False):
            j = c6_to_j.get(str(r.stock_code).zfill(6), -1)
            if j >= 0:
                h_vec[j] = float(r.n_top_pm_hold)
                a_vec[j] = float(r.n_top_pm_new_or_heavy_add)
                w_vec[j] = float(r.sum_weight_chg_pp)
        pm_hold[t_start:t_end] = h_vec
        pm_add[t_start:t_end] = a_vec
        pm_wchg[t_start:t_end] = w_vec

        sw_agg = grp[grp["sw2_2021"] != "未知"].groupby("sw2_2021", as_index=False).agg(
            add_sum=("n_top_pm_new_or_heavy_add", "sum"),
            wchg_sum=("sum_weight_chg_pp", "sum"),
        )
        if len(sw_agg) >= 5:
            comp = 0.65 * sw_agg["add_sum"].rank(pct=True) + 0.35 * sw_agg["wchg_sum"].rank(pct=True)
            sw_vec = np.full(n_sw2, np.float32(0.35), dtype=np.float32)
            for nm, rv in zip(sw_agg["sw2_2021"], comp):
                gid = sw2_to_gid.get(str(nm), -1)
                if gid >= 0:
                    sw_vec[gid] = float(rv)
            pm_sw2_rk[t_start:t_end] = sw_vec

    del cons, cons_pit, aux15, df_all
    gc.collect()
    return {"pm_hold": pm_hold, "pm_add": pm_add, "pm_wchg": pm_wchg, "pm_sw2_rk": pm_sw2_rk}


def build_w03_sw2_matrices(meta: dict, cutoff_date: str | None = None) -> dict[str, np.ndarray]:
    """Strictly PIT W0-3 Flash & IR SW2 Heat matrices aligned to (T_e, n_sw2) & daily regime vectors."""
    dates_ev = meta["dates_ev"]
    T_e = len(dates_ev) if cutoff_date is None else int(np.searchsorted(dates_ev, cutoff_date, side="right"))
    dates_cut = dates_ev[:T_e]
    max_dt = str(dates_cut[-1])
    d_to_t = {str(d): t for t, d in enumerate(dates_cut)}

    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        sw2_list = json.load(f)["sw2"]
    sw2_to_gid = {nm: gid for gid, nm in enumerate(sw2_list)}
    n_sw2 = len(sw2_list) + 1

    sw2_lmr = np.full((T_e, n_sw2), np.nan, dtype=np.float32)
    sw2_rl = np.full((T_e, n_sw2), np.nan, dtype=np.float32)
    sw2_il = np.full((T_e, n_sw2), np.nan, dtype=np.float32)
    sw2_gold = np.zeros((T_e, n_sw2), dtype=np.float32)
    sw2_mz = np.full((T_e, n_sw2), np.nan, dtype=np.float32)
    flash_avail = np.zeros(T_e, dtype=bool)
    retail_avail = np.zeros(T_e, dtype=bool)
    unipolar_day = np.zeros(T_e, dtype=bool)

    fh = pd.read_parquet(
        f"{DATA_DIR}/pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "flash_avail_flag", "retail_avail_flag",
            "inst_ind_lead_z", "retail_lag_z", "inst_lead_minus_retail_lag",
            "early_inst_golden_flag", "mainline_20d_z120",
        ],
    )
    fh = fh[(fh["trade_date"] <= max_dt) & (fh["theme_layer"] == "SW2")].copy()
    fh["t"] = fh["trade_date"].map(d_to_t).fillna(-1).astype(np.int32)
    fh["gid"] = fh["theme_name"].map(sw2_to_gid).fillna(-1).astype(np.int32)
    fh = fh[(fh["t"] >= 0) & (fh["gid"] >= 0)]

    ts = fh["t"].to_numpy(np.int32)
    gids = fh["gid"].to_numpy(np.int32)
    flash_avail[ts[fh["flash_avail_flag"].to_numpy(np.int8) == 1]] = True
    retail_avail[ts[fh["retail_avail_flag"].to_numpy(np.int8) == 1]] = True
    sw2_il[ts, gids] = fh["inst_ind_lead_z"].to_numpy(np.float32)
    sw2_rl[ts, gids] = fh["retail_lag_z"].to_numpy(np.float32)
    sw2_lmr[ts, gids] = fh["inst_lead_minus_retail_lag"].to_numpy(np.float32)
    sw2_gold[ts, gids] = np.nan_to_num(fh["early_inst_golden_flag"].to_numpy(np.float32), nan=0.0)
    sw2_mz[ts, gids] = fh["mainline_20d_z120"].to_numpy(np.float32)

    reg = pd.read_parquet(
        f"{DATA_DIR}/pit_flash_ir_regime_daily_2021_2026.parquet",
        columns=["trade_date", "text_regime", "top3_20v120_z"],
    )
    reg = reg[reg["trade_date"] <= max_dt]
    for r in reg.itertuples(index=False):
        t = d_to_t.get(str(r.trade_date), -1)
        if t >= 0 and str(r.text_regime) == "UNIPOLAR_MAINLINE" and pd.notna(r.top3_20v120_z) and float(r.top3_20v120_z) >= 5.0:
            unipolar_day[t] = True

    del fh, reg
    gc.collect()
    return {
        "sw2_lmr": sw2_lmr, "sw2_rl": sw2_rl, "sw2_il": sw2_il,
        "sw2_gold": sw2_gold, "sw2_mz": sw2_mz,
        "flash_avail": flash_avail, "retail_avail": retail_avail, "unipolar_day": unipolar_day,
    }


def build_reflection_gates(
    dates_cut: np.ndarray,
    gates_df: pd.DataFrame,
    w03_unipolar: np.ndarray,
    use_r3_gates: bool = True,
) -> dict[str, np.ndarray]:
    if not use_r3_gates:
        return {
            "S1_GrowthMainline": (gates_df["gate_s1"].to_numpy(int) == 1),
            "S2_CycleEnergyAero": (gates_df["gate_s2"].to_numpy(int) == 1),
            "S3_PolicyEvent": (gates_df["gate_s3"].to_numpy(int) == 1),
            "S4_FreshFaceRotation": (gates_df["gate_s4"].to_numpy(int) == 1),
        }

    max_dt = str(dates_cut[-1])
    p1 = pd.read_parquet(f"{P1_DIR}/beta_valve_v2_pit.parquet", columns=["date", "chinext_gt_ma20", "csi1000_gt_ma20", "star50_gt_ma20", "csi300_gt_ma20", "b20_pct_above_ma20"])
    p1 = p1[p1["date"] <= max_dt]
    p1b = pd.read_parquet(f"{P1_DIR}/_cache_pit_market_base.parquet", columns=["date", "chinext_ret20d"])
    p1b = p1b[p1b["date"] <= max_dt]
    a2 = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet", columns=["date", "all_a_above_ma20", "mkt_amt_ratio60", "ch3_bear_freeze", "csi300_ab60", "chinext_ab60"])
    a2 = a2[a2["date"] <= max_dt]

    df = pd.DataFrame({"date": dates_cut}).merge(p1, on="date", how="left").merge(p1b, on="date", how="left").merge(a2, on="date", how="left")
    chx20 = df["chinext_gt_ma20"].fillna(0).to_numpy(int) == 1
    c1k20 = df["csi1000_gt_ma20"].fillna(0).to_numpy(int) == 1
    st50_20 = df["star50_gt_ma20"].fillna(0).to_numpy(int) == 1
    c300_20 = df["csi300_gt_ma20"].fillna(0).to_numpy(int) == 1
    c300_60 = df["csi300_ab60"].fillna(0).to_numpy(int) == 1
    chx_60 = df["chinext_ab60"].fillna(0).to_numpy(int) == 1
    chx_r20 = df["chinext_ret20d"].fillna(0.0).to_numpy(float)
    f1_idx_real = c300_20 | (chx20 & (chx_r20 >= 0.02))
    b20 = df["b20_pct_above_ma20"].fillna(0.0).to_numpy(float)
    all_ab20 = df["all_a_above_ma20"].fillna(0.0).to_numpy(float)
    ar60 = df["mkt_amt_ratio60"].fillna(1.0).to_numpy(float)
    bear_frz = df["ch3_bear_freeze"].fillna(0).to_numpy(int) == 1
    n_gro = gates_df["n_gro_strong"].to_numpy(int)
    n_cyc = gates_df["n_cyc_strong"].to_numpy(int)

    # S1: Preserves proven F1_IdxReal + adds Narrow Unipolar Mainline Fast-Lane (e.g. narrow tech/aero bull)
    gate_s1_std = (chx20 | c1k20 | st50_20) & f1_idx_real & ((b20 >= 0.34) | (all_ab20 >= 0.40)) & (n_gro >= 1) & (~bear_frz)
    gate_s1_fast = (chx20 | c1k20 | st50_20) & f1_idx_real & (b20 >= 0.25) & (
        (w03_unipolar & (n_gro >= 1)) | (n_gro >= 3)
    ) & (~bear_frz)
    gate_s1 = gate_s1_std | gate_s1_fast

    # S2: Cycle/Energy/Aero requires strong cycle cluster (n_cyc>=3 OR n_cyc>=2 with broad real beta & non-bear breadth)
    gate_s2 = (~bear_frz) & (
        (n_cyc >= 3)
        | ((n_cyc >= 2) & f1_idx_real & (c300_20 | (all_ab20 >= 0.42)) & (ar60 >= 0.88))
    )

    # S3: RD029 Policy Event
    gate_s3 = (gates_df["gate_s3"].to_numpy(int) == 1)

    # S4: FreshFace Rotation requires real index support (60d trend or strong breadth + volume) to block 2016/2018 bear bounces
    gate_s4 = (
        (chx20 | c1k20) & f1_idx_real & (b20 >= 0.40) & (ar60 >= 0.88) & (~bear_frz)
        & ((c300_20 & (c300_60 | chx_60)) | ((n_gro >= 2) & chx_60))
    )

    return {
        "S1_GrowthMainline": gate_s1,
        "S2_CycleEnergyAero": gate_s2,
        "S3_PolicyEvent": gate_s3,
        "S4_FreshFaceRotation": gate_s4,
    }


def prep_pm_w03_cache(tag: str, cutoff_date: str | None, cache_dir: str) -> None:
    """Prebuild strictly causal PM-PIT & W0-3 matrices to disk as .npy for zero-overhead mmap."""
    os.makedirs(cache_dir, exist_ok=True)
    meta = get_grid_meta()
    pm = build_pm_pit_matrices(meta, cutoff_date=cutoff_date)
    for k, arr in pm.items():
        np.save(f"{cache_dir}/{tag}__{k}.npy", arr)
    del pm
    gc.collect()
    w03 = build_w03_sw2_matrices(meta, cutoff_date=cutoff_date)
    for k, arr in w03.items():
        np.save(f"{cache_dir}/{tag}__{k}.npy", arr)
    del w03
    gc.collect()
    check_mem(f"prep_{tag}", limit_mb=1500.0)


def open_feature_handles_ref(meta: dict, cutoff_date: str | None = None, pm_w03_dir: str | None = None, pm_w03_tag: str | None = None) -> dict:
    i0 = meta["i0_2b"]
    dates_ev = meta["dates_ev"]
    T_e = len(dates_ev) if cutoff_date is None else int(np.searchsorted(dates_ev, cutoff_date, side="right"))
    T_2b_end = i0 + T_e

    def _r(p):
        return np.load(p, mmap_mode="r")[:T_e]

    is_trunc24 = (cutoff_date is not None and cutoff_date <= "2024-12-31")
    u_p = f"{P4_CACHE}/pit_unprofitable_star_20241231.npy" if is_trunc24 else f"{P4_CACHE}/pit_unprofitable_star.npy"
    p2_dir = f"{P2_AUTOPSY_CACHE}/trunc2024" if is_trunc24 else f"{P2_AUTOPSY_CACHE}/full"
    sw2_ign_p = f"{V3_CACHE}/trunc2024_sw2_ignit_v3.npy" if is_trunc24 else f"{V3_CACHE}/sw2_ignit_v3.npy"
    sw3_ign_p = f"{V3_CACHE}/trunc2024_sw3_ignit_v3.npy" if is_trunc24 else f"{V3_CACHE}/sw3_ignit_v3.npy"
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)

    if pm_w03_dir and pm_w03_tag:
        pm_mats = {
            k: np.load(f"{pm_w03_dir}/{pm_w03_tag}__{k}.npy", mmap_mode="r")[:T_e]
            for k in ("pm_hold", "pm_add", "pm_wchg", "pm_sw2_rk")
        }
        w03_mats = {
            k: np.load(f"{pm_w03_dir}/{pm_w03_tag}__{k}.npy", mmap_mode="r")[:T_e]
            for k in ("sw2_lmr", "sw2_rl", "sw2_il", "sw2_gold", "sw2_mz", "flash_avail", "retail_avail", "unipolar_day")
        }
    else:
        pm_mats = build_pm_pit_matrices(meta, cutoff_date=cutoff_date)
        w03_mats = build_w03_sw2_matrices(meta, cutoff_date=cutoff_date)

    return {
        "T_e": T_e,
        "unk2": int(vocab["unk2"]),
        "unk3": int(vocab["unk3"]),
        "non_bj_idx": np.load(f"{p2_dir}/non_bj_idx.npy"),
        "trad": np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:T_2b_end],
        "is_st": np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:T_2b_end],
        "bt": np.load(f"{W2B_MMAP}/raw/board_type.npy"),
        "ldays": np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0:T_2b_end],
        "fmv": np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:T_2b_end],
        "amt20": np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:T_2b_end],
        "amt5": _r(f"{V3_CACHE}/amt5_yi.npy"),
        "amt20_60": _r(f"{W3_CACHE}/amt20_60_ratio.npy"),
        "amt_spk": _r(f"{W3_CACHE}/amt_spike_t0.npy"),
        "zt_5d": _r(f"{W3_CACHE}/zt_cnt_5d.npy"),
        "r1d": np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:T_2b_end],
        "r5d": np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:T_2b_end],
        "r20d": np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:T_2b_end],
        "r20_pre": _r(f"{W3_CACHE}/ret_20d_pre.npy"),
        "r250d": _r(f"{V3_CACHE}/ret_250d.npy"),
        "ac": np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:T_2b_end],
        "ma20": _r(f"{W3_CACHE}/ma_20.npy"),
        "ma60": _r(f"{W3_CACHE}/ma_60.npy"),
        "ma120": _r(f"{V3_CACHE}/ma_120.npy"),
        "sw_l2": np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:T_2b_end],
        "sw_l3": np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0:T_2b_end],
        "sw2_cls": np.load(f"{V3_CACHE}/sw2_class.npy"),
        "sw2_idx": _r(f"{V3_CACHE}/sw2_idx.npy"),
        "sw2_ma20": _r(f"{V3_CACHE}/sw2_ma20.npy"),
        "sw2_ma60": _r(f"{V3_CACHE}/sw2_ma60.npy"),
        "sw2_r20": _r(f"{V3_CACHE}/sw2_r20.npy"),
        "sw2_ex20": _r(f"{V3_CACHE}/sw2_ex20_300.npy"),
        "sw2_ign_v3": _r(sw2_ign_p),
        "sw3_idx": _r(f"{V3_CACHE}/sw3_idx.npy"),
        "sw3_ma20": _r(f"{V3_CACHE}/sw3_ma20.npy"),
        "sw3_ex20": _r(f"{V3_CACHE}/sw3_ex20_300.npy"),
        "sw3_ign_v3": _r(sw3_ign_p),
        "pit_u_star": _r(u_p),
        "p2_hp_semi": _r(f"{p2_dir}/hp_semi.npy"),
        "p2_hp_hoh": _r(f"{p2_dir}/hp_semi_hoh.npy"),
        "p2_fc_hoh": _r(f"{p2_dir}/fc_semi_hoh_lchg.npy"),
        "p2_hi250": _r(f"{p2_dir}/hi250.npy"),
        "p2_c_px": _r(f"{p2_dir}/c_px.npy"),
        "p2_trn20_120": _r(f"{p2_dir}/turn20_120.npy"),
        "p2_ret180": _r(f"{p2_dir}/ret_180d.npy"),
        "p2_rev_acc": _r(f"{p2_dir}/f1_rev_accel_qoq.npy"),
        "p2_gm_qoq": _r(f"{p2_dir}/f1_gm_chg_qoq.npy"),
        "p2_cl_yoy": _r(f"{p2_dir}/f1_cl_yoy.npy"),
        "p2_dnp_acc": _r(f"{p2_dir}/f1_deduct_np_accel_qoq.npy"),
        "reg_tox": _r(f"{W3_ALT_DIR}/real_reg_tox_120d.npy"),
        "unlock20": _r(f"{W3_ALT_DIR}/f2_not_unlock_20d.npy"),
        "reduce60": _r(f"{W3_ALT_DIR}/f2_not_reduce_60d.npy"),
        "pledge60": _r(f"{W3_ALT_DIR}/f2_not_pledge_60d.npy"),
        "resign45": _r(f"{W3_ALT_DIR}/not_resign_45d.npy"),
        "ir_prosp": _r(f"{W3_ALT_DIR}/f1_ir_prosperity_score_60d.npy"),
        "lhb60": _r(f"{W3_ALT_DIR}/f3_lhb_inst_net_60d_yi.npy"),
        "gm_trap": _r(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy"),
        "gm_qoq": _r(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy"),
        "ocf_np": _r(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy"),
        "np_qoq": _r(f"{C1_FAC_DIR}/f1_np_qoq.npy"),
        "cl_qoq": _r(f"{W2B_MMAP}/factors/f1_cl_qoq.npy"),
        "dbl_inf": _r(f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy"),
        "gm_chg": _r(f"{W2B_MMAP}/factors/f1_gm_chg_qoq.npy"),
        "rev_acc": _r(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy"),
        "rev_qy": _r(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy"),
        "eps_qy": _r(f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy"),
        "gp3y": _r(f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy"),
        "sciss": _r(f"{C1_FAC_DIR}/f3_rev_vs_ps_scissor_a03.npy"),
        "pre_pos": _r(f"{C1_FAC_DIR}/f4_pre_pos_60d.npy"),
        "rz_amt20": _r(f"{W2B_MMAP}/factors/f4_rzye_to_amt20.npy"),
        "ac_hp": _r(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy"),
        "underown": _r(f"{W2B_MMAP}/factors/f3_fund_underowned_growth.npy"),
        "sw2_lag": _r(f"{W2B_MMAP}/factors/f6_sw2_combo_x_lag20.npy"),
        "sw3_sc": _r(f"{W3_CACHE}/sw3_ignit_score.npy"),
        "sw2_sc": _r(f"{W3_CACHE}/sw2_sector_score.npy"),
        "in3_r20": _r(f"{W3_CACHE}/in_sw3_ret20_rank.npy"),
        "in3_r5": _r(f"{W3_CACHE}/in_sw3_ret5_rank.npy"),
        "in3_fmv": _r(f"{W3_CACHE}/in_sw3_fmv_rank.npy"),
        "us20": _r(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy"),
        "aiopt": _r(f"{C1_FAC_DIR}/f5_ai_optic_ex20_x_ai.npy"),
        "cuau": _r(f"{C1_FAC_DIR}/f5_cu_au_20d_x_res.npy"),
        "w2a_noc20": _r(f"{W2A_MMAP}/factors/f2_no_climax_ratio_20d.npy"),
        "w2a_diff40": _r(f"{W2A_MMAP}/factors/f9_l2_diffusion_lag_40d.npy"),
        "w2c_np_strk": _r(f"{V2_ALT_DIR}/f1_np_accel_streak.npy"),
        "w2c_xq60": _r(f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy"),
        "w2c_xqcov": _r(f"{V2_ALT_DIR}/f4_xq_cov_flag.npy"),
        **pm_mats,
        **w03_mats,
    }


def score_day_reflection(
    h: dict,
    meta: dict,
    is_kcb: np.ndarray,
    is_cyb: np.ndarray,
    i20_idx: int,
    t: int,
    cfg_flags: dict,
    top_k: int = 30,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    N = meta["N"]
    map_2a = meta["map_2a_to_2b"]
    non_bj_idx = h["non_bj_idx"]
    is_bj = (h["bt"] == 2)
    is_20 = is_kcb | (is_cyb if t >= i20_idx else False)
    zt_thr = np.where(is_bj, 0.295, np.where(is_20, 0.195, 0.095))
    r1 = np.nan_to_num(h["r1d"][t], copy=True, nan=0.0)
    is_zt = np.nan_to_num(h["r1d"][t], copy=True, nan=-1.0) >= zt_thr

    trad = h["trad"][t].astype(bool)
    is_st = h["is_st"][t].astype(bool)
    is_u_pit = (h["pit_u_star"][t] == 1)
    ldays = np.nan_to_num(h["ldays"][t], copy=True, nan=0.0)
    fmv = np.nan_to_num(h["fmv"][t], copy=True, nan=0.0)
    amt20 = np.nan_to_num(h["amt20"][t] / np.float32(1e8), copy=True, nan=0.0)
    amt5 = np.nan_to_num(h["amt5"][t], copy=True, nan=0.0)
    amt20_60 = np.nan_to_num(h["amt20_60"][t], copy=True, nan=0.8)
    amt_spk = np.nan_to_num(h["amt_spk"][t], copy=True, nan=1.0)
    zt_5d = np.nan_to_num(h["zt_5d"][t], copy=True, nan=0)
    r20 = np.nan_to_num(h["r20d"][t], copy=True, nan=0.0)
    r20_pre = np.nan_to_num(h["r20_pre"][t], copy=True, nan=0.0)
    r250_raw = h["r250d"][t]
    r250 = np.nan_to_num(r250_raw, copy=True, nan=0.0)

    c_t, m20_t, m60_t, m120_t = h["ac"][t], h["ma20"][t], h["ma60"][t], h["ma120"][t]
    cma20 = np.nan_to_num(np.where((m20_t > 0) & np.isfinite(c_t), c_t / m20_t - 1.0, np.nan), copy=True, nan=-1.0)
    cma60 = np.nan_to_num(np.where((m60_t > 0) & np.isfinite(c_t), c_t / m60_t - 1.0, np.nan), copy=True, nan=-1.0)
    cma120 = np.nan_to_num(np.where((m120_t > 0) & np.isfinite(c_t), c_t / m120_t - 1.0, np.nan), copy=True, nan=-1.0)

    def _p2(mat):
        out = np.full(N, np.nan, dtype=np.float32)
        out[non_bj_idx] = mat[t]
        return out

    def _r2a(mat):
        out = np.full(N, np.nan, dtype=np.float32)
        out[map_2a] = mat[t]
        return out

    r180 = _p2(h["p2_ret180"])
    c_px = np.nan_to_num(_p2(h["p2_c_px"]), copy=True, nan=0.0)
    hi250 = np.nan_to_num(_p2(h["p2_hi250"]), copy=True, nan=0.0)
    trn20_120 = np.nan_to_num(_p2(h["p2_trn20_120"]), copy=True, nan=1.0)
    hp_semi = np.nan_to_num(_p2(h["p2_hp_semi"]), copy=True, nan=0.0)
    hp_hoh = np.nan_to_num(_p2(h["p2_hp_hoh"]), copy=True, nan=0.0)
    fc_hoh = np.nan_to_num(_p2(h["p2_fc_hoh"]), copy=True, nan=0.0)

    g2 = np.clip(h["sw_l2"][t].astype(np.int32), 0, len(h["sw2_cls"]) - 1)
    sw2_cls = h["sw2_cls"][g2].astype(np.int8)
    s2_idx, s2_m20, s2_m60 = h["sw2_idx"][t][g2], h["sw2_ma20"][t][g2], h["sw2_ma60"][t][g2]
    sw2_ab20 = (g2 != h["unk2"]) & np.isfinite(s2_idx) & np.isfinite(s2_m20) & (s2_idx > s2_m20)
    sw2_ab60 = (g2 != h["unk2"]) & np.isfinite(s2_idx) & np.isfinite(s2_m60) & (s2_idx > s2_m60)
    sw2_ex20 = np.nan_to_num(np.where(g2 != h["unk2"], h["sw2_ex20"][t][g2], np.float32(-1.0)), copy=True, nan=-1.0)
    sw2_r20 = np.nan_to_num(np.where(g2 != h["unk2"], h["sw2_r20"][t][g2], np.float32(-1.0)), copy=True, nan=-1.0)
    sw2_ign_v3 = np.nan_to_num(np.where(g2 != h["unk2"], h["sw2_ign_v3"][t][g2], np.float32(0.35)), copy=True, nan=0.35)

    g3 = np.clip(h["sw_l3"][t].astype(np.int32), 0, h["sw3_idx"].shape[1] - 1)
    s3_idx, s3_m20 = h["sw3_idx"][t][g3], h["sw3_ma20"][t][g3]
    sw3_ab20 = (g3 != h["unk3"]) & np.isfinite(s3_idx) & np.isfinite(s3_m20) & (s3_idx > s3_m20)
    sw3_ex20 = np.nan_to_num(np.where(g3 != h["unk3"], h["sw3_ex20"][t][g3], np.float32(-1.0)), copy=True, nan=-1.0)
    sw3_ign_v3 = np.clip(np.nan_to_num(np.where(g3 != h["unk3"], h["sw3_ign_v3"][t][g3], np.float32(0.35)), copy=True, nan=0.35), 0.0, 1.0)

    pm_add = h["pm_add"][t]
    pm_wchg = h["pm_wchg"][t]
    pm_sw2_rk = h["pm_sw2_rk"][t][np.clip(g2, 0, h["pm_sw2_rk"].shape[1] - 1)]

    w03_on = bool(h["flash_avail"][t] and h["retail_avail"][t])
    if w03_on:
        g2_c = np.clip(g2, 0, h["sw2_lmr"].shape[1] - 1)
        lmr_t = h["sw2_lmr"][t][g2_c]
        rl_t = h["sw2_rl"][t][g2_c]
        gold_t = h["sw2_gold"][t][g2_c]
        mz_t = h["sw2_mz"][t][g2_c]
    else:
        lmr_t = np.full(N, np.nan, dtype=np.float32)
        rl_t = np.full(N, np.nan, dtype=np.float32)
        gold_t = np.zeros(N, dtype=np.float32)
        mz_t = np.full(N, np.nan, dtype=np.float32)

    gm_trap = np.nan_to_num(h["gm_trap"][t], copy=True, nan=0.0)
    gm_qoq = np.nan_to_num(h["gm_qoq"][t], copy=True, nan=0.0)
    ocf_np = np.nan_to_num(h["ocf_np"][t], copy=True, nan=0.5)
    np_qoq = np.nan_to_num(h["np_qoq"][t], copy=True, nan=0.0)
    reduce60 = np.nan_to_num(h["reduce60"][t], copy=True, nan=0.0)
    gm_ocf_bad = ((gm_trap >= 1.0) & (ocf_np < 0.0)) | ((gm_qoq < -5.0) & (np_qoq < -20.0) & (ocf_np < 0.0))

    rt_clean = trad & (~is_st) & (~is_bj) & (~is_u_pit) & (~gm_ocf_bad)
    if cfg_flags.get("use_cninfo_gates", False):
        rt_clean = (
            rt_clean
            & (np.nan_to_num(h["reg_tox"][t], copy=True, nan=0.0) <= 0.0)
            & (np.nan_to_num(h["unlock20"][t], copy=True, nan=0.0) <= 0.0)
            & (~h["resign45"][t].astype(bool))
            & (np.nan_to_num(h["pledge60"][t], copy=True, nan=0.0) <= 0.0)
            & (~is_zt)
        )

    red_penalty = (
        np.where(gm_trap >= 1.0, -4.0, 0.0)
        + np.where((gm_qoq < -5.0) & (np_qoq < -20.0), -8.0, 0.0)
        + np.where(reduce60 > 0.0, -5.0, 0.0)
    ).astype(np.float32)

    base_pool = rt_clean & (ldays >= 60) & ((amt20 >= 1.5) | (amt5 >= 2.0)) & (fmv >= 50.0)

    rk_sw3_v1 = np.clip(np.nan_to_num(h["sw3_sc"][t], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2_v1 = np.clip(np.nan_to_num(h["sw2_sc"][t], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw3_v3 = sw3_ign_v3.astype(np.float32)
    rk_sw2_v3 = np.clip(sw2_ign_v3, 0.0, 1.0).astype(np.float32)
    rk_sw2_ex = _rank_on_mask(sw2_ex20, base_pool, 0.45)
    rk_sw3_ex = _rank_on_mask(sw3_ex20, base_pool, 0.45)
    rk_sw2_lag = _rank_on_mask(h["sw2_lag"][t], base_pool, 0.45)
    rk_diff40 = _rank_on_mask(_r2a(h["w2a_diff40"]), base_pool, 0.45)

    rk_in3_r20 = np.clip(np.nan_to_num(h["in3_r20"][t], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_r5 = np.clip(np.nan_to_num(h["in3_r5"][t], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_fmv = np.clip(np.nan_to_num(h["in3_fmv"][t], copy=True, nan=0.40), 0.0, 1.0).astype(np.float32)

    rk_rev_acc_p2 = _rank_on_mask(_p2(h["p2_rev_acc"]), base_pool, 0.50)
    rk_inflect_p2 = (
        0.35 * rk_rev_acc_p2
        + 0.30 * _rank_on_mask(_p2(h["p2_gm_qoq"]), base_pool, 0.50)
        + 0.20 * _rank_on_mask(_p2(h["p2_cl_yoy"]), base_pool, 0.50)
        + 0.15 * _rank_on_mask(_p2(h["p2_dnp_acc"]), base_pool, 0.50)
    ).astype(np.float32)
    rk_cl = _rank_on_mask(h["cl_qoq"][t], base_pool, 0.45)
    rk_rev_acc = _rank_on_mask(h["rev_acc"][t], base_pool, 0.45)
    rk_gm_chg = _rank_on_mask(h["gm_chg"][t], base_pool, 0.45)
    rk_np_strk = _rank_on_mask(h["w2c_np_strk"][t], base_pool, 0.45)
    rk_dbl_inf = _rank_on_mask(h["dbl_inf"][t], base_pool, 0.45)
    rk_sciss = _rank_on_mask(h["sciss"][t], base_pool, 0.45)
    rk_gp3y = _rank_on_mask(h["gp3y"][t], base_pool, 0.45)

    rk_amt20 = _rank_on_mask(amt20, base_pool, 0.45)
    rk_rzamt = _rank_on_mask(h["rz_amt20"][t], base_pool, 0.45)
    rk_ir = _rank_on_mask(h["ir_prosp"][t], base_pool, 0.45)
    rk_us20 = _rank_on_mask(h["us20"][t], base_pool, 0.45)
    rk_aiopt = _rank_on_mask(h["aiopt"][t], base_pool, 0.45)
    rk_cuau = _rank_on_mask(h["cuau"][t], base_pool, 0.45)

    rk_ac_hp = _rank_on_mask(h["ac_hp"][t], base_pool, 0.50)
    rk_underown = _rank_on_mask(h["underown"][t], base_pool, 0.45)
    rk_anti_250 = _neg_rank_on_mask(r250, base_pool, 0.50)

    r_prior = np.where(np.isfinite(r250_raw), r250_raw, np.where(np.isfinite(r180), r180, h["r20d"][t]))
    rk_r_prior = _rank_on_mask(r_prior, base_pool, 0.50)
    rk_hp_hoh = _rank_on_mask(hp_hoh, base_pool, 0.50)
    rk_fc_hoh = _rank_on_mask(fc_hoh, base_pool, 0.50)
    rk_cma20 = _rank_on_mask(cma20, base_pool, 0.50)

    od_doubled_dist = (
        (r250_raw >= 1.00) & np.isfinite(r250_raw)
        & (hi250 > 0) & (c_px > 0) & ((c_px / np.maximum(hi250, 1e-6)) >= 0.72)
        & ((r20 <= 0.03) | (trn20_120 >= 1.40))
    )
    od_retail_blowoff = (hp_semi < 2.0) & (rk_r_prior >= 0.85)

    ipo_w = np.where((ldays >= 120) & (ldays <= 980), 1.0, 0.25).astype(np.float32)
    light_sweet = np.where(
        (hp_semi >= 0.5) & (hp_semi <= 12.0), 1.0,
        np.where(hp_semi < 0.5, 0.4, np.clip(1.0 - (hp_semi - 12.0) / 15.0, 0.0, 1.0))
    ).astype(np.float32)
    f_fresh_ipo = ipo_w * light_sweet * (0.40 * rk_inflect_p2 + 0.30 * rk_fc_hoh + 0.30 * rk_cma20)
    f_lowbase_climb = np.where(hp_semi <= 12.0, rk_fc_hoh, 0.25 * rk_fc_hoh) * (0.50 + 0.50 * rk_inflect_p2)
    is_heavy = np.clip((hp_semi - 8.0) / 17.0, 0.0, 1.0)
    decel_sig = 0.50 * (1.0 - rk_rev_acc_p2) + 0.50 * (1.0 - rk_hp_hoh)
    f_anti_retail_exhaust = (
        np.where(od_retail_blowoff, -1.0, 0.0)
        + np.where(od_doubled_dist, -0.8, 0.0)
        - is_heavy * decel_sig
    ).astype(np.float32)

    rk_fresh_ipo = _rank_on_mask(f_fresh_ipo, base_pool, 0.45)
    rk_low_climb = _rank_on_mask(f_lowbase_climb, base_pool, 0.45)
    rk_anti_exh = _rank_on_mask(f_anti_retail_exhaust, base_pool, 0.50)
    rk_noclim20 = _rank_on_mask(_r2a(h["w2a_noc20"]), base_pool, 0.45)

    xq_cov = np.nan_to_num(h["w2c_xqcov"][t], copy=True, nan=0.0) > 0.5
    xq_cnt = np.nan_to_num(h["w2c_xq60"][t], copy=True, nan=0.0)
    anti_xq_adj = np.where(xq_cov, np.where(xq_cnt >= 16.0, -4.0, np.where(xq_cnt <= 5.0, 2.0, 0.0)), 0.0).astype(np.float32)

    lhb = np.nan_to_num(h["lhb60"][t], copy=True, nan=0.0)
    pre_pos = (np.nan_to_num(h["pre_pos"][t], copy=True, nan=0.0) > 0.5).astype(np.float32)
    rev_qy = np.nan_to_num(h["rev_qy"][t], copy=True, nan=-999.0)
    eps_qy = np.nan_to_num(h["eps_qy"][t], copy=True, nan=-999.0)

    use_r1 = cfg_flags.get("use_r1_pm_fresh", True)
    use_r2 = cfg_flags.get("use_r2_w03_lmr", True)

    if use_r1:
        pm_fresh_stk = np.where(
            (pm_add >= 2) & (hp_semi < 15.0), 3.0,
            np.where((pm_add >= 1) & (hp_semi < 15.0), 1.5, np.where((pm_wchg >= 1.5) & (hp_semi < 15.0), 1.0, 0.0))
        ).astype(np.float32)
        pm_sec_boost = np.where(pm_sw2_rk >= 0.85, 1.5, np.where(pm_sw2_rk < 0.35, -1.5, 0.0)).astype(np.float32)
        old_king_pen = np.where((hp_semi >= 15.0) & ((r250 >= 0.90) | (hp_hoh < -1.0)), -4.5, 0.0).astype(np.float32)
        # Centered so base_S1 entry floor fl=72 remains calibrated (zero inflation!)
        r1_s1_adj = pm_fresh_stk + pm_sec_boost + old_king_pen
        r1_s4_adj = 1.3 * pm_fresh_stk + np.where(pm_sw2_rk >= 0.80, 2.5, 0.0) + 1.3 * old_king_pen
        # Unlock sw2_cls==3 ONLY in S4 (never S1!) when Top-50 PM industry consensus is strong
        cons_sw2_unlock_s4 = (sw2_cls == 3) & (pm_sw2_rk >= 0.85) & (sw3_ign_v3 >= 0.72)
    else:
        r1_s1_adj = np.zeros(N, dtype=np.float32)
        r1_s4_adj = np.zeros(N, dtype=np.float32)
        cons_sw2_unlock_s4 = np.zeros(N, dtype=bool)

    if use_r2 and w03_on:
        lmr_fin = np.isfinite(lmr_t)
        rl_fin = np.isfinite(rl_t)
        mz_fin = np.isfinite(mz_t)
        # S1: Centered institutional lead vs retail overheat adjustment
        r2_s1_adj = (
            np.where(gold_t >= 0.5, 2.5, np.where(lmr_fin & (lmr_t >= 0.25), 1.5, np.where(lmr_fin & (lmr_t < -0.60) & rl_fin & (rl_t >= 1.20), -3.0, 0.0)))
            + np.where(mz_fin & (mz_t >= 1.50), 1.0, 0.0)
        ).astype(np.float32)
        # S2 / S4: Stronger anti-retail-overheat penalty + veto on late retail traps
        r2_s24_adj = (
            np.where(gold_t >= 0.5, 4.5, np.where(lmr_fin & (lmr_t >= 0.30), 3.0, np.where(lmr_fin & (lmr_t < -0.40), -5.0, 0.0)))
            + np.where(rl_fin & (rl_t >= 1.20) & ((~lmr_fin) | (lmr_t < 0.0)), -4.0, 0.0)
        ).astype(np.float32)
        w03_retail_trap = rl_fin & (rl_t >= 1.15) & lmr_fin & (lmr_t < -0.40) & (gold_t < 0.5)
    else:
        r2_s1_adj = np.zeros(N, dtype=np.float32)
        r2_s24_adj = np.zeros(N, dtype=np.float32)
        w03_retail_trap = np.zeros(N, dtype=bool)

    candidates = {}
    full_scores = {}

    def _pack(sid: str, elig: np.ndarray, raw_sc: np.ndarray):
        sc = np.where(elig, np.clip(raw_sc, 0.0, 100.0), np.float32(-1e4)).astype(np.float32)
        full_scores[sid] = sc
        idx = np.flatnonzero(elig)
        if len(idx) == 0:
            candidates[sid] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
            return
        vals = sc[idx]
        ord_i = np.argsort(-vals, kind="mergesort")[:top_k]
        candidates[sid] = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32))

    # 1) S1_GrowthMainline: STRICTLY preserves proven institutional core (`sw2_cls==1`, `fmv>=80`, `amt20>=3.0`)
    e1 = (
        rt_clean & (ldays >= 120) & (sw2_cls == 1)
        & ((sw2_ab20 & (sw2_ex20 >= 0.0)) | (sw3_ab20 & (sw3_ex20 >= 0.02)))
        & ((rk_sw3_v1 >= 0.65) | (rk_sw2_v1 >= 0.68))
        & ((rk_in3_r20 >= 0.55) | (rk_in3_r5 >= 0.65))
        & (fmv >= 80.0) & (amt20 >= 3.0) & (amt20_60 >= 0.70)
        & (cma20 >= -0.02) & (zt_5d <= 2) & (amt_spk < 3.20) & (hp_semi < 32.0)
    )
    s1_sec = 10.0 * rk_sw3_v1 + 8.0 * rk_sw2_ex + 6.0 * rk_sw2_lag + 4.0 * rk_diff40
    s1_trn = 10.0 * rk_in3_r20 + 5.0 * rk_in3_r5 + 4.0 * rk_in3_fmv + 3.0 * np.maximum(rk_us20, rk_aiopt)
    s1_fnd = 8.0 * rk_cl + 6.0 * rk_rev_acc + 6.0 * np.maximum(rk_sciss, rk_gp3y) + 3.0 * rk_np_strk + 2.0 * np.maximum(pre_pos, rk_dbl_inf)
    s1_crd = 6.0 * rk_underown + 4.0 * rk_ac_hp + 3.0 * rk_anti_250 + np.where(hp_semi >= 22.0, -2.0, 2.0) + anti_xq_adj
    s1_liq = 4.0 * rk_amt20 + 3.0 * rk_rzamt + 2.0 * rk_ir + np.where((amt_spk >= 1.10) & (amt_spk <= 2.50) & (r1 > 0.0), 3.0, 0.5) + np.where(lhb > 0.2, 2.0, 0.0)
    _pack("S1_GrowthMainline", e1, s1_sec + s1_trn + s1_fnd + s1_crd + s1_liq + red_penalty + r1_s1_adj + r2_s1_adj)

    # 2) S2_CycleEnergyAero: Tighter anti-crowded / anti-retail-baghold filter + zero-SOE-drag sw3_v3
    gm_chg_v = np.nan_to_num(h["gm_chg"][t], copy=True, nan=-999.0)
    rev_acc_v = np.nan_to_num(h["rev_acc"][t], copy=True, nan=-999.0)
    e2_anti = ((~od_doubled_dist) & (~w03_retail_trap) & (hp_semi < 16.0) & (r250 < 0.80)) if (use_r1 or use_r2) else np.ones(N, dtype=bool)
    e2 = (
        rt_clean & (ldays >= 120) & (sw2_cls == 2)
        & sw2_ab20 & sw2_ab60 & (sw2_ex20 >= 0.05) & (sw2_r20 >= 0.05)
        & (fmv >= 60.0) & (amt20 >= 2.5) & (amt20_60 >= 0.75)
        & (cma20 >= -0.02) & (cma20 <= 0.16) & (cma60 >= 0.0) & (r20 <= 0.40)
        & ((rev_qy >= -10.0) | (gm_chg_v > 0.0) | (rev_acc_v > 0.0))
        & ((rk_in3_r20 >= 0.55) | (rk_in3_r5 >= 0.65))
        & (zt_5d <= 1) & (amt_spk < 3.00) & e2_anti
    )
    s2_sec = 12.0 * rk_sw2_ex + 10.0 * rk_sw3_v1 + 6.0 * rk_sw2_lag + 4.0 * rk_diff40
    s2_rs = 10.0 * rk_in3_r20 + 6.0 * rk_in3_r5 + 5.0 * rk_in3_fmv + 4.0 * np.maximum(rk_cuau, rk_us20)
    s2_fnd = 7.0 * rk_rev_acc + 6.0 * rk_gm_chg + 5.0 * rk_sciss + 4.0 * np.maximum(rk_cl, rk_dbl_inf)
    s2_flw = 5.0 * rk_amt20 + 5.0 * rk_rzamt + 4.0 * rk_ac_hp + np.where((amt_spk >= 1.15) & (amt_spk <= 2.60) & (r1 > 0.0), 4.0, 1.0) + np.where(lhb > 0.2, 3.0, 0.0)
    _pack("S2_CycleEnergyAero", e2, s2_sec + s2_rs + s2_fnd + s2_flw + red_penalty + 0.7 * r1_s4_adj + r2_s24_adj)

    # 3) S3_PolicyEvent
    e3 = (
        rt_clean & (ldays >= 120) & ((sw2_cls == 1) | cons_sw2_unlock_s4)
        & (fmv >= 80.0) & (amt20 >= 2.5) & (r1 >= 0.015) & (amt_spk < 2.80) & (~is_zt)
    )
    s3_fnd = (
        np.where(rev_qy >= 20.0, 9.0, np.where(rev_qy >= 10.0, 5.5, np.where(rev_qy >= 0.0, 2.0, -3.0)))
        + np.where(eps_qy >= 30.0, 9.0, np.where(eps_qy >= 15.0, 5.5, np.where(eps_qy >= 0.0, 2.0, -3.0)))
        + 5.0 * rk_sciss + 4.0 * pre_pos
    )
    s3_ov = (
        np.where(cma60 <= -0.08, 12.0, np.where(cma60 <= 0.0, 8.0, np.where(cma60 <= 0.12, 3.0, -4.0)))
        + np.where(r20_pre < -0.05, 11.0, np.where(r20_pre <= 0.06, 6.0, np.where(r20_pre <= 0.20, 1.0, -8.0)))
    )
    s3_ela = 11.0 * np.maximum(rk_sw3_v3, rk_sw2_v3) + 5.0 * rk_in3_r5 + np.where(is_20, 7.0, 0.0)
    s3_liq = (
        np.where(amt20 >= 5.0, 6.0, 3.0) + np.where((fmv >= 100.0) & (fmv <= 800.0), 5.0, 2.5)
        + 4.0 * rk_anti_exh + np.where((amt_spk >= 1.10) & (amt_spk <= 2.20), 6.0, 2.0)
        + np.where(is_20 & (r1 >= 0.06), 6.0, np.where(r1 >= 0.035, 5.0, 2.0))
    )
    _pack("S3_PolicyEvent", e3, s3_fnd + s3_ov + s3_ela + s3_liq + red_penalty + 0.5 * r1_s1_adj)

    # 4) S4_FreshFaceRotation: Unlocks PM-consensus SW2_cls==3 + W0-3 anti-retail + light crowding <= 12%
    e4_dom = ((sw2_cls == 1) | (sw2_cls == 2) | cons_sw2_unlock_s4)
    e4 = (
        rt_clean & (ldays >= 90) & e4_dom
        & (hp_semi <= 12.0 if use_r1 else hp_semi <= 14.0)
        & (~od_doubled_dist) & (~od_retail_blowoff) & (~w03_retail_trap)
        & (rk_sw3_v3 >= 0.65) & sw3_ab20 & (sw3_ex20 >= 0.015)
        & ((rk_in3_r20 >= 0.50) | (rk_in3_r5 >= 0.65))
        & (cma20 >= -0.02) & (cma20 <= 0.16) & (cma120 >= -0.03) & (r20 <= 0.35)
        & (fmv >= 50.0) & ((amt20 >= 2.0) | ((amt20 >= 1.5) & (amt5 >= 2.0))) & (amt20_60 >= 0.80)
        & (zt_5d <= 1) & (amt_spk < 2.80) & (~(xq_cov & (xq_cnt >= 16.0)))
    )
    is_young = ((ldays >= 120) & (ldays <= 980)).astype(np.float32)
    s4_ign = 14.0 * rk_sw3_v3 + 8.0 * rk_sw3_ex + 6.0 * rk_diff40
    s4_frsh = 11.0 * rk_fresh_ipo + 10.0 * rk_low_climb + 9.0 * rk_anti_exh + 3.0 * is_young + anti_xq_adj
    s4_fnd = 8.0 * rk_inflect_p2 + 6.0 * rk_sciss + 4.0 * rk_dbl_inf
    s4_brk = 7.0 * rk_in3_r20 + 6.0 * rk_in3_r5 + 4.0 * rk_noclim20 + np.where((amt_spk >= 1.15) & (amt_spk <= 2.50) & (r1 > 0.0), 4.0, 1.0)
    _pack("S4_FreshFaceRotation", e4, s4_ign + s4_frsh + s4_fnd + s4_brk + red_penalty + r1_s4_adj + r2_s24_adj)

    return candidates, full_scores


def get_wide_rail_exit_cfgs(use_r4_wide_rail: bool = True) -> dict[str, dict]:
    if not use_r4_wide_rail:
        return {
            "S1_GrowthMainline": {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 15,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 12,
                "bear_guard": "growth_5d", "max_hold": 90,
            },
            "S2_CycleEnergyAero": {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.10,
                "be_arm": 0.18, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.16,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 10,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": True, "sw2_min_hold": 8,
                "bear_guard": "cycle_5d", "max_hold": 75,
            },
            "S3_PolicyEvent": {
                "mode": "POLICY_20D_TREND", "init_stop": 0.09, "min_hold": 20, "max_hold": 40,
                "trail_arm": 0.25, "trail_pct": 0.16, "use_anchor_brk": True,
            },
            "S4_FreshFaceRotation": {
                "mode": "LONG_HOLD", "init_stop_days": 8, "init_stop": 0.085, "hard_stop_after": 0.095,
                "be_arm": 0.16, "be_floor": -0.02, "trail_arm": 0.24, "trail_pct": 0.16,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 10,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": True, "sw2_min_hold": 8,
                "bear_guard": "growth_5d", "max_hold": 45,
            },
        }
    return {
        # S1 preserves proven MA30_3D + Wide-Rail, extending SW2 tide min-hold from 12 -> 20d to never cut early main-wave!
        "S1_GrowthMainline": {
            "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
            "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
            "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 16,
            "use_climax": True, "climax_arm": 0.38, "use_sw2_tide": True, "sw2_min_hold": 20,
            "bear_guard": "growth_5d", "max_hold": 95,
        },
        # S2 Cycle waves use MA20_3D (not MA20_2D whipsaw, not overly slow MA30) + no early SW2_TIDE_OUT
        "S2_CycleEnergyAero": {
            "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.095, "hard_stop_after": 0.105,
            "be_arm": 0.18, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
            "ma_type": "MA20", "ma_confirm": 3, "ma_min_hold": 12,
            "use_climax": True, "climax_arm": 0.32, "use_sw2_tide": False, "sw2_min_hold": 14,
            "bear_guard": "cycle_5d", "max_hold": 70,
        },
        "S3_PolicyEvent": {
            "mode": "POLICY_20D_TREND", "init_stop": 0.09, "min_hold": 20, "max_hold": 45,
            "trail_arm": 0.25, "trail_pct": 0.17, "use_anchor_brk": True,
        },
        # S4 FreshFace uses MA20_3D + no early SW2_TIDE_OUT
        "S4_FreshFaceRotation": {
            "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.10,
            "be_arm": 0.18, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
            "ma_type": "MA20", "ma_confirm": 3, "ma_min_hold": 12,
            "use_climax": True, "climax_arm": 0.32, "use_sw2_tide": False, "sw2_min_hold": 12,
            "bear_guard": "growth_5d", "max_hold": 55,
        },
    }


def score_variant_chunk_to_npz(tag: str, cutoff_date: str | None, cfg_flags: dict, out_dir: str, pm_w03_dir: str, pm_w03_tag: str, chunk_idx: int, n_chunks: int = 4) -> None:
    """Low-RSS chunked subprocess scorer (<1.2 GB RSS)."""
    os.makedirs(out_dir, exist_ok=True)
    meta = get_grid_meta()
    h = open_feature_handles_ref(meta, cutoff_date=cutoff_date, pm_w03_dir=pm_w03_dir, pm_w03_tag=pm_w03_tag)
    T_e = h["T_e"]
    step = (T_e + n_chunks - 1) // n_chunks
    t_start = chunk_idx * step
    t_end = min(T_e, (chunk_idx + 1) * step)

    dates = meta["dates_ev"][:T_e]
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))

    top_chunk = {sid: [] for sid in STRAT_IDS_REF}
    for t in range(t_start, t_end):
        cands, _ = score_day_reflection(h, meta, is_kcb, is_cyb, i20_idx, t, cfg_flags, top_k=30)
        for sid in STRAT_IDS_REF:
            top_chunk[sid].append(cands[sid])

    for sid in STRAT_IDS_REF:
        cols_l = [c for c, _ in top_chunk[sid]]
        sc_l = [s for _, s in top_chunk[sid]]
        ptr = np.zeros(len(cols_l) + 1, dtype=np.int32)
        for idx_t, c in enumerate(cols_l):
            ptr[idx_t + 1] = ptr[idx_t] + len(c)
        cols_f = np.concatenate(cols_l).astype(np.int32) if ptr[-1] > 0 else np.empty(0, dtype=np.int32)
        sc_f = np.concatenate(sc_l).astype(np.float32) if ptr[-1] > 0 else np.empty(0, dtype=np.float32)
        np.savez(f"{out_dir}/{tag}__{sid}_ck{chunk_idx}.npz", cols=cols_f, scores=sc_f, ptr=ptr)

    check_mem(f"score_{tag}_ck{chunk_idx}", limit_mb=1750.0)


def merge_variant_chunks(tag: str, out_dir: str, n_chunks: int = 4) -> None:
    for sid in STRAT_IDS_REF:
        all_c, all_s = [], []
        for ck in range(n_chunks):
            p = f"{out_dir}/{tag}__{sid}_ck{ck}.npz"
            z = np.load(p)
            cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
            for k in range(len(ptr) - 1):
                all_c.append(cols[ptr[k]:ptr[k + 1]])
                all_s.append(scs[ptr[k]:ptr[k + 1]])
            os.remove(p)
        ptr_full = np.zeros(len(all_c) + 1, dtype=np.int32)
        for idx_t, c in enumerate(all_c):
            ptr_full[idx_t + 1] = ptr_full[idx_t] + len(c)
        np.savez(
            f"{out_dir}/{tag}__{sid}.npz",
            cols=np.concatenate(all_c).astype(np.int32) if ptr_full[-1] > 0 else np.empty(0, dtype=np.int32),
            scores=np.concatenate(all_s).astype(np.float32) if ptr_full[-1] > 0 else np.empty(0, dtype=np.float32),
            ptr=ptr_full,
        )
