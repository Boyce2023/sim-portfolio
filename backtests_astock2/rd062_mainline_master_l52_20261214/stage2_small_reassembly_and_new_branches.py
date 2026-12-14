#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD062 Stage 2: L5.2 Small-Scale 82-Track Reassembly, ROT Revival & Track 2 Prototypes."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
MM_DIR = DATA / "mainline_master"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
TR3_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_three_track_audit_20261211/track3_replacement"
for _p in (str(L50_DIR), str(TR3_DIR), str(ROOT / "sim-portfolio/l51_factor_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import l51_lab_core as core  # noqa: E402
from step0_verify_baseline_and_nf_gate0 import build_and_cache_step0  # noqa: E402
from l51_layer_builder import build_l51_modular  # noqa: E402
from layer_c_atoms import compute_layer_c_atoms  # noqa: E402
from track3_common import eval_dev25  # noqa: E402

IS_LO = "2021-01-04"
DEV_CUT = "2025-12-31"
TRUNC_CUT = "2024-12-31"
FULL_END = "2026-12-02"
OOS26_LO = "2026-01-01"
NEAR3Y_LO = "2024-01-01"
ERAS = [
    ("P1a_21_24Q3", "2021-01-04", "2024-09-23"),
    ("P1b_24Q4", "2024-09-24", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3a_26H1", "2026-01-01", "2026-06-30"),
    ("P3b_26H2", "2026-07-01", FULL_END),
]
TURN_TIERS = [
    ("AMT_LT_1.3T", 0.0, 13000.0),
    ("AMT_1.3_1.7T", 13000.0, 17000.0),
    ("AMT_1.7_2.0T", 17000.0, 20000.0),
    ("AMT_GE_2.0T", 20000.0, 1e12),
    ("AMT_GE_1.3T", 13000.0, 1e12),
    ("AMT_GE_1.7T", 17000.0, 1e12),
]


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.where(np.isfinite(x), x, xp[0]), xp, fp)


def align_82track_pit(df_in: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Strictly PIT-align 4 mainline_master tables via merge_asof(as_of_date <= sig_date)."""
    pit = pd.read_parquet(MM_DIR / "all_a_mainline_pit_5y.parquet")
    pit = pit[pit["as_of_date"] <= cutoff].copy()
    nl2 = pit.groupby(["as_of_date", "l2_id"])["rank_in_l2"].transform("max").to_numpy(np.float64)
    pit["pct_rank_in_l2"] = np.where(nl2 > 1.0, 1.0 - (pit["rank_in_l2"].to_numpy(np.float64) - 1.0) / np.maximum(nl2 - 1.0, 1.0), 1.0).astype(np.float32)
    agg = pit.groupby(["as_of_date", "code6"], as_index=False).agg(
        ml_any_t1=("core_tier", lambda s: int(any(str(x).startswith("T1") for x in s))),
        ml_any_t12=("core_tier", lambda s: int(any(str(x)[:2] in ("T1", "T2") for x in s))),
        ml_any_pure_disc=("pure_tape_discovery_flag", "max"),
        ml_max_shift_3m=("shift_vs_3m", "max"),
    )
    pit1 = pit[pit["stock_ml_rank"] == 1].drop_duplicates(["as_of_date", "code6"]).merge(agg, on=["as_of_date", "code6"], how="left")
    reg = pd.read_parquet(MM_DIR / "mainline_wave_regime_pit.parquet")
    reg = reg[reg["as_of_date"] <= cutoff].copy()
    reg["reg_num"] = reg["regime_tag"].map({"退潮走弱": 1, "分化震荡": 2, "强势轮动": 3, "主升领涨": 4}).fillna(2).astype(np.int8)
    rl2_lu = reg[reg["level"] == "L2"][["as_of_date", "track_id", "reg_num", "ex_ret_1m", "zt_density_1m", "rank_in_market"]].rename(
        columns={"track_id": "l2_id", "reg_num": "l2_reg_num", "ex_ret_1m": "l2_ex_1m", "zt_density_1m": "l2_zt_dens", "rank_in_market": "l2_rk_mkt"}
    )
    pit1 = pit1.merge(rl2_lu, on=["as_of_date", "l2_id"], how="left")
    ctt = pd.read_parquet(MM_DIR / "track_track_3d_corr_pit.parquet")
    ctt = ctt[ctt["as_of_date"] <= cutoff].copy()
    for wl, pfx in [("1M", "cl1m"), ("3M", "cl3m")]:
        cw = ctt[ctt["window"] == wl]
        a_s = cw[["as_of_date", "track_a", "cluster_a_id", "cluster_a_size", "cluster_a_avg_corr"]].rename(
            columns={"track_a": "l2_id", "cluster_a_id": "cid", "cluster_a_size": f"{pfx}_size", "cluster_a_avg_corr": f"{pfx}_avg_corr"}
        ).drop_duplicates(["as_of_date", "l2_id"])
        b_s = cw[["as_of_date", "track_b", "cluster_b_id"]].rename(columns={"track_b": "l2_id", "cluster_b_id": "cid"}).drop_duplicates(["as_of_date", "l2_id"])
        b_o = b_s[~b_s.set_index(["as_of_date", "l2_id"]).index.isin(a_s.set_index(["as_of_date", "l2_id"]).index)].merge(
            a_s[["as_of_date", "cid", f"{pfx}_size", f"{pfx}_avg_corr"]].drop_duplicates(["as_of_date", "cid"]), on=["as_of_date", "cid"], how="left"
        )
        all_cl = pd.concat([a_s, b_o], ignore_index=True).drop_duplicates(["as_of_date", "l2_id"])
        all_cl[f"{pfx}_size"] = all_cl[f"{pfx}_size"].fillna(1).astype(np.int16)
        all_cl[f"{pfx}_avg_corr"] = all_cl[f"{pfx}_avg_corr"].fillna(1.0).astype(np.float32)
        cr = all_cl.merge(rl2_lu[["as_of_date", "l2_id", "l2_ex_1m", "l2_reg_num"]], on=["as_of_date", "l2_id"], how="left")
        ca = cr.groupby(["as_of_date", "cid"], as_index=False).agg(**{f"{pfx}_ex_1m": ("l2_ex_1m", "mean"), f"{pfx}_strong_cnt": ("l2_reg_num", lambda s: int((s >= 3).sum()))})
        pit1 = pit1.merge(all_cl.merge(ca, on=["as_of_date", "cid"], how="left").drop(columns=["cid"]), on=["as_of_date", "l2_id"], how="left")
    cst = pd.read_parquet(MM_DIR / "stock_track_3d_corr_pit.parquet")
    cst = cst[cst["as_of_date"] <= cutoff].copy()
    cp = cst.groupby(["as_of_date", "code6"], as_index=False)["pure_tape_discovery_flag"].max().rename(columns={"pure_tape_discovery_flag": "c3d_pure_disc_any"})
    cst1 = cst[cst["corr_rank_in_stock"] == 1].drop_duplicates(["as_of_date", "code6"])[
        ["as_of_date", "code6", "up_follow_score", "corr_regime_shift"]
    ].rename(columns={"up_follow_score": "c3d_up", "corr_regime_shift": "c3d_shift"}).merge(cp, on=["as_of_date", "code6"], how="left")
    mm = pit1.merge(cst1, on=["as_of_date", "code6"], how="outer")
    mm["asof_ns"] = pd.to_datetime(mm["as_of_date"]).astype("int64")
    mm = mm.sort_values(["asof_ns", "code6"]).reset_index(drop=True)
    dk = pd.DataFrame({"_i": np.arange(len(df_in), dtype=np.int32), "dt_ns": pd.to_datetime(df_in["date"]).astype("int64"), "code6": df_in["code6"].astype(str).str.zfill(6)}).sort_values(["dt_ns", "code6"])
    return pd.merge_asof(dk, mm, left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward").sort_values("_i").reset_index(drop=True)


def to_l52_spec(sp: dict[str, Any], avm_c: np.ndarray, avm_p: np.ndarray, dma20: np.ndarray) -> dict[str, Any]:
    """Apply L5.2 PB_DMA20 [-3%, +8%] replacement & C6 non-POL veto."""
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    new_pb = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
    sc = np.where((sp["br"] == "PB") & (sp["sc"] > -1e8), sp["sc"] - old_pb + new_pb, sp["sc"])
    c6 = (sp["br"] != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    return {**sp, "sc": np.where((sc >= 95.0) & c6, -1e9, sc)}


def build_branch_signals(df: pd.DataFrame, mm: pd.DataFrame, mkt_amt_t1: np.ndarray) -> dict[str, Any]:
    """Construct ROT_V2 and Track 2 signals strictly from PIT 82-track + market features."""
    abps = df["abps"].fillna(0.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].fillna(0.0).to_numpy(np.float64)
    ret1 = df["ret1"].fillna(0.0).to_numpy(np.float64)
    ret20 = df["ret20"].fillna(0.0).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    clv = df["clv"].fillna(0.5).to_numpy(np.float64)
    rk20 = df["mkt_rk_r20"].fillna(0.0).to_numpy(np.float64)
    ldays = df["listed_days"].fillna(0).to_numpy()
    is_zt = df["is_zt"].fillna(0).to_numpy()

    tot_sc = mm["total_score"].fillna(40.0).to_numpy(np.float64)
    chain_sc = mm["chain_score"].fillna(20.0).to_numpy(np.float64)
    pct_l2 = mm["pct_rank_in_l2"].fillna(0.5).to_numpy(np.float64)
    ml_t1 = mm["ml_any_t1"].fillna(0).to_numpy() >= 1
    ml_t12 = mm["ml_any_t12"].fillna(0).to_numpy() >= 1
    l2_reg = mm["l2_reg_num"].fillna(2).to_numpy(np.float64)
    l2_ex1 = mm["l2_ex_1m"].fillna(0.0).to_numpy(np.float64)
    l2_rk = mm["l2_rk_mkt"].fillna(99).to_numpy(np.float64)
    cl1m_sz = mm["cl1m_size"].fillna(1.0).to_numpy(np.float64)
    cl1m_corr = mm["cl1m_avg_corr"].fillna(0.55).to_numpy(np.float64)
    cl1m_str = mm["cl1m_strong_cnt"].fillna(0).to_numpy(np.float64)
    cl1m_ex1 = mm["cl1m_ex_1m"].fillna(0.0).to_numpy(np.float64)
    pure_disc = (mm["ml_any_pure_disc"].fillna(0).to_numpy() == 1) | (mm["c3d_pure_disc_any"].fillna(0).to_numpy() == 1)

    hyg = (df["buyable_t1o"].to_numpy() == 1) & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0) & (df["t1_open_gap_pct"].to_numpy() >= -2.0) & (df["t1_open_gap_pct"].to_numpy() <= 4.5) & (is_zt == 0) & (ldays >= 60)
    hyg_s = hyg & (abps >= 4.5) & (lasa <= 14.0)
    hyg_m = hyg & (abps >= 4.0) & (lasa <= 16.0)
    pb_tech = (avm20 >= 0.50) & (avm20 <= 1.10) & (dma20 >= -0.02) & (dma20 <= 0.08) & (ret1 >= 0.0) & (ret1 <= 0.045) & (clv >= 0.50)

    rot_elig = hyg_s & ml_t1 & (l2_reg >= 4) & (l2_rk <= 12) & (cl1m_sz >= 2) & (cl1m_corr >= 0.60) & (
        ((ret1 >= 0.035) & (ret1 <= 0.15) & (rk20 >= 0.85) & (avm20 >= 1.20) & (clv >= 0.65))
        | ((ret20 >= 0.10) & pb_tech)
    )
    t2a_pure_elig = hyg_s & pure_disc & (l2_reg >= 3) & (avm20 >= 1.20) & (ret1 >= 0.03) & (ret1 <= 0.16)
    cl_conf = (cl1m_sz >= 3) & (cl1m_corr >= 0.60) & ((cl1m_str >= 2) | (cl1m_ex1 >= 0.02))
    t2b_clust_elig = hyg_m & cl_conf & (ml_t1 | (pct_l2 >= 0.85)) & (ret20 >= 0.05) & (dma20 >= -0.03) & (dma20 <= 0.12) & (avm20 >= 0.45) & (avm20 <= 1.30) & (ret1 >= -0.04) & (ret1 <= 0.06) & (l2_reg >= 2) & (df["ew_r5"].fillna(0).to_numpy(np.float64) >= -0.03)
    l2pb_elig = hyg_s & (l2_ex1 >= 0.03) & (chain_sc >= 10.0) & pb_tech

    sc_rot = 95.0 + 0.1 * np.clip(tot_sc - 40.0, 0.0, 50.0) + 5.0 * pct_l2 + 5.0 * np.clip(l2_ex1, 0.0, 0.25)
    sc_t2b = 95.0 + 0.1 * np.clip(tot_sc - 40.0, 0.0, 50.0) + 5.0 * pct_l2 + 6.0 * np.clip(cl1m_corr - 0.5, 0.0, 0.4) + 3.0 * np.clip(cl1m_sz - 2.0, 0.0, 6.0)
    sc_l2pb = 95.0 + 0.1 * np.clip(tot_sc - 40.0, 0.0, 50.0) + 5.0 * pct_l2 + 5.0 * np.clip(l2_ex1, 0.0, 0.25)
    return {
        "rot_elig": rot_elig, "sc_rot": sc_rot,
        "t2a_pure_elig": t2a_pure_elig,
        "t2b_clust_elig": t2b_clust_elig, "sc_t2b": sc_t2b,
        "l2pb_elig": l2pb_elig, "sc_l2pb": sc_l2pb,
        "tie": abps * 1e-4, "cl1m_corr": cl1m_corr, "ml_t12": ml_t12,
    }


def run_dev25_ablation_suite(
    df_dev: pd.DataFrame, feat_dev: pd.DataFrame, bun_dev: dict[str, Any], px_dev: dict[str, Any],
    mm_dev: pd.DataFrame, sp52_dev: dict[str, Any], avm_c_d: np.ndarray, avm_p_d: np.ndarray, dma20_d: np.ndarray,
    top1_b: dict[int, int], tr30_b: dict[int, Any],
) -> list[dict[str, Any]]:
    """Run strict DEV25 (<= 2025-12-31) LOO & Quantile-Matched 1-for-1 Theme Swaps (zero 2026 peek)."""
    lc = compute_layer_c_atoms(df_dev, feat_dev)
    sc52, br0 = sp52_dev["sc"], sp52_dev["br"]
    is_pol, is_sg, is_pb, is_us = br0 == "POL", br0 == "SG", br0 == "PB", br0 == "US"
    sw2_r20 = df_dev["sw2_r20"].fillna(0.0).to_numpy(np.float64)
    sw2_dd120 = df_dev["sw2_dd120"].fillna(0.0).to_numpy(np.float64)
    sp2 = df_dev["t2_bsub_sp2"].fillna(0.0).to_numpy(np.float64)
    sg_sw2 = np.where(is_sg, np.round(np.interp(sw2_r20, [0.02, 0.08, 0.18], [6.0, 15.0, 22.0]), 2), 0.0)
    pb_sw2 = np.where(is_pb, np.round(np.interp(sw2_r20, [0.025, 0.10, 0.22], [6.0, 15.0, 20.0]), 2), 0.0)
    pol_sw2 = np.where(is_pol, np.round(np.interp(-sw2_dd120, [0.04, 0.12, 0.25], [2.0, 8.0, 14.0]), 2), 0.0)
    us_sp2 = np.where(is_us, np.round(np.interp(sp2, [0.05, 0.25, 0.50], [0.0, 8.0, 14.0]), 2), 0.0)
    cl1m_corr = mm_dev["cl1m_avg_corr"].fillna(0.55).to_numpy(np.float64)
    cl3m_sz = mm_dev["cl3m_size"].fillna(1.0).to_numpy(np.float64)
    l2_ex1 = mm_dev["l2_ex_1m"].fillna(0.0).to_numpy(np.float64)
    l2_zt = mm_dev["l2_zt_dens"].fillna(0.0).to_numpy(np.float64)
    tot_sc = mm_dev["total_score"].fillna(40.0).to_numpy(np.float64)
    tape_sc = mm_dev["tape_score"].fillna(40.0).to_numpy(np.float64)

    def _q1(old_d: np.ndarray, new_d: np.ndarray, msk: np.ndarray) -> np.ndarray:
        cand = msk & (sc52 >= 80.0)
        rp = int((msk & (sc52 >= 95.0)).sum())
        if rp == 0 or not cand.any():
            return np.zeros_like(sc52)
        bsub = sc52[cand] + old_d[cand] + new_d[cand]
        kth = np.partition(bsub, max(0, len(bsub) - rp))[max(0, len(bsub) - rp)]
        return np.where(msk, old_d + new_d + (95.0 - float(kth)), 0.0)

    def _ctr(atom: np.ndarray, msk: np.ndarray) -> np.ndarray:
        mr = msk & (sc52 >= 90.0)
        return np.where(msk, -atom + (float(np.mean(atom[mr])) if mr.any() else 0.0), 0.0)

    items = [
        ("BASE_L52_DEV25", set(), set(), None, None),
        ("LOO_NO_L48_ZSXQ_SIL", set(), {"L48_ZSXQ_SIL"}, None, None),
        ("LOO_NO_M5a_ZSXQ_C25", {"M5a_ZSXQ_C25"}, set(), None, None),
        ("LOO_NO_M4a_US_SV30", {"M4a_US_SV30_PLUS4"}, set(), None, None),
        ("LOO_NO_L5_ATTN_ALL", {"M4a_US_SV30_PLUS4", "M4b_POL_BT3_RFM60", "M5a_ZSXQ_C25"}, set(), None, None),
        ("LOO_NO_L48_POL_B0", set(), {"L48_POL_B0"}, None, None),
        ("LOO_NO_L48_HN_VETO", set(), {"L48_HN_VETO"}, None, None),
        ("BN_NO_W4A_BUW", set(), set(), _ctr(lc["C_W4A_BUW"], br0 != "POL"), None),
        ("BN_NO_ALL_SUB_THEME", set(), set(), _ctr(lc["C_W4A_BUW"], br0 != "POL") + _ctr(lc["C_SG_T4_PWL"], is_sg) + _ctr(lc["C_PB_T4_PWL"], is_pb) + _ctr(lc["C_SG_PB_EXTZT"], is_sg | is_pb) + _ctr(us_sp2, is_us), None),
        ("BN_NO_POL_SW2_DD120", set(), set(), _ctr(pol_sw2, is_pol), None),
        ("BN_NO_ALL_SW2", set(), set(), _ctr(sg_sw2, is_sg) + _ctr(pb_sw2, is_pb) + _ctr(pol_sw2, is_pol), None),
        ("Q1_US_SP2_TO_C3DSH", set(), set(), _q1(-us_sp2, np.where(is_us, _pwl(mm_dev["c3d_shift"].fillna(0.0).to_numpy(np.float64), [-0.1, 0.0, 0.2], [-2.0, 4.0, 12.0]), 0.0), is_us), None),
        ("Q1_EXTZT_TO_L2ZT", set(), set(), _q1(-lc["C_SG_PB_EXTZT"], np.where(is_sg | is_pb, _pwl(l2_zt, [0.0, 0.04, 0.12], [0.0, 6.0, 12.0]), 0.0), is_sg | is_pb), None),
        ("Q1_W4A_TO_TOT_TAPE", set(), set(), _q1(-lc["C_W4A_BUW"], np.where(br0 != "POL", _pwl(tot_sc, [30, 50, 75], [-6, 2, 8]) + _pwl(tape_sc, [30, 50, 75], [-4, 2, 8]), 0.0), br0 != "POL"), None),
        ("Q1_SGT4_TO_L2EX_CL1M", set(), set(), _q1(-lc["C_SG_T4_PWL"], np.where(is_sg, _pwl(cl1m_corr, [0.45, 0.65, 0.85], [-4, 4, 10]) + _pwl(l2_ex1, [-0.05, 0.02, 0.12], [-4, 2, 10]), 0.0), is_sg), None),
        ("Q1_PBT4_TO_CL1M_L2ZT", set(), set(), _q1(-lc["C_PB_T4_PWL"], np.where(is_pb, _pwl(cl1m_corr, [0.45, 0.65, 0.85], [-4, 4, 10]) + _pwl(l2_zt, [0, 0.04, 0.12], [-2, 3, 10]), 0.0), is_pb), None),
        ("Q1_SGSW2_TO_L2EX1M", set(), set(), _q1(-sg_sw2, np.where(is_sg, _pwl(l2_ex1, [-0.05, 0.03, 0.15], [4, 14, 22]), 0.0), is_sg), None),
        ("Q1_PBSW2_TO_L2EX1M", set(), set(), _q1(-pb_sw2, np.where(is_pb, _pwl(l2_ex1, [-0.05, 0.03, 0.15], [4, 14, 20]), 0.0), is_pb), None),
        ("Q1_POLSW2_TO_CL3MSZ", set(), set(), _q1(-pol_sw2, np.where(is_pol, _pwl(cl3m_sz, [1, 4, 10], [2, 8, 14]), 0.0), is_pol), None),
        ("REASM_C1_NP_CL1M_DEV25", set(), set(), None, ("NP_CL1M",)),
        ("REASM_C2_NO_M4aM5a_CL1M_DEV25", {"M4a_US_SV30_PLUS4", "M5a_ZSXQ_C25"}, set(), None, ("NP_CL1M",)),
    ]
    rows = []
    # Also run pre-B6 & NO_M1_GATE exact check on DEV25
    m3_d = s4a.build_m3_resid_pit(px_dev, DEV_CUT)
    rec_d = s4a.compute_l48_exact_and_wide_pol(df_dev, m3_d)
    sc_rec_d = rec_d["sc_l48_recon_unclamped"]
    sig_ti_d, jj_d = df_dev["sig_ti"].to_numpy(np.int32), df_dev["j"].to_numpy(np.int32)
    s2_d = m3_d["stock_sw2"][sig_ti_d, jj_d]
    sw2_t4_r = np.where((s2_d >= 0) & (s2_d < m3_d["K2"]), m3_d["sw2_t4"][sig_ti_d, np.maximum(s2_d, 0)], 50.0)
    sw2_max_d = (m3_d["sw2_t4"].max(axis=1) >= 60.0)[sig_ti_d]
    m_safe = (df_dev["listed_days"].to_numpy() >= 120) & (df_dev["tox_90d_t1_0925"].to_numpy() == 0) & (df_dev["reg_risk_10d"].to_numpy() == 0) & (df_dev["is_yizi"].to_numpy() == 0)
    lasa_d = df_dev["lhb_lasa_1d"].fillna(0).to_numpy(np.float64); abps_d = df_dev["abps"].fillna(0).to_numpy(np.float64); fc_d = df_dev["fund_cnt"].fillna(0).to_numpy(np.float64)
    safe_d = m_safe & ((lasa_d <= 16.0) | ((abps_d >= 6.0) & (fc_d >= 20.0) & (lasa_d <= 48.0)))
    pol_e = safe_d & (abps_d >= 2.0) & ((df_dev["pol_macro_shock"].fillna(0)>=0.25)|(df_dev["pol_liq_5d"].fillna(0)>=1)|(df_dev["pol_rescue_10d"].fillna(0)>=1)) & (df_dev["c3_dd120"].fillna(0)<=-0.025) & (df_dev["pos60"].fillna(1)<=0.58) & (df_dev["ret1"].fillna(0)>=0.035) & (df_dev["is_zt"].fillna(0)==0) & (fc_d>=8.0) & (df_dev["real_turn"].fillna(99)<=18.0) & (df_dev["mkt_rk_r1"].fillna(0)>=0.88-1e-6)
    dem_d = _pwl(lasa_d,[0,7,14,24,40],[0,0,-5,-15,-26])+_pwl(df_dev["lhb_lasa_5d"].fillna(0).to_numpy(np.float64),[0,12,22,35],[0,0,-3,-8])+df_dev["climax_mine"].fillna(0).to_numpy(np.float64)*-9-3.5*df_dev["t2_any_brk"].fillna(0).to_numpy(np.float64)+_pwl(df_dev["pol_crack_5d"].fillna(0).to_numpy(np.float64),[0,1,3],[0,-3,-7])
    ib_d = _pwl(df_dev["lhb_inst_1d"].fillna(0).to_numpy(np.float64),[0,0.02,0.06,0.12],[0,4,9,14])+_pwl(df_dev["lhb_inst_10d"].fillna(0).to_numpy(np.float64),[0,0.05,0.15,0.30],[0,3,6,9])
    pf_d = _pwl(df_dev["pol_macro_shock"].fillna(0).to_numpy(np.float64),[0.2,0.5,1.0,1.8],[10,22,34,42])+_pwl(df_dev["pol_liq_5d"].fillna(0).to_numpy(np.float64),[0,1,2],[0,10,16])+_pwl(df_dev["pol_rescue_10d"].fillna(0).to_numpy(np.float64),[0,1,3],[0,8,15])+_pwl(df_dev["pol_dom_5d"].fillna(0).to_numpy(np.float64),[0,1,3],[0,3,6])+_pwl(-df_dev["c3_dd120"].fillna(0).to_numpy(np.float64),[0.03,0.08,0.16],[5,16,24])+_pwl(-sw2_dd120,[0.04,0.12,0.25],[2,8,14])+_pwl(df_dev["pos60"].fillna(1).to_numpy(np.float64),[0.05,0.30,0.58],[16,9,0])+_pwl(fc_d,[8,30,90],[5,11,17])+df_dev["is_20cm"].fillna(0).to_numpy(np.float64)*10+_pwl(df_dev["real_turn"].fillna(0).to_numpy(np.float64),[3,10,18],[4,0,-6])+ib_d*0.5+dem_d-22.0
    sc_nom1_d = np.where(pol_e, pf_d, -1e9)
    m1_blk_d = (sc_nom1_d >= 95.0) & sw2_max_d & (sw2_t4_r < 35.0) & (df_dev["sw2_pct_r20"].fillna(0.5).to_numpy(np.float64) < 0.50) & (sc_rec_d < -1e8)
    for b6_nm, b6_sc0 in [("LOO_PREB6_WITH_M1", sc_rec_d), ("LOO_PREB6_NO_M1", np.where(m1_blk_d, sc_nom1_d, sc_rec_d))]:
        ft = feat_dev.copy(); ft["sc0"] = b6_sc0
        sp_b6 = to_l52_spec(build_l51_modular(df_dev, ft, bun_dev), avm_c_d, avm_p_d, dma20_d)
        rb = eval_dev25(df_dev, px_dev, sp_b6["sc"], sp_b6["hd"], sp_b6["tr"], sp_b6["tie"], None, top1_b, tr30_b, run_mc=False, run_80=True)
        rows.append({"Table": "DEV25_LOO_SWAPS", "Spec": b6_nm, "nDays": rb["nD"], "EW_IS_30": round(rb["EW_TR"], 2), "EW_VAL_30": round(rb["EW_VL"], 2), "EW_DEV25_30": round(rb["EW_FU"], 2), "EW_DEV25_80": round(rb["EW80_FU"], 2), "2S_DEV25_30": round(rb["2S_FU"], 2), "Act1S_DEV25_30": round(rb["Act1S_FU"], 2), "DiffDays": rb["diff_days"], "Diff_ExTop1_Pct": rb["diff_exTop1"]})
    for nm, om, o8, d0, post in items:
        sp_t = to_l52_spec(build_l51_modular(df_dev, feat_dev, bun_dev, off_mods=om, off_l48=o8, sc0_delta=d0), avm_c_d, avm_p_d, dma20_d)
        sc_v = sp_t["sc"]
        if post == ("NP_CL1M",):
            sc_v = np.where((sp_t["br"] != "POL") & (sc_v >= 95.0), np.maximum(sc_v + _pwl(cl1m_corr, [0.45, 0.65, 0.85], [-2.0, 0.0, 4.0]), 95.01), sc_v)
        r = eval_dev25(df_dev, px_dev, sc_v, sp_t["hd"], sp_t["tr"], sp_t["tie"], None, top1_b, tr30_b, run_mc=False, run_80=True)
        rows.append({"Table": "DEV25_LOO_SWAPS", "Spec": nm, "nDays": r["nD"], "EW_IS_30": round(r["EW_TR"], 2), "EW_VAL_30": round(r["EW_VL"], 2), "EW_DEV25_30": round(r["EW_FU"], 2), "EW_DEV25_80": round(r["EW80_FU"], 2), "2S_DEV25_30": round(r["2S_FU"], 2), "Act1S_DEV25_30": round(r["Act1S_FU"], 2), "DiffDays": r["diff_days"], "Diff_ExTop1_Pct": r["diff_exTop1"]})
    return rows


def _trace_daily_vec(
    df: pd.DataFrame, px: dict[str, Any], sc: np.ndarray, hd: np.ndarray, tr: np.ndarray,
    tie: np.ndarray, veto: np.ndarray | None, i1_cut: int, rt_bps: float = 30.0,
) -> tuple[np.ndarray, dict[int, tuple[int, np.ndarray, float, int]], dict[int, int]]:
    """Build daily EW return vector, trade ledger, and top1 map strictly from px traces."""
    dates = px["dates"]
    T_w = i1_cut + 1
    top1, _, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
    cb, cs = core.calc_fee_rates(rt_bps)
    day_r: list[list[float]] = [[] for _ in range(T_w)]
    tr_map: dict[int, tuple[int, np.ndarray, float, int]] = {}
    for et in sorted(top1):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
            continue
        r0 = top1[et]
        m = int(jj[r0])
        ex_t, dr_t, net_r = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), float(px["ao"][et, m]), cb, cs)
        tr_map[et] = (ex_t, dr_t, net_r, int(sig_ti[r0]))
        for si, rv in enumerate(dr_t):
            if et + si < T_w:
                day_r[et + si].append(float(rv))
    p_arr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    return p_arr, tr_map, top1


def _trade_stats(ets: list[int], tr_map30: dict[int, Any], tr_map80: dict[int, Any]) -> dict[str, Any]:
    rets30 = np.array([tr_map30[e][2] * 100.0 for e in ets if e in tr_map30], dtype=np.float64)
    rets80 = np.array([tr_map80[e][2] * 100.0 for e in ets if e in tr_map80], dtype=np.float64)
    if not len(rets30):
        return {"nSig": 0, "WR_Pct": 0.0, "Mean30_Pct": 0.0, "Med30_Pct": 0.0, "RR": 0.0, "Comp30_x": 1.0, "Comp80_x": 1.0, "ExTop3_x": 1.0}
    pos, neg = rets30[rets30 > 0], rets30[rets30 <= 0]
    rr = float(abs(pos.mean() / neg.mean())) if (len(pos) > 0 and len(neg) > 0 and neg.mean() != 0) else 9.99
    s30 = np.sort(1.0 + rets30 / 100.0)
    return {
        "nSig": int(len(rets30)),
        "WR_Pct": round(float((rets30 > 0).mean() * 100.0), 1),
        "Mean30_Pct": round(float(rets30.mean()), 2),
        "Med30_Pct": round(float(np.median(rets30)), 2),
        "RR": round(rr, 2),
        "Comp30_x": round(float(np.prod(1.0 + rets30 / 100.0)), 2),
        "Comp80_x": round(float(np.prod(1.0 + rets80 / 100.0)), 2),
        "ExTop3_x": round(float(np.prod(s30[:-3])) if len(s30) > 3 else 1.0, 2),
    }


def slice_era_and_turnover(
    name: str, df: pd.DataFrame, px: dict[str, Any], amt_map: dict[str, float],
    sc: np.ndarray, hd: np.ndarray, tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    br_vec: np.ndarray | None = None, i1_cut: int = 0,
) -> list[dict[str, Any]]:
    """Slice strategy by F077 5 Eras & T-1 market turnover tiers (30/80bps + CSI300 excess)."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    p30, tr30, top1 = _trace_daily_vec(df, px, sc, hd, tr, tie, veto, i1_cut, 30.0)
    p80, tr80, _ = _trace_daily_vec(df, px, sc, hd, tr, tie, veto, i1_cut, 80.0)
    hf30 = np.array([1.0 if p30[i] != 0.0 else 0.0 for i in range(len(p30))], dtype=np.float64)
    all_ets = sorted(tr30.keys())
    rows: list[dict[str, Any]] = []
    for elbl, lo, hi in ERAS:
        m_d = (dates >= lo) & (dates <= hi)
        if not m_d.any():
            continue
        i0_e, i1_e = int(np.searchsorted(dates, lo, side="left")), int(np.searchsorted(dates, hi, side="right")) - 1
        m_sm30 = ref._slice_metrics(dates, p30, hf30, c300, pd.DataFrame(), lo, hi)
        m_sm80 = ref._slice_metrics(dates, p80, hf30, c300, pd.DataFrame(), lo, hi)
        ew30_m, ew80_m, ex300 = m_sm30["mult"], m_sm80["mult"], m_sm30["ex300_pct"]
        ets_e = [e for e in all_ets if lo <= str(dates[e]) <= hi and not (ref.CUTOFF_924_LO <= str(dates[e]) <= ref.CUTOFF_924_HI)]
        ts = _trade_stats(ets_e, tr30, tr80)
        act_e = ref._replay_single_slot(tr30, dates, c300, i0_e, i1_e, 0)
        br_str = ""
        if br_vec is not None and ets_e:
            bc: dict[str, int] = {}
            for e in ets_e:
                b = str(br_vec[top1[e]])
                bc[b] = bc.get(b, 0) + 1
            br_str = str(bc)
        rows.append({
            "Table": "ERA_TURNOVER_SLICES", "Spec": name, "SliceType": "ERA", "Slice": elbl,
            "SliceDays": int(m_d.sum()), **ts, "EW30_x": round(ew30_m, 2), "EW80_x": round(ew80_m, 2),
            "Act1S30_x": act_e["mult"], "Act1S_Ex300_Pct": act_e["ex300_pct"],
            "EW_Ex300_Pct": round(ex300, 2), "BranchMix": br_str,
        })
    px_amt = np.array([amt_map.get(str(dates[max(i - 1, 0)]), np.nan) for i in range(len(dates))], dtype=np.float64)
    for tlbl, alo, ahi in TURN_TIERS:
        m_t = (dates >= IS_LO) & (px_amt >= alo) & (px_amt < ahi)
        ets_t = [e for e in all_ets if (px_amt[e] >= alo) and (px_amt[e] < ahi)]
        ts = _trade_stats(ets_t, tr30, tr80)
        rows.append({
            "Table": "ERA_TURNOVER_SLICES", "Spec": name, "SliceType": "TURNOVER_T1", "Slice": tlbl,
            "SliceDays": int(m_t.sum()), **ts, "EW30_x": ts["Comp30_x"], "EW80_x": ts["Comp80_x"],
            "Act1S30_x": np.nan, "Act1S_Ex300_Pct": np.nan, "EW_Ex300_Pct": np.nan, "BranchMix": "",
        })
    return rows


def _build_perturbed_l52(df: pd.DataFrame, base: dict[str, Any], dma20: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Perturb L5.1 + L5.2 PB_DMA20 + C6 jointly by +-10%."""
    sc_pre, c6_p = core._build_perturbed_l5_pre(df, base, rng)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    lo_pb = -0.03 * rng.uniform(0.9, 1.1)
    hi_pb = 0.08 * rng.uniform(0.9, 1.1)
    w_pb = 15.0 * rng.uniform(0.9, 1.1)
    new_pb = np.where((dma20 >= lo_pb) & (dma20 <= hi_pb), w_pb, 0.0)
    sc52_pre = np.where((base["br"] == "PB") & (sc_pre > -1e8), sc_pre - old_pb + new_pb, sc_pre)
    sc52_p = s4a._apply_npol_ge2(df, np.where((sc52_pre >= 95.0) & c6_p, -1e9, sc52_pre), base["br"])
    return sc52_p, c6_p


def run_joint_mc50(
    df: pd.DataFrame, px: dict[str, Any], tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    i1_cut: int, i0_full: int, i0_o26: int, hd_builder: Any, sc_builder: Any,
) -> tuple[float, float, float, float, float]:
    """Run 50x +-10% joint parameter perturbation across FULL & OOS26."""
    dates, c300 = px["dates"], px["c300_c"]
    rng = np.random.default_rng(20261214)
    ew_ms, s2_ms, a1_ms, o26_ms = [], [], [], []
    sig_ti, jj = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    s2_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
    for _ in range(50):
        sc_p = sc_builder(rng)
        hd_p = hd_builder(rng)
        p30, tr30_p, top1_p = _trace_daily_vec(df, px, sc_p, hd_p, tr, tie, veto, i1_cut, 30.0)
        _, pool_p, _, _, _, hd_v, _ = ref._pick_and_sort_pool(df, sc_p, hd_p, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
        ew_ms.append(ref._slice_metrics(dates[: i1_cut + 1], p30, np.ones_like(p30), c300[: i1_cut + 1], pd.DataFrame(), IS_LO, FULL_END)["mult"])
        act_p = ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)
        act26_p = ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)
        s2_p = rext.eval_k_slot_portfolio(px, df, pool_p, sig_ti, jj, hd_v, None, None, veto, i0_full, i1_cut, K=2, rt_bps=30.0, trace_cache=s2_cache)
        a1_ms.append(act_p["mult"]); o26_ms.append(act26_p["mult"]); s2_ms.append(s2_p["FULL"]["mult"])
    return (round(float(np.median(ew_ms)), 2), round(float(np.median(s2_ms)), 2),
            round(float(np.median(a1_ms)), 2), round(float(np.percentile(a1_ms, 10)), 2),
            round(float(np.median(o26_ms)), 2))


def eval_gate5_row(
    name: str, role: str, df: pd.DataFrame, px: dict[str, Any], base_l52: dict[str, Any],
    p5_ref: dict[int, float], sc_u: np.ndarray, hd_u: np.ndarray, tr_u: np.ndarray, tie_u: np.ndarray,
    veto_u: np.ndarray | None, i1_cut: int, i0_full: int, i0_o26: int,
    joint_mc_fns: tuple[Any, Any] | None = None, do_spot: bool = False,
) -> tuple[dict[str, Any], float]:
    """Run Gate 5 full D15 metrics (IS/VAL/Near3Y/OOS26/FULL, 30/80/120bps) + optional 50x joint MC."""
    r = rext.evaluate_strategy_ext(df, sc_u, hd_u, sweet_lo=-2.0, sweet_hi=4.5, thr=95.0, tier_vec=tr_u, tie_vec=tie_u, veto_mask=veto_u, px=px, l48_p5_ref=p5_ref, end_date=FULL_END)
    ex = core.eval_80bps_and_ex(df, sc_u, hd_u, tr_u, tie_u, veto_u, px, FULL_END)
    ew, s2, s2_120 = r["EW_Top1"], r["TwoSlot"]["30bps"], r["TwoSlot"]["120bps"]
    p5f, p5o = r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]

    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    p30, tr30, _ = _trace_daily_vec(df, px, sc_u, hd_u, tr_u, tie_u, veto_u, i1_cut, 30.0)
    i0_n3 = int(np.searchsorted(dates, NEAR3Y_LO, side="left"))
    m_n3 = ref._slice_metrics(dates, p30, np.ones_like(p30), c300, pd.DataFrame(), NEAR3Y_LO, FULL_END)
    ew_n3, ew_n3_ex = m_n3["mult"], m_n3["ex300_pct"]
    act_n3 = ref._replay_single_slot(tr30, dates, c300, i0_n3, i1_cut, 0)
    m_is = ref._slice_metrics(dates, p30, np.ones_like(p30), c300, pd.DataFrame(), IS_LO, "2023-12-31")
    ew_is_ex = m_is["ex300_pct"]

    jm = (np.nan, np.nan, np.nan, np.nan, np.nan)
    if joint_mc_fns is not None:
        jm = run_joint_mc50(df, px, tr_u, tie_u, veto_u, i1_cut, i0_full, i0_o26, joint_mc_fns[0], joint_mc_fns[1])
    spot_max = 0.0
    if do_spot:
        sp_chk = core.spot_check_a_daily(df, base_l52["sc_l52"], sc_u, {**base_l52, "hd": hd_u}, px, FULL_END, top_k=5)
        spot_max = max([x["abs_diff"] for x in sp_chk], default=0.0)
        assert all(x["pass"] for x in sp_chk), f"spot_check_a_daily failed on {name}: {sp_chk}"

    row = {
        "Table": "GATE5_CANDIDATES", "Spec": name, "Role": role, "nDays": int(ew["n_signal_days"]),
        "EW_IS_30": ew["TRAIN_30"]["mult"], "EW_IS_Ex300": round(ew_is_ex, 2),
        "EW_VL_30": ew["VAL_30"]["mult"], "EW_N3Y_30": ew_n3, "EW_N3Y_Ex300": ew_n3_ex,
        "EW_26_30": ew["OOS26_30"]["mult"], "EW_26_80": ex["EW80_26"], "EW_26_120": ew["OOS26_120"]["mult"], "EW_26_Ex300": ew["OOS26_30"]["ex300_pct"],
        "EW_FU_30": ew["FULL_30"]["mult"], "EW_FU_80": ex["EW80_FU"], "EW_FU_120": ew["FULL_120"]["mult"],
        "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex["EW_Ex5_30"], "EW_MDD": ew["FULL_30"]["mdd_pct"], "EW_Ex300": ew["FULL_30"]["ex300_pct"],
        "2S_FU_30": s2["FULL"]["mult"], "2S_FU_80": ex["2S80_FU"], "2S_FU_120": s2_120["FULL"]["mult"], "2S_26_30": s2["OOS26"]["mult"], "2S_MDD": s2["FULL"]["mdd_pct"],
        "Act1S_30": p5f["Actual_Start0"], "Act1S_80": ex["Act1S80_FU"], "Act1S_120": ex["Act1S120_FU"],
        "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "Act1S_WR": p5f["Actual_Start0_WR"], "Act1S_MDD": p5f["Actual_Start0_MDD"],
        "Act1S_N3Y": act_n3["mult"], "Act1S_N3Y_Ex300": act_n3["ex300_pct"],
        "OOS26_1S_30": p5o["Actual_Start0"], "OOS26_1S_WR": p5o["Actual_Start0_WR"], "OOS26_Ex300": p5o["Actual_Start0_Ex300"],
        "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"],
        "Joint50_EW_Med": jm[0], "Joint50_2S_Med": jm[1], "Joint50_Act1S_Med": jm[2], "Joint50_Act1S_P10": jm[3], "Joint50_OOS26_Med": jm[4],
        "SpotCheck_MaxDiff": spot_max,
    }
    return row, spot_max


def _perturb_l2pb_mask(df: pd.DataFrame, mm: pd.DataFrame, mkt_amt_t1: np.ndarray, thr_amt: float, rng: np.random.Generator) -> np.ndarray:
    """Perturb all T2_L2PB_5D thresholds simultaneously by +-10%."""
    u = lambda x: x * rng.uniform(0.9, 1.1)
    abps = df["abps"].fillna(0.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].fillna(0.0).to_numpy(np.float64)
    ret1 = df["ret1"].fillna(0.0).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    clv = df["clv"].fillna(0.5).to_numpy(np.float64)
    l2_ex1 = mm["l2_ex_1m"].fillna(0.0).to_numpy(np.float64)
    chain_sc = mm["chain_score"].fillna(20.0).to_numpy(np.float64)
    hyg = (df["buyable_t1o"].to_numpy() == 1) & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0) & (df["t1_open_gap_pct"].to_numpy() >= -2.0) & (df["t1_open_gap_pct"].to_numpy() <= 4.5) & (df["is_zt"].fillna(0).to_numpy() == 0) & (df["listed_days"].fillna(0).to_numpy() >= 60)
    return hyg & (abps >= u(4.5)) & (lasa <= u(14.0)) & (l2_ex1 >= u(0.03)) & (chain_sc >= u(10.0)) & (avm20 >= u(0.50)) & (avm20 <= u(1.10)) & (dma20 >= u(-0.02)) & (dma20 <= u(0.08)) & (ret1 >= 0.0) & (ret1 <= u(0.045)) & (clv >= u(0.50)) & (mkt_amt_t1 >= u(thr_amt))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, feat = build_and_cache_step0(force=False)
    px = ref._get_px(FULL_END)
    assert not any(str(t).endswith(".BJ") for t in px["tickers"]), "ZERO .BJ VIOLATION"

    ds_str = df["date"].astype(str).to_numpy()
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    mr_amt = pd.read_parquet(DATA / "feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr_amt["trade_date"].astype(str).str[:10], mr_amt["mkt_amt_yi"].astype(float)))
    mkt_amt_t1 = np.array([amt_map.get(d, np.nan) for d in ds_str], dtype=np.float64)

    # Gate 0A: 2024-12-31 Physical Truncation Zero-Drift Check on 82-track alignment
    mm_full = align_82track_pit(df, FULL_END)
    m_tr = ds_str <= TRUNC_CUT
    mm_tr = align_82track_pit(df.loc[m_tr].reset_index(drop=True), TRUNC_CUT)
    chk_cols = ["total_score", "chain_score", "tape_score", "pct_rank_in_l2", "l2_ex_1m", "l2_reg_num", "cl1m_avg_corr", "cl1m_size", "c3d_shift", "c3d_up", "ml_max_shift_3m", "ml_any_pure_disc"]
    max_drift = max(float(np.nanmax(np.abs(mm_full.loc[m_tr, c].fillna(-999.0).to_numpy(np.float64) - mm_tr[c].fillna(-999.0).to_numpy(np.float64)))) for c in chk_cols)
    print(f"[TRUNC_ZERO_DRIFT_2024] max_abs_diff={max_drift:.1e}")
    assert max_drift == 0.0, f"PIT drift detected: {max_drift}"
    del mm_tr

    # Gate 0B: Exact L5.2 Baseline Parity Check
    m2_f, m3_f = s4a.build_m2_seesaw_pit(px, FULL_END), s4a.build_m3_resid_pit(px, FULL_END)
    bun_f = s4a.build_pit_bundle(df, px, FULL_END, m2_f, m3_f)
    base_l51 = core.build_l51_base(df, px, FULL_END, m2_f, m3_f)
    avm_c, avm_p = base_l51["avm20"], base_l51["prev_avm20"]
    sp52_f = to_l52_spec(build_l51_modular(df, feat, bun_f), avm_c, avm_p, dma20)
    sc52, hd52, tr52, tie52, veto52 = sp52_f["sc"], sp52_f["hd"], sp52_f["tr"], sp52_f["tie"], sp52_f["veto"]
    base_l52 = {**base_l51, "sc_l52": sc52}

    i1_cut = int(np.searchsorted(px["dates"], FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(px["dates"], IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(px["dates"], OOS26_LO, side="left"))
    g5_base = rext.evaluate_strategy_ext(df, sc52, hd52, sweet_lo=-2.0, sweet_hi=4.5, thr=95.0, tier_vec=tr52, tie_vec=tie52, veto_mask=veto52, px=px, l48_p5_ref=None, end_date=FULL_END)
    p5_ref = g5_base["perturb5_raw_mults"]
    ex_b = core.eval_80bps_and_ex(df, sc52, hd52, tr52, tie52, veto52, px, FULL_END)
    par_got = {
        "nDays": int(g5_base["EW_Top1"]["n_signal_days"]), "EW_FULL_30": g5_base["EW_Top1"]["FULL_30"]["mult"],
        "EW_FULL_80": ex_b["EW80_FU"], "EW_FULL_120": g5_base["EW_Top1"]["FULL_120"]["mult"],
        "2Slot_FULL_30": g5_base["TwoSlot"]["30bps"]["FULL"]["mult"], "Act_1S_FULL_30": g5_base["MC50_Perturb5"]["FULL"]["Actual_Start0"],
        "Act_1S_Ex3": g5_base["MC50_Perturb5"]["FULL"]["Actual_Start0_Ex3"], "OOS26_1S_30": g5_base["MC50_Perturb5"]["OOS26"]["Actual_Start0"],
        "MC50_Med": g5_base["MC50_Perturb5"]["FULL"]["Perturb5_Med"], "MC50_P10": g5_base["MC50_Perturb5"]["FULL"]["Perturb5_P10"],
    }
    for k, exp in core.L52_BASELINE_PARITY.items():
        assert abs(par_got[k] - exp) <= 0.02, f"L52 parity fail {k}: got {par_got[k]} exp {exp}"
    print(f"[L52_PARITY_OK] {par_got}")

    # DEV25 Strict LOO & Theme Swap Suite (<= 2025-12-31, zero 2026 peek)
    m_dev = ds_str <= DEV_CUT
    df_d, feat_d, mm_d = df.loc[m_dev].reset_index(drop=True), feat.loc[m_dev].reset_index(drop=True), mm_full.loc[m_dev].reset_index(drop=True)
    px_d = ref._get_px(DEV_CUT)
    bun_d = s4a.build_pit_bundle(df_d, px_d, DEV_CUT, s4a.build_m2_seesaw_pit(px_d, DEV_CUT), s4a.build_m3_resid_pit(px_d, DEV_CUT))
    avm_cd, avm_pd = core.compute_exact_avm_pair(df_d, px_d)
    dma20_d = df_d["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    sp52_d = to_l52_spec(build_l51_modular(df_d, feat_d, bun_d), avm_cd, avm_pd, dma20_d)
    i1_d = int(np.searchsorted(px_d["dates"], DEV_CUT, side="right")) - 1
    t1_d, pl_d, st_d, _, _, hd_d, jj_d = ref._pick_and_sort_pool(df_d, sp52_d["sc"], sp52_d["hd"], None, None, -2.0, 4.5, 95.0, sp52_d["tr"], sp52_d["tie"], None, i1_d)
    _, _, tr30_d, _, _, _ = rext._build_ew_and_traces(px_d, df_d, t1_d, pl_d, st_d, jj_d, hd_d, None, None, i1_d)
    loo_rows = run_dev25_ablation_suite(df_d, feat_d, bun_d, px_d, mm_d, sp52_d, avm_cd, avm_pd, dma20_d, t1_d, tr30_d)
    del df_d, feat_d, mm_d, bun_d


    # Build ALL frozen Stage 2 candidates on FULL (frozen solely from DEV25 above; blind single-shot OOS26)
    br_sig = build_branch_signals(df, mm_full, mkt_amt_t1)
    cl1m_corr = br_sig["cl1m_corr"]
    l52_day = pd.Series((sc52 >= 95.0)).groupby(sig_ti).transform("any").to_numpy()
    sg_pb_day = pd.Series((sc52 >= 95.0) & ((sp52_f["br"] == "SG") | (sp52_f["br"] == "PB"))).groupby(sig_ti).transform("any").to_numpy()

    def _np_cl1m_tilt(sp_in: dict[str, Any], rng: np.random.Generator | None = None) -> np.ndarray:
        lo_c, hi_c = (-2.0, 4.0) if rng is None else (-2.0 * rng.uniform(0.9, 1.1), 4.0 * rng.uniform(0.9, 1.1))
        c_mid = 0.65 if rng is None else 0.65 * rng.uniform(0.9, 1.1)
        return np.where((sp_in["br"] != "POL") & (sp_in["sc"] >= 95.0), np.maximum(sp_in["sc"] + _pwl(cl1m_corr, [0.45, c_mid, 0.85], [lo_c, 0.0, hi_c]), 95.01), sp_in["sc"])

    sp_c1 = {**sp52_f, "sc": _np_cl1m_tilt(sp52_f)}
    sp_c2_raw = to_l52_spec(build_l51_modular(df, feat, bun_f, off_mods={"M4a_US_SV30_PLUS4", "M5a_ZSXQ_C25"}), avm_c, avm_p, dma20)
    sp_c2 = {**sp_c2_raw, "sc": _np_cl1m_tilt(sp_c2_raw)}

    # 50x +-10% joint MC perturbation builders for L52, REASM_C1, T2_L2PB_17T_5D, L52_CASH20T_L2PB5D, L52_SWAP20T_L2PB5D
    def _j_l52(rng): return _build_perturbed_l52(df, base_l51, dma20, rng)[0]
    def _j_c1(rng):
        sc_p, _ = _build_perturbed_l52(df, base_l51, dma20, rng)
        return _np_cl1m_tilt({"sc": sc_p, "br": base_l51["br"]}, rng)
    def _j_c2(rng):
        sc_pre, c6_p = core._build_perturbed_l5_pre(df, base_l51, rng)
        # Strip M4a/M5a bonuses before PB_DMA20 + npol_ge2 + cl1m
        sv_h = (bun_f["sv_org_30d"] >= 20) | (bun_f["sv_cnt_30d"] >= 2)
        sc_pre = np.where((base_l51["br"] == "US") & (sc_pre >= 88.0) & sv_h, sc_pre - 4.0, sc_pre)
        sc_pre = np.where((ds_str >= "2025-05-15") & (sc_pre >= 95.0) & (df["zsxq_cnt30"].to_numpy(np.float64) > 25.0), sc_pre - 2.0, sc_pre)
        old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
        new_pb = np.where((dma20 >= -0.03 * rng.uniform(0.9, 1.1)) & (dma20 <= 0.08 * rng.uniform(0.9, 1.1)), 15.0 * rng.uniform(0.9, 1.1), 0.0)
        sc52_2 = np.where((base_l51["br"] == "PB") & (sc_pre > -1e8), sc_pre - old_pb + new_pb, sc_pre)
        sc52_2 = s4a._apply_npol_ge2(df, np.where((sc52_2 >= 95.0) & c6_p, -1e9, sc52_2), base_l51["br"])
        return _np_cl1m_tilt({"sc": sc52_2, "br": base_l51["br"]}, rng)
    def _j_t2_17(rng):
        m = _perturb_l2pb_mask(df, mm_full, mkt_amt_t1, 17000.0, rng)
        return np.where(m, br_sig["sc_l2pb"], -1e9)
    def _j_cash20(rng):
        sc_p, _ = _build_perturbed_l52(df, base_l51, dma20, rng)
        m_p = _perturb_l2pb_mask(df, mm_full, mkt_amt_t1, 20000.0, rng)
        l52_p = pd.Series((sc_p >= 95.0)).groupby(sig_ti).transform("any").to_numpy()
        return np.where(sc_p >= 95.0, sc_p, np.where((~l52_p) & m_p, br_sig["sc_l2pb"], -1e9))
    def _j_swap20(rng):
        sc_p, _ = _build_perturbed_l52(df, base_l51, dma20, rng)
        m_p = _perturb_l2pb_mask(df, mm_full, mkt_amt_t1, 20000.0, rng)
        return np.where(mkt_amt_t1 >= 20000.0 * rng.uniform(0.9, 1.1), np.where(m_p, br_sig["sc_l2pb"], -1e9), sc_p)
    _hd_52 = lambda _r: hd52
    _hd_5 = lambda _r: np.full(len(df), 5, dtype=np.int16)
    _hd_c20 = lambda _r: np.where(sc52 >= 95.0, hd52, 5).astype(np.int16)
    _hd_s20 = lambda rng: np.where(mkt_amt_t1 >= 20000.0 * rng.uniform(0.9, 1.1), 5, hd52).astype(np.int16)

    hd_5 = np.full(len(df), 5, dtype=np.int16); hd_10 = np.full(len(df), 10, dtype=np.int16)
    tr_s = np.full(len(df), 2, dtype=np.int16); tie_s = br_sig["tie"]
    rot13_m = br_sig["rot_elig"] & (mkt_amt_t1 >= 13000.0)
    rot17_m = br_sig["rot_elig"] & (mkt_amt_t1 >= 17000.0)
    t2a_17_m = br_sig["t2a_pure_elig"] & (mkt_amt_t1 >= 17000.0)
    t2b_17_m = br_sig["t2b_clust_elig"] & (mkt_amt_t1 >= 17000.0)
    l2pb13_m = br_sig["l2pb_elig"] & (mkt_amt_t1 >= 13000.0)
    l2pb17_m = br_sig["l2pb_elig"] & (mkt_amt_t1 >= 17000.0)
    l2pb20_m = br_sig["l2pb_elig"] & (mkt_amt_t1 >= 20000.0)

    cand_defs = [
        ("L52_BASELINE", "BASELINE", sc52, hd52, tr52, tie52, veto52, (_hd_52, _j_l52), False, sp52_f["br"]),
        ("REASM_C1_NP_CL1M", "REASM_FROZEN1", sp_c1["sc"], hd52, tr52, tie52, veto52, (_hd_52, _j_c1), True, sp52_f["br"]),
        ("REASM_C2_NO_M4aM5a_CL1M", "REASM_FROZEN2", sp_c2["sc"], sp_c2["hd"], sp_c2["tr"], sp_c2["tie"], sp_c2["veto"], (_hd_52, _j_c2), False, sp_c2["br"]),
        ("ROT_V2_13T_10D", "ROT_REVIVAL", np.where(rot13_m, br_sig["sc_rot"], -1e9), hd_10, tr_s, tie_s, None, None, False, np.where(rot13_m, "ROT2", "NONE")),
        ("ROT_V2_17T_5D", "ROT_REVIVAL", np.where(rot17_m, br_sig["sc_rot"], -1e9), hd_5, tr_s, tie_s, None, None, False, np.where(rot17_m, "ROT2", "NONE")),
        ("L52_CASH_ROT17T_5D", "ROT_MERGE", np.where(sc52 >= 95.0, sc52, np.where((~l52_day) & rot17_m, br_sig["sc_rot"], -1e9)), np.where(sc52 >= 95.0, hd52, 5).astype(np.int16), np.where(sc52 >= 95.0, tr52, 1).astype(np.int16), tie52, veto52, None, False, np.where(sc52 >= 95.0, sp52_f["br"], "ROT2")),
        ("L52_MAX_ROT13T_10D", "ROT_MERGE", np.maximum(sc52, np.where(rot13_m, br_sig["sc_rot"], -1e9)), np.where(sc52 >= np.where(rot13_m, br_sig["sc_rot"], -1e9), hd52, 10).astype(np.int16), np.where(sc52 >= np.where(rot13_m, br_sig["sc_rot"], -1e9), tr52, 3).astype(np.int16), tie52, veto52, None, False, np.where(sc52 >= np.where(rot13_m, br_sig["sc_rot"], -1e9), sp52_f["br"], "ROT2")),
        ("T2A_PURE_DISC_17T_10D", "TRACK2_FALSIFY", np.where(t2a_17_m, br_sig["sc_rot"], -1e9), hd_10, tr_s, tie_s, None, None, False, np.where(t2a_17_m, "T2A", "NONE")),
        ("T2B_CLUST_SUP_17T_10D", "TRACK2_PROTO_B", np.where(t2b_17_m, br_sig["sc_t2b"], -1e9), hd_10, tr_s, tie_s, None, None, False, np.where(t2b_17_m, "T2B", "NONE")),
        ("T2_L2PB_CHAIN_13T_5D", "TRACK2_PROTO_A2", np.where(l2pb13_m, br_sig["sc_l2pb"], -1e9), hd_5, tr_s, tie_s, None, None, False, np.where(l2pb13_m, "L2PB", "NONE")),
        ("T2_L2PB_CHAIN_17T_5D", "TRACK2_PROTO_A2", np.where(l2pb17_m, br_sig["sc_l2pb"], -1e9), hd_5, tr_s, tie_s, None, (_hd_5, _j_t2_17), False, np.where(l2pb17_m, "L2PB", "NONE")),
        ("L52_CASH20T_L2PB5D", "ORTHO_FILLER", np.where(sc52 >= 95.0, sc52, np.where((~l52_day) & l2pb20_m, br_sig["sc_l2pb"], -1e9)), np.where(sc52 >= 95.0, hd52, 5).astype(np.int16), np.where(sc52 >= 95.0, tr52, 1).astype(np.int16), tie52, veto52, (_hd_c20, _j_cash20), True, np.where(sc52 >= 95.0, sp52_f["br"], "L2PB")),
        ("L52_SWAP20T_L2PB5D", "REGIME_SWITCH", np.where(mkt_amt_t1 >= 20000.0, np.where(br_sig["l2pb_elig"], br_sig["sc_l2pb"], -1e9), sc52), np.where(mkt_amt_t1 >= 20000.0, 5, hd52).astype(np.int16), np.where(mkt_amt_t1 >= 20000.0, 1, tr52).astype(np.int16), tie52, veto52, (_hd_s20, _j_swap20), False, np.where(mkt_amt_t1 >= 20000.0, "L2PB", sp52_f["br"])),
        ("L52_CASH17T_NOSGPB_5D", "ORTHO_FILLER", np.where(sc52 >= 95.0, sc52, np.where((~l52_day) & (~sg_pb_day) & l2pb17_m, br_sig["sc_l2pb"], -1e9)), np.where(sc52 >= 95.0, hd52, 5).astype(np.int16), np.where(sc52 >= 95.0, tr52, 1).astype(np.int16), tie52, veto52, None, False, np.where(sc52 >= 95.0, sp52_f["br"], "L2PB")),
    ]

    g5_rows, slice_rows = [], []
    slice_names = {"L52_BASELINE", "REASM_C1_NP_CL1M", "REASM_C2_NO_M4aM5a_CL1M", "ROT_V2_17T_5D", "T2B_CLUST_SUP_17T_10D", "T2_L2PB_CHAIN_13T_5D", "T2_L2PB_CHAIN_17T_5D", "L52_CASH20T_L2PB5D", "L52_SWAP20T_L2PB5D", "L52_CASH17T_NOSGPB_5D"}
    for nm, role, sc_u, hd_u, tr_u, tie_u, veto_u, jfns, do_sp, br_u in cand_defs:
        row, sp_max = eval_gate5_row(nm, role, df, px, base_l52, p5_ref, sc_u, hd_u, tr_u, tie_u, veto_u, i1_cut, i0_full, i0_o26, jfns, do_sp)
        g5_rows.append(row)
        print(f"[G5] {nm:24s} | nD={row['nDays']:3d} IS={row['EW_IS_30']:5.2f} VL={row['EW_VL_30']:4.2f} N3Y={row['EW_N3Y_30']:5.2f} O26={row['EW_26_30']:4.2f}(80={row['EW_26_80']:4.2f},1S={row['Act1S_30']:6.2f},O26_1S={row['OOS26_1S_30']:4.2f}) | FU_EW={row['EW_FU_30']:6.2f}(80={row['EW_FU_80']:5.2f},120={row['EW_FU_120']:5.2f},Ex3={row['EW_Ex3']:5.2f}) 2S={row['2S_FU_30']:5.2f} 1S={row['Act1S_30']:6.2f}(Ex3={row['Act1S_Ex3']:5.2f}) P5={row['MC50_Med']:5.1f}/{row['MC50_P10']:5.1f} J50={row['Joint50_Act1S_Med']} Spot={sp_max:.1e}")
        if nm in slice_names:
            slice_rows.extend(slice_era_and_turnover(nm, df, px, amt_map, sc_u, hd_u, tr_u, tie_u, veto_u, br_u, i1_cut))

    # Standalone 2-Sleeve 50/50 Blend: 50% L5.2 + 50% T2_L2PB_CHAIN_17T_5D (daily EW & Act1S return blend)
    dates_f, c300_f = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    p30_52, tr30_52, _ = _trace_daily_vec(df, px, sc52, hd52, tr52, tie52, veto52, i1_cut, 30.0)
    p80_52, _, _ = _trace_daily_vec(df, px, sc52, hd52, tr52, tie52, veto52, i1_cut, 80.0)
    p30_t2, tr30_t2, _ = _trace_daily_vec(df, px, np.where(l2pb17_m, br_sig["sc_l2pb"], -1e9), hd_5, tr_s, tie_s, None, i1_cut, 30.0)
    p80_t2, _, _ = _trace_daily_vec(df, px, np.where(l2pb17_m, br_sig["sc_l2pb"], -1e9), hd_5, tr_s, tie_s, None, i1_cut, 80.0)
    def _act_daily(tr_m):
        d = np.zeros(i1_cut + 1, dtype=np.float64)
        t = i0_full
        while t < i1_cut:
            tr_i = tr_m.get(t)
            if tr_i is None or tr_i[3] < i0_full:
                t += 1
                continue
            ex_t, dr_t, _, _ = tr_i
            dur = min(len(dr_t), i1_cut - t + 1)
            d[t : t + dur] = dr_t[:dur]
            t = ex_t + 1
        return d
    a52, at2 = _act_daily(tr30_52), _act_daily(tr30_t2)
    m_ex924_f = ~((dates_f >= ref.CUTOFF_924_LO) & (dates_f <= ref.CUTOFF_924_HI))
    assert abs(float(np.prod(1.0 + a52[(dates_f >= IS_LO) & (dates_f <= FULL_END) & m_ex924_f])) - g5_rows[0]["Act1S_30"]) <= 0.05, "1S daily trace mismatch"
    b30_ew, b80_ew, b30_1s = 0.5 * p30_52 + 0.5 * p30_t2, 0.5 * p80_52 + 0.5 * p80_t2, 0.5 * a52 + 0.5 * at2
    def _wmult(v, lo_s, hi_s):
        m = m_ex924_f & (dates_f >= lo_s) & (dates_f <= hi_s)
        return round(float(np.prod(1.0 + v[m])), 2)
    def _wmdd(v, lo_s, hi_s):
        m = m_ex924_f & (dates_f >= lo_s) & (dates_f <= hi_s)
        eq = np.cumprod(1.0 + v[m]); pk = np.maximum.accumulate(eq)
        return round(float((eq / pk - 1.0).min() * 100.0), 2)
    def _wex300(v, lo_s, hi_s):
        m = m_ex924_f & (dates_f >= lo_s) & (dates_f <= hi_s)
        idx = np.flatnonzero(m)
        cm = float(c300_f[idx[-1]] / max(c300_f[max(0, int(idx[0]) - 1)], 1e-9)) if len(idx) else 1.0
        return round(((float(np.prod(1.0 + v[m])) - 1.0) - (cm - 1.0)) * 100.0, 2)
    g5_rows.append({
        "Table": "GATE5_CANDIDATES", "Spec": "PORT_50_50_L52_T2L2PB17", "Role": "TWO_SLEEVE_BLEND", "nDays": int(g5_base["EW_Top1"]["n_signal_days"]),
        "EW_IS_30": _wmult(b30_ew, IS_LO, "2023-12-31"), "EW_IS_Ex300": _wex300(b30_ew, IS_LO, "2023-12-31"),
        "EW_VL_30": _wmult(b30_ew, "2024-01-01", DEV_CUT), "EW_N3Y_30": _wmult(b30_ew, NEAR3Y_LO, FULL_END),
        "EW_N3Y_Ex300": _wex300(b30_ew, NEAR3Y_LO, FULL_END), "EW_26_30": _wmult(b30_ew, OOS26_LO, FULL_END),
        "EW_26_80": _wmult(b80_ew, OOS26_LO, FULL_END), "EW_26_Ex300": _wex300(b30_ew, OOS26_LO, FULL_END),
        "EW_FU_30": _wmult(b30_ew, IS_LO, FULL_END), "EW_FU_80": _wmult(b80_ew, IS_LO, FULL_END),
        "EW_MDD": _wmdd(b30_ew, IS_LO, FULL_END), "EW_Ex300": _wex300(b30_ew, IS_LO, FULL_END),
        "Act1S_30": _wmult(b30_1s, IS_LO, FULL_END), "Act1S_N3Y": _wmult(b30_1s, NEAR3Y_LO, FULL_END),
        "Act1S_N3Y_Ex300": _wex300(b30_1s, NEAR3Y_LO, FULL_END), "OOS26_1S_30": _wmult(b30_1s, OOS26_LO, FULL_END),
        "OOS26_Ex300": _wex300(b30_1s, OOS26_LO, FULL_END), "Act1S_MDD": _wmdd(b30_1s, IS_LO, FULL_END),
    })
    print(f"[50/50 BLEND] EW_FU={g5_rows[-1]['EW_FU_30']}x(80={g5_rows[-1]['EW_FU_80']}x) EW_26={g5_rows[-1]['EW_26_30']}x EW_MDD={g5_rows[-1]['EW_MDD']}% | 1S_FU={g5_rows[-1]['Act1S_30']}x OOS26_1S={g5_rows[-1]['OOS26_1S_30']}x 1S_MDD={g5_rows[-1]['Act1S_MDD']}%")

    out_df = pd.concat([pd.DataFrame(loo_rows), pd.DataFrame(g5_rows), pd.DataFrame(slice_rows)], ignore_index=True)
    out_df.to_csv(OUT_DIR / "stage2_results.csv", index=False, encoding="utf-8-sig")
    print(f"[SAVED] {OUT_DIR / 'stage2_results.csv'} rows={len(out_df)}")


if __name__ == "__main__":
    main()
