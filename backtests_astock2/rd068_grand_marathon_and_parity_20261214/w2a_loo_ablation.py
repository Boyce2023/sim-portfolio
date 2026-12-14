#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w2a_loo_ablation.py — RD068 Wave 2A: 68-Factor LOO Ablation & Full-Portfolio Paired Exit Audit."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

import gc
import importlib.util
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
V3_DIR = SIM / "backtests_astock/v3_long_term_strategy"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402
import l51_lab_core as core_l51  # noqa: E402
import w0_mother_panel_audit as w0  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402

INV_JSON = RD068_DIR / "w0_l53_exact_factor_inventory.json"
FORBIDDEN_SUBS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")
TABLE2_FWD7 = ("fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d", "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d")

# Explicit regex patterns per factor ID for grep dependency count in v3_long_term_strategy/*.py
V3_GREP_PATTERNS: dict[str, str] = {
    "F_DM_LASA1": r"lhb_lasa_buy_pct",
    "F_DM_LASA5": r"lhb_lasa_5d_max",
    "F_DM_CLIMAX": r"climax_mine",
    "F_DM_T2BRK": r"t2_any_brk",
    "F_DM_POLCRK": r"pol_crack_5d",
    "F_INST1": r"stk_lhb_inst_to_amt",
    "F_INST10": r"stk_lhb_inst_10d_to_amt20",
    "F_RES_BONUS": r"\brcnt\b|res_cnt",
    "F_POL_MSHK": r"pol_macro_shock",
    "F_POL_LIQ5": r"pol_liq_5d",
    "F_POL_RES10": r"pol_rescue_10d",
    "F_POL_DOM5": r"pol_dom_5d",
    "F_POL_C3DD": r"csi300_dd120",
    "F_POL_SW2DD": r"sw2_dd120",
    "F_POL_POS60": r"prev_pos_60d_box",
    "F_POL_FC": r"\bfund_cnt\b",
    "F_POL_IS20": r"\bis_20cm\b|is20",
    "F_POL_RTURN": r"\breal_turn\b",
    "F_US_SC60": r"us_scissor_60d",
    "F_US_SC20": r"us_scissor_20d",
    "F_US_EX20": r"us_chain_ex20",
    "F_US_SP2": r"t2_bsub_sp2",
    "F_US_C3DD": r"csi300_dd120",
    "F_US_POS60": r"prev_pos_60d_box",
    "F_US_RTURN": r"\breal_turn\b",
    "F_US_IS20": r"\bis_20cm\b|is20",
    "F_SG_B180": r"brk_180d",
    "F_SG_SW2R20": r"sw2_r20",
    "F_SG_R20": r"\bret_20d\b",
    "F_SG_DMA60": r"dist_ma60",
    "F_SG_RTURN": r"\breal_turn\b",
    "F_SG_EXTZT": r"t2_bsub_ext_zt_sh",
    "F_SG_T4": r"t2_dual_t4",
    "F_SG_MKTZT20": r"mkt_zt20_cnt",
    "F_SG_IS20": r"\bis_20cm\b|is20",
    "F_PB_ABPS": r"stk_amt_mkt_bps",
    "F_PB_AVM20": r"stk_amt_vs_ma20",
    "F_PB_SW2R20": r"sw2_r20",
    "F_PB_RTURN": r"\breal_turn\b",
    "F_PB_DMA20_L52": r"apply_pb_dma20_band|pb_dma20_pts",
    "F_PB_DD20": r"dd_from_20d_high",
    "F_PB_EXTZT": r"t2_bsub_ext_zt_sh",
    "F_PB_T4": r"t2_dual_t4",
    "F_PB_IS20": r"\bis_20cm\b|is20",
    "F_W5C_SGT4": r"w5c_delta|w5c_rescued",
    "G_M1_POL": r"apply_m1_gate|m1_blocked",
    "F_W2C_LAG": r"w2c_pen|_compute_w2c_60d_day",
    "G_PF7B_PM0": r"pf7b_blocked|pf7b_enabled",
    "F_W4A_SPREAD": r"w4a_adj|_compute_fine_sub_buw_day",
    "F_W5B_USREB": r"w5b_unlocked",
    "G_ZSXQ_RISK5D": r"zsxq_risk_blocked|_query_zsxq_l47_day",
    "F_ATT_ZSXQ_SIL": r"zsxq_gap|zsxq_cnt30|z_gap",
    "F_ATT_ZSXQ_HOT25": r"zsxq_hot25_bon|z25_bon",
    "F_ATT_BROK0": r"brok_cnt_90d|b_c90",
    "F_ATT_BROK_WARM": r"brok_gap|brok_orgs|b_orgs",
    "F_ATT_PB_LHB60": r"lhb_inst60|lhb_i60",
    "F_ATT_CROWD350": r"350\.0|cr_pen",
    "F_ATT_PM_NH": r"pm_nh|pm_bon",
    "G_ATT_PB_HN10": r"hn_clean|hn_vetoed",
    "G_L50_POL_KICK": r"strict_kick",
    "F_L50_POL_GT180": r"gt180_pen",
    "F_L50_US_SV30": r"sv30_bon|sv_org30",
    "F_L50_POL_BT60": r"bt60_bon|bt_rfm60",
    "G_L50_POL_N2": r"pol_min_n|lone_rows",
    "G_L51_VOL1D": r"nonpol_vol1d_veto|vol1d_blocked",
    "G_L53_MISS2": r"nonpol_miss2_veto|check_0925_nonpol_miss2_veto",
    "F_L53_POL_T4": r"l53_pol_t4_penalty|pol_t4_penalized",
    "F_A1C_TIER": r"score_a1c_candidates|best_comp_rk",
}


def compute_v3_grep_deps() -> dict[str, tuple[int, str]]:
    """Count regex hits and file list across v3_long_term_strategy/*.py for all 68 items."""
    py_files = sorted(V3_DIR.glob("*.py"))
    texts = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in py_files}
    out: dict[str, tuple[int, str]] = {}
    for fid, pat in V3_GREP_PATTERNS.items():
        rx = re.compile(pat)
        total = 0
        fnames: list[str] = []
        for fn, txt in texts.items():
            hits = len(rx.findall(txt))
            if hits > 0:
                total += hits
                fnames.append(f"{fn}({hits})")
        out[fid] = (total, ";".join(fnames))
    return out


def _load_sw2_t2(px: dict[str, Any], cutoff: str) -> np.ndarray:
    """Load strictly PIT SW2 score_track2_money matrix [T, K2] for exact M1 gate."""
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "score_track2_money"],
        filters=[("trade_date", "<=", cutoff)],
    )
    mr_w = mr[mr["theme_layer"] == "SW2"]
    npz_t = np.load(
        SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache/stock_theme_pit_20261202.npz",
        allow_pickle=True,
    )
    sw2_list = [str(x) for x in npz_t["sw2_list"]]
    npz_t.close()
    sw2_to_k = {s: i for i, s in enumerate(sw2_list)}
    d2i = {str(d): i for i, d in enumerate(px["dates"])}
    T, K2 = len(px["dates"]), len(sw2_list)
    sw2_t2 = np.full((T, K2), 50.0, dtype=np.float32)
    ti_w = mr_w["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_w = mr_w["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_w = (ti_w >= 0) & (ki_w >= 0)
    sw2_t2[ti_w[ok_w], ki_w[ok_w]] = np.nan_to_num(mr_w["score_track2_money"].to_numpy(np.float32), nan=50.0)[ok_w]
    return sw2_t2


def load_mother_and_verify_trunc() -> dict[str, Any]:
    """Load unified FULL=2021-01-04..2026-12-08 mother panel and verify 2024-12-31 zero drift."""
    df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_s = pd.read_parquet(L50_DIR / "l50_sanity_20261208.parquet")
    assert not [c for c in df_m.columns if any(k in c.lower() for k in FORBIDDEN_SUBS)], "Forbidden fin/val col"
    assert not [c for c in df_m.columns if c in TABLE2_FWD7], "Table 2 fwd_* leak"

    px = ref._get_px(w1lib.FULL_HI)
    df_s_hyd = w0.hydrate_sanity_l48(df_s, px, w1lib.FULL_HI)
    df_all = pd.concat([df_m, df_s_hyd], ignore_index=True).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_m, df_s, df_s_hyd
    gc.collect()
    assert int(df_all["code6"].astype(str).map(w0._is_bj).sum()) == 0, "BJ stock leak"

    bun_full = w0.compute_l53_bundle(df_all, px, w1lib.FULL_HI)
    bun_trunc = w0.compute_l53_bundle(df_all, px, w1lib.IS_HI)
    m24 = bun_full["df"]["date"].astype(str).str[:10].to_numpy() <= w1lib.IS_HI

    def _md(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(np.where(a > -1e8, a, 0.0) - np.where(b > -1e8, b, 0.0))))

    d52 = _md(bun_full["sc52"][m24], bun_trunc["sc52"])
    d53 = _md(bun_full["sc53"][m24], bun_trunc["sc53"])
    d53h = _md(bun_full["sc53_pol_hyb"][m24], bun_trunc["sc53_pol_hyb"])
    d_elo = float(np.max(np.abs(bun_full["ta_d"]["miss_s"][m24] - bun_trunc["ta_d"]["miss_s"])))
    br_eq = bool(np.array_equal(bun_full["b52"]["br"][m24], bun_trunc["b52"]["br"]))
    assert max(d52, d53, d53h, d_elo) == 0.0 and br_eq, f"2024-12-31 truncation drift: {d52}, {d53}, {d53h}, {d_elo}"
    del df_all, bun_trunc
    gc.collect()

    m3 = s4a.build_m3_resid_pit(px, w1lib.FULL_HI)
    sw2_t2 = _load_sw2_t2(px, w1lib.FULL_HI)
    avm20_mat = w1lib.compute_avm20_matrix(px)
    print(f"[STAGE 0] Mother rows={len(bun_full['df'])} trunc24_pass=True (drift=0.0)", flush=True)
    return {
        "df": bun_full["df"], "px": px, "bun53": bun_full,
        "m3": m3, "sw2_t2": sw2_t2, "avm20_mat": avm20_mat,
        "trunc24": {"d52": d52, "d53": d53, "d53h": d53h, "d_elo": d_elo, "br_eq": br_eq},
    }


def _compute_w2c_for_mask(df: pd.DataFrame, px: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    """Compute exact W2C 60d laggard penalty on `mask` rows (Non-POL)."""
    w2c = np.zeros(len(df), dtype=np.float64)
    idxs = np.flatnonzero(mask)
    if not len(idxs):
        return w2c
    ht, ac_ff = px["ht"], px["ac_ff"]
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    rk20 = df["intra_sw2_rk_r20"].to_numpy(np.float64)
    pwa = np.zeros(len(idxs), dtype=np.float64)
    dd60 = np.zeros(len(idxs), dtype=np.float64)
    for k_i, idx in enumerate(idxs):
        t, jv = int(sig_ti[idx]), int(jj[idx])
        lo = max(0, t - 85)
        ac_w = np.where(ht[lo : t + 1, jv] & (ac_ff[lo : t + 1, jv] > 0), ac_ff[lo : t + 1, jv], np.nan)
        s_ac = pd.Series(ac_w)
        pk60 = s_ac.rolling(60, min_periods=10).max().iloc[-1]
        pk_p = s_ac.shift(10).rolling(50, min_periods=5).max().iloc[-1]
        mn_p = s_ac.shift(10).rolling(70, min_periods=10).min().iloc[-1]
        pwa[k_i] = (pk_p / mn_p - 1.0) if (np.isfinite(mn_p) and mn_p > 0 and np.isfinite(pk_p)) else 0.0
        dd60[k_i] = (ac_w[-1] / pk60 - 1.0) if (np.isfinite(pk60) and pk60 > 0 and np.isfinite(ac_w[-1])) else 0.0
    rk_s = rk20[idxs]
    w2c[idxs] = (
        -5.0
        * np.clip((pwa - 0.25) / 0.30, 0.0, 1.0)
        * np.clip((-dd60 - 0.03) / 0.12, 0.0, 1.0)
        * np.clip((0.90 - rk_s) / 0.25, 0.0, 1.0)
    )
    return w2c


def precompute_68_context(ctx: dict[str, Any]) -> dict[str, Any]:
    """Precompute all 68 factor vectors, branch eligibilities, and baseline L5.3 anchors."""
    df = ctx["df"]
    px = ctx["px"]
    bun53 = ctx["bun53"]
    b52 = bun53["b52"]
    m3 = ctx["m3"]
    sw2_t2 = ctx["sw2_t2"]
    n = len(df)
    dates = df["date"].astype(str).str[:10].to_numpy()
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    pwl = s4a._pwl

    # Extract raw feature arrays
    ret = df["ret1"].to_numpy(np.float64)
    r20 = df["ret20"].to_numpy(np.float64)
    r60 = df["ret60"].to_numpy(np.float64)
    dma20 = df["dist_ma20"].to_numpy(np.float64)
    dma60 = df["dist_ma60"].to_numpy(np.float64)
    pos60 = df["pos60"].to_numpy(np.float64)
    dd20 = df["dd20"].to_numpy(np.float64)
    hr30 = df["hr30"].to_numpy(np.float64)
    b180 = df["brk_180d"].to_numpy(np.float64)
    is_zt = df["is_zt"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(np.float64)
    amt_yi = df["amt_yi"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].to_numpy(np.float64)
    rturn = df["real_turn"].to_numpy(np.float64)
    ma_bull = df["ma_bull"].to_numpy(np.float64)
    ma20_60 = df["ma20_gt_ma60"].to_numpy(np.float64)
    sw2_r20 = df["sw2_r20"].to_numpy(np.float64)
    sw2_dd120 = df["sw2_dd120"].to_numpy(np.float64)
    sw_r20 = df["sw2_pct_r20"].to_numpy(np.float64)
    rk1 = df["intra_sw2_rk_r1"].to_numpy(np.float64)
    rk20 = df["intra_sw2_rk_r20"].to_numpy(np.float64)
    inst1 = df["lhb_inst_1d"].to_numpy(np.float64)
    inst10 = df["lhb_inst_10d"].to_numpy(np.float64)
    fc = df["fund_cnt"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    fyl = df["fund_yoy_log"].to_numpy(np.float64)
    ew_r5 = df["ew_r5"].to_numpy(np.float64)
    ew_dd20 = df["ew_dd20"].to_numpy(np.float64)
    c3_dd120 = df["c3_dd120"].to_numpy(np.float64)
    mkt_dd = np.minimum(ew_dd20, c3_dd120 * 0.6)
    mkt_zt20 = df["mkt_zt20_cnt"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].to_numpy(np.float64)
    climax = df["climax_mine"].to_numpy(np.float64)
    pol_dom = df["pol_dom_5d"].to_numpy(np.float64)
    mshk = df["pol_macro_shock"].to_numpy(np.float64)
    pol_crk = df["pol_crack_5d"].to_numpy(np.float64)
    pol_res10 = df["pol_rescue_10d"].to_numpy(np.float64)
    pol_liq5 = df["pol_liq_5d"].to_numpy(np.float64)
    ucid = df["us_cid"].to_numpy(np.float64)
    usc20 = df["us_scissor_20d"].to_numpy(np.float64)
    usc60 = df["us_scissor_60d"].to_numpy(np.float64)
    uex20 = df["us_chain_ex20"].to_numpy(np.float64)
    ur1 = df["us_r1"].to_numpy(np.float64)
    t4 = df["t2_dual_t4"].to_numpy(np.float64)
    sp2 = df["t2_bsub_sp2"].to_numpy(np.float64)
    ext_zt = df["t2_bsub_ext_zt_sh"].to_numpy(np.float64)
    brk = df["t2_any_brk"].to_numpy(np.float64)
    fine_sub = df["fine_sub_buw"].to_numpy(np.float64)
    b2_bad = df["b2_bad"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    pm1_cnt = df["pm1_cnt"].to_numpy(np.float64)
    hn_v = df["hn_clean"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    b_orgs = df["brok_orgs_90d"].to_numpy(np.float64)
    b_gap = df["brok_gap"].to_numpy(np.float64)
    lhb_cnt60 = df["lhb_inst_cnt60"].to_numpy(np.float64)
    zsxq_win = dates >= "2025-05-15"
    z_gap = df["zsxq_gap"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    z_risk5 = df["zsxq_risk_5d"].to_numpy(np.float64)
    mkt_up = df["mkt_up_ratio"].to_numpy(np.float64)

    m_safe = s4a._safe_mask(df) & (
        (lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0))
    )
    pol_elig = (
        m_safe & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0))
        & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret >= 0.035) & (is_zt == 0)
        & (fc >= 8.0) & (rturn <= 18.0) & (rk1 >= 0.88 - 1e-6)
    )
    us_elig = (
        m_safe & (abps >= 4.5) & (ucid >= 0) & ((usc20 >= 0.06) | (usc60 >= 0.12))
        & (uex20 >= 0.05) & (r20 <= 0.10) & (ret >= 0.03) & (is_zt == 0)
        & (rk1 >= 0.85) & (avm20 >= 1.15) & (rturn <= 22.0) & ((ew_r5 >= -0.002) | (ur1 >= 0.04))
    )
    sg_elig = (
        m_safe & (abps >= 4.5) & (ma_bull == 1) & (rk20 >= 0.90) & (rk1 >= 0.84) & (b180 >= 0.88)
        & (r20 >= 0.18) & (r20 <= 0.85) & (r60 >= 0.25) & (sw2_r20 >= 0.02)
        & (ret >= 0.04) & (ret <= 0.165) & (is_zt == 0)
        & (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma60 <= 0.65) & (fc >= 4.0)
    )
    pb_elig = (
        m_safe & (abps >= 4.2) & (ma20_60 == 1) & (rk20 >= 0.88) & (hr30 >= 1.50)
        & (r60 >= 0.45) & (r20 >= 0.08) & (sw2_r20 >= 0.025)
        & (ret <= 0.045) & (ret >= -0.05) & (is_zt == 0)
        & (dma20 >= -0.015) & (dma20 <= 0.20) & (avm20 >= 0.45) & (avm20 <= 1.15)
        & (rturn <= 24.0) & (fc >= 5.0)
    )

    # Individual B1 terms (44 scoring factors)
    t_lasa1 = pwl(lasa, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26])
    t_lasa5 = pwl(lasa5, [0, 12, 22, 35], [0, 0, -3, -8])
    t_climax = climax * -9.0
    t_t2brk = brk * -3.5
    t_polcrk = pwl(pol_crk, [0, 1, 3], [0, -3, -7])
    t_inst1 = pwl(inst1, [0, 0.02, 0.06, 0.12], [0, 4, 9, 14])
    t_inst10 = pwl(inst10, [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])

    pol_terms = {
        "F_POL_MSHK": pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10, 22, 34, 42]),
        "F_POL_LIQ5": pwl(pol_liq5, [0, 1, 2], [0, 10, 16]),
        "F_POL_RES10": pwl(pol_rescue_10d := pol_res10, [0, 1, 3], [0, 8, 15]),
        "F_POL_DOM5": pwl(pol_dom, [0, 1, 3], [0, 3, 6]),
        "F_POL_C3DD": pwl(-c3_dd120, [0.03, 0.08, 0.16], [5, 16, 24]),
        "F_POL_SW2DD": pwl(-sw2_dd120, [0.04, 0.12, 0.25], [2, 8, 14]),
        "F_POL_POS60": pwl(pos60, [0.05, 0.30, 0.58], [16, 9, 0]),
        "F_POL_FC": pwl(fc, [8, 30, 90], [5, 11, 17]),
        "F_POL_IS20": is20 * 10.0,
        "F_POL_RTURN": pwl(rturn, [3, 10, 18], [4, 0, -6]),
    }
    us_terms = {
        "F_US_SC60": pwl(usc60, [0.05, 0.18, 0.35], [4, 18, 30]),
        "F_US_SC20": pwl(usc20, [0.05, 0.14, 0.25], [4, 14, 22]),
        "F_US_EX20": pwl(uex20, [0.05, 0.11, 0.20], [6, 15, 22]),
        "F_US_SP2": pwl(sp2, [0.05, 0.25, 0.50], [0, 8, 14]),
        "F_US_C3DD": pwl(-c3_dd120, [0.0, 0.08, 0.16], [0, 10, 18]),
        "F_US_POS60": pwl(pos60, [0.10, 0.40, 0.70], [14, 7, 0]),
        "F_US_RTURN": pwl(rturn, [3, 10, 22], [6, 0, -8]),
        "F_US_IS20": is20 * 10.0,
    }
    sg_terms = {
        "F_SG_B180": pwl(b180, [0.88, 0.95, 1.0], [4, 14, 22]),
        "F_SG_SW2R20": pwl(sw2_r20, [0.02, 0.08, 0.18], [6, 15, 22]),
        "F_SG_R20": pwl(r20, [0.18, 0.35, 0.60, 0.85], [10, 16, 12, 2]),
        "F_SG_DMA60": pwl(dma60, [0.10, 0.28, 0.45, 0.65], [12, 12, 4, -8]),
        "F_SG_RTURN": pwl(rturn, [4, 10, 17, 25], [10, 10, 0, -10]),
        "F_SG_EXTZT": pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 15]),
        "F_SG_T4": pwl(t4, [20, 40, 60, 80], [-8, 2, 10, 16]),
        "F_SG_MKTZT20": pwl(mkt_zt20, [4, 12, 24], [0, 4, 8]),
        "F_SG_IS20": is20 * 15.0,
    }
    pb_old_dma20 = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    pb_new_dma20 = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
    pb_terms = {
        "F_PB_ABPS": pwl(abps, [4.2, 9, 18, 30], [8, 16, 14, 6]),
        "F_PB_AVM20": pwl(avm20, [0.45, 0.72, 1.0, 1.15], [18, 14, 6, 0]),
        "F_PB_SW2R20": pwl(sw2_r20, [0.025, 0.10, 0.22], [6, 15, 20]),
        "F_PB_RTURN": pwl(rturn, [3, 10, 18, 24], [8, 4, -4, -10]),
        "F_PB_DD20": pwl(-dd20, [0.05, 0.14, 0.24], [8, 15, 18]),
        "F_PB_EXTZT": pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 14]),
        "F_PB_T4": pwl(t4, [15, 40, 60, 80], [-10, 2, 10, 16]),
        "F_PB_IS20": is20 * 16.0,
    }
    common_dm = {"F_DM_LASA1": t_lasa1, "F_DM_LASA5": t_lasa5, "F_DM_CLIMAX": t_climax, "F_DM_T2BRK": t_t2brk, "F_DM_POLCRK": t_polcrk}
    common_inst = {"F_INST1": t_inst1, "F_INST10": t_inst10}

    # SW2 Track4 & M1 gate (fixed with sw2_t2 >= 60 and rcnt < 1)
    s2_idx = m3["stock_sw2"][sig_ti, jj]
    has_s2 = (s2_idx >= 0) & (s2_idx < m3["K2"])
    sw2_t4_row = np.where(has_s2, m3["sw2_t4"][sig_ti, np.maximum(s2_idx, 0)], 50.0)
    mkt_strong_t4 = ((m3["sw2_t4"] >= 60.0) & (sw2_t2 >= 60.0)).any(axis=1)[sig_ti]
    pf_ok = (ew_dd20 <= -0.12) | (mkt_up >= 0.75) | (pol_liq5 >= 2.0) | (pol_rescue_10d >= 4.0)

    # Resonance fixed dims 2, 3, 4
    dim2 = ((t4 >= 58.0) | (sw_r20 >= 0.80)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (fyl >= 0.30))).astype(np.int16)

    # W2C precompute on all eligible Non-POL rows (around 10k rows max)
    any_npol_elig = us_elig | sg_elig | pb_elig
    w2c_all = _compute_w2c_for_mask(df, px, any_npol_elig)
    adj_f_raw = 10.0 * (fine_sub - 0.5) * 2.0
    w4a_all = np.where(b2_bad == 1, np.minimum(adj_f_raw, 0.0), adj_f_raw)

    # Attention & L50/L51/L53 auxiliary vectors
    sil = zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))
    b0 = b_cnt == 0.0
    b30_o2 = (b_gap <= 30.0) | (b_orgs >= 2.0)
    pm_bon = np.where(pm_nh >= 2.0, 4.0, np.where(pm_nh >= 1.0, 2.5, 0.0))
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (pm_nh == 0.0)
    hn_veto = np.isfinite(hn_v) & (hn_v >= 10.0)
    z_risk_veto = (dates >= "2025-02-13") & (z_risk5 >= 1.0)
    strict_kick = (abps < 3.5) & (((b_cnt == 0.0) & (fc_full < 30.0)) | sil)
    sv30_hit = (b52["bun"]["sv_org_30d"] >= 20) | (b52["bun"]["sv_cnt_30d"] >= 2)
    bt60_hit = b52["bun"]["bt_inst_rfm_pct_60d"] > 0.5
    is_w5b = (df["br_l48"].to_numpy() == "US") & (df["hd_l48"].to_numpy() == 10) & (df["sc_l48"].to_numpy() >= 95.0)
    sc_m = df["sc_l48"].to_numpy(np.float64)
    br_m = df["br_l48"].to_numpy()

    def _eval_b1_l48(drop_id: str | None = None) -> dict[str, np.ndarray]:
        dm_sum = sum(v for k, v in common_dm.items() if k != drop_id)
        ib_sum = sum(v for k, v in common_inst.items() if k != drop_id)
        p_sum = sum(v for k, v in pol_terms.items() if k != drop_id)
        u_sum = sum(v for k, v in us_terms.items() if k != drop_id)
        s_sum = sum(v for k, v in sg_terms.items() if k != drop_id)
        b_sum = sum(v for k, v in pb_terms.items() if k != drop_id) + (0.0 if drop_id == "F_PB_DMA20_L52" else pb_old_dma20)

        sc_p = np.where(pol_elig, p_sum + ib_sum * 0.5 + dm_sum - 22.0, -1e9)
        sc_u = np.where(us_elig, u_sum + ib_sum * 0.5 + dm_sum - 10.0, -1e9)
        sc_s = np.where(sg_elig, s_sum + ib_sum * 0.6 + dm_sum, -1e9)
        sc_b = np.where(pb_elig, b_sum + ib_sum * 0.5 + dm_sum - 12.0, -1e9)

        stk = np.vstack([sc_p, sc_u, sc_s, sc_b])
        bi = np.argmax(stk, axis=0)
        sc0 = stk[bi, np.arange(n)]
        br = np.array(["POL", "US", "SG", "PB"], dtype=object)[bi]
        hd = np.array([15, 20, 10, 10], dtype=np.int16)[bi]
        br = np.where(sc0 > -1e8, br, "NONE")

        dim1 = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
        dim3 = ((b180 >= 0.92) | (sc_s >= 86.0) | (sc_b >= 86.0)).astype(np.int16)
        rcnt = dim1 + dim2 + dim3 + dim4
        if drop_id != "F_RES_BONUS":
            bon = np.where((sc0 >= 92.0) & (rcnt >= 3), 6.0, np.where((sc0 >= 92.0) & (rcnt == 2), 3.0, 0.0))
            sc1 = np.where(sc0 > -1e8, sc0 + bon, -1e9)
        else:
            bon = np.zeros(n, dtype=np.float64)
            sc1 = sc0.copy()

        if drop_id != "F_W5C_SGT4":
            t4_pwl = pwl(t4, [20, 40, 60, 80], [-8, 2, 10, 16])
            m_t4 = (br == "SG") & (sc1 >= 88.0) & (sc1 < 95.0) & (rcnt >= 3) & (sw2_r20 >= 0.12) & (t4 < 40.0)
            w5c_d = np.where(m_t4, np.maximum(0.0, 2.0 - t4_pwl), 0.0)
            sc1 = np.where(sc1 > -1e8, sc1 + w5c_d, -1e9)
        else:
            w5c_d = np.zeros(n, dtype=np.float64)

        if drop_id != "G_M1_POL":
            m1_b = (br == "POL") & (sc1 >= 95.0) & mkt_strong_t4 & (sw2_t4_row < 35.0) & (sw_r20 < 0.50) & (rcnt < 1)
            sc1 = np.where(m1_b, -1e9, sc1)
        else:
            m1_b = np.zeros(n, dtype=bool)
        if drop_id != "G_PF7B_PM0":
            pf_b = (br == "POL") & (sc1 >= 95.0) & (pm1_cnt == 0.0) & (~pf_ok)
            sc1 = np.where(pf_b, -1e9, sc1)
        else:
            pf_b = np.zeros(n, dtype=bool)

        if drop_id != "F_W2C_LAG":
            sc1 = np.where((sc1 >= 95.0) & (br != "POL"), sc1 + w2c_all, sc1)
        if drop_id != "F_W4A_SPREAD":
            sc1 = np.where((sc1 >= 95.0) & (br != "POL"), np.maximum(sc1 + w4a_all, 95.01), sc1)
        if drop_id != "G_ZSXQ_RISK5D":
            sc1 = np.where((sc1 >= 95.0) & (br != "POL") & z_risk_veto, -1e9, sc1)

        d_sil = np.zeros(n) if drop_id == "F_ATT_ZSXQ_SIL" else np.where(sil, -3.0, 0.0)
        d_b0 = np.zeros(n) if drop_id == "F_ATT_BROK0" else np.where((br != "SG") & b0, -3.0, 0.0)
        d_bw = np.zeros(n) if drop_id == "F_ATT_BROK_WARM" else np.where((br != "POL") & b30_o2, 3.0, 0.0)
        d_pbl = np.zeros(n) if drop_id == "F_ATT_PB_LHB60" else np.where((br == "PB") & (lhb_cnt60 >= 1), 3.0, 0.0)
        d_cr = np.zeros(n) if drop_id == "F_ATT_CROWD350" else (-3.5 * cr_pen * (br != "PB"))
        d_pm = np.zeros(n) if drop_id == "F_ATT_PM_NH" else np.where(br != "POL", pm_bon, 0.0)
        l48_d = d_sil + d_b0 + d_bw + d_pbl + d_cr + d_pm
        sc_unclamp = np.where(sc1 >= 95.0, sc1 + l48_d, sc1)
        sc_clamp = np.where(sc1 >= 95.0, np.maximum(sc1 + l48_d, 95.01), sc1)
        if drop_id != "G_ATT_PB_HN10":
            sc_unclamp = np.where((br == "PB") & hn_veto, -1e9, sc_unclamp)
            sc_clamp = np.where((br == "PB") & hn_veto, -1e9, sc_clamp)
        return {
            "sc_p": sc_p, "sc_u": sc_u, "sc_s": sc_s, "sc_b": sc_b,
            "sc0": sc0, "sc1": sc1, "br": br, "hd": hd, "rcnt": rcnt, "bon": bon,
            "w5c_d": w5c_d, "m1_b": m1_b, "pf_b": pf_b,
            "sc_unclamp": sc_unclamp, "sc_clamp": sc_clamp,
        }
    base_rec = _eval_b1_l48(None)
    is_m = dates <= "2026-12-02"
    l47_ext_block = is_m & (sc_m <= -1e8) & (br_m != "ROT") & (base_rec["sc_clamp"] >= 95.0)
    w4a_hist_diff = np.where(
        is_m & (sc_m > -1e8) & (br_m != "ROT") & (base_rec["sc_clamp"] > -1e8),
        sc_m - base_rec["sc_clamp"], 0.0,
    )
    # Catch rare <95 US rows lifted >=95 by L5.0 SV30 where master sc_l48 was -1e9
    l47_ext_block = l47_ext_block | (is_m & (sc_m <= -1e8) & (br_m != "ROT") & (base_rec["sc_clamp"] >= 88.0) & (base_rec["br"] == "US") & sv30_hit)
    hist_anchor_mask = is_m & (sc_m >= 95.0) & (br_m != "ROT") & (base_rec["sc_clamp"] < 95.0) & (~is_w5b)

    return {
        "df": df, "px": px, "bun53": bun53, "b52": b52, "avm20_mat": ctx["avm20_mat"],
        "dates": dates, "n": n, "pwl": pwl,
        "pol_elig": pol_elig, "us_elig": us_elig, "sg_elig": sg_elig, "pb_elig": pb_elig,
        "common_dm": common_dm, "common_inst": common_inst,
        "pol_terms": pol_terms, "us_terms": us_terms, "sg_terms": sg_terms, "pb_terms": pb_terms,
        "pb_old_dma20": pb_old_dma20, "pb_new_dma20": pb_new_dma20,
        "t4": t4, "sw2_r20": sw2_r20, "sw_r20": sw_r20, "b180": b180, "lasa": lasa,
        "inst1": inst1, "inst10": inst10, "fyl": fyl,
        "mkt_strong_t4": mkt_strong_t4, "sw2_t4_row": sw2_t4_row, "pf_ok": pf_ok,
        "pm1_cnt": pm1_cnt, "w2c_all": w2c_all, "w4a_all": w4a_all,
        "sil": sil, "b0": b0, "b30_o2": b30_o2, "pm_bon": pm_bon, "cr_pen": cr_pen,
        "lhb_cnt60": lhb_cnt60, "hn_veto": hn_veto, "z_risk_veto": z_risk_veto,
        "zsxq_win": zsxq_win, "z_c30": z_c30, "amt_yi": amt_yi,
        "strict_kick": strict_kick, "sv30_hit": sv30_hit, "bt60_hit": bt60_hit,
        "is_w5b": is_w5b, "sc_m": sc_m, "br_m": br_m, "is_m": is_m,
        "base_rec": base_rec, "l47_ext_block": l47_ext_block,
        "w4a_hist_diff": w4a_hist_diff, "hist_anchor_mask": hist_anchor_mask,
        "_eval_b1_l48": _eval_b1_l48,
    }


def _apply_l50_to_l53(
    pctx: dict[str, Any], sc48_in: np.ndarray, br_in: np.ndarray,
    hd_in: np.ndarray, tr_in: np.ndarray, drop_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply L5.0 -> L5.1 -> L5.2 -> L5.3 onto L4.8 score array with optional drop_id."""
    df, b52, bun53 = pctx["df"], pctx["b52"], pctx["bun53"]
    sc = np.where(br_in == "ROT", -1e9, sc48_in).copy()
    br = br_in.copy()
    hd = hd_in.copy()
    tr = np.ones(len(sc), dtype=np.int32) if drop_id == "F_A1C_TIER" else tr_in.copy()

    # L5.0 unclamping & attention
    wc = np.abs(sc - 95.01) < 1e-3
    if drop_id != "F_ATT_ZSXQ_SIL":
        sc[wc & pctx["sil"]] -= 3.0
    if drop_id != "F_ATT_BROK0":
        sc[wc & np.isin(br, ["US", "PB", "POL"]) & pctx["b0"]] -= 3.0
    if drop_id != "F_ATT_CROWD350":
        m_cr = wc & (br != "PB") & (pctx["cr_pen"] > 0.3)
        sc[m_cr] -= 3.5 * pctx["cr_pen"][m_cr]

    if drop_id != "G_L50_POL_KICK":
        sc = np.where((br == "POL") & pctx["strict_kick"], -1e9, sc)
    if drop_id != "F_L50_POL_GT180":
        sc[(br == "POL") & (sc >= 95.0) & (pctx["amt_yi"] > 180.0)] -= 3.0
    if drop_id != "F_L50_US_SV30":
        sc[(br == "US") & (sc >= 88.0) & pctx["sv30_hit"]] += 4.0
    if drop_id != "F_L50_POL_BT60":
        sc[(br == "POL") & (sc >= 95.0) & pctx["bt60_hit"]] += 3.0
    if drop_id != "F_ATT_ZSXQ_SIL":
        wc_ori = np.abs(sc48_in - 95.01) < 1e-3
        sc[wc_ori & pctx["sil"] & (sc > -1e8)] -= 2.0
    if drop_id != "F_ATT_ZSXQ_HOT25":
        sc[pctx["zsxq_win"] & (sc >= 95.0) & (pctx["z_c30"] > 25.0)] += 2.0

    # L5.2 PB dma20 band
    is_pb = br == "PB"
    if drop_id == "F_PB_DMA20_L52":
        sc = np.where(is_pb & (sc > -1e8), sc - pctx["pb_old_dma20"], sc)
    elif drop_id not in pctx["pb_terms"]:  # pb_terms already includes/excludes F_PB_DMA20_L52 in recon
        sc = np.where(is_pb & (sc > -1e8), sc - pctx["pb_old_dma20"] + pctx["pb_new_dma20"], sc)
    else:
        sc = np.where(is_pb & (sc > -1e8), sc - pctx["pb_old_dma20"] + pctx["pb_new_dma20"], sc)

    # L5.1 VOL1D
    if drop_id != "G_L51_VOL1D":
        c6_m = (br != "POL") & np.isfinite(b52["prev_avm20"]) & (b52["prev_avm20"] < 1.5) & (b52["avm20"] >= 1.8)
        sc = np.where((sc >= 95.0) & c6_m, -1e9, sc)

    # L5.0 POL n >= 2
    if drop_id != "G_L50_POL_N2":
        sc = s4a._apply_npol_ge2(df, sc, br)

    # L5.3 Track Guard 1: Non-POL miss_streak >= 2 & mkt >= 13000 -> cash
    if drop_id != "G_L53_MISS2":
        veto_d = bun53["veto_d"]
        i1_cut = int(np.searchsorted(pctx["px"]["dates"], w1lib.FULL_HI, side="right")) - 1
        ot1, *_ = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, b52["tie"], b52["veto"], i1_cut)
        ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
        bad_ets = [et for et, r0 in ot1.items() if br[r0] not in ("POL", "ROT", "NONE") and veto_d[r0]]
        if bad_ets:
            sc[np.isin(ent_ti, bad_ets)] = -1e9

    # L5.3 Track Guard 2: POL T4 -10pt (floor 95.01)
    if drop_id != "F_L53_POL_T4":
        sc = np.where((br == "POL") & (sc >= 95.0), np.maximum(sc + np.where(bun53["is_t4"], -10.0, 0.0), 95.01), sc)
    return sc, br, hd, tr, b52["tie"]


POST_L48_IDS = {
    None, "F_W5B_USREB", "G_L50_POL_KICK", "F_L50_POL_GT180", "F_L50_US_SV30",
    "F_L50_POL_BT60", "G_L50_POL_N2", "F_ATT_ZSXQ_HOT25", "G_L51_VOL1D",
    "F_PB_DMA20_L52", "G_L53_MISS2", "F_L53_POL_T4", "F_A1C_TIER",
}


def compute_loo_arrays(pctx: dict[str, Any], drop_id: str | None = None, force_recon: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact L5.3 score/branch/hold/tier/tie arrays with `drop_id` ablated."""
    df = pctx["df"]
    if (not force_recon) and (drop_id in POST_L48_IDS):
        sc48 = df["sc_l48"].to_numpy(np.float64).copy()
        br48 = df["br_l48"].to_numpy().copy()
        hd48 = df["hd_l48"].to_numpy(np.int16).copy()
        tr48 = df["tr_l48"].to_numpy(np.int32).copy()
        if drop_id == "F_W5B_USREB":
            sc48 = np.where(pctx["is_w5b"], -1e9, sc48)
        return _apply_l50_to_l53(pctx, sc48, br48, hd48, tr48, drop_id=drop_id)

    rec = pctx["_eval_b1_l48"](drop_id)
    sc48 = rec["sc_clamp"].copy()
    br48 = rec["br"].copy()
    hd48 = rec["hd"].copy()
    tr_base = df["tr_l48"].to_numpy(np.int32)
    sc_m = pctx["sc_m"]
    br_m = pctx["br_m"]

    # Preserve L4.7 external exclusions (in_w8 / tox_l47) and historical snapshot offset
    sc48 = np.where(pctx["l47_ext_block"], -1e9, sc48)
    if drop_id != "F_W4A_SPREAD":
        m_off = (sc48 > -1e8) & (pctx["w4a_hist_diff"] != 0.0)
        sc48 = np.where(m_off, np.where(pctx["sc_m"] >= 95.0, np.maximum(sc48 + pctx["w4a_hist_diff"], 95.01), sc48 + pctx["w4a_hist_diff"]), sc48)

    # Restore W5B US rebound rows (18 rows in master)
    m_w5b = pctx["is_w5b"]
    sc48 = np.where(m_w5b, sc_m, sc48)
    br48 = np.where(m_w5b, "US", br48)
    hd48 = np.where(m_w5b, np.int16(10), hd48)

    # Historical snapshot anchor rows (28 rows in master where L4.7 passed via pol_ctx p2_5td)
    m_anc = pctx["hist_anchor_mask"]
    if m_anc.any():
        delta_anc = np.zeros(len(sc48), dtype=np.float64)
        for d_dict in (pctx["common_dm"], pctx["pol_terms"], pctx["us_terms"], pctx["sg_terms"], pctx["pb_terms"]):
            if drop_id in d_dict:
                delta_anc = d_dict[drop_id]
        if drop_id in pctx["common_inst"]:
            delta_anc = pctx["common_inst"][drop_id] * np.where(br_m == "SG", 0.6, 0.5)
        if drop_id == "F_RES_BONUS":
            delta_anc = pctx["base_rec"]["bon"]
        if drop_id == "G_M1_POL" or drop_id == "G_PF7B_PM0":
            delta_anc = 0.0
        sc_anc = sc_m - delta_anc
        sc48 = np.where(m_anc, sc_anc, sc48)
        br48 = np.where(m_anc, br_m, br48)
        hd48 = np.where(m_anc, df["hd_l48"].to_numpy(np.int16), hd48)

    tr48 = np.where((sc_m >= 95.0) & (br_m == br48), tr_base, np.where(br48 == "POL", 3, 1)).astype(np.int32)
    tr48 = np.where(m_w5b, 0, tr48).astype(np.int32)
    return _apply_l50_to_l53(pctx, sc48, br48, hd48, tr48, drop_id=drop_id)


def compute_factor_trigger_stats(
    pctx: dict[str, Any], sc_base: np.ndarray, br_base: np.ndarray, tdf_base: pd.DataFrame,
) -> dict[str, dict[str, int]]:
    """Compute exact (n_raw_trig, n_pass_trig, n_top1_trig) across 1.65M rows, 2559 passed, and 243 Top1."""
    df = pctx["df"]
    m_pass = sc_base >= 95.0
    any_elig = pctx["pol_elig"] | pctx["us_elig"] | pctx["sg_elig"] | pctx["pb_elig"]
    top1_mask = np.zeros(len(df), dtype=bool)
    if not tdf_base.empty:
        t1_pairs = set(zip(tdf_base["sig_date"].astype(str), tdf_base["code6"].astype(str)))
        top1_mask = np.array([(d, c) in t1_pairs for d, c in zip(pctx["dates"], df["code6"].astype(str))], dtype=bool)

    stats: dict[str, dict[str, int]] = {}
    br_elig_map = {
        "POL": pctx["pol_elig"], "US": pctx["us_elig"],
        "SG": pctx["sg_elig"], "PB": pctx["pb_elig"],
    }
    raw_masks: dict[str, np.ndarray] = {}

    for fid, arr in pctx["common_dm"].items():
        raw_masks[fid] = np.abs(arr) > 1e-6
    for fid, arr in pctx["common_inst"].items():
        raw_masks[fid] = np.abs(arr) > 1e-6
    raw_masks["F_RES_BONUS"] = pctx["base_rec"]["bon"] > 0.0
    for b_nm, d_dict in [("POL", pctx["pol_terms"]), ("US", pctx["us_terms"]), ("SG", pctx["sg_terms"]), ("PB", pctx["pb_terms"])]:
        em = br_elig_map[b_nm]
        for fid, arr in d_dict.items():
            raw_masks[fid] = em & (np.abs(arr) > 1e-6)
    raw_masks["F_PB_DMA20_L52"] = pctx["pb_elig"] & (pctx["pb_new_dma20"] > 0.0)
    raw_masks["F_W5C_SGT4"] = pctx["base_rec"]["w5c_d"] > 0.0
    raw_masks["G_M1_POL"] = pctx["pol_elig"] & pctx["mkt_strong_t4"] & (pctx["sw2_t4_row"] < 35.0) & (pctx["sw_r20"] < 0.50)
    raw_masks["F_W2C_LAG"] = any_elig & (pctx["w2c_all"] < -1e-6)
    raw_masks["G_PF7B_PM0"] = pctx["pol_elig"] & (pctx["pm1_cnt"] == 0.0) & (~pctx["pf_ok"])
    raw_masks["F_W4A_SPREAD"] = any_elig & (np.abs(pctx["w4a_all"]) > 1e-6)
    raw_masks["F_W5B_USREB"] = pctx["is_w5b"]
    raw_masks["G_ZSXQ_RISK5D"] = pctx["z_risk_veto"]
    raw_masks["F_ATT_ZSXQ_SIL"] = pctx["sil"]
    raw_masks["F_ATT_ZSXQ_HOT25"] = pctx["zsxq_win"] & (pctx["z_c30"] > 25.0)
    raw_masks["F_ATT_BROK0"] = pctx["b0"]
    raw_masks["F_ATT_BROK_WARM"] = pctx["b30_o2"]
    raw_masks["F_ATT_PB_LHB60"] = pctx["lhb_cnt60"] >= 1.0
    raw_masks["F_ATT_CROWD350"] = pctx["cr_pen"] > 0.0
    raw_masks["F_ATT_PM_NH"] = pctx["pm_bon"] > 0.0
    raw_masks["G_ATT_PB_HN10"] = pctx["pb_elig"] & pctx["hn_veto"]
    raw_masks["G_L50_POL_KICK"] = pctx["pol_elig"] & pctx["strict_kick"]
    raw_masks["F_L50_POL_GT180"] = (pctx["amt_yi"] > 180.0) & (br_base == "POL")
    raw_masks["F_L50_US_SV30"] = pctx["sv30_hit"] & (br_base == "US")
    raw_masks["F_L50_POL_BT60"] = pctx["bt60_hit"] & (br_base == "POL")
    sc_pre_npol = pctx["b52"]["sc_pre_npol"]
    raw_masks["G_L50_POL_N2"] = (br_base == "POL") & (sc_pre_npol >= 95.0) & (pctx["b52"]["sc_l52"] < 95.0)
    raw_masks["G_L51_VOL1D"] = any_elig & pctx["b52"]["c6_mask"]
    raw_masks["G_L53_MISS2"] = pctx["bun53"]["veto_d"]
    raw_masks["F_L53_POL_T4"] = pctx["bun53"]["is_t4"] & (br_base == "POL")
    tr_base = df["tr_l48"].to_numpy(np.int32)
    raw_masks["F_A1C_TIER"] = m_pass & (tr_base != 1)

    pass_masks_override = {
        "G_M1_POL": pctx["base_rec"]["m1_b"],
        "G_PF7B_PM0": pctx["base_rec"]["pf_b"],
        "G_ATT_PB_HN10": pctx["pb_elig"] & (pctx["base_rec"]["sc1"] >= 95.0) & pctx["hn_veto"],
        "G_L50_POL_KICK": (br_base == "POL") & (df["sc_l48"].to_numpy() >= 95.0) & pctx["strict_kick"],
        "G_L50_POL_N2": (br_base == "POL") & (sc_pre_npol >= 95.0) & (pctx["b52"]["sc_l52"] < 95.0),
        "G_L51_VOL1D": pctx["b52"]["c6_mask"] & (sc_pre_npol >= 95.0),
        "G_L53_MISS2": (pctx["b52"]["sc_l52"] >= 95.0) & (pctx["bun53"]["sc53"] < 95.0),
        "G_ZSXQ_RISK5D": m_pass & (br_base != "POL") & pctx["z_risk_veto"],
        "F_ATT_ZSXQ_SIL": m_pass & pctx["sil"],
        "F_ATT_ZSXQ_HOT25": m_pass & pctx["zsxq_win"] & (pctx["z_c30"] > 25.0),
        "F_ATT_BROK0": m_pass & np.isin(br_base, ["POL", "US", "PB"]) & pctx["b0"],
        "F_ATT_BROK_WARM": m_pass & np.isin(br_base, ["US", "SG", "PB"]) & pctx["b30_o2"],
        "F_ATT_PB_LHB60": m_pass & (br_base == "PB") & (pctx["lhb_cnt60"] >= 1.0),
        "F_ATT_CROWD350": m_pass & (br_base != "PB") & (pctx["cr_pen"] > 0.0),
        "F_ATT_PM_NH": m_pass & (br_base != "POL") & (pctx["pm_bon"] > 0.0),
        "F_W2C_LAG": m_pass & (br_base != "POL") & (pctx["w2c_all"] < -1e-6),
        "F_W4A_SPREAD": m_pass & (br_base != "POL") & (np.abs(pctx["w4a_all"]) > 1e-6),
        "F_L50_POL_GT180": m_pass & (br_base == "POL") & (pctx["amt_yi"] > 180.0),
        "F_L50_US_SV30": m_pass & (br_base == "US") & pctx["sv30_hit"],
        "F_L50_POL_BT60": m_pass & (br_base == "POL") & pctx["bt60_hit"],
        "F_L53_POL_T4": m_pass & (br_base == "POL") & pctx["bun53"]["is_t4"],
        "F_A1C_TIER": m_pass & (tr_base >= 2),
    }

    for fid, rm in raw_masks.items():
        pm = pass_masks_override.get(fid, m_pass & rm)
        tm = top1_mask & rm
        stats[fid] = {
            "n_raw_trig": int(rm.sum()),
            "n_pass_trig": int(pm.sum()),
            "n_top1_trig": int(tm.sum()),
        }
    return stats


def fast_eval_80(
    df: pd.DataFrame, score_vec: np.ndarray, hold_vec: np.ndarray,
    tier_vec: np.ndarray, tie_vec: np.ndarray, veto_mask: np.ndarray | None,
    px: dict[str, Any], tcache: dict[tuple[int, int, int, float, float], tuple[int, np.ndarray, float]],
    label: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fast 80bps evaluator (EW / 2Slot / Act_1S + Ex3/Ex5/MDD/WR) sharing global trade trace cache."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, w1lib.FULL_HI, side="right")) - 1
    i0_full = int(np.searchsorted(dates, w1lib.FULL_LO, side="left"))
    Tw = i1_cut + 1

    sc = np.asarray(score_vec, dtype=np.float64)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= w1lib.CUTOFF_924_LO) & (ds <= w1lib.CUTOFF_924_HI)
    m_ok = np.isfinite(sc) & (sc >= 95.0) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5) & (ds <= w1lib.FULL_HI)
    idxs = np.flatnonzero(m_ok)
    row: dict[str, Any] = {"id": label, "n_days": 0}
    if not len(idxs):
        return row, pd.DataFrame()

    tr_v = np.asarray(tier_vec, dtype=np.int32)
    tie_v = np.nan_to_num(np.asarray(tie_vec, dtype=np.float64), nan=0.0)
    c6_v = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -tie_v[idxs], -sc[idxs], -tr_v[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])

    veto = np.zeros(len(sc), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    hd = np.asarray(hold_vec, dtype=np.int16)
    jj = df["j"].to_numpy(np.int32)
    top1_by_ent: dict[int, int] = {}
    pool_by_ent: dict[int, list[tuple[int, int, int]]] = {}
    for s, e in zip(starts, ends):
        et = int(et_s[s])
        if w1lib.CUTOFF_924_LO <= str(dates[et]) <= w1lib.CUTOFF_924_HI:
            continue
        rids = idxs_s[s:e]
        if not veto[rids[0]]:
            top1_by_ent[et] = int(rids[0])
            pool_by_ent[et] = [(int(sig_ti[r]), int(jj[r]), int(hd[r])) for r in rids if not veto[r]]
    if not top1_by_ent:
        return row, pd.DataFrame()

    cb, cs = w1lib.calc_fee_rates(80.0)
    day_r: list[list[float]] = [[] for _ in range(Tw)]
    tr_b: dict[int, tuple[int, np.ndarray, float, int]] = {}
    ew_recs: list[dict[str, Any]] = []
    for et, r0 in sorted(top1_by_ent.items()):
        m_j, hb_i, sti = int(jj[r0]), int(hd[r0]), int(sig_ti[r0])
        ck = (et, m_j, hb_i, cb, cs)
        if ck not in tcache:
            tcache[ck] = ref._trace_trade_px(px, m_j, et, i1_cut, hb_i, float(px["ao"][et, m_j]), cb, cs)
        ex_t, dr_t, net_r = tcache[ck]
        tr_b[et] = (ex_t, dr_t, net_r, sti)
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                day_r[et + si].append(float(rv))
        ew_recs.append({
            "et": et, "sig_date": str(dates[sti]), "entry_date": str(dates[et]),
            "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(c6_v[r0]),
            "name": str(df["name"].iat[r0]), "hb": hb_i, "ret": float(net_r),
        })
    p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    ew_df = pd.DataFrame(ew_recs)
    s2_dr, s2_df, s2_raw = w1lib._eval_2slot_direct(pool_by_ent, px, dates, c300, i0_full, i1_cut, cb, cs, None, None, tcache, excl_924=True)
    row["n_days"] = len(ew_recs)

    for wn, lo, hi in [("DEV25", w1lib.DEV_LO, w1lib.DEV_HI), ("OOS26", w1lib.OOS26_LO, w1lib.OOS26_HI),
                       ("26H2_exJul", w1lib.H2_EXJUL_LO, w1lib.H2_EXJUL_HI), ("FULL", w1lib.FULL_LO, w1lib.FULL_HI)]:
        i0_w = int(np.searchsorted(dates, lo, side="left"))
        i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
        m_ew = w1lib.slice_metrics_full(dates[:Tw], p_ew, c300[:Tw], ew_df, lo, hi, excl_924=True)
        m_2s = w1lib.slice_metrics_full(dates[:Tw], s2_dr, c300[:Tw], s2_df, lo, hi, excl_924=True)
        T_w = max(i1_w - i0_w + 1, 1)
        dr1 = np.zeros(T_w, dtype=np.float64)
        tr1_recs: list[dict[str, Any]] = []
        t = i0_w
        while t < i1_w:
            if w1lib.CUTOFF_924_LO <= str(dates[t]) <= w1lib.CUTOFF_924_HI:
                t += 1
                continue
            tri = tr_b.get(t)
            if tri is None or tri[3] < i0_w:
                t += 1
                continue
            dur = min(len(tri[1]), i1_w - t + 1)
            dr1[t - i0_w : t - i0_w + dur] = tri[1][:dur]
            tr1_recs.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(tri[0], i1_w)]), "ret": float(tri[2])})
            t = tri[0] + 1
        m_1s = w1lib.slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], pd.DataFrame(tr1_recs), lo, hi, excl_924=True)
        row[f"{wn}_EW80"] = m_ew["mult"]
        row[f"{wn}_2S80"] = m_2s["mult"]
        row[f"{wn}_1S80"] = m_1s["mult"]
        row[f"{wn}_WR"] = m_ew["wr_pct"]
        row[f"{wn}_MDD"] = m_ew["mdd_pct"]
        if wn in ("DEV25", "FULL"):
            row[f"{wn}_EW80_Ex3"] = w1lib._strip_ew_top_k(tr_b, dates[:Tw], c300[:Tw], lo, hi, 3, excl_924=True)
            row[f"{wn}_EW80_Ex5"] = w1lib._strip_ew_top_k(tr_b, dates[:Tw], c300[:Tw], lo, hi, 5, excl_924=True)
            row[f"{wn}_1S80_Ex3"] = m_1s["ex3_mult"]
            row[f"{wn}_1S80_Ex5"] = m_1s["ex5_mult"]
    return row, ew_df


TAIL_SHIELD_IDS = {
    "F_DM_LASA1", "F_DM_LASA5", "F_DM_CLIMAX", "F_DM_T2BRK", "F_DM_POLCRK",
    "G_M1_POL", "F_W2C_LAG", "G_PF7B_PM0", "G_ZSXQ_RISK5D",
    "F_ATT_ZSXQ_SIL", "F_ATT_BROK0", "F_ATT_CROWD350",
    "G_ATT_PB_HN10", "G_L50_POL_KICK", "F_L50_POL_GT180",
    "G_L50_POL_N2", "G_L51_VOL1D", "G_L53_MISS2",
}
TIER_PROMOTER_IDS = {
    "F_RES_BONUS", "F_W5C_SGT4", "F_W4A_SPREAD", "F_W5B_USREB",
    "F_ATT_ZSXQ_HOT25", "F_ATT_BROK_WARM", "F_ATT_PB_LHB60", "F_ATT_PM_NH",
    "F_L50_US_SV30", "F_L50_POL_BT60", "F_L53_POL_T4", "F_A1C_TIER",
    "F_INST1", "F_INST10",
}


def _diff_top1_trades(base_df: pd.DataFrame, loo_df: pd.DataFrame) -> tuple[int, str]:
    b_map = {str(r.entry_date): f"{r.code6}({r.name},{r.ret*100:+.1f}%)" for r in base_df.itertuples(index=False)}
    l_map = {str(r.entry_date): f"{r.code6}({r.name},{r.ret*100:+.1f}%)" for r in loo_df.itertuples(index=False)}
    all_d = sorted(set(b_map) | set(l_map))
    diffs: list[str] = []
    for d in all_d:
        bv, lv = b_map.get(d), l_map.get(d)
        if bv != lv:
            if bv is None:
                diffs.append(f"+{d}:{lv}")
            elif lv is None:
                diffs.append(f"-{d}:{bv}")
            else:
                diffs.append(f"~{d}:{bv}->{lv}")
    return len(diffs), "; ".join(diffs[:12]) + (f" ...(+{len(diffs)-12})" if len(diffs) > 12 else "")


def run_stage1_loo_68(pctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run exact LOO ablation on all 68 items from w0_l53_exact_factor_inventory.json."""
    print("\n=== STAGE 1: L5.3 68-FACTOR LEAVE-ONE-OUT ABLATION ===", flush=True)
    inv = json.loads(INV_JSON.read_text(encoding="utf-8"))
    items = inv["items"]
    assert len(items) == 68, f"Expected 68 items, got {len(items)}"
    grep_deps = compute_v3_grep_deps()

    df, px, veto = pctx["df"], pctx["px"], pctx["b52"]["veto"]
    tcache: dict[tuple[int, int, int, float, float], tuple[int, np.ndarray, float]] = {}

    sc_base, br_base, hd_base, tr_base, tie_base = compute_loo_arrays(pctx, None)
    n_pass_base = int((sc_base >= 95.0).sum())
    assert n_pass_base == 2559, f"Expected 2559 L5.3 passed rows, got {n_pass_base}"
    base_row, base_tdf = fast_eval_80(df, sc_base, hd_base, tr_base, tie_base, veto, px, tcache, "L53_BASELINE")
    assert base_row["n_days"] == 243 and abs(base_row["FULL_EW80"] - 154.71) < 0.05, base_row
    # Verify force_recon baseline matches exact L53_BASELINE with 0 changed Top1 trades
    sc_fr, _, hd_fr, tr_fr, tie_fr = compute_loo_arrays(pctx, None, force_recon=True)
    _, tdf_fr = fast_eval_80(df, sc_fr, hd_fr, tr_fr, tie_fr, veto, px, tcache, "RECON_CHECK")
    n_fr_chg, fr_str = _diff_top1_trades(base_tdf, tdf_fr)
    print(f"  [RECON PARITY] n_pass={int((sc_fr>=95.0).sum())} vs {n_pass_base} | top1_chg={n_fr_chg} ({fr_str})", flush=True)
    assert n_fr_chg == 0, f"Recon parity mismatch: {fr_str}"
    print(f"  [BASELINE] n_pass={n_pass_base} nDays={base_row['n_days']} DEV={base_row['DEV25_EW80']:.2f}x O26={base_row['OOS26_EW80']:.2f}x FULL(EW={base_row['FULL_EW80']:.2f}x 2S={base_row['FULL_2S80']:.2f}x 1S={base_row['FULL_1S80']:.2f}x)", flush=True)

    trig_stats = compute_factor_trigger_stats(pctx, sc_base, br_base, base_tdf)
    m_pass_base = sc_base >= 95.0
    m_92_base = sc_base >= 92.0

    rows: list[dict[str, Any]] = [{
        "id": "L53_BASELINE", "category": "BASELINE", "var_name": "L53_POL_HYB", "branches": "POL,US,SG,PB",
        "n_raw_trig": len(df), "n_pass_trig": n_pass_base, "n_top1_trig": len(base_tdf),
        "n_pass_loo": n_pass_base, "d_pass": 0, "n_added_rows": 0, "n_dropped_rows": 0,
        "cross_92_or_95": False, "tail_crash_shield": False, "v3_grep_count": 0, "v3_grep_files": "",
        **base_row, "d_DEV25_EW80": 0.0, "d_DEV25_2S80": 0.0, "d_DEV25_1S80": 0.0,
        "d_OOS26_EW80": 0.0, "d_FULL_EW80": 0.0, "d_FULL_2S80": 0.0, "d_FULL_1S80": 0.0,
        "d_FULL_MDD": 0.0, "d_FULL_WR": 0.0, "n_top1_changed": 0, "changed_stocks": "",
        "label_4way": "BASELINE", "wave4_note": "现役L53_POL_HYB基准",
    }]

    for idx_i, it in enumerate(items, 1):
        fid = it["id"]
        sc_l, br_l, hd_l, tr_l, tie_l = compute_loo_arrays(pctx, fid)
        m_pass_l = sc_l >= 95.0
        n_pass_l = int(m_pass_l.sum())
        n_add = int((~m_pass_base & m_pass_l).sum())
        n_drp = int((m_pass_base & ~m_pass_l).sum())
        cross_92_95 = bool((n_add > 0) or (n_drp > 0) or ((m_92_base != (sc_l >= 92.0)).sum() > 0))

        row, tdf_l = fast_eval_80(df, sc_l, hd_l, tr_l, tie_l, veto, px, tcache, fid)
        n_chg, chg_str = _diff_top1_trades(base_tdf, tdf_l)

        d_dev_ew = round(row["DEV25_EW80"] - base_row["DEV25_EW80"], 2)
        d_dev_2s = round(row["DEV25_2S80"] - base_row["DEV25_2S80"], 2)
        d_dev_1s = round(row["DEV25_1S80"] - base_row["DEV25_1S80"], 2)
        d_o26_ew = round(row["OOS26_EW80"] - base_row["OOS26_EW80"], 2)
        d_fu_ew = round(row["FULL_EW80"] - base_row["FULL_EW80"], 2)
        d_fu_2s = round(row["FULL_2S80"] - base_row["FULL_2S80"], 2)
        d_fu_1s = round(row["FULL_1S80"] - base_row["FULL_1S80"], 2)
        d_fu_mdd = round(row["FULL_MDD"] - base_row["FULL_MDD"], 2)
        d_fu_wr = round(row["FULL_WR"] - base_row["FULL_WR"], 1)

        is_tail = (fid in TAIL_SHIELD_IDS) or (d_fu_mdd < -0.5)
        is_tier = fid in TIER_PROMOTER_IDS
        # Strict 4-way label (never blind-drop drop=0/add=0!)
        hurts_dev_or_full = (d_dev_ew < -0.3) or (d_dev_2s < -0.3) or (d_dev_1s < -1.0) or (d_fu_ew < -1.0) or (d_fu_2s < -1.0) or (d_fu_1s < -5.0)
        improves_all = (d_dev_ew >= 0.0) and (d_dev_2s >= 0.0) and (d_o26_ew >= 0.0) and (d_fu_ew >= 0.0) and (d_fu_mdd >= 0.0)
        if is_tail and (not improves_all or fid in {"G_ZSXQ_RISK5D", "F_DM_LASA1", "F_DM_LASA5", "F_DM_CLIMAX", "G_ATT_PB_HN10", "G_L50_POL_KICK", "G_L51_VOL1D", "G_L53_MISS2", "G_M1_POL", "G_PF7B_PM0", "F_W2C_LAG", "F_ATT_ZSXQ_SIL", "F_L50_POL_GT180"}):
            lbl = "TAIL_CRASH_SHIELD"
        elif hurts_dev_or_full:
            lbl = "TIER_PROMOTER" if (is_tier and not is_tail and n_add + n_drp == 0) else "CORE_MUST_KEEP"
        elif is_tier:
            lbl = "TIER_PROMOTER"
        elif improves_all and (not is_tail) and (d_dev_ew > 0.05 or d_fu_ew > 0.5 or n_chg == 0):
            lbl = "CANDIDATE_DEAD_FACTOR"
        else:
            lbl = "CORE_MUST_KEEP"

        ts = trig_stats.get(fid, {"n_raw_trig": 0, "n_pass_trig": 0, "n_top1_trig": 0})
        gc_cnt, gc_files = grep_deps.get(fid, (0, ""))
        rec_out = {
            "id": fid, "category": it["category"], "var_name": it["var_name"],
            "branches": ",".join(it["branches"]),
            "n_raw_trig": ts["n_raw_trig"], "n_pass_trig": ts["n_pass_trig"], "n_top1_trig": ts["n_top1_trig"],
            "n_pass_loo": n_pass_l, "d_pass": n_pass_l - n_pass_base,
            "n_added_rows": n_add, "n_dropped_rows": n_drp,
            "cross_92_or_95": cross_92_95, "tail_crash_shield": is_tail,
            "v3_grep_count": gc_cnt, "v3_grep_files": gc_files,
            **row,
            "d_DEV25_EW80": d_dev_ew, "d_DEV25_2S80": d_dev_2s, "d_DEV25_1S80": d_dev_1s,
            "d_OOS26_EW80": d_o26_ew, "d_FULL_EW80": d_fu_ew, "d_FULL_2S80": d_fu_2s,
            "d_FULL_1S80": d_fu_1s, "d_FULL_MDD": d_fu_mdd, "d_FULL_WR": d_fu_wr,
            "n_top1_changed": n_chg, "changed_stocks": chg_str,
            "label_4way": lbl,
            "wave4_note": "严禁在单腿定死删留，必须进 Wave 4 完整合体架构联检",
        }
        rows.append(rec_out)
        print(
            f"  [{idx_i:2d}/68] {fid:18s} | raw={ts['n_raw_trig']:6d} pass={ts['n_pass_trig']:4d} t1={ts['n_top1_trig']:3d} "
            f"| dPass={n_pass_l-n_pass_base:+4d} chgT1={n_chg:3d} "
            f"| dDEV={d_dev_ew:+6.2f} dO26={d_o26_ew:+5.2f} dFULL(EW={d_fu_ew:+6.2f} 2S={d_fu_2s:+5.2f} 1S={d_fu_1s:+6.1f} MDD={d_fu_mdd:+.2f}) "
            f"| {lbl}",
            flush=True,
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(RD068_DIR / "w2a_loo_68factors.csv", index=False, encoding="utf-8-sig")
    return out_df, base_tdf


def _trace_custom_row(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int,
    cb: float, cs: float, cfg: dict[str, Any] | None, avm20_mat: np.ndarray,
    px_in_override: float | None = None,
) -> tuple[int, np.ndarray, float]:
    """Causal T+1 trade tracer supporting heterogeneous branch hold, blowoff, trail, ZT ride & px_in override."""
    if cfg is None and px_in_override is None:
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, float(px["ao"][ent_t, m]), cb, cs)
    c = cfg or {}
    ht, ao, ah, al, ac_ff, pac = px["ht"], px["ao"], px["ah"], px["al"], px["ac_ff"], px["pac"]
    is_zt, is_dt, sell_o = px["is_zt"], px["is_dt"], px["sellable_open"]
    px_in = float(px["ao"][ent_t, m]) if px_in_override is None else float(px_in_override)
    mode = str(c.get("mode", "trail"))
    zt_ride = int(c.get("zt_ride", 3))
    pk_thr = float(c.get("pk_thr", 0.20))
    dd_thr = float(c.get("dd_thr", 0.09))
    min_age = int(c.get("min_age", 4))
    m5_fac = float(c.get("m5_fac", 0.998))
    use_m5 = bool(c.get("use_m5", True))
    use_trail = bool(c.get("use_trail", True))
    stop_loss = c.get("stop_loss", None)
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in

    for d in range(ent_t, i1_cut + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1_cut or (mode == "close_n" and d >= min(ent_t + hb - 1, i1_cut) and ht[d, m] and (not bool(is_dt[d, m]))):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
        if not pending and mode != "close_n":
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + zt_ride):
                win = ac_ff[max(0, d - 4) : d + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                trig_trail = use_trail and (not zt_d) and (age >= min_age) and (pk >= pk_thr) and (cr < pk - dd_thr) and ((not use_m5) or (cur_ac < m5 * m5_fac))
                trig_hb = age >= hb
                trig_extra = False
                if not zt_d:
                    if stop_loss is not None and cr <= float(stop_loss):
                        trig_extra = True
                    bo = c.get("blowoff")
                    if bo and age >= 2 and float(avm20_mat[d, m]) >= float(c.get("bo_avm", 2.0)) and cr >= float(c.get("bo_pk", 0.10)):
                        op_d = float(ao[d, m]) if np.isfinite(ao[d, m]) and ao[d, m] > 0 else cur_ac
                        hi_d = float(ah[d, m]) if np.isfinite(ah[d, m]) else cur_ac
                        lo_d = float(al[d, m]) if np.isfinite(al[d, m]) else cur_ac
                        shad = (hi_d - max(op_d, cur_ac)) / max(cur_ac, 1e-6)
                        clv_d = (cur_ac - lo_d) / max(hi_d - lo_d, 1e-6)
                        is_yin = (cur_ac < op_d) or (clv_d <= 0.40)
                        is_shad = shad >= 0.04
                        trig_extra = trig_extra or (is_yin if bo == "yin" else (is_shad if bo == "shad" else (is_yin or is_shad)))
                    if c.get("vspike") == "22_r5":
                        p_ac = float(pac[d, m]) if np.isfinite(pac[d, m]) and pac[d, m] > 0 else cur_ac
                        trig_extra = trig_extra or ((age >= 2) and (float(avm20_mat[d, m]) >= 2.2) and (cur_ac / p_ac - 1.0 >= 0.05) and (cr >= 0.12))
                    elif c.get("vspike") == "25_clv":
                        hi_d, lo_d = float(ah[d, m]), float(al[d, m])
                        clv_d = (cur_ac - lo_d) / max(hi_d - lo_d, 1e-6) if np.isfinite(hi_d) and np.isfinite(lo_d) else 0.5
                        trig_extra = trig_extra or ((age >= 2) and (float(avm20_mat[d, m]) >= 2.5) and (clv_d <= 0.40) and (cr >= 0.10))
                    elif c.get("weak") == "d3_m5":
                        trig_extra = trig_extra or ((age >= 3) and (cr <= -0.05) and (cur_ac < m5 * 0.99))
                    elif c.get("weak") == "d5_m5":
                        trig_extra = trig_extra or ((age >= 5) and (cr <= -0.03) and (cur_ac < m5 * 0.99))
                if trig_trail or trig_hb or trig_extra:
                    pending = True
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _eval_exit_combo(
    df: pd.DataFrame, sc: np.ndarray, br: np.ndarray, hd_orig: np.ndarray,
    tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    px: dict[str, Any], avm20_mat: np.ndarray,
    spec_nm: str, br_hb: dict[str, int] | None, cfg_by_br: dict[str, dict[str, Any] | None],
    base_tdf: pd.DataFrame, pctx: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Evaluate a full-portfolio heterogeneous exit spec on locked 243 buys + EW/2S/1S metrics."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, w1lib.FULL_HI, side="right")) - 1
    i0_full = int(np.searchsorted(dates, w1lib.FULL_LO, side="left"))
    Tw = i1_cut + 1
    cb, cs = w1lib.calc_fee_rates(80.0)

    top1, pool, sig_ti, ent_ti, _, hd_v, jj = ref._pick_and_sort_pool(df, sc, hd_orig, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
    c6_v = df["code6"].astype(str).to_numpy()
    tcache: dict[tuple[int, int, int, float, float], tuple[int, np.ndarray, float]] = {}

    day_r: list[list[float]] = [[] for _ in range(Tw)]
    tr_b: dict[int, tuple[int, np.ndarray, float, int]] = {}
    recs: list[dict[str, Any]] = []
    is_w5b = pctx["is_w5b"]
    def _row_hb(r_idx: int) -> int:
        b_s = str(br[r_idx])
        if br_hb and b_s in br_hb:
            if b_s == "US" and bool(is_w5b[r_idx]) and br_hb[b_s] == 20:
                return int(hd_v[r_idx])
            return br_hb[b_s]
        return int(hd_v[r_idx])

    for et, r0 in sorted(top1.items()):
        if w1lib.CUTOFF_924_LO <= str(dates[et]) <= w1lib.CUTOFF_924_HI:
            continue
        b_s = str(br[r0])
        hb_i = _row_hb(r0)
        cfg_i = cfg_by_br.get(b_s)
        m_j, sti = int(jj[r0]), int(sig_ti[r0])
        ex_t, dr_t, net_r = _trace_custom_row(px, m_j, et, i1_cut, hb_i, cb, cs, cfg_i, avm20_mat)
        tcache[(et, m_j, hb_i, cb, cs)] = (ex_t, dr_t, net_r)
        tr_b[et] = (ex_t, dr_t, net_r, sti)
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                day_r[et + si].append(float(rv))
        recs.append({
            "et": et, "ex_t": ex_t, "j": m_j, "sig_date": str(dates[sti]),
            "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]),
            "code6": str(c6_v[r0]), "branch": b_s, "hb": hb_i, "ret": float(net_r),
        })

    new_tdf = pd.DataFrame(recs)
    p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    # 2Slot & 1Slot with custom cfg
    slot_dr = np.zeros((2, Tw), dtype=np.float64)
    slots_free, slots_code = [i0_full, i0_full], [-1, -1]
    s2_recs: list[dict[str, Any]] = []
    for t in range(i0_full, i1_cut):
        ds_t = str(dates[t])
        if w1lib.CUTOFF_924_LO <= ds_t <= w1lib.CUTOFF_924_HI:
            continue
        free_s = [s for s in (0, 1) if t >= slots_free[s]]
        cands = pool.get(t)
        if not free_s or not cands:
            continue
        held_m = {slots_code[s] for s in (0, 1) if t < slots_free[s]}
        picked = next((r_id for r_id in cands if int(sig_ti[r_id]) >= i0_full and int(jj[r_id]) not in held_m), None)
        if picked is None:
            continue
        s = free_s[0]
        b_s = str(br[picked])
        hb_i = _row_hb(picked)
        cfg_i = cfg_by_br.get(b_s)
        mj = int(jj[picked])
        ck = (t, mj, hb_i, cb, cs)
        if ck not in tcache:
            tcache[ck] = _trace_custom_row(px, mj, t, i1_cut, hb_i, cb, cs, cfg_i, avm20_mat)
        ex_t, dr_t, net_r = tcache[ck]
        dur = min(len(dr_t), Tw - t)
        slot_dr[s, t : t + dur] = dr_t[:dur]
        slots_free[s], slots_code[s] = int(ex_t) + 1, mj
        s2_recs.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})

    s2_dr = 0.5 * slot_dr[0] + 0.5 * slot_dr[1]
    s2_df = pd.DataFrame(s2_recs)

    def _port_mults(lo: str, hi: str) -> tuple[float, float, float, float, float]:
        i0_w = int(np.searchsorted(dates, lo, side="left"))
        i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
        mew = w1lib.slice_metrics_full(dates[:Tw], p_ew, c300[:Tw], new_tdf, lo, hi, excl_924=True)
        m2s = w1lib.slice_metrics_full(dates[:Tw], s2_dr, c300[:Tw], s2_df, lo, hi, excl_924=True)
        T_w = max(i1_w - i0_w + 1, 1)
        dr1 = np.zeros(T_w, dtype=np.float64)
        tr1 = []
        t = i0_w
        while t < i1_w:
            if w1lib.CUTOFF_924_LO <= str(dates[t]) <= w1lib.CUTOFF_924_HI:
                t += 1
                continue
            tri = tr_b.get(t)
            if tri is None or tri[3] < i0_w:
                t += 1
                continue
            dur = min(len(tri[1]), i1_w - t + 1)
            dr1[t - i0_w : t - i0_w + dur] = tri[1][:dur]
            tr1.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(tri[0], i1_w)]), "ret": float(tri[2])})
            t = tri[0] + 1
        m1s = w1lib.slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], pd.DataFrame(tr1), lo, hi, excl_924=True)
        ex3_ew = w1lib._strip_ew_top_k(tr_b, dates[:Tw], c300[:Tw], lo, hi, 3, excl_924=True)
        return mew["mult"], m2s["mult"], m1s["mult"], mew["mdd_pct"], ex3_ew

    ew_dv, s2_dv, s1_dv, _, _ = _port_mults(w1lib.DEV_LO, w1lib.DEV_HI)
    ew_26, s2_26, s1_26, _, _ = _port_mults(w1lib.OOS26_LO, w1lib.OOS26_HI)
    ew_fu, s2_fu, s1_fu, mdd_fu, ex3_fu = _port_mults(w1lib.FULL_LO, w1lib.FULL_HI)

    # Paired delta-r across FULL portfolio and per-branch inside locked 243 trades
    merged = base_tdf[["entry_date", "code6", "branch", "ret"]].merge(
        new_tdf[["entry_date", "code6", "ret"]], on=["entry_date", "code6"], suffixes=("_b", "_n"), how="inner",
    )
    assert len(merged) == len(base_tdf), f"Locked buy mismatch: {len(merged)} vs {len(base_tdf)}"
    merged["dr_pp"] = (merged["ret_n"] - merged["ret_b"]) * 100.0
    out_rows: list[dict[str, Any]] = []
    for scope in ("ALL", "POL", "US", "SG", "PB"):
        sub_s = merged if scope == "ALL" else merged[merged["branch"] == scope]
        row: dict[str, Any] = {
            "table": "EXIT_PAIRED", "spec": spec_nm, "scope": scope, "n_trades": len(sub_s),
            "EW80_DEV25": ew_dv if scope == "ALL" else np.nan,
            "2S80_DEV25": s2_dv if scope == "ALL" else np.nan,
            "1S80_DEV25": s1_dv if scope == "ALL" else np.nan,
            "EW80_OOS26": ew_26 if scope == "ALL" else np.nan,
            "2S80_OOS26": s2_26 if scope == "ALL" else np.nan,
            "1S80_OOS26": s1_26 if scope == "ALL" else np.nan,
            "EW80_FULL": ew_fu if scope == "ALL" else np.nan,
            "2S80_FULL": s2_fu if scope == "ALL" else np.nan,
            "1S80_FULL": s1_fu if scope == "ALL" else np.nan,
            "MDD_FULL": mdd_fu if scope == "ALL" else np.nan,
            "Ex3_FULL": ex3_fu if scope == "ALL" else np.nan,
        }
        for wn, lo, hi in [("IS", w1lib.IS_LO, w1lib.IS_HI), ("DEV25", w1lib.DEV_LO, w1lib.DEV_HI),
                           ("OOS26", w1lib.OOS26_LO, w1lib.OOS26_HI), ("26H2", w1lib.H2_EXJUL_LO, w1lib.H2_EXJUL_HI),
                           ("FULL", w1lib.FULL_LO, w1lib.FULL_HI)]:
            wsub = sub_s[(sub_s["entry_date"] >= lo) & (sub_s["entry_date"] <= hi)]
            chg = wsub[np.abs(wsub["dr_pp"]) > 1e-6]
            row[f"{wn}_n"] = int(len(wsub))
            row[f"{wn}_n_chg"] = int(len(chg))
            row[f"{wn}_all_pp"] = round(float(wsub["dr_pp"].mean()), 3) if len(wsub) else 0.0
            row[f"{wn}_chg_pp"] = round(float(chg["dr_pp"].mean()), 3) if len(chg) else 0.0
            row[f"{wn}_chg_wr"] = round(float((chg["dr_pp"] > 0).mean() * 100.0), 1) if len(chg) else 0.0
            if len(chg) > 1:
                row[f"{wn}_chg_ex1_pp"] = round(float(np.sort(chg["dr_pp"].to_numpy())[:-1].mean()), 3)
            else:
                row[f"{wn}_chg_ex1_pp"] = 0.0
        pass_g = (
            (row["DEV25_all_pp"] > 0.0) and (row["OOS26_all_pp"] > 0.0)
            and (row["FULL_chg_ex1_pp"] > 0.0) and (row["FULL_chg_wr"] >= 55.0)
        )
        row["pass_exit_gate"] = bool(pass_g)
        out_rows.append(row)
    return out_rows, new_tdf


def _run_5m_full_cohort_audit(
    df: pd.DataFrame, px: dict[str, Any], base_tdf: pd.DataFrame,
) -> list[dict[str, Any]]:
    """5m union (all_strategies_5m_complete_pit | wave2_astock2_5m_pit) audit strictly on same has_5m cohort."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, w1lib.FULL_HI, side="right")) - 1
    need_dates: set[str] = set()
    need_c6: set[str] = set()
    for r in base_tdf.itertuples(index=False):
        need_c6.add(str(r.code6))
        for d_i in range(int(r.et), min(int(r.ex_t) + 1, i1_cut + 1)):
            need_dates.add(str(dates[d_i]))

    bars_5m = w1lib.load_5m_union_for_pairs(need_dates, need_c6)
    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "pre_close"],
        filters=[("date", "<=", w1lib.FULL_HI)],
    )
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["c6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf[sf["date"].isin(need_dates) & sf["c6"].isin(need_c6)]
    pc_map = dict(zip(zip(sf["date"], sf["c6"]), sf["pre_close"].astype(np.float64)))
    del sf

    c6_is20 = {str(c).zfill(6): int(v) for c, v in zip(df["code6"], df["is_20cm"])}
    cb80, cs80 = w1lib.calc_fee_rates(80.0)

    # Coverage stats across ALL 243 and per-branch
    rows: list[dict[str, Any]] = []
    for scope in ("ALL", "POL", "US", "SG", "PB"):
        sub = base_tdf if scope == "ALL" else base_tdf[base_tdf["branch"] == scope]
        n_tot = len(sub)
        ent_c = sum(1 for r in sub.itertuples(index=False) if (str(r.entry_date), str(r.code6)) in bars_5m)
        t2_c = sum(1 for r in sub.itertuples(index=False) if (str(dates[min(int(r.et) + 1, i1_cut)]), str(r.code6)) in bars_5m)
        ex_c = sum(1 for r in sub.itertuples(index=False) if (str(r.exit_date), str(r.code6)) in bars_5m)
        full_c = sum(1 for r in sub.itertuples(index=False) if all((str(dates[d]), str(r.code6)) in bars_5m for d in range(int(r.et), min(int(r.ex_t), i1_cut) + 1)))
        rows.append({
            "table": "5M_COVERAGE", "spec": f"COV_{scope}", "scope": scope, "n_trades": n_tot,
            "IS_n": ent_c, "DEV25_n": t2_c, "OOS26_n": ex_c, "FULL_n": full_c,
        })

    # Same-cohort T+1 entry & T+1 exit tests on has_5m(ent_date) == True
    ent_cohort = [r for r in base_tdf.itertuples(index=False) if (str(r.entry_date), str(r.code6)) in bars_5m and (str(r.entry_date), str(r.code6)) in pc_map]
    for rule_nm in ("5M_D1_WEAK_1455", "5M_D1_SPIKE_FADE", "5M_D1_T1_WEAK_BAIL", "5M_ENTRY_0940", "5M_ENTRY_0935_R2G"):
        per_tr: list[dict[str, Any]] = []
        for r in ent_cohort:
            bar = bars_5m[(str(r.entry_date), str(r.code6))]
            et, mj, hb = int(r.et), int(r.j), int(r.hb)
            ao_ent = float(px["ao"][et, mj])
            qr = ao_ent / max(float(bar["open"][0]), 1e-6)
            pc_raw = float(pc_map[(str(r.entry_date), str(r.code6))])
            lim_r = 1.20 if c6_is20.get(str(r.code6), 0) == 1 else 1.10
            lim_px = float(np.floor(pc_raw * lim_r * 100.0 + 0.5 + 1e-9) / 100.0)
            new_ret = float(r.ret)

            if rule_nm == "5M_D1_WEAK_1455":
                if (float(bar["close"][46]) < float(bar["vwap"][46])) and (float(bar["close"][46]) / max(float(bar["open"][0]), 1e-6) - 1.0 <= -0.03):
                    if et + 1 <= i1_cut and px["ht"][et + 1, mj] and px["sellable_open"][et + 1, mj]:
                        new_ret = (float(px["ao"][et + 1, mj]) * (1.0 - cs80)) / (ao_ent * (1.0 + cb80)) - 1.0
            elif rule_nm == "5M_D1_SPIKE_FADE":
                if (float(np.max(bar["high"][:47])) / max(float(bar["open"][0]), 1e-6) - 1.0 >= 0.07) and (float(bar["close"][46]) < float(bar["vwap"][46])):
                    if et + 1 <= i1_cut and px["ht"][et + 1, mj] and px["sellable_open"][et + 1, mj]:
                        new_ret = (float(px["ao"][et + 1, mj]) * (1.0 - cs80)) / (ao_ent * (1.0 + cb80)) - 1.0
            elif rule_nm == "5M_D1_T1_WEAK_BAIL":
                cl44, vw44, op0 = float(bar["close"][44]), float(bar["vwap"][44]), float(bar["open"][0])
                if (cl44 < vw44) and (cl44 < op0) and (cl44 / max(pc_raw, 1e-6) - 1.0 < -0.02):
                    if et + 1 <= i1_cut and px["ht"][et + 1, mj] and px["sellable_open"][et + 1, mj]:
                        new_ret = (float(px["ao"][et + 1, mj]) * (1.0 - cs80)) / (ao_ent * (1.0 + cb80)) - 1.0
            elif rule_nm == "5M_ENTRY_0940":
                op_n, lo_n = float(bar["open"][2]), float(bar["low"][2])
                if op_n >= lim_px - 0.01 and lo_n >= lim_px - 0.01:
                    new_ret = 0.0
                else:
                    _, _, new_ret = _trace_custom_row(px, mj, et, i1_cut, hb, cb80, cs80, None, np.empty((1, 1)), px_in_override=op_n * qr)
            elif rule_nm == "5M_ENTRY_0935_R2G":
                ok0 = (bar["close"][0] >= bar["open"][0]) and (bar["close"][0] > pc_raw)
                bi = 1 if ok0 else 45
                op_n, lo_n = float(bar["open"][bi]), float(bar["low"][bi])
                if op_n >= lim_px - 0.01 and lo_n >= lim_px - 0.01:
                    new_ret = 0.0
                else:
                    _, _, new_ret = _trace_custom_row(px, mj, et, i1_cut, hb, cb80, cs80, None, np.empty((1, 1)), px_in_override=op_n * qr)
            per_tr.append({"entry_date": str(r.entry_date), "branch": str(r.branch), "dr_pp": (new_ret - float(r.ret)) * 100.0})

        pt_df = pd.DataFrame(per_tr)
        for scope in ("ALL", "POL", "US", "SG", "PB"):
            ss = pt_df if scope == "ALL" else pt_df[pt_df["branch"] == scope]
            if ss.empty:
                continue
            r_out: dict[str, Any] = {"table": "5M_SAME_COHORT", "spec": rule_nm, "scope": scope, "n_trades": len(ss)}
            for wn, lo, hi in [("IS", w1lib.IS_LO, w1lib.IS_HI), ("DEV25", w1lib.DEV_LO, w1lib.DEV_HI),
                               ("OOS26", w1lib.OOS26_LO, w1lib.OOS26_HI), ("FULL", w1lib.FULL_LO, w1lib.FULL_HI)]:
                wsub = ss[(ss["entry_date"] >= lo) & (ss["entry_date"] <= hi)]
                chg = wsub[np.abs(wsub["dr_pp"]) > 1e-6]
                r_out[f"{wn}_n"] = len(wsub)
                r_out[f"{wn}_n_chg"] = len(chg)
                r_out[f"{wn}_all_pp"] = round(float(wsub["dr_pp"].mean()), 3) if len(wsub) else 0.0
                r_out[f"{wn}_chg_pp"] = round(float(chg["dr_pp"].mean()), 3) if len(chg) else 0.0
                r_out[f"{wn}_chg_wr"] = round(float((chg["dr_pp"] > 0).mean() * 100.0), 1) if len(chg) else 0.0
                r_out[f"{wn}_chg_ex1_pp"] = round(float(np.sort(chg["dr_pp"].to_numpy())[:-1].mean()), 3) if len(chg) > 1 else 0.0
            r_out["pass_exit_gate"] = bool((r_out["DEV25_all_pp"] > 0) and (r_out["OOS26_all_pp"] > 0) and (r_out["FULL_chg_ex1_pp"] > 0) and (r_out["FULL_chg_wr"] >= 55.0))
            rows.append(r_out)

    # Holding-day (>= T+2) 5m spike-fade check strictly on trades that have >=1 holding day 5m bar
    hold_cohort = [r for r in base_tdf.itertuples(index=False) if any((str(dates[d]), str(r.code6)) in bars_5m for d in range(int(r.et) + 1, min(int(r.ex_t), i1_cut) + 1))]
    hold_recs: list[dict[str, Any]] = []
    for r in hold_cohort:
        et, ex_t, mj = int(r.et), min(int(r.ex_t), i1_cut), int(r.j)
        ao_ent = float(px["ao"][et, mj])
        new_ret = float(r.ret)
        for d in range(et + 1, ex_t):
            dk = str(dates[d])
            bar = bars_5m.get((dk, str(r.code6)))
            if bar is None:
                continue
            hi_m = float(np.max(bar["high"][:47]))
            if (hi_m / max(float(bar["open"][0]), 1e-6) - 1.0 >= 0.07) and (float(bar["close"][46]) < float(bar["vwap"][46])):
                if d + 1 <= i1_cut and px["ht"][d + 1, mj] and px["sellable_open"][d + 1, mj]:
                    new_ret = (float(px["ao"][d + 1, mj]) * (1.0 - cs80)) / (ao_ent * (1.0 + cb80)) - 1.0
                break
        hold_recs.append({"entry_date": str(r.entry_date), "branch": str(r.branch), "dr_pp": (new_ret - float(r.ret)) * 100.0})
    if hold_recs:
        hdf = pd.DataFrame(hold_recs)
        r_h: dict[str, Any] = {"table": "5M_HOLD_COHORT", "spec": "5M_HOLD_D2P_SPIKE_FADE", "scope": "ALL", "n_trades": len(hdf)}
        for wn, lo, hi in [("DEV25", w1lib.DEV_LO, w1lib.DEV_HI), ("OOS26", w1lib.OOS26_LO, w1lib.OOS26_HI), ("FULL", w1lib.FULL_LO, w1lib.FULL_HI)]:
            wsub = hdf[(hdf["entry_date"] >= lo) & (hdf["entry_date"] <= hi)]
            chg = wsub[np.abs(wsub["dr_pp"]) > 1e-6]
            r_h[f"{wn}_n"] = len(wsub)
            r_h[f"{wn}_n_chg"] = len(chg)
            r_h[f"{wn}_all_pp"] = round(float(wsub["dr_pp"].mean()), 3) if len(wsub) else 0.0
            r_h[f"{wn}_chg_pp"] = round(float(chg["dr_pp"].mean()), 3) if len(chg) else 0.0
            r_h[f"{wn}_chg_wr"] = round(float((chg["dr_pp"] > 0).mean() * 100.0), 1) if len(chg) else 0.0
            r_h[f"{wn}_chg_ex1_pp"] = round(float(np.sort(chg["dr_pp"].to_numpy())[:-1].mean()), 3) if len(chg) > 1 else 0.0
        r_h["pass_exit_gate"] = bool((r_h["DEV25_all_pp"] > 0) and (r_h["OOS26_all_pp"] > 0) and (r_h["FULL_chg_ex1_pp"] > 0) and (r_h["FULL_chg_wr"] >= 55.0))
        rows.append(r_h)
    return rows


def run_stage2_full_exit_audit(pctx: dict[str, Any]) -> pd.DataFrame:
    """Lock all 243 L5.3 Top1 buys and run heterogeneous exit tree + has_5m union paired audit."""
    print("\n=== STAGE 2: FULL-PORTFOLIO FIXED-BUY PAIRED EXIT AUDIT (243 BUYS) ===", flush=True)
    df, px, avm20_mat = pctx["df"], pctx["px"], pctx["avm20_mat"]
    sc, br, hd, tr, tie = compute_loo_arrays(pctx, None)
    veto = pctx["b52"]["veto"]

    # First get exact base_tdf from E0_BASE
    dates, i1_cut = px["dates"], int(np.searchsorted(px["dates"], w1lib.FULL_HI, side="right")) - 1
    top1, _, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut)
    cb, cs = w1lib.calc_fee_rates(80.0)
    b_recs = []
    for et, r0 in sorted(top1.items()):
        if w1lib.CUTOFF_924_LO <= str(dates[et]) <= w1lib.CUTOFF_924_HI:
            continue
        ex_t, _, net_r = ref._trace_trade_px(px, int(jj[r0]), et, i1_cut, int(hd_v[r0]), float(px["ao"][et, int(jj[r0])]), cb, cs)
        b_recs.append({
            "et": et, "ex_t": ex_t, "j": int(jj[r0]), "sig_date": str(dates[int(sig_ti[r0])]),
            "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]),
            "code6": str(df["code6"].iat[r0]), "branch": str(br[r0]), "hb": int(hd_v[r0]), "ret": float(net_r),
        })
    base_tdf = pd.DataFrame(b_recs)
    print(f"  [LOCKED BUYS] total={len(base_tdf)} | {base_tdf['branch'].value_counts().to_dict()}", flush=True)

    exit_combos: list[tuple[str, dict[str, int] | None, dict[str, dict[str, Any] | None]]] = [
        ("E0_BASE_P15_U20_S10_PB10", None, {}),
        ("H_UNIFORM_10D", {"POL": 10, "US": 10, "SG": 10, "PB": 10}, {}),
        ("H_UNIFORM_15D", {"POL": 15, "US": 15, "SG": 15, "PB": 15}, {}),
        ("H_POL15_US15_SGPB10", {"POL": 15, "US": 15, "SG": 10, "PB": 10}, {}),
        ("H_POL15_US15_SG10_PB15", {"POL": 15, "US": 15, "SG": 10, "PB": 15}, {}),
        ("H_POL15_US20_SG10_PB15", {"POL": 15, "US": 20, "SG": 10, "PB": 15}, {}),
        ("H_POL12_US15_SG10_PB15", {"POL": 12, "US": 15, "SG": 10, "PB": 15}, {}),
        ("H_POL15_US15_SG12_PB15", {"POL": 15, "US": 15, "SG": 12, "PB": 15}, {}),
        ("H_CLOSE_BASE", None, {b: {"mode": "close_n"} for b in ("POL", "US", "SG", "PB")}),
        ("H_CLOSE_15_15_10_10", {"POL": 15, "US": 15, "SG": 10, "PB": 10}, {b: {"mode": "close_n"} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK12_DD06", None, {b: {"pk_thr": 0.12, "dd_thr": 0.06, "min_age": 3} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK15_DD07", None, {b: {"pk_thr": 0.15, "dd_thr": 0.07, "min_age": 3} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK15_DD08", None, {b: {"pk_thr": 0.15, "dd_thr": 0.08, "min_age": 3} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK15_DD08_NOMA5", None, {b: {"pk_thr": 0.15, "dd_thr": 0.08, "min_age": 3, "use_m5": False} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK20_DD06", None, {b: {"pk_thr": 0.20, "dd_thr": 0.06} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK20_DD09_NOMA5", None, {b: {"pk_thr": 0.20, "dd_thr": 0.09, "use_m5": False} for b in ("POL", "US", "SG", "PB")}),
        ("TR_PK25_DD10", None, {b: {"pk_thr": 0.25, "dd_thr": 0.10} for b in ("POL", "US", "SG", "PB")}),
        ("BO_YIN_ALL", None, {b: {"blowoff": "yin", "bo_pk": 0.10, "bo_avm": 2.0} for b in ("POL", "US", "SG", "PB")}),
        ("BO_SHAD_ALL", None, {b: {"blowoff": "shad", "bo_pk": 0.08, "bo_avm": 2.0} for b in ("POL", "US", "SG", "PB")}),
        ("BO_BOTH_ALL", None, {b: {"blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0} for b in ("POL", "US", "SG", "PB")}),
        ("BO_BOTH_PB15_ONLY", {"POL": 15, "US": 20, "SG": 10, "PB": 15}, {"PB": {"blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0}}),
        ("HET_U15_PB15BO", {"POL": 15, "US": 15, "SG": 10, "PB": 15}, {"PB": {"blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0}}),
        ("VSPIKE_22_R5", None, {b: {"vspike": "22_r5"} for b in ("POL", "US", "SG", "PB")}),
        ("VSPIKE_25_CLV", None, {b: {"vspike": "25_clv"} for b in ("POL", "US", "SG", "PB")}),
        ("ZT_EXT_0", None, {b: {"zt_ride": 0} for b in ("POL", "US", "SG", "PB")}),
        ("ZT_EXT_5", None, {b: {"zt_ride": 5} for b in ("POL", "US", "SG", "PB")}),
        ("ZT_EXT_UNLIM", None, {b: {"zt_ride": 99} for b in ("POL", "US", "SG", "PB")}),
        ("WEAK_D3_M5", None, {b: {"weak": "d3_m5"} for b in ("POL", "US", "SG", "PB")}),
        ("WEAK_D5_M5", None, {b: {"weak": "d5_m5"} for b in ("POL", "US", "SG", "PB")}),
        ("STOP_M7", None, {b: {"stop_loss": -0.07} for b in ("POL", "US", "SG", "PB")}),
    ]

    out_rows: list[dict[str, Any]] = []
    for sp_nm, br_hb, cfg_map in exit_combos:
        r_list, _ = _eval_exit_combo(df, sc, br, hd, tr, tie, veto, px, avm20_mat, sp_nm, br_hb, cfg_map, base_tdf, pctx)
        out_rows.extend(r_list)
        ra = r_list[0]
        print(
            f"  [EXIT] {sp_nm:24s} | EW={ra['EW80_FULL']:6.2f}x 2S={ra['2S80_FULL']:5.2f}x 1S={ra['1S80_FULL']:6.2f}x MDD={ra['MDD_FULL']:6.2f}% "
            f"| chg={ra['FULL_n_chg']:3d} DEV={ra['DEV25_all_pp']:+.3f}pp O26={ra['OOS26_all_pp']:+.3f}pp ex1={ra['FULL_chg_ex1_pp']:+.3f}pp wr={ra['FULL_chg_wr']:.1f}% pass={ra['pass_exit_gate']}",
            flush=True,
        )

    m5_rows = _run_5m_full_cohort_audit(df, px, base_tdf)
    out_rows.extend(m5_rows)
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(RD068_DIR / "w2a_exit_paired.csv", index=False, encoding="utf-8-sig")
    return out_df


def main() -> None:
    t0 = time.time()
    ctx = load_mother_and_verify_trunc()
    pctx = precompute_68_context(ctx)
    loo_df, _ = run_stage1_loo_68(pctx)
    exit_df = run_stage2_full_exit_audit(pctx)
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    print(f"\n[W2A DONE] elapsed={time.time()-t0:.1f}s peak_rss={rss_mb}MB loo_rows={len(loo_df)} exit_rows={len(exit_df)}", flush=True)


if __name__ == "__main__":
    main()
