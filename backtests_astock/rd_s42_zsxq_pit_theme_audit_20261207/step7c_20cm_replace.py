#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step7c_20cm_replace.py — True 1-for-1 taxonomy replacement audit across 3 20cm legs (5Y + Last 2Y)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
CACHE_DIR = AUDIT_DIR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

import _step7c_pit_lib as s7p  # noqa: E402
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402
from _three_way_theme_lib import ThreeWayThemeEngine  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _u31_pillar_lib as pb_u  # noqa: E402
import _u31_sim_lib as sl_u  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _audit_m_features as amf  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _us_tech_lib as utl  # noqa: E402
import _chip_res_lib as crl  # noqa: E402
from _unified_core import compute_unified_scores  # noqa: E402
from step2_s4_wave2_backtest import compute_a2_continuous_adj, score_20cm_continuous  # noqa: E402

CUTOFF = "2025-02-14"
SD_L4 = 6.324420882616706
THR_L4 = 76.0
SD_L2 = 5.979453827899261
THR_L2 = 4.5
SD_L1 = 6.102494720850167
THR_L1 = 20.21573693817147

CACHE_PKL = CACHE_DIR / "step7c_pit_cache.pkl"


def _p1_delta(act5: np.ndarray, mon5: np.ndarray, mult: float = 1.0) -> np.ndarray:
    sr = s7p.pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0])
    sf = s7p.pwl(mon5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0])
    return mult * 2.2 * (0.65 * sr + 0.35 * sf)


def _l2_core_drag(p_zt_cnt: np.ndarray, amt_rk: np.ndarray) -> np.ndarray:
    rk_wt = np.where(amt_rk == 1, 1.0, np.where(amt_rk == 2, 0.4, 0.0))
    return 3.0 * s7p.pwl(p_zt_cnt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * rk_wt


def _l2_p2(c2p: np.ndarray, seal: np.ndarray) -> np.ndarray:
    return 2.2 * (0.7 * s7p.pwl(c2p, [0.0, 1.0, 3.0, 6.0], [-0.6, 0.6, 1.0, 1.2]) + 0.3 * s7p.pwl(seal, [0.0, 0.15, 0.40], [-0.2, 0.5, 1.0]))


def _l1_p2_siph(yz09: np.ndarray) -> np.ndarray:
    return -1.2 * s7p.pwl(yz09, [0.0, 1.0, 3.0], [0.0, 0.6, 1.2])


def _load_daily_idx_and_adjc() -> tuple[dict[str, Any], dict[tuple[str, str], float], list[str]]:
    with open(pdl_u.PB20_IDX_PKL, "rb") as f:
        daily_idx = pickle.load(f)
    p20_adj = pd.read_parquet(
        SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet",
        columns=["dt", "c6", "adj_c"],
    )
    adjc = {(r.c6, r.dt): float(r.adj_c) for r in p20_adj.itertuples(index=False)}
    all_dts = sorted(p20_adj["dt"].unique().tolist())
    return daily_idx, adjc, all_dts


def _attach_kpl_and_w1(
    df: pd.DataFrame,
    p180_df: pd.DataFrame,
    p1_map: dict[tuple[str, str], tuple[float, float, float]],
    cb_map: dict[tuple[str, str], tuple[float, float, float]],
    w1_ts: pd.DataFrame,
    corr_map: dict[tuple[str, str], tuple[float, float]],
    yest_top3: set[tuple[str, str]],
    pfx: str,
) -> pd.DataFrame:
    """Attach strictly PIT plate features for one taxonomy (pfx='old' or 'new') onto a candidate df."""
    k_cols = [
        "dt", "c6", "kpl180_hit", "d10_plate", "cli_plate", "p1",
        "d10_max_streak", "d10_open_ret", "d10_yizi_open", "d10_ret5_rk",
        "plate_0925_strong_cnt", "plate_mem_cnt", "plate_prev_zt_cnt",
    ]
    ren = {c: f"{pfx}_{c}" for c in k_cols[2:]}
    m = df.merge(p180_df[k_cols].rename(columns=ren), on=["dt", "c6"], how="left")
    m[f"{pfx}_kpl180_hit"] = m[f"{pfx}_kpl180_hit"].fillna(0).astype(np.int8)
    m[f"{pfx}_p1"] = m[f"{pfx}_p1"].fillna("").astype(str)
    # Fallback to raw kpl_plate only if p1 empty (matches step0_build_unified_pit_cache)
    if "kpl_plate" in m.columns:
        raw_p = m["kpl_plate"].fillna("").astype(str).str.split(",").str[0].str.strip()
        kp_eff = np.where(m[f"{pfx}_p1"] != "", m[f"{pfx}_p1"], raw_p)
    else:
        kp_eff = m[f"{pfx}_p1"].to_numpy()
    m[f"{pfx}_kp_eff"] = kp_eff

    dts = m["dt"].astype(str).tolist()
    kps = m[f"{pfx}_kp_eff"].tolist()
    c6s = m["c6"].astype(str).tolist()

    act5 = np.zeros(len(m), dtype=np.float64)
    zt_t1 = np.zeros(len(m), dtype=np.float64)
    mon5 = np.zeros(len(m), dtype=np.float64)
    c2p = np.zeros(len(m), dtype=np.float64)
    seal = np.zeros(len(m), dtype=np.float64)
    yz09 = np.zeros(len(m), dtype=np.float64)
    us_c = np.zeros(len(m), dtype=np.float64)
    csi_c = np.zeros(len(m), dtype=np.float64)
    yt3 = np.zeros(len(m), dtype=bool)
    for i, (d, kp, c6) in enumerate(zip(dts, kps, c6s)):
        if kp:
            p1v = p1_map.get((d, kp))
            if p1v is not None:
                act5[i], zt_t1[i], mon5[i] = p1v
            cbv = cb_map.get((d, kp))
            if cbv is not None:
                c2p[i], seal[i], yz09[i] = cbv
            crv = corr_map.get((d, kp))
            if crv is not None:
                us_c[i], csi_c[i] = crv
        yt3[i] = (d, c6) in yest_top3

    m[f"{pfx}_act5"] = act5
    m[f"{pfx}_zt_t1"] = zt_t1
    m[f"{pfx}_mon5"] = mon5
    m[f"{pfx}_c2p"] = c2p
    m[f"{pfx}_seal"] = seal
    m[f"{pfx}_yz09"] = yz09
    m[f"{pfx}_us_corr"] = us_c
    m[f"{pfx}_csi_corr"] = csi_c
    m[f"{pfx}_yest_top3"] = yt3

    w1_ren = {
        "solid_ewma_7d": f"{pfx}_w1_sol7",
        "ind_money_confirm_5d": f"{pfx}_w1_mon5",
        "flaky_ratio_5d": f"{pfx}_w1_flk5",
        "spiral_break_flag": f"{pfx}_w1_spb",
        "kpl_msg_20d_sum": f"{pfx}_w1_msg20",
        "ind_msg_cnt": f"{pfx}_w1_msg",
    }
    w1_sub = w1_ts[["dt", "industry"] + list(w1_ren.keys())].rename(columns={"industry": f"{pfx}_kp_eff", **w1_ren}).drop_duplicates(["dt", f"{pfx}_kp_eff"])
    m = m.merge(w1_sub, on=["dt", f"{pfx}_kp_eff"], how="left")
    return m


def _attach_exits_5y(
    df: pd.DataFrame,
    daily_idx: dict[str, Any],
    mkt_risk: dict[str, bool],
    stk_inst: dict[tuple[str, str], float],
    need_v11: bool = True,
    need_simp: bool = True,
) -> pd.DataFrame:
    """Attach strictly causal 5Y V1.1 4-branch & Simple2 exits at 30bps."""
    out = df.copy()
    v_ed, v_r = [], []
    s_ed, s_r = [], []
    for dt_s, c6 in zip(out["dt"].astype(str), out["c6"].astype(str)):
        dc = daily_idx.get(c6)
        if need_v11:
            ed, nr = pdl_u.sim_v11_4branch_exit(dc, dt_s, mkt_risk, stk_inst, c6, fee=0.0030, tp_buf=0.0030)
            v_ed.append(ed)
            v_r.append(nr)
        if need_simp:
            if dc is not None and dt_s in dc["d2i"]:
                rs = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
                s_ed.append(rs["exit_date"])
                s_r.append(float(rs["net_ret"]))
            else:
                s_ed.append(dt_s)
                s_r.append(np.nan)
    if need_v11:
        out["v11_4b_exit_date"] = v_ed
        out["v11_4b_ret_030"] = v_r
    if need_simp:
        out["simp_exit_date"] = s_ed
        out["simp_ret_030"] = s_r
    return out


def _compute_l1_pwl_cols(p20_hyg: pd.DataFrame, p180_df: pd.DataFrame) -> pd.DataFrame:
    """Compute elig_a, elig_b, raw_a, raw_b on p20_hyg given p180_df."""
    tmp = p20_hyg[[
        "dt", "c6", "hygiene_std", "open_ret", "prev_ret", "prev_seal_ratio",
        "prev_zt_cnt_60d", "prev_zt_cnt_120d", "mkt20_yz0925", "prev_streak",
        "prev_is_yizi", "prev_is_zt", "stk_amt20_mkt_bps", "stk_amt_vs_ma20",
        "stk_amt_mkt_bps", "is_yizi_open", "d10_open_ret", "d10_lead_lag_5d",
    ]].copy()
    m = tmp.merge(
        p180_df[["dt", "c6", "kpl180_hit", "d10_max_streak", "d10_open_ret", "d10_yizi_open", "d10_ret5_rk", "plate_0925_strong_cnt", "plate_mem_cnt"]],
        on=["dt", "c6"], how="left", suffixes=("_orig", ""),
    )
    m["kpl180_hit"] = m["kpl180_hit"].fillna(0).astype(np.int8)
    m["d10_max_streak"] = m["d10_max_streak"].fillna(0.0)
    m["d10_open_ret"] = m["d10_open_ret"].fillna(-1.0)
    m["d10_yizi_open"] = m["d10_yizi_open"].fillna(0.0)
    m["d10_ret5_rk"] = m["d10_ret5_rk"].fillna(999.0)
    op_self = m["open_ret"].fillna(0.0).to_numpy(np.float64)
    str_self = (m["is_yizi_open"].fillna(False).to_numpy(bool) | (op_self >= 0.02)).astype(np.int32)
    p_str = np.maximum(0, m["plate_0925_strong_cnt"].fillna(0).to_numpy(np.int32) - str_self)
    p_mem = np.maximum(1, m["plate_mem_cnt"].fillna(1).to_numpy(np.int32) - 1)
    m["plate_0925_strong_cnt_ex"] = p_str
    m["plate_0925_strong_frac_ex"] = p_str / p_mem
    sc = compute_unified_scores(m)
    return pd.DataFrame({
        "elig_a": sc["elig_a"], "elig_b": sc["elig_b"],
        "raw_a": sc["raw_a"], "raw_b": sc["raw_b"],
        "p_str_ex": p_str,
    }, index=p20_hyg.index)


def _build_tax_bundle(
    jl_path: Path,
    base: dict[str, Any],
    df10_slim: pd.DataFrame,
    p20_slim: pd.DataFrame,
    p20_ret_df: pd.DataFrame,
    cal_5y: list[str],
    us_df: pd.DataFrame,
) -> dict[str, Any]:
    cal_2025 = [d for d in cal_5y if d >= "2025-02-13"]
    w1_ts = s7p.compute_w1_kpl_theme_ts(jl_path, cal_2025, base["zday_stk"])
    kmap_20d = s7p.load_kpl_rolling_map_from_jl(jl_path, cal_5y, min_dt="2024-12-01", win=20)
    p1_map, cb_map = s7p.build_p1_and_cb_from_jl(jl_path, df10_slim, cal_5y, w1_ts)
    p180_df, yest_top3 = s7p.build_kpl180_and_0925_for_jl(jl_path, base["df_all_slim"], p20_slim, cal_5y)
    corr_map = s7p.build_plate_dyn_corr(p20_ret_df, p180_df, cal_5y, base["csi300"], us_df)
    return {
        "w1_ts": w1_ts, "kmap_20d": kmap_20d, "p1_map": p1_map, "cb_map": cb_map,
        "p180_df": p180_df, "corr_map": corr_map, "yest_top3": yest_top3,
    }


def _attach_zsxq_roles(df: pd.DataFrame, eng: ThreeWayThemeEngine, lut: ZsxqPitLookup, c1k_below_pit: dict[str, bool]) -> pd.DataFrame:
    out = df.copy()
    out["c1k_below"] = out["dt"].map(c1k_below_pit).fillna(False).astype(bool)
    out["old_ov"] = out["c6"].isin(lut.old_overseas)
    post_m = (out["dt"] >= "2025-02-13").to_numpy(bool)
    out["z_role"] = "E_ZeroZSXQ"
    out["z_w1"] = 0.0
    out["z_w_ov"] = 0.0
    if post_m.any():
        sub = eng.attach(out.loc[post_m, ["dt", "c6"]].reset_index(drop=True), "dt", "c6")
        out.loc[post_m, "z_role"] = sub["z_role"].to_numpy()
        out.loc[post_m, "z_w1"] = sub["z_w1"].to_numpy(float)
        out.loc[post_m, "z_w_ov"] = sub["z_w_ov"].to_numpy(float)
    return out


def build_or_load_step7c_cache(force: bool = False) -> dict[str, Any]:
    if CACHE_PKL.exists() and not force:
        with open(CACHE_PKL, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    print("[Step7c] Building strict PIT 5Y & 2Y cache (Old vs Upgraded KPL)...", flush=True)
    base = s7p.build_base_assets_5y()
    p20_cols = [
        "dt", "c6", "name", "ret", "open_ret", "adj_open", "adj_c", "ret_5d", "is_st",
        "prev_dt", "prev_ret", "prev_ret_3d", "prev_amt_yi", "prev_real_free_mcap_yi",
        "prev_float_mv_yi", "prev_seal_ratio", "prev_lhb_inst_net_yi", "prev_zt_cnt_60d",
        "prev_zt_cnt_120d", "prev_zt_cnt_20d", "prev_is_zt", "prev_is_yizi", "prev_streak",
        "prev_is_st", "prev_listed_days", "is_yizi_open", "prev_zdjk_active", "prev_halt_10d",
        "prev_reg_letter_10d", "reg_pre", "prev_tox_90d", "tox_pre", "prev_mkt10_zt",
        "prev_mkt20_zt", "mkt20_yz0925", "prev_mkt_amt_yi", "stk_amt_mkt_bps",
        "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "d10_open_ret", "d10_lead_lag_5d",
        "hygiene_std", "kpl180_hit", "d10_plate", "cli_plate",
    ]
    p20 = pd.read_parquet(SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet", columns=p20_cols)
    cal_5y = sorted(p20["dt"].unique().tolist())
    df10_slim = base["df_all_slim"][~base["df_all_slim"]["is_20cm"]].copy()
    p20_slim = p20[~p20["is_st"].eq(True)][["dt", "c6", "ret_5d"]].copy()
    p20_ret_df = p20[["dt", "c6", "ret"]].copy()
    us_df = utl.build_us_tech_for_ashare(cal_5y)

    print("  Building Old KPL vs Upgraded KPL PIT tables...", flush=True)
    tax_old = _build_tax_bundle(s7p.OLD_KPL_JL, base, df10_slim, p20_slim, p20_ret_df, cal_5y, us_df)
    tax_new = _build_tax_bundle(s7p.NEW_KPL_JL, base, df10_slim, p20_slim, p20_ret_df, cal_5y, us_df)

    # Verify 0% drift on < 2025-02-14 across p1_map, cb_map, and p180_df
    pre_old = tax_old["p180_df"][tax_old["p180_df"]["dt"] < CUTOFF].sort_values(["dt", "c6"]).reset_index(drop=True)
    pre_new = tax_new["p180_df"][tax_new["p180_df"]["dt"] < CUTOFF].sort_values(["dt", "c6"]).reset_index(drop=True)
    assert len(pre_old) == len(pre_new) and (pre_old["d10_plate"] == pre_new["d10_plate"]).all(), "Pre-2025-02-14 p180 drift!"
    p1_keys = {k for k in set(tax_old["p1_map"]) | set(tax_new["p1_map"]) if k[0] < CUTOFF}
    cb_keys = {k for k in set(tax_old["cb_map"]) | set(tax_new["cb_map"]) if k[0] < CUTOFF}
    pre_p1_diff = max((max(abs(a - b) for a, b in zip(tax_old["p1_map"].get(k, (0.0, 0.0, 0.0)), tax_new["p1_map"].get(k, (0.0, 0.0, 0.0)))) for k in p1_keys), default=0.0)
    pre_cb_diff = max((max(abs(a - b) for a, b in zip(tax_old["cb_map"].get(k, (0.0, 0.0, 0.0)), tax_new["cb_map"].get(k, (0.0, 0.0, 0.0)))) for k in cb_keys), default=0.0)
    assert pre_p1_diff == 0.0 and pre_cb_diff == 0.0, f"Pre-2025-02-14 p1/cb drift: {pre_p1_diff}, {pre_cb_diff}"
    print(f"  [Pre-2025-02-14 Zero-Drift Verified] p180_rows={len(pre_old)}, p1_diff={pre_p1_diff}, cb_diff={pre_cb_diff}", flush=True)
    return {"base": base, "p20": p20, "cal_5y": cal_5y, "tax_old": tax_old, "tax_new": tax_new, "t0": t0}


def _assemble_l4_5y(
    p20: pd.DataFrame, base: dict[str, Any], daily_idx: dict[str, Any],
    tax_old: dict[str, Any], tax_new: dict[str, Any],
    eng: ThreeWayThemeEngine, lut: ZsxqPitLookup, b2_l4: pd.DataFrame,
) -> pd.DataFrame:
    m_v11 = (
        p20["prev_is_zt"].eq(True) & (p20["prev_streak"] == 1) & (~p20["prev_is_yizi"].eq(True))
        & (p20["prev_amt_yi"] >= 1.0) & (~p20["prev_is_st"].eq(True)) & (p20["prev_listed_days"].fillna(0) > 10)
        & (~p20["is_yizi_open"].eq(True)) & (~p20["prev_zdjk_active"].eq(True))
        & (~p20["prev_halt_10d"].eq(True)) & (~p20["prev_reg_letter_10d"].eq(True)) & (~p20["reg_pre"].eq(True))
        & (~p20["prev_tox_90d"].eq(True)) & (~p20["tox_pre"].eq(True))
        & (p20["prev_mkt20_zt"].fillna(0) < 16) & p20["open_ret"].between(-0.10, -0.030)
    )
    l4 = p20.loc[m_v11].copy().reset_index(drop=True)
    l4["v11_score"] = pdl_u.compute_v11_factors_and_score(l4, base["sz399107"])["v11_score"].to_numpy()
    f1 = amf.attach_t1_price_and_sw2_features(l4[["dt", "c6"]])
    f2 = amf.attach_t1_w4b1_and_name_theme_features(l4[["dt", "c6"]], f1["sig_dt"])
    l4["b1_250"] = f1["b1_250"].to_numpy()
    l4["b2_clean"] = f2["b2_clean"].to_numpy()
    bl = set(json.loads((SIM / "data/zsxq_keyword_collision_blacklist.json").read_text())["codes"])
    l4 = l4[(~l4["b2_clean"]) & (~l4["c6"].isin(bl))].copy().reset_index(drop=True)
    l4 = _attach_exits_5y(l4, daily_idx, base["mkt_risk_5y"], base["stk_inst_5y"], need_v11=True, need_simp=False)
    for pfx, tx in [("old", tax_old), ("new", tax_new)]:
        l4 = _attach_kpl_and_w1(l4, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], pfx)
    l4 = _attach_zsxq_roles(l4, eng, lut, base["c1k_below_pit"])
    l4 = l4.merge(b2_l4[["dt", "c6", "score_uni"]].rename(columns={"score_uni": "b2_score_uni"}), on=["dt", "c6"], how="left")
    l4["base_score"] = 70.0 + (l4["v11_score"] - THR_L4) / SD_L4 * 10.0
    l4["b1_pen"] = np.minimum(8.0, 4.0 * l4["b1_250"].fillna(0.0))
    l4["old_p1_d"] = _p1_delta(l4["old_act5"].to_numpy(), l4["old_mon5"].to_numpy(), mult=0.5)
    l4["new_p1_d"] = _p1_delta(l4["new_act5"].to_numpy(), l4["new_mon5"].to_numpy(), mult=0.5)
    l4["old_score_uni"] = l4["base_score"] + l4["old_p1_d"] - l4["b1_pen"]
    l4["new_score_uni"] = l4["old_score_uni"] - l4["old_p1_d"] + l4["new_p1_d"]
    l4["ret_use"] = l4["v11_4b_ret_030"]
    l4["ed_use"] = l4["v11_4b_exit_date"]
    l4["tie_bps"] = l4["stk_amt_mkt_bps"].fillna(0.0)
    return l4


def _assemble_l2_5y(
    base: dict[str, Any], tax_old: dict[str, Any], tax_new: dict[str, Any],
    eng: ThreeWayThemeEngine, lut: ZsxqPitLookup, b2_l2: pd.DataFrame,
) -> pd.DataFrame:
    bw = pd.read_parquet(SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/pool_buwen_20cm.parquet")
    for pfx, tx in [("old", tax_old), ("new", tax_new)]:
        m_p = bw[["dt", "c6", "prev_amt_yi"]].merge(tx["p180_df"][["dt", "c6", "p1"]], on=["dt", "c6"], how="left")
        m_p["p1"] = m_p["p1"].fillna("").astype(str)
        rk = np.full(len(m_p), 99.0)
        hp = m_p["p1"] != ""
        rk[hp] = m_p.loc[hp].groupby(["dt", "p1"])["prev_amt_yi"].rank(ascending=False, method="min").to_numpy()
        bw[f"{pfx}_plate_amt_rk"] = rk
    hyg_p1 = (
        bw["prev_is_zt"].eq(True) & (~bw["prev_is_st"].eq(True)) & (bw["prev_listed_days"].fillna(0) > 20)
        & (~bw["is_yizi_open"].eq(True)) & (~bw["prev_zdjk_active"].eq(True))
        & (~bw["prev_halt_10d"].eq(True)) & (~bw["prev_reg_letter_10d"].eq(True)) & (~bw["reg_pre"].eq(True))
    )
    l2 = bw.loc[hyg_p1 & (bw["prev_lhb_inst_net_yi"].fillna(0.0) >= 0.8)].copy().reset_index(drop=True)
    l2["score_l2_orig"] = bs.compute_buwen_scores(l2)["total"]
    f4y = pb_u.build_fund4y_pit(l2[["dt", "c6"]], "2026-12-03")
    l2["fund4y_q_ge2"] = f4y["fund4y_q_ge2"].to_numpy()
    l2["pm4y_q_ge1"] = f4y["pm4y_q_ge1"].to_numpy()
    for pfx, tx in [("old", tax_old), ("new", tax_new)]:
        l2 = _attach_kpl_and_w1(l2, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], pfx)
        # Recompute full score_l2 under pfx taxonomy
        tmp = l2.copy()
        tmp["plate_prev_zt_cnt"] = l2[f"{pfx}_plate_prev_zt_cnt"]
        tmp["plate_amt_rank_20cm"] = l2[f"{pfx}_plate_amt_rk"]
        tmp["kpl_ind_money_confirm_5d"] = l2[f"{pfx}_w1_mon5"]
        tmp["kpl_flaky_ratio_5d"] = l2[f"{pfx}_w1_flk5"]
        tmp["kpl_spiral_break_flag"] = l2[f"{pfx}_w1_spb"]
        tmp["kpl_msg_20d_sum"] = l2[f"{pfx}_w1_msg20"]
        tmp["theme_us_corr_60d"] = l2[f"{pfx}_us_corr"]
        tmp["theme_csi_corr_20d"] = l2[f"{pfx}_csi_corr"]
        l2[f"score_l2_{pfx}_full"] = bs.compute_buwen_scores(tmp)["total"]
    l2 = _attach_zsxq_roles(l2, eng, lut, base["c1k_below_pit"])
    l2 = l2.merge(b2_l2[["dt", "c6", "score_uni"]].rename(columns={"score_uni": "b2_score_uni"}), on=["dt", "c6"], how="left")
    pm4, f4 = l2["pm4y_q_ge1"].to_numpy(float), l2["fund4y_q_ge2"].to_numpy(float)
    zr60, mp = l2["zsxq_rep_solid_60d"].fillna(0.0).to_numpy(float), l2["mcap_pct_20cm"].fillna(0.5).to_numpy(float)
    d_p3a = 2.5 * (0.7 * s7p.pwl(pm4, [0, 1, 2, 5, 10], [-0.8, -0.3, 0.8, 1.2, 1.4]) + 0.3 * s7p.pwl(f4, [0, 2, 6, 12], [-1.2, 0, 0.5, 0.8])) * s7p.pwl(zr60, [0, 3, 10], [0.4, 0.9, 1.2]) * (0.6 + 0.6 * mp)
    l2["d_p3a"] = d_p3a
    for pfx in ("old", "new"):
        l2[f"{pfx}_core_drag_uni"] = _l2_core_drag(l2[f"{pfx}_plate_prev_zt_cnt"].fillna(0).to_numpy(float), l2[f"{pfx}_plate_amt_rk"].to_numpy(float)) / SD_L2 * 10.0
        l2[f"{pfx}_d_p1"] = _p1_delta(l2[f"{pfx}_act5"].to_numpy(), l2[f"{pfx}_mon5"].to_numpy(), mult=1.0)
        l2[f"{pfx}_d_p2"] = _l2_p2(l2[f"{pfx}_c2p"].to_numpy(), l2[f"{pfx}_seal"].to_numpy())
    l2["old_score_uni"] = 70.0 + (l2["score_l2_orig"] - THR_L2) / SD_L2 * 10.0 + 0.5 + l2["old_d_p1"] + l2["old_d_p2"] + d_p3a
    l2["new_score_uni_struct"] = l2["old_score_uni"] - (l2["old_core_drag_uni"] + l2["old_d_p1"] + l2["old_d_p2"]) + (l2["new_core_drag_uni"] + l2["new_d_p1"] + l2["new_d_p2"])
    l2["new_score_uni_full"] = l2["old_score_uni"] + (l2["score_l2_new_full"] - l2["score_l2_old_full"]) / SD_L2 * 10.0 - (l2["old_d_p1"] + l2["old_d_p2"]) + (l2["new_d_p1"] + l2["new_d_p2"])
    l2["ret_use"] = l2["simp_ret_030"]
    l2["ed_use"] = l2["simp_exit_date"]
    l2["tie_bps"] = l2["stk_amt_mkt_bps"].fillna(0.0)
    return l2


def _assemble_l1_5y(
    p20: pd.DataFrame, base: dict[str, Any], daily_idx: dict[str, Any],
    tax_old: dict[str, Any], tax_new: dict[str, Any],
    eng: ThreeWayThemeEngine, lut: ZsxqPitLookup, b2_l1: pd.DataFrame,
) -> pd.DataFrame:
    p20_hyg = p20[p20["hygiene_std"].eq(True)].copy().reset_index(drop=True)
    old_pwl = _compute_l1_pwl_cols(p20_hyg, tax_old["p180_df"])
    new_pwl = _compute_l1_pwl_cols(p20_hyg, tax_new["p180_df"])
    u_m = (old_pwl["elig_a"] | old_pwl["elig_b"] | new_pwl["elig_b"]).to_numpy(bool)
    l1 = p20_hyg.loc[u_m].copy().reset_index(drop=True)
    for col in ("elig_a", "elig_b", "raw_a", "raw_b", "p_str_ex"):
        l1[f"old_{col}"] = old_pwl.loc[u_m, col].to_numpy()
        l1[f"new_{col}"] = new_pwl.loc[u_m, col].to_numpy()

    # Attach A2 features strictly >= 2025-02-13 from w2_prepared_data.pkl
    with open(SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/w2_prepared_data.pkl", "rb") as f:
        w2d = pickle.load(f)
    tbl, ev_df = w2d["tables"], w2d["ev_df"]
    l1 = l1.merge(tbl["stk_plate"][["dt", "c6", "sw2"]].drop_duplicates(["dt", "c6"]), on=["dt", "c6"], how="left")
    ev_cols = [c for c in ev_df.columns if c.startswith("ev_")]
    l1 = l1.merge(ev_df, on=["dt", "c6"], how="left")
    for c in ev_cols:
        l1[c] = l1[c].fillna(0.0).astype(np.float32)
    l1 = l1.merge(tbl["a2_macro"], on="dt", how="left")
    l1 = l1.merge(tbl["a2_sw2_state"], on=["dt", "sw2"], how="left")

    # Compute L1 score_l1 under BOTH Old and New KPL taxonomies (kmap_20d for W1 KPL_THEME TS)
    for pfx, tx in [("old", tax_old), ("new", tax_new)]:
        l1 = _attach_kpl_and_w1(l1, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], pfx)
        km20 = tx["kmap_20d"].rename(columns={"kpl_plate": f"{pfx}_kp20"})
        l1 = l1.merge(km20, on=["dt", "c6"], how="left")
        w1_sub = tx["w1_ts"][["dt", "industry", "solid_ewma_7d", "ind_money_confirm_5d", "flaky_ratio_5d", "spiral_break_flag"]].rename(
            columns={"industry": f"{pfx}_kp20", "solid_ewma_7d": f"{pfx}_k20_sol7", "ind_money_confirm_5d": f"{pfx}_k20_mon5",
                     "flaky_ratio_5d": f"{pfx}_k20_flk5", "spiral_break_flag": f"{pfx}_k20_spb"}
        ).drop_duplicates(["dt", f"{pfx}_kp20"])
        l1 = l1.merge(w1_sub, on=["dt", f"{pfx}_kp20"], how="left")

        tmp = l1.copy()
        tmp["pwl_elig_a"] = l1[f"{pfx}_elig_a"]
        tmp["pwl_elig_b"] = l1[f"{pfx}_elig_b"]
        tmp["pwl_raw_b"] = l1[f"{pfx}_raw_b"]
        tmp["kpl_solid_ewma_7d"] = l1[f"{pfx}_k20_sol7"]
        tmp["kpl_ind_money_confirm_5d"] = l1[f"{pfx}_k20_mon5"]
        tmp["kpl_flaky_ratio_5d"] = l1[f"{pfx}_k20_flk5"]
        tmp["kpl_spiral_break_flag"] = l1[f"{pfx}_k20_spb"]
        sc_no_a2 = score_20cm_continuous(tmp, use_kpl=True, use_a2=False)
        a2_adj = np.where((l1["dt"] >= "2025-02-13").to_numpy(bool), compute_a2_continuous_adj(tmp), 0.0)
        l1[f"{pfx}_score_l1"] = sc_no_a2 + a2_adj
        l1[f"{pfx}_d_p1"] = _p1_delta(l1[f"{pfx}_act5"].to_numpy(), l1[f"{pfx}_mon5"].to_numpy(), mult=1.0)
        l1[f"{pfx}_d_p2_siph"] = _l1_p2_siph(l1[f"{pfx}_yz09"].to_numpy())
        l1[f"{pfx}_score_uni"] = 70.0 + (l1[f"{pfx}_score_l1"] - THR_L1) / SD_L1 * 10.0 + l1[f"{pfx}_d_p1"] + l1[f"{pfx}_d_p2_siph"]

    l1 = _attach_exits_5y(l1, daily_idx, base["mkt_risk_5y"], base["stk_inst_5y"], need_v11=True, need_simp=True)
    l1["ret_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_ret_030"], l1["simp_ret_030"])
    l1["ed_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_exit_date"], l1["simp_exit_date"])
    l1["tie_bps"] = l1["stk_amt_mkt_bps"].fillna(0.0)
    l1 = _attach_zsxq_roles(l1, eng, lut, base["c1k_below_pit"])
    l1 = l1.merge(b2_l1[["dt", "c6", "score_l1", "score_uni"]].rename(columns={"score_l1": "b2_score_l1", "score_uni": "b2_score_uni"}), on=["dt", "c6"], how="left")
    return l1


def get_or_build_leg_dfs(force: bool = False) -> dict[str, Any]:
    if CACHE_PKL.exists() and not force:
        with open(CACHE_PKL, "rb") as f:
            return pickle.load(f)
    ctx = build_or_load_step7c_cache(force=True)
    base, p20, tax_old, tax_new = ctx["base"], ctx["p20"], ctx["tax_old"], ctx["tax_new"]
    daily_idx, adjc, all_dts = _load_daily_idx_and_adjc()
    eng, lut = ThreeWayThemeEngine(), ZsxqPitLookup()
    with open(SIM / "backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl", "rb") as f:
        b2 = pickle.load(f)["leg_feat_dfs"]

    l4 = _assemble_l4_5y(p20, base, daily_idx, tax_old, tax_new, eng, lut, b2["L4_V11_DeepOpen"])
    l2 = _assemble_l2_5y(base, tax_old, tax_new, eng, lut, b2["L2_Inst"])
    l1 = _assemble_l1_5y(p20, base, daily_idx, tax_old, tax_new, eng, lut, b2["L1_LowOpen"])

    # Verify 0% drift on < 2025-02-14 across ALL 3 legs
    for nm, df, oc, nc in [
        ("L4", l4, "old_score_uni", "new_score_uni"),
        ("L2_struct", l2, "old_score_uni", "new_score_uni_struct"),
        ("L2_full", l2, "old_score_uni", "new_score_uni_full"),
        ("L1", l1, "old_score_uni", "new_score_uni"),
    ]:
        sub_pre = df[df["dt"] < CUTOFF]
        d_pre = float(np.max(np.abs(sub_pre[oc].to_numpy(float) - sub_pre[nc].to_numpy(float)))) if len(sub_pre) else 0.0
        assert d_pre < 1e-12, f"Pre-2025-02-14 drift on {nm}: {d_pre}"
        print(f"  [Zero-Drift < {CUTOFF}] {nm:10s}: pre_n={len(sub_pre):5d}, max_abs_diff={d_pre:.2e}", flush=True)

    # Check alignment vs b2 on >= 2025-02-13
    for nm, df, oc in [("L4", l4, "old_score_uni"), ("L2", l2, "old_score_uni"), ("L1", l1, "old_score_uni")]:
        m = df[df["b2_score_uni"].notna()]
        diff = np.abs(m[oc].to_numpy(float) - m["b2_score_uni"].to_numpy(float))
        print(f"  [b2 alignment] {nm}: n={len(m)}, med_diff={np.median(diff):.4f}, max_diff={np.max(diff):.4f}, p95_diff={np.percentile(diff, 95):.4f}", flush=True)

    pack = {
        "l4": l4, "l2": l2, "l1": l1,
        "adjc": adjc, "all_dts": all_dts,
        "csi300": base["csi300"], "csi1000": base["csi1000"],
    }
    with open(CACHE_PKL, "wb") as f:
        pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step7c] Saved {CACHE_PKL.name} in {time.time() - ctx['t0']:.1f}s", flush=True)
    return pack


def _run_sim(
    df: pd.DataFrame, score_col: str, keep_mask: np.ndarray, leg: str,
    pack: dict[str, Any], epochs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    sub = df.loc[keep_mask & (df[score_col] >= 70.0) & df["ret_use"].notna()].copy()
    cands = pd.DataFrame({
        "dt": sub["dt"], "exit_dt": sub["ed_use"], "hhmm": 925, "c6": sub["c6"],
        "name": sub["name"], "ret_gross": (1.0 + sub["ret_use"].astype(float)) / (1.0 - 0.003) - 1.0,
        "score": sub[score_col].astype(float), "tie_bps": sub["tie_bps"].astype(float),
        "buy_ao": sub["adj_open"].astype(float), "leg": leg,
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    cands = cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

    out: dict[str, Any] = {}
    for ep, lo, hi in epochs:
        cal = [d for d in pack["all_dts"] if lo <= d <= hi]
        cs = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy()
        r30 = sl_u.simulate_unified_slots(cs, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=30.0, mode="fifo")
        r80 = sl_u.simulate_unified_slots(cs, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
        ew30 = sl_u.calc_daily_ew_stats(cs, fee_bps=30.0)
        out[ep] = {
            "n": r30["n"], "wr_pct": r30["wr_pct"], "avg_30_pct": r30["mean_pct"], "avg_80_pct": r80["mean_pct"],
            "ex3_30_pct": r30["ex3_pct"], "nav_30": r30["nav"], "nav_80": r80["nav"],
            "mdd_30_pct": r30["mdd_pct"], "mdd_80_pct": r80["mdd_pct"],
            "csi300_ex_pp": r30["csi300_excess_pp"], "ew30_n": ew30["n"], "ew30_mean": ew30["mean_pct"],
            "_picked": r30["picked_df"],
        }
    return out


def _trade_diff(base_pk: pd.DataFrame, var_pk: pd.DataFrame, df_meta: pd.DataFrame, leg: str) -> dict[str, Any]:
    b_map = {(r.dt, r.c6): r for r in (base_pk.itertuples(index=False) if not base_pk.empty else [])}
    v_map = {(r.dt, r.c6): r for r in (var_pk.itertuples(index=False) if not var_pk.empty else [])}
    b_by_dt = {r.dt: r for r in (base_pk.itertuples(index=False) if not base_pk.empty else [])}
    v_by_dt = {r.dt: r for r in (var_pk.itertuples(index=False) if not var_pk.empty else [])}
    meta_map = {(str(r.dt), str(r.c6)): (getattr(r, "old_kp_eff", ""), getattr(r, "new_kp_eff", "")) for r in df_meta.itertuples(index=False)}

    dropped, added, swapped = [], [], []
    all_dts = sorted(set(b_by_dt.keys()) | set(v_by_dt.keys()))
    for d in all_dts:
        rb, rv = b_by_dt.get(d), v_by_dt.get(d)
        if rb is not None and rv is not None and rb.c6 == rv.c6:
            continue
        if rb is not None and rv is not None:
            ob_p, nb_p = meta_map.get((d, rb.c6), ("", ""))
            ov_p, nv_p = meta_map.get((d, rv.c6), ("", ""))
            swapped.append({
                "dt": d, "old_c6": rb.c6, "old_name": rb.name, "old_ret_pct": round(rb.net_ret * 100, 2),
                "old_plate": f"{ob_p}->{nb_p}",
                "new_c6": rv.c6, "new_name": rv.name, "new_ret_pct": round(rv.net_ret * 100, 2),
                "new_plate": f"{ov_p}->{nv_p}",
                "delta_pp": round((rv.net_ret - rb.net_ret) * 100, 2),
            })
        elif rb is not None:
            ob_p, nb_p = meta_map.get((d, rb.c6), ("", ""))
            dropped.append({"dt": d, "c6": rb.c6, "name": rb.name, "ret_pct": round(rb.net_ret * 100, 2), "plate": f"{ob_p}->{nb_p}"})
        else:
            ov_p, nv_p = meta_map.get((d, rv.c6), ("", ""))
            added.append({"dt": d, "c6": rv.c6, "name": rv.name, "ret_pct": round(rv.net_ret * 100, 2), "plate": f"{ov_p}->{nv_p}"})
    return {
        "n_same": len(set(b_map.keys()) & set(v_map.keys())),
        "n_swapped": len(swapped), "n_dropped": len(dropped), "n_added": len(added),
        "swapped_avg_delta_pp": round(float(np.mean([x["delta_pp"] for x in swapped])), 2) if swapped else 0.0,
        "dropped_avg_pct": round(float(np.mean([x["ret_pct"] for x in dropped])), 2) if dropped else 0.0,
        "added_avg_pct": round(float(np.mean([x["ret_pct"] for x in added])), 2) if added else 0.0,
        "swapped": swapped, "dropped": dropped, "added": added,
    }


def _run_leg_suite(leg: str, df: pd.DataFrame, pack: dict[str, Any], epochs: list[tuple[str, str, str]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    df = df.copy()
    if leg == "L4_V11_DeepOpen":
        km_old = (~(df["c1k_below"] & df["old_ov"])).to_numpy(bool)
        km_ov60 = (~(df["c1k_below"] & (df["old_ov"] | (df["z_w_ov"] >= 0.60)))).to_numpy(bool)
        sig_roleA = (df["z_role"] == "A_MainResonance").to_numpy(bool)
        sc0, sc1 = df["old_score_uni"].to_numpy(float), df["new_score_uni"].to_numpy(float)
        specs = [
            ("M0_Old_Taxonomy", sc0, km_old),
            ("M0_Old_Plus_PureTiebreak", sc0 + np.where((sc0 >= 70.0) & sig_roleA, 4.0, 0.0), km_old),
            ("M1_New_Taxonomy_PureReplace", sc1, km_old),
            ("M1b_New_Tax_Ov60", sc1, km_ov60),
            ("M2_New_Taxonomy_Plus_PureTiebreak", sc1 + np.where((sc1 >= 70.0) & sig_roleA, 4.0, 0.0), km_old),
            ("M2b_New_Tax_StrictTiebreak", sc1 + np.where((sc1 >= 70.0) & sig_roleA, 100.0, 0.0), km_old),
            ("M3_New_Taxonomy_Plus_Bonus", sc1 + np.where(sig_roleA, 4.0, 0.0), km_old),
        ]
    elif leg == "L2_Inst":
        km = np.ones(len(df), dtype=bool)
        sig_pure55 = (df["z_w1"] >= 0.55).to_numpy(bool)
        sc0, sc1 = df["old_score_uni"].to_numpy(float), df["new_score_uni_struct"].to_numpy(float)
        sc1_full = df["new_score_uni_full"].to_numpy(float)
        specs = [
            ("M0_Old_Taxonomy", sc0, km),
            ("M0_Old_Plus_PureTiebreak", sc0 + np.where((sc0 >= 70.0) & sig_pure55, 4.0, 0.0), km),
            ("M1_New_Taxonomy_PureReplace", sc1, km),
            ("M1b_New_Tax_FullPlate", sc1_full, km),
            ("M2_New_Taxonomy_Plus_PureTiebreak", sc1 + np.where((sc1 >= 70.0) & sig_pure55, 4.0, 0.0), km),
            ("M2b_New_Tax_StrictTiebreak", sc1 + np.where((sc1 >= 70.0) & sig_pure55, 100.0, 0.0), km),
            ("M3_New_Taxonomy_Plus_Bonus", sc1 + np.where(sig_pure55, 4.0, 0.0), km),
        ]
    else:  # L1_LowOpen
        el_old = (df["old_elig_a"] | df["old_elig_b"]).to_numpy(bool)
        el_new = (df["new_elig_a"] | df["new_elig_b"]).to_numpy(bool)
        km_old = el_old & (~(df["c1k_below"] & df["old_ov"])).to_numpy(bool)
        km_new = el_new & (~(df["c1k_below"] & df["old_ov"])).to_numpy(bool)
        km_ov60 = el_new & (~(df["c1k_below"] & (df["old_ov"] | (df["z_w_ov"] >= 0.60)))).to_numpy(bool)
        sc0, sc1 = df["old_score_uni"].to_numpy(float), df["new_score_uni"].to_numpy(float)
        # M1c_New_Tax_StructOnly_NoW1: keep old W1_IND_PQ (lookup by new_kp_eff for p1, keep old kpl_pts in score_l1)
        w1_old_mon = {(str(r.dt), str(r.industry)): float(r.ind_money_confirm_5d or 0.0) for r in pd.read_parquet(SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet", columns=["dt", "layer", "industry", "ind_money_confirm_5d"]).query("layer == 'KPL_THEME'").itertuples(index=False)}
        new_mon5_origw1 = np.array([w1_old_mon.get((d, kp), 0.0) if kp else 0.0 for d, kp in zip(df["dt"], df["new_kp_eff"])], dtype=np.float64)
        tmp_s = df.copy()
        tmp_s["pwl_elig_a"], tmp_s["pwl_elig_b"], tmp_s["pwl_raw_b"] = df["new_elig_a"], df["new_elig_b"], df["new_raw_b"]
        tmp_s["kpl_solid_ewma_7d"], tmp_s["kpl_ind_money_confirm_5d"] = df["old_k20_sol7"], df["old_k20_mon5"]
        tmp_s["kpl_flaky_ratio_5d"], tmp_s["kpl_spiral_break_flag"] = df["old_k20_flk5"], df["old_k20_spb"]
        sc_no_w1 = score_20cm_continuous(tmp_s, use_kpl=True, use_a2=False) + np.where((df["dt"] >= "2025-02-13").to_numpy(bool), compute_a2_continuous_adj(tmp_s), 0.0)
        sc1_now1 = 70.0 + (sc_no_w1 - THR_L1) / SD_L1 * 10.0 + _p1_delta(df["new_act5"].to_numpy(), new_mon5_origw1, 1.0) + df["new_d_p2_siph"].to_numpy(float)
        yt3_new = df["new_yest_top3"].to_numpy(bool)
        yt3_old = df["old_yest_top3"].to_numpy(bool)
        specs = [
            ("M0_Old_Taxonomy", sc0, km_old),
            ("M0_Old_Plus_PureTiebreak", sc0 + np.where((sc0 >= 70.0) & yt3_old, 4.0, 0.0), km_old),
            ("M1_New_Taxonomy_PureReplace", sc1, km_new),
            ("M1c_New_Tax_StructOnly_NoW1", sc1_now1, km_new),
            ("M1b_New_Tax_Ov60", sc1, km_ov60),
            ("M2_New_Taxonomy_Plus_PureTiebreak", sc1 + np.where((sc1 >= 70.0) & yt3_new, 4.0, 0.0), km_new),
            ("M3_New_Taxonomy_Plus_Bonus", sc1 + np.where(yt3_new & (df["dt"].to_numpy() >= CUTOFF), 4.0, 0.0), km_new),
            ("M3_5Y_KPLTop3_Bonus", sc1 + np.where(yt3_new, 4.0, 0.0), km_new),
            ("M3b_New_Tax_OldKPLTop3_Bonus", sc1 + np.where(yt3_old & (df["dt"].to_numpy() >= CUTOFF), 4.0, 0.0), km_new),
        ]

    res_leg: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    base_pk_2y = base_pk_pre = None
    for vname, sc_arr, km in specs:
        df["__sc"] = sc_arr
        ev = _run_sim(df, "__sc", km, leg, pack, epochs)
        if vname == "M0_Old_Taxonomy":
            base_pk_2y = ev["LAST_2Y"]["_picked"]
            base_pk_pre = ev["PRE_21_25"]["_picked"]
        diff_2y = _trade_diff(base_pk_2y, ev["LAST_2Y"]["_picked"], df, leg)
        diff_pre = _trade_diff(base_pk_pre, ev["PRE_21_25"]["_picked"], df, leg)
        if vname != "M3_5Y_KPLTop3_Bonus":
            assert diff_pre["n_swapped"] == 0 and diff_pre["n_dropped"] == 0 and diff_pre["n_added"] == 0, f"Pre-2025 trade drift in {leg} {vname}: {diff_pre}"
        clean_ep = {ep: {k: v for k, v in d.items() if k != "_picked"} for ep, d in ev.items()}
        res_leg[vname] = {"epochs": clean_ep, "diff_2y": diff_2y, "pre_drift_trades": 0}
        row = {"leg": leg, "variant": vname, "diff_same": diff_2y["n_same"], "diff_swp": diff_2y["n_swapped"], "diff_drop": diff_2y["n_dropped"], "diff_add": diff_2y["n_added"]}
        for ep in ("FULL_5Y", "LAST_2Y", "DEV_2025", "OOS_2026"):
            e = clean_ep[ep]
            row[f"{ep}_n"] = e["n"]
            row[f"{ep}_wr"] = e["wr_pct"]
            row[f"{ep}_avg30"] = e["avg_30_pct"]
            row[f"{ep}_avg80"] = e["avg_80_pct"]
            row[f"{ep}_nav30"] = e["nav_30"]
            row[f"{ep}_nav80"] = e["nav_80"]
            row[f"{ep}_mdd30"] = e["mdd_30_pct"]
        csv_rows.append(row)
    return res_leg, csv_rows


def main() -> None:
    t0 = time.time()
    pack = get_or_build_leg_dfs(force=False)
    epochs = [
        ("FULL_5Y", "2021-01-04", "2026-12-03"),
        ("PRE_21_25", "2021-01-04", "2025-02-13"),
        ("LAST_2Y", "2025-02-14", "2026-12-03"),
        ("DEV_2025", "2025-02-14", "2025-12-31"),
        ("OOS_2026", "2026-01-01", "2026-12-03"),
    ]
    all_res: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for leg, key in [("L4_V11_DeepOpen", "l4"), ("L2_Inst", "l2"), ("L1_LowOpen", "l1")]:
        res_leg, rows_leg = _run_leg_suite(leg, pack[key], pack, epochs)
        all_res[leg] = res_leg
        all_rows.extend(rows_leg)

    # Merged 3-leg 20cm single-slot (live fast_20cm_ranglu_today selector: score_uni DESC, tie_bps DESC)
    l4, l2, l1 = pack["l4"], pack["l2"], pack["l1"]
    km4 = (~(l4["c1k_below"] & l4["old_ov"])).to_numpy(bool)
    km2 = np.ones(len(l2), bool)
    km1_old = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"] & l1["old_ov"])).to_numpy(bool)
    km1_new = (l1["new_elig_a"] | l1["new_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"] & l1["old_ov"])).to_numpy(bool)
    m_specs = [
        ("M0_Old_Taxonomy", l4["old_score_uni"], l2["old_score_uni"], l1["old_score_uni"], km1_old),
        ("M0_Old_Plus_PureTiebreak", l4["old_score_uni"] + np.where((l4["old_score_uni"] >= 70) & (l4["z_role"] == "A_MainResonance"), 4.0, 0.0),
         l2["old_score_uni"] + np.where((l2["old_score_uni"] >= 70) & (l2["z_w1"] >= 0.55), 4.0, 0.0),
         l1["old_score_uni"] + np.where((l1["old_score_uni"] >= 70) & l1["old_yest_top3"].to_numpy(bool), 4.0, 0.0), km1_old),
        ("M1_New_Taxonomy_PureReplace", l4["new_score_uni"], l2["new_score_uni_struct"], l1["new_score_uni"], km1_new),
        ("M2_New_Taxonomy_Plus_PureTiebreak", l4["new_score_uni"] + np.where((l4["new_score_uni"] >= 70) & (l4["z_role"] == "A_MainResonance"), 4.0, 0.0),
         l2["new_score_uni_struct"] + np.where((l2["new_score_uni_struct"] >= 70) & (l2["z_w1"] >= 0.55), 4.0, 0.0),
         l1["new_score_uni"] + np.where((l1["new_score_uni"] >= 70) & l1["new_yest_top3"].to_numpy(bool), 4.0, 0.0), km1_new),
        ("M3_New_Taxonomy_Plus_Bonus", l4["new_score_uni"] + np.where(l4["z_role"] == "A_MainResonance", 4.0, 0.0),
         l2["new_score_uni_struct"] + np.where(l2["z_w1"] >= 0.55, 4.0, 0.0),
         l1["new_score_uni"] + np.where(l1["new_yest_top3"].to_numpy(bool) & (l1["dt"].to_numpy() >= CUTOFF), 4.0, 0.0), km1_new),
    ]
    merged_res, base_m = {}, None
    for vname, s4, s2, s1, km1_u in m_specs:
        dfs = [(l4.loc[km4 & (s4 >= 70) & l4["ret_use"].notna()], s4, "L4"),
               (l2.loc[km2 & (s2 >= 70) & l2["ret_use"].notna()], s2, "L2"),
               (l1.loc[km1_u & (s1 >= 70) & l1["ret_use"].notna()], s1, "L1")]
        uni = pd.concat([pd.DataFrame({"dt": dx["dt"], "exit_dt": dx["ed_use"], "hhmm": 925, "c6": dx["c6"], "name": dx["name"], "ret_gross": (1 + dx["ret_use"]) / 0.997 - 1, "score": sc_x.loc[dx.index], "tie_bps": dx["tie_bps"], "buy_ao": dx["adj_open"], "leg": lg}) for dx, sc_x, lg in dfs], ignore_index=True)
        uni = uni.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False]).drop_duplicates(["dt", "c6"])
        ev = _run_sim(uni.assign(ret_use=(1 + uni["ret_gross"]) * 0.997 - 1, ed_use=uni["exit_dt"], adj_open=uni["buy_ao"]), "score", np.ones(len(uni), bool), "MERGED_3LEG", pack, epochs)
        if base_m is None:
            base_m = ev["LAST_2Y"]["_picked"]
        d2y = _trade_diff(base_m, ev["LAST_2Y"]["_picked"], l4, "MERGED")
        clean_ep = {ep: {k: v for k, v in d.items() if k != "_picked"} for ep, d in ev.items()}
        merged_res[vname] = {"epochs": clean_ep, "diff_2y": {"n_same": d2y["n_same"], "n_swapped": d2y["n_swapped"], "n_dropped": d2y["n_dropped"], "n_added": d2y["n_added"]}}
        row = {"leg": "MERGED_3LEG_20CM", "variant": vname, "diff_same": d2y["n_same"], "diff_swp": d2y["n_swapped"], "diff_drop": d2y["n_dropped"], "diff_add": d2y["n_added"]}
        for ep in ("FULL_5Y", "LAST_2Y", "DEV_2025", "OOS_2026"):
            for fk, ck in [("n", "n"), ("wr_pct", "wr"), ("avg_30_pct", "avg30"), ("avg_80_pct", "avg80"), ("nav_30", "nav30"), ("nav_80", "nav80"), ("mdd_30_pct", "mdd30")]:
                row[f"{ep}_{ck}"] = clean_ep[ep][fk]
        all_rows.append(row)
    all_res["MERGED_3LEG_20CM"] = merged_res

    pd.DataFrame(all_rows).to_csv(AUDIT_DIR / "step7c_20cm_replace_summary.csv", index=False)
    (AUDIT_DIR / "step7c_20cm_replace_results.json").write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== STEP 7C 20CM 1-FOR-1 TAXONOMY REPLACEMENT SUMMARY ({time.time()-t0:.1f}s) ===")
    for r in all_rows:
        print(
            f"{r['leg']:15s} | {r['variant']:34s} | "
            f"5Y:{r['FULL_5Y_n']:3d}t WR{r['FULL_5Y_wr']:4.1f}% avg{r['FULL_5Y_avg30']:+5.2f}% 30b={r['FULL_5Y_nav30']:6.2f}x 80b={r['FULL_5Y_nav80']:6.2f}x | "
            f"2Y:{r['LAST_2Y_n']:2d}t WR{r['LAST_2Y_wr']:4.1f}% avg{r['LAST_2Y_avg30']:+5.2f}% 30b={r['LAST_2Y_nav30']:5.2f}x 80b={r['LAST_2Y_nav80']:5.2f}x | "
            f"25:{r['DEV_2025_nav80']:4.2f}x 26:{r['OOS_2026_nav80']:4.2f}x | diff(swp={r['diff_swp']},drp={r['diff_drop']},add={r['diff_add']})"
        )


if __name__ == "__main__":
    main()
