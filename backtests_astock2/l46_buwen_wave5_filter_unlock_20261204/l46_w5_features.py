#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w5_features.py — Strictly PIT (<= sig_date, <= cutoff) Wave 5 feature builder."""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd

from l46_w5_common import (
    B1_SPEC, DATA_DIR, _load_full_fund_crowding, _load_top50_active_pm_pit,
    prepare_w10_features, pwl, score_l41_scheme,
)
from l46_w5_notices import load_pit_notice_flags
from l46_w5_us_reb import load_us_short_cover_series


def build_wave5_features(
    b: dict[str, Any], w2: dict[str, Any], w3: dict[str, Any], w4b: dict[str, Any], cutoff: str,
) -> dict[str, Any]:
    """Build strictly causal <= cutoff features for Modules 5A, 5B, 5C."""
    t0 = time.time()
    df, px = b["df"], b["px"]
    T = int(px["T"])
    cal = px["dates"]
    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)

    df_nt = df.copy()
    df_nt["tox_90d_t1_0925"] = 0
    feat_nt = prepare_w10_features(df_nt, px)
    sc_nt, hd_nt, br_nt, rc_nt, tr_nt = score_l41_scheme(feat_nt, b["extras"], B1_SPEC)

    thm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "chain"])
    thm["c6"] = thm["code6"].astype(str).str.zfill(6)
    c6_chain = dict(zip(thm["c6"], thm["chain"]))
    is_overseas = np.array([c6_chain.get(c, "") == "海外链" for c in c6_all], dtype=bool)

    m_work = (b["sc0"] >= 75.0) | (sc_nt >= 75.0) | (is_overseas & (df["ret"].to_numpy() >= 0.025))
    work_idx = np.flatnonzero(m_work)
    target_c6 = set(c6_all[work_idx])

    full_fc, full_hp = _load_full_fund_crowding(ds_all, c6_all, work_idx, target_c6, cutoff)
    pm_d = _load_top50_active_pm_pit(ds_all, c6_all, work_idx, target_c6, cutoff)

    br_df = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code"], filters=[("publish_date", "<=", cutoff)])
    br_df["c6"] = br_df["code"].astype(str).str[:6].str.zfill(6)
    br_df = br_df[br_df["c6"].isin(target_c6)]
    br_map = {c: np.sort(pd.to_datetime(g["publish_date"]).to_numpy()) for c, g in br_df.groupby("c6", sort=False)}
    brk_180 = np.zeros(len(df), dtype=np.int32)
    ds_dt = pd.to_datetime(ds_all)
    for i in work_idx:
        arr = br_map.get(c6_all[i])
        if arr is not None:
            d1 = np.datetime64(ds_dt[i])
            brk_180[i] = int(np.searchsorted(arr, d1, side="left") - np.searchsorted(arr, d1 - np.timedelta64(180, "D"), side="left"))

    fc_df = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "float_mv_yi", "amt_yi"], filters=[("date", "<=", cutoff)])
    fc_df = fc_df[fc_df["code6"].isin(target_c6)].drop_duplicates(["date", "code6"])
    m_fc = pd.DataFrame({"date": ds_all[work_idx], "code6": c6_all[work_idx]}).merge(fc_df, on=["date", "code6"], how="left")
    fmv = np.full(len(df), 50.0, dtype=np.float32)
    amt_yi = np.full(len(df), 5.0, dtype=np.float32)
    fmv[work_idx] = pd.to_numeric(m_fc["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float32)
    amt_yi[work_idx] = pd.to_numeric(m_fc["amt_yi"], errors="coerce").fillna(5.0).to_numpy(np.float32)

    w4b_ext = dict(w4b)
    w4b_ext["full_fc"] = full_fc
    w4b_ext["full_hp"] = full_hp
    w4b_ext.update(pm_d)
    pm_nhr = (pm_d["pm1_nh"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    pm_cr = (pm_d["pm1_cnt"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    act_pure = np.clip(0.60 * np.clip(pm_nhr / 0.40, 0.0, 1.0) + 0.40 * np.clip(pm_cr / 0.55, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    act_sizable = (act_pure * np.clip((fmv - 60.0) / 100.0, 0.0, 1.0) * np.clip((w4b["rt20"] - 1.8) / 2.2, 0.0, 1.0)).astype(np.float32)
    w4b_ext["pm_nhr"] = pm_nhr; w4b_ext["pm_cr"] = pm_cr
    w4b_ext["act_pure"] = act_pure; w4b_ext["act_sizable"] = act_sizable
    w4b_ext["fmv"] = fmv; w4b_ext["amt_yi"] = amt_yi

    nf = load_pit_notice_flags(cal, work_idx, target_c6, c6_all, ti_all, cutoff)
    us_sc = load_us_short_cover_series(cal, cutoff)

    def _df(col: str, default: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    ret_a, r5_a, r20_a, r60_a = _df("ret"), _df("ret_5d"), _df("ret_20d"), _df("ret_60d")
    dd20_a, abps_a, avm20_a = _df("dd_from_20d_high"), _df("stk_amt_mkt_bps"), _df("stk_amt_vs_ma20", 1.0)
    t4_a, sw_r20_a, dma20_a = _df("t2_dual_t4", 40.0), _df("sw2_r20"), _df("dist_ma20")
    ov_surge = is_overseas & (ret_a >= 0.04) & (abps_a >= 6.0)
    ov_day_cnt = np.zeros(T, dtype=np.int32)
    for t_v, m_v in zip(ti_all, ov_surge):
        if m_v:
            ov_day_cnt[t_v] += 1

    # Negative control PB wide dma20 (0.20..0.30)
    lasa_a, fc_a = _df("lhb_lasa_buy_pct"), _df("fund_cnt")
    safe_a = (_df("buyable_t1o") == 1) & (_df("tox_90d_t1_0925") == 0) & (_df("reg_risk_10d") == 0) & (_df("is_yizi") == 0) & ((lasa_a <= 16.0) | ((abps_a >= 6.0) & (fc_a >= 20.0) & (lasa_a <= 48.0)))
    pb_wide_m = (
        (b["sc0"] < 95.0) & (_df("in_w8") == 1) & safe_a & (abps_a >= 4.2) & (_df("ma20_gt_ma60") == 1)
        & (_df("intra_sw2_rk_r20", 0.5) >= 0.88) & (_df("hr30_t", 1.0) >= 1.50) & (r60_a >= 0.45) & (r20_a >= 0.08)
        & (sw_r20_a >= 0.025) & (ret_a <= 0.045) & (ret_a >= -0.05) & (_df("is_zt") == 0)
        & (dma20_a > 0.20) & (dma20_a <= 0.30) & (avm20_a >= 0.45) & (avm20_a <= 1.15) & (_df("real_turn") <= 24.0) & (fc_a >= 5.0)
    )
    demine = pwl(lasa_a, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26]) + pwl(_df("lhb_lasa_5d_max"), [0, 12, 22, 35], [0, 0, -3, -8]) + _df("climax_mine") * -9.0 + _df("t2_any_brk") * -3.5 + pwl(_df("pol_crack_5d"), [0, 1, 3], [0, -3, -7])
    inst_b = pwl(_df("stk_lhb_inst_to_amt"), [0, 0.02, 0.06, 0.12], [0, 4, 9, 14]) + pwl(_df("stk_lhb_inst_10d_to_amt20"), [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])
    sc_pb_wide = np.where(
        pb_wide_m,
        pwl(abps_a, [4.2, 9, 18, 30], [8, 16, 14, 6]) + pwl(avm20_a, [0.45, 0.72, 1.0, 1.15], [18, 14, 6, 0])
        + pwl(sw_r20_a, [0.025, 0.10, 0.22], [6, 15, 20]) + pwl(_df("real_turn"), [3, 10, 18, 24], [8, 4, -4, -10])
        + pwl(-dd20_a, [0.05, 0.14, 0.24], [8, 15, 18]) + pwl(_df("t2_bsub_ext_zt_sh"), [0, 0.04, 0.10], [0, 8, 14])
        + pwl(t4_a, [15, 40, 60, 80], [-10, 2, 10, 16]) + _df("is_20cm") * 16.0 + inst_b * 0.5 + demine - 12.0,
        -1e9,
    ).astype(np.float32)

    print(f"[Wave5Features] Built strictly PIT 5A/5B/5C features in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        "T": T, "ti": ti_all, "w4b_ext": w4b_ext, "feat_nt": feat_nt,
        "sc_nt": sc_nt, "hd_nt": hd_nt, "br_nt": br_nt, "rc_nt": rc_nt, "tr_nt": tr_nt,
        "tox_raw": _df("tox_90d_t1_0925") == 1, **nf, "brk_180": brk_180,
        "is_overseas": is_overseas, "ov_day_cnt": ov_day_cnt[ti_all], "us_sc": us_sc,
        "clean_base": (_df("in_w8") == 1) & (_df("buyable_t1o") == 1) & (_df("reg_risk_10d") == 0) & (_df("is_yizi") == 0) & (_df("is_zt") == 0),
        "ret": ret_a, "r5": r5_a, "r20": r20_a, "dd20": dd20_a, "abps": abps_a, "avm20": avm20_a,
        "t4": t4_a, "sw_r20": sw_r20_a, "sc_pb_wide": sc_pb_wide,
    }
