#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_q32_helpers.py — 5Y L2 live scorer & pre-B2 L4 reconstruction for Q3.2."""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent
W2B_DIR = MAR / "wave2b_20cm_ablation_merge"
S7C_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
SL_DIR = SIM / "backtests_astock/rd_s42_seesaw_lead_forward_audit_20261208"
PWL_DIR = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
AST2_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"
BW_DIR = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"

for _p in (CUR, W2B_DIR, S7C_DIR, SL_DIR, PWL_DIR, U31_DIR, AST2_DIR, BW_DIR, W1C_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _buwen_scorer as bs  # noqa: E402
import _seesaw_lead_pit as slp  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _audit_m_features as amf  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _w2b_lib as w2b  # noqa: E402
import h6_mainline_height_and_guba_surge as h6m  # noqa: E402

SD_L2, THR_L2 = 5.979453827899261, 4.5
SD_L4, THR_L4 = 6.324420882616706, 76.0
RE_AGRI_SEED = re.compile(r"(?:农|种)")
RE_AGRI_ALL = re.compile(r"(?:农|种|牧)")


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def attach_l2_seesaw_5y(l2: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly T-1 prev_quad1 and t1_sec_leaders onto 5Y L2 dataframe."""
    with open(SL_DIR / "_cache/pit_factors.pkl", "rb") as f:
        pf = pickle.load(f)
    prev_map = pf["prev_map"]
    sw2_map = pf["sw2_map"]
    pan_df = pf["pan_cols"]
    sw_lu = pf["sw_lu"]
    dts = l2["dt"].astype(str).str[:10].tolist()
    c6s = l2["c6"].astype(str).str.zfill(6).tolist()
    q1 = np.zeros(len(dts), dtype=np.int8)
    slead = np.full(len(dts), -1, dtype=np.int32)
    for i, (dt_s, c6) in enumerate(zip(dts, c6s)):
        sd = prev_map.get(dt_s)
        if not sd:
            continue
        if sd in pan_df.index:
            q1[i] = int(pan_df.at[sd, "quad1"])
        w = sw2_map.get(c6, "")
        rec = sw_lu.get((sd, w))
        if rec is not None:
            slead[i] = int(rec[0])
    out = l2.copy()
    out["prev_quad1"] = q1
    out["t1_sec_leaders"] = slead
    return out


def compute_l2_live_5y(
    l2: pd.DataFrame,
    w_us_bear: float = 6.0,
    min_bsev: float = 0.0,
    use_seesaw: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact live score_l2_inst 5Y score_uni (pre-C2 yield), bear_sev, and km2_c2."""
    smh_ma = l2["smh_vs_ma20"].fillna(0.0).to_numpy(float)
    smh_dd = l2["smh_dd20"].fillna(0.0).to_numpy(float)
    qqq_ma = l2["qqq_vs_ma20"].fillna(0.0).to_numpy(float)
    bsev = pwl(smh_ma, [-0.09, -0.025, 0.0], [1.0, 0.5, 0.0]) * pwl(smh_dd, [-0.15, -0.06, -0.02], [1.0, 0.5, 0.0]) * np.where(qqq_ma < 0.005, 1.0, 0.5)
    sc_a = -w_us_bear * np.where(bsev >= min_bsev, bsev, 0.0)

    has_z = (l2["dt"].astype(str).str[:10] >= "2025-02-13").to_numpy(bool)
    k_mon = l2["old_w1_mon5"].fillna(0.0).to_numpy(float)
    k_spb = l2["old_w1_spb"].eq(True).to_numpy(bool)
    k_msg20 = l2["old_w1_msg20"].fillna(0.0).to_numpy(float)
    op = l2["open_ret"].fillna(0.0).to_numpy(float)
    sc_b = np.where(has_z & l2["old_w1_mon5"].notna().to_numpy(bool), 5.0 * pwl(k_mon, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85]) - np.where(k_spb, 2.0, 0.0), 0.0)
    sc_b -= np.where(has_z & (k_msg20 <= 1.0) & (op > 0.01), 2.0, 0.0)

    mp = l2["mcap_pct_20cm"].fillna(0.5).to_numpy(float)
    sc_c = -3.5 * pwl(mp, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0]) + pwl(op, [-0.06, -0.02, 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5])

    zt60 = l2["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    w250 = l2["prev_max_wave_250d"].fillna(0.0).to_numpy(float)
    pzt = l2["old_plate_prev_zt_cnt"].fillna(0.0).to_numpy(float)
    ark = l2["old_plate_amt_rk"].fillna(99.0).to_numpy(float)
    rk_wt = np.where(ark == 1, 1.0, np.where(ark == 2, 0.4, 0.0))
    inst = l2["prev_lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
    zr60 = l2["zsxq_rep_solid_60d"].fillna(0.0).to_numpy(float)
    sc_d = (
        2.5 * (0.6 * pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0]) + 0.4 * pwl(w250, [0.15, 0.45, 1.0], [0.0, 0.5, 1.0]))
        + 3.0 * pwl(pzt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * rk_wt
        + 2.0 * pwl(inst, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0])
        + np.where(has_z, 3.5 * pwl(zr60, [0.0, 3.0, 10.0], [0.0, 0.5, 1.0]) * pwl(mp, [0.0, 0.25, 0.60, 0.90], [0.0, 0.5, 1.0, 1.1]), 0.0)
    )
    sc_l2 = sc_a + sc_b + sc_c + sc_d
    sc_uni = 70.0 + (sc_l2 - THR_L2) / SD_L2 * 10.0 + 0.5 + l2["old_d_p1"].fillna(0.0).to_numpy(float) + l2["old_d_p2"].fillna(0.0).to_numpy(float) + l2["d_p3a"].fillna(0.0).to_numpy(float)
    if use_seesaw:
        sc_uni += np.where(l2["prev_quad1"].to_numpy(int) == 1, 6.0, 0.0) - np.where(l2["t1_sec_leaders"].to_numpy(int) == 0, 6.0, 0.0)
    km2 = l2["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0
    return sc_uni, bsev, km2


def apply_l2_c2_yield(l2: pd.DataFrame, sc: np.ndarray) -> np.ndarray:
    hn = l2["hn_chg_pct"].fillna(0.0).to_numpy(float)
    br = l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    return np.where((hn >= 10.0) | (br >= 2.0), np.where(sc >= 70.0, np.maximum(70.01, sc - 5.0), sc - 5.0), sc)


def rebuild_l4_pre_b2_5y(w2b_pack: dict[str, Any], assets: dict[str, Any]) -> pd.DataFrame:
    """Rebuild all 800 pre-B2/pre-BL 5Y L4 candidates from panel20_enriched.parquet with 100% parity."""
    cols = [
        "dt", "c6", "name", "open_ret", "adj_open", "adj_c", "prev_dt", "prev_ret_3d",
        "prev_real_free_mcap_yi", "prev_zt_cnt_60d", "prev_seal_ratio", "prev_lhb_inst_net_yi",
        "prev_is_zt", "prev_streak", "prev_is_yizi", "prev_amt_yi", "prev_is_st", "prev_listed_days",
        "is_yizi_open", "prev_zdjk_active", "prev_halt_10d", "prev_reg_letter_10d", "reg_pre",
        "prev_tox_90d", "tox_pre", "prev_mkt20_zt", "prev_mkt10_zt", "mkt20_yz0925",
        "stk_amt_mkt_bps", "d10_plate", "cli_plate",
    ]
    p20 = pd.read_parquet(PWL_DIR / "_cache/panel20_enriched.parquet", columns=cols)
    m_v11 = (
        p20["prev_is_zt"].eq(True) & (p20["prev_streak"] == 1) & (~p20["prev_is_yizi"].eq(True))
        & (p20["prev_amt_yi"] >= 1.0) & (~p20["prev_is_st"].eq(True)) & (p20["prev_listed_days"].fillna(0) > 10)
        & (~p20["is_yizi_open"].eq(True)) & (~p20["prev_zdjk_active"].eq(True))
        & (~p20["prev_halt_10d"].eq(True)) & (~p20["prev_reg_letter_10d"].eq(True)) & (~p20["reg_pre"].eq(True))
        & (~p20["prev_tox_90d"].eq(True)) & (~p20["tox_pre"].eq(True))
        & (p20["prev_mkt20_zt"].fillna(0) < 16) & p20["open_ret"].between(-0.10, -0.030)
    )
    l4_all = p20.loc[m_v11].copy().reset_index(drop=True)
    l4_all["dt"] = l4_all["dt"].astype(str).str[:10]
    l4_all["c6"] = l4_all["c6"].astype(str).str.zfill(6)
    _, _, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    l4_all["v11_score"] = pdl_u.compute_v11_factors_and_score(l4_all, sz399107)["v11_score"].to_numpy()
    f1 = amf.attach_t1_price_and_sw2_features(l4_all[["dt", "c6"]])
    f2 = amf.attach_t1_w4b1_and_name_theme_features(l4_all[["dt", "c6"]], f1["sig_dt"])
    l4_all["sig_date"] = f1["sig_dt"].to_numpy()
    l4_all["b1_250"] = f1["b1_250"].to_numpy()
    l4_all["b1_pen"] = np.minimum(8.0, 4.0 * l4_all["b1_250"].fillna(0.0))
    l4_all["b2_trad"] = f2["b2_trad"].to_numpy(bool)
    l4_all["b2_biosm"] = f2["b2_biosm"].to_numpy(bool)
    l4_all["b2_clean"] = f2["b2_clean"].to_numpy(bool)
    l4_all["full_fc"] = f2["full_fc"].to_numpy(float)
    cnm = l4_all["name"].astype(str).str.replace(r"^(?:XD|XR|DR|\*?ST|S|\s)", "", regex=True)
    l4_all["is_agri_seed"] = cnm.str.contains(RE_AGRI_SEED).to_numpy(bool)
    l4_all["is_agri_all"] = cnm.str.contains(RE_AGRI_ALL).to_numpy(bool)
    bl = set(json.loads((SIM / "data/zsxq_keyword_collision_blacklist.json").read_text())["codes"])
    l4_all["in_bl"] = l4_all["c6"].isin(bl)

    # Merge exact existing fields from w2b["l4"] for the 771 matched rows, fill the 29 B2/BL rows cleanly
    ref = w2b_pack["l4"][["dt", "c6", "old_p1_d", "old_score_uni", "c1k_below", "old_ov", "ret_use", "ed_use",
                          "ex_v11_r80", "ex_v11_r30", "ex_v11_ed", "sw2", "sw2_max_stk", "ord_trig_today",
                          "space_10d100_t1", "space_30d200_t1", "reg_letter_10d", "zdjk_active", "mkt_ice_3d_max"]].copy()
    m = l4_all.merge(ref, on=["dt", "c6"], how="left")
    miss_idx = m[m["old_score_uni"].isna()].index.tolist()
    if miss_idx:
        # Compute missing old_p1_d, c1k_below, old_ov, exits, and H6a sw2_max_stk on the 29 rows
        c1k_pts = sorted((str(k)[:10], float(v)) for k, v in json.loads((SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json").read_text()).items())
        c1k_b = {c1k_pts[i][0]: (c1k_pts[i][1] < sum(x[1] for x in c1k_pts[i - 19 : i + 1]) / 20.0) for i in range(19, len(c1k_pts))}
        tm = pd.read_parquet(SIM / "data/local_stock_theme_master.parquet", columns=["code6", "chain", "primary_theme"])
        m_ov = tm["chain"].astype(str).str.contains("海外", na=False) | tm["primary_theme"].astype(str).str.contains("海外", na=False)
        old_ov_set = set(tm.loc[m_ov, "code6"].astype(str).str.zfill(6))
        # Load KPL plate active_5d & W1 mon5 strictly for miss sig_dates
        w1 = pd.read_parquet(SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet", columns=["dt", "layer", "industry", "ind_money_confirm_5d"])
        w1 = w1[w1["layer"] == "KPL_THEME"]
        mon5_m = {(str(r.dt)[:10], str(r.industry)): float(r.ind_money_confirm_5d or 0.0) for r in w1.itertuples(index=False)}
        daily_idx = pickle.load(open(w2b.PB20_DIR / "_cache/daily_idx20_full.pkl", "rb"))
        kpl_cnt = {}
        kpl_dts = set()
        with open(SIM / "data/kpl_plates_2018_2026_merged.jsonl", encoding="utf-8") as f:
            for ln in f:
                obj = json.loads(ln)
                ds = str(obj.get("date", ""))[:10]
                kpl_dts.add(ds)
                for p in obj.get("plates", []):
                    pn = str(p.get("plate") or "").strip()
                    if pn:
                        kpl_cnt[(ds, pn)] = max(kpl_cnt.get((ds, pn), 0), len(p.get("stocks", [])))
        kcal = sorted(kpl_dts)
        kd2i = {d: i for i, d in enumerate(kcal)}
        miss_pairs = m.loc[miss_idx, ["sig_date", "c6"]].rename(columns={"c6": "code6"})
        h6_m = h6m.attach_h6a_sector_height(miss_pairs, w2b_pack["all_dts"])
        h6_lu = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): (str(r.sw2), float(r.sw2_max_stk)) for r in h6_m.itertuples(index=False)}
        mr, si = assets["mkt_risk_full"], assets["stk_inst_full"]
        for ii in miss_idx:
            dt_s, sd_s, c6 = str(m.at[ii, "dt"]), str(m.at[ii, "sig_date"]), str(m.at[ii, "c6"])
            kp = str(m.at[ii, "d10_plate"] or "").split(",")[0].strip()
            act5 = 0.0
            if kp and sd_s in kd2i:
                j = kd2i[sd_s]
                act5 = float(sum(1 for d_k in kcal[max(0, j - 4) : j + 1] if kpl_cnt.get((d_k, kp), 0) > 0))
            m5 = mon5_m.get((sd_s, kp), 0.0) if dt_s >= "2025-02-13" else 0.0
            p1_d = 1.1 * (0.65 * float(pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0])) + 0.35 * float(pwl(m5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0])))
            m.at[ii, "old_p1_d"] = p1_d
            m.at[ii, "old_score_uni"] = 70.0 + (float(m.at[ii, "v11_score"]) - THR_L4) / SD_L4 * 10.0 + p1_d - float(m.at[ii, "b1_pen"])
            m.at[ii, "c1k_below"] = bool(c1k_b.get(sd_s, False))
            m.at[ii, "old_ov"] = bool(c6 in old_ov_set)
            ed_v, r30_v = pdl_u.sim_v11_4branch_exit(daily_idx.get(c6), dt_s, mr, si, c6, fee=0.0030, tp_buf=0.0030)
            r80_v = (1.0 + r30_v) / 0.997 * 0.992 - 1.0 if np.isfinite(r30_v) else np.nan
            m.at[ii, "ret_use"] = r30_v; m.at[ii, "ed_use"] = ed_v
            m.at[ii, "ex_v11_r30"] = r30_v; m.at[ii, "ex_v11_r80"] = r80_v; m.at[ii, "ex_v11_ed"] = ed_v
            sw_rec = h6_lu.get((sd_s, c6), ("", 0.0))
            m.at[ii, "sw2"] = sw_rec[0]; m.at[ii, "sw2_max_stk"] = sw_rec[1]
            m.at[ii, "ord_trig_today"] = False; m.at[ii, "space_10d100_t1"] = np.nan; m.at[ii, "space_30d200_t1"] = np.nan
            m.at[ii, "reg_letter_10d"] = 0.0; m.at[ii, "zdjk_active"] = False; m.at[ii, "mkt_ice_3d_max"] = 0
    m["tie_bps"] = m["stk_amt_mkt_bps"].fillna(0.0)
    return m
