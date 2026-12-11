#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l2_pools.py — Extract all 6 S4.5 edge legs from exact caches + PIT A1..A4 attachment."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _l2_common as lc  # noqa: E402

SIM = lc.SIM
for _p in (
    SIM / "backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
    SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a5m_abn as abn  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import step0b_build_34_45 as s0b  # noqa: E402


def _canon(df: pd.DataFrame, edge_leg: str, is_20cm: bool = False) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["edge_leg", "buy_date", "sig_date", "code6", "name", "open_pct", "score", "is_20cm"])
    out = df[["buy_date", "sig_date", "code6", "name", "open_pct", "score"]].copy()
    out["edge_leg"] = edge_leg
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["sig_date"] = out["sig_date"].astype(str).str[:10]
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    out["name"] = out["name"].astype(str)
    out["open_pct"] = out["open_pct"].astype(float)
    out["score"] = out["score"].astype(float)
    out["is_20cm"] = bool(is_20cm)
    return out.drop_duplicates(["buy_date", "code6"], keep="first").reset_index(drop=True)


def _build_1to2(d12: dict[str, Any]) -> dict[str, pd.DataFrame]:
    dh, dt = d12["df_h"], d12["df_tf"]
    pur_h = dh["common_ok"] & dh["pass_l1"] & dh["pass_l2"] & dh["pass_l3"] & dh["pass_nd"] & dh["pass_ac"] & (dh["d1_seal_tightness"] >= 37.0)
    m_lo_h = pur_h & (dh["sp_v"] >= 45.0) & (dh["d2_o_pct"] < 0.022)
    m_lo_t = dt["purifier_ok"].fillna(False) & (dt["sp_kpl"] >= 45.0) & (dt["open_pct"] < 0.022)
    s_h = pd.DataFrame({"buy_date": dh.loc[m_lo_h, "d2_dt"], "sig_date": dh.loc[m_lo_h, "dt_str"], "code6": dh.loc[m_lo_h, "c6"], "name": dh.loc[m_lo_h, "name"], "open_pct": dh.loc[m_lo_h, "d2_o_pct"], "score": dh.loc[m_lo_h, "score_active"]})
    s_t = pd.DataFrame({"buy_date": dt.loc[m_lo_t, "dt"], "sig_date": dt.loc[m_lo_t, "sig_date"], "code6": dt.loc[m_lo_t, "c6"], "name": dt.loc[m_lo_t, "name"], "open_pct": dt.loc[m_lo_t, "open_pct"], "score": dt.loc[m_lo_t, "sc_kpl"]})
    all_lo = _canon(pd.concat([s_h, s_t], ignore_index=True), "E1b_1to2_LowOpen_All", False)
    sc270 = all_lo[all_lo["score"] >= 270.0].copy()
    sc270["edge_leg"] = "E1a_1to2_LowOpen_Sc270"
    m_hi_h = pur_h & (dh["sp_v"] >= 45.0) & (dh["d2_o_pct"] > 0.078) & (dh["score_active"] >= dh["thr_vec"] - 10.0)
    m_hi_t = dt["purifier_ok"].fillna(False) & (dt["sp_kpl"] >= 45.0) & (dt["open_pct"] > 0.078) & (dt["sc_kpl"] >= dt["thr_vec"] - 10.0)
    hi_df = _canon(pd.concat([
        pd.DataFrame({"buy_date": dh.loc[m_hi_h, "d2_dt"], "sig_date": dh.loc[m_hi_h, "dt_str"], "code6": dh.loc[m_hi_h, "c6"], "name": dh.loc[m_hi_h, "name"], "open_pct": dh.loc[m_hi_h, "d2_o_pct"], "score": dh.loc[m_hi_h, "score_active"]}),
        pd.DataFrame({"buy_date": dt.loc[m_hi_t, "dt"], "sig_date": dt.loc[m_hi_t, "sig_date"], "code6": dt.loc[m_hi_t, "c6"], "name": dt.loc[m_hi_t, "name"], "open_pct": dt.loc[m_hi_t, "open_pct"], "score": dt.loc[m_hi_t, "sc_kpl"]}),
    ], ignore_index=True), "E1c_1to2_HighOpen_gt78", False)
    return {"E1a_1to2_LowOpen_Sc270": sc270.reset_index(drop=True), "E1b_1to2_LowOpen_All": all_lo, "E1c_1to2_HighOpen_gt78": hi_df}


def _build_2to3(p23: dict[str, Any]) -> dict[str, pd.DataFrame]:
    dh, dt = p23["df_h"], p23["df_tf"]
    ch = dh["pass_l123"].fillna(False) & dh["bmask"].fillna(True) & (~dh["prev_is_yizi"].fillna(False)) & (~dh["has_tox_90d"].fillna(False)) & (~dh["has_reg_10d"].fillna(False))
    ct = dt["core_gate"].fillna(True)
    df_all = pd.concat([
        pd.DataFrame({"buy_date": dh.loc[ch, "buy_date"], "sig_date": dh.loc[ch, "sig_date"], "code6": dh.loc[ch, "c6"], "name": dh.loc[ch, "name"], "open_pct": dh.loc[ch, "open_pct"], "score": dh.loc[ch, "base_sc"]}),
        pd.DataFrame({"buy_date": dt.loc[ct, "dt"], "sig_date": dt.loc[ct, "sig_date"], "code6": dt.loc[ct, "c6"], "name": dt.loc[ct, "name"], "open_pct": dt.loc[ct, "open_pct"], "score": dt.loc[ct, "base_sc"]}),
    ], ignore_index=True)
    m_ow_le3 = (df_all["open_pct"] < -0.065) | ((df_all["open_pct"] > 0.025) & (df_all["open_pct"] <= 0.030))
    m_ow_all = (df_all["open_pct"] < -0.065) | (df_all["open_pct"] > 0.025)
    m_near = df_all["open_pct"].between(-0.065, 0.025) & df_all["score"].between(80.0, 89.9999)
    return {
        "E2a_2to3_OutWin_OpLe3_Sc80": _canon(df_all[m_ow_le3 & (df_all["score"] >= 80.0)], "E2a_2to3_OutWin_OpLe3_Sc80", False),
        "E2b_2to3_OutWin_OpLe3_AllSc": _canon(df_all[m_ow_le3], "E2b_2to3_OutWin_OpLe3_AllSc", False),
        "E2c_2to3_NearMiss_InWin_Sc80_89": _canon(df_all[m_near], "E2c_2to3_NearMiss_InWin_Sc80_89", False),
        "E2d_2to3_OutWin_All_Sc80": _canon(df_all[m_ow_all & (df_all["score"] >= 80.0)], "E2d_2to3_OutWin_All_Sc80", False),
    }


def _build_3to4(p34: dict[str, Any], cal_all: list[str], sfc_idx: dict[str, Any]) -> dict[str, pd.DataFrame]:
    df34_l = p34["df34_low"].copy()
    df34_l["sc45"] = (df34_l["base_sc"] - df34_l["f_T17_to_out"] - df34_l["f_U01_pos20"] + np.where(df34_l["pos20_d0"] <= 0.50, 5.0, 0.0)).astype(float)
    base_lo = pd.DataFrame({"buy_date": df34_l["dt"], "sig_date": df34_l["sig_date"], "code6": df34_l["c6"], "name": df34_l["name"], "open_pct": df34_l["open_pct"], "score": df34_l["sc45"]})

    e54 = pd.read_parquet(lc.E54_PQ)
    e54["dt"] = e54["buy_date"].astype(str).str[:10]
    e54["c6"] = e54["code"].astype(str).str.zfill(6)
    lt5 = e54[e54["open_pct"] < -0.05].copy()
    pos_map, xq_map, _ = s0b._compute_pos20_d0_and_xq(lt5, cal_all) if not lt5.empty else ({}, {}, {})
    lt5_recs = []
    for r in lt5.to_dict("records"):
        bd, c6 = r["dt"], r["c6"]
        p20, xq2 = pos_map.get((bd, c6), 0.50), xq_map.get((bd, c6), 0)
        ev = l34.score_single_3to4_v40_row({**r, "pos20_d0": p20, "xq_cnt_2d": xq2, "open_pct": 0.05})
        if not ev["passed_skeleton"]:
            continue
        sc45 = float(ev["score"] - ev["components"].get("T17", 0.0) - ev["components"].get("U01", 0.0) + (5.0 if p20 <= 0.50 else 0.0))
        if sc45 >= 84.0:
            lt5_recs.append({"buy_date": bd, "sig_date": str(r["sig_date"])[:10], "code6": c6, "name": str(r["name"]), "open_pct": float(r["open_pct"]), "score": sc45})

    tf_recs = []
    tf_sigs = json.loads((lc.TF_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    rm = sfc_idx["row_map"]
    for d in tf_sigs:
        p = lc.TF_DIR / "_tmp_caches" / f"day_{d['sig_date']}" / "3to4_premarket_cache.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        env, cands = obj.get("env", {}), obj.get("candidates", [])
        for c in cands:
            c6, bd = str(c["code"]).zfill(6), d["buy_date"]
            rc = rm.get((c6, bd))
            if rc is None or rc[0] <= 0:
                continue
            opct = rc[1] / rc[0] - 1.0
            if opct >= 0.03:
                continue
            ev = l34.score_single_3to4_v40_row({**c, **env, "open_pct": 0.05, "buyable_open": True, "is_top1_3b_open": True, "plate_fb_ho_cnt": 0, "plate_fb_yz_cnt": 0, "plate_peers_open_avg": 0.0})
            if not ev["passed_skeleton"]:
                continue
            p20 = float(c.get("pos20_d0", 0.50))
            sc45 = float(ev["score"] - ev["components"].get("T17", 0.0) - ev["components"].get("U01", 0.0) + (5.0 if p20 <= 0.50 else 0.0))
            if sc45 >= 84.0:
                tf_recs.append({"buy_date": bd, "sig_date": d["sig_date"], "code6": c6, "name": str(c.get("name", c6)), "open_pct": opct, "score": sc45})

    all_lo = _canon(pd.concat([base_lo, pd.DataFrame(lt5_recs), pd.DataFrame(tf_recs)], ignore_index=True), "E3_tmp", False)
    tc65 = p34["trig_cache"][0.065].copy()
    tc65["sc45"] = (tc65["base_sc"] - tc65["f_T17_to_out"] - tc65["f_U01_pos20"] + np.where(tc65["pos20_d0"] <= 0.50, 5.0, 0.0)).astype(float)
    ms = tc65[(~tc65["can_buy"].astype(bool)) & (tc65["sc45"] >= 90.0)]
    return {
        "E3a_3to4_LowOpen_Sc90": _canon(all_lo[all_lo["score"] >= 90.0], "E3a_3to4_LowOpen_Sc90", False),
        "E3b_3to4_LowOpen_Sc84_89": _canon(all_lo[all_lo["score"].between(84.0, 89.9999)], "E3b_3to4_LowOpen_Sc84_89", False),
        "E3c_3to4_Miss1030_Sc90": _canon(pd.DataFrame({"buy_date": ms["dt"], "sig_date": ms["sig_date"], "code6": ms["c6"], "name": ms["name"], "open_pct": ms["open_pct"], "score": ms["sc45"]}), "E3c_3to4_Miss1030_Sc90", False),
    }


def _build_4to5_and_shigh(p45: pd.DataFrame, cj: dict[str, Any]) -> dict[str, pd.DataFrame]:
    sc45 = (p45["base_sc"] - (p45["f45_lhb_lh3"] + p45["f45_left_obc_turn"] + 0.5 * p45["f45_lhb_quant_sell"])).to_numpy(float)
    cg = p45["core_gate"].fillna(True).to_numpy(bool)
    inb = p45["in_base_pool"].fillna(False).to_numpy(bool)
    p45_df = pd.DataFrame({"buy_date": p45["dt"], "sig_date": "", "code6": p45["c6"], "name": p45["name"], "open_pct": p45["open_pct"], "score": sc45})

    hv = cj["sh_hv"].copy()
    veto = (
        hv["s_reg"].fillna(False) | hv["tox"].fillna(False)
        | (hv["ex_reg5"].fillna(0) >= 2) | (hv["lh1"].fillna(0) >= 3)
        | hv["us_drop_veto"].fillna(False) | hv["early_launch_veto"].fillna(False)
        | (hv["d1_to"] > 35.0) | hv["zdjk_active"].fillna(False) | (hv["reg_letter_10d"].fillna(0) > 0)
    )
    hvc = hv[hv["sim_ok"].fillna(False) & (~veto)].copy()
    sh_neg = hvc[(hvc["op2"] >= -0.065) & (hvc["op2"] < 0.0) & (hvc["base_v51"] >= 80.0)]
    sh_all = hvc[(hvc["op2"] < 0.0) | (hvc["op2"] > 0.045) | hvc["base_v51"].between(75.0, 87.9999)]
    return {
        "E4a_4to5_LowOpen_Sc114": _canon(p45_df[cg & (~inb) & (p45["open_pct"] < 0.02) & (sc45 >= 114.0)], "E4a_4to5_LowOpen_Sc114", False),
        "E4b_4to5_LowOpen_Sc100_113": _canon(p45_df[cg & (p45["open_pct"] < 0.02) & (sc45 >= 100.0) & (sc45 < 114.0)], "E4b_4to5_LowOpen_Sc100_113", False),
        "E4c_4to5_OutWin_All_Sc114": _canon(p45_df[cg & (~inb) & (sc45 >= 114.0)], "E4c_4to5_OutWin_All_Sc114", False),
        "E4d_SHigh_Op2Neg_Sc80": _canon(pd.DataFrame({"buy_date": sh_neg["buy_date"], "sig_date": sh_neg["d1"], "code6": sh_neg["code"], "name": sh_neg["name"], "open_pct": sh_neg["op2"], "score": sh_neg["base_v51"]}), "E4d_SHigh_Op2Neg_Sc80", False),
        "E4e_SHigh_AllEdge": _canon(pd.DataFrame({"buy_date": sh_all["buy_date"], "sig_date": sh_all["d1"], "code6": sh_all["code"], "name": sh_all["name"], "open_pct": sh_all["op2"], "score": sh_all["base_v51"]}), "E4e_SHigh_AllEdge", False),
    }


def _build_20cm(t3: dict[str, Any]) -> dict[str, pd.DataFrame]:
    d21, d25 = t3["d21"], t3["d25_80"]
    l1_21 = d21["l1"]
    m1_21 = (~l1_21["is_yizi_open"].fillna(False)) & (~l1_21["reg_pre"].fillna(False)) & (~l1_21["tox_pre"].fillna(False)) & (l1_21["score"] >= 65.0) & ((l1_21["score"] < 69.0) | (l1_21["open_ret"] <= -0.03) | l1_21["is_ov_veto"].fillna(False))
    s1_25 = d25[d25["sid"] == "s_20cm_l1_lowopen"]
    m1_25 = (s1_25["score"] >= 65.0) & ((s1_25["score"] < 69.0) | (~s1_25["gates_ok_w3a"].fillna(False)))
    l1_df = _canon(pd.concat([
        pd.DataFrame({"buy_date": l1_21.loc[m1_21, "dt"], "sig_date": l1_21.loc[m1_21, "sig_date"], "code6": l1_21.loc[m1_21, "c6"], "name": l1_21.loc[m1_21, "name"], "open_pct": l1_21.loc[m1_21, "open_ret"], "score": l1_21.loc[m1_21, "score"]}),
        pd.DataFrame({"buy_date": s1_25.loc[m1_25, "buy_date"], "sig_date": s1_25.loc[m1_25, "sig_date"], "code6": s1_25.loc[m1_25, "code6"], "name": s1_25.loc[m1_25, "name"], "open_pct": s1_25.loc[m1_25, "open_ret"], "score": s1_25.loc[m1_25, "score"]}),
    ], ignore_index=True), "E5a_20cm_L1_OutWin_Sc65", True)

    l4_21 = d21["l4_ext"]
    m4_21 = (l4_21["score"] >= 70.0) & (~l4_21["is_ov_veto"].fillna(False)) & (l4_21["sw2_max_stk"].fillna(0) < 4) & (l4_21["mkt_ice_3d_max"].fillna(0) < 3)
    s4_25 = d25[d25["sid"] == "s_20cm_l4_v11"]
    m4_25 = (~s4_25["l4_open_ok"].fillna(False)) & (s4_25["score"] >= 70.0) & (~s4_25["is_ov_veto"].fillna(False)) & (s4_25["sw2_max_stk"].fillna(0) < 4) & (s4_25["mkt_ice_3d_max"].fillna(0) < 3)
    l4_df = _canon(pd.concat([
        pd.DataFrame({"buy_date": l4_21.loc[m4_21, "dt"], "sig_date": l4_21.loc[m4_21, "sig_date"], "code6": l4_21.loc[m4_21, "c6"], "name": l4_21.loc[m4_21, "name"], "open_pct": l4_21.loc[m4_21, "open_ret"], "score": l4_21.loc[m4_21, "score"]}),
        pd.DataFrame({"buy_date": s4_25.loc[m4_25, "buy_date"], "sig_date": s4_25.loc[m4_25, "sig_date"], "code6": s4_25.loc[m4_25, "code6"], "name": s4_25.loc[m4_25, "name"], "open_pct": s4_25.loc[m4_25, "open_ret"], "score": s4_25.loc[m4_25, "score"]}),
    ], ignore_index=True), "E6a_20cm_L4_OutWin_Sc70", True)

    l2_21 = d21["l2"]
    m2_21 = (l2_21["score"] >= 65.0) & ((l2_21["score"] < 69.5) | (l2_21["open_ret"] < 0.0) | (l2_21["open_ret"] > 0.05))
    s2_25 = d25[d25["sid"] == "s_20cm_l2_inst"]
    m2_25 = (s2_25["score"] >= 65.0) & ((s2_25["score"] < 69.5) | (s2_25["open_ret"] < 0.0) | (~s2_25["gates_ok_w3a"].fillna(False)))
    l2_df = _canon(pd.concat([
        pd.DataFrame({"buy_date": l2_21.loc[m2_21, "dt"], "sig_date": l2_21.loc[m2_21, "sig_date"], "code6": l2_21.loc[m2_21, "c6"], "name": l2_21.loc[m2_21, "name"], "open_pct": l2_21.loc[m2_21, "open_ret"], "score": l2_21.loc[m2_21, "score"]}),
        pd.DataFrame({"buy_date": s2_25.loc[m2_25, "buy_date"], "sig_date": s2_25.loc[m2_25, "sig_date"], "code6": s2_25.loc[m2_25, "code6"], "name": s2_25.loc[m2_25, "name"], "open_pct": s2_25.loc[m2_25, "open_ret"], "score": s2_25.loc[m2_25, "score"]}),
    ], ignore_index=True), "E6b_20cm_L2_Edge_Sc65", True)
    return {"E5a_20cm_L1_OutWin_Sc65": l1_df, "E6a_20cm_L4_OutWin_Sc70": l4_df, "E6b_20cm_L2_Edge_Sc65": l2_df}


def attach_sfc_and_a4(pools: dict[str, pd.DataFrame], sfc_idx: dict[str, Any], zd_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rm, cal_all = sfc_idx["row_map"], sfc_idx["cal_all"]
    d2i_cal = {d: i for i, d in enumerate(cal_all)}
    pairs: list[tuple[str, str]] = []
    for df in pools.values():
        for r in df.itertuples(index=False):
            sd = str(r.sig_date)[:10]
            if not sd or not sd[:4].isdigit():
                bi = d2i_cal.get(str(r.buy_date)[:10], -1)
                sd = cal_all[bi - 1] if bi > 0 else ""
            if sd:
                pairs.append((sd, str(r.code6).zfill(6)))
    abn_map, _ = abn.compute_abn_map(pairs, zd_df)

    out_pools: dict[str, pd.DataFrame] = {}
    for k, df in pools.items():
        if df.empty:
            out_pools[k] = df
            continue
        pcs, ops, sts, zds, rgs, txs, sp10s, sp30s, a4_ok, sds = [], [], [], [], [], [], [], [], [], []
        for r in df.itertuples(index=False):
            c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
            rec = rm.get((c6, bd))
            if rec is None:
                pcs.append(np.nan); ops.append(np.nan); sts.append(True); zds.append(True); rgs.append(1); txs.append(True)
            else:
                pcs.append(rec[0]); ops.append(rec[1]); sts.append(rec[3]); zds.append(rec[4]); rgs.append(rec[5]); txs.append(rec[6])
            sd = str(r.sig_date)[:10]
            if not sd or not sd[:4].isdigit():
                bi = d2i_cal.get(bd, -1)
                sd = cal_all[bi - 1] if bi > 0 else ""
            sds.append(sd)
            ab = abn_map.get((sd, c6), (100.0, 200.0, 0, 0))
            sp10s.append(float(ab[0])); sp30s.append(float(ab[1]))
            zd_tot = bool(sts[-1] or zds[-1] or (rgs[-1] > 0) or (int(ab[2]) > 0))
            a4_ok.append((not zd_tot) and (float(ab[0]) > 0.0) and (float(ab[1]) > 18.0))
        d = df.copy()
        d["sig_date"] = sds
        d["pre_close"] = pcs; d["open_px"] = ops; d["sfc_st"] = sts
        d["sfc_zdjk"] = zds; d["sfc_reg10"] = rgs; d["sfc_tox90"] = txs
        d["sp10"] = sp10s; d["sp30"] = sp30s; d["pit_a1_a4_ok"] = a4_ok
        out_pools[k] = d[~d["sfc_st"] & np.isfinite(d["pre_close"]) & (d["pre_close"] > 0)].copy().reset_index(drop=True)
    return out_pools


def build_all_edge_pools(sfc_idx: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    d12 = pickle.load(open(lc.T1_CACHE_DIR / "d12_lite.pkl", "rb"))
    p23 = pickle.load(open(lc.T1_CACHE_DIR / "p23_exp.pkl", "rb"))
    p34 = pickle.load(open(lc.T1_CACHE_DIR / "p34_exp.pkl", "rb"))
    p45 = pickle.load(open(lc.T1_CACHE_DIR / "p45_exp.pkl", "rb"))
    t3 = pickle.load(open(lc.T3_CACHE_PKL, "rb"))
    cj = pickle.load(open(lc.CACHE_JOINT_PKL, "rb"))

    pools: dict[str, pd.DataFrame] = {}
    pools.update(_build_1to2(d12))
    pools.update(_build_2to3(p23))
    pools.update(_build_3to4(p34, sfc_idx["cal_all"], sfc_idx))
    pools.update(_build_4to5_and_shigh(p45, cj))
    pools.update(_build_20cm(t3))
    pools = attach_sfc_and_a4(pools, sfc_idx, cj["zd_df"])
    return pools, cj["zd_df"]
