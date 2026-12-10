#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_build_2124.py — 2021-2024 atomic L4/L2/L1 tables & MTM exits for Wave 5B & bucket curves."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

import _q32_helpers as qh  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _t3_common as tc  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import fast_20cm_ranglu_today as f20  # noqa: E402

pwl = tc.pwl


def _sim_mtm_rows(df_s: pd.DataFrame, assets: dict[str, Any], sid: str, tier: str, em: str, fee: float) -> pd.DataFrame:
    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    recs = []
    for r in df_s.itertuples(index=False):
        bd, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
        dc = d20.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        b0 = dc["d2i"][bd]
        if em == "v11_4b":
            ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
            br, is_b2 = ex["branch"], ex["is_b2"]
        elif em == "simp_exit":
            pc = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
            opr = float(dc["open"][b0]) / pc - 1.0 if pc > 0 else 0.0
            if -0.10 <= opr <= -0.03:
                ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                br, is_b2 = ex["branch"], ex["is_b2"]
            else:
                ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                br, is_b2 = "Simple2", False
        else:
            ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
            br, is_b2 = "Simple2", False
        if not np.isfinite(ex["net_ret"]):
            continue
        recs.append({
            "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
            "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
            "sid": sid, "strategy": sid.replace("s_", ""), "tier": tier, "leg": tier,
            "score": float(r.score), "net_ret": float(ex["net_ret"]), "is_untrig": False,
            "mtm_pairs_json": json.dumps(ex["mtm"]), "tie_amt_bps": float(getattr(r, "tie_bps", 0.0) or 0.0),
            "v11_branch": br, "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
            "sig_date": str(r.sig_date)[:10], "sw2_max_stk": getattr(r, "sw2_max_stk", np.nan),
            "space_10d100_t1": getattr(r, "space_10d100_t1", np.nan), "space_30d200_t1": getattr(r, "space_30d200_t1", np.nan),
            "reg_letter_10d": getattr(r, "reg_letter_10d", 0.0), "zdjk_active": False,
            "mkt_ice_3d_max": getattr(r, "mkt_ice_3d_max", 0),
            "l2_c2_yield_elig": bool(getattr(r, "l2_c2_yield_elig", False)),
            "c2_yield_pen": float(getattr(r, "c2_yield_pen", 0.0)), "l2_tiebreak_bonus": 0.0,
        })
    return pd.DataFrame(recs)


def _fill_l4_atoms(df: pd.DataFrame, fl4: pd.DataFrame, sz_r3: dict[str, float], c1k_dist: dict[str, float], b1d: dict[tuple[str, str], dict[str, float]], open_ok: bool) -> None:
    f_map = [
        ("v11_F01_open_gap", "f_op"), ("v11_F02_rfm_le20", "f_rfm"), ("v11_F03_dist3d30_ge10", "f_dist3"),
        ("v11_F04_zt60d_ge2", "f_zt60"), ("v11_F05_seal_pen", "f_sr"), ("v11_F06_inst_pos", "f_inst"),
        ("v11_F07_mkt10_zt", "f_m10"), ("v11_F08_yizi20_pen", "f_yz20"), ("v11_F09_monday_pen", "f_mon"),
    ]
    df["v11_sc"] = fl4["v11_score"].to_numpy(float)
    for src_c, dst_c in f_map:
        df[src_c] = fl4[src_c].to_numpy(float)
        df[dst_c] = fl4[src_c].to_numpy(float)
    df["dist3"] = 0.30 - (df["prev_ret_3d"].fillna(0.0).to_numpy(float) - df["prev_dt"].map(sz_r3).fillna(0.0).to_numpy(float))
    df["rfm"] = df["prev_real_free_mcap_yi"].fillna(999.0).to_numpy(float)
    df["zt60"] = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    df["sr"] = df["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    df["inst"] = df["prev_lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
    df["m10"] = df["prev_mkt10_zt"].fillna(0.0).to_numpy(float)
    df["yz20"] = df["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    df["is_monday"] = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy(int) == 0
    df["is_overseas"] = df["old_ov"].fillna(False).to_numpy(bool)
    df["c1k_dist_ma20"] = df["sig_date"].astype(str).str[:10].map(c1k_dist).fillna(0.0)
    df["is_ov_veto"] = df["c1k_below"].fillna(False).to_numpy(bool) & df["old_ov"].fillna(False).to_numpy(bool)
    df["l4_open_ok"] = open_ok
    df["base_sc"] = df["score"].to_numpy(float) - df["p1_d"].to_numpy(float) + df["b1_pen"].fillna(0.0).to_numpy(float)
    for k_b in ("b1_180", "b1_120", "b1_60", "b1_min_age", "b1_decay"):
        df[k_b] = [b1d.get((str(r.sig_date)[:10], str(r.c6).zfill(6)), {}).get(k_b, 0.0 if k_b != "b1_min_age" else 999.0) for r in df.itertuples(index=False)]


def build_2124_atomic(pack: dict[str, Any], assets: dict[str, Any], c1k_dist: dict[str, float]) -> dict[str, Any]:
    _, _, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    sz_s = pd.Series(sz399107).sort_index()
    sz_r3 = sz_s.pct_change(3).to_dict()

    # 1) L4 21-24
    l4 = pack["l4"][pack["l4"]["dt"] < "2025-01-01"].copy().reset_index(drop=True)
    fl4 = pdl_u.compute_v11_factors_and_score(l4, sz399107)
    b1d = tc.compute_b1_details([(str(r.sig_date)[:10], str(r.c6).zfill(6)) for r in l4.itertuples(index=False)])
    l4["score"] = l4["old_score_uni"].to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float)
    l4["p1_d"] = l4["old_p1_d"].fillna(0.0).to_numpy(float)
    _fill_l4_atoms(l4, fl4, sz_r3, c1k_dist, b1d, True)

    # 2) L2 21-24
    l2 = qh.attach_l2_seesaw_5y(pack["l2"])
    l2 = l2[l2["dt"] < "2025-01-01"].copy().reset_index(drop=True)
    sc2_raw, _, km2 = qh.compute_l2_live_5y(l2, w_us_bear=0.0, use_seesaw=True)
    sc2 = qh.apply_l2_c2_yield(l2, sc2_raw)
    l2["score_pre_c2"] = sc2_raw
    l2["score"] = sc2
    l2["l2_c2_ok"] = km2
    l2["l2_c2_yield_elig"] = (l2["hn_chg_pct"].fillna(0.0) >= 10.0) | (l2["brok_orgs90"].fillna(0.0) >= 2.0)
    l2["c2_yield_pen"] = np.where((sc2_raw >= 70.0) & km2 & l2["l2_c2_yield_elig"], -5.0, 0.0)
    ark2 = l2["old_plate_amt_rk"].fillna(99.0).to_numpy(float)
    l2["amt_rk"] = ark2
    l2["rk_wt"] = np.where(ark2 == 1, 1.0, np.where(ark2 == 2, 0.4, 0.0))
    l2["p_zt_cnt"] = l2["old_plate_prev_zt_cnt"].fillna(0.0).to_numpy(float)
    l2["zt60"] = l2["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    l2["w250"] = l2["prev_max_wave_250d"].fillna(0.0).to_numpy(float)
    l2["inst"] = l2["prev_lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
    l2["m_pct"] = l2["mcap_pct_20cm"].fillna(0.5).to_numpy(float)
    l2["sc_d_core"] = 3.0 * pwl(l2["p_zt_cnt"].to_numpy(float), [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * l2["rk_wt"].to_numpy(float)
    l2["d_quad1"] = np.where(l2["prev_quad1"].to_numpy(int) == 1, 6.0, 0.0)
    l2["d_nolead"] = np.where(l2["t1_sec_leaders"].to_numpy(int) == 0, -6.0, 0.0)
    l2["sec_lead_cnt"] = l2["t1_sec_leaders"].to_numpy(int)
    l2["l2_tiebreak_hit"] = False
    l2["is_overseas"] = False
    l2["c1k_dist_ma20"] = l2["sig_date"].astype(str).str[:10].map(c1k_dist).fillna(0.0)
    l2["is_ov_veto"] = False

    # 3) L1 21-24 (compute exact atomic PWL pieces alongside old_score_uni)
    l1 = pack["l1"][pack["l1"]["dt"] < "2025-01-01"].copy().reset_index(drop=True)
    l1["score"] = l1["old_score_uni"].to_numpy(float)
    l1["elig_a"] = l1["old_elig_a"].fillna(False).to_numpy(bool)
    l1["elig_b"] = l1["old_elig_b"].fillna(False).to_numpy(bool)
    op1 = l1["open_ret"].fillna(0.0).to_numpy(float)
    sr1 = l1["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    zt1 = l1["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    yz1 = l1["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    pr1 = l1["prev_ret"].fillna(0.0).to_numpy(float)
    abps1 = l1["stk_amt20_mkt_bps"].fillna(0.0).to_numpy(float)
    d10_st1 = l1["old_d10_max_streak"].fillna(0.0).to_numpy(float)
    d10_op1 = l1["old_d10_open_ret"].fillna(-1.0).to_numpy(float)
    d10_yz1 = l1["old_d10_yizi_open"].fillna(0.0).to_numpy(float)
    pstr1 = l1["old_p_str_ex"].fillna(0.0).to_numpy(float)
    l1["sr"] = sr1; l1["zt60"] = zt1; l1["yz20"] = yz1; l1["pr1"] = pr1; l1["amt20_bps"] = abps1
    l1["a_op"] = pwl(op1, [-0.10, -0.06, -0.04, -0.02, 0.0, 0.025, 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0])
    l1["a_sr"] = pwl(sr1, [0.0, 0.05, 0.11, 0.22], [5.0, 4.0, 0.0, -6.0])
    l1["a_zt60"] = pwl(zt1, [1.0, 2.0, 4.0], [-4.0, 4.0, 6.0])
    l1["a_yz20"] = pwl(yz1, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0])
    l1["sc_a"] = np.where(l1["elig_a"], l1["a_op"] + l1["a_sr"] + l1["a_zt60"] + l1["a_yz20"], -12.0)
    l1["b_d10st"] = pwl(d10_st1, [2.0, 3.0, 4.0, 6.0], [-4.0, 1.0, 3.0, 4.0])
    l1["b_d10op"] = np.where(d10_yz1 >= 1.0, 3.0, pwl(d10_op1, [-0.04, 0.0, 0.03, 0.07], [-6.0, 0.0, 2.0, 3.0]))
    l1["b_pcnt"] = pwl(pstr1, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 0.0, 3.0, 1.0, -1.0])
    l1["b_pr1"] = pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 0.0, 4.0, 2.0, -1.0])
    l1["b_op"] = pwl(op1, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 0.0, 3.0, 4.0, 0.0, -14.0])
    l1["b_amt"] = pwl(abps1, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, -1.0, 3.0, 3.0, 0.0])
    l1["raw_b"] = l1["old_raw_b"].fillna(-10.0).to_numpy(float)
    l1["b_contrib"] = pwl(l1["raw_b"].to_numpy(float), [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    l1["score_l1"] = l1["old_score_l1"].fillna(0.0).to_numpy(float)
    l1["k_mon_pts"] = 0.0; l1["k_spb_pts"] = 0.0
    l1["d10_st"] = d10_st1; l1["d10_op"] = d10_op1; l1["d10_yz"] = d10_yz1; l1["p_str"] = pstr1
    l1["yz09"] = l1["old_yz09"].fillna(0.0).to_numpy(float)
    l1["act5"] = l1["old_act5"].fillna(0.0).to_numpy(float)
    l1["d_p1"] = l1["old_d_p1"].fillna(0.0).to_numpy(float)
    l1["d_p2_siph"] = l1["old_d_p2_siph"].fillna(0.0).to_numpy(float)
    l1["is_overseas"] = l1["old_ov"].fillna(False).to_numpy(bool)
    l1["c1k_dist_ma20"] = l1["sig_date"].astype(str).str[:10].map(c1k_dist).fillna(0.0)
    l1["is_ov_veto"] = l1["c1k_below"].fillna(False).to_numpy(bool) & l1["old_ov"].fillna(False).to_numpy(bool)

    # Pre-simulate MTM rows for >= 45.0 (covers any threshold >= 65 and any smooth slope lift!)
    m_l1_sim = (l1["elig_a"] | l1["elig_b"]) & (l1["score"] >= 45.0)
    sim30 = pd.concat([
        _sim_mtm_rows(l4, assets, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 0.0030),
        _sim_mtm_rows(l2, assets, "s_20cm_l2_inst", "L2_Inst", "simple2", 0.0030),
        _sim_mtm_rows(l1[m_l1_sim], assets, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", 0.0030),
    ], ignore_index=True)
    sim80 = pd.concat([
        _sim_mtm_rows(l4, assets, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 0.0080),
        _sim_mtm_rows(l2, assets, "s_20cm_l2_inst", "L2_Inst", "simple2", 0.0080),
        _sim_mtm_rows(l1[m_l1_sim], assets, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", 0.0080),
    ], ignore_index=True)
    # Also attach extra L4 open_ret outside [-10%, -3%] from l1_21 (old_elig_a & prev_mkt20_zt<16 & ~B2)
    l4_keys = set(zip(l4["dt"], l4["c6"]))
    cnm1 = l1["name"].astype(str).str.replace(r"^(?:XD|XR|DR|\*?ST|S|\s)", "", regex=True)
    m_ext = l1["elig_a"] & (l1["prev_mkt20_zt"].fillna(0) < 16) & (~l1["open_ret"].between(-0.10, -0.03)) & l1["open_ret"].between(-0.15, 0.05) & (~cnm1.str.contains(f20.RE_TRAD))
    l4_ext = l1.loc[m_ext].copy().reset_index(drop=True)
    l4_ext = l4_ext[~l4_ext.apply(lambda x: (x["dt"], x["c6"]) in l4_keys, axis=1)].copy().reset_index(drop=True)
    if not l4_ext.empty:
        fl4_e = pdl_u.compute_v11_factors_and_score(l4_ext, sz399107)
        b1e = tc.compute_b1_details([(str(r.sig_date)[:10], str(r.c6).zfill(6)) for r in l4_ext.itertuples(index=False)])
        l4_ext["b1_250"] = [b1e.get((str(r.sig_date)[:10], str(r.c6).zfill(6)), {}).get("b1_250", 0.0) for r in l4_ext.itertuples(index=False)]
        l4_ext["b1_pen"] = np.minimum(8.0, 4.0 * l4_ext["b1_250"])
        l4_ext["p1_d"] = 0.5 * l4_ext["old_d_p1"].fillna(0.0).to_numpy(float)
        l4_ext["score"] = 70.0 + (fl4_e["v11_score"].to_numpy(float) - 76.0) / 6.324420882616706 * 10.0 + l4_ext["p1_d"] - l4_ext["b1_pen"]
        _fill_l4_atoms(l4_ext, fl4_e, sz_r3, c1k_dist, b1e, False)
        ext30 = _sim_mtm_rows(l4_ext, assets, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 0.0030)
        ext80 = _sim_mtm_rows(l4_ext, assets, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 0.0080)
    else:
        ext30, ext80 = pd.DataFrame(), pd.DataFrame()
    return {
        "l4": l4, "l2": l2, "l1": l1, "l4_ext": l4_ext,
        "sim30": sim30, "sim80": sim80, "ext30": ext30, "ext80": ext80,
    }
