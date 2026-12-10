#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_q32_l2_abear_and_b2_agri.py — Q3.2: L2 A_bear & B2_clean agri/seed 5Y IS vs 2026 OOS ablation."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import re
import sys
import time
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
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"

for _p in (CUR, W2B_DIR, W1C_DIR, S42_DIR, C_DIR, YF_DIR, ICE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _q32_helpers as qh  # noqa: E402
import _w2b_lib as w2b  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
from step1_factor_and_exit_ablation import _eval_leg_var  # noqa: E402
from step2_q31_marginal_attribution import _combine_s43, _run_and_record  # noqa: E402

RANGLU_SIDS = ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")


def _recenter_is(sc_new: np.ndarray, sc_old: np.ndarray, km: np.ndarray, dt_s: pd.Series) -> np.ndarray:
    m = km & (dt_s.astype(str).str[:10] <= "2025-12-31").to_numpy(bool) & np.isfinite(sc_new) & np.isfinite(sc_old)
    return sc_new + float(np.mean(sc_old[m]) - np.mean(sc_new[m])) if m.any() else sc_new


def run_l2_abear_5y(w2b_pack: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit L2 A_bear across 2021-2024 / 2025 / 2026 OOS / 5Y under Live & Orig scorers."""
    l2 = qh.attach_l2_seesaw_5y(w2b_pack["l2"])
    sc_live_base, bsev, km2 = qh.compute_l2_live_5y(l2, w_us_bear=6.0, min_bsev=0.0, use_seesaw=True)
    sc_nosw_base, _, _ = qh.compute_l2_live_5y(l2, w_us_bear=6.0, min_bsev=0.0, use_seesaw=False)
    sc2_orig0 = l2["old_score_uni"].to_numpy(float)
    sc2_orig_raw = l2["score_l2_orig"].to_numpy(float)
    sc2_orig_nob = sc2_orig0 + (bs.compute_buwen_scores(l2, drops={"A_bear"})["total"] - sc2_orig_raw) / qh.SD_L2 * 10.0

    rows: list[dict[str, Any]] = []
    # 1) Live Seesaw & Live NoSeesaw
    for fname, use_sw, s_base in [("L2_Live_Seesaw", True, sc_live_base), ("L2_Live_NoSeesaw", False, sc_nosw_base)]:
        s0, _, _ = qh.compute_l2_live_5y(l2, w_us_bear=0.0, use_seesaw=use_sw)
        s3, _, _ = qh.compute_l2_live_5y(l2, w_us_bear=3.0, use_seesaw=use_sw)
        s2, _, _ = qh.compute_l2_live_5y(l2, w_us_bear=2.0, use_seesaw=use_sw)
        ss, _, _ = qh.compute_l2_live_5y(l2, w_us_bear=6.0, min_bsev=0.5, use_seesaw=use_sw)
        s0_rec = _recenter_is(s0, s_base, km2, l2["dt"])
        for vtag, arr in [("00_Base_w6", s_base), ("01_Drop_Raw", s0), ("02_Drop_IS_Rec", s0_rec),
                          ("03_Half_w3", s3), ("04_Soft_w2", s2), ("05_SevereOnly_bsev>=0.5", ss)]:
            rows.append(_eval_leg_var(fname, vtag, l2, qh.apply_l2_c2_yield(l2, arr), km2, w2b_pack))
    # 2) L2_C2_Orig
    s_o_half = 0.5 * (sc2_orig0 + sc2_orig_nob)
    s_o_soft = (2.0 / 3.0) * sc2_orig_nob + (1.0 / 3.0) * sc2_orig0
    for vtag, arr in [("00_Base_w6", sc2_orig0), ("01_Drop_Raw", sc2_orig_nob),
                      ("02_Drop_IS_Rec", _recenter_is(sc2_orig_nob, sc2_orig0, km2, l2["dt"])),
                      ("03_Half_w3", s_o_half), ("04_Soft_w2", s_o_soft)]:
        rows.append(_eval_leg_var("L2_C2_Orig", vtag, l2, qh.apply_l2_c2_yield(l2, arr), km2, w2b_pack))

    # Cases table: every L2 candidate with bear_sev > 0 across 2021-2026
    sc_live_drop, _, _ = qh.compute_l2_live_5y(l2, w_us_bear=0.0, use_seesaw=True)
    sl_b = qh.apply_l2_c2_yield(l2, sc_live_base); sl_d = qh.apply_l2_c2_yield(l2, sc_live_drop)
    so_b = qh.apply_l2_c2_yield(l2, sc2_orig0); so_d = qh.apply_l2_c2_yield(l2, sc2_orig_nob)
    m_b = bsev > 0
    cases = pd.DataFrame({
        "dt": l2.loc[m_b, "dt"].astype(str),
        "period": np.where(l2.loc[m_b, "dt"] <= "2024-12-31", "Y21_24", np.where(l2.loc[m_b, "dt"] <= "2025-12-31", "Y2025", "OOS_2026")),
        "c6": l2.loc[m_b, "c6"].astype(str), "name": l2.loc[m_b, "name"].astype(str),
        "km2_c2_ok": km2[m_b], "bear_sev": np.round(bsev[m_b], 3),
        "smh_vs_ma20": np.round(l2.loc[m_b, "smh_vs_ma20"].fillna(0.0), 4),
        "smh_dd20": np.round(l2.loc[m_b, "smh_dd20"].fillna(0.0), 4),
        "sc_live_w6": np.round(sl_b[m_b], 2), "sc_live_drop": np.round(sl_d[m_b], 2),
        "live_flip_pass": (sl_b[m_b] < 70.0) & (sl_d[m_b] >= 70.0) & km2[m_b],
        "sc_orig_w6": np.round(so_b[m_b], 2), "sc_orig_drop": np.round(so_d[m_b], 2),
        "orig_flip_pass": (so_b[m_b] < 70.0) & (so_d[m_b] >= 70.0) & km2[m_b],
        "ex_simp2_r80%": np.round(l2.loc[m_b, "ex_simple2_r80"].astype(float) * 100.0, 2),
        "ex_v11_r80%": np.round(l2.loc[m_b, "ex_v11_r80"].astype(float) * 100.0, 2),
    }).sort_values(["dt", "c6"]).reset_index(drop=True)
    return pd.DataFrame(rows), cases


def _get_exact_l2_pre_c2_scores(df20: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Recover exact pre-C2-clamp score_uni for the few L2 rows clamped at 70.01 with us_bear_sev > 0."""
    m = (df20["sid"] == "s_20cm_l2_inst") & (df20["us_bear_sev"] > 0) & (df20["c2_yield_pen"] < 0) & (df20["score"] <= 70.0101)
    if not m.any():
        return {}
    import _w3a_live_mirror as lm
    stores = lm.load_live_stores()
    lm.load_live_stores_extra(stores)
    lm.precompute_daily_seesaw(stores)
    prev_m = {stores["all_dts"][i]: stores["all_dts"][i - 1] for i in range(1, len(stores["all_dts"]))}
    out = {}
    for bd in sorted(df20.loc[m, "buy_date"].astype(str).unique()):
        ctx = lm.build_ctx_for_day(stores, prev_m[bd], bd, mode="kpl_zsxq_fixed")
        res = lm.f20.score_l2_inst(ctx, params={"c2_rank_yield_pen": 0.0})
        for c in res["candidates"]:
            out[(bd, str(c["code"]).zfill(6))] = float(c["score_uni"])
    return out


def _adj_l2_abear(df20: pd.DataFrame, w_new: float, min_bsev: float, pre_c2_lu: dict[tuple[str, str], float]) -> pd.DataFrame:
    d = df20.copy()
    is_l2 = (d["sid"] == "s_20cm_l2_inst").to_numpy(bool)
    bsev = d["us_bear_sev"].fillna(0.0).to_numpy(float)
    w_eff = np.where(bsev >= min_bsev, w_new, 0.0)
    delta = (6.0 - w_eff) * bsev / qh.SD_L2 * 10.0
    sc = d["score"].astype(float).to_numpy(copy=True)
    c2p = d["c2_yield_pen"].fillna(0.0).to_numpy(float)
    for i in np.flatnonzero(is_l2 & (delta != 0.0)):
        if c2p[i] < 0.0:
            k = (str(d.at[i, "buy_date"])[:10], str(d.at[i, "code6"]).zfill(6))
            sc_pre = pre_c2_lu[k] if k in pre_c2_lu else (sc[i] - c2p[i])
            sc[i] = max(70.01, sc_pre + delta[i] + c2p[i])
        else:
            sc[i] += delta[i]
    d["score"] = sc
    return d


def _select_20cm_from_df(df20: pd.DataFrame, use_w1: bool, sw2_thr: int | None = None,
                         l1_w2dt: float = 0.0, l1_688: float = 0.0) -> pd.DataFrame:
    d = df20.copy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    st = d["sid"].astype(str).to_numpy()
    is_l1, is_l4 = (st == "s_20cm_l1_lowopen"), (st == "s_20cm_l4_v11")
    keep = np.ones(len(d), dtype=bool)
    if sw2_thr is not None:
        keep &= ~((is_l1 | is_l4) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= sw2_thr))
    if l1_w2dt != 0.0:
        sc[is_l1 & d["t1_wave2_dt"].eq(True).to_numpy(bool)] -= l1_w2dt
    if l1_688 != 0.0:
        sc[is_l1 & d["code6"].astype(str).str.zfill(6).str.startswith(("688", "689")).to_numpy(bool)] -= l1_688
    keep &= (sc >= 70.0)
    d["score"] = sc
    sub = d[keep].copy()
    if sub.empty:
        return sub
    if use_w1:
        sub = sub[~h7.build_filter_mask(sub, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)].copy()
        if sub.empty:
            return sub
    m_c2y = (sub["sid"] == "s_20cm_l2_inst") & sub["l2_c2_yield_elig"].eq(True) & (sub["c2_yield_pen"] == 0.0)
    if m_c2y.any():
        sub.loc[m_c2y, "score"] = np.maximum(70.01, sub.loc[m_c2y, "score"] - 5.0)
    sub["_ls"] = sub["score"] + np.where(sub["sid"] == "s_20cm_l2_inst", sub["l2_tiebreak_bonus"].fillna(0.0), 0.0)
    return sub.sort_values(["buy_date", "sid", "_ls", "tie_amt_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["buy_date", "sid"], keep="first").drop(columns=["_ls"]).reset_index(drop=True)


def run_l2_abear_s43(w2b_pack: dict[str, Any], w3a_pack: dict[str, Any], assets: dict[str, Any], dm: pd.DataFrame) -> pd.DataFrame:
    d30_9, d80_9 = w2b_pack["d30_9"].copy(), w2b_pack["d80_9"].copy()
    pre_c2_lu = _get_exact_l2_pre_c2_scores(w3a_pack["modes"]["kpl_zsxq_fixed"]["d80"])
    prio_9 = dict(s4.S42_PRIO)
    p421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
    rk_raw = s2b.make_custom_rank_key(prio_9, "s4_default", None)
    rk_421 = s2b.make_custom_rank_key(prio_9, "s4_default", p421)

    rows, diffs, lucks = [], [], []
    scopes = [
        ("TRUE_LIVE_S43", "on_disk", False, None, 0.0, 0.0, rk_raw),
        ("TRUE_LIVE_W1", "on_disk", True, None, 0.0, 0.0, rk_raw),
        ("LIVE_KPL_ZSXQ_FIXED", "kpl_zsxq_fixed", False, None, 0.0, 0.0, rk_raw),
        ("FIXED_Combo_bcde", "kpl_zsxq_fixed", True, 4, 6.0, 4.0, rk_421),
    ]
    for scope, md, uw1, swt, w2p, p688, rk in scopes:
        bk = None
        for vtag, wn, mb in [("00_Base_w6", 6.0, 0.0), ("01_Drop_Raw", 0.0, 0.0),
                             ("02_Half_w3", 3.0, 0.0), ("03_Soft_w2", 2.0, 0.0),
                             ("04_SevereOnly_bsev>=0.5", 6.0, 0.5)]:
            m30 = _adj_l2_abear(w3a_pack["modes"][md]["d30"], wn, mb, pre_c2_lu)
            m80 = _adj_l2_abear(w3a_pack["modes"][md]["d80"], wn, mb, pre_c2_lu)
            s30 = _select_20cm_from_df(m30, uw1, swt, w2p, p688)
            s80 = _select_20cm_from_df(m80, uw1, swt, w2p, p688)
            x30, x80 = _combine_s43(d30_9, s30, uw1), _combine_s43(d80_9, s80, uw1)
            bk = _run_and_record(assets, scope, vtag, x30, x80, rk, bk, rows, diffs, lucks, vtag != "00_Base_w6")
    out = pd.DataFrame(rows)
    if lucks:
        lk = pd.DataFrame(lucks)
        lk.to_csv(CUR / "q32_l2_abear_s43_luck.csv", index=False)
    if diffs:
        pd.DataFrame(diffs).to_csv(CUR / "q32_l2_abear_s43_diffs.csv", index=False)
    return out


def _make_b2_s43_rows(l4_extra: pd.DataFrame, assets: dict[str, Any], dm: pd.DataFrame, fee: float, mode: str) -> pd.DataFrame:
    """Build S4.3 rows for un-vetoed B2 candidates (>=2025-02-13) matching _cache_w3a_live_parity schema."""
    if l4_extra.empty:
        return pd.DataFrame()
    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    recs = []
    for r in l4_extra.itertuples(index=False):
        bd, c6, sd = str(r.dt)[:10], str(r.c6).zfill(6), str(r.sig_date)[:10]
        if bd < "2025-02-13":
            continue
        p1_d = -0.286 if mode == "on_disk" else float(r.old_p1_d)
        sc = 70.0 + (float(r.v11_score) - qh.THR_L4) / qh.SD_L4 * 10.0 + p1_d - float(r.b1_pen)
        if sc < 70.0 or (bool(r.c1k_below) and bool(r.old_ov)):
            continue
        dc = d20.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
        if not np.isfinite(ex["net_ret"]):
            continue
        recs.append({
            "buy_date": bd, "sig_date": sd, "code6": c6, "name": str(r.name),
            "sid": "s_20cm_l4_v11", "strategy": "20cm_l4_v11", "tier": "L4_V11_DeepOpen", "leg": "L4_V11_DeepOpen",
            "score": round(sc, 4), "passed": True, "leg_passed_rank": 1,
            "tie_amt_bps": float(r.tie_bps), "open_pct": round(float(r.open_ret) * 100.0, 4), "open_ret": float(r.open_ret),
            "plate": "", "b1_250": int(r.b1_250), "b1_pen": float(r.b1_pen),
            "l2_quad1_bonus": 0.0, "l2_nolead_pen": 0.0, "l2_tiebreak_bonus": 0.0, "c2_yield_pen": 0.0,
            "l2_c2_yield_elig": False, "us_bear_sev": 0.0, "l1_a2_delta": 0.0,
            "buy_hhmm": 925, "is_untrig": False, "d1_is_zt": bool(dc["is_zt"][dc["d2i"][bd]]),
            "exit_date": str(ex["exit_date"])[:10], "exit_hhmm": int(ex["exit_hhmm"]),
            "net_ret": float(ex["net_ret"]), "mtm_pairs_json": json.dumps(ex["mtm"]),
            "v11_branch": ex["branch"], "is_b2_multiday": bool(ex["is_b2"]),
            "ord_trig_today": bool(r.ord_trig_today), "space_10d100_t1": r.space_10d100_t1,
            "space_30d200_t1": r.space_30d200_t1, "reg_letter_10d": float(r.reg_letter_10d or 0.0),
            "zdjk_active": bool(r.zdjk_active), "sw2": str(r.sw2 or ""), "sw2_max_stk": float(r.sw2_max_stk or 0.0),
            "t1_wave2_dt": False, "mkt_ice_3d_max": int(r.mkt_ice_3d_max or 0),
        })
    return pd.DataFrame(recs)


def run_b2_agri_5y_and_s43(
    w2b_pack: dict[str, Any], w3a_pack: dict[str, Any], assets: dict[str, Any], dm: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import _wave1c_lib as wlib
    l4p = qh.rebuild_l4_pre_b2_5y(w2b_pack, assets)
    # Attach real PIT ABN & mkt_ice_3d_max for B2 rows >= 2025-01-01
    b2_15 = l4p[(l4p["b2_clean"] | l4p["in_bl"]) & (l4p["dt"] >= "2025-01-01")]
    if not b2_15.empty:
        abn_b2 = wlib.compute_pit_abn_for_pairs([(str(r.sig_date), str(r.c6)) for r in b2_15.itertuples(index=False)])
        abn_m = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in abn_b2.itertuples(index=False)}
        dm_m = {str(r.date)[:10]: int(r.mkt_ice_3d_max or 0) for r in dm.itertuples(index=False)}
    else:
        abn_m, dm_m = {}, {}

    # Parity check against w2b['l4']
    sub_chk = l4p[(~l4p["b2_clean"]) & (~l4p["in_bl"])]
    assert len(sub_chk) == len(w2b_pack["l4"]), f"L4 parity len mismatch {len(sub_chk)} vs {len(w2b_pack['l4'])}"
    c1k_ov_ok = (~(l4p["c1k_below"].fillna(False) & l4p["old_ov"].fillna(False))).to_numpy(bool)
    sc4 = l4p["old_score_uni"].to_numpy(float)
    b2_tr = l4p["b2_trad"].to_numpy(bool); b2_bs = l4p["b2_biosm"].to_numpy(bool)
    b2_cl = l4p["b2_clean"].to_numpy(bool); in_bl = l4p["in_bl"].to_numpy(bool)
    is_ag1 = l4p["is_agri_seed"].to_numpy(bool); is_ag2 = l4p["is_agri_all"].to_numpy(bool)

    rows_5y = []
    specs_5y = [
        ("00_B2_LiveProd(trad|biosm)", c1k_ov_ok & (~b2_cl)),
        ("01_B2_W2B(clean+bl)", c1k_ov_ok & (~b2_cl) & (~in_bl)),
        ("02_B2_Exempt_AgriSeed(农|种)", c1k_ov_ok & (~(b2_cl & (~is_ag1)))),
        ("03_B2_Exempt_AgriPasture(农|种|牧)", c1k_ov_ok & (~(b2_cl & (~is_ag2)))),
        ("04_B2_Drop_BioSm_Only", c1k_ov_ok & (~b2_bs)),
        ("05_No_B2_At_All", c1k_ov_ok),
    ]
    for vtag, km in specs_5y:
        rows_5y.append(_eval_leg_var("L4_PreB2", vtag, l4p, sc4, km, w2b_pack))

    # Cases table of all 35/29 B2 or BL rows
    c_mask = b2_cl | in_bl
    cases = l4p.loc[c_mask, ["dt", "c6", "name", "b2_trad", "b2_biosm", "in_bl", "is_agri_seed", "is_agri_all",
                             "full_fc", "v11_score", "old_score_uni", "c1k_below", "old_ov", "sw2", "sw2_max_stk",
                             "ex_v11_r80", "ex_v11_r30", "ex_v11_ed"]].copy()
    cases["period"] = np.where(cases["dt"] <= "2024-12-31", "Y21_24", np.where(cases["dt"] <= "2025-12-31", "Y2025", "OOS_2026"))
    cases["ex_v11_r80%"] = np.round(cases["ex_v11_r80"].astype(float) * 100.0, 2)
    cases["ex_v11_r30%"] = np.round(cases["ex_v11_r30"].astype(float) * 100.0, 2)
    cases["pass_uni"] = (cases["old_score_uni"] >= 70.0) & (~(cases["c1k_below"].fillna(False) & cases["old_ov"].fillna(False)))
    cases = cases.sort_values(["dt", "c6"]).reset_index(drop=True)

    # S4.3 audit (TRUE_LIVE_S43, TRUE_LIVE_W1, LIVE_KPL_ZSXQ_FIXED, FIXED_Combo_bcde)
    d30_9, d80_9 = w2b_pack["d30_9"].copy(), w2b_pack["d80_9"].copy()
    prio_9 = dict(s4.S42_PRIO)
    p421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
    rk_raw, rk_421 = s2b.make_custom_rank_key(prio_9, "s4_default", None), s2b.make_custom_rank_key(prio_9, "s4_default", p421)
    # Build injectable S4.3 rows for b2_clean >= 2025-02-13
    b2_only = l4p[b2_cl & (l4p["dt"] >= "2025-02-13")].copy()
    inj_cache: dict[tuple[str, float], pd.DataFrame] = {}
    for md in ("on_disk", "kpl_zsxq_fixed"):
        for fee in (0.0030, 0.0080):
            ex_df = _make_b2_s43_rows(b2_only, assets, dm, fee, md)
            if not ex_df.empty:
                for col in ("ord_trig_today", "ord_cnt_10d", "space_10d100_t1", "space_30d200_t1", "trig_10d100_today", "trig_30d200_today",
                            "sev_10d", "sev_prior_10d", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"):
                    ex_df[col] = [abn_m.get((str(r.sig_date), str(r.code6)), {}).get(col, np.nan if "space" in col else False) for r in ex_df.itertuples(index=False)]
                ex_df["mkt_ice_3d_max"] = [dm_m.get(str(r.sig_date), 0) for r in ex_df.itertuples(index=False)]
                re_clean = lambda s: re.sub(r"^(?:XD|XR|DR|\*?ST|S|\s)", "", str(s))
                ex_df["is_agri_seed"] = [bool(qh.RE_AGRI_SEED.search(re_clean(n))) for n in ex_df["name"]]
                ex_df["is_agri_all"] = [bool(qh.RE_AGRI_ALL.search(re_clean(n))) for n in ex_df["name"]]
            inj_cache[(md, fee)] = ex_df

    rows_s43, diffs_s43, lucks_s43 = [], [], []
    for scope, md, uw1, swt, w2p, p688, rk in [
        ("TRUE_LIVE_S43", "on_disk", False, None, 0.0, 0.0, rk_raw),
        ("TRUE_LIVE_W1", "on_disk", True, None, 0.0, 0.0, rk_raw),
        ("LIVE_KPL_ZSXQ_FIXED", "kpl_zsxq_fixed", False, None, 0.0, 0.0, rk_raw),
        ("FIXED_Combo_bcde", "kpl_zsxq_fixed", True, 4, 6.0, 4.0, rk_421),
    ]:
        bk = None
        for vtag, flt in [("00_B2_FullProd", "none"), ("01_Exempt_AgriSeed(农|种)", "seed"),
                          ("02_Exempt_AgriPasture(农|种|牧)", "all_agri"), ("03_Drop_All_B2", "all")]:
            for_s = []
            for fee, src9, base20 in [(0.0030, d30_9, w3a_pack["modes"][md]["d30"]), (0.0080, d80_9, w3a_pack["modes"][md]["d80"])]:
                ex_df = inj_cache[(md, fee)]
                if flt != "none" and not ex_df.empty:
                    sub_ex = ex_df[ex_df["is_agri_seed"]] if flt == "seed" else (ex_df[ex_df["is_agri_all"]] if flt == "all_agri" else ex_df)
                    m20 = pd.concat([base20, sub_ex.drop(columns=["is_agri_seed", "is_agri_all"], errors="ignore")], ignore_index=True)
                else:
                    m20 = base20
                sel20 = _select_20cm_from_df(m20, uw1, swt, w2p, p688)
                for_s.append(_combine_s43(src9, sel20, uw1))
            bk = _run_and_record(assets, scope, vtag, for_s[0], for_s[1], rk, bk, rows_s43, diffs_s43, lucks_s43, vtag != "00_B2_FullProd")
    if diffs_s43:
        pd.DataFrame(diffs_s43).to_csv(CUR / "q32_b2_agri_s43_diffs.csv", index=False)
    return pd.DataFrame(rows_5y), cases, pd.DataFrame(rows_s43)


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    w2b_pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    w3a_pack = pickle.load(open(CUR / "_cache_w3a_live_parity.pkl", "rb"))

    l2_5y, l2_cases = run_l2_abear_5y(w2b_pack)
    l2_5y.to_csv(CUR / "q32_l2_abear_5y.csv", index=False)
    l2_cases.to_csv(CUR / "q32_l2_abear_cases.csv", index=False)
    print(f"[Q3.2 L2 5Y DONE {time.time()-t0:.1f}s] rows={len(l2_5y)}, cases(bsev>0)={len(l2_cases)}", flush=True)

    l2_s43 = run_l2_abear_s43(w2b_pack, w3a_pack, assets, dm)
    l2_s43.to_csv(CUR / "q32_l2_abear_s43.csv", index=False)
    print(f"[Q3.2 L2 S4.3 DONE {time.time()-t0:.1f}s] rows={len(l2_s43)}", flush=True)

    b2_5y, b2_cases, b2_s43 = run_b2_agri_5y_and_s43(w2b_pack, w3a_pack, assets, dm)
    b2_5y.to_csv(CUR / "q32_b2_agri_5y.csv", index=False)
    b2_cases.to_csv(CUR / "q32_b2_agri_cases.csv", index=False)
    b2_s43.to_csv(CUR / "q32_b2_agri_s43.csv", index=False)
    print(f"[Q3.2 B2 DONE {time.time()-t0:.1f}s] 5Y={len(b2_5y)}, cases={len(b2_cases)}, s43={len(b2_s43)}", flush=True)

    print("\n=== Q3.2 L2 A_bear 5Y SUMMARY ===")
    c5 = ["leg", "variant", "Y21_24_n", "Y21_24_nav80x", "Y2025_n", "Y2025_nav80x", "OOS_2026_n", "OOS_2026_nav80x", "FULL_5Y_n", "FULL_5Y_nav80x", "FULL_5Y_ex3_80x", "FULL_5Y_mdd80%", "FULL_5Y_cal80"]
    print(l2_5y[c5].to_string(index=False))
    print("\n=== Q3.2 L2 A_bear S4.3 SUMMARY ===")
    cs = ["scope", "scheme", "drop_n", "add_n", "pure_bridge_adds", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_ex3x", "2Y_mdd", "2Y_cal"]
    print(l2_s43[cs].to_string(index=False))
    print("\n=== Q3.2 B2 5Y & S4.3 SUMMARY ===")
    print(b2_5y[c5].to_string(index=False))
    print(b2_s43[cs].to_string(index=False))


if __name__ == "__main__":
    main()
