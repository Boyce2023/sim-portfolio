#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_unfiltered_20cm_universe.py — Build complete 5Y unfiltered 20cm (L4/L2/L1) + duli20(2026-07+) cache."""
from __future__ import annotations

import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _w3_gate_lib import (
    OUT_DIR, QUAR, RD_OH, RD_PREV, SD_L1, SD_L2, SD_L4, SIM, THR_L1,
    apply_l2_m30_on_dict, build_d20_and_risk_5y, compute_days_since_peak_60d_pit, pwl, sim_20cm_exit_row,
)
from _w3_universe_builder import (
    compute_abn_batch_pit, compute_b1_250_batch, compute_zdjk_batch,
    load_pit_stores_5y, query_full_fund_cnt, query_kpl_act5_mon5, query_margin_elig,
)
from _w3_l2_l1_scorer import build_l2_l1_aux_stores, score_l2_row
import fast_20cm_ranglu_today as f20
import s44_rules_engine as eng


def _nz(val: Any, default: float = 0.0) -> float:
    return default if val is None or pd.isna(val) else float(val)


def _prep_sfc_20(st: dict[str, Any]) -> pd.DataFrame:
    sf = st["sf"]
    s20 = sf[sf["mkt"] == "20cm"].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = s20.groupby("code6", sort=False)
    for col in [
        "date", "is_st", "listed_days", "amt_yi", "is_zt", "is_yizi", "streak",
        "zt_cnt_60d", "seal_ratio", "lhb_inst_net_yi", "real_free_mcap_yi",
        "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "margin_elig", "ret",
    ]:
        s20["p_" + col] = g[col].shift(1)
    s20["exp_prev_dt"] = s20["date"].map(st["prev_dt"])
    s20["consec"] = s20["p_date"] == s20["exp_prev_dt"]
    s20["p_mkt20_zt"] = s20["p_date"].map(st["mkt20_zt"]).fillna(0).astype(int)
    s20["p_mkt10_zt"] = s20["p_date"].map(st["mkt10_zt"]).fillna(0).astype(int)
    s20["p_mkt_amt_yi"] = s20["p_date"].map(st["mkt_amt_yi"]).fillna(10000.0).astype(float)
    s20["is_yizi_open"] = s20["is_yizi"].eq(True) | (s20["open_ret"].fillna(0.0) >= 0.195)
    return s20


def _build_l4_universe(
    st: dict[str, Any], aux: dict[str, Any], s20: pd.DataFrame, cj: dict[str, Any],
    d20: dict[str, Any], mr: dict[str, bool], si: dict[tuple[str, str], float], cal_set: set[str],
    reg_cninfo_cache: dict[str, dict[str, dict[str, int]]],
) -> pd.DataFrame:
    # 1. Start from cj d21_80 + d25_80 L4 rows (with S4.5 F05/F08 upgrade)
    cj_parts = []
    for dk, is_live in (("d21_80", False), ("d25_80", True)):
        sub = cj[dk][cj[dk]["sid"] == "s_20cm_l4_v11"].copy().reset_index(drop=True)
        sub["is_live"] = is_live
        sub["in_cj"] = True
        sr = sub["sr"].to_numpy(float)
        yz = sub["yz20"].to_numpy(float)
        f_sr_s45 = pwl(sr, [0.099, 0.10, 0.15], [0.0, -2.5, -5.0])
        f_yz_s45 = np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0))
        d_uni = ((f_sr_s45 - sub["f_sr"].to_numpy(float)) + (f_yz_s45 - sub["f_yz20"].to_numpy(float))) / SD_L4 * 10.0
        sub["score_no_b1"] = sub["score"].to_numpy(float) + d_uni + sub["b1_pen"].fillna(0.0).to_numpy(float)
        sub["score"] = sub["score"].to_numpy(float) + d_uni
        sub["f_sr_s45"] = f_sr_s45
        sub["f_yz20_s45"] = f_yz_s45
        cj_parts.append(sub)
    df_cj = pd.concat(cj_parts, ignore_index=True)

    # 2. All raw SFC_PQ L4 candidates (2021-01-18..2026-12-14, open_ret in [-10%, -3%])
    m_raw = (
        (s20["date"] >= "2021-01-18") & (s20["date"] <= "2026-12-14") & s20["consec"]
        & s20["p_is_zt"].eq(True) & (s20["p_streak"] == 1) & (~s20["p_is_yizi"].eq(True))
        & (s20["p_amt_yi"] >= 1.0) & (~s20["p_is_st"].eq(True)) & (s20["p_listed_days"] > 10)
        & (~s20["is_yizi_open"]) & (s20["open_ret"] >= -0.10 - 1e-9) & (s20["open_ret"] <= -0.03 + 1e-9)
    )
    raw = s20.loc[m_raw].copy().reset_index(drop=True)
    raw["buy_date"] = raw["date"]
    raw["sig_date"] = raw["p_date"]

    cj_keys = set(zip(df_cj["buy_date"].astype(str), df_cj["code6"].astype(str).str.zfill(6)))
    miss = raw[~pd.Series(list(zip(raw["buy_date"], raw["code6"])), index=raw.index).isin(cj_keys)].copy().reset_index(drop=True)
    print(f"[L4] cj={len(df_cj)}, sfc_raw(-10..-3%)={len(raw)}, miss={len(miss)}", flush=True)

    miss_pairs = list(zip(miss["sig_date"], miss["code6"]))
    b1_map = compute_b1_250_batch(s20, miss_pairs)
    abn_map = compute_abn_batch_pit(miss_pairs)
    zd_map = compute_zdjk_batch(miss_pairs, st["nxt_dt"])

    miss_rows = []
    for r in miss.itertuples(index=False):
        bd, sd, c6 = str(r.buy_date), str(r.sig_date), str(r.code6).zfill(6)
        ex = sim_20cm_exit_row(d20, mr, si, c6, bd, "s_20cm_l4_v11", float(r.open_ret), cal_set)
        if ex is None:
            continue
        op = float(r.open_ret)
        _, r3, _, _ = aux["s20_lu"].get((sd, c6), (0.5, 0.0, 1.0, 0.0))
        dist3 = 0.30 - (r3 - float(st["sz_r3"].get(sd, 0.0)))
        rfm = float(r.p_real_free_mcap_yi) if pd.notna(r.p_real_free_mcap_yi) else 999.0
        zt60 = _nz(r.p_zt_cnt_60d, 0.0)
        sr = _nz(r.p_seal_ratio, 0.0)
        inst = _nz(r.p_lhb_inst_net_yi, 0.0)
        m10 = float(r.p_mkt10_zt)
        # yz20 on buy_date
        yz20 = float(cj_yz_lookup(s20, bd))
        f_op = -10.0 if op < -0.080 else (4.0 if -0.070 <= op <= -0.030 else 0.0)
        f_rfm = 4.0 if rfm <= 20.0 else 0.0
        f_d3 = 4.0 if dist3 >= 0.10 else 0.0
        f_z6 = 5.0 if zt60 >= 2.0 else 0.0
        f_sr = -5.0 if sr >= 0.15 else (float(pwl(sr, [0.10, 0.15], [-2.5, -5.0])) if sr >= 0.10 else 0.0)
        f_in = 5.0 if inst > 0.0 else 0.0
        f_m10 = 7.0 if m10 > 70.0 else (4.0 if m10 > 55.0 else 0.0)
        f_yz = -5.0 if yz20 >= 2.0 else (-3.0 if yz20 >= 1.0 else 0.0)
        is_mon = pd.Timestamp(bd).dayofweek == 0
        f_mon = -8.0 if is_mon else 0.0
        v11_sc = 70.0 + f_op + f_rfm + f_d3 + f_z6 + f_sr + f_in + f_m10 + f_yz + f_mon
        base_sc = 70.0 + (v11_sc - 76.0) / SD_L4 * 10.0
        _, act5, mon5, _, _ = query_kpl_act5_mon5(st, sd, c6)
        p1_d = 1.1 * (0.65 * float(pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0])) + 0.35 * float(pwl(mon5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0])))
        b1_250 = int(b1_map.get((sd, c6), 0))
        b1_pen = min(8.0, 4.0 * float(b1_250))
        sc_uni = round(base_sc + p1_d - b1_pen, 4)

        sp10, sp30 = abn_map.get((sd, c6), (100.0, 200.0))
        sw2_nm = st["sw2_static"].get(c6, "")
        sw2_mx = int(st["sw2_max_by_dt"].get((sd, sw2_nm), 0)) if sw2_nm else 0
        ice3 = int(st["ice_3d_map"].get(sd, 0))
        ov_veto = bool(st["c1k_below"].get(sd, False) and (c6 in st["ov_set"]))
        cnm = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", str(r.name or "").strip().replace(" ", ""))
        full_fc = query_full_fund_cnt(st, sd, c6)
        b2_trad = bool(f20.RE_TRAD.search(cnm))
        b2_biosm = bool(f20.RE_BIO.search(cnm)) and (full_fc < 15.0)
        if sd not in reg_cninfo_cache:
            reg_cninfo_cache[sd] = eng._cninfo_reg_10d_counts(sd)
        cn_r = reg_cninfo_cache[sd].get(c6, {})
        reg_let = max(int(_nz(r.p_reg_letter_10d, 0)), int(cn_r.get("reg_letter_10d", 0)))
        halt10 = max(int(_nz(r.p_halt_10d, 0)), int(cn_r.get("halt_10d", 0)))
        zdjk = bool(r.p_zdjk_active) or bool(zd_map.get((sd, c6), False))
        miss_rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": 925, "code6": c6, "name": str(r.name or c6),
            "sid": "s_20cm_l4_v11", "strategy": "20cm_l4_v11", "tier": "L4_V11_DeepOpen", "leg": "L4_V11_DeepOpen",
            "is_untrig": False, "is_live": bd >= "2025-01-01", "in_cj": False,
            "score": sc_uni, "score_no_b1": round(sc_uni + b1_pen, 4),
            "f_sr": f_sr, "f_sr_s45": f_sr, "f_yz20": f_yz, "f_yz20_s45": f_yz,
            "b1_250": b1_250, "b1_pen": b1_pen, "open_ret": op, "l4_open_ok": True,
            "tie_amt_bps": round(float(r.p_amt_yi or 0.0) / float(r.p_mkt_amt_yi) * 10000.0, 4),
            "sw2_max_stk": float(sw2_mx), "mkt_ice_3d_max": ice3, "is_ov_veto": ov_veto,
            "space_10d100_t1": sp10, "space_30d200_t1": sp30,
            "zdjk_active": zdjk, "reg_letter_10d": reg_let, "halt_10d": halt10, "tox_90d": bool(r.p_tox_90d),
            "b2_trad": b2_trad, "b2_biosm": b2_biosm, "b2_veto": b2_trad or b2_biosm,
            "prev_mkt20_zt": int(r.p_mkt20_zt), **ex,
        })

    df_miss = pd.DataFrame(miss_rows)
    # Attach missing SFC fields (p_mkt20_zt, tox_90d, margin_elig, b2_veto, reg/halt/zdjk) onto df_cj
    sfc_lu = s20.set_index(["date", "code6"])[
        ["p_mkt20_zt", "p_tox_90d", "p_margin_elig", "p_zdjk_active", "p_reg_letter_10d", "p_halt_10d"]
    ].to_dict("index")
    df_cj["prev_mkt20_zt"] = [int(sfc_lu.get((r.buy_date, r.code6), {}).get("p_mkt20_zt", 0)) for r in df_cj.itertuples(index=False)]
    df_cj["tox_90d"] = [bool(sfc_lu.get((r.buy_date, r.code6), {}).get("p_tox_90d", False)) for r in df_cj.itertuples(index=False)]
    df_cj["halt_10d"] = [int(_nz(sfc_lu.get((r.buy_date, r.code6), {}).get("p_halt_10d", 0), 0)) for r in df_cj.itertuples(index=False)]
    df_cj["b2_trad"] = False
    df_cj["b2_biosm"] = False
    df_cj["b2_veto"] = False

    df = pd.concat([df_cj, df_miss], ignore_index=True)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)

    # Strict PIT margin_elig & S5 E02
    df["t1_margin_elig"] = [
        query_margin_elig(st, r.sig_date, r.buy_date, r.code6, sfc_lu.get((r.buy_date, r.code6), {}).get("p_margin_elig"))
        for r in df.itertuples(index=False)
    ]
    df["s5_e02_val"] = [st["e02_map"].get((r.buy_date, r.code6), 0.0) for r in df.itertuples(index=False)]
    df["s5_mkt_amt_t"] = [float(st["mkt_amt_yi"].get(r.sig_date, 0.0)) / 10000.0 for r in df.itertuples(index=False)]
    df["s5_w15"] = [0.0 if amt < 1.3 else (0.5 if amt < 1.7 else (1.0 if amt < 2.0 else 1.5)) for amt in df["s5_mkt_amt_t"]]
    e02_pos = np.clip(df["s5_e02_val"].to_numpy(float) / 0.18644429296255208, 0.0, 1.0)
    df["s5_delta_e02"] = -8.0 * e02_pos * df["s5_w15"].to_numpy(float)

    # Gate boolean flags (True = passes gate)
    df["gate_f061"] = df["t1_margin_elig"].to_numpy(bool)
    df["gate_halt16"] = df["prev_mkt20_zt"].fillna(0).to_numpy(int) < 16
    df["gate_sw2"] = df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
    df["gate_ice3"] = df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3
    df["gate_ov"] = ~df["is_ov_veto"].fillna(False).to_numpy(bool)
    df["gate_b2"] = ~df["b2_veto"].fillna(False).to_numpy(bool)
    df["gate_a1"] = ~df["zdjk_active"].fillna(False).to_numpy(bool)
    df["gate_a2"] = df["reg_letter_10d"].fillna(0.0).to_numpy(float) == 0.0
    df["gate_halt10"] = df["halt_10d"].fillna(0).to_numpy(int) == 0
    df["gate_a3"] = df["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0
    df["gate_a4"] = df["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0
    df["gate_tox"] = ~df["tox_90d"].fillna(False).to_numpy(bool)
    df["gate_open"] = (df["open_ret"].to_numpy(float) >= -0.10 - 1e-9) & (df["open_ret"].to_numpy(float) <= -0.03 + 1e-9)
    return df.reset_index(drop=True)


_YZ20_CACHE: dict[str, int] = {}


def cj_yz_lookup(s20: pd.DataFrame, bd: str) -> int:
    if not _YZ20_CACHE:
        grp = s20[s20["p_is_zt"].eq(True) & (~s20["p_is_st"].eq(True)) & s20["is_yizi_open"]].groupby("date").size().to_dict()
        _YZ20_CACHE.update({str(k): int(v) for k, v in grp.items()})
    return _YZ20_CACHE.get(bd, 0)


def _build_l2_universe(
    st: dict[str, Any], aux: dict[str, Any], s20: pd.DataFrame, cj: dict[str, Any],
    d20: dict[str, Any], mr: dict[str, bool], si: dict[tuple[str, str], float], cal_set: set[str],
    reg_cninfo_cache: dict[str, dict[str, dict[str, int]]],
) -> pd.DataFrame:
    # 1. Start from cj d21_80 + d25_80 L2 rows (apply S4.5 rk_slope + attach both M30 and Simple2 exits)
    cj_parts = []
    for dk, is_live in (("d21_80", False), ("d25_80", True)):
        sub = cj[dk][cj[dk]["sid"] == "s_20cm_l2_inst"].copy().reset_index(drop=True)
        sub["is_live"] = is_live
        sub["in_cj"] = True
        rk_new = np.where(sub["amt_rk"] == 1, 1.0, np.where(sub["amt_rk"] == 2, 0.6, 0.3))
        old_rk = sub["rk_wt"].to_numpy(float)
        pz = sub["p_zt_cnt"].fillna(0.0).to_numpy(float)
        d_core = 3.0 * pwl(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - old_rk)
        sub["score_pre_c2"] = sub["score_pre_c2"].to_numpy(float) + d_core / SD_L2 * 10.0
        c2_el = sub["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
        sub["score"] = np.where((sub["score_pre_c2"] >= 70.0) & c2_el, np.maximum(70.01, sub["score_pre_c2"] - 5.0), sub["score_pre_c2"])
        sub["c2_yield_pen"] = np.where((sub["score_pre_c2"] >= 70.0) & c2_el, -5.0, 0.0)
        cj_parts.append(sub)
    df_cj = pd.concat(cj_parts, ignore_index=True)

    # Save Simple2 exit cols from cj, then compute M30 exit cols
    df_cj["ret_simp2"] = df_cj["net_ret"].astype(float)
    df_cj["ed_simp2"] = df_cj["exit_date"].astype(str).str[:10]
    df_cj["eh_simp2"] = df_cj["exit_hhmm"].astype(int)
    df_cj["mtm_simp2"] = df_cj["mtm_pairs_json"].astype(str)
    m30_recs = [
        apply_l2_m30_on_dict(r, d20.get(str(r["code6"]).zfill(6)), cal_set)
        for r in df_cj.to_dict("records")
    ]
    df_cj = pd.DataFrame(m30_recs)
    df_cj["ret_m30"] = df_cj["net_ret"].astype(float)
    df_cj["ed_m30"] = df_cj["exit_date"].astype(str).str[:10]
    df_cj["eh_m30"] = df_cj["exit_hhmm"].astype(int)
    df_cj["mtm_m30"] = df_cj["mtm_pairs_json"].astype(str)

    # 2. All raw SFC_PQ L2 candidates with inst >= 0.0 (covers 0.0, 0.3, 0.5, 0.8 + A1/A2/halt10/tox90/Dec26)
    m_raw = (
        (s20["date"] >= "2021-01-18") & (s20["date"] <= "2026-12-14") & s20["consec"]
        & s20["p_is_zt"].eq(True) & (~s20["p_is_st"].eq(True)) & (s20["p_listed_days"] > 20)
        & (~s20["is_yizi_open"]) & (s20["p_lhb_inst_net_yi"].fillna(-999.0) >= 0.0)
    )
    raw = s20.loc[m_raw].copy().reset_index(drop=True)
    raw["buy_date"] = raw["date"]
    raw["sig_date"] = raw["p_date"]
    raw["inst_net_yi"] = raw["p_lhb_inst_net_yi"].astype(float)

    cj_keys = set(zip(df_cj["buy_date"].astype(str), df_cj["code6"].astype(str).str.zfill(6)))
    miss = raw[~pd.Series(list(zip(raw["buy_date"], raw["code6"])), index=raw.index).isin(cj_keys)].copy().reset_index(drop=True)
    print(f"[L2] cj={len(df_cj)}, sfc_raw(inst>=0.0)={len(raw)}, miss={len(miss)}", flush=True)

    miss_pairs = list(zip(miss["sig_date"], miss["code6"]))
    abn_map = compute_abn_batch_pit(miss_pairs)
    zd_map = compute_zdjk_batch(miss_pairs, st["nxt_dt"])

    miss_rows = []
    for r in miss.itertuples(index=False):
        bd, sd, c6 = str(r.buy_date), str(r.sig_date), str(r.code6).zfill(6)
        ex_s = sim_20cm_exit_row(d20, mr, si, c6, bd, "s_20cm_l2_inst", float(r.open_ret), cal_set, apply_m30=False)
        if ex_s is None:
            continue
        ex_m = apply_l2_m30_on_dict({**ex_s, "buy_date": bd, "buy_hhmm": 925, "code6": c6}, d20.get(c6), cal_set)
        sc_res = score_l2_row(st, aux, r)
        sp10, sp30 = abn_map.get((sd, c6), (100.0, 200.0))
        if sd not in reg_cninfo_cache:
            reg_cninfo_cache[sd] = eng._cninfo_reg_10d_counts(sd)
        cn_r = reg_cninfo_cache[sd].get(c6, {})
        reg_let = max(int(_nz(r.p_reg_letter_10d, 0)), int(cn_r.get("reg_letter_10d", 0)))
        halt10 = max(int(_nz(r.p_halt_10d, 0)), int(cn_r.get("halt_10d", 0)))
        zdjk = bool(r.p_zdjk_active) or bool(zd_map.get((sd, c6), False))
        miss_rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": 925, "code6": c6, "name": str(r.name or c6),
            "sid": "s_20cm_l2_inst", "strategy": "20cm_l2_inst", "tier": "L2_Inst", "leg": "L2_Inst",
            "is_untrig": False, "is_live": bd >= "2025-01-01", "in_cj": False,
            "inst_net_yi": float(r.inst_net_yi), "open_ret": float(r.open_ret),
            "tie_amt_bps": round(float(r.p_amt_yi or 0.0) / float(r.p_mkt_amt_yi) * 10000.0, 4),
            "space_10d100_t1": sp10, "space_30d200_t1": sp30,
            "zdjk_active": zdjk, "reg_letter_10d": reg_let, "halt_10d": halt10, "tox_90d": bool(r.p_tox_90d),
            "l2_c2_ok": bool(sc_res["fund_same_chg"] < 8.0),
            **sc_res,
            "ret_simp2": float(ex_s["net_ret"]), "ed_simp2": ex_s["exit_date"], "eh_simp2": ex_s["exit_hhmm"], "mtm_simp2": ex_s["mtm_pairs_json"],
            "ret_m30": float(ex_m["net_ret"]), "ed_m30": ex_m["exit_date"], "eh_m30": ex_m["exit_hhmm"], "mtm_m30": ex_m["mtm_pairs_json"],
            "exit_date": ex_m["exit_date"], "exit_hhmm": ex_m["exit_hhmm"], "net_ret": float(ex_m["net_ret"]), "mtm_pairs_json": ex_m["mtm_pairs_json"],
        })

    sfc_lu = s20.set_index(["date", "code6"])[["p_lhb_inst_net_yi", "p_tox_90d", "p_halt_10d"]].to_dict("index")
    df_cj["inst_net_yi"] = [float(_nz(sfc_lu.get((r.buy_date, r.code6), {}).get("p_lhb_inst_net_yi"), r.inst)) for r in df_cj.itertuples(index=False)]
    df_cj["tox_90d"] = [bool(sfc_lu.get((r.buy_date, r.code6), {}).get("p_tox_90d", False)) for r in df_cj.itertuples(index=False)]
    df_cj["halt_10d"] = [int(_nz(sfc_lu.get((r.buy_date, r.code6), {}).get("p_halt_10d", 0), 0)) for r in df_cj.itertuples(index=False)]

    df = pd.concat([df_cj, pd.DataFrame(miss_rows)], ignore_index=True)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)

    df["gate_inst08"] = df["inst_net_yi"].to_numpy(float) >= 0.80
    df["gate_c2_fund8"] = np.where(df["buy_date"] < "2025-01-01", df["l2_c2_ok"].fillna(True).to_numpy(bool), df["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
    df["gate_a1"] = ~df["zdjk_active"].fillna(False).to_numpy(bool)
    df["gate_a2"] = df["reg_letter_10d"].fillna(0.0).to_numpy(float) == 0.0
    df["gate_halt10"] = df["halt_10d"].fillna(0).to_numpy(int) == 0
    df["gate_a3"] = df["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0
    df["gate_a4"] = df["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0
    df["gate_tox"] = ~df["tox_90d"].fillna(False).to_numpy(bool)
    return df.reset_index(drop=True)


def _build_l1_universe(
    st: dict[str, Any], aux: dict[str, Any], s20: pd.DataFrame, cj: dict[str, Any],
    w2b: dict[str, Any], d20: dict[str, Any], mr: dict[str, bool], si: dict[tuple[str, str], float],
    cal_set: set[str], reg_cninfo_cache: dict[str, dict[str, dict[str, int]]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    # 1. Start from cj d21_80 + d25_80 L1 rows, and apply exact T9a KPL_spb removal
    w2b_dir = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
    if str(w2b_dir) not in sys.path:
        sys.path.insert(0, str(w2b_dir))
    import step1_factor_and_exit_ablation as s2b1
    _l1_w2b = w2b["l1"].copy().reset_index(drop=True)
    _d_spb = s2b1._l1_rescore(_l1_w2b, "KPL_spb") - _l1_w2b["old_score_uni"].to_numpy(float)
    lu_l1 = {(str(r.dt)[:10], str(r.c6).zfill(6)): float(_d_spb[i]) for i, r in enumerate(_l1_w2b.itertuples(index=False))}

    cj_parts = []
    for dk, is_live in (("d21_80", False), ("d25_80", True)):
        sub = cj[dk][cj[dk]["sid"] == "s_20cm_l1_lowopen"].copy().reset_index(drop=True)
        sub["is_live"] = is_live
        sub["in_cj"] = True
        sub["score_with_spb"] = sub["score"].astype(float)
        d_arr = np.array([lu_l1.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), 0.0) for r in sub.itertuples(index=False)], float)
        sub["score"] = sub["score_with_spb"] + d_arr
        sub["spb_delta"] = d_arr
        cj_parts.append(sub)
    df_cj = pd.concat(cj_parts, ignore_index=True)

    # 2. Missing L1 candidates from SFC_PQ (2021-01-18..2026-12-14): elig_a (streak==1 & zt & ~yizi) or elig_b (kpl & d10_st>=2), non-yizi open
    m_all20 = (
        (s20["date"] >= "2021-01-18") & (s20["date"] <= "2026-12-14") & s20["consec"]
        & (~s20["p_is_st"].eq(True)) & (s20["p_listed_days"] > 10) & (s20["p_amt_yi"] >= 1.0)
    )
    cand_all = s20.loc[m_all20].copy().reset_index(drop=True)
    cand_all["buy_date"] = cand_all["date"]
    cand_all["sig_date"] = cand_all["p_date"]

    # Audit 09:25 yizi count among prev_is_zt streak==1 ~prev_is_yizi
    m_elig_a_all = cand_all["p_is_zt"].eq(True) & (cand_all["p_streak"] == 1) & (~cand_all["p_is_yizi"].eq(True))
    yizi0925_audit = {
        "l1_eliga_total": int(m_elig_a_all.sum()),
        "l1_eliga_yizi0925_unbuyable": int((m_elig_a_all & cand_all["is_yizi_open"]).sum()),
        "l1_eliga_yizi0925_2526": int((m_elig_a_all & cand_all["is_yizi_open"] & (cand_all["buy_date"] >= "2025-01-01")).sum()),
    }

    cand_non_yz = cand_all[~cand_all["is_yizi_open"]].copy().reset_index(drop=True)
    cj_keys = set(zip(df_cj["buy_date"].astype(str), df_cj["code6"].astype(str).str.zfill(6)))
    miss_raw = cand_non_yz[
        m_elig_a_all.loc[cand_non_yz.index]
        & (~pd.Series(list(zip(cand_non_yz["buy_date"], cand_non_yz["code6"])), index=cand_non_yz.index).isin(cj_keys))
    ].copy().reset_index(drop=True)

    # Filter miss_raw to rows that were blocked by A1/A2/halt10/tox90 OR date gaps (2025-01..02-12, >=2026-12-04)
    # Note: miss_raw may also include rows with open_ret etc., compute exact L1 score for all of them (only ~300 rows)
    print(f"[L1] cj={len(df_cj)}, extra_eliga_non_yz={len(miss_raw)}, yizi0925_audit={yizi0925_audit}", flush=True)
    miss_pairs = list(zip(miss_raw["sig_date"], miss_raw["code6"]))
    abn_map = compute_abn_batch_pit(miss_pairs)
    zd_map = compute_zdjk_batch(miss_pairs, st["nxt_dt"])

    miss_rows = []
    for r in miss_raw.itertuples(index=False):
        bd, sd, c6 = str(r.buy_date), str(r.sig_date), str(r.code6).zfill(6)
        ex = sim_20cm_exit_row(d20, mr, si, c6, bd, "s_20cm_l1_lowopen", float(r.open_ret), cal_set)
        if ex is None:
            continue
        op = float(r.open_ret)
        sr = _nz(r.p_seal_ratio, 0.5)
        zt60 = _nz(r.p_zt_cnt_60d, 0.0)
        pr1 = _nz(r.p_ret, 0.0)
        yz20 = float(cj_yz_lookup(s20, bd))
        pn, act5, mon5, spb, msg20 = query_kpl_act5_mon5(st, sd, c6)
        c2p, sm, d10_st = aux["cb10"].get((sd, pn), (0.0, 0.0, 0.0)) if pn else (0.0, 0.0, 0.0)
        demine = float(pwl(yz20, [0.0, 0.5, 1.5], [0.0, -2.0, -16.0]))
        a_op = float(pwl(op, [-0.10, -0.06, -0.04, -0.02, 0.0, 0.025, 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0]))
        a_sr = float(pwl(sr, [0.0, 0.05, 0.11, 0.22], [5.0, 4.0, 0.0, -6.0]))
        a_zt = float(pwl(zt60, [1.0, 2.0, 4.0], [-4.0, 4.0, 6.0]))
        a_yz = float(pwl(yz20, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0]))
        sc_a = a_op + a_sr + a_zt + a_yz
        k_mon_pts = float(pwl(mon5, [-0.03, -0.005, 0.0, 0.008, 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0])) if (bd >= "2025-02-13" and pn) else 0.0
        score_l1 = sc_a + k_mon_pts
        base_sc = 70.0 + (score_l1 - THR_L1) / SD_L1 * 10.0
        s_rel = float(pwl(act5, [0.0, 1.0, 2.5, 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0]))
        s_flw = float(pwl(mon5, [-0.02, 0.0, 0.015], [-0.8, 0.0, 1.0]))
        d_p1 = 2.2 * (0.65 * s_rel + 0.35 * s_flw)
        sc_uni = round(base_sc + d_p1, 4)

        sp10, sp30 = abn_map.get((sd, c6), (100.0, 200.0))
        sw2_nm = st["sw2_static"].get(c6, "")
        sw2_mx = int(st["sw2_max_by_dt"].get((sd, sw2_nm), 0)) if sw2_nm else 0
        ov_veto = bool(st["c1k_below"].get(sd, False) and (c6 in st["ov_set"]))
        if sd not in reg_cninfo_cache:
            reg_cninfo_cache[sd] = eng._cninfo_reg_10d_counts(sd)
        cn_r = reg_cninfo_cache[sd].get(c6, {})
        reg_let = max(int(_nz(r.p_reg_letter_10d, 0)), int(cn_r.get("reg_letter_10d", 0)))
        halt10 = max(int(_nz(r.p_halt_10d, 0)), int(cn_r.get("halt_10d", 0)))
        zdjk = bool(r.p_zdjk_active) or bool(zd_map.get((sd, c6), False))
        miss_rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": 925, "code6": c6, "name": str(r.name or c6),
            "sid": "s_20cm_l1_lowopen", "strategy": "20cm_l1_lowopen", "tier": "L1_LowOpen", "leg": "L1_LowOpen",
            "is_untrig": False, "is_live": bd >= "2025-01-01", "in_cj": False,
            "score": sc_uni, "score_with_spb": sc_uni, "spb_delta": 0.0,
            "open_ret": op, "elig_a": True, "elig_b": False,
            "a_yz20": a_yz, "yz20": yz20, "d_p2_siph": 0.0, "yz09": 0.0,
            "tie_amt_bps": round(float(r.p_amt_yi or 0.0) / float(r.p_mkt_amt_yi) * 10000.0, 4),
            "sw2_max_stk": float(sw2_mx), "is_ov_veto": ov_veto,
            "space_10d100_t1": sp10, "space_30d200_t1": sp30,
            "zdjk_active": zdjk, "reg_letter_10d": reg_let, "halt_10d": halt10, "tox_90d": bool(r.p_tox_90d),
            **ex,
        })

    sfc_lu = s20.set_index(["date", "code6"])[["p_tox_90d", "p_halt_10d"]].to_dict("index")
    df_cj["tox_90d"] = [bool(sfc_lu.get((r.buy_date, r.code6), {}).get("p_tox_90d", False)) for r in df_cj.itertuples(index=False)]
    df_cj["halt_10d"] = [int(_nz(sfc_lu.get((r.buy_date, r.code6), {}).get("p_halt_10d", 0), 0)) for r in df_cj.itertuples(index=False)]

    df = pd.concat([df_cj, pd.DataFrame(miss_rows)], ignore_index=True)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)

    # Compute days_since_peak_60d for F_Joint parity on ALL L1 rows
    dsp_map = compute_days_since_peak_60d_pit(list(zip(df["sig_date"], df["code6"])))
    df["days_since_peak_60d"] = [dsp_map.get((r.sig_date, r.code6), 0.0) for r in df.itertuples(index=False)]

    df["gate_sw2"] = df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
    # Note: production P0 applies is_ov_veto in M3 (>=2025), and fast_20cm_ranglu_today applies it in live
    df["gate_ov"] = ~df["is_ov_veto"].fillna(False).to_numpy(bool)
    df["gate_a1"] = ~df["zdjk_active"].fillna(False).to_numpy(bool)
    df["gate_a2"] = df["reg_letter_10d"].fillna(0.0).to_numpy(float) == 0.0
    df["gate_halt10"] = df["halt_10d"].fillna(0).to_numpy(int) == 0
    df["gate_a3"] = df["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0
    df["gate_a4"] = df["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0
    df["gate_tox"] = ~df["tox_90d"].fillna(False).to_numpy(bool)
    return df.reset_index(drop=True), yizi0925_audit


def _verify_p0_parity(df_l4: pd.DataFrame, df_l2: pd.DataFrame, df_l1: pd.DataFrame) -> None:
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    for nm, lo, hi, pk in [("M2", "2021-01-01", "2024-12-31", "v2_plus_a"), ("M3", "2025-02-13", "2026-12-03", "v3_plus_a")]:
        p_df = pools[pk]
        p_df = p_df[(p_df["buy_date"] >= lo) & (p_df["buy_date"] <= hi)]
        # L4 parity (before E02: compare against raw_b or verify all P0 L4 rows are inside our passing L4)
        l4_m = (
            df_l4["in_cj"] & (df_l4["buy_date"] >= lo) & (df_l4["buy_date"] <= hi)
            & (df_l4["score"] >= 70.0) & df_l4["gate_f061"] & df_l4["gate_halt16"]
            & df_l4["gate_sw2"] & df_l4["gate_ice3"] & df_l4["gate_ov"] & df_l4["gate_b2"]
            & df_l4["gate_a1"] & df_l4["gate_a2"] & df_l4["gate_a3"] & df_l4["gate_a4"] & df_l4["gate_tox"] & df_l4["gate_open"]
        )
        p4 = p_df[p_df["sid"] == "s_20cm_l4_v11"]
        k_our4 = set(zip(df_l4.loc[l4_m, "buy_date"], df_l4.loc[l4_m, "code6"]))
        k_p4 = set(zip(p4["buy_date"], p4["code6"]))
        assert k_p4.issubset(k_our4), f"{nm} L4 missing P0 rows: {k_p4 - k_our4}"

        # L2 parity
        l2_m = (
            df_l2["in_cj"] & (df_l2["buy_date"] >= lo) & (df_l2["buy_date"] <= hi)
            & (df_l2["score_pre_c2"] >= 70.0) & df_l2["gate_inst08"] & df_l2["gate_c2_fund8"]
            & df_l2["gate_a1"] & df_l2["gate_a2"] & df_l2["gate_a3"] & df_l2["gate_a4"]
        )
        s_l2 = df_l2.loc[l2_m].copy()
        s_l2["_ls"] = s_l2["score"] + s_l2["l2_tiebreak_bonus"].fillna(0.0)
        s_l2 = s_l2.sort_values(["buy_date", "_ls", "tie_amt_bps"], ascending=[True, False, False]).drop_duplicates(["buy_date"], keep="first")
        p2 = p_df[p_df["sid"] == "s_20cm_l2_inst"]
        m2 = s_l2[["buy_date", "code6", "ret_m30"]].merge(p2[["buy_date", "code6", "net_ret"]], on=["buy_date", "code6"], how="outer")
        assert (m2["ret_m30"].isna() | m2["net_ret"].isna()).sum() == 0, f"{nm} L2 mismatch: {len(s_l2)} vs {len(p2)}"

        # L1 parity
        l1_m = (
            df_l1["in_cj"] & (df_l1["buy_date"] >= lo) & (df_l1["buy_date"] <= hi)
            & (df_l1["score"] >= 70.0) & df_l1["gate_sw2"]
            & df_l1["gate_a1"] & df_l1["gate_a2"] & df_l1["gate_a3"] & df_l1["gate_a4"] & df_l1["gate_tox"]
        )
        if nm == "M3":
            l1_m &= df_l1["gate_ov"]
        s_l1 = df_l1.loc[l1_m].sort_values(["buy_date", "score", "tie_amt_bps"], ascending=[True, False, False]).drop_duplicates(["buy_date"], keep="first")
        p1 = p_df[p_df["sid"] == "s_20cm_l1_lowopen"]
        m1 = s_l1[["buy_date", "code6", "net_ret"]].merge(p1[["buy_date", "code6", "net_ret"]], on=["buy_date", "code6"], how="outer")
        assert (m1["net_ret_x"].isna() | m1["net_ret_y"].isna()).sum() == 0, f"{nm} L1 mismatch: {len(s_l1)} vs {len(p1)}"
        print(f"[PARITY {nm} PASS] L4(preE02)={len(k_our4)}->P0={len(k_p4)} | L2={len(s_l2)}==P0({len(p2)}) | L1={len(s_l1)}==P0({len(p1)})", flush=True)


def main() -> None:
    t0 = time.time()
    print("[Step1] Loading 5Y PIT stores & daily 20cm prices...", flush=True)
    st = load_pit_stores_5y()
    aux = build_l2_l1_aux_stores(st)
    s20 = _prep_sfc_20(st)
    d20, mr, si, all_dts, _ = build_d20_and_risk_5y()
    cal_set = set(all_dts)

    cj = pickle.load(open(QUAR / "rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache/_cache_joint.pkl", "rb"))
    w2b = pickle.load(open(QUAR / "rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))
    reg_cache: dict[str, dict[str, dict[str, int]]] = {}

    df_l4 = _build_l4_universe(st, aux, s20, cj, d20, mr, si, cal_set, reg_cache)
    df_l2 = _build_l2_universe(st, aux, s20, cj, d20, mr, si, cal_set, reg_cache)
    df_l1, yz_audit = _build_l1_universe(st, aux, s20, cj, w2b, d20, mr, si, cal_set, reg_cache)

    _verify_p0_parity(df_l4, df_l2, df_l1)

    # Load s_duli_20cm strictly for 2026-07+ (active window)
    d20_opt = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli20cm/opt_trades.parquet")
    d20_opt["buy_date"] = d20_opt["buy_date"].astype(str).str[:10]
    d20_opt["code6"] = d20_opt["code6"].astype(str).str.zfill(6)
    d20_h2 = d20_opt[d20_opt["buy_date"] >= "2026-07-01"].copy().reset_index(drop=True)

    d20_cand = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli20cm/_cache/duli20_norm020_cands.parquet")
    d20_cand["buy_date"] = d20_cand["buy_date"].astype(str).str[:10]
    d20_cand_h2 = d20_cand[(d20_cand["buy_date"] >= "2026-07-01") & (d20_cand["inst_1d_mkt1t_norm"] >= 0.50)].copy().reset_index(drop=True)

    pack = {
        "df_l4": df_l4, "df_l2": df_l2, "df_l1": df_l1,
        "yizi0925_audit": yz_audit,
        "duli20_h2_opt": d20_h2, "duli20_h2_cand": d20_cand_h2,
        "all_dts": all_dts, "hs300_map": cj["raw_pit"]["hs300_map"],
    }
    out_p = OUT_DIR / "_cache_w3_20cm_gates.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step1 DONE in {time.time()-t0:.1f}s] Saved {out_p.name} ({out_p.stat().st_size/1e6:.1f} MB) | L4={len(df_l4)}, L2={len(df_l2)}, L1={len(df_l1)}, Duli20_H2={len(d20_h2)}", flush=True)


if __name__ == "__main__":
    main()
