#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part1_shigh_boundary_slope.py — Fine boundary & soft-slope audit for s_high in Wave 5B."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

T2_DIR = Path(__file__).resolve().parent
if str(T2_DIR) not in sys.path:
    sys.path.insert(0, str(T2_DIR))

import _t2_common as t2  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
import step1_shigh_ablation as s1  # noqa: E402
import step4_family_merge_and_dual_s43 as s4m  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402


def sim_shigh_unbounded(c6: str, bd: str, op2: float, px_b: dict[str, Any], lu_5m: dict, cal_set: set[str]) -> dict[str, Any] | None:
    """Exact sim_shigh_candidate without op2 [-6.5%, +4.5%] hard veto (still enforces non-ZT/DT & 5m avail)."""
    dc = px_b["px_dict"].get(c6)
    if dc is None or bd not in dc["d2i"]:
        return None
    d2p = dc["d2i"][bd]
    n = len(dc["dates"])
    if d2p < 1 or d2p + 1 >= n:
        return None
    b_op = float(dc["open"][d2p])
    pre_adj = float(dc["ac"][d2p - 1]) / float(dc["adjf"][d2p])
    zt_px = float(np.floor(pre_adj * 1.10 * 100.0 + 0.5) / 100.0)
    dt_px = float(np.floor(pre_adj * 0.90 * 100.0 + 0.5) / 100.0)
    if b_op <= 0 or b_op >= zt_px - 0.011 or b_op <= dt_px + 0.011:
        return None
    if op2 >= 0.0:
        b_hhmm, b_px = 925, b_op
    else:
        ipx = round(b_op * 1.015, 2)
        if ipx >= zt_px - 0.011:
            return None
        arr_b = lu_5m.get((c6, bd))
        if arr_b is None or len(arr_b) == 0:
            return None
        hit_b, b_hhmm, b_px = False, 935, b_op
        for row in arr_b:
            if int(row[0]) > 1130:
                break
            if row[2] >= ipx:
                b_hhmm, b_px, hit_b = int(row[0]), float(max(row[1], ipx)), True
                break
        if not hit_b:
            return {"is_untrig": True, "buy_date": bd, "buy_hhmm": 935, "exit_date": bd, "exit_hhmm": 1130,
                    "net_ret_030": 0.0, "net_ret_080": 0.0, "mtm_030": [], "mtm_080": []}
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]

    def _run_zt(start_p: int) -> tuple[int, bool]:
        imm = False
        for step in range(1, 8):
            p = start_p + step
            if p >= n:
                break
            pl = w2c.hdc.double_dev_px_93(c6, dc, p, sh_map, sz_map)
            if dc["open"][p] >= pl:
                return p, True
            if dc["high"][p] >= pl:
                return p, False
            if not dc["is_zt"][p]:
                if (not imm) and (dc["close"][p] > dc["open"][p]):
                    imm = True
                    continue
                while p < n - 1 and dc["is_yizi_dt"][p]:
                    p += 1
                return p, False
        return min(start_p + 5, n - 1), False

    if dc["is_zt"][d2p]:
        ep, eo = _run_zt(d2p)
    else:
        p = min(d2p + 1, n - 1)
        while p < n - 1 and dc["is_yizi_dt"][p]:
            p += 1
        ep, eo = _run_zt(p) if dc["is_zt"][p] else (p, False)

    sealed_b = bool(dc["is_zt"][d2p])
    chained = (not sealed_b) and (ep > d2p + 1) and any(bool(dc["is_zt"][m]) for m in range(d2p + 1, ep))
    pl = w2c.hdc.double_dev_px_93(c6, dc, ep, sh_map, sz_map) if (sealed_b or chained) else 99999.0
    e_dt = str(dc["dates"][ep])
    if eo:
        e_hhmm, e_px = 925, float(dc["open"][ep])
    else:
        hit_dev, e_hhmm, e_px = False, 1500, float(dc["close"][ep])
        arr_e = lu_5m.get((c6, e_dt))
        if pl < 99990.0 and arr_e is not None and len(arr_e) > 0:
            for row in arr_e:
                if row[2] >= pl:
                    e_hhmm, e_px, hit_dev = int(row[0]), float(max(row[1], pl)), True
                    break
        if (not hit_dev) and pl < 99990.0 and float(dc["high"][ep]) >= pl:
            e_hhmm, e_px = 1030, float(pl)
        elif (not hit_dev) and bool(dc["is_dt"][ep]) and ep < n - 1:
            kd = ep + 1
            while kd < n - 1 and bool(dc["is_yizi_dt"][kd]):
                kd += 1
            ep, e_dt, e_hhmm, e_px = kd, str(dc["dates"][kd]), 925, float(dc["open"][kd])

    b_adj, e_adj = b_px * float(dc["adjf"][d2p]), e_px * float(dc["adjf"][ep])
    out: dict[str, Any] = {"is_untrig": False, "buy_date": bd, "buy_hhmm": int(b_hhmm), "exit_date": e_dt, "exit_hhmm": int(e_hhmm)}
    for tag, fee in [("030", 0.0030), ("080", 0.0080)]:
        nr = (e_adj / b_adj) * (1.0 - fee) - 1.0
        pairs, prev_adj = [], b_adj
        for tk in range(d2p, ep + 1):
            ds = str(dc["dates"][tk])
            if tk < ep:
                ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
                m = ac_t / prev_adj
                prev_adj = ac_t
            else:
                m = (e_adj * (1.0 - fee)) / prev_adj
            if cal_set is None or ds in cal_set:
                pairs.append([ds, float(m)])
        out[f"net_ret_{tag}"] = float(nr)
        out[f"mtm_{tag}"] = pairs
    return out


def prepare_shigh_unbounded(px_b: dict[str, Any], lu_5m: dict, cal_5y: list[str]) -> pd.DataFrame:
    """Load shigh_119_sim, attach exact continuous close_d1 & d1_low_ret, and simulate relaxed op2 rows."""
    hv = pd.read_pickle(t2.W2C_DIR / "_cache/shigh_119_sim.pkl").copy()
    sfc = pd.read_parquet(t2.SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "close", "low", "pre_close"])
    sfc["sig_date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(set(hv["code6"])) & sfc["sig_date"].isin(set(hv["sig_date"]))].drop_duplicates(["sig_date", "code6"])
    hv = hv.merge(sfc[["sig_date", "code6", "close", "low", "pre_close"]], on=["sig_date", "code6"], how="left")
    hv["close_d1"] = hv["close"].astype(float)
    hv["d1_low_ret"] = hv["low"].astype(float) / hv["pre_close"].astype(float) - 1.0

    cal_set = set(cal_5y)
    for idx, r in hv.iterrows():
        if not bool(r["sim_ok"]):
            sim = sim_shigh_unbounded(str(r["code6"]), str(r["buy_date"]), float(r["op2"]), px_b, lu_5m, cal_set)
            if sim is not None:
                hv.at[idx, "sim_ok"] = True
                for k, v in sim.items():
                    hv.at[idx, k] = v
    hv["base_minus_core"] = (
        hv["base_v51"].astype(float)
        - hv["f_brk_r10"].astype(float) - hv["f_n_zt"].astype(float)
        - hv["f_csi5"].astype(float) - hv["f_op2"].astype(float)
        - hv["f_price"].astype(float) - hv["f_turn_boards"].astype(float)
        - hv["f_lock_fmcap"].astype(float)
    )
    return hv


def score_and_filter_shigh(hv: pd.DataFrame, **kw: Any) -> pd.DataFrame:
    """Recompute s_high scores & vetoes under parameterized hard cutoffs or soft linear slopes."""
    d = hv[hv["sim_ok"]].copy()
    soft = kw.get("soft_mode")

    # 1. Core 7 continuous/step factors
    brk = d["brk_r10"].to_numpy(float)
    nzt = d["n_zt"].to_numpy(float)
    csi = d["csi5"].to_numpy(float)
    op2 = d["op2"].to_numpy(float)
    px = d["close_d1"].to_numpy(float)
    tb = d["turn_boards_cnt"].to_numpy(float)
    lk, fm = d["lock"].to_numpy(float), d["fmcap"].to_numpy(float)
    pion = d["m1_pion_sh_3d"].fillna(-1.0).to_numpy(float)

    if soft in ("slope_brk_r10", "slope_all_core"):
        f_brk = np.interp(brk, [0.10, 0.18, 0.25], [-8.0, 0.0, 12.0])
    else:
        b_thr = kw.get("brk_r10_thr", 0.20)
        f_brk = np.where(brk >= b_thr, 12.0, -8.0)

    if soft in ("slope_n_zt", "slope_all_core"):
        f_nzt = np.interp(nzt, [65.0, 82.5, 100.0], [10.0, 0.0, -10.0])
    else:
        nz_lo, nz_hi = kw.get("n_zt_lo", 70.0), kw.get("n_zt_hi", 95.0)
        f_nzt = np.where(nzt < nz_lo, 10.0, np.where(nzt >= nz_hi, -10.0, 0.0))

    if soft in ("slope_csi5", "slope_all_core"):
        f_csi = np.interp(csi, [-0.025, -0.005], [-10.0, 8.0])
    else:
        c_hi, c_lo = kw.get("csi5_hi", -0.005), kw.get("csi5_lo", -0.025)
        f_csi = np.where(csi >= c_hi, 8.0, np.where(csi < c_lo, -10.0, 0.0))

    if soft in ("slope_op2_red", "slope_op2_both", "slope_all_core"):
        # Smooth ramp: <0 -> +8; 0..2.5% -> +6; 2.5%..4.5% -> +6..0; >4.5%..6.5% -> 0..-10
        f_op2_pos = np.where(op2 <= 0.025, 6.0, np.interp(op2, [0.025, 0.045, 0.065], [6.0, 0.0, -10.0]))
    else:
        r_hi = kw.get("op2_red_hi", 0.025)
        f_op2_pos = np.where(op2 <= r_hi, 6.0, 0.0)

    if soft in ("slope_op2_green", "slope_op2_both", "slope_all_core"):
        # Smooth green ramp: [-5%,0%) -> +8; [-8.5%,-5%) -> +8..-10
        f_op2_neg = np.interp(op2, [-0.085, -0.050], [-10.0, 8.0])
    else:
        f_op2_neg = np.full(len(op2), 8.0)
    f_op2 = np.where(op2 < 0.0, f_op2_neg, f_op2_pos)

    if soft in ("slope_price", "slope_all_core"):
        f_px = np.interp(px, [20.0, 30.0, 40.0, 50.0], [5.0, 0.0, -10.0, -15.0])
    else:
        p_lo, p_hi = kw.get("price_lo", 20.0), kw.get("price_hi", 35.0)
        f_px = np.where(px <= p_lo, 5.0, np.where(px > p_hi, -10.0, 0.0))

    tb_hi, tb_lo = kw.get("tb_hi", 4), kw.get("tb_lo", 2)
    f_tb = np.where(tb >= tb_hi, 5.0, np.where(tb <= tb_lo, -5.0, 0.0))

    lf_thr = kw.get("lf_thr", 45.0)
    if soft in ("slope_lock_fmcap", "slope_all_core"):
        mx_lf = np.maximum(lk, fm) / lf_thr
        f_lf = np.interp(mx_lf, [0.70, 1.00], [-6.0, 6.0])
    else:
        f_lf = np.where((lk >= lf_thr) | (fm >= lf_thr), 6.0, -6.0)

    sc = d["base_minus_core"].to_numpy(float) + f_brk + f_nzt + f_csi + f_op2 + f_px + f_tb + f_lf
    thr = float(kw.get("thr", 88.0))
    if soft in ("slope_pion_sweet", "slope_all_core"):
        sw_pts = np.where((pion > 0.0) & (pion <= 0.28), np.interp(pion, [0.02, 0.04, 0.22, 0.28], [0.0, 6.0, 6.0, 0.0]), 0.0)
        sc = np.where(sc >= thr, sc + sw_pts, sc)
    else:
        p_lo_s, p_hi_s = kw.get("pion_lo", 0.04), kw.get("pion_hi", 0.22)
        in_sw = (pion > p_lo_s) & (pion <= p_hi_s)
        sw_b = float(kw.get("sweet_bonus", 6.0))
        if kw.get("sweet_uncond", False):
            sc = sc + np.where(in_sw, sw_b, 0.0)
        else:
            sc = np.where((sc >= thr) & in_sw, sc + sw_b, sc)

    op_min = kw.get("op2_min", -0.065)
    op_max = kw.get("op2_max", 0.045)
    if soft in ("slope_op2_red", "slope_op2_both", "slope_all_core"):
        op_max = max(op_max, 0.065)
    if soft in ("slope_op2_green", "slope_op2_both", "slope_all_core"):
        op_min = min(op_min, -0.085)

    veto = (
        (op2 > op_max) | (op2 < op_min)
        | d["s_reg"].fillna(False).to_numpy(bool) | d["tox"].fillna(False).to_numpy(bool)
        | (d["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (d["lh1"].fillna(0).to_numpy(float) >= 3)
        | d["us_drop_veto"].fillna(False).to_numpy(bool) | d["early_launch_veto"].fillna(False).to_numpy(bool)
        | (d["d1_to"].to_numpy(float) > kw.get("d1_to_max", 35.0))
        | (d["real_turn_pct"].to_numpy(float) > kw.get("real_to_max", 999.0))
        | d["zdjk_active"].fillna(False).to_numpy(bool) | (d["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
    )
    sel = d[(~veto) & (sc >= thr)].copy()
    sel["score"] = sc[(~veto) & (sc >= thr)]
    s_thr = float(kw.get("s_tier_thr", 96.0))
    sel["sid"] = "s_high"
    sel["strategy"] = "high"
    sel["tier"] = np.where(sel["score"] >= s_thr, "high_S(>=96)", "high_A(88-95)")
    return sel


def apply_cb_and_build_w5b(sel_raw: pd.DataFrame, prev_all: dict, ice_3d_map: dict, use_cb: bool = True, demote_thr: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sel = sel_raw.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    if use_cb:
        kept, cur_ed, cur_eh, cl, sk = [], "", 0, 0, False
        for idx, r in sel.iterrows():
            bd, bh = str(r["buy_date"]), int(r["buy_hhmm"])
            if cur_ed and ((bd < cur_ed) or (bd == cur_ed and bh <= cur_eh)):
                continue
            if bool(r["is_untrig"]):
                kept.append(idx)
                cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
                continue
            nr = float(r["net_ret_080"])
            if sk:
                cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
                if nr > 0:
                    sk, cl = False, 0
                continue
            kept.append(idx)
            cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
            if nr < -0.02:
                cl += 1
                if cl >= 2:
                    sk = True
            elif nr > 0:
                cl = 0
        sel_cb = sel.loc[kept].copy().reset_index(drop=True)
    else:
        sel_cb = sel

    h30 = pa.enrich_missing_pit_features([s1.to_s43_records(sel_cb, "030")], prev_all, ice_3d_map)[0]
    h80 = pa.enrich_missing_pit_features([s1.to_s43_records(sel_cb, "080")], prev_all, ice_3d_map)[0]
    for hdf in (h30, h80):
        if hdf.empty:
            continue
        hdf.drop(hdf.index[h7.build_filter_mask(hdf, t2.wb.W1_RULES, True)], inplace=True)
        if demote_thr is not None:
            low_m = hdf["score"].astype(float) < demote_thr
            hdf.loc[low_m, "sid"] = "s_high_low"
            hdf.loc[low_m, "tier"] = "high_B(soft)"
    return sel_cb, h30, h80


def run_decay_audit(hv: pd.DataFrame) -> pd.DataFrame:
    """Fine-grained probability decay buckets on non-vetoed sim_ok pool (and full op2/to pools)."""
    d_base = hv[hv["sim_ok"] & (~hv["s_reg"].fillna(False)) & (~hv["tox"].fillna(False)) & (hv["ex_reg5"].fillna(0) < 2)
                & (hv["lh1"].fillna(0) < 3) & (~hv["us_drop_veto"].fillna(False)) & (~hv["early_launch_veto"].fillna(False))
                & (~hv["zdjk_active"].fillna(False)) & (hv["reg_letter_10d"].fillna(0) == 0)].copy()
    d_trig = d_base[~d_base["is_untrig"].astype(bool)].copy()
    # Pool passing op2 & d1_to gates too
    d_gated = d_trig[(d_trig["op2"].between(-0.065, 0.045)) & (d_trig["d1_to"] <= 35.0)].copy()
    # Pool passing score>=88 except target factor: we evaluate on d_gated (and d_trig for op2/d1_to)
    pds = [("22_24", "2022-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-31"), ("ALL", "2022-01-01", "2026-12-31")]
    rows: list[dict[str, Any]] = []

    def _add(df_sub: pd.DataFrame, fname: str, bdefs: list[tuple[str, pd.Series]]) -> None:
        rows.extend(t2.eval_decay_buckets(df_sub, fname, bdefs, "net_ret_080", "buy_date", pds))

    _add(d_gated, "base_v51_score", [
        ("<82", d_gated["base_v51"] < 82), ("[82,84)", d_gated["base_v51"].between(82, 83.999)),
        ("[84,86)", d_gated["base_v51"].between(84, 85.999)), ("[86,88)", d_gated["base_v51"].between(86, 87.999)),
        ("[88,90)", d_gated["base_v51"].between(88, 89.999)), ("[90,92)", d_gated["base_v51"].between(90, 91.999)),
        ("[92,96)", d_gated["base_v51"].between(92, 95.999)), (">=96", d_gated["base_v51"] >= 96),
    ])
    d_op = d_trig[d_trig["d1_to"] <= 35.0]
    _add(d_op, "op2_buy_open", [
        ("<-6.5%", d_op["op2"] < -0.065), ("[-6.5%,-4%)", (d_op["op2"] >= -0.065) & (d_op["op2"] < -0.04)),
        ("[-4%,-2%)", (d_op["op2"] >= -0.04) & (d_op["op2"] < -0.02)), ("[-2%,0%)", (d_op["op2"] >= -0.02) & (d_op["op2"] < 0.0)),
        ("[0%,+1.5%]", (d_op["op2"] >= 0.0) & (d_op["op2"] <= 0.015)), ("(+1.5%,+2.5%]", (d_op["op2"] > 0.015) & (d_op["op2"] <= 0.025)),
        ("(+2.5%,+3.5%]", (d_op["op2"] > 0.025) & (d_op["op2"] <= 0.035)), ("(+3.5%,+4.5%]", (d_op["op2"] > 0.035) & (d_op["op2"] <= 0.045)),
        (">+4.5%", d_op["op2"] > 0.045),
    ])
    _add(d_gated, "close_d1_price", [
        ("<=10", d_gated["close_d1"] <= 10), ("(10,15]", d_gated["close_d1"].between(10.0001, 15)),
        ("(15,20]", d_gated["close_d1"].between(15.0001, 20)), ("(20,25]", d_gated["close_d1"].between(20.0001, 25)),
        ("(25,30]", d_gated["close_d1"].between(25.0001, 30)), ("(30,35]", d_gated["close_d1"].between(30.0001, 35)),
        ("(35,45]", d_gated["close_d1"].between(35.0001, 45)), (">45", d_gated["close_d1"] > 45),
    ])
    _add(d_gated, "n_zt", [
        ("<40", d_gated["n_zt"] < 40), ("[40,55)", (d_gated["n_zt"] >= 40) & (d_gated["n_zt"] < 55)),
        ("[55,70)", (d_gated["n_zt"] >= 55) & (d_gated["n_zt"] < 70)), ("[70,85)", (d_gated["n_zt"] >= 70) & (d_gated["n_zt"] < 85)),
        ("[85,95)", (d_gated["n_zt"] >= 85) & (d_gated["n_zt"] < 95)), (">=95", d_gated["n_zt"] >= 95),
    ])
    _add(d_gated, "csi5", [
        ("<-2.5%", d_gated["csi5"] < -0.025), ("[-2.5%,-1.5%)", (d_gated["csi5"] >= -0.025) & (d_gated["csi5"] < -0.015)),
        ("[-1.5%,-0.5%)", (d_gated["csi5"] >= -0.015) & (d_gated["csi5"] < -0.005)), ("[-0.5%,+1.0%)", (d_gated["csi5"] >= -0.005) & (d_gated["csi5"] < 0.01)),
        (">=+1.0%", d_gated["csi5"] >= 0.01),
    ])
    _add(d_gated, "brk_r10", [
        ("<10%", d_gated["brk_r10"] < 0.10), ("[10%,15%)", (d_gated["brk_r10"] >= 0.10) & (d_gated["brk_r10"] < 0.15)),
        ("[15%,20%)", (d_gated["brk_r10"] >= 0.15) & (d_gated["brk_r10"] < 0.20)), ("[20%,30%)", (d_gated["brk_r10"] >= 0.20) & (d_gated["brk_r10"] < 0.30)),
        (">=30%", d_gated["brk_r10"] >= 0.30),
    ])
    _add(d_gated, "turn_boards_cnt", [
        ("<=1", d_gated["turn_boards_cnt"] <= 1), ("2", d_gated["turn_boards_cnt"] == 2),
        ("3", d_gated["turn_boards_cnt"] == 3), ("4", d_gated["turn_boards_cnt"] == 4), (">=5", d_gated["turn_boards_cnt"] >= 5),
    ])
    mx_lf = np.maximum(d_gated["lock"].to_numpy(float), d_gated["fmcap"].to_numpy(float))
    _add(d_gated, "max_lock_fmcap", [
        ("<35", mx_lf < 35), ("[35,40)", (mx_lf >= 35) & (mx_lf < 40)), ("[40,45)", (mx_lf >= 40) & (mx_lf < 45)),
        ("[45,55)", (mx_lf >= 45) & (mx_lf < 55)), (">=55", mx_lf >= 55),
    ])
    _add(d_gated, "pion_sh_3d", [
        ("<=2%", d_gated["m1_pion_sh_3d"] <= 0.02), ("(2%,4%]", (d_gated["m1_pion_sh_3d"] > 0.02) & (d_gated["m1_pion_sh_3d"] <= 0.04)),
        ("(4%,8%]", (d_gated["m1_pion_sh_3d"] > 0.04) & (d_gated["m1_pion_sh_3d"] <= 0.08)), ("(8%,14%]", (d_gated["m1_pion_sh_3d"] > 0.08) & (d_gated["m1_pion_sh_3d"] <= 0.14)),
        ("(14%,22%]", (d_gated["m1_pion_sh_3d"] > 0.14) & (d_gated["m1_pion_sh_3d"] <= 0.22)), (">22%", d_gated["m1_pion_sh_3d"] > 0.22),
    ])
    d_to = d_trig[d_trig["op2"].between(-0.065, 0.045)]
    _add(d_to, "d1_to", [
        ("<=20%", d_to["d1_to"] <= 20), ("(20%,28%]", (d_to["d1_to"] > 20) & (d_to["d1_to"] <= 28)),
        ("(28%,35%]", (d_to["d1_to"] > 28) & (d_to["d1_to"] <= 35)), (">35%", d_to["d1_to"] > 35),
    ])
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ctx = t2.load_w5b_context()
    px_b = pickle.load(open(t2.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    lu_5m = w2c.load_5m_lookup()
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    hv = prepare_shigh_unbounded(px_b, lu_5m, cal_5y)

    # Parity check vs s1.make_shigh_records
    p_ref = s1.make_shigh_records(pd.read_pickle(t2.W2C_DIR / "_cache/shigh_119_sim.pkl"))
    p_new = score_and_filter_shigh(hv)
    assert len(p_ref) == len(p_new) and float((p_ref["score"].values - p_new["score"].values).max()) < 1e-9

    dec_df = run_decay_audit(hv)
    dec_df.to_csv(t2.T2_DIR / "part1_shigh_decay_curves.csv", index=False)

    # Build Wave 5B sweeps
    prev_all, ice_map = ctx["prev_all"], ctx["raw_pit"]["ice_3d_max"]
    _, base_h30, base_h80 = apply_cb_and_build_w5b(p_new, prev_all, ice_map, use_cb=True)
    dm2_30_b = pd.concat([ctx["d30_m2"][ctx["d30_m2"]["sid"] != "s_high"], base_h30[base_h30["buy_date"] < "2025-01-01"]], ignore_index=True)
    dm2_80_b = pd.concat([ctx["d80_m2"][ctx["d80_m2"]["sid"] != "s_high"], base_h80[base_h80["buy_date"] < "2025-01-01"]], ignore_index=True)
    dm3_30_b = pd.concat([ctx["d30_m3"][ctx["d30_m3"]["sid"] != "s_high"], base_h30[base_h30["buy_date"] >= "2025-01-01"]], ignore_index=True)
    dm3_80_b = pd.concat([ctx["d80_m3"][ctx["d80_m3"]["sid"] != "s_high"], base_h80[base_h80["buy_date"] >= "2025-01-01"]], ignore_index=True)

    rk2 = t2.s2b.make_custom_rank_key(ctx["pm2"], "s4_default", ctx["sp2"])
    rk3 = t2.s2b.make_custom_rank_key(ctx["pm3"], "s4_default", ctx["sp3"])
    br80_2 = t2.fe.run_daybyday_forward_mirror(ctx["assets"], dm2_80_b, rk2, ctx["cal_9s"], prev_all, ctx["raw_pit"]["hs300_map"], "080", ice_3d_map=ice_map)
    br80_3 = t2.fe.run_daybyday_forward_mirror(ctx["assets"], dm3_80_b, rk3, ctx["cal_l2"], prev_all, ctx["raw_pit"]["hs300_map"], "080", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=ctx["raw_pit"]["mkt_amt_t"], ice_3d_map=ice_map)

    specs: list[tuple[str, dict[str, Any], bool, float | None]] = [
        ("00_Wave5B_BASE_Ref", {}, True, None),
        ("01_SH_CB_PITBase", {}, True, None),
        ("02_SH_NoCB_PITBase", {}, False, None),
    ]
    for tv in (82, 84, 86, 87, 89, 90, 92, 94):
        specs.append((f"THR_{tv}", {"thr": float(tv)}, True, None))
    for stv in (92, 94, 98, 100, 999):
        specs.append((f"STIER_{stv}", {"s_tier_thr": float(stv)}, True, None))
    for v in (0.015, 0.020, 0.030, 0.035, 0.040, 0.045):
        specs.append((f"OP2_redHi_{v*100:.1f}", {"op2_red_hi": v}, True, None))
    for v in (0.025, 0.035, 0.055, 0.065, 0.080):
        specs.append((f"OP2_max_{v*100:.1f}", {"op2_max": v}, True, None))
    for v in (-0.030, -0.045, -0.055, -0.075, -0.085, -0.100):
        specs.append((f"OP2_min_{v*100:.1f}", {"op2_min": v}, True, None))
    for v in (15.0, 18.0, 22.0, 25.0, 30.0):
        specs.append((f"PX_lo_{v:.0f}", {"price_lo": v}, True, None))
    for v in (25.0, 30.0, 40.0, 45.0, 50.0, 999.0):
        specs.append((f"PX_hi_{v:.0f}", {"price_hi": v}, True, None))
    for v in (55.0, 65.0, 75.0, 80.0, 85.0):
        specs.append((f"NZT_lo_{v:.0f}", {"n_zt_lo": v}, True, None))
    for v in (80.0, 90.0, 100.0, 110.0, 999.0):
        specs.append((f"NZT_hi_{v:.0f}", {"n_zt_hi": v}, True, None))
    for v in (-0.015, -0.010, 0.0, 0.005):
        specs.append((f"CSI5_hi_{v*100:+.1f}", {"csi5_hi": v}, True, None))
    for v in (-0.035, -0.020, -0.015, -9.0):
        specs.append((f"CSI5_lo_{v*100:+.1f}", {"csi5_lo": v}, True, None))
    for v in (0.10, 0.15, 0.18, 0.22, 0.25, 0.30):
        specs.append((f"BRK_r10_{v*100:.0f}", {"brk_r10_thr": v}, True, None))
    for nm, kw in [("TB_hi3", {"tb_hi": 3}), ("TB_hi5", {"tb_hi": 5}), ("TB_lo1", {"tb_lo": 1}), ("TB_lo3", {"tb_lo": 3})]:
        specs.append((nm, kw, True, None))
    for v in (30.0, 35.0, 40.0, 50.0, 55.0):
        specs.append((f"LOCK_FM_{v:.0f}", {"lf_thr": v}, True, None))
    for v in (25.0, 30.0, 40.0, 45.0, 999.0):
        specs.append((f"D1TO_max_{v:.0f}", {"d1_to_max": v}, True, None))
    for lo, hi in [(0.0, 0.22), (0.02, 0.22), (0.03, 0.22), (0.06, 0.22), (0.04, 0.18), (0.04, 0.25), (0.04, 0.30), (0.04, 1.0)]:
        specs.append((f"SWEET_{lo*100:.0f}_{hi*100:.0f}", {"pion_lo": lo, "pion_hi": hi}, True, None))
    specs.append(("SWEET_uncond", {"sweet_uncond": True}, True, None))

    for sm in ("slope_op2_red", "slope_op2_green", "slope_op2_both", "slope_price", "slope_n_zt", "slope_csi5", "slope_brk_r10", "slope_lock_fmcap", "slope_pion_sweet", "slope_all_core"):
        specs.append((f"SOFT_{sm}", {"soft_mode": sm}, True, None))
        specs.append((f"SOFT_{sm}_NoCB", {"soft_mode": sm}, False, None))
    for tv in (84.0, 86.0):
        specs.append((f"SOFT_thr{int(tv)}_demoteP14", {"thr": tv}, True, 88.0))
        specs.append((f"SOFT_thr{int(tv)}_NoCB", {"thr": tv}, False, None))

    out_rows = []
    for nm, kw, cb_flag, dem_thr in specs:
        if nm == "00_Wave5B_BASE_Ref":
            r = t2.eval_w5b_variant(ctx, nm, ctx["d30_m2"], ctx["d80_m2"], ctx["d30_m3"], ctx["d80_m3"], do_strip=True, target_sid="s_high")
            r.update({"sh_5y_n": 41, "sh_5y_wr%": 70.7, "sh_5y_avg%": 6.13, "sh_5y_80x": 8.0})
            out_rows.append(r)
            continue
        sel = score_and_filter_shigh(hv, **kw)
        sel_cb, h30, h80 = apply_cb_and_build_w5b(sel, prev_all, ice_map, use_cb=cb_flag, demote_thr=dem_thr)

        pm2, pm3 = dict(ctx["pm2"]), dict(ctx["pm3"])
        if dem_thr is not None:
            pm2["s_high_low"] = 14.0
            pm3["s_high_low"] = 14.0

        dm2_30 = pd.concat([ctx["d30_m2"][ctx["d30_m2"]["sid"] != "s_high"], h30[h30["buy_date"] < "2025-01-01"]], ignore_index=True)
        dm2_80 = pd.concat([ctx["d80_m2"][ctx["d80_m2"]["sid"] != "s_high"], h80[h80["buy_date"] < "2025-01-01"]], ignore_index=True)
        dm3_30 = pd.concat([ctx["d30_m3"][ctx["d30_m3"]["sid"] != "s_high"], h30[h30["buy_date"] >= "2025-01-01"]], ignore_index=True)
        dm3_80 = pd.concat([ctx["d80_m3"][ctx["d80_m3"]["sid"] != "s_high"], h80[h80["buy_date"] >= "2025-01-01"]], ignore_index=True)

        r = t2.eval_w5b_variant(
            ctx, nm, dm2_30, dm2_80, dm3_30, dm3_80,
            base_m2=(dm2_80_b, br80_2), base_m3=(dm3_80_b, br80_3),
            pm2=pm2, pm3=pm3, do_strip=True, target_sid="s_high",
        )
        # Standalone executed s_high stats (after W1 & CB)
        sh_trig = sel_cb[~sel_cb["is_untrig"].astype(bool)]
        st = t2.summarize_rets(sh_trig["net_ret_080"].to_numpy(float), prefix="sh_5y_")
        r.update(st)
        out_rows.append(r)

    res_df = pd.DataFrame(out_rows)
    res_df.to_csv(t2.T2_DIR / "part1_shigh_w5b_sweeps.csv", index=False)
    print(f"[part1 DONE in {time.time()-t0:.1f}s] decay_rows={len(dec_df)}, sweep_rows={len(res_df)}")


if __name__ == "__main__":
    main()
