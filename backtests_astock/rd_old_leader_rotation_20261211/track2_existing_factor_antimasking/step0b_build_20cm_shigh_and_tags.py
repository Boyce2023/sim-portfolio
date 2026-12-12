#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0b_build_20cm_shigh_and_tags.py — Build 20cm L4/L2/L1, s_high (119 + 6Y raw) & attach strict-PIT tags to ALL 8 strategies."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
W2C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
W3A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill"
for _p in (OUT_DIR, W2B, W2C, W3A, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pit_universe_lib as pul  # noqa: E402
import _w2b_lib as w2b  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
import _q32_helpers as q32  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
from _unified_core import pwl as u_pwl, compute_unified_scores  # noqa: E402
from step2_s4_wave2_backtest import compute_a2_continuous_adj  # noqa: E402


def build_l4_df(w2b_pack: dict[str, Any], assets: dict[str, Any]) -> pd.DataFrame:
    l4 = q32.rebuild_l4_pre_b2_5y(w2b_pack, assets).copy().reset_index(drop=True)
    _, _, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    f_l4 = pdl_u.compute_v11_factors_and_score(l4, sz399107)
    for col in f_l4.columns:
        if col.startswith("v11_F"):
            l4[col] = f_l4[col].to_numpy(float)

    sr = l4["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    yz20 = l4["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    f05_s45 = np.where(sr < 0.10, 0.0, np.interp(sr, [0.10, 0.15], [-2.5, -5.0]))
    f08_s45 = np.where(yz20 >= 2.0, -5.0, np.where(yz20 >= 1.0, -3.0, 0.0))
    l4["v11_F05_sr_s45"] = f05_s45
    l4["v11_F08_yz20_s45"] = f08_s45
    v11_s45 = l4["v11_score"].to_numpy(float) - l4["v11_F05_seal_pen"].to_numpy(float) - l4["v11_F08_yizi20_pen"].to_numpy(float) + f05_s45 + f08_s45
    l4["v11_score_s45"] = v11_s45
    l4["s44_score"] = l4["old_score_uni"].to_numpy(float)
    l4["s45_score"] = 70.0 + (v11_s45 - q32.THR_L4) / q32.SD_L4 * 10.0 + l4["old_p1_d"].fillna(0.0).to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float)
    l4["s45_margin"] = l4["s45_score"] - 70.0
    l4["net_ret_030"] = l4["ret_use"].astype(float)
    l4["net_ret_080"] = (1.0 + l4["net_ret_030"]) / 0.997 * 0.992 - 1.0
    l4["ret_gross"] = (1.0 + l4["net_ret_030"]) / 0.997 - 1.0
    l4["gate_post_b2"] = (~l4["b2_clean"].fillna(False)) & (~l4["in_bl"].fillna(False))
    l4["gate_s45_non_margin"] = (
        l4["gate_post_b2"]
        & (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False)))
        & (l4["sw2_max_stk"].fillna(0) < 4)
        & (l4["mkt_ice_3d_max"].fillna(0) < 3)
        & (~l4["zdjk_active"].fillna(False))
        & (l4["reg_letter_10d"].fillna(0) == 0)
        & (l4["space_10d100_t1"].fillna(100.0) > 0.0)
        & (l4["space_30d200_t1"].fillna(200.0) > 18.0)
    )
    return l4


def build_l2_df(w2b_pack: dict[str, Any]) -> pd.DataFrame:
    l2 = q32.attach_l2_seesaw_5y(w2b_pack["l2"]).copy().reset_index(drop=True)
    sc_ref, _, _ = q32.compute_l2_live_5y(l2, w_us_bear=0.0, use_seesaw=True)

    has_z = (l2["dt"].astype(str).str[:10] >= "2025-02-13").to_numpy(bool)
    k_mon = l2["old_w1_mon5"].fillna(0.0).to_numpy(float)
    k_spb = l2["old_w1_spb"].eq(True).to_numpy(bool)
    k_msg20 = l2["old_w1_msg20"].fillna(0.0).to_numpy(float)
    op = l2["open_ret"].fillna(0.0).to_numpy(float)
    mp = l2["mcap_pct_20cm"].fillna(0.5).to_numpy(float)
    zt60 = l2["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    w250 = l2["prev_max_wave_250d"].fillna(0.0).to_numpy(float)
    pzt = l2["old_plate_prev_zt_cnt"].fillna(0.0).to_numpy(float)
    ark = l2["old_plate_amt_rk"].fillna(99.0).to_numpy(float)
    inst = l2["prev_lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
    zr60 = l2["zsxq_rep_solid_60d"].fillna(0.0).to_numpy(float)

    l2["atom_sc_b_kpl"] = np.where(has_z & l2["old_w1_mon5"].notna().to_numpy(bool), 5.0 * q32.pwl(k_mon, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85]) - np.where(k_spb, 2.0, 0.0), 0.0)
    l2["atom_sc_b_air"] = -np.where(has_z & (k_msg20 <= 1.0) & (op > 0.01), 2.0, 0.0)
    l2["atom_sc_c_micro"] = -3.5 * q32.pwl(mp, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0])
    l2["atom_sc_c_open"] = q32.pwl(op, [-0.06, -0.02, 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5])
    l2["atom_sc_d_zt60"] = 2.5 * 0.6 * q32.pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0])
    l2["atom_sc_d_w250"] = 2.5 * 0.4 * q32.pwl(w250, [0.15, 0.45, 1.0], [0.0, 0.5, 1.0])
    rk_wt_old = np.where(ark == 1, 1.0, np.where(ark == 2, 0.4, 0.0))
    rk_wt_s45 = np.where(ark == 1, 1.0, np.where(ark == 2, 0.6, 0.3))
    l2["atom_sc_d_core_old"] = 3.0 * q32.pwl(pzt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * rk_wt_old
    l2["atom_sc_d_core_s45"] = 3.0 * q32.pwl(pzt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * rk_wt_s45
    l2["atom_sc_d_inst"] = 2.0 * q32.pwl(inst, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0])
    l2["atom_sc_d_zsxq"] = np.where(has_z, 3.5 * q32.pwl(zr60, [0.0, 3.0, 10.0], [0.0, 0.5, 1.0]) * q32.pwl(mp, [0.0, 0.25, 0.60, 0.90], [0.0, 0.5, 1.0, 1.1]), 0.0)
    l2["atom_seesaw_uni"] = np.where(l2["prev_quad1"].to_numpy(int) == 1, 6.0, 0.0) - np.where(l2["t1_sec_leaders"].to_numpy(int) == 0, 6.0, 0.0)

    sc_l2_old = l2["atom_sc_b_kpl"] + l2["atom_sc_b_air"] + l2["atom_sc_c_micro"] + l2["atom_sc_c_open"] + l2["atom_sc_d_zt60"] + l2["atom_sc_d_w250"] + l2["atom_sc_d_core_old"] + l2["atom_sc_d_inst"] + l2["atom_sc_d_zsxq"]
    sc_uni_chk = 70.0 + (sc_l2_old - q32.THR_L2) / q32.SD_L2 * 10.0 + 0.5 + l2["old_d_p1"].fillna(0.0) + l2["old_d_p2"].fillna(0.0) + l2["d_p3a"].fillna(0.0) + l2["atom_seesaw_uni"]
    assert float(np.max(np.abs(sc_uni_chk - sc_ref))) < 1e-8, "L2 live score parity fail"

    sc_l2_s45 = sc_l2_old - l2["atom_sc_d_core_old"] + l2["atom_sc_d_core_s45"]
    sc_pre_c2 = 70.0 + (sc_l2_s45 - q32.THR_L2) / q32.SD_L2 * 10.0 + 0.5 + l2["old_d_p1"].fillna(0.0) + l2["old_d_p2"].fillna(0.0) + l2["d_p3a"].fillna(0.0) + l2["atom_seesaw_uni"]
    l2["s45_score_preC2"] = sc_pre_c2.to_numpy(float)
    l2["s45_score"] = q32.apply_l2_c2_yield(l2, l2["s45_score_preC2"].to_numpy(float))
    l2["s45_margin"] = l2["s45_score"] - 70.0
    l2["net_ret_030"] = l2["ret_use"].astype(float)
    l2["net_ret_080"] = (1.0 + l2["net_ret_030"]) / 0.997 * 0.992 - 1.0
    l2["ret_gross"] = (1.0 + l2["net_ret_030"]) / 0.997 - 1.0
    l2["gate_s45"] = (
        (l2["fund_same_chg"].fillna(0.0) < 8.0)
        & (l2["sw2_max_stk"].fillna(0) < 4)
        & (~l2["zdjk_active"].fillna(False))
        & (l2["reg_letter_10d"].fillna(0) == 0)
        & (l2["space_10d100_t1"].fillna(100.0) > 0.0)
        & (l2["space_30d200_t1"].fillna(200.0) > 18.0)
    )
    return l2


def build_l1_df(w2b_pack: dict[str, Any]) -> pd.DataFrame:
    l1 = w2b_pack["l1"].copy().reset_index(drop=True)
    op = l1["open_ret"].fillna(0.0).to_numpy(float)
    sr = l1["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    zt60 = l1["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    yz20 = l1["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    el_a, el_b = l1["old_elig_a"].fillna(False).to_numpy(bool), l1["old_elig_b"].fillna(False).to_numpy(bool)
    raw_b = l1["old_raw_b"].fillna(-10.0).to_numpy(float)
    l1["atom_a_op"] = u_pwl(op, [-0.10, -0.06, -0.04, -0.02, 0.0, 0.025, 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0])
    l1["atom_a_sr"] = u_pwl(sr, [0.0, 0.05, 0.11, 0.22], [5.0, 4.0, 0.0, -6.0])
    l1["atom_a_zt60"] = u_pwl(zt60, [1.0, 2.0, 4.0], [-4.0, 4.0, 6.0])
    l1["atom_yz20"] = u_pwl(yz20, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0])
    l1["atom_b_contrib"] = u_pwl(raw_b, [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    sol, mon = l1["old_k20_sol7"].fillna(0.0).to_numpy(float), l1["old_k20_mon5"].fillna(0.0).to_numpy(float)
    flk, spb = l1["old_k20_flk5"].fillna(0.5).to_numpy(float), l1["old_k20_spb"].fillna(False).to_numpy(bool)
    has_k = l1["old_k20_sol7"].notna().to_numpy(bool)
    l1["atom_kpl_sol"] = np.where(has_k, u_pwl(sol, [0.0, 40.0, 80.0, 140.0], [-1.5, 0.0, 4.5, 6.5]), 0.0)
    l1["atom_kpl_mon"] = np.where(has_k, u_pwl(mon, [-0.03, -0.005, 0.0, 0.008, 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0]), 0.0)
    l1["atom_kpl_flk"] = np.where(has_k, u_pwl(flk, [0.15, 0.35, 0.50, 0.75], [2.5, 1.0, -1.5, -4.5]), 0.0)
    l1["atom_kpl_spb"] = np.where(has_k & spb, -4.0, 0.0)
    tmp = l1.copy()
    tmp["kpl_ind_money_confirm_5d"] = l1["old_k20_mon5"]
    tmp["kpl_spiral_break_flag"] = l1["old_k20_spb"]
    l1["atom_a2"] = np.where((l1["dt"] >= "2025-02-13").to_numpy(bool), compute_a2_continuous_adj(tmp), 0.0)
    l1["s45_score"] = l1["old_score_uni"].to_numpy(float)
    l1["s45_margin"] = l1["s45_score"] - 70.0
    l1["net_ret_030"] = l1["ret_use"].astype(float)
    l1["net_ret_080"] = (1.0 + l1["net_ret_030"]) / 0.997 * 0.992 - 1.0
    l1["ret_gross"] = (1.0 + l1["net_ret_030"]) / 0.997 - 1.0
    l1["gate_s45"] = (
        (el_a | el_b)
        & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False)))
        & (l1["sw2_max_stk"].fillna(0) < 4)
        & (~l1["zdjk_active"].fillna(False))
        & (l1["reg_letter_10d"].fillna(0) == 0)
        & (l1["space_10d100_t1"].fillna(100.0) > 0.0)
        & (l1["space_30d200_t1"].fillna(200.0) > 18.0)
    )
    return l1


def build_shigh_dfs(panel: pd.DataFrame, cal_panel: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sh = pickle.load(open(W2C / "_cache/shigh_119_sim.pkl", "rb")).copy()
    sh["sig_date"] = sh["sig_date"].astype(str).str[:10]
    sh["buy_date"] = sh["buy_date"].astype(str).str[:10]
    sh["dt"] = sh["buy_date"]
    sh["c6"] = sh["code6"].astype(str).str.zfill(6)
    sh["s45_score"] = sh["base_v51"].astype(float)
    sh["s45_score_w_sweet"] = np.where((sh["base_v51"] >= 88.0) & sh["in_pion_sweet"].fillna(False), sh["base_v51"] + 6.0, sh["base_v51"])
    sh["s45_margin"] = sh["s45_score"] - 88.0
    sh["s45_veto"] = (
        (sh["op2"] > 0.045) | (sh["op2"] < -0.065)
        | sh["s_reg"].fillna(False).astype(bool) | sh["tox"].fillna(False).astype(bool)
        | (sh["ex_reg5"].fillna(0) >= 2) | (sh["lh1"].fillna(0) >= 3)
        | sh["us_drop_veto"].fillna(False).astype(bool) | sh["early_launch_veto"].fillna(False).astype(bool)
        | (sh["d1_to"].fillna(0.0) > 35.0)
        | sh["zdjk_active"].fillna(False).astype(bool) | (sh["reg_letter_10d"].fillna(0) > 0)
        | (sh["space_10d100_t1"].fillna(100.0) <= 0.0) | (sh["space_30d200_t1"].fillna(200.0) <= 18.0)
    )
    sh["pass_s45_base"] = sh["sim_ok"].astype(bool) & (~sh["s45_veto"]) & (sh["s45_score"] >= 88.0)

    # Rebuild 6Y Pool A+B superset (2021-01-04..2026-12-03) and simulate missing rows cleanly
    p = panel[(panel["mkt"].isin(["SH10", "SZ10"])) & (~panel["is_st"].fillna(False)) & (panel["listed_days"].fillna(999) > 20)].copy()
    p = p.sort_values(["code6", "date"]).reset_index(drop=True)
    sy = p["is_yizi"].astype(int)
    p["yz_streak"] = sy.groupby([p["code6"], (sy != p.groupby("code6")["is_yizi"].shift().fillna(False)).cumsum()]).cumsum() * sy
    for col_s, col_d in [("streak", "prev_streak"), ("yz_streak", "prev_yz_streak"), ("is_zt", "prev_is_zt"), ("date", "prev_dt")]:
        p[col_d] = p.groupby("code6")[col_s].shift(1)
    p["prev_streak"] = p["prev_streak"].fillna(0)
    p["prev_yz_streak"] = p["prev_yz_streak"].fillna(0)
    p["prev_is_zt"] = p["prev_is_zt"].fillna(False)

    g_d0 = p[p["is_zt"]].groupby("date")
    d0_max_stk = g_d0["streak"].max().to_dict()
    d0_cnt_top = g_d0.apply(lambda g: int((g["streak"] == g["streak"].max()).sum()), include_groups=False).to_dict()

    def _pb_info(g: pd.DataFrame) -> tuple[int, int]:
        mb = g["streak"].max()
        if not (g.loc[g["streak"] == mb, "yz_streak"] >= 3).all():
            return (0, 0)
        ny = g[(g["streak"] < mb) & (g["streak"] >= 4) & (g["yz_streak"] < 3)]
        if ny.empty:
            return (0, 0)
        ms = int(ny["streak"].max())
        return (ms, int((ny["streak"] == ms).sum()))

    d0_pb = g_d0.apply(_pb_info, include_groups=False).to_dict()
    p["d0_mb"] = p["prev_dt"].map(d0_max_stk).fillna(0)
    p["d0_top_n"] = p["prev_dt"].map(d0_cnt_top).fillna(99)
    p["d0_pb_s"] = p["prev_dt"].map(lambda d: d0_pb.get(d, (0, 0))[0])
    p["d0_pb_n"] = p["prev_dt"].map(lambda d: d0_pb.get(d, (0, 0))[1])
    in_pa = p["prev_is_zt"] & (p["prev_streak"] >= 4) & (p["prev_streak"] == p["d0_mb"]) & (p["d0_top_n"] <= 2)
    in_pb = p["prev_is_zt"] & (p["prev_streak"] >= 4) & (p["prev_streak"] == p["d0_pb_s"]) & (p["d0_pb_n"] <= 2) & (p["prev_yz_streak"] < 3)
    cand_d1 = p[(in_pa | in_pb) & (~p["is_zt"]) & (p["close"] > p["open"]) & (p["date"] >= "2021-01-04") & (p["date"] <= "2026-12-02")].copy()
    cand_d1["pool"] = np.where(in_pa.loc[cand_d1.index], "PoolA", "PoolB")

    # Map buy_date (next trading day) & simulate any rows absent from sh119
    c_dts = sorted(cal_panel)
    nxt_m = {c_dts[i]: c_dts[i + 1] for i in range(len(c_dts) - 1)}
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    lu_5m = w2c.load_5m_lookup()
    cal_6y = [d for d in sorted(px_b["sh_map"].keys()) if "2021-01-04" <= d <= "2026-12-04"]

    kpl_zt = defaultdict(list)
    with open(SIM / "data/kpl_plates_2018_2026_merged.jsonl", encoding="utf-8") as f:
        for ln in f:
            obj = json.loads(ln)
            ds = str(obj.get("date", ""))[:10]
            for pl in obj.get("plates", []):
                pn = str(pl.get("plate") or "")
                for st in pl.get("stocks", []):
                    kpl_zt[str(st[0]).strip().split(".")[0].zfill(6)].append((ds, pn))

    sh_lu = {(r["sig_date"], r["c6"]): r for r in sh.to_dict("records")}
    rows6 = []
    for r in cand_d1.itertuples(index=False):
        sd, c6 = str(r.date)[:10], str(r.code6).zfill(6)
        if (sd, c6) in sh_lu:
            rec = dict(sh_lu[(sd, c6)])
            rec["in_sh119"] = True
            rows6.append(rec)
            continue
        bd = nxt_m.get(sd, "")
        dc = px_b["px_dict"].get(c6)
        if not bd or dc is None or bd not in dc["d2i"] or sd not in dc["d2i"]:
            continue
        b_i, d_i = dc["d2i"][bd], dc["d2i"][sd]
        pre_adj = float(dc["ac"][d_i]) / float(dc["adjf"][b_i])
        op2 = float(dc["open"][b_i]) / pre_adj - 1.0 if pre_adj > 0 else 9.0
        sim = w2c.sim_shigh_candidate(c6, bd, op2, px_b, lu_5m, cal_set=set(cal_6y))
        if sim is None:
            continue
        # Minimal PIT score approx for non-sh119 rows
        d0_s = str(r.prev_dt)[:10]
        pzt = [x for x in kpl_zt.get(c6, []) if x[0] < d0_s]
        d0_ts = pd.Timestamp(d0_s)
        is_nf = sum(1 for x in pzt if (d0_ts - pd.Timestamp(x[0])).days <= 365) == 0
        hp = {x[1] for x in pzt if 45 <= (d0_ts - pd.Timestamp(x[0])).days <= 500}
        ct = next((x[1] for x in kpl_zt.get(c6, []) if x[0] == d0_s), "")
        fk_thm = 0 if (is_nf or not ct) else (3 if ct in hp else -5)
        rows6.append({
            "sig_date": sd, "buy_date": bd, "dt": bd, "c6": c6, "code6": c6, "name": str(r.name),
            "pool": r.pool, "op2": op2, "d1_to": float(r.turn_pct or 0.0), "amt_yi": float(r.amt_yi or 0.0),
            "tie_amt_bps": float(r.amt_yi or 10.0), "f_kpl_theme": fk_thm, "f_kpl_hist": 0,
            "s45_score": np.nan, "s45_margin": np.nan, "s45_veto": False, "pass_s45_base": False,
            "in_sh119": False, "sim_ok": True, **sim,
        })
    sh6 = pd.DataFrame(rows6)
    sh6["s45_score"] = sh6.get("s45_score", np.nan)
    return sh, sh6


def _merge_tags(df: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["sig_date"] = d["sig_date"].astype(str).str[:10]
    d["c6"] = d["c6"].astype(str).str.zfill(6)
    drop_ov = [c for c in tags.columns if c not in ("sig_date", "c6") and c in d.columns]
    if drop_ov:
        d = d.drop(columns=drop_ov)
    m = d.merge(tags, on=["sig_date", "c6"], how="left")
    m["is_overhead_trapped"] = m["close_vs_high120"].le(0.85).fillna(False)
    m["is_new_high_brk"] = m["close_vs_high120"].ge(0.95).fillna(False)
    m["prior_zt60_ge1"] = m["prior_zt_60d"].fillna(0).astype(int) >= 1
    m["year_grp"] = np.where(m["dt"].astype(str).str[:4] <= "2024", "21_24", np.where(m["dt"].astype(str).str[:4] == "2025", "2025", "2026"))
    return m


def main() -> None:
    t0 = time.time()
    r12 = pickle.load(open(CACHE_DIR / "raw_1to2.pkl", "rb"))
    r23 = pickle.load(open(CACHE_DIR / "raw_2to3.pkl", "rb"))
    r34 = pickle.load(open(CACHE_DIR / "raw_3to4.pkl", "rb"))
    r45 = pickle.load(open(CACHE_DIR / "raw_4to5.pkl", "rb"))

    w2b_pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    assets = ydl.load_all_assets()
    l4 = build_l4_df(w2b_pack, assets)
    l2 = build_l2_df(w2b_pack)
    l1 = build_l1_df(w2b_pack)
    print(f"[20cm built in {time.time()-t0:.1f}s] L4={len(l4)}, L2={len(l2)}, L1={len(l1)}", flush=True)

    panel, cal_panel, _ = pul.load_full_pit_daily()
    sh119, sh6 = build_shigh_dfs(panel, cal_panel)
    print(f"[s_high built in {time.time()-t0:.1f}s] sh119={len(sh119)} (sim_ok={sh119['sim_ok'].sum()}), sh6={len(sh6)}", flush=True)

    all_dfs = {"1to2": r12, "2to3": r23, "3to4": r34, "4to5": r45, "l4": l4, "l2": l2, "l1": l1, "shigh_119": sh119, "shigh_6y": sh6}
    pairs = set()
    for d in all_dfs.values():
        for sd, c6 in zip(d["sig_date"].astype(str).str[:10], d["c6"].astype(str).str.zfill(6)):
            if len(sd) == 10 and len(c6) == 6:
                pairs.add((sd, c6))
    print(f"[PIT tagging {len(pairs)} unique pairs...]", flush=True)
    tags = pul.attach_pit_tags_for_pairs(panel, cal_panel, sorted(pairs))
    tags.to_parquet(CACHE_DIR / "pit_tags_master.parquet", index=False)

    tagged = {k: _merge_tags(v, tags) for k, v in all_dfs.items()}
    # Populate F061 pass flag on L4 using strictly PIT margin_elig_pit & refresh f_kpl_hist on extra sh6 rows
    tl4 = tagged["l4"]
    tl4["pass_s45_base"] = tl4["gate_s45_non_margin"] & tl4["margin_elig_pit"] & (tl4["s45_score"] >= 70.0)
    tl2 = tagged["l2"]
    tl2["pass_s45_base"] = tl2["gate_s45"] & (tl2["s45_score"] >= 70.0)
    tl1 = tagged["l1"]
    tl1["pass_s45_base"] = tl1["gate_s45"] & (tl1["s45_score"] >= 70.0)
    tsh6 = tagged["shigh_6y"]
    miss_h = ~tsh6["in_sh119"].fillna(False)
    tsh6.loc[miss_h, "f_kpl_hist"] = np.where(tsh6.loc[miss_h, "max_streak_1y_prior"] >= 5, 6, np.where(tsh6.loc[miss_h, "max_streak_3y_prior"] >= 5, 3, 0))

    with open(CACHE_DIR / "all_8strats_raw.pkl", "wb") as f:
        pickle.dump(tagged, f, protocol=pickle.HIGHEST_PROTOCOL)
    for k, v in tagged.items():
        pn = int(v["pass_s45_base"].sum()) if "pass_s45_base" in v.columns else -1
        ol = int(v["old_sw2_leader_180"].sum())
        pzt = int(v["prior_zt60_ge1"].sum())
        print(f"  {k:10s}: n={len(v):5d} | pass_s45={pn:4d} | old_sw2_180={ol:4d} | prior_zt60>=1={pzt:4d} | NonTech_CMC={(v['sector_super']=='NonTech_CMC').sum():4d}", flush=True)
    print(f"[step0b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
