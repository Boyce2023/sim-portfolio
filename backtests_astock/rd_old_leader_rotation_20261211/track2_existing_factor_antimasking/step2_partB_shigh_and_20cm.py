#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_partB_shigh_and_20cm.py — Part B: s_high kpl_hist/theme & 20cm zt60 sector/overhead LOO & 1-for-1 replacement."""
from __future__ import annotations

import os
import pickle
import sys
import time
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
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
W2C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
W3A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill"
for _p in (OUT_DIR, W2B, W2C, W3A, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2b_lib as w2b  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
import _q32_helpers as q32  # noqa: E402
from _unified_core import pwl as u_pwl  # noqa: E402


def _group_stats(df: pd.DataFrame, pool_nm: str, dataset: str, flag_col: str, val_labels: dict[Any, str], ret_col: str = "net_ret_080") -> list[dict[str, Any]]:
    rows = []
    for sec in ("ALL", "NonTech_CMC", "Tech_Mfg"):
        ds = df if sec == "ALL" else df[df["sector_super"] == sec]
        for per in ("ALL_PER", "21_24", "25_26"):
            dp = ds if per == "ALL_PER" else (ds[ds["year_grp"] == "21_24"] if per == "21_24" else ds[ds["year_grp"] != "21_24"])
            if dp.empty:
                continue
            for v, lbl in val_labels.items():
                sub = dp[dp[flag_col] == v]
                r = sub[ret_col].dropna().to_numpy(float) * 100.0
                rows.append({
                    "row_type": "STRAT_DIST", "dataset": dataset, "pool": pool_nm, "scheme": f"{flag_col}={lbl}",
                    "sector": sec, "period": per, "window": "RAW_MEAN", "n": int(len(r)),
                    "wr80%": round(float((r > 0).mean() * 100.0), 1) if len(r) else np.nan,
                    "avg80%": round(float(r.mean()), 2) if len(r) else np.nan,
                    "med80%": round(float(np.median(r)), 2) if len(r) else np.nan,
                    "nav80_x": np.nan, "nav30_x": np.nan, "ex300_x": np.nan, "ex3_80x": np.nan, "mdd80%": np.nan, "cal80": np.nan,
                })
    return rows


def run_shigh_partb(sh119: pd.DataFrame, sh6: pd.DataFrame, cal_5y: list[str], hs_map: dict[str, float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    s119_ok = sh119[sh119["sim_ok"].astype(bool)].copy()
    s119_ok["has_kpl_hist"] = s119_ok["f_kpl_hist"] > 0
    s119_ok["kpl_theme_grp"] = np.where(s119_ok["f_kpl_theme"] > 0, "old_same(+3)", np.where(s119_ok["f_kpl_theme"] < 0, "old_new(-5)", "fresh(0)"))
    s119_post_veto = s119_ok[~s119_ok["s45_veto"]].copy()
    s119_pass = s119_ok[s119_ok["pass_s45_base"]].copy()
    sh6_ok = sh6[sh6["sim_ok"].astype(bool)].copy()
    sh6_ok["has_kpl_hist"] = sh6_ok["f_kpl_hist"] > 0
    sh6_ok["kpl_theme_grp"] = np.where(sh6_ok["f_kpl_theme"] > 0, "old_same(+3)", np.where(sh6_ok["f_kpl_theme"] < 0, "old_new(-5)", "fresh(0)"))

    for pnm, dset, df_u in [("Raw_SimOK", "shigh_119", s119_ok), ("PostVeto", "shigh_119", s119_post_veto), ("Pass_S45", "shigh_119", s119_pass), ("Raw_6Y_PoolAB", "shigh_6y", sh6_ok)]:
        rows.extend(_group_stats(df_u, pnm, dset, "has_kpl_hist", {True: "yes(>0)", False: "no(0)"}))
        rows.extend(_group_stats(df_u, pnm, dset, "old_sw2_leader_180", {True: "OLD_SW2", False: "FRESH"}))
        rows.extend(_group_stats(df_u, pnm, dset, "kpl_theme_grp", {"old_same(+3)": "old_same(+3)", "old_new(-5)": "old_new(-5)", "fresh(0)": "fresh(0)"}))

    # Exact 1-slot D15 ablation on shigh_119 (S4.5 vetoes G_A4_18 + CB=True/False)
    is_nt = s119_ok["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    is_tm = s119_ok["sector_super"].eq("Tech_Mfg").to_numpy(bool)
    is_old = s119_ok["old_sw2_leader_180"].fillna(False).to_numpy(bool)
    kh = s119_ok["f_kpl_hist"].to_numpy(float)
    kt = s119_ok["f_kpl_theme"].to_numpy(float)
    sc_base = s119_ok["base_v51"].to_numpy(float)
    veto_base = s119_ok["s45_veto"].to_numpy(bool)

    sh_specs = [
        ("00_BASE_S45", sc_base, veto_base, 88.0),
        ("DROP_kpl_hist", sc_base - kh, veto_base, 88.0),
        ("DROP_kpl_theme", sc_base - kt, veto_base, 88.0),
        ("DROP_both_kpl", sc_base - kh - kt, veto_base, 88.0),
        ("DROP_kpl_hist_NonTech", sc_base - np.where(is_nt, kh, 0.0), veto_base, 88.0),
        ("INV_kpl_hist_NonTech", sc_base - np.where(is_nt, 2.0 * kh, 0.0), veto_base, 88.0),
        ("VETO_kpl_hist_NonTech", sc_base, veto_base | (is_nt & (kh > 0)), 88.0),
        ("PEN_old_sw2_NonTech_-8", sc_base - np.where(is_nt & is_old, 8.0, 0.0), veto_base, 88.0),
        ("VETO_old_sw2_NonTech", sc_base, veto_base | (is_nt & is_old), 88.0),
        ("BON_old_sw2_Tech_+6", sc_base + np.where(is_tm & is_old, 6.0, 0.0), veto_base, 88.0),
        ("BON_old_sw2_ALL_+6", sc_base + np.where(is_old, 6.0, 0.0), veto_base, 88.0),
        ("RAW_NoScore_AllVeto", sc_base, veto_base, 0.0),
        ("RAW_NoScore_DropKplHist_Thr76", sc_base - kh, veto_base, 76.0),
        ("RAW_Base_Thr76", sc_base, veto_base, 76.0),
    ]
    for nm, sc_arr, vt_arr, thr in sh_specs:
        sc_f = np.where((sc_arr >= thr) & s119_ok["in_pion_sweet"].fillna(False).to_numpy(bool), sc_arr + 6.0, sc_arr)
        sel = s119_ok[(~vt_arr) & (sc_arr >= thr)].copy()
        sel["score"] = sc_f[(~vt_arr) & (sc_arr >= thr)]
        sel["sid"] = "s_high"
        for cb in (True, False):
            r30, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=cb)
            for e in w2c.eval_5y_periods(r30, r80, f"{nm}__CB{int(cb)}"):
                rows.append({
                    "row_type": "SLOT1_5Y", "dataset": "shigh_119", "pool": f"thr={int(thr)}_CB{int(cb)}",
                    "scheme": nm, "sector": "ALL", "period": e["window"], "window": e["window"],
                    "n": e["n"], "wr80%": e["wr80%"], "avg80%": e["avg80%"], "med80%": np.nan,
                    "nav80_x": e["nav80_x"], "nav30_x": e["nav30_x"], "ex300_x": e["ex300_x"],
                    "ex3_80x": e["ex3_80x"], "mdd80%": e["mdd80%"], "cal80": e["cal80"],
                })
    return pd.DataFrame(rows)


def _eval_20cm_slot1(leg: str, var: str, df: pd.DataFrame, sc_arr: np.ndarray, km_arr: np.ndarray, pack: dict[str, Any], thr: float = 70.0) -> dict[str, Any]:
    mask = km_arr & (sc_arr >= thr) & df["net_ret_030"].notna()
    sub = df.loc[mask].copy()
    if sub.empty:
        cands = pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    else:
        sub["__sc"] = sc_arr[mask]
        cands = pd.DataFrame({
            "dt": sub["dt"].astype(str).str[:10], "exit_dt": sub["ed_use"].astype(str).str[:10], "hhmm": 925,
            "c6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
            "ret_gross": sub["ret_gross"].astype(float), "score": sub["__sc"].astype(float),
            "tie_bps": sub["tie_bps"].fillna(0.0).astype(float), "buy_ao": sub["adj_open"].astype(float), "leg": leg,
        }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    ev = w2b.calc_slot1_5y_metrics(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"])
    row: dict[str, Any] = {"row_type": "SLOT1_5Y", "leg": leg, "variant": var}
    for ep in ("Y21_24", "Y2025", "IS_21_25", "OOS_2026", "FULL_5Y"):
        for k, v in ev[ep].items():
            row[f"{ep}_{k}"] = v
    return row


def run_20cm_partb(l4: pd.DataFrame, l2: pd.DataFrame, l1: pd.DataFrame, pack: dict[str, Any]) -> pd.DataFrame:
    strat_rows, ab_rows = [], []

    # Section A: Stratified raw & passing zt_cnt_60d>=2 vs <2 across Sector x Overhead
    def _strat_20cm(leg_nm: str, df_in: pd.DataFrame, pass_col: str) -> None:
        for p_nm, df_p in [("RAW_GATE", df_in), ("PASS_70", df_in[df_in[pass_col]])]:
            if df_p.empty:
                continue
            ov_tag = np.where(df_p["close_vs_high120"] <= 0.85, "Trapped(<=0.85)", np.where(df_p["close_vs_high120"] >= 0.95, "Breakout(>=0.95)", "Mid(0.85-0.95)"))
            d = df_p.copy()
            d["ov_tag"] = ov_tag
            slices = [
                ("ALL", "ALL_OV", d),
                ("NonTech_CMC", "ALL_OV", d[d["sector_super"] == "NonTech_CMC"]),
                ("科技TMT", "ALL_OV", d[d["bucket"] == "科技TMT"]),
                ("高端制造", "ALL_OV", d[d["bucket"] == "高端制造"]),
                ("Tech_Mfg", "ALL_OV", d[d["sector_super"] == "Tech_Mfg"]),
                ("ALL", "Trapped(<=0.85)", d[d["ov_tag"] == "Trapped(<=0.85)"]),
                ("ALL", "Mid(0.85-0.95)", d[d["ov_tag"] == "Mid(0.85-0.95)"]),
                ("ALL", "Breakout(>=0.95)", d[d["ov_tag"] == "Breakout(>=0.95)"]),
                ("NonTech_CMC", "Trapped(<=0.85)", d[(d["sector_super"] == "NonTech_CMC") & (d["ov_tag"] == "Trapped(<=0.85)")]),
                ("NonTech_CMC", "Breakout(>=0.95)", d[(d["sector_super"] == "NonTech_CMC") & (d["ov_tag"] == "Breakout(>=0.95)")]),
                ("Tech_Mfg", "Trapped(<=0.85)", d[(d["sector_super"] == "Tech_Mfg") & (d["ov_tag"] == "Trapped(<=0.85)")]),
                ("Tech_Mfg", "Breakout(>=0.95)", d[(d["sector_super"] == "Tech_Mfg") & (d["ov_tag"] == "Breakout(>=0.95)")]),
            ]
            for sec_l, ov_l, sub in slices:
                for fg_v, fg_l in [(True, "zt60>=2"), (False, "zt60<2")]:
                    r = sub.loc[sub["prior_zt60_ge1"] == fg_v, "net_ret_080"].dropna().to_numpy(float) * 100.0
                    strat_rows.append({
                        "row_type": "STRAT_DIST", "leg": leg_nm, "variant": f"{p_nm}|{sec_l}|{ov_l}|{fg_l}",
                        "Y21_24_n": int(((sub["prior_zt60_ge1"] == fg_v) & (sub["year_grp"] == "21_24")).sum()),
                        "Y2025_n": int(((sub["prior_zt60_ge1"] == fg_v) & (sub["year_grp"] == "2025")).sum()),
                        "OOS_2026_n": int(((sub["prior_zt60_ge1"] == fg_v) & (sub["year_grp"] == "2026")).sum()),
                        "FULL_5Y_n": int(len(r)),
                        "FULL_5Y_wr80%": round(float((r > 0).mean() * 100.0), 1) if len(r) else np.nan,
                        "FULL_5Y_avg80%": round(float(r.mean()), 2) if len(r) else np.nan,
                    })

    l4_f = l4[l4["gate_s45_non_margin"] & l4["margin_elig_pit"] & l4["net_ret_080"].notna()].copy().reset_index(drop=True)
    l4_nf = l4[l4["gate_s45_non_margin"] & l4["net_ret_080"].notna()].copy().reset_index(drop=True)
    l2_ok = l2[l2["gate_s45"] & l2["net_ret_080"].notna()].copy().reset_index(drop=True)
    l1_ok = l1[l1["gate_s45"] & l1["net_ret_080"].notna()].copy().reset_index(drop=True)
    _strat_20cm("L4_F061", l4_f, "pass_s45_base")
    _strat_20cm("L4_NoF061", l4_nf, "pass_s45_base")
    _strat_20cm("L2", l2_ok, "pass_s45_base")
    _strat_20cm("L1", l1_ok, "pass_s45_base")

    # Section B1: L4_F061 LOO & 1-for-1 replacements
    km4 = np.ones(len(l4_f), dtype=bool)
    f04 = l4_f["v11_F04_zt60d_ge2"].to_numpy(float)
    is_nt4 = l4_f["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    is_tr4 = l4_f["is_overhead_trapped"].to_numpy(bool)
    is_brk4 = l4_f["close_vs_high120"].ge(0.85).fillna(False).to_numpy(bool)
    is_fr_act4 = (~l4_f["old_sw2_leader_180"].to_numpy(bool)) & l4_f["active_sw2_180"].to_numpy(bool)
    is_fr_z_act4 = (~l4_f["prior_zt60_ge1"].to_numpy(bool)) & l4_f["active_sw2_180"].to_numpy(bool)
    def _sc4(new_f04: np.ndarray) -> np.ndarray:
        v11_n = l4_f["v11_score_s45"].to_numpy(float) - f04 + new_f04
        return 70.0 + (v11_n - q32.THR_L4) / q32.SD_L4 * 10.0 + l4_f["old_p1_d"].fillna(0.0).to_numpy(float) - l4_f["b1_pen"].fillna(0.0).to_numpy(float)

    ab_rows.append(_eval_20cm_slot1("L4_F061", "00_BASE_S45", l4_f, _sc4(f04), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "DROP_zt60", l4_f, _sc4(np.zeros_like(f04)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "DROP_zt60_NonTechOnly", l4_f, _sc4(np.where(is_nt4, 0.0, f04)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "INV_zt60_Trapped", l4_f, _sc4(np.where(is_tr4, -f04, f04)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "INV_zt60_NonTech", l4_f, _sc4(np.where(is_nt4, -f04, f04)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "INV_zt60_NonTechOrTrapped", l4_f, _sc4(np.where(is_nt4 | is_tr4, -f04, f04)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "REPL_breakout_zt60_ge085", l4_f, _sc4(np.where(is_brk4, f04, 0.0)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "REPL_fresh_in_active_sw2", l4_f, _sc4(np.where(is_fr_act4, 5.0, 0.0)), km4, pack))
    ab_rows.append(_eval_20cm_slot1("L4_F061", "REPL_freshZt_in_active_sw2", l4_f, _sc4(np.where(is_fr_z_act4, 5.0, 0.0)), km4, pack))
    # Also L4_NoF061 check
    ab_rows.append(_eval_20cm_slot1("L4_NoF061", "00_NoF061_Base", l4_nf, l4_nf["s45_score"].to_numpy(float), np.ones(len(l4_nf), bool), pack))
    f04_nf = l4_nf["v11_F04_zt60d_ge2"].to_numpy(float)
    ab_rows.append(_eval_20cm_slot1("L4_NoF061", "DROP_zt60", l4_nf, 70.0 + (l4_nf["v11_score_s45"].to_numpy(float) - f04_nf - q32.THR_L4) / q32.SD_L4 * 10.0 + l4_nf["old_p1_d"].fillna(0.0).to_numpy(float) - l4_nf["b1_pen"].fillna(0.0).to_numpy(float), np.ones(len(l4_nf), bool), pack))

    # Section B2: L2 LOO & 1-for-1 replacements
    km2 = np.ones(len(l2_ok), dtype=bool)
    z2 = l2_ok["atom_sc_d_zt60"].to_numpy(float)
    w2 = l2_ok["atom_sc_d_w250"].to_numpy(float)
    sc_l2_core = (l2_ok["atom_sc_b_kpl"] + l2_ok["atom_sc_b_air"] + l2_ok["atom_sc_c_micro"] + l2_ok["atom_sc_c_open"]
                  + z2 + w2 + l2_ok["atom_sc_d_core_s45"] + l2_ok["atom_sc_d_inst"] + l2_ok["atom_sc_d_zsxq"]).to_numpy(float)
    l2_const = 70.0 + 0.5 + l2_ok["old_d_p1"].fillna(0.0).to_numpy(float) + l2_ok["old_d_p2"].fillna(0.0).to_numpy(float) + l2_ok["d_p3a"].fillna(0.0).to_numpy(float) + l2_ok["atom_seesaw_uni"].to_numpy(float)
    is_nt2 = l2_ok["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    is_tr2 = l2_ok["is_overhead_trapped"].to_numpy(bool)
    is_brk2 = l2_ok["close_vs_high120"].ge(0.85).fillna(False).to_numpy(bool)
    is_fr2 = (~l2_ok["old_sw2_leader_180"].to_numpy(bool)) & l2_ok["active_sw2_180"].to_numpy(bool)
    def _sc2(new_z: np.ndarray, new_w: np.ndarray | None = None) -> np.ndarray:
        ww = w2 if new_w is None else new_w
        raw = sc_l2_core - z2 - w2 + new_z + ww
        sc_pre = l2_const + (raw - q32.THR_L2) / q32.SD_L2 * 10.0
        return q32.apply_l2_c2_yield(l2_ok, sc_pre)

    ab_rows.append(_eval_20cm_slot1("L2", "00_BASE_S45", l2_ok, _sc2(z2), km2, pack))
    ab_rows.append(_eval_20cm_slot1("L2", "DROP_zt60", l2_ok, _sc2(np.zeros_like(z2)), km2, pack))
    ab_rows.append(_eval_20cm_slot1("L2", "DROP_D_old_zt60_w250", l2_ok, _sc2(np.zeros_like(z2), np.zeros_like(w2)), km2, pack))
    ab_rows.append(_eval_20cm_slot1("L2", "INV_zt60_Trapped", l2_ok, _sc2(np.where(is_tr2, -z2, z2)), km2, pack))
    ab_rows.append(_eval_20cm_slot1("L2", "INV_zt60_NonTech", l2_ok, _sc2(np.where(is_nt2, -z2, z2)), km2, pack))
    ab_rows.append(_eval_20cm_slot1("L2", "REPL_breakout_zt60_ge085", l2_ok, _sc2(np.where(is_brk2, z2, 0.0)), km2, pack))
    ab_rows.append(_eval_20cm_slot1("L2", "REPL_fresh_in_active_sw2", l2_ok, _sc2(np.where(is_fr2, 1.5, 0.0)), km2, pack))

    # Section B3: L1 LOO & 1-for-1 replacements
    km1 = np.ones(len(l1_ok), dtype=bool)
    z1 = l1_ok["atom_a_zt60"].to_numpy(float)
    el_a, el_b = l1_ok["old_elig_a"].fillna(False).to_numpy(bool), l1_ok["old_elig_b"].fillna(False).to_numpy(bool)
    b_c = l1_ok["atom_b_contrib"].to_numpy(float)
    k_a = (l1_ok["atom_kpl_sol"] + l1_ok["atom_kpl_mon"] + l1_ok["atom_kpl_flk"] + l1_ok["atom_kpl_spb"] + l1_ok["atom_a2"]).to_numpy(float)
    dp12 = l1_ok["old_d_p1"].fillna(0.0).to_numpy(float) + l1_ok["old_d_p2_siph"].fillna(0.0).to_numpy(float)
    is_nt1 = l1_ok["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    is_tr1 = l1_ok["is_overhead_trapped"].to_numpy(bool)
    is_brk1 = l1_ok["close_vs_high120"].ge(0.85).fillna(False).to_numpy(bool)
    is_fr1 = (~l1_ok["old_sw2_leader_180"].to_numpy(bool)) & l1_ok["active_sw2_180"].to_numpy(bool)
    def _sc1(new_z1: np.ndarray) -> np.ndarray:
        sca = l1_ok["atom_a_op"].to_numpy(float) + l1_ok["atom_a_sr"].to_numpy(float) + new_z1 + l1_ok["atom_yz20"].to_numpy(float)
        sc = np.where(el_a, sca, -12.0)
        sc = np.where(el_a & el_b, np.maximum(sc, sc + 0.35 * np.maximum(0.0, b_c)), np.where(el_b & (~el_a), b_c, sc))
        sc = sc + k_a
        return 70.0 + (sc - 20.21573693817147) / 6.102494720850167 * 10.0 + dp12

    print(f"[L1 rescore max diff vs old_score_uni]: {float(np.max(np.abs(_sc1(z1) - l1_ok['s45_score'].to_numpy(float)))):.6f}")
    ab_rows.append(_eval_20cm_slot1("L1", "00_BASE_S45", l1_ok, _sc1(z1), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "DROP_zt60", l1_ok, _sc1(np.zeros_like(z1)), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "DROP_zt60_recenter(+2)", l1_ok, _sc1(np.full_like(z1, 2.0)), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "DROP_zt60_NonTechOnly(+2)", l1_ok, _sc1(np.where(is_nt1, 2.0, z1)), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "INV_zt60_Trapped", l1_ok, _sc1(np.where(is_tr1, -np.abs(z1), z1)), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "INV_zt60_NonTech", l1_ok, _sc1(np.where(is_nt1, -np.abs(z1), z1)), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "REPL_breakout_zt60_ge085", l1_ok, _sc1(np.where(is_brk1, z1, np.minimum(0.0, z1))), km1, pack))
    ab_rows.append(_eval_20cm_slot1("L1", "REPL_fresh_in_active_sw2", l1_ok, _sc1(np.where(is_fr1, 4.0, -4.0)), km1, pack))

    return pd.DataFrame(ab_rows + strat_rows)


def main() -> None:
    t0 = time.time()
    data = pickle.load(open(CACHE_DIR / "all_8strats_raw.pkl", "rb"))
    w2b_pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    hs_map, _, _ = w2c.hdc.load_hs300_nav()

    df_sh = run_shigh_partb(data["shigh_119"], data["shigh_6y"], cal_5y, hs_map)
    df_sh.to_csv(OUT_DIR / "partB_shigh_ablation.csv", index=False)
    print(f"[partB_shigh_ablation.csv saved ({len(df_sh)} rows)]", flush=True)
    m_sh = (df_sh["row_type"] == "SLOT1_5Y") & df_sh["pool"].isin(["thr=88_CB1", "thr=88_CB0"]) & df_sh["window"].isin(["P1_22_24", "P2_2025", "OOS_2026", "ALL_5Y"])
    print(df_sh.loc[m_sh, ["pool", "scheme", "window", "n", "wr80%", "avg80%", "nav80_x", "ex3_80x", "mdd80%"]].to_string(index=False))

    df_20 = run_20cm_partb(data["l4"], data["l2"], data["l1"], w2b_pack)
    df_20.to_csv(OUT_DIR / "partB_20cm_zt60_ablation.csv", index=False)
    print(f"\n[partB_20cm_zt60_ablation.csv saved ({len(df_20)} rows) in {time.time()-t0:.1f}s]", flush=True)
    m_20 = df_20["row_type"] == "SLOT1_5Y"
    cols20 = ["leg", "variant", "Y21_24_n", "Y21_24_nav80x", "Y2025_n", "Y2025_nav80x", "OOS_2026_n", "OOS_2026_nav80x", "FULL_5Y_n", "FULL_5Y_wr80%", "FULL_5Y_avg80%", "FULL_5Y_nav80x", "FULL_5Y_ex3_80x", "FULL_5Y_mdd80%"]
    print(df_20.loc[m_20, cols20].to_string(index=False))


if __name__ == "__main__":
    main()
