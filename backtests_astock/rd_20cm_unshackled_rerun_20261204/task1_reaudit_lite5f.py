#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task1_reaudit_lite5f.py — Task 1: Full Re-Audit of Lite_5F_NoNuke_Simple2 vs ArchA_Rule4_Simple2 & Lite_Pure5F_Simple2."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _lib_rerun as rr  # noqa: E402
import _lib_20cm_metrics as met  # noqa: E402
import _lib_20cm_audit as aud  # noqa: E402

sys.path.insert(0, str(rr.RED_DIR))
from step1_20cm_rebuild import build_candidate_features_20cm, select_20cm_slot  # noqa: E402


def _eval_redlight_exact(u_full: dict) -> dict[str, Any]:
    """Exact reproduction on rebuild_assets_full.pkl + add missing IS/VAL/VAULT/EW/CSI300/MC50."""
    exp = pickle.load(open(rr.RED_DIR / "_cache/step1_20cm_export.pkl", "rb"))
    cal = u_full["cal_dates"]
    c300 = u_full["csi300_ret"]
    b_full = pickle.load(open(rr.RED_DIR / "_cache/rebuild_assets_full.pkl", "rb"))
    raw_20 = b_full["raw_pools"]["20cm"].copy().rename(columns={"date": "dt", "code6": "c6"})
    raw_20["o2t1c_ret_030"] = raw_20["o2t1c_030"]
    raw_20["simp_ret_030"] = raw_20["o2t1c_030"]  # ref

    out = {}
    for nm in ("Lite_5F_NoNuke_Simple2", "Lite_Pure5F_Simple2"):
        sl = exp[nm]["slot"].copy()
        pl = exp[nm]["pool"].copy()
        sl["dt"] = sl["buy_date"].astype(str).str[:10]
        pl["dt"] = pl["buy_date"].astype(str).str[:10]
        sl["c6"] = sl["code6"].astype(str).str.zfill(6)
        pl["c6"] = pl["code6"].astype(str).str.zfill(6)
        for dfx in (sl, pl):
            dfx["simp_ret_030"] = dfx["net_ret_030"].astype(float)
            dfx["simp_ret_080"] = dfx["net_ret_080"].astype(float)
            dfx["simp_exit_date"] = dfx["exit_date"].astype(str).str[:10]
            dfx["simp_mtm_030"] = dfx["mtm_030"]
            dfx["simp_mtm_080"] = dfx["mtm_080"]
            dfx["o2t1c_ret_030"] = dfx["o2t1c_030"].astype(float)

        # Evaluate on 2021-11-16..2026-12-03 calendar window for exact CSI300 alignment
        cal_arr = np.array(cal, dtype="<U10")
        mw5 = cal_arr >= "2021-11-16"
        r30 = met.eval_dual_epochs(pl, sl, raw_20, cal, c300, ret_col="simp_ret_030", mtm_col="simp_mtm_030", o2t1_col="o2t1c_ret_030")
        r80 = met.eval_dual_epochs(pl, sl, raw_20, cal, c300, ret_col="simp_ret_080", mtm_col="simp_mtm_080", o2t1_col="o2t1c_ret_030")
        q4_tr = sl[sl["dt"] >= "2026-10-01"][["dt", "c6", "name", "score", "simp_exit_date", "simp_ret_030", "simp_ret_080"]].to_dict("records")

        # Truncation drift from slot_tr
        sl_tr = exp[nm]["slot_tr"].copy()
        sl_tr["dt"] = sl_tr["buy_date"].astype(str).str[:10]
        sl_tr["c6"] = sl_tr["code6"].astype(str).str.zfill(6)
        sl_tr["simp_exit_date"] = sl_tr["exit_date"].astype(str).str[:10]
        sl_tr["simp_ret_030"] = sl_tr["net_ret_030"].astype(float)
        drift = aud.check_truncation_drift(sl, sl_tr)

        out[nm] = {
            "n_pool": int(len(pl)),
            "n_slot": int(len(sl)),
            "truncation_drift": drift,
            "slot_030": {k: rr.compact_ep(v) for k, v in r30["slot"].items()},
            "daily_ew_030": {k: rr.compact_ep(v) for k, v in r30["daily_ew"].items()},
            "slot_080": {k: rr.compact_ep(v) for k, v in r80["slot"].items()},
            "q4_2026_trades": q4_tr,
        }
    return out


def _build_lite5f_nonuke(df: pd.DataFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    is12 = (df["prev_streak"] == 1).to_numpy()
    op = df["open_ret"].to_numpy(float)
    mkt20 = df["prev_mkt20_zt"].fillna(0.0).to_numpy(float)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    noyz = (df["mkt20_yz0925"] == 0).to_numpy()
    mkt10 = df["prev_mkt10_zt"].fillna(0.0).to_numpy(float)
    rfm = df["prev_real_free_mcap_yi"].fillna(999.0).to_numpy(float)
    seal = df["prev_seal_ratio"].fillna(0.0).to_numpy(float)

    gate = is12 & (op >= p["open_lo"]) & (op <= p["open_hi"]) & (mkt20 < p["mkt20_cap"])
    sc = (
        (zt60 >= p["zt60_thr"]).astype(float)
        + noyz.astype(float)
        + (mkt10 > p["mkt10_thr"]).astype(float)
        + (rfm <= p["rfm_thr"]).astype(float)
        + (seal < p["seal_thr"]).astype(float)
    )
    mask = gate & (sc >= p["sc_thr"])
    return mask, sc


def _build_lite_pure5f(df: pd.DataFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    is12 = (df["prev_streak"] == 1).to_numpy()
    op = df["open_ret"].to_numpy(float)
    mkt20 = df["prev_mkt20_zt"].fillna(0.0).to_numpy(float)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    noyz = (df["mkt20_yz0925"] == 0).to_numpy()
    mkt10 = df["prev_mkt10_zt"].fillna(0.0).to_numpy(float)
    seal = df["prev_seal_ratio"].fillna(0.0).to_numpy(float)

    gate = is12 & (op >= p["open_lo"]) & (op <= p["open_hi"]) & (mkt20 < p["mkt20_cap"])
    sc = (
        (zt60 >= p["zt60_thr"]).astype(float)
        + noyz.astype(float)
        + (mkt10 > p["mkt10_thr"]).astype(float)
        + (seal < p["seal_thr"]).astype(float)
        + ((op >= p["sweet_lo"]) & (op <= p["sweet_hi"])).astype(float)
    )
    mask = gate & (sc >= p["sc_thr"])
    return mask, sc


def _build_archa_rule4(df: pd.DataFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    is12 = (df["prev_streak"] == 1).to_numpy()
    op = df["open_ret"].to_numpy(float)
    mkt20 = df["prev_mkt20_zt"].fillna(0.0).to_numpy(float)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    noyz = (df["mkt20_yz0925"] == 0).to_numpy()
    seal = df["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    amt = df["prev_amt_yi"].fillna(0.0).to_numpy(float)

    mask = (
        is12 & (op >= p["open_lo"]) & (op < p["open_hi"])
        & (mkt20 < p["mkt20_cap"]) & noyz
        & (seal < p["seal_thr"]) & (zt60 >= p["zt60_thr"])
    )
    return mask, amt


def _build_lite4f_norfm(df: pd.DataFrame, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    is12 = (df["prev_streak"] == 1).to_numpy()
    op = df["open_ret"].to_numpy(float)
    mkt20 = df["prev_mkt20_zt"].fillna(0.0).to_numpy(float)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    noyz = (df["mkt20_yz0925"] == 0).to_numpy()
    mkt10 = df["prev_mkt10_zt"].fillna(0.0).to_numpy(float)
    seal = df["prev_seal_ratio"].fillna(0.0).to_numpy(float)

    gate = is12 & (op >= p["open_lo"]) & (op <= p["open_hi"]) & (mkt20 < p["mkt20_cap"])
    sc = (
        (zt60 >= p["zt60_thr"]).astype(float)
        + noyz.astype(float)
        + (mkt10 > p["mkt10_thr"]).astype(float)
        + (seal < p["seal_thr"]).astype(float)
    )
    mask = gate & (sc >= p["sc_thr"])
    return mask, sc


def _audit_rfm_forensics(clean: pd.DataFrame) -> dict[str, Any]:
    """Check rfm_le20 by year and regime inside 20cm divergence pool."""
    is12 = clean["prev_streak"] == 1
    sub = clean[is12 & (clean["open_ret"] >= -0.08) & (clean["open_ret"] <= -0.03) & (clean["prev_mkt20_zt"] < 16)].copy()
    sub["rfm20"] = sub["prev_real_free_mcap_yi"].fillna(999.0) <= 20.0

    by_period = {}
    periods = [
        ("IS_21_23", "2021-01-01", "2023-12-31"),
        ("VAL_2024", "2024-01-01", "2024-12-31"),
        ("IS_21_24", "2021-01-01", "2024-12-31"),
        ("VAULT_25_26", "2025-01-01", "2026-12-03"),
        ("Y2021", "2021-01-01", "2021-12-31"),
        ("Y2022", "2022-01-01", "2022-12-31"),
        ("Y2023", "2023-01-01", "2023-12-31"),
        ("Y2024", "2024-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("Y2026", "2026-01-01", "2026-12-03"),
    ]
    for pname, lo, hi in periods:
        s = sub[(sub["dt"] >= lo) & (sub["dt"] <= hi)]
        s1 = s[s["rfm20"]]
        s0 = s[~s["rfm20"]]
        m1 = float(s1["simp_ret_030"].mean() * 100.0) if len(s1) else None
        m0 = float(s0["simp_ret_030"].mean() * 100.0) if len(s0) else None
        o1 = float(s1["o2t1c_ret_030"].mean() * 100.0) if len(s1) else None
        o0 = float(s0["o2t1c_ret_030"].mean() * 100.0) if len(s0) else None
        by_period[pname] = {
            "n_tot": int(len(s)),
            "n_rfm20": int(len(s1)),
            "rfm20_share": round(len(s1) / max(len(s), 1), 3),
            "med_rfm_yi": round(float(s["prev_real_free_mcap_yi"].median()), 2) if s["prev_real_free_mcap_yi"].notna().any() else None,
            "simp_1": round(m1, 2) if m1 is not None else None,
            "simp_0": round(m0, 2) if m0 is not None else None,
            "simp_spread_pp": round(m1 - m0, 2) if (m1 is not None and m0 is not None) else None,
            "o2t1_spread_pp": round(o1 - o0, 2) if (o1 is not None and o0 is not None) else None,
        }
    return by_period


def main() -> None:
    t0 = time.time()
    u_full = pickle.load(open(rr.D20_DIR / "_cache/universe_full.pkl", "rb"))
    u_tr = pickle.load(open(rr.D20_DIR / "_cache/universe_trunc2024.pkl", "rb"))

    cal_f, c300_f = u_full["cal_dates"], u_full["csi300_ret"]
    cal_t, c300_t = u_tr["cal_dates"], u_tr["csi300_ret"]
    el_f, el_t = u_full["elig"], u_tr["elig"]
    cl_f = el_f[el_f["non_yizi_prev"]].copy().reset_index(drop=True)
    cl_t = el_t[el_t["non_yizi_prev"]].copy().reset_index(drop=True)
    raw12_f = cl_f[cl_f["prev_streak"] == 1].copy()
    raw12_t = cl_t[cl_t["prev_streak"] == 1].copy()

    print("[1A] Exact Reproduction on rebuild_assets_full.pkl...", flush=True)
    red_exact = _eval_redlight_exact(u_full)
    for nm, d in red_exact.items():
        s_oos = d["slot_030"]["VAULT_25_26"]
        s_is = d["slot_030"]["IS_21_23"]
        s_val = d["slot_030"]["VAL_2024"]
        s_80 = d["slot_080"]["VAULT_25_26"]
        e_oos = d["daily_ew_030"]["VAULT_25_26"]
        print(
            f"  [RedlightExact] {nm:24s} | n={d['n_slot']} | IS21-23={s_is['mean_pct']:+.2f}% | "
            f"VAL24={s_val['mean_pct']:+.2f}% | VAULT={s_oos['mean_pct']:+.2f}%(ex3={s_oos['ex3_mean_pct']:+.2f}%,nav={s_oos['nav']:.2f}x,300ex={s_oos['excess_pp']:+.1f}pp,sel={s_oos['sel_alpha_simp_pp']:+.2f}pp) | "
            f"EW={e_oos['mean_pct']:+.2f}% | 80b={s_80['mean_pct']:+.2f}% | dr={d['truncation_drift']:.1e}",
            flush=True,
        )

    print("\n[1B] Apples-to-Apples Head-to-Head on universe_full.pkl (2021-01..2026-12)...", flush=True)
    nom_5f_nonuke = {"open_lo": -0.080, "open_hi": -0.030, "mkt20_cap": 16.0, "zt60_thr": 2.0, "mkt10_thr": 70.0, "rfm_thr": 20.0, "seal_thr": 0.10, "sc_thr": 3.0}
    nom_pure5f = {"open_lo": -0.080, "open_hi": -0.030, "mkt20_cap": 16.0, "zt60_thr": 2.0, "mkt10_thr": 55.0, "seal_thr": 0.10, "sweet_lo": -0.070, "sweet_hi": -0.030, "sc_thr": 4.0}
    nom_archa = {"open_lo": -0.070, "open_hi": -0.030, "mkt20_cap": 16.0, "seal_thr": 0.10, "zt60_thr": 2.0}
    nom_4f_norfm = {"open_lo": -0.080, "open_hi": -0.030, "mkt20_cap": 16.0, "zt60_thr": 2.0, "mkt10_thr": 70.0, "seal_thr": 0.10, "sc_thr": 3.0}

    h2h_specs = [
        ("ArchA_Rule4_Simple2", 8, _build_archa_rule4, nom_archa),
        ("Lite_5F_NoNuke_Simple2", 10, _build_lite5f_nonuke, nom_5f_nonuke),
        ("Lite_5F_NoNuke_AmtSort", 10, lambda df, p: (_build_lite5f_nonuke(df, p)[0], df["prev_amt_yi"].fillna(0.0).to_numpy(float)), nom_5f_nonuke),
        ("Lite_Pure5F_Simple2", 10, _build_lite_pure5f, nom_pure5f),
        ("Lite_4F_NoRfm_ge3", 9, _build_lite4f_norfm, nom_4f_norfm),
    ]

    h2h_out = {}
    for nm, dof, fn, nom in h2h_specs:
        m_f, p_f = fn(cl_f, nom)
        m_t, p_t = fn(cl_t, nom)
        ev_res = rr.eval_mask_full(nm, cl_f, m_f, p_f, raw12_f, cal_f, c300_f, cl_t, m_t, p_t, cal_t, c300_t, raw12_t, dof=dof)
        mc50 = rr.run_mc50_joint(cl_f, raw12_f, cal_f, c300_f, nom, fn, n_trials=50, seed=42)

        sl = ev_res["sl_df"]
        q4_tr = sl[sl["dt"] >= "2026-10-01"][["dt", "c6", "name", "simp_exit_date", "simp_ret_030", "simp_ret_080", "open_ret", "prev_real_free_mcap_yi", "prev_amt_yi"]].to_dict("records")

        # Cliff & IS CSCV PBO
        cliff_info = {}
        if nm in ("Lite_5F_NoNuke_Simple2", "Lite_Pure5F_Simple2", "Lite_4F_NoRfm_ge3"):
            gate_m = (cl_f["prev_streak"] == 1) & (cl_f["open_ret"] >= -0.08) & (cl_f["open_ret"] <= -0.03) & (cl_f["prev_mkt20_zt"] < 16)
            sub_g = cl_f[gate_m].copy()
            sub_g["_sc"] = p_f[gate_m]
            cuts = [1.0, 2.0, 3.0, 4.0] if nm == "Lite_4F_NoRfm_ge3" else [1.0, 2.0, 3.0, 4.0, 5.0]
            cliff_info = met.eval_threshold_cliff(sub_g, "_sc", cuts, nom["sc_thr"])

        s_is = ev_res["r30"]["slot"]["IS_21_23"]
        s_val = ev_res["r30"]["slot"]["VAL_2024"]
        s_is24 = ev_res["r30"]["slot"]["IS_21_24"]
        s_vlt = ev_res["r30"]["slot"]["VAULT_25_26"]
        s_v80 = ev_res["r80"]["slot"]["VAULT_25_26"]
        e_vlt = ev_res["r30"]["daily_ew"]["VAULT_25_26"]
        s_ful = ev_res["r30"]["slot"]["FULL"]
        print(
            f"  {nm:24s} | DOF={dof:2d} n={ev_res['n_slot']:3d}(N/D={ev_res['n_over_dof']:4.1f}) | "
            f"IS21-23={s_is['mean_pct']:+.2f}% | VAL24={s_val['mean_pct']:+.2f}% | "
            f"VAULT={s_vlt['mean_pct']:+.2f}%(ex3={s_vlt['ex3_mean_pct']:+.2f}%,nav={s_vlt['nav']:.2f}x,mdd={s_vlt['mdd_pct']:.1f}%,sel={s_vlt['sel_alpha_simp_pp']:+.2f}pp) | "
            f"EW={e_vlt['mean_pct']:+.2f}% | 80b={s_v80['mean_pct']:+.2f}% | MC50_pass={mc50['pass_rate']*100:.0f}%(vret={mc50['vault_retention_ratio']:.2f}) | dr={ev_res['truncation_drift']:.1e}",
            flush=True,
        )
        h2h_out[nm] = {
            "dof": dof,
            "n_pool": ev_res["n_pool"],
            "n_slot": ev_res["n_slot"],
            "n_over_dof": ev_res["n_over_dof"],
            "truncation_drift": ev_res["truncation_drift"],
            "slot_030": {k: rr.compact_ep(v) for k, v in ev_res["r30"]["slot"].items()},
            "daily_ew_030": {k: rr.compact_ep(v) for k, v in ev_res["r30"]["daily_ew"].items()},
            "slot_080": {k: rr.compact_ep(v) for k, v in ev_res["r80"]["slot"].items()},
            "mc50_joint_pm10": mc50,
            "cliff": cliff_info,
            "q4_2026_trades": q4_tr,
        }

    # Also check CSCV PBO (IS <= 2024-12-31) for Lite_5F_NoNuke
    is_m = (cl_t["prev_streak"] == 1) & (cl_t["open_ret"] >= -0.08) & (cl_t["open_ret"] <= -0.03) & (cl_t["prev_mkt20_zt"] < 16)
    _, sc_t5 = _build_lite5f_nonuke(cl_t, nom_5f_nonuke)
    cscv_masks = [(f"sc>={k}", is_m.to_numpy() & (sc_t5 >= k)) for k in (1.0, 2.0, 3.0, 4.0)]
    pbo_5f = met.compute_cscv_pbo_is(cl_t, cal_t, cscv_masks, ret_col="simp_ret_030", exit_col="simp_exit_date", n_groups=8)

    # rfm_le20 forensics
    rfm_f = _audit_rfm_forensics(cl_f)
    print("\n[1C] rfm_le20 Year-by-Year Forensics in 20cm [-8%,-3%] & mkt20<16:", flush=True)
    for pk, pv in rfm_f.items():
        print(f"  {pk:12s} | n={pv['n_tot']:3d} (rfm<=20: {pv['n_rfm20']:3d}, {pv['rfm20_share']*100:4.1f}%) | med_rfm={pv['med_rfm_yi']} | simp_sp={pv['simp_spread_pp']}pp | o2_sp={pv['o2t1_spread_pp']}pp", flush=True)

    # Check Lite_5F_NoNuke LOO ablation (drop each of 5 features on IS_21_24 vs VAULT_25_26)
    print("\n[1D] Lite_5F_NoNuke LOO Feature Ablation (IS_21_24 vs VAULT_25_26):", flush=True)
    loo_rows = []
    feats_5 = ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt70", "rfm_le20", "seal_lt10"]
    for drop in ["NONE"] + feats_5:
        gate = (cl_f["prev_streak"] == 1).to_numpy() & (cl_f["open_ret"].to_numpy() >= -0.08) & (cl_f["open_ret"].to_numpy() <= -0.03) & (cl_f["prev_mkt20_zt"].fillna(0).to_numpy() < 16)
        vecs = {
            "zt60d_ge2": (cl_f["prev_zt_cnt_60d"].fillna(0) >= 2).to_numpy(float),
            "no_yizi20_0925": (cl_f["mkt20_yz0925"] == 0).to_numpy(float),
            "mkt10_gt70": (cl_f["prev_mkt10_zt"].fillna(0) > 70).to_numpy(float),
            "rfm_le20": (cl_f["prev_real_free_mcap_yi"].fillna(999) <= 20).to_numpy(float),
            "seal_lt10": (cl_f["prev_seal_ratio"].fillna(0) < 0.10).to_numpy(float),
        }
        sc_l = sum(v for k, v in vecs.items() if k != drop)
        thr_l = 3.0 if drop == "NONE" else 2.0  # keep or drop 1 -> >=2 of 4 or >=3 of 4
        if drop == "NONE":
            m_l = gate & (sc_l >= 3.0)
            r_l = aud.eval_frozen_model("FULL", cl_f, m_l, sc_l, raw12_f, cal_f, c300_f, 10, exit_prefix="simp")
            loo_rows.append({"variant": "FULL_5F>=3", "n": r_l["n_slot"], "is24_m": r_l["r30"]["slot"]["IS_21_24"]["mean_pct"], "vault_m": r_l["r30"]["slot"]["VAULT_25_26"]["mean_pct"], "vault_ex3": r_l["r30"]["slot"]["VAULT_25_26"]["ex3_mean_pct"], "vault_nav": r_l["r30"]["slot"]["VAULT_25_26"]["nav"]})
        else:
            for t_use, lbl in [(3.0, f"drop_{drop}_ge3"), (2.0, f"drop_{drop}_ge2")]:
                m_l = gate & (sc_l >= t_use)
                r_l = aud.eval_frozen_model(lbl, cl_f, m_l, sc_l, raw12_f, cal_f, c300_f, 9, exit_prefix="simp")
                loo_rows.append({"variant": lbl, "n": r_l["n_slot"], "is24_m": r_l["r30"]["slot"]["IS_21_24"]["mean_pct"], "vault_m": r_l["r30"]["slot"]["VAULT_25_26"]["mean_pct"], "vault_ex3": r_l["r30"]["slot"]["VAULT_25_26"]["ex3_mean_pct"], "vault_nav": r_l["r30"]["slot"]["VAULT_25_26"]["nav"]})
    for lr in loo_rows:
        print(f"  {lr['variant']:26s} | n={lr['n']:3d} | IS24={lr['is24_m']:+5.2f}% | VAULT={lr['vault_m']:+5.2f}%(ex3={lr['vault_ex3']:+5.2f}%,nav={lr['vault_nav']:.2f}x)", flush=True)

    res = {
        "redlight_exact": red_exact,
        "unified_head2head": h2h_out,
        "pbo_lite5f_is": pbo_5f,
        "rfm_le20_forensics": rfm_f,
        "lite5f_loo": loo_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "task1_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Task 1 DONE in {time.time() - t0:.1f}s] Saved task1_results.json", flush=True)


if __name__ == "__main__":
    main()
