#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_2to3_lib.py — Clean LOO hard-gate evaluator for s_2to3 (incl open/psz/C2/S5/reg10d/A1-A4)."""
from __future__ import annotations

import os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
CACHE_DIR = OUT_DIR / "_cache"

for _p in (SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm", str(OUT_DIR)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _decay_common as dc  # noqa: E402
import _w5_common as w5c  # noqa: E402

ANC_Q25 = 40.715728759765625
REF3_Q10 = 0.4957034051418304
REF3_Q90 = 0.8106017708778381


def load_2to3_env(mkt_amt_t: dict[str, float]) -> dict[str, Any]:
    meta = pickle.load(open(dc.CACHE_DIR / "meta_cal.pkl", "rb"))
    c23 = pickle.load(open(CACHE_DIR / "w5_2to3_pref_cache.pkl", "rb"))
    return {
        "hc": c23["hist_cand"], "sim_map": c23["sim_map"], "dft": c23["df_tf"],
        "cal": meta["cal_5y"], "c300": meta["c300"], "mkt_amt_t": mkt_amt_t,
    }


def _apply_s5_vec(df: pd.DataFrame, sc_col: str, amt_map: dict[str, float], spec: dict[str, Any]) -> np.ndarray:
    sc = df[sc_col].to_numpy(float).copy()
    if df.empty:
        return sc
    dts = df["dt"].astype(str).str[:10].to_numpy()
    s5_mode = spec.get("s5_mode", "amt13t")
    if s5_mode == "off":
        return sc
    active = np.array([amt_map.get(d, 0.0) >= 1.3 for d in dts], dtype=bool) if s5_mode == "amt13t" else (
        (dts >= "2025-01-01") & np.array([amt_map.get(d, 0.0) >= 1.3 for d in dts], dtype=bool)
        if s5_mode == "oos_13t" else np.ones(len(df), dtype=bool)
    )
    anc = df["anc_nf"].to_numpy(float)
    ref3 = df["ref3_c20"].to_numpy(float)
    if not spec.get("no_s5_anc"):
        anc_hit = (~np.isfinite(anc)) | (anc <= ANC_Q25)
        sc -= np.where(active & anc_hit, 10.0, 0.0)
    if not spec.get("no_s5_ref3"):
        r3_pos = np.where(np.isfinite(ref3), np.clip((ref3 - REF3_Q10) / (REF3_Q90 - REF3_Q10), 0.0, 1.0), 0.0)
        sc -= np.where(active & (r3_pos >= 0.75), 10.0, 0.0)
    return sc


def eval_2to3_gate_variant(env: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = spec or {}
    hc, smap, dft = env["hc"], env["sim_map"], env["dft"]
    open_lo = float(spec.get("open_lo", -0.065))
    open_hi = float(spec.get("open_hi", 0.025))
    psz_max = int(spec.get("psz_max", 15))
    c2_mode = spec.get("c2_mode", "oos20")
    no_reg = bool(spec.get("no_reg10d", False))
    no_w1 = bool(spec.get("no_w1_a18", False))
    thr = float(spec.get("thr", 90.0))

    parts = []
    # Historical rows
    mh = hc["bmask"].to_numpy(bool) & hc["open_pct"].between(open_lo, open_hi).to_numpy(bool) & (hc["psz_kpl"].to_numpy(int) < psz_max)
    if not no_reg:
        mh &= (~hc["has_reg_10d"].to_numpy(bool))
    if not no_w1:
        mh &= (~hc["w1_veto_a18"].to_numpy(bool))
    sc_h = hc["score"].to_numpy(float).copy()
    sv_h = hc["sv_org_60d"].fillna(0).to_numpy(float)
    dt_h = hc["buy_date"].astype(str).str[:10].to_numpy()
    if c2_mode == "oos20":
        mh &= ~((dt_h >= "2025-01-01") & (sv_h >= 20))
    elif c2_mode == "all5y20":
        mh &= ~(sv_h >= 20)
    elif c2_mode == "oos25":
        mh &= ~((dt_h >= "2025-01-01") & (sv_h >= 25))
    elif c2_mode == "soft_p10":
        sc_h -= np.where((dt_h >= "2025-01-01") & (sv_h >= 20), 10.0, 0.0)
    mh &= (sc_h >= thr)
    for r in hc.loc[mh].assign(sc_pre=sc_h[mh]).itertuples(index=False):
        k = (str(r.buy_date)[:10], str(r.code).zfill(6))
        sm = smap.get(k)
        if sm is None:
            continue
        parts.append({
            "dt": k[0], "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
            "c6": k[1], "name": str(r.name), "score": float(r.sc_pre), "open_pct": float(r.open_pct),
            "plate_sz": int(r.psz_kpl), "net_ret_030": float(sm["net_ret_030"]), "net_ret_080": float(sm["net_ret_080"]),
            "mtm_pairs_030": sm["mtm_pairs_030"], "anc_nf": float(r.anc_nf), "ref3_c20": float(r.ref3_c20),
            "t1_max_dt": r.t1_max_dt, "t1_dt_cnt": r.t1_dt_cnt, "t1_wave1_dt": r.t1_wave1_dt, "t1_wave2_dt": r.t1_wave2_dt,
        })

    # TF rows (2026-11-12..2026-12-03)
    mt = dft["buyable"].fillna(False).to_numpy(bool) & dft["open_pct"].between(open_lo, open_hi).to_numpy(bool) & (dft["plate_sz"].to_numpy(int) < psz_max) & dft["net_ret_080"].notna().to_numpy(bool)
    if not no_w1:
        mt &= (~dft["w1_veto_a18"].to_numpy(bool))
    sc_t = dft["base_sc"].to_numpy(float).copy()
    sv_t = dft["sv_org_60d"].fillna(0).to_numpy(float)
    if c2_mode in ("oos20", "all5y20"):
        mt &= ~(sv_t >= 20)
    elif c2_mode == "oos25":
        mt &= ~(sv_t >= 25)
    elif c2_mode == "soft_p10":
        sc_t -= np.where(sv_t >= 20, 10.0, 0.0)
    mt &= (sc_t >= thr)
    for r in dft.loc[mt].assign(sc_pre=sc_t[mt]).itertuples(index=False):
        parts.append({
            "dt": str(r.dt)[:10], "exit_dt": str(r.exit_dt)[:10], "buy_hhmm": int(r.buy_hhmm), "exit_hhmm": int(r.exit_hhmm),
            "c6": str(r.c6).zfill(6), "name": str(r.name), "score": float(r.sc_pre), "open_pct": float(r.open_pct),
            "plate_sz": int(r.plate_sz), "net_ret_030": float(r.net_ret_030), "net_ret_080": float(r.net_ret_080),
            "mtm_pairs_030": r.mtm_pairs_030, "anc_nf": float(r.anc_nf), "ref3_c20": float(r.ref3_c20),
            "t1_max_dt": r.t1_max_dt, "t1_dt_cnt": r.t1_dt_cnt, "t1_wave1_dt": r.t1_wave1_dt, "t1_wave2_dt": r.t1_wave2_dt,
        })

    df_all = pd.DataFrame(parts)
    top1, s61_df = pd.DataFrame(), pd.DataFrame()
    if not df_all.empty:
        df_all["sort_key_extra"] = [(-float(o), -int(p)) for o, p in zip(df_all["open_pct"], df_all["plate_sz"])]
        df_all = df_all.sort_values(["dt", "score", "open_pct", "plate_sz", "c6"], ascending=[True, False, True, True, True]).reset_index(drop=True)
        df_all["sc_s5"] = _apply_s5_vec(df_all, "score", env["mkt_amt_t"], spec)
        if spec.get("allow_rank2"):
            df_pass = df_all[df_all["sc_s5"] >= thr].copy()
            df_pass = df_pass.sort_values(["dt", "sc_s5", "open_pct", "plate_sz", "c6"], ascending=[True, False, True, True, True])
            df_pass["score"] = df_pass["sc_s5"]; df_pass["_sc_use"] = df_pass["sc_s5"]; df_pass["is_untrig"] = False
            top1 = df_pass.drop_duplicates("dt", keep="first").reset_index(drop=True)
            rows_s, bu = [], ""
            for _, r in top1.iterrows():
                if r["dt"] <= bu:
                    continue
                bu = r["exit_dt"]; rows_s.append(r)
            s61_df = pd.DataFrame(rows_s).reset_index(drop=True)
        else:
            rk1_pre = df_all.drop_duplicates("dt", keep="first").copy()
            rk1_post = rk1_pre[rk1_pre["sc_s5"] >= thr].copy()
            rk1_post["score"] = rk1_post["sc_s5"]; rk1_post["_sc_use"] = rk1_post["sc_s5"]; rk1_post["is_untrig"] = False
            top1 = rk1_post.reset_index(drop=True)
            rows_s, bu = [], ""
            for _, r in rk1_pre.iterrows():
                if r["dt"] <= bu:
                    continue
                bu = r["exit_dt"]
                if r["sc_s5"] >= thr:
                    r2 = r.copy(); r2["score"] = r["sc_s5"]; r2["_sc_use"] = r["sc_s5"]; r2["is_untrig"] = False
                    rows_s.append(r2)
            s61_df = pd.DataFrame(rows_s).reset_index(drop=True)
    perf = w5c.eval_single_slot_periods_df(top1, env["cal"], env["c300"])
    return {"df_all": df_all, "top1": top1, "s61_df": s61_df, "perf": perf, "cand_pre_s5": len(df_all)}
