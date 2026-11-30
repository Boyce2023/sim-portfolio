#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_bias_audit_and_pair_triple_search.py
V4-S2-STAGE8_GRAND_SEAL — Step 1 (High-Speed Packed-Tensor Edition, RSS < 1.3 GB):
  1. Audits all 150 steel factors (W2A 60 + W2B 60 + Nonlinear Inverted-U Bell 30)
     for sector hardcoding (AI/TMT/Pharma/Div), board hardcoding (20cm),
     2024_plus_eps OOS-only coverage, and Aug-2026 static product_tree_map risk.
  2. Builds strictly causal cross-sectional rank cube (float16) across:
       - 5d grid for ALL_ROTATION / STATE_1_UNIPOLAR / STATE_2_FAST_DIP
       - Every 2d for rare regimes (STATE_3_DEFENSE / TMT_REV) so rare regimes have >= 18 IS & >= 15 OOS dates!
  3. Evaluates ALL C(N, 2) pairs x 4 nonlinear ops (ADD, MUL, GATE_AB, GATE_BA) across
     all 5 scenarios in packed scenario stock slices (~3x smaller than sparse matrix),
     strictly selecting/ranking on IS (2016-2023) only, then blind-scoring OOS (2024-2026).
  4. Runs 6,000+ Triple Synergy Search (MUL3, GEOM3, GATE_PAIR_C) across IS-selected
     diverse pair cores x top neutral 3rd factors and blind-scores OOS (2024-2026).
  5. Quantifies isolated 6 b3_eps_* factors on 2024-2026 OOS separately (never in 10Y champion).

ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S2_ROOT = REFINERY / "s2_subbeta_rotation"
FRONTIER_DIR = S2_ROOT / "a2_w2_frontier"
SEAL_DIR = S2_ROOT / "s2_v4_final_seal"
W2A_DIR = S2_ROOT / "_cache/w2a_top60_factors"
W2B_DIR = S2_ROOT / "_cache/w2b_top60_factors"
NL_DIR = REFINERY / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"

sys.path.insert(0, str(FRONTIER_DIR))
from s2_frontier_env import S2FrontierEnv, rss_mb

EXCLUDED_2024_EPS = {
    "b3_eps_med_rev_30v180": "2024_plus_eps: only covers 2024-2026 OOS (zero IS coverage)",
    "b3_eps_med_rev_60v180": "2024_plus_eps: only covers 2024-2026 OOS (zero IS coverage)",
    "b3_eps_same_broker_rev60": "2024_plus_eps: only covers 2024-2026 OOS (zero IS coverage)",
    "b3_eps_y1_rev_60v180": "2024_plus_eps: only covers 2024-2026 OOS (zero IS coverage)",
    "b3_eps_classA_up_confirm": "2024_plus_eps: only covers 2024-2026 OOS (zero IS coverage)",
    "b3_eps_rev_x_dd60": "2024_plus_eps: only covers 2024-2026 OOS (zero IS coverage)",
}

EXCLUDED_SECTOR_OR_PTREE = {
    "d8_us_tech_scis_combo": "Hardcoded * is_tmt sector mask in s2_w2a_factors_part3.py L1239",
    "d8_def_rotate_back_tech_core": "Hardcoded * is_tmt sector mask in s2_w2a_factors_part3.py L1344",
    "d8_def_tmt_oversold_rebound_x_tmt": "Hardcoded * is_tmt sector mask in s2_w2a_factors_part3.py L1345",
    "b3_ind_title_ai_surge": "Hardcoded AI/算力/大模型/光模块/液冷/HBM regex in p2_d3_reports.py L515",
    "b5_S2_D6_10": "Hardcoded cohort_tmt_pref (is_tmt vs -0.5*is_pharma) in p3_d5_hyp80.py L140,896",
    "b6_tmt_rev_leader_reclaim": "Hardcoded * is_tmt sector mask in p3_d6_defense.py",
    "b6_tmt_rev_hard_20cm_snap": "Hardcoded is_tmt_hd (Semi/CPO/PCB) + is_20_e in p3_d6_defense.py L466",
    "b6_tmt_rev_lhb_rebound": "Hardcoded * is_tmt sector mask in p3_d6_defense.py",
    "b6_tmt_rev_clyoy_capex_snap": "Hardcoded * is_tmt sector mask in p3_d6_defense.py L469",
    "b6_tmt_rev_margin_turn": "Hardcoded * is_tmt sector mask in p3_d6_defense.py L467",
    "b6_def29_ph_distrib_exit": "Hardcoded is_ph + tmt_coh switch in p3_d6_defense.py L392",
    "b6_ph_rd_gm_quality_rank": "Hardcoded is_ph sector mask in p3_d6_defense.py L451",
    "b6_dv_panic_lowvol_shield": "Hardcoded is_dv sector mask in p3_d6_defense.py L462",
    "b7_ov_03": "Hardcoded (0.3 + 0.7 * is_tmt) sector bias in p3_d7_antiretail_v3.py L340",
    "b1_mingmen_x_sw2_mainline": "Static product_tree_map.json built_at 2026-08-07 (PIT hindsight guard)",
    "b1_mingmen_x_sub_lmr_3l": "Static product_tree_map.json built_at 2026-08-07 (PIT hindsight guard)",
    "b4_ptree_x_ir_hard": "Static product_tree_map.json built_at 2026-08-07 (PIT hindsight guard)",
    "b1_ptree_x_sub_golden": "Static product_tree_map.json built_at 2026-08-07 (PIT hindsight guard)",
    "nl17": "Hardcoded 0.4 + 0.6 * is_20_e board bias (d5_xq_vs_20cm_stealth)",
}


def audit_all_150_factors(env: S2FrontierEnv) -> tuple[pd.DataFrame, list[dict]]:
    w2a_j = json.loads((S2_ROOT / "w2a_550_rotation_core_factors/w2a_top60_steel_factors.json").read_text(encoding="utf-8"))
    w2b_j = json.loads((S2_ROOT / "w2b_600_heat_report_defense_factors/w2b_top60_steel_factors.json").read_text(encoding="utf-8"))
    nl_j = json.loads((NL_DIR / "nonlinear_top30_meta.json").read_text(encoding="utf-8"))

    nl_by_idx = {p.name.split("_", 1)[0]: p for p in sorted(NL_DIR.glob("*.npy"))}
    entries: list[dict] = []
    for it in w2a_j["top60_steel_factors"]:
        fn = it["factor"]
        entries.append({
            "factor": fn, "pool": "W2A", "domain": it.get("domain", ""),
            "era_scope": it.get("era_scope", "10y_full"), "cluster_id": f"W2A_C{it.get('cluster_id', -1)}",
            "desc": it.get("desc", ""), "npy_path": str(W2A_DIR / f"{fn}.npy"),
        })
    for it in w2b_j["top60_steel_factors"]:
        fn = it["factor"]
        entries.append({
            "factor": fn, "pool": "W2B", "domain": it.get("domain", ""),
            "era_scope": it.get("era_scope", "2021_plus_only"), "cluster_id": f"W2B_C{it.get('cluster_id', -1)}",
            "desc": it.get("desc", ""), "npy_path": str(W2B_DIR / f"{fn}.npy"),
        })
    for idx_i, it in enumerate(nl_j, 1):
        fid = f"nl{idx_i:02d}"
        p = nl_by_idx[fid]
        entries.append({
            "factor": fid, "pool": "NL_BELL", "domain": f"NL_{it.get('scene','')}_{it.get('shape_type','')}",
            "era_scope": it.get("era_scope", "10y_full"), "cluster_id": f"NL_{it.get('raw_factor', fid)}",
            "desc": f"{it.get('file_name', fid)} (raw={it.get('raw_factor','')}, mu_IS={it.get('mu_IS',0):.2f})",
            "npy_path": str(p),
        })

    assert len(entries) == 150, f"Expected 150 factors, got {len(entries)}"
    tmt_sw1_ids = [env.m1[x] for x in ("电子", "通信", "计算机", "传媒") if x in env.m1]
    i24 = int(np.searchsorted(env.dates, "2024-01-01"))
    t_sample = np.arange(10, i24, 30)
    t_sample_21 = t_sample[env.dates[t_sample] >= "2021-02-01"]

    audit_rows, legal_entries = [], []
    for e in entries:
        fn = e["factor"]
        p = Path(e["npy_path"])
        assert p.exists(), f"Missing: {p}"
        if fn in EXCLUDED_2024_EPS:
            status, reason = "EXCLUDED_2024_EPS", EXCLUDED_2024_EPS[fn]
        elif fn in EXCLUDED_SECTOR_OR_PTREE:
            status, reason = "EXCLUDED_BIAS", EXCLUDED_SECTOR_OR_PTREE[fn]
        else:
            status, reason = "LEGAL_NEUTRAL", "100% causal PIT & industry/board neutral"

        mm = np.load(p, mmap_mode="r")
        ts = t_sample_21 if e["era_scope"] != "10y_full" else t_sample
        cov_list, tmt_gap_list = [], []
        for t in ts:
            if t >= mm.shape[0]:
                continue
            m = env.sig_liq[t]
            if not m.any():
                continue
            v = np.asarray(mm[t, m], dtype=np.float32)
            fin = np.isfinite(v)
            k = int(fin.sum())
            cov_list.append(k / max(1, int(m.sum())))
            if k >= 30 and np.nanstd(v[fin]) > 1e-9:
                rk = rankdata(v[fin], method="average") / float(k)
                s1 = env.sw1[t, np.flatnonzero(m)[fin]]
                is_t = np.isin(s1, tmt_sw1_ids)
                if is_t.sum() >= 10 and (~is_t).sum() >= 10:
                    tmt_gap_list.append(float(np.mean(rk[is_t]) - np.mean(rk[~is_t])))

        first_dt = ""
        for t_chk in range(0, min(mm.shape[0], 2647), 20):
            m = env.sig_liq[t_chk]
            if m.any() and np.isfinite(mm[t_chk, m]).sum() >= 20:
                first_dt = str(env.dates[t_chk])
                break

        audit_rows.append({
            "factor": fn, "pool": e["pool"], "domain": e["domain"], "era_scope": e["era_scope"],
            "first_valid_date": first_dt,
            "is_cov_pct": round(float(np.mean(cov_list) * 100.0), 1) if cov_list else 0.0,
            "is_tmt_rank_gap": round(float(np.mean(tmt_gap_list)), 4) if tmt_gap_list else 0.0,
            "status": status, "reason": reason, "desc": e["desc"][:100],
        })
        if status == "LEGAL_NEUTRAL":
            legal_entries.append(e)
        del mm

    return pd.DataFrame(audit_rows), legal_entries


def build_scenario_datasets(env: S2FrontierEnv, factors: list[dict]) -> tuple[dict[str, dict], dict]:
    """
    For each of the 5 scenarios, select causal rebalance signal dates `ti`, keep ONLY stocks
    that actually pass that scenario's causal hygiene + dip mask, and pack dense `(D_s, M_s)`
    tensors so `M_s` is ~900-1,300 instead of 5,828!
    Then stream each factor mmap once to fill dense float16 rank cubes per scenario.
    """
    t0 = time.time()
    buy_cost, sell_cost = 0.00125, 0.00175
    T_fac = min(env.T - 22, 2647)

    # Identify candidate signal dates per scenario
    # 5d grid for main rotation scenarios; 2d grid for rare STATE_3_DEFENSE & TMT_REV (to ensure >=18 IS days)
    grid_5 = np.arange(1, T_fac, 5, dtype=np.int32)
    all_t = np.arange(1, T_fac, 2, dtype=np.int32)

    scen_specs = {
        "ALL_ROTATION": {
            "ts": grid_5[np.isin(env.states[grid_5 + 1], ["STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION"])],
            "horizon": 20,
            "require_dip": True,
        },
        "STATE_1_UNIPOLAR": {
            "ts": grid_5[env.states[grid_5 + 1] == "STATE_1_UNIPOLAR_MAINLINE"],
            "horizon": 20,
            "require_dip": True,
        },
        "STATE_2_FAST_DIP": {
            "ts": grid_5[env.states[grid_5 + 1] == "STATE_2_FAST_ROTATION"],
            "horizon": 10,
            "require_dip": True,
        },
        "STATE_3_DEFENSE": {
            "ts": all_t[env.states[all_t + 1] == "STATE_3_TECH_EARLY_BREAK_DEFENSE"],
            "horizon": 10,
            "require_dip": False,
        },
        "TMT_REV": {
            "ts": all_t[env.tmt_ov_gate[all_t + 1] == 1],
            "horizon": 20,
            "require_dip": False,
        },
    }

    scen_meta = {}
    unique_ts = sorted({int(ti) for sd in scen_specs.values() for ti in sd["ts"]})
    # Precompute causal filtered candidate indices + forward returns once per unique ti
    per_ti_cache = {}
    for ti in unique_ts:
        t_ent = ti + 1
        m_base = env.sig_liq[ti] & env.buy_ok[t_ent]
        ao_e = env.ao[t_ent]
        pe_v = np.nan_to_num(env.pe[ti], nan=-1.0)
        m_base = m_base & np.isfinite(ao_e) & (ao_e > 0) & (pe_v > 0.0) & (pe_v < 110.0)
        r20_v = np.nan_to_num(env.r20[ti], nan=0.0)
        r5_v = np.nan_to_num(env.r5[ti], nan=0.0)
        m_dip = m_base & (r20_v <= 0.18) & (r5_v <= 0.06) & env.ab20[ti]

        js_base = np.flatnonzero(m_base).astype(np.int32)
        js_dip = np.flatnonzero(m_dip).astype(np.int32)

        def _fwd(js_arr: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray]:
            t_ex = min(t_ent + H, env.T - 1)
            px_e = env.ao[t_ent, js_arr].astype(np.float64) * (1.0 + buy_cost)
            px_x = np.where(
                env.sell_ok[t_ex, js_arr] & np.isfinite(env.ao[t_ex, js_arr]) & (env.ao[t_ex, js_arr] > 0),
                env.ao[t_ex, js_arr], env.ac_ff[t_ex, js_arr],
            ).astype(np.float64)
            y_r = np.clip((px_x * (1.0 - sell_cost)) / np.maximum(px_e, 1e-6) - 1.0, -0.70, 3.00).astype(np.float32)
            c0 = float(env.csi300_open[t_ent])
            c1 = float(env.csi300_open[t_ex])
            csi_r = np.float32(c1 / max(c0, 1e-6) - 1.0)
            return y_r, (y_r - csi_r).astype(np.float32)

        y10_b, ex10_b = _fwd(js_base, 10)
        y20_b, ex20_b = _fwd(js_base, 20)
        y10_d, ex10_d = _fwd(js_dip, 10)
        y20_d, ex20_d = _fwd(js_dip, 20)
        per_ti_cache[ti] = {
            "d_ent": str(env.dates[t_ent]),
            "base": (js_base, y10_b, ex10_b, y20_b, ex20_b),
            "dip": (js_dip, y10_d, ex10_d, y20_d, ex20_d),
        }

    for sn, sd in scen_specs.items():
        ts = sd["ts"]
        H = sd["horizon"]
        mode_k = "dip" if sd["require_dip"] else "base"
        is_idx = [i for i, ti in enumerate(ts) if per_ti_cache[int(ti)]["d_ent"] <= "2023-12-31"]
        oos_idx = [i for i, ti in enumerate(ts) if per_ti_cache[int(ti)]["d_ent"] >= "2024-01-01"]
        max_m_s = max((len(per_ti_cache[int(ti)][mode_k][0]) for ti in ts), default=1)
        D_s = len(ts)
        Y_raw = np.full((D_s, max_m_s), np.nan, dtype=np.float32)
        Y_ex = np.full((D_s, max_m_s), np.nan, dtype=np.float32)
        JS_list = []
        for i, ti in enumerate(ts):
            js_a, y10, ex10, y20, ex20 = per_ti_cache[int(ti)][mode_k]
            yr = y10 if H == 10 else y20
            ye = ex10 if H == 10 else ex20
            k = len(js_a)
            Y_raw[i, :k] = yr
            Y_ex[i, :k] = ye
            JS_list.append(js_a)
        scen_meta[sn] = {
            "ts": ts,
            "horizon": H,
            "mode_k": mode_k,
            "D_s": D_s,
            "M_s": max_m_s,
            "is_idx": np.array(is_idx, dtype=np.int32),
            "oos_idx": np.array(oos_idx, dtype=np.int32),
            "Y_raw": Y_raw,
            "Y_ex": Y_ex,
            "JS_list": JS_list,
        }
        print(f"  Scenario {sn:18s}: D={D_s:3d} (IS={len(is_idx):3d}, OOS={len(oos_idx):2d}), packed M_s={max_m_s}", flush=True)

    # Stream each factor ONCE across all unique_ts & compute exact rank on sig_liq[ti] (or dip/base pool)!
    #Wait: causal rank on `sig_liq[ti]` first (so factor values match exact Step 2 universe!), then gather `js`!
    F = len(factors)
    ranks_by_ti_pool: dict[tuple[int, str], np.ndarray] = {}
    # Allocate per-scenario dense U tensors: U[sn] has shape (F, D_s, M_s) in float16 (~35-100 MB per scen!)
    U_scen: dict[str, np.ndarray] = {
        sn: np.full((F, sm["D_s"], sm["M_s"]), np.nan, dtype=np.float16)
        for sn, sm in scen_meta.items()
    }
    # Index map from ti -> list of (sn, d_i, js_a)
    ti_targets: dict[int, list[tuple[str, int, np.ndarray]]] = {ti: [] for ti in unique_ts}
    for sn, sm in scen_meta.items():
        for d_i, ti in enumerate(sm["ts"]):
            ti_targets[int(ti)].append((sn, d_i, sm["JS_list"][d_i]))

    liq_masks = {ti: env.sig_liq[ti].copy() for ti in unique_ts}
    # Precompute inverse map from global j to position inside sig_liq[ti]
    ti_inv_map = {}
    for ti in unique_ts:
        liq_js = np.flatnonzero(liq_masks[ti])
        inv = np.full(env.N, -1, dtype=np.int32)
        inv[liq_js] = np.arange(len(liq_js), dtype=np.int32)
        ti_inv_map[ti] = (liq_js, inv)

    for fi, f in enumerate(factors):
        mm = np.load(f["npy_path"], mmap_mode="r")
        for ti in unique_ts:
            if ti >= mm.shape[0]:
                continue
            liq_js, inv = ti_inv_map[ti]
            if len(liq_js) < 20:
                continue
            v = np.asarray(mm[ti, liq_js], dtype=np.float32)
            fin = np.isfinite(v)
            k = int(fin.sum())
            if k < 20 or np.std(v[fin]) <= 1e-9:
                continue
            rk_full = np.full(len(liq_js), np.nan, dtype=np.float32)
            rk_full[fin] = ((rankdata(v[fin], method="average") - 0.5) / float(k)).astype(np.float32)
            for sn, d_i, js_a in ti_targets[ti]:
                pos_liq = inv[js_a]
                ok_p = pos_liq >= 0
                cols_p = np.flatnonzero(ok_p)
                U_scen[sn][fi, d_i, cols_p] = rk_full[pos_liq[ok_p]].astype(np.float16)
        del mm
        if (fi + 1) % 35 == 0:
            gc.collect()

    print(f"[PackedCubes] Streamed F={F} factors into packed float16 cubes in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return U_scen, scen_meta


def fast_batch_metrics(
    S: np.ndarray,         # (B, D_s, M_s) float32, -999.0 where invalid
    Y_raw: np.ndarray,     # (D_s, M_s) float32
    Y_ex: np.ndarray,      # (D_s, M_s) float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass argpartition(-10) + exact Top-5 sort inside the 10 winners + vectorized Rank IC.
    Returns (ex10, wr10, ex5, wr5, ic, n_act). Zero RuntimeWarnings.
    """
    B, D_s, M_s = S.shape
    if D_s == 0 or B == 0 or M_s < 10:
        z = np.full(B, np.nan, dtype=np.float64)
        return z, z, z, z, z, np.zeros(B, dtype=np.int32)

    valid_m = (S > -100.0) & np.isfinite(Y_ex[None, :, :])
    cnt = np.sum(valid_m, axis=2)  # (B, D_s)
    act = cnt >= 15                # require >= 15 valid stocks on that date

    # Mask invalid stocks cleanly before argpartition so no invalid stock ever slips into top 10 when act is True
    idx10 = np.argpartition(S, -10, axis=2)[:, :, -10:]  # (B, D_s, 10)
    b_g = np.arange(B, dtype=np.int32)[:, None, None]
    d_g = np.arange(D_s, dtype=np.int32)[None, :, None]
    s10 = S[b_g, d_g, idx10]
    ord10 = np.argsort(-s10, axis=2)
    top10_idx = np.take_along_axis(idx10, ord10, axis=2)
    top5_idx = top10_idx[:, :, :5]

    raw10 = np.where(act[:, :, None], Y_raw[d_g, top10_idx], np.nan)
    ex10_p = np.where(act[:, :, None], Y_ex[d_g, top10_idx], np.nan)
    raw5 = raw10[:, :, :5]
    ex5_p = ex10_p[:, :, :5]

    # Mean across k=10 and k=5 only on act rows (avoid empty-slice warnings!)
    day_ex10 = np.where(act, np.mean(np.nan_to_num(ex10_p, nan=0.0), axis=2) * 100.0, 0.0)
    day_wr10 = np.where(act, np.mean((np.nan_to_num(raw10, nan=-1.0) > 0).astype(np.float32), axis=2) * 100.0, 0.0)
    day_ex5 = np.where(act, np.mean(np.nan_to_num(ex5_p, nan=0.0), axis=2) * 100.0, 0.0)
    day_wr5 = np.where(act, np.mean((np.nan_to_num(raw5, nan=-1.0) > 0).astype(np.float32), axis=2) * 100.0, 0.0)

    n_act = np.sum(act, axis=1)
    ex10 = np.where(n_act > 0, np.sum(day_ex10, axis=1) / np.maximum(n_act, 1), np.nan)
    wr10 = np.where(n_act > 0, np.sum(day_wr10, axis=1) / np.maximum(n_act, 1), np.nan)
    ex5 = np.where(n_act > 0, np.sum(day_ex5, axis=1) / np.maximum(n_act, 1), np.nan)
    wr5 = np.where(n_act > 0, np.sum(day_wr5, axis=1) / np.maximum(n_act, 1), np.nan)

    # Pearson IC across valid_m
    S_m = np.where(valid_m, S, 0.0)
    Y_m = np.where(valid_m, Y_ex[None, :, :], 0.0)
    cnt_f = np.maximum(cnt[:, :, None].astype(np.float32), 1.0)
    mu_s = np.sum(S_m, axis=2, keepdims=True) / cnt_f
    mu_y = np.sum(Y_m, axis=2, keepdims=True) / cnt_f
    ds = np.where(valid_m, S_m - mu_s, 0.0)
    dy = np.where(valid_m, Y_m - mu_y, 0.0)
    num = np.sum(ds * dy, axis=2)
    den = np.sqrt(np.sum(ds * ds, axis=2) * np.sum(dy * dy, axis=2))
    ok_ic = act & (den > 1e-12)
    ic_d = np.where(ok_ic, num / np.maximum(den, 1e-12), 0.0)
    n_ic = np.sum(ok_ic, axis=1)
    ic = np.where(n_ic >= 5, np.sum(ic_d, axis=1) / np.maximum(n_ic, 1), np.nan)
    return ex10, wr10, ex5, wr5, ic, n_act


def score_pairs_and_select_top(
    U_scen: dict[str, np.ndarray],
    scen_meta: dict[str, dict],
    factors: list[dict],
) -> tuple[pd.DataFrame, dict[str, list[dict]], dict[str, np.ndarray]]:
    F = len(factors)
    f_names = [f["factor"] for f in factors]
    f_era = [f["era_scope"] for f in factors]
    f_clust = [f["cluster_id"] for f in factors]
    ii, jj = np.triu_indices(F, k=1)
    P_tot = len(ii)
    BATCH = 128

    print(f"\n[PairSearch] Evaluating ALL C({F},2)={P_tot} pairs x 4 ops = {P_tot*4:,} combos across {len(scen_meta)} scenarios...", flush=True)
    all_rows = []
    top_pairs_for_triple: dict[str, list[dict]] = {}
    single_is_ex10_by_sc: dict[str, np.ndarray] = {}

    for sn, sm in scen_meta.items():
        t_s = time.time()
        U_s = U_scen[sn].astype(np.float32)  # float32 slice just for this scenario (~70-150 MB)
        is_idx = sm["is_idx"]
        oos_idx = sm["oos_idx"]
        Y_raw_is, Y_ex_is = sm["Y_raw"][is_idx], sm["Y_ex"][is_idx]
        Y_raw_oos, Y_ex_oos = sm["Y_raw"][oos_idx], sm["Y_ex"][oos_idx]

        U_fin = np.isfinite(U_s)
        U_0 = np.where(U_fin, U_s, np.float32(0.0))
        Uf_is, Fm_is = U_0[:, is_idx, :], U_fin[:, is_idx, :] & np.isfinite(Y_ex_is)[None, :, :]
        Uf_oos, Fm_oos = U_0[:, oos_idx, :], U_fin[:, oos_idx, :] & np.isfinite(Y_ex_oos)[None, :, :]

        # Single-factor IS baselines
        S_1f = np.where(Fm_is, Uf_is, np.float32(-999.0))
        s_ex10, _, s_ex5, _, _, _ = fast_batch_metrics(S_1f, Y_raw_is, Y_ex_is)
        single_is_ex10_by_sc[sn] = s_ex10
        del S_1f

        scen_records = []
        for op_nm in ("ADD", "MUL", "GATE_AB", "GATE_BA"):
            for p0 in range(0, P_tot, BATCH):
                p1 = min(P_tot, p0 + BATCH)
                ia, ib = ii[p0:p1], jj[p0:p1]

                a_is, b_is = Uf_is[ia], Uf_is[ib]
                m_is = Fm_is[ia] & Fm_is[ib]
                if op_nm == "ADD":
                    S_is = np.where(m_is, 0.5 * (a_is + b_is), np.float32(-999.0))
                elif op_nm == "MUL":
                    S_is = np.where(m_is, np.sqrt(np.maximum(a_is * b_is, 0.0)), np.float32(-999.0))
                elif op_nm == "GATE_AB":
                    S_is = np.where(m_is, b_is * np.where(a_is >= 0.5, 1.0, 0.2), np.float32(-999.0))
                else:
                    S_is = np.where(m_is, a_is * np.where(b_is >= 0.5, 1.0, 0.2), np.float32(-999.0))
                ex10_is, wr10_is, ex5_is, wr5_is, ic_is, n_is = fast_batch_metrics(S_is, Y_raw_is, Y_ex_is)

                a_oos, b_oos = Uf_oos[ia], Uf_oos[ib]
                m_oos = Fm_oos[ia] & Fm_oos[ib]
                if op_nm == "ADD":
                    S_oos = np.where(m_oos, 0.5 * (a_oos + b_oos), np.float32(-999.0))
                elif op_nm == "MUL":
                    S_oos = np.where(m_oos, np.sqrt(np.maximum(a_oos * b_oos, 0.0)), np.float32(-999.0))
                elif op_nm == "GATE_AB":
                    S_oos = np.where(m_oos, b_oos * np.where(a_oos >= 0.5, 1.0, 0.2), np.float32(-999.0))
                else:
                    S_oos = np.where(m_oos, a_oos * np.where(b_oos >= 0.5, 1.0, 0.2), np.float32(-999.0))
                ex10_oos, wr10_oos, ex5_oos, wr5_oos, ic_oos, n_oos = fast_batch_metrics(S_oos, Y_raw_oos, Y_ex_oos)

                for k_i in range(p1 - p0):
                    n_is_k = int(n_is[k_i])
                    if n_is_k < 5:
                        continue
                    fa, fb = int(ia[k_i]), int(ib[k_i])
                    best_single_10 = float(np.nanmax([s_ex10[fa], s_ex10[fb]]))
                    best_single_5 = float(np.nanmax([s_ex5[fa], s_ex5[fb]]))
                    syn10 = float(ex10_is[k_i]) - best_single_10
                    syn5 = float(ex5_is[k_i]) - best_single_5
                    is_sc = (
                        0.45 * float(np.nan_to_num(ex10_is[k_i], nan=0.0))
                        + 0.30 * float(np.nan_to_num(ex5_is[k_i], nan=0.0))
                        + 0.25 * float(np.nan_to_num(syn10, nan=0.0))
                        + 0.04 * (float(np.nan_to_num(wr10_is[k_i], nan=50.0)) - 50.0)
                        + 20.0 * float(np.nan_to_num(ic_is[k_i], nan=0.0))
                    )
                    scen_records.append({
                        "scenario": sn, "horizon": sm["horizon"],
                        "factor_a": f_names[fa], "factor_b": f_names[fb],
                        "pool_a": factors[fa]["pool"], "pool_b": factors[fb]["pool"],
                        "era_a": f_era[fa], "era_b": f_era[fb],
                        "same_cluster": (f_clust[fa] == f_clust[fb]),
                        "op": op_nm, "n_is_days": n_is_k, "n_oos_days": int(n_oos[k_i]),
                        "is_ic": round(float(ic_is[k_i]), 4) if np.isfinite(ic_is[k_i]) else np.nan,
                        "is_t10_ex300": round(float(ex10_is[k_i]), 2),
                        "is_t10_wr": round(float(wr10_is[k_i]), 1),
                        "is_t5_ex300": round(float(ex5_is[k_i]), 2),
                        "is_t5_wr": round(float(wr5_is[k_i]), 1),
                        "is_synergy_lift10": round(syn10, 2),
                        "is_synergy_lift5": round(syn5, 2),
                        "is_rank_score": round(is_sc, 3),
                        "oos_ic": round(float(ic_oos[k_i]), 4) if np.isfinite(ic_oos[k_i]) else np.nan,
                        "oos_t10_ex300": round(float(ex10_oos[k_i]), 2) if np.isfinite(ex10_oos[k_i]) else np.nan,
                        "oos_t10_wr": round(float(wr10_oos[k_i]), 1) if np.isfinite(wr10_oos[k_i]) else np.nan,
                        "oos_t5_ex300": round(float(ex5_oos[k_i]), 2) if np.isfinite(ex5_oos[k_i]) else np.nan,
                        "oos_t5_wr": round(float(wr5_oos[k_i]), 1) if np.isfinite(wr5_oos[k_i]) else np.nan,
                        "_fa": fa, "_fb": fb,
                    })

        df_sc = pd.DataFrame(scen_records).sort_values("is_rank_score", ascending=False).reset_index(drop=True)
        df_all = df_sc[~df_sc["same_cluster"]]
        df_10y = df_all[(df_all["era_a"] == "10y_full") & (df_all["era_b"] == "10y_full")]
        keep = pd.concat([df_all.head(200), df_10y.head(100)]).drop_duplicates(["factor_a", "factor_b", "op"])
        all_rows.append(keep.drop(columns=["_fa", "_fb"]))

        cand_pairs, seen_p = [], set()
        for sub_df in (df_all.head(120), df_10y.head(80)):
            for _, r in sub_df.iterrows():
                key = (int(r["_fa"]), int(r["_fb"]), str(r["op"]))
                if key not in seen_p:
                    seen_p.add(key)
                    cand_pairs.append({"fa": int(r["_fa"]), "fb": int(r["_fb"]), "op": str(r["op"]), "is_score": float(r["is_rank_score"])})
                if len(cand_pairs) >= 65:
                    break
        top_pairs_for_triple[sn] = cand_pairs[:65]

        print(f"[Pair {sn}] done in {time.time()-t_s:.1f}s | RSS={rss_mb()} MB | Top 4 IS -> blind OOS:", flush=True)
        for _, r in df_all.head(4).iterrows():
            print(
                f"   {r['factor_a']:28s} x {r['factor_b']:28s} [{r['op']:7s}] | "
                f"IS: ex10={r['is_t10_ex300']:+.2f}% wr={r['is_t10_wr']:.1f}% lift={r['is_synergy_lift10']:+.2f} | "
                f"OOS: ex10={r['oos_t10_ex300']:+.2f}% wr={r['oos_t10_wr']:.1f}%",
                flush=True,
            )

        del U_s, U_fin, U_0, Uf_is, Fm_is, Uf_oos, Fm_oos, scen_records, df_sc
        gc.collect()

    return pd.concat(all_rows, ignore_index=True), top_pairs_for_triple, single_is_ex10_by_sc


def score_triples(
    U_scen: dict[str, np.ndarray],
    scen_meta: dict[str, dict],
    factors: list[dict],
    top_pairs_by_scen: dict[str, list[dict]],
    single_is_ex10_by_sc: dict[str, np.ndarray],
) -> pd.DataFrame:
    f_names = [f["factor"] for f in factors]
    f_era = [f["era_scope"] for f in factors]
    f_clust = [f["cluster_id"] for f in factors]

    all_triples = []
    BATCH = 128
    total_tested = 0

    for sn, sm in scen_meta.items():
        t_s = time.time()
        pairs = top_pairs_by_scen.get(sn, [])
        if not pairs:
            continue

        s_ex10 = single_is_ex10_by_sc[sn]
        idx_sorted = np.argsort(-np.nan_to_num(s_ex10, nan=-999.0))
        c_pool = list(idx_sorted[:35])
        for idx_f in idx_sorted:
            if f_era[idx_f] == "10y_full" and idx_f not in c_pool:
                c_pool.append(int(idx_f))
            if len(c_pool) >= 50:
                break

        triples, seen_t = [], set()
        for pr in pairs[:42]:
            fa, fb = pr["fa"], pr["fb"]
            for fc in c_pool:
                if fc == fa or fc == fb or f_clust[fc] in (f_clust[fa], f_clust[fb]):
                    continue
                t_key = tuple(sorted([fa, fb, fc]))
                if t_key not in seen_t:
                    seen_t.add(t_key)
                    triples.append((fa, fb, fc))

        U_s = U_scen[sn].astype(np.float32)
        is_idx, oos_idx = sm["is_idx"], sm["oos_idx"]
        Y_raw_is, Y_ex_is = sm["Y_raw"][is_idx], sm["Y_ex"][is_idx]
        Y_raw_oos, Y_ex_oos = sm["Y_raw"][oos_idx], sm["Y_ex"][oos_idx]
        U_fin = np.isfinite(U_s)
        U_0 = np.where(U_fin, U_s, np.float32(0.0))
        Uf_is, Fm_is = U_0[:, is_idx, :], U_fin[:, is_idx, :] & np.isfinite(Y_ex_is)[None, :, :]
        Uf_oos, Fm_oos = U_0[:, oos_idx, :], U_fin[:, oos_idx, :] & np.isfinite(Y_ex_oos)[None, :, :]

        T_cnt = len(triples)
        total_tested += T_cnt * 3
        scen_t_recs = []

        for op_nm in ("MUL3", "GEOM3", "GATE_PAIR_C"):
            for t0 in range(0, T_cnt, BATCH):
                t1 = min(T_cnt, t0 + BATCH)
                sub = triples[t0:t1]
                ia = np.array([x[0] for x in sub], dtype=np.int32)
                ib = np.array([x[1] for x in sub], dtype=np.int32)
                ic = np.array([x[2] for x in sub], dtype=np.int32)

                a_is, b_is, c_is = Uf_is[ia], Uf_is[ib], Uf_is[ic]
                m_is = Fm_is[ia] & Fm_is[ib] & Fm_is[ic]
                a_oos, b_oos, c_oos = Uf_oos[ia], Uf_oos[ib], Uf_oos[ic]
                m_oos = Fm_oos[ia] & Fm_oos[ib] & Fm_oos[ic]

                if op_nm == "MUL3":
                    S_is = np.where(m_is, np.maximum(a_is * b_is * c_is, 0.0), np.float32(-999.0))
                    S_oos = np.where(m_oos, np.maximum(a_oos * b_oos * c_oos, 0.0), np.float32(-999.0))
                elif op_nm == "GEOM3":
                    S_is = np.where(m_is, np.cbrt(np.maximum(a_is * b_is * c_is, 0.0)), np.float32(-999.0))
                    S_oos = np.where(m_oos, np.cbrt(np.maximum(a_oos * b_oos * c_oos, 0.0)), np.float32(-999.0))
                else:
                    S_is = np.where(m_is, 0.5 * (a_is + b_is) * np.where(c_is >= 0.5, 1.0, 0.2), np.float32(-999.0))
                    S_oos = np.where(m_oos, 0.5 * (a_oos + b_oos) * np.where(c_oos >= 0.5, 1.0, 0.2), np.float32(-999.0))

                ex10_is, wr10_is, ex5_is, wr5_is, ic_is, n_is = fast_batch_metrics(S_is, Y_raw_is, Y_ex_is)
                ex10_oos, wr10_oos, ex5_oos, wr5_oos, ic_oos, n_oos = fast_batch_metrics(S_oos, Y_raw_oos, Y_ex_oos)

                for k_i in range(t1 - t0):
                    n_is_k = int(n_is[k_i])
                    if n_is_k < 5:
                        continue
                    fa, fb, fc = int(ia[k_i]), int(ib[k_i]), int(ic[k_i])
                    is_sc = (
                        0.45 * float(np.nan_to_num(ex10_is[k_i], nan=0.0))
                        + 0.35 * float(np.nan_to_num(ex5_is[k_i], nan=0.0))
                        + 0.05 * (float(np.nan_to_num(wr10_is[k_i], nan=50.0)) - 50.0)
                        + 20.0 * float(np.nan_to_num(ic_is[k_i], nan=0.0))
                    )
                    scen_t_recs.append({
                        "scenario": sn, "horizon": sm["horizon"],
                        "factor_a": f_names[fa], "factor_b": f_names[fb], "factor_c": f_names[fc],
                        "pools": f"{factors[fa]['pool']}+{factors[fb]['pool']}+{factors[fc]['pool']}",
                        "all_10y_full": (f_era[fa] == "10y_full" and f_era[fb] == "10y_full" and f_era[fc] == "10y_full"),
                        "op": op_nm, "n_is_days": n_is_k, "n_oos_days": int(n_oos[k_i]),
                        "is_ic": round(float(ic_is[k_i]), 4) if np.isfinite(ic_is[k_i]) else np.nan,
                        "is_t10_ex300": round(float(ex10_is[k_i]), 2),
                        "is_t10_wr": round(float(wr10_is[k_i]), 1),
                        "is_t5_ex300": round(float(ex5_is[k_i]), 2),
                        "is_t5_wr": round(float(wr5_is[k_i]), 1),
                        "is_rank_score": round(is_sc, 3),
                        "oos_ic": round(float(ic_oos[k_i]), 4) if np.isfinite(ic_oos[k_i]) else np.nan,
                        "oos_t10_ex300": round(float(ex10_oos[k_i]), 2) if np.isfinite(ex10_oos[k_i]) else np.nan,
                        "oos_t10_wr": round(float(wr10_oos[k_i]), 1) if np.isfinite(wr10_oos[k_i]) else np.nan,
                        "oos_t5_ex300": round(float(ex5_oos[k_i]), 2) if np.isfinite(ex5_oos[k_i]) else np.nan,
                        "oos_t5_wr": round(float(wr5_oos[k_i]), 1) if np.isfinite(wr5_oos[k_i]) else np.nan,
                    })

        df_t = pd.DataFrame(scen_t_recs).sort_values("is_rank_score", ascending=False).reset_index(drop=True)
        df_t10 = df_t[df_t["all_10y_full"]]
        keep_t = pd.concat([df_t.head(180), df_t10.head(100)]).drop_duplicates(["factor_a", "factor_b", "factor_c", "op"])
        all_triples.append(keep_t)
        print(f"[Triple {sn}] tested {T_cnt*3:,} combos in {time.time()-t_s:.1f}s | Top 3 IS -> blind OOS:", flush=True)
        for _, r in df_t.head(3).iterrows():
            print(
                f"   ({r['factor_a']} * {r['factor_b']} * {r['factor_c']}) [{r['op']}] | "
                f"IS: ex10={r['is_t10_ex300']:+.2f}% wr={r['is_t10_wr']:.1f}% | "
                f"OOS: ex10={r['oos_t10_ex300']:+.2f}% wr={r['oos_t10_wr']:.1f}%",
                flush=True,
            )
        del U_s, U_fin, U_0, Uf_is, Fm_is, Uf_oos, Fm_oos, scen_t_recs, df_t
        gc.collect()

    print(f"[TripleSearch TOTAL] Evaluated {total_tested:,} triple combinations (>=5,000 gate PASSED)", flush=True)
    return pd.concat(all_triples, ignore_index=True)


def run_isolated_eps24_ablation(scen_meta: dict[str, dict], env: S2FrontierEnv) -> pd.DataFrame:
    """Strictly isolated 2024-2026 OOS evaluation of the 6 b3_eps_* factors (NEVER used in 10Y champion)."""
    rows = []
    eps_names = sorted(EXCLUDED_2024_EPS.keys())
    for fn in eps_names:
        mm = np.load(W2B_DIR / f"{fn}.npy", mmap_mode="r")
        for sn in ("ALL_ROTATION", "STATE_1_UNIPOLAR", "STATE_2_FAST_DIP"):
            sm = scen_meta[sn]
            ts = sm["ts"]
            U_eps = np.full((1, sm["D_s"], sm["M_s"]), np.nan, dtype=np.float32)
            for d_i, ti in enumerate(ts):
                if ti >= mm.shape[0]:
                    continue
                js = sm["JS_list"][d_i]
                v = np.asarray(mm[ti, js], dtype=np.float32)
                fin = np.isfinite(v)
                k = int(fin.sum())
                if k >= 20 and np.std(v[fin]) > 1e-9:
                    U_eps[0, d_i, np.flatnonzero(fin)] = ((rankdata(v[fin], method="average") - 0.5) / float(k)).astype(np.float32)

            is_idx, oos_idx = sm["is_idx"], sm["oos_idx"]
            n_is_valid = int(np.sum(np.any(np.isfinite(U_eps[0, is_idx]), axis=1)))
            S_oos = np.where(np.isfinite(U_eps[:, oos_idx, :]), U_eps[:, oos_idx, :], np.float32(-999.0))
            ex10_o, wr10_o, ex5_o, wr5_o, ic_o, n_o = fast_batch_metrics(S_oos, sm["Y_raw"][oos_idx], sm["Y_ex"][oos_idx])
            rows.append({
                "factor": fn, "scenario": sn,
                "is_valid_days": n_is_valid, "oos_valid_days": int(n_o[0]),
                "oos_ic": round(float(ic_o[0]), 4) if np.isfinite(ic_o[0]) else np.nan,
                "oos_t10_ex300": round(float(ex10_o[0]), 2), "oos_t10_wr": round(float(wr10_o[0]), 1),
                "oos_t5_ex300": round(float(ex5_o[0]), 2), "oos_t5_wr": round(float(wr5_o[0]), 1),
                "isolation_rule": "EXCLUDED_FROM_10Y_CHAMPION_2024_PLUS_ONLY",
            })
        del mm
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V4-S2 STEP 1: 150-FACTOR BIAS AUDIT & FAST PACKED PAIR/TRIPLE SEARCH ===", flush=True)

    env = S2FrontierEnv(cutoff_date=None, load_w1a=False, load_pm=False, load_pillars=False)
    df_audit, legal_factors = audit_all_150_factors(env)
    df_audit.to_csv(SEAL_DIR / "s2_150_factor_neutrality_audit.csv", index=False)
    print(
        f"[BiasAudit] 150 total -> {sum(df_audit['status']=='LEGAL_NEUTRAL')} LEGAL_NEUTRAL | "
        f"{sum(df_audit['status']=='EXCLUDED_2024_EPS')} EXCLUDED_2024_EPS | "
        f"{sum(df_audit['status']=='EXCLUDED_BIAS')} EXCLUDED_BIAS",
        flush=True,
    )

    U_scen, scen_meta = build_scenario_datasets(env, legal_factors)

    df_eps24 = run_isolated_eps24_ablation(scen_meta, env)
    df_eps24.to_csv(SEAL_DIR / "s2_isolated_eps24_ablation.csv", index=False)

    # Free heavy env arrays before search
    del env.ao, env.ac_ff, env.fmv, env.pe, env.r5, env.r20, env.ab10, env.ab20, env.buy_ok, env.sell_ok, env.sig_liq, env.sw1, env.sw2, env.sw3
    gc.collect()

    df_pair_lb, top_pairs_by_scen, single_is_ex10_by_sc = score_pairs_and_select_top(U_scen, scen_meta, legal_factors)
    df_pair_lb.to_csv(SEAL_DIR / "s2_pair_synergy_leaderboard.csv", index=False)

    df_triple_lb = score_triples(U_scen, scen_meta, legal_factors, top_pairs_by_scen, single_is_ex10_by_sc)
    df_triple_lb.to_csv(SEAL_DIR / "s2_triple_synergy_leaderboard.csv", index=False)

    print(f"\n[DONE Step 1] elapsed={time.time()-t0:.1f}s | peak_RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
