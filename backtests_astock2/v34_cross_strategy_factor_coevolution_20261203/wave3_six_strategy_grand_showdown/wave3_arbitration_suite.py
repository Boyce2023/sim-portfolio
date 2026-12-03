#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""wave3_arbitration_suite.py — Modular Builders & Diagnostics for Wave 3 Six-Strategy Grand Showdown.

Provides:
  - Loading of Wave 2B (S1..S4) + Wave 2A (ERBO, CM20) pools and unified PX hub
  - IS-only z_excess calibration (`(score - thr) / std_IS`, zero VAL/VAULT leak)
  - IS-only regime calibration check for CM20 (20cm 补涨)
  - Simultaneous 15-cell neighborhood perturbation (`thr ± 2` x `w_mult ± 20%`)
  - Truncation parity (`2024-12-31`), friction matrix (`30/50/120 bps`), Mode A, and VAULT/added trade audits.
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3_DIR = Path(__file__).resolve().parent
COEV_DIR = W3_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
CACHE_DIR = W3_DIR / "_cache"
TMP_DIR = Path("/tmp/w3_tmp")

for _p in (str(W3_DIR), str(COEV_DIR), str(W2B_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
from _coev_engine import precompute_exit_outcomes  # noqa: E402
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo  # noqa: E402
from run_20cm_r1_to_r9 import gate_20cm  # noqa: E402
import wave3_unified_engine as ueng  # noqa: E402


def load_wave3_data(cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Load unified px_hub, V3 pools (S1..S4), Wave 2A pools (ERBO, CM20), and frozen specs with RSS < 1400 MB."""
    import gc
    import pyarrow as pa
    try:
        pa.set_memory_pool(pa.system_memory_pool())
    except Exception:
        pass

    px_path = TMP_DIR / f"w3_px_hub_{cutoff}.pkl"
    with open(px_path, "rb") as f:
        hub = pickle.load(f)
    hub_w2b, _, ref_tags = w2be.load_ro_hub_and_ref()
    # Remap ref_tags from hub_w2b (ts_old, m_old) into unified hub (ts_new, m_new) by (date, ticker)
    w2b_dates = hub_w2b["dates"]
    w2b_tickers = hub_w2b["tickers"]
    remapped_ref_tags: dict[tuple[int, int], bool] = {}
    for (ts_o, m_o), val in ref_tags.items():
        ti_n = hub["d2i"].get(str(w2b_dates[ts_o]), -1)
        mi_n = hub["t2m"].get(str(w2b_tickers[m_o]), -1)
        if ti_n >= 0 and mi_n >= 0:
            remapped_ref_tags[(ti_n, mi_n)] = bool(val)
    del hub_w2b, ref_tags
    gc.collect()

    st_all = get_v3_stage_terms()
    term_cols_by_fam = {
        fam: {t["col"] for k, d in st_all.items() for t in d.get(fam, [])}
        for fam in ("S1", "S2", "S3", "S4")
    }

    v3_dfs = {}
    for fam in ("S1", "S2", "S3", "S4"):
        if cutoff == "2024-12-31":
            df = pd.read_parquet(W2B_DIR / "_cache" / f"trunc_{fam.lower()}_20241231.parquet")
        else:
            iv = pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fam.lower()}_isval.parquet")
            va = pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fam.lower()}_vault.parquet")
            df = pd.concat([iv, va], ignore_index=True)
            del iv, va
            if fam == "S1":
                df = w2be.recompute_s1_buyable_post_1127(df, hub)
        keep_v3 = [
            c for c in dict.fromkeys(
                ["date", "ticker", w2be.NATIVE_SC_COL[fam], "tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"]
                + sorted(term_cols_by_fam[fam])
            ) if c in df.columns
        ]
        v3_dfs[fam] = df[keep_v3].copy()
        del df
    tags = w2be.extend_tags_from_dfs(remapped_ref_tags, hub, v3_dfs)
    del remapped_ref_tags
    gc.collect()

    fr_erbo = json.loads((W2_DIR / "track_erbo_thermo/round_9_frozen_params.json").read_text())
    fr_20cm = json.loads((W2_DIR / "track_20cm_thermo/round_9_frozen_params.json").read_text())

    # Load one swing track at a time, precompute outcomes, then prune to needed scorecard/gate/regime cols
    erbo_keep = [
        "sig_date", "code", "ticker", "pit_name", "best_theme", "d1_amt_yi", "d1_fmv_yi",
        "t0_sell_c_str", "t1o_gap_pct", "w1a_sc_final", "w1a_sc_inst", "w1a_sc_t1o", "w1a_sc_inst_t1o", "w1a_tie_coev",
        "thm_cs_in_fangong_5d", "thm_fn_stk_20d_days", "thm_m2_dead_any_sw2", "thm_m2_sw2_flash_rk5",
        "thm_m3_awake_strict", "thm_st_yest_zt20_prem", "thm_st_zb20_rate_t", "thm_st_zt20_cnt_t", "thm_t0_auc_peer_nuke",
        "t1o_fn_stale_rehash", "t1o_fn_stk_24h_denial", "t1o_m4_peer_nuke", "t1o_m4_peer_overheat_gt45",
        "t1o_m4_peer_yizi_cnt", "t1o_us_drop_lt3", "t1o_us_s4_5d",
    ]
    cm20_keep = [
        "sig_date", "code", "ticker", "pit_name", "best_theme", "d1_amt_yi", "d1_fmv_yi",
        "t0_sell_c_str", "t1o_gap_pct", "w1a_sc_final", "w1a_sc_inst", "w1a_sc_t1o", "w1a_sc_inst_t1o", "w1a_tie_coev",
        "is_5d_eod_ret", "d9_mkt_ew_r5", "d9_mkt_zb_rate", "d9_chinext_vs_ma20", "d9_mkt_amt_5v20", "d1_pos180",
        "thm_cs_mkt_max_board", "thm_cs_same_theme_promo2", "thm_fn_fresh_burst", "thm_fn_stk_20d_days",
        "thm_m1_early_no_siphon", "thm_m1_pion_sweet_4_22", "thm_m1x_20cm_1d", "thm_m1x_20cm_3d", "thm_m1x_lb3_1d",
        "thm_m2_dead_any_sw2", "thm_m3_awake_strict", "thm_st_yest_zt20_prem", "thm_st_zb20_rate_t",
        "thm_st_zt10_cnt_t", "thm_st_zt20_cnt_t", "thm_t0_auc_peer_nuke", "thm_t0_us_1d_ret", "thm_u3_stage_dormant",
        "t1o_fn_stk_24h_denial", "t1o_m4_peer_nuke", "t1o_m4_peer_overheat_gt45", "t1o_us_drop_lt3", "t1o_us_strong_20d",
    ]
    keep_map = {"erbo": erbo_keep, "20cm": cm20_keep}
    swing_dfs = {}
    outcomes = {}
    for trk in ("erbo", "20cm"):
        if cutoff == "2024-12-31":
            df = pd.read_parquet(CACHE_DIR / f"trunc_{trk}_20241231.parquet")
        else:
            p_is = pd.read_parquet(CACHE_DIR / f"pool_{trk}_is.parquet")
            p_val = pd.read_parquet(CACHE_DIR / f"pool_{trk}_val.parquet")
            p_vt = pd.read_parquet(CACHE_DIR / f"pool_{trk}_vault.parquet")
            df = pd.concat([p_is, p_val, p_vt], ignore_index=True).sort_values(["sig_date", "code"]).reset_index(drop=True)
            del p_is, p_val, p_vt
        if trk == "erbo":
            outcomes["ERBO_OPEN_BASE"] = precompute_exit_outcomes(df, "OPEN", fr_erbo["inst_t1o"]["exit_cfg"])
            outcomes["ERBO_EOD_TP18"] = precompute_exit_outcomes(df, "EOD", fr_erbo["inst_eod"]["exit_cfg"])
        else:
            outcomes["CM20_EOD_TP25"] = precompute_exit_outcomes(df, "EOD", fr_20cm["inst_eod"]["exit_cfg"])
            outcomes["CM20_OPEN_STALL3"] = precompute_exit_outcomes(df, "OPEN", fr_20cm["inst_t1o"]["exit_cfg"])
        cols_k = [c for c in keep_map[trk] if c in df.columns]
        swing_dfs[trk] = df[cols_k].copy()
        del df
        gc.collect()
        pa.default_memory_pool().release_unused()

    return {
        "hub": hub, "tags": tags, "v3_dfs": v3_dfs, "swing_dfs": swing_dfs,
        "fr_erbo": fr_erbo, "fr_20cm": fr_20cm, "outcomes": outcomes,
    }


def get_v3_stage_terms() -> dict[str, dict[str, list[dict[str, Any]]]]:
    s2c = rs2.build_stage_candidates()
    s3c = rs3.build_stage_candidates()
    s4c = rs4.build_stage_candidates()
    return {
        "S1_0": {"S1": []},
        "S2_0": {"S2": []},
        "S2_2A": {"S2": s2c["R7_Thm_A_Lock"]["terms"]},
        "S2_2B": {"S2": s2c["R9_Thm_B_Lock"]["terms"]},
        "S3_0": {"S3": []},
        "S3_2A": {"S3": s3c["R7_Thm_A_Lock"]["terms"]},
        "S3_2B": {"S3": s3c["R9_Thm_B_Lock"]["terms"]},
        "S4_0": {"S4": []},
        "S4_1": {"S4": s4c["R4_Cross_Lock"]["terms"]},
        "S4_2A": {"S4": s4c["R7_Thm_A_Lock"]["terms"]},
        "S4_2B": {"S4": s4c["R9_Thm_B_Lock"]["terms"]},
    }


def compute_cm20_regime_terms_is(df_20cm: pd.DataFrame) -> dict[str, Any]:
    """Strictly inside IS (2021-2023), check high-score >=88/90 performance across regimes & build smooth cal."""
    sc_df = compute_20cm_thermo_scorecards(df_20cm, 0.85, 0.85)
    is_m = (df_20cm["sig_date"].astype(str) <= ueng.IS_HI).to_numpy()
    gate_m = gate_20cm(df_20cm, 0.35, 150.0)
    ok_is = is_m & gate_m & (df_20cm["t0_sell_c_str"].to_numpy(int) == 1)
    sc_eod = sc_df["sc_inst_eod"].to_numpy(float)
    ret5 = df_20cm["is_5d_eod_ret"].to_numpy(float)

    sub_m = ok_is & (sc_eod >= 86.0) & np.isfinite(ret5)
    sub = df_20cm.loc[sub_m].copy()
    sub["sc"] = sc_eod[sub_m]
    sub["ret5"] = ret5[sub_m]

    diag = {}
    for col, q_cuts in [
        ("d9_mkt_ew_r5", [-0.03, 0.0, 0.03]),
        ("d9_mkt_zb_rate", [0.22, 0.32]),
        ("d9_chinext_vs_ma20", [-0.02, 0.02]),
        ("d9_mkt_amt_5v20", [0.90, 1.10]),
        ("d1_pos180", [0.35, 0.65]),
    ]:
        if col not in sub.columns:
            continue
        bins = [-9e9] + q_cuts + [9e9]
        lbls = [f"b{i}" for i in range(len(bins) - 1)]
        sub["_bin"] = pd.cut(pd.to_numeric(sub[col], errors="coerce").fillna(0.0), bins=bins, labels=lbls)
        diag[col] = {
            str(k): {"n": int(len(g)), "mean_pct": round(float(g["ret5"].mean() * 100.0), 2), "wr_pct": round(float((g["ret5"] > 0).mean() * 100.0), 1)}
            for k, g in sub.groupby("_bin", observed=False) if len(g) > 0
        }
    return diag


def apply_cm20_regime_cal(df_20cm: pd.DataFrame, sc_arr: np.ndarray, w_mult: float = 1.0) -> np.ndarray:
    """Smooth continuous IS-grounded regime calibration for CM20: penalize dead/chaotic breadth & reward healthy ChiNext."""
    ew5 = pd.to_numeric(df_20cm.get("d9_mkt_ew_r5", 0.0), errors="coerce").fillna(0.0).to_numpy(float)
    zb = pd.to_numeric(df_20cm.get("d9_mkt_zb_rate", 0.25), errors="coerce").fillna(0.25).to_numpy(float)
    cy = pd.to_numeric(df_20cm.get("d9_chinext_vs_ma20", 0.0), errors="coerce").fillna(0.0).to_numpy(float)
    # Smooth PWL regime shift in [-4.0, +2.0]: suppress weak breadth & high-zhaban traps
    adj = (
        np.interp(ew5, [-0.05, -0.015, 0.02, 0.05], [-3.0, -0.5, 0.8, 1.2])
        + np.interp(zb, [0.18, 0.30, 0.42], [0.8, 0.0, -2.5])
        + np.interp(cy, [-0.04, 0.0, 0.04], [-1.5, 0.0, 1.0])
    )
    return np.clip(sc_arr + float(w_mult) * adj, 0.0, 100.0)


def build_queues_for_spec(
    data: dict[str, Any],
    v3_terms: dict[str, list[dict[str, Any]]],
    erbo_cfg: dict[str, Any] | None = None,
    cm20_cfg: dict[str, Any] | None = None,
    thr_off: float = 0.0,
    w_mult: float = 1.0,
    end_cutoff: str | None = None,
    compute_z: bool = True,
) -> dict[str, Any]:
    """Build V3 queues, Swing queues, V3 thresholds, and strictly-IS z_excess dispersion params."""
    hub = data["hub"]
    v3_dfs = data["v3_dfs"]
    swing_dfs = data["swing_dfs"]
    v3_sigs: dict[str, dict[int, list[dict[str, Any]]]] = {}
    v3_thrs: dict[str, float] = {}
    z_params: dict[str, tuple[float, float]] = {}

    for fam in ("S1", "S2", "S3", "S4"):
        df = v3_dfs[fam]
        bcol = w2be.NATIVE_SC_COL[fam]
        terms = v3_terms.get(fam, [])
        need_bcols = [bcol, "tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"]
        keep_base = [c for c in dict.fromkeys(["date", "ticker"] + need_bcols) if c in df.columns]
        tmp = df[keep_base].copy()
        tmp["sc_eval"] = harn.score_from_terms(df, bcol, terms, w_mult=w_mult)
        eff_thr = float(w2be.NATIVE_THR[fam]) + float(thr_off)
        v3_thrs[fam] = eff_thr
        v3_sigs[fam] = w2be.build_fam_queue(tmp, fam, hub, "sc_eval", eff_thr, end_cutoff=end_cutoff)

        if compute_z:
            m_is = tmp["date"].astype(str).to_numpy() <= ueng.IS_HI
            if fam == "S4" and "orig_pass_gate" in tmp.columns:
                m_is &= tmp["orig_pass_gate"].to_numpy(bool)
            sc_is = tmp.loc[m_is, "sc_eval"].to_numpy(float)
            sp = sc_is[np.isfinite(sc_is) & (sc_is >= eff_thr)]
            std_is = float(np.std(sp, ddof=1)) if len(sp) > 5 else 2.5
            z_params[fam] = (eff_thr, max(std_is, 0.5))

    swing_sigs: dict[str, dict[int, list[dict[str, Any]]]] = {}
    if erbo_cfg is not None:
        df_e = swing_dfs["erbo"]
        k_val = float(data["fr_erbo"]["k_default"]) * float(w_mult)
        sc_df = compute_erbo_thermo_scorecards(df_e, k_val, k_val)
        sc_col = erbo_cfg["sc_col"]
        tmp_e = df_e[["sig_date", "code", "ticker", "pit_name", "best_theme", "d1_amt_yi", "t1o_gap_pct"]].copy()
        tmp_e["sc_eval"] = sc_df[sc_col].to_numpy(float)
        tmp_e["tie_thermo"] = sc_df["tie_thermo"].to_numpy(float)
        g_e = gate_erbo(df_e, float(data["fr_erbo"]["base_amt"]), float(data["fr_erbo"]["base_fmv"]))
        eff_thr = float(erbo_cfg["thr"]) + float(thr_off)
        out_e = data["outcomes"][erbo_cfg["out_key"]]
        swing_sigs["ERBO"] = ueng.build_swing_exec_queue(
            tmp_e, out_e, hub, "ERBO", "sc_eval", eff_thr, "tie_thermo", g_e,
            buy_mode=erbo_cfg["buy_mode"], end_cutoff=end_cutoff,
        )
        if compute_z:
            m_is = (df_e["sig_date"].astype(str).to_numpy() <= ueng.IS_HI) & g_e & out_e["ok"].to_numpy(bool)
            sc_is = tmp_e.loc[m_is, "sc_eval"].to_numpy(float)
            sp = sc_is[np.isfinite(sc_is) & (sc_is >= eff_thr)]
            std_is = float(np.std(sp, ddof=1)) if len(sp) > 5 else 3.0
            z_params["ERBO"] = (eff_thr, max(std_is, 0.5))

    if cm20_cfg is not None:
        df_c = swing_dfs["20cm"]
        k_val = float(data["fr_20cm"]["k_default"]) * float(w_mult)
        sc_df = compute_20cm_thermo_scorecards(df_c, k_val, k_val)
        sc_arr = sc_df[cm20_cfg["sc_col"]].to_numpy(float)
        if cm20_cfg.get("regime_cal", False):
            sc_arr = apply_cm20_regime_cal(df_c, sc_arr, w_mult=w_mult)
        tmp_c = df_c[["sig_date", "code", "ticker", "pit_name", "best_theme", "d1_amt_yi", "t1o_gap_pct"]].copy()
        tmp_c["sc_eval"] = sc_arr
        tmp_c["tie_thermo"] = sc_df["tie_thermo"].to_numpy(float)
        g_c = gate_20cm(df_c, float(data["fr_20cm"]["base_amt"]), float(data["fr_20cm"]["base_fmv"]))
        eff_thr = float(cm20_cfg["thr"]) + float(thr_off)
        out_c = data["outcomes"][cm20_cfg["out_key"]]
        swing_sigs["CM20"] = ueng.build_swing_exec_queue(
            tmp_c, out_c, hub, "CM20", "sc_eval", eff_thr, "tie_thermo", g_c,
            buy_mode=cm20_cfg["buy_mode"], end_cutoff=end_cutoff,
        )
        if compute_z:
            m_is = (df_c["sig_date"].astype(str).to_numpy() <= ueng.IS_HI) & g_c & out_c["ok"].to_numpy(bool)
            sc_is = tmp_c.loc[m_is, "sc_eval"].to_numpy(float)
            sp = sc_is[np.isfinite(sc_is) & (sc_is >= eff_thr)]
            std_is = float(np.std(sp, ddof=1)) if len(sp) > 5 else 3.0
            z_params["CM20"] = (eff_thr, max(std_is, 0.5))

    return {"v3_sigs": v3_sigs, "swing_sigs": swing_sigs, "v3_thrs": v3_thrs, "z_params": z_params}


def eval_full_suite(
    name: str,
    data: dict[str, Any],
    v3_terms: dict[str, list[dict[str, Any]]],
    sim_kw: dict[str, Any],
    erbo_cfg: dict[str, Any] | None = None,
    cm20_cfg: dict[str, Any] | None = None,
    run_grid15: bool = True,
    trunc_data: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Run full continuous evaluation, 30/50/120 bps, Mode A, yearly breakdown, optional 15-cell grid & trunc."""
    hub = data["hub"]
    tags = data["tags"]
    q0 = build_queues_for_spec(data, v3_terms, erbo_cfg=erbo_cfg, cm20_cfg=cm20_cfg, thr_off=0.0, w_mult=1.0)
    kw0 = dict(sim_kw, v3_thrs=q0["v3_thrs"], z_params=q0["z_params"])

    r30 = ueng.run_unified_6strat_sim(hub, q0["v3_sigs"], tags, q0["swing_sigs"], end_date=ueng.VAULT_HI, rt_bps=30.0, **kw0)
    r50 = ueng.run_unified_6strat_sim(hub, q0["v3_sigs"], tags, q0["swing_sigs"], end_date=ueng.VAULT_HI, rt_bps=50.0, **kw0)
    r120 = ueng.run_unified_6strat_sim(hub, q0["v3_sigs"], tags, q0["swing_sigs"], end_date=ueng.VAULT_HI, rt_bps=120.0, **kw0)
    rma = ueng.run_unified_6strat_sim(hub, q0["v3_sigs"], tags, q0["swing_sigs"], end_date=ueng.VAULT_HI, rt_bps=30.0, v3_mode="PEAK_IN_WINDOW", **kw0)

    out: dict[str, Any] = {
        "name": name,
        "z_params_is": {k: [round(v[0], 2), round(v[1], 3)] for k, v in q0["z_params"].items()},
        "IS": ueng.slice_7metrics(r30, ueng.IS_LO, ueng.IS_HI),
        "VAL_EX924": ueng.slice_7metrics(r30, ueng.VAL_LO, ueng.VAL_HI, exclude_924=True),
        "VAL_RAW": ueng.slice_7metrics(r30, ueng.VAL_LO, ueng.VAL_HI, exclude_924=False),
        "VAULT": ueng.slice_7metrics(r30, ueng.VAULT_LO, ueng.VAULT_HI),
        "FULL_1127": ueng.slice_7metrics(r30, ueng.IS_LO, ueng.PARITY_END),
        "FULL_1202": ueng.slice_7metrics(r30, ueng.IS_LO, ueng.VAULT_HI),
        "FULL_50bps": ueng.slice_7metrics(r50, ueng.IS_LO, ueng.VAULT_HI),
        "FULL_120bps": ueng.slice_7metrics(r120, ueng.IS_LO, ueng.VAULT_HI),
        "FULL_MODE_A": ueng.slice_7metrics(rma, ueng.IS_LO, ueng.VAULT_HI),
        "yearly": ueng.slice_yearly_all(r30),
        "n_preempt_swaps": len(r30["preempt_swaps"]),
    }

    if run_grid15:
        grid15 = []
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                qt = build_queues_for_spec(data, v3_terms, erbo_cfg=erbo_cfg, cm20_cfg=cm20_cfg, thr_off=off, w_mult=wm)
                kwt = dict(sim_kw, v3_thrs=qt["v3_thrs"], z_params=qt["z_params"])
                rt = ueng.run_unified_6strat_sim(hub, qt["v3_sigs"], tags, qt["swing_sigs"], end_date=ueng.VAULT_HI, rt_bps=30.0, **kwt)
                mi = ueng.slice_7metrics(rt, ueng.IS_LO, ueng.IS_HI)
                mv = ueng.slice_7metrics(rt, ueng.VAL_LO, ueng.VAL_HI, exclude_924=True)
                mvau = ueng.slice_7metrics(rt, ueng.VAULT_LO, ueng.VAULT_HI)
                mf = ueng.slice_7metrics(rt, ueng.IS_LO, ueng.VAULT_HI)
                mf1127 = ueng.slice_7metrics(rt, ueng.IS_LO, ueng.PARITY_END)
                grid15.append({
                    "w_mult": wm, "thr_off": off,
                    "is_mult": mi["mult"], "val_ex_mult": mv["mult"],
                    "vault_mult": mvau["mult"], "full_1202": mf["mult"], "full_1127": mf1127["mult"],
                })
        out["grid15"] = grid15
        out["grid15_summary"] = {
            "is_min15": round(min(g["is_mult"] for g in grid15), 4),
            "val_ex_min15": round(min(g["val_ex_mult"] for g in grid15), 4),
            "vault_min15": round(min(g["vault_mult"] for g in grid15), 4),
            "full_1202_min15": round(min(g["full_1202"] for g in grid15), 4),
            "full_1202_med15": round(float(np.median([g["full_1202"] for g in grid15])), 4),
            "full_1127_min15": round(min(g["full_1127"] for g in grid15), 4),
        }

    if trunc_data is not None:
        has_b = any(
            t["col"].startswith("t1o_") or t["col"].startswith("d3_margin_")
            for tms in v3_terms.values() for t in tms
        ) or (erbo_cfg is not None and erbo_cfg["buy_mode"] == "OPEN") or (cm20_cfg is not None and cm20_cfg["buy_mode"] == "OPEN")
        cut_tr = "2024-12-30" if has_b else "2024-12-31"
        qtr = build_queues_for_spec(trunc_data, v3_terms, erbo_cfg=erbo_cfg, cm20_cfg=cm20_cfg, thr_off=0.0, w_mult=1.0, end_cutoff=cut_tr)
        # Use exact same IS z_params (2021-2023) so pre-2025 signals behave identically
        kwtr = dict(sim_kw, v3_thrs=qtr["v3_thrs"], z_params=q0["z_params"])
        rtr = ueng.run_unified_6strat_sim(trunc_data["hub"], qtr["v3_sigs"], trunc_data["tags"], qtr["swing_sigs"], end_date=cut_tr, rt_bps=30.0, **kwtr)
        chk_hi = "2024-12-29" if has_b else "2024-12-30"
        m_d = (r30["dates"] >= ueng.IS_LO) & (r30["dates"] <= chk_hi)
        trunc_diff = float(np.max(np.abs(r30["daily_ret"][m_d] - rtr["daily_ret"][: int(m_d.sum())])))
        out["trunc_diff"] = trunc_diff
        out["trunc_checked_to"] = chk_hi

    return out, r30["trades"], r30["preempt_swaps"]
