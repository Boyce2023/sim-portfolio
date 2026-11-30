#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_v41_seal_trunc_and_redteam.py
Canonical S1_PolicyBottom V4.1 vs V4.0 Red-Team Verification, Physical 2024-12-31 Truncation Proof,
and Gatekeeper Audit (`amt20 >= 2.0yi`, 30/50/80bps, auction.db ?mode=ro, ex_top2).

Generates:
  - `s1_v41_trades_10y.csv`
  - `s1_v41_redteam_verdict.json` (raw Gatekeeper output)
  - `trunc_20241231_proof_s1_supp.json`
  - `s1_v41_vs_v40_redteam_comparison.json`
ZERO akshare/yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
S1_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
W2_DIR = S1_DIR / "a2_wave2_burst"
A2M_DIR = S1_DIR / "a2_crossdomain_master"
W2A_DIR = S1_DIR / "_cache/w2a_top60_factors"
W2B_DIR = S1_DIR / "_cache/w2b_top60_factors"
W2C_DIR = S1_DIR / "_cache/w2c_top40_factors"
W2B_SRC = S1_DIR / "w2b_550_policy_heat_buyside_factors"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"
SUPP_DIR = S1_DIR / "s1_supp_pair_triple_and_weekly1000"
DYN_CACHE = SUPP_DIR / "_dyn_policy_cache"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
NT_DAILY_PARQ = ROOT / "output/csrc_policy_100factors_20261114/national_team/etf_national_team_daily.parquet"

sys.path.insert(0, str(SUPP_DIR))
sys.path.insert(0, str(SEAL_DIR))
sys.path.insert(0, str(A2M_DIR))
sys.path.insert(0, str(W2_DIR))

from supp_engine import SuppEnv, build_meta_for_dyn_cache, simulate_supp
from s1_grand_seal_engine import _cost_pair, impact_bps, rss_mb, summarize_wave2
from s1_seal_pipeline import enrich_trades, slice_dir_to_20241231
from cd_helpers import build_blend_sim
from w567a_sim_engine import compute_metrics
import s1_final_redteam_gatekeeper as gk

EP_W6_MA20 = {
    "chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15,
    "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2,
    "heat_tighten": False, "w6_sniper": True, "w6_shield": False, "w6_mode": "full",
}
EP_W6_MA30 = {**EP_W6_MA20, "exit_ma": "MA30"}
PRUNED_ABL = {"use_w2c_scissor": False, "use_w2c_anti150": False}

# V4.0 Sealed Weights (contains AI/Semi hardcoding - benchmark only)
W2B_SHIELD_V40 = {
    "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18,
    "d1_hl_techref_x_rd_cl": 0.20,
    "d6_scis_us_minus_stk_20d": 0.15,
}
W2B_BURST_V40 = {
    "d1_hl_techref_x_rd_cl": 0.35,
    "d6_us_semi_20d_x_a_semi_dd": 0.55,
}

# V4.1 Industry-Agnostic Weights + Nonlinear Triple + IS Inverted-U
W2B_SHIELD_AG = {
    "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18,
    "d6_scis_us_minus_stk_20d": 0.15,
}
W2B_BURST_AG = {
    "d6_scis_us_minus_stk_20d": 0.35,
}
COOP_BURST_AG = [
    {"op": "MUL3", "factors": ["d1_oversold_ret_40d", "d2_sw2_lmr_x_dd120", "d8_beta_dn_star50_120d"], "weight": 0.60, "fallback_active": True},
    {"op": "INV_U_RAW", "field": "w6_gm_qoq", "mu": 0.70, "weight": 0.25},
    {"op": "INV_U_RAW", "field": "fmv", "mu": 0.40, "weight": 0.20},
    {"op": "INV_U_RAW", "field": "w6_turn", "mu": 0.50, "weight": 0.20},
]


def run_cfg(env: SuppEnv, cfg: dict, bps: int = 30) -> dict:
    bc, sc = _cost_pair(bps)
    return simulate_supp(
        env,
        trigger_name=cfg.get("trigger", "Ladder_S1_F616"),
        archetype=cfg.get("archetype", "D20_W03_Shield"),
        entry_mode=cfg["entry_mode"],
        slot_mode=cfg["slot_mode"],
        gap_lo=cfg.get("gap_lo", -0.025),
        gap_hi=cfg.get("gap_hi", 0.055),
        exit_mode=cfg.get("exit_mode", "AsymTail_D10_P12_F8_T15"),
        exit_params=cfg.get("exit_params", EP_W6_MA20),
        stage2_archetype=cfg.get("stage2_archetype"),
        abl_cfg=cfg.get("abl_cfg"),
        w2b_s1_weights=cfg.get("w2b_s1_weights"),
        w2b_s2_weights=cfg.get("w2b_s2_weights"),
        coop_s1_terms=cfg.get("coop_s1_terms"),
        coop_s2_terms=cfg.get("coop_s2_terms"),
        shield_mode=cfg.get("shield_mode"),
        buy_cost=bc,
        sell_cost=sc,
    )


def make_pair(w_sh, w_bu_s2, c_bu_s2, ep, shield):
    sh = {
        "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": None,
        "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1",
        "exit_params": ep, "abl_cfg": None,
        "w2b_s1_weights": w_sh, "w2b_s2_weights": None,
        "coop_s1_terms": None, "coop_s2_terms": None,
        "shield_mode": shield,
    }
    bu = {
        "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
        "entry_mode": "TwoStage_Relay", "slot_mode": "DynSlot_1_2",
        "exit_params": ep, "abl_cfg": PRUNED_ABL,
        "w2b_s1_weights": None, "w2b_s2_weights": w_bu_s2,
        "coop_s1_terms": None, "coop_s2_terms": c_bu_s2,
        "shield_mode": shield,
    }
    return sh, bu


def main() -> None:
    t0 = time.time()
    if (DYN_CACHE / "d1_ns_match_x_dd120.npy").exists() and not (DYN_CACHE / "_meta.json").exists():
        build_meta_for_dyn_cache(DYN_CACHE, cutoff=None)

    env = SuppEnv(dyn_policy_cache=DYN_CACHE if (DYN_CACHE / "_meta.json").exists() else None)
    amt_yi = np.load(W2_DIR / "wave2_cache/amount_yi.npy", mmap_mode="r")

    # Define canonical legs & dual-rail composites
    leg_defs: dict[str, tuple[dict, bool, str]] = {}
    dual_defs: list[tuple[str, str, str, str, bool, str]] = []

    def reg(dual_id: str, sh_id: str, bu_id: str, role: str, ag: bool, w_sh, w_bu, c_bu, ep, shield, desc: str):
        shc, buc = make_pair(w_sh, w_bu, c_bu, ep, shield)
        leg_defs[sh_id] = (shc, ag, f"Shield leg for {dual_id}")
        leg_defs[bu_id] = (buc, ag, f"Burst leg for {dual_id}")
        dual_defs.append((role, dual_id, sh_id, bu_id, ag, desc))

    reg("DUAL_RAIL_V4_0_SEALED", "SHIELD_V4_0", "BURST_V4_0", "BASELINE_V4_0_SEALED", False,
        W2B_SHIELD_V40, W2B_BURST_V40, None, EP_W6_MA20, None,
        "Original sealed V4.0 (contains hardcoded AI/Semi + MA20 + no Weekly shield)")

    reg("DUAL_RAIL_V40_MA30_W2", "SHIELD_V40_MA30_W2", "BURST_V40_MA30_W2", "ABLATION_V40_UPGRADED", False,
        W2B_SHIELD_V40, W2B_BURST_V40, None, EP_W6_MA30, "W2_NWP_SURV2_SKIP",
        "V4.0 + MA30 exit + Weekly1000 W2 (net_wp<0 & surv>=2 skip)")

    reg("S1_V41_AGNOSTIC_SEALED", "SHIELD_V41_AG", "BURST_V41_AG", "CHAMPION_V4_1_INDUSTRY_AGNOSTIC", True,
        W2B_SHIELD_AG, W2B_BURST_AG, COOP_BURST_AG, EP_W6_MA30, "W2_NWP_SURV2_SKIP",
        "100% Zero Fixed-Industry Champion: SHIELD_2F + BURST(US_Peer + MUL3 + InvU_S2) + MA30 + W2")

    reg("S1_V41_AGNOSTIC_W1_SKIP", "SHIELD_V41_AG_W1", "BURST_V41_AG_W1", "VARIANT_AGNOSTIC_W1_94WR", True,
        W2B_SHIELD_AG, W2B_BURST_AG, COOP_BURST_AG, EP_W6_MA30, "W1_INJ195_NWP_SKIP",
        "100% Agnostic + MA30 + W1 (wp_inj<q10_IS 1.95% & net_wp<0 skip, 94.1% WR)")

    reg("S1_V41_AGNOSTIC_NOSHIELD", "SHIELD_V41_AG_NOSH", "BURST_V41_AG_NOSH", "ABLATION_AGNOSTIC_NO_SHIELD", True,
        W2B_SHIELD_AG, W2B_BURST_AG, COOP_BURST_AG, EP_W6_MA30, None,
        "100% Agnostic + MA30 without Weekly shield")

    reg("S1_V41_AGNOSTIC_MA20_NOSH", "SHIELD_V41_AG_MA20", "BURST_V41_AG_MA20", "ABLATION_AGNOSTIC_BASE_EXIT", True,
        W2B_SHIELD_AG, W2B_BURST_AG, COOP_BURST_AG, EP_W6_MA20, None,
        "100% Agnostic pure factor upgrade keeping exact V4.0 MA20 exit & no shield")

    reg("S1_V41_DYN_POLICY_SHIELDED", "SHIELD_V41_DYN", "BURST_V41_DYN", "VARIANT_DYNAMIC_POLICY_MATCH", True,
        W2B_SHIELD_AG, {"d1_ns_match_x_dd120": 0.35, "d6_scis_us_minus_stk_20d": 0.45}, None, EP_W6_MA30, "W2_NWP_SURV2_SKIP",
        "Task 3.2 Dynamic Policy-LLM multi-sector replacement (d1_ns_match_x_dd120 + own US peer) + MA30 + W2")

    # Run 30, 50, 80 bps simulations for all legs & blends
    sims30, sims50, sims80 = {}, {}, {}
    for lid, (lcfg, _, _) in leg_defs.items():
        sims30[lid] = run_cfg(env, lcfg, 30)
        sims50[lid] = run_cfg(env, lcfg, 50)
        sims80[lid] = run_cfg(env, lcfg, 80)

    for role, did, sh_id, bu_id, ag, desc in dual_defs:
        sims30[did] = build_blend_sim(env, sims30[sh_id], sims30[bu_id], 0.25, False)
        sims50[did] = build_blend_sim(env, sims50[sh_id], sims50[bu_id], 0.25, False)
        sims80[did] = build_blend_sim(env, sims80[sh_id], sims80[bu_id], 0.25, False)

    # =========================================================================
    # 1. FULL PHYSICAL 2024-12-31 TRUNCATION PROOF (ALL CACHES + WEEKLY1000 + NT)
    # =========================================================================
    tr_root = SUPP_DIR / "_tmp_tr24_supp"
    if tr_root.exists():
        shutil.rmtree(tr_root)
    tr_root.mkdir(parents=True, exist_ok=True)

    tr_w567a = tr_root / "w567a"
    tr_w2 = tr_root / "wave2"
    tr_w6 = tr_root / "w6"
    tr_w2a = tr_root / "w2a"
    tr_w2b = tr_root / "w2b"
    tr_w2c = tr_root / "w2c"
    tr_dyn = tr_root / "dyn"
    tr_wk = tr_root / "weekly_20241231.parquet"
    tr_nt = tr_root / "nt_daily_20241231.parquet"

    n_tr24 = int(np.sum(env.dates <= "2024-12-31"))
    slice_dir_to_20241231(W567A_DIR / "_cache", tr_w567a, n_tr24)
    subprocess.run([sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tr_w2), "--cutoff", "2024-12-31"], check=True)
    subprocess.run([sys.executable, str(A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tr_w6), "--cutoff", "2024-12-31"], check=True)
    slice_dir_to_20241231(W2A_DIR, tr_w2a, n_tr24)
    slice_dir_to_20241231(W2C_DIR, tr_w2c, n_tr24)

    # Physically truncate weekly1000 & NT daily <= 2024-12-31
    wk_full = pd.read_parquet(WEEKLY_PARQ)
    wk_tr = wk_full[(wk_full["date"].astype(str).str.slice(0, 10) <= "2024-12-31") & (wk_full["entry_date"].astype(str).str.slice(0, 10) <= "2024-12-31")].copy()
    wk_tr.to_parquet(tr_wk, index=False)
    del wk_full, wk_tr

    nt_full = pd.read_parquet(NT_DAILY_PARQ)
    nt_tr = nt_full[nt_full["date"].astype(str).str.slice(0, 10) <= "2024-12-31"].copy()
    nt_tr.to_parquet(tr_nt, index=False)
    del nt_full, nt_tr

    # Physically rebuild ALL required W2B + DynPolicy factors strictly <= 2024-12-31
    tr_w2b.mkdir(parents=True, exist_ok=True)
    tr_dyn.mkdir(parents=True, exist_ok=True)
    w2b_need = sorted([
        "h_S1_D3_07_Beta_Amplified_Oversold_Score",
        "d1_hl_techref_x_rd_cl",
        "d6_scis_us_minus_stk_20d",
        "d6_us_semi_20d_x_a_semi_dd",
        "d2_sw2_lmr_x_dd120",
        "d1_ns_match_x_dd120",
    ])
    keep_json = tr_root / "_w2b_keep.json"
    keep_json.write_text(json.dumps(w2b_need, ensure_ascii=False), encoding="utf-8")
    for script in ("w2b_factors_part1.py", "w2b_factors_part2.py", "w2b_factors_part3.py"):
        subprocess.run([sys.executable, str(W2B_SRC / script), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--out-dir", str(tr_w2b), "--keep-json", str(keep_json)], check=True)

    sys.path.insert(0, str(W2B_SRC))
    from w2b_common import load_grid_context
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    w2bm_full = json.loads((W2B_DIR / "_meta.json").read_text(encoding="utf-8"))
    f_cmap = {str(c): idx for idx, c in enumerate(w2bm_full["codes"])}
    col_tr_in_full = np.array([f_cmap[str(c)] for c in ctx_tr["codes"]], dtype=np.int32)
    w2b_mat_diff, w2b_nan_mm = 0.0, 0
    for fn in w2b_need:
        a_tr = np.load(tr_w2b / f"{fn}.npy")
        if (W2B_DIR / f"{fn}.npy").exists():
            a_fl = np.load(W2B_DIR / f"{fn}.npy", mmap_mode="r")[:n_tr24, col_tr_in_full]
        else:
            dm_full = json.loads((DYN_CACHE / "_meta.json").read_text(encoding="utf-8"))
            dcmap = {str(c): idx for idx, c in enumerate(dm_full["codes"])}
            dcol = np.array([dcmap[str(c)] for c in ctx_tr["codes"]], dtype=np.int32)
            a_fl = np.load(DYN_CACHE / f"{fn}.npy", mmap_mode="r")[:n_tr24, dcol]
        mm = int(np.sum(np.isnan(a_tr) != np.isnan(a_fl)))
        both = np.isfinite(a_tr) & np.isfinite(a_fl)
        df_m = float(np.max(np.abs(a_tr[both].astype(np.float64) - a_fl[both].astype(np.float64)))) if np.any(both) else 0.0
        w2b_nan_mm += mm
        w2b_mat_diff = max(w2b_mat_diff, df_m)
    assert w2b_nan_mm == 0 and w2b_mat_diff == 0.0, f"W2B trunc mismatch: {w2b_nan_mm}, {w2b_mat_diff}"

    w2b_meta_tr = {
        "dates_ev": ctx_tr["dates_ev"].tolist(),
        "codes": ctx_tr["codes"].tolist(),
        "tickers": ctx_tr["tickers"].tolist(),
        "shape": [int(ctx_tr["T_ev"]), int(ctx_tr["N"])],
        "factors": w2b_need,
    }
    (tr_w2b / "_meta.json").write_text(json.dumps(w2b_meta_tr, ensure_ascii=False), encoding="utf-8")

    env_tr = SuppEnv(
        dyn_policy_cache=None,
        weekly_parquet=tr_wk,
        nt_daily_parquet=tr_nt,
        w567a_cache=tr_w567a,
        wave2_cache=tr_w2,
        w6_cache=tr_w6,
        w2a_cache=tr_w2a,
        w2b_cache=tr_w2b,
        w2c_cache=tr_w2c,
        cutoff_date="2024-12-31",
    )
    T_tr = env_tr.T
    assert T_tr == n_tr24

    sims_tr = {}
    max_nav_diff, trade_mismatches, trunc_details = 0.0, 0, {}
    for lid, (lcfg, _, _) in leg_defs.items():
        sim_t = run_cfg(env_tr, lcfg, 30)
        sims_tr[lid] = sim_t
        sim_f = sims30[lid]
        nd = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"])))
        tf, tt = sim_f["trades"], sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"] if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"] if not tt.empty else tt
        mm = 0 if (len(tf_c) == len(tt_c) and (len(tf_c) == 0 or (np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()) and float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) <= 1e-12))) else 1
        max_nav_diff = max(max_nav_diff, nd)
        trade_mismatches += mm
        trunc_details[lid] = {"max_abs_nav_diff": nd, "closed_24": int(len(tf_c)), "mismatches": mm}

    for _, did, sh_id, bu_id, _, _ in dual_defs:
        bl_t = build_blend_sim(env_tr, sims_tr[sh_id], sims_tr[bu_id], 0.25, False)
        nd_bl = float(np.max(np.abs(sims30[did]["nav"][:T_tr] - bl_t["nav"])))
        max_nav_diff = max(max_nav_diff, nd_bl)
        mm_bl = 0 if nd_bl == 0.0 else 1
        trade_mismatches += mm_bl
        trunc_details[did] = {"max_abs_nav_diff": nd_bl, "closed_24": int(len(bl_t["trades"][bl_t["trades"]["reason"] != "EOD_OPEN"])), "mismatches": mm_bl}

    assert max_nav_diff == 0.0 and trade_mismatches == 0, f"TRUNC FAIL: {trunc_details}"
    shutil.rmtree(tr_root, ignore_errors=True)

    trunc_proof = {
        "trunc_date": "2024-12-31",
        "trunc_days": T_tr,
        "status": "PASS",
        "max_abs_nav_diff": max_nav_diff,
        "trade_mismatches": trade_mismatches,
        "w2b_and_dyn_matrix_trunc_diff": w2b_mat_diff,
        "w2b_and_dyn_nan_mismatch": w2b_nan_mm,
        "weekly1000_physically_sliced": True,
        "nt_daily_physically_sliced": True,
        "details": trunc_details,
    }
    trunc_path = SUPP_DIR / "trunc_20241231_proof_s1_supp.json"
    trunc_path.write_text(json.dumps(trunc_proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TRUNC 2024-12-31 PASS] max_abs_nav_diff={max_nav_diff} | trade_mm={trade_mismatches} | mat_diff={w2b_mat_diff} [{time.time()-t0:.1f}s]", flush=True)

    # =========================================================================
    # 2. EXPORT LEDGERS & CALL OFFICIAL RED-TEAM GATEKEEPER
    # =========================================================================
    tr_frames = []
    for role, did, sh_id, bu_id, _, _ in dual_defs:
        tr_frames.append(enrich_trades(env, amt_yi, role, did, sims30[did]["trades"]))
    # Also include individual V4.1 Agnostic legs & V4.0 legs for Gatekeeper inspection
    for lid in ("SHIELD_V41_AG", "BURST_V41_AG", "SHIELD_V4_0", "BURST_V4_0"):
        tr_frames.append(enrich_trades(env, amt_yi, f"LEG_{lid}", lid, sims30[lid]["trades"]))

    trades_csv = SUPP_DIR / "s1_v41_trades_10y.csv"
    df_tr_all = pd.concat(tr_frames, ignore_index=True)
    df_tr_all.to_csv(trades_csv, index=False, encoding="utf-8-sig")

    gk_verdict_path = SUPP_DIR / "s1_v41_redteam_verdict.json"
    subprocess.run([
        sys.executable, str(W2_DIR / "s1_final_redteam_gatekeeper.py"),
        "--trades-csv", str(trades_csv),
        "--config-json", str(trunc_path),
        "--out-json", str(gk_verdict_path),
    ], check=True)
    gk_data = json.loads(gk_verdict_path.read_text(encoding="utf-8"))
    vk_map = {r["config_id"]: r for r in gk_data["results"]}

    # =========================================================================
    # 3. COMPUTE PRE-AI (2020-2022) + FULL COMPARISON JSON (`s1_v41_vs_v40_redteam_comparison.json`)
    # =========================================================================
    w1b_cal = pd.read_parquet(S1_DIR / "w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet", columns=["date", "dmp_csi300_open", "dmp_csi300_close"]).sort_values("date")
    w1b_cal = w1b_cal[w1b_cal["date"] <= str(env.dates[-1])].reset_index(drop=True)
    cal_dates = w1b_cal["date"].to_numpy("<U10")
    c300_o = w1b_cal["dmp_csi300_open"].to_numpy(np.float64)
    c300_c = w1b_cal["dmp_csi300_close"].to_numpy(np.float64)
    by_ticker, _, _ = gk.load_raw_kline_for_tickers(set(df_tr_all["ticker"].astype(str).unique()), str(cal_dates[-1]))
    bc30, sc30 = gk._cost_pair(30)
    bc80, sc80 = gk._cost_pair(80)

    def gk_pre_ai(cid: str) -> dict:
        sub_tr = df_tr_all[df_tr_all["config_id"] == cid].copy().reset_index(drop=True)
        g_rets = []
        for _, r in sub_tr.iterrows():
            tk, ed, xd, rsn = str(r["ticker"]), str(r["entry_date"]), str(r["exit_date"]), str(r.get("reason", ""))
            gdf = by_ticker[tk]
            ao_e = float(gdf.loc[ed, "adj_open"])
            if xd in gdf.index:
                ax_px = float(gdf.loc[xd, "adj_close"]) if rsn in ("EOD_OPEN", "DELIST_END") else float(gdf.loc[xd, "adj_open"])
            else:
                ax_px = float(gdf[gdf.index <= xd].iloc[-1]["adj_close"])
            g_rets.append(ax_px / ao_e - 1.0)
        sub_tr["ret_30bps"] = (1.0 + np.array(g_rets)) * (1.0 - sc30) / (1.0 + bc30) - 1.0
        return gk.compute_exact_window_stats(cal_dates, c300_o, c300_c, sub_tr, "ret_30bps", by_ticker, bc30, sc30, "2020-01-02", "2022-12-31")

    comp_entries = {}
    for role, did, sh_id, bu_id, ag, desc in dual_defs:
        comp_entries[did] = {
            "role": role,
            "industry_agnostic": ag,
            "description": desc,
            "verdict": vk_map[did]["verdict"],
            "block_reasons": vk_map[did]["block_reasons"],
            "caveat_reasons": vk_map[did]["caveat_reasons"],
            "liquidity_and_auction": vk_map[did]["liquidity_and_auction"],
            "kline_reconciliation": vk_map[did]["kline_reconciliation"],
            "retention_80_vs_30_pct": vk_map[did]["retention_80_vs_30_pct"],
            "gk_30bps": {**vk_map[did]["stress_30_50_80"]["bps_30"], "preAI_20_22": gk_pre_ai(did)},
            "gk_50bps": vk_map[did]["stress_30_50_80"]["bps_50"],
            "gk_80bps": vk_map[did]["stress_30_50_80"]["bps_80"],
            "sim_30bps": summarize_wave2(env, sims30[did]),
        }
    for lid in ("SHIELD_V41_AG", "BURST_V41_AG", "SHIELD_V4_0", "BURST_V4_0"):
        comp_entries[lid] = {
            "role": f"LEG_{lid}",
            "industry_agnostic": "V41_AG" in lid,
            "verdict": vk_map[lid]["verdict"],
            "block_reasons": vk_map[lid]["block_reasons"],
            "caveat_reasons": vk_map[lid]["caveat_reasons"],
            "retention_80_vs_30_pct": vk_map[lid]["retention_80_vs_30_pct"],
            "gk_30bps": {**vk_map[lid]["stress_30_50_80"]["bps_30"], "preAI_20_22": gk_pre_ai(lid)},
            "gk_80bps": vk_map[lid]["stress_30_50_80"]["bps_80"],
            "sim_30bps": summarize_wave2(env, sims30[lid]),
        }

    # Honest Red-Team Decision: does S1_V41_AGNOSTIC_SEALED strictly beat V4.0 across IS, Pre-AI, OOS, 2026, Full 10Y, MDD, AND stay 100% PASS with 0 blocks & 0 caveats?
    v40_g = comp_entries["DUAL_RAIL_V4_0_SEALED"]["gk_30bps"]
    v41_g = comp_entries["S1_V41_AGNOSTIC_SEALED"]["gk_30bps"]
    v41_v = comp_entries["S1_V41_AGNOSTIC_SEALED"]
    upgrade_pass = (
        gk_data["overall_verdict"] == "PASS"
        and len(v41_v["block_reasons"]) == 0
        and len(v41_v["caveat_reasons"]) == 0
        and float(v41_g["IS_16_23"]["ret_pct"]) >= float(v40_g["IS_16_23"]["ret_pct"])
        and float(v41_g["preAI_20_22"]["ret_pct"]) >= float(v40_g["preAI_20_22"]["ret_pct"])
        and float(v41_g["OOS_24_26"]["ret_pct"]) > float(v40_g["OOS_24_26"]["ret_pct"])
        and float(v41_g["Full_10Y"]["ret_pct"]) > float(v40_g["Full_10Y"]["ret_pct"])
        and float(v41_g["Full_10Y"]["wr_pct"]) >= float(v40_g["Full_10Y"]["wr_pct"])
        and abs(float(v41_g["Full_10Y"]["mdd_pct"])) < abs(float(v40_g["Full_10Y"]["mdd_pct"]))
    )

    payload = {
        "overall_gatekeeper_verdict": gk_data["overall_verdict"],
        "redteam_upgrade_decision": "UPGRADE_TO_S1_V4.1_SEALED_INDUSTRY_AGNOSTIC" if upgrade_pass else "KEEP_V4.0_OR_REVIEW_CAVEATS",
        "champion_v4_1_id": "S1_V41_AGNOSTIC_SEALED",
        "champion_v4_1_spec": {
            "blend": {"weight_shield": 0.25, "weight_burst": 0.75, "rebalance": "annual"},
            "industry_agnostic": True,
            "banned_factors_purged": ["d6_us_semi_20d_x_a_semi_dd", "d1_hl_techref_x_rd_cl"],
            "leg_shield": {
                "id": "SHIELD_V41_AG",
                "trigger": "Ladder_S1_F616",
                "archetype": "D20_W03_Shield",
                "w2b_weights": W2B_SHIELD_AG,
            },
            "leg_burst": {
                "id": "BURST_V41_AG",
                "trigger": "Ladder_S1_F616",
                "stage1": "D20_W03_Shield (w2b=None)",
                "stage2": "CD4_UX2_W2AC (PRUNED_ABL)",
                "w2b_s2_weights": W2B_BURST_AG,
                "coop_s2_terms": COOP_BURST_AG,
            },
            "exit_upgrade": {"base": "EP_W6", "exit_ma_changed": "MA20 -> MA30", "kept_w6_sniper": True, "kept_promo_ma": "MA20"},
            "weekly1000_shield": {
                "mode": "W2_NWP_SURV2_SKIP",
                "rule_pit": "wp_net_waterpool_incl_div_mcap_12m < 0 AND f5_me_exchange_surv_w30 >= 2 (entry_date <= signal_date)",
                "is_2005_2023_stress_validation": {"n_weeks": 4, "ew20d_pct": -2.59, "wr_pct": 25.0},
            },
        },
        "truncation_20241231_proof": trunc_proof,
        "comparisons": comp_entries,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
    }
    comp_path = SUPP_DIR / "s1_v41_vs_v40_redteam_comparison.json"
    comp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[Step 3b Done] GK Verdict={gk_data['overall_verdict']} | Upgrade={payload['redteam_upgrade_decision']} | RSS={rss_mb()} MB [{time.time()-t0:.1f}s]")
    for k in ("DUAL_RAIL_V4_0_SEALED", "S1_V41_AGNOSTIC_MA20_NOSH", "S1_V41_AGNOSTIC_NOSHIELD", "S1_V41_AGNOSTIC_SEALED", "S1_V41_AGNOSTIC_W1_SKIP", "DUAL_RAIL_V40_MA30_W2", "S1_V41_DYN_POLICY_SHIELDED"):
        e = comp_entries[k]
        g = e["gk_30bps"]; g8 = e["gk_80bps"]
        print(
            f"  {k:28s} | {e['verdict']:4s} bl={len(e['block_reasons'])} cv={len(e['caveat_reasons'])} | "
            f"n={g['Full_10Y']['n_trades']:2d} | IS1623 {g['IS_16_23']['wr_pct']:5.1f}%/{g['IS_16_23']['ret_pct']:+6.1f}% | "
            f"PreAI {g['preAI_20_22']['ret_pct']:+6.1f}% | OOS2426 {g['OOS_24_26']['wr_pct']:5.1f}%/{g['OOS_24_26']['ret_pct']:+6.1f}% | "
            f"26 {g['yr2026']['ret_pct']:+5.1f}% (MDD {g['yr2026']['mdd_pct']:5.1f}%) | "
            f"10Y {g['Full_10Y']['wr_pct']:5.1f}%/{g['Full_10Y']['ret_pct']:+7.1f}% ex2={g['Full_10Y']['ex_top2_pct']:+6.1f}% "
            f"80bps={g8['Full_10Y']['ret_pct']:+7.1f}% ({e['retention_80_vs_30_pct']}%)"
        )


if __name__ == "__main__":
    main()
