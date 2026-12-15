#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s6_env.py — Quarantined cache path patcher & shared S6.0 loader."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches")
OUT_DIR = Path(__file__).resolve().parent

JW = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
L23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
T3 = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track3_20cm_standalone"
S4_YF = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
U31 = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
PB20 = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
BW = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"
W2 = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W2A_S6 = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim"
W2B_S6 = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
T4_DIR = RD_V3 / "track4_v3_critic"
WAVE3C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3c_exit_and_interaction_audit"
RELAY_G5 = SIM / "backtests_astock/rd_cross_ladder_relay_20261214/gate5_critic"


def patch_and_import_s6() -> dict[str, Any]:
    """Patch leaf cache paths to QUAR BEFORE importing downstream S6.0 modules."""
    for p in (JW, L23, T3, S4_YF, U31, PB20, BW, W2):
        if str(p) not in sys.path:
            sys.path.append(str(p))

    import _jw_common as jwc
    import _atomic_common as ac
    import _w2_data_lib as w2
    import _u31_data_lib as pdl_u

    jwc.CACHE_DIR = QUAR / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache"
    ac.CACHE_DIR = QUAR / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace/_cache"
    w2.CACHE_DIR = QUAR / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache"
    w2.W1_MKT_PQ = QUAR / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"
    w2.W1_ATLAS_PKL = QUAR / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204/_cache/eval_datasets.pkl"
    w2.PWL20_PQ = QUAR / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
    w2.PB20_IDX_PKL = QUAR / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl"
    w2.REBUILD_FULL_PKL = QUAR / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl"
    w2.TRIB_PRE_PKL = QUAR / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl"
    pdl_u.DAILY_TRUTH_PQ = w2.W1_MKT_PQ
    pdl_u.PB20_IDX_PKL = w2.PB20_IDX_PKL
    pdl_u.W2_PKL = w2.CACHE_DIR / "w2_prepared_data.pkl"
    pdl_u.BUWEN_PQ = QUAR / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/pool_buwen_20cm.parquet"

    import _yf_data_lib as ydl
    ydl.U31_DIR = QUAR / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
    ydl.PB20_DIR = QUAR / "backtests_astock/rd_20cm_sector_playbooks_20261204"

    for p in (W3, S5_DIR / "tier3", S5_DIR / "regime_prio", W2A_S6, W2B_S6, W4D, T4_DIR, WAVE3C, RELAY_G5):
        if str(p) not in sys.path:
            sys.path.append(str(p))

    import _step3_hooks as s3h
    s3h.W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
    s3h.W2B = QUAR / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
    return {"jwc": jwc, "s3h": s3h}


def load_s6_full_env(arm_caches: dict[str, Any]) -> dict[str, Any]:
    """Load joint base, W4D S5+ pools, EraFeatureHub, exit overrides, L2_M30 & Tier-2 abn assets."""
    mods = patch_and_import_s6()
    jwc, s3h = mods["jwc"], mods["s3h"]
    import _s5_portfolio as s5p
    import _s5_specs as s5sp
    from _era_feature_hub import EraFeatureHub
    import _jw_assembler as jwa
    import _w3c_lib as w3c
    import _relay_exit_builder as reb
    import _relay_mtm_lib as rmtm
    import _rp_common as rpc
    import _rp_eval_fast as rpe
    from _t2_yield_data import load_universal_stk_map
    from s5_tier2_uncond_yield_engine import prepare_tier2_candidates
    from run_stage2_full_showdown import _norm_tr

    base = jwa.load_joint_base()
    s5_cache = pickle.load(open(W3 / "s5_p13_baseline_cache.pkl", "rb"))
    w4d = pickle.load(open(W4D / "w4d_s5_plus_cache.pkl", "rb"))
    rp, prev_all = base["raw_pit"], base["prev_all"]
    cal_h, cal_l = list(s5_cache["cal_h"]), list(s5_cache["cal_l"])
    v2_base, v3_base = s5_cache["v2_p13"], s5_cache["v3_clean"]

    s1, s2, s4d = arm_caches["s1"], arm_caches["s2"], arm_caches["s4d"]
    buy_k: set[tuple[str, str]] = set()
    sig_k: set[tuple[str, str]] = set()
    for df in (base["d21_80"], base["d25_80"], v2_base, v3_base, w4d["v2_plus_a"], w4d["v3_plus_a"]):
        bds = df["buy_date"].astype(str).str[:10].to_numpy()
        c6s = df["code6"].astype(str).str.zfill(6).to_numpy()
        buy_k.update(zip(bds, c6s))
        if "sig_date" in df.columns:
            sds = df["sig_date"].astype(str).str[:10].to_numpy()
            sig_k.update((sd if sd[:4].isdigit() else prev_all.get(bd, ""), c6) for bd, sd, c6 in zip(bds, sds, c6s) if (sd[:4].isdigit() or prev_all.get(bd, "")))
    for df in list(s1["pools"].values()) + [d for leg in ("2to3", "3to4", "4to5") for d in s2["pools"][leg].values()] + [v["l1_new"] for v in s4d.values()]:
        if df is None or len(df) == 0:
            continue
        bds = df["dt"].astype(str).str[:10].to_numpy()
        c6s = df["c6"].astype(str).str.zfill(6).to_numpy()
        buy_k.update(zip(bds, c6s))
        for bd, c6 in zip(bds, c6s):
            if prev_all.get(bd, ""):
                sig_k.add((prev_all[bd], c6))
    hub = EraFeatureHub(buy_k, sig_k)
    inj = s5sp._load_injector_qstats()
    specs_p13 = [
        {"cid": "G2_1to2_S1c_exit0935", "strategy": "1to2", "source": "relay", "col": "ov_s1c", "mode": "EXIT_OVERRIDE", "w": 0.0, "track": "AMT_13T"},
        {"cid": "G1_ANC_2to3_auth_nf_p10", "strategy": "2to3", "source": "auth", "col": "auth_tape_nonfin_score", "mode": "PEN_LOW", "w": -10.0, "q_stats": inj["ANC"]["q_stats"], "track": "T3_PROG_05_10_10"},
        {"cid": "G1_REF3_2to3_kpl_c20_p10", "strategy": "2to3", "source": "auth", "col": "rev_top1_kpl_corr_20d", "mode": "PEN_HIGH", "w": -10.0, "q_stats": inj["REF3"]["q_stats"], "track": "T3_PROG_05_10_10"},
        {"cid": "G1_E02_L4_mainop_r8", "strategy": "L4_F061_S45", "source": "auth", "col": "mainop_match_rev_pct", "mode": "REV", "w": -8.0, "q_stats": inj["E02"]["q_stats"], "track": "T3_PROG_05_10_15"},
    ]

    pkg = pickle.load(open(QUAR / "backtests_astock/rd_cross_ladder_relay_20261214/_cache/relay_master.pkl", "rb"))
    tox_lu = reb.load_strict_tox_lookup()
    ov_maps = {"ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": reb.make_strict_truedef_fn(tox_lu)})}
    all_codes = {c for _, c in buy_k}
    abn = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    all_codes.update(abn["code6"].astype(str).str.zfill(6).tolist())
    sfc_map = rmtm.load_sfc_daily_map(all_codes)
    stk_map = load_universal_stk_map(set(abn["code6"].astype(str).str.zfill(6)), min_date="2021-01-01")
    t2_abn = prepare_tier2_candidates(abn, "Abn_1s", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)

    px_b = pickle.load(open(QUAR / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    px_map = w3c.build_unified_px_map(base["assets"], px_b)
    cal_set = set(px_b["sh_map"].get("000001", {}).get("dates", [])) | set(cal_h) | set(cal_l)
    lu = s3h.load_trim_lookups()
    all_dts = sorted(set(cal_h) | set(cal_l))
    amt_t1 = {d: float(rp["mkt_amt_t"].get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_h = rpe.make_regime_rank_fn(amt_t1, {**base["pm_h"], "ld_filler": 14.0}, base["sp_h"], [], True)
    rk_l = rpe.make_regime_rank_fn(amt_t1, {**rpc.S45_PRIO_DEFAULT, "ld_filler": 14.0}, rpc.S45_SUB_DEFAULT, [], True)
    rk2_orig = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3_orig = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    thr_1to2 = s5p._get_1to2_thr_map({"d12": base["d12"]})

    return {
        "base": base, "cal_h": cal_h, "cal_l": cal_l, "v2_s5base": v2_base, "v3_s5base": v3_base,
        "v2_gold": w4d["v2_plus_a"], "v3_gold": w4d["v3_plus_a"], "t5_clean": v3_base[v3_base["sid"] == "s_5ban"].copy(),
        "hub": hub, "specs_p13": specs_p13, "pkg": pkg, "tox_lu": tox_lu, "ov_maps": ov_maps,
        "sfc_map": sfc_map, "stk_map": stk_map, "t2_abn": t2_abn, "px_map": px_map, "cal_set": cal_set,
        "lu": lu, "rk_h": rk_h, "rk_l": rk_l, "rk2_orig": rk2_orig, "rk3_orig": rk3_orig, "thr_1to2": thr_1to2,
    }
