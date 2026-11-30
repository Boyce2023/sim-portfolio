#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_monday_battle_card.py
V4-S3-STAGE8_GRAND_SEAL — Step 4:
  1. Strictly evaluates Strategy 3 Macro & Wave 10A Valve State at `2026-11-27` EOD (for Monday `2026-11-30` open)
     using actual `2026-11-27` closes of ChiNext (`399006`), CSI300 (`000300`), and Wave 10A cooling-valve series.
  2. Checks active positions (`EOD_OPEN` as of `2026-11-27`).
  3. Scores `2026-11-27` `is_bull_align_20_60_120` S3 trend-pool candidates combining live `2026-11-27` `p_l0_bull`
     with latest W2A/W2B neutral steel factor cross-sections (`2026-11-26`), runs live `2026-11-30 09:25:00`
     `pit_kill_switch_v4` (`?mode=ro` CNINFO + Xueqiu + Q3 statements) for BOTH Rail A (`KS_HYGIENE_4`) and
     Rail B (`KS_12 FULL_PIT`), and attaches Wave 10B `09:25` auction single-order caps & sweet-spot limits.
  4. Writes `monday_20261130_s3_sealed_battle_card.csv`, `_monday_20261130_s3_vetoed_redlights.csv` (if any),
     and canonical `s3_v4_final_spec.json`.

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S3_ROOT = REFINERY / "s3_maintrend_leader"
W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_ROOT / "w567a_entry_exit_macro_grid"
SEAL_DIR = S3_ROOT / "s3_v4_final_seal"
AUDIT_DIR = REFINERY / "shared_audit_engine"
TODAY_FEAT_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
EXEC_STATS_JSON = REFINERY / "research_track/wave10_portfolio_and_execution/entry_microstructure_stats.json"

for p_ins in (str(W1_DIR), str(W567A_DIR), str(SEAL_DIR), str(AUDIT_DIR)):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from s3_pit_hygiene import assert_no_forbidden_imports  # noqa: E402
import w567a_core as wc  # noqa: E402
import s3_v4_seal_engine as eng  # noqa: E402
import pit_kill_switch_v4 as ks4  # noqa: E402

assert_no_forbidden_imports()


def _sf(v, default: float = 0.0) -> float:
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else default
    except Exception:
        return default


def _auction_cap_wan(amt20_yi: float) -> float:
    if amt20_yi >= 20.0:
        return 99.9
    if amt20_yi >= 10.0:
        return 49.5
    if amt20_yi >= 5.0:
        return 23.9
    return 5.1


def evaluate_20261127_eod_macro() -> dict:
    """Evaluate ChiNext > MA20 & > MA60 and Wave 10A 3-Tier Cooling Valve strictly at 2026-11-27 EOD."""
    mv2 = pd.read_parquet(
        wc.MACRO_V2_PARQ,
        columns=["date", "chinext_close", "csi300_open", "csi300_close"],
    ).sort_values("date").reset_index(drop=True)
    mv2 = mv2[(mv2["date"] >= "2016-01-04") & (mv2["date"] <= "2026-11-27")].reset_index(drop=True)
    dates_ev = mv2["date"].to_numpy(dtype=object)
    assert str(dates_ev[-1]) == "2026-11-27", f"Expected 2026-11-27, got {dates_ev[-1]}"

    mv2["chx_ma20"] = mv2["chinext_close"].rolling(20, min_periods=20).mean()
    mv2["chx_ma60"] = mv2["chinext_close"].rolling(60, min_periods=60).mean()
    mv2["c300_ma20"] = mv2["csi300_close"].rolling(20, min_periods=20).mean()
    mv2["c300_ma60"] = mv2["csi300_close"].rolling(60, min_periods=60).mean()
    last = mv2.iloc[-1]

    chx_c = float(last["chinext_close"])
    chx_m20 = float(last["chx_ma20"])
    chx_m60 = float(last["chx_ma60"])
    chx_gt20_60 = int((chx_c > chx_m20) and (chx_c > chx_m60))

    c300_c = float(last["csi300_close"])
    c300_m20 = float(last["c300_ma20"])
    c300_m60 = float(last["c300_ma60"])
    c300_gt20_60 = int((c300_c > c300_m20) and (c300_c > c300_m60))

    # Recompute exact Wave 10A EOD state (`w_eod[-1]`) from pb + w1b + macro_df through 2026-11-27
    pb = pd.read_parquet(
        wc.PB_PARQ,
        columns=["date", "pct_above_ma60", "mkt_amt_pct250", "csi300_close", "csi300_ma60", "csi300_cc_ret", "ew_lvl", "v3_score_eod"],
    ).sort_values("date")
    pb = pb[pb["date"].isin(dates_ev)].sort_values("date").reset_index(drop=True)
    w1b = pd.read_parquet(
        wc.W1B_PARQ,
        columns=["date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d"],
    ).sort_values("date")
    w1b = w1b[w1b["date"].isin(dates_ev)].sort_values("date").reset_index(drop=True)
    mdf = pd.read_parquet(
        W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet",
        columns=["date", "mw__gate_g2_drain_welded", "mw__wp_net_waterpool_trading_mcap_3m"],
    ).set_index("date").reindex(dates_ev)

    T = len(dates_ev)
    g2_arr = mdf["mw__gate_g2_drain_welded"].fillna(0.0).to_numpy(np.float64)
    wp_arr = mdf["mw__wp_net_waterpool_trading_mcap_3m"].fillna(0.0).to_numpy(np.float64)
    mw_g2 = np.zeros(T, dtype=np.float64)
    mw_wp3 = np.zeros(T, dtype=np.float64)
    if T > 1:
        mw_g2[:-1] = g2_arr[1:]
        mw_wp3[:-1] = wp_arr[1:]
    mw_g2[-1] = g2_arr[-1]
    mw_wp3[-1] = wp_arr[-1]

    ew_ma20 = pb["ew_lvl"].rolling(20, min_periods=10).mean().to_numpy(np.float64)
    ew_ma60 = pb["ew_lvl"].rolling(60, min_periods=20).mean().to_numpy(np.float64)
    ma60_3d = pb["pct_above_ma60"].rolling(3, min_periods=1).mean().to_numpy(np.float64)
    amt_3d = pb["mkt_amt_pct250"].rolling(3, min_periods=1).mean().to_numpy(np.float64)
    csi_r5 = (pb["csi300_close"] / pb["csi300_close"].shift(5) - 1.0).to_numpy(np.float64)
    p_ab60 = pb["pct_above_ma60"].to_numpy(np.float64)
    mkt_a = pb["mkt_amt_pct250"].to_numpy(np.float64)
    c300_c_arr = pb["csi300_close"].to_numpy(np.float64)
    c300_m60_arr = pb["csi300_ma60"].to_numpy(np.float64)
    c300_ret = pb["csi300_cc_ret"].to_numpy(np.float64)
    ew_l = pb["ew_lvl"].to_numpy(np.float64)
    v3 = pb["v3_score_eod"].to_numpy(np.float64)
    llm1 = w1b["llm_is_hard_action_rescue_1d"].to_numpy(np.float64)
    llm5 = w1b["llm_is_strong_rescue_5d"].to_numpy(np.float64)

    cur_w = 1.0
    hold_days = 10
    ovr_rem = 0
    for t in range(T):
        t0 = (p_ab60[t] < 0.25) and (amt_3d[t] < 0.25) and ((ew_l[t] < ew_ma60[t]) or (c300_c_arr[t] < c300_m60_arr[t])) and ((mw_g2[t] > 0.5) or (mw_wp3[t] < -0.35))
        t1 = (ma60_3d[t] < 0.35) and (ew_l[t] < ew_ma60[t]) and ((amt_3d[t] < 0.25) or (mw_g2[t] > 0.5)) and (not t0)
        fast_ovr = (((llm1[t] >= 1) or (llm5[t] >= 1)) and ((v3[t] >= 65) or (mkt_a[t] >= 0.50) or (c300_ret[t] >= 0.02))) or ((v3[t] >= 70) and (c300_ret[t] >= 0.015))
        if fast_ovr:
            ovr_rem = 10
        elif ovr_rem > 0:
            ovr_rem -= 1
        if cur_w < 1.0:
            recov = (p_ab60[t] >= 0.35) or ((mkt_a[t] >= 0.45) and (ew_l[t] > ew_ma20[t]))
            if recov and hold_days >= 3:
                nxt = 1.0
            elif t0:
                nxt = 0.0
            elif t1:
                nxt = 0.5
            else:
                nxt = cur_w
        else:
            if t0:
                nxt = 0.0
            elif t1:
                nxt = 0.5
            else:
                nxt = 1.0
        if ovr_rem > 0 and nxt < 1.0:
            up100 = (mkt_a[t] >= 0.50 and ((p_ab60[t] >= 0.25) or (csi_r5[t] > 0.015))) or (p_ab60[t] >= 0.35)
            nxt = 1.0 if up100 else max(nxt, 0.5)
        if nxt != cur_w:
            cur_w = nxt
            hold_days = 1
        else:
            hold_days += 1

    w10a_eod = float(cur_w)
    combined_entry_w = float(min(chx_gt20_60, w10a_eod))

    tr = pd.read_csv(SEAL_DIR / "s3_v4_final_trades_10y.csv")
    eod_open = tr[tr["reason"] == "EOD_OPEN"]

    return {
        "signal_eod_date": "2026-11-27",
        "target_open_date": "2026-11-30",
        "chinext_close_1127": round(chx_c, 2),
        "chinext_ma20_1127": round(chx_m20, 2),
        "chinext_ma60_1127": round(chx_m60, 2),
        "chinext_pct_vs_ma60_pct": round((chx_c / chx_m60 - 1.0) * 100.0, 2),
        "chinext_gt20_gt60_eod": chx_gt20_60,
        "csi300_close_1127": round(c300_c, 2),
        "csi300_ma20_1127": round(c300_m20, 2),
        "csi300_ma60_1127": round(c300_m60, 2),
        "csi300_gt20_gt60_eod": c300_gt20_60,
        "all_a_ab60_pct_1127": round(float(p_ab60[-1]) * 100.0, 2),
        "mkt_amt_pct250_1127_pct": round(float(mkt_a[-1]) * 100.0, 1),
        "wave10a_cooling_valve_eod_w": w10a_eod,
        "combined_entry_weight_1130": combined_entry_w,
        "in_flight_positions_count": int(len(eod_open)),
        "action_directive": "HOLD_100PCT_CASH_NO_NEW_ENTRY" if combined_entry_w <= 0.0 else f"ACTIVE_ENTRY_WEIGHT_{combined_entry_w:.2f}",
    }


def build_standby_battle_card(macro_info: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score 2026-11-27 is_bull_align_20_60_120 S3 candidates with live 09:25 KillSwitch + Wave 10B limits."""
    sig_df = pd.read_parquet(SEAL_DIR / "_cache_s3_v4_signals.parquet")
    s27 = sig_df[(sig_df["date"] == "2026-11-27") & (sig_df["is_bull_align_20_60_120"].astype(bool))].copy().reset_index(drop=True)
    del sig_df
    gc.collect()

    s27["c6"] = s27["ticker"].astype(str).str.slice(0, 6).str.zfill(6)

    # Latest W2A/W2B neutral steel factor matrices (2026-11-26 = index T_ev - 1 = 2646)
    meta = json.loads((eng.W2A_DIR / "_meta.json").read_text(encoding="utf-8"))
    t_last = len(meta["dates_ev"]) - 1
    c_map = {str(c).zfill(6): j for j, c in enumerate(meta["codes"])}
    j_idx = np.array([c_map.get(c, -1) for c in s27["c6"]], dtype=np.int32)
    ok_j = j_idx >= 0

    def _pull_latest_rank(npy_path: Path) -> np.ndarray:
        mm = np.load(npy_path, mmap_mode="r")
        out = np.full(len(s27), 0.5, dtype=np.float32)
        if ok_j.any():
            raw = np.asarray(mm[t_last, j_idx[ok_j]], dtype=np.float32)
            out[ok_j] = eng._rank01_slice(raw, direction=1)
        del mm
        return out

    p_ath = _pull_latest_rank(eng.W2A_DIR / "a5_dist_ath.npy")
    p_shd = _pull_latest_rank(eng.W2A_DIR / "a3_shield_cont_crack_deduction.npy")
    p_s70 = _pull_latest_rank(eng.W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy")
    p_g33 = _pull_latest_rank(eng.W2B_DIR / "b1_glb_33_corr60_us_cn.npy")
    p_pair = np.sqrt(np.maximum(p_s70 * p_g33, np.float32(0.0)))

    p_l0 = s27["p_l0_bull"].to_numpy(dtype=np.float64)
    r_amt = s27["r_amt20"].to_numpy(dtype=np.float64)
    s27["p_ath_1126"] = np.round(p_ath, 4)
    s27["p_crack_shield_1126"] = np.round(p_shd, 4)
    s27["p_pair_s70_g33_1126"] = np.round(p_pair, 4)
    s27["rail_a_score"] = np.round(0.70 * p_l0 + 0.15 * p_ath + 0.15 * p_shd + 1e-6 * r_amt, 4)
    s27["rail_b_score"] = np.round(0.55 * p_l0 + 0.15 * p_ath + 0.15 * p_shd + 0.15 * p_pair + 1e-6 * r_amt, 4)
    s27["blend_score"] = np.round(0.50 * s27["rail_a_score"] + 0.50 * s27["rail_b_score"], 4)

    # Enrich with live 2026-11-27 close / name / board / ret_t0 / pe_use
    feat = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name", "close", "ret_t0", "ret_20d_pre", "float_mv_yi", "pe_use", "is_20cm", "is_zt_t0", "is_tradable"]).copy()
    feat["c6"] = feat["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    s27 = s27.merge(feat, on="c6", how="left")
    s27 = s27[(s27["is_tradable"].fillna(1).astype(int) == 1)].copy()

    # Live 2026-11-30 09:25:00 PIT Kill-Switch Evaluation (?mode=ro)
    top_pool = s27.sort_values("blend_score", ascending=False).head(40).reset_index(drop=True)
    if not top_pool.empty:
        ks_live_all = ks4.evaluate_live_candidates("2026-11-30 09:25:00", top_pool["c6"].tolist(), mode="full_pit")
        ks_live_all = ks_live_all[["code", "hard_kill", "hard_rules", "soft_warn", "soft_rules"]].rename(columns={"code": "c6"})
        top_pool = top_pool.merge(ks_live_all, on="c6", how="left")
        top_pool["ks12_hard_kill"] = top_pool["hard_kill"].fillna(False).astype(bool)
        top_pool["ks_hyg4_kill"] = top_pool["hard_rules"].apply(
            lambda x: any(r in eng.KS_HYGIENE_4 for r in str(x).split(",") if r)
        )
    else:
        top_pool["hard_kill"] = False
        top_pool["hard_rules"] = ""
        top_pool["soft_warn"] = False
        top_pool["soft_rules"] = ""
        top_pool["ks12_hard_kill"] = False
        top_pool["ks_hyg4_kill"] = False

    rows_clean = []
    rows_veto = []
    for r in top_pool.itertuples(index=False):
        px = _sf(getattr(r, "close", 0.0))
        amt20_v = _sf(getattr(r, "amt20_yi", 0.0))
        is20 = int(_sf(getattr(r, "is_20cm", 0.0))) == 1
        hi_pct = 0.04 if is20 else 0.02
        ks12_v = bool(r.ks12_hard_kill)
        hyg4_v = bool(r.ks_hyg4_kill)
        rail_a_ok = not hyg4_v
        rail_b_ok = not ks12_v
        ks_stat = "HARD_KILL_BOTH" if hyg4_v else ("RAIL_B_KS12_VETO_ONLY" if ks12_v else ("SOFT_WARN" if bool(r.soft_warn) else "CLEAN"))
        item = {
            "ticker": str(r.ticker),
            "c6": str(r.c6),
            "name": str(getattr(r, "name", r.c6)),
            "board": "20cm" if is20 else "10cm",
            "sw1": str(r.sw1_name),
            "sw2": str(r.sw2_name),
            "close_1127": round(px, 2),
            "ret_1127_pct": round(_sf(getattr(r, "ret_t0", 0.0)) * 100.0, 2),
            "amt20_yi": round(amt20_v, 2),
            "float_mv_yi": round(_sf(getattr(r, "float_mv_yi", 0.0)), 1),
            "pe_pit": round(_sf(getattr(r, "pe_use", np.nan), np.nan), 1),
            "rail_a_score": float(r.rail_a_score),
            "rail_b_score": float(r.rail_b_score),
            "blend_score": float(r.blend_score),
            "rail_a_eligible": rail_a_ok,
            "rail_b_eligible": rail_b_ok,
            "ks_verdict": ks_stat,
            "hard_rules": str(r.hard_rules or ""),
            "soft_rules": str(r.soft_rules or ""),
            "au0925_cap_wan": _auction_cap_wan(amt20_v),
            "sweet_gap_range": "负2.0%至+4.0%" if is20 else "负2.0%至+2.0%",
            "sweet_lo_px": round(px * 0.980, 2),
            "sweet_hi_px": round(px * (1.0 + hi_pct), 2),
            "monday_1130_action": (
                "STANDBY_ONLY_CHX_MA60_GATE_OFF"
                if macro_info["combined_entry_weight_1130"] <= 0.0
                else ("ELIGIBLE_DUAL_RAIL" if (rail_a_ok and rail_b_ok) else "ELIGIBLE_RAIL_A_ONLY")
            ),
        }
        if hyg4_v:
            rows_veto.append(item)
        else:
            rows_clean.append(item)

    clean_df = pd.DataFrame(rows_clean).sort_values("blend_score", ascending=False).head(15).reset_index(drop=True)
    clean_df.insert(0, "standby_rank", np.arange(1, len(clean_df) + 1))
    veto_df = pd.DataFrame(rows_veto)

    clean_df.to_csv(SEAL_DIR / "monday_20261130_s3_sealed_battle_card.csv", index=False, encoding="utf-8-sig")
    if not veto_df.empty:
        veto_df.to_csv(SEAL_DIR / "_monday_20261130_s3_vetoed_redlights.csv", index=False, encoding="utf-8-sig")
    return clean_df, veto_df


def write_final_spec(macro_info: dict, clean_df: pd.DataFrame, veto_df: pd.DataFrame) -> None:
    bundle = json.loads((SEAL_DIR / "_s3_v4_sealed_configs.json").read_text(encoding="utf-8"))
    verdict = json.loads((SEAL_DIR / "s3_v4_double_audit_verdict.json").read_text(encoding="utf-8"))
    trunc = json.loads((SEAL_DIR / "trunc_20241231_proof_s3_final.json").read_text(encoding="utf-8"))
    neut = pd.read_csv(SEAL_DIR / "s3_150_factor_neutrality_audit.csv")
    lad = pd.read_csv(SEAL_DIR / "s3_v4_ablation_ladder.csv")
    ann = pd.read_csv(SEAL_DIR / "s3_v4_final_annual_summary.csv")
    exec_stats = json.loads(EXEC_STATS_JSON.read_text(encoding="utf-8"))

    gk = verdict["gatekeeper_layer1"]
    uda = verdict["universal_double_audit_layer2"]
    uda_mods = uda["modules"]

    spec = {
        "schema_version": "s3_v4_final_spec_v1",
        "sealed_at_cst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "primary_champion_id": "S3_V4_FINAL_SEALED",
        "champion_source_id": bundle["champion_source_id"],
        "architecture": bundle["architecture"],
        "w_rail_a": bundle.get("w_rail_a"),
        "hard_redlines": {
            "zero_akshare_yfinance": True,
            "sqlite_ro": True,
            "adj_close_div_qfq": True,
            "amt20_floor_yi": 2.0,
            "exclude_unbuyable_zt_dt": True,
            "industry_neutral_100pct": True,
            "legal_neutral_count": int((neut["status"] == "LEGAL_NEUTRAL").sum()),
            "legal_10y_full_count": int(((neut["status"] == "LEGAL_NEUTRAL") & (neut["era_scope"] == "10y_full")).sum()),
            "legal_2021_plus_count": int(((neut["status"] == "LEGAL_NEUTRAL") & (neut["era_scope"] == "2021_plus_only")).sum()),
            "excluded_bias_count": int((neut["status"] == "EXCLUDED_BIAS").sum()),
        },
        "sealed_configs": bundle,
        "ablation_summary": {
            "kept_rungs": lad[lad["verdict"].isin(["KEEP_FINAL_SEALED", "KEEP_SEALED"])]["config_id"].tolist(),
            "runner_up_rungs": lad[lad["verdict"] == "RUNNER_UP_ALTERNATIVE"]["config_id"].tolist(),
            "pruned_rungs": lad[lad["verdict"] == "FALSIFIED_PRUNE"]["config_id"].tolist(),
        },
        "performance_summary": ann.set_index("period").loc[["Full_10Y", "IS_2016_2023", "OOS_2024_2026", "OOS_2025_2026"]].to_dict("index"),
        "double_audit_verdict": {
            "overall": verdict["overall_verdict"],
            "gatekeeper_layer1_passed": verdict["gatekeeper_layer1_passed"],
            "gatekeeper_effective_pass": verdict["gatekeeper_layer1_effective_pass"],
            "uda_layer2_verdict": uda["overall_verdict"],
            "uda_modules_status": {k: v.get("status") for k, v in uda_mods.items()},
            "walk_forward_2019_2026": {
                k: uda_mods["c_walk_forward"].get(k)
                for k in ("wf_ret_pct", "wf_csi300_pct", "wf_excess_pct", "wf_mdd_pct", "wf_calmar", "pos_excess_years", "stability_score")
            },
            "parameter_plateau": {
                k: uda_mods["d_parameter_plateau"].get(k)
                for k in ("status", "n_points", "pass_count", "pass_rate_pct", "min_ret_retention_pct", "median_ret_retention_pct", "max_wr_drop_pp", "cliff_drop_detected")
            },
            "kline_integrity": uda_mods["f_d15_and_execution"].get("kline_integrity"),
            "truncation_20241231": trunc,
        },
        "wave10b_execution_rules": exec_stats["execution_limit_table"]["strategies"]["S3_MainTrendLeader"],
        "monday_20261130_live_snapshot": {
            "macro_and_valve": macro_info,
            "standby_clean_count": int(len(clean_df)),
            "standby_vetoed_count": int(len(veto_df)),
            "top5_standby_tickers": clean_df["ticker"].head(5).tolist() if not clean_df.empty else [],
        },
    }
    (SEAL_DIR / "s3_v4_final_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    macro_info = evaluate_20261127_eod_macro()
    print("[2026-11-27 EOD MACRO]", json.dumps(macro_info, ensure_ascii=False), flush=True)
    clean_df, veto_df = build_standby_battle_card(macro_info)
    write_final_spec(macro_info, clean_df, veto_df)
    print(f"[Standby Pool] clean_top={len(clean_df)} vetoed={len(veto_df)} | RSS={eng.rss_mb()} MB | elapsed={time.time()-t0:.2f}s", flush=True)
    if not clean_df.empty:
        print(clean_df[["standby_rank", "ticker", "name", "board", "sw2", "close_1127", "amt20_yi", "rail_a_score", "rail_b_score", "blend_score", "ks_verdict", "au0925_cap_wan", "sweet_lo_px", "sweet_hi_px"]].to_string(index=False), flush=True)
    if not veto_df.empty:
        print("\n[KS HYGIENE4 VETOED]", veto_df[["ticker", "name", "sw2", "blend_score", "hard_rules"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
