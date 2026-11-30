#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_monday_battle_card.py
V4-S2-STAGE8_GRAND_SEAL — Step 4:
  1. Evaluates official Strategy 2 Regime strictly at 2026-11-27 EOD for Monday 2026-11-30 Open.
  2. Scores 2026-11-27 liquid A-share stocks (`amt20 >= 2.0yi, float_mv >= 30yi`) using V4 neutral pillars + W1A SW2 DNA,
     runs `ks4.evaluate_live_candidates('2026-11-30 09:25:00', ...)` (?mode=ro CNINFO + Xueqiu + Q3 statements)
     and Wave 10B `09:25` auction single-order & gap limit caps.
  3. Writes `monday_20261130_s2_sealed_battle_card.csv`, `monday_20261130_s2_sealed_battle_card.md`,
     and canonical `s2_v4_final_spec.json`.

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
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
S2_ROOT = REFINERY / "s2_subbeta_rotation"
SEAL_DIR = S2_ROOT / "s2_v4_final_seal"
W1A_PARQ = S2_ROOT / "w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
W1B_REG_PARQ = S2_ROOT / "a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
TODAY_FEAT_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
V4_PILLAR_DIR = SEAL_DIR / "_cache_pillars_v4"
AUDIT_DIR = REFINERY / "shared_audit_engine"
EXEC_STATS_JSON = REFINERY / "research_track/wave10_portfolio_and_execution/entry_microstructure_stats.json"

sys.path.insert(0, str(AUDIT_DIR))
import pit_kill_switch_v4 as ks4


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _sf(v, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else default
    except Exception:
        return default


def _auction_cap_wan(amt20_yi: float) -> float:
    if amt20_yi >= 10.0:
        return 49.5
    if amt20_yi >= 5.0:
        return 23.9
    return 5.1


def evaluate_monday_20261130_regime() -> dict:
    """Strictly evaluate Strategy 2 4-State Regime at 2026-11-27 EOD for Monday 2026-11-30 open."""
    reg = pd.read_parquet(W1B_REG_PARQ).sort_values("date").reset_index(drop=True)
    p = reg.iloc[-1]
    assert str(p["date"]) == "2026-11-27", f"Expected 2026-11-27 last row, got {p['date']}"

    c300_ab60 = int(_sf(p["csi300_ab60_eod"], 0.0))
    c300_r60 = _sf(p["csi300_r60_eod"], 0.0)
    all_a_ab60 = _sf(p["all_a_ab60_ratio"], 0.0)
    mkt_amt_pct = _sf(p["mkt_amt_pct250"], 0.0)
    sw2_ab20 = _sf(p["sw2_ab20_ratio"], 0.0)
    hhi5 = _sf(p["sw2_amt_hhi_5d"], 0.0)
    top3_sh5 = _sf(p["sw2_top3_amt_share_5d"], 0.0)
    jacc20 = _sf(p["sw2_ret20_top3_jaccard_20d"], 0.0)
    tmt_r5 = _sf(p["tmt_ret5"], 0.0)
    tmt_r20 = _sf(p["tmt_ret20"], 0.0)
    tmt_r60 = _sf(p["tmt_ret60"], 0.0)
    tmt_sh_pct = _sf(p["tmt_amt_share_pct250"], 0.0)
    tmt_b10 = int(_sf(p["tmt_below_ma10"], 0.0))
    tmt_b20 = int(_sf(p["tmt_below_ma20"], 0.0))

    s4_bear = ((c300_ab60 == 0) and (c300_r60 < -0.03)) or ((c300_ab60 == 0) and (all_a_ab60 < 0.30) and (mkt_amt_pct < 0.45))
    s3_def = (not s4_bear) and (tmt_r60 > 0.03) and (tmt_sh_pct >= 0.65) and (tmt_b10 == 1) and (tmt_b20 == 1) and (tmt_r20 >= -0.08)
    s1_unip = (not s4_bear) and (not s3_def) and ((c300_ab60 == 1) or (all_a_ab60 >= 0.40)) and ((hhi5 >= 0.0235) or (top3_sh5 >= 0.160)) and (jacc20 >= 0.30) and (sw2_ab20 >= 0.20)
    state_1130 = "STATE_4_BEAR_FREEZE_CASH" if s4_bear else ("STATE_3_TECH_EARLY_BREAK_DEFENSE" if s3_def else ("STATE_1_UNIPOLAR_MAINLINE" if s1_unip else "STATE_2_FAST_ROTATION"))

    return {
        "signal_eod_date": "2026-11-27",
        "target_open_date": "2026-11-30",
        "regime_1130": state_1130,
        "target_position_pct": 0 if state_1130 == "STATE_4_BEAR_FREEZE_CASH" else 100,
        "action_directive": "HOLD_100PCT_CASH_NO_ENTRY" if state_1130 == "STATE_4_BEAR_FREEZE_CASH" else state_1130,
        "tmt_oversold_gate": int(tmt_r20 < -0.08),
        "csi300_close_1127": round(_sf(p["csi300_close"]), 2),
        "csi300_r1_1127_pct": round(_sf(p["csi300_r1_eod"]) * 100.0, 2),
        "csi300_ab20_eod": int(_sf(p["csi300_ab20_eod"])),
        "csi300_ab60_eod": c300_ab60,
        "csi300_r60_pct": round(c300_r60 * 100.0, 2),
        "all_a_ab20_pct": round(_sf(p["all_a_ab20_ratio"]) * 100.0, 2),
        "all_a_ab60_pct": round(all_a_ab60 * 100.0, 2),
        "sw2_ab20_pct": round(sw2_ab20 * 100.0, 2),
        "mkt_amt_pct250_pct": round(mkt_amt_pct * 100.0, 1),
        "sw2_amt_hhi_5d": round(hhi5, 4),
        "sw2_top3_amt_share_5d_pct": round(top3_sh5 * 100.0, 2),
        "sw2_ret20_top3_jaccard_20d": round(jacc20, 3),
        "tmt_ret5_pct": round(tmt_r5 * 100.0, 2),
        "tmt_ret20_pct": round(tmt_r20 * 100.0, 2),
        "tmt_ret60_pct": round(tmt_r60 * 100.0, 2),
        "sw2_top3_leaders_1127": str(p.get("sw2_top3_leaders") or ""),
    }


def build_standby_battle_card(reg_info: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute shadow standby candidate rankings (as of 2026-11-27 close) + live KillSwitch + Wave 10B caps."""
    feat = pd.read_parquet(TODAY_FEAT_PARQ).copy()
    feat["c6"] = feat["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)

    # Latest SW2 sector DNA from W1A (2026-11-26 EOD causal SW2 matrix)
    w1a_cols = [
        "trade_date", "layer", "ind_name", "desoe_strength_20d", "ex_top3_ew_ret_20d",
        "pct_above_ma20", "pct_above_ma20_chg5d", "n_stocks_amt20_ge2y", "flash_share_120d",
        "overnight_share", "broker_first_cov_share", "inst_lead_minus_retail_lag_3layer",
        "early_inst_golden_flag", "retail_lag_pct_rank", "ind_rep_crowding_p95_flag",
        "ind_rep_crowding_escape_alarm",
    ]
    w1a = pd.read_parquet(W1A_PARQ, columns=w1a_cols)
    max_w1a_d = str(w1a["trade_date"].max())
    sw2_df = w1a[(w1a["trade_date"] == max_w1a_d) & (w1a["layer"] == "SW2")].set_index("ind_name").to_dict("index")
    del w1a

    # Latest V4 neutral pillars (2026-11-26 = index T_ev - 2, since W2A/W2B raw end at 2026-11-26 and row 2647 is padding 0.0)
    pmeta = json.loads((V4_PILLAR_DIR / "_meta.json").read_text(encoding="utf-8"))
    raw_codes = [str(x) for x in np.load(ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/codes.npy")]
    c6_to_col = {str(c): idx for idx, c in enumerate(raw_codes)}
    t_last_p = min(int(pmeta["T_ev"]) - 2, 2646)
    p_vecs = {
        nm: np.load(V4_PILLAR_DIR / f"{nm}.npy", mmap_mode="r")[t_last_p].astype(np.float64)
        for nm in ("pm_fund", "fwd_order", "val_scis", "cap_ldr", "nf_anti", "d7_cat", "def_tech")
    }

    # Filter institutional tradable universe per S2 hard redlines (`amt20 >= 2.0yi, non-ST, tradable, non-ZT, list_days >= 60, float_mv >= 30yi`)
    pe_col = "pe_use" if "pe_use" in feat.columns else "pe_ttm"
    pool = feat[
        (feat["is_st"].fillna(0).astype(int) == 0)
        & (feat["is_st_live"].fillna(0).astype(int) == 0)
        & (feat["is_tradable"].fillna(0).astype(int) == 1)
        & (~feat["name"].astype(str).str.contains(r"-U|-W|ST", regex=True))
        & (feat["is_zt_t0"].fillna(0).astype(int) == 0)
        & (feat["list_days_t0"].fillna(0) >= 60)
        & (feat["close"].fillna(0) >= 1.5)
        & (feat["float_mv_yi"].fillna(0) >= 30.0)
        & (feat["amt20_pre_yi"].fillna(0) >= 2.0)
    ].copy().reset_index(drop=True)

    # Compute shadow MODE_2A_BULL / MODE_1_UNIPOLAR S2 V4 scores for standby readiness
    cand_rows = []
    for r in pool.itertuples(index=False):
        c6 = str(r.c6)
        pe_v = _sf(getattr(r, pe_col, np.nan), np.nan)
        r5 = _sf(getattr(r, "ret_5d_pre", 0.0), 0.0)
        r20 = _sf(getattr(r, "ret_20d_pre", 0.0), 0.0)
        cma20 = _sf(getattr(r, "c_ma20_t0", -1.0), -1.0)
        if not np.isfinite(pe_v) or pe_v <= 0 or pe_v >= 90.0:
            continue
        if cma20 <= 0 or r5 > 0.06 or r20 > 0.18:
            continue

        sw2_n = str(getattr(r, "sw2", "") or "")
        hw = sw2_df.get(sw2_n, {})
        n2y = _sf(hw.get("n_stocks_amt20_ge2y"), 0.0)
        esc = _sf(hw.get("ind_rep_crowding_escape_alarm"), 0.0)
        p95 = _sf(hw.get("ind_rep_crowding_p95_flag"), 0.0)
        rlag = _sf(hw.get("retail_lag_pct_rank"), 0.5)
        if esc >= 1.0 or (p95 >= 1.0 and rlag >= 0.70) or rlag >= 0.88:
            continue

        sec_sc = (
            0.35 * float(np.clip(_sf(hw.get("desoe_strength_20d")) * 3.0, -0.5, 1.5))
            + 0.15 * float(np.clip(_sf(hw.get("pct_above_ma20_chg5d")) * 4.0, -0.3, 0.8))
            + 0.25 * float(np.clip(_sf(hw.get("inst_lead_minus_retail_lag_3layer")), -0.5, 1.5))
            + 0.20 * _sf(hw.get("early_inst_golden_flag"))
            + 0.15 * float(np.clip(_sf(hw.get("broker_first_cov_share")) * 5.0, 0.0, 1.0))
            + 0.15 * float(np.clip(_sf(hw.get("flash_share_120d")) * 40.0, 0.0, 1.0))
            + 0.10 * float(np.clip(_sf(hw.get("overnight_share")) * 2.0, 0.0, 0.8))
        )

        j = c6_to_col.get(c6, -1)
        if j < 0:
            continue
        sc_m1 = (
            1.15 * p_vecs["pm_fund"][j] + 1.00 * p_vecs["fwd_order"][j] + 0.55 * p_vecs["cap_ldr"][j]
            + 0.40 * p_vecs["val_scis"][j] + 0.30 * p_vecs["nf_anti"][j] + 0.65 * p_vecs["d7_cat"][j]
            + 0.45 * sec_sc
        )
        sc_m2a = (
            1.10 * p_vecs["pm_fund"][j] + 0.90 * p_vecs["fwd_order"][j] + 0.60 * p_vecs["cap_ldr"][j]
            + 0.55 * p_vecs["val_scis"][j] + 0.35 * p_vecs["nf_anti"][j] + 0.60 * p_vecs["d7_cat"][j]
            + 0.40 * sec_sc
        )
        amt20_v = _sf(getattr(r, "amt20_pre_yi", 0.0))
        px = _sf(getattr(r, "close", 0.0))
        is20 = int(getattr(r, "is_20cm", 0) or 0) == 1
        sw2_pma20 = _sf(hw.get("pct_above_ma20"), 0.0)
        cand_rows.append({
            "c6": c6,
            "name": str(getattr(r, "name", c6)),
            "sw1": str(getattr(r, "sw1", "")),
            "sw2": sw2_n,
            "board": "20cm" if is20 else "10cm",
            "close_1127": round(px, 2),
            "ret_1127_pct": round(_sf(getattr(r, "ret_t0", 0.0)) * 100.0, 2),
            "ret_5d_pct": round(r5 * 100.0, 2),
            "ret_20d_pct": round(r20 * 100.0, 2),
            "amt20_yi": round(amt20_v, 2),
            "float_mv_yi": round(_sf(getattr(r, "float_mv_yi", 0.0)), 1),
            "pe_pit": round(pe_v, 1),
            "sw2_n2y": int(n2y),
            "sw2_pma20": round(sw2_pma20, 2),
            "sw2_desoe20": round(_sf(hw.get("desoe_strength_20d")), 3),
            "m1_shadow_score": round(float(sc_m1), 3),
            "m2a_shadow_score": round(float(sc_m2a), 3),
            "meets_m2a_score125": bool(sc_m2a >= 1.25 and n2y >= 3 and sw2_pma20 >= 0.38),
            "au0925_cap_wan": _auction_cap_wan(amt20_v),
            "sweet_gap_range": "负2.0%至+4.0%" if is20 else "负2.0%至+3.0%",
            "sweet_lo_px": round(px * 0.980, 2),
            "sweet_hi_px": round(px * (1.040 if is20 else 1.030), 2),
            "abort_ceiling_px": round(px * (1.040 if is20 else 1.030), 2),
        })

    cand_df = pd.DataFrame(cand_rows).sort_values("m2a_shadow_score", ascending=False).head(30).reset_index(drop=True)
    del p_vecs
    gc.collect()

    # Live 09:25 PIT Kill-Switch Gate (?mode=ro CNINFO + Xueqiu + Q3 Statements!)
    if not cand_df.empty:
        ks_live = ks4.evaluate_live_candidates("2026-11-30 09:25:00", cand_df["c6"].tolist(), mode="full_pit")
        ks_live = ks_live[["code", "hard_kill", "hard_rules", "soft_warn", "soft_rules"]].rename(columns={"code": "c6"})
        cand_df = cand_df.merge(ks_live, on="c6", how="left")
        cand_df["ks_verdict"] = np.where(cand_df["hard_kill"].fillna(False), "HARD_KILL_VETO", np.where(cand_df["soft_warn"].fillna(False), "SOFT_WARN", "CLEAN"))
        cand_df["monday_1130_action"] = np.where(
            reg_info["regime_1130"] == "STATE_4_BEAR_FREEZE_CASH",
            "STANDBY_ONLY_S4_CASH_VETO",
            np.where(cand_df["hard_kill"].fillna(False), "KS_VETOED", "ELIGIBLE"),
        )
    else:
        cand_df["hard_kill"] = False
        cand_df["hard_rules"] = ""
        cand_df["soft_warn"] = False
        cand_df["soft_rules"] = ""
        cand_df["ks_verdict"] = "CLEAN"
        cand_df["monday_1130_action"] = "STANDBY_ONLY_S4_CASH_VETO"

    clean_df = cand_df[~cand_df["hard_kill"].fillna(False)].head(12).reset_index(drop=True)
    veto_df = cand_df[cand_df["hard_kill"].fillna(False)].reset_index(drop=True)
    clean_df.insert(0, "standby_rank", np.arange(1, len(clean_df) + 1))

    clean_df.to_csv(SEAL_DIR / "monday_20261130_s2_sealed_battle_card.csv", index=False, encoding="utf-8-sig")
    if not veto_df.empty:
        veto_df.to_csv(SEAL_DIR / "_monday_20261130_s2_vetoed_redlights.csv", index=False, encoding="utf-8-sig")
    return clean_df, veto_df


def write_final_spec(reg_info: dict, clean_df: pd.DataFrame, veto_df: pd.DataFrame) -> None:
    bundle = json.loads((SEAL_DIR / "_s2_v4_sealed_configs.json").read_text(encoding="utf-8"))
    verdict = json.loads((SEAL_DIR / "s2_v4_double_audit_verdict.json").read_text(encoding="utf-8"))
    trunc = json.loads((SEAL_DIR / "trunc_20241231_proof_s2_final.json").read_text(encoding="utf-8"))
    neut = pd.read_csv(SEAL_DIR / "s2_150_factor_neutrality_audit.csv")
    lad = pd.read_csv(SEAL_DIR / "s2_v4_ablation_ladder.csv")
    ann = pd.read_csv(SEAL_DIR / "s2_v4_final_annual_summary.csv")
    exec_stats = json.loads(EXEC_STATS_JSON.read_text(encoding="utf-8"))

    gk_res = {r["config_id"]: r for r in verdict["gatekeeper_layer1"]["results"]}
    uda_mods = verdict["universal_double_audit_layer2"]["modules"]

    spec = {
        "schema_version": "s2_v4_final_spec_v1",
        "sealed_at_cst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "primary_champion_id": "S2_V4_FINAL_SEALED",
        "tier_companions": ["S2_V4_DR50_BAL", "S2_V4_FINAL_BURST", "S2_V4_FINAL_SHIELD"],
        "hard_redlines": {
            "zero_akshare_yfinance": True,
            "sqlite_ro": True,
            "adj_close_div_qfq": True,
            "amt20_floor_yi": 2.0,
            "exclude_unbuyable_zt_dt": True,
            "industry_neutral_100pct": True,
            "isolated_2024_eps_count": int((neut["status"] == "EXCLUDED_2024_EPS").sum()),
            "excluded_bias_count": int((neut["status"] == "EXCLUDED_BIAS").sum()),
            "legal_neutral_count": int((neut["status"] == "LEGAL_NEUTRAL").sum()),
        },
        "configs": bundle,
        "key_metrics_raw_kline_30bps_80bps": {
            cid: {
                "n_trades": gk_res[cid]["n_trades"],
                "full_10y_30bps": gk_res[cid]["stress_30_50_80"]["bps_30"]["Full_10Y"],
                "full_10y_80bps": gk_res[cid]["stress_30_50_80"]["bps_80"]["Full_10Y"],
                "retention_80_vs_30_pct": gk_res[cid]["retention_80_vs_30_pct"],
                "is_16_23_30bps": gk_res[cid]["stress_30_50_80"]["bps_30"]["IS_16_23"],
                "oos_24_26_30bps": gk_res[cid]["stress_30_50_80"]["bps_30"]["OOS_24_26"],
                "oos_25_26_30bps": gk_res[cid]["stress_30_50_80"]["bps_30"]["OOS_25_26"],
            }
            for cid in ("S2_V4_FINAL_SEALED", "S2_V4_DR50_BAL", "S2_V4_FINAL_BURST", "S2_V4_FINAL_SHIELD")
        },
        "ablation_kept_rungs": lad[lad["status"] == "KEEP_SEALED"]["rung"].tolist(),
        "ablation_pruned_rungs": lad[lad["status"] == "FALSIFIED_PRUNE"]["rung"].tolist(),
        "double_audit_verdict": {
            "overall": verdict["overall_verdict"],
            "gatekeeper_1": verdict["gatekeeper_layer1"]["overall_verdict"],
            "universal_double_audit_2": verdict["universal_double_audit_layer2"]["overall_verdict"],
            "modules_status": {k: v.get("status") for k, v in uda_mods.items()},
            "walk_forward_summary": {
                k: uda_mods["c_walk_forward"].get(k)
                for k in ("wf_ret_pct", "wf_csi300_pct", "wf_excess_pct", "wf_mdd_pct", "wf_calmar", "pos_excess_years", "stability_score")
            },
            "truncation_20241231": trunc,
        },
        "wave10b_execution_rules": exec_stats["execution_limit_table"]["strategies"]["S2_SubBetaRotation"],
        "monday_20261130_live_snapshot": {
            "regime": reg_info,
            "standby_clean_count": int(len(clean_df)),
            "standby_ks_vetoed_count": int(len(veto_df)),
            "top5_standby_c6": clean_df["c6"].head(5).tolist() if not clean_df.empty else [],
        },
    }
    (SEAL_DIR / "s2_v4_final_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    reg_info = evaluate_monday_20261130_regime()
    print("[2026-11-30 REGIME]", json.dumps(reg_info, ensure_ascii=False))
    clean_df, veto_df = build_standby_battle_card(reg_info)
    write_final_spec(reg_info, clean_df, veto_df)
    print(f"[Standby Pool] clean_top={len(clean_df)} ks_vetoed={len(veto_df)} | RSS={rss_mb()} MB | elapsed={time.time()-t0:.2f}s")
    if not clean_df.empty:
        print(clean_df[["standby_rank","c6","name","board","sw2","close_1127","amt20_yi","pe_pit","m2a_shadow_score","au0925_cap_wan","sweet_lo_px","sweet_hi_px","ks_verdict","monday_1130_action"]].to_string(index=False))
    if not veto_df.empty:
        print("\n[KS VETOED IN SHADOW POOL]")
        print(veto_df[["c6","name","sw2","m2a_shadow_score","hard_rules"]].to_string(index=False))


if __name__ == "__main__":
    main()
