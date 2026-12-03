#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e3_10round.py
Complete reproducible 10-round directed evolution pipeline:
Track 1 - 20cm Hotspot Low-Position First-Ignite Catchup (2020-08-24 .. 2026-12-01)
Strict 3-way split lock:
  - IS (2020-08-24 .. 2023-12-31): Rounds 1-9 sole calibration & factor scan window
  - VAL (2024-01-01 .. 2025-06-30 ex 2024-09-24..10-10): Generalization checks at Rounds 3, 6, 9
  - VAULT (2025-07-01 .. 2026-12-01): Locked until Round 10 one-shot unboxing!
Zero yfinance (D12). All SQLite strictly ?mode=ro. Cold/hot cache in _cache/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from e3r10_eval import (
    ALL_PERIODS,
    EX924_HI,
    EX924_LO,
    SPLIT_FULL,
    SPLIT_IS,
    SPLIT_MOD5Y,
    SPLIT_VAL,
    SPLIT_VAL_ALL,
    SPLIT_VAULT,
    calc_mdd,
    eval_split_d15,
    select_s1_trades,
)
from e3r10_factors import build_extra_factor_context, enrich_candidates_240, run_200plus_factor_atlas_is
from e3r10_intraday import audit_5m_replay, audit_qmt_1m_overlap
from e3r10_loader import load_e3r10_data
from e3r10_pool import compute_v2_sc_b, extract_wide_20cm_pool
from e3r10_redteam import audit_v23_fusion, verify_raw_kline_parity, verify_truncation_20241231
from e3r10_report import generate_report
from e3r10_rounds import build_rounds_1_to_9, sim_tp20_ext8_vec
from e3r10_scorecard import (
    SCORECARD_DEFS,
    attach_eco_flags,
    compute_sc_r10,
    eval_2slot_mtm,
    eval_monotonicity_3split,
)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
CACHE_DIR = HERE / "_cache"
V23_DIR = ROOT / "sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def _base_entry_filter(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt)
        & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18))
        & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_pass"])
    )


def run_all() -> None:
    t0 = time.time()
    print("=== Engine 3 Track 1: 10-Round Directed Marathon (2020-08-24 .. 2026-12-01) ===", flush=True)
    d = load_e3r10_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    ctx = build_extra_factor_context(d, end_cutoff="2026-12-01")

    p_enr = CACHE_DIR / "wide_20cm_enr286.parquet"
    p_dims = CACHE_DIR / "dims_286.json"
    if p_enr.exists() and p_dims.exists():
        df_wide = pd.read_parquet(p_enr)
        dims = json.loads(p_dims.read_text(encoding="utf-8"))
    else:
        raw = extract_wide_20cm_pool(d, lo_date="2020-08-24", hi_date="2026-12-01")
        df_enr, dims = enrich_candidates_240(raw, d, ctx)
        df_wide = compute_v2_sc_b(df_enr)
        df_wide.to_parquet(p_enr, index=False)
        p_dims.write_text(json.dumps(dims, ensure_ascii=False, indent=2), encoding="utf-8")

    # Apply locked Round 5-7 scorecard & ecological lights across full timeline
    df_all = attach_eco_flags(compute_sc_r10(df_wide), d)
    m_base = _base_entry_filter(df_all, min_amt=3000.0)
    cand_pool = df_all[m_base].copy()

    # Precompute locked exit tree TP20_EXT8 on cand_pool
    cand_pool["g_EXT8"], cand_pool["ex_EXT8"], cand_pool["rsn_EXT8"] = sim_tp20_ext8_vec(
        cand_pool, d, base_h=5, ext_h=8, ext_min_cum=0.0, tp=0.20, sl=-0.08, brk_low=True
    )

    # Ensure factor_atlas_200plus.csv exists (strict IS discovery + post-hoc VAL audit column)
    atlas_p = HERE / "factor_atlas_200plus.csv"
    if not atlas_p.exists():
        is_sub = cand_pool[cand_pool["buy_date"] <= "2023-12-31"].copy()
        a1 = run_200plus_factor_atlas_is(is_sub, dims, "g_EXT8", "20CM_IGNITE_TP20_EXT8", is_lo="2020-08-24", is_hi="2023-12-31", oos_lo="2099-01-01", oos_hi="2099-12-31")
        a1.to_csv(atlas_p, index=False)
    atlas_df = pd.read_csv(atlas_p)

    # Round 8 intraday 5m audit on IS + VAL trades
    iv_80 = cand_pool[(cand_pool["buy_date"] <= "2025-06-30") & (cand_pool["score"] >= 80.0)]
    tr_is_r8 = select_s1_trades(iv_80, "g_EXT8", "ex_EXT8", rk_col="score", bps=50, lo="2020-08-24", hi="2023-12-31")
    tr_val_r8 = select_s1_trades(iv_80, "g_EXT8", "ex_EXT8", rk_col="score", bps=50, lo="2024-01-01", hi="2025-06-30", ex924=True)
    intr_iv = audit_5m_replay(pd.concat([tr_is_r8, tr_val_r8], ignore_index=True), d, CACHE_DIR / "r8_5m_bars_iv.parquet", "IS+VAL_88")

    # Build Rounds 1-9 reproducible ledger & Round 9 red-team
    rounds_list, red_iv = build_rounds_1_to_9(df_all, d, intr_iv)

    # === ROUND 10: ONE-SHOT VAULT UNBOXING (2025-07-01 .. 2026-12-01) & FULL D15 ===
    print("[Round 10] Unboxing VAULT (2025-07-01 .. 2026-12-01) ONCE AND FOR ALL...", flush=True)
    win_pool = cand_pool[cand_pool["score"] >= 80.0].copy()
    d15_full = eval_split_d15(win_pool, d, "g_EXT8", "ex_EXT8", rk_col="score", bps_list=(30, 50, 80, 100, 120), periods=ALL_PERIODS)
    d15_4000w = eval_split_d15(win_pool[win_pool["cand_amt_wan"] >= 4000.0], d, "g_EXT8", "ex_EXT8", rk_col="score", bps_list=(50, 80), periods=ALL_PERIODS)
    d15_5000w = eval_split_d15(win_pool[win_pool["cand_amt_wan"] >= 5000.0], d, "g_EXT8", "ex_EXT8", rk_col="score", bps_list=(50, 80), periods=ALL_PERIODS)
    s2_full_50 = eval_2slot_mtm(win_pool, d, "g_EXT8", "ex_EXT8", "score", 50, ALL_PERIODS)
    s2_full_80 = eval_2slot_mtm(win_pool, d, "g_EXT8", "ex_EXT8", "score", 80, ALL_PERIODS)
    s2_78_50 = eval_2slot_mtm(cand_pool[cand_pool["score"] >= 78.0], d, "g_EXT8", "ex_EXT8", "score", 50, ALL_PERIODS)

    # Monotonicity across IS, VAL, VAULT, OOS_ALL
    mono_table = eval_monotonicity_3split(cand_pool, "score", "g_EXT8", bps=50)

    # Read-only Round 1 V2 baseline benchmark across all splits for honest VAULT comparison
    m_v2_base = (
        (df_all["cand_amt_wan"] >= 3000) & (df_all["float_mv_yi"] <= 90) & (df_all["ret1_sig"].between(0.04, 0.14))
        & ((df_all["vol_ma20_ratio"] >= 1.6) | (df_all["vol_prev_ratio"] >= 1.6)) & (df_all["r5_prev"] <= 0.15)
        & (df_all["v2_lead_drag"] == 1) & (df_all["v2_score"] >= 86.0)
    )
    v2_base_df = df_all[m_v2_base].copy()
    v2_base_df["g_v2"], v2_base_df["ex_v2"], _ = sim_tp20_ext8_vec(v2_base_df, d, base_h=5, ext_h=5, ext_min_cum=None, tp=0.15)
    v2_baseline_d15 = eval_split_d15(v2_base_df, d, "g_v2", "ex_v2", rk_col="v2_score", bps_list=(50, 80), periods=ALL_PERIODS)
    v_pool_day_ew = win_pool[win_pool["buy_date"] >= "2025-07-01"].copy()
    v_pool_day_ew["net50"] = (1.0 + v_pool_day_ew["g_EXT8"]) * 0.995 - 1.0
    v_day_ew_ser = v_pool_day_ew.groupby("buy_ti")["net50"].mean()
    v_zt_tp_pct = round(float(win_pool[win_pool["buy_date"] >= "2025-07-01"]["rsn_EXT8"].isin(["TP_HIT", "TP_OPEN", "ZT_BREAK", "ZT_CAP"]).mean() * 100.0), 1)
    is_zt_tp_pct = round(float(win_pool[win_pool["buy_date"] <= "2023-12-31"]["rsn_EXT8"].isin(["TP_HIT", "TP_OPEN", "ZT_BREAK", "ZT_CAP"]).mean() * 100.0), 1)

    # Generate full-period trades_best.csv (2020-08-24 .. 2026-12-01, S1 sequential non-overlapping)
    name_map = d.get("code_name_map", {})
    tr_best = select_s1_trades(win_pool, "g_EXT8", "ex_EXT8", rk_col="score", bps=50, lo="2020-08-24", hi="2026-12-01")
    tr_best["name"] = [name_map.get(str(c), "") for c in tr_best["code"]]
    tr_best["exit_date"] = [str(d["dates"][int(x)]) for x in tr_best["ex_EXT8"]]
    tr_best["gross_ret_pct"] = (tr_best["g_EXT8"] * 100.0).round(2)
    tr_best["net_50bps_pct"] = (((1.0 + tr_best["g_EXT8"]) * 0.995 - 1.0) * 100.0).round(2)
    tr_best["net_80bps_pct"] = (((1.0 + tr_best["g_EXT8"]) * 0.992 - 1.0) * 100.0).round(2)
    tr_best["split_tag"] = np.where(tr_best["buy_date"] <= "2023-12-31", "IS", np.where(tr_best["buy_date"] <= "2025-06-30", "VAL", "VAULT"))
    cols_keep = [
        "buy_date", "exit_date", "hold_days", "split_tag", "buy_ti", "ex_EXT8", "j",
        "code", "name", "ticker", "theme", "sc_int", "score", "float_mv_yi", "cand_amt_wan",
        "ret1_sig", "r5_prev", "vol_ma20_ratio", "d1_th_ew_r1", "d1_th_r1_accel", "d2_drag_streak",
        "rsn_EXT8", "gross_ret_pct", "net_50bps_pct", "net_80bps_pct", "g_EXT8",
    ]
    tr_best = tr_best[cols_keep].copy()
    tr_best.to_csv(HERE / "trades_best.csv", index=False)

    # Year-by-year full modern breakdown
    yr_rows = []
    for yr, g in tr_best.groupby(tr_best["buy_date"].str[:4]):
        r50 = g["net_50bps_pct"].to_numpy(float) / 100.0
        r80 = g["net_80bps_pct"].to_numpy(float) / 100.0
        yr_rows.append({
            "year": str(yr), "n": int(len(g)),
            "wr_50bps_pct": round(float((r50 > 0).mean() * 100.0), 1),
            "mean_50bps_pct": round(float(r50.mean() * 100.0), 2),
            "mult_50bps": round(float(np.prod(1.0 + r50)), 4),
            "mult_80bps": round(float(np.prod(1.0 + r80)), 4),
            "mdd_50bps_pct": round(calc_mdd(r50), 2),
        })

    # VAULT intraday 5m & QMT 1m audit
    tr_vault = tr_best[tr_best["split_tag"] == "VAULT"].copy()
    intr_vault = audit_5m_replay(tr_vault, d, CACHE_DIR / "r10_5m_bars_vault.parquet", "VAULT_25H2_26")
    qmt_1m_audit = audit_qmt_1m_overlap(tr_vault)

    # Physical 2024-12-31 truncation parity test
    print("[RedTeam] Running physical 2024-12-31 truncation parity rebuild...", flush=True)
    trunc_parity = verify_truncation_20241231(tr_best, lambda df: _base_entry_filter(df, 3000.0))

    # Raw K-line check & V23.0 fusion
    raw_kline = verify_raw_kline_parity(tr_best, d, "g_EXT8", "ex_EXT8")
    v23_fusion = audit_v23_fusion(tr_best, d, V23_DIR)

    # Round 10 entry in ledger
    OOS_ALL_24_26_50 = d15_full["50bps"]["OOS_ALL_24_26"]
    rounds_list.append({
        "round": 10, "name": "VAULT 盲测保险库一次性开箱与完整现代5年验收",
        "change": "锁死全部代码与参数后一次性开箱 VAULT(2025-07-01..2026-12-01)，同步完成截断零误差与V23.0融合",
        "VAULT_50bps": d15_full["50bps"]["VAULT_25H2_26"],
        "VAULT_80bps": d15_full["80bps"]["VAULT_25H2_26"],
        "OOS_ALL_24_26_50bps": OOS_ALL_24_26_50,
        "MODERN_5Y_50bps": d15_full["50bps"]["MODERN_5Y"],
        "FULL_MODERN_50bps": d15_full["50bps"]["FULL_MODERN"],
        "intraday_vault_5m": intr_vault,
        "qmt_1m_audit": qmt_1m_audit,
        "truncation_parity_20241231": trunc_parity,
    })

    with open(HERE / "rounds_ledger.json", "w", encoding="utf-8") as f:
        json.dump(sanitize_json(rounds_list), f, ensure_ascii=False, indent=2)

    top_cases = tr_best.sort_values("net_50bps_pct", ascending=False).head(8).to_dict("records")
    bot_cases = tr_best.sort_values("net_50bps_pct", ascending=True).head(5).to_dict("records")

    summary = {
        "meta": {
            "strategy_name": "E3_20CM_IGNITE_R10",
            "window": "2020-08-24..2026-12-01",
            "splits": {"IS": "2020-08-24..2023-12-31", "VAL_ex924": "2024-01-01..2025-06-30 (ex 2024-09-24..10-10)", "VAULT": "2025-07-01..2026-12-01"},
            "n_factors_audited": int(atlas_df["factor"].nunique()),
            "total_trades_full_modern": int(len(tr_best)),
            "med_amt_wan": round(float(tr_best["cand_amt_wan"].median()), 1),
            "p25_amt_wan": round(float(tr_best["cand_amt_wan"].quantile(0.25)), 1),
            "med_fmv_yi": round(float(tr_best["float_mv_yi"].median()), 1),
            "avg_hold_days": round(float(tr_best["hold_days"].mean()), 2),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "scorecard_definitions": SCORECARD_DEFS,
        "monotonicity_3split": mono_table,
        "rounds": rounds_list,
        "d15_champion_s1": d15_full,
        "d15_capacity_amt4000w": d15_4000w,
        "d15_capacity_amt5000w": d15_5000w,
        "d15_2slot_sc80": {"50bps": s2_full_50, "80bps": s2_full_80},
        "d15_2slot_sc78_50bps": s2_78_50,
        "v2_baseline_d15": v2_baseline_d15,
        "vault_forensic": {
            "vault_all_cand_day_ew_days": int(len(v_day_ew_ser)),
            "vault_all_cand_day_ew_mult_50bps": round(float(np.prod(1.0 + v_day_ew_ser)), 4),
            "vault_all_cand_day_ew_wr_pct": round(float((v_day_ew_ser > 0).mean() * 100.0), 1),
            "vault_all_cand_zt_tp_rate_pct": v_zt_tp_pct,
            "is_all_cand_zt_tp_rate_pct": is_zt_tp_pct,
        },
        "year_by_year": yr_rows,
        "red_team_is_val": red_iv,
        "oos_ex3_verification": {
            "VAL_ex924_50bps": d15_full["50bps"]["VAL_24_25H1"],
            "VAULT_50bps": d15_full["50bps"]["VAULT_25H2_26"],
            "OOS_ALL_50bps": OOS_ALL_24_26_50,
        },
        "truncation_parity_20241231": trunc_parity,
        "raw_kline_parity": raw_kline,
        "intraday_5m_vault": intr_vault,
        "qmt_1m_audit": qmt_1m_audit,
        "v23_fusion": v23_fusion,
        "representative_cases": {"top8": top_cases, "worst5": bot_cases},
    }
    with open(HERE / "summary.json", "w", encoding="utf-8") as f:
        json.dump(sanitize_json(summary), f, ensure_ascii=False, indent=2)

    generate_report(HERE)
    print(f"[DONE] FULL_MODERN 50bps S1={d15_full['50bps']['FULL_MODERN']['s1_mult']}x | VAULT 50bps S1={d15_full['50bps']['VAULT_25H2_26']['s1_mult']}x (ex3={d15_full['50bps']['VAULT_25H2_26']['s1_ex3_mult']}x) | trunc_pass={trunc_parity['pass']} | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_all()
