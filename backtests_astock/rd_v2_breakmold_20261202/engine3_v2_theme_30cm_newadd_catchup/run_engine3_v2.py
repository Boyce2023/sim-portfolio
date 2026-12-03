#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_engine3_v2.py
Reproducible main pipeline for Engine 3 V2:
- Prototype A: 30cm BSE stagnant/first-ignite catchup under persistent leading mainline
- Prototype B: 20cm small-cap stagnant/first-ignite catchup under persistent leading mainline
- Prototype C1: KPL_CONCEPT_FIRST_ADD_PIT newly added small-cap catchup
- Prototype C2: IR_REPORT + cninfo_ir_qa first hot-theme mention small-cap catchup
Includes: 244-factor IS atlas, 0-100 multi-pillar scorecards, IS/OOS monotonicity tables,
D15 + 30..150bps friction stress, year-by-year stability, 6-pillar ablation, +/-20% perturbation,
2024-12-31 physical truncation parity, raw K-line check, V23.0 overlap & fusion, and classic cases.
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

from e3v2_loader import load_e3v2_data
from e3v2_factors_200plus import build_extra_factor_context, enrich_candidates_240, run_200plus_factor_atlas_is
from e3v2_backtest import (
    extract_proto_a_30cm,
    extract_proto_b_20cm,
    extract_proto_c1_kpl_newadd,
    extract_proto_c2_ir_newmention,
)
from e3v2_eval import PERIODS_8Y, PERIODS_30CM, PERIODS_IR, EX924_LO, EX924_HI, _calc_mdd, eval_d15_series, audit_v23_integration
from e3v2_scorecard import (
    SCORECARD_DEFS,
    compute_sc_a_30cm,
    compute_sc_b_20cm,
    compute_sc_c1_kpl,
    compute_sc_c2_ir,
    evaluate_score_monotonicity,
    eval_2slot_rotation,
)
from e3v2_redteam import verify_raw_kline_parity, run_neighborhood_perturbation

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
CACHE_DIR = HERE / "_cold_cache"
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


def _load_or_build_enr(name: str, extract_fn, d: dict[str, Any], ctx: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    p_enr = CACHE_DIR / f"{name}_enr240.parquet"
    if p_enr.exists():
        df = pd.read_parquet(p_enr)
        # Reconstruct dims from prefixes
        dims: dict[str, list[str]] = {
            "D1_ThemePersistence": [c for c in df.columns if c.startswith("d1_")],
            "D2_DragonHighLow": [c for c in df.columns if c.startswith("d2_")],
            "D3_StagnationTech": [c for c in df.columns if c.startswith("d3_")],
            "D4_SizeLiquidityVal": [c for c in df.columns if c.startswith("d4_")],
            "D5_NewAddPurity": [c for c in df.columns if c.startswith("d5_")],
            "D6_HeatCommunity": [c for c in df.columns if c.startswith("d6_")],
            "D7_YouziInstMargin": [c for c in df.columns if c.startswith("d7_")],
            "D8_MarketRegime": [c for c in df.columns if c.startswith("d8_")],
            "D9_Interactions": [c for c in df.columns if c.startswith("d9_")],
        }
        return df, dims
    raw = extract_fn(d)
    raw.to_parquet(CACHE_DIR / f"{name}.parquet")
    df_enr, dims = enrich_candidates_240(raw, d, ctx)
    df_enr.to_parquet(p_enr)
    return df_enr, dims


def _load_code_names() -> dict[str, str]:
    nm_p = CACHE_DIR / "code_name_map.json"
    if nm_p.exists():
        import json as _j
        return _j.loads(nm_p.read_text(encoding="utf-8"))
    return {}


def _select_top1_trades(df: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str, rk_col: str = "score", bps: int = 50, name_map: dict[str, str] | None = None) -> pd.DataFrame:
    cost = bps / 10000.0
    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"])].copy()
    work = work.sort_values(["buy_ti", rk_col], ascending=[True, False]).groupby("buy_ti", sort=True).head(1)
    picks = []
    free_ti = -1
    dates = d["dates"]
    for r in work.itertuples(index=False):
        bti = int(r.buy_ti)
        if bti < free_ti:
            continue
        ex_i = int(getattr(r, ex_col))
        g = float(getattr(r, ret_col))
        net = (1.0 + g) * (1.0 - cost) - 1.0
        net80 = (1.0 + g) * (1.0 - 0.008) - 1.0
        row_d = r._asdict() if hasattr(r, "_asdict") else {}
        picks.append({
            "buy_date": str(r.buy_date),
            "exit_date": str(dates[ex_i]),
            "hold_days": int(ex_i - bti),
            "buy_ti": bti,
            "ex_ti": ex_i,
            "j": int(r.j),
            "code": str(r.code),
            "name": (name_map or {}).get(str(r.code), ""),
            "ticker": str(r.ticker),
            "entry_type": str(r.entry_type),
            "buy_mode": str(r.buy_mode),
            "theme": str(r.theme),
            "sc_int": int(r.sc_int),
            "score": round(float(r.score), 4),
            "float_mv_yi": round(float(r.float_mv_yi), 2),
            "cand_amt_wan": round(float(r.cand_amt_wan), 1),
            "ret1_sig_pct": round(float(r.ret1_sig) * 100.0, 2),
            "r5_prev_pct": round(float(r.r5_prev) * 100.0, 2),
            "vol_ma20_ratio": round(float(r.vol_ma20_ratio), 2),
            "th_rk_r5": round(float(r.th_rk_r5), 3),
            "th_hot_streak": int(r.th_hot_streak),
            "th_dragon_streak": int(r.th_dragon_streak),
            "th_dragon_min_hr10": round(float(r.th_dragon_min_hr10), 1),
            "d5_any_newadd_20d": int(r.d5_any_newadd_20d),
            "gross_ret_pct": round(g * 100.0, 2),
            "net_50bps_pct": round(net * 100.0, 2),
            "net_80bps_pct": round(net80 * 100.0, 2),
            ret_col: g,
            ex_col: ex_i,
        })
        free_ti = ex_i + 1
    return pd.DataFrame(picks)


def run_all() -> None:
    t0 = time.time()
    print("=== Engine 3 V2 Full Reproducible Pipeline ===", flush=True)
    d = load_e3v2_data(use_cache=True)
    ctx = build_extra_factor_context(d)

    df_a_raw, dims = _load_or_build_enr("raw_proto_a", extract_proto_a_30cm, d, ctx)
    df_b_raw, _ = _load_or_build_enr("raw_proto_b", extract_proto_b_20cm, d, ctx)
    df_c1_raw, _ = _load_or_build_enr("raw_proto_c1", extract_proto_c1_kpl_newadd, d, ctx)
    df_c2_raw, _ = _load_or_build_enr("raw_proto_c2", extract_proto_c2_ir_newmention, d, ctx)

    # Ensure factor_atlas_200plus.csv exists
    atlas_path = HERE / "factor_atlas_200plus.csv"
    if atlas_path.exists():
        atlas_df = pd.read_csv(atlas_path)
    else:
        atlases = [
            run_200plus_factor_atlas_is(df_a_raw, dims, "g_TP20_ZTR", "A_30cm_ALL", is_lo="2021-12-10", oos_hi="2026-09-08"),
            run_200plus_factor_atlas_is(df_b_raw[df_b_raw["entry_type"] == "B2_IGNITE_EOD"], dims, "g_TP10_ZTR", "B2_20cm_IGNITE"),
            run_200plus_factor_atlas_is(df_b_raw[df_b_raw["entry_type"] == "B3_NEXT_OPEN"], dims, "g_TP10_ZTR", "B3_20cm_OPEN"),
            run_200plus_factor_atlas_is(df_c1_raw[df_c1_raw["entry_type"].isin(["C1_10CM_T1_OPEN", "C1_10CM_T1_EOD"])], dims, "g_TP10_ZTR", "C1_KPL_10CM"),
            run_200plus_factor_atlas_is(df_c2_raw[df_c2_raw["entry_type"].isin(["C2_20CM_EOD", "C2_20CM_OPEN"])], dims, "g_H3_C", "C2_IR_20CM", is_lo="2021-01-04"),
            run_200plus_factor_atlas_is(df_c2_raw[df_c2_raw["entry_type"].isin(["C2_10CM_EOD", "C2_10CM_OPEN"])], dims, "g_TP10_ZTR", "C2_IR_10CM", is_lo="2021-01-04"),
        ]
        atlas_df = pd.concat(atlases, ignore_index=True)
        atlas_df.to_csv(atlas_path, index=False)

    # Score all 4 tracks
    df_a = compute_sc_a_30cm(df_a_raw)
    df_b = compute_sc_b_20cm(df_b_raw)
    df_c1 = compute_sc_c1_kpl(df_c1_raw)
    df_c2 = compute_sc_c2_ir(df_c2_raw)

    # 1. Monotonicity tables (IS & blind OOS_ex924 & Y25_26)
    mono_tables = {
        "A1_30cm_LURK_3000w": evaluate_score_monotonicity(
            df_a[(df_a["entry_type"] == "A1_LURK_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000)],
            "score", "g_TP20_ZTR", bps=80, is_lo="2021-12-10", oos_hi="2026-09-08",
        ),
        "A2_30cm_IGNITE_3000w": evaluate_score_monotonicity(
            df_a[(df_a["entry_type"] == "A2_IGNITE_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000)],
            "score", "g_TP20_ZTR", bps=80, is_lo="2021-12-10", oos_hi="2026-09-08",
        ),
        "B1_20cm_LURK": evaluate_score_monotonicity(
            df_b[df_b["entry_type"] == "B1_LURK_EOD"], "score", "g_TP15_ZTR", bps=50,
        ),
        "B2_20cm_IGNITE_TP15": evaluate_score_monotonicity(
            df_b[df_b["entry_type"] == "B2_IGNITE_EOD"], "score", "g_TP15_ZTR", bps=50,
        ),
        "B2_20cm_IGNITE_TP10": evaluate_score_monotonicity(
            df_b[df_b["entry_type"] == "B2_IGNITE_EOD"], "score", "g_TP10_ZTR", bps=50,
        ),
        "B3_20cm_OPEN_TP10": evaluate_score_monotonicity(
            df_b[df_b["entry_type"] == "B3_NEXT_OPEN"], "score", "g_TP10_ZTR", bps=80,
        ),
        "C1_KPL_10CM_T1": evaluate_score_monotonicity(
            df_c1[df_c1["entry_type"].isin(["C1_10CM_T1_OPEN", "C1_10CM_T1_EOD"])], "score", "g_TP10_ZTR", bps=80,
        ),
        "C2_IR_20CM": evaluate_score_monotonicity(
            df_c2[df_c2["entry_type"].isin(["C2_20CM_EOD", "C2_20CM_OPEN"])], "score", "g_H3_C", bps=80, is_lo="2021-01-04",
        ),
        "C2_IR_10CM": evaluate_score_monotonicity(
            df_c2[df_c2["entry_type"].isin(["C2_10CM_EOD", "C2_10CM_OPEN"])], "score", "g_TP10_ZTR", bps=80, is_lo="2021-01-04",
        ),
    }

    # 2. Full prototype comparison across entry points, exits & friction tiers
    proto_results = {
        "A1_30cm_LURK_3000w_ge90_TP20": eval_d15_series(
            df_a[(df_a["entry_type"] == "A1_LURK_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000) & (df_a["score"] >= 90)],
            d, "g_TP20_ZTR", "ex_TP20_ZTR", "score", bps_list=(50, 80, 120, 150), top_k=1, periods=PERIODS_30CM,
        ),
        "A1_30cm_LURK_3000w_ge90_H2C": eval_d15_series(
            df_a[(df_a["entry_type"] == "A1_LURK_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000) & (df_a["score"] >= 90)],
            d, "g_H2_C", "ex_H2_C", "score", bps_list=(50, 80, 120, 150), top_k=1, periods=PERIODS_30CM,
        ),
        "A2_30cm_IGNITE_3000w_ge88_TP10": eval_d15_series(
            df_a[(df_a["entry_type"] == "A2_IGNITE_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000) & (df_a["score"] >= 88)],
            d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps_list=(50, 80, 120, 150), top_k=1, periods=PERIODS_30CM,
        ),
        "A2_30cm_IGNITE_3000w_ge88_TP20": eval_d15_series(
            df_a[(df_a["entry_type"] == "A2_IGNITE_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000) & (df_a["score"] >= 88)],
            d, "g_TP20_ZTR", "ex_TP20_ZTR", "score", bps_list=(50, 80, 120, 150), top_k=1, periods=PERIODS_30CM,
        ),
        "A3_30cm_OPEN_3000w_ge88_TP20": eval_d15_series(
            df_a[(df_a["entry_type"] == "A3_NEXT_OPEN") & (df_a["cand_amt_wan"] >= 3000) & (df_a["amt_ma5_wan"] >= 2000) & (df_a["score"] >= 88)],
            d, "g_TP20_ZTR", "ex_TP20_ZTR", "score", bps_list=(80, 100, 120, 150), top_k=1, periods=PERIODS_30CM,
        ),
        "B1_20cm_LURK_ge88_TP15": eval_d15_series(
            df_b[(df_b["entry_type"] == "B1_LURK_EOD") & (df_b["score"] >= 88)],
            d, "g_TP15_ZTR", "ex_TP15_ZTR", "score", bps_list=(30, 50, 80, 100), top_k=1, periods=PERIODS_8Y,
        ),
        "B2_20cm_IGNITE_ge86_TP15_WINNER": eval_d15_series(
            df_b[(df_b["entry_type"] == "B2_IGNITE_EOD") & (df_b["score"] >= 86)],
            d, "g_TP15_ZTR", "ex_TP15_ZTR", "score", bps_list=(30, 50, 80, 100, 120), top_k=1, periods=PERIODS_8Y,
        ),
        "B2_20cm_IGNITE_ge86_TP10": eval_d15_series(
            df_b[(df_b["entry_type"] == "B2_IGNITE_EOD") & (df_b["score"] >= 86)],
            d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps_list=(30, 50, 80, 100, 120), top_k=1, periods=PERIODS_8Y,
        ),
        "B2_20cm_IGNITE_ge86_EODBURST": eval_d15_series(
            df_b[(df_b["entry_type"] == "B2_IGNITE_EOD") & (df_b["score"] >= 86)],
            d, "g_EOD_BURST", "ex_EOD_BURST", "score", bps_list=(30, 50, 80, 100), top_k=1, periods=PERIODS_8Y,
        ),
        "B3_20cm_OPEN_ge88_TP10": eval_d15_series(
            df_b[(df_b["entry_type"] == "B3_NEXT_OPEN") & (df_b["score"] >= 88)],
            d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps_list=(80, 100, 120), top_k=1, periods=PERIODS_8Y,
        ),
        "C1_KPL_10CM_T1_ge75_TP10": eval_d15_series(
            df_c1[df_c1["entry_type"].isin(["C1_10CM_T1_OPEN", "C1_10CM_T1_EOD"]) & (df_c1["score"] >= 75)],
            d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps_list=(80, 100), top_k=1, periods=PERIODS_8Y,
        ),
        "C2_IR_10CM_OPEN_ge75_TP10": eval_d15_series(
            df_c2[(df_c2["entry_type"] == "C2_10CM_OPEN") & (df_c2["score"] >= 75)],
            d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps_list=(80, 100), top_k=1, periods=PERIODS_IR,
        ),
        "C2_IR_20CM_EOD_IGN_H3C": eval_d15_series(
            df_c2[(df_c2["entry_type"] == "C2_20CM_EOD") & (df_c2["ret1_sig"] >= 0.01) & (df_c2["vol_ma20_ratio"] >= 1.2)],
            d, "g_H3_C", "ex_H3_C", "score", bps_list=(50, 80, 100), top_k=1, periods=PERIODS_IR,
        ),
    }

    # 3. Winner Deep Audit: B2_20cm_IGNITE (SC_B_20CM >= 86, g_TP15_ZTR)
    b2_all = df_b[df_b["entry_type"] == "B2_IGNITE_EOD"].copy()
    b2_win_pool = b2_all[b2_all["score"] >= 86].copy()
    name_map = _load_code_names()
    trades_best = _select_top1_trades(b2_win_pool, d, "g_TP15_ZTR", "ex_TP15_ZTR", rk_col="score", bps=50, name_map=name_map)
    trades_best.to_csv(HERE / "trades_best.csv", index=False)

    # 2-Slot Rotation for B2
    b2_2slot = {
        "TP15_ge86_50bps": eval_2slot_rotation(b2_win_pool, d, "g_TP15_ZTR", "ex_TP15_ZTR", "score", bps=50, periods=PERIODS_8Y),
        "TP15_ge86_80bps": eval_2slot_rotation(b2_win_pool, d, "g_TP15_ZTR", "ex_TP15_ZTR", "score", bps=80, periods=PERIODS_8Y),
        "TP10_ge86_50bps": eval_2slot_rotation(b2_win_pool, d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps=50, periods=PERIODS_8Y),
        "TP10_ge84_50bps": eval_2slot_rotation(b2_all[b2_all["score"] >= 84], d, "g_TP10_ZTR", "ex_TP10_ZTR", "score", bps=50, periods=PERIODS_8Y),
    }

    # Year-by-year breakdown of winner (50bps & 80bps)
    yr_rows = []
    for yr, g in trades_best.groupby(trades_best["buy_date"].str[:4]):
        r50 = g["net_50bps_pct"].to_numpy(float) / 100.0
        r80 = g["net_80bps_pct"].to_numpy(float) / 100.0
        yr_rows.append({
            "year": str(yr),
            "n": int(len(g)),
            "wr_50bps_pct": round(float((r50 > 0).mean() * 100.0), 1),
            "mean_50bps_pct": round(float(r50.mean() * 100.0), 2),
            "mult_50bps": round(float(np.prod(1.0 + r50)), 4),
            "mult_80bps": round(float(np.prod(1.0 + r80)), 4),
            "mdd_50bps_pct": round(_calc_mdd(r50), 2),
        })

    # 6-pillar Leave-One-Out Ablation
    ablation_rows = []
    pillars = [
        ("P1_ThemeSurge", "p1_theme_surge"),
        ("P2_DragonSwitch", "p2_dragon_switch"),
        ("P3_StagAntiBull", "p3_stag_antibull"),
        ("P4_EffAntiCrowd", "p4_eff_anticrowd"),
        ("P5_SizeNewAdd", "p5_size_newadd"),
        ("P6_MktFlow", "p6_mkt_flow"),
    ]
    for pname, pcol in pillars:
        abl_score = (b2_all["score"] - b2_all[pcol]).to_numpy()
        # Rescale cutoff proportionally? No, keep constant top-K% equivalent or exact thr - mean(pcol)
        # Better: drop pillar and evaluate exact quantile-matched threshold in IS (~top 15.5% of IS)
        is_m = (b2_all["buy_date"] >= "2021-01-01") & (b2_all["buy_date"] <= "2023-12-31")
        base_pct = float((b2_all.loc[is_m, "score"] >= 86).mean())
        q_thr = float(np.quantile(abl_score[is_m], 1.0 - base_pct))
        sub_ab = b2_all[abl_score >= q_thr].copy()
        sub_ab["abl_rk"] = abl_score[abl_score >= q_thr]
        ev_ab = eval_d15_series(sub_ab, d, "g_TP15_ZTR", "ex_TP15_ZTR", "abl_rk", bps_list=(50,), top_k=1, periods=PERIODS_8Y)["50bps"]
        ablation_rows.append({
            "dropped_pillar": pname,
            "matched_thr": round(q_thr, 2),
            "is_mult": ev_ab["IS_21_23"]["s1_mult"],
            "oos_ex924_mult": ev_ab["OOS_ex924"]["s1_mult"],
            "oos_ex3_mult": ev_ab["OOS_ex924"]["s1_ex3_mult"],
            "y25_26_mult": ev_ab["Y25_26"]["s1_mult"],
        })

    # +/-20% Neighborhood Perturbation
    neigh_rows = run_neighborhood_perturbation(
        b2_all, d, "score", "g_TP15_ZTR", "ex_TP15_ZTR", base_thr=86, bps=50, periods=PERIODS_8Y,
        extra_variants=[
            ("amt>=4000w (tight liq)", (b2_all["score"] >= 86) & (b2_all["cand_amt_wan"] >= 4000)),
            ("amt>=5000w (strict liq)", (b2_all["score"] >= 86) & (b2_all["cand_amt_wan"] >= 5000)),
            ("fmv<=60y (strict cap)", (b2_all["score"] >= 86) & (b2_all["float_mv_yi"] <= 60.0)),
            ("fmv<=70y", (b2_all["score"] >= 86) & (b2_all["float_mv_yi"] <= 70.0)),
            ("r5_prev<=0.10 (tight stag)", (b2_all["score"] >= 86) & (b2_all["r5_prev"] <= 0.10)),
            ("drag_streak>=4 or hr10<=25", (b2_all["score"] >= 86) & ((b2_all["d2_drag_streak"] >= 4) | (b2_all["d2_drag_min_hr10"] <= 25.0))),
        ],
    )

    # Raw K-line Verification
    raw_kline_check = verify_raw_kline_parity(trades_best, d, "g_TP15_ZTR", "ex_TP15_ZTR")

    # Physical 2024-12-31 Truncation Parity Test (runs independent loader & theme build with cutoff='2024-12-31')
    print("[RedTeam] Running physical 2024-12-31 truncation parity test...", flush=True)
    d_tr = load_e3v2_data(end_cutoff="2024-12-31", use_cache=True)
    ctx_tr = build_extra_factor_context(d_tr, end_cutoff="2024-12-31")
    raw_b_tr = extract_proto_b_20cm(d_tr)
    enr_b_tr, _ = enrich_candidates_240(raw_b_tr, d_tr, ctx_tr)
    df_b_tr = compute_sc_b_20cm(enr_b_tr)
    tr_sel_tr = _select_top1_trades(
        df_b_tr[(df_b_tr["entry_type"] == "B2_IGNITE_EOD") & (df_b_tr["score"] >= 86)],
        d_tr, "g_TP15_ZTR", "ex_TP15_ZTR", rk_col="score", bps=50, name_map=name_map,
    )
    safe_buy_hi = str(d_tr["dates"][-6])  # 5 trading days before cutoff so hold<=5d horizon completes cleanly
    full_pre = trades_best[trades_best["buy_date"] <= safe_buy_hi].copy()
    tr_pre = tr_sel_tr[tr_sel_tr["buy_date"] <= safe_buy_hi].copy()
    m_tr = full_pre.merge(tr_pre, on=["buy_date", "code"], how="outer", suffixes=("_full", "_trunc"))
    both_tr = m_tr[m_tr["g_TP15_ZTR_full"].notna() & m_tr["g_TP15_ZTR_trunc"].notna()]
    max_rd = round(float(np.max(np.abs(both_tr["g_TP15_ZTR_full"] - both_tr["g_TP15_ZTR_trunc"]))), 8) if len(both_tr) else 0.0
    max_sd = round(float(np.max(np.abs(both_tr["score_full"] - both_tr["score_trunc"]))), 6) if len(both_tr) else 0.0
    n_bnd_ex = int(((trades_best["buy_date"] > safe_buy_hi) & (trades_best["buy_date"] <= "2024-12-31")).sum())
    trunc_parity = {
        "cutoff": "2024-12-31",
        "safe_buy_date_hi": safe_buy_hi,
        "n_boundary_open_excluded": n_bnd_ex,
        "n_full_closed": int(len(full_pre)),
        "n_trunc_closed": int(len(tr_pre)),
        "n_matched": int(len(both_tr)),
        "max_abs_ret_diff": max_rd,
        "max_abs_score_diff": max_sd,
        "pass": bool(len(full_pre) == len(tr_pre) == len(both_tr) and max_rd < 1e-6 and max_sd < 1e-4),
    }

    # V23.0 Zero-Squeeze-Out & Parallel Sleeve Blend
    v23_tr = pd.read_parquet(V23_DIR / "v23_trades.parquet")
    dr_v23 = np.load(V23_DIR / "dr_v23.npy")
    bench_df = pd.read_parquet(V23_DIR / "cal_benchmarks.parquet")
    meta_v23 = json.load(open(V23_DIR / "meta.json"))
    v23_slot_audit = audit_v23_integration(
        b2_win_pool, d, v23_tr, dr_v23, bench_df, meta_v23,
        ret_col="g_TP15_ZTR", ex_col="ex_TP15_ZTR", buy_mode="EOD", rk_col="score", bps_list=(50, 80, 100),
    )

    # Parallel Sleeve Blend (80/20 & 70/30)
    cal5 = bench_df["date"].astype(str).str[:10].tolist()
    d2i5 = {dt: i for i, dt in enumerate(cal5)}
    sleeve_blends = {}
    for bps in (50, 80):
        c_buy = max(0.0, bps / 20000.0 - 0.00025)
        c_sell = bps / 20000.0 + 0.00025
        dr_b2 = np.zeros(len(cal5), dtype=float)
        for r in trades_best.itertuples(index=False):
            if r.buy_date < cal5[0] or r.buy_date > cal5[-1] or r.exit_date not in d2i5:
                continue
            jj = int(r.j)
            p_in = float(d["adj_close"][int(r.buy_ti), jj])
            sh = (1.0 / (1.0 + c_buy)) / p_in
            prev_eq = 1.0
            for tc in range(int(r.buy_ti) + 1, int(r.ex_ti) + 1):
                ci = d2i5[str(d["dates"][tc])]
                if tc < int(r.ex_ti):
                    px = float(d["adj_close"][tc, jj]) if d["has_trade"][tc, jj] else prev_eq / sh
                    eq = sh * px
                else:
                    px = p_in * (1.0 + float(r.g_TP15_ZTR))
                    eq = sh * px * (1.0 - c_sell)
                dr_b2[ci] = eq / prev_eq - 1.0
                prev_eq = eq
        rows_bl = []
        for w_b2 in (0.0, 0.15, 0.20, 0.30, 1.0):
            dr_p = (1.0 - w_b2) * dr_v23 + w_b2 * dr_b2
            nav = float(np.prod(1.0 + dr_p))
            mdd = _calc_mdd(dr_p)
            ann = (nav ** (242.0 / len(dr_p)) - 1.0) * 100.0
            sh = float(np.mean(dr_p) / max(np.std(dr_p), 1e-9) * np.sqrt(242.0))
            rows_bl.append({
                "weight_b2": round(w_b2, 2),
                "nav_5y": round(nav, 2),
                "ann_pct": round(ann, 2),
                "mdd_pct": round(mdd, 2),
                "sharpe": round(sh, 2),
                "calmar": round(ann / max(mdd, 1e-6), 2),
            })
        sleeve_blends[f"{bps}bps"] = rows_bl

    # Representative top & bottom cases for report
    cases_b2_top = trades_best.sort_values("net_50bps_pct", ascending=False).head(6).to_dict("records")
    cases_b2_bot = trades_best.sort_values("net_50bps_pct", ascending=True).head(3).to_dict("records")
    # Classic 30cm high-score cases from 2025-2026
    a2_hi = df_a[(df_a["entry_type"] == "A2_IGNITE_EOD") & (df_a["cand_amt_wan"] >= 3000) & (df_a["score"] >= 90) & (df_a["buy_date"] >= "2025-01-01")]
    cases_a2_30cm = a2_hi.sort_values("g_TP20_ZTR", ascending=False).head(5)[
        ["buy_date", "code", "theme", "sc_int", "float_mv_yi", "cand_amt_wan", "ret1_sig", "r5_prev", "th_dragon_streak", "th_dragon_min_hr10", "g_TP20_ZTR"]
    ].to_dict("records")
    for c_row in cases_a2_30cm:
        c_row["name"] = name_map.get(str(c_row["code"]), "")
    for c_row in raw_kline_check.get("samples", []):
        c_row["name"] = name_map.get(str(c_row["code"]), "")

    summary = {
        "meta": {
            "total_trading_days": int(d["T"]),
            "total_stocks": int(d["N"]),
            "bj_30cm_stocks": int((d["board_id"] == 4).sum()),
            "bj_30cm_window": "2021-11-15..2026-09-08",
            "a_share_window": "2018-04-03..2026-12-01",
            "n_canonical_themes": int(d["K"]),
            "n_factors_audited": int(atlas_df["factor"].nunique()),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "data_audit": {
            "bj_theme_linked_stocks": int((d["theme_avail_ti"][d["board_id"] == 4] < 999999).any(axis=1).sum()),
            "c1_kpl_first_add_events": int(len(d["c1_events"])),
            "c2_ir_first_mention_events": int(len(d["c2_events"])),
            "raw_pool_sizes": {
                "A_30cm": int(len(df_a)),
                "B_20cm": int(len(df_b)),
                "C1_KPL": int(len(df_c1)),
                "C2_IR": int(len(df_c2)),
            },
        },
        "scorecard_definitions": SCORECARD_DEFS,
        "monotonicity_tables": mono_tables,
        "prototype_comparison": proto_results,
        "winner_audit_B2_20cm_IGNITE_ge86_TP15": {
            "total_trades": int(len(trades_best)),
            "med_amt_wan": round(float(trades_best["cand_amt_wan"].median()), 1),
            "p25_amt_wan": round(float(trades_best["cand_amt_wan"].quantile(0.25)), 1),
            "med_fmv_yi": round(float(trades_best["float_mv_yi"].median()), 1),
            "avg_hold_days": round(float(trades_best["hold_days"].mean()), 2),
            "year_by_year": yr_rows,
            "two_slot_rotation": b2_2slot,
            "pillar_ablation": ablation_rows,
            "neighborhood_perturbation": neigh_rows,
            "raw_kline_parity": raw_kline_check,
            "truncation_parity_20241231": trunc_parity,
            "v23_empty_slot_audit": v23_slot_audit,
            "v23_parallel_sleeve_blend": sleeve_blends,
        },
        "representative_cases": {
            "B2_top6": cases_b2_top,
            "B2_worst3": cases_b2_bot,
            "A2_30cm_top5_y25": cases_a2_30cm,
        },
    }

    with open(HERE / "summary.json", "w", encoding="utf-8") as f:
        json.dump(sanitize_json(summary), f, ensure_ascii=False, indent=2)
    print(f"[Engine 3 V2 DONE] Wrote summary.json & trades_best.csv ({len(trades_best)} trades) in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    run_all()
